//! Byte memory: a large text searched by the raw bytes of a question.
//!
//! No tokenizer and no embedding. The text is kept as it is; a suffix array
//! orders every position where a word starts (a letter, digit or UTF-8 lead
//! byte after any other ASCII byte) by the 256 bytes that follow it. A
//! question is searched like a person would: from every word of the question,
//! the longest run of its bytes that occurs in the text (cut back to a whole
//! word); every mention of those runs (at most `cap` per run, spread evenly
//! over the matches) is read with `half` bytes to its left and right, cut at
//! document and sentence boundaries; windows are scored by the question runs
//! they contain (rare runs weigh more, runs close together a little more), and
//! the best ones, up to `budget` bytes, become the passage the model reads.
//!
//! Everything lives in one container file in the style of the DNA format:
//! 4096-byte aligned blocks (tag, length, raw little-endian bytes) that go from
//! the file to device memory with one copy each and no parsing:
//! `INFO` (counts), `TEXT` (the bytes), `SARR` (5-byte positions), `PINS`
//! (the pin board: searches already done, last in the file so it can grow).
//!
//! Two engines run the same search: [`HostEngine`] (memory-mapped file, the
//! reference) and [`GpuEngine`] (text and suffix array in VRAM, one thread per
//! search). They must agree byte for byte; the selection of windows is shared
//! host code over their outputs.

use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;

/// Bytes after a position that define its place in the suffix order.
pub const DEPTH: usize = 256;
/// Longest run of question bytes searched (must stay below [`DEPTH`]).
pub const MAX_MATCH: usize = 160;
/// Bytes per suffix array entry (positions below 2^40).
pub const ENTRY: usize = 5;
/// Most runs kept per question (one bit each in the window masks).
pub const MAX_STRINGS: usize = 16;
/// Alignment of the container blocks.
pub const ALIGN: u64 = 4096;
const MAGIC: &[u8; 8] = b"BYTEMEM1";
/// Marks a pin key that ends where the question ends (0xFF never occurs in UTF-8).
const END: u8 = 0xFF;
const MODULE: &str = "byte_memory";

// ───────────────────────── bytes and words ─────────────────────────

/// A byte that belongs to a word: ASCII letter or digit, or any non-ASCII byte.
#[inline]
pub fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80
}

/// Whether a word starts at `i`: a word byte that is not a UTF-8 continuation,
/// first in the text or after a byte that is not part of a word.
#[inline]
pub fn word_start(t: &[u8], i: usize) -> bool {
    let c = t[i];
    is_word(c) && !(0x80..0xC0).contains(&c) && (i == 0 || !is_word(t[i - 1]))
}

/// Words that never make a run informative on their own (compared in lower case).
pub(crate) const STOP: &[&str] = &[
    "a", "à", "ao", "aos", "as", "às", "o", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das", "dum", "duma",
    "em", "no", "na", "nos", "nas", "num", "numa", "por", "pelo", "pela", "pelos", "pelas", "para", "pra", "com", "sem",
    "sob", "sobre", "entre", "até", "e", "ou", "mas", "nem", "que", "quê", "se", "é", "são", "foi", "era", "ser", "está",
    "estão", "estar", "ter", "tem", "têm", "há", "como", "qual", "quais", "quem", "quando", "onde", "porque", "porquê",
    "quanto", "quantos", "quantas", "quanta", "me", "te", "lhe", "lhes", "vos", "eu", "tu", "ele", "ela", "eles", "elas",
    "você", "vocês", "meu", "minha", "meus", "minhas", "seu", "sua", "seus", "suas", "isso", "isto", "aquilo", "esse",
    "essa", "esses", "essas", "este", "esta", "estes", "estas", "mais", "menos", "muito", "muita", "muitos", "muitas",
    "já", "não", "sim", "também", "só", "faz", "fazer", "pode", "podem", "posso", "vai", "cada", "todo", "toda", "todos",
    "todas", "tal", "algum", "alguma", "alguns", "algumas", "seja", "sejam", "ser", "sendo", "sido", "tão", "bem",
    "então", "assim", "aqui", "ali", "lá", "agora", "ainda", "depois", "antes", "sempre", "nunca", "outro", "outra",
    "outros", "outras", "mesmo", "mesma", "qualquer", "existe", "existem", "significa", "diz", "dizer", "chama", "chamado",
    "explique", "explica", "fale", "conte", "diga", "cite", "dê", "você", "tu", "the", "of", "and",
];

pub(crate) fn is_stop(word: &[u8]) -> bool {
    let w = String::from_utf8_lossy(word).to_lowercase();
    w.chars().count() < 2 && !w.chars().all(|c| c.is_ascii_digit()) || STOP.contains(&w.as_str())
}

/// Ends of the words of `t[from..to]`: (start, end) pairs.
fn words(t: &[u8], from: usize, to: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = from;
    while i < to {
        if word_start(t, i) {
            let mut e = i + 1;
            while e < to && is_word(t[e]) { e += 1 }
            out.push((i, e));
            i = e;
        } else {
            i += 1;
        }
    }
    out
}

// ───────────────────────── container ─────────────────────────

/// A read-only memory map of the first `len` bytes of a file.
pub struct Mapped {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only and lives as long as the value.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    /// Map the first `len` bytes of `path` (0 = the whole file) for reading.
    pub fn open(path: &Path, len: usize) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(path)?;
        let len = if len == 0 { f.metadata()?.len() as usize } else { len };
        if len == 0 { return Err(io::Error::new(io::ErrorKind::InvalidData, "empty file")) }
        // SAFETY: plain read-only private mapping of an open file.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
        if p == libc::MAP_FAILED { return Err(io::Error::last_os_error()) }
        // SAFETY: `p` maps `len` bytes.
        unsafe { libc::madvise(p, len, libc::MADV_RANDOM) };
        Ok(Self { ptr: p as *const u8, len })
    }

    /// The mapped bytes.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: unmapping exactly what `open` mapped.
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

/// One block of the container: tag, start in the file, length in bytes.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    /// Eight-byte name.
    pub tag: [u8; 8],
    /// Offset of the payload in the file (a multiple of [`ALIGN`]).
    pub offset: u64,
    /// Payload length in bytes.
    pub len: u64,
}

fn align(x: u64) -> u64 { x.div_ceil(ALIGN) * ALIGN }

/// Write a block header and its payload, padded so the payload starts aligned.
/// Header: tag (8 bytes) + length (u64 LE), at an aligned offset; payload at the next aligned offset.
fn write_block_header(f: &mut std::fs::File, tag: &[u8; 8], len: u64) -> io::Result<u64> {
    let at = align(f.stream_position()?);
    f.seek(SeekFrom::Start(at))?;
    f.write_all(tag)?;
    f.write_all(&len.to_le_bytes())?;
    let payload = at + ALIGN;
    f.seek(SeekFrom::Start(payload))?;
    Ok(payload)
}

fn read_blocks(path: &Path) -> io::Result<Vec<Block>> {
    let mut f = std::fs::File::open(path)?;
    let size = f.metadata()?.len();
    let mut head = [0u8; 16];
    f.read_exact(&mut head)?;
    if &head[..8] != MAGIC { return Err(io::Error::new(io::ErrorKind::InvalidData, "not a byte memory container")) }
    let mut out = Vec::new();
    let mut at = ALIGN;
    while at + 16 <= size {
        f.seek(SeekFrom::Start(at))?;
        f.read_exact(&mut head)?;
        let tag: [u8; 8] = head[..8].try_into().unwrap();
        let len = u64::from_le_bytes(head[8..].try_into().unwrap());
        // The payload must lie inside the file (an empty one may start past its end).
        let offset = at + ALIGN;
        if len > 0 && (offset > size || len > size - offset) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("block {} of {len} bytes at {offset} runs past the end ({size})", String::from_utf8_lossy(&tag))));
        }
        out.push(Block { tag, offset, len });
        at = align(offset + len);
    }
    Ok(out)
}

// ───────────────────────── building ─────────────────────────

#[derive(Clone, Copy, Default)]
struct Entry { key: u64, pos: u64 }

struct SyncPtr(*mut Entry);
// SAFETY: threads write disjoint index ranges (prefix sums of their own counts).
unsafe impl Sync for SyncPtr {}
unsafe impl Send for SyncPtr {}

fn key_at(t: &[u8], p: usize) -> u64 {
    let mut k = 0u64;
    for j in 0..8 { k = k << 8 | t.get(p + j).copied().unwrap_or(0) as u64 }
    k
}

/// Order of two suffixes by their first [`DEPTH`] bytes (a suffix that ends first is smaller).
#[inline]
pub fn cmp_suffix(t: &[u8], a: usize, b: usize) -> std::cmp::Ordering {
    let n = t.len();
    t[a..(a + DEPTH).min(n)].cmp(&t[b..(b + DEPTH).min(n)])
}

#[inline]
fn cmp_entry(t: &[u8], a: &Entry, b: &Entry) -> std::cmp::Ordering {
    let n = t.len() as u64;
    let o = if a.pos + 8 <= n && b.pos + 8 <= n {
        a.key.cmp(&b.key).then_with(|| {
            let (x, y) = (a.pos as usize + 8, b.pos as usize + 8);
            let (ex, ey) = ((a.pos as usize + DEPTH).min(t.len()), (b.pos as usize + DEPTH).min(t.len()));
            t[x..ex].cmp(&t[y..ey])
        })
    } else {
        cmp_suffix(t, a.pos as usize, b.pos as usize)
    };
    o.then(a.pos.cmp(&b.pos))
}

fn par_sort(v: &mut [Entry], threads: usize, t: &[u8]) {
    if threads <= 1 || v.len() < 1 << 16 {
        v.sort_unstable_by(|a, b| cmp_entry(t, a, b));
        return;
    }
    let mid = v.len() / 2;
    {
        let (l, r) = v.split_at_mut(mid);
        std::thread::scope(|s| {
            s.spawn(|| par_sort(l, threads / 2, t));
            par_sort(r, threads - threads / 2, t);
        });
    }
    let mut tmp = Vec::with_capacity(v.len());
    let (mut i, mut j) = (0, mid);
    while i < mid && j < v.len() {
        if cmp_entry(t, &v[j], &v[i]).is_lt() { tmp.push(v[j]); j += 1 } else { tmp.push(v[i]); i += 1 }
    }
    tmp.extend_from_slice(&v[i..mid]);
    tmp.extend_from_slice(&v[j..]);
    v.copy_from_slice(&tmp);
}

/// Positions of `t` where a word starts, in suffix order (ties by position). Uses `threads` threads.
pub fn sorted_starts(t: &[u8], threads: usize, log: &dyn Fn(&str)) -> Vec<u64> {
    let n = t.len();
    let parts = threads * 8;
    let bound = |k: usize| n * k / parts;
    let bucket = |p: usize| (t[p] as usize) << 8 | t.get(p + 1).copied().unwrap_or(0) as usize;
    let next = AtomicUsize::new(0);
    let counts: Vec<Mutex<Vec<u64>>> = (0..parts).map(|_| Mutex::new(Vec::new())).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= parts { break }
                let mut c = vec![0u64; 65536];
                for p in bound(k)..bound(k + 1) { if word_start(t, p) { c[bucket(p)] += 1 } }
                *counts[k].lock().unwrap() = c;
            });
        }
    });
    let counts: Vec<Vec<u64>> = counts.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut starts = vec![0u64; 65537];
    for b in 0..65536 { starts[b + 1] = starts[b] + counts.iter().map(|c| c[b]).sum::<u64>() }
    let m = starts[65536] as usize;
    log(&format!("{m} word starts in {n} bytes ({:.2} bytes per start)", n as f64 / m.max(1) as f64));
    let mut offsets = vec![vec![0u64; 65536]; parts];
    for b in 0..65536 {
        let mut o = starts[b];
        for k in 0..parts { offsets[k][b] = o; o += counts[k][b]; }
    }
    drop(counts);
    let mut all = vec![Entry::default(); m];
    let base = SyncPtr(all.as_mut_ptr());
    let next = AtomicUsize::new(0);
    let offsets: Vec<Mutex<Vec<u64>>> = offsets.into_iter().map(Mutex::new).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= parts { break }
                let mut o = offsets[k].lock().unwrap();
                let base = &base;
                for p in bound(k)..bound(k + 1) {
                    if word_start(t, p) {
                        let b = bucket(p);
                        // SAFETY: slot o[b] belongs to part k only and is below m.
                        unsafe { *base.0.add(o[b] as usize) = Entry { key: key_at(t, p), pos: p as u64 } };
                        o[b] += 1;
                    }
                }
            });
        }
    });
    log("filled; sorting buckets");
    let mut slices: Vec<&mut [Entry]> = Vec::with_capacity(65536);
    let mut rest: &mut [Entry] = &mut all;
    for b in 0..65536 {
        let (h, r) = rest.split_at_mut((starts[b + 1] - starts[b]) as usize);
        if !h.is_empty() { slices.push(h) }
        rest = r;
    }
    slices.sort_by_key(|s| std::cmp::Reverse(s.len()));
    let big = (m / (threads * 2)).max(1 << 20);
    let split = slices.iter().position(|s| s.len() < big).unwrap_or(slices.len());
    let small: Vec<&mut [Entry]> = slices.split_off(split);
    for s in slices.iter_mut() { par_sort(s, threads, t) }
    let queue = Mutex::new(small.into_iter());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let Some(v) = queue.lock().unwrap().next() else { break };
                v.sort_unstable_by(|a, b| cmp_entry(t, a, b));
            });
        }
    });
    all.into_iter().map(|e| e.pos).collect()
}

/// Build the container at `out` from the text file `text`: INFO, TEXT, SARR and an empty PINS.
/// Returns the number of suffix array entries.
pub fn build(text: &Path, out: &Path, threads: usize, log: &dyn Fn(&str)) -> io::Result<u64> {
    let src = Mapped::open(text, 0)?;
    let t = src.bytes();
    assert!((t.len() as u64) < 1 << 40, "positions must fit in 5 bytes");
    // SAFETY: hint only.
    unsafe { libc::madvise(src.ptr as *mut libc::c_void, src.len, libc::MADV_SEQUENTIAL) };
    let sa = sorted_starts(t, threads, log);
    log("sorted; writing");
    let mut f = std::fs::File::create(out)?;
    f.write_all(MAGIC)?;
    f.write_all(&0u64.to_le_bytes())?;
    let info = format!("text_bytes {}\nentries {}\ndepth {DEPTH}\nentry_bytes {ENTRY}\npositions word starts\nsource {}\n", t.len(), sa.len(), text.display());
    write_block_header(&mut f, b"INFO\0\0\0\0", info.len() as u64)?;
    f.write_all(info.as_bytes())?;
    write_block_header(&mut f, b"TEXT\0\0\0\0", t.len() as u64)?;
    for c in t.chunks(1 << 26) { f.write_all(c)? }
    write_block_header(&mut f, b"SARR\0\0\0\0", sa.len() as u64 * ENTRY as u64)?;
    let mut buf = Vec::with_capacity(ENTRY << 20);
    for c in sa.chunks(1 << 20) {
        buf.clear();
        for &p in c { buf.extend_from_slice(&p.to_le_bytes()[..ENTRY]) }
        f.write_all(&buf)?;
    }
    write_block_header(&mut f, b"PINS\0\0\0\0", 0)?;
    f.flush()?;
    Ok(sa.len() as u64)
}

// ───────────────────────── the index ─────────────────────────

/// An opened container: text and suffix array, memory-mapped.
pub struct Index {
    map: Mapped,
    path: PathBuf,
    text: (usize, usize),
    sa: (usize, usize),
    pins_header: u64,
    /// Suffix array entries (word starts in the text).
    pub count: usize,
    /// The INFO block.
    pub info: String,
}

impl Index {
    /// Open a container (the PINS block is not mapped: it may be rewritten).
    pub fn open(path: &Path) -> io::Result<Self> {
        let blocks = read_blocks(path)?;
        let find = |tag: &[u8; 8]| blocks.iter().find(|b| &b.tag == tag).copied().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("no block {}", String::from_utf8_lossy(tag))));
        let (i, t, s, p) = (find(b"INFO\0\0\0\0")?, find(b"TEXT\0\0\0\0")?, find(b"SARR\0\0\0\0")?, find(b"PINS\0\0\0\0")?);
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        // Layout written by `build`: INFO, TEXT, SARR inside the mapped prefix; PINS last, since
        // `save_pins` cuts the file at its header.
        let end = s.offset + s.len;
        if i.offset + i.len > end || t.offset + t.len > end { return Err(bad("INFO or TEXT after the suffix array".into())) }
        if s.len % ENTRY as u64 != 0 { return Err(bad(format!("suffix array of {} bytes is not a whole number of entries", s.len))) }
        if t.len >= 1 << 40 { return Err(bad(format!("text of {} bytes: positions do not fit in {ENTRY} bytes", t.len))) }
        if p.offset < end + ALIGN || blocks.last().is_some_and(|b| b.tag != p.tag) { return Err(bad("PINS is not the last block".into())) }
        if end == 0 { return Err(bad("empty container".into())) }
        let map = Mapped::open(path, end as usize)?;
        let info = String::from_utf8_lossy(&map.bytes()[i.offset as usize..(i.offset + i.len) as usize]).into_owned();
        Ok(Self { map, path: path.to_path_buf(), text: (t.offset as usize, t.len as usize), sa: (s.offset as usize, s.len as usize),
            pins_header: p.offset - ALIGN, count: s.len as usize / ENTRY, info })
    }

    /// The text.
    pub fn text(&self) -> &[u8] { &self.map.bytes()[self.text.0..self.text.0 + self.text.1] }

    /// The suffix array bytes (5 per entry).
    pub fn sa_bytes(&self) -> &[u8] { &self.map.bytes()[self.sa.0..self.sa.0 + self.sa.1] }

    /// Position of suffix array entry `i`.
    #[inline]
    pub fn at(&self, i: usize) -> usize {
        let s = &self.sa_bytes()[i * ENTRY..i * ENTRY + ENTRY];
        let mut b = [0u8; 8];
        b[..ENTRY].copy_from_slice(s);
        u64::from_le_bytes(b) as usize
    }

    /// Read the pin board saved in the container.
    pub fn load_pins(&self) -> io::Result<Pins> {
        let mut f = std::fs::File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.pins_header + 8))?;
        let mut l = [0u8; 8];
        f.read_exact(&mut l)?;
        let len = u64::from_le_bytes(l);
        let room = f.metadata()?.len().saturating_sub(self.pins_header + ALIGN);
        if len > room { return Err(io::Error::new(io::ErrorKind::InvalidData, format!("pin board of {len} bytes, {room} in the file"))) }
        let mut buf = vec![0u8; len as usize];
        f.seek(SeekFrom::Start(self.pins_header + ALIGN))?;
        f.read_exact(&mut buf)?;
        Pins::decode(&buf).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "damaged pin board"))
    }

    /// Replace the pin board saved in the container (the last block of the file).
    pub fn save_pins(&self, pins: &Pins) -> io::Result<()> {
        let data = pins.encode();
        let mut f = std::fs::OpenOptions::new().write(true).open(&self.path)?;
        f.set_len(self.pins_header)?;
        f.seek(SeekFrom::Start(self.pins_header))?;
        write_block_header(&mut f, b"PINS\0\0\0\0", data.len() as u64)?;
        f.write_all(&data)
    }
}

// ───────────────────────── search primitives (host reference) ─────────────────────────

/// Result of searching from one word start of a question.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Probe {
    /// Bytes matched before the search failed, hit the question end or [`MAX_MATCH`].
    pub raw: u32,
    /// Suffix array range and length of the first whole word (len 0: not found).
    pub word: (u64, u64, u32),
    /// Range and length of the longest match that ends at a word end (len 0: none).
    pub run: (u64, u64, u32),
}

/// Window found around one mention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bound {
    /// First byte.
    pub a: u64,
    /// One past the last byte.
    pub b: u64,
    /// Hash of the window's words in lower case (duplicates across the web share it).
    pub hash: u64,
}

/// Byte `p` of `t`, or -1 past the end (the sentinel that sorts before every byte).
#[inline]
pub fn byte_at(t: &[u8], p: usize) -> i32 { if p < t.len() { t[p] as i32 } else { -1 } }

/// Narrow the suffix range `lo..hi` (all sharing `d` bytes) to the suffixes whose byte `d` is `c`.
pub fn narrow(ix: &Index, lo: usize, hi: usize, d: usize, c: u8) -> (usize, usize) {
    let t = ix.text();
    let c = c as i32;
    let (mut a, mut b) = (lo, hi);
    while a < b { let m = (a + b) / 2; if byte_at(t, ix.at(m) + d) < c { a = m + 1 } else { b = m } }
    let first = a;
    let mut b = hi;
    while a < b { let m = (a + b) / 2; if byte_at(t, ix.at(m) + d) <= c { a = m + 1 } else { b = m } }
    (first, a)
}

/// Search from `q[i..]` (host reference of the `bm_probe` kernel).
pub fn probe(ix: &Index, q: &[u8], i: usize) -> Probe {
    let (mut lo, mut hi, mut l) = (0usize, ix.count, 0usize);
    let mut p = Probe::default();
    while l < MAX_MATCH && i + l < q.len() {
        let (a, b) = narrow(ix, lo, hi, l, q[i + l]);
        if a >= b { break }
        (lo, hi) = (a, b);
        l += 1;
        if is_word(q[i + l - 1]) && (i + l == q.len() || !is_word(q[i + l])) {
            p.run = (lo as u64, hi as u64, l as u32);
            if p.word.2 == 0 { p.word = p.run }
        }
    }
    p.raw = l as u32;
    p
}

fn fnv(h: u64, c: u8) -> u64 { (h ^ c as u64).wrapping_mul(0x100000001b3) }

/// Window around a mention at `pos` of `len` bytes (host reference of `bm_bounds`).
pub fn bound(t: &[u8], pos: usize, len: usize, half: usize) -> Bound {
    let n = t.len();
    let (la, lb) = (pos.saturating_sub(half), (pos + len + half).min(n));
    let (mut doc, mut sent) = (None, None);
    let mut j = pos;
    while j > la {
        j -= 1;
        let c = t[j];
        if c == b'\n' {
            if j > 0 && t[j - 1] == b'\n' { doc = Some(j + 1); break }
            sent = Some(j + 1);
        } else if matches!(c, b'.' | b'!' | b'?') && j + 1 < pos && t[j + 1] == b' ' {
            sent = Some(j + 2);
        }
    }
    let a = match (doc, sent) {
        (Some(x), _) | (None, Some(x)) => x,
        _ if la == 0 => 0,
        _ => { let mut k = la; while k < pos && !word_start(t, k) { k += 1 } k }
    };
    let (mut doc, mut sent) = (None, None);
    let mut j = pos + len;
    while j < lb {
        let c = t[j];
        if c == b'\n' {
            if j + 1 < n && t[j + 1] == b'\n' { doc = Some(j); break }
            sent = Some(j);
        } else if matches!(c, b'.' | b'!' | b'?') && (j + 1 == n || t[j + 1] == b' ' || t[j + 1] == b'\n') {
            sent = Some(j + 1);
        }
        j += 1;
    }
    let b = match (doc, sent) {
        (Some(x), _) | (None, Some(x)) => x,
        _ if lb == n => n,
        _ => { let mut k = lb; while k > pos + len && t[k] != b' ' { k -= 1 } k }
    };
    let mut h = 0xcbf29ce484222325u64;
    let (mut gap, mut any) = (false, false);
    for &c in &t[a..b] {
        if is_word(c) {
            if gap && any { h = fnv(h, b' ') }
            h = fnv(h, c.to_ascii_lowercase());
            gap = false; any = true;
        } else { gap = true }
    }
    Bound { a: a as u64, b: b as u64, hash: h }
}

/// Which of `runs` occur in `w` (bit k = run k) and the span from the first to the last first occurrence.
pub fn mask(w: &[u8], runs: &[&[u8]]) -> (u32, u32) {
    let (mut m, mut first, mut last) = (0u32, usize::MAX, 0usize);
    for (k, s) in runs.iter().enumerate() {
        if s.is_empty() || s.len() > w.len() { continue }
        if let Some(x) = (0..=w.len() - s.len()).find(|&x| w[x] == s[0] && &w[x..x + s.len()] == *s) {
            m |= 1 << k;
            first = first.min(x);
            last = last.max(x + s.len());
        }
    }
    (m, if m == 0 { 0 } else { (last - first) as u32 })
}

// ───────────────────────── engines ─────────────────────────

/// One window to score: bytes `a..b`, against the runs of question `q`.
#[derive(Clone, Copy, Debug)]
pub struct MaskJob {
    /// First byte of the window in the bank text.
    pub a: u64,
    /// One past the last byte of the window.
    pub b: u64,
    /// Index of the question whose runs score the window.
    pub q: u32,
}

/// The searching half of the memory: host reference or GPU.
pub trait Engine {
    /// Search each (question, word start).
    fn probes(&mut self, qs: &[Vec<u8>], jobs: &[(u32, u32)]) -> Vec<Probe>;
    /// Windows around suffix array entries `idx` with mention lengths `len`.
    fn bounds(&mut self, idx: &[u64], len: &[u32], half: usize) -> Vec<Bound>;
    /// Run masks and spans of windows; `runs[q]` are the runs of question q.
    fn masks(&mut self, jobs: &[MaskJob], runs: &[Vec<Vec<u8>>]) -> Vec<(u32, u32)>;
    /// The bytes of a window.
    fn fetch(&mut self, a: u64, b: u64) -> Vec<u8>;
}

pub(crate) fn par_map<T: Send + Default + Clone>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); n];
    let chunk = n.div_ceil(threads.max(1) * 8).max(1);
    let next = AtomicUsize::new(0);
    let parts: Vec<Mutex<&mut [T]>> = out.chunks_mut(chunk).map(Mutex::new).collect();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= parts.len() { break }
                let mut p = parts[k].lock().unwrap();
                for (j, v) in p.iter_mut().enumerate() { *v = f(k * chunk + j) }
            });
        }
    });
    out
}

/// Search on the memory-mapped container, on CPU threads (the reference).
pub struct HostEngine<'a> {
    /// The container.
    pub ix: &'a Index,
    /// Threads used.
    pub threads: usize,
}

impl Engine for HostEngine<'_> {
    fn probes(&mut self, qs: &[Vec<u8>], jobs: &[(u32, u32)]) -> Vec<Probe> {
        par_map(jobs.len(), self.threads, |k| probe(self.ix, &qs[jobs[k].0 as usize], jobs[k].1 as usize))
    }
    fn bounds(&mut self, idx: &[u64], len: &[u32], half: usize) -> Vec<Bound> {
        par_map(idx.len(), self.threads, |k| bound(self.ix.text(), self.ix.at(idx[k] as usize), len[k] as usize, half))
    }
    fn masks(&mut self, jobs: &[MaskJob], runs: &[Vec<Vec<u8>>]) -> Vec<(u32, u32)> {
        par_map(jobs.len(), self.threads, |k| {
            let j = jobs[k];
            let r: Vec<&[u8]> = runs[j.q as usize].iter().map(|v| v.as_slice()).collect();
            mask(&self.ix.text()[j.a as usize..j.b as usize], &r)
        })
    }
    fn fetch(&mut self, a: u64, b: u64) -> Vec<u8> { self.ix.text()[a as usize..b as usize].to_vec() }
}

fn launch(name: &'static str, n: usize, a: &mut Args, gpu: &mut GpuContext) {
    let blocks = n.div_ceil(256).max(1) as u32;
    // SAFETY: arguments follow the kernel signature (checked at launch) and buffers are sized by the caller.
    unsafe { gpu.launch_module_kernel(MODULE, name, blocks, 256, 0, a) }.unwrap_or_else(|e| panic!("{name}: {e}"));
}

/// Device buffer freed on drop.
struct Dev(GpuPtr);
impl Dev {
    fn new(bytes: usize) -> Self {
        // SAFETY: plain allocation, freed in drop.
        Self(GpuPtr(unsafe { iara_hip::memory::hip_malloc::<u8>(bytes.max(8)) }.expect("hipMalloc") as *mut std::ffi::c_void))
    }
    fn from<T: Copy>(v: &[T]) -> Self {
        let d = Self::new(std::mem::size_of_val(v));
        // SAFETY: `d` holds at least `v` bytes.
        if !v.is_empty() { unsafe { iara_hip::memory::hip_h2d(d.0.0 as *mut T, v) }.expect("h2d") }
        d
    }
    fn read<T: Copy + Default>(&self, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        // SAFETY: the buffer holds at least `n` values of T.
        if n > 0 { unsafe { iara_hip::memory::hip_d2h(&mut v, self.0.0 as *const T) }.expect("d2h") }
        v
    }
    fn p<T>(&self) -> *const T { self.0.0 as *const T }
    fn m<T>(&self) -> *mut T { self.0.0 as *mut T }
}
impl Drop for Dev {
    fn drop(&mut self) {
        // SAFETY: allocated by `new`.
        unsafe { iara_hip::memory::hip_free(self.0.0 as *mut u8) }.ok();
    }
}

/// Search with the text and the suffix array in VRAM; one GPU thread per search, per window.
pub struct GpuEngine<'g> {
    gpu: &'g mut GpuContext,
    text: Dev,
    sa: Dev,
    meta: Dev,
    /// Seconds spent copying the two blocks to VRAM.
    pub load_seconds: f64,
    /// Bytes held in VRAM.
    pub vram_bytes: u64,
}

impl<'g> GpuEngine<'g> {
    /// Copy the TEXT and SARR blocks of `ix` to VRAM (one copy each, straight from the mapped file, in 1 GiB pieces).
    pub fn load(ix: &Index, gpu: &'g mut GpuContext) -> Self {
        let t0 = std::time::Instant::now();
        let up = |src: &[u8]| {
            let d = Dev::new(src.len());
            for (k, c) in src.chunks(1 << 30).enumerate() {
                // SAFETY: `d` holds `src.len()` bytes; piece k starts at k GiB.
                unsafe { iara_hip::memory::hip_h2d((d.0.0 as *mut u8).add(k << 30), c) }.expect("h2d");
            }
            d
        };
        let (text, sa) = (up(ix.text()), up(ix.sa_bytes()));
        let meta = Dev::from(&[ix.text().len() as u64, ix.count as u64]);
        gpu.synchronize().expect("sync");
        let vram_bytes = (ix.text().len() + ix.sa_bytes().len()) as u64;
        Self { gpu, text, sa, meta, load_seconds: t0.elapsed().as_secs_f64(), vram_bytes }
    }
}

impl Engine for GpuEngine<'_> {
    fn probes(&mut self, qs: &[Vec<u8>], jobs: &[(u32, u32)]) -> Vec<Probe> {
        if jobs.is_empty() { return Vec::new() }
        let mut bytes = Vec::new();
        let mut off = Vec::with_capacity(qs.len());
        for q in qs { off.push(bytes.len() as u32); bytes.extend_from_slice(q); }
        let qo: Vec<u32> = jobs.iter().map(|j| off[j.0 as usize]).collect();
        let ql: Vec<u32> = jobs.iter().map(|j| qs[j.0 as usize].len() as u32).collect();
        let at: Vec<u32> = jobs.iter().map(|j| j.1).collect();
        let (qb, qo, ql, at) = (Dev::from(&bytes), Dev::from(&qo), Dev::from(&ql), Dev::from(&at));
        let out = Dev::new(jobs.len() * 7 * 8);
        let mut a = Args::new().ptr(self.text.p::<u8>()).ptr(self.sa.p::<u8>()).ptr(self.meta.p::<u64>()).ptr(qb.p::<u8>())
            .ptr(qo.p::<u32>()).ptr(ql.p::<u32>()).ptr(at.p::<u32>()).ptr_mut(out.m::<u64>()).dim(jobs.len()).dim(MAX_MATCH);
        launch("bm_probe", jobs.len(), &mut a, self.gpu);
        let v: Vec<u64> = out.read(jobs.len() * 7);
        v.chunks(7).map(|c| Probe { raw: c[0] as u32, word: (c[1], c[2], c[3] as u32), run: (c[4], c[5], c[6] as u32) }).collect()
    }
    fn bounds(&mut self, idx: &[u64], len: &[u32], half: usize) -> Vec<Bound> {
        if idx.is_empty() { return Vec::new() }
        let (di, dl, out) = (Dev::from(idx), Dev::from(len), Dev::new(idx.len() * 3 * 8));
        let mut a = Args::new().ptr(self.text.p::<u8>()).ptr(self.sa.p::<u8>()).ptr(self.meta.p::<u64>()).ptr(di.p::<u64>())
            .ptr(dl.p::<u32>()).ptr_mut(out.m::<u64>()).dim(idx.len()).dim(half);
        launch("bm_bounds", idx.len(), &mut a, self.gpu);
        let v: Vec<u64> = out.read(idx.len() * 3);
        v.chunks(3).map(|c| Bound { a: c[0], b: c[1], hash: c[2] }).collect()
    }
    fn masks(&mut self, jobs: &[MaskJob], runs: &[Vec<Vec<u8>>]) -> Vec<(u32, u32)> {
        if jobs.is_empty() { return Vec::new() }
        let (mut first, mut off, mut len, mut bytes) = (vec![0u32], Vec::new(), Vec::new(), Vec::new());
        for r in runs {
            for s in r { off.push(bytes.len() as u32); len.push(s.len() as u32); bytes.extend_from_slice(s); }
            first.push(off.len() as u32);
        }
        let ab: Vec<u64> = jobs.iter().flat_map(|j| [j.a, j.b]).collect();
        let q: Vec<u32> = jobs.iter().map(|j| j.q).collect();
        let (dab, dq, df, doff, dlen, db) = (Dev::from(&ab), Dev::from(&q), Dev::from(&first), Dev::from(&off), Dev::from(&len), Dev::from(&bytes));
        let out = Dev::new(jobs.len() * 2 * 4);
        let mut a = Args::new().ptr(self.text.p::<u8>()).ptr(dab.p::<u64>()).ptr(dq.p::<u32>()).ptr(df.p::<u32>()).ptr(doff.p::<u32>())
            .ptr(dlen.p::<u32>()).ptr(db.p::<u8>()).ptr_mut(out.m::<u32>()).dim(jobs.len());
        launch("bm_mask", jobs.len(), &mut a, self.gpu);
        let v: Vec<u32> = out.read(jobs.len() * 2);
        v.chunks(2).map(|c| (c[0], c[1])).collect()
    }
    fn fetch(&mut self, a: u64, b: u64) -> Vec<u8> {
        let mut v = vec![0u8; (b - a) as usize];
        // SAFETY: a..b lies inside the text buffer.
        if !v.is_empty() { unsafe { iara_hip::memory::hip_d2h(&mut v, self.text.p::<u8>().add(a as usize)) }.expect("d2h") }
        v
    }
}

// ───────────────────────── pin board ─────────────────────────

/// Windows already found for one run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunPin {
    /// Matches of the run in the text.
    pub count: u64,
    /// The windows of its sampled mentions, in sampling order.
    pub windows: Vec<Bound>,
}

/// The pin board: searches and windows already done, reused by later questions.
#[derive(Clone, Debug, Default)]
pub struct Pins {
    /// Key: question bytes from a word start up to and including the byte where the
    /// search stopped (or [`END`] when it stopped at the end of the question).
    pub probes: HashMap<Vec<u8>, Probe>,
    /// Key: half, cap and the run bytes.
    pub runs: HashMap<Vec<u8>, RunPin>,
}

fn run_key(s: &Settings, run: &[u8]) -> Vec<u8> {
    let mut k = (s.half as u32).to_le_bytes().to_vec();
    k.extend_from_slice(&(s.cap as u32).to_le_bytes());
    k.extend_from_slice(run);
    k
}

impl Pins {
    fn probe_key(q: &[u8], i: usize, p: &Probe) -> Vec<u8> {
        let e = i + p.raw as usize;
        if e == q.len() { let mut k = q[i..].to_vec(); k.push(END); k }
        else if p.raw as usize == MAX_MATCH { q[i..e].to_vec() }
        else { q[i..e + 1].to_vec() }
    }

    /// A saved search that is valid for `q[i..]`, if any.
    pub fn find(&self, q: &[u8], i: usize) -> Option<Probe> {
        if self.probes.is_empty() { return None }
        let mut k = Vec::with_capacity(MAX_MATCH + 2);
        for l in 1..=(q.len() - i).min(MAX_MATCH + 1) {
            k.clear();
            k.extend_from_slice(&q[i..i + l]);
            if let Some(p) = self.probes.get(&k) {
                let r = p.raw as usize;
                if r + 1 == l || (r == MAX_MATCH && l == r) { return Some(*p) }
            }
        }
        k.clear();
        k.extend_from_slice(&q[i..]);
        k.push(END);
        self.probes.get(&k).copied()
    }

    fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let mut keys: Vec<&Vec<u8>> = self.probes.keys().collect();
        keys.sort();
        o.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for k in keys {
            let p = &self.probes[k];
            o.extend_from_slice(&(k.len() as u32).to_le_bytes());
            o.extend_from_slice(k);
            for v in [p.raw as u64, p.word.0, p.word.1, p.word.2 as u64, p.run.0, p.run.1, p.run.2 as u64] { o.extend_from_slice(&v.to_le_bytes()) }
        }
        let mut keys: Vec<&Vec<u8>> = self.runs.keys().collect();
        keys.sort();
        o.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for k in keys {
            let r = &self.runs[k];
            o.extend_from_slice(&(k.len() as u32).to_le_bytes());
            o.extend_from_slice(k);
            o.extend_from_slice(&r.count.to_le_bytes());
            o.extend_from_slice(&(r.windows.len() as u32).to_le_bytes());
            for w in &r.windows { for v in [w.a, w.b, w.hash] { o.extend_from_slice(&v.to_le_bytes()) } }
        }
        o
    }

    /// Inverse of [`Pins::encode`]; `None` for bytes it did not write (every length checked
    /// against what is left before it is used).
    fn decode(b: &[u8]) -> Option<Self> {
        let mut p = Self::default();
        if b.is_empty() { return Some(p) }
        let mut at = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> { let s = b.get(at..at.checked_add(n)?)?; at += n; Some(s) };
        let n = u64::from_le_bytes(take(8)?.try_into().ok()?);
        for _ in 0..n {
            let l = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
            let k = take(l)?.to_vec();
            let mut v = [0u64; 7];
            for x in &mut v { *x = u64::from_le_bytes(take(8)?.try_into().ok()?) }
            p.probes.insert(k, Probe { raw: v[0] as u32, word: (v[1], v[2], v[3] as u32), run: (v[4], v[5], v[6] as u32) });
        }
        let n = u64::from_le_bytes(take(8)?.try_into().ok()?);
        for _ in 0..n {
            let l = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
            let k = take(l)?.to_vec();
            let count = u64::from_le_bytes(take(8)?.try_into().ok()?);
            let w = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
            let mut windows = Vec::new();
            for _ in 0..w {
                let x = take(24)?;
                let r = |i: usize| u64::from_le_bytes(x[i..i + 8].try_into().unwrap());
                windows.push(Bound { a: r(0), b: r(8), hash: r(16) });
            }
            p.runs.insert(k, RunPin { count, windows });
        }
        (at == b.len()).then_some(p)
    }
}

// ───────────────────────── the search ─────────────────────────

/// Search settings.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Bytes read to each side of a mention.
    pub half: usize,
    /// Most mentions read per run.
    pub cap: usize,
    /// Bytes of passage.
    pub budget: usize,
    /// Best windows also returned as candidates (no budget), for a later choice (0: none).
    pub pool: usize,
}

impl Default for Settings {
    fn default() -> Self { Self { half: 300, cap: 200, budget: 1500, pool: 0 } }
}

/// One run of question bytes found in the text.
#[derive(Clone, Debug)]
pub struct Run {
    /// The bytes.
    pub bytes: Vec<u8>,
    /// Matches in the text.
    pub count: u64,
    /// Weight: sum over its content words of 1000 * ln(starts / word matches).
    pub weight: u64,
}

/// A window chosen for the passage.
#[derive(Clone, Debug)]
pub struct Chosen {
    /// Bytes of the text.
    pub a: u64,
    /// End.
    pub b: u64,
    /// Score (weights of the runs it holds, a little more when they are close).
    pub score: u64,
    /// Bit k: holds run k.
    pub mask: u32,
}

/// What was found for one question.
#[derive(Clone, Debug, Default)]
pub struct Recall {
    /// Runs searched, heaviest first.
    pub runs: Vec<Run>,
    /// Mentions read.
    pub mentions: usize,
    /// Windows chosen, best first.
    pub chosen: Vec<Chosen>,
    /// The passage: chosen windows, line breaks as spaces, one space between windows.
    pub passage: String,
    /// Up to `pool` best windows (no overlap, no duplicate text, no budget) and their text, best first.
    pub candidates: Vec<(Chosen, String)>,
}

/// Time spent per stage, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    /// Searches from word starts.
    pub probe: f64,
    /// Windows around the mentions.
    pub gather: f64,
    /// Run masks of the windows.
    pub score: f64,
    /// Choice and reading the chosen bytes.
    pub select: f64,
    /// Searches answered by the pin board.
    pub pinned_probes: usize,
    /// Searches done.
    pub probes: usize,
    /// Runs whose windows came from the pin board.
    pub pinned_runs: usize,
    /// Runs gathered.
    pub runs: usize,
}

/// Search every question; `pins` (if given) is read and filled.
pub fn recall_all(e: &mut dyn Engine, total: u64, qs: &[Vec<u8>], s: &Settings, mut pins: Option<&mut Pins>) -> (Vec<Recall>, Timing) {
    let mut tm = Timing::default();
    let t0 = std::time::Instant::now();
    // 1. Searches from every word start.
    let mut starts: Vec<Vec<usize>> = Vec::with_capacity(qs.len());
    let mut probes: Vec<Vec<Probe>> = Vec::with_capacity(qs.len());
    let mut todo = Vec::new();
    for (qi, q) in qs.iter().enumerate() {
        let st: Vec<usize> = (0..q.len()).filter(|&i| word_start(q, i)).collect();
        let mut ps = vec![Probe::default(); st.len()];
        for (k, &i) in st.iter().enumerate() {
            match pins.as_deref().and_then(|p| p.find(q, i)) {
                Some(p) => { ps[k] = p; tm.pinned_probes += 1 }
                None => todo.push((qi as u32, i as u32, k)),
            }
        }
        starts.push(st);
        probes.push(ps);
    }
    let jobs: Vec<(u32, u32)> = todo.iter().map(|t| (t.0, t.1)).collect();
    let found = e.probes(qs, &jobs);
    tm.probes = jobs.len();
    for (t, p) in todo.iter().zip(found) {
        probes[t.0 as usize][t.2] = p;
        if let Some(pins) = pins.as_deref_mut() { pins.probes.insert(Pins::probe_key(&qs[t.0 as usize], t.1 as usize, &p), p); }
    }
    tm.probe = t0.elapsed().as_secs_f64();

    // 2. Runs: longest matches that hold a content word, weighted by how rare their words are.
    let t1 = std::time::Instant::now();
    let mut runs: Vec<Vec<Run>> = Vec::with_capacity(qs.len());
    let mut ranges: Vec<Vec<(u64, u64)>> = Vec::with_capacity(qs.len());
    for (qi, q) in qs.iter().enumerate() {
        let idf: HashMap<usize, u64> = starts[qi].iter().zip(&probes[qi]).filter_map(|(&i, p)| {
            let (lo, hi, l) = p.word;
            (l > 0 && !is_stop(&q[i..i + l as usize])).then(|| (i, (1000.0 * ((total as f64 + 1.0) / (hi - lo + 1) as f64).ln()).round().max(0.0) as u64))
        }).collect();
        let mut seen = HashSet::new();
        let mut r: Vec<(Run, (u64, u64))> = Vec::new();
        for (&i, p) in starts[qi].iter().zip(&probes[qi]) {
            let (lo, hi, l) = p.run;
            if l == 0 { continue }
            let bytes = q[i..i + l as usize].to_vec();
            let weight: u64 = words(q, i, i + l as usize).iter().filter_map(|w| idf.get(&w.0)).sum();
            if weight == 0 || !seen.insert(bytes.clone()) { continue }
            r.push((Run { bytes, count: hi - lo, weight }, (lo, hi)));
        }
        r.sort_by(|a, b| b.0.weight.cmp(&a.0.weight).then_with(|| a.0.bytes.cmp(&b.0.bytes)));
        r.truncate(MAX_STRINGS);
        ranges.push(r.iter().map(|x| x.1).collect());
        runs.push(r.into_iter().map(|x| x.0).collect());
    }

    // 3. Windows around evenly spread mentions of every run (from the pin board when known).
    let mut wins: Vec<Vec<Vec<Bound>>> = runs.iter().map(|r| vec![Vec::new(); r.len()]).collect();
    let (mut idx, mut len, mut owner) = (Vec::new(), Vec::new(), Vec::new());
    for qi in 0..qs.len() {
        for (k, run) in runs[qi].iter().enumerate() {
            if let Some(p) = pins.as_deref().and_then(|p| p.runs.get(&run_key(s, &run.bytes))) {
                wins[qi][k] = p.windows.clone();
                tm.pinned_runs += 1;
                continue;
            }
            tm.runs += 1;
            let (lo, hi) = ranges[qi][k];
            let m = hi - lo;
            let take = m.min(s.cap as u64);
            for j in 0..take {
                idx.push(lo + (j as u128 * m as u128 / take as u128) as u64);
                len.push(run.bytes.len() as u32);
                owner.push((qi, k));
            }
        }
    }
    let b = e.bounds(&idx, &len, s.half);
    for (o, w) in owner.iter().zip(b) { wins[o.0][o.1].push(w) }
    if let Some(pins) = pins.as_deref_mut() {
        let mut done = HashSet::new();
        for &(qi, k) in &owner {
            if done.insert((qi, k)) {
                pins.runs.insert(run_key(s, &runs[qi][k].bytes), RunPin { count: runs[qi][k].count, windows: wins[qi][k].clone() });
            }
        }
    }
    tm.gather = t1.elapsed().as_secs_f64();

    // 4. Run masks of every window (distinct windows only).
    let t2 = std::time::Instant::now();
    let mut jobs = Vec::new();
    let mut per_q: Vec<Vec<Bound>> = Vec::with_capacity(qs.len());
    for (qi, w) in wins.iter().enumerate() {
        let mut seen = HashSet::new();
        let list: Vec<Bound> = w.iter().flatten().filter(|x| seen.insert((x.a, x.b))).copied().collect();
        for x in &list { jobs.push(MaskJob { a: x.a, b: x.b, q: qi as u32 }) }
        per_q.push(list);
    }
    let rb: Vec<Vec<Vec<u8>>> = runs.iter().map(|r| r.iter().map(|x| x.bytes.clone()).collect()).collect();
    let m = e.masks(&jobs, &rb);
    tm.score = t2.elapsed().as_secs_f64();

    // 5. Choice: best score first, no overlap, no duplicate text, up to the budget.
    let t3 = std::time::Instant::now();
    let mut out = Vec::with_capacity(qs.len());
    let mut at = 0;
    for qi in 0..qs.len() {
        let list = &per_q[qi];
        let mut c: Vec<(u64, Bound, u32)> = list.iter().enumerate().map(|(j, w)| {
            let (mk, span) = m[at + j];
            let sum: u64 = (0..runs[qi].len()).filter(|k| mk >> k & 1 == 1).map(|k| runs[qi][k].weight).sum();
            (sum * (3000 - span.min(600) as u64), *w, mk)
        }).collect();
        at += list.len();
        c.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.a.cmp(&y.1.a)).then(x.1.b.cmp(&y.1.b)));
        let clean = |e: &mut dyn Engine, a: u64, b: u64| {
            let v: Vec<u8> = e.fetch(a, b).into_iter().map(|c| if matches!(c, b'\n' | b'\r' | b'\t') { b' ' } else { c }).collect();
            String::from_utf8_lossy(&v).trim().to_string()
        };
        let mut candidates: Vec<(Chosen, String)> = Vec::new();
        let mut seen = HashSet::new();
        for &(score, w, mk) in &c {
            if candidates.len() >= s.pool || score == 0 { break }
            if seen.contains(&w.hash) || candidates.iter().any(|x| w.a < x.0.b && x.0.a < w.b) { continue }
            seen.insert(w.hash);
            candidates.push((Chosen { a: w.a, b: w.b, score, mask: mk }, clean(&mut *e, w.a, w.b)));
        }
        let (mut chosen, mut used, mut hashes) = (Vec::<Chosen>::new(), 0usize, HashSet::new());
        for (score, w, mk) in c {
            if score == 0 { break }
            let l = (w.b - w.a) as usize;
            if used + l > s.budget || hashes.contains(&w.hash) || chosen.iter().any(|x| w.a < x.b && x.a < w.b) { continue }
            hashes.insert(w.hash);
            used += l + 1;
            chosen.push(Chosen { a: w.a, b: w.b, score, mask: mk });
        }
        let parts: Vec<String> = chosen.iter().map(|x| clean(&mut *e, x.a, x.b)).collect();
        out.push(Recall { runs: std::mem::take(&mut runs[qi]), mentions: list.len(), chosen, passage: parts.join(" "), candidates });
    }
    tm.select = t3.elapsed().as_secs_f64();
    (out, tm)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(t: &[u8]) -> Vec<u64> {
        let mut v: Vec<u64> = (0..t.len()).filter(|&i| word_start(t, i)).map(|i| i as u64).collect();
        v.sort_by(|&a, &b| cmp_suffix(t, a as usize, b as usize).then(a.cmp(&b)));
        v
    }

    fn sample() -> Vec<u8> {
        let mut t = Vec::new();
        let mut x = 7u64;
        let words = ["bolo", "de", "cenoura", "gato", "é", "um", "animal", "farinha", "ovos", "açúcar", "mia", "o", "a", "forno"];
        for i in 0..20000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            t.extend_from_slice(words[(x >> 33) as usize % words.len()].as_bytes());
            t.push(if i % 97 == 96 { b'\n' } else if i % 13 == 12 { b'.' } else { b' ' });
            if i % 13 == 12 { t.push(b' ') }
            if i % 500 == 499 { t.extend_from_slice(b"\n\n") }
        }
        t
    }

    #[test]
    fn suffix_order_matches_brute_force() {
        let t = sample();
        assert_eq!(sorted_starts(&t, 4, &|_| {}), brute(&t));
        let t2 = b"ab ab ab a\n\nab".to_vec();
        assert_eq!(sorted_starts(&t2, 2, &|_| {}), brute(&t2));
    }

    #[test]
    fn container_round_trip_and_search() {
        let dir = std::env::var("IARA_TEST_DIR").map(PathBuf::from).unwrap_or_else(|_| crate::test_scratch());
        let (src, out) = (dir.join("bm-test.txt"), dir.join("bm-test.bmem"));
        let t = sample();
        std::fs::write(&src, &t).unwrap();
        build(&src, &out, 3, &|_| {}).unwrap();
        let ix = Index::open(&out).unwrap();
        assert_eq!(ix.text(), &t[..]);
        let q = b"Como se faz um bolo de cenoura?".to_vec();
        let i = 15;
        let p = probe(&ix, &q, i);
        // Brute force: entries whose text starts with the run.
        let run = &q[i..i + p.run.2 as usize];
        assert_eq!(run, b"bolo de cenoura");
        let n = (0..ix.count).filter(|&e| t[ix.at(e)..].starts_with(run)).count();
        assert_eq!(n as u64, p.run.1 - p.run.0);
        let mut e = HostEngine { ix: &ix, threads: 2 };
        let mut pins = Pins::default();
        let (r1, _) = recall_all(&mut e, ix.count as u64, &[q.clone()], &Settings::default(), Some(&mut pins));
        assert!(r1[0].passage.contains("bolo de cenoura"));
        ix.save_pins(&pins).unwrap();
        let ix2 = Index::open(&out).unwrap();
        let pins2 = ix2.load_pins().unwrap();
        assert_eq!(pins2.probes.len(), pins.probes.len());
        let mut pins2 = pins2;
        let mut e2 = HostEngine { ix: &ix2, threads: 2 };
        let (r2, tm) = recall_all(&mut e2, ix2.count as u64, &[q], &Settings::default(), Some(&mut pins2));
        assert_eq!(tm.probes, 0);
        assert_eq!(r1[0].passage, r2[0].passage);
        std::fs::remove_file(src).ok();
        std::fs::remove_file(out).ok();
    }

    // ── contracts (docs/CONTRACTS.md): the container reader returns errors on
    // any damaged file, never panics, never maps or allocates past the file; the suffix array
    // holds every word start once, in suffix order; a probe range is exactly the suffixes
    // starting with the matched bytes. Random cases from a fixed xorshift generator.

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
        fn below(&mut self, n: usize) -> usize { (self.next() % n.max(1) as u64) as usize }
    }

    fn test_dir() -> PathBuf {
        let d = std::env::var("IARA_TEST_DIR").map(PathBuf::from).unwrap_or_else(|_| crate::test_scratch()).join("bm-contracts");
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn random_text(r: &mut Rng, n: usize) -> Vec<u8> {
        let alphabet: &[u8] = [&b"ab "[..], &b"abc .\n"[..], &b"aaaab \n"[..], &b"xyz \xc3\xa7\n."[..]][r.below(4)];
        (0..n).map(|_| alphabet[r.below(alphabet.len())]).collect()
    }

    /// Open and read everything an opened container exposes; Err is fine, a panic is not.
    fn touch(path: &Path) -> Result<(), String> {
        let ix = Index::open(path).map_err(|e| e.to_string())?;
        let (t, n) = (ix.text().len(), ix.count);
        let mut acc = t as u64;
        for e in [0, n / 2, n.saturating_sub(1)] { if e < n { acc = acc.wrapping_add(ix.at(e) as u64) } }
        let _ = probe(&ix, b"ab a", 0);
        let _ = ix.load_pins();
        std::hint::black_box(acc);
        Ok(())
    }

    #[test]
    fn suffix_array_property() {
        let mut r = Rng(0x9e3779b97f4a7c15);
        for case in 0..1000 {
            let n = r.below(500);
            let t = random_text(&mut r, n);
            let threads = 1 + r.below(4);
            assert_eq!(sorted_starts(&t, threads, &|_| {}), brute(&t), "case {case}: {:?}", String::from_utf8_lossy(&t));
        }
    }

    #[test]
    fn probe_ranges_are_exact() {
        let dir = test_dir();
        let mut r = Rng(0x2545f4914f6cdd1d);
        for case in 0..150 {
            let n = 1 + r.below(3000);
            let t = random_text(&mut r, n);
            let (src, out) = (dir.join(format!("p{case}.txt")), dir.join(format!("p{case}.bmem")));
            std::fs::write(&src, &t).unwrap();
            build(&src, &out, 1 + r.below(3), &|_| {}).unwrap();
            let ix = Index::open(&out).unwrap();
            assert_eq!(ix.text(), &t[..]);
            let sa: Vec<usize> = (0..ix.count).map(|e| ix.at(e)).collect();
            assert_eq!(sa.iter().map(|&p| p as u64).collect::<Vec<_>>(), brute(&t), "case {case}");
            for _ in 0..20 {
                let q = if r.below(2) == 0 && n > 2 { let a = r.below(n); let l = 1 + r.below(12); t[a..(a + l).min(n)].to_vec() } else { let l = 1 + r.below(12); random_text(&mut r, l) };
                let i = r.below(q.len());
                let p = probe(&ix, &q, i);
                let m = p.raw as usize;
                let hits = sa.iter().filter(|&&s| t[s..].starts_with(&q[i..i + m])).count();
                if m > 0 { assert!(hits > 0, "case {case}: raw {m} with no hit") }
                if m < q.len() - i && m < MAX_MATCH {
                    assert!(!sa.iter().any(|&s| t[s..].starts_with(&q[i..i + m + 1])), "case {case}: stopped early");
                }
                if p.run.2 > 0 {
                    let run = &q[i..i + p.run.2 as usize];
                    let want = sa.iter().filter(|&&s| t[s..].starts_with(run)).count() as u64;
                    assert_eq!(p.run.1 - p.run.0, want, "case {case}: run range");
                    assert!((p.run.0..p.run.1).all(|e| t[sa[e as usize]..].starts_with(run)), "case {case}");
                }
            }
            std::fs::remove_file(src).ok();
            std::fs::remove_file(out).ok();
        }
    }

    #[test]
    fn hostile_containers() {
        let dir = test_dir();
        let mut r = Rng(0xd1b54a32d192ed03);
        let t = random_text(&mut r, 5000);
        let (src, good) = (dir.join("h.txt"), dir.join("h.bmem"));
        std::fs::write(&src, &t).unwrap();
        build(&src, &good, 2, &|_| {}).unwrap();
        Index::open(&good).unwrap().save_pins(&Pins::default()).unwrap();
        let image = std::fs::read(&good).unwrap();
        touch(&good).unwrap();
        let bad = dir.join("h-bad.bmem");
        let heads: Vec<usize> = (0..image.len()).step_by(ALIGN as usize).collect();
        let hostile = [0u64, 1, 4, 5, 4095, 4096, 1 << 32, 1 << 40, 1 << 62, u64::MAX - 4095, u64::MAX];
        let mut errors = 0;
        for case in 0..3000 {
            let mut img = image.clone();
            match r.below(4) {
                0 => img.truncate(r.below(image.len())),
                1 => { let h = heads[r.below(heads.len())]; let v = hostile[r.below(hostile.len())]; img[h + 8..h + 16].copy_from_slice(&v.to_le_bytes()) }
                2 => { for _ in 0..1 + r.below(8) { let i = r.below(img.len()); img[i] = r.next() as u8 } }
                _ => { let h = heads[r.below(heads.len())]; img[h..h + 8].copy_from_slice(&r.next().to_le_bytes()) }
            }
            std::fs::write(&bad, &img).unwrap();
            match std::panic::catch_unwind(|| touch(&bad)) {
                Ok(Err(_)) => errors += 1,
                Ok(Ok(())) => {}
                Err(_) => panic!("case {case}: the reader panicked"),
            }
        }
        assert!(errors > 300, "only {errors} damaged files refused");
        for f in [src, good, bad] { std::fs::remove_file(f).ok(); }
    }

    #[test]
    fn pin_board_round_trip_and_damage() {
        let mut r = Rng(0x94d049bb133111eb);
        for case in 0..2000 {
            let mut p = Pins::default();
            for _ in 0..r.below(6) {
                let l = r.below(20); let k = random_text(&mut r, l);
                p.probes.insert(k, Probe { raw: r.next() as u32, word: (r.next(), r.next(), r.next() as u32), run: (r.next(), r.next(), r.next() as u32) });
            }
            for _ in 0..r.below(6) {
                let l = r.below(20); let k = random_text(&mut r, l);
                let windows = (0..r.below(4)).map(|_| Bound { a: r.next(), b: r.next(), hash: r.next() }).collect();
                p.runs.insert(k, RunPin { count: r.next(), windows });
            }
            let e = p.encode();
            assert_eq!(Pins::decode(&e).map(|q| q.encode()), Some(e.clone()), "case {case}");
            let mut d = e.clone();
            match r.below(3) {
                0 => { d.truncate(1 + r.below(e.len() - 1)) }
                1 => d.push(r.next() as u8),
                _ => {
                    // A hostile count or length field (the board opens with an 8-byte count).
                    let v = [u32::MAX, 1 << 31, 0xffff][r.below(3)].to_le_bytes();
                    let i = r.below(d.len().saturating_sub(3).max(1));
                    let m = 4.min(d.len() - i);
                    d[i..i + m].copy_from_slice(&v[..m]);
                }
            }
            let _ = std::panic::catch_unwind(|| Pins::decode(&d)).unwrap_or_else(|_| panic!("case {case}: decode panicked"));
            if d.len() != e.len() { assert!(Pins::decode(&d).is_none(), "case {case}: a damaged board was accepted") }
        }
    }
}
