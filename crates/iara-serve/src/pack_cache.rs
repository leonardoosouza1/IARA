//! Disk cache of repacked weight matrices.
//!
//! Repacking every matrix of a GGUF file into the layout of `qinfer.hip` costs CPU
//! time at every load. With a cache directory, the first load writes the packed
//! matrices to one file and later loads stream that file to the GPU instead.
//!
//! The file is identified by a [`CacheKey`]: size of the GGUF file and one hash over
//! its header region (metadata and tensor table), its identity (device, inode,
//! modification time), 16 windows of 64 KB sampled over its tensor data, and a
//! fingerprint of the packer itself (the packed bytes of a small synthetic matrix of
//! every encoding), plus [`FORMAT_VERSION`] and the wave size. New weights under the
//! same header, a rewrite in place, a copy, or a change of `qpack` all miss.
//!
//! Files and directory are private: the directory is created 0700, the temporary
//! file with `O_CREAT | O_EXCL | O_NOFOLLOW` and mode 0600 under an unpredictable
//! name, then renamed into place; the reader opens with `O_NOFOLLOW` and refuses
//! anything but a regular file owned by the effective user and writable by nobody
//! else, and a cache directory that is a link, someone else's, or writable by others.
//!
//! The cache file is treated as hostile: every field is checked with checked
//! arithmetic against the file size and against what the model expects (names,
//! encodings, shapes and byte lengths of the matrices, canonical offsets), the
//! table carries its own hash, and the bytes of every matrix are hashed while they
//! are streamed and compared at the end of the matrix. Anything that does not
//! match is refused, and the caller rebuilds the file.
//!
//! Layout (little endian):
//! ```text
//! [0..8)    magic "IARAPAK\0"
//! [8..12)   FORMAT_VERSION (u32)      [12..16)  wave (u32)
//! [16..24)  source size (u64)         [24..32)  source header hash (u64)
//! [32..40)  entry count (u64)         [40..48)  table bytes (u64)
//! [48..56)  hash of the table (u64)
//! [56..)    table: per entry name length (u16), name, qtype (u32), rows (u64),
//!           cols (u64), byte offset (u64), byte length (u64), content hash (u64)
//! then the packed data of each entry at 4096-aligned offsets, in table order;
//! the file ends with the last byte of the last entry.
//! ```

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use crate::qpack::{self, QType};

/// Version of this file format. Changes of the packed bytes are caught by
/// [`packer_fingerprint`] (part of every key); bump this for format changes.
pub const FORMAT_VERSION: u32 = 2;

const MAGIC: [u8; 8] = *b"IARAPAK\0";
const FIXED_HEADER: u64 = 56;
const ALIGN: u64 = 4096;
/// Most entries a cache may hold (7 matrices x 1024 layers + 2, with margin).
pub const MAX_ENTRIES: u64 = 1 << 14;
/// Longest tensor name accepted.
pub const MAX_NAME: usize = 256;
/// Fixed bytes of one table entry besides its name.
const ENTRY_FIXED: u64 = 2 + 4 + 8 * 5;
/// Largest table accepted.
const MAX_TABLE: u64 = MAX_ENTRIES * (ENTRY_FIXED + MAX_NAME as u64);

// ── Hash ────────────────────────────────────────────────────────────────────

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;

#[inline(always)]
fn round(acc: u64, w: u64) -> u64 {
    acc.wrapping_add(w.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
}

/// Streaming 64-bit hash over 32-byte blocks with four independent lanes (in the
/// style of xxHash64, not compatible with it). The result does not depend on how
/// the input is split between [`update`](Self::update) calls. Integrity check only,
/// not cryptographic.
#[derive(Clone, Debug)]
pub struct Hasher64 {
    lanes: [u64; 4],
    buf: [u8; 32],
    buf_len: usize,
    total: u64,
}

impl Default for Hasher64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher64 {
    /// A hasher with the fixed seed.
    pub fn new() -> Self {
        Self {
            lanes: [P1.wrapping_add(P2), P2, 0, P1.wrapping_neg()],
            buf: [0; 32],
            buf_len: 0,
            total: 0,
        }
    }

    #[inline(always)]
    fn block(&mut self, b: &[u8]) {
        for (l, w) in self.lanes.iter_mut().zip(b.chunks_exact(8)) {
            *l = round(*l, u64::from_le_bytes(w.try_into().unwrap()));
        }
    }

    /// Add bytes.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (32 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 32 {
                return;
            }
            let b = self.buf;
            self.block(&b);
            self.buf_len = 0;
        }
        let mut blocks = data.chunks_exact(32);
        for b in &mut blocks {
            self.block(b);
        }
        let rest = blocks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    /// The hash of everything added so far.
    pub fn finish(&self) -> u64 {
        let [a, b, c, d] = self.lanes;
        let mut h = a.rotate_left(1).wrapping_add(b.rotate_left(7)).wrapping_add(c.rotate_left(12)).wrapping_add(d.rotate_left(18));
        for l in self.lanes {
            h = (h ^ round(0, l)).wrapping_mul(P1).wrapping_add(P4);
        }
        h = h.wrapping_add(self.total);
        let tail = &self.buf[..self.buf_len];
        let mut words = tail.chunks_exact(8);
        for w in &mut words {
            h = (h ^ round(0, u64::from_le_bytes(w.try_into().unwrap()))).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        }
        for &x in words.remainder() {
            h = (h ^ (x as u64).wrapping_mul(P3)).rotate_left(11).wrapping_mul(P1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(P2);
        h ^= h >> 29;
        h = h.wrapping_mul(P3);
        h ^ (h >> 32)
    }
}

/// [`Hasher64`] of one byte slice.
pub fn hash64(data: &[u8]) -> u64 {
    let mut h = Hasher64::new();
    h.update(data);
    h.finish()
}

// ── Key and plan ────────────────────────────────────────────────────────────

/// Hash of the packed bytes of a small synthetic matrix of every encoding at this
/// wave size: any change of `qpack`'s output changes it, so caches written by another
/// packer never match (no manual version bump needed).
pub fn packer_fingerprint(wave: usize) -> u64 {
    let mut h = Hasher64::new();
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    for q in [QType::Q4K, QType::Q6K, QType::Q4_0, QType::Q8_0, QType::Q5K, QType::Q5_0, QType::BF16, QType::F16] {
        let (rows, cols) = (wave + 3, 256);
        let g = q.ggml();
        let raw: Vec<u8> = (0..rows * cols / g.block_size() * g.type_size())
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Finite f16/bf16 values and scales: clear the top exponent bit of every byte pair.
                (x >> 24) as u8 & 0xBF
            })
            .collect();
        h.update(&(q as u32).to_le_bytes());
        for w in qpack::pack_matrix(q, &raw, rows, cols, wave, 1) {
            h.update(&w.to_le_bytes());
        }
    }
    h.finish()
}

/// What a cache file was built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheKey {
    /// Size of the source GGUF file in bytes.
    pub source_size: u64,
    /// [`hash64`] over the source parts (header, identity, data samples) and the
    /// packer fingerprint.
    pub source_hash: u64,
    /// Wave size the matrices are packed for.
    pub wave: u32,
}

impl CacheKey {
    /// Key over arbitrary source parts (each hashed with its length) and the packer
    /// fingerprint at `wave`.
    pub fn from_parts(source_size: u64, parts: &[&[u8]], wave: u32) -> Self {
        let mut h = Hasher64::new();
        for p in parts {
            h.update(&(p.len() as u64).to_le_bytes());
            h.update(p);
        }
        h.update(&packer_fingerprint(wave as usize).to_le_bytes());
        Self { source_size, source_hash: h.finish(), wave }
    }

    /// Key of a GGUF source: size, header region, file identity and 16 windows of
    /// 64 KB of its tensor data.
    pub fn gguf(f: &iara_ckpt::GgufFile, wave: u32) -> Self {
        let (dev, ino, mtime) = f.identity();
        let mut id = Vec::with_capacity(32);
        id.extend_from_slice(&dev.to_le_bytes());
        id.extend_from_slice(&ino.to_le_bytes());
        id.extend_from_slice(&mtime.to_le_bytes());
        let mut parts = vec![f.header_bytes(), &id[..]];
        parts.extend(f.data_samples(16, 64 << 10));
        Self::from_parts(f.file_len() as u64, &parts, wave)
    }

    /// File name of the cache for this key (the format version is part of it).
    pub fn file_name(&self) -> String {
        let mut h = Hasher64::new();
        h.update(&self.source_size.to_le_bytes());
        h.update(&self.source_hash.to_le_bytes());
        format!("iara-pack-{:016x}-w{}-v{}.bin", h.finish(), self.wave, FORMAT_VERSION)
    }
}

/// One matrix the model expects, in load order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanEntry {
    /// GGUF tensor name.
    pub name: String,
    /// Encoding code (`QType as i32`).
    pub qtype: u32,
    /// Rows (outputs).
    pub rows: u64,
    /// Columns (inputs).
    pub cols: u64,
    /// Packed bytes (`QType::packed_bytes(rows, cols, wave)`).
    pub bytes: u64,
}

/// Canonical placement of a plan: `(table bytes, entry offsets, file length)`.
fn layout(plan: &[PlanEntry]) -> Result<(u64, Vec<u64>, u64), String> {
    let overflow = || "cache layout overflows".to_string();
    if plan.len() as u64 > MAX_ENTRIES {
        return Err(format!("{} matrices, more than the cache holds ({MAX_ENTRIES})", plan.len()));
    }
    let mut table = 0u64;
    for e in plan {
        if e.name.is_empty() || e.name.len() > MAX_NAME {
            return Err(format!("tensor name of {} bytes cannot be cached", e.name.len()));
        }
        table = table.checked_add(ENTRY_FIXED + e.name.len() as u64).ok_or_else(overflow)?;
    }
    let mut at = FIXED_HEADER.checked_add(table).ok_or_else(overflow)?.checked_next_multiple_of(ALIGN).ok_or_else(overflow)?;
    let mut offsets = Vec::with_capacity(plan.len());
    let mut end = at;
    for e in plan {
        offsets.push(at);
        end = at.checked_add(e.bytes).ok_or_else(overflow)?;
        at = end.checked_next_multiple_of(ALIGN).ok_or_else(overflow)?;
    }
    Ok((table, offsets, end))
}

// ── Reader ──────────────────────────────────────────────────────────────────

/// One validated table entry.
#[derive(Clone, Debug)]
struct Entry {
    offset: u64,
    len: u64,
    hash: u64,
}

/// A cache file whose header and table matched the key and the plan.
pub struct CacheReader {
    file: File,
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
}

/// Little-endian cursor over the table that refuses to read past its end.
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.data.len()).ok_or("cache table ends inside an entry")?;
        let s = &self.data[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

impl CacheReader {
    /// Open and validate the cache file at `path` for `key` and `plan`. Any mismatch
    /// or malformed field is an error (the caller then rebuilds the file).
    pub fn open(path: &Path, key: &CacheKey, plan: &[PlanEntry]) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
            .map_err(|e| format!("cannot open (links are refused): {e}"))?;
        let meta = file.metadata().map_err(|e| format!("cannot stat: {e}"))?;
        check_private(&meta, "cache file")?;
        if !meta.is_file() {
            return Err("not a regular file".into());
        }
        let file_len = meta.len();
        if file_len < FIXED_HEADER {
            return Err(format!("file of {file_len} bytes is shorter than the header"));
        }
        let mut head = [0u8; FIXED_HEADER as usize];
        file.read_exact_at(&mut head, 0).map_err(|e| format!("cannot read the header: {e}"))?;
        let mut c = Cursor { data: &head, at: 0 };
        if c.take(8)? != MAGIC {
            return Err("wrong magic".into());
        }
        let version = c.u32()?;
        if version != FORMAT_VERSION {
            return Err(format!("format version {version}, expected {FORMAT_VERSION}"));
        }
        let wave = c.u32()?;
        if wave != key.wave {
            return Err(format!("packed for wave {wave}, expected {}", key.wave));
        }
        let size = c.u64()?;
        if size != key.source_size {
            return Err(format!("built from a source of {size} bytes, this one has {}", key.source_size));
        }
        let hh = c.u64()?;
        if hh != key.source_hash {
            return Err("built from a source with another header".into());
        }
        let count = c.u64()?;
        if count > MAX_ENTRIES {
            return Err(format!("{count} entries, more than {MAX_ENTRIES}"));
        }
        if count != plan.len() as u64 {
            return Err(format!("{count} entries, the model has {} matrices", plan.len()));
        }
        let table_bytes = c.u64()?;
        let table_hash = c.u64()?;
        let (want_table, offsets, want_len) = layout(plan)?;
        if table_bytes > MAX_TABLE || table_bytes != want_table {
            return Err(format!("table of {table_bytes} bytes, expected {want_table}"));
        }
        let table_end = FIXED_HEADER.checked_add(table_bytes).ok_or("table size overflows")?;
        if table_end > file_len {
            return Err(format!("table ends at {table_end}, past the end of the file ({file_len})"));
        }
        if file_len != want_len {
            return Err(format!("file has {file_len} bytes, the layout needs {want_len}"));
        }
        // Bounded by MAX_TABLE (a few MB) and by the file size.
        let mut table = vec![0u8; table_bytes as usize];
        file.read_exact_at(&mut table, FIXED_HEADER).map_err(|e| format!("cannot read the table: {e}"))?;
        if hash64(&table) != table_hash {
            return Err("table hash mismatch".into());
        }
        let mut c = Cursor { data: &table, at: 0 };
        let mut entries = Vec::with_capacity(plan.len());
        let mut index = HashMap::with_capacity(plan.len());
        for (i, (p, &want_off)) in plan.iter().zip(&offsets).enumerate() {
            let n = c.u16()? as usize;
            if n == 0 || n > MAX_NAME {
                return Err(format!("entry {i}: name of {n} bytes"));
            }
            let name = c.take(n)?;
            if name != p.name.as_bytes() {
                return Err(format!("entry {i}: name '{}', expected '{}'", String::from_utf8_lossy(name), p.name));
            }
            let (qtype, rows, cols) = (c.u32()?, c.u64()?, c.u64()?);
            if (qtype, rows, cols) != (p.qtype, p.rows, p.cols) {
                return Err(format!(
                    "{}: encoding {qtype} [{rows} x {cols}], expected {} [{} x {}]",
                    p.name, p.qtype, p.rows, p.cols
                ));
            }
            let (offset, len, hash) = (c.u64()?, c.u64()?, c.u64()?);
            if len != p.bytes {
                return Err(format!("{}: {len} bytes, the model needs {}", p.name, p.bytes));
            }
            if offset != want_off {
                return Err(format!("{}: data at {offset}, expected {want_off}", p.name));
            }
            let end = offset.checked_add(len).ok_or_else(|| format!("{}: offset + length overflows", p.name))?;
            if end > file_len {
                return Err(format!("{}: data ends at {end}, past the end of the file ({file_len})", p.name));
            }
            entries.push(Entry { offset, len, hash });
            if index.insert(p.name.clone(), i).is_some() {
                return Err(format!("{}: listed twice", p.name));
            }
        }
        if c.at != table.len() {
            return Err("bytes left after the last table entry".into());
        }
        Ok(Self { file, entries, index })
    }

    /// Index of the entry of tensor `name`.
    pub fn entry_index(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    /// Bytes of entry `i`.
    pub fn entry_len(&self, i: usize) -> u64 {
        self.entries[i].len
    }

    /// Start streaming the bytes of entry `i`.
    pub fn stream(&self, i: usize) -> EntryStream<'_> {
        let e = &self.entries[i];
        EntryStream { file: &self.file, at: e.offset, left: e.len, want: e.hash, hasher: Hasher64::new() }
    }
}

/// Sequential reader of one entry that hashes what it reads.
pub struct EntryStream<'a> {
    file: &'a File,
    at: u64,
    left: u64,
    want: u64,
    hasher: Hasher64,
}

impl EntryStream<'_> {
    /// Fill `out` with the next `out.len()` bytes of the entry.
    pub fn read(&mut self, out: &mut [u8]) -> Result<(), String> {
        let n = out.len() as u64;
        if n > self.left {
            return Err(format!("read of {n} bytes past the end of the entry ({} left)", self.left));
        }
        self.file.read_exact_at(out, self.at).map_err(|e| format!("cannot read the cache: {e}"))?;
        self.hasher.update(out);
        self.at += n;
        self.left -= n;
        Ok(())
    }

    /// Check that the whole entry was read and its hash matches.
    pub fn finish(self) -> Result<(), String> {
        if self.left != 0 {
            return Err(format!("{} bytes of the entry were not read", self.left));
        }
        if self.hasher.finish() != self.want {
            return Err("content hash mismatch".into());
        }
        Ok(())
    }
}

// ── Writer ──────────────────────────────────────────────────────────────────

/// Writes a cache file next to its final name, renamed into place by
/// [`finish`](Self::finish) (a reader never sees a half-written file under the
/// final name). Dropped unfinished, it removes its temporary file.
pub struct CacheWriter {
    file: Option<File>,
    tmp: PathBuf,
    path: PathBuf,
    key: CacheKey,
    plan: Vec<PlanEntry>,
    offsets: Vec<u64>,
    table_bytes: u64,
    hashes: Vec<Option<u64>>,
    /// Entry being written: index, bytes written, hasher.
    current: Option<(usize, u64, Hasher64)>,
}

impl CacheWriter {
    /// Start writing the cache of `key` for `plan` in `dir` (created if missing).
    pub fn create(dir: &Path, key: CacheKey, plan: &[PlanEntry]) -> Result<Self, String> {
        let (table_bytes, offsets, _) = layout(plan)?;
        private_dir(dir)?;
        let path = dir.join(key.file_name());
        // Unpredictable name, created exclusively, never through a link, private.
        let nonce = {
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let mut h = Hasher64::new();
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            h.update(&t.to_le_bytes());
            h.update(&std::process::id().to_le_bytes());
            h.update(&COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed).to_le_bytes());
            h.finish()
        };
        let tmp = dir.join(format!("{}.tmp-{}-{nonce:016x}", key.file_name(), std::process::id()));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp)
            .map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
        Ok(Self {
            file: Some(file),
            tmp,
            path,
            key,
            plan: plan.to_vec(),
            offsets,
            table_bytes,
            hashes: vec![None; plan.len()],
            current: None,
        })
    }

    /// Final path of the file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Begin entry `i` (any order; each once).
    pub fn begin(&mut self, i: usize) -> Result<(), String> {
        if self.current.is_some() {
            return Err("previous entry not ended".into());
        }
        if i >= self.plan.len() || self.hashes[i].is_some() {
            return Err(format!("entry {i} is unknown or already written"));
        }
        self.current = Some((i, 0, Hasher64::new()));
        Ok(())
    }

    /// Append bytes to the current entry.
    pub fn write(&mut self, data: &[u8]) -> Result<(), String> {
        let (i, done, h) = self.current.as_mut().ok_or("no entry begun")?;
        let after = *done + data.len() as u64;
        if after > self.plan[*i].bytes {
            return Err(format!("{}: more than {} bytes written", self.plan[*i].name, self.plan[*i].bytes));
        }
        let file = self.file.as_ref().ok_or("writer closed")?;
        file.write_all_at(data, self.offsets[*i] + *done).map_err(|e| format!("cannot write the cache: {e}"))?;
        h.update(data);
        *done = after;
        Ok(())
    }

    /// End the current entry; it must be complete.
    pub fn end(&mut self) -> Result<(), String> {
        let (i, done, h) = self.current.take().ok_or("no entry begun")?;
        if done != self.plan[i].bytes {
            return Err(format!("{}: {done} bytes written, expected {}", self.plan[i].name, self.plan[i].bytes));
        }
        self.hashes[i] = Some(h.finish());
        Ok(())
    }

    /// Write the header and table, then rename the file into place.
    pub fn finish(mut self) -> Result<PathBuf, String> {
        if self.current.is_some() || self.hashes.iter().any(Option::is_none) {
            return Err("not every entry was written".into());
        }
        let mut table = Vec::with_capacity(self.table_bytes as usize);
        for ((p, off), h) in self.plan.iter().zip(&self.offsets).zip(&self.hashes) {
            table.extend_from_slice(&(p.name.len() as u16).to_le_bytes());
            table.extend_from_slice(p.name.as_bytes());
            table.extend_from_slice(&p.qtype.to_le_bytes());
            for v in [p.rows, p.cols, *off, p.bytes, h.unwrap()] {
                table.extend_from_slice(&v.to_le_bytes());
            }
        }
        debug_assert_eq!(table.len() as u64, self.table_bytes);
        let mut head = Vec::with_capacity(FIXED_HEADER as usize + table.len());
        head.extend_from_slice(&MAGIC);
        head.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        head.extend_from_slice(&self.key.wave.to_le_bytes());
        for v in [self.key.source_size, self.key.source_hash, self.plan.len() as u64, self.table_bytes, hash64(&table)] {
            head.extend_from_slice(&v.to_le_bytes());
        }
        head.extend_from_slice(&table);
        let file = self.file.take().ok_or("writer closed")?;
        let done = (|| {
            // Entries of zero bytes at the end would leave the file short of the layout.
            let (_, _, len) = layout(&self.plan)?;
            file.set_len(len).map_err(|e| format!("cannot size the cache: {e}"))?;
            file.write_all_at(&head, 0).map_err(|e| format!("cannot write the cache header: {e}"))?;
            drop(file);
            std::fs::rename(&self.tmp, &self.path).map_err(|e| format!("cannot rename the cache into place: {e}"))
        })();
        match done {
            Ok(()) => Ok(self.path.clone()),
            Err(e) => {
                let _ = std::fs::remove_file(&self.tmp);
                Err(e)
            }
        }
    }
}

impl Drop for CacheWriter {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Refuse a file or directory that is not owned by the effective user or that the
/// group or others can write.
fn check_private(meta: &std::fs::Metadata, what: &str) -> Result<(), String> {
    // SAFETY: geteuid has no preconditions.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        return Err(format!("{what} owned by uid {}, not {euid}", meta.uid()));
    }
    if meta.mode() & 0o022 != 0 {
        return Err(format!("{what} writable by group or others (mode {:o})", meta.mode() & 0o7777));
    }
    Ok(())
}

/// Create `dir` (mode 0700 for every level created) and check that it is a real
/// directory of the effective user that nobody else can write.
fn private_dir(dir: &Path) -> Result<(), String> {
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let meta = std::fs::symlink_metadata(dir).map_err(|e| format!("cannot stat {}: {e}", dir.display()))?;
    if !meta.is_dir() {
        return Err(format!("{} is not a directory (links are refused)", dir.display()));
    }
    check_private(&meta, "cache directory")
}

/// What a load does with the cache.
pub enum CacheMode {
    /// No cache directory, or not a GGUF source.
    Off,
    /// A valid cache: stream matrices from it.
    Hit(CacheReader),
    /// No valid cache: pack, and write a new one if the writer could be created.
    Miss(Option<CacheWriter>),
}

/// Open the cache of `key` in `dir`, or prepare to (re)build it. A refused file is
/// reported with its reason on standard error and rebuilt.
pub fn open_or_create(dir: &Path, key: CacheKey, plan: &[PlanEntry]) -> CacheMode {
    let path = dir.join(key.file_name());
    if let Err(e) = private_dir(dir) {
        eprintln!("[iara-serve] warning: pack cache not used ({e})");
        return CacheMode::Miss(None);
    }
    if std::fs::symlink_metadata(&path).is_ok() {
        match CacheReader::open(&path, &key, plan) {
            Ok(r) => return CacheMode::Hit(r),
            Err(e) => eprintln!("[iara-serve] pack cache {} refused ({e}); rebuilding it", path.display()),
        }
    }
    create_writer(dir, key, plan)
}

/// A miss with a new writer (a warning and no writer if it cannot be created).
pub fn create_writer(dir: &Path, key: CacheKey, plan: &[PlanEntry]) -> CacheMode {
    match CacheWriter::create(dir, key, plan) {
        Ok(w) => CacheMode::Miss(Some(w)),
        Err(e) => {
            eprintln!("[iara-serve] warning: pack cache not written ({e})");
            CacheMode::Miss(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir(name: &str) -> PathBuf {
        // Integration-test style scratch under the target directory, never /tmp.
        let base = std::env::var_os("CARGO_TARGET_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_exe().unwrap().parent().unwrap().join("pack-cache-tests"));
        let d = base.join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        // Private, as the cache requires (the umask may leave it group-writable).
        std::fs::set_permissions(&d, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        d
    }

    fn key() -> CacheKey {
        CacheKey::from_parts(123_456_789, &[b"GGUF header bytes", b"data sample A"], 32)
    }

    fn plan() -> Vec<PlanEntry> {
        vec![
            PlanEntry { name: "token_embd.weight".into(), qtype: 0, rows: 64, cols: 256, bytes: 9000 * 16 },
            PlanEntry { name: "blk.0.attn_q.weight".into(), qtype: 3, rows: 32, cols: 256, bytes: 17 * 16 * 32 },
            PlanEntry { name: "blk.0.ffn_down.weight".into(), qtype: 1, rows: 32, cols: 512, bytes: 4096 },
        ]
    }

    fn data(p: &PlanEntry, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(P1) | 1;
        (0..p.bytes)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as u8
            })
            .collect()
    }

    /// Write a cache for `plan`, each entry in uneven pieces, entries in reverse order.
    fn write(dir: &Path, k: CacheKey, plan: &[PlanEntry]) -> PathBuf {
        let mut w = CacheWriter::create(dir, k, plan).unwrap();
        for i in (0..plan.len()).rev() {
            let d = data(&plan[i], i as u64);
            w.begin(i).unwrap();
            let mut at = 0;
            for piece in [1usize, 7, 33, 1000, usize::MAX] {
                let end = at + piece.min(d.len() - at);
                w.write(&d[at..end]).unwrap();
                at = end;
            }
            w.end().unwrap();
        }
        w.finish().unwrap()
    }

    /// Read every entry in pieces of `piece` bytes and compare with the data written.
    fn read_all(r: &CacheReader, plan: &[PlanEntry], piece: usize) -> Result<(), String> {
        for (i, p) in plan.iter().enumerate() {
            let j = r.entry_index(&p.name).unwrap();
            assert_eq!(j, i);
            let mut s = r.stream(j);
            let mut got = vec![0u8; r.entry_len(j) as usize];
            for c in got.chunks_mut(piece) {
                s.read(c)?;
            }
            s.finish()?;
            assert_eq!(got, data(p, i as u64), "{}", p.name);
        }
        Ok(())
    }

    #[test]
    fn hash_is_split_independent() {
        let d: Vec<u8> = (0..1000u32).map(|x| (x * 7 + 3) as u8).collect();
        let whole = hash64(&d);
        for split in [0, 1, 5, 31, 32, 33, 64, 999, 1000] {
            let mut h = Hasher64::new();
            h.update(&d[..split]);
            h.update(&d[split..]);
            assert_eq!(h.finish(), whole, "split {split}");
        }
        let mut flipped = d.clone();
        flipped[500] ^= 1;
        assert_ne!(hash64(&flipped), whole);
        assert_ne!(hash64(&d[..999]), whole);
        assert_ne!(hash64(&[]), hash64(&[0]));
    }

    #[test]
    fn round_trip() {
        let dir = test_dir("round-trip");
        let path = write(&dir, key(), &plan());
        assert_eq!(path, dir.join(key().file_name()));
        let r = CacheReader::open(&path, &key(), &plan()).unwrap();
        read_all(&r, &plan(), 4096 + 16).unwrap();
        read_all(&r, &plan(), 48).unwrap();
        // No temporary file left behind.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        match open_or_create(&dir, key(), &plan()) {
            CacheMode::Hit(_) => {}
            _ => panic!("expected a hit"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Byte offset of field `field` (0 = name length) of table entry `i`.
    fn entry_field(plan: &[PlanEntry], i: usize, field: usize) -> u64 {
        let mut at = FIXED_HEADER;
        for p in &plan[..i] {
            at += ENTRY_FIXED + p.name.len() as u64;
        }
        let name = plan[i].name.len() as u64;
        match field {
            0 => at,
            1 => at + 2 + name,                          // qtype
            f => at + 2 + name + 4 + 8 * (f as u64 - 2), // rows, cols, offset, len, hash
        }
    }

    /// Recompute the table hash so that a corrupted field reaches its own check.
    fn reseal(path: &Path) {
        let mut b = std::fs::read(path).unwrap();
        let t = u64::from_le_bytes(b[40..48].try_into().unwrap()) as usize;
        let h = hash64(&b[56..56 + t]);
        b[48..56].copy_from_slice(&h.to_le_bytes());
        std::fs::write(path, b).unwrap();
    }

    fn patch(path: &Path, at: u64, bytes: &[u8], seal: bool) {
        let mut b = std::fs::read(path).unwrap();
        b[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        std::fs::write(path, b).unwrap();
        if seal {
            reseal(path);
        }
    }

    #[test]
    fn every_corruption_is_refused_and_rebuilt() {
        let dir = test_dir("corrupt");
        let k = key();
        let pl = plan();
        let path = dir.join(k.file_name());
        let len = |p: &Path| std::fs::metadata(p).unwrap().len();
        type Corrupt = Box<dyn Fn(&Path)>;
        let off = |i, f| entry_field(&plan(), i, f);
        let cases: Vec<(&str, Corrupt)> = vec![
            ("truncated", Box::new(|p: &Path| {
                let f = std::fs::OpenOptions::new().write(true).open(p).unwrap();
                f.set_len(std::fs::metadata(p).unwrap().len() - 1).unwrap();
            })),
            ("truncated into the header", Box::new(|p: &Path| {
                std::fs::OpenOptions::new().write(true).open(p).unwrap().set_len(20).unwrap();
            })),
            ("empty", Box::new(|p: &Path| std::fs::write(p, b"").unwrap())),
            ("grown", Box::new(move |p: &Path| {
                std::fs::OpenOptions::new().write(true).open(p).unwrap().set_len(len(p) + 4096).unwrap();
            })),
            ("magic", Box::new(|p: &Path| patch(p, 0, b"GGUF", false))),
            ("version", Box::new(|p: &Path| patch(p, 8, &(FORMAT_VERSION + 1).to_le_bytes(), false))),
            ("wave", Box::new(|p: &Path| patch(p, 12, &64u32.to_le_bytes(), false))),
            ("source size", Box::new(|p: &Path| patch(p, 16, &1u64.to_le_bytes(), false))),
            ("header hash", Box::new(|p: &Path| patch(p, 24, &7u64.to_le_bytes(), false))),
            ("absurd entry count", Box::new(|p: &Path| patch(p, 32, &u64::MAX.to_le_bytes(), false))),
            ("large entry count", Box::new(|p: &Path| patch(p, 32, &(1u64 << 40).to_le_bytes(), false))),
            ("one more entry", Box::new(|p: &Path| patch(p, 32, &4u64.to_le_bytes(), false))),
            ("table bytes u64::MAX", Box::new(|p: &Path| patch(p, 40, &u64::MAX.to_le_bytes(), false))),
            ("table bytes past the end", Box::new(|p: &Path| patch(p, 40, &(1u64 << 30).to_le_bytes(), false))),
            ("table hash", Box::new(|p: &Path| patch(p, 48, &0u64.to_le_bytes(), false))),
            ("table byte, unsealed", Box::new(move |p: &Path| patch(p, off(1, 3), &[0xFF], false))),
            ("name length 0", Box::new(move |p: &Path| patch(p, off(0, 0), &0u16.to_le_bytes(), true))),
            ("name length u16::MAX", Box::new(move |p: &Path| patch(p, off(0, 0), &u16::MAX.to_le_bytes(), true))),
            ("name", Box::new(move |p: &Path| patch(p, off(0, 0) + 2, b"X", true))),
            ("qtype", Box::new(move |p: &Path| patch(p, off(1, 1), &9u32.to_le_bytes(), true))),
            ("rows", Box::new(move |p: &Path| patch(p, off(1, 2), &u64::MAX.to_le_bytes(), true))),
            ("cols", Box::new(move |p: &Path| patch(p, off(2, 3), &1u64.to_le_bytes(), true))),
            ("offset past the end", Box::new(move |p: &Path| patch(p, off(2, 4), &(1u64 << 40).to_le_bytes(), true))),
            ("offset u64::MAX", Box::new(move |p: &Path| patch(p, off(2, 4), &u64::MAX.to_le_bytes(), true))),
            ("offset overlapping", Box::new(move |p: &Path| patch(p, off(1, 4), &4096u64.to_le_bytes(), true))),
            ("entry length", Box::new(move |p: &Path| patch(p, off(0, 5), &16u64.to_le_bytes(), true))),
            ("entry length u64::MAX", Box::new(move |p: &Path| patch(p, off(2, 5), &u64::MAX.to_le_bytes(), true))),
        ];
        for (what, corrupt) in &cases {
            write(&dir, k, &pl);
            assert!(CacheReader::open(&path, &k, &pl).is_ok());
            corrupt(&path);
            let e = CacheReader::open(&path, &k, &pl);
            assert!(e.is_err(), "{what}: accepted");
            // Rebuild: the refused file is replaced and the new one reads back.
            match open_or_create(&dir, k, &pl) {
                CacheMode::Miss(Some(_)) => {}
                _ => panic!("{what}: expected a miss with a writer"),
            }
            write(&dir, k, &pl);
            let r = CacheReader::open(&path, &k, &pl).unwrap_or_else(|e| panic!("{what}: rebuilt file refused: {e}"));
            read_all(&r, &pl, 1 << 20).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn flipped_data_byte_fails_the_content_hash() {
        let dir = test_dir("flip");
        let (k, pl) = (key(), plan());
        for i in 0..pl.len() {
            let path = write(&dir, k, &pl);
            let r = CacheReader::open(&path, &k, &pl).unwrap();
            let at = r.entries[i].offset + r.entries[i].len / 2;
            drop(r);
            let mut b = std::fs::read(&path).unwrap();
            b[at as usize] ^= 0x10;
            std::fs::write(&path, b).unwrap();
            // Header and table still pass; the entry's stream does not.
            let r = CacheReader::open(&path, &k, &pl).unwrap();
            let e = read_all(&r, &pl, 4096);
            assert!(e.is_err_and(|m| m.contains("content hash")), "entry {i}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn plan_or_key_mismatch_is_refused() {
        let dir = test_dir("mismatch");
        let (k, pl) = (key(), plan());
        let path = write(&dir, k, &pl);
        let mut other = pl.clone();
        other[1].rows = 64;
        other[1].bytes *= 2;
        assert!(CacheReader::open(&path, &k, &other).is_err());
        let mut fewer = pl.clone();
        fewer.pop();
        assert!(CacheReader::open(&path, &k, &fewer).is_err());
        let k2 = CacheKey { wave: 64, ..k };
        assert_ne!(k2.file_name(), k.file_name());
        assert!(CacheReader::open(&path, &k2, &pl).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn writer_refuses_misuse_and_cleans_up() {
        let dir = test_dir("writer");
        let (k, pl) = (key(), plan());
        {
            let mut w = CacheWriter::create(&dir, k, &pl).unwrap();
            assert!(w.write(&[0]).is_err(), "write before begin");
            w.begin(0).unwrap();
            assert!(w.begin(1).is_err(), "begin twice");
            assert!(w.end().is_err(), "short entry");
            w.begin(0).unwrap();
            assert!(w.write(&vec![0; pl[0].bytes as usize + 1]).is_err(), "too long");
        }
        // Dropped unfinished: nothing left behind.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let mut w = CacheWriter::create(&dir, k, &pl).unwrap();
        w.begin(0).unwrap();
        w.write(&data(&pl[0], 0)).unwrap();
        w.end().unwrap();
        assert!(w.finish().is_err(), "unfinished cache");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let mut big = pl.clone();
        big[0].name = "x".repeat(MAX_NAME + 1);
        assert!(CacheWriter::create(&dir, k, &big).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Same header and size, other weights (another data sample): another key, so
    /// the old file is never read for the new source, and refused if forced.
    #[test]
    fn other_weights_under_the_same_header_miss() {
        let dir = test_dir("weights");
        let pl = plan();
        let path = write(&dir, key(), &pl);
        let k2 = CacheKey::from_parts(123_456_789, &[b"GGUF header bytes", b"data sample B"], 32);
        assert_ne!(k2.source_hash, key().source_hash);
        assert_ne!(k2.file_name(), key().file_name());
        assert!(matches!(open_or_create(&dir, k2, &pl), CacheMode::Miss(Some(_))));
        assert!(CacheReader::open(&path, &k2, &pl).is_err());
        assert!(matches!(open_or_create(&dir, key(), &pl), CacheMode::Hit(_)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Pins the packed bytes of a synthetic matrix of every encoding. If this fails,
    /// `qpack` changed its output: caches of the old packer already miss (the
    /// fingerprint is in every key); update the constants after checking that the new
    /// layout is intended (and that the kernels were changed with it).
    #[test]
    fn packer_output_is_pinned() {
        let got = [packer_fingerprint(32), packer_fingerprint(64)];
        println!("packer fingerprints {:#018x} {:#018x}", got[0], got[1]);
        assert_eq!(got, PINNED_PACKER, "qpack output changed");
        assert_ne!(got[0], got[1]);
    }

    /// A link planted at the final name is never followed: refused, then replaced
    /// by a regular private file; its target is untouched.
    #[test]
    fn planted_links_are_refused() {
        let dir = test_dir("links");
        let (k, pl) = (key(), plan());
        let elsewhere = test_dir("links-target");
        let good = write(&elsewhere, k, &pl);
        let before = std::fs::read(&good).unwrap();
        let final_path = dir.join(k.file_name());
        std::os::unix::fs::symlink(&good, &final_path).unwrap();
        assert!(CacheReader::open(&final_path, &k, &pl).is_err(), "link followed");
        let CacheMode::Miss(Some(w)) = open_or_create(&dir, k, &pl) else { panic!("link accepted") };
        drop(w);
        let written = write(&dir, k, &pl);
        assert_eq!(written, final_path);
        let meta = std::fs::symlink_metadata(&final_path).unwrap();
        assert!(meta.is_file() && meta.mode() & 0o777 == 0o600, "mode {:o}", meta.mode());
        assert_eq!(std::fs::read(&good).unwrap(), before, "link target changed");
        assert!(matches!(open_or_create(&dir, k, &pl), CacheMode::Hit(_)));
        // A link as the cache directory is refused too.
        let link_dir = elsewhere.join("dir-link");
        std::os::unix::fs::symlink(&dir, &link_dir).unwrap();
        assert!(matches!(open_or_create(&link_dir, k, &pl), CacheMode::Miss(None)));
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&elsewhere).unwrap();
    }

    /// Files writable by others and shared directories are refused.
    #[test]
    fn loose_permissions_are_refused() {
        use std::os::unix::fs::PermissionsExt;
        let dir = test_dir("perms");
        let (k, pl) = (key(), plan());
        let path = write(&dir, k, &pl);
        assert!(CacheReader::open(&path, &k, &pl).is_ok());
        for mode in [0o620, 0o602, 0o666] {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            assert!(CacheReader::open(&path, &k, &pl).is_err(), "mode {mode:o} accepted");
        }
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert!(matches!(open_or_create(&dir, k, &pl), CacheMode::Miss(None)), "shared directory accepted");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let fresh = dir.join("new/level");
        assert!(matches!(open_or_create(&fresh, k, &pl), CacheMode::Miss(Some(_))));
        assert_eq!(std::fs::metadata(&fresh).unwrap().mode() & 0o777, 0o700);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Packer fingerprints at wave 32 and 64 (see `packer_output_is_pinned`).
#[cfg(test)]
const PINNED_PACKER: [u64; 2] = [0x041f_cd42_55af_4601, 0xdb65_f52a_dcd3_f863];
