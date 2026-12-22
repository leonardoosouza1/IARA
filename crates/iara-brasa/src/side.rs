//! Host-side tables of the architecture pieces: copy candidates and block
//! boundaries of every window, computed from the window's bytes alone.
//!
//! Every entry of position `t` is a function of bytes `0..=t` of its window, so
//! the tables carry nothing about the future. One window is one record of `u16`:
//!
//! ```text
//! [copy candidates 4*T] [closed0 T] [end0 T/4] [closed1 T/4] [end1 T/32] [barred 1]
//! ```
//!
//! - candidate: `byte | length << 8`, longest match first, 0 = none;
//! - `closedL[r]`: number of level `L+1` blocks closed at or before row `r`;
//! - `endL[m]`: row that closes block `m`, `NO_BLOCK` if it never closes;
//! - barred (hippocampus only): 1 = the window shares a passage with held-out text,
//!   nothing of it may enter the memory. It never reaches the output of the window.

use std::sync::{Arc, Condvar, Mutex};

use crate::config::{ArchConfig, Copier, Hippo};
pub use crate::config::Cut;
use crate::hippo::HeldOut;
use crate::surprise::SurpriseTable;

/// `end` entry of a block that the window does not contain.
pub const NO_BLOCK: u16 = u16::MAX;
/// Candidates per position.
pub const CANDIDATES: usize = 4;
/// Shortest and longest match counted, in bytes.
pub const MIN_MATCH: usize = 8;
/// See [`MIN_MATCH`].
pub const MAX_MATCH: usize = 64;
/// Earlier positions examined per position.
const MAX_CHAIN: usize = 32;
/// A block closes after this many bytes at the latest.
pub const WORD_MAX: usize = 16;
/// A phrase closes after this many words at the latest.
pub const PHRASE_MAX: usize = 32;
/// Bytes per row of level 0, 1 and 2 (fixed device sizes: `T`, `T/4`, `T/32`).
pub const RATIO: [usize; 3] = [1, 4, 32];

/// Rows of level `level` for windows of `t` bytes.
pub fn level_rows(t: usize, level: usize) -> usize {
    (t / RATIO[level]).max(1)
}

/// Positions of the fields inside the record of one window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Bytes per window.
    pub t: usize,
    /// Candidates present.
    pub copy: bool,
    /// Candidates from the byte bank (`bank_mix::BANK_REC` values per position instead of 4).
    pub bank: bool,
    /// Levels above the bytes (the hippocampus needs the first one).
    pub coarse: usize,
    /// The mark of windows that may not be remembered is present.
    pub mark: bool,
}

impl Layout {
    /// Layout that `arch` needs for windows of `t` bytes.
    pub fn new(arch: &ArchConfig, t: usize) -> Self {
        let mark = arch.hippo != Hippo::Off;
        Self { t, copy: arch.copier != Copier::Off, bank: arch.copier.is_bank(), coarse: arch.coarse.max(mark as usize), mark }
    }
    fn blocks_at(&self) -> usize {
        if self.bank { crate::bank_mix::BANK_REC * self.t } else if self.copy { CANDIDATES * self.t } else { 0 }
    }
    /// Offsets of `closed` and `end` between level `l` and `l + 1`.
    pub fn level(&self, l: usize) -> (usize, usize) {
        let mut o = self.blocks_at();
        for k in 0..l { o += level_rows(self.t, k) + level_rows(self.t, k + 1); }
        (o, o + level_rows(self.t, l))
    }
    /// `u16` values per window.
    pub fn len(&self) -> usize { self.level(self.coarse).0 + self.mark as usize }
    /// Whether no table is needed.
    pub fn is_empty(&self) -> bool { self.len() == 0 }
}

pub(crate) fn closes_word(b: u8) -> bool {
    b.is_ascii_whitespace() || b.is_ascii_punctuation()
}

fn closes_phrase(b: u8) -> bool {
    matches!(b, b'.' | b'!' | b'?' | b'\n')
}

/// Whether a word may close after byte `t` of `x`; asked for every `t` in order.
fn closer(cut: Cut, table: Option<&SurpriseTable>) -> impl FnMut(&[u8], usize) -> bool + '_ {
    let mut before = None;
    move |x, t| match (cut, table) {
        (Cut::Fixed, _) => closes_word(x[t]),
        (Cut::Adaptive, Some(s)) => {
            let now = s.after(x, t) as i32;
            before.replace(now).is_some_and(|b| now - b > s.rise)
        }
        (Cut::Random, Some(s)) => s.chance_closes(x, t),
        (_, None) => panic!("boundary rule {cut:?} needs a surprise table"),
    }
}

/// Words of one window under a rule.
pub fn count_blocks(x: &[u8], cut: Cut, table: Option<&SurpriseTable>) -> usize {
    let mut closes = closer(cut, table);
    let (mut words, mut open) = (0, 0);
    for t in 0..x.len() {
        open += 1;
        if (closes(x, t) || open >= WORD_MAX) && words < (t + 1) / RATIO[1] { (words, open) = (words + 1, 0); }
    }
    words
}

/// Blocks of the bytes read so far; [`blocks`] holds the rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reading {
    /// Words and phrases closed.
    pub words: usize,
    pub phrases: usize,
    /// Bytes of the open word, words of the open phrase.
    pub open: usize,
    pub in_phrase: usize,
    /// The open phrase has met its full stop.
    stop: bool,
}

impl Reading {
    /// Read byte `b` at position `t`; `may_close`: the rule lets a word end here.
    /// Returns whether a word and whether a phrase closed with it.
    pub fn read(&mut self, t: usize, b: u8, may_close: bool, cut: Cut, with_phrases: bool) -> (bool, bool) {
        self.open += 1;
        self.stop = closes_phrase(b) || self.stop && cut != Cut::Fixed;
        if !(may_close || self.open >= WORD_MAX) || self.words >= (t + 1) / RATIO[1] { return (false, false); }
        (self.words, self.open, self.in_phrase) = (self.words + 1, 0, self.in_phrase + 1);
        let phrase = with_phrases && (self.stop || self.in_phrase >= PHRASE_MAX) && self.phrases < (t + 1) / RATIO[2];
        if phrase { (self.phrases, self.in_phrase, self.stop) = (self.phrases + 1, 0, false); }
        (true, phrase)
    }
}

/// Word and phrase boundaries of one window.
///
/// A word closes at a space, punctuation or line break, and after
/// [`WORD_MAX`] bytes at the latest; a phrase closes with the word that ends in
/// `. ! ?` or a line break, and after [`PHRASE_MAX`] words. A close that would
/// make more than one block per 4 (32) bytes read so far is put off, which keeps
/// the count inside the fixed device size without looking ahead.
///
/// The adaptive and the random rule replace the first condition (see
/// `surprise.rs`); limits and budget stay. Their words need not end at a full
/// stop, so there a phrase closes with the first word that contains or follows one.
fn blocks(x: &[u8], cut: Cut, table: Option<&SurpriseTable>, lay: &Layout, rec: &mut [u16]) {
    let t_len = lay.t;
    let (c0, e0) = lay.level(0);
    rec[e0..e0 + level_rows(t_len, 1)].fill(NO_BLOCK);
    let phrases = (lay.coarse > 1).then(|| lay.level(1));
    if let Some((c1, e1)) = phrases {
        rec[c1..e1].fill(0);
        rec[e1..e1 + level_rows(t_len, 2)].fill(NO_BLOCK);
    }
    let mut at = Reading::default();
    let mut closer = closer(cut, table);
    for (t, &b) in x.iter().enumerate() {
        let (word, phrase) = at.read(t, b, closer(x, t), cut, phrases.is_some());
        if word {
            rec[e0 + at.words - 1] = t as u16;
            if let Some((c1, e1)) = phrases {
                if phrase { rec[e1 + at.phrases - 1] = (at.words - 1) as u16; }
                rec[c1 + at.words - 1] = at.phrases as u16;
            }
        }
        rec[c0 + t] = at.words as u16;
    }
    // Rows past the last word are never read; keep them consistent.
    if let Some((c1, e1)) = phrases { rec[c1 + at.words..e1].fill(at.phrases as u16); }
}

/// Reusable tables of the match finder.
#[derive(Clone)]
pub struct Finder { head: Vec<u16>, prev: Vec<u16>, table: Option<Arc<SurpriseTable>>, 
    /// Text of which windows may hold no passage, to be remembered.
    pub held_out: Option<Arc<HeldOut>> }

impl Finder {
    const BITS: u32 = 12;
    /// For windows of up to `t` bytes.
    pub fn new(t: usize) -> Self {
        assert!(t < u16::MAX as usize, "windows of {t} bytes need wider tables");
        Self { head: vec![0; 1 << Self::BITS], prev: vec![0; t], table: None, held_out: None }
    }

    /// Same, with the table of the adaptive and random boundaries.
    pub fn with_table(t: usize, table: Option<Arc<SurpriseTable>>) -> Self { Self { table, ..Self::new(t) } }

    /// Candidates of every position: the earlier positions whose last bytes
    /// repeat the last 8 to 64 bytes read, longest first, then most recent.
    /// `shuffled` (control) keeps the lengths and takes the bytes that follow
    /// earlier positions drawn at random.
    fn candidates(&mut self, x: &[u8], shuffled: bool, out: &mut [u16]) {
        out.fill(0);
        self.restart();
        for e in 1..=x.len() { self.advance(x, e, shuffled, &mut out[(e - 1) * CANDIDATES..e * CANDIDATES]); }
    }

    /// Forget the window.
    pub(crate) fn restart(&mut self) { self.head.fill(0); }

    /// Read byte `e - 1` of `x` (`e` = 1, 2, ... after [`restart`](Self::restart)) and
    /// write the candidates of that position over the zeros in `out`.
    pub(crate) fn advance(&mut self, x: &[u8], e: usize, shuffled: bool, out: &mut [u16]) {
        if e < MIN_MATCH { return; }
        let word = |e: usize| u64::from_le_bytes(x[e - 8..e].try_into().unwrap());
        // `e` = number of bytes read; a match ends at `q < e`.
        let gram = word(e);
        let h = (gram.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - Self::BITS)) as usize;
        let mut best = [(0usize, 0usize); CANDIDATES];
        let mut q = self.head[h] as usize;
        for _ in 0..MAX_CHAIN {
            if q == 0 { break; }
            if word(q) == gram {
                let mut len = MIN_MATCH;
                while len < MAX_MATCH && q >= len + 8 {
                    let diff = word(q - len) ^ word(e - len);
                    len += diff.leading_zeros() as usize / 8;
                    if diff != 0 { break; }
                }
                while len < MAX_MATCH && q > len && x[q - len - 1] == x[e - len - 1] { len += 1; }
                let mut new = (len.min(MAX_MATCH), q);
                for b in &mut best { if new > *b { std::mem::swap(&mut new, b); } }
                if best[CANDIDATES - 1].0 == MAX_MATCH { break; }
            }
            q = self.prev[q - 1] as usize;
        }
        for (c, (o, (len, q))) in out.iter_mut().zip(best).enumerate() {
            if len == 0 { break; }
            // x[q] follows the match; q < e, so it has been read.
            let at = if shuffled {
                // Drawn from the bytes just read and the position: nothing after `e`.
                let mut r = (gram ^ ((e * CANDIDATES + c) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
                r ^= r >> 32;
                (r.wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 32) as usize % e
            } else { q };
            *o = x[at] as u16 | (len as u16) << 8;
        }
        self.prev[e - 1] = self.head[h];
        self.head[h] = e as u16;
    }
}

/// Fill the records of `b` windows that start every `stride` bytes of `bytes`.
pub fn fill(arch: &ArchConfig, bytes: &[u8], stride: usize, b: usize, t: usize, finder: &mut Finder, out: &mut [u16]) {
    let lay = Layout::new(arch, t);
    for (k, rec) in out[..b * lay.len()].chunks_exact_mut(lay.len()).enumerate() {
        let x = &bytes[k * stride..k * stride + t];
        if lay.bank {
            crate::bank_mix::window_records(x, if arch.copier == Copier::BankShifted { arch.bank_lag } else { 0 }, &mut rec[..crate::bank_mix::BANK_REC * t]);
        } else if lay.copy {
            finder.candidates(x, arch.copier == Copier::Shuffled, &mut rec[..CANDIDATES * t]);
        }
        if lay.coarse > 0 { blocks(x, arch.cut, finder.table.as_deref(), &lay, rec); }
        if lay.mark {
            let window = &bytes[k * stride..(k * stride + t + 1).min(bytes.len())];
            rec[lay.len() - 1] = finder.held_out.as_ref().is_some_and(|h| h.shares(window)) as u16;
        }
    }
}

// ── Preparation ahead of the training step ──────────────────────────

/// Read-only corpus bytes shared with the workers.
struct Corpus(*const u8, usize);
// SAFETY: never written while a `Prefetcher` lives (see `Prefetcher::new`).
unsafe impl Send for Corpus {}
unsafe impl Sync for Corpus {}

struct Progress { next: u64, released: u64, quit: bool, failed: bool }

struct Shared {
    arch: ArchConfig,
    table: Option<Arc<SurpriseTable>>,
    held_out: Option<Arc<HeldOut>>,
    corpus: Corpus,
    t: usize,
    batch: usize,
    batches: u64,
    samples: usize,
    last: u64,
    progress: Mutex<Progress>,
    wake: Condvar,
    /// One record set per step in flight, with the step it holds.
    ring: Vec<Mutex<(u64, Vec<u16>)>>,
}

/// Computes the tables of the coming steps on worker threads.
pub struct Prefetcher { shared: Arc<Shared>, workers: Vec<std::thread::JoinHandle<()>>, len: usize }

impl Prefetcher {
    /// Start preparing steps `first..last`. Step `s` reads batch `s % batches`
    /// of `batch` windows of `t + 1` bytes. At most `ahead` steps are in flight.
    ///
    /// # Safety
    ///
    /// `corpus` must stay alive and unchanged until the returned value is dropped.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(arch: ArchConfig, table: Option<Arc<SurpriseTable>>, held_out: Option<Arc<HeldOut>>, corpus: &[u8], t: usize, batch: usize, batches: usize, (first, last): (u64, u64), ahead: usize, threads: usize) -> Self {
        let len = Layout::new(&arch, t).len();
        let shared = Arc::new(Shared {
            arch, table, held_out, corpus: Corpus(corpus.as_ptr(), corpus.len()), t, batch, batches: batches as u64,
            samples: corpus.len() / (t + 1), last,
            progress: Mutex::new(Progress { next: first, released: first, quit: false, failed: false }),
            wake: Condvar::new(),
            ring: (0..ahead).map(|_| Mutex::new((u64::MAX, vec![0u16; batch * len]))).collect(),
        });
        let workers = (0..threads).map(|_| {
            let s = shared.clone();
            std::thread::spawn(move || {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Self::work(&s)));
                if r.is_err() { s.progress.lock().unwrap_or_else(|e| e.into_inner()).failed = true; }
                s.wake.notify_all();
            })
        }).collect();
        Self { shared, workers, len }
    }

    fn work(s: &Shared) {
        let mut finder = Finder::with_table(s.t, s.table.clone());
        finder.held_out = s.held_out.clone();
        // SAFETY: see `new`.
        let corpus = unsafe { std::slice::from_raw_parts(s.corpus.0, s.corpus.1) };
        loop {
            let step = {
                let mut p = s.progress.lock().unwrap();
                while !p.quit && p.next < s.last && p.next >= p.released + s.ring.len() as u64 { p = s.wake.wait(p).unwrap(); }
                if p.quit || p.next >= s.last { return; }
                p.next += 1;
                p.next - 1
            };
            let first = (step % s.batches) as usize * s.batch;
            let b = s.batch.min(s.samples - first);
            let mut slot = s.ring[(step % s.ring.len() as u64) as usize].lock().unwrap();
            fill(&s.arch, &corpus[first * (s.t + 1)..], s.t + 1, b, s.t, &mut finder, &mut slot.1);
            slot.0 = step;
            drop(slot);
            // Under the lock, so that a waiter cannot miss it.
            let _p = s.progress.lock().unwrap();
            s.wake.notify_all();
        }
    }

    /// Hand the records of `step` (`b` windows) to `f`; waits if they are not
    /// ready. Returns whether it had to wait. Steps are taken in order.
    pub fn take(&self, step: u64, b: usize, f: impl FnOnce(&[u16])) -> Result<bool, String> {
        let s = &*self.shared;
        let slot = &s.ring[(step % s.ring.len() as u64) as usize];
        let mut waited = false;
        let mut p = s.progress.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if p.failed { return Err("a preparation thread failed".into()); }
            if let Ok(r) = slot.try_lock() { if r.0 == step { break; } }
            waited = true;
            p = s.wake.wait(p).unwrap_or_else(|e| e.into_inner());
        }
        drop(p);
        f(&slot.lock().unwrap_or_else(|e| e.into_inner()).1[..b * self.len]);
        s.progress.lock().unwrap_or_else(|e| e.into_inner()).released = step + 1;
        s.wake.notify_all();
        Ok(waited)
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        self.shared.progress.lock().unwrap_or_else(|e| e.into_inner()).quit = true;
        self.shared.wake.notify_all();
        for w in self.workers.drain(..) { let _ = w.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(n: usize, seed: u64) -> Vec<u8> {
        // Few distinct words, so that long repeats are common.
        let words = ["casa ", "gato, ", "o ", "menina ", "foi. ", "correr\n", "paralelepipedoscopio ", "1, 2, ", "ação "];
        let mut s = seed;
        let mut out = Vec::new();
        while out.len() < n {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            out.extend_from_slice(words[(s >> 20) as usize % words.len()].as_bytes());
        }
        out.truncate(n);
        out
    }

    fn all() -> ArchConfig { ArchConfig { copier: Copier::On, coarse: 2, ..Default::default() } }

    /// Against a direct search; the chain is long enough for these windows.
    #[test]
    fn candidates_match_a_direct_search() {
        let mut f = Finder::new(400);
        let mut found = 0;
        for seed in 1..20 {
            let x = text(400, seed);
            let mut out = vec![0u16; 1600];
            f.candidates(&x, false, &mut out);
            for e in 1..=x.len() {
                let mut want: Vec<(usize, usize)> = (1..e).filter_map(|q| {
                    let len = (0..q.min(MAX_MATCH)).take_while(|&k| x[q - 1 - k] == x[e - 1 - k]).count();
                    (len >= MIN_MATCH).then_some((len, q))
                }).collect();
                if want.len() > MAX_CHAIN { continue; }
                want.sort_by(|a, b| b.cmp(a));
                want.resize(CANDIDATES.max(want.len()), (0, 0));
                for (c, w) in want.iter().take(CANDIDATES).enumerate() {
                    let got = out[(e - 1) * 4 + c];
                    let exp = if w.0 == 0 { 0 } else { x[w.1] as u16 | (w.0 as u16) << 8 };
                    assert_eq!(got, exp, "seed {seed} position {} candidate {c}", e - 1);
                    found += (w.0 > 0) as usize;
                }
            }
        }
        assert!(found > 1000);
    }

    #[test]
    fn blocks_are_well_formed() {
        for (seed, t) in [(1, 256), (2, 1024), (3, 100), (4, 33), (5, 3)] {
            let mut x = text(t, seed);
            if seed == 2 { x.fill(b'.'); }
            let lay = Layout::new(&all(), t);
            let mut rec = vec![7u16; lay.len()];
            fill(&all(), &x, t, 1, t, &mut Finder::new(t), &mut rec);
            for l in 0..2 {
                let ((c, e), n) = (lay.level(l), level_rows(t, l + 1));
                let rows = level_rows(t, l);
                let ends: Vec<usize> = rec[e..e + n].iter().take_while(|v| **v != NO_BLOCK).map(|v| *v as usize).collect();
                assert!(rec[e + ends.len()..e + n].iter().all(|v| *v == NO_BLOCK));
                assert!(ends.windows(2).all(|w| w[0] < w[1]));
                for r in 0..rows { assert_eq!(rec[c + r] as usize, ends.iter().filter(|v| **v <= r).count(), "level {l} row {r}"); }
                if l == 0 {
                    let mut prev = -1i64;
                    for v in &ends { assert!(*v as i64 - prev <= WORD_MAX as i64); prev = *v as i64; }
                    if t >= 256 { assert!(t as i64 - prev <= WORD_MAX as i64 + 1); }
                }
            }
        }
    }

    /// Tables of a prefix equal the prefix of the tables: nothing looks ahead.
    #[test]
    fn tables_do_not_look_ahead() {
        let x = text(512, 9);
        let table = Arc::new(SurpriseTable::build(&text(1 << 17, 5), 512));
        for (copier, cut) in [(Copier::On, Cut::Fixed), (Copier::Shuffled, Cut::Adaptive), (Copier::Off, Cut::Random), (Copier::Off, Cut::Fixed)] {
            let a = ArchConfig { copier, cut, ..all() };
            let lay = Layout::new(&a, 512);
            let record = |x: &[u8]| { let mut r = vec![0u16; lay.len()]; fill(&a, x, 512, 1, 512, &mut Finder::with_table(512, Some(table.clone())), &mut r); r };
            let full = record(&x);
            for cut in [1, 37, 200, 301, 511] {
                let mut y = x.clone();
                for (k, b) in y[cut..].iter_mut().enumerate() { *b = b". abc\n"[k % 6]; }
                let got = record(&y);
                if lay.copy { assert_eq!(full[..cut * 4], got[..cut * 4]); }
                let (c0, e0) = lay.level(0);
                assert_eq!(full[c0..c0 + cut], got[c0..c0 + cut]);
                let words = full[c0 + cut - 1] as usize;
                assert_eq!(full[e0..e0 + words], got[e0..e0 + words]);
                let (c1, e1) = lay.level(1);
                assert_eq!(full[c1..c1 + words], got[c1..c1 + words]);
                let done = if words > 0 { full[c1 + words - 1] as usize } else { 0 };
                assert_eq!(full[e1..e1 + done], got[e1..e1 + done]);
            }
        }
    }

    #[test]
    fn prefetcher_equals_direct_computation() {
        let t = 128;
        let corpus = text((t + 1) * 37, 5);
        let a = all();
        let len = Layout::new(&a, t).len();
        // SAFETY: `corpus` outlives `p`.
        let p = unsafe { Prefetcher::new(a, None, None, &corpus, t, 8, 5, (3, 15), 4, 3) };
        for step in 3..15u64 {
            let first = (step % 5) as usize * 8;
            let b = 8.min(37 - first);
            let mut want = vec![0u16; b * len];
            fill(&a, &corpus[first * (t + 1)..], t + 1, b, t, &mut Finder::new(t), &mut want);
            p.take(step, b, |r| assert_eq!(r, &want[..])).unwrap();
        }
    }

    #[test]
    #[ignore = "speed measurement"]
    fn speed() {
        let x = std::fs::read(std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more")).unwrap();
        for t in [1024usize, 4096] {
            for a in [ArchConfig { coarse: 0, ..all() }, ArchConfig { copier: Copier::Off, ..all() }] {
                let n = x.len() / (t + 1);
                let mut out = vec![0u16; n * Layout::new(&a, t).len()];
                let s = std::time::Instant::now();
                fill(&a, &x, t + 1, n, t, &mut Finder::new(t), &mut out);
                let hit = out.iter().filter(|v| **v != 0).count();
                println!("T={t} {a:?}: {:.0} MB/s on one thread ({hit} entries)", x.len() as f64 / 1e6 / s.elapsed().as_secs_f64());
            }
        }
    }
}
