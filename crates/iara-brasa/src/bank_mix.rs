//! The byte bank as a second predictor of the next byte, for mixing with the model and for training
//! the model together with the bank, so that it learns when to trust it.
//!
//! At every position the longest suffix of the text read so far that starts at a word start and occurs
//! in the bank is found ([`Matcher`], infini-gram style, at most `bank_voice::CAP` bytes). The bytes that
//! follow its occurrences give the bank's next-byte counts; the garimpo features say how much support
//! they have: occurrences `n`, and the share of distinct documents among a few evenly spread
//! occurrences (a phrase repeated by one site is one witness, the same phrase in many documents is many).
//!
//! Two consumers:
//! - per-byte statistics written to a file (`examples/joint.rs`), for the frozen-model measurement;
//! - side records of the copier in `bank` mode ([`window_records`]): per position the four most frequent
//!   next bytes with their shares, the remaining mass and the garimpo features, read by `bk_mix` in
//!   `kernels/brasa_arch.hip`, which mixes them with the model's distribution inside the loss.

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use crate::bank_voice::{Look, Matcher};
use crate::byte_memory::Index;

/// `u16` values per position in the side record of the bank copier (`BK_W` in the kernel).
pub const BANK_REC: usize = 13;
/// Most frequent next bytes kept per position.
pub const TOP: usize = 4;
/// Occurrences sampled for the share of distinct documents.
pub const DOC_SAMPLE: usize = 8;

/// Start offsets of the documents of a bank text (documents are separated by a blank line).
pub struct Docs {
    starts: Vec<u64>,
}

impl Docs {
    /// Scan `t` for blank lines with `threads` threads.
    pub fn scan(t: &[u8], threads: usize) -> Self {
        let threads = threads.max(1);
        let chunk = t.len().div_ceil(threads).max(1);
        let parts: Vec<Vec<u64>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads).map(|k| {
                let (a, b) = ((k * chunk).min(t.len()), ((k + 1) * chunk).min(t.len()));
                s.spawn(move || {
                    let mut v = Vec::new();
                    // A document starts at p when t[p - 2..p] == "\n\n".
                    for p in a.max(2)..b { if t[p - 1] == b'\n' && t[p - 2] == b'\n' && t[p] != b'\n' { v.push(p as u64) } }
                    v
                })
            }).collect();
            hs.into_iter().map(|h| h.join().expect("doc scan")).collect()
        });
        let mut starts = vec![0u64];
        for p in parts { starts.extend(p) }
        Self { starts }
    }

    /// Start offset of every document, ascending.
    pub fn starts(&self) -> &[u64] { &self.starts }

    /// Number of documents.
    pub fn len(&self) -> usize { self.starts.len() }

    /// Whether there is no document (never: the text start is one).
    pub fn is_empty(&self) -> bool { self.starts.is_empty() }

    /// Document holding text position `p`.
    pub fn of(&self, p: usize) -> usize { self.starts.partition_point(|&s| s as usize <= p) - 1 }
}

/// What the bank says about the next byte at one position.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Bytes of the matched suffix (0: nothing matched).
    pub len: u16,
    /// Distinct next bytes.
    pub distinct: u16,
    /// Occurrences of the suffix that have a next byte.
    pub n: u64,
    /// Distinct documents among up to [`DOC_SAMPLE`] evenly spread occurrences, divided by the sample.
    pub docfrac: f32,
    /// Entropy of the next-byte counts, bits.
    pub entropy: f32,
    /// The most frequent next bytes and their counts, most frequent first (count 0: unused).
    pub top: [(u8, u64); TOP],
}

/// Statistics of the current match of `m`, with the full counts.
pub fn stats(m: &Matcher, docs: Option<&Docs>) -> (Stats, Look) {
    let l = m.look();
    let mut s = Stats { len: l.len as u16, n: l.n, entropy: l.entropy as f32, ..Default::default() };
    if l.n == 0 { return (s, l) }
    s.distinct = l.counts.iter().filter(|&&c| c > 0).count() as u16;
    let mut order: Vec<(u64, u8)> = l.counts.iter().enumerate().filter(|x| *x.1 > 0).map(|(b, &c)| (c, b as u8)).collect();
    // Most frequent first, ties by byte value (deterministic).
    order.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for (k, &(c, b)) in order.iter().take(TOP).enumerate() { s.top[k] = (b, c) }
    s.docfrac = match (docs, m.range()) {
        (Some(d), Some((lo, hi))) => {
            let n = hi - lo;
            let k = n.min(DOC_SAMPLE);
            let ix = m.index();
            let mut ids = [usize::MAX; DOC_SAMPLE];
            for (j, id) in ids.iter_mut().take(k).enumerate() { *id = d.of(ix.at(lo + j * n / k)) }
            let v = &mut ids[..k];
            v.sort_unstable();
            let distinct = 1 + v.windows(2).filter(|w| w[0] != w[1]).count();
            distinct as f32 / k as f32
        }
        _ => 1.0,
    };
    (s, l)
}

/// Probability of byte `y` under the truncated bank distribution: the [`TOP`] bytes with their exact
/// shares, the rest of the mass spread evenly over the other bytes (what the side record carries).
pub fn truncated_p(s: &Stats, y: u8) -> f64 {
    if s.n == 0 { return 0.0 }
    let n = s.n as f64;
    let mut kept = 0u64;
    let mut used = 0usize;
    for &(b, c) in &s.top {
        if c == 0 { continue }
        if b == y { return c as f64 / n }
        kept += c;
        used += 1;
    }
    (s.n - kept) as f64 / n / (256 - used) as f64
}

/// Side record of one position: `[byte_k | 0x100]` x4, `share_k * 65535` x4, rest mass * 65535,
/// match length, `log2(n) * 1024`, distinct-document share * 65535, distinct next bytes. All zero when
/// nothing matched.
pub fn encode(s: &Stats, out: &mut [u16]) {
    out[..BANK_REC].fill(0);
    if s.n == 0 { return }
    let n = s.n as f64;
    let mut used = 0u32;
    for (k, &(b, c)) in s.top.iter().enumerate() {
        if c == 0 { continue }
        out[k] = b as u16 | 0x100;
        let q = (c as f64 / n * 65535.0).round() as u32;
        out[TOP + k] = q.min(65535) as u16;
        used += q;
    }
    out[2 * TOP] = 65535u32.saturating_sub(used) as u16;
    out[2 * TOP + 1] = s.len.max(1);
    out[2 * TOP + 2] = ((n.log2() * 1024.0).round() as u32).min(65535) as u16;
    out[2 * TOP + 3] = (s.docfrac as f64 * 65535.0).round() as u16;
    out[2 * TOP + 4] = s.distinct;
}

// ── The bank of the copier ──────────────────────────────────────────

/// A bank opened for the copier: index, documents, and a switch that silences it.
pub struct Bank {
    /// The container.
    pub index: Index,
    /// Its documents.
    pub docs: Docs,
    mute: AtomicBool,
}

static BANK: OnceLock<Bank> = OnceLock::new();

/// Open the bank used by copiers in `bank` mode (once per process).
pub fn set_bank(path: &Path, threads: usize) -> io::Result<&'static Bank> {
    if let Some(b) = BANK.get() { return Ok(b) }
    let index = Index::open(path)?;
    let docs = Docs::scan(index.text(), threads);
    let _ = BANK.set(Bank { index, docs, mute: AtomicBool::new(false) });
    Ok(BANK.get().expect("bank set"))
}

/// The bank of the copier, if one was opened.
pub fn bank() -> Option<&'static Bank> { BANK.get() }

/// Silence the bank (`true`): every position gets an empty record, so the copier's output is the
/// model's own distribution. Used to score a jointly trained model alone.
pub fn mute(on: bool) {
    if let Some(b) = BANK.get() { b.mute.store(on, Ordering::SeqCst) }
}

/// Default lag of the `bank_shifted` control, in bytes (config key `bank_lag`). The lag is a fixed value saved
/// with the model, so the record of a position does not depend on the window length: generation (windows that
/// grow byte by byte) reads the records training read. It was `min(t / 2, 256)`, which equals 256 for every
/// window of 512 bytes or more (all recorded runs) but made generation and training disagree on shorter windows
/// (gpu_arch `evaluation_and_generation_equal_training`).
pub const SHIFT_LAG: usize = 256;

/// Side records of one window `x` (`BANK_REC` values per position) into `out`. `lag` 0: the record of each
/// position. `lag > 0` (the `bank_shifted` control): position `j` gets the record of position `j - lag`
/// (empty before it), so the bank speaks about
/// a context that ended `lag` bytes earlier: nothing from after `j`, and nothing about the byte that follows `j`
/// beyond what the window's topic already says. Each record is a function of the window's bytes up to `j`.
pub fn window_records(x: &[u8], lag: usize, out: &mut [u16]) {
    let t = x.len();
    out[..BANK_REC * t].fill(0);
    let Some(b) = bank() else { panic!("copier in bank mode: no bank opened (bank_mix::set_bank / --bank)") };
    if b.mute.load(Ordering::SeqCst) { return }
    let mut m = Matcher::new(&b.index);
    // The byte before the window is unknown: a UTF-8 continuation byte in front keeps a word cut by the window start
    // from counting as a word start (it would be matched against real word starts of the bank).
    m.push(0x80);
    for j in 0..t {
        m.push(x[j]);
        if j + lag >= t { continue }
        let (s, _) = stats(&m, Some(&b.docs));
        encode(&s, &mut out[(j + lag) * BANK_REC..(j + lag + 1) * BANK_REC]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn docs_and_truncation() {
        let t = b"ab\n\ncd ef\n\n\ngh";
        let d = Docs::scan(t, 3);
        assert_eq!(d.starts, vec![0, 4, 12]);
        assert_eq!((d.of(0), d.of(3), d.of(4), d.of(11), d.of(13)), (0, 0, 1, 1, 2));
        let mut s = Stats { n: 10, len: 3, ..Default::default() };
        s.top = [(b'a', 5), (b'b', 3), (b'c', 1), (0, 0)];
        assert!((truncated_p(&s, b'a') - 0.5).abs() < 1e-12);
        assert!((truncated_p(&s, b'z') - 0.1 / 253.0).abs() < 1e-12);
        let total: f64 = (0..=255u8).map(|y| truncated_p(&s, y)).sum();
        assert!((total - 1.0).abs() < 1e-9);
        let mut r = [0u16; BANK_REC];
        encode(&s, &mut r);
        assert_eq!(&r[..4], &[b'a' as u16 | 0x100, b'b' as u16 | 0x100, b'c' as u16 | 0x100, 0]);
        assert_eq!(r[9], 3);
    }
}
