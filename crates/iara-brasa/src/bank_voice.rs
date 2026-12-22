//! The byte bank as a second voice.
//!
//! The bank is not a passage to copy. While BRASA writes, at every byte the
//! longest suffix of everything written so far (prompt + answer) that starts
//! at a word start and occurs in the bank is found (infini-gram style, capped
//! at [`CAP`] bytes). Every occurrence of that suffix is looked at, and the byte
//! that follows it is counted. The counts are the bank's next-byte
//! distribution, mixed with BRASA's: `p = (1 - w) p_brasa + w p_bank`.
//!
//! The suffix array holds only word starts, so only suffixes of the text that
//! start at a word start can be searched. The match is kept from one byte to
//! the next: appending a byte narrows the suffix array range (one binary search
//! pair inside the old range). When it empties, the match backs off to the next
//! word start, searched from scratch. A suffix that ever failed never matches
//! again (any extension of an absent string is absent), so each word start is
//! searched from scratch at most once.

use crate::answer_memory::range;
use crate::byte_memory::{byte_at, narrow, word_start, Index};

/// Longest suffix searched, in bytes (below `byte_memory::MAX_MATCH`).
pub const CAP: usize = 128;

/// What the bank says about the next byte.
#[derive(Clone, Debug)]
pub struct Look {
    /// Bytes of the matched suffix (0: nothing matched).
    pub len: usize,
    /// Where the matched suffix starts in the written text.
    pub start: usize,
    /// Occurrences of the suffix that have a next byte.
    pub n: u64,
    /// Next-byte counts over all occurrences.
    pub counts: [u64; 256],
    /// Entropy of the bank distribution, bits.
    pub entropy: f64,
}

impl Look {
    /// Probability of byte `b` under the bank (0 when nothing matched).
    pub fn p(&self, b: u8) -> f64 { if self.n == 0 { 0.0 } else { self.counts[b as usize] as f64 / self.n as f64 } }
}

/// Incremental longest-suffix matcher over one growing text.
pub struct Matcher<'a> {
    ix: &'a Index,
    /// The text written so far.
    pub s: Vec<u8>,
    starts: Vec<usize>,
    /// Smallest word start that may still match.
    floor: usize,
    /// Current match: start in `s`, suffix array range.
    cur: Option<(usize, usize, usize)>,
    /// Searches from scratch (for the speed report).
    pub scratch: u64,
}

impl<'a> Matcher<'a> {
    /// An empty text.
    pub fn new(ix: &'a Index) -> Self { Self { ix, s: Vec::new(), starts: Vec::new(), floor: 0, cur: None, scratch: 0 } }

    /// Append many bytes.
    pub fn feed(&mut self, bytes: &[u8]) { for &b in bytes { self.push(b) } }

    /// Suffix array range `[lo, hi)` of the current match, if any.
    pub fn range(&self) -> Option<(usize, usize)> { self.cur.map(|(_, lo, hi)| (lo, hi)) }

    /// The bank searched.
    pub fn index(&self) -> &'a Index { self.ix }

    /// Append one byte and update the longest matching suffix.
    pub fn push(&mut self, c: u8) {
        let i = self.s.len();
        self.s.push(c);
        if word_start(&self.s, i) { self.starts.push(i) }
        let n = self.s.len();
        if let Some((k, lo, hi)) = self.cur {
            let len = n - 1 - k;
            if len < CAP {
                let (a, b) = narrow(self.ix, lo, hi, len, c);
                if a < b { self.cur = Some((k, a, b)); return }
            }
            self.floor = k + 1;
        }
        self.cur = None;
        // Back off: the next word starts, longest suffix first.
        let from = self.starts.partition_point(|&k| k < self.floor);
        for j in from..self.starts.len() {
            let k = self.starts[j];
            if n - k > CAP { self.floor = k + 1; continue }
            self.scratch += 1;
            let (lo, hi) = range(self.ix, &self.s[k..]);
            if lo < hi { self.cur = Some((k, lo, hi)); return }
            self.floor = k + 1;
        }
    }

    /// Count the next byte over every occurrence of the current match.
    /// The entries of the range are sorted by that byte, so each distinct byte
    /// costs one binary search.
    pub fn look(&self) -> Look {
        let mut l = Look { len: 0, start: self.s.len(), n: 0, counts: [0; 256], entropy: 0.0 };
        let Some((k, lo, hi)) = self.cur else { return l };
        let len = self.s.len() - k;
        let t = self.ix.text();
        let mut i = lo;
        while i < hi {
            let c = byte_at(t, self.ix.at(i) + len);
            let (mut a, mut b) = (i + 1, hi);
            while a < b { let m = (a + b) / 2; if byte_at(t, self.ix.at(m) + len) <= c { a = m + 1 } else { b = m } }
            if c >= 0 { l.counts[c as usize] += (a - i) as u64; l.n += (a - i) as u64 }
            i = a;
        }
        l.len = len;
        l.start = k;
        if l.n > 0 {
            let n = l.n as f64;
            l.entropy = -l.counts.iter().filter(|&&x| x > 0).map(|&x| { let p = x as f64 / n; p * p.log2() }).sum::<f64>();
        }
        l
    }
}

/// How much the bank voice weighs at one byte.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// BRASA alone.
    Off,
    /// Fixed weight whenever something matched.
    Fixed(f64),
    /// Garimpo + stress (the design's main arm):
    /// `w = wmax * min(1, len / l0) * n / (n + k) * max(0, 1 - H_bank / hmax)`, and `w = 0` when BRASA's
    /// own entropy for this byte is below `theta` bits (no doubt, no consultation).
    Garimpo {
        /// Largest weight of the bank voice.
        wmax: f64,
        /// Match length (bytes) at which the length factor reaches 1.
        l0: f64,
        /// Count at which the support factor `n / (n + k)` reaches one half.
        k: f64,
        /// Bank entropy (bits) at which the weight falls to 0.
        hmax: f64,
        /// BRASA entropy (bits) below which the bank is not consulted.
        theta: f64,
    },
}

impl Rule {
    /// Parse `off`, `fixed:W` or `gar:WMAX,L0,K,HMAX,THETA`.
    pub fn parse(s: &str) -> Option<Rule> {
        if s == "off" { return Some(Rule::Off) }
        if let Some(w) = s.strip_prefix("fixed:") { return w.parse().ok().map(Rule::Fixed) }
        let v: Vec<f64> = s.strip_prefix("gar:")?.split(',').map(|x| x.parse().ok()).collect::<Option<_>>()?;
        (v.len() == 5).then(|| Rule::Garimpo { wmax: v[0], l0: v[1], k: v[2], hmax: v[3], theta: v[4] })
    }

    /// Weight of the bank given BRASA's entropy (bits) and the bank's match statistics.
    pub fn weight(&self, h_brasa: f64, len: usize, n: u64, h_bank: f64) -> f64 {
        if n == 0 { return 0.0 }
        match *self {
            Rule::Off => 0.0,
            Rule::Fixed(w) => w,
            Rule::Garimpo { wmax, l0, k, hmax, theta } => {
                if h_brasa < theta { return 0.0 }
                wmax * (len as f64 / l0).min(1.0) * (n as f64 / (n as f64 + k)) * (1.0 - h_bank / hmax).max(0.0)
            }
        }
    }
}

/// Softmax (f64) and entropy in bits of a logits row.
pub fn softmax(l: &[f32]) -> ([f64; 256], f64) {
    let mx = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let mut p = [0.0f64; 256];
    let mut z = 0.0;
    for (o, &v) in p.iter_mut().zip(l) { *o = (v as f64 - mx).exp(); z += *o }
    let mut h = 0.0;
    for o in p.iter_mut() { *o /= z; if *o > 0.0 { h -= *o * o.log2() } }
    (p, h)
}

/// A voice: a growing text and what its bank says about the next byte.
pub trait Voice {
    /// Append one byte.
    fn push(&mut self, c: u8);
    /// The bank's next-byte counts for the current text.
    fn look(&self) -> Look;
    /// The text written so far.
    fn written(&self) -> &[u8];
    /// Append many bytes.
    fn feed(&mut self, bytes: &[u8]) { for &b in bytes { self.push(b) } }
}

impl Voice for Matcher<'_> {
    fn push(&mut self, c: u8) { Matcher::push(self, c) }
    fn look(&self) -> Look { Matcher::look(self) }
    fn written(&self) -> &[u8] { &self.s }
}

/// SUGGESTION arm ("local voice"): the same longest-suffix voice, but over a small local text, the bank
/// windows found around the question's own runs (the left and right of every place the question's bytes
/// occur), so the continuation counts are conditioned on the question. Plain scans (the text is tens of KB).
pub struct Local {
    text: Vec<u8>,
    s: Vec<u8>,
    starts: Vec<usize>,
    floor: usize,
    cur: Option<usize>,
}

impl Local {
    /// A voice over `text`.
    pub fn new(text: Vec<u8>) -> Self { Self { text, s: Vec::new(), starts: Vec::new(), floor: 0, cur: None } }

    fn occurs(&self, pat: &[u8]) -> bool { pat.len() <= self.text.len() && self.text.windows(pat.len()).any(|w| w == pat) }
}

impl Voice for Local {
    fn push(&mut self, c: u8) {
        let i = self.s.len();
        self.s.push(c);
        if word_start(&self.s, i) { self.starts.push(i) }
        let n = self.s.len();
        if let Some(k) = self.cur {
            if n - k <= CAP && self.occurs(&self.s[k..]) { return }
            self.floor = k + 1;
        }
        self.cur = None;
        let from = self.starts.partition_point(|&k| k < self.floor);
        for j in from..self.starts.len() {
            let k = self.starts[j];
            if n - k <= CAP && self.occurs(&self.s[k..]) { self.cur = Some(k); return }
            self.floor = k + 1;
        }
    }

    fn look(&self) -> Look {
        let mut l = Look { len: 0, start: self.s.len(), n: 0, counts: [0; 256], entropy: 0.0 };
        let Some(k) = self.cur else { return l };
        let pat = &self.s[k..];
        for (i, w) in self.text.windows(pat.len()).enumerate() {
            if w == pat && i + pat.len() < self.text.len() { l.counts[self.text[i + pat.len()] as usize] += 1; l.n += 1 }
        }
        l.len = pat.len();
        l.start = k;
        if l.n > 0 {
            let n = l.n as f64;
            l.entropy = -l.counts.iter().filter(|&&x| x > 0).map(|&x| { let p = x as f64 / n; p * p.log2() }).sum::<f64>();
        }
        l
    }

    fn written(&self) -> &[u8] { &self.s }
}
