//! The bank voice that navigates from the question (N1) and the learned gate (N2).
//!
//! The plain voice (`bank_voice`) keys the bank on the longest suffix of what was written; the match almost
//! never reaches the question. Here every byte has three keys, each searched in its own corpus:
//!
//! - (a) ANCHOR: the corpus is the right side of every place where an answer pattern of the question's
//!   subject occurs in the bank ("capital do Paquistão é", "Brasil foi descoberto por", "receita de bolo
//!   de cenoura"), with a few bytes on the left. The key text is the anchor followed by the answer so far,
//!   so at the start of the answer the key is literally "capital do Paquistão é" + " Islam…"; later it backs
//!   off to the answer's own suffix, still only counted on the right of the anchor.
//! - (b) LOCAL: the corpus is the windows on both sides (left and right) of the question's subject strings
//!   and content words; the key text is the prompt followed by the answer so far.
//! - (c) PLAIN: the whole bank, prompt + answer so far (the previous voice).
//!
//! In each corpus the key is the longest suffix starting at a word start that occurs (incremental, as in
//! `bank_voice::Matcher`). The three counts are joined by interpolated Witten-Bell back-off with BRASA's
//! own distribution at the bottom, so one occurrence never gives probability 1:
//!
//! `q_c = (c_c + t_c p_brasa) / (n_c + t_c)`, `q_b = (c_b + t_b q_c) / (n_b + t_b)`, `p_bank = q_a = (c_a + t_a q_b) / (n_a + t_a)`
//!
//! where `c_x(y)` are the next-byte counts of tier x, `n_x` their sum and `t_x` the number of distinct next
//! bytes; a tier whose match is shorter than `lmin` bytes (or empty) is skipped (`q_x = q_below`).
//! The model then mixes `p = (1 - w) p_brasa + w p_bank`, w from the garimpo rule or the learned gate.

use std::collections::HashSet;

use crate::answer_memory::{question_plan, range};
use crate::bank_voice::{Look, CAP};
use crate::byte_memory::{is_stop, is_word, word_start, Index};

/// Separator between corpus windows (never in the text the model writes, never part of a word).
pub const SEP: u8 = 0x01;

/// A suffix array over word starts.
pub trait Sa: Sync {
    /// The text.
    fn txt(&self) -> &[u8];
    /// Text position of entry `i`.
    fn pos(&self, i: usize) -> usize;
    /// Entries.
    fn n_entries(&self) -> usize;
}

impl Sa for Index {
    fn txt(&self) -> &[u8] { self.text() }
    fn pos(&self, i: usize) -> usize { self.at(i) }
    fn n_entries(&self) -> usize { self.count }
}

/// A small in-memory corpus with its word-start suffix array (sorted on the first `CAP + 1` bytes).
pub struct LocalSa {
    /// The corpus: windows joined by [`SEP`].
    pub text: Vec<u8>,
    sa: Vec<u32>,
    /// Windows in the corpus.
    pub windows: usize,
    /// Weight of each window (word voice): idf² of the string it was found by, shared by that string's windows.
    pub weights: Vec<f32>,
}

impl LocalSa {
    /// Build over `text`.
    pub fn build(text: Vec<u8>, windows: usize) -> Self {
        let n = text.len();
        let mut sa: Vec<u32> = (0..n).filter(|&i| word_start(&text, i)).map(|i| i as u32).collect();
        sa.sort_unstable_by(|&a, &b| {
            let (a, b) = (a as usize, b as usize);
            text[a..(a + CAP + 1).min(n)].cmp(&text[b..(b + CAP + 1).min(n)])
        });
        Self { text, sa, windows, weights: vec![1.0; windows] }
    }
}

impl Sa for LocalSa {
    fn txt(&self) -> &[u8] { &self.text }
    fn pos(&self, i: usize) -> usize { self.sa[i] as usize }
    fn n_entries(&self) -> usize { self.sa.len() }
}

#[inline]
fn byte_at(t: &[u8], p: usize) -> i32 { if p < t.len() { t[p] as i32 } else { -1 } }

fn narrow<S: Sa + ?Sized>(ix: &S, lo: usize, hi: usize, d: usize, c: u8) -> (usize, usize) {
    let t = ix.txt();
    let c = c as i32;
    let (mut a, mut b) = (lo, hi);
    while a < b { let m = (a + b) / 2; if byte_at(t, ix.pos(m) + d) < c { a = m + 1 } else { b = m } }
    let first = a;
    let mut b = hi;
    while a < b { let m = (a + b) / 2; if byte_at(t, ix.pos(m) + d) <= c { a = m + 1 } else { b = m } }
    (first, a)
}

fn range_g<S: Sa + ?Sized>(ix: &S, pat: &[u8]) -> (usize, usize) {
    if pat.is_empty() || pat.len() > CAP { return (0, 0) }
    let t = ix.txt();
    let cmp = |p: usize| { let e = (p + pat.len()).min(t.len()); t[p..e].cmp(pat) };
    let (mut a, mut b) = (0usize, ix.n_entries());
    while a < b { let m = (a + b) / 2; if cmp(ix.pos(m)) == std::cmp::Ordering::Less { a = m + 1 } else { b = m } }
    let lo = a;
    let mut b = ix.n_entries();
    while a < b { let m = (a + b) / 2; if cmp(ix.pos(m)) != std::cmp::Ordering::Greater { a = m + 1 } else { b = m } }
    (lo, a)
}

/// Incremental longest word-start suffix matcher over any suffix array (as `bank_voice::Matcher`).
pub struct Gm<'a, S: Sa + ?Sized> {
    ix: &'a S,
    /// The key text so far.
    pub s: Vec<u8>,
    starts: Vec<usize>,
    floor: usize,
    cur: Option<(usize, usize, usize)>,
}

impl<'a, S: Sa + ?Sized> Gm<'a, S> {
    /// An empty key text.
    pub fn new(ix: &'a S) -> Self { Self { ix, s: Vec::new(), starts: Vec::new(), floor: 0, cur: None } }

    /// Append many bytes.
    pub fn feed(&mut self, b: &[u8]) { for &c in b { self.push(c) } }

    /// Append one byte.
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
        let from = self.starts.partition_point(|&k| k < self.floor);
        for j in from..self.starts.len() {
            let k = self.starts[j];
            if n - k > CAP { self.floor = k + 1; continue }
            let (lo, hi) = range_g(self.ix, &self.s[k..]);
            if lo < hi { self.cur = Some((k, lo, hi)); return }
            self.floor = k + 1;
        }
    }

    /// Next-byte counts over every occurrence of the current match (window ends and [`SEP`] not counted).
    pub fn look(&self) -> Look {
        let mut l = Look { len: 0, start: self.s.len(), n: 0, counts: [0; 256], entropy: 0.0 };
        let Some((k, lo, hi)) = self.cur else { return l };
        let len = self.s.len() - k;
        let t = self.ix.txt();
        let mut i = lo;
        while i < hi {
            let c = byte_at(t, self.ix.pos(i) + len);
            let (mut a, mut b) = (i + 1, hi);
            while a < b { let m = (a + b) / 2; if byte_at(t, self.ix.pos(m) + len) <= c { a = m + 1 } else { b = m } }
            if c >= 0 && c != SEP as i32 { l.counts[c as usize] += (a - i) as u64; l.n += (a - i) as u64 }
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

/// Corpus settings.
#[derive(Clone, Copy, Debug)]
pub struct NavSettings {
    /// Occurrences taken per anchor pattern (evenly spread over its suffix array range).
    pub a_take: usize,
    /// Bytes kept left / right of an anchor occurrence.
    pub a_left: usize,
    /// Bytes kept to the right of an anchor (after the pattern).
    pub a_right: usize,
    /// Occurrences per question string in the local corpus.
    pub b_take: usize,
    /// Bytes on each side in the local corpus.
    pub b_half: usize,
    /// Most windows per corpus.
    pub max_windows: usize,
    /// Anchor keys of tier (a): the answer patterns with the highest weights (1 = only the best one).
    pub anchors: usize,
}

impl Default for NavSettings {
    fn default() -> Self { Self { a_take: 300, a_left: 48, a_right: 400, b_take: 150, b_half: 300, max_windows: 3000, anchors: 1 } }
}

/// The question's corpora and the anchor used as the key of tier (a).
pub struct NavQuestion {
    /// Anchor pattern (no trailing space); empty when the question has none.
    pub anchor: String,
    /// All anchor keys used (the first is `anchor`).
    pub anchors: Vec<String>,
    /// Tier (a) corpus.
    pub a: LocalSa,
    /// Tier (b) corpus.
    pub b: LocalSa,
    /// Strings searched for (b).
    pub strings: Vec<String>,
}

fn cap_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() }
}

fn fnv(b: &[u8]) -> u64 { b.iter().fold(0xcbf29ce484222325u64, |h, &c| (h ^ c as u64).wrapping_mul(0x100000001b3)) }

/// Append windows `[p - left, p + right)` around `take` evenly spread occurrences of `pat` to `out`, skipping
/// duplicate windows (copies of the same web text).
fn gather(ix: &Index, pat: &[u8], take: usize, left: usize, right: usize, seen: &mut HashSet<u64>, out: &mut Vec<u8>, windows: &mut usize, max: usize) -> usize {
    let (lo, hi) = range(ix, pat);
    let m = hi - lo;
    if m == 0 { return 0 }
    let k = m.min(take);
    let t = ix.text();
    let w0 = *windows;
    for j in 0..k {
        if *windows >= max { break }
        let p = ix.at(lo + (j as u128 * m as u128 / k as u128) as usize);
        let a = p.saturating_sub(left);
        let b = (p + right).min(t.len());
        let w = &t[a..b];
        if !seen.insert(fnv(w)) { continue }
        out.extend(w.iter().map(|&c| if c == SEP { b' ' } else { c }));
        out.push(SEP);
        *windows += 1;
    }
    // Window weights: idf² of the pattern, split among the windows it brought.
    let added = *windows - w0;
    if added > 0 {
        let idf = ((ix.count as f64) / m as f64).ln().max(0.0) as f32;
        WEIGHTS.with(|v| v.borrow_mut().extend(std::iter::repeat(idf * idf / added as f32).take(added)));
    }
    m
}

thread_local! {
    static WEIGHTS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_weights() -> Vec<f32> { WEIGHTS.with(|v| std::mem::take(&mut *v.borrow_mut())) }

/// Build the corpora of question `q`.
pub fn nav_question(ix: &Index, q: &str, s: &NavSettings) -> NavQuestion {
    let plan = question_plan(q);
    // (a): answer patterns (not the bare subject).
    take_weights();
    let mut a_text = Vec::new();
    let (mut seen, mut wa) = (HashSet::new(), 0usize);
    let mut cands: Vec<(f64, String)> = Vec::new();
    for (p, w, role) in plan.patterns.iter() {
        if *role == "plain" { continue }
        let m = gather(ix, p.as_bytes(), s.a_take, s.a_left, p.len() + s.a_right, &mut seen, &mut a_text, &mut wa, s.max_windows);
        let t = p.trim_end().to_string();
        if m >= 2 && !cands.iter().any(|c| c.1 == t) { cands.push((*w, t)) }
    }
    // Highest weight first; equal weights keep the pattern order ("<subj> é" before "<subj> (" before "<subj>,").
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    // Only the most specific patterns (weight within 10 % of the best) are summed; generic ones ("capital é") dilute.
    let top = cands.first().map_or(0.0, |c| c.0);
    let anchors: Vec<String> = cands.into_iter().filter(|c| c.0 >= 0.9 * top).take(s.anchors.max(1)).map(|c| c.1).collect();
    let anchor = anchors.first().cloned().unwrap_or_default();
    let a_w = take_weights();
    // (b): both sides of the subject strings and the content words.
    let mut strings: Vec<String> = Vec::new();
    for x in plan.subjects.iter().chain(plan.keys.iter()) {
        for f in [x.clone(), cap_first(x)] { if !strings.contains(&f) { strings.push(f) } }
    }
    let mut b_text = Vec::new();
    let (mut seen, mut wb) = (HashSet::new(), 0usize);
    for x in &strings {
        gather(ix, x.as_bytes(), s.b_take, s.b_half, x.len() + s.b_half, &mut seen, &mut b_text, &mut wb, s.max_windows);
    }
    let b_w = take_weights();
    let (mut a, mut b) = (LocalSa::build(a_text, wa), LocalSa::build(b_text, wb));
    debug_assert_eq!(a_w.len(), wa);
    debug_assert_eq!(b_w.len(), wb);
    if a_w.len() == wa { a.weights = a_w }
    if b_w.len() == wb { b.weights = b_w }
    NavQuestion { anchor, anchors, a, b, strings }
}

/// The three matchers of one answer.
pub struct NavVoice<'a> {
    /// Tier (a): one matcher per anchor key, each anchor + answer.
    pub a: Vec<Gm<'a, LocalSa>>,
    /// Anchor key lengths.
    pub a_heads: Vec<usize>,
    /// After `looks`: whether the tier (a) count reaches into an anchor, and the matcher shown as its key.
    pub a_reach: std::cell::Cell<bool>,
    /// Matcher of tier (a) whose key is reported.
    pub a_pick: std::cell::Cell<usize>,
    /// Tier (b): prompt + answer, local corpus.
    pub b: Gm<'a, LocalSa>,
    /// Tier (c): prompt + answer, whole bank.
    pub c: Gm<'a, Index>,
    /// Length of the prompt key (bytes before the answer in `b.s` and `c.s`).
    pub p_head: usize,
    /// Length of the question part of the prompt key.
    pub q_head: usize,
}

impl<'a> NavVoice<'a> {
    /// Voices keyed on `nq` (a question's corpora and anchor) and `prompt`.
    pub fn new(ix: &'a Index, nq: &'a NavQuestion, prompt: &str) -> Self {
        let keys: Vec<&str> = if nq.anchors.is_empty() { vec![""] } else { nq.anchors.iter().map(|x| x.as_str()).collect() };
        let a: Vec<Gm<LocalSa>> = keys.iter().map(|k| { let mut g = Gm::new(&nq.a); g.feed(k.as_bytes()); g }).collect();
        let a_heads: Vec<usize> = keys.iter().map(|k| k.len()).collect();
        let mut b = Gm::new(&nq.b);
        b.feed(prompt.as_bytes());
        let mut c = Gm::new(ix);
        c.feed(prompt.as_bytes());
        let q_head = prompt.len().saturating_sub("\nResposta:".len());
        Self { a, a_heads, a_reach: std::cell::Cell::new(false), a_pick: std::cell::Cell::new(0), b, c, p_head: prompt.len(), q_head }
    }

    /// Append one answer byte to every key.
    pub fn push(&mut self, ch: u8) { for g in self.a.iter_mut() { g.push(ch) } self.b.push(ch); self.c.push(ch) }

    /// The three looks. Tier (a): the counts of every anchor key whose match reaches into its anchor are summed
    /// (navigating from all the question's answer patterns at once); when none reaches, the first key's match.
    pub fn looks(&self) -> [Look; 3] {
        let ls: Vec<Look> = self.a.iter().map(|g| g.look()).collect();
        let reach: Vec<usize> = (0..ls.len()).filter(|&j| ls[j].n > 0 && ls[j].start < self.a_heads[j]).collect();
        let a = if reach.is_empty() {
            self.a_reach.set(false);
            self.a_pick.set(0);
            ls[0].clone()
        } else {
            let mut l = ls[reach[0]].clone();
            let mut pick = reach[0];
            for &j in &reach[1..] {
                for i in 0..256 { l.counts[i] += ls[j].counts[i] }
                l.n += ls[j].n;
                if ls[j].len > ls[pick].len { pick = j }
            }
            l.len = ls[pick].len;
            l.start = ls[pick].start;
            let n = l.n as f64;
            l.entropy = -l.counts.iter().filter(|&&x| x > 0).map(|&x| { let p = x as f64 / n; p * p.log2() }).sum::<f64>();
            self.a_reach.set(true);
            self.a_pick.set(pick);
            l
        };
        [a, self.b.look(), self.c.look()]
    }

    /// The key text of a tier (3 anchor, 2 local, 1 plain) after `looks`.
    pub fn key(&self, tier: u8, looks: &[Look; 3]) -> &[u8] {
        match tier { 3 => &self.a[self.a_pick.get()].s[looks[0].start..], 2 => &self.b.s[looks[1].start..], 1 => &self.c.s[looks[2].start..], _ => &b""[..] }
    }
}

/// Distinct next bytes of a look.
pub fn distinct(l: &Look) -> usize { l.counts.iter().filter(|&&x| x > 0).count() }

/// Everything the mixture and the gate need at one byte.
#[derive(Clone, Copy, Debug, Default)]
pub struct NavStat {
    /// Highest tier used: 0 none, 1 plain (c), 2 local (b), 3 anchor (a).
    pub tier: u8,
    /// Match length and occurrences of that tier.
    pub len: usize,
    /// Occurrences of the highest tier.
    pub n: u64,
    /// Entropy (bits) of the smoothed bank distribution.
    pub h: f64,
    /// Whether the highest tier's key reaches into the question (anchor bytes for a, question for b/c).
    pub inq: bool,
    /// Length and occurrences per tier [a, b, c].
    pub lens: [usize; 3],
    /// Occurrences per tier.
    pub ns: [u64; 3],
}

/// Witten-Bell chain c -> b -> a over BRASA's `pb`; tiers matched on fewer than `lmin` bytes are skipped.
pub fn smooth(pb: &[f64; 256], looks: &[Look; 3], v: &NavVoice, lmin: usize) -> ([f64; 256], NavStat) {
    let mut q = *pb;
    let mut st = NavStat::default();
    for (ti, l) in [(2usize, &looks[2]), (1, &looks[1]), (0, &looks[0])] {
        st.lens[ti] = l.len;
        st.ns[ti] = l.n;
        if l.n == 0 || l.len < lmin { continue }
        let t = distinct(l) as f64;
        let n = l.n as f64;
        for i in 0..256 { q[i] = (l.counts[i] as f64 + t * q[i]) / (n + t) }
        st.tier = 3 - ti as u8;
        st.len = l.len;
        st.n = l.n;
        st.inq = match ti { 0 => v.a_reach.get(), _ => l.start < v.q_head };
    }
    st.h = -q.iter().filter(|&&x| x > 0.0).map(|&x| x * x.log2()).sum::<f64>();
    (q, st)
}

/// Number of gate features.
pub const NF: usize = 20;

/// Gate features at one byte (BRASA distribution with entropy `hb`, smoothed bank `pk`, stats, answer position).
pub fn features(pb: &[f64; 256], hb: f64, pk: &[f64; 256], st: &NavStat, pos: usize) -> [f32; NF] {
    let am = |p: &[f64; 256]| (0..256).fold(0, |b, i| if p[i] > p[b] { i } else { b });
    let (ib, ik) = (am(pb), am(pk));
    let ln = |n: u64| ((1.0 + n as f64).ln() / 16.0) as f32;
    let mut f = [0f32; NF];
    f[0] = (hb / 8.0) as f32;
    f[1] = pb[ib] as f32;
    f[2] = (st.h / 8.0) as f32;
    f[3] = ln(st.n);
    f[4] = (st.len as f32 / 32.0).min(4.0);
    f[5 + st.tier as usize] = 1.0;
    f[9] = st.inq as u8 as f32;
    f[10] = pb[ik] as f32;
    f[11] = pk[ik] as f32;
    for t in 0..3 { f[12 + t] = ln(st.ns[t]); f[15 + t] = (st.lens[t] as f32 / 32.0).min(4.0) }
    f[18] = pk[ib] as f32;
    f[19] = ((1.0 + pos as f64).ln() / 8.0) as f32;
    f
}

/// A tiny gate: `w = sigmoid(W2 tanh(W1 f + b1) + b2)` (hidden 0 = logistic `sigmoid(a·f + b)`).
#[derive(Clone, Debug)]
pub struct Gate {
    /// Hidden units (0: logistic).
    pub hidden: usize,
    /// First layer [hidden][NF] (or the logistic weights [NF] when hidden = 0).
    pub w1: Vec<f32>,
    /// First bias [hidden].
    pub b1: Vec<f32>,
    /// Second layer [hidden].
    pub w2: Vec<f32>,
    /// Output bias.
    pub b2: f32,
}

impl Gate {
    /// A gate with small seeded weights, starting near `w0`.
    pub fn new(hidden: usize, seed: u64, w0: f32) -> Self {
        let mut r = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut rnd = || { r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((r >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.4 };
        let b2 = (w0 / (1.0 - w0)).ln();
        if hidden == 0 { return Self { hidden, w1: (0..NF).map(|_| 0.0).collect(), b1: vec![], w2: vec![], b2 } }
        Self { hidden, w1: (0..hidden * NF).map(|_| rnd()).collect(), b1: vec![0.0; hidden], w2: (0..hidden).map(|_| rnd() * 0.5).collect(), b2 }
    }

    /// Weight of the bank.
    pub fn w(&self, f: &[f32; NF]) -> f32 { let (z, _) = self.forward(f); 1.0 / (1.0 + (-z).exp()) }

    fn forward(&self, f: &[f32; NF]) -> (f32, Vec<f32>) {
        if self.hidden == 0 { return (self.b2 + self.w1.iter().zip(f).map(|(a, b)| a * b).sum::<f32>(), vec![]) }
        let h: Vec<f32> = (0..self.hidden).map(|j| (self.b1[j] + self.w1[j * NF..(j + 1) * NF].iter().zip(f).map(|(a, b)| a * b).sum::<f32>()).tanh()).collect();
        (self.b2 + h.iter().zip(&self.w2).map(|(a, b)| a * b).sum::<f32>(), h)
    }

    /// Gradient of the mixture loss `-ln((1-w) pb + w pk)` at one byte, added into `g` (same layout as
    /// `params`); returns the loss in nats.
    pub fn grad(&self, f: &[f32; NF], pb: f32, pk: f32, g: &mut [f32]) -> f32 {
        let (z, h) = self.forward(f);
        let w = 1.0 / (1.0 + (-z).exp());
        let mix = ((1.0 - w) * pb + w * pk).max(1e-30);
        // dL/dz = -(pk - pb) * w (1 - w) / mix
        let dz = -(pk - pb) * w * (1.0 - w) / mix;
        if self.hidden == 0 {
            for i in 0..NF { g[i] += dz * f[i] }
            g[NF] += dz;
        } else {
            let hd = self.hidden;
            for j in 0..hd {
                let dh = dz * self.w2[j] * (1.0 - h[j] * h[j]);
                for i in 0..NF { g[j * NF + i] += dh * f[i] }
                g[hd * NF + j] += dh;
                g[hd * NF + hd + j] += dz * h[j];
            }
            g[hd * NF + 2 * hd] += dz;
        }
        -mix.ln()
    }

    /// Parameters, flat (w1, b1, w2, b2).
    pub fn params(&self) -> Vec<f32> { let mut v = self.w1.clone(); v.extend(&self.b1); v.extend(&self.w2); v.push(self.b2); v }

    /// Set from a flat vector.
    pub fn set(&mut self, v: &[f32]) {
        let (a, r) = v.split_at(self.w1.len());
        self.w1.copy_from_slice(a);
        let (b, r) = r.split_at(self.b1.len());
        self.b1.copy_from_slice(b);
        let (c, r) = r.split_at(self.w2.len());
        self.w2.copy_from_slice(c);
        self.b2 = r[0];
    }

    /// Text form: `hidden` then the flat parameters.
    pub fn save(&self) -> String { format!("{}\n{}\n", self.hidden, self.params().iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ")) }

    /// Parse [`Gate::save`].
    pub fn load(s: &str) -> Option<Self> {
        let mut l = s.lines();
        let hidden: usize = l.next()?.trim().parse().ok()?;
        let v: Vec<f32> = l.next()?.split_whitespace().map(|x| x.parse().ok()).collect::<Option<_>>()?;
        let mut g = Gate::new(hidden, 1, 0.5);
        if v.len() != g.params().len() { return None }
        g.set(&v);
        Some(g)
    }
}

/// Mixture weight rule.
#[derive(Clone, Debug)]
pub enum NavRule {
    /// BRASA alone.
    Off,
    /// Fixed weight when some tier matched.
    Fixed(f64),
    /// Garimpo + stress on the highest tier: `w = wmax * min(1, len/l0) * n/(n+k) * max(0, 1 - H/hmax)`, 0 when H_brasa < theta.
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
    /// Learned gate.
    Gate(Gate),
    /// Learned gate over the bank voice and the word voice (SUGGESTION).
    Gate2(Gate2),
}

impl NavRule {
    /// Weight at one byte.
    pub fn weight(&self, hb: f64, st: &NavStat, f: &[f32; NF]) -> f64 {
        if st.tier == 0 && !matches!(self, NavRule::Gate(_) | NavRule::Gate2(_)) { return 0.0 }
        match self {
            NavRule::Off => 0.0,
            NavRule::Fixed(w) => *w,
            NavRule::Garimpo { wmax, l0, k, hmax, theta } => {
                if hb < *theta { return 0.0 }
                wmax * (st.len as f64 / l0).min(1.0) * (st.n as f64 / (st.n as f64 + k)) * (1.0 - st.h / hmax).max(0.0)
            }
            NavRule::Gate(g) => g.w(f) as f64,
            NavRule::Gate2(_) => 0.0,
        }
    }

    /// Parse `off`, `fixed:W`, `gar:WMAX,L0,K,HMAX,THETA` or `gate:PATH`.
    pub fn parse(s: &str) -> Option<NavRule> {
        if s == "off" { return Some(NavRule::Off) }
        if let Some(w) = s.strip_prefix("fixed:") { return w.parse().ok().map(NavRule::Fixed) }
        if let Some(p) = s.strip_prefix("gate:") { return Gate::load(&std::fs::read_to_string(p).ok()?).map(NavRule::Gate) }
        if let Some(p) = s.strip_prefix("gate2:") { return Gate2::load(&std::fs::read_to_string(p).ok()?).map(NavRule::Gate2) }
        let v: Vec<f64> = s.strip_prefix("gar:")?.split(',').map(|x| x.parse().ok()).collect::<Option<_>>()?;
        (v.len() == 5).then(|| NavRule::Garimpo { wmax: v[0], l0: v[1], k: v[2], hmax: v[3], theta: v[4] })
    }
}

// ───────────────────────── word voice (SUGGESTION, "garimpo for the noise") ─────────────────────────

/// Words found on the left and right of the question's strings (both corpora), scored by garimpo/PMI against the
/// whole bank: `score(w) = df(w) * ln((df(w) / W) / (f(w) / bank_words))`, `df` = summed weights of the windows holding w
/// (a window weighs idf² of the string that found it, split among that string's windows; W = all weights),
/// `f` = bank word starts beginning with w. Words of the question and stop words are left out; the best `K` positive
/// scores are kept. While writing, at a word start the voice proposes the first bytes of its words, inside a word the
/// next byte of the words that continue the written prefix, weights = scores.
#[derive(Clone, Debug, Default)]
pub struct WordList {
    /// (word, score), best first.
    pub words: Vec<(Vec<u8>, f64)>,
}

/// Candidate words of a question from its corpora.
pub fn word_list(ix: &Index, nq: &NavQuestion, q: &str, k: usize) -> WordList {
    use std::collections::HashMap;
    let qlow = q.to_lowercase();
    let qwords: HashSet<String> = qlow.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect();
    let mut df: HashMap<&[u8], f64> = HashMap::new();
    let mut cnt: HashMap<&[u8], u32> = HashMap::new();
    let mut windows = 0f64;
    for c in [&nq.a, &nq.b] {
        for (wi, w) in c.text.split(|&b| b == SEP).enumerate() {
            if w.is_empty() || wi >= c.weights.len() { continue }
            let wt = c.weights[wi] as f64;
            windows += wt;
            let mut seen: HashSet<&[u8]> = HashSet::new();
            let mut i = 0;
            while i < w.len() {
                if word_start(w, i) {
                    let mut e = i + 1;
                    while e < w.len() && is_word(w[e]) { e += 1 }
                    // A word cut by the window edge is not counted.
                    if i > 0 && e < w.len() && (3..=40).contains(&(e - i)) { seen.insert(&w[i..e]); }
                    i = e;
                } else { i += 1 }
            }
            for x in seen { *df.entry(x).or_default() += wt; *cnt.entry(x).or_default() += 1 }
        }
    }
    let mut c: Vec<(&[u8], f64)> = df.into_iter().filter(|&(w, _)| cnt[w] >= 2 && !is_stop(w) && std::str::from_utf8(w).map_or(false, |t| !qwords.contains(&t.to_lowercase()))).collect();
    c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(b.0)));
    c.truncate(400);
    let total = ix.count as f64;
    let mut words: Vec<(Vec<u8>, f64)> = c.into_iter().filter_map(|(w, d)| {
        let (lo, hi) = range(ix, w);
        let f = (hi - lo).max(1) as f64;
        let s = d * ((d / windows.max(1e-9)) / (f / total)).ln();
        (s > 0.0).then(|| (w.to_vec(), s))
    }).collect();
    words.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    words.truncate(k);
    WordList { words }
}

/// The words right after the anchors in the anchor corpus ("capital do Paquistão, Islamabad" -> Islamabad), with their
/// share of all such words (at most 3 non-word bytes between the anchor and the word; stop words skipped).
pub fn anchor_words(nq: &NavQuestion, k: usize) -> Vec<(Vec<u8>, f64)> {
    use std::collections::HashMap;
    let t = &nq.a.text;
    let mut c: HashMap<Vec<u8>, f64> = HashMap::new();
    let mut total = 0.0f64;
    for an in &nq.anchors {
        let a = an.as_bytes();
        if a.is_empty() || a.len() > t.len() { continue }
        let mut i = 0;
        while i + a.len() <= t.len() {
            if &t[i..i + a.len()] == a {
                let mut j = i + a.len();
                let mut gap = 0;
                while j < t.len() && !is_word(t[j]) && t[j] != SEP && gap < 3 { j += 1; gap += 1 }
                if j < t.len() && is_word(t[j]) {
                    let mut e = j;
                    while e < t.len() && is_word(t[e]) { e += 1 }
                    let w = &t[j..e];
                    if e < t.len() && w.len() >= 2 && !is_stop(w) { *c.entry(w.to_vec()).or_default() += 1.0; total += 1.0 }
                }
                i += a.len();
            } else { i += 1 }
        }
    }
    let mut v: Vec<(Vec<u8>, f64)> = c.into_iter().map(|(w, n)| (w, n / total.max(1.0))).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    v.truncate(k);
    v
}

/// What the word voice says about the next byte.
#[derive(Clone, Copy, Debug)]
pub struct WordLook {
    /// Distribution (zero when inactive).
    pub p: [f64; 256],
    /// Whether some candidate word continues here.
    pub active: bool,
    /// Candidates that continue.
    pub n: usize,
    /// Length of the written prefix of the current word.
    pub prefix: usize,
}

impl WordList {
    /// The next-byte proposal after `written` (the answer so far).
    pub fn look(&self, written: &[u8]) -> WordLook {
        let mut l = WordLook { p: [0.0; 256], active: false, n: 0, prefix: 0 };
        let mut k = written.len();
        while k > 0 && is_word(written[k - 1]) { k -= 1 }
        let u = &written[k..];
        // Inside a word that did not start at a word start (e.g. after a digit glued to letters): still fine.
        let mut z = 0.0;
        for (w, s) in &self.words {
            if w.len() > u.len() && w.starts_with(u) { l.p[w[u.len()] as usize] += s; z += s; l.n += 1 }
        }
        if z > 0.0 { for x in l.p.iter_mut() { *x /= z } l.active = true }
        l.prefix = u.len();
        l
    }
}

/// Number of word-voice features.
pub const NW: usize = 6;

/// Word-voice features: active, log candidates, prefix length, max p_word, p_brasa(argmax p_word), p_word(argmax p_brasa).
pub fn word_features(pb: &[f64; 256], wl: &WordLook) -> [f32; NW] {
    let am = |p: &[f64; 256]| (0..256).fold(0, |b, i| if p[i] > p[b] { i } else { b });
    if !wl.active { return [0.0; NW] }
    let (ib, iw) = (am(pb), am(&wl.p));
    [1.0, ((1.0 + wl.n as f64).ln() / 4.0) as f32, (wl.prefix as f32 / 8.0).min(2.0), wl.p[iw] as f32, pb[iw] as f32, wl.p[ib] as f32]
}

/// Gate over two voices: `w = sigmoid(z1)` (weight of the voices against BRASA), `v = sigmoid(z2)` (word voice against the
/// bank voice) from one tanh hidden layer: `p = (1 - w) p_brasa + w ((1 - v) p_bank + v p_word)`; v = 0 when the word voice
/// is inactive.
#[derive(Clone, Debug)]
pub struct Gate2 {
    /// Hidden units.
    pub hidden: usize,
    /// [hidden][NF + NW], then b1 [hidden], then w2 [2][hidden], then b2 [2].
    pub p: Vec<f32>,
}

impl Gate2 {
    const NI: usize = NF + NW;

    /// Seeded small weights; starts at w = w0, v = 0.5.
    pub fn new(hidden: usize, seed: u64, w0: f32) -> Self {
        let mut r = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut rnd = || { r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((r >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.4 };
        let mut p: Vec<f32> = (0..hidden * Self::NI).map(|_| rnd()).collect();
        p.extend(std::iter::repeat(0.0).take(hidden));
        p.extend((0..2 * hidden).map(|_| rnd() * 0.5));
        p.push((w0 / (1.0 - w0)).ln());
        p.push(0.0);
        Self { hidden, p }
    }

    fn forward(&self, x: &[f32]) -> (f32, f32, Vec<f32>) {
        let (hd, ni) = (self.hidden, Self::NI);
        let h: Vec<f32> = (0..hd).map(|j| (self.p[hd * ni + j] + self.p[j * ni..(j + 1) * ni].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).tanh()).collect();
        let o = hd * ni + hd;
        let z1 = self.p[o + 2 * hd] + (0..hd).map(|j| self.p[o + j] * h[j]).sum::<f32>();
        let z2 = self.p[o + 2 * hd + 1] + (0..hd).map(|j| self.p[o + hd + j] * h[j]).sum::<f32>();
        (z1, z2, h)
    }

    fn input(f: &[f32; NF], fw: &[f32; NW]) -> Vec<f32> { let mut x = f.to_vec(); x.extend_from_slice(fw); x }

    /// (w, v); v = 0 when the word voice is inactive (`fw[0] == 0`).
    pub fn wv(&self, f: &[f32; NF], fw: &[f32; NW]) -> (f32, f32) {
        let (z1, z2, _) = self.forward(&Self::input(f, fw));
        let sg = |z: f32| 1.0 / (1.0 + (-z).exp());
        (sg(z1), if fw[0] > 0.0 { sg(z2) } else { 0.0 })
    }

    /// Gradient of `-ln p(y)` added into `g`; returns the loss in nats.
    pub fn grad(&self, f: &[f32; NF], fw: &[f32; NW], pb: f32, pk: f32, pw: f32, g: &mut [f32]) -> f32 {
        let x = Self::input(f, fw);
        let (z1, z2, h) = self.forward(&x);
        let sg = |z: f32| 1.0 / (1.0 + (-z).exp());
        let w = sg(z1);
        let active = fw[0] > 0.0;
        let v = if active { sg(z2) } else { 0.0 };
        let pv = (1.0 - v) * pk + v * pw;
        let mix = ((1.0 - w) * pb + w * pv).max(1e-30);
        let dz1 = -(pv - pb) / mix * w * (1.0 - w);
        let dz2 = if active { -w * (pw - pk) / mix * v * (1.0 - v) } else { 0.0 };
        let (hd, ni) = (self.hidden, Self::NI);
        let o = hd * ni + hd;
        for j in 0..hd {
            let dh = (dz1 * self.p[o + j] + dz2 * self.p[o + hd + j]) * (1.0 - h[j] * h[j]);
            for i in 0..ni { g[j * ni + i] += dh * x[i] }
            g[hd * ni + j] += dh;
            g[o + j] += dz1 * h[j];
            g[o + hd + j] += dz2 * h[j];
        }
        g[o + 2 * hd] += dz1;
        g[o + 2 * hd + 1] += dz2;
        -mix.ln()
    }

    /// Text form.
    pub fn save(&self) -> String { format!("gate2 {}\n{}\n", self.hidden, self.p.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(" ")) }

    /// Parse [`Gate2::save`].
    pub fn load(s: &str) -> Option<Self> {
        let mut l = s.lines();
        let hidden: usize = l.next()?.strip_prefix("gate2 ")?.trim().parse().ok()?;
        let p: Vec<f32> = l.next()?.split_whitespace().map(|x| x.parse().ok()).collect::<Option<_>>()?;
        (p.len() == Gate2::new(hidden, 1, 0.5).p.len()).then_some(Self { hidden, p })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_sa_matches_brute_force() {
        let text = b"a capital do Paquistao e Islamabad\x01a capital da Franca e Paris\x01capital do Paquistao e Islamabad, uma cidade".to_vec();
        let sa = LocalSa::build(text.clone(), 3);
        for pat in [&b"capital"[..], b"capital do", b"Islamabad", b"e ", b"Paris", b"zz"] {
            let (lo, hi) = range_g(&sa, pat);
            let brute = (0..text.len()).filter(|&i| word_start(&text, i) && text[i..].starts_with(pat)).count();
            assert_eq!(hi - lo, brute, "{:?}", std::str::from_utf8(pat));
        }
        let mut m = Gm::new(&sa);
        m.feed(b"capital do Paquistao e Isl");
        let l = m.look();
        assert_eq!(l.len, "capital do Paquistao e Isl".len());
        assert_eq!(l.n, 2);
        assert_eq!(l.counts[b'a' as usize], 2);
    }

    #[test]
    fn gate2_gradient_matches_finite_difference() {
        let mut g = Gate2::new(5, 3, 0.3);
        let mut f = [0f32; NF];
        for (i, x) in f.iter_mut().enumerate() { *x = (i as f32 * 0.37).sin() }
        let fw = [1.0, 0.5, 0.2, 0.6, 0.1, 0.3];
        let (pb, pk, pw) = (0.2f32, 0.5f32, 0.8f32);
        let mut grad = vec![0f32; g.p.len()];
        g.grad(&f, &fw, pb, pk, pw, &mut grad);
        let p0 = g.p.clone();
        for i in [0usize, 7, p0.len() - 3, p0.len() - 2, p0.len() - 1] {
            let mut d = vec![0f32; p0.len()];
            g.p[i] += 1e-3;
            let up = g.grad(&f, &fw, pb, pk, pw, &mut d);
            g.p[i] -= 2e-3;
            let dn = g.grad(&f, &fw, pb, pk, pw, &mut d);
            g.p = p0.clone();
            let fd = (up - dn) / 2e-3;
            assert!((fd - grad[i]).abs() < 2e-3, "param {i}: fd {fd} grad {}", grad[i]);
        }
    }

    #[test]
    fn word_list_look() {
        let wl = WordList { words: vec![(b"Islamabad".to_vec(), 3.0), (b"Karachi".to_vec(), 1.0)] };
        let l = wl.look(b" ");
        assert!(l.active && (l.p[b'I' as usize] - 0.75).abs() < 1e-9);
        let l = wl.look(b" Isl");
        assert!((l.p[b'a' as usize] - 1.0).abs() < 1e-9);
        assert!(!wl.look(b" Islamabad").active);
    }

    #[test]
    fn gate_gradient_matches_finite_difference() {
        for hidden in [0usize, 4] {
            let mut g = Gate::new(hidden, 7, 0.3);
            let mut f = [0f32; NF];
            for (i, x) in f.iter_mut().enumerate() { *x = (i as f32 * 0.37).sin() }
            if hidden == 0 { let p: Vec<f32> = (0..NF + 1).map(|i| (i as f32 * 0.11).cos() * 0.3).collect(); g.set(&p) }
            let (pb, pk) = (0.2f32, 0.7f32);
            let mut grad = vec![0f32; g.params().len()];
            g.grad(&f, pb, pk, &mut grad);
            let p0 = g.params();
            for i in [0usize, 3, p0.len() - 1] {
                let mut p = p0.clone();
                p[i] += 1e-3;
                g.set(&p);
                let mut d = vec![0f32; p.len()];
                let up = g.grad(&f, pb, pk, &mut d);
                p[i] -= 2e-3;
                g.set(&p);
                let dn = g.grad(&f, pb, pk, &mut d);
                g.set(&p0);
                let fd = (up - dn) / 2e-3;
                assert!((fd - grad[i]).abs() < 2e-3, "hidden {hidden} param {i}: fd {fd} grad {}", grad[i]);
            }
        }
    }
}
