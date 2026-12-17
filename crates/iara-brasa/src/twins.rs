//! Twin windows: the same text with one thing broken.
//!
//! The cohesion loss trains on pairs (real window, twin); the probe measures,
//! on held-out text, how much more a trained model is surprised by each kind of
//! damage. Every corruption keeps the window length, so a twin and its original
//! are compared over the same number of bytes. Host-side, seeded, deterministic.

use std::collections::HashMap;

use crate::model::SimpleRng;

/// Shortest sentence that is moved, shuffled or replaced (bytes).
const MIN_SENTENCE: usize = 20;
/// Distance in windows that counts as "another document".
const FOREIGN_WINDOWS: usize = 16;

/// What is broken in a twin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corruption {
    /// Two whole sentences of the window trade places.
    SwapSentences,
    /// The words of one sentence in random order.
    ShuffleWords,
    /// One sentence replaced by a sentence of the same length from a distant window.
    ForeignSentence,
    /// One Portuguese determiner flipped to the gender its noun does not have.
    Agreement,
    /// A different window altogether (placebo: the pair shares no text).
    OtherWindow,
}

impl Corruption {
    /// The kinds measured by the probe.
    pub const PROBED: [Self; 4] = [Self::SwapSentences, Self::ShuffleWords, Self::ForeignSentence, Self::Agreement];

    /// Name used on the command line and in logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::SwapSentences => "swap",
            Self::ShuffleWords => "shuffle-words",
            Self::ForeignSentence => "foreign-sentence",
            Self::Agreement => "agreement",
            Self::OtherWindow => "other-window",
        }
    }

    /// Inverse of [`name`](Self::name).
    pub fn parse(s: &str) -> Option<Self> {
        [Self::SwapSentences, Self::ShuffleWords, Self::ForeignSentence, Self::Agreement, Self::OtherWindow]
            .into_iter().find(|c| c.name() == s)
    }
}

/// Uniform index below `n`.
fn below(rng: &mut SimpleRng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

/// Complete sentences of a window as `[start, end)`: text between two
/// boundaries (`.`, `!` or `?` before white space, or a line break), terminator
/// included. The cut first and last sentences do not count.
pub fn sentences(w: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut push = |s: Option<usize>, e: usize| {
        if let Some(s) = s.filter(|s| e >= s + MIN_SENTENCE) { out.push((s, e)); }
    };
    let mut i = 0;
    while i < w.len() {
        let end = match w[i] {
            b'\n' => Some(i),
            b'.' | b'!' | b'?' if i + 1 < w.len() && matches!(w[i + 1], b' ' | b'\n') => Some(i + 1),
            _ => None,
        };
        if let Some(e) = end {
            push(start, e);
            i = e;
            while i < w.len() && matches!(w[i], b' ' | b'\n') { i += 1; }
            start = Some(i);
        } else {
            i += 1;
        }
    }
    out
}

/// Sentences of a corpus by length, as `(window, offset)`.
pub struct SentencePool {
    by_len: HashMap<usize, Vec<(usize, usize)>>,
}

impl SentencePool {
    /// Index every complete sentence of every window.
    pub fn new(data: &[u8], window: usize) -> Self {
        let mut by_len: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for (k, w) in data.chunks_exact(window).enumerate() {
            for (s, e) in sentences(w) { by_len.entry(e - s).or_default().push((k, s)); }
        }
        Self { by_len }
    }
}

fn swap_sentences(w: &mut [u8], rng: &mut SimpleRng) -> bool {
    let s = sentences(w);
    if s.len() < 2 { return false; }
    let i = below(rng, s.len());
    let j = (i + 1 + below(rng, s.len() - 1)) % s.len();
    let ((a0, a1), (b0, b1)) = (s[i.min(j)], s[i.max(j)]);
    if w[a0..a1] == w[b0..b1] { return false; }
    let joined = [&w[b0..b1], &w[a1..b0], &w[a0..a1]].concat();
    w[a0..b1].copy_from_slice(&joined);
    true
}

fn shuffle_words(w: &mut [u8], rng: &mut SimpleRng) -> bool {
    let s: Vec<_> = sentences(w).into_iter()
        .filter(|&(a, b)| w[a..b].split(|c| *c == b' ').count() >= 5).collect();
    if s.is_empty() { return false; }
    let (a, b) = s[below(rng, s.len())];
    let mut words: Vec<Vec<u8>> = w[a..b].split(|c| *c == b' ').map(|x| x.to_vec()).collect();
    for i in (1..words.len()).rev() { words.swap(i, below(rng, i + 1)); }
    let joined = words.join(&b' ');
    if joined == w[a..b] { return false; }
    w[a..b].copy_from_slice(&joined);
    true
}

fn foreign_sentence(w: &mut [u8], k: usize, data: &[u8], window: usize, pool: &SentencePool, rng: &mut SimpleRng) -> bool {
    let s = sentences(w);
    let options: Vec<(usize, (usize, usize))> = s.iter().flat_map(|&(a, b)| {
        pool.by_len.get(&(b - a)).into_iter().flatten()
            .filter(|(q, _)| q.abs_diff(k) >= FOREIGN_WINDOWS).map(move |&src| (a, src))
    }).collect();
    if options.is_empty() { return false; }
    // First the sentence, then its replacement: long lists must not bias the choice.
    let starts: Vec<usize> = s.iter().map(|x| x.0).filter(|a| options.iter().any(|o| o.0 == *a)).collect();
    let a = starts[below(rng, starts.len())];
    let of: Vec<_> = options.iter().filter(|o| o.0 == a).collect();
    let (_, (q, o)) = *of[below(rng, of.len())];
    let len = s.iter().find(|x| x.0 == a).map(|x| x.1 - x.0).unwrap();
    let src = &data[q * window + o..q * window + o + len];
    if w[a..a + len] == *src { return false; }
    w[a..a + len].copy_from_slice(src);
    true
}

/// `(determiner, flipped, noun ending)`.
const DETERMINERS: [(&[u8], &[u8], &[u8]); 20] = [
    (b"o", b"a", b"o"), (b"a", b"o", b"a"), (b"os", b"as", b"os"), (b"as", b"os", b"as"),
    (b"do", b"da", b"o"), (b"da", b"do", b"a"), (b"dos", b"das", b"os"), (b"das", b"dos", b"as"),
    (b"no", b"na", b"o"), (b"na", b"no", b"a"), (b"nos", b"nas", b"os"), (b"nas", b"nos", b"as"),
    (b"pelo", b"pela", b"o"), (b"pela", b"pelo", b"a"), (b"pelos", b"pelas", b"os"), (b"pelas", b"pelos", b"as"),
    (b"deste", b"desta", b"o"), (b"desta", b"deste", b"a"), (b"neste", b"nesta", b"o"), (b"nesta", b"neste", b"a"),
];

fn agreement(w: &mut [u8], rng: &mut SimpleRng) -> bool {
    // (offset of the determiner, table row); the determiner and the next word
    // must both be complete and agree: "do governo", "nas escolas".
    let mut found: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while let Some(p) = w[i..].iter().position(|c| *c == b' ') {
        let a = i + p + 1;
        i = a;
        let Some(l) = w[a..].iter().position(|c| *c == b' ') else { break };
        let noun = &w[a + l + 1..];
        let Some(n) = noun.iter().position(|c| matches!(c, b' ' | b'.' | b',' | b';' | b'\n')) else { break };
        let noun = &noun[..n];
        if n < 4 || !noun.iter().all(|c| c.is_ascii_lowercase() || *c >= 128) { continue; }
        if let Some(r) = DETERMINERS.iter().position(|d| *d.0 == w[a..a + l] && noun.ends_with(d.2)) {
            found.push((a, r));
        }
    }
    if found.is_empty() { return false; }
    let (a, r) = found[below(rng, found.len())];
    let to = DETERMINERS[r].1;
    w[a..a + to.len()].copy_from_slice(to);
    true
}

/// Write the twin of window `k` of `data` into `out` (`window` bytes). Returns
/// `false`, with `out` equal to the original, when the corruption does not apply.
pub fn make_twin(data: &[u8], window: usize, k: usize, kind: Corruption, pool: Option<&SentencePool>,
                 rng: &mut SimpleRng, out: &mut [u8]) -> bool {
    out.copy_from_slice(&data[k * window..(k + 1) * window]);
    match kind {
        Corruption::SwapSentences => swap_sentences(out, rng),
        Corruption::ShuffleWords => shuffle_words(out, rng),
        Corruption::Agreement => agreement(out, rng),
        Corruption::ForeignSentence =>
            foreign_sentence(out, k, data, window, pool.expect("foreign sentences need a pool"), rng),
        Corruption::OtherWindow => {
            let n = data.len() / window;
            if n < 2 { return false; }
            let q = (k + 1 + below(rng, n - 1)) % n;
            out.copy_from_slice(&data[q * window..(q + 1) * window]);
            true
        }
    }
}

/// Training bytes with twins: for every group of `real` consecutive windows,
/// the group, then its twins in the same order. A window that cannot be broken
/// is its own twin: its two backward weights then add up to 1 and the pair
/// trains like a plain window. Returns the bytes and the number of real twins.
pub fn twin_corpus(data: &[u8], window: usize, real: usize, kind: Corruption, seed: u64) -> (Vec<u8>, usize) {
    let n = data.len() / window;
    let pool = (kind == Corruption::ForeignSentence).then(|| SentencePool::new(data, window));
    let mut rng = SimpleRng::new(seed ^ 0x7477_696e_735f_7631);
    let mut out = vec![0u8; 2 * n * window];
    let mut changed = 0;
    let mut at = 0;
    for g in (0..n).step_by(real) {
        let r = real.min(n - g);
        out[at..at + r * window].copy_from_slice(&data[g * window..(g + r) * window]);
        at += r * window;
        for k in g..g + r {
            changed += make_twin(data, window, k, kind, pool.as_ref(), &mut rng, &mut out[at..at + window]) as usize;
            at += window;
        }
    }
    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "fim da frase cortada. O governo aprovou a nova lei das escolas. \
        Os alunos voltaram para as aulas na segunda semana. A diretora falou do projeto da cidade! \
        Nada disso foi dito pelos jornais. E o texto acaba no meio de uma fra";

    fn sorted(b: &[u8]) -> Vec<u8> { let mut v = b.to_vec(); v.sort_unstable(); v }

    #[test]
    fn sentence_split() {
        let w = TEXT.as_bytes();
        let s: Vec<&str> = sentences(w).iter().map(|&(a, b)| std::str::from_utf8(&w[a..b]).unwrap()).collect();
        assert_eq!(s, ["O governo aprovou a nova lei das escolas.", "Os alunos voltaram para as aulas na segunda semana.",
            "A diretora falou do projeto da cidade!", "Nada disso foi dito pelos jornais."]);
    }

    #[test]
    fn corruptions_keep_length_and_change_text() {
        let w = TEXT.as_bytes();
        let mut rng = SimpleRng::new(3);
        for kind in [Corruption::SwapSentences, Corruption::ShuffleWords, Corruption::Agreement] {
            for _ in 0..50 {
                let mut t = vec![0; w.len()];
                assert!(make_twin(w, w.len(), 0, kind, None, &mut rng, &mut t), "{}", kind.name());
                assert_ne!(t, w);
                assert!(std::str::from_utf8(&t).is_ok());
                match kind {
                    Corruption::Agreement => assert!(t.iter().zip(w).filter(|(a, b)| a != b).count() <= 2),
                    _ => assert_eq!(sorted(&t), sorted(w)),
                }
            }
            assert_eq!(Corruption::parse(kind.name()), Some(kind));
        }
    }

    #[test]
    fn foreign_sentence_comes_from_far_away() {
        let w = 64;
        let mut data = Vec::new();
        for k in 0..40u8 {
            let mut x = format!("xx. {} sentence number here.", (b'a' + k % 26) as char).into_bytes();
            x.resize(w, b' ');
            data.extend(x);
        }
        let pool = SentencePool::new(&data, w);
        let mut rng = SimpleRng::new(5);
        let mut t = vec![0; w];
        for _ in 0..30 {
            if make_twin(&data, w, 0, Corruption::ForeignSentence, Some(&pool), &mut rng, &mut t) {
                assert_ne!(t[4], b'a');
                assert_eq!(t[5..], data[5..w]);
            }
        }
    }

    /// Look at real twins: `cargo test --lib show_real_twins -- --ignored --nocapture`.
    #[test]
    #[ignore = "prints examples from the local corpus"]
    fn show_real_twins() {
        let data = std::fs::read(std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more")).unwrap();
        let w = 1025;
        let data = &data[..data.len() / w * w];
        let pool = SentencePool::new(data, w);
        for kind in Corruption::PROBED {
            let mut rng = SimpleRng::new(1);
            let mut t = vec![0; w];
            let n = data.len() / w;
            let ok = (0..n).filter(|&k| make_twin(data, w, k, kind, Some(&pool), &mut rng, &mut t)).count();
            println!("== {}: {ok}/{n} windows", kind.name());
            for k in [10, 400, 900, 2000] {
                if !make_twin(data, w, k, kind, Some(&pool), &mut rng, &mut t) { continue; }
                let o = &data[k * w..(k + 1) * w];
                let a = (0..w).find(|&i| o[i] != t[i]).unwrap();
                let b = (0..w).rfind(|&i| o[i] != t[i]).unwrap() + 1;
                let (a, b) = (a.saturating_sub(15), (b + 15).min(w));
                println!("- {}\n+ {}", String::from_utf8_lossy(&o[a..b]), String::from_utf8_lossy(&t[a..b]));
            }
        }
    }

    #[test]
    fn corpus_layout_and_determinism() {
        let w = TEXT.len();
        let data = TEXT.repeat(5).into_bytes();
        let (a, changed) = twin_corpus(&data, w, 2, Corruption::SwapSentences, 1);
        assert_eq!((a.len(), changed), (10 * w, 5));
        // Groups: [0 1 | 0' 1'] [2 3 | 2' 3'] [4 | 4'].
        for (pos, k) in [(0, 0), (1, 1), (4, 2), (5, 3), (8, 4)] {
            assert_eq!(a[pos * w..(pos + 1) * w], data[k * w..(k + 1) * w]);
        }
        for pos in [2, 3, 6, 7, 9] { assert_ne!(a[pos * w..(pos + 1) * w], data[..w]); }
        assert_eq!(a, twin_corpus(&data, w, 2, Corruption::SwapSentences, 1).0);
        assert_ne!(a, twin_corpus(&data, w, 2, Corruption::SwapSentences, 2).0);
    }
}
