//! Answer candidates from the bank with more anchors per question and garimpo support (SUGGESTION N6).
//!
//! The N5 candidates come from words to the right of one anchor ("capital do Paquistão,"). Many answers sit on the
//! other side of a different phrasing: "Islamabad é a capital do Paquistão", "Machado de Assis escreveu Dom Casmurro",
//! "school (escola)". This module builds, for one question:
//! - anchors on both sides: the question plan's answer patterns (right), inverted "N de X" forms ("é a capital do X",
//!   left; "X tem como capital", right), "foi <participle> por" / "<verb> <object>" / "autor de <object>" for who
//!   questions, and translation forms ("escola em inglês é", "(escola)");
//! - one- and multi-word candidates next to every anchor occurrence (capitalised names are followed or walked back
//!   up to four words, "de/da/do" kept inside a name);
//! - garimpo support: a candidate pays for itself across independent sources. Occurrences are deduplicated by the
//!   bytes around them (copies of one web page count once), and
//!   `score = sum over anchors of log2(1 + documents) * ln(N / f) / ln(N)` (f = bank count of the candidate's first
//!   word), so a word seen once per anchor in many anchors beats a word repeated by one page or a generic word.
//!
//! Host only (memory-mapped bank).

use std::collections::{HashMap, HashSet};

use crate::answer_memory::{question_plan, range};
use crate::byte_memory::{is_stop, is_word, Index, MAX_MATCH};

/// Which side of the anchor the answer is expected on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The answer follows the anchor.
    Right,
    /// The answer precedes the anchor.
    Left,
}

/// One anchor pattern.
#[derive(Clone, Debug)]
pub struct Anchor {
    /// Bytes searched (starts at a word, no trailing space).
    pub bytes: String,
    /// Side of the answer.
    pub side: Side,
    /// Left anchors only: a ',' or '(' must sit between the candidate and the anchor.
    pub need_punct: bool,
}

/// One candidate with its garimpo support.
#[derive(Clone, Debug)]
pub struct GCand {
    /// Surface form (one or more words), most frequent spelling.
    pub text: Vec<u8>,
    /// Independent occurrences (deduplicated contexts) summed over anchors.
    pub docs: f64,
    /// Distinct anchors that produced it.
    pub n_anchors: usize,
    /// ln(N / f) / ln(N) of its first word.
    pub idf: f64,
    /// Words in the candidate.
    pub n_words: usize,
    /// Garimpo score.
    pub score: f64,
}

const LANGS: &[(&str, &str)] = &[
    ("inglês", "inglês"), ("inglesa", "inglês"), ("ingles", "inglês"), ("espanhol", "espanhol"), ("espanhola", "espanhol"),
    ("francês", "francês"), ("francesa", "francês"), ("italiano", "italiano"), ("italiana", "italiano"),
    ("alemão", "alemão"), ("alemã", "alemão"), ("português", "português"), ("portuguesa", "português"),
];
const CONNECT: &[&str] = &["de", "da", "do", "dos", "das", "e", "del", "van", "von", "y"];
const ARTS: &[&str] = &["o", "a", "os", "as", "um", "uma"];
const PREP_DE: &[&str] = &["de", "do", "da", "dos", "das"];

fn cap_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() }
}

fn toks(q: &str) -> Vec<String> {
    q.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-').to_string()).filter(|w| !w.is_empty()).collect()
}

fn participle(v: &str) -> Option<String> {
    let irregular = [("descobriu", "descoberto"), ("escreveu", "escrito"), ("fez", "feito"), ("abriu", "aberto"), ("compôs", "composto"), ("pôs", "posto")];
    if let Some(&(_, s)) = irregular.iter().find(|x| x.0 == v) { return Some(s.to_string()) }
    for (end, stem) in [("ou", "ado"), ("eu", "ido"), ("iu", "ido")] {
        if let Some(r) = v.strip_suffix(end) { return Some(format!("{r}{stem}")) }
    }
    None
}

fn agent(v: &str) -> Option<&'static str> {
    Some(match v {
        "escreveu" => "autor", "pintou" => "pintor", "compôs" => "compositor", "inventou" => "inventor", "criou" => "criador",
        "fundou" => "fundador", "descobriu" => "descobridor", "dirigiu" => "diretor", "esculpiu" => "escultor", "cantou" => "cantor",
        "construiu" => "construtor", "projetou" => "projetista", "desenhou" => "desenhista",
        _ => return None,
    })
}

/// The verb and the participle of an agent noun ("inventor" -> ("inventou", "inventado")).
fn agent_verb(n: &str) -> Option<(&'static str, &'static str)> {
    Some(match n {
        "autor" | "autora" | "escritor" | "escritora" => ("escreveu", "escrito"), "inventor" | "inventora" => ("inventou", "inventado"),
        "pintor" | "pintora" => ("pintou", "pintado"), "compositor" | "compositora" => ("compôs", "composto"),
        "criador" | "criadora" => ("criou", "criado"), "fundador" | "fundadora" => ("fundou", "fundado"),
        "descobridor" | "descobridora" => ("descobriu", "descoberto"), "diretor" | "diretora" => ("dirigiu", "dirigido"),
        "escultor" | "escultora" => ("esculpiu", "esculpido"), "arquiteto" | "arquiteta" => ("projetou", "projetado"),
        _ => return None,
    })
}

/// The word a translation question asks about, and the target (or source) language.
fn translation(q: &str) -> Option<(String, Option<&'static str>)> {
    let t = toks(q);
    let low: Vec<String> = t.iter().map(|w| w.to_lowercase()).collect();
    let lang = low.iter().find_map(|w| LANGS.iter().find(|l| l.0 == w).map(|l| l.1));
    if let Some(k) = low.iter().position(|w| w == "palavra") {
        let mut j = k + 1;
        if j < low.len() && LANGS.iter().any(|l| l.0 == low[j]) { j += 1 }
        if j < low.len() && low[j] == "para" { j += 1 }
        if j < t.len() && lang.is_some() && (std::env::var("TRANS_ONLY").is_ok() || !is_stop(low[j].as_bytes())) { return Some((t[j].clone(), lang)) }
    }
    let plan = question_plan(q);
    if plan.kind == "translate" { if let Some(s) = plan.subjects.first() { return Some((s.clone(), lang)) } }
    None
}

/// An inverted question: (X, article + space or "", N) for "X é a N de qual/que ...?" and "De que ... X é a N?".
fn inverted(q: &str) -> Option<(String, String, String)> {
    let t = toks(q);
    let low: Vec<String> = t.iter().map(|w| w.to_lowercase()).collect();
    let wh = |w: &str| ["qual", "que", "quais", "quê"].contains(&w);
    // "De que país Cartum é a capital?"
    if low.len() >= 6 && PREP_DE.contains(&low[0].as_str()) && wh(&low[1]) {
        let e = low.iter().position(|w| w == "é" || w == "foi")?;
        if e < 4 || e + 1 >= low.len() { return None }
        let x = t[3..e].join(" ");
        let (art, nw) = if ARTS.contains(&low[e + 1].as_str()) { (format!("{} ", low[e + 1]), &t[e + 2..]) } else { (String::new(), &t[e + 1..]) };
        if nw.is_empty() || nw.len() > 2 { return None }
        return Some((x, art, nw.join(" ")));
    }
    // "Cartum é a capital de qual país?"
    let e = low.iter().position(|w| w == "é" || w == "foi")?;
    if e == 0 || e > 4 { return None }
    let k = (e + 1..low.len()).find(|&k| PREP_DE.contains(&low[k].as_str()) && k + 1 < low.len() && wh(&low[k + 1]))?;
    let (art, s) = if ARTS.contains(&low[e + 1].as_str()) { (format!("{} ", low[e + 1]), e + 2) } else { (String::new(), e + 1) };
    if k <= s || k - s > 2 { return None }
    Some((t[..e].join(" "), art, t[s..k].join(" ")))
}

/// Anchors of question `q`, both sides.
pub fn anchors(q: &str) -> Vec<Anchor> {
    let plan = question_plan(q);
    let mut out: Vec<Anchor> = Vec::new();
    let mut add = |b: String, side: Side, need_punct: bool| {
        let b = b.trim().to_string();
        if b.len() < 3 || b.len() > MAX_MATCH || !b.as_bytes()[0].is_ascii_alphanumeric() && b.as_bytes()[0] < 0x80 { return }
        if !out.iter().any(|a| a.bytes == b && a.side == side) { out.push(Anchor { bytes: b, side, need_punct }) }
    };
    // Translation questions: only translation forms. "mãe é", "mãe," (definition patterns of the word itself) bring its
    // Portuguese neighbours ("mulher", "pai"), never its translation (SUGGESTION N10, env TRANS_ONLY=1).
    let trans = translation(q);
    if trans.is_some() && std::env::var("TRANS_ONLY").is_ok() {
        let (s, lang) = trans.unwrap();
        for sf in [s.clone(), cap_first(&s), s.to_lowercase()] {
            if let Some(l) = lang {
                for tail in [" é", ":", " -", " =", ", ", " se diz", " se escreve", " (", " é traduzido como"] { add(format!("{sf} em {l}{tail}"), Side::Right, false) }
                add(format!("{sf}, em {l},"), Side::Right, false);
                add(format!("{sf} ({l}"), Side::Right, false);
                add(format!("{sf} (em {l}"), Side::Right, false);
                add(format!("{sf} em {l}"), Side::Left, true);
            }
            for tail in [" =", " (", " é traduzido como", " se traduz como", " traduz-se", " significa", " quer dizer"] { add(format!("{sf}{tail}"), Side::Right, false) }
            add(format!("{sf})"), Side::Left, true);
            add(format!("{sf} ="), Side::Left, false);
            if std::env::var("REV").is_ok() { rev_translation(&sf, &mut add) }
        }
        return out;
    }
    // Inverted questions (SUGGESTION N11, env INV=1): "Cartum é a capital de qual país?", "De que país Cartum é a capital?",
    // "Indiano é o gentílico de que lugar?" -> the answer follows "Cartum é a capital do", "Cartum, capital do", ...
    if std::env::var("INV").is_ok() {
        if let Some((x, art, n)) = inverted(q) {
            for xf in [x.clone(), cap_first(&x)] {
                for p in ["do", "da", "de", "dos", "das"] {
                    add(format!("{xf} é {art}{n} {p}"), Side::Right, false);
                    add(format!("{xf}, {art}{n} {p}"), Side::Right, false);
                    add(format!("{xf}, {n} {p}"), Side::Right, false);
                    add(format!("{xf} ({n} {p}"), Side::Right, false);
                    add(format!("{xf} foi {art}{n} {p}"), Side::Right, false);
                }
            }
            return out;
        }
    }
    // The plan's answer patterns (right side), only those of the most specific subject: "capital foi" (from the
    // shorter subject "capital") would bring every capital of the bank.
    let main = plan.subjects.first().map(|s| s.to_lowercase()).unwrap_or_default();
    for (p, _, role) in &plan.patterns { if *role != "plain" && (main.is_empty() || p.to_lowercase().contains(&main) || *role == "who") { add(p.clone(), Side::Right, false) } }
    // Inverted "N de X": "capital do Paquistão" -> "é a capital do Paquistão" (left), "Paquistão tem como capital" (right).
    for s in plan.subjects.iter().take(2) {
        let w: Vec<&str> = s.split(' ').collect();
        let Some(k) = w.iter().position(|x| PREP_DE.contains(&x.to_lowercase().as_str())) else { continue };
        if k == 0 || k > 3 || k + 1 >= w.len() { continue }
        let n = w[..k].join(" ");
        let p = w[k];
        let mut xw = &w[k + 1..];
        while xw.first().is_some_and(|x| ARTS.contains(&x.to_lowercase().as_str())) { xw = &xw[1..] }
        if xw.is_empty() { continue }
        let x = xw.join(" ");
        for nf in [n.clone(), cap_first(&n)] {
            for tail in [" é", ":", " =", " -", " ("] { add(format!("{nf} {p} {x}{tail}"), Side::Right, false) }
        }
        for xf in [x.clone(), cap_first(&x)] {
            add(format!("{xf} tem como {n}"), Side::Right, false);
            add(format!("{xf} tem {n}"), Side::Right, false);
            add(format!("{xf} tem como sua {n}"), Side::Right, false);
        }
        for art in ["a ", "o ", ""] {
            add(format!("é {art}{n} {p} {x}"), Side::Left, false);
            add(format!("foi {art}{n} {p} {x}"), Side::Left, false);
            add(format!("são {art}{n} {p} {x}"), Side::Left, false);
        }
        add(format!("{n} {p} {x}"), Side::Left, true);
        // Reversed and "official" forms (SUGGESTION nav2 arm 1, env REV=1): "moeda oficial do Japão é",
        // "Paquistão, cuja capital é", "a moeda oficial do Japão" (left), and for an agent noun the passive and the
        // verb: "inventor do telefone" -> "telefone foi inventado por" (right), "inventou o telefone" (left).
        if std::env::var("REV").is_ok() {
            for nf in [n.clone(), cap_first(&n)] {
                for tail in [" é", ":", " -", " ("] { add(format!("{nf} oficial {p} {x}{tail}"), Side::Right, false) }
            }
            for xf in [x.clone(), cap_first(&x)] {
                add(format!("{xf}, cuja {n} é"), Side::Right, false);
                add(format!("{xf}, cujo {n} é"), Side::Right, false);
                add(format!("{xf} (cuja {n} é"), Side::Right, false);
                add(format!("{xf} ({n}:"), Side::Right, false);
            }
            for art in ["a ", "o ", ""] { add(format!("é {art}{n} oficial {p} {x}"), Side::Left, false) }
            add(format!("{n} oficial {p} {x}"), Side::Left, true);
            if let Some((verb, pp)) = agent_verb(&n.to_lowercase()) {
                let art = match p.to_lowercase().as_str() { "do" => "o ", "da" => "a ", "dos" => "os ", "das" => "as ", _ => "" };
                let fem = pp.strip_suffix('o').map(|r| format!("{r}a")).unwrap_or_default();
                for xf in [x.clone(), cap_first(&x)] {
                    for v in [pp, fem.as_str()] { if !v.is_empty() { add(format!("{xf} foi {v} por"), Side::Right, false); add(format!("{xf}, {v} por"), Side::Right, false); add(format!("{xf} foi {v} pel"), Side::Right, false) } }
                    add(format!("{xf} é de autoria de"), Side::Right, false);
                    add(format!("{xf}, de autoria de"), Side::Right, false);
                }
                add(format!("{verb} {art}{x}"), Side::Left, false);
                if !art.is_empty() { add(format!("{verb} {x}"), Side::Left, false) }
            }
        }
    }
    // Who questions: "Quem escreveu Dom Casmurro?"
    let t = toks(q);
    let low: Vec<String> = t.iter().map(|w| w.to_lowercase()).collect();
    if low.len() >= 3 && low[0] == "quem" && !["é", "foi", "era", "são"].contains(&low[1].as_str()) {
        let v = low[1].clone();
        let obj_full = t[2..].join(" ");
        let mut o = &t[2..];
        while o.first().is_some_and(|x| ARTS.contains(&x.to_lowercase().as_str())) { o = &o[1..] }
        let obj = o.join(" ");
        if !obj.is_empty() {
            add(format!("{v} {obj_full}"), Side::Left, false);
            if obj != obj_full { add(format!("{v} {obj}"), Side::Left, false) }
            if let Some(pp) = participle(&v) {
                let fem = pp.strip_suffix('o').map(|r| format!("{r}a")).unwrap_or_default();
                for of in [obj.clone(), cap_first(&obj)] {
                    for x in [&pp, &fem] { if !x.is_empty() { add(format!("{of} foi {x} por"), Side::Right, false); add(format!("{of}, {x} por"), Side::Right, false); add(format!("{of} foi {x} pel"), Side::Right, false) } }
                }
                // "<participle> por X" as a right anchor would be too generic; the left anchor below covers "X <verb>".
            }
            if let Some(ag) = agent(&v) {
                add(format!("{ag} de {obj}"), Side::Left, true);
                add(format!("{ag} de {obj_full}"), Side::Left, true);
                for af in [ag.to_string(), cap_first(ag)] {
                    add(format!("{af} de {obj} é"), Side::Right, false);
                    add(format!("{af} de {obj} foi"), Side::Right, false);
                    add(format!("{af} de {obj},"), Side::Right, false);
                }
            }
            add(format!("{obj}, de"), Side::Right, false);
            add(format!("{obj}, obra de"), Side::Right, false);
            add(format!("{obj}, do"), Side::Right, false);
        }
    }
    // Translation: "Como se diz escola em inglês?", "O que significa a palavra inglesa wet?".
    if let Some((s, lang)) = translation(q) {
        for sf in [s.clone(), cap_first(&s), s.to_lowercase()] {
            if let Some(l) = lang {
                for tail in [" é", ":", " -", " =", ", ", " se diz", " se escreve"] { add(format!("{sf} em {l}{tail}"), Side::Right, false) }
                add(format!("{sf}, em {l},"), Side::Right, false);
                add(format!("{sf} ({l}"), Side::Right, false);
                add(format!("{sf} (em {l}"), Side::Right, false);
            }
            for tail in [" =", " -", ":", " significa", " quer dizer", " (", " é traduzido como", " se traduz como", " traduz-se"] { add(format!("{sf}{tail}"), Side::Right, false) }
            add(format!("{sf})"), Side::Left, true);
            if std::env::var("REV").is_ok() { rev_translation(&sf, &mut add) }
        }
    }
    out
}

/// Reversed translation forms: the answer is LEFT of the asked word ("school significa escola", "school, que quer
/// dizer escola", "school = escola", "school (em português, escola)").
fn rev_translation(sf: &str, add: &mut impl FnMut(String, Side, bool)) {
    for head in ["significa ", "quer dizer ", "que significa ", "= ", "em português, ", "em português: ", "tradução: ", "traduzido como "] {
        add(format!("{head}{sf}"), Side::Left, false);
    }
}

fn fnv(b: &[u8]) -> u64 { b.iter().fold(0xcbf29ce484222325u64, |h, &c| (h ^ c as u64).wrapping_mul(0x100000001b3)) }

fn upper_start(w: &[u8]) -> bool {
    std::str::from_utf8(w).ok().and_then(|s| s.chars().next()).is_some_and(|c| c.is_uppercase() || c.is_ascii_digit())
}

/// The word ending at `e` (exclusive): its start.
fn word_back(t: &[u8], e: usize) -> usize { let mut s = e; while s > 0 && is_word(t[s - 1]) { s -= 1 } s }
/// The word starting at `s`: its end.
fn word_fwd(t: &[u8], s: usize) -> usize { let mut e = s; while e < t.len() && is_word(t[e]) { e += 1 } e }

fn low(w: &[u8]) -> String { String::from_utf8_lossy(w).to_lowercase() }

/// Candidates to the right of `j`: skip at most 3 non-word bytes and 2 articles/stop words; the first content word,
/// and the capitalised name it starts (up to 4 words, connectors inside).
fn right_cands(t: &[u8], mut j: usize) -> Vec<(usize, usize)> {
    let n = t.len();
    let mut gap = 0;
    while j < n && !is_word(t[j]) && t[j] != b'\n' && gap < 3 { j += 1; gap += 1 }
    for _ in 0..2 {
        if j >= n || !is_word(t[j]) { return Vec::new() }
        let e = word_fwd(t, j);
        if !is_stop(&t[j..e]) { break }
        j = e;
        let mut g = 0;
        while j < n && t[j] == b' ' && g < 2 { j += 1; g += 1 }
    }
    if j >= n || !is_word(t[j]) || (j > 0 && is_word(t[j - 1])) { return Vec::new() }
    let e = word_fwd(t, j);
    if e - j < 2 || e - j > 40 || is_stop(&t[j..e]) || e >= n { return Vec::new() }
    let mut out = vec![(j, e)];
    if upper_start(&t[j..e]) {
        // Extend the name: " Word" or " de Word".
        let (mut end, mut words) = (e, 1);
        let mut k = e;
        while words < 4 && k < n && t[k] == b' ' {
            let s = k + 1;
            if s >= n || !is_word(t[s]) { break }
            let we = word_fwd(t, s);
            let w = &t[s..we];
            if upper_start(w) { end = we; words += 1; k = we; continue }
            if CONNECT.contains(&low(w).as_str()) && we < n && t[we] == b' ' && we + 1 < n && is_word(t[we + 1]) {
                let we2 = word_fwd(t, we + 1);
                if upper_start(&t[we + 1..we2]) { end = we2; words += 2; k = we2; continue }
            }
            break;
        }
        if end > e && end < n { out.push((j, end)) }
    }
    out
}

/// Candidates to the left of `p`: skip non-word bytes and up to 2 stop words; the word before, and the capitalised
/// name it ends (walked back up to 4 words). `need_punct`: a ',' or '(' must be in the skipped bytes.
fn left_cands(t: &[u8], p: usize, need_punct: bool) -> Vec<(usize, usize)> {
    let mut i = p;
    let mut punct = false;
    let skip_non = |i: &mut usize, punct: &mut bool| { let mut g = 0; while *i > 0 && !is_word(t[*i - 1]) && t[*i - 1] != b'\n' && g < 3 { if matches!(t[*i - 1], b',' | b'(' | b'-' | b':') { *punct = true } *i -= 1; g += 1 } };
    skip_non(&mut i, &mut punct);
    for _ in 0..2 {
        if i == 0 || !is_word(t[i - 1]) { return Vec::new() }
        let s = word_back(t, i);
        if !is_stop(&t[s..i]) { break }
        i = s;
        skip_non(&mut i, &mut punct);
    }
    if need_punct && !punct { return Vec::new() }
    if i == 0 || !is_word(t[i - 1]) { return Vec::new() }
    let s = word_back(t, i);
    if i - s < 2 || i - s > 40 || is_stop(&t[s..i]) || s == 0 { return Vec::new() }
    let mut out = vec![(s, i)];
    if upper_start(&t[s..i]) {
        let (mut start, mut words) = (s, 1);
        let mut k = s;
        while words < 4 && k >= 2 && t[k - 1] == b' ' && is_word(t[k - 2]) {
            let ws = word_back(t, k - 1);
            let w = &t[ws..k - 1];
            if upper_start(w) { start = ws; words += 1; k = ws; continue }
            if CONNECT.contains(&low(w).as_str()) && ws >= 2 && t[ws - 1] == b' ' && is_word(t[ws - 2]) {
                let ws2 = word_back(t, ws - 1);
                if upper_start(&t[ws2..ws - 1]) { start = ws2; words += 2; k = ws2; continue }
            }
            break;
        }
        if start < s && start > 0 { out.push((start, i)) }
    }
    out
}

/// Garimpo candidates of `q`: at most `take` occurrences per anchor, best `k` by score.
pub fn candidates(ix: &Index, q: &str, take: usize, k: usize) -> Vec<GCand> {
    let t = ix.text();
    let qw: HashSet<String> = q.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect();
    // key (lower case) -> (per anchor: set of context hashes), surface counts
    let mut per: HashMap<String, (HashMap<usize, HashSet<u64>>, HashMap<Vec<u8>, usize>)> = HashMap::new();
    for (ai, a) in anchors(q).iter().enumerate() {
        let pat = a.bytes.as_bytes();
        let (lo, hi) = range(ix, pat);
        let m = hi - lo;
        if m == 0 { continue }
        let kk = m.min(take);
        for j in 0..kk {
            let p = ix.at(lo + (j as u128 * m as u128 / kk as u128) as usize);
            let e = p + pat.len();
            // The pattern ends at a word edge (no "Paquistãozinho").
            if a.side == Side::Right && pat.last().is_some_and(|&c| is_word(c)) && e < t.len() && is_word(t[e]) { continue }
            let cs = if a.side == Side::Right { right_cands(t, e) } else { left_cands(t, p, a.need_punct) };
            let ctx = fnv(&t[p.saturating_sub(40)..p]) ^ fnv(&t[e.min(t.len())..(e + 40).min(t.len())]).rotate_left(17);
            for (s, f) in cs {
                let w = &t[s..f];
                let key = low(w);
                let first = key.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_string();
                if first.chars().count() < 2 || qw.contains(&first) || key.contains('\n') { continue }
                let ent = per.entry(key).or_default();
                ent.0.entry(ai).or_default().insert(ctx);
                *ent.1.entry(w.to_vec()).or_default() += 1;
            }
        }
    }
    let n_bank = ix.count as f64;
    let mut out: Vec<GCand> = per.into_iter().map(|(_, (pa, surf))| {
        let text = surf.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))).unwrap().0;
        let fw: Vec<u8> = text.iter().copied().take_while(|&c| is_word(c)).collect();
        let (lo, hi) = range(ix, &fw);
        let f = (hi - lo).max(1) as f64;
        let idf = ((n_bank / f).ln() / n_bank.ln()).max(0.0);
        let docs: f64 = pa.values().map(|s| s.len() as f64).sum();
        let sum_l: f64 = pa.values().map(|s| (1.0 + s.len() as f64).log2()).sum();
        let n_words = text.split(|&c| c == b' ').filter(|w| !w.is_empty()).count();
        GCand { text, docs, n_anchors: pa.len(), idf, n_words, score: sum_l * idf }
    }).collect();
    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.text.cmp(&b.text)));
    out.truncate(k);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_both_sides() {
        let a = anchors("Qual é a capital do Paquistão?");
        assert!(a.iter().any(|x| x.bytes == "é a capital do Paquistão" && x.side == Side::Left), "{a:?}");
        assert!(a.iter().any(|x| x.bytes == "Paquistão tem como capital" && x.side == Side::Right));
        let a = anchors("Quem escreveu Dom Casmurro?");
        assert!(a.iter().any(|x| x.bytes == "escreveu Dom Casmurro" && x.side == Side::Left), "{a:?}");
        assert!(a.iter().any(|x| x.bytes == "Dom Casmurro foi escrito por" && x.side == Side::Right));
        assert!(a.iter().any(|x| x.bytes == "autor de Dom Casmurro" && x.need_punct));
        let a = anchors("Como se diz escola em inglês?");
        assert!(a.iter().any(|x| x.bytes == "escola em inglês é"), "{a:?}");
        assert!(a.iter().any(|x| x.bytes == "escola)" && x.side == Side::Left));
        let a = anchors("O que significa a palavra inglesa wet?");
        assert!(a.iter().any(|x| x.bytes == "wet significa"), "{a:?}");
    }

    #[test]
    fn reversed_forms() {
        // SAFETY: the other tests only add anchors when REV is set; none asserts their absence.
        unsafe { std::env::set_var("REV", "1") }
        let a = anchors("Qual é a moeda do Japão?");
        assert!(a.iter().any(|x| x.bytes == "moeda oficial do Japão é" && x.side == Side::Right), "{a:?}");
        assert!(a.iter().any(|x| x.bytes == "Japão, cuja moeda é" && x.side == Side::Right), "{a:?}");
        let a = anchors("Quem foi o inventor do telefone?");
        assert!(a.iter().any(|x| x.bytes == "telefone foi inventado por" && x.side == Side::Right), "{a:?}");
        assert!(a.iter().any(|x| x.bytes == "inventou o telefone" && x.side == Side::Left), "{a:?}");
        let a = anchors("Quem é o autor de Dom Casmurro?");
        assert!(a.iter().any(|x| x.bytes == "Dom Casmurro foi escrito por"), "{a:?}");
        let a = anchors("Como se diz escola em inglês?");
        assert!(a.iter().any(|x| x.bytes == "significa escola" && x.side == Side::Left), "{a:?}");
    }

    #[test]
    fn inverted_forms() {
        assert_eq!(inverted("Cartum é a capital de qual país?"), Some(("Cartum".into(), "a ".into(), "capital".into())));
        assert_eq!(inverted("De que país Cartum é a capital?"), Some(("Cartum".into(), "a ".into(), "capital".into())));
        assert_eq!(inverted("Indiano é o gentílico de que lugar?"), Some(("Indiano".into(), "o ".into(), "gentílico".into())));
        assert_eq!(inverted("Qual é a capital do Paquistão?"), None);
    }

    #[test]
    fn sides() {
        let t = b"x Islamabad, a capital do Paquistao fica. Machado de Assis escreveu Dom Casmurro em 1899. ";
        let s = std::str::from_utf8(t).unwrap();
        let p = s.find("capital do").unwrap();
        let c = left_cands(t, p, true);
        assert_eq!(&t[c[0].0..c[0].1], b"Islamabad");
        let p = s.find("escreveu").unwrap();
        let c = left_cands(t, p, false);
        let all: Vec<&[u8]> = c.iter().map(|x| &t[x.0..x.1]).collect();
        assert!(all.contains(&&b"Machado de Assis"[..]), "{:?}", all.iter().map(|x| String::from_utf8_lossy(x)).collect::<Vec<_>>());
        let p = s.find("Dom Casmurro").unwrap() + "Dom Casmurro".len();
        let c = right_cands(t, p);
        assert!(c.is_empty() || &t[c[0].0..c[0].1] != b"em");
        let u = b"o Brasil foi descoberto por Pedro Alvares Cabral em 1500. ";
        let su = std::str::from_utf8(u).unwrap();
        let e = su.find("por").unwrap() + 3;
        let c = right_cands(u, e);
        let all: Vec<&[u8]> = c.iter().map(|x| &u[x.0..x.1]).collect();
        assert!(all.contains(&&b"Pedro"[..]) && all.contains(&&b"Pedro Alvares Cabral"[..]));
    }
}
