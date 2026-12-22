//! Answer-shaped search in the byte memory: sentences that define, not windows that mention.
//!
//! A mention of "bolo de cenoura" is usually a story, not a recipe. This module looks for the
//! byte patterns around the question's subject that answers have in written Portuguese
//! ("<subject> é", "<subject> (", "foi descoberto por", "receita de <subject>", ...), and cuts
//! every hit to its own sentence (plus at most one short neighbour), so the model reads a few
//! short clean sentences instead of 1,500 joined web bytes.
//!
//! - [`Found::r1`]: answer-shaped patterns, sentences scored by rules (pattern, place of the
//!   subject in the sentence, coverage of the question's runs, penalties for questions,
//!   first person, links and echoes of the question).
//! - [`Found::r2`]: the question's own runs (as in `byte_memory`), but each mention snapped to
//!   its sentence and scored like the windows were (run weights, closeness).
//!
//! Host only: the text and the suffix array are read from the memory-mapped container.

use std::collections::HashSet;

use crate::byte_memory::{is_stop, mask, par_map, word_start, Index, Recall, MAX_MATCH};

/// One sentence found for a question.
#[derive(Clone, Debug, Default)]
pub struct Sent {
    /// First byte in the text.
    pub a: u64,
    /// One past the last byte.
    pub b: u64,
    /// The bytes, line breaks as spaces.
    pub text: String,
    /// Score (higher first).
    pub score: f64,
    /// Which pattern found it.
    pub why: String,
}

/// What the answer search found for one question.
#[derive(Clone, Debug, Default)]
pub struct Found {
    /// Kind of question (define, recipe, serve, where, when, translate, who, attr, other).
    pub kind: String,
    /// Subject strings searched, most specific first.
    pub subjects: Vec<String>,
    /// R1: sentences around answer-shaped patterns, best first.
    pub r1: Vec<Sent>,
    /// R2: sentences around the question's runs, best first.
    pub r2: Vec<Sent>,
}

/// Search settings.
#[derive(Clone, Copy, Debug)]
pub struct AnswerSettings {
    /// Mentions read per answer pattern.
    pub per_pattern: usize,
    /// Mentions read for the plain subject and per run (R2).
    pub per_plain: usize,
    /// Longest sentence piece to each side of a mention.
    pub max_side: usize,
    /// Sentences kept per list.
    pub keep: usize,
}

impl Default for AnswerSettings {
    fn default() -> Self { Self { per_pattern: 40, per_plain: 120, max_side: 300, keep: 24 } }
}

/// Lexicographic comparison of the suffix at `p` (cut to `pat.len()` bytes) with `pat`.
fn cmp_at(t: &[u8], p: usize, pat: &[u8]) -> std::cmp::Ordering {
    let e = (p + pat.len()).min(t.len());
    t[p..e].cmp(pat)
}

/// Suffix array range of the word starts whose text begins with `pat` (empty when `pat` does not occur).
pub fn range(ix: &Index, pat: &[u8]) -> (usize, usize) {
    if pat.is_empty() || pat.len() > MAX_MATCH { return (0, 0) }
    let t = ix.text();
    let (mut a, mut b) = (0usize, ix.count);
    while a < b { let m = (a + b) / 2; if cmp_at(t, ix.at(m), pat) == std::cmp::Ordering::Less { a = m + 1 } else { b = m } }
    let lo = a;
    let mut b = ix.count;
    while a < b { let m = (a + b) / 2; if cmp_at(t, ix.at(m), pat) != std::cmp::Ordering::Greater { a = m + 1 } else { b = m } }
    (lo, a)
}

/// Text positions of up to `take` matches of `pat`, spread evenly over all matches.
fn mentions(ix: &Index, pat: &[u8], take: usize) -> (usize, Vec<usize>) {
    let (lo, hi) = range(ix, pat);
    let m = hi - lo;
    let k = m.min(take);
    (m, (0..k).map(|j| ix.at(lo + (j as u128 * m as u128 / k as u128) as usize)).collect())
}

/// The sentence holding `t[pos..pos + len]`: back to the last sentence end or line break, forward to
/// the next one, at most `max` bytes to each side (cut at a word edge).
pub fn sentence(t: &[u8], pos: usize, len: usize, max: usize) -> (usize, usize) {
    let n = t.len();
    let lo = pos.saturating_sub(max);
    let mut a = pos;
    let mut stopped = false;
    while a > lo {
        let c = t[a - 1];
        if c == b'\n' || (c == b' ' && a >= 2 && matches!(t[a - 2], b'.' | b'!' | b'?')) { stopped = true; break }
        a -= 1;
    }
    if !stopped && a > 0 { while a < pos && !word_start(t, a) { a += 1 } }
    let hi = (pos + len + max).min(n);
    let mut b = pos + len;
    let mut ended = false;
    while b < hi {
        let c = t[b];
        if c == b'\n' { ended = true; break }
        b += 1;
        if matches!(c, b'.' | b'!' | b'?') && (b == n || t[b] == b' ' || t[b] == b'\n') { ended = true; break }
    }
    if !ended && b < n { while b > pos + len && t[b - 1] != b' ' { b -= 1 } }
    (a, b)
}

/// The next sentence after `b` (for a short sentence that needs its neighbour).
fn neighbour(t: &[u8], b: usize, max: usize) -> usize {
    let n = t.len();
    let mut s = b;
    while s < n && t[s] == b' ' { s += 1 }
    if s >= n || t[s] == b'\n' { return b }
    sentence(t, s, 0, max).1.max(b)
}

/// Recipe window: from the sentence start, rightwards up to `max` bytes, stopping at the end of the document.
fn recipe_window(t: &[u8], pos: usize, len: usize, max: usize) -> (usize, usize) {
    let (a, _) = sentence(t, pos, len, 120);
    let hi = (pos + len + max).min(t.len());
    let mut b = pos + len;
    while b < hi && !(t[b] == b'\n' && b + 1 < t.len() && t[b + 1] == b'\n') { b += 1 }
    if b == hi && hi < t.len() { while b > pos + len && t[b - 1] != b' ' && t[b - 1] != b'\n' { b -= 1 } }
    (a, b)
}

fn clean(t: &[u8]) -> String {
    let v: Vec<u8> = t.iter().map(|&c| if matches!(c, b'\n' | b'\r' | b'\t') { b' ' } else { c }).collect();
    String::from_utf8_lossy(&v).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Lower case, letters and digits only, one space between words.
fn norm(s: &str) -> String {
    let t: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn cap_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() }
}

const ARTICLES: &[&str] = &["o", "a", "os", "as", "um", "uma", "uns", "umas"];
const PREPS: &[&str] = &["de", "do", "da", "dos", "das", "no", "na", "nos", "nas", "em", "para", "com", "por", "pelo", "pela", "ao", "à"];
const COPULAS: &[&str] = &["é", "são", "foi", "era", "eram", "foram", "fica", "ficam", "está", "estão", "tem", "têm", "possui"];

/// Lead phrases of questions (lower case) and their kind; the longest that matches wins.
const LEADS: &[(&str, &str)] = &[
    ("o que é", "define"), ("o que são", "define"), ("o que significa", "define"), ("o que quer dizer", "define"),
    ("que é", "define"), ("o que era", "define"), ("defina", "define"), ("explique o que é", "define"),
    ("quem foi", "define"), ("quem é", "define"), ("quem era", "define"), ("o que é um", "define"), ("o que é uma", "define"),
    ("como se faz", "recipe"), ("como fazer", "recipe"), ("como se prepara", "recipe"), ("como preparar", "recipe"),
    ("qual a receita de", "recipe"), ("qual é a receita de", "recipe"), ("receita de", "recipe"),
    ("para que serve", "serve"), ("para que servem", "serve"), ("qual é a função de", "serve"), ("qual é a função do", "serve"),
    ("qual é a função da", "serve"), ("qual a função de", "serve"), ("qual a função do", "serve"), ("qual a função da", "serve"),
    ("para que é usado", "serve"), ("para que é usada", "serve"),
    ("onde fica", "where"), ("onde ficam", "where"), ("onde está", "where"), ("onde estão", "where"), ("onde se localiza", "where"),
    ("em que lugar", "where"), ("em que país", "where"), ("em que continente", "where"), ("em que estado", "where"), ("em que região", "where"),
    ("quando", "when"), ("em que ano", "when"), ("em que dia", "when"), ("em que data", "when"), ("em que mês", "when"),
    ("como se traduz", "translate"), ("como se diz", "translate"), ("qual é a tradução de", "translate"), ("qual a tradução de", "translate"),
    ("como se fala", "translate"),
    ("quem", "who"),
    ("qual é", "attr"), ("qual era", "attr"), ("qual foi", "attr"), ("qual", "attr"), ("quais são", "attr"), ("quais", "attr"),
    ("que", "attr"), ("quantos", "attr"), ("quantas", "attr"), ("quanto", "attr"), ("como se chama", "attr"),
    ("como é chamado", "attr"), ("como é chamada", "attr"), ("como se escreve", "attr"),
];

/// Past participles for "<object> foi <participle> por" (masculine, feminine).
fn participle(v: &str) -> Option<(String, String)> {
    let irregular = [("descobriu", "descobert"), ("escreveu", "escrit"), ("fez", "feit"), ("abriu", "abert"), ("compôs", "compost"), ("pôs", "post")];
    if let Some(&(_, s)) = irregular.iter().find(|x| x.0 == v) { return Some((format!("{s}o"), format!("{s}a"))) }
    for (end, stem) in [("ou", "ad"), ("eu", "id"), ("iu", "id")] {
        if let Some(r) = v.strip_suffix(end) { return Some((format!("{r}{stem}o"), format!("{r}{stem}a"))) }
    }
    None
}

/// Question words (original case) without the punctuation around them.
fn tokens(q: &str) -> Vec<String> {
    q.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-').to_string()).filter(|w| !w.is_empty()).collect()
}

fn strip_articles(v: &[String]) -> &[String] {
    let mut s = v;
    while let Some(f) = s.first() { if ARTICLES.contains(&f.to_lowercase().as_str()) { s = &s[1..] } else { break } }
    s
}

fn content(s: &str) -> bool { s.split_whitespace().any(|w| w.chars().count() >= 3 && !is_stop(w.as_bytes())) }

/// One byte pattern to search, with its weight and its role.
#[derive(Clone, Debug)]
struct Pattern { bytes: String, weight: f64, role: &'static str, cap: bool }

/// Kind, subject strings and answer patterns of a question.
fn plan(q: &str, top_run: Option<&str>) -> (String, Vec<String>, Vec<Pattern>, Vec<String>) {
    let tk = tokens(q);
    let low: Vec<String> = tk.iter().map(|w| w.to_lowercase()).collect();
    let mut lead = (0usize, "other");
    for &(l, k) in LEADS {
        let w: Vec<&str> = l.split(' ').collect();
        if w.len() > lead.0 && low.len() > w.len() && low.iter().zip(&w).all(|(a, b)| a == b) { lead = (w.len(), k) }
    }
    let (n, mut kind) = lead;
    let rest: Vec<String> = tk[n..].to_vec();
    let rlow: Vec<String> = low[n..].to_vec();
    let mut subject: Vec<String> = Vec::new();
    let mut who: Option<(String, Vec<String>)> = None;
    match kind {
        "who" => {
            if !rest.is_empty() && COPULAS.contains(&rlow[0].as_str()) { kind = "define"; subject = strip_articles(&rest[1..]).to_vec() }
            else if rest.len() >= 2 { who = Some((rlow[0].clone(), rest[1..].to_vec())); subject = strip_articles(&rest[1..]).to_vec() }
        }
        "translate" => {
            let end = rlow.iter().position(|w| ["para", "em", "no", "na", "do", "ao"].contains(&w.as_str())).unwrap_or(rest.len());
            subject = strip_articles(&rest[..end]).to_vec();
        }
        "attr" | "where" | "when" => {
            if !rlow.is_empty() && COPULAS.contains(&rlow[0].as_str()) { subject = strip_articles(&rest[1..]).to_vec() }
            else if let Some(k) = rlow.iter().position(|w| COPULAS.contains(&w.as_str())) { subject = strip_articles(&rest[k + 1..]).to_vec() }
            else { subject = strip_articles(&rest).to_vec() }
        }
        "other" => {}
        _ => subject = strip_articles(&rest).to_vec(),
    }
    // Drop trailing stop words ("... hoje", "... mesmo" stay; "de" at the end goes).
    while subject.last().is_some_and(|w| PREPS.contains(&w.to_lowercase().as_str()) || ARTICLES.contains(&w.to_lowercase().as_str())) { subject.pop(); }
    let mut subjects: Vec<String> = Vec::new();
    let push = |s: String, subjects: &mut Vec<String>| { if content(&s) && !subjects.contains(&s) && s.len() <= 100 { subjects.push(s) } };
    if !subject.is_empty() {
        push(subject.join(" "), &mut subjects);
        // Shorter: cut at the last prepositions, and the head after the first "de/do/da".
        let mut s = subject.clone();
        while let Some(k) = s.iter().rposition(|w| PREPS.contains(&w.to_lowercase().as_str())) {
            if k == 0 { break }
            s.truncate(k);
            push(s.join(" "), &mut subjects);
        }
        if let Some(k) = subject.iter().position(|w| ["de", "do", "da", "dos", "das"].contains(&w.to_lowercase().as_str())) {
            let tail = strip_articles(&subject[k + 1..]);
            if !tail.is_empty() { push(tail.join(" "), &mut subjects) }
        }
    }
    if subjects.is_empty() {
        if let Some(r) = top_run {
            let w = tokens(r);
            let mut s: &[String] = &w;
            while s.first().is_some_and(|x| is_stop(x.as_bytes())) { s = &s[1..] }
            while s.last().is_some_and(|x| is_stop(x.as_bytes())) { s = &s[..s.len() - 1] }
            if !s.is_empty() { push(s.join(" "), &mut subjects) }
        }
    }
    subjects.truncate(4);
    let full = subjects.first().map_or(1, |s| s.split(' ').count()) as f64;
    let mut pats = Vec::new();
    let mut capped: Vec<String> = Vec::new();
    for s in &subjects { let c = cap_first(s); if c != *s { capped.push(c) } }
    let mut add = |b: String, w: f64, role: &'static str| {
        let cap = role != "who" && capped.iter().any(|c| b.starts_with(c.as_str()));
        if !pats.iter().any(|p: &Pattern| p.bytes == b) { pats.push(Pattern { bytes: b, weight: w, role, cap }) }
    };
    for s in &subjects {
        let spec = 0.3 + 0.7 * (s.split(' ').count() as f64 / full).min(1.0).powf(1.5);
        let mut forms = vec![s.clone()];
        let c = cap_first(s);
        if c != *s { forms.push(c) }
        for f in &forms {
            match kind {
                "recipe" => {
                    for p in [format!("receita de {s}"), format!("Receita de {s}"), format!("Receita do {s}"), format!("receita do {s}"), format!("{f}: ingredientes"), format!("{f} Ingredientes")] { add(p, 3.0 * spec, "recipe") }
                }
                "translate" => {
                    for p in [format!("{f})"), format!("{f} ="), format!("{f} em inglês"), format!("{f}, em inglês"), format!("{f} em português"), format!("{f} significa"), format!("{f} quer dizer"), format!("{f} ("), format!("{f} -")] { add(p, 3.0 * spec, "translate") }
                }
                "serve" => {
                    for p in [format!("{f} serve"), format!("{f} servem"), format!("{f} é usad"), format!("{f} é utilizad"), format!("{f} são usad"), format!("{f} é responsável"), format!("{f} tem a função")] { add(p, 3.0 * spec, "serve") }
                }
                "where" => {
                    for p in [format!("{f} fica"), format!("{f} está localizad"), format!("{f} localiza-se"), format!("{f} situa-se"), format!("{f} está situad")] { add(p, 3.0 * spec, "where") }
                }
                _ => {}
            }
            for p in [format!("{f} é "), format!("{f} são "), format!("{f} foi "), format!("{f} era "), format!("{f} ("), format!("{f}, "), format!("{f} significa"), format!("{f} consiste")] {
                add(p, 2.0 * spec, "define");
            }
            add(f.clone(), 1.5 * spec, "plain");
        }
    }
    if let Some((v, obj)) = &who {
        let o = obj.join(" ");
        add(format!("{v} {o}"), 2.5, "who");
        let bare = strip_articles(obj).join(" ");
        if let Some((m, f)) = participle(v) {
            for b in [bare.clone(), cap_first(&bare)] {
                for pp in [&m, &f] { for tail in ["por", "pel"] { add(format!("{b} foi {pp} {tail}"), 3.0, "who") } add(format!("{b}, {pp} por"), 2.5, "who") }
            }
            for pp in [&m, &f] { add(format!("{pp} por"), 0.0, "skip") }
        }
    }
    pats.retain(|p| p.role != "skip");
    let keys: Vec<String> = tokens(q).into_iter().map(|w| w.to_lowercase()).filter(|w| w.chars().count() >= 3 && !is_stop(w.as_bytes())).collect();
    (kind.to_string(), subjects, pats, keys)
}

/// Rule score of a sentence for R1.
fn rule_score(text: &str, kind: &str, q_norm: &str, runs: &[(String, f64)], keys: &[String], subj: &[String]) -> f64 {
    let low = text.to_lowercase();
    // A name next to the subject: "Islamabad, a capital do Paquistão", "capital do Paquistão é Islamabad".
    let mut named = 0.0f64;
    for su in subj.iter().take(1) {
        let sl = su.to_lowercase();
        let Some(i) = low.find(&sl) else { continue };
        let raw = text[..i].trim_end();
        let raw = raw.strip_suffix(" a").or_else(|| raw.strip_suffix(" o")).unwrap_or(raw);
        if let Some(before) = raw.strip_suffix(',') {
            if before.rsplit(' ').next().is_some_and(|w| w.chars().next().is_some_and(char::is_uppercase)) { named = named.max(1.5) }
        }
        let after = &text[(i + sl.len()).min(text.len())..];
        for cop in [" é ", " são ", " foi "] {
            if let Some(r) = after.strip_prefix(cop) {
                let r = r.trim_start_matches(|c: char| c == ' ' || c == '"' || c == '“');
                if r.chars().next().is_some_and(|c| c.is_uppercase() || c.is_ascii_digit()) { named = named.max(1.5) } else { named = named.max(0.5) }
            }
        }
    }
    let nt = norm(text);
    let total: f64 = runs.iter().map(|r| r.1).sum::<f64>().max(1e-9);
    let cover: f64 = runs.iter().filter(|r| low.contains(&r.0)).map(|r| r.1).sum::<f64>() / total;
    let kc = if keys.is_empty() { 0.0 } else { keys.iter().filter(|k| nt.split(' ').any(|w| w == k.as_str())).count() as f64 / keys.len() as f64 };
    let mut s = 2.0 * cover + 1.0 * kc + named;
    if text.contains('?') { s -= 3.0 }
    if low.contains("http") || low.contains("www.") || low.contains(".com") { s -= 2.0 }
    let len = text.len();
    if len < 25 { s -= 2.0 } else if len < 45 { s -= 1.0 } else if len > 420 { s -= 0.5 }
    let me = [" eu ", " meu ", " minha ", " nós ", " você ", " vc ", " a gente "].iter().filter(|w| format!(" {low} ").contains(*w)).count() as f64;
    s -= (0.7 * me).min(2.0);
    if text.contains('!') { s -= 0.5 }
    if !q_norm.is_empty() && nt.contains(q_norm) { s -= 3.0 }
    let cues: &[&str] = match kind {
        "recipe" => &["ingredientes", "xícara", "colher", "ovos", "farinha", "forno", "asse", "misture", "bata", "modo de preparo", "açúcar", "fermento", "untada"],
        "serve" => &["serve para", "usad", "utilizad", "função", "permite", "responsável"],
        "define" | "other" | "attr" => &[" é um ", " é uma ", " são ", " é o ", " é a "],
        "translate" => &["(", "inglês", "português", "tradução"],
        "where" => &["fica", "localiz", "situ", "norte", "sul", "leste", "oeste"],
        "when" => &["em 1", "em 2", "século", "ano de"],
        _ => &[],
    };
    let hits = cues.iter().filter(|c| low.contains(*c)).count() as f64;
    s += (0.5 * hits).min(2.5);
    s
}

fn sent_hash(s: &str) -> String { norm(s).chars().take(90).collect() }

/// Best sentences of `list` (already sorted best first), no overlap, no duplicate text.
fn dedupe(mut list: Vec<Sent>, keep: usize) -> Vec<Sent> {
    list.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap().then(x.a.cmp(&y.a)));
    let mut seen = HashSet::new();
    let mut out: Vec<Sent> = Vec::new();
    for s in list {
        if out.len() >= keep { break }
        if !seen.insert(sent_hash(&s.text)) || out.iter().any(|x| s.a < x.b && x.a < s.b) { continue }
        out.push(s);
    }
    out
}

/// A passage from the best sentences: at most `max` sentences and `budget` bytes.
pub fn passage(list: &[Sent], budget: usize, max: usize) -> String {
    let (mut used, mut out) = (0usize, Vec::new());
    for s in list {
        if out.len() >= max { break }
        if used + s.text.len() > budget { continue }
        used += s.text.len() + 1;
        out.push(s.text.as_str());
    }
    out.join(" ")
}

/// Search one question (R1 and R2), given what the run search found for it.
pub fn find(ix: &Index, q: &str, recall: &Recall, s: &AnswerSettings) -> Found {
    let t = ix.text();
    let runs: Vec<(String, f64)> = recall.runs.iter().map(|r| (String::from_utf8_lossy(&r.bytes).to_lowercase(), r.weight as f64)).collect();
    let top = recall.runs.first().map(|r| String::from_utf8_lossy(&r.bytes).into_owned());
    let (kind, subjects, pats, keys) = plan(q, top.as_deref());
    let q_norm = norm(q);
    // R1: answer-shaped patterns.
    let mut r1 = Vec::new();
    for p in &pats {
        let take = if p.role == "plain" { s.per_plain } else { s.per_pattern };
        let (_, pos) = mentions(ix, p.bytes.as_bytes(), take);
        for x in pos {
            let len = p.bytes.trim_end().len();
            let (a, mut b) = if kind == "recipe" { recipe_window(t, x, len, 450) } else { sentence(t, x, len, s.max_side) };
            if kind != "recipe" && b - a < 60 { b = neighbour(t, b, s.max_side) }
            let text = clean(&t[a..b]);
            let pre = &t[a..x];
            let at_start = pre.is_empty() || (pre.len() <= 5 && pre.last() == Some(&b' ') && pre.iter().filter(|&&c| c == b' ').count() == 1);
            // A capitalised lower-case subject ("Gato é") counts only at the start of a sentence, not inside a name ("Borba Gato é").
            if p.cap && !at_start { continue }
            let base = p.weight * if at_start && p.role != "plain" && p.role != "who" { 1.5 } else { 1.0 };
            let mut score = base + rule_score(&text, &kind, &q_norm, &runs, &keys, &subjects);
            if p.role == "who" && x > a + 1 {
                // A name right before "descobriu o Brasil".
                let w = t[a..x - 1].rsplit(|&c| c == b' ').next().unwrap_or(&[]);
                if String::from_utf8_lossy(w).chars().next().is_some_and(char::is_uppercase) { score += 1.0 }
            }
            r1.push(Sent { a: a as u64, b: b as u64, text, score, why: format!("{}:{}", p.role, p.bytes.trim_end()) });
        }
    }
    let r1 = dedupe(r1, s.keep);
    // R2: the question's runs, snapped to sentences, scored like the windows (run weights, closeness).
    let rb: Vec<&[u8]> = recall.runs.iter().map(|r| r.bytes.as_slice()).collect();
    let mut r2 = Vec::new();
    for run in &recall.runs {
        let (_, pos) = mentions(ix, &run.bytes, s.per_plain);
        for x in pos {
            let (a, mut b) = sentence(t, x, run.bytes.len(), s.max_side);
            if b - a < 60 { b = neighbour(t, b, s.max_side) }
            let (mk, span) = mask(&t[a..b], &rb);
            let w: u64 = (0..recall.runs.len()).filter(|k| mk >> k & 1 == 1).map(|k| recall.runs[k].weight).sum();
            let score = (w * (3000 - span.min(600) as u64)) as f64 / 1e6;
            r2.push(Sent { a: a as u64, b: b as u64, text: clean(&t[a..b]), score, why: format!("run:{}", String::from_utf8_lossy(&run.bytes)) });
        }
    }
    let r2 = dedupe(r2, s.keep);
    Found { kind, subjects, r1, r2 }
}

/// [`find`] for every question, on `threads` threads.
pub fn find_all(ix: &Index, qs: &[String], recalls: &[Recall], s: &AnswerSettings, threads: usize) -> Vec<Found> {
    par_map(qs.len(), threads, |i| find(ix, &qs[i], &recalls[i], s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans() {
        let (k, s, p, _) = plan("Qual é a capital do Paquistão?", None);
        assert_eq!(k, "attr");
        assert_eq!(s[0], "capital do Paquistão");
        assert!(p.iter().any(|x| x.bytes == "capital do Paquistão é "));
        let (k, s, _, _) = plan("O que é um gato?", None);
        assert_eq!((k.as_str(), s[0].as_str()), ("define", "gato"));
        let (k, s, p, _) = plan("Quem descobriu o Brasil?", None);
        assert_eq!((k.as_str(), s[0].as_str()), ("who", "Brasil"));
        assert!(p.iter().any(|x| x.bytes == "Brasil foi descoberto por"));
        assert!(p.iter().any(|x| x.bytes == "descobriu o Brasil"));
        let (k, s, p, _) = plan("Como se faz um bolo de cenoura?", None);
        assert_eq!((k.as_str(), s[0].as_str()), ("recipe", "bolo de cenoura"));
        assert!(p.iter().any(|x| x.bytes == "receita de bolo de cenoura"));
        let (k, s, _, _) = plan("Como se traduz leg para o português?", None);
        assert_eq!((k.as_str(), s[0].as_str()), ("translate", "leg"));
        let (k, s, _, _) = plan("Que cidade é a capital da Argentina?", None);
        assert_eq!((k.as_str(), s[0].as_str()), ("attr", "capital da Argentina"));
    }

    #[test]
    fn sentences() {
        let t = "Texto antigo. O gato é um animal. Outra frase aqui.\nLinha nova.".as_bytes();
        let p = t.windows(4).position(|w| w == b"gato").unwrap();
        let (a, b) = sentence(t, p, 4, 300);
        assert_eq!(&t[a..b], "O gato é um animal.".as_bytes());
    }
}

/// The answer-shaped plan of a question, for other modules (the navigating voice).
#[derive(Clone, Debug, Default)]
pub struct QuestionPlan {
    /// Question kind (define, recipe, who, attr, ...).
    pub kind: String,
    /// Subject strings, longest first.
    pub subjects: Vec<String>,
    /// Answer patterns: bytes, weight, role (define, recipe, who, serve, where, translate, plain).
    pub patterns: Vec<(String, f64, &'static str)>,
    /// Content words of the question (lower case).
    pub keys: Vec<String>,
}

/// The plan of `q` (subjects, answer patterns, content words).
pub fn question_plan(q: &str) -> QuestionPlan {
    let (kind, subjects, pats, keys) = plan(q, None);
    QuestionPlan { kind, subjects, patterns: pats.into_iter().map(|p| (p.bytes, p.weight, p.role)).collect(), keys }
}
