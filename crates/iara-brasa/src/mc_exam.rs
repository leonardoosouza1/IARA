//! Judge-free multiple-choice fact exam by likelihood.
//!
//! Every question of a fact exam (`set, kind, key, question, accepted answers`)
//! gets its correct answer plus three distractors of the SAME type drawn
//! deterministically from the answers of other rows. The type comes from the
//! question template: the key prefix (`capital`, `ano`, `obra`, ...) and the
//! direction (`direct` / `inverted`; a `statement` row has the direct answer).
//! Keys that carry the whole question (`geral:Qual é ...`) have no template:
//! their type is the answer shape (number, proper name, lower-case word), and
//! the option set is marked `typed = false`.
//!
//! Each option is scored on the GPU by the total log-probability of its bytes
//! after the prompt; the question is right when the correct option has the
//! strictly highest score (ties are wrong). Chance is 1/4.
//!
//! Everything here is CPU-only: the option builder, prompt rendering, the
//! ranking and the binomial (Wilson) interval.

use std::collections::BTreeMap;

use crate::model::SimpleRng;

/// Number of options per question (1 correct + 3 distractors).
pub const OPTIONS: usize = 4;

/// One row of the fact exam file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactRow {
    /// `unseen-phrasing` (taught facts, new wording) or `unseen-fact` (never taught).
    pub set: String,
    /// `direct`, `inverted` or `statement`.
    pub kind: String,
    /// `type:entity`, e.g. `capital:da Holanda`.
    pub key: String,
    /// Question (or, for `statement`, the sentence that holds the answer).
    pub question: String,
    /// Accepted answers; the first one is the option shown.
    pub accepted: Vec<String>,
}

/// Parse the exam TSV (header line skipped; rows with fewer than 5 columns dropped).
pub fn parse_rows(text: &str) -> Vec<FactRow> {
    text.lines().skip(1).filter_map(|l| {
        let c: Vec<&str> = l.split('\t').collect();
        (c.len() >= 5).then(|| FactRow {
            set: c[0].into(), kind: c[1].into(), key: c[2].into(), question: c[3].into(),
            accepted: c[4].split(';').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        })
    }).filter(|r| !r.accepted.is_empty()).collect()
}

/// Lower case, letters and digits only, single spaces, a space at both ends
/// (the same normalisation as the generation exam).
pub fn plain(s: &str) -> String {
    let t: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    format!(" {} ", t.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Shape of an answer: `num` (starts with a digit), `name` (starts upper case) or `word`.
pub fn shape(answer: &str) -> &'static str {
    match answer.chars().next() {
        Some(c) if c.is_ascii_digit() => "num",
        Some(c) if c.is_uppercase() => "name",
        _ => "word",
    }
}

/// Direction of a row for typing: statements carry the direct answer.
fn direction(kind: &str) -> &'static str {
    if kind == "inverted" { "inv" } else { "dir" }
}

/// Whether the key names a template (`capital:da Holanda`) rather than holding the
/// question itself (`geral:Qual é o maior país do mundo em área?`).
pub fn templated(row: &FactRow) -> bool {
    match row.key.split_once(':') {
        Some((_, entity)) => entity.trim() != row.question.trim() && !entity.trim_end().ends_with('?'),
        None => false,
    }
}

/// Type of a row: `t:<prefix>:<dir>` for templated keys, `s:<dir>:<shape>` otherwise.
pub fn type_of(row: &FactRow) -> String {
    let dir = direction(&row.kind);
    if templated(row) {
        format!("t:{}:{dir}", row.key.split(':').next().unwrap_or(""))
    } else {
        format!("s:{dir}:{}", shape(&row.accepted[0]))
    }
}

/// Shape-only type of a row (fallback pool when a template has too few answers).
pub fn shape_type(row: &FactRow) -> String {
    format!("s:{}:{}", direction(&row.kind), shape(&row.accepted[0]))
}

/// Whether two answers clash: equal or one contained in the other, word-aligned, after `plain`.
pub fn clash(a: &str, b: &str) -> bool {
    let (a, b) = (plain(a), plain(b));
    a.trim().is_empty() || b.trim().is_empty() || a.contains(&b) || b.contains(&a)
}

/// Pools of distinct first answers per type, in order of first appearance.
/// Every row enters two pools: its own type and its shape type.
pub fn pools(rows: &[FactRow]) -> BTreeMap<String, Vec<String>> {
    let mut p: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for r in rows {
        let a = &r.accepted[0];
        for t in [type_of(r), shape_type(r)] {
            let v = p.entry(t).or_default();
            if !v.iter().any(|x| plain(x) == plain(a)) { v.push(a.clone()); }
        }
    }
    p
}

/// Deterministic 64-bit FNV-1a hash (seeds the per-question draw).
pub fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// The options of one question.
#[derive(Clone, Debug, PartialEq)]
pub struct OptionSet {
    /// Index of the row in the exam.
    pub row: usize,
    /// Option texts; `options[0]` is the target (correct, or the swapped answer in the control).
    pub options: [String; OPTIONS],
    /// True when the distractors came from the row's own template type.
    pub typed: bool,
}

/// Draw `n` distinct entries of `pool` that clash with none of `avoid` nor with each other.
fn draw(pool: &[String], avoid: &[&str], n: usize, rng: &mut SimpleRng) -> Option<Vec<String>> {
    let ok: Vec<&String> = pool.iter().filter(|c| avoid.iter().all(|a| !clash(c, a))).collect();
    let mut idx: Vec<usize> = (0..ok.len()).collect();
    let mut out: Vec<String> = Vec::new();
    // Partial Fisher-Yates: deterministic given the rng.
    let mut k = 0;
    while out.len() < n && k < idx.len() {
        let j = k + (rng.next_u64() % (idx.len() - k) as u64) as usize;
        idx.swap(k, j);
        let c = ok[idx[k]];
        if out.iter().all(|o| !clash(o, c)) { out.push(c.clone()); }
        k += 1;
    }
    (out.len() == n).then_some(out)
}

/// Options of row `i`. `target` is the answer put in `options[0]`
/// (the row's own first answer, or another row's in the shuffled control);
/// distractors clash with no accepted answer of the row and not with `target`.
/// Falls back to the shape pool when the template pool is too small; `None` if both are.
pub fn build_options(rows: &[FactRow], pools: &BTreeMap<String, Vec<String>>, i: usize, target: &str, seed: u64) -> Option<OptionSet> {
    let r = &rows[i];
    let mut avoid: Vec<&str> = r.accepted.iter().map(|s| s.as_str()).collect();
    avoid.push(target);
    let mut rng = SimpleRng::new(seed ^ fnv(&r.question) ^ fnv(&r.key).rotate_left(17));
    let own = type_of(r);
    let typed = own.starts_with("t:");
    let tries: Vec<(String, bool)> = if typed { vec![(own, true), (shape_type(r), false)] } else { vec![(own, false)] };
    for (t, is_typed) in tries {
        if let Some(d) = pools.get(&t).and_then(|p| draw(p, &avoid, OPTIONS - 1, &mut rng)) {
            return Some(OptionSet { row: i, options: [target.to_string(), d[0].clone(), d[1].clone(), d[2].clone()], typed: is_typed });
        }
    }
    None
}

/// Shuffled-control targets: for every row, the first answer of another row of
/// the same type whose answer clashes with none of this row's accepted answers
/// (the next such row in file order, cyclically). `None` when no row qualifies.
pub fn shuffled_targets(rows: &[FactRow]) -> Vec<Option<String>> {
    let mut by_type: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() { by_type.entry(type_of(r)).or_default().push(i); }
    rows.iter().enumerate().map(|(i, r)| {
        let same = &by_type[&type_of(r)];
        let at = same.iter().position(|&j| j == i).unwrap_or(0);
        (1..same.len()).map(|k| &rows[same[(at + k) % same.len()]]).map(|o| &o.accepted[0])
            .find(|a| r.accepted.iter().all(|x| !clash(a, x))).cloned()
    }).collect()
}

/// Upper-case the first character.
pub fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() }
}

/// Question form, the format of the generation exam: prompt
/// `{shots}Pergunta: {q}\nResposta:` and continuation ` {Option}.`.
pub fn render_qa(shots: &str, question: &str, option: &str) -> (Vec<u8>, Vec<u8>) {
    let o = capitalise(option.trim().trim_end_matches('.'));
    (format!("{shots}Pergunta: {question}\nResposta:").into_bytes(), format!(" {o}.").into_bytes())
}

/// Byte offset and length of the first of `accepted` found in `sentence` (case-insensitive,
/// ASCII folding only so offsets stay valid), longest accepted answer first.
pub fn locate(sentence: &str, accepted: &[String]) -> Option<(usize, usize)> {
    let low = sentence.to_lowercase();
    if low.len() != sentence.len() { return None; }
    let mut acc: Vec<&String> = accepted.iter().collect();
    acc.sort_by_key(|a| std::cmp::Reverse(a.len()));
    acc.into_iter().find_map(|a| {
        let al = a.to_lowercase();
        (al.len() == a.len() && !al.is_empty()).then(|| low.find(&al).map(|p| (p, a.len()))).flatten()
    })
}

/// Statement (cloze) form: prompt `\n` + the sentence up to the answer; continuation
/// the option (upper-cased if the original was) + the rest of the sentence.
/// `None` when no accepted answer is found in the sentence.
pub fn render_cloze(sentence: &str, accepted: &[String], option: &str) -> Option<(Vec<u8>, Vec<u8>)> {
    let (p, n) = locate(sentence, accepted)?;
    let upper = sentence[p..].chars().next().is_some_and(|c| c.is_uppercase());
    let o = if upper { capitalise(option) } else { option.to_string() };
    Some((format!("\n{}", &sentence[..p]).into_bytes(), format!("{o}{}", &sentence[p + n..]).into_bytes()))
}

/// Ranking result of one question.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    /// Correct option strictly first by total log-probability.
    pub right_total: bool,
    /// Correct option strictly first by log-probability per byte.
    pub right_norm: bool,
}

/// `nll[k]` = total negative log-likelihood (nats) of option k, `len[k]` its byte count;
/// option 0 is the correct one.
pub fn verdict(nll: &[f32; OPTIONS], len: &[usize; OPTIONS]) -> Verdict {
    let norm: Vec<f64> = (0..OPTIONS).map(|k| nll[k] as f64 / len[k].max(1) as f64).collect();
    Verdict {
        right_total: (1..OPTIONS).all(|k| nll[0] < nll[k]),
        right_norm: (1..OPTIONS).all(|k| norm[0] < norm[k]),
    }
}

/// Wilson 95 % interval of `k` successes in `n` trials, in percent.
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 { return (0.0, 100.0); }
    let (z, n, p) = (1.96f64, n as f64, k as f64 / n as f64);
    let d = 1.0 + z * z / n;
    let c = (p + z * z / (2.0 * n)) / d;
    let h = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / d;
    (100.0 * (c - h).max(0.0), 100.0 * (c + h).min(1.0))
}

/// Cohen's kappa of two paired yes/no series.
pub fn kappa(a: &[bool], b: &[bool]) -> f64 {
    let n = a.len().min(b.len()) as f64;
    if n == 0.0 { return 0.0; }
    let both = a.iter().zip(b).filter(|(x, y)| x == y).count() as f64 / n;
    let pa = a.iter().filter(|x| **x).count() as f64 / n;
    let pb = b.iter().filter(|x| **x).count() as f64 / n;
    let pe = pa * pb + (1.0 - pa) * (1.0 - pb);
    if (1.0 - pe).abs() < 1e-12 { 1.0 } else { (both - pe) / (1.0 - pe) }
}

/// Shared-option groups: `selected` rows are bucketed by `bucket(row)` (e.g. split + type),
/// shuffled deterministically inside each bucket, and packed greedily into groups of
/// [`OPTIONS`] rows whose answers clash with no accepted answer of the others.
/// Every row of a group gets the same four options (the four first answers), so a
/// scoring that ignores the question ranks the same option first for all four rows:
/// exactly one of them is right and question-blind accuracy is 25 % by construction.
/// Rows that do not fit a full group are left out.
pub fn groups(rows: &[FactRow], selected: &[usize], bucket: impl Fn(&FactRow) -> String, seed: u64) -> Vec<[usize; OPTIONS]> {
    let mut by: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &i in selected { by.entry(bucket(&rows[i])).or_default().push(i); }
    let fits = |g: &[usize], i: usize| g.iter().all(|&j| {
        rows[i].accepted.iter().all(|a| rows[j].accepted.iter().all(|b| !clash(a, b)))
    });
    let mut out = Vec::new();
    for (name, mut v) in by {
        let mut rng = SimpleRng::new(seed ^ fnv(&name));
        for k in (1..v.len()).rev() { let j = (rng.next_u64() % (k as u64 + 1)) as usize; v.swap(k, j); }
        let mut open: Vec<Vec<usize>> = Vec::new();
        for i in v {
            match open.iter_mut().find(|g| fits(g, i)) {
                Some(g) => g.push(i),
                None => open.push(vec![i]),
            }
            if let Some(k) = open.iter().position(|g| g.len() == OPTIONS) {
                let g = open.remove(k);
                out.push([g[0], g[1], g[2], g[3]]);
            }
        }
    }
    out
}

/// Replacement question for row `i` (second negative control): a row of the same
/// bucket, outside `group`, whose answers clash with none of the group's answers,
/// drawn deterministically (not the neighbour in file order: neighbours are related
/// facts, e.g. the next country of the same region).
pub fn replacement(rows: &[FactRow], pool: &[usize], group: &[usize], i: usize, seed: u64) -> Option<usize> {
    let ok: Vec<usize> = pool.iter().copied().filter(|&r| !group.contains(&r) && group.iter().all(|&g| {
        rows[r].accepted.iter().all(|a| rows[g].accepted.iter().all(|b| !clash(a, b)))
    })).collect();
    if ok.is_empty() { return None; }
    let mut rng = SimpleRng::new(seed ^ fnv(&rows[i].question).rotate_left(29) ^ 0x5eed);
    Some(ok[(rng.next_u64() % ok.len() as u64) as usize])
}

/// Exact two-sided McNemar p-value from the discordant counts `b` and `c`
/// (binomial test of `min(b, c)` in `b + c` trials at 1/2).
pub fn mcnemar_p(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 { return 1.0; }
    let k = b.min(c);
    // log of C(n, j) / 2^n, summed for j <= k.
    let mut lc = -(n as f64) * std::f64::consts::LN_2; // j = 0
    let mut tail = lc.exp();
    for j in 1..=k {
        lc += ((n - j + 1) as f64).ln() - (j as f64).ln();
        tail += lc.exp();
    }
    (2.0 * tail).min(1.0)
}

/// One `MC2` line of `score2` (examples/mc_exam.rs), as `pair` reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Mc2 {
    /// Design, form and the question's identity: `row=N` (exam row index) when the line has it;
    /// older outputs without it use the question text, its own answer and the occurrence count.
    pub key: (String, String, String),
    /// Split (`taught` / `never-taught`).
    pub split: String,
    /// Typed subset.
    pub typed: bool,
    /// Verbatim leak flag: `None` when the run had no LEAKED file (`-`).
    pub leak: Option<bool>,
    /// The six verdict columns.
    pub verdicts: [bool; 6],
}

/// Parse the `MC2` lines of a `score2` output. Rows with the same question text stay apart.
pub fn parse_mc2(text: &str) -> Vec<Mc2> {
    let mut seen: BTreeMap<(String, String, String), usize> = BTreeMap::new();
    text.lines().filter_map(|l| {
        let c: Vec<&str> = l.split('\t').collect();
        if c.len() < 16 || c[0] != "MC2" { return None; }
        let id = match c.get(16).and_then(|x| x.strip_prefix("row=")) {
            Some(row) => format!("row={row}"),
            None => {
                let own = c[15].split(" | ").next().unwrap_or("").rsplit_once('=').map_or("", |x| x.0);
                let base = (c[1].to_string(), c[2].to_string(), format!("{}\u{1}{own}", c[7]));
                let n = seen.entry(base).or_default();
                *n += 1;
                format!("q={}\u{1}{own}\u{1}{}", c[7], *n)
            }
        };
        Some(Mc2 { key: (c[1].to_string(), c[2].to_string(), id), split: c[3].to_string(), typed: c[5] == "typed",
                   leak: match c[6] { "1" => Some(true), "0" => Some(false), _ => None },
                   verdicts: std::array::from_fn(|k| c[8 + k] == "1") })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(set: &str, kind: &str, key: &str, q: &str, a: &str) -> FactRow {
        FactRow { set: set.into(), kind: kind.into(), key: key.into(), question: q.into(), accepted: a.split(';').map(String::from).collect() }
    }

    fn exam() -> Vec<FactRow> {
        let mut v = Vec::new();
        for (c, k) in [("Alemanha", "Berlim"), ("França", "Paris"), ("Itália", "Roma"), ("Peru", "Lima"), ("Chile", "Santiago")] {
            v.push(row("unseen-fact", "direct", &format!("capital:da {c}"), &format!("Qual é a capital da {c}?"), k));
            v.push(row("unseen-fact", "inverted", &format!("capital:da {c}"), &format!("{k} é a capital de qual país?"), c));
        }
        for (e, y) in [("a queda da Bastilha", "1789"), ("o descobrimento", "1500"), ("a independência", "1822"), ("a abolição", "1888")] {
            v.push(row("unseen-phrasing", "direct", &format!("ano:{e}"), &format!("Em que ano foi {e}?"), y));
        }
        v.push(row("unseen-fact", "direct", "geral:Qual é o maior país do mundo em área?", "Qual é o maior país do mundo em área?", "Rússia"));
        v
    }

    #[test]
    fn types_follow_template_and_direction() {
        let e = exam();
        assert_eq!(type_of(&e[0]), "t:capital:dir");
        assert_eq!(type_of(&e[1]), "t:capital:inv");
        assert_eq!(type_of(&e[10]), "t:ano:dir");
        assert_eq!(type_of(e.last().unwrap()), "s:dir:name");
        assert_eq!(shape("1789"), "num");
        assert_eq!(shape("geologia"), "word");
    }

    #[test]
    fn options_are_same_type_distinct_and_deterministic() {
        let e = exam();
        let p = pools(&e);
        for i in 0..e.len() {
            let o = build_options(&e, &p, i, &e[i].accepted[0], 7).expect("options");
            assert_eq!(o.options[0], e[i].accepted[0]);
            for k in 1..OPTIONS {
                assert!(!clash(&o.options[k], &e[i].accepted[0]), "distractor equals the answer");
                for j in 1..k { assert!(!clash(&o.options[k], &o.options[j])); }
                // Same type: a capital question only gets capitals, a year only years.
                if o.typed { assert!(p[&type_of(&e[i])].contains(&o.options[k])); }
            }
            assert_eq!(o, build_options(&e, &p, i, &e[i].accepted[0], 7).unwrap(), "same seed, same options");
        }
        // Direct capital question: distractors are capitals, inverted: countries.
        let d = build_options(&e, &p, 0, "Berlim", 7).unwrap();
        assert!(d.options[1..].iter().all(|x| ["Paris", "Roma", "Lima", "Santiago"].contains(&x.as_str())));
        let inv = build_options(&e, &p, 1, "Alemanha", 7).unwrap();
        assert!(inv.options[1..].iter().all(|x| ["França", "Itália", "Peru", "Chile"].contains(&x.as_str())));
        // Year pool has exactly 4 answers: the three others are the distractors.
        let y = build_options(&e, &p, 10, "1789", 7).unwrap();
        let mut ys: Vec<&str> = y.options[1..].iter().map(|s| s.as_str()).collect();
        ys.sort();
        assert_eq!(ys, ["1500", "1822", "1888"]);
    }

    #[test]
    fn too_small_pool_falls_back_or_refuses() {
        let e = vec![row("s", "direct", "x:a", "q1", "um"), row("s", "direct", "x:b", "q2", "dois")];
        assert!(build_options(&e, &pools(&e), 0, "um", 1).is_none());
    }

    #[test]
    fn shuffled_control_never_targets_the_true_answer() {
        let e = exam();
        let t = shuffled_targets(&e);
        let p = pools(&e);
        for (i, s) in t.iter().enumerate() {
            let Some(s) = s else { continue };
            assert!(e[i].accepted.iter().all(|a| !clash(a, s)));
            assert_eq!(type_of(&e[i]), type_of(e.iter().find(|r| &r.accepted[0] == s).unwrap()));
            if let Some(o) = build_options(&e, &p, i, s, 3) {
                assert!(o.options.iter().all(|x| e[i].accepted.iter().all(|a| !clash(a, x))), "true answer among control options");
            }
        }
    }

    #[test]
    fn rendering() {
        let (p, c) = render_qa("", "Qual é a capital da Alemanha?", "berlim");
        assert_eq!(p, b"Pergunta: Qual \xc3\xa9 a capital da Alemanha?\nResposta:");
        assert_eq!(c, b" Berlim.");
        let acc = vec!["Buenos Aires".to_string()];
        let (p, c) = render_cloze("A cidade de Buenos Aires é a capital.", &acc, "Lima").unwrap();
        assert_eq!(String::from_utf8(p).unwrap(), "\nA cidade de ");
        assert_eq!(String::from_utf8(c).unwrap(), "Lima é a capital.");
        let acc = vec!["fim".to_string(), "final".to_string()];
        let (p, c) = render_cloze("O contrário de começo é final.", &acc, "meio").unwrap();
        assert_eq!(String::from_utf8(p).unwrap(), "\nO contrário de começo é ");
        assert_eq!(String::from_utf8(c).unwrap(), "meio.");
        assert!(render_cloze("Nada aqui.", &acc, "x").is_none());
    }

    #[test]
    fn verdict_maths() {
        // Total: option 0 lowest NLL wins; per byte: a long option can win.
        let v = verdict(&[3.0, 4.0, 5.0, 6.0], &[3, 3, 3, 3]);
        assert!(v.right_total && v.right_norm);
        let v = verdict(&[6.0, 4.0, 9.0, 9.0], &[12, 2, 9, 9]);
        assert!(!v.right_total && v.right_norm);
        // A tie is wrong.
        assert!(!verdict(&[4.0, 4.0, 5.0, 6.0], &[1, 1, 1, 1]).right_total);
    }

    #[test]
    fn interval_and_kappa() {
        let (lo, hi) = wilson(25, 100);
        assert!((lo - 17.5).abs() < 0.2 && (hi - 34.4).abs() < 0.2, "{lo} {hi}");
        assert_eq!(wilson(0, 0), (0.0, 100.0));
        assert!((kappa(&[true, false, true, false], &[true, false, true, false]) - 1.0).abs() < 1e-12);
        assert!(kappa(&[true, true, false, false], &[true, false, true, false]).abs() < 1e-12);
    }

    #[test]
    fn parse_skips_header_and_short_rows() {
        let r = parse_rows("set\tkind\tkey\tquestion\taccepted answers\na\tdirect\tk:x\tq?\tA;B\nbad\n");
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].accepted, ["A", "B"]);
    }

    #[test]
    fn groups_share_options_and_blind_scoring_is_exactly_chance() {
        let mut e = exam();
        for (c, k) in [("Japão", "Tóquio"), ("China", "Pequim"), ("Índia", "Nova Délhi")] {
            e.push(row("unseen-fact", "direct", &format!("capital:do {c}"), &format!("Qual é a capital do {c}?"), k));
        }
        let sel: Vec<usize> = (0..e.len()).collect();
        let g = groups(&e, &sel, |r| format!("{} {}", r.set, type_of(r)), 5);
        assert!(!g.is_empty());
        let mut seen = std::collections::HashSet::new();
        for grp in &g {
            let b: Vec<String> = grp.iter().map(|&i| format!("{} {}", e[i].set, type_of(&e[i]))).collect();
            assert!(b.iter().all(|x| x == &b[0]), "one bucket per group");
            for (x, &i) in grp.iter().enumerate() {
                assert!(seen.insert(i), "a row in two groups");
                for &j in &grp[x + 1..] { assert!(!clash(&e[i].accepted[0], &e[j].accepted[0])); }
            }
            // Any question-blind score (here: a fixed preference by text) is right for exactly one row.
            let best = grp.iter().map(|&i| &e[i].accepted[0]).max().unwrap();
            assert_eq!(grp.iter().filter(|&&i| &e[i].accepted[0] == best).count(), 1);
        }
        assert_eq!(g, groups(&e, &sel, |r| format!("{} {}", r.set, type_of(r)), 5), "deterministic");
        // Replacement: same bucket, other group, answer not among the options.
        let pool: Vec<usize> = (0..e.len()).filter(|&i| type_of(&e[i]) == type_of(&e[g[0][0]]) && e[i].set == e[g[0][0]].set).collect();
        if let Some(r) = replacement(&e, &pool, &g[0], g[0][0], 1) {
            assert!(!g[0].contains(&r));
            assert!(g[0].iter().all(|&i| !clash(&e[i].accepted[0], &e[r].accepted[0])));
        }
    }

    #[test]
    fn mcnemar_values() {
        assert_eq!(mcnemar_p(0, 0), 1.0);
        assert!((mcnemar_p(5, 5) - 1.0).abs() < 1e-12);
        // b = 0, c = 6: 2 * 0.5^6 = 0.03125.
        assert!((mcnemar_p(0, 6) - 0.03125).abs() < 1e-12);
        // b = 2, c = 10: 2 * (1 + 12 + 66) / 4096 = 0.03857.
        assert!((mcnemar_p(2, 10) - 2.0 * 79.0 / 4096.0).abs() < 1e-12);
    }

    #[test]
    fn mc2_lines_key_on_the_row_and_keep_duplicate_questions() {
        let line = |q: &str, own: &str, leak: &str, row: Option<usize>| {
            let mut l = format!("MC2\tgroup\tqa\tnever-taught\tdirect\ttyped\t{leak}\t{q}\t1\t0\t1\t0\t0\t0\tother?\t{own}=1.5/2/3 | X=4/5/6");
            if let Some(r) = row { l += &format!("\trow={r}"); }
            l
        };
        // New outputs: the row id is the key, two rows with one question text stay two.
        let t = [line("Q?", "A", "0", Some(7)), line("Q?", "B", "1", Some(9)), line("Q?", "A", "-", Some(11))].join("\n");
        let m = parse_mc2(&t);
        assert_eq!(m.len(), 3);
        let keys: std::collections::BTreeSet<_> = m.iter().map(|x| x.key.clone()).collect();
        assert_eq!(keys.len(), 3);
        assert_eq!(m[0].key.2, "row=7");
        assert_eq!((m[0].leak, m[1].leak, m[2].leak), (Some(false), Some(true), None));
        assert_eq!(m[0].verdicts, [true, false, true, false, false, false]);
        // Old outputs (no row column): question + own answer + occurrence, still three keys.
        let old = [line("Q?", "A", "0", None), line("Q?", "B", "0", None), line("Q?", "A", "0", None)].join("\n");
        let keys: std::collections::BTreeSet<_> = parse_mc2(&old).into_iter().map(|x| x.key).collect();
        assert_eq!(keys.len(), 3);
    }
}
