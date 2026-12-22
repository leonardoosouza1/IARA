//! Questions to a BRASA model, answered greedily from cached state until the line ends.
//!
//! `ask CONFIG.json WEIGHTS facts EXAM.tsv [EVERY]`   exam rows: set, kind, key, question, accepted answers (`;` between them), and optionally a passage to read
//! `ask CONFIG.json WEIGHTS reading EXAM.txt`         documents `Texto:` + pairs `Pergunta:` / `Resposta:`, blank line between documents
//! `ask CONFIG.json WEIGHTS chat QUESTIONS.txt [TEMPERATURE]`  one question per line; the answer ends at a blank line or at the next question
//! `ask CONFIG.json WEIGHTS many QUESTIONS.txt [N] [TEMPERATURE]`  N sampled answers per question, tab-separated: question index, draw, question, answer
//! `ask CONFIG.json WEIGHTS memchat CONTAINER QUESTIONS.txt WINDOWS_OUT`  chat, each question first searched in a byte memory
//!   (see `byte_memory.rs`); the model reads "Texto: <windows>\nPergunta: q\nResposta:". WINDOWS_OUT gets what was read.
//! `ask CONFIG.json WEIGHTS memfacts CONTAINER EXAM.tsv WINDOWS_OUT [EVERY]`  the facts exam, passages from the byte memory;
//!   prints whether the accepted answer was inside the passage (HIT) and the hit rate per group.
//!   MEMRAND=1: control, each question gets the passage of another question (index + n/2), cut to its own length.
//!   MEMENGINE=host|gpu (default gpu), HALF, CAP, BUDGET: search settings.
//!   memchat only: READ=prefix reads "Texto: <windows>\n" in one pass, then the question byte by byte, and keeps the
//!   reading state of each passage (LRU, CACHE_MB, default 8192) for when the same passage comes again; PASSES=2 answers twice.
//!   MEMSELECT=garimpo (G1): among POOL (24) best windows keep those whose saved bits on the question exceed
//!   LAMBDA * bytes; STRESS=theta (G2): no text when the doubt (mean entropy of a 16-byte draft) is below theta.
//! `ask CONFIG.json WEIGHTS tune CONTAINER PAIRS.txt OUT`  picks LAMBDA and STRESS on held-out pairs.
//!   MEMSELECT=r1|r2|r12|r3draft|r3pmi (r12: R1 and R2 in turns): answer-shaped search (`answer_memory.rs`): R1 answer patterns around the
//!   question's subject, R2 the question's runs cut to sentences, R3 garimpo on the answer (draft or PMI) over
//!   both, ranked by saved bits - LAMBDA2 * bytes; passages of ASENT (5) sentences, ABUDGET (500) bytes.
//! `ask CONFIG.json WEIGHTS mempass CONTAINER QUESTIONS.txt OUT.tsv`  retrieval only (no model is loaded): the r12 passage of
//!   every question and its sentences, for building reading lessons.
//! `ask CONFIG.json WEIGHTS tune3 CONTAINER PAIRS.txt OUT`  picks the STRESS theta for any MEMSELECT on held-out pairs.
//! `ask CONFIG.json WEIGHTS tune2 CONTAINER PAIRS.txt OUT`  picks LAMBDA2 for MEMSELECT=r3draft|r3pmi.
//! CAD=alpha (facts, memfacts, reading): context-aware decoding against the same prompt without its text (see `answer_cad`).
//! SHOTS=1 puts three solved examples before every question (for models that were never taught the format).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use iara_brasa::answer_memory::{find_all, passage, AnswerSettings, Found, Sent};
use iara_brasa::byte_memory::{recall_all, GpuEngine, HostEngine, Index, Recall, Settings};
use iara_brasa::batched::BatchInput;
use iara_brasa::cache::{CachedGenerator, Snapshot};
use iara_brasa::generate::draw;
use iara_brasa::model::SimpleRng;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;

const SLOTS: usize = 8;
const SHOTS: &str = "Pergunta: Quantos dias tem uma semana?\nResposta: Sete.\nPergunta: Qual é a cor do céu sem nuvens?\nResposta: Azul.\nPergunta: Que animal mia?\nResposta: O gato.\n";

struct Job { group: String, prompt: String, accepted: Vec<String> }

/// Lower case, letters and digits only, words separated by one space, with a space at both ends.
fn plain(s: &str) -> String {
    let t: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    format!(" {} ", t.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn right(answer: &str, accepted: &[String]) -> bool {
    let a = plain(answer);
    // "Não sei" is right only where it is the accepted answer, and no long answer passes by containing everything.
    accepted.iter().any(|x| { let x = plain(x); x.len() > 2 && a.contains(&x) && a.split_whitespace().count() <= x.split_whitespace().count() + 6 })
}

fn answer(g: &mut CachedGenerator, m: &mut BrasaModel, jobs: &[Job], limit: usize, gpu: &mut GpuContext) -> Vec<String> {
    let best = |l: &[f32]| (0..256).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u8;
    let mut out = vec![Vec::new(); jobs.len()];
    let mut next: Vec<Option<u8>> = vec![None; SLOTS];
    for (s, j) in jobs.iter().enumerate() { next[s] = Some(best(g.start(m, s, j.prompt.as_bytes(), gpu))); }
    loop {
        for s in 0..jobs.len() {
            if let Some(b) = next[s] {
                if b == b'\n' || out[s].len() == limit { next[s] = None } else { out[s].push(b) }
            }
        }
        if next.iter().all(|x| x.is_none()) { break }
        g.step(m, &next, gpu);
        for s in 0..jobs.len() { if next[s].is_some() { next[s] = Some(best(g.logits(s))); } }
    }
    out.iter().map(|o| String::from_utf8_lossy(o).trim().to_string()).collect()
}

/// CAD=alpha (SUGGESTION, inference only): context-aware decoding. Each job runs twice, with its prompt and with the
/// prompt minus its "Texto: ...\n" line; the byte chosen maximises (1 + alpha) * log p(b | text, q) - alpha * log p(b | q),
/// so what the text adds wins over what memory alone says (among plausible bytes, CADB). Both copies are fed the chosen byte. SLOTS / 2 jobs at a time.
fn answer_cad(g: &mut CachedGenerator, m: &mut BrasaModel, jobs: &[Job], limit: usize, alpha: f32, gpu: &mut GpuContext) -> Vec<String> {
    let half = SLOTS / 2;
    assert!(jobs.len() <= half);
    let logsm = |l: &[f32]| { let mx = l[..256].iter().cloned().fold(f32::MIN, f32::max); let z = l[..256].iter().map(|x| (x - mx).exp()).sum::<f32>().ln() + mx; l[..256].iter().map(|x| x - z).collect::<Vec<f32>>() };
    // Plausibility (CADB, default 0.1): only bytes with p(b | text, q) >= CADB * max_b p(b | text, q) compete, so the
    // contrast cannot pick a byte the reading model itself finds implausible (Li et al. 2023, contrastive decoding).
    let beta = envf("CADB", 0.1).ln() as f32;
    let pick = |a: &[f32], b: &[f32]| {
        let (la, lb) = (logsm(a), logsm(b));
        let top = la.iter().cloned().fold(f32::MIN, f32::max);
        let sc = |i: usize| if la[i] >= top + beta { (1.0 + alpha) * la[i] - alpha * lb[i] } else { f32::MIN };
        (0..256).fold(0, |k, i| if sc(i) > sc(k) { i } else { k }) as u8
    };
    let bare = |p: &str| match (p.starts_with("Texto: "), p.find("\nPergunta: ")) { (true, Some(k)) => p[k + 1..].to_string(), _ => p.to_string() };
    let mut out = vec![Vec::new(); jobs.len()];
    let mut next: Vec<Option<u8>> = vec![None; SLOTS];
    for (s, j) in jobs.iter().enumerate() {
        let a = g.start(m, s, j.prompt.as_bytes(), gpu).to_vec();
        let b = g.start(m, half + s, bare(&j.prompt).as_bytes(), gpu).to_vec();
        next[s] = Some(pick(&a, &b));
    }
    loop {
        for s in 0..jobs.len() {
            if let Some(b) = next[s] {
                if b == b'\n' || out[s].len() == limit { next[s] = None } else { out[s].push(b) }
            }
            next[half + s] = next[s];
        }
        if next.iter().all(|x| x.is_none()) { break }
        g.step(m, &next, gpu);
        for s in 0..jobs.len() { if next[s].is_some() { next[s] = Some(pick(g.logits(s), g.logits(half + s))); } }
    }
    out.iter().map(|o| String::from_utf8_lossy(o).trim().to_string()).collect()
}

fn env(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn envf(k: &str, d: f64) -> f64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// Search every question in the byte memory in `container`, all in one batch (GPU unless MEMENGINE=host).
fn search(container: &str, qs: &[String], pool: usize, gpu: &mut GpuContext) -> Vec<Recall> {
    let s = Settings { half: env("HALF", 300), cap: env("CAP", 200), budget: env("BUDGET", 1500), pool };
    let ix = Index::open(Path::new(container)).expect("container");
    let qb: Vec<Vec<u8>> = qs.iter().map(|q| q.as_bytes().to_vec()).collect();
    let t0 = std::time::Instant::now();
    let (r, tm): (Vec<Recall>, _) = if std::env::var("MEMENGINE").as_deref() == Ok("host") {
        let mut e = HostEngine { ix: &ix, threads: env("THREADS", 8) };
        recall_all(&mut e, ix.count as u64, &qb, &s, None)
    } else {
        let mut e = GpuEngine::load(&ix, gpu);
        eprintln!("TIME byte memory to VRAM: {:.2} GB in {:.2} s", e.vram_bytes as f64 / 1e9, e.load_seconds);
        recall_all(&mut e, ix.count as u64, &qb, &s, None)
    };
    eprintln!("TIME search: {} questions in {:.3} s (probe {:.3}, gather {:.3}, score {:.3}, select {:.3})", qs.len(), t0.elapsed().as_secs_f64(), tm.probe, tm.gather, tm.score, tm.select);
    r
}

/// Bits the model spends on `text[from..]` after reading `text[..from]`, for every item, BITS_BATCH (8) per forward pass.
fn bits(m: &mut BrasaModel, items: &[(Vec<u8>, usize)], gpu: &mut GpuContext) -> Vec<f64> {
    let per = env("BITS_BATCH", 8);
    let t = m.config.max_seq_len;
    let dev = gpu.alloc_bytes(per * t).expect("alloc");
    let (mut out, mut row) = (Vec::with_capacity(items.len()), vec![0f32; 256]);
    for part in items.chunks(per) {
        let longest = part.iter().map(|x| x.0.len()).max().unwrap_or(1);
        assert!(longest <= t, "text of {longest} bytes, window {t}");
        let seq_len = longest.next_multiple_of(128).min(t);
        let mut buf = vec![b' '; part.len() * seq_len];
        for (b, (x, _)) in part.iter().enumerate() { buf[b * seq_len..b * seq_len + x.len()].copy_from_slice(x); }
        m.upload_windows(&buf, dev, seq_len, part.len(), seq_len, gpu).expect("upload");
        m.forward_eval(&BatchInput { input: dev, target: dev, stride: seq_len, batch: part.len(), seq_len }, gpu);
        for (b, (x, from)) in part.iter().enumerate() {
            let mut sum = 0.0;
            for r in from.max(&1) - 1..x.len() - 1 {
                m.logits_row(b * seq_len + r, &mut row, gpu);
                let mx = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
                let z: f64 = row.iter().map(|&v| (v as f64 - mx).exp()).sum();
                sum += (z.ln() - (row[x[r + 1] as usize] as f64 - mx)) / std::f64::consts::LN_2;
            }
            out.push(sum);
        }
    }
    // SAFETY: allocated above.
    unsafe { gpu.free(dev) }.ok();
    out
}

/// Stress (G2): mean entropy in bits of the next byte over the first 16 bytes of a greedy draft, without any text.
fn doubt(m: &mut BrasaModel, qs: &[String], gpu: &mut GpuContext) -> Vec<f64> {
    let slots = env("DOUBT_SLOTS", SLOTS);
    let mut g = CachedGenerator::new(m, slots, gpu).expect("cached path");
    let mut out = Vec::with_capacity(qs.len());
    let entropy = |l: &[f32]| {
        let mx = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
        let p: Vec<f64> = l.iter().map(|&v| (v as f64 - mx).exp()).collect();
        let z: f64 = p.iter().sum();
        -p.iter().map(|&x| { let q = x / z; if q > 0.0 { q * q.log2() } else { 0.0 } }).sum::<f64>()
    };
    let best = |l: &[f32]| (0..256).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u8;
    for part in qs.chunks(slots) {
        let mut sum = vec![0.0; part.len()];
        let mut next = vec![None; slots];
        for (k, q) in part.iter().enumerate() {
            let l = g.start(m, k, format!("Pergunta: {q}\nResposta:").as_bytes(), gpu).to_vec();
            sum[k] += entropy(&l);
            next[k] = Some(best(&l));
        }
        for _ in 1..16 {
            g.step(m, &next, gpu);
            for k in 0..part.len() { let l = g.logits(k).to_vec(); sum[k] += entropy(&l); next[k] = Some(best(&l)); }
        }
        out.extend(sum.iter().map(|x| x / 16.0));
    }
    g.free(m, gpu);
    out
}

/// Garimpo (G1): bits each candidate window saves the model on the question bytes, in `r[i].candidates` order.
fn saved_bits(m: &mut BrasaModel, qs: &[String], r: &[Recall], gpu: &mut GpuContext) -> Vec<Vec<f64>> {
    let mut items = Vec::new();
    for (q, x) in qs.iter().zip(r) {
        let tail = format!("Pergunta: {q}\n");
        items.push((tail.clone().into_bytes(), "Pergunta: ".len()));
        for (_, w) in &x.candidates {
            let head = format!("Texto: {w}\n");
            items.push((format!("{head}{tail}").into_bytes(), head.len() + "Pergunta: ".len()));
        }
    }
    let b = bits(m, &items, gpu);
    let mut at = 0;
    r.iter().map(|x| {
        let none = b[at];
        let v = (0..x.candidates.len()).map(|k| none - b[at + 1 + k]).collect();
        at += 1 + x.candidates.len();
        v
    }).collect()
}

/// Windows that pay (saved bits - lambda * bytes > 0), best first, up to `budget` bytes; empty if none pays.
fn garimpo(r: &Recall, saved: &[f64], lambda: f64, budget: usize) -> String {
    let mut c: Vec<(f64, &str)> = r.candidates.iter().zip(saved).map(|((_, w), &s)| (s - lambda * w.len() as f64, w.as_str())).filter(|x| x.0 > 0.0).collect();
    c.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let (mut used, mut out) = (0, Vec::new());
    for (_, w) in c { if used + w.len() <= budget { used += w.len() + 1; out.push(w) } }
    out.join(" ")
}

/// Passages for `qs`, written with what was read to `log`.
/// MEMSELECT=garimpo: G1 picks among POOL (24) candidates with price LAMBDA bits per byte.
/// STRESS=theta: G2, questions whose doubt is below theta get no text. MEMRAND=1: control b,
/// the passage of question (i + n/2), cut to this question's own passage length.
fn memory_passages(container: &str, qs: &[String], log: &str, m: &mut BrasaModel, gpu: &mut GpuContext) -> Vec<String> {
    let g1 = std::env::var("MEMSELECT").as_deref() == Ok("garimpo");
    let r = search(container, qs, if g1 { env("POOL", 24) } else { 0 }, gpu);
    let budget = env("BUDGET", 1500);
    let mut own: Vec<String> = r.iter().map(|x| x.passage.clone()).collect();
    let mut saved = vec![Vec::new(); qs.len()];
    if g1 {
        let t0 = std::time::Instant::now();
        saved = saved_bits(m, qs, &r, gpu);
        let lambda = envf("LAMBDA", 0.01);
        own = r.iter().zip(&saved).map(|(x, s)| garimpo(x, s, lambda, budget)).collect();
        eprintln!("TIME garimpo: {:.2} s for {} candidates | lambda {lambda} | no window pays for {} of {} questions",
            t0.elapsed().as_secs_f64(), r.iter().map(|x| x.candidates.len()).sum::<usize>(), own.iter().filter(|p| p.is_empty()).count(), qs.len());
    }
    let sel = std::env::var("MEMSELECT").unwrap_or_default();
    let mut found: Vec<Found> = Vec::new();
    let mut r3: Vec<(Vec<Sent>, Vec<f64>, String)> = Vec::new();
    if matches!(sel.as_str(), "r1" | "r2" | "r12" | "r3draft" | "r3pmi") {
        let t0 = std::time::Instant::now();
        let ix = Index::open(Path::new(container)).expect("container");
        found = find_all(&ix, qs, &r, &answer_settings(), env("THREADS", 8));
        let (budget, max) = (env("ABUDGET", 500), env("ASENT", 5));
        eprintln!("TIME answer search ({sel}): {:.2} s", t0.elapsed().as_secs_f64());
        own = match sel.as_str() {
            "r1" => found.iter().map(|f| passage(&f.r1, budget, max)).collect(),
            "r2" => found.iter().map(|f| passage(&f.r2, budget, max)).collect(),
            "r12" => found.iter().map(|f| passage(&r12(f), budget, max)).collect(),
            _ => {
                let t1 = std::time::Instant::now();
                let pools = pools_of(&found);
                let (saved, drafts) = r3_saved(m, qs, &pools, sel == "r3pmi", gpu);
                let lambda = envf("LAMBDA2", 0.0);
                let ps: Vec<String> = pools.iter().zip(&saved).map(|(p, s)| r3_pick(p, s, lambda, budget, max)).collect();
                eprintln!("TIME r3 garimpo ({sel}): {:.2} s | lambda {lambda} | candidates {}", t1.elapsed().as_secs_f64(), pools.iter().map(Vec::len).sum::<usize>());
                r3 = pools.into_iter().zip(saved).zip(drafts).map(|((p, s), d)| (p, s, d)).collect();
                ps
            }
        };
        eprintln!("ANSWER SEARCH {sel}: no text for {} of {}", own.iter().filter(|p| p.is_empty()).count(), qs.len());
    }
    let mut doubts = vec![f64::NAN; qs.len()];
    if let Ok(theta) = std::env::var("STRESS") {
        let theta: f64 = theta.parse().expect("STRESS");
        let t0 = std::time::Instant::now();
        doubts = doubt(m, qs, gpu);
        for (p, d) in own.iter_mut().zip(&doubts) { if *d < theta { p.clear() } }
        eprintln!("TIME stress: {:.2} s | theta {theta} | answered without text: {} of {}", t0.elapsed().as_secs_f64(), doubts.iter().filter(|d| **d < theta).count(), qs.len());
    }
    let n = qs.len();
    let random = std::env::var("MEMRAND").is_ok();
    let mut out = Vec::with_capacity(n);
    let mut text = String::new();
    for (i, q) in qs.iter().enumerate() {
        let p = if random {
            let other = &own[(i + n / 2) % n];
            let mut cut = own[i].len().min(other.len());
            while !other.is_char_boundary(cut) { cut -= 1 }
            other[..cut].to_string()
        } else { own[i].clone() };
        let runs: Vec<String> = r[i].runs.iter().map(|x| format!("{:?} x{}", String::from_utf8_lossy(&x.bytes), x.count)).collect();
        let _ = write!(text, "=== {i}: {q}\nruns: {}\nwindows: {:?}\n", runs.join(" | "), r[i].chosen.iter().map(|c| (c.a, c.b)).collect::<Vec<_>>());
        if !doubts[i].is_nan() { let _ = writeln!(text, "doubt {:.3} bits", doubts[i]); }
        for (k, (c, w)) in r[i].candidates.iter().enumerate() {
            let _ = writeln!(text, "  cand {k} [{}..{}] score {} saved {:.2} bits, {} bytes: {}", c.a, c.b, c.score, saved[i].get(k).copied().unwrap_or(f64::NAN), w.len(), w.chars().take(160).collect::<String>());
        }
        if let Some(f) = found.get(i) {
            let _ = writeln!(text, "kind {} | subjects {:?}", f.kind, f.subjects);
            for (name, l) in [("r1", &f.r1), ("r2", &f.r2)] {
                for s in l.iter().take(8) { let _ = writeln!(text, "  {name} {:.2} [{}] {}", s.score, s.why, s.text.chars().take(200).collect::<String>()); }
            }
        }
        if let Some((pool, saved, draft)) = r3.get(i) {
            let _ = writeln!(text, "draft: {draft}");
            for (s, v) in pool.iter().zip(saved) { let _ = writeln!(text, "  r3 saved {v:.2} bits, {} bytes: {}", s.text.len(), s.text.chars().take(160).collect::<String>()); }
        }
        let _ = write!(text, "READ{}: {p}\n\n", if random { " (another question's passage)" } else { "" });
        out.push(p);
    }
    std::fs::write(log, text).expect("windows file");
    out
}

/// R1 and R2 taken in turns (R1 first), no repeated or overlapping sentence.
fn r12(f: &Found) -> Vec<Sent> {
    let mut both: Vec<Sent> = Vec::new();
    for k in 0..f.r1.len().max(f.r2.len()) {
        for l in [&f.r1, &f.r2] { if let Some(s) = l.get(k) { if !both.iter().any(|x| x.text == s.text || (s.a < x.b && x.a < s.b)) { both.push(s.clone()) } } }
    }
    both
}

/// `mempass CONTAINER QUESTIONS.txt OUT.tsv`: retrieval only, no model. One line per question: the question, the
/// MEMSELECT=r12 passage exactly as memfacts/memchat read it (ASENT, ABUDGET), then each sentence of that passage, then
/// up to EXTRA (6) further r12 sentences that did not fit; tabs and line breaks become spaces.
fn mempass(container: &str, qs: &[String], out: &str, gpu: &mut GpuContext) {
    let r = search(container, qs, 0, gpu);
    let t0 = std::time::Instant::now();
    let ix = Index::open(Path::new(container)).expect("container");
    let found = find_all(&ix, qs, &r, &answer_settings(), env("THREADS", 8));
    let (budget, max, extra) = (env("ABUDGET", 500), env("ASENT", 5), env("EXTRA", 6));
    let clean = |t: &str| t.replace(['\t', '\n', '\r'], " ");
    let mut text = String::new();
    for (q, f) in qs.iter().zip(&found) {
        let list = r12(f);
        let p = passage(&list, budget, max);
        // The same walk as `passage`, keeping which sentences went in.
        let (mut used, mut inside, mut rest) = (0usize, Vec::new(), Vec::new());
        for s in &list {
            if inside.len() < max && used + s.text.len() <= budget { used += s.text.len() + 1; inside.push(clean(&s.text)); } else if rest.len() < extra { rest.push(clean(&s.text)); }
        }
        assert_eq!(inside.iter().map(String::as_str).collect::<Vec<_>>().join(" "), clean(&p), "passage walk differs for {q}");
        let _ = writeln!(text, "{}\t{}\t{}\t{}\t{}", clean(q), clean(&p), inside.len(), inside.join("\t"), rest.join("\t"));
    }
    std::fs::write(out, text).expect("passages file");
    eprintln!("TIME mempass r12: {} questions, {:.2} s after the run search", qs.len(), t0.elapsed().as_secs_f64());
}

fn answer_settings() -> AnswerSettings {
    let d = AnswerSettings::default();
    AnswerSettings { per_pattern: env("PER_PATTERN", d.per_pattern), per_plain: env("PER_PLAIN", d.per_plain), max_side: env("MAX_SIDE", d.max_side), keep: d.keep }
}

/// R3 candidates: the best POOL2 (12) sentences of R1 and of R2, no duplicates, at most 700 bytes each, no
/// questions (a sentence with '?' is a mention of the question, not an answer).
fn pools_of(found: &[Found]) -> Vec<Vec<Sent>> {
    let k = env("POOL2", 12);
    found.iter().map(|f| {
        let mut out: Vec<Sent> = Vec::new();
        for s in f.r1.iter().take(k).chain(f.r2.iter().take(k)) {
            if s.text.len() <= 700 && !s.text.contains('?') && !out.iter().any(|x| x.text == s.text || (s.a < x.b && x.a < s.b)) { out.push(s.clone()) }
        }
        out
    }).collect()
}

/// R3 garimpo on the answer. Draft (default): BRASA first answers without text (greedy, <= 80 bytes); each
/// sentence scores the bits it saves on "question + draft answer". PMI (`pmi`): the bits the question saves on
/// the sentence ("does the question predict this sentence"). Returns the scores and the drafts.
fn r3_saved(m: &mut BrasaModel, qs: &[String], pools: &[Vec<Sent>], pmi: bool, gpu: &mut GpuContext) -> (Vec<Vec<f64>>, Vec<String>) {
    let mut drafts = vec![String::new(); qs.len()];
    if !pmi {
        let mut g = CachedGenerator::new(m, SLOTS, gpu).expect("cached path");
        let jobs: Vec<Job> = qs.iter().map(|q| Job { group: String::new(), prompt: format!("Pergunta: {q}\nResposta:"), accepted: Vec::new() }).collect();
        drafts = jobs.chunks(SLOTS).flat_map(|part| answer(&mut g, m, part, 80, gpu)).collect();
        g.free(m, gpu);
    }
    let mut items = Vec::new();
    for ((q, pool), d) in qs.iter().zip(pools).zip(&drafts) {
        if pmi {
            for s in pool {
                let head = format!("Pergunta: {q}\nTexto: ");
                items.push((format!("Texto: {}\n", s.text).into_bytes(), "Texto: ".len()));
                items.push((format!("{head}{}\n", s.text).into_bytes(), head.len()));
            }
        } else {
            let tail = format!("Pergunta: {q}\nResposta: {d}\n");
            items.push((tail.clone().into_bytes(), "Pergunta: ".len()));
            for s in pool {
                let head = format!("Texto: {}\n", s.text);
                items.push((format!("{head}{tail}").into_bytes(), head.len() + "Pergunta: ".len()));
            }
        }
    }
    let b = bits(m, &items, gpu);
    let mut at = 0;
    let saved = pools.iter().map(|pool| {
        if pmi {
            let v = (0..pool.len()).map(|k| b[at + 2 * k] - b[at + 2 * k + 1]).collect();
            at += 2 * pool.len();
            v
        } else {
            let none = b[at];
            let v = (0..pool.len()).map(|k| none - b[at + 1 + k]).collect();
            at += 1 + pool.len();
            v
        }
    }).collect();
    (saved, drafts)
}

/// R3 choice: sentences ranked by saved bits - lambda * bytes (always the best ones, up to the budget).
fn r3_pick(pool: &[Sent], saved: &[f64], lambda: f64, budget: usize, max: usize) -> String {
    let mut c: Vec<Sent> = pool.iter().zip(saved).map(|(s, &v)| Sent { score: v - lambda * s.text.len() as f64, ..s.clone() }).collect();
    c.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    passage(&c, budget, max)
}

/// Bits the model spends on each reference answer after reading its passage (none when empty).
fn answer_bits(m: &mut BrasaModel, pr: &[(String, String)], ps: &[String], gpu: &mut GpuContext) -> Vec<f64> {
    let items: Vec<(Vec<u8>, usize)> = pr.iter().zip(ps).map(|((q, a), p)| {
        let head = with_passage(p, q);
        (format!("{head} {a}\n").into_bytes(), head.len())
    }).collect();
    bits(m, &items, gpu)
}

/// `tune2 CONTAINER PAIRS OUT` (MEMSELECT=r3draft|r3pmi): picks LAMBDA2 on held-out pairs by the bits spent on
/// the reference answers; also reports no text, R1 and R2.
fn tune2(container: &str, pairs: &str, out: &str, m: &mut BrasaModel, gpu: &mut GpuContext) {
    let text = std::fs::read_to_string(pairs).expect("pairs");
    let pr: Vec<(String, String)> = text.split("\n\n").filter_map(|b| {
        let mut l = b.trim().lines();
        Some((l.next()?.strip_prefix("Pergunta: ")?.to_string(), l.next()?.strip_prefix("Resposta: ")?.to_string()))
    }).take(env("N", 200)).collect();
    let qs: Vec<String> = pr.iter().map(|p| p.0.clone()).collect();
    let sel = std::env::var("MEMSELECT").unwrap_or_else(|_| "r3draft".into());
    let r = search(container, &qs, 0, gpu);
    let ix = Index::open(Path::new(container)).expect("container");
    let found = find_all(&ix, &qs, &r, &answer_settings(), env("THREADS", 8));
    let (budget, max) = (env("ABUDGET", 500), env("ASENT", 5));
    let bytes: f64 = pr.iter().map(|p| p.1.len() as f64 + 2.0).sum();
    let mut report = format!("held-out pairs {} from {pairs} | {sel}\n", qs.len());
    for (name, ps) in [("no text", vec![String::new(); qs.len()]), ("r1", found.iter().map(|f| passage(&f.r1, budget, max)).collect()), ("r2", found.iter().map(|f| passage(&f.r2, budget, max)).collect())] {
        let v = answer_bits(m, &pr, &ps, gpu).iter().sum::<f64>() / bytes;
        let _ = writeln!(report, "answer bits per byte, {name}: {v:.4}");
    }
    let pools = pools_of(&found);
    let (saved, _) = r3_saved(m, &qs, &pools, sel == "r3pmi", gpu);
    let mut best = (f64::MAX, 0.0);
    for lambda in [-0.02, -0.01, 0.0, 0.005, 0.01, 0.02, 0.05, 0.1] {
        let ps: Vec<String> = pools.iter().zip(&saved).map(|(p, s)| r3_pick(p, s, lambda, budget, max)).collect();
        let v = answer_bits(m, &pr, &ps, gpu).iter().sum::<f64>() / bytes;
        let _ = writeln!(report, "lambda {lambda}: answer bits per byte {v:.4} | mean passage {:.0} bytes", ps.iter().map(|p| p.len()).sum::<usize>() as f64 / ps.len() as f64);
        if v < best.0 { best = (v, lambda) }
    }
    let _ = writeln!(report, "CHOSEN lambda2 {}", best.1);
    std::fs::write(out, &report).expect("tune2 report");
    print!("{report}");
}

/// `tune CONTAINER PAIRS OUT`: picks LAMBDA (G1) and the STRESS threshold (G2) on held-out pairs
/// ("Pergunta: q\nResposta: a" blocks, first N=200), by the bits the model spends on the reference answer.
/// `tune3 CONTAINER PAIRS OUT` (with MEMSELECT, e.g. r12): G2 for any passage selector. On held-out pairs, the
/// answer bits with no text and with the selected passage, and the doubt of each question; picks the stress theta
/// (read only when doubt >= theta) with the fewest answer bits. Prints "CHOSEN stress theta".
fn tune3(container: &str, pairs: &str, out: &str, m: &mut BrasaModel, gpu: &mut GpuContext) {
    let text = std::fs::read_to_string(pairs).expect("pairs");
    let pr: Vec<(String, String)> = text.split("\n\n").filter_map(|b| {
        let mut l = b.trim().lines();
        Some((l.next()?.strip_prefix("Pergunta: ")?.to_string(), l.next()?.strip_prefix("Resposta: ")?.to_string()))
    }).take(env("N", 200)).collect();
    let qs: Vec<String> = pr.iter().map(|p| p.0.clone()).collect();
    let ps = memory_passages(container, &qs, &format!("{out}.windows"), m, gpu);
    let doubts = doubt(m, &qs, gpu);
    let answer_bits = |m: &mut BrasaModel, ps: &[String], gpu: &mut GpuContext| -> Vec<f64> {
        let items: Vec<(Vec<u8>, usize)> = pr.iter().zip(ps).map(|((q, a), p)| {
            let head = with_passage(p, q);
            (format!("{head} {a}\n").into_bytes(), head.len())
        }).collect();
        bits(m, &items, gpu)
    };
    let bytes: f64 = pr.iter().map(|p| p.1.len() as f64 + 2.0).sum();
    let none = answer_bits(m, &vec![String::new(); qs.len()], gpu);
    let read = answer_bits(m, &ps, gpu);
    let mut th: Vec<f64> = doubts.clone();
    th.sort_by(|a, b| a.partial_cmp(b).unwrap());
    th.insert(0, f64::MIN);
    let mut pick = (f64::MAX, f64::MIN);
    for &t in &th {
        let total: f64 = (0..qs.len()).map(|i| if doubts[i] >= t { read[i] } else { none[i] }).sum::<f64>() / bytes;
        if total < pick.0 { pick = (total, t) }
    }
    if pick.1 == f64::MIN { pick.1 = -1.0 }
    let mut report = format!("held-out pairs {} from {pairs}\nanswer bits per byte: no text {:.4} | always read {:.4}\n", qs.len(), none.iter().sum::<f64>() / bytes, read.iter().sum::<f64>() / bytes);
    let _ = writeln!(report, "CHOSEN stress theta {:.4} (answer bits per byte {:.4}; reads text for {} of {})", pick.1, pick.0, doubts.iter().filter(|d| **d >= pick.1).count(), qs.len());
    for i in 0..qs.len() { let _ = writeln!(report, "q {i}\tdoubt {:.3}\tnone {:.1}\tread {:.1}\t{}", doubts[i], none[i], read[i], qs[i]); }
    std::fs::write(out, &report).expect("tune3 report");
    print!("{}", report.lines().take(3).collect::<Vec<_>>().join("\n"));
    println!();
}

fn tune(container: &str, pairs: &str, out: &str, m: &mut BrasaModel, gpu: &mut GpuContext) {
    let text = std::fs::read_to_string(pairs).expect("pairs");
    let pr: Vec<(String, String)> = text.split("\n\n").filter_map(|b| {
        let mut l = b.trim().lines();
        Some((l.next()?.strip_prefix("Pergunta: ")?.to_string(), l.next()?.strip_prefix("Resposta: ")?.to_string()))
    }).take(env("N", 200)).collect();
    let qs: Vec<String> = pr.iter().map(|p| p.0.clone()).collect();
    // Index check: rows of a batch of 8 equal those of single passes.
    let probe: Vec<(Vec<u8>, usize)> = qs.iter().take(8).map(|q| (format!("Pergunta: {q}\n").into_bytes(), 10)).collect();
    let together = bits(m, &probe, gpu);
    let alone: Vec<f64> = probe.iter().map(|x| bits(m, std::slice::from_ref(x), gpu)[0]).collect();
    eprintln!("CHECK batched bits vs one at a time: max difference {:.5} bits", together.iter().zip(&alone).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max));
    let r = search(container, &qs, env("POOL", 24), gpu);
    let saved = saved_bits(m, &qs, &r, gpu);
    let doubts = doubt(m, &qs, gpu);
    let answer_bits = |m: &mut BrasaModel, ps: &[String], gpu: &mut GpuContext| -> Vec<f64> {
        let items: Vec<(Vec<u8>, usize)> = pr.iter().zip(ps).map(|((q, a), p)| {
            let head = format!("{}Pergunta: {q}\nResposta:", if p.is_empty() { String::new() } else { format!("Texto: {p}\n") });
            (format!("{head} {a}\n").into_bytes(), head.len())
        }).collect();
        bits(m, &items, gpu)
    };
    let bytes: f64 = pr.iter().map(|p| p.1.len() as f64 + 2.0).sum();
    let none = answer_bits(m, &vec![String::new(); qs.len()], gpu);
    let simple = answer_bits(m, &r.iter().map(|x| x.passage.clone()).collect::<Vec<_>>(), gpu);
    let mut report = format!("held-out pairs {} from {pairs}\nanswer bits per byte: no text {:.4} | simple memory {:.4}\n", qs.len(), none.iter().sum::<f64>() / bytes, simple.iter().sum::<f64>() / bytes);
    let mut best = (f64::MAX, 0.0, Vec::new());
    for lambda in [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1] {
        let ps: Vec<String> = r.iter().zip(&saved).map(|(x, s)| garimpo(x, s, lambda, env("BUDGET", 1500))).collect();
        let b = answer_bits(m, &ps, gpu);
        let v = b.iter().sum::<f64>() / bytes;
        let _ = writeln!(report, "lambda {lambda}: answer bits per byte {v:.4} | no text for {} of {}", ps.iter().filter(|p| p.is_empty()).count(), qs.len());
        if v < best.0 { best = (v, lambda, b) }
    }
    let _ = writeln!(report, "CHOSEN lambda {}", best.1);
    // G2: read only when doubt >= theta; theta from the observed doubts.
    let mut th: Vec<f64> = doubts.clone();
    th.sort_by(|a, b| a.partial_cmp(b).unwrap());
    th.insert(0, f64::MIN);
    let mut pick = (f64::MAX, f64::MIN);
    for &t in &th {
        let total: f64 = (0..qs.len()).map(|i| if doubts[i] >= t { best.2[i] } else { none[i] }).sum::<f64>() / bytes;
        if total < pick.0 { pick = (total, t) }
    }
    if pick.1 == f64::MIN { pick.1 = -1.0 }
    let _ = writeln!(report, "CHOSEN stress theta {:.4} (answer bits per byte {:.4}; reads text for {} of {})", pick.1, pick.0, doubts.iter().filter(|d| **d >= pick.1).count(), qs.len());
    for i in 0..qs.len() { let _ = writeln!(report, "q {i}\tdoubt {:.3}\tnone {:.1}\tsimple {:.1}\tgarimpo {:.1}\t{}", doubts[i], none[i], simple[i], best.2[i], qs[i]); }
    std::fs::write(out, &report).expect("tune report");
    print!("{}", report.lines().take(14).collect::<Vec<_>>().join("\n"));
    println!();
}

/// NOREPEAT=1 (a SUGGESTION arm, off by default): where the answer just closed a sentence that it
/// already said, the length to cut it back to.
fn repeated(o: &[u8]) -> Option<usize> {
    if std::env::var("NOREPEAT").is_err() || !matches!(o.last(), Some(b'.' | b'!' | b'?')) { return None }
    let body = &o[..o.len() - 1];
    let start = body.iter().rposition(|c| matches!(c, b'.' | b'!' | b'?')).map_or(0, |k| k + 1);
    let sentence = o[start..].trim_ascii();
    if sentence.len() < 12 { return None }
    let before = &o[..start];
    before.windows(sentence.len()).any(|w| w == sentence).then_some(start)
}

/// Prompt with a passage (none when the memory found nothing).
fn with_passage(passage: &str, q: &str) -> String {
    if passage.is_empty() { format!("Pergunta: {q}\nResposta:") } else { format!("Texto: {passage}\nPergunta: {q}\nResposta:") }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 4, "usage: ask CONFIG.json WEIGHTS facts|reading|chat|many FILE [EVERY|TEMPERATURE|N TEMPERATURE]");
    let cfg = BrasaConfig::from_json(&std::fs::read_to_string(&a[1]).expect("config")).expect("config");
    let memory = a[3].starts_with("mem") || a[3].starts_with("tune");
    let text = std::fs::read_to_string(&a[if memory { 5 } else { 4 }]).expect("questions");
    let shots = if std::env::var("SHOTS").is_ok() { SHOTS } else { "" };
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    if a[3] == "mempass" {
        let qs: Vec<String> = text.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
        return mempass(&a[4], &qs, &a[6], &mut gpu);
    }
    let mut m = BrasaModel::new(cfg);
    m.init_weights(1, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    let missing = m.load_weights(Path::new(&a[2]), &mut gpu).expect("weights");
    assert!(missing.is_empty(), "not in the file: {missing:?}");

    if a[3] == "tune" { return tune(&a[4], &a[5], &a[6], &mut m, &mut gpu); }
    if a[3] == "tune3" { return tune3(&a[4], &a[5], &a[6], &mut m, &mut gpu); }
    if a[3] == "tune2" { return tune2(&a[4], &a[5], &a[6], &mut m, &mut gpu); }

    if a[3] == "memchat" {
        let qs: Vec<String> = text.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
        let passages = memory_passages(&a[4], &qs, &a[6], &mut m, &mut gpu);
        let prefix_read = std::env::var("READ").as_deref() == Ok("prefix");
        let cap = env("CACHE_MB", 8192) << 20;
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).expect("cached path");
        let mut cache: Vec<(String, Snapshot, u64)> = Vec::new();
        let mut clock = 0u64;
        let mut first: Vec<String> = Vec::new();
        for pass in 0..env("PASSES", 1) {
            let t0 = std::time::Instant::now();
            let (mut hits, mut changed) = (0usize, 0usize);
            for (i, (q, p)) in qs.iter().zip(&passages).enumerate() {
                let mut l: Vec<f32>;
                if prefix_read && !p.is_empty() {
                    clock += 1;
                    let head = format!("Texto: {p}\n");
                    if let Some(k) = cache.iter().position(|c| c.0 == head) {
                        g.restore(&cache[k].1, &mut gpu);
                        cache[k].2 = clock;
                        hits += 1;
                    } else {
                        g.start(&mut m, 0, head.as_bytes(), &mut gpu);
                        let snap = g.snapshot(&mut gpu);
                        while !cache.is_empty() && (cache.len() + 1) * snap.bytes() > cap {
                            let old = (0..cache.len()).min_by_key(|&k| cache[k].2).unwrap();
                            cache.swap_remove(old);
                        }
                        if snap.bytes() <= cap { cache.push((head, snap, clock)); }
                    }
                    let tail = format!("Pergunta: {q}\nResposta:");
                    for &b in tail.as_bytes() { g.step(&mut m, &[Some(b)], &mut gpu); }
                    l = g.logits(0).to_vec();
                } else {
                    l = g.start(&mut m, 0, with_passage(p, q).as_bytes(), &mut gpu).to_vec();
                }
                let (mut o, mut ended) = (Vec::new(), false);
                while o.len() < 900 && !ended {
                    let b = (0..256).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u8;
                    o.push(b);
                    for end in [&b"\n\n"[..], b"\nPergunta:"] { if o.ends_with(end) { o.truncate(o.len() - end.len()); ended = true; } }
                    if let Some(k) = repeated(&o) { o.truncate(k); ended = true; }
                    if !ended { g.step(&mut m, &[Some(b)], &mut gpu); l = g.logits(0).to_vec(); }
                }
                let line = format!("P: {q}\nR:{}{}\n", String::from_utf8_lossy(&o), if ended { "" } else { " [cut at 900 bytes]" });
                if pass == 0 { println!("{line}"); first.push(line); } else if first[i] != line { changed += 1; }
            }
            let dt = t0.elapsed().as_secs_f64();
            eprintln!("READING pass {pass}: {} questions in {dt:.1} s = {:.1} ms per question | reading cache hits {hits} | states held {} of {:.1} MB each | answers different from pass 0: {changed}",
                qs.len(), 1000.0 * dt / qs.len() as f64, cache.len(), cache.first().map_or(0.0, |c| c.1.bytes() as f64 / 1048576.0));
        }
        drop(cache);
        return g.free(&mut m, &mut gpu);
    }

    if a[3] == "many" {
        // N sampled answers per question, SLOTS at a time, for picking the best one afterwards.
        let n: usize = a.get(5).map_or(8, |x| x.parse().expect("answers per question"));
        let temperature: f64 = a.get(6).map_or(0.8, |x| x.parse().expect("temperature"));
        let qs: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let work: Vec<(usize, usize)> = (0..qs.len()).flat_map(|i| (0..n).map(move |k| (i, k))).collect();
        let mut g = CachedGenerator::new(&mut m, SLOTS, &mut gpu).expect("cached path");
        for part in work.chunks(SLOTS) {
            let mut rng: Vec<SimpleRng> = part.iter().map(|&(i, k)| SimpleRng::new(1 + (i * n + k) as u64)).collect();
            let mut out = vec![Vec::new(); part.len()];
            let mut next: Vec<Option<u8>> = vec![None; SLOTS];
            for (s, &(i, _)) in part.iter().enumerate() {
                let l = g.start(&mut m, s, format!("{shots}Pergunta: {}\nResposta:", qs[i]).as_bytes(), &mut gpu).to_vec();
                next[s] = Some(draw(&l, temperature, &mut rng[s]).expect("logits"));
            }
            loop {
                for s in 0..part.len() {
                    let Some(b) = next[s] else { continue };
                    out[s].push(b);
                    let o: &mut Vec<u8> = &mut out[s];
                    for end in [&b"\n\n"[..], b"\nPergunta:"] { if o.ends_with(end) { o.truncate(o.len() - end.len()); next[s] = None; } }
                    if o.len() >= 600 { next[s] = None; }
                }
                if next.iter().all(|x| x.is_none()) { break }
                g.step(&mut m, &next, &mut gpu);
                for s in 0..part.len() { if next[s].is_some() { next[s] = Some(draw(g.logits(s), temperature, &mut rng[s]).expect("logits")); } }
            }
            for (s, &(i, k)) in part.iter().enumerate() { println!("{i}\t{k}\t{}\t{}", qs[i], String::from_utf8_lossy(&out[s]).trim().replace(['\n', '\t'], " ")); }
        }
        return g.free(&mut m, &mut gpu);
    }

    if a[3] == "chat" {
        let temperature: f64 = a.get(5).map_or(0.0, |x| x.parse().expect("temperature"));
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).expect("cached path");
        for (i, q) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let mut rng = SimpleRng::new(1 + i as u64);
            let mut l = g.start(&mut m, 0, format!("{shots}Pergunta: {q}\nResposta:").as_bytes(), &mut gpu).to_vec();
            let (mut o, mut ended) = (Vec::new(), false);
            while o.len() < 900 && !ended {
                let b = if temperature == 0.0 { (0..256).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u8 } else { draw(&l, temperature, &mut rng).expect("logits") };
                o.push(b);
                for end in [&b"\n\n"[..], b"\nPergunta:"] { if o.ends_with(end) { o.truncate(o.len() - end.len()); ended = true; } }
                if let Some(k) = repeated(&o) { o.truncate(k); ended = true; }
                if !ended { g.step(&mut m, &[Some(b)], &mut gpu); l = g.logits(0).to_vec(); }
            }
            println!("P: {q}\nR:{}{}\n", String::from_utf8_lossy(&o), if ended { "" } else { " [cut at 900 bytes]" });
        }
        return g.free(&mut m, &mut gpu);
    }

    let mut jobs = Vec::new();
    if a[3] == "memfacts" {
        let every: usize = a.get(7).map_or(1, |x| x.parse().expect("every"));
        let rows: Vec<Vec<&str>> = text.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|c| c.len() >= 5 && c[1] != "statement").step_by(every).collect();
        let qs: Vec<String> = rows.iter().map(|c| c[3].to_string()).collect();
        let passages = memory_passages(&a[4], &qs, &a[6], &mut m, &mut gpu);
        for (c, p) in rows.iter().zip(&passages) {
            let accepted: Vec<String> = c[4].split(';').map(String::from).collect();
            let hit = accepted.iter().any(|x| { let x = plain(x); x.len() > 2 && plain(p).contains(&x) });
            jobs.push(Job { group: format!("{} {} {}", c[0], c[1], if hit { "HIT" } else { "miss" }), prompt: with_passage(p, c[3]), accepted });
        }
    } else if a[3] == "facts" {
        let every: usize = a.get(5).map_or(1, |x| x.parse().expect("every"));
        let rows = text.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|c| c.len() >= 5 && c[1] != "statement");
        for c in rows.step_by(every) {
            jobs.push(Job { group: format!("{} {}", c[0], c[1]), prompt: format!("{shots}{}Pergunta: {}\nResposta:", c.get(5).map_or(String::new(), |t| format!("Texto: {t}\n")), c[3]), accepted: c[4].split(';').map(String::from).collect() });
        }
    } else {
        for doc in text.split("\n\n") {
            let Some(end) = doc.find("\nPergunta:") else { continue };
            let lines: Vec<&str> = doc[end + 1..].lines().collect();
            for p in lines.chunks(2) {
                let (Some(q), Some(r)) = (p[0].strip_prefix("Pergunta: "), p.get(1).and_then(|r| r.strip_prefix("Resposta: "))) else { continue };
                let unknown = r.starts_with("Não sei");
                jobs.push(Job { group: if unknown { "not in the text" } else { "in the text" }.into(), prompt: format!("{}\nPergunta: {q}\nResposta:", &doc[..end]),
                    accepted: vec![if unknown { "não sei".into() } else { r.trim_end_matches('.').to_string() }] });
            }
        }
    }
    let mut g = CachedGenerator::new(&mut m, SLOTS, &mut gpu).expect("cached path");
    let mut score: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let cad: Option<f32> = std::env::var("CAD").ok().map(|v| v.parse().expect("CAD"));
    for part in jobs.chunks(if cad.is_some() { SLOTS / 2 } else { SLOTS }) {
        let answers = match cad { Some(a) => answer_cad(&mut g, &mut m, part, 160, a, &mut gpu), None => answer(&mut g, &mut m, part, 160, &mut gpu) };
        for (j, r) in part.iter().zip(answers) {
            let ok = right(&r, &j.accepted);
            let base = j.group.strip_suffix(" HIT").or_else(|| j.group.strip_suffix(" miss")).map(|b| format!("{b} (all)"));
            for k in std::iter::once(j.group.clone()).chain(base) {
                let s = score.entry(k).or_default();
                s[0] += ok as usize; s[1] += 1; s[2] += plain(&r).starts_with(" não sei ") as usize;
            }
            let q = j.prompt.lines().rev().nth(1).unwrap_or("");
            println!("{}\t{}\t{}\t{}\t{}", if ok { "RIGHT" } else { "wrong" }, j.group, q, r, j.accepted.join(";"));
        }
    }
    for (k, s) in &score { println!("TOTAL {k}: {} of {} right, {:.1} % | said \"Não sei\" {:.1} %", s[0], s[1], 100.0 * s[0] as f64 / s[1] as f64, 100.0 * s[2] as f64 / s[1] as f64); }
    g.free(&mut m, &mut gpu);
}
