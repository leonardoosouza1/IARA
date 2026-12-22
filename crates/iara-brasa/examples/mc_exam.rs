//! Judge-free multiple-choice fact exam by likelihood (see `iara_brasa::mc_exam`).
//!
//! `mc_exam score CONFIG.json WEIGHTS EXAM.tsv`   one line per question + TOTAL lines, on stdout
//! `mc_exam score2 CONFIG.json WEIGHTS EXAM.tsv`  corrected exam (below), one `MC2` line per question + `TOTAL2` lines
//! `mc_exam pair A.out B.out`                     paired difference of two `score2` outputs (McNemar), CPU only
//! `mc_exam agree MC.out GENERATION.facts`         per-question agreement with the generation exam (`ask ... facts`), CPU only
//!
//! Environment of `score`:
//! - `FORM=qa` (default): question rows (`direct`, `inverted`), prompt `Pergunta: q\nResposta:`, option ` Answer.`;
//!   `FORM=cloze`: statement rows, prompt = the sentence up to the answer, option = answer + rest of the sentence.
//! - `EVERY=3` (default): every N-th selected row, the same sampling as `ask ... facts EXAM 3`.
//! - `CONTROL=1`: negative control. The scored "correct" option is the answer of another
//!   question of the same type; the true answer is excluded from all four options. Expect ~25 %.
//! - `SHOTS=1`: three solved examples before every question (as `ask`).
//! - `LEAKED=FILE`: never-taught questions found in the training text (one question per line);
//!   adds the split `never-taught-verbatim-leaks-removed` (only questions that appear word for word as a
//!   training question are removed; facts taught in other words are not).
//! - `CHECK=1`: on the first batch, compare the device sums with the per-position losses summed on the host.
//! - `DRY=1`: print the option sets only (CPU, no GPU).
//! - `BATCH=32` sequences per forward (a multiple of 4), `SEED=1218`, `LIMIT=N` (first N questions only).
//! - `BANK=FILE` (`score`, `score2`): byte bank container of a model whose config has a bank copier
//!   (`copier` bank, bank_shifted or bank_mix; required for such a model); `BANK_MUTE=1` scores it
//!   with the bank silenced (the network alone).
//!
//! `score2` (2026-12-19, after the shuffled control of `score` came out at 37-50 % instead of 25 %:
//! that control took the NEXT row of the same type as the "correct" answer, and neighbouring rows are
//! related facts, e.g. Croácia -> Liubliana, so a model with category knowledge prefers the near miss):
//! - `DESIGN=group` (default): rows of one split and one type are packed in groups of 4 that share
//!   their four answers as options; a question-blind score is right for exactly one row in four.
//!   `DESIGN=row`: the options of `score` (own answer + 3 drawn distractors).
//! - Columns: raw = total log-prob (the old score), norm = per byte, pmi = log P(option | question) -
//!   log P(option | question removed), c1 = question removed (25 % by construction in the group design),
//!   c2 = question replaced by another question of the same type and split (another group, drawn at
//!   random, its answer not among the options), scored raw and pmi. In the cloze form the pmi columns are
//!   named `prior-corr`: the removed-question sequence scores "\n" + option only, while the real one scores
//!   option + rest of the sentence, so the difference is an option-prior correction, not a PMI.
//! - `MC2` lines end with `row=N` (exam data row, 0-based); NLLs are printed unrounded.
//!
//! GPU path: each batch is one forward-only pass of B sequences; a kernel sums the loss of the
//! answer bytes of every sequence on the device; one copy of B floats per batch comes back.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use iara_brasa::batched::BatchInput;
use iara_brasa::mc_exam::{self, FactRow, OPTIONS};
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};

const SHOTS: &str = "Pergunta: Quantos dias tem uma semana?\nResposta: Sete.\nPergunta: Qual é a cor do céu sem nuvens?\nResposta: Azul.\nPergunta: Que animal mia?\nResposta: O gato.\n";
/// Longest scored sequence (prompt + option) in bytes.
const MAX_SEQ: usize = 384;

/// Open the byte bank of a model trained with a bank copier (env `BANK`, `BANK_MUTE`).
fn open_bank(cfg: &BrasaConfig) {
    if !cfg.arch.copier.is_bank() { return; }
    let path = std::env::var("BANK").unwrap_or_else(|_| panic!("this model has a bank copier: set BANK=<container .bmem>"));
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let b = iara_brasa::bank_mix::set_bank(Path::new(&path), threads).unwrap_or_else(|e| panic!("bank {path}: {e}"));
    let muted = std::env::var("BANK_MUTE").is_ok_and(|v| v == "1");
    iara_brasa::bank_mix::mute(muted);
    eprintln!("bank: {path} | {} bytes | muted {muted}", b.index.text().len());
}

fn env_or<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("bad {k}"))).unwrap_or(d)
}

/// Split of a row for the report.
fn split(set: &str) -> &'static str {
    match set { "unseen-phrasing" => "taught", "unseen-fact" => "never-taught", _ => "other" }
}

/// One question: four (prompt, continuation) pairs, option 0 is the target.
struct Item { row: usize, typed: bool, seqs: Vec<(Vec<u8>, Vec<u8>)>, options: [String; OPTIONS] }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("score") if a.len() == 5 => score(&a[2], &a[3], &a[4]),
        Some("score2") if a.len() == 5 => score2(&a[2], &a[3], &a[4]),
        Some("agree") if a.len() == 4 => agree(&a[2], &a[3]),
        Some("pair") if a.len() == 4 => pair(&a[2], &a[3]),
        _ => panic!("usage: mc_exam score|score2 CONFIG.json WEIGHTS EXAM.tsv | mc_exam agree MC.out GENERATION.facts | mc_exam pair A.out B.out"),
    }
}

fn score(cfg_path: &str, weights: &str, exam: &str) {
    let form = std::env::var("FORM").unwrap_or_else(|_| "qa".into());
    assert!(form == "qa" || form == "cloze", "FORM is qa or cloze");
    let every: usize = env_or("EVERY", 3);
    let batch: usize = env_or("BATCH", 32);
    assert!(batch.is_multiple_of(OPTIONS) && batch > 0, "BATCH must be a multiple of {OPTIONS}");
    let seed: u64 = env_or("SEED", 1218);
    let limit: usize = env_or("LIMIT", usize::MAX);
    let control = std::env::var("CONTROL").is_ok_and(|v| v == "1");
    let shots = if std::env::var("SHOTS").is_ok_and(|v| v == "1") { SHOTS } else { "" };
    let leaked: HashSet<String> = std::env::var("LEAKED").ok().map(|f| {
        std::fs::read_to_string(&f).expect("LEAKED file").lines().filter(|l| !l.trim().is_empty()).map(mc_exam::plain).collect()
    }).unwrap_or_default();

    let rows = mc_exam::parse_rows(&std::fs::read_to_string(exam).expect("exam"));
    let pools = mc_exam::pools(&rows);
    let swapped = mc_exam::shuffled_targets(&rows);
    let wanted: Vec<usize> = (0..rows.len())
        .filter(|&i| (rows[i].kind == "statement") == (form == "cloze"))
        .step_by(every).take(limit).collect();

    // Options and byte sequences of every question (CPU, before the GPU starts).
    let (mut items, mut skipped) = (Vec::new(), 0usize);
    for &i in &wanted {
        let r: &FactRow = &rows[i];
        let target = if control { swapped[i].clone() } else { Some(r.accepted[0].clone()) };
        let Some(o) = target.and_then(|t| mc_exam::build_options(&rows, &pools, i, &t, seed)) else { skipped += 1; continue };
        let seqs: Option<Vec<_>> = o.options.iter().map(|opt| match form.as_str() {
            "qa" => Some(mc_exam::render_qa(shots, &r.question, opt)),
            _ => mc_exam::render_cloze(&r.question, &r.accepted, opt),
        }).collect();
        match seqs.filter(|s| s.iter().all(|(p, c)| !p.is_empty() && !c.is_empty() && p.len() + c.len() <= MAX_SEQ)) {
            Some(seqs) => items.push(Item { row: i, typed: o.typed, seqs, options: o.options }),
            None => skipped += 1,
        }
    }
    eprintln!("mc_exam: form {form} control {control} shots {} | {} questions selected, {} scored, {skipped} skipped", !shots.is_empty(), wanted.len(), items.len());

    if std::env::var("DRY").is_ok_and(|v| v == "1") {
        // CPU only: print the option sets and stop before the GPU starts.
        for it in &items {
            let r = &rows[it.row];
            println!("OPTIONS\t{}\t{}\t{}\t{}\t{}", split(&r.set), r.kind, if it.typed { "typed" } else { "shape" }, r.question, it.options.join(" | "));
        }
        return;
    }
    let cfg = BrasaConfig::from_json(&std::fs::read_to_string(cfg_path).expect("config")).expect("config");
    open_bank(&cfg);
    let max_t = MAX_SEQ.next_multiple_of(64).min(cfg.max_seq_len);
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut m = BrasaModel::new(cfg);
    m.init_weights(1, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    let missing = m.load_weights(Path::new(weights), &mut gpu).expect("weights");
    assert!(missing.is_empty(), "not in the file: {missing:?}");
    // Forward only: keep block inputs, not the activations of every block (177 M: ~0.2 MB per row in F32).
    m.set_recompute_blocks(true);
    m.ensure_batch(batch, max_t, 1, &mut gpu);
    eprintln!("mc_exam: batch {batch} x T <= {max_t}, {:.2} GB of batch buffers", m.batch_bytes(batch, max_t, true) as f64 / 1e9);

    // Buffers allocated once.
    let bytes_dev = gpu.alloc_bytes(batch * (max_t + 1)).expect("alloc bytes");
    let w_dev = gpu.alloc_f32(batch * max_t).expect("alloc weights");
    let out_dev = gpu.alloc_f32(batch).expect("alloc scores");
    let mut host_bytes = vec![b' '; batch * (max_t + 1)];
    let mut host_w = vec![0.0f32; batch * max_t];
    let mut host_out = vec![0.0f32; batch];
    let mut nll = vec![[0.0f32; OPTIONS]; items.len()];
    let per = batch / OPTIONS;
    let start = std::time::Instant::now();
    let mut scored_bytes = 0usize;
    for (k, group) in items.chunks(per).enumerate() {
        let seqs: Vec<&(Vec<u8>, Vec<u8>)> = group.iter().flat_map(|it| it.seqs.iter()).collect();
        let b = seqs.len();
        let longest = seqs.iter().map(|(p, c)| p.len() + c.len()).max().unwrap_or(2);
        // The weights of a row must stay inside its T slots (model max_seq_len may be < MAX_SEQ).
        assert!(longest <= max_t + 1, "sequence of {longest} bytes, the model takes {}", max_t + 1);
        let t = (longest - 1).next_multiple_of(64).min(max_t);
        let stride = t + 1;
        host_bytes[..b * stride].fill(b' ');
        host_w[..b * t].fill(0.0);
        for (s, (p, c)) in seqs.iter().enumerate() {
            let row = &mut host_bytes[s * stride..s * stride + p.len() + c.len()];
            row[..p.len()].copy_from_slice(p);
            row[p.len()..].copy_from_slice(c);
            // Target index j = t + 1 is an answer byte for j in [p.len(), p.len() + c.len()).
            host_w[s * t + p.len() - 1..s * t + p.len() - 1 + c.len()].fill(1.0);
        }
        scored_bytes += b * t;
        m.upload_windows(&host_bytes[..b * stride], bytes_dev, stride, b, t, &mut gpu).expect("upload");
        let target = GpuPtr((bytes_dev.0 as usize + 1) as *mut std::ffi::c_void);
        unsafe { gpu.copy_h2d(&host_w[..b * t], w_dev).expect("H2D weights"); }
        m.weighted_losses(&BatchInput { input: bytes_dev, target, stride, batch: b, seq_len: t }, w_dev, out_dev, &mut gpu);
        unsafe { gpu.copy_d2h(out_dev, &mut host_out[..b]).expect("D2H scores"); }
        if k == 0 && std::env::var("CHECK").is_ok_and(|v| v == "1") {
            // Diagnostic (first batch only): the device sums against the per-position losses summed on the host.
            let rows_host = m.row_losses(b * t);
            let worst = (0..b).map(|s| {
                let host: f64 = (0..t).map(|j| host_w[s * t + j] as f64 * rows_host[s * t + j] as f64).sum();
                (host - host_out[s] as f64).abs() / host.abs().max(1e-6)
            }).fold(0.0f64, f64::max);
            let (p, c) = seqs[0];
            println!("CHECK first batch: {b} sequences, T {t}, worst relative gap device vs host sum {worst:.2e}; sequence 0 = {:?} + {:?}, {:.4} nats over {} bytes",
                String::from_utf8_lossy(p), String::from_utf8_lossy(c), host_out[0], c.len());
        }
        for (q, _) in group.iter().enumerate() {
            nll[k * per + q].copy_from_slice(&host_out[q * OPTIONS..(q + 1) * OPTIONS]);
        }
    }
    let secs = start.elapsed().as_secs_f64();

    // Report.
    let mut tot: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    for (it, n) in items.iter().zip(&nll) {
        let r = &rows[it.row];
        let len: [usize; OPTIONS] = std::array::from_fn(|k| it.seqs[k].1.len());
        let v = mc_exam::verdict(n, &len);
        let sp = split(&r.set);
        let mut keys = vec![format!("{sp} all"), format!("{sp} {}", r.kind), format!("{sp} {}", if it.typed { "typed" } else { "shape-typed" })];
        if sp == "never-taught" && !leaked.is_empty() && !leaked.contains(&mc_exam::plain(&r.question)) {
            keys.push("never-taught-verbatim-leaks-removed all".into());
            keys.push(format!("never-taught-verbatim-leaks-removed {}", r.kind));
            keys.push(format!("never-taught-verbatim-leaks-removed {}", if it.typed { "typed" } else { "shape-typed" }));
        }
        for key in keys {
            let e = tot.entry(key).or_default();
            e[0] += v.right_total as usize; e[1] += v.right_norm as usize; e[2] += 1;
        }
        // Unrounded (shortest exact f32 text): the verdict can be recomputed from the printed values.
        let opts: Vec<String> = (0..OPTIONS).map(|k| format!("{}={}", it.options[k], n[k])).collect();
        println!("MC\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", if v.right_total { "RIGHT" } else { "wrong" }, if v.right_norm { "RIGHT" } else { "wrong" },
            sp, r.kind, if it.typed { "typed" } else { "shape" }, r.question, it.options[0], opts.join(" | "));
    }
    let tag = format!("form={form} control={} shots={}", control as u8, !shots.is_empty() as u8);
    for (k, [t, nrm, n]) in &tot {
        let (lo, hi) = mc_exam::wilson(*t, *n);
        let (lo2, hi2) = mc_exam::wilson(*nrm, *n);
        println!("TOTAL {tag} {k}: n {n} | total logprob {:.1} % [{lo:.1}, {hi:.1}] | per byte {:.1} % [{lo2:.1}, {hi2:.1}] | chance 25.0 %",
            100.0 * *t as f64 / *n as f64, 100.0 * *nrm as f64 / *n as f64);
    }
    println!("SPEED {tag}: {} questions, {} sequences, {scored_bytes} padded bytes in {secs:.1} s = {:.0} bytes/s", items.len(), items.len() * OPTIONS, scored_bytes as f64 / secs);
    unsafe { for p in [bytes_dev, w_dev, out_dev] { gpu.free(p).ok(); } }
}

/// Agreement with the generation exam, question by question.
fn agree(mc: &str, gen_path: &str) {
    let mut gen_by_q: HashMap<String, (bool, String)> = HashMap::new();
    for l in std::fs::read_to_string(gen_path).expect("generation exam").lines() {
        let c: Vec<&str> = l.split('\t').collect();
        if c.len() < 3 || !(c[0] == "RIGHT" || c[0] == "wrong") { continue; }
        let q = c[2].strip_prefix("Pergunta: ").unwrap_or(c[2]).to_string();
        gen_by_q.entry(q).or_insert((c[0] == "RIGHT", c[1].to_string()));
    }
    let mut pairs: BTreeMap<String, (Vec<bool>, Vec<bool>)> = BTreeMap::new();
    let mut unmatched = 0usize;
    for l in std::fs::read_to_string(mc).expect("mc output").lines() {
        let c: Vec<&str> = l.split('\t').collect();
        if c.len() < 7 || c[0] != "MC" { continue; }
        let Some((g, _)) = gen_by_q.get(c[6]) else { unmatched += 1; continue };
        for key in [format!("{} all", c[3]), format!("{} {}", c[3], c[4])] {
            let e = pairs.entry(key).or_default();
            e.0.push(c[1] == "RIGHT");
            e.1.push(*g);
        }
    }
    println!("AGREE unmatched MC questions: {unmatched}");
    for (k, (m, g)) in &pairs {
        let n = m.len();
        let both = m.iter().zip(g).filter(|(a, b)| **a && **b).count();
        let mc_only = m.iter().zip(g).filter(|(a, b)| **a && !**b).count();
        let gen_only = m.iter().zip(g).filter(|(a, b)| !**a && **b).count();
        let none = n - both - mc_only - gen_only;
        println!("AGREE {k}: n {n} | both right {both} | MC only {mc_only} | generation only {gen_only} | both wrong {none} | same verdict {:.1} % | kappa {:.3} | MC {:.1} % vs generation {:.1} %",
            100.0 * (both + none) as f64 / n as f64, mc_exam::kappa(m, g), 100.0 * (both + mc_only) as f64 / n as f64, 100.0 * (both + gen_only) as f64 / n as f64);
    }
}

/// Batched scorer: total negative log-likelihood (nats) of each continuation after its prompt.
struct Scorer { m: BrasaModel, gpu: GpuContext, batch: usize, max_t: usize, bytes_dev: GpuPtr, w_dev: GpuPtr, out_dev: GpuPtr,
                host_bytes: Vec<u8>, host_w: Vec<f32>, host_out: Vec<f32> }

impl Scorer {
    fn new(cfg_path: &str, weights: &str, batch: usize) -> Self {
        let cfg = BrasaConfig::from_json(&std::fs::read_to_string(cfg_path).expect("config")).expect("config");
        open_bank(&cfg);
        let max_t = MAX_SEQ.next_multiple_of(64).min(cfg.max_seq_len);
        let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
        let mut m = BrasaModel::new(cfg);
        m.init_weights(1, &mut gpu);
        m.init_rope_cache(10000.0, &mut gpu);
        let missing = m.load_weights(Path::new(weights), &mut gpu).expect("weights");
        assert!(missing.is_empty(), "not in the file: {missing:?}");
        m.set_recompute_blocks(true);
        m.ensure_batch(batch, max_t, 1, &mut gpu);
        let bytes_dev = gpu.alloc_bytes(batch * (max_t + 1)).expect("alloc bytes");
        let w_dev = gpu.alloc_f32(batch * max_t).expect("alloc weights");
        let out_dev = gpu.alloc_f32(batch).expect("alloc scores");
        Scorer { m, gpu, batch, max_t, bytes_dev, w_dev, out_dev, host_bytes: vec![b' '; batch * (max_t + 1)],
                 host_w: vec![0.0; batch * max_t], host_out: vec![0.0; batch] }
    }

    /// NLL of every sequence, in batches of `batch` (one D2H of B floats per batch).
    fn nll(&mut self, seqs: &[(Vec<u8>, Vec<u8>)]) -> Vec<f32> {
        let mut out = Vec::with_capacity(seqs.len());
        for part in seqs.chunks(self.batch) {
            let b = part.len();
            let longest = part.iter().map(|(p, c)| p.len() + c.len()).max().unwrap_or(2);
            assert!(longest <= self.max_t + 1, "sequence of {longest} bytes");
            let t = (longest - 1).next_multiple_of(64).min(self.max_t);
            let stride = t + 1;
            self.host_bytes[..b * stride].fill(b' ');
            self.host_w[..b * t].fill(0.0);
            for (s, (p, c)) in part.iter().enumerate() {
                let row = &mut self.host_bytes[s * stride..s * stride + p.len() + c.len()];
                row[..p.len()].copy_from_slice(p);
                row[p.len()..].copy_from_slice(c);
                self.host_w[s * t + p.len() - 1..s * t + p.len() - 1 + c.len()].fill(1.0);
            }
            self.m.upload_windows(&self.host_bytes[..b * stride], self.bytes_dev, stride, b, t, &mut self.gpu).expect("upload");
            let target = GpuPtr((self.bytes_dev.0 as usize + 1) as *mut std::ffi::c_void);
            unsafe { self.gpu.copy_h2d(&self.host_w[..b * t], self.w_dev).expect("H2D weights"); }
            self.m.weighted_losses(&BatchInput { input: self.bytes_dev, target, stride, batch: b, seq_len: t }, self.w_dev, self.out_dev, &mut self.gpu);
            unsafe { self.gpu.copy_d2h(self.out_dev, &mut self.host_out[..b]).expect("D2H scores"); }
            out.extend_from_slice(&self.host_out[..b]);
        }
        out
    }

    fn free(self) {
        unsafe { for p in [self.bytes_dev, self.w_dev, self.out_dev] { self.gpu.free(p).ok(); } }
    }
}

/// Option 0 strictly lowest.
fn first(x: &[f64; OPTIONS]) -> bool { (1..OPTIONS).all(|k| x[0] < x[k]) }

/// One question of `score2`: options (own answer first), and the rows whose prompts are scored.
struct Q2 { row: usize, alt: usize, typed: bool, options: [String; OPTIONS] }

const COLUMNS: [&str; 6] = ["raw", "norm", "pmi", "c1-noq", "c2-otherq-raw", "c2-otherq-pmi"];
/// Cloze form: the real continuation is option + rest of the sentence while the question-removed sequence
/// is "\n" + option, so real - removed also holds the rest of the sentence: an option-prior correction,
/// not a pointwise mutual information.
const COLUMNS_CLOZE: [&str; 6] = ["raw", "norm", "prior-corr", "c1-noq", "c2-otherq-raw", "c2-otherq-prior-corr"];

fn score2(cfg_path: &str, weights: &str, exam: &str) {
    let form = std::env::var("FORM").unwrap_or_else(|_| "qa".into());
    assert!(form == "qa" || form == "cloze", "FORM is qa or cloze");
    let design = std::env::var("DESIGN").unwrap_or_else(|_| "group".into());
    assert!(design == "group" || design == "row", "DESIGN is group or row");
    let every: usize = env_or("EVERY", 3);
    let batch: usize = env_or("BATCH", 32);
    let seed: u64 = env_or("SEED", 1218);
    let shots = if std::env::var("SHOTS").is_ok_and(|v| v == "1") { SHOTS } else { "" };
    let leaked: HashSet<String> = std::env::var("LEAKED").ok().map(|f| {
        std::fs::read_to_string(&f).expect("LEAKED file").lines().filter(|l| !l.trim().is_empty()).map(mc_exam::plain).collect()
    }).unwrap_or_default();
    let rows = mc_exam::parse_rows(&std::fs::read_to_string(exam).expect("exam"));
    let usable = |r: &FactRow| (r.kind == "statement") == (form == "cloze") && (form == "qa" || mc_exam::locate(&r.question, &r.accepted).is_some());
    let wanted: Vec<usize> = (0..rows.len()).filter(|&i| (rows[i].kind == "statement") == (form == "cloze")).step_by(every)
        .filter(|&i| usable(&rows[i])).collect();
    let bucket = |r: &FactRow| format!("{} {}", r.set, mc_exam::type_of(r));
    // Replacement pools: same split and type; the group design draws from the selected rows.
    let mut pools_by: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let pool_rows: Vec<usize> = if design == "group" { wanted.clone() } else { (0..rows.len()).filter(|&i| usable(&rows[i])).collect() };
    for &i in &pool_rows { pools_by.entry(bucket(&rows[i])).or_default().push(i); }

    let mut qs: Vec<Q2> = Vec::new();
    let mut skipped = 0usize;
    if design == "group" {
        let gs = mc_exam::groups(&rows, &wanted, bucket, seed);
        let grouped: usize = gs.len() * OPTIONS;
        skipped += wanted.len() - grouped;
        for g in &gs {
            for &i in g {
                let mut options: Vec<String> = vec![rows[i].accepted[0].clone()];
                options.extend(g.iter().filter(|&&j| j != i).map(|&j| rows[j].accepted[0].clone()));
                let Some(alt) = mc_exam::replacement(&rows, &pools_by[&bucket(&rows[i])], g, i, seed) else { skipped += 1; continue };
                qs.push(Q2 { row: i, alt, typed: mc_exam::type_of(&rows[i]).starts_with("t:"), options: std::array::from_fn(|k| options[k].clone()) });
            }
        }
    } else {
        let pools = mc_exam::pools(&rows);
        for &i in &wanted {
            let Some(o) = mc_exam::build_options(&rows, &pools, i, &rows[i].accepted[0], seed) else { skipped += 1; continue };
            let fake: Vec<usize> = o.options.iter().map(|_| i).collect();
            // Replacement must not have any option as an accepted answer.
            let pool: Vec<usize> = pools_by[&bucket(&rows[i])].iter().copied()
                .filter(|&r| o.options.iter().all(|x| rows[r].accepted.iter().all(|a| !mc_exam::clash(a, x)))).collect();
            let Some(alt) = mc_exam::replacement(&rows, &pool, &fake, i, seed) else { skipped += 1; continue };
            qs.push(Q2 { row: i, alt, typed: o.typed, options: o.options });
        }
    }
    // Sequences: per question 4 real, 4 question removed, 4 question replaced.
    let neutral_prompt = format!("{shots}Pergunta:\nResposta:");
    let mut seqs: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(qs.len() * 3 * OPTIONS);
    let mut keep = Vec::new();
    for q in qs {
        let r = &rows[q.row];
        let alt = &rows[q.alt];
        let mut s3 = Vec::with_capacity(3 * OPTIONS);
        let ok = (|| {
            for o in &q.options {
                s3.push(if form == "qa" { mc_exam::render_qa(shots, &r.question, o) } else { mc_exam::render_cloze(&r.question, &r.accepted, o)? });
            }
            for o in &q.options {
                s3.push(if form == "qa" { (neutral_prompt.clone().into_bytes(), mc_exam::render_qa("", "", o).1) }
                        else { (b"\n".to_vec(), mc_exam::capitalise(o).into_bytes()) });
            }
            for o in &q.options {
                s3.push(if form == "qa" { mc_exam::render_qa(shots, &alt.question, o) } else { mc_exam::render_cloze(&alt.question, &alt.accepted, o)? });
            }
            Some(())
        })().is_some() && s3.iter().all(|(p, c)| !p.is_empty() && !c.is_empty() && p.len() + c.len() <= MAX_SEQ);
        if ok { seqs.extend(s3); keep.push(q); } else { skipped += 1; }
    }
    let qs = keep;
    let tag = format!("design={design} form={form} shots={}", !shots.is_empty() as u8);
    eprintln!("mc_exam score2: {tag} | {} rows selected, {} questions scored, {skipped} left out", wanted.len(), qs.len());
    if std::env::var("DRY").is_ok_and(|v| v == "1") {
        for q in &qs { println!("OPTIONS2\t{}\t{}\t{}\t{}", rows[q.row].question, rows[q.alt].question, q.options.join(" | "), if q.typed { "typed" } else { "shape" }); }
        return;
    }
    let mut sc = Scorer::new(cfg_path, weights, batch);
    let start = std::time::Instant::now();
    let nll = sc.nll(&seqs);
    let secs = start.elapsed().as_secs_f64();
    sc.free();

    let mut tot: BTreeMap<String, [usize; 7]> = BTreeMap::new();
    for (k, q) in qs.iter().enumerate() {
        let r = &rows[q.row];
        let at = |part: usize| -> [f64; OPTIONS] { std::array::from_fn(|o| nll[k * 3 * OPTIONS + part * OPTIONS + o] as f64) };
        let (real, noq, other) = (at(0), at(1), at(2));
        let len: [f64; OPTIONS] = std::array::from_fn(|o| seqs[k * 3 * OPTIONS + o].1.len() as f64);
        let norm: [f64; OPTIONS] = std::array::from_fn(|o| real[o] / len[o]);
        let pmi: [f64; OPTIONS] = std::array::from_fn(|o| real[o] - noq[o]);
        let opmi: [f64; OPTIONS] = std::array::from_fn(|o| other[o] - noq[o]);
        let v = [first(&real), first(&norm), first(&pmi), first(&noq), first(&other), first(&opmi)];
        let sp = split(&r.set);
        let leak = sp == "never-taught" && leaked.contains(&mc_exam::plain(&r.question));
        // Leak column: 1 / 0, or '-' when no LEAKED file was given (unknown).
        let leak_col = if leaked.is_empty() { "-" } else if leak { "1" } else { "0" };
        let mut keys = vec![format!("{sp} all")];
        if q.typed { keys.push(format!("{sp} typed")); }
        if sp == "never-taught" && !leaked.is_empty() && !leak {
            keys.push("never-taught-verbatim-leaks-removed all".into());
            if q.typed { keys.push("never-taught-verbatim-leaks-removed typed".into()); }
        }
        for key in keys {
            let e = tot.entry(key).or_default();
            for (c, x) in v.iter().enumerate() { e[c] += *x as usize; }
            e[6] += 1;
        }
        let f = |x: bool| if x { "1" } else { "0" };
        // Unrounded f32 NLLs (shortest exact text): the verdicts recompute exactly from the printed values.
        let x = |part: usize, o: usize| nll[k * 3 * OPTIONS + part * OPTIONS + o];
        let opts: Vec<String> = (0..OPTIONS).map(|o| format!("{}={}/{}/{}", q.options[o], x(0, o), x(1, o), x(2, o))).collect();
        // Last column: exam row index (0-based data row), the key `pair` uses.
        println!("MC2\t{design}\t{form}\t{sp}\t{}\t{}\t{leak_col}\t{}\t{}\t{}\t{}\trow={}", r.kind, if q.typed { "typed" } else { "shape" }, r.question,
            v.iter().map(|x| f(*x)).collect::<Vec<_>>().join("\t"), rows[q.alt].question, opts.join(" | "), q.row);
    }
    for (key, e) in &tot {
        let n = e[6];
        let names = if form == "cloze" { COLUMNS_CLOZE } else { COLUMNS };
        let cols: Vec<String> = names.iter().enumerate().map(|(c, name)| {
            let (lo, hi) = mc_exam::wilson(e[c], n);
            format!("{name} {:.1} % [{lo:.1}, {hi:.1}]", 100.0 * e[c] as f64 / n as f64)
        }).collect();
        println!("TOTAL2 {tag} {key}: n {n} | {}", cols.join(" | "));
    }
    println!("SPEED2 {tag}: {} questions, {} sequences in {secs:.1} s", qs.len(), seqs.len());
}

/// Paired comparison of two `score2` outputs (same design and form), question by question, keyed on
/// the exam row (`row=` column; older outputs: question text + own answer + occurrence).
/// A never-taught row enters the verbatim-leaks-removed split only when both runs had a LEAKED file
/// and neither flags it.
fn pair(a: &str, b: &str) {
    let load = |p: &str| -> HashMap<(String, String, String), mc_exam::Mc2> {
        let lines = mc_exam::parse_mc2(&std::fs::read_to_string(p).expect("score2 output"));
        let n = lines.len();
        let m: HashMap<_, _> = lines.into_iter().map(|x| (x.key.clone(), x)).collect();
        assert_eq!(m.len(), n, "{p}: two MC2 lines with the same key");
        m
    };
    let (x, y) = (load(a), load(b));
    let mut acc: BTreeMap<String, Vec<(bool, bool)>> = BTreeMap::new();
    let mut acc_pmi: BTreeMap<String, Vec<(bool, bool)>> = BTreeMap::new();
    for (k, qa) in &x {
        let Some(qb) = y.get(k) else { continue };
        let va = qa.verdicts;
        let vb = qb.verdicts;
        let mut splits = vec![qa.split.clone()];
        if qa.split == "never-taught" && qa.leak == Some(false) && qb.leak == Some(false) {
            splits.push("never-taught-verbatim-leaks-removed".into());
        }
        for s in splits {
            for sub in ["all", "typed"] {
                if sub == "typed" && !qa.typed { continue; }
                let key = format!("design={} form={} {s} {sub}", k.0, k.1);
                acc.entry(key.clone()).or_default().push((va[0], vb[0]));
                acc_pmi.entry(key).or_default().push((va[2], vb[2]));
            }
        }
    }
    for (name, m) in [("raw", &acc), ("pmi", &acc_pmi)] {
        for (k, v) in m {
            // Cloze form: the third column is an option-prior correction, not a PMI (see COLUMNS_CLOZE).
            let name = if name == "pmi" && k.contains(" form=cloze ") { "prior-corr" } else { name };
            let n = v.len();
            let (ra, rb) = (v.iter().filter(|p| p.0).count(), v.iter().filter(|p| p.1).count());
            let bb = v.iter().filter(|p| p.0 && !p.1).count();
            let cc = v.iter().filter(|p| !p.0 && p.1).count();
            // 95 % interval of the paired difference (normal approximation).
            let d = (bb as f64 - cc as f64) / n as f64;
            let se = (((bb + cc) as f64 / n as f64) - d * d).max(0.0).sqrt() / (n as f64).sqrt();
            println!("PAIR {name} {k}: n {n} | A {:.1} % | B {:.1} % | A-B {:+.1} pts [{:+.1}, {:+.1}] | A only {bb} | B only {cc} | McNemar p {:.2e}",
                100.0 * ra as f64 / n as f64, 100.0 * rb as f64 / n as f64, 100.0 * d, 100.0 * (d - 1.96 * se), 100.0 * (d + 1.96 * se), mc_exam::mcnemar_p(bb, cc));
        }
    }
}
