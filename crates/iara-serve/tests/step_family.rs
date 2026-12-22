//! The specialised single-launch step kernels (`qi_step_k5`, `qi_step_mix`, ...) must give
//! the same bits as the all-encodings kernel `qi_step_any`: they run the same per-type code
//! and only drop cases from the runtime type switch.
//!
//! `IARA_GGUF=<model> cargo test -p iara-serve --features gpu-tests --release
//! --test step_family -- --nocapture`. Several files: `IARA_GGUF_LIST=a.gguf:b.gguf`.
#![cfg(feature = "gpu-tests")]

use iara_serve::ModelServer;
use std::path::Path;

/// Greedy tokens and every logit row of `n` decode steps after `prompt`, plus one
/// four-token verification step (qv kernels).
fn run(m: &mut iara_serve::QuantModel, prompt: &[u32], n: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    m.reset().unwrap();
    let mut tok = m.feed(prompt);
    let (mut toks, mut rows) = (vec![tok], vec![m.read_logits()]);
    for _ in 0..n {
        tok = m.feed(&[tok]);
        toks.push(tok);
        rows.push(m.read_logits());
    }
    let v = m.verify_greedy(&[tok, 11, 12, 13]);
    toks.extend(&v);
    for k in 0..4 {
        rows.push(m.read_verify_logits(k));
    }
    (toks, rows)
}

fn check(path: &str) {
    let mut server = ModelServer::open(Path::new(path), None, 1024).unwrap();
    let text = "The river runs to the sea and the wind blows over the hills, line after line. ".repeat(12);
    let ids = server.tokenizer().encode(&text);
    let m = server.quant_mut().unwrap();
    let special = m.step_kernel_name();
    for long in [1024usize, 8] {
        // long = 8: every step uses the long-context attention variant.
        m.long_context = long;
        m.use_generic_step(false);
        let (ta, la) = run(m, &ids[..ids.len().min(150)], 48);
        m.use_generic_step(true);
        let generic = m.step_kernel_name();
        let (tb, lb) = run(m, &ids[..ids.len().min(150)], 48);
        let same_bits = la.iter().flatten().zip(lb.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits());
        let worst = la.iter().flatten().zip(lb.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("{path}: {special} vs {generic} long_context {long}: tokens equal {} logits bit-identical {same_bits} worst |diff| {worst:e} cancelled {}",
                 ta == tb, m.cancelled_steps);
        assert_eq!(ta, tb, "greedy tokens differ");
        assert!(same_bits, "logits differ (worst {worst})");
    }
}

#[test]
fn specialised_step_kernels_match_the_generic_one() {
    let mut files: Vec<String> = std::env::var("IARA_GGUF_LIST").map(|v| v.split(':').map(String::from).collect()).unwrap_or_default();
    if let Ok(p) = std::env::var("IARA_GGUF") {
        files.push(p);
    }
    if files.is_empty() {
        eprintln!("IARA_GGUF / IARA_GGUF_LIST not set: skipped");
    }
    for f in files {
        check(&f);
    }
}

/// Compare two greedy runs row by row up to the first token that differs (included).
/// `bound(row)` is the allowed |logit diff| of a row. Returns the largest observed
/// diff / bound ratio, the largest diff, the first differing token (or the length),
/// and whether that difference is a near tie in `a` (top-1 minus top-2 within the
/// bound of its row).
fn compare(ta: &[u32], la: &[Vec<f32>], tb: &[u32], lb: &[Vec<f32>], bound: impl Fn(&[f32]) -> f32) -> (f32, f32, usize, bool) {
    let n = ta.len().min(tb.len());
    let first = ta.iter().zip(tb).position(|(a, b)| a != b).unwrap_or(n);
    let (mut ratio, mut worst) = (0.0f32, 0.0f32);
    for (a, b) in la.iter().zip(lb).take(first + 1) {
        let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        worst = worst.max(d);
        ratio = ratio.max(d / bound(a));
    }
    let near_tie = first < n && {
        let row = &la[first.min(la.len() - 1)];
        let mut r = row.clone();
        r.sort_by(|a, b| b.total_cmp(a));
        r[0] - r[1] < bound(row)
    };
    (ratio, worst, first, near_tie)
}

/// Step tables (opt-in) change only the summation order of the decode attention: the
/// long variant everywhere, and a table that switches variant and workgroup count in the
/// middle of the run (verify_greedy then crosses a row boundary), against the default.
///
/// Bound, derived from the storage precision: the K/V cache is f16, so an f32 change in
/// the summation order can flip the rounding of each new K/V entry by one f16 ulp
/// (relative 2^-11); with n_layers layers that can each add such a flip, a row's logits
/// may move by up to n_layers * 2^-11 * max|logit of the row|. Greedy tokens must be equal
/// except at a near tie within that bound. Observed / bound is printed per model.
#[test]
fn step_tables_change_only_the_summation_order() {
    use iara_serve::qmodel::StepEntry;
    let files: Vec<String> = std::env::var("IARA_GGUF_LIST").map(|v| v.split(':').map(String::from).collect()).unwrap_or_default();
    for path in files.iter().chain(std::env::var("IARA_GGUF").ok().iter()) {
        let mut server = ModelServer::open(Path::new(path), None, 1024).unwrap();
        let text = "The river runs to the sea and the wind blows over the hills, line after line. ".repeat(12);
        let ids = server.tokenizer().encode(&text);
        let m = server.quant_mut().unwrap();
        let layers = m.config().n_layers as f32;
        let bound = |row: &[f32]| layers * 2f32.powi(-11) * row.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let prompt = &ids[..ids.len().min(150)];
        let (ta, la) = run(m, prompt, 64);
        let e = |from, groups, long| StepEntry { from, groups, long: Some(long) };
        let tables = [
            ("long everywhere", vec![e(0, 88, true)]),
            ("short 64 groups, long 112 from 170", vec![e(0, 64, false), e(170, 112, true)]),
            ("long 48, short 128 from 190", vec![e(0, 48, true), e(190, 128, false)]),
        ];
        for (name, t) in tables {
            m.set_step_table(&t).unwrap();
            let cancelled = m.cancelled_steps;
            let (tb, lb) = run(m, prompt, 64);
            m.set_step_table(&[]).unwrap();
            let (ratio, worst, first, tie) = compare(&ta, &la, &tb, &lb, bound);
            let tokens = if first == ta.len() { format!("all {} greedy tokens equal", ta.len()) } else { format!("first token difference at {first} (near tie {tie})") };
            println!("{path}: table '{name}': {tokens}, worst |logit diff| {worst:e}, observed/bound {ratio:.3} (bound {layers} layers x 2^-11 x max|logit|), steps that fell back to separate kernels {}",
                     m.cancelled_steps - cancelled);
            assert!(ratio <= 1.0, "{name}: logits moved by {worst} ({ratio:.2} x the bound)");
            assert!(first == ta.len() || tie, "{name}: greedy token {first} differs without a near tie");
        }
    }
}
