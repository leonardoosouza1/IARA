//! The default single-sequence decode path of the quantised engine, to the bit: greedy tokens and
//! an FNV-1a hash of the raw logit bits after the prompt and after every generated token, for four
//! prompts (prompt pass, single-launch steps, and the long-context variant past position 1024).
//!
//! Uses only API present on `main` before the multi-sequence work (`ModelServer::open`, `feed`,
//! `read_logits` and the public step fields), so the same file built on another branch records
//! lines to compare with:
//!
//! - record: `IARA_GGUF=<model> IARA_GOLDEN_OUT=<file> cargo test -p iara-serve --features gpu-tests
//!   --release --test single_seq_golden -- --nocapture --test-threads 1`
//! - compare: same with `IARA_GOLDEN_REF=<file recorded on the other branch>`: every line must match;
//!   on a mismatch the first differing prompt and step are printed.
//!
//! Knobs (each optional): `IARA_GOLDEN_STEP_GROUPS` sets `step_groups` (0 = separate kernels, no
//! single-launch handshake, so no step can be cancelled); `IARA_GOLDEN_RETRIES` sets `step_retries`;
//! `IARA_GOLDEN_DOWN_WAVES` sets the waves of the MLP down projection (a real numeric perturbation:
//! the sums split differently, so the last bits change). A single-launch step that is cancelled and
//! falls back to the separate kernels changes the last bits from that step on: every run prints
//! `CANCELS cancelled=<n> fallback=<n> fallback_at=[prompt:step ...]` next to its verdict.
//!
//! Without `IARA_GGUF` it prints SKIP (and fails when `IARA_REQUIRE_GGUF=1`).
#![cfg(feature = "gpu-tests")]

use iara_serve::ModelServer;
use std::fmt::Write as _;
use std::path::Path;

/// FNV-1a over the bit patterns of `v`.
fn fnv(v: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().fold(0, |b, (i, v)| if *v > l[b] { i } else { b }) as u32
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a number")))
}

/// First `(prompt, step)` where two recordings differ: step `None` = the prompt pass or the tokens.
fn first_diff(a: &str, b: &str) -> Option<(usize, Option<usize>)> {
    for (p, (la, lb)) in a.lines().zip(b.lines()).enumerate() {
        if la == lb {
            continue;
        }
        // "prompt i len n logits <hash> tokens ...": the prompt pass first, then the steps.
        if la.split(' ').nth(5) != lb.split(' ').nth(5) {
            return Some((p, None));
        }
        let (ha, hb) = (la.split(" | steps ").nth(1).unwrap_or(""), lb.split(" | steps ").nth(1).unwrap_or(""));
        return Some((p, ha.split(' ').zip(hb.split(' ')).position(|(x, y)| x != y)));
    }
    (a.lines().count() != b.lines().count()).then_some((a.lines().count().min(b.lines().count()), None))
}

#[test]
fn single_sequence_decode_golden() {
    let Ok(path) = std::env::var("IARA_GGUF") else {
        assert!(std::env::var("IARA_REQUIRE_GGUF").as_deref() != Ok("1"), "IARA_REQUIRE_GGUF=1 but IARA_GGUF is not set");
        eprintln!("SKIP: IARA_GGUF not set");
        return;
    };
    let mut server = ModelServer::open(Path::new(&path), None, 2048).unwrap();
    let texts = [
        "The capital of France is",
        "Um dois três quatro cinco seis sete oito nove",
        "fn main() { println!(\"hello\"); }\n// the next line",
        "Water boils at a temperature of",
    ];
    let prompts: Vec<Vec<u32>> = texts.iter().map(|t| server.tokenizer().encode(t)).collect();
    let m = server.quant_mut().expect("quantised engine");
    if let Some(g) = env_usize("IARA_GOLDEN_STEP_GROUPS") {
        m.step_groups = g;
    }
    if let Some(r) = env_usize("IARA_GOLDEN_RETRIES") {
        m.step_retries = r as u32;
    }
    if let Some(w) = env_usize("IARA_GOLDEN_DOWN_WAVES") {
        m.tuning.down = w;
    }
    println!("SETTINGS step_groups={} step_retries={} down_waves={}", m.step_groups, m.step_retries, m.tuning.down);
    let vocab = m.config().vocab;
    let (c0, f0) = (m.cancelled_steps, m.fallback_steps);
    let mut fallback_at = Vec::new();
    let mut out = String::new();
    for (i, p) in prompts.iter().enumerate() {
        m.reset().unwrap();
        // The last prompt is padded to pass position 1024, where the long-context step variant starts.
        let prompt: Vec<u32> = if i == 3 { p.iter().copied().cycle().take(1030).collect() } else { p.clone() };
        let mut tok = m.feed(&prompt);
        let logits = m.read_logits();
        assert_eq!(logits.len(), vocab);
        assert_eq!(argmax(&logits), tok, "device argmax equals host argmax after the prompt");
        let mut line = format!("prompt {i} len {} logits {:016x} tokens", prompt.len(), fnv(&logits));
        let mut hashes = String::new();
        for step in 0..24 {
            write!(line, " {tok}").unwrap();
            let before = m.fallback_steps;
            tok = m.feed(&[tok]);
            if m.fallback_steps != before {
                fallback_at.push(format!("{i}:{step}"));
            }
            write!(hashes, " {:016x}", fnv(&m.read_logits())).unwrap();
        }
        writeln!(out, "{line} {tok} | steps{hashes}").unwrap();
    }
    print!("{out}");
    println!("CANCELS cancelled={} fallback={} fallback_at=[{}]", m.cancelled_steps - c0, m.fallback_steps - f0, fallback_at.join(" "));
    if let Ok(f) = std::env::var("IARA_GOLDEN_OUT") {
        std::fs::write(&f, &out).unwrap();
        std::fs::write(format!("{f}.cancels"), fallback_at.join(" ")).unwrap();
    }
    if let Ok(f) = std::env::var("IARA_GOLDEN_REF") {
        let want = std::fs::read_to_string(&f).unwrap();
        assert!(!want.trim().is_empty(), "empty reference file {f}");
        if let Some((p, s)) = first_diff(&out, &want) {
            match s {
                Some(s) => println!("FIRST DIFF prompt {p} step {s}"),
                None => println!("FIRST DIFF prompt {p} prompt-pass"),
            }
        }
        assert_eq!(out, want, "single-sequence decode differs from the reference recorded in {f}");
        println!("GOLDEN EQUAL: {} lines match {f}", want.lines().count());
    }
}
