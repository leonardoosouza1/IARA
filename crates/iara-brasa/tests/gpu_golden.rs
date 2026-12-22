//! Default training path pinned bit for bit: a few configurations are trained for
//! 20 steps through `BrasaTrainer` (the whole default path: recorded step, built-in
//! plan, default kernels, every new option off), twice each, and a 64-bit FNV-1a
//! hash of every weight and AdamW moment is compared with the golden value of this
//! GPU target in `tests/golden/default_path.txt`. A change to the default numerics
//! fails here.
//!
//! The training text is generated inside the test (3 MB of words drawn by a fixed
//! xorshift), so the hash depends on nothing outside the repository; its own hash is
//! pinned in [`TEXT_FNV`] and written in every golden line.
//!
//! The golden values come from `origin/main`: this file uses only APIs that exist
//! there, so it is copied into a checkout of it, built and run in record mode,
//! `IARA_GOLDEN_RECORD=<file>`, which writes the lines (format below) after checking
//! that the two runs of every case agree; then the lines are pasted into
//! `tests/golden/default_path.txt`. Outside record mode a target without golden
//! lines is a failure.
//!
//! Line format: `<gpu arch>/wave<n> <case> <hash of weights and moments> text=<TEXT_FNV>`.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_golden -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::path::PathBuf;

use iara_brasa::config::ArchConfig;
use iara_brasa::precision::Precision;
use iara_brasa::{BrasaConfig, BrasaTrainConfig, BrasaTrainer};
use iara_hip::dispatch::GpuContext;

const GOLDEN: &str = include_str!("golden/default_path.txt");

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }

/// 64-bit FNV-1a over the bits of the values, in order.
fn fnv(h: &mut u64, v: &[f32]) {
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// Size of the generated training text.
const TEXT_BYTES: usize = 3 << 20;
/// FNV-1a of [`golden_text`]: a change to the generator changes every hash, so it is pinned here.
const TEXT_FNV: u64 = 0x6ecd_933e_0ed2_0ae5;

/// 3 MB of text: words from a fixed list, spaces, commas, full stops and line
/// breaks chosen by xorshift64 from a fixed seed (enough structure to learn).
fn golden_text() -> Vec<u8> {
    const WORDS: [&str; 48] = [
        "a", "o", "de", "que", "e", "do", "da", "em", "um", "para", "com", "uma", "os", "no", "se", "na",
        "the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "was", "with", "be", "by", "on", "not",
        "casa", "tempo", "rio", "chuva", "byte", "model", "water", "light", "stone", "river", "sol", "mar", "terra", "vento", "dia", "noite",
    ];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
    let mut out = Vec::with_capacity(TEXT_BYTES + 16);
    let mut words_in_sentence = 0;
    while out.len() < TEXT_BYTES {
        let r = next();
        // Zipf-like: low indices more often.
        let i = ((r % 48) * ((r >> 8) % 48) / 48) as usize;
        let w = WORDS[i].as_bytes();
        if words_in_sentence == 0 { out.push(w[0].to_ascii_uppercase()); out.extend_from_slice(&w[1..]); } else { out.extend_from_slice(w); }
        words_in_sentence += 1;
        match (r >> 20) % 16 {
            0 if words_in_sentence > 3 => { out.extend_from_slice(b".\n"); words_in_sentence = 0; }
            1 | 2 if words_in_sentence > 3 => { out.extend_from_slice(b". "); words_in_sentence = 0; }
            3 => out.extend_from_slice(b", "),
            _ => out.push(b' '),
        }
    }
    out.truncate(TEXT_BYTES);
    out
}

fn fnv_bytes(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b { h ^= x as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
    h
}

/// The generated text is pinned: CPU only (no GPU is opened).
#[test]
fn golden_text_is_pinned() {
    let t = golden_text();
    assert_eq!(t.len(), TEXT_BYTES);
    assert_eq!(golden_text(), t, "the generator is not deterministic");
    assert!(t.iter().all(|b| b.is_ascii()) && t.windows(2).filter(|w| w == b". ").count() > 10_000);
    assert_eq!(fnv_bytes(&t), TEXT_FNV, "the golden text changed (fnv {:016x}): every golden line must be rewritten from origin/main", fnv_bytes(&t));
}

/// The configurations: head width 64 with shared KV heads (the column split of the
/// attention backward applies on 32-lane waves), F32 / fp16 / bf16, two scales with a
/// local byte window and fixed cuts, and the liquid layer beside the attention.
fn cases() -> Vec<(&'static str, BrasaConfig, Precision)> {
    let base = BrasaConfig {
        d_model: 256, n_layers: 4, n_heads: 4, n_kv_heads: 2, d_ff: 512, max_seq_len: 512, byte_embed_dim: 32,
        ..BrasaConfig::tiny()
    };
    let rotary = ArchConfig { no_positions: true, ..ArchConfig::default() };
    let two = ArchConfig { coarse: 1, in_blocks: 1, out_blocks: 1, byte_window: 128, no_positions: true, ..ArchConfig::default() };
    let liquid = BrasaConfig { arch: ArchConfig { liquid_parallel: 0b1111, ..rotary }, liquid_tau: (8, 2048), ..base.clone() };
    vec![
        ("plain-f32", base.clone(), Precision::F32),
        ("plain-fp16", base.clone(), Precision::Fp16),
        ("plain-bf16", base.clone(), Precision::Bf16),
        ("rotary-fp16", BrasaConfig { arch: rotary, ..base.clone() }, Precision::Fp16),
        ("two-scales-fixed-fp16", BrasaConfig { arch: two, ..base.clone() }, Precision::Fp16),
        ("liquid-parallel-fp16", liquid, Precision::Fp16),
    ]
}

fn target() -> String { format!("{}/wave{}", iara_kernels::GPU_ARCH, iara_kernels::WAVE_SIZE) }

/// Train one case for 20 steps and hash its weights and AdamW moments.
fn train_hash(gpu: &mut GpuContext, dir: &std::path::Path, data: &std::path::Path, name: &str, model: BrasaConfig, precision: Precision) -> u64 {
    let mut c = BrasaTrainConfig::tiny_test(data);
    c.model = model;
    c.precision = precision;
    c.batch_size = 4;
    c.lr = 3e-3;
    c.warmup_steps = 5;
    c.max_grad_norm = 1.0;
    c.seed = 1;
    c.max_steps = Some(20);
    c.log_every = 10;
    c.ckpt_dir = dir.join(name);
    c.save_final = false;
    let mut t = BrasaTrainer::new(c);
    t.train(gpu).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in t.model().params() {
        for x in [p.weight(), p.m(), p.v()] { fnv(&mut h, &x.to_host_f32().unwrap()); }
    }
    h
}

#[test]
fn default_training_matches_the_golden_hashes() {
    let text = golden_text();
    assert_eq!(fnv_bytes(&text), TEXT_FNV, "the golden text changed");
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("iara-golden");
    std::fs::create_dir_all(&dir).unwrap();
    let data = dir.join("text");
    std::fs::write(&data, &text).unwrap();
    let record = std::env::var("IARA_GOLDEN_RECORD").ok().filter(|v| !v.is_empty());
    let mut gpu = ctx();
    let target = target();
    let mut lines = Vec::new();
    let mut failures = Vec::new();
    for (name, model, precision) in cases() {
        // Two runs on the same card must agree, or a golden value means nothing.
        let h = train_hash(&mut gpu, &dir, &data, name, model.clone(), precision);
        let h2 = train_hash(&mut gpu, &dir, &data, name, model, precision);
        assert_eq!(h, h2, "{name}: two runs on the same card differ ({h:016x} vs {h2:016x}): the default path is not deterministic");
        let line = format!("{target} {name} {h:016x} text={TEXT_FNV:016x}");
        println!("GOLDEN {line}");
        let want = GOLDEN.lines().map(str::trim).filter(|l| !l.starts_with('#') && !l.is_empty())
            .find(|l| l.split_whitespace().take(2).eq([target.as_str(), name]));
        match want {
            Some(w) if w.split_whitespace().nth(3) != Some(&format!("text={TEXT_FNV:016x}")) =>
                failures.push(format!("{name}: golden line '{w}' was written for a different text")),
            Some(w) if w.split_whitespace().nth(2) == Some(&format!("{h:016x}")) => {}
            Some(w) => failures.push(format!("{name}: measured {h:016x}, golden line '{w}'")),
            None => failures.push(format!("{name}: no golden line for {target} (measured {h:016x})")),
        }
        lines.push(line);
    }
    if let Some(out) = record {
        std::fs::write(&out, lines.join("\n") + "\n").expect("IARA_GOLDEN_RECORD");
        println!("record mode: wrote {} golden lines to {out} (each case ran twice with equal hashes)", lines.len());
        return;
    }
    assert!(failures.is_empty(), "default training path differs from the golden hashes (record mode: IARA_GOLDEN_RECORD=<file>):\n{}", failures.join("\n"));
}
