//! Short sequence after a long one (2026-12-22).
//!
//! The single-sequence path used to view every row tensor with the scratch CAPACITY (the longest sequence seen),
//! so the backward of a short sequence re-propagated the stale rows of a longer one (the select train gate measured
//! a relative L2 difference of 0.99). On a model that first ran a 64-byte sequence, the gradient of a short
//! sequence must be EXACTLY (bit for bit) its gradient on a fresh model, for:
//! - RMSNorm + GQA + SwiGLU (the default blocks), LayerNorm + MHA + standard MLP, RMSNorm + MHA + SwiGLU;
//! - stored activations and recompute;
//! - lengths n = 1, 2, 33;
//! - the backward seed scaled by `scale_backward_seed`;
//! - the batched path (`forward_batch` / `backward_batch`), whose buffers keep the largest `cap_seq`.
//!
//! `capacity_golden` pins n == capacity: a 64-bit FNV-1a of the gradient of a fresh model on one 64-byte sequence
//! must equal the line recorded with the code before the fix (`tests/golden/short_sequence.txt`, or the file named by
//! `IARA_SHORTSEQ_GOLDEN`). This file uses only APIs that exist on main c7d71e1, so it is built there and run with
//! `IARA_GOLDEN_RECORD=<file>` to write the lines. Built on the old code, the short-after-long tests must FAIL
//! (positive control: they detect the bug).
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_short_after_long -- --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::ffi::c_void;

use iara_brasa::batched::{BatchInput, StepCtl, StressArgs};
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_nn::{NormType, TransformerBlock};
use iara_tensor::DType;

const GOLDEN: &str = include_str!("golden/short_sequence.txt");

/// Block layout under test.
#[derive(Clone, Copy, Debug)]
enum Blocks {
    /// The default: RMSNorm, grouped-query attention, SwiGLU.
    RmsGqaSwiglu,
    /// LayerNorm, full multi-head attention, standard (GELU) MLP.
    LnMhaStandard,
    /// RMSNorm, full multi-head attention, SwiGLU.
    RmsMhaSwiglu,
}

const ALL: [Blocks; 3] = [Blocks::RmsGqaSwiglu, Blocks::LnMhaStandard, Blocks::RmsMhaSwiglu];

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }

fn cfg(blocks: Blocks) -> BrasaConfig {
    let kv = if matches!(blocks, Blocks::RmsGqaSwiglu) { 2 } else { 4 };
    BrasaConfig {
        d_model: 32, n_layers: 2, n_heads: 4, n_kv_heads: kv, d_ff: 64, max_seq_len: 64, conv_kernels: vec![3, 5, 7],
        norm_eps: 1e-6, byte_embed_dim: 8, liquid_layers: 0, liquid_frozen: false, liquid_gate_random: false, ..BrasaConfig::tiny()
    }
}

fn fresh(blocks: Blocks, recompute: bool, gpu: &mut GpuContext) -> BrasaModel {
    let c = cfg(blocks);
    let mut m = BrasaModel::new(c.clone());
    if matches!(blocks, Blocks::LnMhaStandard) {
        m.blocks = (0..c.n_layers).map(|i| TransformerBlock::new_preln(&format!("brasa.layer.{i}"), i, c.d_model,
            c.n_heads, c.n_kv_heads, c.d_ff, NormType::LayerNorm, c.norm_eps, false, DType::F32)).collect();
    }
    m.init_weights(7, gpu);
    m.init_rope_cache(10000.0, gpu);
    m.set_recompute_blocks(recompute);
    m
}

fn grads(m: &BrasaModel) -> Vec<f32> { m.params().iter().flat_map(|p| p.grad().to_host_f32().expect("grad")[..p.len()].to_vec()).collect() }

fn long_seq() -> Vec<u8> { (0..65u32).map(|i| b'a' + (i * 7 % 26) as u8).collect() }

fn short_seq(n: usize) -> Vec<u8> { b"Pergunta: onde fica a cidade?\nResposta: Lisboa, Portugal.".iter().copied().cycle().take(n + 1).collect() }

/// Gradient of one sequence (`seq[..n]` predicts `seq[1..]`), optionally with the seed scaled by `w`.
fn grad_of(m: &mut BrasaModel, gpu: &mut GpuContext, seq: &[u8], w: Option<GpuPtr>) -> Vec<f32> {
    m.zero_grad(gpu);
    m.forward_loss_gpu(&seq[..seq.len() - 1], &seq[1..], gpu);
    if let Some(w) = w { m.scale_backward_seed(w, gpu); }
    m.backward_gpu(gpu);
    gpu.synchronize().expect("sync");
    grads(m)
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let num = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt();
    num / a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt().max(1e-30)
}

/// Exact comparison; prints the relative L2 difference and the number of differing values.
fn same(what: &str, alone: &[f32], after: &[f32]) -> bool {
    assert_eq!(alone.len(), after.len());
    let differ = alone.iter().zip(after).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let nonzero = alone.iter().any(|x| *x != 0.0);
    println!("{what}: relative L2 {:.3e}, {differ} of {} values differ{}", rel(alone, after), alone.len(),
        if nonzero { "" } else { " (GRADIENT IS ZERO)" });
    differ == 0 && nonzero
}

fn single(seed_scale: bool) {
    let mut gpu = ctx();
    let w = gpu.alloc_f32(1).expect("w");
    unsafe { gpu.copy_h2d(&[0.37f32], w).expect("w"); }
    let mut failed = Vec::new();
    for blocks in ALL {
        for recompute in [false, true] {
            for n in [1usize, 2, 33] {
                let short = short_seq(n);
                let ws = seed_scale.then_some(w);
                let mut a = fresh(blocks, recompute, &mut gpu);
                let alone = grad_of(&mut a, &mut gpu, &short, ws);
                let mut b = fresh(blocks, recompute, &mut gpu);
                grad_of(&mut b, &mut gpu, &long_seq(), ws);
                let after = grad_of(&mut b, &mut gpu, &short, ws);
                let what = format!("{blocks:?} recompute={recompute} n={n} seed_scaled={seed_scale}");
                if !same(&what, &alone, &after) { failed.push(what); }
            }
        }
    }
    assert!(failed.is_empty(), "short after long differs from short alone:\n{}", failed.join("\n"));
}

#[test]
fn short_after_long_single() { single(false) }

#[test]
fn short_after_long_seed_scaled() { single(true) }

/// Batched path: B windows of T bytes after B windows of 64 bytes on the same model.
fn batched_grad(m: &mut BrasaModel, gpu: &mut GpuContext, b: usize, t: usize) -> Vec<f32> {
    let base = short_seq(64);
    let text: Vec<u8> = (0..b * (t + 1)).map(|i| base[i % 64] ^ ((i / 64) as u8 & 0x1f)).collect();
    let dev = gpu.alloc_bytes(text.len()).expect("bytes");
    unsafe { gpu.copy_h2d_bytes(&text, dev).expect("h2d"); }
    m.zero_grad(gpu);
    m.ensure_batch(b, t, 1, gpu);
    m.begin_window(&[StepCtl::default()], None, None, gpu);
    let io = BatchInput { input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: t + 1, batch: b, seq_len: t };
    m.forward_batch(&io, &StressArgs::OFF, gpu);
    m.backward_batch(false, gpu);
    gpu.synchronize().expect("sync");
    grads(m)
}

#[test]
fn batched_short_after_long() {
    let mut gpu = ctx();
    let mut failed = Vec::new();
    for recompute in [false, true] {
        for (b, t) in [(3usize, 1usize), (3, 2), (3, 33), (1, 33)] {
            let mut x = fresh(Blocks::RmsGqaSwiglu, recompute, &mut gpu);
            x.init_adam(&mut gpu);
            let alone = batched_grad(&mut x, &mut gpu, b, t);
            let mut y = fresh(Blocks::RmsGqaSwiglu, recompute, &mut gpu);
            y.init_adam(&mut gpu);
            batched_grad(&mut y, &mut gpu, 3, 64);
            let after = batched_grad(&mut y, &mut gpu, b, t);
            let what = format!("batched recompute={recompute} B={b} T={t}");
            if !same(&what, &alone, &after) { failed.push(what); }
        }
    }
    assert!(failed.is_empty(), "batched short after long differs:\n{}", failed.join("\n"));
}

/// 64-bit FNV-1a over the bits of the values.
fn fnv(v: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v { for b in x.to_bits().to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); } }
    h
}

fn target() -> String { format!("{}/wave{}", iara_kernels::GPU_ARCH, iara_kernels::WAVE_SIZE) }

/// n == capacity on the single-sequence path, bit for bit against the code before the fix.
#[test]
fn capacity_golden() {
    let mut gpu = ctx();
    let mut lines = Vec::new();
    for blocks in ALL {
        for recompute in [false, true] {
            for scaled in [false, true] {
                let w = gpu.alloc_f32(1).expect("w");
                unsafe { gpu.copy_h2d(&[0.37f32], w).expect("w"); }
                let mut m = fresh(blocks, recompute, &mut gpu);
                let g = grad_of(&mut m, &mut gpu, &long_seq(), scaled.then_some(w));
                let g2 = grad_of(&mut m, &mut gpu, &long_seq(), scaled.then_some(w));
                assert_eq!(fnv(&g), fnv(&g2), "{blocks:?}: two runs differ (not deterministic)");
                lines.push(format!("{} {blocks:?}/recompute={recompute}/scaled={scaled} {:016x}", target(), fnv(&g)));
            }
        }
    }
    if let Some(out) = std::env::var("IARA_GOLDEN_RECORD").ok().filter(|v| !v.is_empty()) {
        std::fs::write(&out, lines.join("\n") + "\n").expect("IARA_GOLDEN_RECORD");
        println!("recorded {} lines in {out}", lines.len());
        return;
    }
    let golden = match std::env::var("IARA_SHORTSEQ_GOLDEN").ok().filter(|v| !v.is_empty()) {
        Some(f) => std::fs::read_to_string(&f).expect("IARA_SHORTSEQ_GOLDEN"),
        None => GOLDEN.to_string(),
    };
    let mut failures = Vec::new();
    for l in &lines {
        let key = l.rsplit_once(' ').unwrap().0;
        match golden.lines().find(|g| g.rsplit_once(' ').map(|x| x.0) == Some(key)) {
            Some(g) if g == l => println!("golden ok: {l}"),
            Some(g) => failures.push(format!("{l}  (golden {g})")),
            None => failures.push(format!("{l}  (no golden line for this target)")),
        }
    }
    assert!(failures.is_empty(), "n == capacity differs from the code before the fix:\n{}", failures.join("\n"));
}
