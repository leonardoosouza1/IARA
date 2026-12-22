//! KV cache after an early exit, and pool-backed scratch buffers after a long
//! prompt, on a small f32 model with random weights (no model files needed).
//!
//! Run one test per process:
//! `cargo test -p iara-train --features gpu-tests --release --test gpu_engine_risks -- --test-threads 1 <name>`
#![cfg(feature = "gpu-tests")]

use iara_hip::dispatch::GpuContext;
use iara_hip::pool::VramPool;
use iara_nn::transformer::{Layout, NormType};
use iara_tensor::{DType, TensorBacking};
use iara_train::{create_blocks_inference, ModelBuffers, TransformerModel};

fn layout() -> Layout {
    Layout { n_layers: 4, d_model: 64, n_heads: 4, n_kv_heads: 2, d_ff: 128, vocab_size: 256, max_seq_len: 128 }
}

/// A model with the weights of `seed` (norm gains near 1, the rest small).
fn model(gpu: &mut GpuContext, seed: u32) -> TransformerModel {
    let l = layout();
    let blocks = create_blocks_inference(&l, NormType::RmsNorm, 1e-6, true, DType::F32);
    let mut m = TransformerModel::new_inference(l.clone(), blocks, NormType::RmsNorm, 1e-6, true, DType::F32);
    let mut state = seed;
    for p in m.params_mut() {
        let gain = p.name().contains("ln") || p.name().contains("norm");
        let data: Vec<f32> = (0..p.len())
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let r = (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                if gain { 1.0 + 0.1 * r } else { 0.2 * r }
            })
            .collect();
        p.weight_mut().upload_f32(&data).expect("upload");
    }
    m.init_rope_cache(10_000.0, gpu);
    m.init_kv_cache(l.max_seq_len, gpu);
    m
}

fn tokens(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + salt * 11 + 5) % 256).collect()
}

/// Largest absolute difference, relative to the largest reference value.
fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

/// An early exit advances the cache over positions whose keys and values exist
/// only in the layers below the cut. A full forward afterwards must not read
/// the missing upper layers: it must give what a cache without the early exit
/// gives.
#[test]
fn full_forward_after_an_early_exit_matches_a_clean_cache() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut m = model(&mut gpu, 1);
    let mut seq = tokens(12, 0);
    let (a, b) = (77u32, 191u32);

    m.reset_kv_cache();
    m.forward_inference_cached(&seq, &mut gpu);
    seq.push(a);
    m.forward_inference_early_exit(&seq, 1, &mut gpu);
    seq.push(b);
    let after_exit = m.forward_inference_cached(&seq, &mut gpu);

    m.reset_kv_cache();
    m.forward_inference_cached(&seq[..12], &mut gpu);
    let clean = m.forward_inference_cached(&seq, &mut gpu);

    let diff = rel_diff(&after_exit, &clean);
    println!("RESULT early_exit_cache rel_diff={diff:.3e} cache_len={}", m.kv_cache_len());
    assert!(diff < 1e-5, "after an early exit the full forward read missing keys/values: rel diff {diff:.3e}");
    assert_eq!(m.kv_cache_len(), seq.len());
}

/// A prompt longer than the pool-backed scratch buffers keeps those buffers
/// (no ordinary allocation replaces them), gives the logits of a one-pass
/// prefill, and the pool holds exactly `estimate_bytes`.
#[test]
fn long_prompt_keeps_the_pool_buffers() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let cap = 8usize;
    let need = ModelBuffers::estimate_bytes(1, cap, &layout(), DType::F32);
    let pool = VramPool::new(need + (1 << 20)).expect("pool");
    let mut pooled = model(&mut gpu, 2);
    pooled.init_infer_bufs_from_pool(&pool, cap);
    let used_after_init = pool.used();
    let mut plain = model(&mut gpu, 2);

    let mut seq = tokens(30, 1);
    pooled.reset_kv_cache();
    plain.reset_kv_cache();
    let a = pooled.forward_inference_cached(&seq, &mut gpu);
    let b = plain.forward_inference_cached(&seq, &mut gpu);
    let state = pooled.infer_bufs_state();
    let diff = rel_diff(&a, &b);
    println!("RESULT pool_prefill state={state:?} rel_diff={diff:.3e} pool_used={} estimate={need}", pool.used());
    assert_eq!(state, Some((cap, TensorBacking::Pooled)), "a 30-token prompt replaced the pool buffers");
    assert!(diff < 1e-3, "prefill in pieces differs from one pass: rel diff {diff:.3e}");

    // Greedy decoding keeps the same tokens and the same buffers.
    let first = (0..a.len()).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap() as u32;
    seq.push(first);
    for _ in 0..4 {
        let x = pooled.forward_inference_cached_argmax(&seq, &mut gpu);
        let y = plain.forward_inference_cached_argmax(&seq, &mut gpu);
        assert_eq!(x, y);
        seq.push(x);
    }
    let validate = pooled.forward_inference_validate(&seq, &mut gpu);
    assert_eq!(validate.len(), 1, "validate returns the logits of the one new token");
    plain.forward_inference_validate(&seq, &mut gpu);

    // Validate and early exit over 20 new tokens (more than the pool holds) run
    // in pieces: same logits as one pass, in order.
    let mark = seq.len();
    seq.extend(tokens(20, 7));
    let pv = pooled.forward_inference_validate(&seq, &mut gpu);
    let qv = plain.forward_inference_validate(&seq, &mut gpu);
    assert_eq!(pv.len(), 20, "validate returns one row per new token");
    let vdiff = pv.iter().zip(&qv).map(|(x, y)| rel_diff(x, y)).fold(0f32, f32::max);
    pooled.rewind_kv_cache(mark);
    plain.rewind_kv_cache(mark);
    let pe = pooled.forward_inference_early_exit(&seq, 1, &mut gpu);
    let qe = plain.forward_inference_early_exit(&seq, 1, &mut gpu);
    let ediff = rel_diff(&pe, &qe);
    println!("RESULT pool_pieces validate_rows={} validate_rel_diff={vdiff:.3e} early_exit_rel_diff={ediff:.3e}", pv.len());
    assert!(vdiff < 1e-3, "validate in pieces differs: rel diff {vdiff:.3e}");
    assert!(ediff < 1e-3, "early exit in pieces differs: rel diff {ediff:.3e}");
    assert_eq!(pooled.infer_bufs_state(), Some((cap, TensorBacking::Pooled)));
    assert_eq!(used_after_init, need, "pool use {used_after_init} != estimate_bytes {need}");
    assert_eq!(pool.used(), need);
}
