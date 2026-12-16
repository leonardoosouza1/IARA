//! The generation path against the reference forward.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_generate -- --test-threads=1`
#![cfg(feature = "gpu-tests")]

use iara_brasa::generate::Generator;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;

fn check(cfg: BrasaConfig, lengths: &[usize]) {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut m = BrasaModel::new(cfg);
    m.init_weights(7, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    let max_seq = m.config.max_seq_len;
    let text: Vec<u8> = (0..2 * max_seq).map(|i| (i * i % 251) as u8).collect();
    let mut generator = Generator::new(&mut m, &mut gpu);
    let buffers = m.batch_generation();
    for &len in lengths {
        let got = generator.next_logits(&mut m, &text[..len], &mut gpu).to_vec();
        let context = &text[len.saturating_sub(max_seq)..len];
        let all = m.forward_gpu(context, &mut gpu);
        let want = &all[all.len() - 256..];
        let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
        assert!(scale > 0.0 && worst <= 1e-4 * scale.max(1.0), "length {len}: worst difference {worst} (scale {scale})");
    }
    assert_eq!(m.batch_generation(), buffers, "generation reallocated its buffers");
    generator.free(&mut m, &mut gpu);
}

#[test]
fn logits_match_the_reference_forward() {
    let medium = BrasaConfig::medium();
    let max = medium.max_seq_len;
    check(medium, &[1, 2, 29, 127, 128, 129, 300, max - 1, max, max + 1, 2 * max]);
}

/// A configuration the batched forward does not support uses the other path.
#[test]
fn logits_match_without_the_batched_forward() {
    let mut cfg = BrasaConfig::tiny();
    cfg.n_heads = cfg.d_model / 4; // heads of 4 values
    cfg.n_kv_heads = cfg.n_heads;
    assert!(!iara_brasa::batched::batched_supported(&cfg));
    let max = cfg.max_seq_len;
    check(cfg, &[max, 1, 29, 100]);
}

/// 16-bit logits are widened on the host (they used to be refused).
#[test]
fn sixteen_bit_logits_are_close_to_f32() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let text: Vec<u8> = (0..64u32).map(|i| (i * 7 % 96 + 32) as u8).collect();
    let mut rows = Vec::new();
    for prec in [iara_brasa::precision::Precision::F32, iara_brasa::precision::Precision::Fp16] {
        let mut m = BrasaModel::new(BrasaConfig::tiny());
        m.init_weights(3, &mut gpu);
        m.init_rope_cache(10000.0, &mut gpu);
        m.precision = prec;
        let mut g = Generator::new(&mut m, &mut gpu);
        rows.push(g.next_logits(&mut m, &text, &mut gpu).to_vec());
        g.free(&mut m, &mut gpu);
    }
    let gap = rows[0].iter().zip(&rows[1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("largest F32 - fp16 logit gap {gap:.5}");
    assert!(gap < 0.05, "{gap}");
}
