//! Prompt attention grouped by KV head (`qb_attn_gqa`: K/V tiles in LDS; `qb_attn_grp`:
//! scalar loads shared by the group) against the per-head kernel (`qb_attn`, same bits
//! expected) and an f64 reference (bounded error).
//!
//! `cargo test -p iara-serve --features gpu-tests --release --test attn_gqa_gpu -- --nocapture`
#![cfg(feature = "gpu-tests")]

use iara_ckpt::{f16_to_f32, f32_to_f16};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;

const WAVE: usize = iara_kernels::WAVE_SIZE as usize;

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn upload<T: Copy>(gpu: &GpuContext, v: &[T]) -> GpuPtr {
    let n = std::mem::size_of_val(v);
    let p = gpu.alloc_bytes(n.max(4)).unwrap();
    unsafe { gpu.copy_h2d_bytes(std::slice::from_raw_parts(v.as_ptr() as *const u8, n), p).unwrap() };
    p
}

/// Returns the largest |gqa - reference|.
#[allow(clippy::too_many_arguments)]
fn case(gpu: &mut GpuContext, h: usize, kh: usize, dh: usize, pos: usize, t: usize, tpg: usize, qscale: f32) -> f64 {
    let max_seq = pos + t + 5;
    let r = h / kh;
    // f16 inputs, kept as f32 copies of the rounded values for the reference.
    let round = |v: Vec<f32>| -> (Vec<u16>, Vec<f32>) {
        let b: Vec<u16> = v.iter().map(|x| f32_to_f16(*x)).collect();
        let f = b.iter().map(|x| f16_to_f32(*x)).collect();
        (b, f)
    };
    let (qb, qf) = round(noise(h * t * dh, 11 + pos as u64).iter().map(|v| v * qscale).collect());
    let (kb, kf) = round(noise(kh * max_seq * dh, 23 + t as u64));
    let (vb, vf) = round(noise(kh * max_seq * dh, 37 + dh as u64));
    let (qd, kd, vd) = (upload(gpu, &qb), upload(gpu, &kb), upload(gpu, &vb));
    let dims = h | kh << 8 | dh << 16;
    let tiles = t.div_ceil(WAVE);
    let run = |gpu: &mut GpuContext, kernel: &'static str| -> Vec<f32> {
        let out = upload(gpu, &vec![f32::NAN; t * h * dh]);
        let f = |p: GpuPtr| p.0 as *const f32;
        unsafe {
            if kernel != "qb_attn" {
                gpu.qinfer_launch(kernel, (kh * tiles.div_ceil(tpg)) as u32, (r * tpg * WAVE) as u32, &mut Args::new()
                    .ptr(f(qd)).ptr(f(kd)).ptr(f(vd)).dim(dims).dim(max_seq).dim(pos).dim(t).dim(tpg).ptr_mut(out.0 as *mut f32)).unwrap();
            } else {
                gpu.qinfer_launch("qb_attn", (h * tiles) as u32, WAVE as u32, &mut Args::new()
                    .ptr(f(qd)).ptr(f(kd)).ptr(f(vd)).dim(dims).dim(max_seq).dim(pos).dim(t).ptr_mut(out.0 as *mut f32)).unwrap();
            }
        }
        let mut v = vec![0.0f32; t * h * dh];
        unsafe { gpu.copy_d2h(out, &mut v).unwrap() };
        unsafe { gpu.free(out).unwrap() };
        v
    };
    let old = run(gpu, "qb_attn");
    let new = run(gpu, "qb_attn_gqa");
    let grp = run(gpu, "qb_attn_grp");
    for p in [qd, kd, vd] {
        unsafe { gpu.free(p).unwrap() };
    }
    // f64 reference: causal softmax over positions 0 ..= pos + i.
    let mut worst = 0.0f64;
    for head in 0..h {
        let k0 = (head / r) * max_seq * dh;
        for i in 0..t {
            let q = &qf[(head * t + i) * dh..][..dh];
            let n = pos + i + 1;
            let sc: Vec<f64> = (0..n)
                .map(|s| q.iter().zip(&kf[k0 + s * dh..][..dh]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / (dh as f64).sqrt())
                .collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for c in 0..dh {
                let want: f64 = (0..n).map(|s| e[s] * vf[k0 + s * dh + c] as f64).sum::<f64>() / z;
                worst = worst.max((new[i * h * dh + head * dh + c] as f64 - want).abs());
            }
        }
    }
    let same = old.iter().zip(&new).all(|(a, b)| a.to_bits() == b.to_bits());
    let same_grp = old.iter().zip(&grp).all(|(a, b)| a.to_bits() == b.to_bits());
    let diff = old.iter().zip(&new).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("H {h:2} KH {kh:2} dh {dh:3} pos {pos:4} T {t:4} tpg {tpg} qscale {qscale}: bit-identical to qb_attn {same} (max diff {diff:e}), grp bit-identical {same_grp}, worst vs f64 {worst:.2e}");
    assert!(same_grp, "qb_attn_grp differs from qb_attn");
    assert!(new.iter().all(|v| v.is_finite()), "non-finite output");
    assert!(same, "qb_attn_gqa differs from qb_attn: {diff}");
    worst
}

/// The real head counts (Qwen2.5-0.5B R 7, Qwen2.5-1.5B R 6, Qwen3-4B R 4) deep in the
/// cache, with the tile counts the engine picks (`gqa_launch`, 8 / r rule) and with the
/// largest group that fits one workgroup. Run alone: `--exact gqa_real_shapes_deep_in_the_cache`.
#[test]
fn gqa_real_shapes_deep_in_the_cache() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let max_waves = iara_serve::qmodel::max_attn_waves(WAVE);
    let on = iara_serve::qmodel::WaveTuning { attn_gqa: iara_serve::AttnMode::Lds, ..Default::default() };
    let mut worst = 0.0f64;
    for (h, kh, dh, pos, t) in [(14, 2, 64, 3500, 512), (12, 2, 128, 3500, 512), (32, 8, 128, 3500, 300), (14, 2, 64, 3967, 1), (12, 2, 128, 4000, 33)] {
        let r = h / kh;
        // The geometry the engine would launch (host-side checks included).
        let g = iara_serve::qmodel::gqa_launch(on, h, kh, dh, t, pos, pos + t + 5, WAVE, usize::MAX, usize::MAX).unwrap().unwrap();
        for tpg in [g.tpg, (max_waves / r).max(1)] {
            worst = worst.max(case(&mut gpu, h, kh, dh, pos, t, tpg, 1.0));
        }
    }
    println!("worst |gqa - f64| at real shapes: {worst:.2e}");
    assert!(worst < 2e-3, "worst error {worst}");
}

#[test]
fn gqa_attention_matches_per_head_kernel_and_reference() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let mut worst = 0.0f64;
    // (H, KH, dh): Qwen3-4B, Qwen2.5-0.5B, Qwen2.5-1.5B, no GQA, one KV head for 8.
    for (h, kh, dh) in [(32, 8, 128), (14, 2, 64), (12, 2, 128), (4, 4, 64), (8, 1, 64)] {
        for (pos, t) in [(0, 1), (0, 17), (0, 100), (37, 64), (300, 129), (0, 520)] {
            let r = h / kh;
            let max_waves = iara_serve::qmodel::max_attn_waves(WAVE);
            for tpg in [1usize, (8 / r).max(1), (max_waves / r).max(1)] {
                worst = worst.max(case(&mut gpu, h, kh, dh, pos, t, tpg, 1.0));
            }
        }
    }
    // Peaked softmax (large scores): online rescaling across many tiles.
    worst = worst.max(case(&mut gpu, 32, 8, 128, 200, 300, 2, 12.0));
    println!("worst |gqa - f64| over all cases: {worst:.2e}");
    // f16 inputs are exact in the reference; the error comes from the f16 probabilities
    // (relative 2^-11 each) times values in [-1, 1].
    assert!(worst < 2e-3, "worst error {worst}");
}
