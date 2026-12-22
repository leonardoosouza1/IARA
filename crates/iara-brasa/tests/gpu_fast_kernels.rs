//! Faster kernels against the ones they replace (bit for bit) and against a CPU reference.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_fast_kernels -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use iara_brasa::model::SimpleRng;
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;

const BATCH: &str = "brasa_batch";
const DECODE: &str = "brasa_decode";

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }

fn random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = SimpleRng::new(seed);
    (0..n).map(|_| (r.next_f64() as f32 * 2.0 - 1.0) * scale).collect()
}

fn up(v: &[f32], gpu: &GpuContext) -> GpuPtr {
    let p = gpu.alloc_f32(v.len().max(1)).unwrap();
    unsafe { gpu.copy_h2d(v, p).unwrap() };
    p
}

fn down(p: GpuPtr, n: usize, gpu: &GpuContext) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    unsafe { gpu.copy_d2h(p, &mut v).unwrap() };
    v
}

fn launch(gpu: &mut GpuContext, module: &'static str, name: &'static str, blocks: usize, threads: usize, lds: usize, a: &mut Args) {
    unsafe { gpu.launch_module_kernel(module, name, blocks as u32, threads as u32, lds as u32, a) }.unwrap_or_else(|e| panic!("{name}: {e}"));
    gpu.synchronize().unwrap();
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) }

/// IEEE half to f32 (normal, subnormal, zero, infinity).
fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if s == 1 { -v } else { v }
}

/// `bb_rmsnorm_bwd_reg` equals `bb_rmsnorm_bwd` bit for bit (every output), and the F32
/// run equals a CPU float64 reference within rounding.
#[test]
fn rmsnorm_backward_in_registers_equals_the_lds_kernel() {
    let mut gpu = ctx();
    let wave = gpu.wave_size() as usize;
    for (fmt, old, new) in [("f32", "bb_rmsnorm_bwd_f32", "bb_rmsnorm_bwd_reg_f32"), ("f16", "bb_rmsnorm_bwd_f16", "bb_rmsnorm_bwd_reg_f16")] {
        for d in [64usize, 256, 1024] {
            if d > 32 * wave { continue; }
            for (acc, with_dx_parts, with_dxh) in [(0, false, false), (1, true, true), (0, true, false), (1, false, true)] {
                let rows = 1000usize;
                let chunk = 8usize;
                let nb = rows.div_ceil(chunk);
                let dy32 = random(rows * d, 1, 1.0);
                let x = random(rows * d, 2, 2.0);
                let g = random(d, 3, 1.5);
                let rstd: Vec<f32> = random(rows, 4, 1.0).iter().map(|v| 0.5 + v.abs()).collect();
                let dx0 = random(rows * d, 5, 0.3);
                // dy in the run's format (fp16 through bb_narrow_f16).
                let dy_f = up(&dy32, &gpu);
                let dy = if fmt == "f32" { dy_f } else {
                    let h = gpu.alloc_f32(rows * d / 2).unwrap();
                    let mut a = Args::new().ptr(dy_f.0).ptr(h.0).dim(rows * d);
                    launch(&mut gpu, BATCH, "bb_narrow_f16", (rows * d).div_ceil(1024), 256, 0, &mut a);
                    h
                };
                let half = fmt == "f16";
                let elems_dxh = if half { rows * d / 2 } else { rows * d };
                let mut outs: Vec<Vec<Vec<f32>>> = Vec::new();
                for (name, lds) in [(old, 2 * d * 4), (new, 0)] {
                    let (xp, gp, rp, dxp) = (up(&x, &gpu), up(&g, &gpu), up(&rstd, &gpu), up(&dx0, &gpu));
                    let part = gpu.alloc_f32(nb * d).unwrap();
                    let part_dx = if with_dx_parts { gpu.alloc_f32(nb * d).unwrap() } else { GpuPtr::null() };
                    let dxh = if with_dxh { gpu.alloc_f32(elems_dxh).unwrap() } else { GpuPtr::null() };
                    let mut a = Args::new().ptr(dy.0).ptr(xp.0).ptr(gp.0).ptr(rp.0).ptr(dxp.0).ptr(part.0).ptr(part_dx.0).ptr(dxh.0)
                        .dim(rows).dim(d).dim(chunk).i32(acc);
                    launch(&mut gpu, BATCH, name, nb, wave, lds, &mut a);
                    let mut o = vec![down(dxp, rows * d, &gpu), down(part, nb * d, &gpu)];
                    if with_dx_parts { o.push(down(part_dx, nb * d, &gpu)); }
                    if with_dxh { o.push(down(dxh, elems_dxh, &gpu)); }
                    outs.push(o);
                }
                let same = outs[0].iter().zip(&outs[1]).all(|(a, b)| bits_equal(a, b));
                println!("{fmt} D {d} acc {acc} dx-parts {with_dx_parts} dxh {with_dxh}: register kernel == LDS kernel: {same}");
                assert!(same, "{fmt} D {d} acc {acc}");
                if fmt == "f32" {
                    // CPU float64: dx = rs * (dy*g - xh * mean(dy*g*xh)) (+ dx0), part = column sums of dy*xh per chunk.
                    let (mut worst, mut scale) = (0.0f64, 0.0f64);
                    let mut part = vec![0.0f64; nb * d];
                    for r in 0..rows {
                        let rs = rstd[r] as f64;
                        let m2: f64 = (0..d).map(|c| dy32[r * d + c] as f64 * g[c] as f64 * x[r * d + c] as f64 * rs).sum::<f64>() / d as f64;
                        for c in 0..d {
                            let xh = x[r * d + c] as f64 * rs;
                            let mut v = rs * (dy32[r * d + c] as f64 * g[c] as f64 - xh * m2);
                            if acc == 1 { v += dx0[r * d + c] as f64; }
                            worst = worst.max((v - outs[1][0][r * d + c] as f64).abs());
                            scale = scale.max(v.abs());
                            part[(r / chunk) * d + c] += dy32[r * d + c] as f64 * xh;
                        }
                    }
                    let pw = part.iter().zip(&outs[1][1]).map(|(a, &b)| (a - b as f64).abs()).fold(0.0, f64::max);
                    let ps = part.iter().fold(0.0f64, |s, v| s.max(v.abs()));
                    println!("    CPU float64: dx {:.1e}, gain parts {:.1e} (relative)", worst / scale, pw / ps);
                    assert!(worst / scale < 1e-5 && pw / ps < 1e-5);
                }
            }
        }
    }
}

/// The opt-in AdamW kernels (`bb_flat_adamw4`, `bb_flat_adamw1`, both through
/// `bb_adamw_one`) equal each other bit for bit on every target (n not a multiple of 4),
/// and the CPU formula within rounding. Against the default `bb_flat_adamw` (origin/main,
/// contraction left to the compiler) the equality depends on the compiler: it is
/// asserted on gfx1030, where the ISA computes the same roundings, and printed elsewhere.
#[test]
fn adamw_with_wide_accesses_equals_the_scalar_kernel() {
    let mut gpu = ctx();
    for n in [1_000_003usize, 1_000_000, 37] {
        let (p, g, m) = (random(n, 10, 0.5), random(n, 11, 0.01), random(n, 12, 0.001));
        let v: Vec<f32> = random(n, 13, 1e-5).iter().map(|x| x.abs()).collect();
        let (b1, b2, eps) = (0.9f32, 0.95f32, 1e-8f32);
        // [norm, clip, factor, step_size, sqrt(bc2), decay, active, loss scale]
        let opt = [3.0f32, 0.7, 0.125, 1e-3 / (1.0 - 0.9f32.powi(7)), (1.0 - 0.95f32.powi(7)).sqrt(), 1.0 - 1e-3 * 0.1, 1.0, 1.0];
        let mut outs = Vec::new();
        for (name, blocks) in [("bb_flat_adamw", n.div_ceil(256 * 16)), ("bb_flat_adamw4", n.div_ceil(4).div_ceil(256 * 4)),
                               ("bb_flat_adamw1", n.div_ceil(256 * 16))] {
            let (pp, gp, mp, vp, op) = (up(&p, &gpu), up(&g, &gpu), up(&m, &gpu), up(&v, &gpu), up(&opt, &gpu));
            let mut a = Args::new().ptr(pp.0).ptr(gp.0).ptr(mp.0).ptr(vp.0).ptr(op.0).dim(n).f32(b1).f32(b2).f32(eps);
            launch(&mut gpu, BATCH, name, blocks, 256, 0, &mut a);
            outs.push([down(pp, n, &gpu), down(mp, n, &gpu), down(vp, n, &gpu)]);
        }
        let opt_in_same = (0..3).all(|k| bits_equal(&outs[1][k], &outs[2][k]));
        let default_same = (0..3).all(|k| bits_equal(&outs[0][k], &outs[1][k]));
        let mut worst = 0.0f64;
        for i in 0..n {
            let gi = g[i] as f64 * opt[2] as f64 * opt[1] as f64;
            let mi = b1 as f64 * m[i] as f64 + (1.0 - b1 as f64) * gi;
            let vi = b2 as f64 * v[i] as f64 + (1.0 - b2 as f64) * gi * gi;
            let pi = p[i] as f64 * opt[5] as f64 - opt[3] as f64 * mi / (vi.sqrt() / opt[4] as f64 + eps as f64);
            worst = worst.max((pi - outs[1][0][i] as f64).abs() / pi.abs().max(1e-3));
        }
        println!("AdamW over {n} ({}): wide == opt-in scalar: {opt_in_same}; opt-in == default kernel: {default_same}; \
            CPU float64 largest relative difference of p {worst:.1e}", iara_kernels::GPU_ARCH);
        assert!(opt_in_same && worst < 1e-5, "n {n}");
        if iara_kernels::GPU_ARCH == "gfx1030" { assert!(default_same, "n {n}: opt-in AdamW differs from the default kernel on gfx1030"); }
    }
}

/// fp16-weight products (`bd_hgemv_*`, `bd_hglu_*`) against a CPU float64 product of
/// the same fp16 weights, and the copies against the F32 weights.
#[test]
fn half_weight_products_equal_the_cpu() {
    let mut gpu = ctx();
    let (m_rows, k) = (300usize, 1032usize);
    for (nb, gemv, glu) in [(1usize, "bd_hgemv_1", "bd_hglu_1"), (4, "bd_hgemv_4", "bd_hglu_4"), (8, "bd_hgemv_8", "bd_hglu_8")] {
        let w = random(2 * m_rows * k, 20 + nb as u64, 0.05);
        let x = random(nb * k, 30 + nb as u64, 1.0);
        let wp = up(&w, &gpu);
        let wh = gpu.alloc_f32(w.len() / 2).unwrap();
        let mut a = Args::new().ptr(wp.0).ptr(wh.0).dim(w.len());
        launch(&mut gpu, DECODE, "bd_to_half", w.len().div_ceil(256), 256, 0, &mut a);
        let halves: Vec<f32> = down(wh, w.len() / 2, &gpu);
        let wq: Vec<f32> = halves.iter().flat_map(|f| { let b = f.to_bits(); [f16_to_f32(b as u16), f16_to_f32((b >> 16) as u16)] }).collect();
        let rounding = w.iter().zip(&wq).map(|(a, b)| ((a - b).abs() / a.abs().max(1e-4)) as f64).fold(0.0, f64::max);
        // Every slot on (ctl: 32 ints per slot, [3] = level 0 on).
        let mut ctl = vec![0i32; 8 * 32];
        for s in 0..8 { ctl[s * 32 + 3] = 1; }
        let cp = gpu.alloc_i32(ctl.len()).unwrap();
        unsafe { gpu.copy_h2d_i32(&ctl, cp).unwrap() };
        let xp = up(&x, &gpu);
        let wave = gpu.wave_size() as usize;
        let mut worst = 0.0f64;
        for (name, glu_on) in [(gemv, false), (glu, true)] {
            let y = gpu.alloc_f32(nb * m_rows).unwrap();
            let mut a = Args::new().ptr(cp.0).dim(0).ptr(xp.0).ptr(wh.0).ptr(y.0).dim(m_rows).dim(k).i32(0);
            launch(&mut gpu, DECODE, name, m_rows.div_ceil(256 / wave), 256, 0, &mut a);
            let got = down(y, nb * m_rows, &gpu);
            let dot = |row: usize, b: usize| (0..k).map(|c| wq[row * k + c] as f64 * x[b * k + c] as f64).sum::<f64>();
            for b in 0..nb {
                for r in 0..m_rows {
                    let want = if glu_on { let (gt, u) = (dot(r, b), dot(r + m_rows, b)); gt / (1.0 + (-gt).exp()) * u } else { dot(r, b) };
                    worst = worst.max((want - got[b * m_rows + r] as f64).abs());
                }
            }
        }
        println!("{nb} slots: fp16 copy rounding {rounding:.1e} (bound 4.9e-4), products against CPU float64: {worst:.1e}");
        assert!(rounding <= 4.9e-4 && worst < 1e-4);
    }
}
