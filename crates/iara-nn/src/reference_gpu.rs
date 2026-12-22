//! GPU layers of this crate against the f64 `reference` module (the CPU oracle
//! that, before this file, only checked itself by finite differences).
//!
//! Tolerances are derived, not tuned. For a matrix product the classic bound
//! `|fl(x.w) - x.w| <= gamma_K * sum_k |x_k| |w_k|`, `gamma_K = K u / (1 - K u)`,
//! `u = 2^-24`, holds for every summation order (the GPU's included); every other
//! check adds the per-element roundings of the operations on its path, named next
//! to it. Inputs are f32 values, so the reference sees exactly what the GPU sees.
//!
//! Run: `cargo test -p iara-nn --features gpu-tests --release --lib reference_gpu -- --test-threads 1`

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, Tensor};

use crate::reference::{self as r, Mat};
use crate::{Attention, LayerNorm, Linear, RmsNorm, SwigluMlp};

const U: f64 = 1.0 / 16_777_216.0;

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }

fn gamma(k: usize) -> f64 { let x = k as f64 * U; x / (1.0 - x) }

/// Random f32-representable values.
fn rand(rng: &mut r::Rng, n: usize, scale: f64) -> Vec<f32> { (0..n).map(|_| rng.uniform(-scale, scale) as f32).collect() }

fn dev(data: &[f32], shape: &[usize]) -> Tensor { Tensor::from_host_f32(data, shape).unwrap() }

fn zeros(shape: &[usize]) -> Tensor { Tensor::zeros(shape, DType::F32).unwrap() }

fn host(t: &Tensor) -> Vec<f64> { t.to_host_f32().unwrap().iter().map(|v| *v as f64).collect() }

fn mat(rows: usize, cols: usize, v: &[f32]) -> Mat { Mat::from_f32(rows, cols, v) }

/// `|A| |B|^T` (A [n, k], B [m, k]): the scale of each product's rounding error.
fn abs_nt(a: &Mat, b: &Mat) -> Vec<f64> {
    let mut o = vec![0.0; a.rows * b.rows];
    for i in 0..a.rows { for j in 0..b.rows { o[i * b.rows + j] = (0..a.cols).map(|q| (a.at(i, q) * b.at(j, q)).abs()).sum(); } }
    o
}

/// Every `|got - want| <= bound`; returns the largest ratio.
fn within(what: &str, got: &[f64], want: &[f64], bound: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0.0f64;
    for i in 0..got.len() {
        let d = (got[i] - want[i]).abs();
        assert!(d <= bound[i] + 1e-30, "{what}[{i}]: got {} want {} bound {:.3e}", got[i], want[i], bound[i]);
        if bound[i] > 0.0 { worst = worst.max(d / bound[i]); }
    }
    println!("{what:<28} worst |difference| / bound {worst:.3}");
    worst
}

/// Relative L2 check for chained layers: ||got - want|| <= c u ||want||.
fn rel_l2(what: &str, got: &[f64], want: &[f64], c: f64) {
    let d = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
    let n = want.iter().map(|b| b * b).sum::<f64>().sqrt();
    let e = d / n.max(1e-300);
    println!("{what:<28} relative L2 {e:.3e} tolerance {:.3e}", c * U);
    assert!(e <= c * U, "{what}: {e:.3e} > {:.3e}", c * U);
}

/// Linear forward (GEMV for one row, GEMM + bias otherwise) and backward (dW, db, dx).
#[test]
fn linear_matches_reference() {
    let mut gpu = ctx();
    let mut rng = r::Rng::new(1);
    for (n, k, m) in [(1usize, 96usize, 40usize), (7, 64, 48), (33, 130, 17)] {
        let mut lin = Linear::new("t", k, m, true, DType::F32);
        let (w, b, x, dy) = (rand(&mut rng, m * k, 0.5), rand(&mut rng, m, 0.5), rand(&mut rng, n * k, 1.0), rand(&mut rng, n * m, 1.0));
        lin.weight.weight_mut().upload_f32(&w).unwrap();
        lin.bias.as_mut().unwrap().weight_mut().upload_f32(&b).unwrap();
        let (xt, yt, dyt, dxt) = (dev(&x, &[n, k]), zeros(&[n, m]), dev(&dy, &[n, m]), zeros(&[n, k]));
        lin.forward(&mut gpu, xt.view(), yt.view());
        lin.backward(&mut gpu, xt.view(), dyt.view(), Some(dxt.view()));
        gpu.synchronize().unwrap();
        let (xm, wm, dym) = (mat(n, k, &x), mat(m, k, &w), mat(n, m, &dy));
        let bd: Vec<f64> = b.iter().map(|v| *v as f64).collect();
        let want = r::linear_fwd(&xm, &wm, &bd);
        // + 1 rounding for the bias add.
        let scale: Vec<f64> = abs_nt(&xm, &wm).iter().zip(&want.data).map(|(s, y)| gamma(k + 1) * (s + y.abs())).collect();
        within(&format!("linear fwd {n}x{k}->{m}"), &host(&yt), &want.data, &scale);
        let (dx, dw, db) = r::linear_bwd(&xm, &wm, &dym);
        // dW = dy^T x: K = n; dx = dy W: K = m; db: n terms.
        within(&format!("linear dW {n}x{k}->{m}"), &host(lin.weight.grad()), &dw.data, &abs_nt(&dym.transpose(), &xm.transpose()).iter().map(|s| gamma(n) * s).collect::<Vec<_>>());
        within(&format!("linear dx {n}x{k}->{m}"), &host(&dxt), &dx.data, &abs_nt(&dym, &wm.transpose()).iter().map(|s| gamma(m) * s).collect::<Vec<_>>());
        let dbs: Vec<f64> = (0..m).map(|j| gamma(n) * (0..n).map(|i| dym.at(i, j).abs()).sum::<f64>()).collect();
        within(&format!("linear db {n}x{k}->{m}"), &host(lin.bias.as_ref().unwrap().grad()), &db.data, &dbs);
    }
}

/// RMSNorm and LayerNorm forward and backward. Error budget per element: the
/// row statistics sum `d` terms (gamma_d), the inverse square root and the
/// products add 4 roundings; the backward's row dot products add another gamma_d.
#[test]
fn norms_match_reference() {
    let mut gpu = ctx();
    let mut rng = r::Rng::new(2);
    let eps = 1e-6f32;
    for (n, d) in [(5usize, 64usize), (3, 200)] {
        let (x, g, b, dy) = (rand(&mut rng, n * d, 2.0), rand(&mut rng, d, 1.5), rand(&mut rng, d, 0.5), rand(&mut rng, n * d, 1.0));
        let (xm, dym) = (mat(n, d, &x), mat(n, d, &dy));
        let gd: Vec<f64> = g.iter().map(|v| *v as f64).collect();
        let bd: Vec<f64> = b.iter().map(|v| *v as f64).collect();
        let c = gamma(2 * d + 8);
        // RMSNorm
        let mut rn = RmsNorm::new("r", d, eps, DType::F32);
        rn.weight.weight_mut().upload_f32(&g).unwrap();
        let (xt, yt, rs, dyt, dxt) = (dev(&x, &[n, d]), zeros(&[n, d]), zeros(&[n]), dev(&dy, &[n, d]), zeros(&[n, d]));
        rn.forward(&mut gpu, xt.view(), yt.view(), rs.view());
        rn.backward(&mut gpu, dyt.view(), xt.view(), rs.view(), dxt.view());
        gpu.synchronize().unwrap();
        let (y, rstd) = r::rmsnorm_fwd(&xm, &gd, eps as f64);
        within(&format!("rmsnorm fwd {n}x{d}"), &host(&yt), &y.data, &y.data.iter().map(|v| c * v.abs()).collect::<Vec<_>>());
        let (dx, dg) = r::rmsnorm_bwd(&dym, &xm, &rstd, &gd);
        // dx = rstd (g dy - x rstd^2 mean(g dy x)): scale = rstd (|g dy| + |x| rstd^2 mean|g dy x|).
        let sx: Vec<f64> = (0..n * d).map(|i| {
            let row = i / d;
            let s: f64 = (0..d).map(|j| (gd[j] * dym.at(row, j) * xm.at(row, j)).abs()).sum::<f64>() / d as f64;
            c * rstd[row] * ((gd[i % d] * dym.data[i]).abs() + xm.data[i].abs() * rstd[row] * rstd[row] * s)
        }).collect();
        within(&format!("rmsnorm dx {n}x{d}"), &host(&dxt), &dx.data, &sx);
        let sg: Vec<f64> = (0..d).map(|j| gamma(n + 2 * d + 8) * (0..n).map(|i| (dym.at(i, j) * xm.at(i, j) * rstd[i]).abs()).sum::<f64>()).collect();
        within(&format!("rmsnorm dgain {n}x{d}"), &host(rn.weight.grad()), &dg, &sg);
        // LayerNorm
        let mut ln = LayerNorm::new("l", d, eps, DType::F32);
        ln.weight.weight_mut().upload_f32(&g).unwrap();
        ln.bias.weight_mut().upload_f32(&b).unwrap();
        let (yt, mt, rs, dxt) = (zeros(&[n, d]), zeros(&[n]), zeros(&[n]), zeros(&[n, d]));
        ln.forward(&mut gpu, xt.view(), yt.view(), mt.view(), rs.view());
        ln.backward(&mut gpu, dyt.view(), xt.view(), mt.view(), rs.view(), dxt.view());
        gpu.synchronize().unwrap();
        let (y, mean, rstd) = r::layernorm_fwd(&xm, &gd, &bd, eps as f64);
        // The centred value x - mean carries the error of the mean (gamma_d |x|max).
        let sy: Vec<f64> = (0..n * d).map(|i| {
            let row = i / d;
            let xmax = (0..d).map(|j| xm.at(row, j).abs()).fold(0.0, f64::max);
            c * ((gd[i % d] * rstd[row]).abs() * (xm.data[i] - mean[row]).abs().max(xmax) + bd[i % d].abs())
        }).collect();
        within(&format!("layernorm fwd {n}x{d}"), &host(&yt), &y.data, &sy);
        let (dx, dg, db) = r::layernorm_bwd(&dym, &xm, &mean, &rstd, &gd);
        let sx: Vec<f64> = (0..n * d).map(|i| {
            let row = i / d;
            let xmax = (0..d).map(|j| xm.at(row, j).abs()).fold(0.0, f64::max) * rstd[row];
            let s: f64 = (0..d).map(|j| (gd[j] * dym.at(row, j)).abs()).sum::<f64>() / d as f64;
            c * rstd[row] * ((gd[i % d] * dym.data[i]).abs() + s * (1.0 + 2.0 * xmax))
        }).collect();
        within(&format!("layernorm dx {n}x{d}"), &host(&dxt), &dx.data, &sx);
        let sg: Vec<f64> = (0..d).map(|j| gamma(n + 2 * d + 8) * (0..n).map(|i| {
            let xmax = (0..d).map(|q| xm.at(i, q).abs()).fold(0.0, f64::max);
            (dym.at(i, j) * rstd[i]).abs() * (xm.at(i, j) - mean[i]).abs().max(xmax)
        }).sum::<f64>()).collect();
        within(&format!("layernorm dgain {n}x{d}"), &host(ln.weight.grad()), &dg, &sg);
        let sb: Vec<f64> = (0..d).map(|j| gamma(n) * (0..n).map(|i| dym.at(i, j).abs()).sum::<f64>()).collect();
        within(&format!("layernorm dbias {n}x{d}"), &host(ln.bias.grad()), &db, &sb);
    }
}

/// SwiGLU MLP forward and backward (three chained products): relative L2 within
/// `(d + ff + 8) u` forward and twice that plus the batch rows backward.
#[test]
fn swiglu_mlp_matches_reference() {
    let mut gpu = ctx();
    let mut rng = r::Rng::new(3);
    let (n, d, ff) = (9usize, 48usize, 80usize);
    let mlp = SwigluMlp::new("m", d, ff, false, DType::F32);
    let (wg, wu, wd) = (rand(&mut rng, ff * d, 0.3), rand(&mut rng, ff * d, 0.3), rand(&mut rng, d * ff, 0.3));
    let mut mlp = mlp;
    mlp.gate_proj.weight.weight_mut().upload_f32(&wg).unwrap();
    mlp.up_proj.weight.weight_mut().upload_f32(&wu).unwrap();
    mlp.down_proj.weight.weight_mut().upload_f32(&wd).unwrap();
    let (x, dy) = (rand(&mut rng, n * d, 1.0), rand(&mut rng, n * d, 1.0));
    let (xt, dyt) = (dev(&x, &[n, d]), dev(&dy, &[n, d]));
    let (gate, up, hid, pre, out) = (zeros(&[n, ff]), zeros(&[n, ff]), zeros(&[n, ff]), zeros(&[n, ff]), zeros(&[n, d]));
    let (dx, dgate, dup, dhid) = (zeros(&[n, d]), zeros(&[n, ff]), zeros(&[n, ff]), zeros(&[n, ff]));
    mlp.forward(&mut gpu, xt.view(), gate.view(), up.view(), hid.view(), pre.view(), out.view());
    mlp.backward(&mut gpu, xt.view(), pre.view(), up.view(), hid.view(), dyt.view(), dx.view(), dgate.view(), dup.view(), dhid.view());
    gpu.synchronize().unwrap();
    let (xm, wgm, wum, wdm, dym) = (mat(n, d, &x), mat(ff, d, &wg), mat(ff, d, &wu), mat(d, ff, &wd), mat(n, d, &dy));
    let (o, g, u, _) = r::swiglu_mlp_fwd(&xm, &wgm, &wum, &wdm);
    let c = (d + ff + 8) as f64;
    rel_l2("swiglu mlp fwd", &host(&out), &o.data, c);
    let (rdx, rdg, rdu, rdd) = r::swiglu_mlp_bwd(&dym, &xm, &wgm, &wum, &wdm, &g, &u);
    let cb = 2.0 * c + n as f64;
    rel_l2("swiglu mlp dx", &host(&dx), &rdx.data, cb);
    rel_l2("swiglu mlp dW gate", &host(mlp.gate_proj.weight.grad()), &rdg.data, cb);
    rel_l2("swiglu mlp dW up", &host(mlp.up_proj.weight.grad()), &rdu.data, cb);
    rel_l2("swiglu mlp dW down", &host(mlp.down_proj.weight.grad()), &rdd.data, cb);
}

/// GQA attention forward and backward (`backward_with_rope` with no rotation)
/// against `gqa_fwd` / `gqa_bwd`; the forward always rotates, so it reads
/// identity tables (cos 1, sin 0). Relative L2 within `(2 d + 2 T + dh + 8) u`
/// forward, twice that plus the rows backward.
#[test]
fn gqa_attention_matches_reference() {
    let mut gpu = ctx();
    let mut rng = r::Rng::new(4);
    for (b, t, d, h, kv) in [(2usize, 12usize, 32usize, 4usize, 2usize), (1, 20, 48, 6, 6)] {
        let dh = d / h;
        let n = b * t;
        let mut at = Attention::new("a", d, h, kv, false, DType::F32);
        let (wq, wk, wv, wo) = (rand(&mut rng, d * d, 0.4), rand(&mut rng, kv * dh * d, 0.4), rand(&mut rng, kv * dh * d, 0.4), rand(&mut rng, d * d, 0.4));
        at.q_proj.weight.weight_mut().upload_f32(&wq).unwrap();
        at.k_proj.weight.weight_mut().upload_f32(&wk).unwrap();
        at.v_proj.weight.weight_mut().upload_f32(&wv).unwrap();
        at.out_proj.weight.weight_mut().upload_f32(&wo).unwrap();
        let (x, dy) = (rand(&mut rng, n * d, 1.0), rand(&mut rng, n * d, 1.0));
        let (xt, dyt) = (dev(&x, &[n, d]), dev(&dy, &[n, d]));
        let kvd = kv * dh;
        let (q, k, v, ke, ve, ab, sc, out) = (zeros(&[n, d]), zeros(&[n, kvd]), zeros(&[n, kvd]), zeros(&[n, d]), zeros(&[n, d]), zeros(&[n, d]), zeros(&[b * h * t, t]), zeros(&[n, d]));
        let cos = dev(&vec![1.0f32; t * dh], &[t, dh]);
        let sin = zeros(&[t, dh]);
        let p = |x: &Tensor| GpuPtr(x.ptr() as *mut std::ffi::c_void);
        at.forward(xt.view(), q.view(), k.view(), v.view(), ke.view(), ve.view(), ab.view(), sc.view(), out.view(), b, t, p(&cos), p(&sin), &mut gpu);
        let (dx, dq, dke, dve, da, ds, dkr, dvr) = (zeros(&[n, d]), zeros(&[n, d]), zeros(&[n, d]), zeros(&[n, d]), zeros(&[n, d]), zeros(&[b * h * t, t]), zeros(&[n, kvd]), zeros(&[n, kvd]));
        at.backward_with_rope(xt.view(), q.view(), ke.view(), ve.view(), sc.view(), ab.view(), dyt.view(), dx.view(), dq.view(), dke.view(), dve.view(), da.view(), ds.view(), dkr.view(), dvr.view(), b, t, None, &mut gpu);
        gpu.synchronize().unwrap();
        let (xm, wqm, wkm, wvm, wom, dym) = (mat(n, d, &x), mat(d, d, &wq), mat(kvd, d, &wk), mat(kvd, d, &wv), mat(d, d, &wo), mat(n, d, &dy));
        let (o, qq, kk, vv, attns) = r::gqa_fwd(&xm, &wqm, &wkm, &wvm, &wom, b, t, h, kv);
        let c = (2 * d + 2 * t + dh + 8) as f64;
        rel_l2(&format!("gqa fwd {h}/{kv}"), &host(&out), &o.data, c);
        let (rdx, rdq, rdk, rdv, rdo) = r::gqa_bwd(&dym, &xm, &wqm, &wkm, &wvm, &wom, &qq, &kk, &vv, &attns, b, t, h, kv);
        let cb = 2.0 * c + n as f64;
        rel_l2(&format!("gqa dx {h}/{kv}"), &host(&dx), &rdx.data, cb);
        rel_l2(&format!("gqa dWq {h}/{kv}"), &host(at.q_proj.weight.grad()), &rdq.data, cb);
        rel_l2(&format!("gqa dWk {h}/{kv}"), &host(at.k_proj.weight.grad()), &rdk.data, cb);
        rel_l2(&format!("gqa dWv {h}/{kv}"), &host(at.v_proj.weight.grad()), &rdv.data, cb);
        rel_l2(&format!("gqa dWo {h}/{kv}"), &host(at.out_proj.weight.grad()), &rdo.data, cb);
    }
}

/// `adam_step_f32` against `adam_step` over three steps (device step counter
/// from `adam_tick_f32`): each element within `24 u` relative of the parameter
/// plus `24 u` of the step size (about 8 roundings per step, three steps).
#[test]
fn adam_kernel_matches_reference() {
    let mut gpu = ctx();
    let mut rng = r::Rng::new(5);
    let n = 1000;
    let h = r::AdamHyper { lr: 1e-2f32 as f64, b1: 0.9f32 as f64, b2: 0.999f32 as f64, eps: 1e-8f32 as f64, wd: 0.1f32 as f64 };
    let p0 = rand(&mut rng, n, 1.0);
    let (pt, mt, vt, st) = (dev(&p0, &[n]), zeros(&[n]), zeros(&[n]), zeros(&[1]));
    let (mut p, mut m, mut v) = (p0.iter().map(|x| *x as f64).collect::<Vec<_>>(), vec![0.0; n], vec![0.0; n]);
    let ptr = |x: &Tensor| GpuPtr(x.ptr() as *mut std::ffi::c_void);
    let mut sum_step = 0.0;
    for s in 1..=3u32 {
        let g = rand(&mut rng, n, 1.0);
        let gt = dev(&g, &[n]);
        unsafe {
            gpu.adam_tick(ptr(&st)).unwrap();
            gpu.adam_step(ptr(&pt), ptr(&gt), ptr(&mt), ptr(&vt), ptr(&st), n, h.lr as f32, h.b1 as f32, h.b2 as f32, h.eps as f32, h.wd as f32).unwrap();
        }
        let gd: Vec<f64> = g.iter().map(|x| *x as f64).collect();
        r::adam_step(&mut p, &gd, &mut m, &mut v, s, h);
        sum_step += h.lr / (1.0 - h.b1.powi(s as i32)) * (s as f64).sqrt();
    }
    gpu.synchronize().unwrap();
    let bound: Vec<f64> = p.iter().map(|x| 24.0 * U * (x.abs() + sum_step)).collect();
    within("adam 3 steps", &host(&pt), &p, &bound);
}

/// SiLU and SwiGLU element kernels: about 6 roundings each (exp, add, divide,
/// products), so every element within `16 u` of its scale.
#[test]
fn silu_and_swiglu_kernels_match_reference() {
    use crate::activation::{silu_backward, silu_forward, swiglu_backward, swiglu_forward};
    let mut gpu = ctx();
    let mut rng = r::Rng::new(6);
    let n = 4099;
    let (x, u, dy) = (rand(&mut rng, n, 8.0), rand(&mut rng, n, 2.0), rand(&mut rng, n, 1.0));
    let (xt, ut, dyt) = (dev(&x, &[n]), dev(&u, &[n]), dev(&dy, &[n]));
    let (o, pre, dx, dg, du) = (zeros(&[n]), zeros(&[n]), zeros(&[n]), zeros(&[n]), zeros(&[n]));
    silu_forward(&mut gpu, xt.view(), o.view(), pre.view());
    silu_backward(&mut gpu, pre.view(), dyt.view(), dx.view());
    gpu.synchronize().unwrap();
    let xd: Vec<f64> = x.iter().map(|v| *v as f64).collect();
    let ud: Vec<f64> = u.iter().map(|v| *v as f64).collect();
    let dd: Vec<f64> = dy.iter().map(|v| *v as f64).collect();
    let want: Vec<f64> = xd.iter().map(|v| r::silu(*v)).collect();
    // |x| sigma(x) bounds the scale of every rounding of silu.
    within("silu fwd", &host(&o), &want, &xd.iter().map(|v| 16.0 * U * (v.abs() * r::sigmoid(*v) + 1e-30)).collect::<Vec<_>>());
    let want: Vec<f64> = xd.iter().zip(&dd).map(|(v, g)| g * r::silu_deriv(*v)).collect();
    let s: Vec<f64> = xd.iter().zip(&dd).map(|(v, g)| 16.0 * U * g.abs() * r::sigmoid(*v) * (1.0 + v.abs())).collect();
    within("silu bwd", &host(&dx), &want, &s);
    let (o2, pre2) = (zeros(&[n]), zeros(&[n]));
    swiglu_forward(&mut gpu, xt.view(), ut.view(), o2.view(), pre2.view());
    swiglu_backward(&mut gpu, dyt.view(), pre2.view(), ut.view(), dg.view(), du.view());
    gpu.synchronize().unwrap();
    let want = r::swiglu_fwd_vec(&xd, &ud);
    within("swiglu fwd", &host(&o2), &want, &xd.iter().zip(&ud).map(|(v, w)| 16.0 * U * (v.abs() * r::sigmoid(*v) * w.abs())).collect::<Vec<_>>());
    let (wg, wu) = r::swiglu_bwd_vec(&xd, &ud, &dd);
    within("swiglu d gate", &host(&dg), &wg, &(0..n).map(|i| 16.0 * U * (dd[i] * ud[i]).abs() * r::sigmoid(xd[i]) * (1.0 + xd[i].abs())).collect::<Vec<_>>());
    within("swiglu d up", &host(&du), &wu, &(0..n).map(|i| 16.0 * U * (dd[i] * xd[i]).abs() * r::sigmoid(xd[i])).collect::<Vec<_>>());
}

/// `softmax_ce_f32` against `softmax_ce`, with ignored targets. Loss: the row
/// max-shifted sum of V exponentials (gamma_V) plus log, within `(V + 8) u (|lse| + |z_t|)`;
/// gradients: `(V + 8) u` of `scale (p + 1)`.
#[test]
fn cross_entropy_kernel_matches_reference() {
    let mut gpu = ctx();
    let mut rng = r::Rng::new(7);
    let (n, v) = (37usize, 300usize);
    let z = rand(&mut rng, n * v, 6.0);
    let tg: Vec<i32> = (0..n).map(|i| if i % 9 == 4 { -1 } else { (rng.next_u64() % v as u64) as i32 }).collect();
    let scale = 1.0f32 / 7.0;
    let zt = dev(&z, &[n, v]);
    let tt = gpu.alloc_bytes(n * 4).unwrap();
    let bytes: Vec<u8> = tg.iter().flat_map(|t| t.to_le_bytes()).collect();
    let (lt, dt) = (zeros(&[n]), zeros(&[n, v]));
    let ptr = |x: &Tensor| GpuPtr(x.ptr() as *mut std::ffi::c_void);
    unsafe {
        gpu.copy_h2d_bytes(&bytes, tt).unwrap();
        gpu.cross_entropy_fwd(ptr(&zt), tt, ptr(&lt), ptr(&dt), n, v, scale).unwrap();
    }
    gpu.synchronize().unwrap();
    let zm = mat(n, v, &z);
    let (loss, d) = r::softmax_ce(&zm, &tg, scale as f64);
    let c = (v + 8) as f64 * U;
    let lb: Vec<f64> = (0..n).map(|i| {
        let mx = (0..v).map(|j| zm.at(i, j)).fold(f64::NEG_INFINITY, f64::max);
        let zt = if tg[i] >= 0 { zm.at(i, tg[i] as usize).abs() } else { 0.0 };
        c * (mx.abs() + 8.0 + zt) + 1e-30
    }).collect();
    within("softmax ce loss", &host(&lt), &loss, &lb);
    let p = r::softmax(&zm);
    within("softmax ce dlogits", &host(&dt), &d.data, &p.data.iter().map(|q| c * scale as f64 * (q + 1.0)).collect::<Vec<_>>());
    unsafe { gpu.free(tt).unwrap(); }
}
