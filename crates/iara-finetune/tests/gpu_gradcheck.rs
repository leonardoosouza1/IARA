//! Gradients of the whole-batch step against central differences of an
//! independent host F64 model, for every parameter group.
//!
//! Run: `cargo test -p iara-finetune --features gpu-tests --release --test gpu_gradcheck -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

mod oracle;

use iara_finetune::arch::Arch;
use iara_finetune::model::{Batch, LoraSpec, Method, Options, Precision, QwenModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_train::Rng;
use oracle::Oracle;

struct Case {
    arch: Arch,
    b: usize,
    t: usize,
    method: Method,
    stored: usize,
    accumulate: bool,
    dynamic: bool,
    /// Elements checked per group (all when the group is smaller).
    samples: usize,
}

fn arch(d: usize, heads: usize, kv: usize, tied: bool) -> Arch {
    Arch { vocab: 61, d, ff: 2 * d, layers: 2, heads, kv, max_seq: 128, eps: 1e-6, theta: 1e4, tied }
}

fn lora(rank: usize, targets: &str) -> Method {
    Method::Lora(LoraSpec { rank, alpha: 6.0, targets: LoraSpec::parse_targets(targets).unwrap() })
}

fn dev_i32(v: &[i32], gpu: &GpuContext) -> GpuPtr {
    let p = gpu.alloc_i32(v.len()).unwrap();
    unsafe { gpu.copy_h2d_i32(v, p).unwrap(); }
    p
}

/// Matrices with the adapters added, from the trainable buffer.
fn effective(m: &QwenModel, mats: &[f64], w: &[f64]) -> Vec<f64> {
    let mut e = mats.to_vec();
    let Some(s) = m.lora() else { return e };
    let scale = s.alpha as f64 / s.rank as f64;
    for t in m.adapter_tensors() {
        let (site, r0, _) = m.arch.proj_rows(t.proj);
        let o = m.arch.site(t.layer, site).0 + r0 * t.inp;
        for i in 0..t.out {
            for r in 0..s.rank {
                let b = w[t.b + i * t.b_stride + r] * scale;
                for k in 0..t.inp { e[o + i * t.inp + k] += b * w[t.a + r * t.inp + k]; }
            }
        }
    }
    e
}

fn check(c: Case, gpu: &mut GpuContext) {
    let a = &c.arch;
    let (b, t) = (c.b, c.t);
    let opts = Options {
        method: c.method.clone(), precision: Precision::F32, batch: b, seq: t, logit_rows: 17,
        stored_layers: Some(c.stored), budget: 0.95,
    };
    let mut m = QwenModel::new(a.clone(), opts, gpu).unwrap();
    m.dynamic_weights = c.dynamic;
    let mut rng = Rng::new(11);
    // Sites keep unit-scale activations; the embedding is N(0, 0.3).
    let mut mats = vec![0.0f32; a.n_mat()];
    for x in &mut mats { *x = (rng.normal() * 0.3) as f32; }
    for l in 0..a.layers {
        for s in 0..4 {
            let (o, r, k) = a.site(l, s);
            for x in &mut mats[o..o + r * k] { *x = (rng.normal() / (k as f64).sqrt()) as f32; }
        }
    }
    let vecs: Vec<f32> = (0..a.n_vec()).map(|_| (0.8 + 0.2 * rng.normal()) as f32).collect();
    m.upload_weights(false, 0, &mats, gpu).unwrap();
    m.upload_weights(true, 0, &vecs, gpu).unwrap();
    m.init_adapters(5, gpu).unwrap();
    if m.lora().is_some() {
        // Non-zero B, so that the gradient of A is not zero.
        let mut w = m.read_trainable(gpu).unwrap();
        let rank = m.lora().unwrap().rank;
        for t in m.adapter_tensors() {
            for i in 0..t.out { for r in 0..rank { w[t.b + i * t.b_stride + r] = (rng.normal() * 0.05) as f32; } }
        }
        m.write_trainable(&w, gpu).unwrap();
    }
    let micro = if c.accumulate { 2 } else { 1 };
    let tok: Vec<i32> = (0..b * micro * (t + 3)).map(|_| (rng.next_u64() % 23) as i32).collect();
    let starts: Vec<i32> = (0..b * micro).map(|i| (i * (t + 2)) as i32).collect();
    let mask: Vec<u8> = tok.iter().map(|_| (rng.next_u64() % 4 != 0) as u8).collect();
    let (dt, ds) = (dev_i32(&tok, gpu), dev_i32(&starts, gpu));
    let dm = gpu.alloc_bytes(mask.len()).unwrap();
    unsafe { gpu.copy_h2d_bytes(&mask, dm).unwrap(); }

    // GPU gradient.
    let n = b * t;
    let mut weights = Vec::new();
    for k in 0..micro {
        let batch = Batch { tok: dt, mask: dm, starts: GpuPtr((ds.0 as usize + 4 * k * b) as *mut _), b, t };
        m.forward(&batch, k > 0, gpu);
        let mut w = vec![0.0f32; n];
        unsafe { gpu.copy_d2h(m.weights_dev(), &mut w).unwrap(); }
        for (i, w) in w.iter().enumerate() { assert_eq!(*w, mask[starts[k * b + i / t] as usize + i % t + 1] as f32, "default weight"); }
        if m.lora().is_some() || c.dynamic {
            // Token-level weights written between forward and backward.
            for x in &mut w { *x *= 0.25 + (rng.next_u64() % 8) as f32 / 4.0; }
            unsafe { gpu.copy_h2d(&w, m.weights_dev()).unwrap(); }
        }
        weights.extend(w);
        m.backward(k > 0, gpu);
    }
    let g = m.read_grads(gpu).unwrap();
    let (sl, sw) = m.read_loss(gpu);

    // Host F64 loss as a function of the trainable buffer.
    let f64s = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<_>>();
    let (hm, hv) = (f64s(&mats), f64s(&vecs));
    let o = Oracle { a, tok: &tok, starts: &starts, t };
    let mut w = f64s(&m.read_trainable(gpu).unwrap());
    let from = a.n_mat() + a.n_vec() - m.trainable_len();
    let loss = |w: &[f64]| -> f64 {
        let l = if m.lora().is_some() { o.losses(&effective(&m, &hm, w), &hv) } else {
            let mut mm = hm.clone();
            mm[from..].copy_from_slice(&w[..a.n_mat() - from]);
            o.losses(&mm, &w[a.n_mat() - from..])
        };
        l.iter().zip(&weights).map(|(l, w)| l * *w as f64).sum::<f64>() / weights.iter().map(|w| *w as f64).sum::<f64>()
    };
    let l0 = loss(&w);
    println!("{:?} d_head={} B={b} T={t} stored={} accumulate={} dynamic={}: loss GPU {:.7} host F64 {l0:.7}",
        c.method, a.dh(), c.stored, c.accumulate, c.dynamic, sl / sw);
    assert!((sl / sw - l0).abs() < 2e-6 * l0, "loss differs");

    let mut worst = 0.0f64;
    for (name, range) in m.groups() {
        let norm = g[range.clone()].iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let all = range.len() <= c.samples;
        let count = if all { range.len() } else { c.samples };
        let (mut e2, mut s2, mut checked) = (0.0, 0.0, 0);
        for k in 0..count {
            let i = range.start + if all { k } else { (rng.next_u64() % range.len() as u64) as usize };
            // Structural zeros of B have no effect in either model.
            let x0 = w[i];
            let h = 1e-5;
            w[i] = x0 + h;
            let up = loss(&w);
            w[i] = x0 - h;
            let fd = (up - loss(&w)) / (2.0 * h);
            w[i] = x0;
            e2 += (fd - g[i] as f64).powi(2);
            s2 += fd * fd;
            checked += 1;
        }
        let rel = (e2 / s2.max(1e-30)).sqrt();
        println!("    {name:<48} |g| {norm:.3e}  {checked:5} elements  relative error {rel:.1e}");
        assert!(norm > 1e-6, "{name}: no gradient");
        assert!(rel < 2e-3, "{name}: relative error {rel:.2e}");
        worst = worst.max(rel);
    }
    println!("    worst group: {worst:.1e}");
}

#[test]
fn lora_gradients() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let base = |a: Arch, stored, targets| Case { arch: a, b: 3, t: 37, method: lora(3, targets), stored, accumulate: false, dynamic: false, samples: 60 };
    check(base(arch(32, 4, 2, true), 2, "all"), &mut gpu);
    check(base(arch(32, 4, 2, true), 0, "all"), &mut gpu);
    check(Case { accumulate: true, ..base(arch(32, 4, 1, false), 1, "q,v,up") }, &mut gpu);
    check(base(arch(32, 4, 2, true), 2, "mlp"), &mut gpu);
    // Two and four waves per workgroup, several rows of tiles.
    check(Case { b: 2, t: 70, samples: 6, ..base(arch(256, 4, 2, true), 1, "all") }, &mut gpu);
    check(Case { b: 2, t: 70, samples: 6, ..base(arch(256, 2, 1, true), 2, "all") }, &mut gpu);
}

#[test]
fn full_gradients() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let base = |a: Arch, train_embed| Case { arch: a, b: 3, t: 37, method: Method::Full { train_embed }, stored: 2, accumulate: false, dynamic: false, samples: 40 };
    check(base(arch(32, 4, 2, true), true), &mut gpu);
    check(Case { stored: 0, dynamic: true, ..base(arch(32, 4, 2, true), true) }, &mut gpu);
    check(Case { accumulate: true, stored: 1, ..base(arch(32, 1, 1, false), true) }, &mut gpu);
    check(base(arch(32, 4, 2, true), false), &mut gpu);
}
