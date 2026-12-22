//! Int8 batched multiplies (`qb_input8` + `qb_mul8_*`) against f64 references.
//!
//! For every encoding with an int8 kernel, plain and split variants:
//! (a) against the product with the DEQUANTISED int8 activations read back from the
//!     device (proves the kernel arithmetic): error below 1e-5 of the norm of the products;
//! (b) against the product with the ORIGINAL f32 activations: every output within the
//!     analytic bound of activation rounding, sum over blocks of dx/2 * sum |w| (plus
//!     1e-5 of the product norm), printed next to the f16 path for the same case.
//! The quantiser itself is checked against the host mirror `iara_serve::qint8`, for all
//! three input modes. With `IARA_GGUF=<file>` real tensors of that file are added.
#![cfg(feature = "gpu-tests")]

use iara_ckpt::{GgufFile, dequantize_to_f32};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_serve::qint8::{self, Input8};
use iara_serve::qpack::{QType, pack_matrix, quantize_rows};

const WAVE: usize = iara_kernels::WAVE_SIZE as usize;

/// Deterministic values in [-1, 1).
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

/// Activations with outliers (every 97th value times 8), as hidden states have.
fn activations(n: usize, seed: u64) -> Vec<f32> {
    noise(n, seed).iter().enumerate().map(|(i, v)| if i % 97 == 0 { v * 8.0 } else { *v }).collect()
}

struct Case {
    name: String,
    q: QType,
    raw: Vec<u8>,
    rows: usize,
    cols: usize,
}

fn synthetic(q: QType, rows: usize, cols: usize) -> Case {
    let w = noise(rows * cols, 7 + q as u64);
    Case { name: format!("synthetic {q:?}"), q, raw: quantize_rows(q, &w), rows, cols }
}

/// Random but valid blocks (every code field random, f16 scales finite).
fn random_blocks(q: QType, rows: usize, cols: usize) -> Case {
    let g = q.ggml();
    let size = g.type_size();
    let n = rows * cols / g.block_size();
    let mut raw: Vec<u8> = noise(n * size, 99).iter().map(|v| (v * 8192.0) as i32 as u8).collect();
    let d = iara_ckpt::f32_to_f16(0.0013).to_le_bytes();
    let m = iara_ckpt::f32_to_f16(0.011).to_le_bytes();
    for b in raw.chunks_exact_mut(size) {
        match q {
            QType::Q4K | QType::Q5K => {
                b[0..2].copy_from_slice(&d);
                b[2..4].copy_from_slice(&m);
            }
            QType::Q6K => b[208..210].copy_from_slice(&d),
            _ => b[0..2].copy_from_slice(&m),
        }
    }
    Case { name: format!("random blocks {q:?}"), q, raw, rows, cols }
}

fn real(f: &GgufFile, name: &str) -> Option<Case> {
    let i = f.tensors.get(name)?;
    let q = QType::from_ggml(i.ggml_type)?;
    Some(Case { name: format!("{name} {q:?}"), q, raw: f.tensor_data(name).unwrap().to_vec(), rows: i.shape[1] as usize, cols: i.shape[0] as usize })
}

fn upload<T: Copy>(gpu: &GpuContext, v: &[T]) -> GpuPtr {
    let n = std::mem::size_of_val(v);
    let p = gpu.alloc_bytes(n).unwrap();
    unsafe { gpu.copy_h2d_bytes(std::slice::from_raw_parts(v.as_ptr() as *const u8, n), p).unwrap() };
    p
}

fn f(p: GpuPtr) -> *const f32 {
    p.0 as *const f32
}
fn m(p: GpuPtr) -> *mut f32 {
    p.0 as *mut f32
}

/// Run `qb_input8` and read its output back.
fn input8(gpu: &mut GpuContext, a: GpuPtr, wn: GpuPtr, eps: f32, cols: usize, t: usize, mode: i32, xb: GpuPtr, xs: GpuPtr) -> Input8 {
    let tp = t.next_multiple_of(qint8::TOKEN_TILE);
    unsafe {
        gpu.qinfer_launch("qb_input8", tp as u32, 256, &mut Args::new()
            .ptr(f(a)).ptr(f(wn)).f32(eps).dim(cols).dim(t).i32(mode).ptr_mut(m(xb)).ptr_mut(m(xs))).unwrap();
    }
    let mut words = vec![0.0f32; qint8::xb_bytes(cols, t) / 4];
    unsafe { gpu.copy_d2h(xb, &mut words).unwrap() };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
    let mut sums = vec![0i32; qint8::xs_bytes(cols, t) / 4];
    unsafe { gpu.copy_d2h_i32(xs, &mut sums).unwrap() };
    Input8::from_device(&bytes, &sums, cols, t)
}

/// Launch a batched multiply the way `QuantModel::batch_mul` does (split: several waves
/// per token tile), into a zeroed `y`.
#[allow(clippy::too_many_arguments)]
fn mul(gpu: &mut GpuContext, name: &'static str, split: bool, xb: GpuPtr, xs: GpuPtr, cols: usize, t: usize, w: GpuPtr,
       rows: usize, y: GpuPtr) -> Vec<f32> {
    unsafe { gpu.copy_h2d_bytes(&vec![0u8; t * rows * 4], y).unwrap() };
    let tiles = t.div_ceil(qint8::TOKEN_TILE);
    let waves = if split { tiles.min(2) } else { tiles.min(8) };
    let lanes = waves * WAVE * if split { 4 } else { 1 };
    unsafe {
        gpu.qinfer_launch(name, (rows.div_ceil(WAVE) * tiles.div_ceil(waves)) as u32, lanes as u32, &mut Args::new()
            .ptr(f(xb)).ptr(f(xs)).dim(cols).dim(t).ptr(f(w)).dim(rows).ptr(std::ptr::null::<f32>()).ptr_mut(m(y))
            .dim(rows).i32(0)).unwrap();
    }
    let mut got = vec![0.0f32; t * rows];
    unsafe { gpu.copy_d2h(y, &mut got).unwrap() };
    got
}

fn names(q: QType) -> (&'static str, [&'static str; 2]) {
    match q {
        QType::Q4K => ("qb_mul_q4k", ["qb_mul8_q4k", "qb_mul8_q4k_split"]),
        QType::Q6K => ("qb_mul_q6k", ["qb_mul8_q6k", "qb_mul8_q6k_split"]),
        QType::Q4_0 => ("qb_mul_q4_0", ["qb_mul8_q4_0", "qb_mul8_q4_0_split"]),
        QType::Q8_0 => ("qb_mul_q8_0", ["qb_mul8_q8_0", "qb_mul8_q8_0_split"]),
        QType::Q5K => ("qb_mul_q5k", ["qb_mul8_q5k", "qb_mul8_q5k_split"]),
        QType::Q5_0 => ("qb_mul_q5_0", ["qb_mul8_q5_0", "qb_mul8_q5_0_split"]),
        QType::BF16 | QType::F16 => unreachable!("no int8 kernel"),
    }
}

/// Failures are collected so every case prints before the test fails.
fn check(gpu: &mut GpuContext, c: &Case, t: usize, fails: &mut Vec<String>) {
    let (rows, cols) = (c.rows, c.cols);
    let w = dequantize_to_f32(&c.raw, c.q.ggml(), rows * cols).unwrap();
    let wd = upload(gpu, &pack_matrix(c.q, &c.raw, rows, cols, WAVE, 4));
    let x = activations(t * cols, 3 + t as u64);
    let xa = upload(gpu, &x);
    let tp = t.next_multiple_of(16);
    let xb = gpu.alloc_bytes(cols * tp * 2).unwrap();
    let xs = gpu.alloc_bytes(cols / 4 * tp).unwrap();
    let y = gpu.alloc_bytes(t * rows * 4).unwrap();

    // Quantiser: the device bytes against the host mirror.
    let dev = input8(gpu, xa, GpuPtr::null(), 0.0, cols, t, 2, xb, xs);
    let host = Input8::quantize(&x, cols, t);
    if dev.dx != host.dx {
        fails.push(format!("{}: dx differs from the host mirror", c.name));
    }
    let off = dev.codes.iter().zip(&host.codes).filter(|(a, b)| a != b).count();
    let far = dev.codes.iter().zip(&host.codes).any(|(a, b)| (*a as i32 - *b as i32).abs() > 1);
    if far || off * 1000 > dev.codes.len() {
        fails.push(format!("{}: {off} codes differ from the host mirror (far: {far})", c.name));
    }
    let sums_ok = (0..tp).all(|ti| (0..cols / 16).all(|k| {
        dev.qsum16[k * tp + ti] == (0..16).map(|i| dev.code(ti, 16 * k + i) as i32).sum::<i32>()
    }));
    if !sums_ok {
        fails.push(format!("{}: code sums inconsistent with the codes", c.name));
    }

    // References: (a) dequantised int8 activations, (b) original activations.
    let n = t * rows;
    let (mut deq, mut deq_scale, mut orig, mut orig_scale, mut bound) =
        (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    for ti in 0..t {
        let xr = &x[ti * cols..(ti + 1) * cols];
        for (r, wr) in w.chunks_exact(cols).enumerate() {
            let (mut sd, mut ad, mut so, mut ao, mut bd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for k in 0..cols {
                let wv = wr[k] as f64;
                let pd = wv * dev.value(ti, k);
                let po = wv * xr[k] as f64;
                sd += pd;
                ad += pd * pd;
                so += po;
                ao += po * po;
                bd += dev.step(ti, k) as f64 * 0.5 * wv.abs();
            }
            let i = ti * rows + r;
            (deq[i], deq_scale[i], orig[i], orig_scale[i], bound[i]) = (sd, ad.sqrt().max(1e-12), so, ao.sqrt().max(1e-12), bd);
        }
    }

    let (f16_name, i8_names) = names(c.q);
    // f16 path for comparison.
    unsafe {
        gpu.qinfer_launch("qb_input", tp as u32, 256, &mut Args::new()
            .ptr(f(xa)).ptr(std::ptr::null::<f32>()).f32(0.0).dim(cols).dim(t).i32(2).ptr_mut(m(xb)).ptr_mut(m(xs))).unwrap();
    }
    let got16 = mul(gpu, f16_name, false, xb, xs, cols, t, wd, rows, y);
    let f16_rel = (0..n).map(|i| (got16[i] as f64 - orig[i]).abs() / orig_scale[i]).fold(0.0, f64::max);
    // Restore the int8 input (the f16 run overwrote xb/xs).
    let again = input8(gpu, xa, GpuPtr::null(), 0.0, cols, t, 2, xb, xs);
    assert_eq!(again, dev, "{}: qb_input8 is not deterministic", c.name);

    for (split, name) in [(false, i8_names[0]), (true, i8_names[1])] {
        let got = mul(gpu, name, split, xb, xs, cols, t, wd, rows, y);
        let mut a_worst = 0.0f64;
        let mut b_ratio = 0.0f64;
        let mut b_rel = 0.0f64;
        let mut b_ok = true;
        for i in 0..n {
            let g = got[i] as f64;
            a_worst = a_worst.max((g - deq[i]).abs() / deq_scale[i]);
            let e = (g - orig[i]).abs();
            let lim = bound[i] + 1e-5 * orig_scale[i];
            b_ok &= e <= lim;
            b_ratio = b_ratio.max(e / lim);
            b_rel = b_rel.max(e / orig_scale[i]);
        }
        println!("{:36} {rows}x{cols} T={t:3} {name:22} (a) vs dequantised {a_worst:.2e}  (b) err/bound {b_ratio:.3}  \
                  rel vs f32 int8 {b_rel:.2e} f16 {f16_rel:.2e}", c.name);
        if !a_worst.is_finite() || a_worst >= 1e-5 {
            fails.push(format!("{} {name} T={t}: (a) {a_worst:.3e} >= 1e-5", c.name));
        }
        if !b_ok {
            fails.push(format!("{} {name} T={t}: (b) bound exceeded, ratio {b_ratio:.3}", c.name));
        }
    }
    for p in [wd, xa, xb, xs, y] {
        unsafe { gpu.free(p).unwrap() };
    }
}

#[test]
fn int8_multiplies_match_references() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let mut cases = vec![
        synthetic(QType::Q4_0, 128, 896),
        synthetic(QType::Q4_0, 96, 4864),
        synthetic(QType::Q8_0, 128, 896),
        synthetic(QType::Q8_0, 64, 2560),
        random_blocks(QType::Q4K, 128, 2560),
        random_blocks(QType::Q6K, 128, 2560),
        random_blocks(QType::Q5K, 128, 2560),
        random_blocks(QType::Q5K, 40, 1536),
        random_blocks(QType::Q5_0, 128, 896),
        random_blocks(QType::Q5_0, 64, 4864),
        random_blocks(QType::Q4_0, 64, 896),
        random_blocks(QType::Q8_0, 64, 896),
    ];
    if let Ok(path) = std::env::var("IARA_GGUF") {
        let f = GgufFile::open(std::path::Path::new(&path)).unwrap();
        for n in ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.1.attn_output.weight",
                  "blk.0.ffn_gate.weight", "blk.4.ffn_down.weight", "blk.0.ffn_down.weight"] {
            match real(&f, n) {
                Some(c) if c.q != QType::BF16 && c.q != QType::F16 => cases.push(c),
                _ => println!("{n}: absent or without an int8 kernel, skipped"),
            }
        }
    } else {
        eprintln!("IARA_GGUF not set: real tensors skipped");
    }
    let mut fails = Vec::new();
    for c in &cases {
        for t in [37, 5] {
            check(&mut gpu, c, t, &mut fails);
        }
    }
    for e in &fails {
        println!("FAIL {e}");
    }
    assert!(fails.is_empty(), "{} failures", fails.len());
    println!("all {} cases checked, plain and split, T = 37 and 5", cases.len());
}

/// RMSNorm (mode 0) and SiLU(gate) * up (mode 1): the dequantised device input is within
/// half a step of the f64 value of the same formula.
#[test]
fn int8_input_modes() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let (cols, t, eps) = (896usize, 21usize, 1e-6f32);
    let tp = t.next_multiple_of(16);
    let xb = gpu.alloc_bytes(cols * tp * 2).unwrap();
    let xs = gpu.alloc_bytes(cols / 4 * tp).unwrap();
    let wn: Vec<f32> = noise(cols, 17).iter().map(|v| 1.0 + v).collect();
    let wd = upload(&gpu, &wn);
    for mode in [0i32, 1, 2] {
        let width = if mode == 1 { 2 * cols } else { cols };
        let a = activations(t * width, 23 + mode as u64);
        let ad = upload(&gpu, &a);
        let q = input8(&mut gpu, ad, wd, eps, cols, t, mode, xb, xs);
        let mut worst = 0.0f64;
        for ti in 0..t {
            let row = &a[ti * width..(ti + 1) * width];
            let ir = 1.0 / ((row[..cols].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / cols as f64 + eps as f64).sqrt());
            let want: Vec<f64> = (0..cols)
                .map(|i| {
                    let v = row[i] as f64;
                    match mode {
                        0 => v * wn[i] as f64 * ir,
                        1 => row[cols + i] as f64 * v / (1.0 + (-v).exp()),
                        _ => v,
                    }
                })
                .collect();
            for (b, blk) in want.chunks_exact(32).enumerate() {
                let amax = blk.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let dx = q.step(ti, 32 * b) as f64;
                assert!((dx * 127.0 - amax).abs() <= 1e-5 * amax, "mode {mode} token {ti} block {b}: dx {dx} amax {amax}");
                for (k, v) in blk.iter().enumerate() {
                    let e = (q.value(ti, 32 * b + k) - v).abs();
                    assert!(e <= dx * 0.5 + 1e-5 * amax, "mode {mode} token {ti} col {}: {e} > {}", 32 * b + k, dx / 2.0);
                    worst = worst.max(e / dx.max(1e-30));
                }
            }
        }
        for ti in t..tp {
            assert!((0..cols).all(|c| q.code(ti, c) == 0 && q.step(ti, c) == 0.0), "padding token {ti}");
        }
        println!("qb_input8 mode {mode}: worst |error| / dx {worst:.4}");
        unsafe { gpu.free(ad).unwrap() };
    }
    for p in [xb, xs, wd] {
        unsafe { gpu.free(p).unwrap() };
    }
}
