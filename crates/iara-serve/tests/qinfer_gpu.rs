//! GPU kernels of `qinfer.hip` against a scalar f64 reference.
//!
//! Every encoding is checked on the single-token path (`qi_proj_residual`) and the
//! batched path (`qb_input` + `qb_mul_*`), plus row lookup (`qb_embed`). With
//! `IARA_GGUF=<file>` the Q4_K / Q6_K matrices are real tensors of that file.
#![cfg(feature = "gpu-tests")]

use iara_ckpt::{GgufFile, dequantize_to_f32};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_serve::qmodel::norm_buffer_floats;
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

struct Case {
    name: String,
    q: QType,
    raw: Vec<u8>,
    rows: usize,
    cols: usize,
}

fn synthetic(q: QType, rows: usize, cols: usize) -> Case {
    let w = noise(rows * cols, 7 + q as u64);
    let raw = match q {
        QType::F16 => w.iter().flat_map(|v| iara_ckpt::f32_to_f16(*v).to_le_bytes()).collect(),
        _ => quantize_rows(q, &w),
    };
    Case { name: format!("synthetic {q:?}"), q, raw, rows, cols }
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

fn real(f: &GgufFile, name: &str) -> Case {
    let i = &f.tensors[name];
    let q = QType::from_ggml(i.ggml_type).unwrap();
    Case { name: format!("{name} {q:?}"), q, raw: f.tensor_data(name).unwrap().to_vec(), rows: i.shape[1] as usize, cols: i.shape[0] as usize }
}

fn upload<T: Copy>(gpu: &GpuContext, v: &[T]) -> GpuPtr {
    let n = std::mem::size_of_val(v);
    let p = gpu.alloc_bytes(n).unwrap();
    unsafe { gpu.copy_h2d_bytes(std::slice::from_raw_parts(v.as_ptr() as *const u8, n), p).unwrap() };
    p
}

fn sums16(x: &[f32]) -> Vec<f32> {
    x.chunks(16).map(|c| c.iter().sum()).collect()
}

/// Largest |got - want| over the norm scale of the product terms.
fn rel_err(got: f32, want: f64, scale: f64) -> f64 {
    (got as f64 - want).abs() / scale
}

/// Every path for one matrix. Returns whether the single-token path ran: it writes
/// the norm buffer, whose layout needs `rows % 16 == 0`, and other sizes are refused.
fn check(gpu: &mut GpuContext, c: &Case) -> bool {
    let (rows, cols) = (c.rows, c.cols);
    let w = dequantize_to_f32(&c.raw, c.q.ggml(), rows * cols).unwrap();
    let packed = pack_matrix(c.q, &c.raw, rows, cols, WAVE, 4);
    assert_eq!(packed.len() * 4, c.q.packed_bytes(rows, cols, WAVE));
    let wd = upload(gpu, &packed);
    let f = |p: GpuPtr| p.0 as *const f32;
    let m = |p: GpuPtr| p.0 as *mut f32;

    // Reference products for T tokens.
    let t = 37;
    let x = noise(t * cols, 3);
    let mut want = vec![0.0f64; t * rows];
    let mut scale = vec![0.0f64; t * rows];
    for (ti, xr) in x.chunks_exact(cols).enumerate() {
        for (r, wr) in w.chunks_exact(cols).enumerate() {
            let (mut s, mut a) = (0.0f64, 0.0f64);
            for (xv, wv) in xr.iter().zip(wr) {
                let p = *xv as f64 * *wv as f64;
                s += p;
                a += p * p;
            }
            want[ti * rows + r] = s;
            scale[ti * rows + r] = a.sqrt().max(1e-12);
        }
    }

    // Single-token path, for several waves per workgroup.
    let xd = upload(gpu, &x[..cols]);
    let sd = upload(gpu, &sums16(&x[..cols]));
    let ones = upload(gpu, &vec![1.0f32; rows]);
    let nb_floats = norm_buffer_floats(rows, WAVE);
    if let Err(e) = &nb_floats { println!("{:40} {rows}x{cols} single path refused: {e}", c.name); }
    let single = nb_floats.is_ok();
    let nb = upload(gpu, &vec![0.0f32; nb_floats.as_ref().map_or(1, |n| n + 1)]);
    for waves in [1usize, 2, 5, 8].into_iter().filter(|_| single) {
        let y = upload(gpu, &vec![0.0f32; rows]);
        unsafe {
            gpu.qinfer_launch("qi_proj_residual", rows.div_ceil(WAVE) as u32, (waves * WAVE) as u32, &mut Args::new()
                .ptr(f(xd)).ptr(f(sd)).dim(cols).ptr(f(wd)).i32(c.q as i32).ptr_mut(m(y)).ptr(f(ones)).dim(rows).ptr_mut(m(nb))).unwrap();
        }
        let mut got = vec![0.0f32; rows];
        unsafe { gpu.copy_d2h(y, &mut got).unwrap() };
        let worst = (0..rows).map(|r| rel_err(got[r], want[r], scale[r])).fold(0.0, f64::max);
        if waves == 1 { println!("{:40} {rows}x{cols} single worst {worst:.2e}", c.name); }
        assert!(worst < 2e-5, "{} single-token, {waves} waves: {worst}", c.name);
        // Norm buffer protocol: product row, sums over 16, partial sums of squares.
        let mut n = vec![0.0f32; rows + rows / 16 + rows.div_ceil(WAVE)];
        unsafe { gpu.copy_d2h(nb, &mut n).unwrap() };
        assert_eq!(&n[..rows], &got[..]);
        let sq: f64 = n[rows + rows / 16..].iter().map(|v| *v as f64).sum();
        let sq_ref: f64 = got.iter().map(|v| (*v as f64).powi(2)).sum();
        assert!((sq / sq_ref - 1.0).abs() < 1e-5);
        for (a, b) in n[rows..rows + rows / 16].iter().zip(sums16(&got)) {
            assert!((a - b).abs() < 1e-3 * (1.0 + b.abs()));
        }
        unsafe { gpu.free(y).unwrap() };
    }

    // Batched path.
    let tp = t.next_multiple_of(16);
    let xa = upload(gpu, &x);
    let xb = gpu.alloc_bytes(cols.next_multiple_of(16) * tp * 2).unwrap();
    let xs = gpu.alloc_bytes(cols.div_ceil(16) * tp * 4).unwrap();
    let yb = upload(gpu, &vec![0.0f32; t * rows]);
    let name = match c.q {
        QType::Q4K => "qb_mul_q4k",
        QType::Q6K => "qb_mul_q6k",
        QType::Q4_0 => "qb_mul_q4_0",
        QType::Q8_0 => "qb_mul_q8_0",
        QType::Q5K => "qb_mul_q5k",
        QType::Q5_0 => "qb_mul_q5_0",
        QType::BF16 => "qb_mul_bf16",
        QType::F16 => "qb_mul_f16",
    };
    unsafe {
        gpu.qinfer_launch("qb_input", tp as u32, 256, &mut Args::new()
            .ptr(f(xa)).ptr(std::ptr::null::<f32>()).f32(0.0).dim(cols).dim(t).i32(2).ptr_mut(m(xb)).ptr_mut(m(xs))).unwrap();
        gpu.qinfer_launch(name, (rows.div_ceil(WAVE) * 2) as u32, (2 * WAVE) as u32, &mut Args::new()
            .ptr(f(xb)).ptr(f(xs)).dim(cols).dim(t).ptr(f(wd)).dim(rows).ptr(std::ptr::null::<f32>()).ptr_mut(m(yb)).dim(rows).i32(0)).unwrap();
    }
    let mut got = vec![0.0f32; t * rows];
    unsafe { gpu.copy_d2h(yb, &mut got).unwrap() };
    let worst = (0..t * rows).map(|i| rel_err(got[i], want[i], scale[i])).fold(0.0, f64::max);
    println!("{:40} {rows}x{cols} batch  worst {worst:.2e}", c.name);
    // f16 inputs: rounding error of 2^-11 per factor.
    assert!(worst < 3e-3, "{} batched: {worst}", c.name);

    // Row lookup.
    let toks = [0usize, 1, WAVE - 1, rows / 2, rows - 1];
    // Step records: u64 key (inverted token), two barrier words.
    let keys: Vec<u64> = toks.iter().flat_map(|&r| [!(r as u32) as u64, 0]).collect();
    let kd = upload(gpu, &keys);
    let ed = gpu.alloc_bytes(toks.len() * cols * 4).unwrap();
    unsafe {
        gpu.qinfer_launch("qb_embed", 7, 256, &mut Args::new()
            .ptr(f(kd)).dim(0).dim(toks.len()).i32(c.q as i32).ptr(f(wd)).dim(cols).ptr_mut(m(ed))).unwrap();
    }
    let mut got = vec![0.0f32; toks.len() * cols];
    unsafe { gpu.copy_d2h(ed, &mut got).unwrap() };
    for (i, &r) in toks.iter().enumerate() {
        for k in 0..cols {
            let (a, b) = (got[i * cols + k], w[r * cols + k]);
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1e-2), "{} row {r} col {k}: {a} vs {b}", c.name);
        }
    }
    for p in [wd, xd, sd, ones, nb, xa, xb, xs, yb, kd, ed] {
        unsafe { gpu.free(p).unwrap() };
    }
    single
}

#[test]
fn kernels_match_scalar_reference() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let mut cases = vec![
        synthetic(QType::Q4_0, 128, 896),
        synthetic(QType::Q4_0, 96, 4864),
        synthetic(QType::Q8_0, 128, 896),
        synthetic(QType::BF16, 128, 1536),
        synthetic(QType::BF16, 64, 896),
        synthetic(QType::F16, 64, 800),
        random_blocks(QType::Q4K, 128, 2560),
        random_blocks(QType::Q6K, 128, 2560),
        random_blocks(QType::Q5K, 128, 2560),
        random_blocks(QType::Q5K, 48, 1536),
        // 40 rows: a partial wave group on the batched path and row lookup; the
        // single-token path must refuse it (norm buffer needs rows % 16 == 0).
        random_blocks(QType::Q5K, 40, 1536),
        random_blocks(QType::Q5_0, 128, 896),
        random_blocks(QType::Q5_0, 64, 4864),
    ];
    if let Ok(path) = std::env::var("IARA_GGUF") {
        let f = GgufFile::open(std::path::Path::new(&path)).unwrap();
        for n in ["blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.1.attn_output.weight", "blk.4.ffn_down.weight", "blk.0.ffn_down.weight"] {
            cases.push(real(&f, n));
        }
    } else {
        eprintln!("IARA_GGUF not set: real tensors skipped");
    }
    let mut refused = 0;
    for c in &cases {
        let single = check(&mut gpu, c);
        assert_eq!(single, c.rows % 16 == 0, "{} {}x{}: single path ran {single}", c.name, c.rows, c.cols);
        refused += !single as usize;
    }
    assert_eq!(refused, 1, "exactly the 40-row case is refused on the single path");
    println!("all {} cases checked, {refused} single path refused as expected", cases.len());
}
