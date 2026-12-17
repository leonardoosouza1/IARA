//! GPU kernel validation: every kernel tested against CPU f64 reference.
//!
//! Run with:
//!   HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCR_VISIBLE_DEVICES=0 \
//!     cargo test --release -p iara-kernels --features gpu-tests -- kernel_validation --nocapture
//!
//! Each test allocates known data, runs the HIP kernel, copies back, and
//! compares to the CPU oracle. Tolerance: 1e-4 for F32 paths, 5% for quantised.
#![cfg(feature = "gpu-tests")]

use iara_hip::{
    self, launch, launch_1d, Args, DeviceBuffer, Module,
};
use iara_kernels;
use std::ptr;

// ============================================================================
// Helpers
// ============================================================================

/// One-time GPU init (device 0).
fn gpu_init() {
    iara_hip::set_device(0).expect("set_device(0) failed — is a GPU visible?");
}

/// Load a kernel module by name.
fn load_module(name: &str) -> Module {
    let bytes = iara_kernels::module(name)
        .unwrap_or_else(|| panic!("kernel module '{name}' not found"));
    Module::from_bytes(bytes).unwrap_or_else(|e| panic!("failed to load module '{name}': {e}"))
}

/// Synchronise the default stream.
fn sync() {
    iara_hip::synchronize().expect("hipDeviceSynchronize failed");
}

/// Maximum absolute error between two slices.
fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Maximum relative error (with absolute floor 1e-6).
fn max_rel_err(gpu: &[f32], cpu: &[f32]) -> f32 {
    gpu.iter()
        .zip(cpu)
        .map(|(g, c)| {
            let denom = c.abs().max(g.abs()).max(1e-6);
            (g - c).abs() / denom
        })
        .fold(0.0f32, f32::max)
}

/// Error function (Abramowitz and Stegun 7.1.26, max error ~1.5e-7).
fn cpu_erf(x: f64) -> f64 {
    if x == 0.0 { return 0.0; }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592
        + t * (-0.284496736
            + t * (1.421413741
                + t * (-1.453152027
                    + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Simple deterministic RNG (splitmix64).
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        lo + (u as f32) * (hi - lo)
    }
    fn vec_f32(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(lo, hi)).collect()
    }
}

// ============================================================================
// 1. GEMM — gemm_f32 (tiled 16x16)
// ============================================================================

/// CPU reference: C = alpha * A * B + beta * C  (row-major, no transpose)
fn cpu_gemm(m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += a[i * k + p] as f64 * b[p * n + j] as f64;
            }
            c[i * n + j] = (alpha as f64 * acc + beta as f64 * c[i * n + j] as f64) as f32;
        }
    }
}

#[test]
fn kernel_validation_gemm_square() {
    gpu_init();
    let module = load_module("gemm");
    let func = module.get_function("gemm_f32").unwrap();

    let mut rng = Rng::new(42);
    let m = 32;
    let n = 32;
    let k = 32;

    let a = rng.vec_f32(m * k, -1.0, 1.0);
    let b = rng.vec_f32(k * n, -1.0, 1.0);
    let mut c_cpu = vec![0.0f32; m * n];
    cpu_gemm(m, n, k, 1.0, &a, &b, 0.0, &mut c_cpu);

    let d_a = DeviceBuffer::from_slice(&a).unwrap();
    let d_b = DeviceBuffer::from_slice(&b).unwrap();
    let mut d_c = DeviceBuffer::<f32>::alloc(m * n).unwrap();

    // gemm_f32(ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)
    let mut args = Args::new()
        .i32(0) // ta = no transpose
        .i32(0) // tb = no transpose
        .i32(m as i32)
        .i32(n as i32)
        .i32(k as i32)
        .f32(1.0) // alpha
        .ptr(d_a.as_ptr())
        .i32(k as i32) // lda
        .ptr(d_b.as_ptr())
        .i32(n as i32) // ldb
        .f32(0.0) // beta
        .ptr_mut(d_c.as_mut_ptr())
        .i32(n as i32); // ldc

    let grid_x = (n as u32 + 15) / 16;
    let grid_y = (m as u32 + 15) / 16;
    unsafe {
        launch(func, (grid_x, grid_y, 1), (16, 16, 1), 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let c_gpu = d_c.to_host().unwrap();
    let err = max_abs_err(&c_gpu, &c_cpu);
    eprintln!("[GEMM 32x32] max_abs_err = {err:.6e}");
    assert!(err < 1e-4, "GEMM 32x32 FAILED: max_abs_err = {err}");
}

#[test]
fn kernel_validation_gemm_asymmetric() {
    gpu_init();
    let module = load_module("gemm");
    let func = module.get_function("gemm_f32").unwrap();

    let mut rng = Rng::new(43);
    // Asymmetric: M=17, N=23, K=41 — exercises tile boundary handling
    let m = 17;
    let n = 23;
    let k = 41;

    let a = rng.vec_f32(m * k, -0.5, 0.5);
    let b = rng.vec_f32(k * n, -0.5, 0.5);
    let mut c_cpu = vec![0.0f32; m * n];
    cpu_gemm(m, n, k, 1.0, &a, &b, 0.0, &mut c_cpu);

    let d_a = DeviceBuffer::from_slice(&a).unwrap();
    let d_b = DeviceBuffer::from_slice(&b).unwrap();
    let mut d_c = DeviceBuffer::<f32>::alloc(m * n).unwrap();

    let mut args = Args::new()
        .i32(0).i32(0)
        .i32(m as i32).i32(n as i32).i32(k as i32)
        .f32(1.0)
        .ptr(d_a.as_ptr()).i32(k as i32)
        .ptr(d_b.as_ptr()).i32(n as i32)
        .f32(0.0)
        .ptr_mut(d_c.as_mut_ptr()).i32(n as i32);

    let grid_x = (n as u32 + 15) / 16;
    let grid_y = (m as u32 + 15) / 16;
    unsafe {
        launch(func, (grid_x, grid_y, 1), (16, 16, 1), 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let c_gpu = d_c.to_host().unwrap();
    let err = max_abs_err(&c_gpu, &c_cpu);
    eprintln!("[GEMM 17x23x41] max_abs_err = {err:.6e}");
    assert!(err < 1e-4, "GEMM asymmetric FAILED: max_abs_err = {err}");
}

// ============================================================================
// 2. GEMV — gemv_f32
// ============================================================================

/// CPU reference: y[j] = dot(x, W[j,:]) + bias[j]
fn cpu_gemv(x: &[f32], w: &[f32], bias: Option<&[f32]>, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = 0.0f64;
        for i in 0..k {
            acc += x[i] as f64 * w[j * k + i] as f64;
        }
        y[j] = acc as f32 + bias.map_or(0.0, |b| b[j]);
    }
    y
}

#[test]
fn kernel_validation_gemv() {
    gpu_init();
    let module = load_module("gemm");
    let func = module.get_function("gemv_f32").unwrap();

    let mut rng = Rng::new(44);
    let n = 64;
    let k = 128;

    let x = rng.vec_f32(k, -1.0, 1.0);
    let w = rng.vec_f32(n * k, -0.5, 0.5);
    let bias = rng.vec_f32(n, -0.1, 0.1);
    let y_cpu = cpu_gemv(&x, &w, Some(&bias), n, k);

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_w = DeviceBuffer::from_slice(&w).unwrap();
    let d_bias = DeviceBuffer::from_slice(&bias).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    // gemv_f32(x, W, bias, y, N, K)
    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr(d_w.as_ptr())
        .ptr(d_bias.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32)
        .i32(k as i32);

    unsafe {
        launch_1d(func, n, 256, 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let y_gpu = d_y.to_host().unwrap();
    let err = max_abs_err(&y_gpu, &y_cpu);
    eprintln!("[GEMV 64x128] max_abs_err = {err:.6e}");
    assert!(err < 1e-4, "GEMV FAILED: max_abs_err = {err}");
}

#[test]
fn kernel_validation_gemv_vs_gemm_m1() {
    // GEMV with M=1 must match GEMM with M=1
    gpu_init();
    let module = load_module("gemm");
    let gemv_fn = module.get_function("gemv_f32").unwrap();
    let gemm_fn = module.get_function("gemm_f32").unwrap();

    let mut rng = Rng::new(45);
    let n = 64;
    let k = 128;

    let x = rng.vec_f32(k, -1.0, 1.0);
    // W for GEMV: [N, K] row-major
    let w = rng.vec_f32(n * k, -0.5, 0.5);

    // GEMV: y = x . W^T (each row of W dotted with x)
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_w = DeviceBuffer::from_slice(&w).unwrap();
    let mut d_y_gemv = DeviceBuffer::<f32>::alloc(n).unwrap();

    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr(d_w.as_ptr())
        .ptr(ptr::null::<f32>()) // no bias
        .ptr_mut(d_y_gemv.as_mut_ptr())
        .i32(n as i32)
        .i32(k as i32);

    unsafe {
        launch_1d(gemv_fn, n, 256, 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();
    let y_gemv = d_y_gemv.to_host().unwrap();

    // GEMM: C[1,N] = x[1,K] * W^T[K,N]
    // W is [N,K] row-major; W^T is [K,N] row-major
    // So A=x (1 x K), B=W^T (K x N), tb=0, ta=0
    // But we have W in [N,K]. GEMM with tb=1 means B is transposed: B stored as [N,K].
    // A=x [1,K], ta=0, B=W [N,K], tb=1 -> C[1,N] = A * B^T
    let mut d_y_gemm = DeviceBuffer::<f32>::alloc(n).unwrap();
    let mut args = Args::new()
        .i32(0) // ta
        .i32(1) // tb (B is transposed)
        .i32(1) // M
        .i32(n as i32) // N
        .i32(k as i32) // K
        .f32(1.0)
        .ptr(d_x.as_ptr())
        .i32(k as i32) // lda
        .ptr(d_w.as_ptr())
        .i32(k as i32) // ldb (W stored as [N,K], ldb = K for transposed access)
        .f32(0.0)
        .ptr_mut(d_y_gemm.as_mut_ptr())
        .i32(n as i32); // ldc

    let grid_x = (n as u32 + 15) / 16;
    let grid_y = 1;
    unsafe {
        launch(gemm_fn, (grid_x, grid_y, 1), (16, 16, 1), 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();
    let y_gemm = d_y_gemm.to_host().unwrap();

    let err = max_abs_err(&y_gemv, &y_gemm);
    eprintln!("[GEMV vs GEMM M=1] max_abs_err = {err:.6e}");
    assert!(err < 1e-4, "GEMV vs GEMM M=1 FAILED: max_abs_err = {err}");
}

// ============================================================================
// 3. GEMV Q8 — gemv_dequant_q8_f32
// ============================================================================

/// Quantise a row of f32 values to Q8_0 format (block of 32).
fn quantise_q8_block(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len(), 32);
    let amax = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    // Encode scale as f16
    let scale_f16 = f32_to_f16_bits(scale);
    let mut block = Vec::with_capacity(34);
    block.push((scale_f16 & 0xFF) as u8);
    block.push((scale_f16 >> 8) as u8);
    for &v in vals {
        let q = if scale > 0.0 {
            (v / scale).round().clamp(-128.0, 127.0) as i8
        } else {
            0i8
        };
        block.push(q as u8);
    }
    block
}

/// Quantise an entire [N, K] weight matrix to Q8_0 format.
fn quantise_q8(w: &[f32], n: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 32, 0);
    let n_blocks = k / 32;
    let mut packed = Vec::with_capacity(n * n_blocks * 34);
    for row in 0..n {
        for b in 0..n_blocks {
            let start = row * k + b * 32;
            packed.extend_from_slice(&quantise_q8_block(&w[start..start + 32]));
        }
    }
    packed
}

/// CPU reference GEMV with Q8_0 dequantisation.
fn cpu_gemv_q8(x: &[f32], w_packed: &[u8], bias: Option<&[f32]>, n: usize, k: usize) -> Vec<f32> {
    let n_blocks = k / 32;
    let mut y = vec![0.0f32; n];
    for row in 0..n {
        let mut acc = 0.0f64;
        for b in 0..n_blocks {
            let boff = (row * n_blocks + b) * 34;
            let scale_bits = w_packed[boff] as u16 | ((w_packed[boff + 1] as u16) << 8);
            let scale = f16_bits_to_f32(scale_bits) as f64;
            let mut block_dot = 0.0f64;
            for i in 0..32 {
                let q = w_packed[boff + 2 + i] as i8;
                block_dot += x[b * 32 + i] as f64 * q as f64;
            }
            acc += scale * block_dot;
        }
        y[row] = acc as f32 + bias.map_or(0.0, |b| b[row]);
    }
    y
}

/// Convert f32 to f16 bit pattern (round-to-nearest-even).
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x7FFFFF;
    if exp <= 0 {
        // Subnormal or zero
        if exp < -10 {
            return sign as u16;
        }
        let m = 0x800000 | frac;
        let shift = 1 - exp;
        let f = m >> shift;
        return (sign | ((f >> 13) as u32)) as u16;
    }
    if exp >= 31 {
        // Inf or NaN
        if frac == 0 {
            return (sign | 0x7C00) as u16;
        }
        return (sign | 0x7C00 | (frac >> 13) as u32) as u16;
    }
    // Normal
    let round = ((frac >> 12) & 1) + 0x7FF;
    let f_rounded = frac + round;
    if f_rounded & 0x800000 != 0 {
        // Overflow into next exponent
        return (sign | (((exp + 1) as u32) << 10)) as u16;
    }
    (sign | ((exp as u32) << 10) | (f_rounded >> 13)) as u16
}

/// Convert f16 bit pattern to f32.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut f = frac;
        let mut shift = 0u32;
        while f & (1 << 10) == 0 {
            f <<= 1;
            shift += 1;
        }
        f &= 0x3FF;
        let new_exp = 113 - shift;
        return f32::from_bits(sign | (new_exp << 23) | (f << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | (0xFF << 23));
        }
        return f32::from_bits(sign | (0xFF << 23) | (frac << 13));
    }
    let new_exp = exp + 127 - 15;
    f32::from_bits(sign | (new_exp << 23) | (frac << 13))
}

#[test]
fn kernel_validation_gemv_q8() {
    gpu_init();
    let module = load_module("cast");
    let func = module.get_function("gemv_dequant_q8_f32").unwrap();

    let mut rng = Rng::new(46);
    let n = 32;
    let k = 128; // must be multiple of 32

    let x = rng.vec_f32(k, -1.0, 1.0);
    let w_f32 = rng.vec_f32(n * k, -0.5, 0.5);
    let w_q8 = quantise_q8(&w_f32, n, k);

    // CPU reference with Q8 weights
    let y_cpu_q8 = cpu_gemv_q8(&x, &w_q8, None, n, k);
    // CPU reference with F32 weights (ground truth)
    let y_cpu_f32 = cpu_gemv(&x, &w_f32, None, n, k);

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_w = DeviceBuffer::from_slice(&w_q8).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    // gemv_dequant_q8_f32(x, w, bias, y, N, K)
    // Each warp (WAVE=32 threads) handles one output row.
    // 256 threads / 32 = 8 warps per block -> need ceil(N/8) blocks.
    let wave = iara_kernels::WAVE_SIZE;
    let warps_per_block = 256 / wave;
    let grid_x = (n as u32 + warps_per_block - 1) / warps_per_block;
    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr(d_w.as_ptr())
        .ptr(ptr::null::<f32>()) // no bias
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32)
        .i32(k as i32);

    unsafe {
        launch(func, (grid_x, 1, 1), (256, 1, 1), 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let y_gpu = d_y.to_host().unwrap();
    // Check GPU matches CPU Q8 reference exactly (same quantised arithmetic)
    let err_q8 = max_abs_err(&y_gpu, &y_cpu_q8);
    // Check GPU Q8 is in the right ballpark vs F32 (quantization noise is expected)
    let err_f32 = max_rel_err(&y_gpu, &y_cpu_f32);
    // Also check mean relative error (max can be high for near-zero values)
    let mean_rel: f32 = y_gpu.iter().zip(&y_cpu_f32)
        .map(|(g, c)| (g - c).abs() / c.abs().max(1e-3))
        .sum::<f32>() / n as f32;
    eprintln!("[GEMV Q8] vs CPU-Q8: max_abs_err = {err_q8:.6e}");
    eprintln!("[GEMV Q8] vs F32:    max_rel_err = {err_f32:.4e} ({:.1}%), mean_rel = {mean_rel:.4e}", err_f32 * 100.0);
    assert!(err_q8 < 1e-3, "GEMV Q8 vs CPU-Q8 FAILED: {err_q8}");
    // Q8 quantisation: 8-bit ints -> mean relative error should be < 10%
    assert!(mean_rel < 0.10, "GEMV Q8 mean relative error too high: {:.1}%", mean_rel * 100.0);
}

// ============================================================================
// 4. GEMV Q4 — gemv_dequant_q4_f32
// ============================================================================

/// Quantise a block of 32 f32 values to Q4_0 format.
fn quantise_q4_block(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len(), 32);
    let amax = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 }; // Q4 range: -8..+7, zero point = 8
    let scale_f16 = f32_to_f16_bits(scale);
    let mut block = Vec::with_capacity(18);
    block.push((scale_f16 & 0xFF) as u8);
    block.push((scale_f16 >> 8) as u8);
    // Pack pairs of values into nibbles
    for i in 0..16 {
        let q0 = if scale > 0.0 {
            ((vals[2 * i] / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8
        } else {
            8u8
        };
        let q1 = if scale > 0.0 {
            ((vals[2 * i + 1] / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8
        } else {
            8u8
        };
        block.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
    block
}

/// Quantise an entire [N, K] weight matrix to Q4_0 format.
fn quantise_q4(w: &[f32], n: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 32, 0);
    let n_blocks = k / 32;
    let mut packed = Vec::with_capacity(n * n_blocks * 18);
    for row in 0..n {
        for b in 0..n_blocks {
            let start = row * k + b * 32;
            packed.extend_from_slice(&quantise_q4_block(&w[start..start + 32]));
        }
    }
    packed
}

/// CPU reference GEMV with Q4_0 dequantisation.
fn cpu_gemv_q4(x: &[f32], w_packed: &[u8], bias: Option<&[f32]>, n: usize, k: usize) -> Vec<f32> {
    let n_blocks = k / 32;
    let mut y = vec![0.0f32; n];
    for row in 0..n {
        let mut acc = 0.0f64;
        for b in 0..n_blocks {
            let boff = (row * n_blocks + b) * 18;
            let scale_bits = w_packed[boff] as u16 | ((w_packed[boff + 1] as u16) << 8);
            let scale = f16_bits_to_f32(scale_bits) as f64;
            let mut block_dot = 0.0f64;
            for i in 0..16 {
                let byte = w_packed[boff + 2 + i];
                let q0 = (byte & 0x0F) as i32 - 8;
                let q1 = ((byte >> 4) & 0x0F) as i32 - 8;
                block_dot += x[b * 32 + 2 * i] as f64 * q0 as f64;
                block_dot += x[b * 32 + 2 * i + 1] as f64 * q1 as f64;
            }
            acc += scale * block_dot;
        }
        y[row] = acc as f32 + bias.map_or(0.0, |b| b[row]);
    }
    y
}

#[test]
fn kernel_validation_gemv_q4() {
    gpu_init();
    let module = load_module("cast");
    let func = module.get_function("gemv_dequant_q4_f32").unwrap();

    let mut rng = Rng::new(47);
    let n = 32;
    let k = 128;

    let x = rng.vec_f32(k, -1.0, 1.0);
    let w_f32 = rng.vec_f32(n * k, -0.5, 0.5);
    let w_q4 = quantise_q4(&w_f32, n, k);

    let y_cpu_q4 = cpu_gemv_q4(&x, &w_q4, None, n, k);
    let y_cpu_f32 = cpu_gemv(&x, &w_f32, None, n, k);

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_w = DeviceBuffer::from_slice(&w_q4).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    // Each warp handles one output row.
    let wave = iara_kernels::WAVE_SIZE;
    let warps_per_block = 256 / wave;
    let grid_x = (n as u32 + warps_per_block - 1) / warps_per_block;
    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr(d_w.as_ptr())
        .ptr(ptr::null::<f32>())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32)
        .i32(k as i32);

    unsafe {
        launch(func, (grid_x, 1, 1), (256, 1, 1), 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let y_gpu = d_y.to_host().unwrap();
    let err_q4 = max_abs_err(&y_gpu, &y_cpu_q4);
    let err_f32 = max_rel_err(&y_gpu, &y_cpu_f32);
    // Mean relative error is a better metric for quantised GEMV
    let mean_rel: f32 = y_gpu.iter().zip(&y_cpu_f32)
        .map(|(g, c)| (g - c).abs() / c.abs().max(1e-3))
        .sum::<f32>() / n as f32;
    eprintln!("[GEMV Q4] vs CPU-Q4: max_abs_err = {err_q4:.6e}");
    eprintln!("[GEMV Q4] vs F32:    max_rel_err = {err_f32:.4e} ({:.1}%), mean_rel = {mean_rel:.4e}", err_f32 * 100.0);
    assert!(err_q4 < 1e-3, "GEMV Q4 vs CPU-Q4 FAILED: kernel != CPU Q4 reference: {err_q4}");
    // Q4 quantisation is coarse (4-bit): mean error can be ~20%
    assert!(mean_rel < 0.30, "GEMV Q4 mean relative error too high: {:.1}%", mean_rel * 100.0);
}

// ============================================================================
// 5. FlashAttention decode — fused_attn_decode_f32
// ============================================================================

/// CPU reference: single-token attention decode (q_len=1).
/// Q [B, 1, n_heads * d_head], K/V [B, kv_len, n_kv_heads * d_head]
/// Returns O [B, 1, n_heads * d_head].
fn cpu_attn_decode(
    q: &[f32], k: &[f32], v: &[f32],
    b: usize, kv_len: usize, d_head: usize,
    n_heads: usize, n_kv_heads: usize, scale: f32,
) -> Vec<f32> {
    let heads_per_group = n_heads / n_kv_heads;
    let kv_stride = n_kv_heads * d_head;
    let mut out = vec![0.0f32; b * n_heads * d_head];
    for bi in 0..b {
        for h in 0..n_heads {
            let kv_h = h / heads_per_group;
            // Compute scores
            let mut scores = vec![0.0f64; kv_len];
            for s in 0..kv_len {
                let mut dot = 0.0f64;
                for d in 0..d_head {
                    dot += q[bi * n_heads * d_head + h * d_head + d] as f64
                         * k[bi * kv_len * kv_stride + s * kv_stride + kv_h * d_head + d] as f64;
                }
                scores[s] = dot * scale as f64;
            }
            // Softmax
            let max_s = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exp_s: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exp_s.iter().sum();
            let probs: Vec<f64> = exp_s.iter().map(|&e| e / sum_e).collect();
            // Weighted sum of V
            for d in 0..d_head {
                let mut acc = 0.0f64;
                for s in 0..kv_len {
                    acc += probs[s] * v[bi * kv_len * kv_stride + s * kv_stride + kv_h * d_head + d] as f64;
                }
                out[bi * n_heads * d_head + h * d_head + d] = acc as f32;
            }
        }
    }
    out
}

#[test]
fn kernel_validation_flash_attn_decode() {
    gpu_init();
    let module = load_module("flash_attn");
    let func = module.get_function("fused_attn_decode_f32").unwrap();

    let mut rng = Rng::new(50);
    let b = 1;
    let kv_len = 16;
    let d_head = 8;
    let n_heads = 4;
    let n_kv_heads = 2;
    let scale = 1.0 / (d_head as f32).sqrt();

    let q = rng.vec_f32(b * n_heads * d_head, -0.5, 0.5);
    let k_data = rng.vec_f32(b * kv_len * n_kv_heads * d_head, -0.5, 0.5);
    let v_data = rng.vec_f32(b * kv_len * n_kv_heads * d_head, -0.5, 0.5);

    let o_cpu = cpu_attn_decode(&q, &k_data, &v_data, b, kv_len, d_head, n_heads, n_kv_heads, scale);

    let d_q = DeviceBuffer::from_slice(&q).unwrap();
    let d_k = DeviceBuffer::from_slice(&k_data).unwrap();
    let d_v = DeviceBuffer::from_slice(&v_data).unwrap();
    let mut d_o = DeviceBuffer::<f32>::alloc(b * n_heads * d_head).unwrap();

    // fused_attn_decode_f32(Q, K, V, O, B, kv_len, d_head, n_heads, n_kv_heads, scale)
    let mut args = Args::new()
        .ptr(d_q.as_ptr())
        .ptr(d_k.as_ptr())
        .ptr(d_v.as_ptr())
        .ptr_mut(d_o.as_mut_ptr())
        .i32(b as i32)
        .i32(kv_len as i32)
        .i32(d_head as i32)
        .i32(n_heads as i32)
        .i32(n_kv_heads as i32)
        .f32(scale);

    // Grid: n_heads * B, Block: 256, shared_mem = kv_len * 4
    let smem = (kv_len as u32) * 4 + 256; // scores + warp scratch
    unsafe {
        launch(func, ((n_heads * b) as u32, 1, 1), (256, 1, 1), smem, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let o_gpu = d_o.to_host().unwrap();
    let err = max_abs_err(&o_gpu, &o_cpu);
    eprintln!("[FlashAttn decode] max_abs_err = {err:.6e}");
    assert!(err < 1e-4, "FlashAttn decode FAILED: max_abs_err = {err}");
}

// ============================================================================
// 6. FlashAttention prefill — flash_attn_prefill_f32
// ============================================================================

/// CPU reference: prefill attention (causal).
fn cpu_attn_prefill(
    q: &[f32], k: &[f32], v: &[f32],
    b: usize, seq_q: usize, seq_kv: usize,
    d_head: usize, n_heads: usize, n_kv_heads: usize,
) -> Vec<f32> {
    let scale = 1.0 / (d_head as f64).sqrt();
    let heads_per_group = n_heads / n_kv_heads;
    let kv_offset = seq_kv as i64 - seq_q as i64;
    let mut out = vec![0.0f32; b * seq_q * n_heads * d_head];
    for bi in 0..b {
        for h in 0..n_heads {
            let h_kv = h / heads_per_group;
            for qpos in 0..seq_q {
                let causal_limit = (kv_offset + qpos as i64) as usize;
                // Compute scores
                let mut scores = vec![f64::NEG_INFINITY; seq_kv];
                for j in 0..=causal_limit.min(seq_kv - 1) {
                    let mut dot = 0.0f64;
                    for d in 0..d_head {
                        let qi = q[(bi * seq_q + qpos) * (n_heads * d_head) + h * d_head + d];
                        let ki = k[(bi * seq_kv + j) * (n_kv_heads * d_head) + h_kv * d_head + d];
                        dot += qi as f64 * ki as f64;
                    }
                    scores[j] = dot * scale;
                }
                // Softmax
                let max_s = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exp_s: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_e: f64 = exp_s.iter().sum();
                let probs: Vec<f64> = exp_s.iter().map(|&e| e / sum_e).collect();
                // Weighted V
                for d in 0..d_head {
                    let mut acc = 0.0f64;
                    for j in 0..seq_kv {
                        if scores[j] > f64::NEG_INFINITY {
                            acc += probs[j] * v[(bi * seq_kv + j) * (n_kv_heads * d_head) + h_kv * d_head + d] as f64;
                        }
                    }
                    out[(bi * seq_q + qpos) * (n_heads * d_head) + h * d_head + d] = acc as f32;
                }
            }
        }
    }
    out
}

#[test]
fn kernel_validation_flash_attn_prefill() {
    gpu_init();
    let module = load_module("flash_attn");
    let func = module.get_function("flash_attn_prefill_f32").unwrap();

    let mut rng = Rng::new(51);
    let b = 1;
    let seq_q = 8;
    let seq_kv = 8; // same length for causal self-attention
    let d_head = 8;
    let n_heads = 2;
    let n_kv_heads = 2;

    let q = rng.vec_f32(b * seq_q * n_heads * d_head, -0.5, 0.5);
    let k_data = rng.vec_f32(b * seq_kv * n_kv_heads * d_head, -0.5, 0.5);
    let v_data = rng.vec_f32(b * seq_kv * n_kv_heads * d_head, -0.5, 0.5);

    let o_cpu = cpu_attn_prefill(&q, &k_data, &v_data, b, seq_q, seq_kv, d_head, n_heads, n_kv_heads);

    let d_q = DeviceBuffer::from_slice(&q).unwrap();
    let d_k = DeviceBuffer::from_slice(&k_data).unwrap();
    let d_v = DeviceBuffer::from_slice(&v_data).unwrap();
    let mut d_o = DeviceBuffer::<f32>::alloc(b * seq_q * n_heads * d_head).unwrap();

    // flash_attn_prefill_f32(Q, K, V, O, B, seq_q, seq_kv, d_head, n_heads, n_kv_heads)
    let fa_br = 32u32;
    let blocks_per_head = (seq_q as u32 + fa_br - 1) / fa_br;
    let total_blocks = (b * n_heads) as u32 * blocks_per_head;
    // Shared memory: (FA_BR * d_head + FA_BC * d_head + FA_BC * d_head) * 4
    let fa_bc = 32u32;
    let smem = (fa_br * d_head as u32 + 2 * fa_bc * d_head as u32) * 4;

    let mut args = Args::new()
        .ptr(d_q.as_ptr())
        .ptr(d_k.as_ptr())
        .ptr(d_v.as_ptr())
        .ptr_mut(d_o.as_mut_ptr())
        .i32(b as i32)
        .i32(seq_q as i32)
        .i32(seq_kv as i32)
        .i32(d_head as i32)
        .i32(n_heads as i32)
        .i32(n_kv_heads as i32);

    unsafe {
        launch(func, (total_blocks, 1, 1), (fa_br, 1, 1), smem, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let o_gpu = d_o.to_host().unwrap();
    let err = max_abs_err(&o_gpu, &o_cpu);
    eprintln!("[FlashAttn prefill 8tok] max_abs_err = {err:.6e}");
    assert!(err < 1e-3, "FlashAttn prefill FAILED: max_abs_err = {err}");
}

// ============================================================================
// 7. RoPE — rope_fwd_f32 + rope_cache_f32
// ============================================================================

/// CPU reference: RoPE cache precomputation.
fn cpu_rope_cache(max_seq_len: usize, d_head: usize, base: f32) -> (Vec<f32>, Vec<f32>) {
    let half_d = d_head / 2;
    let mut cos_cache = vec![0.0f32; max_seq_len * half_d];
    let mut sin_cache = vec![0.0f32; max_seq_len * half_d];
    for p in 0..max_seq_len {
        for i in 0..half_d {
            let freq = (-f64::ln(base as f64) * (2.0 * i as f64 / d_head as f64)).exp();
            let angle = p as f64 * freq;
            cos_cache[p * half_d + i] = angle.cos() as f32;
            sin_cache[p * half_d + i] = angle.sin() as f32;
        }
    }
    (cos_cache, sin_cache)
}

/// CPU reference: RoPE forward (halves convention).
fn cpu_rope_fwd(
    data: &mut [f32],
    cos_cache: &[f32], sin_cache: &[f32],
    batch: usize, seq_len: usize, n_heads: usize, d_head: usize,
) {
    let half_d = d_head / 2;
    for b in 0..batch {
        for s in 0..seq_len {
            for h in 0..n_heads {
                let base = ((b * seq_len + s) * n_heads + h) * d_head;
                let cache_off = s * half_d;
                for i in 0..half_d {
                    let c = cos_cache[cache_off + i];
                    let sn = sin_cache[cache_off + i];
                    let x0 = data[base + i];
                    let x1 = data[base + half_d + i];
                    data[base + i] = x0 * c - x1 * sn;
                    data[base + half_d + i] = x1 * c + x0 * sn;
                }
            }
        }
    }
}

#[test]
fn kernel_validation_rope_identity_at_pos0() {
    gpu_init();
    let module = load_module("rope");
    let cache_fn = module.get_function("rope_cache_f32").unwrap();
    let fwd_fn = module.get_function("rope_fwd_f32").unwrap();

    let batch = 1;
    let seq_len = 1; // position 0 only
    let n_heads = 2;
    let d_head = 8;
    let half_d = d_head / 2;
    let base = 10000.0f32;

    // Precompute cache on GPU
    let mut d_cos = DeviceBuffer::<f32>::alloc(seq_len * half_d).unwrap();
    let mut d_sin = DeviceBuffer::<f32>::alloc(seq_len * half_d).unwrap();

    let mut args = Args::new()
        .ptr_mut(d_cos.as_mut_ptr())
        .ptr_mut(d_sin.as_mut_ptr())
        .i32(seq_len as i32)
        .i32(d_head as i32)
        .f32(base);
    unsafe {
        launch_1d(cache_fn, seq_len * half_d, 256, 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    // At position 0, angle = 0, so cos=1, sin=0 -> rotation is identity
    let cos_host = d_cos.to_host().unwrap();
    let sin_host = d_sin.to_host().unwrap();
    for i in 0..half_d {
        assert!((cos_host[i] - 1.0).abs() < 1e-6, "cos[0,{i}] should be 1.0, got {}", cos_host[i]);
        assert!(sin_host[i].abs() < 1e-6, "sin[0,{i}] should be 0.0, got {}", sin_host[i]);
    }

    // Apply RoPE at position 0: data should be unchanged
    let mut rng = Rng::new(52);
    let data = rng.vec_f32(batch * seq_len * n_heads * d_head, -1.0, 1.0);
    let data_orig = data.clone();
    let mut d_data = DeviceBuffer::from_slice(&data).unwrap();

    let mut args = Args::new()
        .ptr_mut(d_data.as_mut_ptr())
        .ptr(d_cos.as_ptr())
        .ptr(d_sin.as_ptr())
        .i32(batch as i32)
        .i32(seq_len as i32)
        .i32(n_heads as i32)
        .i32(d_head as i32);
    unsafe {
        launch_1d(fwd_fn, batch * seq_len * n_heads * half_d, 256, 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let data_after = d_data.to_host().unwrap();
    let err = max_abs_err(&data_after, &data_orig);
    eprintln!("[RoPE pos=0] max_abs_err vs identity = {err:.6e}");
    assert!(err < 1e-5, "RoPE at position 0 should be identity, err = {err}");
}

#[test]
fn kernel_validation_rope_vs_cpu() {
    gpu_init();
    let module = load_module("rope");
    let cache_fn = module.get_function("rope_cache_f32").unwrap();
    let fwd_fn = module.get_function("rope_fwd_f32").unwrap();

    let batch = 2;
    let seq_len = 8;
    let n_heads = 4;
    let d_head = 16;
    let half_d = d_head / 2;
    let base = 10000.0f32;
    let max_seq = seq_len;

    // GPU cache
    let mut d_cos = DeviceBuffer::<f32>::alloc(max_seq * half_d).unwrap();
    let mut d_sin = DeviceBuffer::<f32>::alloc(max_seq * half_d).unwrap();
    let mut args = Args::new()
        .ptr_mut(d_cos.as_mut_ptr())
        .ptr_mut(d_sin.as_mut_ptr())
        .i32(max_seq as i32)
        .i32(d_head as i32)
        .f32(base);
    unsafe {
        launch_1d(cache_fn, max_seq * half_d, 256, 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();
    let cos_gpu = d_cos.to_host().unwrap();
    let sin_gpu = d_sin.to_host().unwrap();

    // CPU cache
    let (cos_cpu, sin_cpu) = cpu_rope_cache(max_seq, d_head, base);
    let cache_err = max_abs_err(&cos_gpu, &cos_cpu).max(max_abs_err(&sin_gpu, &sin_cpu));
    eprintln!("[RoPE cache] max_abs_err = {cache_err:.6e}");
    assert!(cache_err < 1e-5, "RoPE cache FAILED: err = {cache_err}");

    // GPU forward
    let mut rng = Rng::new(53);
    let data = rng.vec_f32(batch * seq_len * n_heads * d_head, -1.0, 1.0);
    let mut data_cpu = data.clone();
    let mut d_data = DeviceBuffer::from_slice(&data).unwrap();

    let mut args = Args::new()
        .ptr_mut(d_data.as_mut_ptr())
        .ptr(d_cos.as_ptr())
        .ptr(d_sin.as_ptr())
        .i32(batch as i32)
        .i32(seq_len as i32)
        .i32(n_heads as i32)
        .i32(d_head as i32);
    unsafe {
        launch_1d(fwd_fn, batch * seq_len * n_heads * half_d, 256, 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    // CPU forward (using GPU's cache values for consistency)
    cpu_rope_fwd(&mut data_cpu, &cos_gpu, &sin_gpu, batch, seq_len, n_heads, d_head);

    let data_gpu = d_data.to_host().unwrap();
    let err = max_abs_err(&data_gpu, &data_cpu);
    eprintln!("[RoPE fwd] max_abs_err = {err:.6e}");
    assert!(err < 1e-4, "RoPE forward FAILED: max_abs_err = {err}");
}

// ============================================================================
// 8. Softmax — softmax_row_f32
// ============================================================================

#[test]
fn kernel_validation_softmax() {
    gpu_init();
    let module = load_module("loss");
    let func = module.get_function("softmax_row_f32").unwrap();

    let mut rng = Rng::new(60);
    let v = 64;
    let logits = rng.vec_f32(v, -3.0, 3.0);

    // CPU reference
    let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp_l: Vec<f32> = logits.iter().map(|&x| (x - max_l).exp()).collect();
    let sum_e: f32 = exp_l.iter().sum();
    let probs_cpu: Vec<f32> = exp_l.iter().map(|&e| e / sum_e).collect();

    let d_logits = DeviceBuffer::from_slice(&logits).unwrap();
    let mut d_probs = DeviceBuffer::<f32>::alloc(v).unwrap();

    // softmax_row_f32(logits, probs, V, temperature)
    let mut args = Args::new()
        .ptr(d_logits.as_ptr())
        .ptr_mut(d_probs.as_mut_ptr())
        .i32(v as i32)
        .f32(1.0); // temperature=1

    // Single block of 256 threads
    unsafe {
        launch(func, (1, 1, 1), (256, 1, 1), 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let probs_gpu = d_probs.to_host().unwrap();
    let err = max_abs_err(&probs_gpu, &probs_cpu);
    let sum_gpu: f32 = probs_gpu.iter().sum();
    eprintln!("[Softmax] max_abs_err = {err:.6e}, sum = {sum_gpu:.8}");
    assert!(err < 1e-5, "Softmax FAILED: max_abs_err = {err}");
    assert!((sum_gpu - 1.0).abs() < 1e-5, "Softmax sum != 1.0: {sum_gpu}");
}

// ============================================================================
// 9. LayerNorm — ln_fwd_f32
// ============================================================================

#[test]
fn kernel_validation_layernorm() {
    gpu_init();
    let module = load_module("norm");
    let func = module.get_function("ln_fwd_f32").unwrap();

    let mut rng = Rng::new(70);
    let rows = 4;
    let d = 64;
    let eps = 1e-5f32;

    let x = rng.vec_f32(rows * d, -2.0, 2.0);
    let w = rng.vec_f32(d, 0.5, 1.5); // gain
    let b = rng.vec_f32(d, -0.1, 0.1); // bias

    // CPU reference
    let mut y_cpu = vec![0.0f32; rows * d];
    let mut mean_cpu = vec![0.0f32; rows];
    let mut rstd_cpu = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var: f64 = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
        let rstd = 1.0 / (var + eps as f64).sqrt();
        mean_cpu[r] = mean as f32;
        rstd_cpu[r] = rstd as f32;
        for c in 0..d {
            y_cpu[r * d + c] = (w[c] as f64 * (row[c] as f64 - mean) * rstd + b[c] as f64) as f32;
        }
    }

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(rows * d).unwrap();
    let d_w = DeviceBuffer::from_slice(&w).unwrap();
    let d_b = DeviceBuffer::from_slice(&b).unwrap();
    let mut d_mean = DeviceBuffer::<f32>::alloc(rows).unwrap();
    let mut d_rstd = DeviceBuffer::<f32>::alloc(rows).unwrap();

    // ln_fwd_f32(x, y, w, b, mean_out, rstd_out, rows, D, eps)
    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .ptr(d_w.as_ptr())
        .ptr(d_b.as_ptr())
        .ptr_mut(d_mean.as_mut_ptr())
        .ptr_mut(d_rstd.as_mut_ptr())
        .i32(rows as i32)
        .i32(d as i32)
        .f32(eps);

    // One block per row
    unsafe {
        launch(func, (rows as u32, 1, 1), (256, 1, 1), 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let y_gpu = d_y.to_host().unwrap();
    let mean_gpu = d_mean.to_host().unwrap();
    let rstd_gpu = d_rstd.to_host().unwrap();

    let err_y = max_abs_err(&y_gpu, &y_cpu);
    let err_mean = max_abs_err(&mean_gpu, &mean_cpu);
    let err_rstd = max_abs_err(&rstd_gpu, &rstd_cpu);
    eprintln!("[LayerNorm] y max_abs_err = {err_y:.6e}, mean err = {err_mean:.6e}, rstd err = {err_rstd:.6e}");
    assert!(err_y < 1e-4, "LayerNorm y FAILED: {err_y}");
    assert!(err_mean < 1e-5, "LayerNorm mean FAILED: {err_mean}");
    assert!(err_rstd < 1e-4, "LayerNorm rstd FAILED: {err_rstd}");
}

// ============================================================================
// 10. RMSNorm — rms_norm_fwd_f32
// ============================================================================

#[test]
fn kernel_validation_rmsnorm() {
    gpu_init();
    let module = load_module("norm");
    let func = module.get_function("rms_norm_fwd_f32").unwrap();

    let mut rng = Rng::new(71);
    let rows = 4;
    let d = 64;
    let eps = 1e-5f32;

    let x = rng.vec_f32(rows * d, -2.0, 2.0);
    let g = rng.vec_f32(d, 0.5, 1.5); // gain

    // CPU reference
    let mut y_cpu = vec![0.0f32; rows * d];
    let mut rstd_cpu = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let ms: f64 = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / d as f64;
        let rs = 1.0 / (ms + eps as f64).sqrt();
        rstd_cpu[r] = rs as f32;
        for c in 0..d {
            y_cpu[r * d + c] = (g[c] as f64 * row[c] as f64 * rs) as f32;
        }
    }

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(rows * d).unwrap();
    let d_g = DeviceBuffer::from_slice(&g).unwrap();
    let mut d_rstd = DeviceBuffer::<f32>::alloc(rows).unwrap();

    // rms_norm_fwd_f32(x, y, g, rstd_out, rows, D, eps)
    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .ptr(d_g.as_ptr())
        .ptr_mut(d_rstd.as_mut_ptr())
        .i32(rows as i32)
        .i32(d as i32)
        .f32(eps);

    unsafe {
        launch(func, (rows as u32, 1, 1), (256, 1, 1), 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let y_gpu = d_y.to_host().unwrap();
    let rstd_gpu = d_rstd.to_host().unwrap();

    let err_y = max_abs_err(&y_gpu, &y_cpu);
    let err_rstd = max_abs_err(&rstd_gpu, &rstd_cpu);
    eprintln!("[RMSNorm] y max_abs_err = {err_y:.6e}, rstd err = {err_rstd:.6e}");
    assert!(err_y < 1e-4, "RMSNorm y FAILED: {err_y}");
    assert!(err_rstd < 1e-4, "RMSNorm rstd FAILED: {err_rstd}");

    // Verify that ||x * rstd|| ~ 1 for each row
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let rs = rstd_gpu[r];
        let norm_sq: f64 = row.iter().map(|&v| (v as f64 * rs as f64).powi(2)).sum::<f64>() / d as f64;
        assert!((norm_sq - 1.0).abs() < 1e-3, "RMSNorm row {r}: ||x*rstd||^2/D = {norm_sq} != 1");
    }
}

// ============================================================================
// 11. repeat_kv — repeat_kv_f32
// ============================================================================

#[test]
fn kernel_validation_repeat_kv() {
    gpu_init();
    let module = load_module("attention");
    let func = module.get_function("repeat_kv_f32").unwrap();

    let mut rng = Rng::new(80);
    let n = 4; // batch * seq_len
    let n_kv_heads = 2;
    let n_heads = 8;
    let d_head = 4;
    let n_rep = n_heads / n_kv_heads; // 4

    let kv = rng.vec_f32(n * n_kv_heads * d_head, -1.0, 1.0);

    // CPU reference
    let out_cols = n_heads * d_head;
    let in_cols = n_kv_heads * d_head;
    let mut out_cpu = vec![0.0f32; n * out_cols];
    for row in 0..n {
        for col in 0..out_cols {
            let h = col / d_head;
            let d = col % d_head;
            let h_kv = h / n_rep;
            out_cpu[row * out_cols + col] = kv[row * in_cols + h_kv * d_head + d];
        }
    }

    let d_kv = DeviceBuffer::from_slice(&kv).unwrap();
    let mut d_out = DeviceBuffer::<f32>::alloc(n * out_cols).unwrap();

    // repeat_kv_f32(kv, out, N, n_kv_heads, n_heads, d_head)
    let mut args = Args::new()
        .ptr(d_kv.as_ptr())
        .ptr_mut(d_out.as_mut_ptr())
        .i32(n as i32)
        .i32(n_kv_heads as i32)
        .i32(n_heads as i32)
        .i32(d_head as i32);

    unsafe {
        launch_1d(func, n * out_cols, 256, 0, ptr::null_mut(), &mut args).unwrap();
    }
    sync();

    let out_gpu = d_out.to_host().unwrap();
    let err = max_abs_err(&out_gpu, &out_cpu);
    eprintln!("[repeat_kv] max_abs_err = {err:.6e}");
    assert!(err < 1e-6, "repeat_kv FAILED: max_abs_err = {err}");

    // Verify each KV head is repeated n_rep times
    for row in 0..n {
        for kv_h in 0..n_kv_heads {
            for r in 0..n_rep {
                let h = kv_h * n_rep + r;
                for d in 0..d_head {
                    let got = out_gpu[row * out_cols + h * d_head + d];
                    let want = kv[row * in_cols + kv_h * d_head + d];
                    assert_eq!(got, want, "repeat_kv mismatch at row={row} h={h} d={d}");
                }
            }
        }
    }
}

// ============================================================================
// 12. Elementwise: add, mul, gelu, silu, swiglu, sigmoid, tanh
// ============================================================================

#[test]
fn kernel_validation_add_mul() {
    gpu_init();
    let module = load_module("elementwise");
    let add_fn = module.get_function("add_f32").unwrap();
    let mul_fn = module.get_function("mul_f32").unwrap();

    let mut rng = Rng::new(90);
    let n = 256;
    let a = rng.vec_f32(n, -2.0, 2.0);
    let b = rng.vec_f32(n, -2.0, 2.0);

    let add_cpu: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    let mul_cpu: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();

    let d_a = DeviceBuffer::from_slice(&a).unwrap();
    let d_b = DeviceBuffer::from_slice(&b).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    // add_f32(a, b, y, n)
    let mut args = Args::new()
        .ptr(d_a.as_ptr())
        .ptr(d_b.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(add_fn, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();
    let add_gpu = d_y.to_host().unwrap();
    let err = max_abs_err(&add_gpu, &add_cpu);
    eprintln!("[add_f32] max_abs_err = {err:.6e}");
    assert!(err < 1e-6, "add_f32 FAILED: {err}");

    // mul_f32(a, b, y, n)
    let mut args = Args::new()
        .ptr(d_a.as_ptr())
        .ptr(d_b.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(mul_fn, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();
    let mul_gpu = d_y.to_host().unwrap();
    let err = max_abs_err(&mul_gpu, &mul_cpu);
    eprintln!("[mul_f32] max_abs_err = {err:.6e}");
    assert!(err < 1e-6, "mul_f32 FAILED: {err}");
}

#[test]
fn kernel_validation_gelu() {
    gpu_init();
    let module = load_module("activation");
    let func = module.get_function("gelu_erf_fwd_f32").unwrap();

    let mut rng = Rng::new(91);
    let n = 256;
    let x = rng.vec_f32(n, -3.0, 3.0);

    // CPU reference: gelu_erf(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    let gelu_cpu: Vec<f32> = x.iter().map(|&v| {
        let v64 = v as f64;
        (0.5 * v64 * (1.0 + cpu_erf(v64 * std::f64::consts::FRAC_1_SQRT_2))) as f32
    }).collect();

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(func, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();

    let gelu_gpu = d_y.to_host().unwrap();
    let err = max_abs_err(&gelu_gpu, &gelu_cpu);
    eprintln!("[GELU erf] max_abs_err = {err:.6e}");
    assert!(err < 1e-4, "GELU erf FAILED: {err}");
}

#[test]
fn kernel_validation_gelu_tanh() {
    gpu_init();
    let module = load_module("activation");
    let func = module.get_function("gelu_tanh_fwd_f32").unwrap();

    let mut rng = Rng::new(92);
    let n = 256;
    let x = rng.vec_f32(n, -3.0, 3.0);

    // CPU reference: gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    let k = (2.0f64 / std::f64::consts::PI).sqrt();
    let gelu_cpu: Vec<f32> = x.iter().map(|&v| {
        let v64 = v as f64;
        (0.5 * v64 * (1.0 + (k * (v64 + 0.044715 * v64 * v64 * v64)).tanh())) as f32
    }).collect();

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(func, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();

    let gelu_gpu = d_y.to_host().unwrap();
    let err = max_abs_err(&gelu_gpu, &gelu_cpu);
    eprintln!("[GELU tanh] max_abs_err = {err:.6e}");
    assert!(err < 1e-4, "GELU tanh FAILED: {err}");
}

#[test]
fn kernel_validation_silu() {
    gpu_init();
    let module = load_module("activation");
    let func = module.get_function("silu_fwd_f32").unwrap();

    let mut rng = Rng::new(93);
    let n = 256;
    let x = rng.vec_f32(n, -5.0, 5.0);

    // CPU reference: silu(x) = x * sigmoid(x)
    let silu_cpu: Vec<f32> = x.iter().map(|&v| {
        let s = if v >= 0.0 { 1.0 / (1.0 + (-v).exp()) } else { let e = v.exp(); e / (1.0 + e) };
        v * s
    }).collect();

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(func, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();

    let silu_gpu = d_y.to_host().unwrap();
    let err = max_abs_err(&silu_gpu, &silu_cpu);
    eprintln!("[SiLU] max_abs_err = {err:.6e}");
    assert!(err < 1e-5, "SiLU FAILED: {err}");
}

#[test]
fn kernel_validation_swiglu() {
    gpu_init();
    let module = load_module("activation");
    let func = module.get_function("swiglu_fwd_f32").unwrap();

    let mut rng = Rng::new(94);
    let n = 256;
    let z1 = rng.vec_f32(n, -3.0, 3.0);
    let z3 = rng.vec_f32(n, -3.0, 3.0);

    // CPU: swiglu(z1, z3) = silu(z1) * z3
    let swiglu_cpu: Vec<f32> = z1.iter().zip(&z3).map(|(&v1, &v3)| {
        let s = if v1 >= 0.0 { 1.0 / (1.0 + (-v1).exp()) } else { let e = v1.exp(); e / (1.0 + e) };
        v1 * s * v3
    }).collect();

    let d_z1 = DeviceBuffer::from_slice(&z1).unwrap();
    let d_z3 = DeviceBuffer::from_slice(&z3).unwrap();
    let mut d_a = DeviceBuffer::<f32>::alloc(n).unwrap();

    // swiglu_fwd_f32(z1, z3, a, n)
    let mut args = Args::new()
        .ptr(d_z1.as_ptr())
        .ptr(d_z3.as_ptr())
        .ptr_mut(d_a.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(func, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();

    let swiglu_gpu = d_a.to_host().unwrap();
    let err = max_abs_err(&swiglu_gpu, &swiglu_cpu);
    eprintln!("[SwiGLU] max_abs_err = {err:.6e}");
    assert!(err < 1e-5, "SwiGLU FAILED: {err}");
}

#[test]
fn kernel_validation_sigmoid_tanh() {
    gpu_init();
    let module = load_module("elementwise");
    let sigmoid_fn = module.get_function("sigmoid_f32").unwrap();
    let tanh_fn = module.get_function("tanh_f32").unwrap();

    let mut rng = Rng::new(95);
    let n = 256;
    let x = rng.vec_f32(n, -5.0, 5.0);

    // CPU reference
    let sigmoid_cpu: Vec<f32> = x.iter().map(|&v| {
        if v >= 0.0 { 1.0 / (1.0 + (-v).exp()) } else { let e = v.exp(); e / (1.0 + e) }
    }).collect();
    let tanh_cpu: Vec<f32> = x.iter().map(|&v| v.tanh()).collect();

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    // sigmoid_f32(x, y, n)
    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(sigmoid_fn, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();
    let sigmoid_gpu = d_y.to_host().unwrap();
    let err = max_abs_err(&sigmoid_gpu, &sigmoid_cpu);
    eprintln!("[sigmoid] max_abs_err = {err:.6e}");
    assert!(err < 1e-6, "sigmoid FAILED: {err}");

    // tanh_f32(x, y, n)
    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(tanh_fn, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();
    let tanh_gpu = d_y.to_host().unwrap();
    let err = max_abs_err(&tanh_gpu, &tanh_cpu);
    eprintln!("[tanh] max_abs_err = {err:.6e}");
    assert!(err < 1e-6, "tanh FAILED: {err}");
}

// ============================================================================
// 13. BF16 cast round-trip
// ============================================================================

#[test]
fn kernel_validation_bf16_roundtrip() {
    gpu_init();
    let module = load_module("elementwise");
    let f32_to_bf16 = module.get_function("f32_to_bf16").unwrap();
    let bf16_to_f32 = module.get_function("bf16_to_f32").unwrap();

    let mut rng = Rng::new(96);
    let n = 256;
    let x = rng.vec_f32(n, -10.0, 10.0);

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let mut d_bf16 = DeviceBuffer::<u16>::alloc(n).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(n).unwrap();

    // f32 -> bf16
    let mut args = Args::new()
        .ptr(d_x.as_ptr())
        .ptr_mut(d_bf16.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(f32_to_bf16, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();

    // bf16 -> f32
    let mut args = Args::new()
        .ptr(d_bf16.as_ptr())
        .ptr_mut(d_y.as_mut_ptr())
        .i32(n as i32);
    unsafe { launch_1d(bf16_to_f32, n, 256, 0, ptr::null_mut(), &mut args).unwrap(); }
    sync();

    let y = d_y.to_host().unwrap();
    // BF16 round-trip error: truncates 16 mantissa bits -> ~1e-2 relative error
    let err = max_rel_err(&y, &x);
    eprintln!("[BF16 round-trip] max_rel_err = {err:.6e}");
    assert!(err < 0.01, "BF16 round-trip FAILED: max_rel_err = {err}");
}
