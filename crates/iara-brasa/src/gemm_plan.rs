//! How many concurrent parts each matrix product of the batched step uses.
//!
//! Every product of the step has one long axis, the `N = B*T` rows. rocBLAS
//! speed on the same product varies several times with how that axis is
//! presented (2 to 12 TFLOPS on an RX 6750 XT), and a weight gradient
//! (`M x K` output, inner dimension `N`) gives the GPU only a few dozen
//! workgroups however large `N` is. So the long axis is cut into `p` equal
//! parts that run concurrently in ONE strided-batched call:
//!
//! - forward / input gradient: each part is a slice of rows, nothing to add up;
//! - weight gradient: each part is a partial gradient, added in order by one
//!   `bb_sum_parts_f32` launch for all the products of the step.
//!
//! The choice must not depend on timings taken during a run (that would break
//! same-seed determinism), so it comes from a table: built in for the
//! machines it was measured on, or a file written once by [`GemmPlan::tune`].
//! An F32 product that is not in the table runs as one plain GEMM. A 16-bit
//! product of an unlisted `N` is cut into slices as long as those of the nearest
//! listed `N` (see [`GemmPlan::parts`]): unsplit, it can be 5x slower than F32.

use std::ffi::c_void;
use std::time::Instant;

use iara_hip::blas::{gemm_half_strided_batched, sgemm_strided_batched};
use iara_hip::dispatch::{GpuContext, GpuPtr};

use crate::precision::Precision;

/// Parts used by the three products that share a weight `[M, K]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    /// `Y[N, M] = X[N, K] @ W^T`.
    pub fwd: usize,
    /// `dX[N, K] = dY[N, M] @ W`.
    pub dx: usize,
    /// `dW[M, K] = dY^T @ X`.
    pub dw: usize,
}

impl Parts {
    /// One plain GEMM for every product.
    pub const ONE: Self = Self { fwd: 1, dx: 1, dw: 1 };
}

/// Entries measured on real hardware (`iara brasa train --gemm-plan FILE`).
const BUILT_IN: &str = include_str!("gemm_plan_builtin.txt");

/// Candidate part counts.
const CANDIDATES: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];

/// Most parts that [`GemmPlan::parts`] derives for an unlisted size (every part
/// of a weight gradient needs its own matrix in VRAM).
const MAX_SCALED_PARTS: usize = 128;

/// Key of this build's entries: the architecture, with the format of the
/// products when it is not F32 (`gfx1030/fp16`).
fn target(prec: Precision) -> String {
    match prec {
        Precision::F32 => iara_kernels::GPU_ARCH.to_string(),
        p => format!("{}/{}", iara_kernels::GPU_ARCH, p.name()),
    }
}

/// Table of part counts keyed by (architecture and format, N, M, K).
#[derive(Clone, Debug, Default)]
pub struct GemmPlan {
    entries: Vec<(String, usize, usize, usize, Parts)>,
}

impl GemmPlan {
    /// The table shipped with the engine.
    pub fn built_in() -> Self {
        Self::parse(BUILT_IN).expect("built-in GEMM plan")
    }

    /// Parse lines `arch N M K fwd dx dw` (`#` comments).
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut entries = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let f: Vec<&str> = line.split_whitespace().collect();
            let bad = || format!("GEMM plan line {}: expected `arch N M K fwd dx dw`, got `{line}`", ln + 1);
            if f.len() != 7 { return Err(bad()); }
            let mut v = [0usize; 6];
            for (slot, s) in v.iter_mut().zip(&f[1..]) {
                *slot = s.parse().map_err(|_| bad())?;
            }
            if v.contains(&0) || v[3..].iter().any(|p| v[0] % p != 0) { return Err(bad()); }
            entries.push((f[0].to_string(), v[0], v[1], v[2], Parts { fwd: v[3], dx: v[4], dw: v[5] }));
        }
        Ok(Self { entries })
    }

    /// Text form accepted by [`parse`](Self::parse).
    pub fn to_text(&self) -> String {
        let mut s = String::from("# arch N M K fwd dx dw   (parts per product, see gemm_plan.rs)\n");
        for (a, n, m, k, p) in &self.entries {
            s += &format!("{a} {n} {m} {k} {} {} {}\n", p.fwd, p.dx, p.dw);
        }
        s
    }

    /// Parts for weight `[m, k]` and `n` rows, if known.
    pub fn get(&self, prec: Precision, n: usize, m: usize, k: usize) -> Option<Parts> {
        let target = target(prec);
        self.entries.iter()
            .find(|e| e.0 == target && (e.1, e.2, e.3) == (n, m, k))
            .map(|e| e.4)
    }

    /// Parts to use for weight `[m, k]` and `n` rows: the listed ones, or for the
    /// 16-bit formats the slice lengths of the listed `N` nearest to `n`.
    pub fn parts(&self, prec: Precision, n: usize, m: usize, k: usize) -> Option<Parts> {
        let exact = self.get(prec, n, m, k);
        if exact.is_some() || prec == Precision::F32 { return exact; }
        let target = target(prec);
        let (_, listed, _, _, p) = self.entries.iter()
            .filter(|e| e.0 == target && (e.2, e.3) == (m, k))
            .min_by_key(|e| (e.1.abs_diff(n), e.1))?;
        let scale = |parts: usize| {
            let slice = listed / parts;
            if n % slice == 0 { (n / slice).min(MAX_SCALED_PARTS) } else { 1 }
        };
        let fit = |p: usize| if n % p == 0 { p } else { 1 };
        Some(Parts { fwd: fit(scale(p.fwd)), dx: fit(scale(p.dx)), dw: fit(scale(p.dw)) })
    }

    /// Whether every `[m, k]` of `shapes` is known for `n` rows.
    pub fn covers(&self, prec: Precision, n: usize, shapes: &[(usize, usize)]) -> bool {
        shapes.iter().all(|&(m, k)| self.get(prec, n, m, k).is_some())
    }

    /// Measure every candidate for the missing `shapes` and add the fastest
    /// to the table. Allocates three `N x max(M, K)` scratch buffers.
    pub fn tune(&mut self, prec: Precision, n: usize, shapes: &[(usize, usize)], gpu: &mut GpuContext) -> Result<(), String> {
        let wide = shapes.iter().map(|s| s.0.max(s.1)).max().unwrap_or(1);
        let big = n * wide;
        let alloc = |len: usize| gpu.alloc_f32(len).map_err(|e| format!("GEMM plan scratch: {e}"));
        let bufs = [alloc(big)?, alloc(big)?, alloc(big)?, alloc(wide * wide)?];
        for (i, p) in bufs.iter().enumerate() {
            let len = if i == 3 { wide * wide } else { big };
            unsafe { gpu.fill_f32(*p, 0.01, len).map_err(|e| format!("GEMM plan scratch: {e}"))?; }
        }
        let [x, y, z, w] = bufs;
        for &(m, k) in shapes {
            if self.get(prec, n, m, k).is_some() { continue; }
            let mut best = [1usize; 3];
            for (op, slot) in best.iter_mut().enumerate() {
                let mut t_best = f64::MAX;
                for p in CANDIDATES {
                    if n % p != 0 || (op == 2 && p * m * k > big) { continue; }
                    let mut t = f64::MAX;
                    for rep in 0..5 {
                        gpu.synchronize().map_err(|e| e.to_string())?;
                        let t0 = Instant::now();
                        for _ in 0..3 {
                            unsafe {
                                match op {
                                    0 => fwd(gpu, prec, x, w, z, n, m, k, p),
                                    1 => dx(gpu, prec, x, w, z, n, m, k, p),
                                    _ => dw(gpu, prec, y, x, z, n, m, k, p, 0.0),
                                }
                            }
                        }
                        gpu.synchronize().map_err(|e| e.to_string())?;
                        if rep > 0 { t = t.min(t0.elapsed().as_secs_f64() / 3.0); }
                    }
                    // Adding up the partial gradients reads p * M * K floats.
                    if op == 2 && p > 1 { t += (p * m * k * prec.bytes()) as f64 / 250e9; }
                    // More parts only for a clear gain.
                    if t < 0.97 * t_best { t_best = t; *slot = p; }
                }
            }
            self.entries.push((target(prec), n, m, k,
                Parts { fwd: best[0], dx: best[1], dw: best[2] }));
        }
        for p in bufs { unsafe { gpu.free(p).map_err(|e| e.to_string())?; } }
        Ok(())
    }
}

fn i(v: usize) -> i32 {
    i32::try_from(v).expect("GEMM dimension overflows i32")
}

/// `Y[n, m] = X[n, k] @ W[m, k]^T` in `p` concurrent row slices.
///
/// # Safety
/// Device pointers of the stated sizes; `p` divides `n`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn fwd(gpu: &mut GpuContext, prec: Precision, x: GpuPtr, w: GpuPtr, y: GpuPtr, n: usize, m: usize, k: usize, p: usize) {
    unsafe {
        if let Some(h) = prec.half() {
            let c = n / p;
            gemm_half_strided_batched(gpu.blas(), h, (false, true), (i(c), i(m), i(k)), false,
                (x.0, i(k), (c * k) as i64), (w.0, i(k), 0), (y.0, i(m), (c * m) as i64), i(p)).expect("16-bit GEMM fwd");
        } else if p == 1 {
            gpu.gemm_f32(x, w, y, n, m, k, 1.0, 0.0, false, true).expect("GEMM fwd");
        } else {
            let c = n / p;
            sgemm_strided_batched(gpu.blas(), false, true, i(c), i(m), i(k), 1.0, 0.0,
                x.0 as *const f32, i(k), (c * k) as i64, w.0 as *const f32, i(k), 0,
                y.0 as *mut f32, i(m), (c * m) as i64, i(p)).expect("GEMM fwd (parts)");
        }
    }
}

/// `dX[n, k] = dY[n, m] @ W[m, k]` in `p` concurrent row slices.
///
/// # Safety
/// Device pointers of the stated sizes; `p` divides `n`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dx(gpu: &mut GpuContext, prec: Precision, dy: GpuPtr, w: GpuPtr, d_x: GpuPtr, n: usize, m: usize, k: usize, p: usize) {
    unsafe {
        if let Some(h) = prec.half() {
            let c = n / p;
            gemm_half_strided_batched(gpu.blas(), h, (false, false), (i(c), i(k), i(m)), false,
                (dy.0, i(m), (c * m) as i64), (w.0, i(k), 0), (d_x.0, i(k), (c * k) as i64), i(p)).expect("16-bit GEMM dx");
        } else if p == 1 {
            gpu.gemm_f32(dy, w, d_x, n, k, m, 1.0, 0.0, false, false).expect("GEMM dx");
        } else {
            let c = n / p;
            sgemm_strided_batched(gpu.blas(), false, false, i(c), i(k), i(m), 1.0, 0.0,
                dy.0 as *const f32, i(m), (c * m) as i64, w.0 as *const f32, i(k), 0,
                d_x.0 as *mut f32, i(k), (c * k) as i64, i(p)).expect("GEMM dx (parts)");
        }
    }
}

/// `out[q][m, k] = beta * out[q] + dY_q^T @ X_q` for the `p` row slices `q`:
/// partial gradients, to be added up by the caller when `p > 1`.
///
/// # Safety
/// Device pointers of the stated sizes (`out` holds `p * m * k`); `p` divides `n`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dw(gpu: &mut GpuContext, prec: Precision, dy: GpuPtr, x: GpuPtr, out: GpuPtr, n: usize, m: usize, k: usize, p: usize, beta: f32) {
    unsafe {
        if let Some(h) = prec.half() {
            assert_eq!(beta, 0.0, "16-bit weight gradients are accumulated by the caller");
            let c = n / p;
            gemm_half_strided_batched(gpu.blas(), h, (true, false), (i(m), i(k), i(c)), false,
                (dy.0, i(m), (c * m) as i64), (x.0, i(k), (c * k) as i64), (out.0, i(k), (m * k) as i64), i(p)).expect("16-bit GEMM dW");
        } else if p == 1 {
            gpu.gemm_f32(dy, x, out, m, k, n, 1.0, beta, true, false).expect("GEMM dW");
        } else {
            let c = n / p;
            sgemm_strided_batched(gpu.blas(), true, false, i(m), i(k), i(c), 1.0, beta,
                dy.0 as *const c_void as *const f32, i(m), (c * m) as i64, x.0 as *const f32, i(k), (c * k) as i64,
                out.0 as *mut f32, i(k), (m * k) as i64, i(p)).expect("GEMM dW (parts)");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_round_trip_and_lookup() {
        let t = format!("{} 8192 512 256 2 4 16\nother 8192 256 256 1 1 1\n", iara_kernels::GPU_ARCH);
        let p = GemmPlan::parse(&t).unwrap();
        assert_eq!(p.get(Precision::F32, 8192, 512, 256), Some(Parts { fwd: 2, dx: 4, dw: 16 }));
        assert_eq!(p.get(Precision::F32, 8192, 256, 256), None, "other architectures do not apply");
        assert_eq!(p.get(Precision::Fp16, 8192, 512, 256), None, "other formats do not apply");
        assert_eq!(GemmPlan::parse(&p.to_text()).unwrap().to_text(), p.to_text());
        assert!(GemmPlan::parse("gfx 100 2 2 3 1 1").is_err(), "parts must divide N");
        GemmPlan::built_in();
    }

    #[test]
    fn unlisted_16_bit_sizes_reuse_slice_lengths() {
        let t = format!("{0}/fp16 8192 512 256 8 2 4\n{0}/fp16 32768 512 256 2 1 32\n{0} 8192 512 256 2 2 2\n", iara_kernels::GPU_ARCH);
        let p = GemmPlan::parse(&t).unwrap();
        let at = |prec, n| p.parts(prec, n, 512, 256);
        assert_eq!(at(Precision::Fp16, 8192), Some(Parts { fwd: 8, dx: 2, dw: 4 }), "listed");
        assert_eq!(at(Precision::Fp16, 65536), Some(Parts { fwd: 4, dx: 2, dw: 64 }), "slices of 16384, 32768, 1024");
        assert_eq!(at(Precision::Fp16, 3072), Some(Parts { fwd: 3, dx: 1, dw: 1 }), "slices longer than n");
        assert_eq!(at(Precision::Fp16, 1 << 20).unwrap().dw, 128, "capped");
        assert_eq!(at(Precision::F32, 65536), None, "F32 keeps plain products");
        assert_eq!(at(Precision::Bf16, 8192), None);
        for n in [1, 7 * 1024, 5000, 65536, 100_000] {
            let q = at(Precision::Fp16, n).unwrap();
            assert!([q.fwd, q.dx, q.dw].iter().all(|p| *p > 0 && n % p == 0), "{n}: {q:?}");
        }
    }
}
