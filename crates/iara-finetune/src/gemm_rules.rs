//! Row slicing of F16 matrix products.
//!
//! rocBLAS picks its kernel by problem shape, and for a few shapes the choice
//! is about half as fast as the same product cut into row slices. The table is
//! fixed (measured with `examples/gemm_bench.rs`): choosing by timings taken
//! during a run would break same-seed determinism.

/// `(architecture, rows m, columns n, inner k, slices)`.
const RULES: &[(&str, usize, usize, usize, usize)] = &[
    // RX 6750 XT (gfx1031 run as gfx1030): 9.3 -> 18.0 TFLOPS.
    ("gfx1030", 4096, 896, 9728, 2),
];

/// Number of row slices for an `[m, k] @ [k, n]` product (1 = whole).
pub fn slices(m: usize, n: usize, k: usize) -> usize {
    RULES.iter().find(|r| r.0 == iara_kernels::GPU_ARCH && (r.1, r.2, r.3) == (m, n, k)).map_or(1, |r| r.4)
}
