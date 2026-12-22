//! hipBLAS GEMM wrappers and hipSOLVER dense linear algebra (QR, SVD).

#![allow(clippy::too_many_arguments)]

use crate::error::{blas_check, solver_check, HipError, Result};
use crate::ffi;
use crate::memory::{hip_free, hip_malloc};
use std::ffi::c_void;

// ═══════════════════════════════════════════════════════════════════════════
// hipBLAS
// ═══════════════════════════════════════════════════════════════════════════

/// RAII handle for a hipBLAS context.
pub struct BlasHandle {
    raw: ffi::hipblasHandle_t,
}

unsafe impl Send for BlasHandle {}
unsafe impl Sync for BlasHandle {}

impl BlasHandle {
    /// Create a new hipBLAS context.
    pub fn new() -> Result<Self> {
        let mut handle = std::ptr::null_mut();
        unsafe { blas_check(ffi::hipblasCreate(&mut handle))? };
        Ok(Self { raw: handle })
    }

    /// Route subsequent hipBLAS operations through `stream`.
    ///
    /// # Safety
    /// `stream` must be null (the default stream) or a live HIP stream that
    /// outlives every hipBLAS call made through this handle until the stream is
    /// changed again. hipBLAS dereferences it; a dangling handle is undefined
    /// behaviour.
    pub unsafe fn set_stream(&self, stream: ffi::hipStream_t) -> Result<()> {
        unsafe { blas_check(ffi::hipblasSetStream(self.raw, stream)) }
    }

    /// Raw handle.
    pub fn as_raw(&self) -> ffi::hipblasHandle_t {
        self.raw
    }
}

impl Drop for BlasHandle {
    fn drop(&mut self) {
        unsafe {
            ffi::hipblasDestroy(self.raw);
        }
    }
}

// ── GEMM wrappers ───────────────────────────────────────────────────────────

/// Mixed-precision GEMM: BF16 x BF16 -> F32.
///
/// Row-major: `C[m, n] = alpha * A[m, k] * B^T[n, k] + beta * C[m, n]`.
/// A and B are BF16 (stored as `u16`), C is F32.
///
/// hipBLAS is column-major so we swap A/B and use OP_T internally.
///
/// # Safety
/// All pointers must be valid device allocations of the correct size.
pub unsafe fn gemm_bf16_f32(
    handle: &BlasHandle,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    beta: f32,
    a_bf16: *const u16,
    b_bf16: *const u16,
    c_f32: *mut f32,
) -> Result<()> {
    unsafe {
        blas_check(ffi::hipblasGemmEx(
            handle.raw,
            ffi::HIPBLAS_OP_T,
            ffi::HIPBLAS_OP_N,
            n,
            m,
            k,
            &alpha as *const f32 as *const c_void,
            b_bf16 as *const c_void,
            ffi::HIP_R_16BF,
            k,
            a_bf16 as *const c_void,
            ffi::HIP_R_16BF,
            k,
            &beta as *const f32 as *const c_void,
            c_f32 as *mut c_void,
            ffi::HIP_R_32F,
            n,
            ffi::HIPBLAS_COMPUTE_32F,
            ffi::HIPBLAS_GEMM_DEFAULT,
        ))
    }
}

/// General strided F32 GEMM with custom leading dimensions.
///
/// Row-major: `C[m, n] = alpha * op(A) * op(B) + beta * C`.
///
/// # Safety
/// All pointers must be valid device allocations of the correct size.
pub unsafe fn sgemm_strided(
    handle: &BlasHandle,
    trans_a: bool,
    trans_b: bool,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    beta: f32,
    a: *const f32,
    lda: i32,
    b: *const f32,
    ldb: i32,
    c: *mut f32,
    ldc: i32,
) -> Result<()> {
    // Row-major -> col-major: swap A<->B, transpose flags map directly.
    let ta = if trans_b {
        ffi::HIPBLAS_OP_T
    } else {
        ffi::HIPBLAS_OP_N
    };
    let tb = if trans_a {
        ffi::HIPBLAS_OP_T
    } else {
        ffi::HIPBLAS_OP_N
    };
    unsafe {
        blas_check(ffi::hipblasGemmEx(
            handle.raw,
            ta,
            tb,
            n,
            m,
            k,
            &alpha as *const f32 as *const c_void,
            b as *const c_void,
            ffi::HIP_R_32F,
            ldb,
            a as *const c_void,
            ffi::HIP_R_32F,
            lda,
            &beta as *const f32 as *const c_void,
            c as *mut c_void,
            ffi::HIP_R_32F,
            ldc,
            ffi::HIPBLAS_COMPUTE_32F,
            ffi::HIPBLAS_GEMM_DEFAULT,
        ))
    }
}

/// Strided batched F32 GEMM: `batch_count` independent m x n x k GEMMs.
///
/// Row-major: `C[b, m, n] = alpha * op(A[b]) * op(B[b]) + beta * C[b]`.
///
/// # Safety
/// All pointers must be valid device allocations of the correct size.
pub unsafe fn sgemm_strided_batched(
    handle: &BlasHandle,
    trans_a: bool,
    trans_b: bool,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    beta: f32,
    a: *const f32,
    lda: i32,
    stride_a: i64,
    b: *const f32,
    ldb: i32,
    stride_b: i64,
    c: *mut f32,
    ldc: i32,
    stride_c: i64,
    batch_count: i32,
) -> Result<()> {
    let ta = if trans_b {
        ffi::HIPBLAS_OP_T
    } else {
        ffi::HIPBLAS_OP_N
    };
    let tb = if trans_a {
        ffi::HIPBLAS_OP_T
    } else {
        ffi::HIPBLAS_OP_N
    };
    unsafe {
        blas_check(ffi::hipblasSgemmStridedBatched(
            handle.raw,
            ta,
            tb,
            n,
            m,
            k,
            &alpha as *const f32,
            b,
            ldb,
            stride_b,
            a,
            lda,
            stride_a,
            &beta as *const f32,
            c,
            ldc,
            stride_c,
            batch_count,
        ))
    }
}

/// Pure F32 GEMM (no leading-dimension control).
///
/// Row-major: `C[m, n] = alpha * A[m, k] * B^T[n, k] + beta * C[m, n]`.
///
/// # Safety
/// All pointers must be valid device allocations of the correct size.
pub unsafe fn sgemm(
    handle: &BlasHandle,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    beta: f32,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
) -> Result<()> {
    unsafe {
        blas_check(ffi::hipblasGemmEx(
            handle.raw,
            ffi::HIPBLAS_OP_T,
            ffi::HIPBLAS_OP_N,
            n,
            m,
            k,
            &alpha as *const f32 as *const c_void,
            b as *const c_void,
            ffi::HIP_R_32F,
            k,
            a as *const c_void,
            ffi::HIP_R_32F,
            k,
            &beta as *const f32 as *const c_void,
            c as *mut c_void,
            ffi::HIP_R_32F,
            n,
            ffi::HIPBLAS_COMPUTE_32F,
            ffi::HIPBLAS_GEMM_DEFAULT,
        ))
    }
}

// ── Half-precision GEMM ─────────────────────────────────────────────────────

/// 16-bit element type of a half-precision GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfType {
    /// IEEE binary16.
    F16,
    /// bfloat16 (upper half of an F32).
    Bf16,
}

type GemmStridedBatchedExFn = unsafe extern "C" fn(
    *mut c_void, i32, i32, i32, i32, i32, // handle, op A, op B, m, n, k
    *const c_void, *const c_void, i32, i32, i64, // alpha, A, type, lda, stride
    *const c_void, i32, i32, i64, // B, type, ldb, stride
    *const c_void, *mut c_void, i32, i32, i64, // beta, C, type, ldc, stride
    i32, i32, i32, // batch count, compute type, algorithm
) -> i32;

/// `hipblasGemmStridedBatchedEx`, resolved once. `None` if hipBLAS is missing
/// or too old (the function exists since ROCm 5.x).
fn gemm_strided_batched_ex_fn() -> Option<GemmStridedBatchedExFn> {
    static F: std::sync::OnceLock<Option<GemmStridedBatchedExFn>> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        // Loads hipBLAS with RTLD_GLOBAL, which makes its symbols visible below.
        crate::dynload::blas().ok()?;
        let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"hipblasGemmStridedBatchedEx".as_ptr()) };
        // SAFETY: the signature above is the one declared in hipblas.h.
        (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, GemmStridedBatchedExFn>(p) })
    })
}

/// Strided batched GEMM with 16-bit inputs and output and F32 sums:
/// `batch_count` products in one call.
///
/// Row-major: `C[q] = op(A[q]) @ op(B[q]) + beta * C[q]`, `beta` is 0 or 1.
/// Leading dimensions and strides count elements. A stride of 0 shares the operand.
///
/// # Safety
/// All pointers must be valid device allocations of the correct size and type.
pub unsafe fn gemm_half_strided_batched(
    handle: &BlasHandle,
    half: HalfType,
    (trans_a, trans_b): (bool, bool),
    (m, n, k): (i32, i32, i32),
    accumulate: bool,
    (a, lda, stride_a): (*const c_void, i32, i64),
    (b, ldb, stride_b): (*const c_void, i32, i64),
    (c, ldc, stride_c): (*mut c_void, i32, i64),
    batch_count: i32,
) -> Result<()> {
    let Some(f) = gemm_strided_batched_ex_fn() else {
        return Err(HipError::Hip { code: -1, msg: "hipblasGemmStridedBatchedEx is not available".into() });
    };
    let ty = match half {
        HalfType::F16 => ffi::HIP_R_16F,
        HalfType::Bf16 => ffi::HIP_R_16BF,
    };
    let op = |t: bool| if t { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
    // alpha and beta have the compute type.
    let (one, zero) = (1.0f32, 0.0f32);
    let beta = if accumulate { &one } else { &zero };
    // Row-major -> col-major: swap A<->B, transpose flags map directly.
    let call = || unsafe {
        f(handle.raw, op(trans_b), op(trans_a), n, m, k,
            &one as *const f32 as *const c_void, b, ty, ldb, stride_b, a, ty, lda, stride_a,
            beta as *const f32 as *const c_void, c, ty, ldc, stride_c,
            batch_count, ffi::HIPBLAS_COMPUTE_32F, ffi::HIPBLAS_GEMM_DEFAULT)
    };
    let status = if crate::kprof::enabled() {
        crate::kprof::measure(crate::kprof::Key::Gemm { ty: ty as i32, ta: trans_b, tb: trans_a, m: n, n: m, k, batch: batch_count }, call)
    } else {
        call()
    };
    blas_check(status)
}
// ═══════════════════════════════════════════════════════════════════════════
// hipSOLVER
// ═══════════════════════════════════════════════════════════════════════════

/// RAII handle for a hipSOLVER dense context.
pub struct SolverHandle {
    raw: ffi::hipsolverDnHandle_t,
}

unsafe impl Send for SolverHandle {}
unsafe impl Sync for SolverHandle {}

impl SolverHandle {
    /// Create a new hipSOLVER context.
    pub fn new() -> Result<Self> {
        let mut handle: ffi::hipsolverDnHandle_t = std::ptr::null_mut();
        unsafe { solver_check(ffi::hipsolverDnCreate(&mut handle))? };
        Ok(Self { raw: handle })
    }

    /// Route subsequent solver operations through `stream`.
    ///
    /// # Safety
    /// `stream` must be null (the default stream) or a live HIP stream that
    /// outlives every hipSOLVER call made through this handle until the stream
    /// is changed again.
    pub unsafe fn set_stream(&self, stream: ffi::hipStream_t) -> Result<()> {
        unsafe { solver_check(ffi::hipsolverDnSetStream(self.raw, stream)) }
    }

    /// Raw handle.
    pub fn as_raw(&self) -> ffi::hipsolverDnHandle_t {
        self.raw
    }
}

impl Drop for SolverHandle {
    fn drop(&mut self) {
        unsafe {
            ffi::hipsolverDnDestroy(self.raw);
        }
    }
}

// ── QR factorisation ────────────────────────────────────────────────────────

/// QR factorisation: `A = Q * R`, materialising Q explicitly.
///
/// **Layout**: column-major. `a_device` is `m x n` (lda = m). On return,
/// `q_out` holds the orthonormal Q (`m x min(m,n)`, column-major).
/// `A` is overwritten during computation.
///
/// # Safety
/// `a_device` and `q_out` must be valid device pointers with capacity for
/// `m * n` f32 elements.
pub unsafe fn qr_f32(
    handle: &SolverHandle,
    m: i32,
    n: i32,
    a_device: *mut f32,
    q_out: *mut f32,
) -> Result<()> {
    if m < 0 || n < 0 {
        return Err(HipError::Hip {
            code: 0,
            msg: "qr_f32: negative dims".into(),
        });
    }
    let k = m.min(n);
    let total = (m as usize) * (n as usize);

    unsafe {
        // Copy A into q_out so the factorisation operates on the copy.
        crate::error::hip_check(ffi::hipMemcpy(
            q_out as *mut c_void,
            a_device as *const c_void,
            total * std::mem::size_of::<f32>(),
            ffi::HIP_MEMCPY_D2D,
        ))?;

        let mut lwork: i32 = 0;
        solver_check(ffi::hipsolverDnSgeqrf_bufferSize(
            handle.raw, m, n, q_out, m, &mut lwork,
        ))?;

        let work = hip_malloc::<f32>(lwork.max(1) as usize)?;
        let tau = hip_malloc::<f32>(k.max(1) as usize)?;
        let dev_info = hip_malloc::<i32>(1)?;

        let r_geqrf = solver_check(ffi::hipsolverDnSgeqrf(
            handle.raw, m, n, q_out, m, tau, work, lwork, dev_info,
        ));

        if let Err(e) = r_geqrf {
            let _ = hip_free(work);
            let _ = hip_free(tau);
            let _ = hip_free(dev_info);
            return Err(e);
        }

        // ORGQR: form explicit Q from Householder reflectors.
        let mut lwork2: i32 = 0;
        let r_bs2 = solver_check(ffi::hipsolverDnSorgqr_bufferSize(
            handle.raw, m, k, k, q_out, m, tau, &mut lwork2,
        ));
        if let Err(e) = r_bs2 {
            let _ = hip_free(work);
            let _ = hip_free(tau);
            let _ = hip_free(dev_info);
            return Err(e);
        }

        let work2 = if lwork2 > lwork {
            let _ = hip_free(work);
            match hip_malloc::<f32>(lwork2.max(1) as usize) {
                Ok(p) => p,
                Err(e) => {
                    let _ = hip_free(tau);
                    let _ = hip_free(dev_info);
                    return Err(e);
                }
            }
        } else {
            work
        };

        let r_orgqr = solver_check(ffi::hipsolverDnSorgqr(
            handle.raw, m, k, k, q_out, m, tau, work2, lwork2, dev_info,
        ));

        let _ = hip_free(work2);
        let _ = hip_free(tau);
        let _ = hip_free(dev_info);

        r_orgqr
    }
}

// ── SVD ─────────────────────────────────────────────────────────────────────

/// Thin SVD: `A = U * diag(S) * V^T`.
///
/// **Layout**: column-major. `a_device` is `m x n` (lda = m).
/// Uses `jobu='S'`, `jobvt='S'` (thin form):
/// - `u_out`: column-major `m x min(m,n)` (ldu = m)
/// - `s_out`: `min(m,n)` singular values, non-increasing
/// - `vt_out`: column-major `min(m,n) x n` (ldvt = min(m,n))
///
/// `A` is destroyed in-place.
///
/// # Safety
/// All pointers must be valid device allocations with the documented sizes.
pub unsafe fn svd_f32(
    handle: &SolverHandle,
    m: i32,
    n: i32,
    a_device: *mut f32,
    u_out: *mut f32,
    s_out: *mut f32,
    vt_out: *mut f32,
) -> Result<()> {
    if m < 0 || n < 0 {
        return Err(HipError::Hip {
            code: 0,
            msg: "svd_f32: negative dims".into(),
        });
    }
    let k = m.min(n);

    unsafe {
        let mut lwork: i32 = 0;
        solver_check(ffi::hipsolverDnSgesvd_bufferSize(
            handle.raw, m, n, &mut lwork,
        ))?;

        let work = hip_malloc::<f32>(lwork.max(1) as usize)?;
        let dev_info = hip_malloc::<i32>(1)?;

        let status = solver_check(ffi::hipsolverDnSgesvd(
            handle.raw,
            b'S' as i8,
            b'S' as i8,
            m,
            n,
            a_device,
            m,
            s_out,
            u_out,
            m,
            vt_out,
            k,
            work,
            lwork,
            std::ptr::null_mut(),
            dev_info,
        ));

        let _ = hip_free(work);
        let _ = hip_free(dev_info);

        status
    }
}
