//! Raw HIP, hipBLAS and hipSOLVER FFI bindings (no bindgen).
//!
//! Every symbol is declared manually against `libamdhip64`, `libhipblas` and
//! `libhipsolver`. Type aliases use opaque `*mut c_void` for handles so the
//! crate compiles without ROCm headers installed.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_int, c_void};

// ── Opaque handle types ─────────────────────────────────────────────────────

/// HIP module handle (loaded code object).
pub type hipModule_t = *mut c_void;
/// HIP kernel function handle.
pub type hipFunction_t = *mut c_void;
/// HIP stream handle.
pub type hipStream_t = *mut c_void;
/// HIP graph handle.
pub type hipGraph_t = *mut c_void;
/// HIP instantiated graph handle.
pub type hipGraphExec_t = *mut c_void;
/// HIP graph node handle.
pub type hipGraphNode_t = *mut c_void;
/// hipBLAS context handle.
pub type hipblasHandle_t = *mut c_void;
/// hipSOLVER dense context handle.
pub type hipsolverDnHandle_t = *mut c_void;

// ── Scalar enums as integer aliases ─────────────────────────────────────────

/// HIP error code (`0` = success).
pub type hipError_t = c_int;
/// Memory copy direction.
pub type hipMemcpyKind = c_int;
/// Stream capture mode.
pub type hipStreamCaptureMode = c_int;
/// Graph exec update result.
pub type hipGraphExecUpdateResult = c_int;
/// hipBLAS status code (`0` = success).
pub type hipblasStatus_t = c_int;
/// hipBLAS transpose operation.
pub type hipblasOperation_t = c_int;
/// HIP data type tag for mixed-precision GEMM.
pub type hipDataType = c_int;
/// hipBLAS compute precision.
pub type hipblasComputeType_t = c_int;
/// hipBLAS GEMM algorithm.
pub type hipblasGemmAlgo_t = c_int;
/// hipSOLVER status code (`0` = success).
pub type hipsolverStatus_t = c_int;

// ── HIP runtime constants ───────────────────────────────────────────────────

/// Success.
pub const HIP_SUCCESS: hipError_t = 0;
/// Host-to-device copy.
pub const HIP_MEMCPY_H2D: hipMemcpyKind = 1;
/// Device-to-host copy.
pub const HIP_MEMCPY_D2H: hipMemcpyKind = 2;
/// Device-to-device copy.
pub const HIP_MEMCPY_D2D: hipMemcpyKind = 3;
/// Relaxed stream capture (no cross-stream serialisation).
pub const HIP_CAPTURE_MODE_RELAXED: hipStreamCaptureMode = 2;

// ── hipBLAS constants (ROCm 7.x, from hipblas-common.h) ────────────────────

/// No transpose.
pub const HIPBLAS_OP_N: hipblasOperation_t = 111;
/// Transpose.
pub const HIPBLAS_OP_T: hipblasOperation_t = 112;
/// Success.
pub const HIPBLAS_STATUS_SUCCESS: hipblasStatus_t = 0;
/// 32-bit float data type.
pub const HIP_R_32F: hipDataType = 0;
/// 16-bit float data type.
pub const HIP_R_16F: hipDataType = 2;
/// bfloat16 data type.
pub const HIP_R_16BF: hipDataType = 14;
/// Compute in at least FP32 precision.
pub const HIPBLAS_COMPUTE_32F: hipblasComputeType_t = 2;
/// Default GEMM algorithm.
pub const HIPBLAS_GEMM_DEFAULT: hipblasGemmAlgo_t = 160;

// ── hipSOLVER constants ─────────────────────────────────────────────────────

/// Success.
pub const HIPSOLVER_STATUS_SUCCESS: hipsolverStatus_t = 0;

// ── Opaque device properties ────────────────────────────────────────────────

/// Raw HIP device properties struct. Layout varies by ROCm version; the first
/// 256 bytes are always the null-terminated device name.
#[repr(C, align(8))]
pub struct HipDeviceProperties {
    _data: [u8; 4096],
}

impl Default for HipDeviceProperties {
    fn default() -> Self {
        Self { _data: [0u8; 4096] }
    }
}

impl HipDeviceProperties {
    /// Extract the GPU name from the first 256 bytes.
    pub fn name(&self) -> &str {
        let end = self._data[..256]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(256);
        std::str::from_utf8(&self._data[..end]).unwrap_or("unknown")
    }
}

// ── HIP runtime ─────────────────────────────────────────────────────────────

#[link(name = "amdhip64")]
unsafe extern "C" {
    // Device management
    pub fn hipGetDeviceCount(count: *mut c_int) -> hipError_t;
    pub fn hipSetDevice(device_id: c_int) -> hipError_t;
    pub fn hipDeviceSynchronize() -> hipError_t;
    pub fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> hipError_t;
    pub fn hipGetDeviceProperties(prop: *mut HipDeviceProperties, device_id: c_int) -> hipError_t;
    pub fn hipGetErrorString(error: hipError_t) -> *const c_char;

    // Memory allocation
    pub fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> hipError_t;
    pub fn hipFree(ptr: *mut c_void) -> hipError_t;
    pub fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> hipError_t;
    pub fn hipHostFree(ptr: *mut c_void) -> hipError_t;
    pub fn hipMemset(dst: *mut c_void, value: c_int, size_bytes: usize) -> hipError_t;

    // Memory copy (synchronous)
    pub fn hipMemcpy(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: hipMemcpyKind,
    ) -> hipError_t;

    // Memory copy (asynchronous, stream-ordered)
    pub fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: hipMemcpyKind,
        stream: hipStream_t,
    ) -> hipError_t;

    // Stream management
    pub fn hipStreamCreate(stream: *mut hipStream_t) -> hipError_t;
    pub fn hipStreamDestroy(stream: hipStream_t) -> hipError_t;
    pub fn hipStreamSynchronize(stream: hipStream_t) -> hipError_t;

    // Module / kernel
    pub fn hipModuleLoadData(module: *mut hipModule_t, image: *const c_void) -> hipError_t;
    pub fn hipModuleLoad(module: *mut hipModule_t, file_name: *const c_char) -> hipError_t;
    pub fn hipModuleUnload(module: hipModule_t) -> hipError_t;
    pub fn hipModuleGetFunction(
        function: *mut hipFunction_t,
        module: hipModule_t,
        name: *const c_char,
    ) -> hipError_t;
    #[allow(clippy::too_many_arguments)]
    pub fn hipModuleLaunchKernel(
        f: hipFunction_t,
        grid_dim_x: u32,
        grid_dim_y: u32,
        grid_dim_z: u32,
        block_dim_x: u32,
        block_dim_y: u32,
        block_dim_z: u32,
        shared_mem_bytes: u32,
        stream: hipStream_t,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> hipError_t;

    // Graph capture and replay
    pub fn hipStreamBeginCapture(
        stream: hipStream_t,
        mode: hipStreamCaptureMode,
    ) -> hipError_t;
    pub fn hipStreamEndCapture(
        stream: hipStream_t,
        graph: *mut hipGraph_t,
    ) -> hipError_t;
    pub fn hipGraphInstantiate(
        graph_exec: *mut hipGraphExec_t,
        graph: hipGraph_t,
        error_node: *mut hipGraphNode_t,
        log_buffer: *mut c_char,
        buffer_size: usize,
    ) -> hipError_t;
    pub fn hipGraphLaunch(graph_exec: hipGraphExec_t, stream: hipStream_t) -> hipError_t;
    pub fn hipGraphExecUpdate(
        graph_exec: hipGraphExec_t,
        graph: hipGraph_t,
        error_node: *mut hipGraphNode_t,
        update_result: *mut hipGraphExecUpdateResult,
    ) -> hipError_t;
    pub fn hipGraphDestroy(graph: hipGraph_t) -> hipError_t;
    pub fn hipGraphExecDestroy(graph_exec: hipGraphExec_t) -> hipError_t;
}

// ── hipBLAS ─────────────────────────────────────────────────────────────────

#[link(name = "hipblas")]
unsafe extern "C" {
    pub fn hipblasCreate(handle: *mut hipblasHandle_t) -> hipblasStatus_t;
    pub fn hipblasDestroy(handle: hipblasHandle_t) -> hipblasStatus_t;
    pub fn hipblasSetStream(handle: hipblasHandle_t, stream: hipStream_t) -> hipblasStatus_t;

    #[allow(clippy::too_many_arguments)]
    pub fn hipblasGemmEx(
        handle: hipblasHandle_t,
        trans_a: hipblasOperation_t,
        trans_b: hipblasOperation_t,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: hipDataType,
        lda: c_int,
        b: *const c_void,
        b_type: hipDataType,
        ldb: c_int,
        beta: *const c_void,
        c: *mut c_void,
        c_type: hipDataType,
        ldc: c_int,
        compute_type: hipblasComputeType_t,
        algo: hipblasGemmAlgo_t,
    ) -> hipblasStatus_t;

    #[allow(clippy::too_many_arguments)]
    pub fn hipblasSgemmStridedBatched(
        handle: hipblasHandle_t,
        trans_a: hipblasOperation_t,
        trans_b: hipblasOperation_t,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const f32,
        lda: c_int,
        stride_a: i64,
        b: *const f32,
        ldb: c_int,
        stride_b: i64,
        beta: *const f32,
        c: *mut f32,
        ldc: c_int,
        stride_c: i64,
        batch_count: c_int,
    ) -> hipblasStatus_t;
}

// ── hipSOLVER ───────────────────────────────────────────────────────────────

#[link(name = "hipsolver")]
unsafe extern "C" {
    pub fn hipsolverDnCreate(handle: *mut hipsolverDnHandle_t) -> hipsolverStatus_t;
    pub fn hipsolverDnDestroy(handle: hipsolverDnHandle_t) -> hipsolverStatus_t;
    pub fn hipsolverDnSetStream(
        handle: hipsolverDnHandle_t,
        stream: hipStream_t,
    ) -> hipsolverStatus_t;

    // QR factorisation
    pub fn hipsolverDnSgeqrf_bufferSize(
        handle: hipsolverDnHandle_t,
        m: c_int,
        n: c_int,
        a: *mut f32,
        lda: c_int,
        lwork: *mut c_int,
    ) -> hipsolverStatus_t;
    #[allow(clippy::too_many_arguments)]
    pub fn hipsolverDnSgeqrf(
        handle: hipsolverDnHandle_t,
        m: c_int,
        n: c_int,
        a: *mut f32,
        lda: c_int,
        tau: *mut f32,
        work: *mut f32,
        lwork: c_int,
        dev_info: *mut c_int,
    ) -> hipsolverStatus_t;

    // Explicit Q from QR (orgqr)
    pub fn hipsolverDnSorgqr_bufferSize(
        handle: hipsolverDnHandle_t,
        m: c_int,
        n: c_int,
        k: c_int,
        a: *mut f32,
        lda: c_int,
        tau: *const f32,
        lwork: *mut c_int,
    ) -> hipsolverStatus_t;
    #[allow(clippy::too_many_arguments)]
    pub fn hipsolverDnSorgqr(
        handle: hipsolverDnHandle_t,
        m: c_int,
        n: c_int,
        k: c_int,
        a: *mut f32,
        lda: c_int,
        tau: *const f32,
        work: *mut f32,
        lwork: c_int,
        dev_info: *mut c_int,
    ) -> hipsolverStatus_t;

    // SVD
    pub fn hipsolverDnSgesvd_bufferSize(
        handle: hipsolverDnHandle_t,
        m: c_int,
        n: c_int,
        lwork: *mut c_int,
    ) -> hipsolverStatus_t;
    #[allow(clippy::too_many_arguments)]
    pub fn hipsolverDnSgesvd(
        handle: hipsolverDnHandle_t,
        jobu: i8,
        jobvt: i8,
        m: c_int,
        n: c_int,
        a: *mut f32,
        lda: c_int,
        s: *mut f32,
        u: *mut f32,
        ldu: c_int,
        vt: *mut f32,
        ldvt: c_int,
        work: *mut f32,
        lwork: c_int,
        rwork: *mut f32,
        info: *mut c_int,
    ) -> hipsolverStatus_t;
}
