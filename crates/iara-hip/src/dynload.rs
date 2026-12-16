//! Runtime dynamic loading of HIP, hipBLAS and hipSOLVER via `dlopen`.
//!
//! No link-time dependency on `libamdhip64`, `libhipblas` or `libhipsolver`.
//! Libraries are loaded lazily on first use; if ROCm is not installed,
//! functions return [`HipError::NotAvailable`] instead of crashing.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::OnceLock;

use crate::error::HipError;
use crate::ffi::HipDeviceProperties;

// ── dlopen / dlsym wrappers ────────────────────────────────────────────────

/// Raw handle returned by `dlopen`.
type DlHandle = *mut c_void;

const RTLD_NOW: c_int = 0x2;
const RTLD_GLOBAL: c_int = 0x100;

unsafe fn dl_open(name: &CStr) -> DlHandle {
    unsafe { libc::dlopen(name.as_ptr(), RTLD_NOW | RTLD_GLOBAL) }
}

unsafe fn dl_sym(handle: DlHandle, name: &CStr) -> *mut c_void {
    unsafe { libc::dlsym(handle, name.as_ptr()) }
}

#[allow(dead_code)]
unsafe fn dl_close(handle: DlHandle) {
    if !handle.is_null() {
        unsafe { libc::dlclose(handle); }
    }
}

fn dl_error() -> String {
    // SAFETY: dlerror returns a pointer to a human-readable string or null.
    let p = unsafe { libc::dlerror() };
    if p.is_null() {
        "unknown dlopen error".into()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Load a required symbol from a library handle. Returns the transmuted
/// function pointer or an error message.
unsafe fn require_sym<T: Copy>(handle: DlHandle, name: &str) -> Result<T, String> {
    let c_name = CString::new(name).map_err(|e| format!("bad symbol name {name}: {e}"))?;
    // Clear any stale error.
    let _ = unsafe { libc::dlerror() };
    let ptr = unsafe { dl_sym(handle, &c_name) };
    if ptr.is_null() {
        let err = dl_error();
        return Err(format!("dlsym({name}): {err}"));
    }
    // SAFETY: caller guarantees T matches the ABI of the loaded symbol.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

// ── HipRuntime ─────────────────────────────────────────────────────────────

/// Loaded HIP runtime — function pointers resolved from `libamdhip64.so`.
pub struct HipRuntime {
    _handle: DlHandle,

    // Device management
    pub(crate) fn_get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    pub(crate) fn_set_device: unsafe extern "C" fn(c_int) -> c_int,
    pub(crate) fn_device_synchronize: unsafe extern "C" fn() -> c_int,
    pub(crate) fn_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int,
    pub(crate) fn_get_device_properties:
        unsafe extern "C" fn(*mut HipDeviceProperties, c_int) -> c_int,
    pub(crate) fn_get_error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    pub(crate) fn_set_device_flags: unsafe extern "C" fn(u32) -> c_int,
    pub(crate) fn_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,

    // Memory
    pub(crate) fn_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    pub(crate) fn_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> c_int,
    pub(crate) fn_host_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int,
    pub(crate) fn_memset_async:
        unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> c_int,
    pub(crate) fn_memcpy:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    pub(crate) fn_memcpy_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int,

    // Streams
    pub(crate) fn_stream_create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub(crate) fn_stream_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_stream_synchronize: unsafe extern "C" fn(*mut c_void) -> c_int,

    // Events
    pub(crate) fn_event_create_with_flags: unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int,
    pub(crate) fn_event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    pub(crate) fn_event_synchronize: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_event_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_event_elapsed_time:
        unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int,

    // Modules / kernels
    pub(crate) fn_module_load_data:
        unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
    pub(crate) fn_module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_char) -> c_int,
    pub(crate) fn_module_unload: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_module_get_function:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int,
    pub(crate) fn_kernel_name_ref: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    pub(crate) fn_module_launch_kernel: unsafe extern "C" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,

    // Graph capture and replay
    pub(crate) fn_stream_begin_capture: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    pub(crate) fn_stream_end_capture:
        unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,
    pub(crate) fn_graph_instantiate: unsafe extern "C" fn(
        *mut *mut c_void,
        *mut c_void,
        *mut *mut c_void,
        *mut c_char,
        usize,
    ) -> c_int,
    pub(crate) fn_graph_launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    pub(crate) fn_graph_exec_update: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut *mut c_void,
        *mut c_int,
    ) -> c_int,
    pub(crate) fn_graph_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_graph_exec_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
}

// SAFETY: HipRuntime is a bag of function pointers resolved from a shared
// library. The HIP C API is thread-safe for distinct streams/resources.
unsafe impl Send for HipRuntime {}
unsafe impl Sync for HipRuntime {}

impl Drop for HipRuntime {
    fn drop(&mut self) {
        // We intentionally do NOT dlclose the HIP runtime: the AMD driver
        // creates internal threads and GPU state that cannot be torn down
        // safely from a library destructor.
    }
}

impl HipRuntime {
    /// Try to load `libamdhip64.so` from the system.
    fn load() -> Result<Self, String> {
        let candidates: &[&str] = &[
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so.5",
            "/opt/rocm/lib/libamdhip64.so",
        ];

        let mut handle: DlHandle = ptr::null_mut();
        let mut last_err = String::new();

        for &name in candidates {
            let c_name = CString::new(name).unwrap();
            // SAFETY: dlopen with RTLD_NOW resolves all symbols eagerly.
            let h = unsafe { dl_open(&c_name) };
            if !h.is_null() {
                handle = h;
                break;
            }
            last_err = dl_error();
        }

        if handle.is_null() {
            return Err(format!(
                "failed to load libamdhip64.so: {last_err}. \
                 Is ROCm installed? Expected at /opt/rocm/lib/ or in LD_LIBRARY_PATH."
            ));
        }

        macro_rules! sym {
            ($name:expr) => {
                // SAFETY: handle is live; function type matches the HIP C ABI.
                unsafe { require_sym(handle, $name)? }
            };
        }

        Ok(Self {
            _handle: handle,
            fn_get_device_count: sym!("hipGetDeviceCount"),
            fn_set_device: sym!("hipSetDevice"),
            fn_device_synchronize: sym!("hipDeviceSynchronize"),
            fn_mem_get_info: sym!("hipMemGetInfo"),
            fn_get_device_properties: sym!("hipGetDeviceProperties"),
            fn_get_error_string: sym!("hipGetErrorString"),
            fn_set_device_flags: sym!("hipSetDeviceFlags"),
            fn_device_get_attribute: sym!("hipDeviceGetAttribute"),
            fn_malloc: sym!("hipMalloc"),
            fn_free: sym!("hipFree"),
            fn_host_malloc: sym!("hipHostMalloc"),
            fn_host_free: sym!("hipHostFree"),
            fn_memset: sym!("hipMemset"),
            fn_memset_async: sym!("hipMemsetAsync"),
            fn_memcpy: sym!("hipMemcpy"),
            fn_memcpy_async: sym!("hipMemcpyAsync"),
            fn_stream_create: sym!("hipStreamCreate"),
            fn_stream_destroy: sym!("hipStreamDestroy"),
            fn_stream_synchronize: sym!("hipStreamSynchronize"),
            fn_event_create_with_flags: sym!("hipEventCreateWithFlags"),
            fn_event_record: sym!("hipEventRecord"),
            fn_event_synchronize: sym!("hipEventSynchronize"),
            fn_event_destroy: sym!("hipEventDestroy"),
            fn_event_elapsed_time: sym!("hipEventElapsedTime"),
            fn_kernel_name_ref: sym!("hipKernelNameRef"),
            fn_module_load_data: sym!("hipModuleLoadData"),
            fn_module_load: sym!("hipModuleLoad"),
            fn_module_unload: sym!("hipModuleUnload"),
            fn_module_get_function: sym!("hipModuleGetFunction"),
            fn_module_launch_kernel: sym!("hipModuleLaunchKernel"),
            fn_stream_begin_capture: sym!("hipStreamBeginCapture"),
            fn_stream_end_capture: sym!("hipStreamEndCapture"),
            fn_graph_instantiate: sym!("hipGraphInstantiate"),
            fn_graph_launch: sym!("hipGraphLaunch"),
            fn_graph_exec_update: sym!("hipGraphExecUpdate"),
            fn_graph_destroy: sym!("hipGraphDestroy"),
            fn_graph_exec_destroy: sym!("hipGraphExecDestroy"),
        })
    }
}

// ── BlasRuntime ────────────────────────────────────────────────────────────

/// Loaded hipBLAS — function pointers resolved from `libhipblas.so`.
pub struct BlasRuntime {
    _handle: DlHandle,

    pub(crate) fn_create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub(crate) fn_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_set_stream: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,

    pub(crate) fn_gemm_ex: unsafe extern "C" fn(
        *mut c_void, // handle
        c_int,       // transa
        c_int,       // transb
        c_int,       // m
        c_int,       // n
        c_int,       // k
        *const c_void, // alpha
        *const c_void, // A
        c_int,       // a_type
        c_int,       // lda
        *const c_void, // B
        c_int,       // b_type
        c_int,       // ldb
        *const c_void, // beta
        *mut c_void, // C
        c_int,       // c_type
        c_int,       // ldc
        c_int,       // compute_type
        c_int,       // algo
    ) -> c_int,

    pub(crate) fn_sgemm_strided_batched: unsafe extern "C" fn(
        *mut c_void, // handle
        c_int,       // transa
        c_int,       // transb
        c_int,       // m
        c_int,       // n
        c_int,       // k
        *const f32,  // alpha
        *const f32,  // A
        c_int,       // lda
        i64,         // stride_a
        *const f32,  // B
        c_int,       // ldb
        i64,         // stride_b
        *const f32,  // beta
        *mut f32,    // C
        c_int,       // ldc
        i64,         // stride_c
        c_int,       // batch_count
    ) -> c_int,
}

unsafe impl Send for BlasRuntime {}
unsafe impl Sync for BlasRuntime {}

impl BlasRuntime {
    fn load() -> Result<Self, String> {
        let candidates: &[&str] = &[
            "libhipblas.so",
            "libhipblas.so.3",
            "libhipblas.so.2",
            "libhipblas.so.1",
            "/opt/rocm/lib/libhipblas.so",
        ];

        let mut handle: DlHandle = ptr::null_mut();
        let mut last_err = String::new();

        for &name in candidates {
            let c_name = CString::new(name).unwrap();
            let h = unsafe { dl_open(&c_name) };
            if !h.is_null() {
                handle = h;
                break;
            }
            last_err = dl_error();
        }

        if handle.is_null() {
            return Err(format!(
                "failed to load libhipblas.so: {last_err}. \
                 Is ROCm installed with hipBLAS?"
            ));
        }

        macro_rules! sym {
            ($name:expr) => {
                unsafe { require_sym(handle, $name)? }
            };
        }

        Ok(Self {
            _handle: handle,
            fn_create: sym!("hipblasCreate"),
            fn_destroy: sym!("hipblasDestroy"),
            fn_set_stream: sym!("hipblasSetStream"),
            fn_gemm_ex: sym!("hipblasGemmEx"),
            fn_sgemm_strided_batched: sym!("hipblasSgemmStridedBatched"),
        })
    }
}

// ── SolverRuntime ──────────────────────────────────────────────────────────

/// Loaded hipSOLVER — function pointers resolved from `libhipsolver.so`.
pub struct SolverRuntime {
    _handle: DlHandle,

    pub(crate) fn_create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub(crate) fn_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub(crate) fn_set_stream: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,

    // QR
    pub(crate) fn_sgeqrf_buffer_size:
        unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int,
    pub(crate) fn_sgeqrf: unsafe extern "C" fn(
        *mut c_void, c_int, c_int, *mut f32, c_int, *mut f32, *mut f32, c_int, *mut c_int,
    ) -> c_int,

    // orgqr
    pub(crate) fn_sorgqr_buffer_size: unsafe extern "C" fn(
        *mut c_void, c_int, c_int, c_int, *mut f32, c_int, *const f32, *mut c_int,
    ) -> c_int,
    pub(crate) fn_sorgqr: unsafe extern "C" fn(
        *mut c_void, c_int, c_int, c_int, *mut f32, c_int, *const f32, *mut f32, c_int, *mut c_int,
    ) -> c_int,

    // SVD
    pub(crate) fn_sgesvd_buffer_size:
        unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_int) -> c_int,
    pub(crate) fn_sgesvd: unsafe extern "C" fn(
        *mut c_void,
        i8,
        i8,
        c_int,
        c_int,
        *mut f32,
        c_int,
        *mut f32,
        *mut f32,
        c_int,
        *mut f32,
        c_int,
        *mut f32,
        c_int,
        *mut f32,
        *mut c_int,
    ) -> c_int,
}

unsafe impl Send for SolverRuntime {}
unsafe impl Sync for SolverRuntime {}

impl SolverRuntime {
    fn load() -> Result<Self, String> {
        let candidates: &[&str] = &[
            "libhipsolver.so",
            "libhipsolver.so.1",
            "libhipsolver.so.0",
        ];

        let mut handle: DlHandle = ptr::null_mut();
        let mut last_err = String::new();

        for &name in candidates {
            let c_name = CString::new(name).unwrap();
            let h = unsafe { dl_open(&c_name) };
            if !h.is_null() {
                handle = h;
                break;
            }
            last_err = dl_error();
        }

        if handle.is_null() {
            return Err(format!(
                "failed to load libhipsolver.so: {last_err}. \
                 Is ROCm installed with hipSOLVER?"
            ));
        }

        macro_rules! sym {
            ($name:expr) => {
                unsafe { require_sym(handle, $name)? }
            };
        }

        Ok(Self {
            _handle: handle,
            fn_create: sym!("hipsolverDnCreate"),
            fn_destroy: sym!("hipsolverDnDestroy"),
            fn_set_stream: sym!("hipsolverDnSetStream"),
            fn_sgeqrf_buffer_size: sym!("hipsolverDnSgeqrf_bufferSize"),
            fn_sgeqrf: sym!("hipsolverDnSgeqrf"),
            fn_sorgqr_buffer_size: sym!("hipsolverDnSorgqr_bufferSize"),
            fn_sorgqr: sym!("hipsolverDnSorgqr"),
            fn_sgesvd_buffer_size: sym!("hipsolverDnSgesvd_bufferSize"),
            fn_sgesvd: sym!("hipsolverDnSgesvd"),
        })
    }
}

// ── Lazy global singletons ─────────────────────────────────────────────────

static HIP_RUNTIME: OnceLock<Result<HipRuntime, String>> = OnceLock::new();
static BLAS_RUNTIME: OnceLock<Result<BlasRuntime, String>> = OnceLock::new();
static SOLVER_RUNTIME: OnceLock<Result<SolverRuntime, String>> = OnceLock::new();

/// Get the lazily-loaded HIP runtime, or an error if ROCm is not available.
pub fn hip() -> Result<&'static HipRuntime, HipError> {
    HIP_RUNTIME
        .get_or_init(HipRuntime::load)
        .as_ref()
        .map_err(|msg| HipError::NotAvailable { msg: msg.clone() })
}

/// Get the lazily-loaded hipBLAS runtime, or an error if not available.
pub fn blas() -> Result<&'static BlasRuntime, HipError> {
    BLAS_RUNTIME
        .get_or_init(BlasRuntime::load)
        .as_ref()
        .map_err(|msg| HipError::NotAvailable { msg: msg.clone() })
}

/// Get the lazily-loaded hipSOLVER runtime, or an error if not available.
pub fn solver() -> Result<&'static SolverRuntime, HipError> {
    SOLVER_RUNTIME
        .get_or_init(SolverRuntime::load)
        .as_ref()
        .map_err(|msg| HipError::NotAvailable { msg: msg.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_load_returns_result() {
        // This test does not require ROCm: it just verifies the lazy
        // loading path runs without panicking. On a machine without ROCm,
        // the result will be Err.
        let result = hip();
        // Either Ok (ROCm present) or Err(NotAvailable) is fine.
        match result {
            Ok(_) => eprintln!("HIP runtime loaded successfully"),
            Err(HipError::NotAvailable { msg }) => {
                eprintln!("HIP not available (expected on CI): {msg}")
            }
            Err(other) => panic!("unexpected error variant: {other}"),
        }
    }

    #[test]
    fn blas_load_returns_result() {
        let result = blas();
        match result {
            Ok(_) => eprintln!("hipBLAS loaded successfully"),
            Err(HipError::NotAvailable { msg }) => {
                eprintln!("hipBLAS not available (expected on CI): {msg}")
            }
            Err(other) => panic!("unexpected error variant: {other}"),
        }
    }

    #[test]
    fn solver_load_returns_result() {
        let result = solver();
        match result {
            Ok(_) => eprintln!("hipSOLVER loaded successfully"),
            Err(HipError::NotAvailable { msg }) => {
                eprintln!("hipSOLVER not available (expected on CI): {msg}")
            }
            Err(other) => panic!("unexpected error variant: {other}"),
        }
    }
}
