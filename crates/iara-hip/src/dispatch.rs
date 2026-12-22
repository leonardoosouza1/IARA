//! GPU dispatch layer: high-level bridge between Rust code and compiled HIP kernels.
//!
//! [`GpuContext`] is initialized once per session, loading all kernel modules
//! and creating a hipBLAS handle. It exposes typed dispatch functions for
//! every kernel needed by the IARA training/inference engine.
//!
//! # Architecture
//!
//! ```text
//!   iara-tensor / iara-nn / iara-train
//!            │
//!            ▼
//!     ┌─────────────┐
//!     │  GpuContext  │  ← this module
//!     │  (dispatch)  │
//!     └──────┬──────┘
//!            │ calls
//!     ┌──────┴──────────────────────────┐
//!     │  kernel::launch / blas::sgemm   │  ← existing iara-hip infra
//!     │  ffi::hipModuleLaunchKernel     │
//!     └─────────────────────────────────┘
//! ```
//!
//! `GpuContext` does **not** depend on `iara-kernels` directly (that would
//! create a circular dependency). Instead, the caller passes compiled HSACO
//! module bytes at construction time — typically `iara_kernels::MODULES`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;

use crate::blas::BlasHandle;
use crate::error::{HipError, Result};
use crate::ffi;
use crate::kernel::{self, Args, FuncCache, Kernel, Module};

// ── GpuPtr ────────────────────────────────────────────────────────────────

/// Opaque handle to a GPU device pointer.
///
/// Wraps a raw `*mut c_void`. Untyped — the dispatch functions cast
/// internally to the correct element type. `Copy` for ergonomic passing.
///
/// Does **not** free on drop. Callers must free via [`GpuContext::free`] or
/// use a higher-level RAII wrapper (e.g., `DeviceBuffer` or `VramPool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct GpuPtr(pub *mut c_void);

impl GpuPtr {
    /// Create a null GPU pointer.
    pub fn null() -> Self {
        Self(ptr::null_mut())
    }

    /// True when the pointer is null.
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }

    /// Raw pointer, for interop with other FFI functions.
    pub fn as_raw(self) -> *mut c_void {
        self.0
    }
}

// ── GpuContext ─────────────────────────────────────────────────────────────

/// GPU context holding loaded kernel modules, cached function handles,
/// and a hipBLAS handle. Initialized once per training/inference session.
///
/// **Not `Send` or `Sync`** — GPU state is bound to the creating thread.
/// Kernel launches go through the default (null) stream, except inside
/// [`record_step`](Self::record_step), which launches on its capture stream.
pub struct GpuContext {
    /// GPU device ordinal.
    device_id: i32,
    /// hipBLAS handle for GEMM dispatch.
    /// Created on first use: kernel-only users (the quantised inference engine) never
    /// pay for loading hipBLAS/rocBLAS (time and host memory at start-up).
    blas: std::sync::OnceLock<BlasHandle>,
    /// Loaded HIP code-object modules, keyed by name (e.g. "norm", "activation").
    modules: HashMap<String, Module>,
    /// Cached kernel handles and parameter lists, keyed by name-literal address.
    func_cache: FuncCache,
    /// Wave size of the compiled kernels (32 or 64). Must match the HSACO binaries.
    wave_size: u32,
}

/// Standard block size for element-wise and grid-stride kernels.
const BLOCK: u32 = 256;

impl GpuContext {
    /// Initialize the GPU context.
    ///
    /// - Calls `hipSetDevice(device_id)`.
    /// - Creates a hipBLAS handle.
    /// - Loads each kernel module from the provided HSACO byte slices via
    ///   `hipModuleLoadData`.
    ///
    /// `kernel_modules` is typically `iara_kernels::MODULES` — passed by the
    /// caller to avoid a circular crate dependency between `iara-hip` and
    /// `iara-kernels`.
    ///
    /// `wave_size` must match the compilation target: 32 for RDNA2, 64 for CDNA.
    /// It is typically `iara_kernels::WAVE_SIZE`.
    pub fn new(
        device_id: i32,
        kernel_modules: &[(&str, &[u8])],
        wave_size: u32,
    ) -> Result<Self> {
        assert!(
            wave_size == 32 || wave_size == 64,
            "wave_size must be 32 or 64, got {wave_size}"
        );

        crate::device::set_device(device_id)?;
        crate::device::set_wait_mode(crate::device::WaitMode::from_env())?;
        kernel::set_grid_device(device_id);

        let mut modules = HashMap::with_capacity(kernel_modules.len());
        for &(name, bytes) in kernel_modules {
            let module = Module::from_bytes_named(name, bytes).map_err(|e| HipError::Hip {
                code: -1,
                msg: format!(
                    "kernel module '{name}' does not load on {}: {e}. The kernels are \
                     compiled for ONE GPU architecture: rebuild with \
                     IARA_GPU_ARCH=<arch reported by rocminfo>, and check that \
                     HSA_OVERRIDE_GFX_VERSION is unset unless the card needs it",
                    crate::device::device_info(device_id).map_or("this GPU".into(), |d| d.name),
                ),
            })?;
            modules.insert(name.to_string(), module);
        }

        Ok(Self {
            device_id,
            blas: std::sync::OnceLock::new(),
            modules,
            func_cache: FuncCache::new(),
            wave_size,
        })
    }

    /// Device ordinal this context is bound to.
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Reference to the hipBLAS handle (for direct BLAS calls).
    pub fn blas(&self) -> &BlasHandle {
        self.blas.get_or_init(|| BlasHandle::new().expect("hipBLAS handle creation failed"))
    }

    /// Wave size of the loaded kernels.
    pub fn wave_size(&self) -> u32 {
        self.wave_size
    }

    /// Block the host until all previously issued GPU work completes.
    pub fn synchronize(&self) -> Result<()> {
        crate::device::synchronize()
    }

    /// Record one step: run `body` once without executing its GPU work, and
    /// return an object that replays all of it with a single call.
    ///
    /// Covers kernel launches, hipBLAS calls, device-to-device copies and
    /// memsets. See [`RecordedStep`](crate::stream::RecordedStep) for what may
    /// be recorded and how to feed values that change per step.
    ///
    /// # Safety
    /// Same contract as [`RecordedStep::record`](crate::stream::RecordedStep::record).
    pub unsafe fn record_step<R>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<R>,
    ) -> Result<(crate::stream::RecordedStep, R)> {
        // Create the BLAS handle (lazy) before capturing: not inside the recording.
        let _ = self.blas();
        let out = unsafe {
            // SAFETY: `stream` is the capture stream that `record` keeps alive for
            // the whole closure; the handle is put back on the default stream
            // (null) before the closure returns.
            crate::stream::RecordedStep::record(|stream| {
                self.blas().set_stream(stream)?;
                let out = body(self);
                self.blas().set_stream(ptr::null_mut())?;
                out
            })
        };
        if out.is_err() {
            // `body` may have left early through the error path.
            if let Some(b) = self.blas.get() {
                // SAFETY: null is the default stream.
                let _ = unsafe { b.set_stream(ptr::null_mut()) };
            }
        }
        out
    }

    // ── Private helpers ───────────────────────────────────────────────

    /// Look up a kernel function from a loaded module, caching the result.
    ///
    /// Names are string literals: the cache compares their addresses, so a
    /// repeated launch neither allocates nor hashes a string.
    #[inline]
    fn get_func(
        &mut self,
        module_name: &'static str,
        kernel_name: &'static str,
    ) -> Result<Kernel<'static>> {
        if let Some(f) = self.func_cache.get(module_name, kernel_name) {
            return Ok(f);
        }
        let module =
            self.modules.get(module_name).ok_or_else(|| HipError::Hip {
                code: -1,
                msg: format!("kernel module '{module_name}' not loaded"),
            })?;
        let k = Kernel {
            module: module_name,
            name: kernel_name,
            func: module.get_function(kernel_name)?,
            signature: module.signature(kernel_name)?,
        };
        self.func_cache.insert(k);
        Ok(k)
    }

    /// Launch a kernel with explicit grid/block dimensions on the default stream.
    ///
    /// Every launch of this type goes through here or through
    /// [`launch_1d_kernel`](Self::launch_1d_kernel): arguments that differ from
    /// the kernel's parameter list in count or kind give an error, not a launch.
    ///
    /// # Safety
    /// `args` must contain the correct argument types in the correct order.
    /// Device pointers in the arguments must be valid.
    unsafe fn launch_kernel(
        &mut self,
        module_name: &'static str,
        kernel_name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        args: &mut Args,
    ) -> Result<()> {
        let k = self.get_func(module_name, kernel_name)?;
        unsafe { kernel::launch_kernel(&k, grid, block, shared_mem, ptr::null_mut(), args) }
    }

    /// Launch a 1-D grid-stride kernel over `n` items on the default stream.
    ///
    /// Uses [`kernel::grid_1d`] which caps the grid at
    /// [`kernel::max_grid_blocks`] (derived from the device); the grid-stride loop
    /// in the kernel handles the rest.
    ///
    /// # Safety
    /// Same requirements as [`launch_kernel`](Self::launch_kernel).
    unsafe fn launch_1d_kernel(
        &mut self,
        module_name: &'static str,
        kernel_name: &'static str,
        n: usize,
        block: u32,
        shared_mem: u32,
        args: &mut Args,
    ) -> Result<()> {
        let k = self.get_func(module_name, kernel_name)?;
        let grid = (kernel::grid_1d(n, block), 1, 1);
        unsafe { kernel::launch_kernel(&k, grid, (block, 1, 1), shared_mem, ptr::null_mut(), args) }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Memory operations
    // ═══════════════════════════════════════════════════════════════════

    /// Allocate `n` floats on the GPU via `hipMalloc`.
    ///
    /// Returns an untyped [`GpuPtr`]. The caller is responsible for freeing
    /// it with [`free`](Self::free). For arena-style allocation, use
    /// [`VramPool`](crate::pool::VramPool) instead.
    pub fn alloc_f32(&self, n: usize) -> Result<GpuPtr> {
        let ptr = unsafe { crate::memory::hip_malloc::<f32>(n)? };
        Ok(GpuPtr(ptr as *mut c_void))
    }

    /// Copy `host.len()` floats from host memory to device memory.
    ///
    /// # Safety
    /// `device` must point to an allocation large enough for `host.len()` floats.
    pub unsafe fn copy_h2d(&self, host: &[f32], device: GpuPtr) -> Result<()> {
        unsafe { crate::memory::hip_h2d(device.0 as *mut f32, host) }
    }

    /// Copy `host.len()` floats from device memory to host memory.
    ///
    /// # Safety
    /// `device` must point to at least `host.len()` valid device floats.
    pub unsafe fn copy_d2h(&self, device: GpuPtr, host: &mut [f32]) -> Result<()> {
        unsafe { crate::memory::hip_d2h(host, device.0 as *const f32) }
    }

    /// Free a device allocation previously obtained from [`alloc_f32`](Self::alloc_f32).
    ///
    /// # Safety
    /// `ptr` must have been returned by a HIP allocation function and must
    /// not be freed twice.
    pub unsafe fn free(&self, ptr: GpuPtr) -> Result<()> {
        unsafe { crate::memory::hip_free(ptr.0 as *mut u8) }
    }

    /// Allocate `n` 32-bit integers on the GPU via `hipMalloc`.
    ///
    /// Returns an untyped [`GpuPtr`]. The caller is responsible for freeing
    /// it with [`free`](Self::free).
    pub fn alloc_i32(&self, n: usize) -> Result<GpuPtr> {
        let ptr = unsafe { crate::memory::hip_malloc::<i32>(n)? };
        Ok(GpuPtr(ptr as *mut c_void))
    }

    /// Copy `host.len()` i32 values from host memory to device memory.
    ///
    /// Used for uploading token-ID buffers (`u32` IDs reinterpreted as `i32`).
    ///
    /// # Safety
    /// `device` must point to an allocation large enough for `host.len()` i32 values.
    pub unsafe fn copy_h2d_i32(&self, host: &[i32], device: GpuPtr) -> Result<()> {
        unsafe { crate::memory::hip_h2d(device.0 as *mut i32, host) }
    }

    /// Device-to-device copy of raw bytes.
    ///
    /// Wraps `hipMemcpy` with `hipMemcpyDeviceToDevice`. Use this for buffer
    /// duplication (e.g. saving the residual stream before a residual add).
    ///
    /// # Safety
    /// Both `src` and `dst` must be valid device allocations of at least
    /// `n_bytes` bytes.
    pub unsafe fn copy_d2d(&self, src: GpuPtr, dst: GpuPtr, n_bytes: usize) -> Result<()> {
        iara_contract::contract_nonnull!(n_bytes; src, dst);
        unsafe {
            crate::error::hip_check(ffi::hipMemcpy(
                dst.0,
                src.0 as *const c_void,
                n_bytes,
                ffi::HIP_MEMCPY_D2D,
            ))
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // BLAS (via hipBLAS)
    // ═══════════════════════════════════════════════════════════════════

    /// F32 matrix multiply: `C = alpha * op(A) * op(B) + beta * C`.
    ///
    /// **Row-major layout.** Dimensions (before transpose):
    /// - `A`: `m x k` (or `k x m` when `trans_a`).
    /// - `B`: `k x n` (or `n x k` when `trans_b`).
    /// - `C`: `m x n`.
    ///
    /// Uses `hipblasGemmEx` through [`crate::blas::sgemm_strided`] which
    /// handles the row-major to column-major translation internally.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f32(
        &self,
        a: GpuPtr,
        b: GpuPtr,
        c: GpuPtr,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<()> {
        let mi = i32::try_from(m).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("gemm_f32: m={m} overflows i32"),
        })?;
        let ni = i32::try_from(n).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("gemm_f32: n={n} overflows i32"),
        })?;
        let ki = i32::try_from(k).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("gemm_f32: k={k} overflows i32"),
        })?;

        // Row-major leading dimensions.
        let lda = if trans_a { mi } else { ki };
        let ldb = if trans_b { ki } else { ni };
        let ldc = ni;

        unsafe {
            crate::blas::sgemm_strided(
                self.blas(),
                trans_a,
                trans_b,
                mi,
                ni,
                ki,
                alpha,
                beta,
                a.0 as *const f32,
                lda,
                b.0 as *const f32,
                ldb,
                c.0 as *mut f32,
                ldc,
            )
        }
    }

    /// GEMV: `y[j] = dot(x, W[j,:]) + bias[j]` for single-row (M=1) decode.
    ///
    /// Much faster than hipBLAS GEMM for M=1: custom kernel with one warp
    /// per output element, float4 vectorized loads, fused bias add.
    ///
    /// Dispatches `gemv_f32` from `gemm.hip`.
    ///
    /// # Safety
    /// - `x`: `[k]` input vector.
    /// - `w`: `[n, k]` weight matrix, row-major.
    /// - `bias`: `[n]` bias vector, or null pointer to skip.
    /// - `y`: `[n]` output vector.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_f32(
        &mut self,
        x: GpuPtr,
        w: GpuPtr,
        bias: GpuPtr,
        y: GpuPtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let warps_per_block = BLOCK as usize / self.wave_size() as usize;
        let grid_x = ((n + warps_per_block - 1) / warps_per_block).min(kernel::max_grid_blocks() as usize) as u32;
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr(w.0 as *const f32)
            .ptr(bias.0 as *const f32)
            .ptr_mut(y.0 as *mut f32)
            .dim(n)
            .dim(k);
        unsafe {
            self.launch_kernel("gemm", "gemv_f32", (grid_x, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// GEMV with shared memory for x: all warps in a block read x from LDS.
    /// More bandwidth-efficient than gemv_f32 when N >> warps_per_block.
    ///
    /// # Safety
    /// - `x`: `[k]` input vector.
    /// - `w`: `[n, k]` weight matrix, row-major.
    /// - `bias`: `[n]` bias vector, or null pointer to skip.
    /// - `y`: `[n]` output vector.
    /// - `x` lives in dynamic LDS (`4 * k` bytes): `k` <= 16384 (64 KB on RDNA2
    ///   and CDNA). Larger `k` is refused before the launch; use `gemv_f32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_shmem_f32(
        &mut self,
        x: GpuPtr,
        w: GpuPtr,
        bias: GpuPtr,
        y: GpuPtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let warps_per_block = BLOCK as usize / self.wave_size() as usize;
        let grid_x = ((n + warps_per_block - 1) / warps_per_block).min(kernel::max_grid_blocks() as usize) as u32;
        let shared_bytes = gemv_shmem_lds_bytes(k)?;
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr(w.0 as *const f32)
            .ptr(bias.0 as *const f32)
            .ptr_mut(y.0 as *mut f32)
            .dim(n)
            .dim(k);
        unsafe {
            self.launch_kernel("gemm", "gemv_shmem_f32", (grid_x, 1, 1), (BLOCK, 1, 1), shared_bytes as u32, &mut args)
        }
    }

    /// Fused multi-output GEMV: run n_out separate GEMVs from the same input x
    /// in a single kernel launch.
    ///
    /// # Safety
    /// - `x`: `[k]` shared input vector.
    /// - `w_ptrs`, `bias_ptrs`, `y_ptrs`: device arrays of `n_out` pointers.
    /// - `n_rows_dev`: device array of `n_out` ints (output size for each GEMV).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_multi_f32(
        &mut self,
        x: GpuPtr,
        w_ptrs_dev: GpuPtr,
        bias_ptrs_dev: GpuPtr,
        y_ptrs_dev: GpuPtr,
        n_rows_dev: GpuPtr,
        k: usize,
        n_out: usize,
        total_rows: usize,
    ) -> Result<()> {
        let warps_per_block = BLOCK as usize / self.wave_size() as usize;
        let grid_x = ((total_rows + warps_per_block - 1) / warps_per_block).min(kernel::max_grid_blocks() as usize) as u32;
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr(w_ptrs_dev.0 as *const *const f32)
            .ptr(bias_ptrs_dev.0 as *const *const f32)
            .ptr(y_ptrs_dev.0 as *const *mut f32)
            .ptr(n_rows_dev.0 as *const i32)
            .dim(k)
            .dim(n_out);
        unsafe {
            self.launch_kernel("gemm", "gemv_multi_f32", (grid_x, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Normalization
    // ═══════════════════════════════════════════════════════════════════

    /// RMSNorm forward: `y[r,c] = x[r,c] * rsqrt(mean(x[r,:]^2) + eps) * g[c]`.
    ///
    /// Dispatches `rms_norm_fwd_f32` from `norm.hip`. One block (256 threads)
    /// per row; threads cooperate across the `d` dimension via block-parallel
    /// reduction.
    ///
    /// # Safety
    /// - `x`: `[rows, d]` input.
    /// - `out`: `[rows, d]` output.
    /// - `weight`: `[d]` gain vector.
    /// - `rstd_out`: `[rows]` reciprocal standard deviation, saved for backward.
    pub unsafe fn rms_norm_fwd(
        &mut self,
        x: GpuPtr,
        out: GpuPtr,
        weight: GpuPtr,
        rstd_out: GpuPtr,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let grid_x = u32::try_from(rows).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("rms_norm_fwd: rows={rows} overflows u32"),
        })?;
        // Kernel signature: (const float* x, float* y, const float* g,
        //                     float* rstd_out, int rows, int D, float eps)
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .ptr(weight.0 as *const f32)
            .ptr_mut(rstd_out.0 as *mut f32)
            .dim(rows)
            .dim(d)
            .f32(eps);
        unsafe {
            self.launch_kernel(
                "norm",
                "rms_norm_fwd_f32",
                (grid_x, 1, 1),
                (BLOCK, 1, 1),
                0,
                &mut args,
            )
        }
    }

    /// LayerNorm forward: `y = gain * (x - mean) / sqrt(var + eps) + bias`.
    ///
    /// Dispatches `ln_fwd_f32` from `norm.hip`. One block per row.
    ///
    /// # Safety
    /// - `x`, `out`: `[rows, d]`.
    /// - `weight`: `[d]` gain. `bias`: `[d]` additive bias.
    /// - `mean_out`, `rstd_out`: `[rows]`, saved for backward.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ln_fwd(
        &mut self,
        x: GpuPtr,
        out: GpuPtr,
        weight: GpuPtr,
        bias: GpuPtr,
        mean_out: GpuPtr,
        rstd_out: GpuPtr,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let grid_x = u32::try_from(rows).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("ln_fwd: rows={rows} overflows u32"),
        })?;
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .ptr(weight.0 as *const f32)
            .ptr(bias.0 as *const f32)
            .ptr_mut(mean_out.0 as *mut f32)
            .ptr_mut(rstd_out.0 as *mut f32)
            .dim(rows)
            .dim(d)
            .f32(eps);
        unsafe {
            self.launch_kernel("norm", "ln_fwd_f32", (grid_x, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// LayerNorm backward: compute dx and prod (dy * xhat) for gain/bias gradients.
    ///
    /// Dispatches `ln_bwd_f32` from `norm.hip`. One block per row.
    /// `prod` is a `[rows, d]` scratch that stores `dy * xhat` — needed by
    /// [`norm_bwd_gb`](Self::norm_bwd_gb) to compute dweight.
    ///
    /// When `acc` is true, dx is accumulated (`dx += ...`) instead of overwritten.
    ///
    /// # Safety
    /// All pointers must be valid. `dx` and `prod` are `[rows, d]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ln_bwd(
        &mut self,
        dy: GpuPtr,
        x: GpuPtr,
        mean: GpuPtr,
        rstd: GpuPtr,
        weight: GpuPtr,
        dx: GpuPtr,
        prod: GpuPtr,
        rows: usize,
        d: usize,
        acc: bool,
    ) -> Result<()> {
        let grid_x = u32::try_from(rows).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("ln_bwd: rows={rows} overflows u32"),
        })?;
        let mut args = Args::new()
            .ptr(dy.0 as *const f32)
            .ptr(x.0 as *const f32)
            .ptr(mean.0 as *const f32)
            .ptr(rstd.0 as *const f32)
            .ptr(weight.0 as *const f32)
            .ptr_mut(dx.0 as *mut f32)
            .ptr_mut(prod.0 as *mut f32)
            .dim(rows)
            .dim(d)
            .i32(acc as i32);
        unsafe {
            self.launch_kernel("norm", "ln_bwd_f32", (grid_x, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// RMSNorm backward: compute dx.
    ///
    /// Dispatches `rms_norm_bwd_f32` from `norm.hip`. One block per row.
    /// When `acc` is true, dx is accumulated instead of overwritten.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rms_norm_bwd(
        &mut self,
        dy: GpuPtr,
        x: GpuPtr,
        weight: GpuPtr,
        rstd: GpuPtr,
        dx: GpuPtr,
        rows: usize,
        d: usize,
        acc: bool,
    ) -> Result<()> {
        let grid_x = u32::try_from(rows).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("rms_norm_bwd: rows={rows} overflows u32"),
        })?;
        let mut args = Args::new()
            .ptr(dy.0 as *const f32)
            .ptr(x.0 as *const f32)
            .ptr(weight.0 as *const f32)
            .ptr(rstd.0 as *const f32)
            .ptr_mut(dx.0 as *mut f32)
            .dim(rows)
            .dim(d)
            .i32(acc as i32);
        unsafe {
            self.launch_kernel("norm", "rms_norm_bwd_f32", (grid_x, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// Norm gain/bias gradients: `dg[c] = sum_r dy[r,c] * xhat[r,c]`, `db[c] = sum_r dy[r,c]`.
    ///
    /// Dispatches `norm_bwd_gb_f32` from `norm.hip`. Grid-stride loop over D columns.
    /// Works for both LayerNorm and RMSNorm: pass `GpuPtr::null()` for `mean`
    /// (RMSNorm has no mean) and for `db` (RMSNorm has no bias).
    ///
    /// # Safety
    /// `dy`, `x`: `[rows, d]`. `mean`, `rstd`: `[rows]`. `dg`, `db`: `[d]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn norm_bwd_gb(
        &mut self,
        dy: GpuPtr,
        x: GpuPtr,
        mean: GpuPtr,
        rstd: GpuPtr,
        dg: GpuPtr,
        db: GpuPtr,
        rows: usize,
        d: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(dy.0 as *const f32)
            .ptr(x.0 as *const f32)
            .ptr(mean.0 as *const f32)
            .ptr(rstd.0 as *const f32)
            .ptr_mut(dg.0 as *mut f32)
            .ptr_mut(db.0 as *mut f32)
            .dim(rows)
            .dim(d);
        unsafe {
            self.launch_1d_kernel("norm", "norm_bwd_gb_f32", d, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Activations
    // ═══════════════════════════════════════════════════════════════════

    /// SiLU (Swish) forward: `y[i] = x[i] * sigmoid(x[i])`.
    ///
    /// Dispatches `silu_fwd_f32` from `activation.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// `x` and `out` must be valid device allocations of at least `n` floats.
    pub unsafe fn silu_fwd(
        &mut self,
        x: GpuPtr,
        out: GpuPtr,
        n: usize,
    ) -> Result<()> {
        // Kernel signature: (const float* x, float* y, int n)
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("activation", "silu_fwd_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// SwiGLU forward: `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// Dispatches `swiglu_fwd_f32` from `activation.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of at least `n` floats.
    pub unsafe fn swiglu_fwd(
        &mut self,
        gate: GpuPtr,
        up: GpuPtr,
        out: GpuPtr,
        n: usize,
    ) -> Result<()> {
        // Kernel signature: (const float* z1, const float* z3, float* a, int n)
        let mut args = Args::new()
            .ptr(gate.0 as *const f32)
            .ptr(up.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("activation", "swiglu_fwd_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// GELU (tanh approximation) forward: `out[i] = gelu(x[i])`.
    ///
    /// Dispatches `gelu_tanh_fwd_f32` from `activation.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// `x` and `out` must be valid device allocations of at least `n` floats.
    pub unsafe fn gelu_fwd(
        &mut self,
        x: GpuPtr,
        out: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("activation", "gelu_tanh_fwd_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// GELU backward: `dx[i] = dy[i] * gelu'(pre_act[i])`.
    ///
    /// Dispatches `gelu_tanh_bwd_f32` from `activation.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of at least `n` floats.
    pub unsafe fn gelu_bwd(
        &mut self,
        pre_act: GpuPtr,
        dy: GpuPtr,
        dx: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(pre_act.0 as *const f32)
            .ptr(dy.0 as *const f32)
            .ptr_mut(dx.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("activation", "gelu_tanh_bwd_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// SiLU backward: `dx[i] = dy[i] * silu'(pre_act[i])`.
    ///
    /// Dispatches `silu_bwd_f32` from `activation.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of at least `n` floats.
    pub unsafe fn silu_bwd(
        &mut self,
        pre_act: GpuPtr,
        dy: GpuPtr,
        dx: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(pre_act.0 as *const f32)
            .ptr(dy.0 as *const f32)
            .ptr_mut(dx.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("activation", "silu_bwd_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// SwiGLU backward: compute gate and up gradients from the upstream gradient.
    ///
    /// `dgate[i] = dout[i] * up[i] * silu'(gate[i])`
    /// `dup[i] = dout[i] * silu(gate[i])`
    ///
    /// Dispatches `swiglu_bwd_f32` from `activation.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of at least `n` floats.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn swiglu_bwd(
        &mut self,
        gate: GpuPtr,
        up: GpuPtr,
        dout: GpuPtr,
        dgate: GpuPtr,
        dup: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(gate.0 as *const f32)
            .ptr(up.0 as *const f32)
            .ptr(dout.0 as *const f32)
            .ptr_mut(dgate.0 as *mut f32)
            .ptr_mut(dup.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("activation", "swiglu_bwd_f32", n, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Positional encoding
    // ═══════════════════════════════════════════════════════════════════

    /// RoPE forward (in-place rotation of Q or K).
    ///
    /// Dispatches `rope_fwd_f32` from `rope.hip`. Each thread handles one
    /// `(batch, position, head, dimension_pair)` tuple in a grid-stride loop.
    ///
    /// **Layout:** `data` is `[batch, seq_len, n_heads, d_head]`, row-major.
    /// `cos_cache` and `sin_cache` are `[max_seq_len, d_head/2]`, precomputed.
    ///
    /// Call once for Q and once for K (with appropriate `n_heads` / `n_kv_heads`).
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    /// `d_head` must be even.
    pub unsafe fn rope_fwd(
        &mut self,
        data: GpuPtr,
        cos_cache: GpuPtr,
        sin_cache: GpuPtr,
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        d_head: usize,
    ) -> Result<()> {
        let total = rope_items(data, cos_cache, sin_cache, batch, seq_len, n_heads, d_head);
        // Kernel signature: (float* data, const float* cos_cache,
        //                     const float* sin_cache,
        //                     int batch, int seq_len, int n_heads, int d_head)
        let mut args = Args::new()
            .ptr_mut(data.0 as *mut f32)
            .ptr(cos_cache.0 as *const f32)
            .ptr(sin_cache.0 as *const f32)
            .dim(batch)
            .dim(seq_len)
            .dim(n_heads)
            .dim(d_head);
        unsafe {
            self.launch_1d_kernel("rope", "rope_fwd_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// RoPE backward (in place): inverse rotation of a gradient w.r.t. the
    /// rotated Q or K (`rope_bwd_f32`). Same layout and caches as [`rope_fwd`](Self::rope_fwd).
    ///
    /// # Safety
    /// `grad`: `[batch * seq_len, n_heads * d_head]`; caches `[>= seq_len, d_head/2]`.
    pub unsafe fn rope_bwd(
        &mut self,
        grad: GpuPtr,
        cos_cache: GpuPtr,
        sin_cache: GpuPtr,
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        d_head: usize,
    ) -> Result<()> {
        let total = rope_items(grad, cos_cache, sin_cache, batch, seq_len, n_heads, d_head);
        let mut args = Args::new()
            .ptr_mut(grad.0 as *mut f32)
            .ptr(cos_cache.0 as *const f32)
            .ptr(sin_cache.0 as *const f32)
            .dim(batch)
            .dim(seq_len)
            .dim(n_heads)
            .dim(d_head);
        unsafe {
            self.launch_1d_kernel("rope", "rope_bwd_f32", total, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Loss & softmax
    // ═══════════════════════════════════════════════════════════════════

    /// Softmax of a single row (for generation / sampling).
    ///
    /// `probs[v] = exp(logits[v] / temperature) / sum_v exp(logits[v] / temperature)`.
    ///
    /// Dispatches `softmax_row_f32` from `loss.hip`. Uses 256 threads
    /// cooperating on one row (block-parallel max/exp/sum/normalize).
    /// Designed for autoregressive generation (one row at a time).
    ///
    /// # Safety
    /// `logits` and `probs` must be valid device allocations of `vocab` floats.
    pub unsafe fn softmax_fwd(
        &mut self,
        logits: GpuPtr,
        probs: GpuPtr,
        vocab: usize,
        temperature: f32,
    ) -> Result<()> {
        // Kernel signature: (const float* logits, float* probs, int V, float temperature)
        // Single block of 256 threads cooperating on one row.
        let block = 256u32;
        let smem = block / self.wave_size * 4; // scratch for block reductions (bytes)
        let mut args = Args::new()
            .ptr(logits.0 as *const f32)
            .ptr_mut(probs.0 as *mut f32)
            .dim(vocab)
            .f32(temperature);
        unsafe {
            self.launch_kernel("loss", "softmax_row_f32", (1, 1, 1), (block, 1, 1), smem, &mut args)
        }
    }

    /// Cross-entropy loss forward with fused softmax (wave-parallel).
    ///
    /// Computes per-row loss and optionally the gradient in one kernel:
    /// - `loss_rows[r] = -log(softmax(logits[r])[targets[r]])`.
    /// - `dlogits[r,v] = scale * (softmax(logits[r])[v] - 1_{v == targets[r]})`.
    ///
    /// Targets with negative values are ignored (loss = 0, grad = 0).
    /// `dlogits` may alias `logits` for in-place gradient computation.
    ///
    /// Dispatches `softmax_ce_f32` from `loss.hip`. Uses one wave per row,
    /// so the grid is sized to provide `n * wave_size` threads.
    ///
    /// # Safety
    /// - `logits`: `[n, vocab]` float tensor.
    /// - `targets`: `[n]` i32 tensor of class indices.
    /// - `loss_rows`: `[n]` float output.
    /// - `dlogits`: `[n, vocab]` float output.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cross_entropy_fwd(
        &mut self,
        logits: GpuPtr,
        targets: GpuPtr,
        loss_rows: GpuPtr,
        dlogits: GpuPtr,
        n: usize,
        vocab: usize,
        scale: f32,
    ) -> Result<()> {
        // softmax_ce_f32 assigns one wave to each row:
        //   row = (blockIdx.x * blockDim.x + threadIdx.x) / WAVE
        // So we need total_threads >= n * wave_size.
        let total_threads = n.checked_mul(self.wave_size as usize).ok_or_else(|| {
            HipError::Hip {
                code: -1,
                msg: "cross_entropy_fwd: n * wave_size overflows".into(),
            }
        })?;
        let grid_x = total_threads.div_ceil(BLOCK as usize) as u32;

        // Kernel signature: (const float* logits, const int* targets,
        //                     float* loss_rows, float* dlogits,
        //                     int N, int V, float scale)
        let mut args = Args::new()
            .ptr(logits.0 as *const f32)
            .ptr(targets.0 as *const i32)
            .ptr_mut(loss_rows.0 as *mut f32)
            .ptr_mut(dlogits.0 as *mut f32)
            .dim(n)
            .dim(vocab)
            .f32(scale);
        unsafe {
            self.launch_kernel(
                "loss",
                "softmax_ce_f32",
                (grid_x, 1, 1),
                (BLOCK, 1, 1),
                0,
                &mut args,
            )
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Embedding
    // ═══════════════════════════════════════════════════════════════════

    /// Embedding forward: `out[row, c] = table[ids[row], c] + pos_table[row % max_pos, c]`.
    ///
    /// Dispatches `embed_fwd_f32` from `embed.hip`. Grid-stride loop over
    /// `n * d` elements.
    ///
    /// Pass [`GpuPtr::null()`] for `pos_table` to skip positional embedding.
    ///
    /// # Safety
    /// - `ids`: `[n]` i32 token indices (must be in `0..V`).
    /// - `table`: `[V, d]` token embedding matrix.
    /// - `pos_table`: `[max_pos, d]` positional embedding, or null.
    /// - `out`: `[n, d]` output.
    pub unsafe fn embed_fwd(
        &mut self,
        ids: GpuPtr,
        table: GpuPtr,
        pos_table: GpuPtr,
        out: GpuPtr,
        n: usize,
        max_pos: usize,
        d: usize,
    ) -> Result<()> {
        // Convenience wrapper: pos_offset = 0 (training, full sequence).
        unsafe { self.embed_fwd_offset(ids, table, pos_table, out, n, max_pos, d, 0) }
    }

    /// Embedding forward with explicit positional offset.
    ///
    /// `pos_offset` is the starting position for positional embeddings.
    /// For KV cache inference, pass `cache_len` so that positions are
    /// `cache_len + 0, cache_len + 1, ...` instead of `0, 1, ...`.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    pub unsafe fn embed_fwd_offset(
        &mut self,
        ids: GpuPtr,
        table: GpuPtr,
        pos_table: GpuPtr,
        out: GpuPtr,
        n: usize,
        max_pos: usize,
        d: usize,
        pos_offset: usize,
    ) -> Result<()> {
        let total = n.checked_mul(d).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: "embed_fwd: n * d overflows".into(),
        })?;
        // Kernel signature: (const int* ids, const float* E, const float* P,
        //                     float* h, int N, int T, int D, int pos_offset)
        let mut args = Args::new()
            .ptr(ids.0 as *const i32)
            .ptr(table.0 as *const f32)
            .ptr(pos_table.0 as *const f32) // NULL is valid — kernel checks
            .ptr_mut(out.0 as *mut f32)
            .dim(n)
            .dim(max_pos)
            .dim(d)
            .i32(pos_offset as i32);
        unsafe {
            self.launch_1d_kernel("embed", "embed_fwd_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Embedding backward: scatter-add hidden gradients into the embedding weight gradient.
    ///
    /// For each vocabulary entry `v` and dimension `c`:
    /// `d_embed[v, c] += sum of dh[row, c]` for all rows where `ids[row] == v`.
    ///
    /// Dispatches `embed_bwd_f32` from `embed.hip`. Grid-stride loop over
    /// `vocab * d` elements. Each thread iterates over all `n` rows, so the
    /// reduction is deterministic (no atomics).
    ///
    /// # Safety
    /// - `ids`: `[n]` i32 token indices (must be in `0..vocab`).
    /// - `dh`: `[n, d]` upstream gradient (read-only).
    /// - `d_embed`: `[vocab, d]` output gradient (**accumulated**, not overwritten).
    pub unsafe fn embed_bwd(
        &mut self,
        ids: GpuPtr,
        dh: GpuPtr,
        d_embed: GpuPtr,
        n: usize,
        vocab: usize,
        d: usize,
    ) -> Result<()> {
        let total = vocab.checked_mul(d).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: "embed_bwd: vocab * d overflows".into(),
        })?;
        // Kernel signature: (const int* ids, const float* dh, float* dE,
        //                     int N, int V, int D)
        let mut args = Args::new()
            .ptr(ids.0 as *const i32)
            .ptr(dh.0 as *const f32)
            .ptr_mut(d_embed.0 as *mut f32)
            .dim(n)
            .dim(vocab)
            .dim(d);
        unsafe {
            self.launch_1d_kernel("embed", "embed_bwd_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Positional embedding backward: sum hidden gradients over the batch dimension.
    ///
    /// `d_pos[t, c] = sum_b dh[b * seq_len + t, c]` for `t < seq_len`.
    /// Rows with `t >= rows_p` are zeroed.
    ///
    /// Dispatches `pos_bwd_f32` from `embed.hip`. Grid-stride loop over
    /// `rows_p * d` elements.
    ///
    /// # Safety
    /// - `dh`: `[batch * seq_len, d]` upstream gradient (read-only).
    /// - `d_pos`: `[rows_p, d]` output gradient (**overwritten**, not accumulated).
    pub unsafe fn pos_embed_bwd(
        &mut self,
        dh: GpuPtr,
        d_pos: GpuPtr,
        batch: usize,
        seq_len: usize,
        rows_p: usize,
        d: usize,
    ) -> Result<()> {
        let total = rows_p.checked_mul(d).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: "pos_embed_bwd: rows_p * d overflows".into(),
        })?;
        // Kernel signature: (const float* dh, float* dP,
        //                     int B, int T, int rowsP, int D)
        let mut args = Args::new()
            .ptr(dh.0 as *const f32)
            .ptr_mut(d_pos.0 as *mut f32)
            .dim(batch)
            .dim(seq_len)
            .dim(rows_p)
            .dim(d);
        unsafe {
            self.launch_1d_kernel("embed", "pos_bwd_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Positional embedding backward, ACCUMULATING into `d_pos`.
    ///
    /// `d_pos[t, c] += sum_b dh[b * seq_len + t, c]` for `t < seq_len`; rows
    /// `t >= seq_len` are left untouched. Dispatches `pos_bwd_acc_f32`.
    ///
    /// # Safety
    /// - `dh`: `[batch * seq_len, d]` upstream gradient (read-only).
    /// - `d_pos`: at least `[seq_len, d]` gradient buffer (accumulated).
    pub unsafe fn pos_embed_bwd_acc(
        &mut self,
        dh: GpuPtr,
        d_pos: GpuPtr,
        batch: usize,
        seq_len: usize,
        d: usize,
    ) -> Result<()> {
        let total = seq_len.checked_mul(d).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: "pos_embed_bwd_acc: seq_len * d overflows".into(),
        })?;
        let mut args = Args::new()
            .ptr(dh.0 as *const f32)
            .ptr_mut(d_pos.0 as *mut f32)
            .dim(batch)
            .dim(seq_len)
            .dim(d);
        unsafe {
            self.launch_1d_kernel("embed", "pos_bwd_acc_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// BRASA byte embedding forward: fused lookup + bit features + projection + pos add.
    ///
    /// For each byte b[row]:
    ///   out[row, c] = sum_k (E[b, k] | bits(b)) * W[k, c] + P[row, c]
    ///
    /// Everything on GPU — no host round-trip for embed table.
    ///
    /// # Safety
    /// - `bytes_dev`: `[n]` u8 on GPU.
    /// - `embed_table`: `[256, embed_dim]` f32 on GPU.
    /// - `proj_weight`: `[raw_dim, d_model]` f32 on GPU (raw_dim = embed_dim + 8).
    /// - `pos_embed`: `[max_seq, d_model]` f32 on GPU (or null).
    /// - `out`: `[n, d_model]` f32 on GPU.
    pub unsafe fn byte_embed_fwd(
        &mut self,
        bytes_dev: GpuPtr,
        embed_table: GpuPtr,
        proj_weight: GpuPtr,
        pos_embed: GpuPtr,
        out: GpuPtr,
        n: usize,
        embed_dim: usize,
        raw_dim: usize,
        d_model: usize,
        max_seq: usize,
    ) -> Result<()> {
        let total = n.checked_mul(d_model).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: "byte_embed_fwd: n * d_model overflows".into(),
        })?;
        let mut args = Args::new()
            .ptr(bytes_dev.0 as *const u8)
            .ptr(embed_table.0 as *const f32)
            .ptr(proj_weight.0 as *const f32)
            .ptr(pos_embed.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(n)
            .i32(embed_dim as i32)
            .i32(raw_dim as i32)
            .i32(d_model as i32)
            .i32(max_seq as i32);
        unsafe {
            self.launch_1d_kernel("embed", "byte_embed_fwd_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// GPU reduce sum: out[0] = sum(data[0..n]).
    ///
    /// Single-block cooperative reduction. No host round-trip.
    ///
    /// # Safety
    /// - `data`: `[n]` f32 on GPU (read-only).
    /// - `out`: at least 1 f32 on GPU (written).
    pub unsafe fn reduce_sum_f32(
        &mut self,
        data: GpuPtr,
        out: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let shared_bytes = 32 * std::mem::size_of::<f32>() as u32;
        let mut args = Args::new()
            .ptr(data.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("embed", "reduce_sum_f32", BLOCK as usize, BLOCK, shared_bytes, &mut args)
        }
    }

    /// Convert u8 to i32 on GPU: out[i] = (i32)bytes[i].
    ///
    /// Avoids host-side u8→i32 conversion + H2D round-trip for target IDs.
    ///
    /// # Safety
    /// - `bytes_dev`: `[n]` u8 on GPU.
    /// - `out`: `[n]` i32 on GPU.
    pub unsafe fn u8_to_i32(
        &mut self,
        bytes_dev: GpuPtr,
        out: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(bytes_dev.0 as *const u8)
            .ptr_mut(out.0 as *mut i32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("embed", "u8_to_i32_f32", n, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Element-wise
    // ═══════════════════════════════════════════════════════════════════

    /// Element-wise add: `out[i] = a[i] + b[i]`.
    ///
    /// Dispatches `add_f32` from `elementwise.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of at least `n` floats.
    pub unsafe fn add_f32(
        &mut self,
        a: GpuPtr,
        b: GpuPtr,
        out: GpuPtr,
        n: usize,
    ) -> Result<()> {
        // Kernel signature: (const float* a, const float* b, float* y, int n)
        let mut args = Args::new()
            .ptr(a.0 as *const f32)
            .ptr(b.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("elementwise", "add_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// Element-wise scale: `out[i] = alpha * x[i]`.
    ///
    /// Dispatches `scale_f32` from `elementwise.hip`. Grid-stride loop.
    /// Pass the same pointer for `x` and `out` for in-place scaling.
    ///
    /// # Safety
    /// `x` and `out` must be valid device allocations of at least `n` floats.
    pub unsafe fn scale_f32(
        &mut self,
        x: GpuPtr,
        out: GpuPtr,
        alpha: f32,
        n: usize,
    ) -> Result<()> {
        // Kernel signature: (const float* x, float* y, float alpha, int n)
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .f32(alpha)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("elementwise", "scale_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// AXPY: `y[i] += alpha * x[i]`.
    ///
    /// Dispatches `axpy_f32` from `elementwise.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// `x` must be a valid device allocation of at least `n` floats (read-only).
    /// `y` must be a valid device allocation of at least `n` floats (read-write).
    pub unsafe fn axpy_f32(
        &mut self,
        x: GpuPtr,
        y: GpuPtr,
        alpha: f32,
        n: usize,
    ) -> Result<()> {
        // Kernel signature: (float alpha, const float* x, float* y, int n)
        let mut args = Args::new()
            .f32(alpha)
            .ptr(x.0 as *const f32)
            .ptr_mut(y.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("elementwise", "axpy_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// Fill a device buffer with a constant value: `y[i] = val`.
    ///
    /// Dispatches `fill_f32` from `elementwise.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// `y` must be a valid device allocation of at least `n` floats.
    pub unsafe fn fill_f32(
        &mut self,
        y: GpuPtr,
        val: f32,
        n: usize,
    ) -> Result<()> {
        // Kernel signature: (float* y, float v, int n)
        let mut args = Args::new()
            .ptr_mut(y.0 as *mut f32)
            .f32(val)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("elementwise", "fill_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// Column sum: `out[c] = sum_r x[r, c]`.
    ///
    /// Dispatches `col_sum_f32` from `elementwise.hip`. Grid-stride loop over columns.
    /// Used for bias gradient accumulation in `Linear::backward`.
    ///
    /// # Safety
    /// `x`: `[rows, cols]`. `out`: `[cols]`.
    pub unsafe fn col_sum(
        &mut self,
        x: GpuPtr,
        out: GpuPtr,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(rows)
            .dim(cols);
        unsafe {
            self.launch_1d_kernel("elementwise", "col_sum_f32", cols, BLOCK, 0, &mut args)
        }
    }

    /// Broadcast bias add: `y[r, c] += b[c]` for all rows.
    ///
    /// Dispatches `bias_add_f32` from `elementwise.hip`. Grid-stride loop
    /// over `rows * cols` elements.
    ///
    /// # Safety
    /// `y`: `[rows, cols]` (read-write). `bias`: `[cols]`.
    pub unsafe fn bias_add(
        &mut self,
        y: GpuPtr,
        bias: GpuPtr,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let total = rows.checked_mul(cols).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: "bias_add: rows * cols overflows".into(),
        })?;
        let mut args = Args::new()
            .ptr_mut(y.0 as *mut f32)
            .ptr(bias.0 as *const f32)
            .dim(rows)
            .dim(cols);
        unsafe {
            self.launch_1d_kernel("elementwise", "bias_add_f32", total, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — AdamW optimizer
    // ═══════════════════════════════════════════════════════════════════

    /// Increment the device-side step counter by 1.
    ///
    /// Dispatches `adam_tick_f32<<<1,1>>>` from `adam.hip`.
    ///
    /// # Safety
    /// `step` must be a valid 1-element f32 device allocation.
    pub unsafe fn adam_tick(
        &mut self,
        step: GpuPtr,
    ) -> Result<()> {
        // Kernel signature: (float* step)
        let mut args = Args::new()
            .ptr_mut(step.0 as *mut f32);
        unsafe {
            self.launch_kernel(
                "adam",
                "adam_tick_f32",
                (1, 1, 1),
                (1, 1, 1),
                0,
                &mut args,
            )
        }
    }

    /// Fused AdamW step for one parameter (device-side step counter).
    ///
    /// Dispatches `adam_step_f32` from `adam.hip`. Reads the step counter
    /// from device memory and computes bias corrections internally.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of at least `n` floats.
    /// `step` must be a valid 1-element f32 device allocation.
    pub unsafe fn adam_step(
        &mut self,
        w: GpuPtr,
        g: GpuPtr,
        m: GpuPtr,
        v: GpuPtr,
        step: GpuPtr,
        n: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Result<()> {
        // Kernel signature:
        //   adam_step_f32(float* p, const float* g, float* m, float* v,
        //                const float* step, int n,
        //                float lr, float b1, float b2, float eps, float wd)
        let mut args = Args::new()
            .ptr_mut(w.0 as *mut f32)
            .ptr(g.0 as *const f32)
            .ptr_mut(m.0 as *mut f32)
            .ptr_mut(v.0 as *mut f32)
            .ptr(step.0 as *const f32)
            .dim(n)
            .f32(lr)
            .f32(beta1)
            .f32(beta2)
            .f32(eps)
            .f32(weight_decay);
        unsafe {
            self.launch_1d_kernel("adam", "adam_step_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// Partial sum-of-squares reduction for gradient clipping.
    ///
    /// Dispatches `sumsq_partial_f32` from `adam.hip` with a fixed grid of
    /// `n_blocks` blocks. Output: `partial[blockIdx.x] = sum(x[i]^2)`.
    ///
    /// # Safety
    /// `x` must have `n` floats; `partial` must have `n_blocks` floats.
    pub unsafe fn sumsq_partial(
        &mut self,
        x: GpuPtr,
        partial: GpuPtr,
        n: usize,
        n_blocks: u32,
    ) -> Result<()> {
        // Kernel signature: (const float* x, float* part, int n)
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(partial.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_kernel(
                "adam",
                "sumsq_partial_f32",
                (n_blocks, 1, 1),
                (BLOCK, 1, 1),
                0,
                &mut args,
            )
        }
    }

    /// Reduce partial sums and compute clip scale factor.
    ///
    /// Dispatches `clip_scale_f32<<<1, 1024>>>` from `adam.hip`.
    /// Output: `out[0] = norm`, `out[1] = scale`.
    ///
    /// # Safety
    /// `partial` must have `n_partials` floats; `out` must have 2 floats.
    pub unsafe fn clip_scale(
        &mut self,
        partial: GpuPtr,
        out: GpuPtr,
        n_partials: u32,
        clip: f32,
    ) -> Result<()> {
        // Kernel signature: (const float* part, float* out, int np, float clip)
        let mut args = Args::new()
            .ptr(partial.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .i32(n_partials as i32)
            .f32(clip);
        unsafe {
            self.launch_kernel(
                "adam",
                "clip_scale_f32",
                (1, 1, 1),
                (1024, 1, 1),
                0,
                &mut args,
            )
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Attention
    // ═══════════════════════════════════════════════════════════════════

    /// Fused attention scores: Q·K^T with causal softmax.
    ///
    /// Dispatches `attn_scores_f32` from `attention.hip`. Grid-stride loop
    /// over `batch * n_heads * seq_len` entries.
    ///
    /// Layout: Q, K are `[batch * seq_len, d_model]` with head h in columns
    /// `[h*d_head, (h+1)*d_head)`. Output `attn` is `[batch * n_heads * seq_len, seq_len]`.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_scores(
        &mut self,
        q: GpuPtr,
        k: GpuPtr,
        attn: GpuPtr,
        batch: usize,
        seq_len: usize,
        d_model: usize,
        n_heads: usize,
        scale: f32,
    ) -> Result<()> {
        let total = batch * n_heads * seq_len;
        let mut args = Args::new()
            .ptr(q.0 as *const f32)
            .ptr(k.0 as *const f32)
            .ptr_mut(attn.0 as *mut f32)
            .dim(batch)
            .dim(seq_len)
            .dim(d_model)
            .dim(n_heads)
            .f32(scale);
        unsafe {
            self.launch_1d_kernel("attention", "attn_scores_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Attention × Values: `O[b,t,c] = sum_{j<=t} A[b,h,t,j] * V[b,j,c]`.
    ///
    /// Dispatches `attn_av_f32` from `attention.hip`. Grid-stride loop
    /// over `batch * seq_len * d_model` elements.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    pub unsafe fn attn_av(
        &mut self,
        attn: GpuPtr,
        v: GpuPtr,
        out: GpuPtr,
        batch: usize,
        seq_len: usize,
        d_model: usize,
        n_heads: usize,
    ) -> Result<()> {
        let total = batch * seq_len * d_model;
        let mut args = Args::new()
            .ptr(attn.0 as *const f32)
            .ptr(v.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(batch)
            .dim(seq_len)
            .dim(d_model)
            .dim(n_heads);
        unsafe {
            self.launch_1d_kernel("attention", "attn_av_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// KV-cached attention scores with causal softmax and built-in GQA.
    ///
    /// Q: `[B, q_len, n_heads * d_head]` (full head space).
    /// K: `[B, kv_len, n_kv_heads * d_head]` (KV head space).
    /// A: `[B * n_heads * q_len, kv_len]` (output scores).
    ///
    /// Each Q head h attends to KV head `h * n_kv_heads / n_heads`.
    /// Causal mask: Q position q attends to K positions 0..(kv_len - q_len + q).
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_scores_kv(
        &mut self,
        q: GpuPtr,
        k: GpuPtr,
        attn: GpuPtr,
        batch: usize,
        q_len: usize,
        kv_len: usize,
        d_head: usize,
        n_heads: usize,
        n_kv_heads: usize,
        scale: f32,
    ) -> Result<()> {
        let total = batch * n_heads * q_len;
        let mut args = Args::new()
            .ptr(q.0 as *const f32)
            .ptr(k.0 as *const f32)
            .ptr_mut(attn.0 as *mut f32)
            .dim(batch)
            .dim(q_len)
            .dim(kv_len)
            .dim(d_head)
            .dim(n_heads)
            .dim(n_kv_heads)
            .f32(scale);
        unsafe {
            self.launch_1d_kernel("attention", "attn_scores_kv_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// KV-cached A*V product with built-in GQA.
    ///
    /// A: `[B, n_heads, q_len, kv_len]`.
    /// V: `[B, kv_len, n_kv_heads * d_head]` (KV head space).
    /// O: `[B, q_len, n_heads * d_head]`.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_av_kv(
        &mut self,
        attn: GpuPtr,
        v: GpuPtr,
        out: GpuPtr,
        batch: usize,
        q_len: usize,
        kv_len: usize,
        d_head: usize,
        n_heads: usize,
        n_kv_heads: usize,
    ) -> Result<()> {
        let d_out = n_heads * d_head;
        let total = batch * q_len * d_out;
        let mut args = Args::new()
            .ptr(attn.0 as *const f32)
            .ptr(v.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(batch)
            .dim(q_len)
            .dim(kv_len)
            .dim(d_head)
            .dim(n_heads)
            .dim(n_kv_heads);
        unsafe {
            self.launch_1d_kernel("attention", "attn_av_kv_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Fused single-token decode attention (scores + softmax + V multiply).
    ///
    /// For autoregressive decode (`q_len=1`): one kernel does Q·K^T, softmax,
    /// and ·V. One block per (batch, head), 256 threads. GQA-native.
    ///
    /// Q: `[B, 1, n_heads * d_head]`.
    /// K: `[B, kv_len, n_kv_heads * d_head]`.
    /// V: `[B, kv_len, n_kv_heads * d_head]`.
    /// O: `[B, 1, n_heads * d_head]`.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    /// Shared memory must fit `kv_len` floats + warp scratch.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_attn_decode_f32(
        &mut self,
        q: GpuPtr,
        k: GpuPtr,
        v: GpuPtr,
        out: GpuPtr,
        batch: usize,
        kv_len: usize,
        d_head: usize,
        n_heads: usize,
        n_kv_heads: usize,
        scale: f32,
    ) -> Result<()> {
        // HI-7: validate before truncating usize -> u32.
        let smem_elems = kv_len.checked_add(16).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: format!("fused_attn_decode: kv_len + 16 overflows usize (kv_len={kv_len})"),
        })?;
        let shared_bytes_usize = smem_elems.checked_mul(4).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: format!("fused_attn_decode: shared_bytes overflows usize (kv_len={kv_len})"),
        })?;

        // HI-5: LDS on RDNA2/CDNA is at most 64 KB. Reject launches that
        // would overflow the LDS rather than silently corrupting memory.
        const MAX_LDS_BYTES: usize = 65536;
        if shared_bytes_usize > MAX_LDS_BYTES {
            return Err(HipError::Hip {
                code: -1,
                msg: format!(
                    "fused_attn_decode: kv_len={kv_len} requires {} bytes of LDS \
                     (limit {MAX_LDS_BYTES}); use flash_attn_prefill instead",
                    shared_bytes_usize
                ),
            });
        }

        let shared_bytes = shared_bytes_usize as u32;
        let grid_x = (n_heads * batch) as u32;
        let block_x = 256u32;

        let mut args = Args::new()
            .ptr(q.0 as *const f32)
            .ptr(k.0 as *const f32)
            .ptr(v.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(batch)
            .dim(kv_len)
            .dim(d_head)
            .dim(n_heads)
            .dim(n_kv_heads)
            .f32(scale);
        unsafe {
            self.launch_kernel(
                "flash_attn",
                "fused_attn_decode_f32",
                (grid_x, 1, 1),
                (block_x, 1, 1),
                shared_bytes,
                &mut args,
            )
        }
    }

    /// FlashAttention V2 prefill: tiled Q·K softmax V with O(n) memory.
    ///
    /// For multi-token prefill (`seq_q > 1`). Online-softmax with tiles.
    /// Never materializes the full `[B, H, T, T]` attention matrix.
    /// Uses only standard float math + LDS — works on RDNA2 (gfx1030).
    ///
    /// Q: `[B, seq_q, n_heads * d_head]`.
    /// K: `[B, seq_kv, n_kv_heads * d_head]`.
    /// V: `[B, seq_kv, n_kv_heads * d_head]`.
    /// O: `[B, seq_q, n_heads * d_head]`.
    ///
    /// Causal mask: position q attends to K positions 0..(seq_kv - seq_q + q).
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_prefill_f32(
        &mut self,
        q: GpuPtr,
        k: GpuPtr,
        v: GpuPtr,
        out: GpuPtr,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        seq_q: usize,
        seq_kv: usize,
        d_head: usize,
    ) -> Result<()> {
        let br = 32u32; // must match FA_BR in flash_attn.hip
        let blocks_per_head = ((seq_q as u32) + br - 1) / br;
        let grid_x = blocks_per_head * (n_heads as u32) * (batch as u32);
        let block_x = br;
        let bc = 32u32; // must match FA_BC in flash_attn.hip

        // HI-6: shared memory = (br + 2*bc) * d_head * 4 = 384 * d_head bytes.
        // For d_head > 170 this exceeds the 64 KB LDS limit.
        let shared_bytes_usize = (br as usize + 2 * bc as usize)
            .checked_mul(d_head)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::Hip {
                code: -1,
                msg: format!("flash_attn_prefill: shared_bytes overflow (d_head={d_head})"),
            })?;

        const MAX_LDS_BYTES: usize = 65536;
        if shared_bytes_usize > MAX_LDS_BYTES {
            return Err(HipError::Hip {
                code: -1,
                msg: format!(
                    "flash_attn_prefill: d_head={d_head} requires {} bytes of LDS \
                     (limit {MAX_LDS_BYTES}); reduce d_head or tile size",
                    shared_bytes_usize
                ),
            });
        }
        let shared_bytes = shared_bytes_usize as u32;

        let mut args = Args::new()
            .ptr(q.0 as *const f32)
            .ptr(k.0 as *const f32)
            .ptr(v.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(batch)
            .dim(seq_q)
            .dim(seq_kv)
            .dim(d_head)
            .dim(n_heads)
            .dim(n_kv_heads);
        unsafe {
            self.launch_kernel(
                "flash_attn",
                "flash_attn_prefill_f32",
                (grid_x, 1, 1),
                (block_x, 1, 1),
                shared_bytes,
                &mut args,
            )
        }
    }

    /// Attention backward: dS (pre-softmax score gradient).
    ///
    /// `dS[b,h,i,j] = scale * A_ij * (dA_ij - sum_k dA_ik * A_ik)`
    /// where `dA_ij = dO_i . V_j` per head.
    ///
    /// Dispatches `attn_bwd_ds_f32` from `attention.hip`. Grid-stride loop
    /// over `batch * n_heads * seq_len`.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attn_bwd_ds(
        &mut self,
        d_out: GpuPtr,
        v: GpuPtr,
        attn: GpuPtr,
        d_scores: GpuPtr,
        batch: usize,
        seq_len: usize,
        d_model: usize,
        n_heads: usize,
        scale: f32,
    ) -> Result<()> {
        let total = batch * n_heads * seq_len;
        let mut args = Args::new()
            .ptr(d_out.0 as *const f32)
            .ptr(v.0 as *const f32)
            .ptr(attn.0 as *const f32)
            .ptr_mut(d_scores.0 as *mut f32)
            .dim(batch)
            .dim(seq_len)
            .dim(d_model)
            .dim(n_heads)
            .f32(scale);
        unsafe {
            self.launch_1d_kernel("attention", "attn_bwd_ds_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Attention backward: dV.
    ///
    /// `dV[b,j,c] = sum_{i>=j} A[b,h,i,j] * dO[b,i,c]`.
    ///
    /// Dispatches `attn_bwd_dv_f32` from `attention.hip`. Grid-stride loop
    /// over `batch * seq_len * d_model`.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    pub unsafe fn attn_bwd_dv(
        &mut self,
        attn: GpuPtr,
        d_out: GpuPtr,
        d_v: GpuPtr,
        batch: usize,
        seq_len: usize,
        d_model: usize,
        n_heads: usize,
    ) -> Result<()> {
        let total = batch * seq_len * d_model;
        let mut args = Args::new()
            .ptr(attn.0 as *const f32)
            .ptr(d_out.0 as *const f32)
            .ptr_mut(d_v.0 as *mut f32)
            .dim(batch)
            .dim(seq_len)
            .dim(d_model)
            .dim(n_heads);
        unsafe {
            self.launch_1d_kernel("attention", "attn_bwd_dv_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Attention backward: dQ.
    ///
    /// `dQ[b,i,c] = sum_{j<=i} dS[b,h,i,j] * K[b,j,c]`.
    ///
    /// Dispatches `attn_bwd_dq_f32` from `attention.hip`. Grid-stride loop
    /// over `batch * seq_len * d_model`.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    pub unsafe fn attn_bwd_dq(
        &mut self,
        d_scores: GpuPtr,
        k: GpuPtr,
        d_q: GpuPtr,
        batch: usize,
        seq_len: usize,
        d_model: usize,
        n_heads: usize,
    ) -> Result<()> {
        let total = batch * seq_len * d_model;
        let mut args = Args::new()
            .ptr(d_scores.0 as *const f32)
            .ptr(k.0 as *const f32)
            .ptr_mut(d_q.0 as *mut f32)
            .dim(batch)
            .dim(seq_len)
            .dim(d_model)
            .dim(n_heads);
        unsafe {
            self.launch_1d_kernel("attention", "attn_bwd_dq_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Repeat KV heads on the GPU to match Q head count for GQA.
    ///
    /// Each of the `n_kv_heads` KV heads is duplicated `n_heads / n_kv_heads`
    /// times along the head dimension, entirely on-device (no host round-trip).
    ///
    /// Dispatches `repeat_kv_f32` from `attention.hip`. Grid-stride loop
    /// over `batch * seq_len * n_heads * d_head` output elements.
    ///
    /// # Layout
    ///
    /// - `kv`: `[batch * seq_len, n_kv_heads * d_head]` row-major.
    /// - `out`: `[batch * seq_len, n_heads * d_head]` row-major.
    ///
    /// # Safety
    /// Both pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn repeat_kv_f32(
        &mut self,
        kv: GpuPtr,
        out: GpuPtr,
        batch: usize,
        seq_len: usize,
        n_kv_heads: usize,
        n_heads: usize,
        d_head: usize,
    ) -> Result<()> {
        let n = batch * seq_len;
        let total = n * n_heads * d_head;
        // Kernel signature: (const float* kv, float* out, int N,
        //                     int n_kv_heads, int n_heads, int d_head)
        let mut args = Args::new()
            .ptr(kv.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(n)
            .dim(n_kv_heads)
            .dim(n_heads)
            .dim(d_head);
        unsafe {
            self.launch_1d_kernel("attention", "repeat_kv_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Reduce expanded KV gradients back to original KV head count on GPU.
    ///
    /// Sums the gradients from multiple Q heads that share the same KV head,
    /// entirely on-device. This is the inverse of [`repeat_kv_f32`] for the
    /// backward pass.
    ///
    /// Dispatches `reduce_kv_f32` from `attention.hip`. Grid-stride loop
    /// over `batch * seq_len * n_kv_heads * d_head` output elements.
    ///
    /// # Layout
    ///
    /// - `expanded`: `[batch * seq_len, n_heads * d_head]` row-major.
    /// - `reduced`: `[batch * seq_len, n_kv_heads * d_head]` row-major.
    ///
    /// # Safety
    /// Both pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_kv_f32(
        &mut self,
        expanded: GpuPtr,
        reduced: GpuPtr,
        batch: usize,
        seq_len: usize,
        n_kv_heads: usize,
        n_heads: usize,
        d_head: usize,
    ) -> Result<()> {
        let n = batch * seq_len;
        let total = n * n_kv_heads * d_head;
        // Kernel signature: (const float* expanded, float* reduced, int N,
        //                     int n_kv_heads, int n_heads, int d_head)
        let mut args = Args::new()
            .ptr(expanded.0 as *const f32)
            .ptr_mut(reduced.0 as *mut f32)
            .dim(n)
            .dim(n_kv_heads)
            .dim(n_heads)
            .dim(d_head);
        unsafe {
            self.launch_1d_kernel("attention", "reduce_kv_f32", total, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Causal 1D convolution (BRASA)
    // ═══════════════════════════════════════════════════════════════════

    /// Causal 1D convolution forward.
    ///
    /// For each output element `(t, c_out)`:
    /// `y[t, c_out] = bias[c_out] + sum_{j=0}^{K-1} sum_{c_in} W[c_out, c_in, j] * x[t-j, c_in]`
    ///
    /// Positions `t-j < 0` are zero-padded (causal: only looks backward).
    /// Dispatches `causal_conv1d_f32` from `conv1d.hip`. Grid-stride loop
    /// over `T * C` output elements.
    ///
    /// # Safety
    /// - `x`: `[T, C]` input tensor.
    /// - `weight`: `[C, C, K]` convolution weights.
    /// - `bias`: `[C]` bias vector.
    /// - `y`: `[T, C]` output tensor.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn causal_conv1d_f32(
        &mut self,
        x: GpuPtr,
        weight: GpuPtr,
        bias: GpuPtr,
        y: GpuPtr,
        t: usize,
        c: usize,
        k: usize,
    ) -> Result<()> {
        let total = t.checked_mul(c).ok_or_else(|| HipError::Hip {
            code: -1,
            msg: "causal_conv1d_f32: T * C overflows".into(),
        })?;
        // Kernel signature: (const float* x, const float* weight, const float* bias,
        //                     float* y, int T, int C, int K)
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr(weight.0 as *const f32)
            .ptr(bias.0 as *const f32)
            .ptr_mut(y.0 as *mut f32)
            .dim(t)
            .dim(c)
            .dim(k);
        unsafe {
            self.launch_1d_kernel("conv1d", "causal_conv1d_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Attention backward: dK.
    ///
    /// `dK[b,j,c] = sum_{i>=j} dS[b,h,i,j] * Q[b,i,c]`.
    ///
    /// Dispatches `attn_bwd_dk_f32` from `attention.hip`. Grid-stride loop
    /// over `batch * seq_len * d_model`.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    pub unsafe fn attn_bwd_dk(
        &mut self,
        d_scores: GpuPtr,
        q: GpuPtr,
        d_k: GpuPtr,
        batch: usize,
        seq_len: usize,
        d_model: usize,
        n_heads: usize,
    ) -> Result<()> {
        let total = batch * seq_len * d_model;
        let mut args = Args::new()
            .ptr(d_scores.0 as *const f32)
            .ptr(q.0 as *const f32)
            .ptr_mut(d_k.0 as *mut f32)
            .dim(batch)
            .dim(seq_len)
            .dim(d_model)
            .dim(n_heads);
        unsafe {
            self.launch_1d_kernel("attention", "attn_bwd_dk_f32", total, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Cast / mixed precision
    // ═══════════════════════════════════════════════════════════════════

    /// Cast BF16 → F32: `out[i] = bf16_to_f32(in[i])`.
    ///
    /// Dispatches `cast_bf16_to_f32` from `cast.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// `input` must have `n` u16 BF16 values. `out` must have `n` f32 slots.
    pub unsafe fn cast_bf16_to_f32(
        &mut self,
        input: GpuPtr,
        out: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(input.0 as *const u16)
            .ptr_mut(out.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("cast", "cast_bf16_to_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// Cast F32 → BF16: `out[i] = f32_to_bf16(in[i])`.
    ///
    /// Dispatches `cast_f32_to_bf16` from `cast.hip`. Grid-stride loop.
    ///
    /// # Safety
    /// `input` must have `n` f32 values. `out` must have `n` u16 BF16 slots.
    pub unsafe fn cast_f32_to_bf16(
        &mut self,
        input: GpuPtr,
        out: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(input.0 as *const f32)
            .ptr_mut(out.0 as *mut u16)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("cast", "cast_f32_to_bf16", n, BLOCK, 0, &mut args)
        }
    }

    /// Mixed-precision GEMV: BF16 weights × F32 input → F32 output.
    ///
    /// `y[j] = sum_k x[k] * bf16_to_f32(W[j, k]) + bias[j]`
    ///
    /// One warp per output element. Weights are dequantized on-the-fly in
    /// registers — no intermediate F32 buffer needed.
    ///
    /// Pass [`GpuPtr::null()`] for `bias` to skip.
    ///
    /// # Safety
    /// - `x`: `[k]` f32 input vector.
    /// - `w`: `[n, k]` BF16 weight matrix (stored as u16 on device).
    /// - `bias`: `[n]` f32 bias, or null.
    /// - `y`: `[n]` f32 output vector.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_bf16_f32(
        &mut self,
        x: GpuPtr,
        w: GpuPtr,
        bias: GpuPtr,
        y: GpuPtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let warps_per_block = BLOCK as usize / self.wave_size() as usize;
        let grid_x = ((n + warps_per_block - 1) / warps_per_block).min(kernel::max_grid_blocks() as usize) as u32;
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr(w.0 as *const u16)
            .ptr(bias.0 as *const f32)
            .ptr_mut(y.0 as *mut f32)
            .dim(n)
            .dim(k);
        unsafe {
            self.launch_kernel("cast", "gemv_bf16_f32", (grid_x, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// Dequantized Q8_0 GEMV: quantized weights × F32 input → F32 output.
    ///
    /// Weights are stored in Q8_0 format (34 bytes per block of 32 values).
    /// Dequantization happens on-the-fly per block.
    ///
    /// Pass [`GpuPtr::null()`] for `bias` to skip.
    ///
    /// # Safety
    /// - `x`: `[k]` f32 input vector.
    /// - `w_q8`: `[n, k/32 * 34]` Q8_0-packed weight matrix.
    /// - `bias`: `[n]` f32 bias, or null.
    /// - `y`: `[n]` f32 output vector.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_dequant_q8(
        &mut self,
        x: GpuPtr,
        w_q8: GpuPtr,
        bias: GpuPtr,
        y: GpuPtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let warps_per_block = BLOCK as usize / self.wave_size() as usize;
        let grid_x = ((n + warps_per_block - 1) / warps_per_block).min(kernel::max_grid_blocks() as usize) as u32;
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr(w_q8.0 as *const u8)
            .ptr(bias.0 as *const f32)
            .ptr_mut(y.0 as *mut f32)
            .dim(n)
            .dim(k);
        unsafe {
            self.launch_kernel("cast", "gemv_dequant_q8_f32", (grid_x, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// Dequantized Q4_0 GEMV: quantized weights × F32 input → F32 output.
    ///
    /// Weights are stored in Q4_0 format (18 bytes per block of 32 values).
    /// Dequantization happens on-the-fly per block.
    ///
    /// Pass [`GpuPtr::null()`] for `bias` to skip.
    ///
    /// # Safety
    /// - `x`: `[k]` f32 input vector.
    /// - `w_q4`: `[n, k/32 * 18]` Q4_0-packed weight matrix.
    /// - `bias`: `[n]` f32 bias, or null.
    /// - `y`: `[n]` f32 output vector.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_dequant_q4(
        &mut self,
        x: GpuPtr,
        w_q4: GpuPtr,
        bias: GpuPtr,
        y: GpuPtr,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let warps_per_block = BLOCK as usize / self.wave_size() as usize;
        let grid_x = ((n + warps_per_block - 1) / warps_per_block).min(kernel::max_grid_blocks() as usize) as u32;
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr(w_q4.0 as *const u8)
            .ptr(bias.0 as *const f32)
            .ptr_mut(y.0 as *mut f32)
            .dim(n)
            .dim(k);
        unsafe {
            self.launch_kernel("cast", "gemv_dequant_q4_fast", (grid_x, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Memory — BF16 specific
    // ═══════════════════════════════════════════════════════════════════

    /// Allocate `n` BF16 elements (u16) on the GPU via `hipMalloc`.
    pub fn alloc_bf16(&self, n: usize) -> Result<GpuPtr> {
        let ptr = unsafe { crate::memory::hip_malloc::<u16>(n)? };
        Ok(GpuPtr(ptr as *mut c_void))
    }

    /// Allocate `n` bytes on the GPU via `hipMalloc`.
    pub fn alloc_bytes(&self, n: usize) -> Result<GpuPtr> {
        let ptr = unsafe { crate::memory::hip_malloc::<u8>(n)? };
        Ok(GpuPtr(ptr as *mut c_void))
    }

    /// Copy raw bytes from host to device.
    ///
    /// # Safety
    /// `device` must point to an allocation large enough for `host.len()` bytes.
    pub unsafe fn copy_h2d_bytes(&self, host: &[u8], device: GpuPtr) -> Result<()> {
        unsafe { crate::memory::hip_h2d(device.0 as *mut u8, host) }
    }

    /// Start copying raw bytes from host to device on the default stream and return
    /// without waiting. From pinned host memory ([`PinnedBuffer`](crate::memory::PinnedBuffer))
    /// the copy runs while the host works; from pageable memory HIP may stage it and
    /// return later. Call [`wait_copies`](Self::wait_copies) before reusing `host`.
    ///
    /// # Safety
    /// `device` must point to an allocation large enough for `host.len()` bytes, and
    /// `host` must stay allocated and unmodified until `wait_copies` (or a full device
    /// synchronisation) has returned.
    pub unsafe fn copy_h2d_bytes_async(&self, host: &[u8], device: GpuPtr) -> Result<()> {
        unsafe { crate::memory::hip_h2d_async(device.0 as *mut u8, host, ptr::null_mut()) }
    }

    /// Block the host until everything issued on the default stream (the copies of
    /// [`copy_h2d_bytes_async`](Self::copy_h2d_bytes_async) included) has completed.
    pub fn wait_copies(&self) -> Result<()> {
        // SAFETY: null is the default stream.
        unsafe { crate::stream::stream_synchronize(ptr::null_mut()) }
    }

    /// Copy raw bytes from device to host (blocking).
    ///
    /// # Safety
    /// `device` must point to at least `host.len()` valid bytes.
    pub unsafe fn copy_d2h_bytes(&self, device: GpuPtr, host: &mut [u8]) -> Result<()> {
        unsafe { crate::memory::hip_d2h(host, device.0 as *const u8) }
    }

    /// Copy `host.len()` u16 values from host to device.
    ///
    /// # Safety
    /// `device` must point to an allocation large enough.
    pub unsafe fn copy_h2d_u16(&self, host: &[u16], device: GpuPtr) -> Result<()> {
        unsafe { crate::memory::hip_h2d(device.0 as *mut u16, host) }
    }

    /// Copy `host.len()` i32 values from device to host memory.
    ///
    /// # Safety
    /// `device` must point to at least `host.len()` valid i32 values.
    pub unsafe fn copy_d2h_i32(&self, device: GpuPtr, host: &mut [i32]) -> Result<()> {
        unsafe { crate::memory::hip_d2h(host, device.0 as *const i32) }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Inference-optimized kernels
    // ═══════════════════════════════════════════════════════════════════

    /// GPU-side argmax over `n` floats. Returns the index of the maximum element.
    ///
    /// Dispatches `argmax_f32` from `elementwise.hip`. Runs in a single block
    /// of 256 threads with grid-stride scan over the full vocabulary. Writes the
    /// result to `out_idx` (1 i32 on device).
    ///
    /// For greedy inference decoding, this replaces the D2H of all logits +
    /// CPU argmax pattern. Only 4 bytes come back instead of vocab_size * 4.
    ///
    /// # Safety
    /// - `x`: valid device allocation of at least `n` floats.
    /// - `out_idx`: valid device allocation of at least 1 i32.
    pub unsafe fn argmax_f32(
        &mut self,
        x: GpuPtr,
        out_idx: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(out_idx.0 as *mut i32)
            .dim(n);
        unsafe {
            self.launch_kernel(
                "elementwise",
                "argmax_f32",
                (1, 1, 1),
                (BLOCK, 1, 1),
                0,
                &mut args,
            )
        }
    }

    /// Interleave-concat 3 source buffers into one destination.
    ///
    /// Each src is `[seq_len, d]` floats. Output is `[seq_len, 3*d]` with
    /// row layout `[src0_row, src1_row, src2_row]`.
    /// Replaces 3*seq_len tiny D2D copies with one kernel launch.
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the stated sizes.
    pub unsafe fn interleave_concat3_f32(
        &mut self,
        src0: GpuPtr,
        src1: GpuPtr,
        src2: GpuPtr,
        dst: GpuPtr,
        seq_len: usize,
        d: usize,
    ) -> Result<()> {
        let total = seq_len * 3 * d;
        let mut args = Args::new()
            .ptr(src0.0 as *const f32)
            .ptr(src1.0 as *const f32)
            .ptr(src2.0 as *const f32)
            .ptr_mut(dst.0 as *mut f32)
            .dim(seq_len)
            .dim(d);
        unsafe {
            self.launch_1d_kernel("elementwise", "interleave_concat3_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Fused residual add + RMSNorm forward.
    ///
    /// Computes `x = x + residual` in-place, then `y = rms_norm(x, g, eps)`.
    /// Saves one VRAM round-trip compared to separate `add_f32` + `rms_norm_fwd`.
    ///
    /// Dispatches `fused_add_rms_norm_fwd_f32` from `norm.hip`. One block per row.
    ///
    /// # Safety
    /// - `x`: `[rows, d]` input, overwritten with `x + residual`.
    /// - `residual`: `[rows, d]` read-only.
    /// - `out`: `[rows, d]` normalized output.
    /// - `weight`: `[d]` gain vector.
    /// - `rstd_out`: `[rows]` reciprocal RMS, for backward.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_add_rms_norm_fwd(
        &mut self,
        x: GpuPtr,
        residual: GpuPtr,
        out: GpuPtr,
        weight: GpuPtr,
        rstd_out: GpuPtr,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let grid_x = u32::try_from(rows).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("fused_add_rms_norm_fwd: rows={rows} overflows u32"),
        })?;
        let mut args = Args::new()
            .ptr_mut(x.0 as *mut f32)
            .ptr(residual.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .ptr(weight.0 as *const f32)
            .ptr_mut(rstd_out.0 as *mut f32)
            .dim(rows)
            .dim(d)
            .f32(eps);
        unsafe {
            self.launch_kernel(
                "norm",
                "fused_add_rms_norm_fwd_f32",
                (grid_x, 1, 1),
                (BLOCK, 1, 1),
                0,
                &mut args,
            )
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — Fused residual + norm kernels (fused.hip)
    // ═══════════════════════════════════════════════════════════════════

    /// Fused RMSNorm + residual save: norm + copy in one kernel.
    ///
    /// Replaces `rms_norm_fwd(x, norm_out) + copy_d2d(x, residual)` with
    /// a single kernel launch. Reads x once, writes both norm_out and residual.
    ///
    /// Used at the start of block 0 where there is no prior residual to add.
    ///
    /// # Safety
    /// - `x`: `[rows, d]` input (read-only).
    /// - `norm_out`: `[rows, d]` normalized output.
    /// - `residual`: `[rows, d]` copy of x (saved for residual connection).
    /// - `weight`: `[d]` RMSNorm gain.
    /// - `rstd_out`: `[rows]` reciprocal RMS, saved for backward.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_rmsnorm_residual(
        &mut self,
        x: GpuPtr,
        norm_out: GpuPtr,
        residual: GpuPtr,
        weight: GpuPtr,
        rstd_out: GpuPtr,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let grid_x = u32::try_from(rows).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("fused_rmsnorm_residual: rows={rows} overflows u32"),
        })?;
        let mut args = Args::new()
            .ptr(x.0 as *const f32)
            .ptr_mut(norm_out.0 as *mut f32)
            .ptr_mut(residual.0 as *mut f32)
            .ptr(weight.0 as *const f32)
            .ptr_mut(rstd_out.0 as *mut f32)
            .dim(rows)
            .dim(d)
            .f32(eps);
        unsafe {
            self.launch_kernel(
                "fused",
                "fused_rmsnorm_residual_f32",
                (grid_x, 1, 1),
                (BLOCK, 1, 1),
                0,
                &mut args,
            )
        }
    }

    /// Fused residual add + RMSNorm + residual save: three ops in one kernel.
    ///
    /// Replaces `add_f32(x, residual, x) + rms_norm_fwd(x, norm_out) + copy_d2d(x, residual)`
    /// with a single kernel launch. This is the dominant pattern in transformer
    /// forward passes (called 2x per block x 24 blocks = 48 times).
    ///
    /// Steps per row:
    /// 1. `x[r,:] = x[r,:] + residual_in[r,:]`     (residual add)
    /// 2. `residual_out[r,:] = x[r,:]`              (save for next connection)
    /// 3. `norm_out[r,:] = x[r,:] * rstd * g[:]`    (RMSNorm)
    ///
    /// `residual_in` and `residual_out` may alias (same buffer).
    ///
    /// # Safety
    /// - `x`: `[rows, d]` input (read-write: updated with residual add).
    /// - `residual_in`: `[rows, d]` previous residual (read-only).
    /// - `residual_out`: `[rows, d]` new residual = x + residual_in (write).
    /// - `norm_out`: `[rows, d]` normalized output (write).
    /// - `weight`: `[d]` RMSNorm gain.
    /// - `rstd_out`: `[rows]` reciprocal RMS, for backward.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_residual_add_rmsnorm(
        &mut self,
        x: GpuPtr,
        residual_in: GpuPtr,
        residual_out: GpuPtr,
        norm_out: GpuPtr,
        weight: GpuPtr,
        rstd_out: GpuPtr,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        let grid_x = u32::try_from(rows).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("fused_residual_add_rmsnorm: rows={rows} overflows u32"),
        })?;
        let mut args = Args::new()
            .ptr_mut(x.0 as *mut f32)
            .ptr(residual_in.0 as *const f32)
            .ptr_mut(residual_out.0 as *mut f32)
            .ptr_mut(norm_out.0 as *mut f32)
            .ptr(weight.0 as *const f32)
            .ptr_mut(rstd_out.0 as *mut f32)
            .dim(rows)
            .dim(d)
            .f32(eps);
        unsafe {
            self.launch_kernel(
                "fused",
                "fused_residual_add_rmsnorm_f32",
                (grid_x, 1, 1),
                (BLOCK, 1, 1),
                0,
                &mut args,
            )
        }
    }

    /// Fused SwiGLU with pre-activation save: silu(gate)*up + save gate.
    ///
    /// Replaces `copy_d2d(gate, pre_act) + swiglu_fwd(gate, up, out)` with
    /// a single kernel launch. Reads gate once, writes both pre_act and out.
    ///
    /// # Safety
    /// - `gate`: `[n]` gate projection (read-only).
    /// - `up`: `[n]` up projection (read-only).
    /// - `out`: `[n]` SwiGLU output = silu(gate) * up.
    /// - `pre_act`: `[n]` saved gate values for backward.
    pub unsafe fn fused_swiglu_save(
        &mut self,
        gate: GpuPtr,
        up: GpuPtr,
        out: GpuPtr,
        pre_act: GpuPtr,
        n: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(gate.0 as *const f32)
            .ptr(up.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .ptr_mut(pre_act.0 as *mut f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("fused", "fused_swiglu_save_f32", n, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — BRASA training control (brasa_train.hip)
    // ═══════════════════════════════════════════════════════════════════

    /// Per-sample stress weight computed on device (single thread).
    ///
    /// Writes the weight to `state[2]` and increments `state[1]` when the
    /// weight is positive. `mode`: 0 = scale, 1 = select, 2 = random (mask).
    ///
    /// # Safety
    /// - `loss_sum`: 1 f32 (sum of per-token loss of the sample).
    /// - `state`: at least 5 f32.
    /// - `mask`: at least `sample_idx + 1` f32 when `mode == 2` (may be any valid pointer otherwise).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stress_sample_weight(
        &mut self,
        loss_sum: GpuPtr,
        state: GpuPtr,
        mask: GpuPtr,
        sample_idx: usize,
        mode: i32,
        inv_n: f32,
        threshold: f32,
        min_scale: f32,
        max_scale: f32,
        ema_alpha: f32,
        gate_factor: f32,
        warmup: bool,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(loss_sum.0 as *const f32)
            .ptr_mut(state.0 as *mut f32)
            .ptr(mask.0 as *const f32)
            .dim(sample_idx)
            .i32(mode)
            .f32(inv_n)
            .f32(threshold)
            .f32(min_scale)
            .f32(max_scale)
            .f32(ema_alpha)
            .f32(gate_factor)
            .i32(warmup as i32);
        unsafe {
            self.launch_kernel("brasa_train", "stress_sample_weight_f32",
                (1, 1, 1), (32, 1, 1), 0, &mut args)
        }
    }

    /// Per-sample S2 stress weight computed on device (single thread).
    ///
    /// Signal `s = loss_sum[0] * inv_n - ref_nll[sample_idx]`. `mode` 0 = gate
    /// (`s > ema + (gate_factor - 1) * |ema|` -> `w_hi`, else `w_lo`; weight 1
    /// during warm-up), 1 = random (`mask[sample_idx] > 0` -> `w_hi`, else `w_lo`).
    /// Writes the weight to `state[2]`, updates counters `state[1]`, `[9]`,
    /// `[10]`, signal sum `[6]` and, after the last sample, the EMA `[7]`/`[8]`
    /// (set to the step mean on the first step and during warm-up).
    ///
    /// # Safety
    /// - `loss_sum`: 1 f32. `state`: at least 11 f32.
    /// - `ref_nll`: at least `sample_idx + 1` f32.
    /// - `mask`: at least `sample_idx + 1` f32 when `mode == 1` (any valid pointer otherwise).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stress_s2_weight(
        &mut self,
        loss_sum: GpuPtr,
        state: GpuPtr,
        mask: GpuPtr,
        ref_nll: GpuPtr,
        sample_idx: usize,
        n_samples: usize,
        mode: i32,
        inv_n: f32,
        w_lo: f32,
        w_hi: f32,
        ema_alpha: f32,
        gate_factor: f32,
        warmup: bool,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(loss_sum.0 as *const f32)
            .ptr_mut(state.0 as *mut f32)
            .ptr(mask.0 as *const f32)
            .ptr(ref_nll.0 as *const f32)
            .dim(sample_idx)
            .dim(n_samples)
            .i32(mode)
            .f32(inv_n)
            .f32(w_lo)
            .f32(w_hi)
            .f32(ema_alpha)
            .f32(gate_factor)
            .i32(warmup as i32);
        unsafe {
            self.launch_kernel("brasa_train", "stress_s2_weight_f32",
                (1, 1, 1), (32, 1, 1), 0, &mut args)
        }
    }

    /// In-place scale by a device scalar: `x[i] *= s[0]`.
    ///
    /// # Safety
    /// `x`: `[n]` f32; `s`: 1 f32.
    pub unsafe fn scale_by_dev_scalar(&mut self, x: GpuPtr, s: GpuPtr, n: usize) -> Result<()> {
        let mut args = Args::new()
            .ptr_mut(x.0 as *mut f32)
            .ptr(s.0 as *const f32)
            .dim(n);
        unsafe {
            self.launch_1d_kernel("brasa_train", "scale_by_dev_scalar_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// Garimpo tracking for one `[n_out, fan_in]` weight matrix (one launch).
    ///
    /// Updates `ema[j] = alpha*|g_j . w_j| + (1-alpha)*ema[j]` and writes the
    /// layer gradient L2 norm to `ring[slot]`.
    ///
    /// # Safety
    /// - `w`, `g`: `[n_out * fan_in]` f32.
    /// - `ema`, `rowsq`: `[n_out]` f32.
    /// - `ring`: more than `slot` f32. `ticket`: 1 u32 initialised to 0.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn garimpo_track(
        &mut self,
        w: GpuPtr,
        g: GpuPtr,
        ema: GpuPtr,
        rowsq: GpuPtr,
        ring: GpuPtr,
        ticket: GpuPtr,
        n_out: usize,
        fan_in: usize,
        alpha: f32,
        slot: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(w.0 as *const f32)
            .ptr(g.0 as *const f32)
            .ptr_mut(ema.0 as *mut f32)
            .ptr_mut(rowsq.0 as *mut f32)
            .ptr_mut(ring.0 as *mut f32)
            .ptr_mut(ticket.0 as *mut u32)
            .dim(n_out)
            .dim(fan_in)
            .f32(alpha)
            .dim(slot);
        let grid = u32::try_from(n_out).expect("n_out fits in u32");
        unsafe {
            self.launch_kernel("brasa_train", "garimpo_track_f32",
                (grid, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// Per-row squared L2 norm of a `[n_out, fan_in]` matrix into `out[n_out]`.
    ///
    /// # Safety
    /// `w`: `[n_out * fan_in]` f32; `out`: `[n_out]` f32.
    pub unsafe fn garimpo_row_sqnorm(
        &mut self,
        w: GpuPtr,
        out: GpuPtr,
        n_out: usize,
        fan_in: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(w.0 as *const f32)
            .ptr_mut(out.0 as *mut f32)
            .dim(n_out)
            .dim(fan_in);
        let grid = u32::try_from(n_out).expect("n_out fits in u32");
        unsafe {
            self.launch_kernel("brasa_train", "garimpo_row_sqnorm_f32",
                (grid, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// Zero Adam `m` and `v` for every row whose `mask[row] == 0`.
    ///
    /// # Safety
    /// `m`, `v`: `[n]` f32; `mask`: `[n / fan_in]` f32.
    pub unsafe fn garimpo_zero_frozen_moments(
        &mut self,
        m: GpuPtr,
        v: GpuPtr,
        mask: GpuPtr,
        n: usize,
        fan_in: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr_mut(m.0 as *mut f32)
            .ptr_mut(v.0 as *mut f32)
            .ptr(mask.0 as *const f32)
            .dim(n)
            .dim(fan_in);
        unsafe {
            self.launch_1d_kernel("brasa_train", "garimpo_zero_frozen_moments_f32", n, BLOCK, 0, &mut args)
        }
    }

    /// AdamW step (device step counter) that leaves rows with `mask[row] == 0`
    /// completely untouched (weights, m and v). Same math as [`adam_step`](Self::adam_step).
    ///
    /// # Safety
    /// `w`, `g`, `m`, `v`: `[n]` f32; `step`: 1 f32; `mask`: `[n / fan_in]` f32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn adam_step_rowmask(
        &mut self,
        w: GpuPtr,
        g: GpuPtr,
        m: GpuPtr,
        v: GpuPtr,
        step: GpuPtr,
        mask: GpuPtr,
        n: usize,
        fan_in: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr_mut(w.0 as *mut f32)
            .ptr(g.0 as *const f32)
            .ptr_mut(m.0 as *mut f32)
            .ptr_mut(v.0 as *mut f32)
            .ptr(step.0 as *const f32)
            .ptr(mask.0 as *const f32)
            .dim(n)
            .dim(fan_in)
            .f32(lr)
            .f32(beta1)
            .f32(beta2)
            .f32(eps)
            .f32(weight_decay);
        unsafe {
            self.launch_1d_kernel("brasa_train", "adam_step_rowmask_f32", n, BLOCK, 0, &mut args)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Kernel dispatch — BRASA input-stage backward + multi-tensor clipping
    // ═══════════════════════════════════════════════════════════════════

    /// BRASA byte embedding backward, part 1 (`byte_embed_bwd_f32`).
    ///
    /// Accumulates the projection gradient `d_proj[k, c]` (lookup and bit
    /// rows) and the positional gradient `d_pos[t, c]` (rows `t < n`), and
    /// writes `d_raw[t, k] = sum_c g[t, c] * W[k, c]` for the lookup part.
    ///
    /// # Safety
    /// - `bytes`: `[n]` u8. `embed_table`: `[256, embed_dim]`. `proj`: `[raw_dim, d]`.
    /// - `g`: `[n, d]`. `d_proj`: `[raw_dim, d]` (accumulated).
    /// - `d_pos`: `[>= n, d]` (accumulated) or null. `d_raw`: `[n, embed_dim]` (overwritten).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn byte_embed_bwd(
        &mut self,
        bytes: GpuPtr,
        embed_table: GpuPtr,
        proj: GpuPtr,
        g: GpuPtr,
        d_proj: GpuPtr,
        d_pos: GpuPtr,
        d_raw: GpuPtr,
        n: usize,
        embed_dim: usize,
        raw_dim: usize,
        d: usize,
    ) -> Result<()> {
        let total = raw_dim * d + n * d + n * embed_dim;
        let mut args = Args::new()
            .ptr(bytes.0 as *const u8)
            .ptr(embed_table.0 as *const f32)
            .ptr(proj.0 as *const f32)
            .ptr(g.0 as *const f32)
            .ptr_mut(d_proj.0 as *mut f32)
            .ptr_mut(d_pos.0 as *mut f32)
            .ptr_mut(d_raw.0 as *mut f32)
            .dim(n)
            .dim(embed_dim)
            .dim(raw_dim)
            .dim(d);
        unsafe {
            self.launch_1d_kernel("embed", "byte_embed_bwd_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// BRASA byte embedding backward, part 2: deterministic scatter-add
    /// `d_embed[v, k] += sum_{t: bytes[t] == v} d_raw[t, k]` (`byte_embed_scatter_f32`).
    ///
    /// # Safety
    /// - `bytes`: `[n]` u8. `d_raw`: `[n, embed_dim]`. `d_embed`: `[256, embed_dim]` (accumulated).
    pub unsafe fn byte_embed_scatter(
        &mut self,
        bytes: GpuPtr,
        d_raw: GpuPtr,
        d_embed: GpuPtr,
        n: usize,
        embed_dim: usize,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(bytes.0 as *const u8)
            .ptr(d_raw.0 as *const f32)
            .ptr_mut(d_embed.0 as *mut f32)
            .dim(n)
            .dim(embed_dim);
        unsafe {
            self.launch_1d_kernel("embed", "byte_embed_scatter_f32", 256 * embed_dim, BLOCK, 0, &mut args)
        }
    }

    /// Backward of the three causal convolutions (weights + biases), reading
    /// the upstream gradient from the interleaved `[t, 3*c]` concat gradient
    /// (`conv3_bwd_wb_f32`). Accumulates into `dw[q]` / `db[q]`.
    ///
    /// # Safety
    /// - `d_concat`: `[t, 3*c]`. `x`: `[t, c]` conv input.
    /// - `dw[q]`: `[c, c, ks[q]]`; `db[q]`: `[c]`.
    pub unsafe fn conv3_bwd_wb(
        &mut self,
        d_concat: GpuPtr,
        x: GpuPtr,
        dw: [GpuPtr; 3],
        db: [GpuPtr; 3],
        t: usize,
        c: usize,
        ks: [usize; 3],
    ) -> Result<()> {
        let total = c * c * (ks[0] + ks[1] + ks[2]) + 3 * c;
        let mut args = Args::new()
            .ptr(d_concat.0 as *const f32)
            .ptr(x.0 as *const f32)
            .ptr_mut(dw[0].0 as *mut f32)
            .ptr_mut(dw[1].0 as *mut f32)
            .ptr_mut(dw[2].0 as *mut f32)
            .ptr_mut(db[0].0 as *mut f32)
            .ptr_mut(db[1].0 as *mut f32)
            .ptr_mut(db[2].0 as *mut f32)
            .dim(t)
            .dim(c)
            .dim(ks[0])
            .dim(ks[1])
            .dim(ks[2]);
        unsafe {
            self.launch_1d_kernel("conv1d", "conv3_bwd_wb_f32", total, BLOCK, 0, &mut args)
        }
    }

    /// Input gradient of the three causal convolutions, summed over the
    /// convolutions (`conv3_bwd_dx_f32`). Overwrites `dx`.
    ///
    /// # Safety
    /// - `d_concat`: `[t, 3*c]`. `w[q]`: `[c, c, ks[q]]`. `dx`: `[t, c]`.
    pub unsafe fn conv3_bwd_dx(
        &mut self,
        d_concat: GpuPtr,
        w: [GpuPtr; 3],
        dx: GpuPtr,
        t: usize,
        c: usize,
        ks: [usize; 3],
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(d_concat.0 as *const f32)
            .ptr(w[0].0 as *const f32)
            .ptr(w[1].0 as *const f32)
            .ptr(w[2].0 as *const f32)
            .ptr_mut(dx.0 as *mut f32)
            .dim(t)
            .dim(c)
            .dim(ks[0])
            .dim(ks[1])
            .dim(ks[2]);
        unsafe {
            self.launch_1d_kernel("conv1d", "conv3_bwd_dx_f32", t * c, BLOCK, 0, &mut args)
        }
    }

    /// Multi-tensor sum of squares: one launch over a device table of
    /// `n_tensors` buffers (`ptrs`: device array of pointers, `lens`: device
    /// i32 lengths). Writes `n_blocks` partial sums to `partial`; reduce
    /// them with [`clip_scale`](Self::clip_scale).
    ///
    /// # Safety
    /// `ptrs`/`lens` hold `n_tensors` valid entries; `partial` has `n_blocks` floats.
    pub unsafe fn multi_sumsq_partial(
        &mut self,
        ptrs: GpuPtr,
        lens: GpuPtr,
        n_tensors: usize,
        partial: GpuPtr,
        n_blocks: u32,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(ptrs.0 as *const u8)
            .ptr(lens.0 as *const i32)
            .dim(n_tensors)
            .ptr_mut(partial.0 as *mut f32);
        unsafe {
            self.launch_kernel("adam", "multi_sumsq_partial_f32",
                (n_blocks, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }

    /// Multi-tensor in-place scale by the device scalar `scale[1]` (the
    /// output of [`clip_scale`](Self::clip_scale)). No-op pass when it is 1.
    ///
    /// # Safety
    /// `ptrs`/`lens` hold `n_tensors` valid entries; `scale` has 2 floats.
    pub unsafe fn multi_scale_dev(
        &mut self,
        ptrs: GpuPtr,
        lens: GpuPtr,
        n_tensors: usize,
        scale: GpuPtr,
        n_blocks: u32,
    ) -> Result<()> {
        let mut args = Args::new()
            .ptr(ptrs.0 as *const u8)
            .ptr(lens.0 as *const i32)
            .dim(n_tensors)
            .ptr(scale.0 as *const f32);
        unsafe {
            self.launch_kernel("adam", "multi_scale_dev_f32",
                (n_blocks, 1, 1), (BLOCK, 1, 1), 0, &mut args)
        }
    }
}

// ── Generic launch entry (batched training kernels) ───────────────────────

impl GpuContext {
    /// Launch any kernel of a loaded module with an explicit grid.
    ///
    /// For callers that own their kernel signatures (the batched BRASA
    /// training step in `iara-brasa`). `grid_x` is the number of blocks: it
    /// should come from the problem size, not from the number of compute units.
    ///
    /// # Safety
    /// `args` must match the kernel signature in type and order, and every
    /// pointer in it must be a valid device pointer of the expected size.
    pub unsafe fn launch_module_kernel(
        &mut self,
        module_name: &'static str,
        kernel_name: &'static str,
        grid_x: u32,
        block_x: u32,
        shared_bytes: u32,
        args: &mut Args,
    ) -> Result<()> {
        unsafe {
            self.launch_kernel(module_name, kernel_name, (grid_x.max(1), 1, 1), (block_x, 1, 1), shared_bytes, args)
        }
    }
}

// ── Quantised inference (qinfer.hip) ──────────────────────────────────────

impl GpuContext {
    /// Launch a kernel of the `qinfer` module (`qspec` for `qv_*` names) on the default stream with
    /// `groups` workgroups of `lanes` work-items.
    ///
    /// The argument lists live next to their only caller
    /// (`iara_serve::qmodel`), which owns every buffer involved.
    ///
    /// # Safety
    /// `args` must match the kernel signature in `kernels/qinfer.hip`, and all
    /// device pointers in it must be valid for the sizes the kernel touches.
    pub unsafe fn qinfer_launch(
        &mut self,
        kernel_name: &'static str,
        groups: u32,
        lanes: u32,
        args: &mut Args,
    ) -> Result<()> {
        let module = if kernel_name.starts_with("qv_") { "qspec" } else { "qinfer" };
        unsafe { self.launch_kernel(module, kernel_name, (groups, 1, 1), (lanes, 1, 1), 0, args) }
    }
}

// ── F16 matrix products (fine-tuning) ─────────────────────────────────────

impl GpuContext {
    /// F16 matrix multiply: `C = alpha * op(A) * op(B) + beta * C`, every
    /// operand stored as IEEE F16, products accumulated in F32.
    ///
    /// Row-major, same dimension rules as [`gemm_f32`](Self::gemm_f32).
    ///
    /// # Safety
    /// All pointers must be valid device allocations of the correct size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16(
        &self,
        a: GpuPtr,
        b: GpuPtr,
        c: GpuPtr,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<()> {
        let dim = |v: usize| i32::try_from(v).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("gemm_f16: dimension {v} overflows i32"),
        });
        let (mi, ni, ki) = (dim(m)?, dim(n)?, dim(k)?);
        let op = |t: bool| if t { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
        // Row-major -> column-major: A and B swap places, transposes carry over.
        let status = unsafe {
            ffi::hipblasGemmEx(
                self.blas().as_raw(),
                op(trans_b),
                op(trans_a),
                ni,
                mi,
                ki,
                &alpha as *const f32 as *const c_void,
                b.0 as *const c_void,
                ffi::HIP_R_16F,
                if trans_b { ki } else { ni },
                a.0 as *const c_void,
                ffi::HIP_R_16F,
                if trans_a { mi } else { ki },
                &beta as *const f32 as *const c_void,
                c.0,
                ffi::HIP_R_16F,
                ni,
                ffi::HIPBLAS_COMPUTE_32F,
                ffi::HIPBLAS_GEMM_DEFAULT,
            )
        };
        if status == ffi::HIPBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(HipError::Hip { code: status, msg: format!("gemm_f16 [{m} x {n} x {k}]: hipBLAS status {status}") })
        }
    }
}

/// Contract of both RoPE launches (the null cache of an earlier bug): data and
/// both caches non-null, an even non-zero head width, and an item count that
/// fits the kernel's `int` index. Returns the item count.
#[allow(clippy::too_many_arguments)]
fn rope_items(data: GpuPtr, cos: GpuPtr, sin: GpuPtr, batch: usize, seq_len: usize, n_heads: usize, d_head: usize) -> usize {
    let total = batch.checked_mul(seq_len).and_then(|x| x.checked_mul(n_heads)).and_then(|x| x.checked_mul(d_head / 2));
    iara_contract::contract!(d_head > 0 && d_head.is_multiple_of(2), "RoPE head width {d_head} must be even");
    iara_contract::contract!(total.is_some_and(|t| t <= i32::MAX as usize), "RoPE over {batch}x{seq_len}x{n_heads}x{d_head} overflows");
    let total = total.unwrap_or(0);
    iara_contract::contract_nonnull!(total; data, cos, sin);
    total
}

/// LDS bytes of `gemv_shmem_f32` for an input of `k` floats: refused when the
/// whole vector does not fit the 64 KB of LDS of RDNA2/CDNA, or `k` is 0.
pub fn gemv_shmem_lds_bytes(k: usize) -> Result<usize> {
    const MAX_LDS_BYTES: usize = 65536;
    match k.checked_mul(std::mem::size_of::<f32>()) {
        Some(bytes) if k > 0 && bytes <= MAX_LDS_BYTES => Ok(bytes),
        _ => Err(HipError::Hip {
            code: -1,
            msg: format!("gemv_shmem_f32: k={k} needs 1 to {} floats of LDS (limit {MAX_LDS_BYTES} bytes); use gemv_f32", MAX_LDS_BYTES / 4),
        }),
    }
}

#[cfg(test)]
mod gemv_shmem_size_tests {
    use super::gemv_shmem_lds_bytes;

    /// The callers use k <= 5120 (20 KB); the limit is the 64 KB of LDS.
    #[test]
    fn lds_size_is_checked_before_the_launch() {
        assert_eq!(gemv_shmem_lds_bytes(5120).unwrap(), 20480);
        assert_eq!(gemv_shmem_lds_bytes(16384).unwrap(), 65536);
        assert!(gemv_shmem_lds_bytes(16385).is_err());
        assert!(gemv_shmem_lds_bytes(0).is_err());
        assert!(gemv_shmem_lds_bytes(usize::MAX).is_err());
    }
}
