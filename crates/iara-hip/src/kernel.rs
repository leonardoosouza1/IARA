//! Kernel module loading, function lookup, argument packing and launch.

use crate::error::{hip_check, HipError, Result};
use crate::ffi;
use std::ffi::{c_void, CString};
use std::ptr;

// ── Launch counter ──────────────────────────────────────────────────────────

static LAUNCH_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Total kernel launches since the last reset (useful for profiling).
pub fn launch_count() -> u64 {
    LAUNCH_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset the launch counter to zero.
pub fn reset_launch_count() {
    LAUNCH_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
}

// ── Module ──────────────────────────────────────────────────────────────────

/// RAII wrapper around a loaded HIP code-object module.
pub struct Module {
    raw: ffi::hipModule_t,
}

unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    /// Load a module from an in-memory code object (`.hsaco` bytes, ELF or
    /// Clang offload bundle).
    pub fn from_bytes(image: &[u8]) -> Result<Self> {
        let mut m: ffi::hipModule_t = ptr::null_mut();
        unsafe { hip_check(ffi::hipModuleLoadData(&mut m, image.as_ptr() as *const _))? };
        Ok(Self { raw: m })
    }

    /// Load a module from a file path on disk.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let c_path = CString::new(path.to_str().unwrap_or("")).map_err(|_| HipError::Hip {
            code: -1,
            msg: "invalid path".into(),
        })?;
        let mut m: ffi::hipModule_t = ptr::null_mut();
        unsafe { hip_check(ffi::hipModuleLoad(&mut m, c_path.as_ptr()))? };
        Ok(Self { raw: m })
    }

    /// Look up a kernel function by name inside this module.
    pub fn get_function(&self, name: &str) -> Result<ffi::hipFunction_t> {
        let c_name = CString::new(name).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("invalid kernel name: {name}"),
        })?;
        let mut f: ffi::hipFunction_t = ptr::null_mut();
        unsafe { hip_check(ffi::hipModuleGetFunction(&mut f, self.raw, c_name.as_ptr()))? };
        Ok(f)
    }

    /// Raw module handle.
    pub fn as_raw(&self) -> ffi::hipModule_t {
        self.raw
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                ffi::hipModuleUnload(self.raw);
            }
        }
    }
}

// ── Args ────────────────────────────────────────────────────────────────────

/// Kernel argument pack: each value occupies an 8-byte slot. The HIP module
/// launch API reads through a pointer-to-pointer indirection, so each slot is
/// passed by address at launch time.
pub struct Args {
    vals: [u64; 16],
    n: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self::new()
    }
}

impl Args {
    /// Create an empty argument list.
    pub fn new() -> Self {
        Self {
            vals: [0; 16],
            n: 0,
        }
    }

    /// Push a raw `u64` value (builder pattern).
    pub fn push(mut self, v: u64) -> Self {
        assert!(self.n < 16, "too many kernel args (max 16)");
        self.vals[self.n] = v;
        self.n += 1;
        self
    }

    /// Push a device pointer argument.
    pub fn ptr<T>(self, p: *const T) -> Self {
        self.push(p as usize as u64)
    }

    /// Push a mutable device pointer argument.
    pub fn ptr_mut<T>(self, p: *mut T) -> Self {
        self.push(p as usize as u64)
    }

    /// Push an `i32` scalar (stored in the low 4 bytes, little-endian).
    pub fn i32(self, v: i32) -> Self {
        self.push(v as u32 as u64)
    }

    /// Push a `u32` scalar.
    pub fn u32(self, v: u32) -> Self {
        self.push(v as u64)
    }

    /// Push an `f32` scalar (bit-cast to the low 4 bytes).
    pub fn f32(self, v: f32) -> Self {
        self.push(v.to_bits() as u64)
    }

    /// Push a `usize` value as an `i32` kernel argument (panics if it overflows).
    pub fn dim(self, v: usize) -> Self {
        let v = i32::try_from(v).expect("dimension does not fit in i32");
        self.push(v as u32 as u64)
    }

    /// Number of arguments pushed so far.
    pub fn len(&self) -> usize {
        self.n
    }

    /// True when no arguments have been pushed.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

// ── Launch ──────────────────────────────────────────────────────────────────

/// Launch a kernel with explicit grid and block dimensions.
///
/// # Safety
/// - `func` must be a valid function handle from a loaded module.
/// - `args` must contain the correct argument types in the correct order.
/// - Device pointers in the arguments must be valid.
pub unsafe fn launch(
    func: ffi::hipFunction_t,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem: u32,
    stream: ffi::hipStream_t,
    args: &mut Args,
) -> Result<()> {
    unsafe {
        LAUNCH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let n = args.n;
        let mut ptrs: [*mut c_void; 16] = [ptr::null_mut(); 16];
        for i in 0..n {
            ptrs[i] = &mut args.vals[i] as *mut u64 as *mut c_void;
        }
        hip_check(ffi::hipModuleLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            shared_mem,
            stream,
            ptrs.as_mut_ptr(),
            ptr::null_mut(),
        ))
    }
}

/// Convenience: 1-D grid-stride launch over `n` items with a fixed block size.
///
/// # Safety
/// Same requirements as [`launch`].
pub unsafe fn launch_1d(
    func: ffi::hipFunction_t,
    n: usize,
    block: u32,
    shared_mem: u32,
    stream: ffi::hipStream_t,
    args: &mut Args,
) -> Result<()> {
    let grid_x = n.div_ceil(block as usize).clamp(1, 40 * 32) as u32;
    unsafe { launch(func, (grid_x, 1, 1), (block, 1, 1), shared_mem, stream, args) }
}
