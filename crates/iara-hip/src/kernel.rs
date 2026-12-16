//! Kernel module loading, function lookup, argument packing and launch.

use crate::error::{hip_check, HipError, Result};
use crate::ffi;
use crate::kprof;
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

// ── Function cache ──────────────────────────────────────────────────────────

/// One cached handle, keyed by the addresses of the two name literals.
#[derive(Clone, Copy)]
struct FuncSlot {
    module: &'static str,
    kernel: &'static str,
    func: ffi::hipFunction_t,
}

/// Cache of kernel function handles keyed by the ADDRESS of the `'static`
/// module and kernel names, not by their contents.
///
/// Call sites pass string literals, so a steady-state lookup is one
/// multiplication and two pointer comparisons: no allocation, no string
/// hashing. The same name written at two call sites may occupy two slots
/// (both hold the same handle), which is harmless.
pub struct FuncCache {
    /// Open-addressing table, length is a power of two, at most half full.
    slots: Vec<Option<FuncSlot>>,
    len: usize,
}

impl Default for FuncCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FuncCache {
    /// Create an empty cache.
    pub fn new() -> Self {
        Self { slots: vec![None; 512], len: 0 }
    }

    #[inline]
    fn start(module: &'static str, kernel: &'static str, mask: usize) -> usize {
        let key = (kernel.as_ptr() as u64) ^ (module.as_ptr() as u64).rotate_left(32);
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & mask
    }

    /// Cached handle of `module::kernel`, if [`insert`](Self::insert)ed before.
    #[inline]
    pub fn get(&self, module: &'static str, kernel: &'static str) -> Option<ffi::hipFunction_t> {
        let mask = self.slots.len() - 1;
        let mut i = Self::start(module, kernel, mask);
        while let Some(s) = &self.slots[i] {
            // Fat-pointer equality: address AND length (literals can overlap).
            if ptr::eq(s.kernel, kernel) && ptr::eq(s.module, module) {
                return Some(s.func);
            }
            i = (i + 1) & mask;
        }
        None
    }

    /// Store a handle. Grows the table when it gets half full.
    pub fn insert(&mut self, module: &'static str, kernel: &'static str, func: ffi::hipFunction_t) {
        if (self.len + 1) * 2 > self.slots.len() {
            let bigger = vec![None; self.slots.len() * 2];
            let old = std::mem::replace(&mut self.slots, bigger);
            self.len = 0;
            for s in old.into_iter().flatten() {
                self.insert(s.module, s.kernel, s.func);
            }
        }
        let mask = self.slots.len() - 1;
        let mut i = Self::start(module, kernel, mask);
        while self.slots[i].is_some() {
            i = (i + 1) & mask;
        }
        self.slots[i] = Some(FuncSlot { module, kernel, func });
        self.len += 1;
    }
}

// ── Launch geometry limit ───────────────────────────────────────────────────

/// Threads per block assumed by the limit (the standard block size).
const GRID_BLOCK_THREADS: u64 = 256;

/// How many times the resident thread capacity of the GPU one launch may
/// queue: enough to keep every unit busy until the last block, without paying
/// block set-up for blocks that add no parallelism.
const GRID_OVERSUBSCRIPTION: u64 = 8;

static MAX_GRID_BLOCKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Upper bound on the grid size of grid-stride launches: 8 x the number of
/// 256-thread blocks the real device can hold at once. Gives 1280 on the
/// RX 6750 XT (40 CUs, 40960 resident threads).
///
/// Queried once, on device 0, unless [`set_grid_device`] ran before.
#[inline]
pub fn max_grid_blocks() -> u32 {
    match MAX_GRID_BLOCKS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => set_grid_device(0),
        n => n,
    }
}

/// Derive [`max_grid_blocks`] from the properties of `device_id`. Returns the
/// new limit; keeps the RX 6750 XT value when the query fails.
pub fn set_grid_device(device_id: i32) -> u32 {
    let threads = crate::device::resident_threads(device_id).unwrap_or(0);
    let blocks = match threads * GRID_OVERSUBSCRIPTION / GRID_BLOCK_THREADS {
        0 => 1280,
        n => n.min(u32::MAX as u64) as u32,
    };
    MAX_GRID_BLOCKS.store(blocks, std::sync::atomic::Ordering::Relaxed);
    blocks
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
        let mut issue = || ffi::hipModuleLaunchKernel(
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
        );
        hip_check(if kprof::enabled() {
            kprof::measure(kprof::Key::Kernel(func as usize), issue)
        } else {
            issue()
        })
    }
}

/// Convenience: 1-D grid-stride launch over `n` items with a fixed block size.
///
/// The grid is capped at [`max_grid_blocks`]; the grid-stride loop in the
/// kernel covers the remaining items.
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
    let grid_x = n.div_ceil(block as usize).clamp(1, max_grid_blocks() as usize) as u32;
    unsafe { launch(func, (grid_x, 1, 1), (block, 1, 1), shared_mem, stream, args) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn func_cache_finds_every_entry_after_growth() {
        // Distinct 'static names, more than the initial table can hold.
        let names: Vec<&'static str> =
            (0..700).map(|i| &*Box::leak(format!("kernel_{i}").into_boxed_str())).collect();
        let mut cache = FuncCache::new();
        for (i, &n) in names.iter().enumerate() {
            assert!(cache.get("module", n).is_none());
            cache.insert("module", n, (i + 1) as ffi::hipFunction_t);
        }
        for (i, &n) in names.iter().enumerate() {
            assert_eq!(cache.get("module", n), Some((i + 1) as ffi::hipFunction_t));
        }
        // Same start address, different length: a different name.
        assert!(cache.get("module", &names[10][..8]).is_none());
        assert!(cache.get("other", names[0]).is_none());
    }
}
