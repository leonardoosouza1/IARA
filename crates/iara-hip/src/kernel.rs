//! Kernel module loading, function lookup, argument packing and launch.

use crate::code_object::{self, Signature};
use crate::error::{hip_check, HipError, Result};
use crate::ffi;
use crate::kprof;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::ptr;
use std::sync::{Arc, RwLock};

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

/// A kernel as the launch path needs it: names for messages, the handle, and
/// the parameter list the arguments are compared with.
#[derive(Clone, Copy, Debug)]
pub struct Kernel<'a> {
    /// Module name.
    pub module: &'a str,
    /// Kernel name.
    pub name: &'a str,
    /// Function handle.
    pub func: ffi::hipFunction_t,
    /// Parameter list from the code object.
    pub signature: Signature,
}

/// What is known about a handle returned by [`Module::get_function`].
struct KnownFunction {
    module: String,
    name: String,
    signature: Signature,
}

/// Handles given out so far, for launches that only carry the raw handle.
static KNOWN: RwLock<Option<HashMap<usize, Arc<KnownFunction>>>> = RwLock::new(None);

fn known_function(func: ffi::hipFunction_t) -> Result<Arc<KnownFunction>> {
    let known = KNOWN.read().unwrap_or_else(|e| e.into_inner());
    known.as_ref().and_then(|k| k.get(&(func as usize))).cloned().ok_or_else(|| HipError::Hip {
        code: -1,
        msg: "kernel handle was not obtained from Module::get_function".into(),
    })
}

/// RAII wrapper around a loaded HIP code-object module.
pub struct Module {
    raw: ffi::hipModule_t,
    name: String,
    signatures: HashMap<String, Signature>,
}

unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    /// Load a module from an in-memory code object (`.hsaco` bytes, ELF or
    /// Clang offload bundle).
    pub fn from_bytes(image: &[u8]) -> Result<Self> {
        Self::from_bytes_named("(unnamed)", image)
    }

    /// Like [`from_bytes`](Self::from_bytes), with the name used in messages.
    ///
    /// Also reads the parameter list of every kernel from the code object, so
    /// that launches can be checked. Fails when it cannot be read.
    pub fn from_bytes_named(name: &str, image: &[u8]) -> Result<Self> {
        let signatures = code_object::signatures(image).map_err(|e| HipError::Hip {
            code: -1,
            msg: format!("cannot read the kernel signatures of module '{name}': {e}"),
        })?;
        let mut m: ffi::hipModule_t = ptr::null_mut();
        unsafe { hip_check(ffi::hipModuleLoadData(&mut m, image.as_ptr() as *const _))? };
        Ok(Self { raw: m, name: name.to_string(), signatures: signatures.into_iter().collect() })
    }

    /// Load a module from a file path on disk.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let image = std::fs::read(path).map_err(|e| HipError::Hip {
            code: -1,
            msg: format!("cannot read {}: {e}", path.display()),
        })?;
        Self::from_bytes_named(&path.display().to_string(), &image)
    }

    /// Look up a kernel function by name inside this module.
    pub fn get_function(&self, name: &str) -> Result<ffi::hipFunction_t> {
        let c_name = CString::new(name).map_err(|_| HipError::Hip {
            code: -1,
            msg: format!("invalid kernel name: {name}"),
        })?;
        let mut f: ffi::hipFunction_t = ptr::null_mut();
        unsafe { hip_check(ffi::hipModuleGetFunction(&mut f, self.raw, c_name.as_ptr()))? };
        let info = KnownFunction {
            module: self.name.clone(),
            name: name.to_string(),
            signature: self.signature(name)?,
        };
        let mut known = KNOWN.write().unwrap_or_else(|e| e.into_inner());
        known.get_or_insert_default().insert(f as usize, Arc::new(info));
        Ok(f)
    }

    /// Parameter list of kernel `name`.
    pub fn signature(&self, name: &str) -> Result<Signature> {
        self.signatures.get(name).copied().ok_or_else(|| HipError::Hip {
            code: -1,
            msg: format!("no kernel '{name}' in module '{}'", self.name),
        })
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

/// Cache of kernels (handle and parameter list) keyed by the ADDRESS of the `'static`
/// module and kernel names, not by their contents.
///
/// Call sites pass string literals, so a steady-state lookup is one
/// multiplication and two pointer comparisons: no allocation, no string
/// hashing. The same name written at two call sites may occupy two slots
/// (both hold the same handle), which is harmless.
pub struct FuncCache {
    /// Open-addressing table, length is a power of two, at most half full.
    slots: Vec<Option<Kernel<'static>>>,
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

    /// Cached entry of `module::kernel`, if [`insert`](Self::insert)ed before.
    #[inline]
    pub fn get(&self, module: &'static str, kernel: &'static str) -> Option<Kernel<'static>> {
        let mask = self.slots.len() - 1;
        let mut i = Self::start(module, kernel, mask);
        while let Some(s) = &self.slots[i] {
            // Fat-pointer equality: address AND length (literals can overlap).
            if ptr::eq(s.name, kernel) && ptr::eq(s.module, module) {
                return Some(*s);
            }
            i = (i + 1) & mask;
        }
        None
    }

    /// Store a kernel. Grows the table when it gets half full.
    pub fn insert(&mut self, kernel: Kernel<'static>) {
        if (self.len + 1) * 2 > self.slots.len() {
            let bigger = vec![None; self.slots.len() * 2];
            let old = std::mem::replace(&mut self.slots, bigger);
            self.len = 0;
            for s in old.into_iter().flatten() {
                self.insert(s);
            }
        }
        let mask = self.slots.len() - 1;
        let mut i = Self::start(kernel.module, kernel.name, mask);
        while self.slots[i].is_some() {
            i = (i + 1) & mask;
        }
        self.slots[i] = Some(kernel);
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

/// Most arguments one kernel can take. Loading a module with a kernel that has
/// more fails, so raising this is the only thing a larger kernel needs.
pub const MAX_ARGS: usize = 32;

/// Kernel argument pack: each value occupies an 8-byte slot. The HIP module
/// launch API reads through a pointer-to-pointer indirection, so each slot is
/// passed by address at launch time.
///
/// The pack remembers which arguments are pointers and which are 4-byte
/// values; a launch compares that with the parameter list of the kernel.
pub struct Args {
    vals: [u64; MAX_ARGS],
    n: usize,
    /// Bit `i`: argument `i` is a device pointer.
    pointers: u32,
    /// Bit `i`: argument `i` is a 4-byte value.
    words: u32,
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
            vals: [0; MAX_ARGS],
            n: 0,
            pointers: 0,
            words: 0,
        }
    }

    /// Push a raw 8-byte slot (builder pattern). Its kind is not checked at
    /// launch: prefer the typed methods.
    pub fn push(mut self, v: u64) -> Self {
        assert!(self.n < MAX_ARGS, "too many kernel args (max {MAX_ARGS})");
        self.vals[self.n] = v;
        self.n += 1;
        self
    }

    fn push_pointer(mut self, v: u64) -> Self {
        self.pointers |= 1 << self.n;
        self.push(v)
    }

    fn push_word(mut self, v: u32) -> Self {
        self.words |= 1 << self.n;
        self.push(v as u64)
    }

    /// Push a device pointer argument.
    pub fn ptr<T>(self, p: *const T) -> Self {
        self.push_pointer(p as usize as u64)
    }

    /// Push a mutable device pointer argument.
    pub fn ptr_mut<T>(self, p: *mut T) -> Self {
        self.push_pointer(p as usize as u64)
    }

    /// Push an `i32` scalar (stored in the low 4 bytes, little-endian).
    pub fn i32(self, v: i32) -> Self {
        self.push_word(v as u32)
    }

    /// Push a `u32` scalar.
    pub fn u32(self, v: u32) -> Self {
        self.push_word(v)
    }

    /// Push an `f32` scalar (bit-cast to the low 4 bytes).
    pub fn f32(self, v: f32) -> Self {
        self.push_word(v.to_bits())
    }

    /// Push a `usize` value as an `i32` kernel argument (panics if it overflows).
    pub fn dim(self, v: usize) -> Self {
        let v = i32::try_from(v).expect("dimension does not fit in i32");
        self.push_word(v as u32)
    }

    /// True when count and kinds agree with the parameter list `s`. An
    /// argument pushed raw agrees with any parameter.
    #[inline]
    fn matches(&self, s: &Signature) -> bool {
        self.n == s.count as usize && self.pointers & !s.pointers == 0 && self.words & !s.words == 0
    }

    /// Error for arguments that do not match `kernel`.
    #[cold]
    fn mismatch(&self, kernel: &Kernel) -> HipError {
        let given = Signature { count: self.n as u32, pointers: self.pointers, words: self.words };
        HipError::Hip {
            code: -1,
            msg: format!(
                "kernel '{}::{}' takes {} arguments [{}], given {} [{}] (p pointer, w 4-byte value); not launched",
                kernel.module, kernel.name,
                kernel.signature.count, kernel.signature.describe(),
                given.count, given.describe(),
            ),
        }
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
/// Returns an error, without launching, when `args` differs from the kernel's
/// parameter list in count or kind (pointer or 4-byte value).
///
/// # Safety
/// - `func` must come from [`Module::get_function`] of a module still loaded.
/// - `args` must contain the correct values in the correct order.
/// - Device pointers in the arguments must be valid.
pub unsafe fn launch(
    func: ffi::hipFunction_t,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem: u32,
    stream: ffi::hipStream_t,
    args: &mut Args,
) -> Result<()> {
    let k = known_function(func)?;
    let kernel = Kernel { module: &k.module, name: &k.name, func, signature: k.signature };
    unsafe { launch_kernel(&kernel, grid, block, shared_mem, stream, args) }
}

/// [`launch`] for a kernel whose parameter list is at hand.
///
/// # Safety
/// Same requirements as [`launch`].
pub unsafe fn launch_kernel(
    kernel: &Kernel,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem: u32,
    stream: ffi::hipStream_t,
    args: &mut Args,
) -> Result<()> {
    if !args.matches(&kernel.signature) {
        return Err(args.mismatch(kernel));
    }
    // Rule: an empty grid (n = 0 items) is a no-op: Ok, nothing launched, for
    // every caller (grids computed as `n.div_ceil(b)` are 0 for n = 0). A kernel
    // that must write something for n = 0 (a sum of nothing) needs its caller
    // to write it.
    if grid_is_empty(grid) && launch_shape_ok((1, 1, 1), block, shared_mem) {
        EMPTY_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Ok(());
    }
    // Contract: a launch HIP can run (no empty block, at most 1024
    // threads per block, at most 64 KB of shared memory).
    iara_contract::contract!(launch_shape_ok(grid, block, shared_mem), "{}: grid {grid:?} block {block:?} shared {shared_mem}", kernel.name);
    let func = kernel.func;
    unsafe {
        LAUNCH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let n = args.n;
        let mut ptrs: [*mut c_void; MAX_ARGS] = [ptr::null_mut(); MAX_ARGS];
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

/// Launches skipped because their grid was empty (n = 0), see [`launch_kernel`].
static EMPTY_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of launches skipped as empty (grid with a zero dimension) since start.
pub fn empty_launch_count() -> u64 {
    EMPTY_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a grid has a zero dimension (no block would run).
#[inline]
pub fn grid_is_empty(grid: (u32, u32, u32)) -> bool {
    grid.0 == 0 || grid.1 == 0 || grid.2 == 0
}

/// Whether a grid and block shape can be launched: every dimension at least 1,
/// at most 1024 threads per block, at most 64 KB of shared memory.
pub fn launch_shape_ok(grid: (u32, u32, u32), block: (u32, u32, u32), shared_mem: u32) -> bool {
    let threads = block.0 as u128 * block.1 as u128 * block.2 as u128;
    grid.0 >= 1 && grid.1 >= 1 && grid.2 >= 1 && (1..=1024).contains(&threads) && shared_mem <= 65_536
}

/// Blocks of a 1-D grid-stride launch over `n` items, capped at
/// [`max_grid_blocks`]; 0 for `n = 0` (an empty launch, a no-op in
/// [`launch_kernel`]).
///
/// Contract: `block > 0`, and the `int` index of `GS_LOOP` never wraps. The
/// loop runs `i < n; i += grid*block`, so its last increment reaches at most
/// `n - 1 + grid*block`, which must stay `<= i32::MAX`:
/// `n + grid*block <= i32::MAX + 1` (see [`gs_loop_fits`]).
#[inline]
pub fn grid_1d(n: usize, block: u32) -> u32 {
    iara_contract::contract!(block > 0, "1-D launch over {n} items with blocks of {block}");
    let grid = n.div_ceil(block as usize).min(max_grid_blocks() as usize);
    iara_contract::contract!(gs_loop_fits(n, grid as u64 * block as u64),
        "1-D launch over {n} items with {grid} blocks of {block}: the int index of GS_LOOP would wrap");
    grid as u32
}

/// Whether a grid-stride loop `for (int i = tid; i < n; i += stride)` over `n`
/// items with `stride` threads stays inside `int`: `n - 1 + stride <= i32::MAX`.
#[inline]
pub fn gs_loop_fits(n: usize, stride: u64) -> bool {
    n == 0 || (n as u128 - 1 + stride as u128) <= i32::MAX as u128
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
    unsafe { launch(func, (grid_1d(n, block), 1, 1), (block, 1, 1), shared_mem, stream, args) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_are_compared_by_count_and_kind() {
        // Parameters: pointer, 4-byte value, 8-byte value.
        let s = Signature { count: 3, pointers: 0b001, words: 0b010 };
        let p = ptr::null::<f32>();
        assert!(Args::new().ptr(p).i32(1).push(1).matches(&s));
        assert!(!Args::new().ptr(p).i32(1).matches(&s), "one missing");
        assert!(!Args::new().ptr(p).ptr(p).i32(1).push(1).matches(&s), "first pointer pushed twice");
        assert!(!Args::new().i32(1).ptr(p).push(1).matches(&s), "swapped kinds");
        assert!(!Args::new().ptr(p).i32(1).i32(1).matches(&s), "4 bytes for an 8-byte parameter");
    }

    #[test]
    fn func_cache_finds_every_entry_after_growth() {
        // Distinct 'static names, more than the initial table can hold.
        let names: Vec<&'static str> =
            (0..700).map(|i| &*Box::leak(format!("kernel_{i}").into_boxed_str())).collect();
        let mut cache = FuncCache::new();
        for (i, &n) in names.iter().enumerate() {
            assert!(cache.get("module", n).is_none());
            let func = (i + 1) as ffi::hipFunction_t;
            cache.insert(Kernel { module: "module", name: n, func, signature: Signature::default() });
        }
        for (i, &n) in names.iter().enumerate() {
            assert_eq!(cache.get("module", n).unwrap().func, (i + 1) as ffi::hipFunction_t);
        }
        // Same start address, different length: a different name.
        assert!(cache.get("module", &names[10][..8]).is_none());
        assert!(cache.get("other", names[0]).is_none());
    }

    /// Contract of every launch: thousands of random shapes, the check agrees
    /// with the definition (dims >= 1, 1..=1024 threads, <= 64 KB shared).
    #[test]
    fn launch_shapes() {
        let mut r = iara_contract::TestRng::new(51);
        let dim = |r: &mut iara_contract::TestRng| [0u32, 1, 2, 7, 32, 64, 256, 1024, 2048, u32::MAX][r.below(10)];
        for _ in 0..20_000 {
            let g = (dim(&mut r), dim(&mut r), dim(&mut r));
            let b = (dim(&mut r), dim(&mut r), dim(&mut r));
            let sh = [0u32, 1024, 65_536, 65_537, u32::MAX][r.below(5)];
            let threads = b.0 as u128 * b.1 as u128 * b.2 as u128;
            let want = g.0 > 0 && g.1 > 0 && g.2 > 0 && threads > 0 && threads <= 1024 && sh <= 65_536;
            assert_eq!(launch_shape_ok(g, b, sh), want, "{g:?} {b:?} {sh}");
        }
    }

    /// Contract: a 1-D launch whose `GS_LOOP` index would wrap is refused; the
    /// bound is exact (`n + grid*block = i32::MAX + 1` passes, one more fails).
    #[test]
    fn grid_1d_refuses_int_overflow() {
        MAX_GRID_BLOCKS.store(1280, std::sync::atomic::Ordering::Relaxed);
        let stride = 1280usize * 256;
        let top = i32::MAX as usize + 1 - stride;
        assert_eq!(grid_1d(top, 256), 1280);
        // Simulate the last steps of the loop in 64-bit: the largest index reached stays in int.
        let last_i = (top - 1) / stride * stride + (top - 1) % stride;
        assert!(last_i + stride <= i32::MAX as usize);
        assert!(std::panic::catch_unwind(|| grid_1d(top + 1, 256)).is_err());
        assert!(std::panic::catch_unwind(|| grid_1d(i32::MAX as usize, 256)).is_err(), "the old bound n <= i32::MAX was too loose");
        // Uncapped grids: stride >= n, so n is bounded near 2^30.
        assert!(gs_loop_fits(1 << 30, 1 << 30));
        assert!(!gs_loop_fits((1 << 30) + 1, 1 << 30));
        assert!(std::panic::catch_unwind(|| grid_1d(10, 0)).is_err());
        assert_eq!(grid_1d(0, 256), 0, "n = 0: empty grid");
        assert_eq!(grid_1d(1, 256), 1);
    }

    /// Rule: an empty grid (n = 0) returns Ok without launching (no HIP call,
    /// the launch counter does not move); a bad block is still refused, and an
    /// argument mismatch is still an error.
    #[test]
    fn an_empty_grid_is_a_no_op() {
        let k = Kernel { module: "m", name: "k", func: ptr::null_mut(), signature: Signature { count: 1, pointers: 0, words: 0b1 } };
        let before = launch_count();
        let skipped = empty_launch_count();
        for grid in [(0, 1, 1), (4, 0, 1), (1, 1, 0)] {
            unsafe { launch_kernel(&k, grid, (256, 1, 1), 0, ptr::null_mut(), &mut Args::new().i32(0)).unwrap(); }
        }
        assert_eq!(launch_count(), before);
        assert_eq!(empty_launch_count(), skipped + 3);
        assert!(unsafe { launch_kernel(&k, (0, 1, 1), (256, 1, 1), 0, ptr::null_mut(), &mut Args::new()) }.is_err(), "arguments");
        assert!(std::panic::catch_unwind(|| unsafe {
            launch_kernel(&k, (0, 1, 1), (0, 1, 1), 0, ptr::null_mut(), &mut Args::new().i32(0))
        }).is_err(), "empty block");
        assert!(std::panic::catch_unwind(|| unsafe {
            launch_kernel(&k, (0, 1, 1), (2048, 1, 1), 0, ptr::null_mut(), &mut Args::new().i32(0))
        }).is_err(), "too many threads");
    }
}
