//! GPU VRAM arena allocator.
//!
//! Allocates one large block from the GPU at boot via a single `hipMalloc` and
//! hands out 256-byte-aligned slices at zero overhead. Eliminates per-tensor
//! `hipMalloc` synchronisation during training (each call stalls the driver;
//! `CLAUDE.md` puts it at ~100-200 µs plus an implicit sync).
//!
//! # Layout
//!
//! ```text
//! base ──────────────────────────────────────────── base + capacity
//! │ PINNED (weights, grads, m, v)  │  FREE  │ TEMP (activations) │
//! │ ← grows right                  │        │        grows left → │
//! └────────────────────────────────┴────────┴────────────────────┘
//! ^                                ^                              ^
//! 0                           pin_top                        temp_top
//! ```
//!
//! **Pinned** allocations grow from offset 0 upward and survive [`VramPool::reset`].
//! **Temporary** allocations grow from `capacity` downward and are freed by
//! [`VramPool::reset`]. When `pin_top` meets `temp_top` the pool is exhausted.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::HipError;
use crate::ffi;

/// Convenience alias — same as [`crate::Result`] but keeps imports local.
type Result<T> = crate::error::Result<T>;

/// Alignment for all pool allocations (bytes).
/// AMD GPUs require 256-byte alignment for optimal coalesced memory access.
pub const ALIGN: usize = 256;

/// Round `n` up to the next multiple of [`ALIGN`].
#[inline]
const fn align_up(n: usize) -> usize {
    // Saturates: a size within ALIGN of usize::MAX becomes usize::MAX rounded
    // down, which no pool can hold (instead of wrapping to a tiny size).
    n.saturating_add(ALIGN - 1) & !(ALIGN - 1)
}

// ── PoolSlice ──────────────────────────────────────────────────────────────

/// A borrowed, typed handle to a region of GPU memory inside a [`VramPool`].
///
/// Does **not** free on drop — the pool owns all memory. The region is released
/// either by [`VramPool::reset`] (temporary allocations) or when the pool
/// itself is dropped.
pub struct PoolSlice<T> {
    ptr: *mut T,
    len: usize,
    /// Byte offset within the pool where this slice starts.
    pub pool_offset: usize,
    _marker: PhantomData<T>,
}

// SAFETY: PoolSlice is a typed view into GPU memory (or mock heap memory in
// tests). The underlying allocation is valid for the pool's lifetime.
unsafe impl<T: Send> Send for PoolSlice<T> {}
unsafe impl<T: Sync> Sync for PoolSlice<T> {}

impl<T> PoolSlice<T> {
    /// Raw mutable pointer to the start of this region on the device.
    pub fn as_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Number of `T` elements in this slice.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the slice has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

// ── VramPool ───────────────────────────────────────────────────────────────

/// GPU arena allocator backed by a single `hipMalloc`.
///
/// Thread-safe: all bookkeeping uses [`AtomicUsize`] with CAS loops.
/// Designed for single-GPU use — [`Ordering::Relaxed`] is sufficient.
pub struct VramPool {
    /// Base pointer — device memory (real) or heap memory (mock in tests).
    base: *mut u8,
    /// Total pool size in bytes.
    capacity: usize,
    /// Current top of pinned region (byte offset, grows upward from 0).
    pin_top: AtomicUsize,
    /// Current bottom of temp region (byte offset, grows downward from capacity).
    temp_top: AtomicUsize,
    /// When `Some`, the pool is backed by heap memory (test mock). The `Vec`
    /// keeps the allocation alive; on drop it frees the heap memory
    /// automatically. When `None`, `base` is GPU memory freed via `hipFree`.
    _mock_backing: Option<Vec<u8>>,
}

// SAFETY: VramPool holds a device pointer (or heap pointer in tests) that is
// valid for its lifetime. The atomics provide thread-safe bump allocation.
unsafe impl Send for VramPool {}
unsafe impl Sync for VramPool {}

impl VramPool {
    /// Allocate a pool of exactly `capacity_bytes` on the GPU.
    ///
    /// Queries free VRAM first via `hipMemGetInfo` and refuses if
    /// `capacity_bytes` exceeds 90% of free memory — a safety margin against
    /// OOM that leaves headroom for the driver and display compositor.
    pub fn new(capacity_bytes: usize) -> Result<Self> {
        if capacity_bytes == 0 {
            return Err(HipError::Hip {
                code: -1,
                msg: "VramPool: capacity must be > 0".into(),
            });
        }

        // Query free VRAM and enforce 90% cap.
        let (free, _total) = crate::device::mem_info()?;
        let limit = free * 9 / 10;
        if capacity_bytes > limit {
            return Err(HipError::Hip {
                code: -1,
                msg: format!(
                    "VramPool: requested {} bytes but only {} free ({} at 90% cap)",
                    capacity_bytes, free, limit,
                ),
            });
        }

        let ptr = unsafe { crate::memory::hip_malloc::<u8>(capacity_bytes)? };

        Ok(Self {
            base: ptr,
            capacity: capacity_bytes,
            pin_top: AtomicUsize::new(0),
            temp_top: AtomicUsize::new(capacity_bytes),
            _mock_backing: None,
        })
    }

    /// Allocate a pool using `fraction` of the currently free VRAM.
    ///
    /// `fraction` is clamped to `0.0 ..= 0.95`. The recommended default is
    /// `0.9` (90%), leaving headroom for the driver and display compositor.
    pub fn auto(fraction: f32) -> Result<Self> {
        let fraction = fraction.clamp(0.0, 0.95);
        let (free, _total) = crate::device::mem_info()?;
        let bytes = (free as f64 * fraction as f64) as usize;
        // Align down to ALIGN boundary.
        let bytes = bytes & !(ALIGN - 1);
        if bytes == 0 {
            return Err(HipError::Hip {
                code: -1,
                msg: "VramPool::auto: computed capacity is 0 (no free VRAM?)".into(),
            });
        }

        let ptr = unsafe { crate::memory::hip_malloc::<u8>(bytes)? };

        Ok(Self {
            base: ptr,
            capacity: bytes,
            pin_top: AtomicUsize::new(0),
            temp_top: AtomicUsize::new(bytes),
            _mock_backing: None,
        })
    }

    /// Create a mock pool backed by heap memory (for unit tests without a GPU).
    #[cfg(test)]
    pub fn new_mock(capacity_bytes: usize) -> Result<Self> {
        if capacity_bytes == 0 {
            return Err(HipError::Hip {
                code: -1,
                msg: "VramPool: capacity must be > 0".into(),
            });
        }
        let mut backing = vec![0u8; capacity_bytes];
        let base = backing.as_mut_ptr();
        Ok(Self {
            base,
            capacity: capacity_bytes,
            pin_top: AtomicUsize::new(0),
            temp_top: AtomicUsize::new(capacity_bytes),
            _mock_backing: Some(backing),
        })
    }

    /// Allocate `count` elements of type `T` from the **temporary** region.
    ///
    /// Temporary allocations grow downward from `capacity` and are freed by
    /// [`reset`](Self::reset). Every allocation is aligned to 256 bytes.
    pub fn alloc<T>(&self, count: usize) -> Result<PoolSlice<T>> {
        let byte_size = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| HipError::Hip {
                code: -1,
                msg: "VramPool::alloc: size overflow".into(),
            })?;
        let aligned = align_up(byte_size);
        if aligned == 0 {
            return Err(HipError::Hip {
                code: -1,
                msg: "VramPool::alloc: zero-size allocation".into(),
            });
        }

        // CAS loop: subtract `aligned` from temp_top.
        loop {
            let current = self.temp_top.load(Ordering::Relaxed);
            let pin = self.pin_top.load(Ordering::Relaxed);

            if current < aligned || current - aligned < pin {
                return Err(HipError::Hip {
                    code: -1,
                    msg: format!(
                        "VramPool: exhausted (requested {} bytes, {} free between \
                         pin_top={} and temp_top={})",
                        aligned,
                        current.saturating_sub(pin),
                        pin,
                        current,
                    ),
                });
            }

            let new_top = current - aligned;
            match self.temp_top.compare_exchange(
                current,
                new_top,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    let ptr = unsafe { self.base.add(new_top) } as *mut T;
                    return Ok(PoolSlice {
                        ptr,
                        len: count,
                        pool_offset: new_top,
                        _marker: PhantomData,
                    });
                }
                Err(_) => continue, // lost CAS race, retry
            }
        }
    }

    /// Allocate `count` elements of type `T` from the **pinned** region.
    ///
    /// Pinned allocations grow upward from offset 0 and are **not** freed by
    /// [`reset`](Self::reset). Use for model weights, optimizer state, and
    /// anything whose lifetime equals the training run.
    pub fn alloc_pinned<T>(&self, count: usize) -> Result<PoolSlice<T>> {
        let byte_size = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| HipError::Hip {
                code: -1,
                msg: "VramPool::alloc_pinned: size overflow".into(),
            })?;
        let aligned = align_up(byte_size);
        if aligned == 0 {
            return Err(HipError::Hip {
                code: -1,
                msg: "VramPool::alloc_pinned: zero-size allocation".into(),
            });
        }

        // CAS loop: add `aligned` to pin_top.
        loop {
            let current = self.pin_top.load(Ordering::Relaxed);
            let temp = self.temp_top.load(Ordering::Relaxed);

            // `aligned` can be close to usize::MAX: an unchecked sum wraps
            // and would hand out a slice past the end of the pool.
            let new_top = current.checked_add(aligned).unwrap_or(usize::MAX);
            if new_top > temp {
                return Err(HipError::Hip {
                    code: -1,
                    msg: format!(
                        "VramPool: exhausted (pinned requested {} bytes, {} free between \
                         pin_top={} and temp_top={})",
                        aligned,
                        temp.saturating_sub(current),
                        current,
                        temp,
                    ),
                });
            }

            match self.pin_top.compare_exchange(
                current,
                new_top,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    let ptr = unsafe { self.base.add(current) } as *mut T;
                    return Ok(PoolSlice {
                        ptr,
                        len: count,
                        pool_offset: current,
                        _marker: PhantomData,
                    });
                }
                Err(_) => continue, // lost CAS race, retry
            }
        }
    }

    /// Reset the temporary region, freeing all non-pinned allocations at once.
    ///
    /// After reset, `temp_top` returns to `capacity`. Pinned allocations are
    /// untouched. Typically called between training steps for activation
    /// buffers.
    pub fn reset(&self) {
        self.temp_top.store(self.capacity, Ordering::Relaxed);
    }

    /// Total pool capacity in bytes.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes currently allocated (pinned + temporary combined).
    pub fn used(&self) -> usize {
        let pin = self.pin_top.load(Ordering::Relaxed);
        let temp_used = self.capacity - self.temp_top.load(Ordering::Relaxed);
        pin + temp_used
    }

    /// Bytes remaining (free gap between pinned and temporary regions).
    pub fn free(&self) -> usize {
        let pin = self.pin_top.load(Ordering::Relaxed);
        let temp = self.temp_top.load(Ordering::Relaxed);
        temp.saturating_sub(pin)
    }

    /// Bytes in the pinned region.
    pub fn pinned(&self) -> usize {
        self.pin_top.load(Ordering::Relaxed)
    }

    /// Base pointer of the pool.
    pub fn base_ptr(&self) -> *mut u8 {
        self.base
    }
}

impl Drop for VramPool {
    fn drop(&mut self) {
        if self._mock_backing.is_some() {
            // Mock pool: the Vec<u8> in _mock_backing frees the heap memory
            // automatically when it drops (after this function returns).
            return;
        }
        // Real GPU memory — free the single hipMalloc block.
        if !self.base.is_null() {
            unsafe {
                ffi::hipFree(self.base as *mut std::ffi::c_void);
            }
        }
    }
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_alloc_basic() {
        let pool = VramPool::new_mock(4096).unwrap();

        // 100 f32s = 400 bytes, aligned up to 512.
        let slice = pool.alloc::<f32>(100).unwrap();
        assert_eq!(slice.len(), 100);
        assert!(!slice.as_ptr().is_null());
        // Temp grows down: offset = capacity - aligned_size = 4096 - 512.
        assert_eq!(slice.pool_offset, 4096 - 512);
    }

    #[test]
    fn test_pool_alignment() {
        let pool = VramPool::new_mock(8192).unwrap();

        // 1 byte — should still consume 256 bytes (minimum alignment).
        let s1 = pool.alloc::<u8>(1).unwrap();
        assert_eq!(s1.pool_offset % ALIGN, 0);

        // 257 bytes — should consume 512 bytes.
        let s2 = pool.alloc::<u8>(257).unwrap();
        assert_eq!(s2.pool_offset % ALIGN, 0);

        // Both offsets must be distinct and aligned.
        assert_ne!(s1.pool_offset, s2.pool_offset);

        // Pinned allocations must also be aligned.
        let s3 = pool.alloc_pinned::<u8>(100).unwrap();
        assert_eq!(s3.pool_offset % ALIGN, 0);
        assert_eq!(s3.pool_offset, 0); // first pinned starts at 0
    }

    #[test]
    fn test_pool_reset() {
        let pool = VramPool::new_mock(4096).unwrap();

        // Allocate temp.
        let _ = pool.alloc::<f32>(100).unwrap();
        assert!(pool.used() > 0);

        // Reset frees all temp allocations.
        pool.reset();
        assert_eq!(pool.used(), 0);
        assert_eq!(pool.free(), 4096);

        // Can allocate again in the reclaimed space.
        let s = pool.alloc::<f32>(100).unwrap();
        assert_eq!(s.len(), 100);
        assert_eq!(s.pool_offset, 4096 - 512);
    }

    #[test]
    fn test_pool_pinned_survives_reset() {
        let pool = VramPool::new_mock(8192).unwrap();

        // Allocate pinned: 64 f32 = 256 bytes (exactly one ALIGN block).
        let pinned = pool.alloc_pinned::<f32>(64).unwrap();
        let pinned_offset = pinned.pool_offset;
        let pinned_ptr = pinned.as_ptr();
        let pinned_bytes = pool.pinned();
        assert_eq!(pinned_bytes, 256);

        // Allocate temp.
        let _ = pool.alloc::<f32>(100).unwrap();
        assert!(pool.used() > pinned_bytes);

        // Reset — pinned survives, temp is freed.
        pool.reset();
        assert_eq!(pool.pinned(), pinned_bytes);
        assert_eq!(pinned.pool_offset, pinned_offset);
        assert_eq!(pinned.as_ptr(), pinned_ptr);

        // Free space = capacity - pinned.
        assert_eq!(pool.free(), pool.capacity() - pinned_bytes);
        assert_eq!(pool.used(), pinned_bytes);
    }

    #[test]
    fn test_pool_exhausted() {
        let pool = VramPool::new_mock(1024).unwrap();

        // 768 bytes is a multiple of 256, so aligned = 768.
        let _ = pool.alloc::<u8>(768).unwrap();

        // Only 256 bytes remain. 257 bytes aligns to 512 — should fail.
        let result = pool.alloc::<u8>(257);
        assert!(result.is_err());

        // Zero-capacity pool should fail at construction.
        let result = VramPool::new_mock(0);
        assert!(result.is_err());

        // Exhausting with pinned + temp collision.
        let pool2 = VramPool::new_mock(512).unwrap();
        let _ = pool2.alloc_pinned::<u8>(256).unwrap(); // pin_top = 256
        let _ = pool2.alloc::<u8>(256).unwrap();         // temp_top = 0
        // Pool is completely full — any allocation should fail.
        assert!(pool2.alloc::<u8>(1).is_err());
        assert!(pool2.alloc_pinned::<u8>(1).is_err());
    }

    #[test]
    fn test_pool_stats() {
        let pool = VramPool::new_mock(4096).unwrap();

        // Fresh pool.
        assert_eq!(pool.capacity(), 4096);
        assert_eq!(pool.used(), 0);
        assert_eq!(pool.free(), 4096);
        assert_eq!(pool.pinned(), 0);

        // Pinned: 64 f32 = 256 bytes, aligned = 256.
        let _ = pool.alloc_pinned::<f32>(64).unwrap();
        assert_eq!(pool.pinned(), 256);
        assert_eq!(pool.used(), 256);
        assert_eq!(pool.free(), 4096 - 256);

        // Temp: 100 f32 = 400 bytes, aligned = 512.
        let _ = pool.alloc::<f32>(100).unwrap();
        assert_eq!(pool.used(), 256 + 512);
        assert_eq!(pool.free(), 4096 - 256 - 512);

        // Reset only affects temp.
        pool.reset();
        assert_eq!(pool.pinned(), 256);
        assert_eq!(pool.used(), 256);
        assert_eq!(pool.free(), 4096 - 256);
    }

    /// A pinned request so large that `pin_top + size` passes usize::MAX is
    /// refused (the unchecked sum wrapped and handed out a slice past the pool).
    #[test]
    fn pinned_alloc_refuses_a_size_that_overflows_the_offset() {
        let pool = VramPool::new_mock(4096).unwrap();
        let _ = pool.alloc_pinned::<u8>(256).unwrap();
        let huge = usize::MAX - 300;
        assert!(pool.alloc_pinned::<u8>(huge).is_err(), "an overflowing pinned request was granted");
        assert!(pool.alloc::<u8>(huge).is_err());
        assert!(pool.alloc_pinned::<u8>(usize::MAX).is_err());
        assert_eq!(pool.pinned(), 256);
        // The pool still works.
        assert!(pool.alloc_pinned::<u8>(256).is_ok());
    }
}
