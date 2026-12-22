//! GPU memory allocation with RAII, host-pinned buffers, and copy helpers.

use crate::error::{hip_check, Result};
use crate::ffi;
use std::ffi::c_void;
use std::ptr;

// ── Raw allocation helpers ──────────────────────────────────────────────────

/// Allocate `n` elements of type `T` on the device. Returns a raw pointer.
///
/// The first call of the process also sets the wait mode
/// ([`WaitMode::from_env`](crate::device::WaitMode::from_env)).
///
/// # Safety
/// Caller must free the pointer with [`hip_free`] when done.
pub unsafe fn hip_malloc<T>(n: usize) -> Result<*mut T> {
    // Contract: the byte count does not wrap (a wrapped count would allocate
    // a small buffer that kernels then overrun).
    let bytes = n.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| crate::error::HipError::Hip {
        code: -1,
        msg: format!("hip_malloc: {n} elements of {} bytes overflow", std::mem::size_of::<T>()),
    })?;
    crate::device::ensure_wait_mode()?;
    unsafe {
        let mut ptr: *mut c_void = ptr::null_mut();
        hip_check(ffi::hipMalloc(&mut ptr, bytes))?;
        Ok(ptr as *mut T)
    }
}

/// Free a device pointer previously obtained from [`hip_malloc`].
///
/// # Safety
/// `ptr` must have been returned by a HIP allocation function.
pub unsafe fn hip_free<T>(ptr: *mut T) -> Result<()> {
    unsafe { hip_check(ffi::hipFree(ptr as *mut c_void)) }
}

// ── Synchronous copy helpers ────────────────────────────────────────────────

/// Host-to-device copy (blocking).
///
/// # Safety
/// `dst` must point to a device allocation with room for at least `src.len()` elements.
pub unsafe fn hip_h2d<T>(dst: *mut T, src: &[T]) -> Result<()> {
    iara_contract::contract_nonnull!(src.len(); dst);
    unsafe {
        hip_check(ffi::hipMemcpy(
            dst as *mut c_void,
            src.as_ptr() as *const c_void,
            src.len() * std::mem::size_of::<T>(),
            ffi::HIP_MEMCPY_H2D,
        ))
    }
}

/// Device-to-host copy (blocking).
///
/// # Safety
/// `src` must point to at least `dst.len()` valid device elements.
pub unsafe fn hip_d2h<T>(dst: &mut [T], src: *const T) -> Result<()> {
    iara_contract::contract_nonnull!(dst.len(); src);
    unsafe {
        hip_check(ffi::hipMemcpy(
            dst.as_mut_ptr() as *mut c_void,
            src as *const c_void,
            dst.len() * std::mem::size_of::<T>(),
            ffi::HIP_MEMCPY_D2H,
        ))
    }
}

/// Device-to-device copy (blocking).
///
/// # Safety
/// Both pointers must be valid device allocations of at least `n` elements.
pub unsafe fn hip_d2d<T>(dst: *mut T, src: *const T, n: usize) -> Result<()> {
    iara_contract::contract_nonnull!(n; dst, src);
    unsafe {
        hip_check(ffi::hipMemcpy(
            dst as *mut c_void,
            src as *const c_void,
            n * std::mem::size_of::<T>(),
            ffi::HIP_MEMCPY_D2D,
        ))
    }
}

// ── Asynchronous copy helpers ───────────────────────────────────────────────

/// Async host-to-device copy on `stream`.
///
/// # Safety
/// `dst` must be a valid device allocation. `src` must remain valid until the
/// copy completes (pin with [`PinnedBuffer`] or synchronise the stream).
pub unsafe fn hip_h2d_async<T>(
    dst: *mut T,
    src: &[T],
    stream: ffi::hipStream_t,
) -> Result<()> {
    iara_contract::contract_nonnull!(src.len(); dst);
    unsafe {
        hip_check(ffi::hipMemcpyAsync(
            dst as *mut c_void,
            src.as_ptr() as *const c_void,
            src.len() * std::mem::size_of::<T>(),
            ffi::HIP_MEMCPY_H2D,
            stream,
        ))
    }
}

/// Async device-to-host copy on `stream`.
///
/// # Safety
/// `src` must be a valid device pointer. `dst` must remain valid until the
/// copy completes.
pub unsafe fn hip_d2h_async<T>(
    dst: &mut [T],
    src: *const T,
    stream: ffi::hipStream_t,
) -> Result<()> {
    iara_contract::contract_nonnull!(dst.len(); src);
    unsafe {
        hip_check(ffi::hipMemcpyAsync(
            dst.as_mut_ptr() as *mut c_void,
            src as *const c_void,
            dst.len() * std::mem::size_of::<T>(),
            ffi::HIP_MEMCPY_D2H,
            stream,
        ))
    }
}

// ── RAII DeviceBuffer ───────────────────────────────────────────────────────

/// Typed GPU buffer freed automatically on drop.
pub struct DeviceBuffer<T> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Send> Send for DeviceBuffer<T> {}
unsafe impl<T: Sync> Sync for DeviceBuffer<T> {}

impl<T: Copy> DeviceBuffer<T> {
    /// Allocate `n` uninitialised elements on the device.
    ///
    /// A zero-element allocation returns a buffer with a null pointer
    /// and length 0 — no HIP call is made. This prevents undefined
    /// behaviour from `hipMalloc(0)` on some runtimes.
    pub fn alloc(n: usize) -> Result<Self> {
        if n == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        let ptr = unsafe { hip_malloc::<T>(n)? };
        Ok(Self { ptr, len: n })
    }

    /// Allocate and upload `data` from the host.
    pub fn from_slice(data: &[T]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        unsafe { hip_h2d(buf.ptr, data)? };
        Ok(buf)
    }

    /// Download the entire buffer to a host `Vec`.
    pub fn to_host(&self) -> Result<Vec<T>>
    where
        T: Default,
    {
        let mut out = vec![T::default(); self.len];
        unsafe { hip_d2h(&mut out, self.ptr)? };
        Ok(out)
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the buffer has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw const pointer to the device allocation.
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Raw mutable pointer to the device allocation.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Pointer suitable for a kernel argument (double-pointer for HIP module API).
    pub fn kernel_arg(&self) -> *mut c_void {
        &self.ptr as *const *mut T as *mut c_void
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffi::hipFree(self.ptr as *mut c_void);
            }
        }
    }
}

// ── RAII PinnedBuffer (host-pinned memory) ──────────────────────────────────

/// Host-pinned (page-locked) buffer for fast async DMA transfers.
pub struct PinnedBuffer<T> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Send> Send for PinnedBuffer<T> {}
unsafe impl<T: Sync> Sync for PinnedBuffer<T> {}

impl<T: Copy + Default> PinnedBuffer<T> {
    /// Allocate `n` zero-initialised elements in pinned host memory.
    pub fn alloc(n: usize) -> Result<Self> {
        let bytes = n * std::mem::size_of::<T>();
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe { hip_check(ffi::hipHostMalloc(&mut ptr, bytes, 0))? };
        let typed = ptr as *mut T;
        unsafe { ptr::write_bytes(typed, 0, n) };
        Ok(Self { ptr: typed, len: n })
    }

    /// View the pinned memory as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// View the pinned memory as a slice.
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Raw pointer (usable in async copies without page faults).
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Raw mutable pointer.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the buffer has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffi::hipHostFree(self.ptr as *mut c_void);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Contract: an element count whose byte size wraps is an error, not a
    /// small allocation (checked before any HIP call).
    #[test]
    fn malloc_byte_count_does_not_wrap() {
        let r = unsafe { hip_malloc::<f32>(usize::MAX / 2) };
        assert!(r.is_err());
    }
}
