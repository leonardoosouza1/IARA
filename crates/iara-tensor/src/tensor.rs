//! Owned GPU tensor with shape, strides, and dtype.
//!
//! A [`Tensor`] holds a contiguous device allocation (via `iara-hip`),
//! a shape (up to 4D in practice), row-major strides, and a [`DType`].
//! It frees the device memory on [`Drop`].
//!
//! For non-owning references into a tensor's memory, see
//! [`TensorView`](crate::TensorView).

use crate::dtype::{self, DType};
use crate::view::TensorView;

/// Errors from tensor operations.
#[derive(Debug)]
pub enum TensorError {
    /// Shape does not match the data length.
    ShapeMismatch {
        expected: usize,
        got: usize,
    },
    /// The new shape has a different total element count.
    ReshapeInvalid {
        old_len: usize,
        new_len: usize,
    },
    /// Slice or view is out of bounds.
    OutOfBounds {
        offset: usize,
        len: usize,
        total: usize,
    },
    /// A HIP runtime call failed (wraps the error string until iara-hip
    /// exposes a proper error type).
    Hip(String),
    /// dtype mismatch for an operation.
    DTypeMismatch {
        expected: DType,
        got: DType,
    },
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorError::ShapeMismatch { expected, got } => {
                write!(f, "shape expects {expected} elements, got {got}")
            }
            TensorError::ReshapeInvalid { old_len, new_len } => {
                write!(f, "cannot reshape {old_len} elements into {new_len}")
            }
            TensorError::OutOfBounds { offset, len, total } => {
                write!(f, "slice [{offset}..{}] out of bounds (len={total})", offset + len)
            }
            TensorError::Hip(msg) => write!(f, "HIP error: {msg}"),
            TensorError::DTypeMismatch { expected, got } => {
                write!(f, "dtype mismatch: expected {expected}, got {got}")
            }
        }
    }
}

impl std::error::Error for TensorError {}

/// Convert a HIP error into a [`TensorError::Hip`].
fn hip_err(e: iara_hip::HipError) -> TensorError {
    TensorError::Hip(e.to_string())
}

/// Compute row-major (C-contiguous) strides from a shape.
///
/// For shape `[a, b, c]` the strides are `[b*c, c, 1]`.
fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let ndim = shape.len();
    if ndim == 0 {
        return vec![];
    }
    let mut strides = vec![0usize; ndim];
    strides[ndim - 1] = 1;
    for i in (0..ndim - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// How a tensor's device memory is managed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorBacking {
    /// Tensor owns the allocation (hipMalloc on new, hipFree on drop).
    Owned,
    /// Tensor borrows from a pool — does NOT free on drop.
    Pooled,
}

/// Owned contiguous tensor on the GPU device.
///
/// Memory is allocated through `iara-hip` and freed on drop (when
/// [`backing`](TensorBacking) is [`Owned`](TensorBacking::Owned)).
/// Pool-backed tensors ([`Pooled`](TensorBacking::Pooled)) never free
/// on drop — the pool manages the memory.
///
/// The tensor stores its shape (arbitrary dimensionality, typically 1D-4D)
/// and row-major strides.
///
/// # BF16 storage
///
/// BF16 tensors store data as raw `u16` bits on the device.
/// Use [`to_host_f32`](Tensor::to_host_f32) to download and convert, or
/// [`from_host_bf16`](Tensor::from_host_bf16) to upload pre-converted data.
pub struct Tensor {
    /// Raw device pointer. Layout depends on `dtype`:
    /// - F32: `len * 4` bytes, interpret as `*mut f32`
    /// - BF16: `len * 2` bytes, interpret as `*mut u16`
    ptr: *mut u8,
    /// Shape dimensions, e.g. `[batch, seq_len, hidden]`.
    shape: Vec<usize>,
    /// Row-major strides (in elements, not bytes).
    strides: Vec<usize>,
    /// Element type.
    dtype: DType,
    /// Total number of elements (`shape.iter().product()`).
    len: usize,
    /// Memory management mode.
    backing: TensorBacking,
}

// SAFETY: device pointers are opaque handles; all device access is
// stream-ordered through HIP. Tensor is the sole owner of its allocation.
unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}

impl Tensor {
    // ---- constructors -----------------------------------------------------

    /// Allocate a zero-filled tensor on the device.
    pub fn zeros(shape: &[usize], dtype: DType) -> Result<Self, TensorError> {
        // Contract: the element and byte counts do not wrap (a wrapped count
        // would allocate a small buffer that kernels then overrun).
        let size_bytes = checked_numel(shape)
            .and_then(|n| n.max(1).checked_mul(dtype.size_of()))
            .ok_or_else(|| TensorError::Hip(format!("shape {shape:?} of {dtype:?} overflows the address space")))?;
        let len = size_bytes / dtype.size_of();
        let ptr: *mut u8 = unsafe {
            iara_hip::hip_malloc::<u8>(size_bytes).map_err(hip_err)?
        };
        unsafe {
            iara_hip::error::hip_check(
                iara_hip::ffi::hipMemset(ptr as *mut std::ffi::c_void, 0, size_bytes),
            )
            .map_err(hip_err)?;
        }
        let strides = compute_strides(shape);
        Ok(Self {
            ptr,
            shape: shape.to_vec(),
            strides,
            dtype,
            len,
            backing: TensorBacking::Owned,
        })
    }

    /// Upload f32 host data to an F32 tensor on the device.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ShapeMismatch`] if `data.len()` does not equal
    /// the product of `shape`.
    pub fn from_host_f32(data: &[f32], shape: &[usize]) -> Result<Self, TensorError> {
        let len = shape.iter().product::<usize>();
        if data.len() != len {
            return Err(TensorError::ShapeMismatch {
                expected: len,
                got: data.len(),
            });
        }
        // Guard against zero-element allocation: hipMalloc(0) behaviour
        // is undefined on some runtimes.
        if len == 0 {
            let strides = compute_strides(shape);
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                shape: shape.to_vec(),
                strides,
                dtype: DType::F32,
                len: 0,
                backing: TensorBacking::Owned,
            });
        }
        let ptr: *mut f32 = unsafe {
            iara_hip::hip_malloc::<f32>(len).map_err(hip_err)?
        };
        unsafe {
            iara_hip::hip_h2d(ptr, data).map_err(hip_err)?;
        }
        let strides = compute_strides(shape);
        Ok(Self {
            ptr: ptr as *mut u8,
            shape: shape.to_vec(),
            strides,
            dtype: DType::F32,
            len,
            backing: TensorBacking::Owned,
        })
    }

    /// Upload bf16 data (as raw `u16` bit patterns) to a BF16 tensor.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ShapeMismatch`] if `bits.len()` does not equal
    /// the product of `shape`.
    pub fn from_host_bf16(bits: &[u16], shape: &[usize]) -> Result<Self, TensorError> {
        let len = shape.iter().product::<usize>();
        if bits.len() != len {
            return Err(TensorError::ShapeMismatch {
                expected: len,
                got: bits.len(),
            });
        }
        // Guard against zero-element allocation.
        if len == 0 {
            let strides = compute_strides(shape);
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                shape: shape.to_vec(),
                strides,
                dtype: DType::BF16,
                len: 0,
                backing: TensorBacking::Owned,
            });
        }
        let ptr: *mut u16 = unsafe {
            iara_hip::hip_malloc::<u16>(len).map_err(hip_err)?
        };
        unsafe {
            iara_hip::hip_h2d(ptr, bits).map_err(hip_err)?;
        }
        let strides = compute_strides(shape);
        Ok(Self {
            ptr: ptr as *mut u8,
            shape: shape.to_vec(),
            strides,
            dtype: DType::BF16,
            len,
            backing: TensorBacking::Owned,
        })
    }

    /// Upload f32 host data to a BF16 tensor, converting on the host.
    ///
    /// Each f32 value is truncated to bf16 before upload. This halves VRAM
    /// usage compared to [`from_host_f32`](Tensor::from_host_f32).
    pub fn from_host_f32_as_bf16(data: &[f32], shape: &[usize]) -> Result<Self, TensorError> {
        let bf16_bits = dtype::f32_to_bf16_vec(data);
        Self::from_host_bf16(&bf16_bits, shape)
    }

    /// Create a tensor from a raw device pointer. The tensor takes ownership
    /// and will free the pointer on drop.
    ///
    /// # Safety
    ///
    /// - `ptr` must have been allocated via `iara-hip` with at least
    ///   `len * dtype.size_of()` bytes.
    /// - Caller transfers ownership: no other code may free this pointer.
    /// - The allocation must be on the current device.
    pub unsafe fn from_raw_parts(
        ptr: *mut u8,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Self {
        let len = checked_numel(&shape).expect("tensor shape overflows").max(1);
        let strides = compute_strides(&shape);
        Self {
            ptr,
            shape,
            strides,
            dtype,
            len,
            backing: TensorBacking::Owned,
        }
    }

    /// Create a tensor backed by a pool allocation.
    ///
    /// The tensor does **not** free the memory on drop — the pool owns it.
    /// The caller must ensure the pointer remains valid for the tensor's lifetime.
    ///
    /// # Safety
    ///
    /// - `ptr` must point to at least `shape.product() * dtype.size_of()` bytes
    ///   of valid GPU memory from a [`VramPool`](iara_hip::pool::VramPool).
    /// - The pool must outlive this tensor.
    pub unsafe fn from_pool_ptr(
        ptr: *mut u8,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Self {
        let len = checked_numel(&shape).expect("tensor shape overflows").max(1);
        let strides = compute_strides(&shape);
        Self {
            ptr,
            shape,
            strides,
            dtype,
            len,
            backing: TensorBacking::Pooled,
        }
    }

    /// The memory management mode of this tensor.
    #[inline]
    pub fn backing(&self) -> TensorBacking {
        self.backing
    }

    // ---- download ---------------------------------------------------------

    /// Download tensor data to host as `Vec<f32>`.
    ///
    /// For BF16 tensors the device data is downloaded as `u16` and converted
    /// to f32 on the host. For F32 tensors the data is copied directly.
    pub fn to_host_f32(&self) -> Result<Vec<f32>, TensorError> {
        match self.dtype {
            DType::F32 => {
                let mut out = vec![0f32; self.len];
                unsafe {
                    iara_hip::hip_d2h(&mut out, self.ptr as *const f32)
                        .map_err(hip_err)?;
                }
                Ok(out)
            }
            DType::BF16 => {
                let mut bits = vec![0u16; self.len];
                unsafe {
                    iara_hip::hip_d2h(&mut bits, self.ptr as *const u16)
                        .map_err(hip_err)?;
                }
                Ok(dtype::bf16_to_f32_vec(&bits))
            }
        }
    }

    /// Download raw bytes to host. For BF16 tensors, returns the `u16` bit
    /// patterns reinterpreted as a byte slice.
    pub fn to_host_raw(&self) -> Result<Vec<u8>, TensorError> {
        let size_bytes = self.size_bytes();
        let mut out = vec![0u8; size_bytes];
        unsafe {
            iara_hip::hip_d2h(&mut out, self.ptr as *const u8)
                .map_err(hip_err)?;
        }
        Ok(out)
    }

    // ---- in-place mutation -------------------------------------------------

    /// Zero out the entire tensor on device via `hipMemset`.
    pub fn fill_zero(&mut self) {
        let size_bytes = self.size_bytes();
        if size_bytes == 0 || self.ptr.is_null() {
            return;
        }
        unsafe {
            iara_hip::error::hip_check(
                iara_hip::ffi::hipMemset(self.ptr as *mut std::ffi::c_void, 0, size_bytes),
            )
            .expect("Tensor::fill_zero: hipMemset failed");
        }
    }

    /// Upload f32 data from the host into this tensor's existing device allocation.
    ///
    /// The tensor must be F32 dtype and the slice length must match `self.len()`.
    pub fn upload_f32(&mut self, data: &[f32]) -> Result<(), TensorError> {
        if self.dtype != DType::F32 {
            return Err(TensorError::DTypeMismatch {
                expected: DType::F32,
                got: self.dtype,
            });
        }
        if data.len() != self.len {
            return Err(TensorError::ReshapeInvalid {
                old_len: self.len,
                new_len: data.len(),
            });
        }
        if self.ptr.is_null() || self.len == 0 {
            return Ok(());
        }
        let byte_len = data.len() * std::mem::size_of::<f32>();
        unsafe {
            iara_hip::error::hip_check(
                iara_hip::ffi::hipMemcpy(
                    self.ptr as *mut std::ffi::c_void,
                    data.as_ptr() as *const std::ffi::c_void,
                    byte_len,
                    iara_hip::ffi::HIP_MEMCPY_H2D,
                ),
            )
            .map_err(hip_err)?;
        }
        Ok(())
    }

    // ---- shape manipulation -----------------------------------------------

    /// Reshape in place. The total number of elements must remain the same.
    ///
    /// This is a metadata-only operation: no device memory is moved.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ReshapeInvalid`] if the new shape has a
    /// different element count.
    pub fn reshape(&mut self, new_shape: &[usize]) -> Result<(), TensorError> {
        let new_len = checked_numel(new_shape).unwrap_or(usize::MAX);
        if new_len != self.len {
            return Err(TensorError::ReshapeInvalid {
                old_len: self.len,
                new_len,
            });
        }
        self.shape = new_shape.to_vec();
        self.strides = compute_strides(new_shape);
        Ok(())
    }

    // ---- views ------------------------------------------------------------

    /// Full contiguous view of this tensor.
    pub fn view(&self) -> TensorView<'_> {
        let (rows, cols) = self.shape_2d_hint();
        // SAFETY: self.ptr is a valid device allocation for self.len elements
        // of self.dtype, and the view borrows self so it cannot outlive us.
        unsafe { TensorView::new_2d(self.ptr, rows, cols, self.dtype) }
    }

    /// 1D contiguous sub-view: elements `[offset .. offset + len)`.
    ///
    /// # Panics
    ///
    /// Panics if the range is out of bounds.
    pub fn slice(&self, offset: usize, len: usize) -> TensorView<'_> {
        assert!(
            offset.checked_add(len).is_some_and(|end| end <= self.len),
            "slice({offset}, {len}) out of bounds (tensor len={})",
            self.len
        );
        // SAFETY: bounds checked above; self is borrowed.
        let full = unsafe { TensorView::new(self.ptr, self.len, self.dtype) };
        full.sub(offset, len)
    }

    /// View rows `[r0 .. r0 + n)` as a 2D sub-tensor.
    ///
    /// The tensor must be at least 2D. `cols` is taken from the last
    /// dimension.
    ///
    /// # Panics
    ///
    /// Panics if the tensor has fewer than 2 dimensions or if the row
    /// range is out of bounds.
    pub fn rows_view(&self, r0: usize, n: usize) -> TensorView<'_> {
        self.view().rows_view(r0, n)
    }

    // ---- accessors --------------------------------------------------------

    /// Total number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the tensor has zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total size in bytes on the device.
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.len * self.dtype.size_of()
    }

    /// Raw device pointer (untyped).
    #[inline]
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Device pointer as `*const f32`. Panics if dtype != F32.
    #[inline]
    pub fn as_f32_ptr(&self) -> *const f32 {
        assert_eq!(self.dtype, DType::F32, "as_f32_ptr on non-F32 tensor");
        self.ptr as *const f32
    }

    /// Device pointer as `*mut f32`. Panics if dtype != F32.
    #[inline]
    pub fn as_f32_ptr_mut(&mut self) -> *mut f32 {
        assert_eq!(self.dtype, DType::F32, "as_f32_ptr_mut on non-F32 tensor");
        self.ptr as *mut f32
    }

    /// Device pointer as `*const u16` (BF16 bits). Panics if dtype != BF16.
    #[inline]
    pub fn as_bf16_ptr(&self) -> *const u16 {
        assert_eq!(self.dtype, DType::BF16, "as_bf16_ptr on non-BF16 tensor");
        self.ptr as *const u16
    }

    /// Device pointer as `*mut u16` (BF16 bits). Panics if dtype != BF16.
    #[inline]
    pub fn as_bf16_ptr_mut(&mut self) -> *mut u16 {
        assert_eq!(self.dtype, DType::BF16, "as_bf16_ptr_mut on non-BF16 tensor");
        self.ptr as *mut u16
    }

    /// Shape slice, e.g. `&[2, 768]`.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Strides slice (row-major, in elements).
    #[inline]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Element type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Number of dimensions.
    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Number of rows (second-to-last dimension).
    ///
    /// # Panics
    ///
    /// Panics if the tensor has fewer than 2 dimensions.
    #[inline]
    pub fn rows(&self) -> usize {
        assert!(
            self.ndim() >= 2,
            "rows() requires >= 2 dims, got {}",
            self.ndim()
        );
        self.shape[self.ndim() - 2]
    }

    /// Number of columns (last dimension).
    ///
    /// # Panics
    ///
    /// Panics if the tensor has 0 dimensions.
    #[inline]
    pub fn cols(&self) -> usize {
        assert!(
            !self.shape.is_empty(),
            "cols() on 0-dim tensor"
        );
        self.shape[self.ndim() - 1]
    }

    // ---- internal helpers -------------------------------------------------

    /// Return a `(rows, cols)` tuple for the view:
    /// - 0D/1D -> `(1, len)`
    /// - 2D+  -> `(product of all dims except last, last dim)`
    fn shape_2d_hint(&self) -> (usize, usize) {
        match self.ndim() {
            0 => (1, self.len.max(1)),
            1 => (1, self.shape[0]),
            _ => {
                let cols = self.shape[self.ndim() - 1];
                let rows = self.len / cols.max(1);
                (rows, cols)
            }
        }
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        if self.backing == TensorBacking::Owned && !self.ptr.is_null() {
            unsafe {
                let _ = iara_hip::hip_free(self.ptr);
            }
        }
    }
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("len", &self.len)
            .field("size_bytes", &self.size_bytes())
            .field("backing", &self.backing)
            .field("ptr", &self.ptr)
            .finish()
    }
}

/// Element count of `shape`, `None` when the product overflows.
pub fn checked_numel(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_1d() {
        assert_eq!(compute_strides(&[10]), vec![1]);
    }

    #[test]
    fn strides_2d() {
        assert_eq!(compute_strides(&[3, 4]), vec![4, 1]);
    }

    #[test]
    fn strides_3d() {
        assert_eq!(compute_strides(&[2, 3, 4]), vec![12, 4, 1]);
    }

    #[test]
    fn strides_4d() {
        assert_eq!(compute_strides(&[2, 3, 4, 5]), vec![60, 20, 5, 1]);
    }

    #[test]
    fn strides_empty() {
        assert_eq!(compute_strides(&[]), vec![]);
    }

    #[test]
    fn shape_2d_hint_cases() {
        // Build a tensor from raw parts to test the helper without HIP.
        let t = unsafe {
            Tensor::from_raw_parts(std::ptr::null_mut(), vec![3, 4], DType::F32)
        };
        assert_eq!(t.shape_2d_hint(), (3, 4));
        assert_eq!(t.rows(), 3);
        assert_eq!(t.cols(), 4);
        assert_eq!(t.len(), 12);
        assert_eq!(t.size_bytes(), 48);
        assert_eq!(t.ndim(), 2);
    }

    #[test]
    fn reshape_valid() {
        let mut t = unsafe {
            Tensor::from_raw_parts(std::ptr::null_mut(), vec![2, 6], DType::BF16)
        };
        assert!(t.reshape(&[3, 4]).is_ok());
        assert_eq!(t.shape(), &[3, 4]);
        assert_eq!(t.strides(), &[4, 1]);
        assert_eq!(t.size_bytes(), 24); // 12 * 2
    }

    #[test]
    fn reshape_invalid() {
        let mut t = unsafe {
            Tensor::from_raw_parts(std::ptr::null_mut(), vec![2, 3], DType::F32)
        };
        assert!(t.reshape(&[2, 4]).is_err());
    }

    #[test]
    fn pool_ptr_does_not_free() {
        let t = unsafe {
            Tensor::from_pool_ptr(std::ptr::null_mut(), vec![4, 8], DType::F32)
        };
        assert_eq!(t.backing(), TensorBacking::Pooled);
        assert_eq!(t.shape(), &[4, 8]);
        assert_eq!(t.len(), 32);
        assert_eq!(t.size_bytes(), 128);
        // Drop should NOT call hipFree (would crash on null for Owned).
    }

    #[test]
    fn owned_backing_default() {
        let t = unsafe {
            Tensor::from_raw_parts(std::ptr::null_mut(), vec![2, 3], DType::F32)
        };
        assert_eq!(t.backing(), TensorBacking::Owned);
    }

    /// Contract: sizes that overflow are errors before anything is allocated
    /// (no GPU is touched by these calls).
    #[test]
    fn overflowing_shapes_are_refused() {
        assert!(Tensor::zeros(&[usize::MAX, 2], DType::F32).is_err());
        assert!(Tensor::zeros(&[usize::MAX / 2 + 1], DType::F32).is_err());
        assert_eq!(checked_numel(&[3, 0, usize::MAX]), Some(0));
        let mut t = unsafe { Tensor::from_raw_parts(std::ptr::null_mut(), vec![2, 3], DType::F32) };
        assert!(t.reshape(&[usize::MAX, 3]).is_err());
        let r = std::panic::catch_unwind(|| t.slice(usize::MAX, 2).len());
        let msg = r.unwrap_err().downcast::<String>().map(|m| *m).unwrap_or_default();
        assert!(msg.contains("out of bounds"), "{msg}");
        std::mem::forget(t);
    }
}
