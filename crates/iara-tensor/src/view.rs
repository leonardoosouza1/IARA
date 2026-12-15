//! Non-owning borrowed view into a [`Tensor`] or a sub-region of one.
//!
//! A [`TensorView`] carries a raw device pointer, an element offset, a length,
//! and a stride. It does **not** own the underlying device memory — the source
//! [`Tensor`](crate::Tensor) must outlive every view derived from it.
//!
//! Views are the primary interface for passing tensor data to kernels: they are
//! `Copy`, cheap to create, and can represent contiguous slices or strided
//! sub-regions without any device-side allocation.

use std::marker::PhantomData;

use crate::DType;

/// Borrowed, non-owning reference to device memory with shape metadata.
///
/// Created via [`Tensor::view`](crate::Tensor::view) or
/// [`Tensor::slice`](crate::Tensor::slice). The lifetime `'a` ties
/// the view to the tensor that owns the allocation.
///
/// # Layout
///
/// For a contiguous view, `stride == 1` and the elements occupy
/// `[ptr + offset .. ptr + offset + len)` in device memory (measured in
/// elements, not bytes).
///
/// For a strided view (e.g. a column of a row-major matrix), `stride > 1`
/// and element `i` lives at `ptr + offset + i * stride`.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    /// Base device pointer (start of the owning tensor's allocation).
    ptr: *mut u8,
    /// Element offset from `ptr` (in elements, not bytes).
    offset: usize,
    /// Number of logical elements in this view.
    len: usize,
    /// Stride between consecutive elements (1 = contiguous).
    stride: usize,
    /// Element type (needed to compute byte offsets).
    dtype: DType,
    /// Optional 2D shape hint for GEMM / kernel dispatch.
    /// `(rows, cols)` where `rows * cols == len` for 2D, or `(1, len)` for 1D.
    shape_2d: (usize, usize),
    /// Ties lifetime to the owning Tensor.
    _lifetime: PhantomData<&'a ()>,
}

impl<'a> TensorView<'a> {
    /// Create a new contiguous view over the full range `[0, len)`.
    ///
    /// # Safety
    ///
    /// `ptr` must point to a valid device allocation of at least
    /// `len * dtype.size_of()` bytes that remains live for `'a`.
    pub(crate) unsafe fn new(ptr: *mut u8, len: usize, dtype: DType) -> Self {
        Self {
            ptr,
            offset: 0,
            len,
            stride: 1,
            dtype,
            shape_2d: (1, len),
            _lifetime: PhantomData,
        }
    }

    /// Create a view with explicit 2D shape.
    ///
    /// # Safety
    ///
    /// Same requirements as [`new`](Self::new). `rows * cols` must equal `len`.
    pub(crate) unsafe fn new_2d(
        ptr: *mut u8,
        rows: usize,
        cols: usize,
        dtype: DType,
    ) -> Self {
        let len = rows * cols;
        Self {
            ptr,
            offset: 0,
            len,
            stride: 1,
            dtype,
            shape_2d: (rows, cols),
            _lifetime: PhantomData,
        }
    }

    // ---- accessors --------------------------------------------------------

    /// Number of logical elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether this view is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Stride between consecutive elements (1 = contiguous).
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Element offset from the base pointer.
    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Whether elements are packed without gaps.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.stride == 1
    }

    /// Element type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Size in bytes of the viewed region (contiguous views only).
    ///
    /// For strided views this returns the size of the logical elements, not
    /// the byte span of the underlying memory.
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.len * self.dtype.size_of()
    }

    /// Number of rows (2D shape hint).
    #[inline]
    pub fn rows(&self) -> usize {
        self.shape_2d.0
    }

    /// Number of columns (2D shape hint).
    #[inline]
    pub fn cols(&self) -> usize {
        self.shape_2d.1
    }

    // ---- pointers (for kernel dispatch) -----------------------------------

    /// Raw device pointer to the first element of this view.
    ///
    /// For typed access in kernels, cast to `*const f32` (F32) or
    /// `*const u16` (BF16).
    #[inline]
    pub fn ptr(&self) -> *mut u8 {
        unsafe { self.ptr.add(self.offset * self.dtype.size_of()) }
    }

    /// Device pointer cast to `*const f32`. Panics if dtype is not F32.
    #[inline]
    pub fn as_f32_ptr(&self) -> *const f32 {
        assert_eq!(self.dtype, DType::F32, "as_f32_ptr on non-F32 view");
        self.ptr() as *const f32
    }

    /// Device pointer cast to `*mut f32`. Panics if dtype is not F32.
    #[inline]
    pub fn as_f32_ptr_mut(&self) -> *mut f32 {
        assert_eq!(self.dtype, DType::F32, "as_f32_ptr_mut on non-F32 view");
        self.ptr() as *mut f32
    }

    /// Device pointer cast to `*const u16` (BF16 bits). Panics if dtype is not BF16.
    #[inline]
    pub fn as_bf16_ptr(&self) -> *const u16 {
        assert_eq!(self.dtype, DType::BF16, "as_bf16_ptr on non-BF16 view");
        self.ptr() as *const u16
    }

    /// Device pointer cast to `*mut u16` (BF16 bits). Panics if dtype is not BF16.
    #[inline]
    pub fn as_bf16_ptr_mut(&self) -> *mut u16 {
        assert_eq!(self.dtype, DType::BF16, "as_bf16_ptr_mut on non-BF16 view");
        self.ptr() as *mut u16
    }

    // ---- sub-views --------------------------------------------------------

    /// Contiguous sub-view starting at element `start` with `count` elements.
    ///
    /// # Panics
    ///
    /// Panics if `start + count > self.len` or if the source view is not
    /// contiguous (stride != 1).
    pub fn sub(&self, start: usize, count: usize) -> TensorView<'a> {
        assert!(
            self.is_contiguous(),
            "sub() requires a contiguous view (stride=1, got {})",
            self.stride
        );
        assert!(
            start + count <= self.len,
            "sub({start}, {count}) out of bounds (len={})",
            self.len
        );
        TensorView {
            ptr: self.ptr,
            offset: self.offset + start,
            len: count,
            stride: 1,
            dtype: self.dtype,
            shape_2d: (1, count),
            _lifetime: PhantomData,
        }
    }

    /// View a range of rows from a 2D view: rows `[r0 .. r0 + n)`.
    ///
    /// # Panics
    ///
    /// Panics if `r0 + n > self.rows()` or the view is not contiguous.
    pub fn rows_view(&self, r0: usize, n: usize) -> TensorView<'a> {
        assert!(
            self.is_contiguous(),
            "rows_view() requires contiguous view"
        );
        let cols = self.cols();
        assert!(
            r0 + n <= self.rows(),
            "rows_view({r0}, {n}) out of bounds (rows={})",
            self.rows()
        );
        TensorView {
            ptr: self.ptr,
            offset: self.offset + r0 * cols,
            len: n * cols,
            stride: 1,
            dtype: self.dtype,
            shape_2d: (n, cols),
            _lifetime: PhantomData,
        }
    }

    /// Reinterpret this view as a 2D matrix `[rows, cols]`.
    ///
    /// # Panics
    ///
    /// Panics if `rows * cols != self.len`.
    pub fn reshape_2d(&self, rows: usize, cols: usize) -> TensorView<'a> {
        assert_eq!(
            rows * cols,
            self.len,
            "reshape_2d({rows}, {cols}) vs len={}",
            self.len
        );
        TensorView {
            shape_2d: (rows, cols),
            ..*self
        }
    }
}

// SAFETY: device pointers are not dereferenced on the host; they are opaque
// handles passed to HIP kernel launches which are themselves thread-safe
// (stream-ordered). The lifetime bound on TensorView prevents use-after-free.
unsafe impl Send for TensorView<'_> {}
unsafe impl Sync for TensorView<'_> {}
