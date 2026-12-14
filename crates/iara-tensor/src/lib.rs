//! GPU tensor types for IARA.
//!
//! A [`Tensor`] owns a contiguous device allocation (bf16 or f32) and
//! exposes shape, strides, and element-wise operations. All heavy math
//! is dispatched to [`iara-kernels`] or hipBLAS.
