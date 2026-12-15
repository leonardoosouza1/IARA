//! GPU tensor types for IARA.
//!
//! [`Tensor`] owns a contiguous device allocation (BF16 or F32) and exposes
//! shape, strides, and typed pointer access. It frees device memory on drop.
//!
//! [`TensorView`] is a lightweight, non-owning borrowed reference into a
//! tensor or a sub-region of one — the primary handle passed to kernels.
//!
//! [`DType`] describes the element type, and the [`dtype`] module provides
//! host-side BF16/F32 conversion utilities.
//!
//! All device memory goes through `iara-hip`. Until that crate is fully
//! implemented, constructors that allocate use `todo!()`.

pub mod dtype;
pub mod tensor;
pub mod view;

pub use dtype::DType;
pub use tensor::{Tensor, TensorError};
pub use view::TensorView;
