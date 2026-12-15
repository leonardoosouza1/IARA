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
pub mod quantize;
pub mod tensor;
pub mod view;

pub use dtype::DType;
pub use quantize::{
    dequantize_q4, dequantize_q8, dot_q4_f32, dot_q8_f32, quantize_q4, quantize_q8,
    BLOCK_SIZE as QUANT_BLOCK_SIZE, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES,
};
pub use tensor::{Tensor, TensorBacking, TensorError};
pub use view::TensorView;
