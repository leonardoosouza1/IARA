//! HIP FFI bindings for AMD GPUs.
//!
//! Device discovery, memory allocation (device + host-pinned), kernel module
//! loading from embedded code objects, kernel launch, stream synchronisation,
//! graph capture/replay, hipBLAS GEMM and hipSOLVER dense linear algebra.
//!
//! This crate is the only one that talks to the HIP runtime directly.
//! Everything else goes through [`iara-tensor`] or higher.

pub mod dynload;
pub mod ffi;
pub mod error;
pub mod device;
pub mod memory;
pub mod pool;
pub mod stream;
pub mod kprof;
pub mod code_object;
pub mod kernel;
pub mod blas;
pub mod dispatch;

// ── Convenience re-exports ──────────────────────────────────────────────────

pub use error::{HipError, Result};

// Device
pub use device::{device_count, device_info, mem_info, set_device, synchronize, DeviceInfo};

// Memory
pub use memory::{
    hip_d2d, hip_d2h, hip_d2h_async, hip_free, hip_h2d, hip_h2d_async, hip_malloc,
    DeviceBuffer, PinnedBuffer,
};

// Streams
pub use stream::{stream_create, stream_destroy, stream_synchronize, GraphExec, RecordedStep, Stream};

// Kernels
pub use code_object::Signature;
pub use kernel::{launch, launch_1d, launch_count, reset_launch_count, Args, Kernel, Module};

// BLAS + Solver
pub use blas::{
    gemm_bf16_f32, qr_f32, sgemm, sgemm_strided, sgemm_strided_batched, svd_f32, BlasHandle,
    SolverHandle,
};

// Dispatch layer
pub use dispatch::{GpuContext, GpuPtr};
