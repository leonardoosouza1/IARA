//! Compiled HIP kernels, loaded at runtime via `hipModuleLoadData`.
//!
//! Kernels are compiled by `build.rs` from `kernels/*.hip` for the target
//! architecture (set by `IARA_GPU_ARCH`). The code objects are embedded
//! in the binary so no external files are needed at runtime.

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
