//! HIP FFI bindings for AMD GPUs.
//!
//! Device discovery, memory allocation (device + host-pinned), kernel module
//! loading from embedded code objects, kernel launch, and stream synchronization.
//!
//! This crate is the only one that talks to the HIP runtime directly.
//! Everything else goes through [`iara-tensor`] or higher.
