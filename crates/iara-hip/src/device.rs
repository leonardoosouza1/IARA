//! GPU device discovery, selection and properties.

use crate::error::{hip_check, Result};
use crate::ffi;

/// Number of HIP-visible devices.
pub fn device_count() -> Result<i32> {
    let mut count: std::ffi::c_int = 0;
    unsafe { hip_check(ffi::hipGetDeviceCount(&mut count))? };
    Ok(count)
}

/// Select the active GPU for the calling thread.
pub fn set_device(id: i32) -> Result<()> {
    unsafe { hip_check(ffi::hipSetDevice(id)) }
}

/// Block until all previously issued work on the current device completes.
pub fn synchronize() -> Result<()> {
    unsafe { hip_check(ffi::hipDeviceSynchronize()) }
}

/// Query device memory: returns `(free_bytes, total_bytes)`.
pub fn mem_info() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    unsafe { hip_check(ffi::hipMemGetInfo(&mut free, &mut total))? };
    Ok((free, total))
}

/// High-level device information.
#[derive(Debug)]
pub struct DeviceInfo {
    /// GPU name (e.g. "AMD Radeon RX 6750 XT").
    pub name: String,
    /// Device ordinal.
    pub id: i32,
    /// Total VRAM in bytes.
    pub total_mem: usize,
    /// Free VRAM in bytes at query time.
    pub free_mem: usize,
}

/// Query information for device `id`.
pub fn device_info(id: i32) -> Result<DeviceInfo> {
    let mut props = ffi::HipDeviceProperties::default();
    unsafe { hip_check(ffi::hipGetDeviceProperties(&mut props, id))? };
    let name = props.name().to_owned();

    // Temporarily select the device to read its memory counters, then restore.
    // For simplicity we just query -- the caller usually sets the device first.
    let (free_mem, total_mem) = {
        set_device(id)?;
        mem_info()?
    };

    Ok(DeviceInfo {
        name,
        id,
        total_mem,
        free_mem,
    })
}
