//! GPU device discovery, selection and properties.

use crate::error::{hip_check, Result};
use crate::ffi;
use std::sync::OnceLock;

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

/// Threads device `id` can hold resident at once: multiprocessors x threads
/// per multiprocessor.
///
/// The product is used because the factors depend on the architecture: RDNA2
/// reports work-group processors (a 40-CU RX 6750 XT is 20 x 2048), CDNA
/// reports compute units.
pub fn resident_threads(id: i32) -> Result<u64> {
    let read = |attribute| {
        let mut v: std::ffi::c_int = 0;
        unsafe { hip_check(ffi::hipDeviceGetAttribute(&mut v, attribute, id))? };
        Ok(v.max(0) as u64)
    };
    Ok(read(ffi::HIP_ATTRIBUTE_MULTIPROCESSOR_COUNT)?
        * read(ffi::HIP_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?)
}

/// How the host waits for the GPU (copies to host, stream/device sync).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitMode {
    /// Sleep while waiting. Costs about 20 us of extra latency per wait and
    /// leaves the CPU core free.
    Blocking,
    /// Busy-wait: lowest latency, one full core burned for as long as the
    /// host waits.
    Spin,
}

impl WaitMode {
    /// [`WaitMode::Spin`] when `IARA_WAIT=spin`, otherwise blocking.
    pub fn from_env() -> Self {
        match std::env::var("IARA_WAIT").as_deref() {
            Ok("spin") => WaitMode::Spin,
            _ => WaitMode::Blocking,
        }
    }
}

/// Set once a wait mode has been applied.
static WAIT_MODE_SET: OnceLock<()> = OnceLock::new();

/// Set the wait mode of the current device (see [`set_device`]).
///
/// Must come before the first GPU work of the process: see
/// [`ensure_wait_mode`].
pub fn set_wait_mode(mode: WaitMode) -> Result<()> {
    let flags = match mode {
        WaitMode::Blocking => ffi::HIP_DEVICE_SCHEDULE_BLOCKING_SYNC,
        WaitMode::Spin => ffi::HIP_DEVICE_SCHEDULE_SPIN,
    };
    unsafe { hip_check(ffi::hipSetDeviceFlags(flags))? };
    let _ = WAIT_MODE_SET.set(());
    Ok(())
}

/// Apply [`WaitMode::from_env`] unless a wait mode was already set. Every
/// allocation goes through this, so the mode is in place before any GPU work.
///
/// The order matters. The runtime creates its queue, with a first pool of 64
/// completion signals, at the first GPU work (a `hipMemset` is enough). In the
/// default mode those signals are GPU-only. When blocking mode is set later, a
/// wait registers a host callback on the next signal of the pool; on a
/// GPU-only one the registration fails (`hsa_amd_signal_async_handler`:
/// `HSA_STATUS_ERROR_INVALID_SIGNAL`), the runtime only logs it, and `hipFree`
/// or `hipDeviceSynchronize` then sleeps forever. Measured on ROCm 7.2.1,
/// RX 6750 XT; `AMD_LOG_LEVEL=1` prints the failed registration.
pub(crate) fn ensure_wait_mode() -> Result<()> {
    match WAIT_MODE_SET.get() {
        Some(()) => Ok(()),
        None => set_wait_mode(WaitMode::from_env()),
    }
}

/// Let the HIP runtime's helper thread sleep as well. Call at program start,
/// before any other function of this crate and before starting threads: the
/// runtime reads the setting once, when it is loaded.
///
/// For work that rarely waits for the GPU, such as training. Not for decoding
/// one token at a time: the extra thread hand-off per wait costs about 2.5 %
/// there (200 tok/s, RX 6750 XT).
///
/// Background: by default completion callbacks run on the ROCr event thread.
/// In ROCm 7.2.1 that thread hands the kernel driver a stale event age
/// whenever a signal is reused, so the driver wait returns at once and the
/// thread burns a core for as long as a callback is pending: part of a step
/// with individual launches, all the time while recorded steps are replayed.
/// Without direct dispatch that callback path is not used.
///
/// Does nothing when `AMD_DIRECT_DISPATCH` is already set or `IARA_WAIT=spin`.
pub fn sleep_between_submissions() {
    if WaitMode::from_env() == WaitMode::Blocking
        && std::env::var_os("AMD_DIRECT_DISPATCH").is_none()
    {
        // SAFETY: the documented contract is a call at program start, before
        // any other thread could read the environment.
        unsafe { std::env::set_var("AMD_DIRECT_DISPATCH", "0") };
    }
}
