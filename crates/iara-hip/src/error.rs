//! HIP error type and status-checking helpers.

use crate::ffi;
use std::ffi::CStr;

/// Unified error type for HIP runtime, hipBLAS and hipSOLVER failures.
#[derive(Debug)]
pub enum HipError {
    /// A HIP API call returned a non-zero status.
    Hip {
        /// Raw status code from the library.
        code: i32,
        /// Human-readable description.
        msg: String,
    },
    /// The HIP/hipBLAS/hipSOLVER library could not be loaded at runtime
    /// (ROCm not installed, library not found, symbol missing, etc.).
    NotAvailable {
        /// Human-readable description of the loading failure.
        msg: String,
    },
}

impl std::fmt::Display for HipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HipError::Hip { code, msg } => write!(f, "HIP error {code}: {msg}"),
            HipError::NotAvailable { msg } => write!(f, "HIP runtime not available: {msg}"),
        }
    }
}

impl std::error::Error for HipError {}

/// Convenience result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, HipError>;

/// Check a HIP runtime status code and convert non-success to `HipError`.
#[inline]
pub fn hip_check(err: ffi::hipError_t) -> Result<()> {
    if err == ffi::HIP_SUCCESS {
        return Ok(());
    }
    let msg = unsafe {
        let raw = ffi::hipGetErrorString(err);
        if raw.is_null() {
            format!("HIP error {err}")
        } else {
            CStr::from_ptr(raw).to_string_lossy().into_owned()
        }
    };
    Err(HipError::Hip { code: err, msg })
}

/// Check a hipBLAS status code.
#[inline]
pub fn blas_check(status: ffi::hipblasStatus_t) -> Result<()> {
    if status == ffi::HIPBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(HipError::Hip {
            code: status,
            msg: format!("hipBLAS error {status}"),
        })
    }
}

/// Check a hipSOLVER status code.
#[inline]
pub fn solver_check(status: ffi::hipsolverStatus_t) -> Result<()> {
    if status == ffi::HIPSOLVER_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(HipError::Hip {
            code: status,
            msg: format!("hipSOLVER error {status}"),
        })
    }
}
