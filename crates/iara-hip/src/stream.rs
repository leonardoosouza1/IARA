//! HIP streams, graph capture and graph replay.

use crate::error::{hip_check, Result};
use crate::ffi;
use std::ptr;

// ── Stream ──────────────────────────────────────────────────────────────────

/// RAII wrapper around a HIP stream (destroyed on drop).
pub struct Stream {
    raw: ffi::hipStream_t,
}

unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Create a new stream on the current device.
    pub fn new() -> Result<Self> {
        let mut s: ffi::hipStream_t = ptr::null_mut();
        unsafe { hip_check(ffi::hipStreamCreate(&mut s))? };
        Ok(Self { raw: s })
    }

    /// Block the host until all work on this stream completes.
    pub fn synchronize(&self) -> Result<()> {
        unsafe { hip_check(ffi::hipStreamSynchronize(self.raw)) }
    }

    /// Raw handle for passing to FFI functions.
    pub fn as_raw(&self) -> ffi::hipStream_t {
        self.raw
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                ffi::hipStreamDestroy(self.raw);
            }
        }
    }
}

// ── Free-standing stream helpers ────────────────────────────────────────────

/// Create a raw stream (caller manages its lifetime).
pub fn stream_create() -> Result<ffi::hipStream_t> {
    let mut s: ffi::hipStream_t = ptr::null_mut();
    unsafe { hip_check(ffi::hipStreamCreate(&mut s))? };
    Ok(s)
}

/// Destroy a raw stream.
///
/// # Safety
/// `stream` must be a valid stream not currently in use.
pub unsafe fn stream_destroy(stream: ffi::hipStream_t) -> Result<()> {
    unsafe { hip_check(ffi::hipStreamDestroy(stream)) }
}

/// Block until all work on `stream` finishes.
pub fn stream_synchronize(stream: ffi::hipStream_t) -> Result<()> {
    unsafe { hip_check(ffi::hipStreamSynchronize(stream)) }
}

// ── Graph capture ───────────────────────────────────────────────────────────

/// Begin recording a graph of work on `stream`.
///
/// # Safety
/// No allocation, download, or synchronisation may happen between
/// `begin_capture` and [`end_capture`].
pub unsafe fn begin_capture(
    stream: ffi::hipStream_t,
    mode: ffi::hipStreamCaptureMode,
) -> Result<()> {
    unsafe { hip_check(ffi::hipStreamBeginCapture(stream, mode)) }
}

/// Finish recording and return the captured graph.
///
/// # Safety
/// Must pair with a previous [`begin_capture`] on the same stream.
pub unsafe fn end_capture(stream: ffi::hipStream_t) -> Result<ffi::hipGraph_t> {
    unsafe {
        let mut graph: ffi::hipGraph_t = ptr::null_mut();
        hip_check(ffi::hipStreamEndCapture(stream, &mut graph))?;
        Ok(graph)
    }
}

/// Instantiated (executable) graph that can be replayed on any stream.
pub struct GraphExec {
    raw: ffi::hipGraphExec_t,
}

unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl GraphExec {
    /// Instantiate a captured graph into an executable form.
    ///
    /// # Safety
    /// `graph` must be a valid captured graph.
    pub unsafe fn instantiate(graph: ffi::hipGraph_t) -> Result<Self> {
        unsafe {
            let mut exec: ffi::hipGraphExec_t = ptr::null_mut();
            hip_check(ffi::hipGraphInstantiate(
                &mut exec,
                graph,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            ))?;
            Ok(Self { raw: exec })
        }
    }

    /// Replay the graph on `stream`.
    ///
    /// # Safety
    /// Device pointers captured in the graph must still be valid.
    pub unsafe fn launch(&self, stream: ffi::hipStream_t) -> Result<()> {
        unsafe { hip_check(ffi::hipGraphLaunch(self.raw, stream)) }
    }

    /// Try to update this executable with a new graph (avoids re-instantiation).
    /// Returns `true` if the update succeeded.
    ///
    /// # Safety
    /// `graph` must be structurally compatible with the original.
    pub unsafe fn update(&self, graph: ffi::hipGraph_t) -> Result<bool> {
        unsafe {
            let mut error_node: ffi::hipGraphNode_t = ptr::null_mut();
            let mut result: ffi::hipGraphExecUpdateResult = 0;
            hip_check(ffi::hipGraphExecUpdate(
                self.raw,
                graph,
                &mut error_node,
                &mut result,
            ))?;
            Ok(result == 0)
        }
    }

    /// Raw handle.
    pub fn as_raw(&self) -> ffi::hipGraphExec_t {
        self.raw
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                ffi::hipGraphExecDestroy(self.raw);
            }
        }
    }
}

/// Destroy a raw captured graph (not the executable).
///
/// # Safety
/// `graph` must be a valid graph handle.
pub unsafe fn graph_destroy(graph: ffi::hipGraph_t) -> Result<()> {
    unsafe { hip_check(ffi::hipGraphDestroy(graph)) }
}
