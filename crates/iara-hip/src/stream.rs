//! HIP streams, graph capture and graph replay.

use crate::error::{hip_check, HipError, Result};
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
///
/// # Safety
/// `stream` must be null (the default stream) or a stream returned by
/// [`stream_create`] and not yet passed to [`stream_destroy`]. HIP dereferences
/// the handle; a dangling or forged one is undefined behaviour.
pub unsafe fn stream_synchronize(stream: ffi::hipStream_t) -> Result<()> {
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

// ── Recorded step ───────────────────────────────────────────────────────────

/// A sequence of GPU work recorded once and replayed with a single call.
///
/// The runtime turns the recorded launches into ready-made dispatch packets;
/// [`replay`](Self::replay) writes them to the GPU queue in one batch, so the
/// host cost per step no longer depends on the number of kernels.
///
/// # What may be recorded
///
/// Everything recorded is frozen: kernel, grid, device pointers and every
/// argument passed by value. A value that changes from step to step (learning
/// rate, step counter, batch contents) must live in device memory that the
/// kernels read; refresh it with a host-to-device copy before each replay.
///
/// Host copies, allocation, freeing and synchronisation cannot be recorded:
/// they fail inside `body`, and [`record`](Self::record) names the first one.
/// Run the step once normally beforehand so that lazily allocated buffers exist.
pub struct RecordedStep {
    exec: GraphExec,
    kernels: u64,
}

impl RecordedStep {
    /// Record the work `body` sends to the default stream.
    ///
    /// `body` runs once on the host, but the GPU does NOT execute the work:
    /// call [`replay`](Self::replay) to run it. hipBLAS calls are recorded
    /// only if their handle is routed to the stream passed to `body`
    /// ([`GpuContext::record_step`](crate::dispatch::GpuContext::record_step)
    /// does that).
    ///
    /// # Safety
    /// Every device pointer used by `body` must stay valid for as long as the
    /// recorded step is replayed. `body` must issue its GPU work from the
    /// calling thread. No other thread may synchronise the device or copy to
    /// or from the host meanwhile: HIP fails those calls during a capture.
    pub unsafe fn record<R>(
        body: impl FnOnce(ffi::hipStream_t) -> Result<R>,
    ) -> Result<(Self, R)> {
        /// Ends the redirection even when `body` panics.
        struct Redirect;
        impl Drop for Redirect {
            fn drop(&mut self) {
                ffi::end_recording();
            }
        }

        let stream = Stream::new()?;
        unsafe { begin_capture(stream.as_raw(), ffi::HIP_CAPTURE_MODE_RELAXED)? };
        let out = {
            let _redirect = Redirect;
            ffi::begin_recording(stream.as_raw());
            body(stream.as_raw())
        };
        let graph = unsafe { end_capture(stream.as_raw()) };
        let (kernels, refused) = ffi::recording_outcome();

        // The graph itself is only needed to build the executable.
        let exec = match (&out, refused, graph) {
            (_, Some(what), g) => {
                if let Ok(g) = g {
                    let _ = unsafe { graph_destroy(g) };
                }
                return Err(HipError::Hip {
                    code: ffi::HIP_ERROR_STREAM_CAPTURE_UNSUPPORTED,
                    msg: format!("step cannot be recorded: it calls {what}"),
                });
            }
            (Err(_), None, g) => {
                if let Ok(g) = g {
                    let _ = unsafe { graph_destroy(g) };
                }
                Err(HipError::Hip { code: -1, msg: String::new() })
            }
            (Ok(_), None, g) => g.and_then(|g| unsafe {
                let exec = GraphExec::instantiate(g);
                let _ = graph_destroy(g);
                exec
            }),
        };
        let out = out?;
        Ok((Self { exec: exec?, kernels }, out))
    }

    /// Run the recorded work on the default stream, after everything issued
    /// before it. Returns as soon as the packets are queued.
    ///
    /// # Safety
    /// Every device pointer recorded must still be valid.
    pub unsafe fn replay(&self) -> Result<()> {
        unsafe { self.exec.launch(ptr::null_mut()) }
    }

    /// Number of kernels recorded (hipBLAS kernels and copies not included).
    pub fn kernels(&self) -> u64 {
        self.kernels
    }
}
