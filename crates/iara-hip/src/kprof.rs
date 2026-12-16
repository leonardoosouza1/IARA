//! Per-kernel profiler at the launch layer, enabled by `IARA_KPROF=1`.
//!
//! When on, every kernel launch, hipBLAS call, memory copy and memset is
//! bracketed by two GPU timestamps and followed by a device synchronisation.
//! Work therefore no longer overlaps or batches: the per-kernel GPU times are
//! right (each includes about 6 us of timestamp overhead, which matters only for
//! tiny kernels), but the program as a whole runs slower than normal.
//! Output stays bit-identical (the order of GPU work does not change).
//!
//! When off, the cost is one relaxed atomic load and one predictable branch
//! per launch.
//!
//! The table goes to stderr when the process exits normally (return from
//! `main` or `std::process::exit`); a process killed by a signal prints
//! nothing. [`report`] returns the same table at any time, [`reset`] drops
//! what was collected so far (e.g. to exclude start-up).

use crate::ffi;
use std::ffi::CStr;
use std::ptr;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const UNKNOWN: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);

/// True when `IARA_KPROF` is set to anything but `0` or the empty string.
#[inline(always)]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        OFF => false,
        ON => true,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let on = std::env::var("IARA_KPROF").is_ok_and(|v| !v.is_empty() && v != "0");
    // Only the thread that wins the race registers the exit hook.
    if STATE
        .compare_exchange(UNKNOWN, if on { ON } else { OFF }, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
        && on
    {
        eprintln!(
            "[kprof] per-kernel profiling ON: the GPU is synchronised around every launch, \
             so this run is slower than normal"
        );
        unsafe { libc::atexit(print_at_exit) };
    }
    on
}

extern "C" fn print_at_exit() {
    eprint!("{}", report());
}

/// What was launched: a kernel handle (named by the runtime) or a fixed label.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Key {
    /// Kernel function handle.
    Kernel(usize),
    /// Library call or memory operation.
    Label(&'static str),
    /// Matrix product: element type, transposes and sizes as passed to hipBLAS, batch count.
    Gemm { ty: i32, ta: bool, tb: bool, m: i32, n: i32, k: i32, batch: i32 },
}

struct Row {
    key: Key,
    name: String,
    count: u64,
    gpu_ms: f64,
    host_us: f64,
}

struct Table {
    rows: Vec<Row>,
    events: Option<[usize; 2]>,
    since: Option<Instant>,
}

static TABLE: Mutex<Table> = Mutex::new(Table { rows: Vec::new(), events: None, since: None });

/// Run `op` (which issues GPU work on the default stream) and account for it
/// under `key`. Call only when [`enabled`]. While a step is being recorded
/// nothing executes, so `op` just runs.
#[cold]
pub(crate) fn measure<R>(key: Key, op: impl FnOnce() -> R) -> R {
    if ffi::is_recording() {
        return op();
    }
    let mut t = match TABLE.lock() {
        Ok(t) => t,
        Err(p) => p.into_inner(),
    };
    t.since.get_or_insert_with(Instant::now);
    let [start, stop] = *t.events.get_or_insert_with(|| {
        let mut e: [ffi::hipEvent_t; 2] = [ptr::null_mut(); 2];
        for e in &mut e {
            unsafe { ffi::hipEventCreateWithFlags(e, 0) };
        }
        e.map(|e| e as usize)
    });
    let (start, stop) = (start as ffi::hipEvent_t, stop as ffi::hipEvent_t);

    let mut ms = 0.0f32;
    let (out, host) = unsafe {
        ffi::hipEventRecord(start, ptr::null_mut());
        let t0 = Instant::now();
        let out = op();
        let host = t0.elapsed();
        ffi::hipEventRecord(stop, ptr::null_mut());
        ffi::hipDeviceSynchronize();
        if ffi::hipEventElapsedTime(&mut ms, start, stop) != ffi::HIP_SUCCESS {
            ms = 0.0;
        }
        // A first call may load code on the host between the two timestamps
        // (hipBLAS does, for 100 ms or more): that is not GPU time.
        let host_ms = host.as_secs_f32() * 1e3;
        if host_ms > 1.0 && ms > host_ms {
            ms -= host_ms;
        }
        (out, host)
    };

    let i = match t.rows.iter().position(|r| r.key == key) {
        Some(i) => i,
        None => {
            t.rows.push(Row { key, name: name_of(key), count: 0, gpu_ms: 0.0, host_us: 0.0 });
            t.rows.len() - 1
        }
    };
    let r = &mut t.rows[i];
    r.count += 1;
    r.gpu_ms += ms as f64;
    r.host_us += host.as_secs_f64() * 1e6;
    out
}

fn name_of(key: Key) -> String {
    match key {
        Key::Label(s) => s.to_string(),
        Key::Gemm { ty, ta, tb, m, n, k, batch } => {
            let t = |t: bool| if t { 'T' } else { 'N' };
            let ty = match ty { ffi::HIP_R_16F => "fp16", ffi::HIP_R_16BF => "bf16", _ => "f32" };
            format!("gemm {ty} {}{} {m}x{n}x{k} b{batch}", t(ta), t(tb))
        }
        Key::Kernel(f) => {
            let p = unsafe { ffi::hipKernelNameRef(f as ffi::hipFunction_t) };
            if p.is_null() {
                format!("kernel@{f:#x}")
            } else {
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            }
        }
    }
}

/// Drop everything collected so far.
pub fn reset() {
    if let Ok(mut t) = TABLE.lock() {
        t.rows.clear();
        t.since = None;
    }
}

/// The table collected so far, sorted by total GPU time.
pub fn report() -> String {
    use std::fmt::Write;
    let t = match TABLE.lock() {
        Ok(t) => t,
        Err(p) => p.into_inner(),
    };
    let mut rows: Vec<&Row> = t.rows.iter().collect();
    rows.sort_by(|a, b| b.gpu_ms.total_cmp(&a.gpu_ms));
    let count: u64 = rows.iter().map(|r| r.count).sum();
    let gpu: f64 = rows.iter().map(|r| r.gpu_ms).sum();
    let host: f64 = rows.iter().map(|r| r.host_us).sum();
    let wall = t.since.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1e3);

    let mut s = String::new();
    let _ = writeln!(s, "\n[kprof] GPU work by kernel (synchronised around every launch: wall time is inflated; each GPU time includes ~6 us of overhead)");
    let _ = writeln!(s, "{:<36} {:>9} {:>11} {:>6} {:>10} {:>11} {:>9} {:>8}",
        "kernel", "launches", "gpu ms", "gpu %", "gpu us/ea", "host ms", "host us/ea", "TFLOPS");
    for r in &rows {
        let n = r.count as f64;
        let speed = match r.key {
            Key::Gemm { m, n: cols, k, batch, .. } if r.gpu_ms > 0.0 =>
                format!("{:.1}", 2e-9 * m as f64 * cols as f64 * k as f64 * batch as f64 * n / r.gpu_ms),
            _ => String::new(),
        };
        let _ = writeln!(s, "{:<36} {:>9} {:>11.2} {:>6.1} {:>10.1} {:>11.2} {:>9.1} {:>8}",
            r.name, r.count, r.gpu_ms, r.gpu_ms / gpu.max(1e-12) * 100.0,
            r.gpu_ms * 1e3 / n, r.host_us * 1e-3, r.host_us / n, speed);
    }
    let _ = writeln!(s, "{:<36} {:>9} {:>11.2} {:>6.1} {:>10} {:>11.2}   (profiled wall {:.0} ms)",
        "total", count, gpu, 100.0, "", host * 1e-3, wall);
    s
}
