//! GPU work issued before the context exists must not break later waits.
//!
//! The runtime fixes the kind of its completion signals at the first GPU work
//! of the process, so this file holds a single test: it needs a fresh process.
//!
//! Run: `cargo test -p iara-kernels --features gpu-tests --release --test gpu_wait_mode`
#![cfg(feature = "gpu-tests")]

use iara_hip::{hip_malloc, GpuContext, GpuPtr};
use std::ffi::c_void;
use std::sync::mpsc;
use std::time::Duration;

#[test]
fn free_and_sync_return_after_work_before_the_context() {
    let (done, finished) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        // What building a model before the context does.
        unsafe {
            let early = hip_malloc::<f32>(1024).expect("early allocation");
            assert_eq!(iara_hip::ffi::hipMemset(early as *mut c_void, 0, 4096), 0);
        }
        let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("GPU context");
        const LEN: usize = 1 << 20;
        let big = gpu.alloc_f32(LEN).expect("buffer");
        let queue_work = |gpu: &mut GpuContext, big: GpuPtr| {
            for i in 0..60 {
                unsafe { gpu.fill_f32(big, i as f32, LEN).expect("fill") };
            }
        };
        // More waits than the runtime's first pool of 64 signals.
        for _ in 0..100 {
            let small = gpu.alloc_f32(1024).expect("small buffer");
            queue_work(&mut gpu, big);
            unsafe { gpu.free(small).expect("free") };
            queue_work(&mut gpu, big);
            gpu.synchronize().expect("synchronize");
        }
        drop(gpu);
        done.send(()).unwrap();
    });
    // An error also ends the wait early: the sender is dropped by the panic.
    if finished.recv_timeout(Duration::from_secs(60)) == Err(mpsc::RecvTimeoutError::Timeout) {
        panic!("a wait for the GPU never returned");
    }
    // Ends the thread before the process: the runtime must not be torn down
    // while it is still releasing the context.
    worker.join().expect("GPU work failed");
}
