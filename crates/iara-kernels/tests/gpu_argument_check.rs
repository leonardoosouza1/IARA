//! A launch whose arguments do not match the kernel must fail before it
//! reaches the GPU, naming the kernel.
//!
//! Run: `cargo test -p iara-kernels --features gpu-tests --release --test gpu_argument_check`
#![cfg(feature = "gpu-tests")]

use iara_hip::{launch, launch_1d, launch_count, Args, GpuContext, Module};
use std::ptr;

#[test]
fn every_launch_path_rejects_mismatched_arguments() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let buf = gpu.alloc_f32(1024).unwrap();
    let p = buf.0 as *mut f32;
    // fill_f32(float* y, float v, int n)
    let good = || Args::new().ptr_mut(p).f32(2.0).dim(1024);
    let extra = || Args::new().ptr_mut(p).ptr_mut(p).f32(2.0).dim(1024);
    let swapped = || Args::new().f32(2.0).ptr_mut(p).dim(1024);

    let module = Module::from_bytes(iara_kernels::module("elementwise").unwrap()).unwrap();
    let fill = module.get_function("fill_f32").unwrap();
    let before = launch_count();
    for make in [&extra as &dyn Fn() -> Args, &swapped] {
        let errors = unsafe {
            [
                gpu.launch_module_kernel("elementwise", "fill_f32", 4, 256, 0, &mut make()),
                launch(fill, (4, 1, 1), (256, 1, 1), 0, ptr::null_mut(), &mut make()),
                launch_1d(fill, 1024, 256, 0, ptr::null_mut(), &mut make()),
            ]
        };
        for e in errors {
            let e = e.expect_err("a mismatched launch must fail").to_string();
            assert!(e.contains("fill_f32") && e.contains("takes 3 arguments [pww]"), "{e}");
        }
    }
    let e = unsafe { gpu.launch_module_kernel("elementwise", "fill_f32", 4, 256, 0, &mut extra()) };
    assert_eq!(
        e.unwrap_err().to_string(),
        "HIP error -1: kernel 'elementwise::fill_f32' takes 3 arguments [pww], given 4 [ppww] \
         (p pointer, w 4-byte value); not launched"
    );
    assert_eq!(launch_count(), before, "nothing may reach the GPU");

    // The same paths work with the right arguments.
    let mut host = [0.0f32; 1024];
    unsafe {
        gpu.launch_module_kernel("elementwise", "fill_f32", 4, 256, 0, &mut good()).unwrap();
        launch(fill, (4, 1, 1), (256, 1, 1), 0, ptr::null_mut(), &mut good()).unwrap();
        launch_1d(fill, 1024, 256, 0, ptr::null_mut(), &mut good()).unwrap();
        gpu.copy_d2h(buf, &mut host).unwrap();
        gpu.free(buf).unwrap();
    }
    assert!(host.iter().all(|&v| v == 2.0));
}
