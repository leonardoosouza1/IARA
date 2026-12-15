//! `iara version` — print version and build info.

/// Print IARA version, compiled GPU arch, and wave size.
pub fn run() {
    let version = env!("CARGO_PKG_VERSION");
    let arch = iara_kernels::GPU_ARCH;
    let wave = iara_kernels::WAVE_SIZE;

    println!("iara {version}");
    println!("  gpu arch:  {arch}");
    println!("  wave size: {wave}");
    println!("  edition:   2024");
    println!("  license:   MIT OR Apache-2.0");
}
