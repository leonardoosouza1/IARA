//! `iara info` — show GPU device information.

use std::process;

/// Query all HIP-visible GPUs and print a device table.
pub fn run() {
    let count = match iara_hip::device_count() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to query GPU device count: {e}");
            eprintln!("  Is ROCm installed and a GPU visible?");
            process::exit(1);
        }
    };

    if count == 0 {
        eprintln!("No HIP devices found.");
        eprintln!("  Check ROCm installation and ROCR_VISIBLE_DEVICES.");
        process::exit(1);
    }

    let arch = iara_kernels::GPU_ARCH;
    let wave = iara_kernels::WAVE_SIZE;

    println!("IARA GPU Info");
    println!("  Compiled arch: {arch}");
    println!("  Wave size:     {wave}");
    println!("  Devices:       {count}");
    println!();

    for id in 0..count {
        match iara_hip::device_info(id) {
            Ok(dev) => {
                let total_mb = dev.total_mem / (1024 * 1024);
                let free_mb = dev.free_mem / (1024 * 1024);
                let used_mb = total_mb - free_mb;
                let pct = if total_mb > 0 {
                    (used_mb as f64 / total_mb as f64) * 100.0
                } else {
                    0.0
                };

                println!("  [{id}] {}", dev.name);
                println!("      VRAM: {free_mb} MB free / {total_mb} MB total ({pct:.1}% used)");
            }
            Err(e) => {
                println!("  [{id}] <error querying device: {e}>");
            }
        }
    }
}
