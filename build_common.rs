// Shared GPU target detection for all crates that compile HIP kernels.
// Pulled in with `include!("../../build_common.rs")` from each crate's build.rs.
//
// Environment variables:
//   ROCM_PATH        ROCm install root (default: /opt/rocm)
//   HIPCC            HIP compiler path (default: $ROCM_PATH/bin/hipcc)
//   IARA_GPU_ARCH    Target GPU: gfx1030 (RDNA2), gfx942 (MI300X), etc. Default: gfx1030
//   IARA_WAVE        Wave size: 32 | 64 | native. Default: 32 on RDNA, 64 on CDNA
//   IARA_HIPCC_EXTRA Extra hipcc flags (space separated)

#[allow(dead_code)]
pub struct GpuTarget {
    pub rocm: String,
    pub hipcc: String,
    pub arch: String,
    pub wave_size: u32,
    pub flags: Vec<String>,
}

#[allow(dead_code)]
pub fn gpu_target() -> GpuTarget {
    for k in ["ROCM_PATH", "HIPCC", "IARA_GPU_ARCH", "IARA_WAVE", "IARA_HIPCC_EXTRA"] {
        println!("cargo:rerun-if-env-changed={k}");
    }

    let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| {
        for p in ["/opt/rocm-7.2.1", "/opt/rocm"] {
            if std::path::Path::new(p).exists() {
                return p.to_string();
            }
        }
        "/opt/rocm".to_string()
    });

    let hipcc = std::env::var("HIPCC").unwrap_or_else(|_| format!("{rocm}/bin/hipcc"));
    let arch = std::env::var("IARA_GPU_ARCH").unwrap_or_else(|_| "gfx1030".to_string());

    assert!(
        !arch.is_empty() && !arch.contains(',') && !arch.contains(' '),
        "IARA_GPU_ARCH must be ONE target (e.g. gfx1030, gfx942). Got: {arch:?}"
    );

    let rdna = arch.starts_with("gfx10") || arch.starts_with("gfx11") || arch.starts_with("gfx12");
    let wave = std::env::var("IARA_WAVE").unwrap_or_else(|_| "native".to_string());

    let wave_size: u32 = match wave.as_str() {
        "32" => {
            assert!(rdna, "wave32 not available on {arch} (CDNA is wave64 only)");
            32
        }
        "64" => 64,
        "native" => if rdna { 32 } else { 64 },
        other => panic!("IARA_WAVE must be 32, 64, or native. Got: {other:?}"),
    };

    let mut flags = vec![
        "--genco".to_string(),
        format!("--offload-arch={arch}"),
        "-O3".to_string(),
        format!("-DWAVE={wave_size}"),
    ];

    if wave_size == 32 && rdna {
        flags.push("-mno-wavefrontsize64".into());
    } else if wave_size == 64 && rdna {
        flags.push("-mwavefrontsize64".into());
    }

    if let Ok(extra) = std::env::var("IARA_HIPCC_EXTRA") {
        flags.extend(extra.split_whitespace().map(|s| s.to_string()));
    }

    println!("cargo:rustc-env=IARA_GPU_ARCH={arch}");
    println!("cargo:rustc-env=IARA_WAVE_SIZE={wave_size}");

    GpuTarget { rocm, hipcc, arch, wave_size, flags }
}
