//! `iara check` — verify checkpoint integrity via FNV-1a hash.

use std::path::Path;
use std::process;

use iara_ckpt::{fnv1a_64, SafetensorsFile};

/// Verify a safetensors checkpoint: recompute FNV-1a hash and compare
/// against the stored sidecar, then print a summary of tensors.
pub fn run(path_str: &str) {
    let path = Path::new(path_str);

    if !path.exists() {
        eprintln!("error: file not found: {path_str}");
        process::exit(1);
    }

    // ── Hash verification ──────────────────────────────────────────────

    // Sidecar path: <checkpoint>.fnv1a (matches iara_ckpt::hash convention).
    let mut sidecar_os = path.as_os_str().to_owned();
    sidecar_os.push(".fnv1a");
    let sidecar = std::path::PathBuf::from(sidecar_os);
    let has_sidecar = sidecar.exists();

    if has_sidecar {
        let ok = iara_ckpt::verify_checkpoint(path);
        if ok {
            println!("HASH OK  {path_str}");
        } else {
            println!("HASH MISMATCH  {path_str}");
            eprintln!("  The file contents do not match the stored hash.");
            eprintln!("  The checkpoint may be corrupt or was modified after saving.");
        }
    } else {
        // No sidecar — compute and display the hash anyway.
        match std::fs::read(path) {
            Ok(data) => {
                let hash = fnv1a_64(&data);
                println!("NO SIDECAR  {path_str}");
                println!("  Computed FNV-1a: {hash:#018x}");
                println!("  No .fnv1a sidecar found — cannot verify integrity.");
            }
            Err(e) => {
                eprintln!("error: failed to read file: {e}");
                process::exit(1);
            }
        }
    }

    // ── Tensor summary ─────────────────────────────────────────────────

    println!();
    match SafetensorsFile::open(path) {
        Ok(sf) => {
            let file_mb = sf.file_size() as f64 / (1024.0 * 1024.0);
            println!("Checkpoint: {path_str}");
            println!("  File size:  {file_mb:.2} MB");
            println!("  Tensors:    {}", sf.len());
            println!();

            let mut names = sf.tensor_names();
            names.sort();

            if names.len() <= 50 {
                // Print all tensors.
                for name in &names {
                    if let Ok(info) = sf.tensor_info(name) {
                        let shape_str: Vec<String> =
                            info.shape.iter().map(|d| d.to_string()).collect();
                        let shape = shape_str.join("x");
                        let kb = info.byte_len() as f64 / 1024.0;
                        println!(
                            "  {name:50} {dtype:>4}  [{shape}]  {kb:.1} KB",
                            dtype = info.dtype.as_str(),
                        );
                    }
                }
            } else {
                // Abbreviated: first 20 + last 5.
                for name in names.iter().take(20) {
                    if let Ok(info) = sf.tensor_info(name) {
                        let shape_str: Vec<String> =
                            info.shape.iter().map(|d| d.to_string()).collect();
                        let shape = shape_str.join("x");
                        let kb = info.byte_len() as f64 / 1024.0;
                        println!(
                            "  {name:50} {dtype:>4}  [{shape}]  {kb:.1} KB",
                            dtype = info.dtype.as_str(),
                        );
                    }
                }
                println!("  ... ({} more tensors) ...", names.len() - 25);
                for name in names.iter().skip(names.len() - 5) {
                    if let Ok(info) = sf.tensor_info(name) {
                        let shape_str: Vec<String> =
                            info.shape.iter().map(|d| d.to_string()).collect();
                        let shape = shape_str.join("x");
                        let kb = info.byte_len() as f64 / 1024.0;
                        println!(
                            "  {name:50} {dtype:>4}  [{shape}]  {kb:.1} KB",
                            dtype = info.dtype.as_str(),
                        );
                    }
                }
            }
        }
        Err(e) => {
            eprintln!("  Could not parse as safetensors: {e}");
            eprintln!("  Hash check still applies to raw file bytes.");
        }
    }
}
