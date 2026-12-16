//! Cross-check of the Rust dequantisers against ggml's own scalar code.
//!
//! Runs only when both the vendored `libggml-base.so` and a GGUF file are
//! available: `IARA_GGML_BASE_SO=<path> IARA_GGUF=<path> cargo test ...`.

use iara_ckpt::{GgmlType, GgufFile, dequantize_to_f32};
use std::ffi::CString;

type DequantFn = unsafe extern "C" fn(*const u8, *mut f32, i64);

#[test]
fn dequant_matches_ggml_on_real_tensors() {
    let (Ok(so), Ok(gguf)) = (std::env::var("IARA_GGML_BASE_SO"), std::env::var("IARA_GGUF")) else {
        eprintln!("skipped: set IARA_GGML_BASE_SO and IARA_GGUF");
        return;
    };
    let so = CString::new(so).unwrap();
    // SAFETY: loading a trusted local library and resolving known C symbols.
    let sym = |name: &str| -> DequantFn {
        unsafe {
            let h = libc::dlopen(so.as_ptr(), libc::RTLD_NOW);
            assert!(!h.is_null(), "dlopen failed");
            let name = CString::new(name).unwrap();
            let p = libc::dlsym(h, name.as_ptr());
            assert!(!p.is_null(), "symbol not found");
            std::mem::transmute::<*mut libc::c_void, DequantFn>(p)
        }
    };
    let file = GgufFile::open(std::path::Path::new(&gguf)).unwrap();
    let mut seen = std::collections::BTreeMap::new();
    let mut names = file.tensor_names();
    names.sort();
    for name in names {
        let info = &file.tensors[&name];
        let f = match info.ggml_type {
            GgmlType::Q4K => sym("dequantize_row_q4_K"),
            GgmlType::Q6K => sym("dequantize_row_q6_K"),
            GgmlType::Q4_0 => sym("dequantize_row_q4_0"),
            GgmlType::Q8_0 => sym("dequantize_row_q8_0"),
            _ => continue,
        };
        // Cap the work per tensor: the first 4M elements.
        let n = info.num_elements().min(1 << 22);
        let raw = file.tensor_data(&name).unwrap();
        let ours = dequantize_to_f32(raw, info.ggml_type, n).unwrap();
        let mut theirs = vec![0.0f32; n];
        unsafe { f(raw.as_ptr(), theirs.as_mut_ptr(), n as i64) };
        for i in 0..n {
            let tol = 1e-6 * theirs[i].abs().max(1e-3);
            assert!((ours[i] - theirs[i]).abs() <= tol, "{name}[{i}]: {} vs {}", ours[i], theirs[i]);
        }
        let e = seen.entry(format!("{:?}", info.ggml_type)).or_insert((0usize, 0usize));
        e.0 += 1;
        e.1 += n;
    }
    println!("checked (tensors, elements) per type: {seen:?}");
    assert!(!seen.is_empty());
}
