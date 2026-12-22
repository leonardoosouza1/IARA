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
            GgmlType::Q4_1 => sym("dequantize_row_q4_1"),
            GgmlType::Q5_0 => sym("dequantize_row_q5_0"),
            GgmlType::Q5_1 => sym("dequantize_row_q5_1"),
            GgmlType::Q5K => sym("dequantize_row_q5_K"),
            GgmlType::Q2K => sym("dequantize_row_q2_K"),
            GgmlType::Q3K => sym("dequantize_row_q3_K"),
            GgmlType::IQ4NL => sym("dequantize_row_iq4_nl"),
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

/// Random blocks of every type IARA dequantizes, against ggml's `dequantize_row_*`.
///
/// Every byte is random except the f16 scales, which are drawn from a range of finite
/// values (random bits would give NaN and infinities, which compare unequal). Needs only
/// `IARA_GGML_BASE_SO`.
#[test]
fn dequant_matches_ggml_on_random_blocks() {
    let Ok(so) = std::env::var("IARA_GGML_BASE_SO") else {
        eprintln!("skipped: set IARA_GGML_BASE_SO");
        return;
    };
    let so = CString::new(so).unwrap();
    // SAFETY: loading a trusted local library and resolving known C symbols.
    let h = unsafe { libc::dlopen(so.as_ptr(), libc::RTLD_NOW) };
    assert!(!h.is_null(), "dlopen failed");
    let sym = |name: &str| -> DequantFn {
        let name = CString::new(name).unwrap();
        // SAFETY: h is a valid handle; the symbol has the DequantFn signature.
        unsafe {
            let p = libc::dlsym(h, name.as_ptr());
            assert!(!p.is_null(), "symbol not found");
            std::mem::transmute::<*mut libc::c_void, DequantFn>(p)
        }
    };
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    // (type, symbol, byte offsets of f16 scales inside a block)
    let cases: [(GgmlType, &str, &[usize]); 12] = [
        (GgmlType::Q4_0, "dequantize_row_q4_0", &[0]),
        (GgmlType::Q4_1, "dequantize_row_q4_1", &[0, 2]),
        (GgmlType::Q5_0, "dequantize_row_q5_0", &[0]),
        (GgmlType::Q5_1, "dequantize_row_q5_1", &[0, 2]),
        (GgmlType::Q8_0, "dequantize_row_q8_0", &[0]),
        (GgmlType::Q2K, "dequantize_row_q2_K", &[80, 82]),
        (GgmlType::Q3K, "dequantize_row_q3_K", &[108]),
        (GgmlType::Q4K, "dequantize_row_q4_K", &[0, 2]),
        (GgmlType::Q5K, "dequantize_row_q5_K", &[0, 2]),
        (GgmlType::Q6K, "dequantize_row_q6_K", &[208]),
        (GgmlType::IQ4NL, "dequantize_row_iq4_nl", &[0]),
        (GgmlType::F16, "", &[]),
    ];
    let mut checked = 0usize;
    for (t, name, scales) in cases {
        if name.is_empty() {
            continue;
        }
        let f = sym(name);
        let blocks = 4096;
        let mut raw: Vec<u8> = (0..blocks * t.type_size()).map(|_| rnd() as u8).collect();
        for b in raw.chunks_exact_mut(t.type_size()) {
            for &o in scales {
                // Normal f16 with exponent in [-10, 5]: |v| in about [1e-3, 64].
                let e = 5 + (rnd() % 16) as u16;
                let bits = ((rnd() as u16) & 0x8000) | (e << 10) | ((rnd() as u16) & 0x3FF);
                b[o..o + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let n = blocks * t.block_size();
        let ours = dequantize_to_f32(&raw, t, n).unwrap();
        let mut theirs = vec![0.0f32; n];
        // SAFETY: raw holds `blocks` whole blocks; theirs has room for n values.
        unsafe { f(raw.as_ptr(), theirs.as_mut_ptr(), n as i64) };
        let mut exact = 0usize;
        for i in 0..n {
            let tol = 1e-6 * theirs[i].abs().max(1e-3);
            assert!((ours[i] - theirs[i]).abs() <= tol, "{t:?}[{i}]: {} vs {}", ours[i], theirs[i]);
            exact += (ours[i].to_bits() == theirs[i].to_bits()) as usize;
        }
        println!("{t:?}: {n} values, {exact} bit-identical");
        checked += 1;
    }
    assert_eq!(checked, 11);
}
