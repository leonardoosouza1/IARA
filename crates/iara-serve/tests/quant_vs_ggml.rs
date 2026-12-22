//! IARA's Q5_0 / Q5_K / Q4_0 / Q8_0 quantisers against ggml's reference quantisers
//! (`quantize_row_*_ref` of the compiled `libggml-base.so`), on weight-like data.
//!
//! Needs `IARA_GGML_BASE_SO=<path>`; skipped otherwise. Reports the RMS error of both
//! and requires IARA's to be at most 25 % above ggml's (Q5_K uses a simpler fit than
//! ggml's iterative search) and the decoded values to be finite.

use iara_ckpt::dequantize_to_f32;
use iara_serve::qpack::{QType, quantize_rows};
use std::ffi::CString;

type QuantFn = unsafe extern "C" fn(*const f32, *mut u8, i64);

/// Roughly Gaussian values with a few outliers, like trained weights.
fn weights(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut u = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|i| {
            let g = (-2.0 * u().max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
            let outlier = if i % 97 == 0 { 6.0 } else { 1.0 };
            (g * 0.02 * outlier) as f32
        })
        .collect()
}

fn rms(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

#[test]
fn quantisers_close_to_ggml() {
    let Ok(so) = std::env::var("IARA_GGML_BASE_SO") else {
        eprintln!("skipped: set IARA_GGML_BASE_SO");
        return;
    };
    let so = CString::new(so).unwrap();
    // SAFETY: loading a trusted local library.
    let h = unsafe { libc::dlopen(so.as_ptr(), libc::RTLD_NOW) };
    assert!(!h.is_null());
    let x = weights(256 * 4096, 42);
    for (q, sym) in [
        (QType::Q5_0, "quantize_row_q5_0_ref"),
        (QType::Q5K, "quantize_row_q5_K_ref"),
        (QType::Q4_0, "quantize_row_q4_0_ref"),
        (QType::Q8_0, "quantize_row_q8_0_ref"),
    ] {
        let g = q.ggml();
        let name = CString::new(sym).unwrap();
        // SAFETY: the symbol has the QuantFn signature (x, y, k).
        let f: QuantFn = unsafe {
            let p = libc::dlsym(h, name.as_ptr());
            assert!(!p.is_null(), "{sym} not found");
            std::mem::transmute::<*mut libc::c_void, QuantFn>(p)
        };
        let mut theirs = vec![0u8; x.len() / g.block_size() * g.type_size()];
        // SAFETY: buffers sized for x.len() values.
        unsafe { f(x.as_ptr(), theirs.as_mut_ptr(), x.len() as i64) };
        let ours = quantize_rows(q, &x);
        assert_eq!(ours.len(), theirs.len());
        let (a, b) = (dequantize_to_f32(&ours, g, x.len()).unwrap(), dequantize_to_f32(&theirs, g, x.len()).unwrap());
        assert!(a.iter().all(|v| v.is_finite()));
        let (ea, eb) = (rms(&a, &x), rms(&b, &x));
        // Identical code bytes (scales may differ in the last f16 bit: IARA's f32 -> f16
        // conversion truncates where ggml rounds).
        let same_codes = ours
            .chunks_exact(g.type_size())
            .zip(theirs.chunks_exact(g.type_size()))
            .filter(|(o, t)| {
                let skip = match q {
                    QType::Q5K => 4..16, // d, dmin and the 6-bit scales are fitted differently
                    _ => 0..2,
                };
                o.iter().zip(t.iter()).enumerate().all(|(i, (a, b))| skip.contains(&i) || a == b)
            })
            .count();
        println!(
            "{q:?}: RMS error IARA {ea:.3e}, ggml {eb:.3e} (ratio {:.3}); blocks with identical codes {same_codes}/{}",
            ea / eb,
            ours.len() / g.type_size()
        );
        assert!(ea <= eb * 1.25, "{q:?}: {ea} vs ggml {eb}");
    }
}
