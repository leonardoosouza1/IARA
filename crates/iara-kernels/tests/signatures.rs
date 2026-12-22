//! The parameter list of every embedded kernel can be read (no GPU needed).

use iara_hip::code_object::signatures;
use iara_hip::kernel::MAX_ARGS;

#[test]
fn every_embedded_kernel_has_a_readable_signature() {
    let mut largest = (0, String::new());
    let mut kernels = 0;
    for (module, image) in iara_kernels::MODULES {
        let found = signatures(image).unwrap_or_else(|e| panic!("module '{module}': {e}"));
        assert!(!found.is_empty(), "module '{module}' has no kernels");
        for (name, s) in found {
            assert!(s.count > 0, "{module}::{name} has no parameters");
            assert_eq!(s.pointers & s.words, 0);
            kernels += 1;
            largest = largest.max((s.count, format!("{module}::{name}")));
        }
    }
    println!("{kernels} kernels, largest: {} with {} parameters (limit {MAX_ARGS})", largest.1, largest.0);
    assert!(largest.0 as usize <= MAX_ARGS, "{} takes {} parameters, more than kernel::MAX_ARGS = {MAX_ARGS}", largest.1, largest.0);
}

#[test]
fn batched_decode_attention_kernel_is_embedded() {
    // qd_attn_rows(qkv, ld, dims, qn, kn, eps, rope, rows, layer, kv_layer, max_seq, G, part,
    // part_words, o, os, o16, os16): what `queue_multi` pushes with the rows option.
    let found = signatures(iara_kernels::module("qinfer").unwrap()).unwrap();
    let (_, s) = found.iter().find(|(n, _)| n == "qd_attn_rows").expect("qd_attn_rows is not in the qinfer image");
    assert_eq!((s.count, s.describe().as_str()), (18, "pwwppwppwwwwpwpwpw"));
}

#[test]
fn known_kernel_signature() {
    // axpy_f32(float alpha, const float* x, float* y, int n)
    let found = signatures(iara_kernels::module("elementwise").unwrap()).unwrap();
    let (_, s) = found.iter().find(|(n, _)| n == "axpy_f32").unwrap();
    assert_eq!((s.count, s.describe().as_str()), (4, "wppw"));
}

#[test]
fn damaged_images_are_errors_not_panics() {
    let image = iara_kernels::module("elementwise").unwrap();
    for cut in (0..image.len()).step_by(977) {
        let _ = signatures(&image[..cut]);
    }
    assert!(signatures(&image[..64]).is_err());
    assert!(signatures(b"not a code object").is_err());
}

#[test]
fn fused_rows_step_kernels_are_embedded() {
    // qv_rows_step_*(model, rows, nrows) for every encoding family, head size and variant.
    let found = signatures(iara_kernels::module("qspec").unwrap()).unwrap();
    for fam in ["k", "q4_0", "q8_0", "bf16", "k5", "k456", "mix", "any"] {
        for v in ["128", "128_long", "64", "64_long"] {
            let name = format!("qv_rows_step_{fam}_{v}");
            let (_, s) = found.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{name} is not in the qspec image"));
            assert_eq!((s.count, s.describe().as_str()), (3, "ppw"), "{name}");
        }
    }
}
