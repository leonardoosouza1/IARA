//! Compiled HIP kernels, loaded at runtime via `hipModuleLoadData`.
//!
//! Kernels are compiled by `build.rs` from `kernels/*.hip` for the target
//! architecture (set by `IARA_GPU_ARCH`). The code objects are embedded
//! in the binary so no external files are needed at runtime.
//!
//! # Available modules
//!
//! | Module       | Contents |
//! |--------------|----------|
//! | `activation` | GELU (tanh & erf), SiLU, SwiGLU fwd/bwd |
//! | `adam`       | AdamW, gradient clipping, anchor pull |
//! | `attention`  | RoPE, causal softmax, QKV attention fwd/bwd |
//! | `brasa_batch` | Whole-batch BRASA training step (embedding, norms, loss, stress weights, optimizer) |
//! | `brasa_decode` | One new BRASA byte from cached state |
//! | `flash_train` | Causal attention fwd/bwd for training without a T x T matrix |
//! | `flash_ft`   | The same for wide heads (d_head 64 and 128), used by fine-tuning |
//! | `qwen_ft`    | Whole-batch fine-tuning step for Qwen2-style models (F32 and F16 products) |
//! | `conv1d`     | Causal 1D convolution (BRASA byte n-gram front-end) |
//! | `elementwise`| fill, copy, add, mul, scale, bf16 cast, RNG |
//! | `embed`      | Token + positional embedding fwd/bwd |
//! | `gemm`       | Tiled 16x16 GEMM (scalar fallback) |
//! | `gemm_matcore` | MFMA/WMMA/scalar GEMM with matrix-core acceleration |
//! | `loss`       | Cross-entropy, softmax, one-hot, reductions |
//! | `moe`        | MoE top-K gate, combine, backward |
//! | `fused`      | Fused residual+norm, fused SwiGLU+save (launch reduction) |
//! | `norm`       | LayerNorm, RMSNorm fwd/bwd |
//! | `qinfer`     | Quantised inference: packed GEMV/GEMM, attention, single-launch decode step |
//! | `qspec`      | Quantised decode step for 4 tokens at once (speculative decoding) |

/// GPU architecture this was compiled for (e.g. `"gfx1030"`).
pub const GPU_ARCH: &str = env!("IARA_GPU_ARCH");

/// Wave size used during compilation (32 or 64).
pub const WAVE_SIZE: u32 = {
    // Parse at compile time from the env var set by build.rs.
    let bytes = env!("IARA_WAVE_SIZE").as_bytes();
    if bytes.len() == 2 && bytes[0] == b'3' && bytes[1] == b'2' {
        32
    } else if bytes.len() == 2 && bytes[0] == b'6' && bytes[1] == b'4' {
        64
    } else {
        panic!("IARA_WAVE_SIZE must be 32 or 64")
    }
};

// Generated table: pub const MODULES: &[(&str, &[u8])] = &[("activation", <bytes>), ...];
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Look up a compiled kernel module by name (e.g. `"attention"`).
/// Returns the raw HSACO code object bytes, ready for `hipModuleLoadData`.
pub fn module(name: &str) -> Option<&'static [u8]> {
    MODULES.iter().find(|(n, _)| *n == name).map(|(_, b)| *b)
}
