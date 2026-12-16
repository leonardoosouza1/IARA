//! Number format of the matrix products of the batched training step.
//!
//! Weights, gradients, AdamW state, the residual stream, softmax, norms, loss
//! and every reduction are F32 in all modes. In the 16-bit modes the inputs and
//! outputs of the matrix products are stored in 16 bits; the products add up in
//! F32 and the weights are narrowed once per step.

use iara_hip::blas::HalfType;

/// Format of the matrix products.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// Everything in F32.
    #[default]
    F32,
    /// IEEE half precision with dynamic loss scaling.
    Fp16,
    /// bfloat16 (range of F32, so the loss scale stays 1). Meant for CDNA3;
    /// on RDNA2 it is emulated and slower than F32.
    Bf16,
}

impl Precision {
    /// Parse `f32`, `fp16` or `bf16`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Self::F32),
            "fp16" => Some(Self::Fp16),
            "bf16" => Some(Self::Bf16),
            _ => None,
        }
    }

    /// Error unless the format is F32: for code that reads F32 buffers.
    pub fn require_f32(self, what: &str) -> Result<(), String> {
        match self {
            Self::F32 => Ok(()),
            other => Err(format!("{what} needs F32 buffers, the model runs in {}", other.name())),
        }
    }

    /// Name accepted by [`parse`](Self::parse).
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Fp16 => "fp16",
            Self::Bf16 => "bf16",
        }
    }

    /// hipBLAS type of the 16-bit modes.
    pub fn half(self) -> Option<HalfType> {
        match self {
            Self::F32 => None,
            Self::Fp16 => Some(HalfType::F16),
            Self::Bf16 => Some(HalfType::Bf16),
        }
    }

    /// Bytes per element of the matrix-product operands.
    pub fn bytes(self) -> usize {
        if self == Self::F32 { 4 } else { 2 }
    }

    /// Initial loss scale. Measured on the medium model: the gradient error
    /// against F32 is the same from 2^8 to 2^12, and at initialisation the head
    /// gradient of a batch that runs outside the GEMM plan overflows at 2^16.
    pub(crate) fn initial_scale(self) -> f32 {
        if self == Self::Fp16 { 4096.0 } else { 1.0 }
    }

    /// Upper limit of the loss scale. At 2^16 one full batch of unusual text
    /// overflowed in 6362 steps; after training the gradient error is the same
    /// from 2^8 to 2^20, so the limit leaves room for such batches.
    pub(crate) fn max_scale(self) -> f32 {
        if self == Self::Fp16 { 16384.0 } else { 1.0 }
    }

    /// Steps without overflow before the loss scale doubles (0 = never).
    pub(crate) fn grow_every(self) -> i32 {
        if self == Self::Fp16 { 1000 } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for p in [Precision::F32, Precision::Fp16, Precision::Bf16] {
            assert_eq!(Precision::parse(p.name()), Some(p));
        }
        assert_eq!(Precision::parse("f16"), None);
        assert_eq!(Precision::default(), Precision::F32);
    }
}
