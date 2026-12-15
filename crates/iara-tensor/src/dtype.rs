//! Data type enum and host-side bf16/f32 conversion utilities.
//!
//! BF16 on the device is stored as raw `u16` bits. These helpers convert
//! between bf16 bit patterns and native `f32` on the host side.
//! Device-side conversion (cast kernels) lives in `iara-kernels`.

/// Supported element types for device tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE 754 float.
    F32,
    /// Brain float 16 — stored as `u16` on device, same exponent range as f32.
    BF16,
}

impl DType {
    /// Size of one element in bytes.
    #[inline]
    pub const fn size_of(&self) -> usize {
        match self {
            DType::F32 => 4,
            DType::BF16 => 2,
        }
    }

    /// Human-readable name.
    #[inline]
    pub const fn name(&self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
        }
    }
}

impl core::fmt::Display for DType {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

// ---------------------------------------------------------------------------
// Host-side bf16 <-> f32 conversion (bit manipulation, no GPU needed)
// ---------------------------------------------------------------------------

/// Convert a single bf16 bit pattern to f32.
///
/// BF16 is the upper 16 bits of an IEEE 754 f32, so we just shift left by 16.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert a single f32 to bf16 bit pattern (truncation, no rounding).
///
/// This matches the hardware truncation mode used by most AMD/NVIDIA GPUs.
#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    (val.to_bits() >> 16) as u16
}

/// Convert a single f32 to bf16 with round-to-nearest-even.
///
/// More accurate than [`f32_to_bf16`] but slightly slower.
#[inline]
pub fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    // Handle NaN: preserve a non-zero mantissa bit so the result stays NaN.
    if val.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    // Round-to-nearest-even: add rounding bias based on the LSB of the bf16
    // mantissa and the truncated fraction.
    let round_bit = 0x0000_8000_u32; // bit 15
    let lsb_bit = 0x0001_0000_u32; // bit 16 (bf16 LSB)
    let rounded = bits.wrapping_add(round_bit + ((bits >> 16) & 1) - 1);
    // If rounding overflows into exponent, that is correct (promotes to next float).
    // But if the original was subnormal in bf16 range, truncation is fine.
    let _ = lsb_bit; // suppress unused
    (rounded >> 16) as u16
}

/// Bulk-convert bf16 bit patterns to f32 (host side).
pub fn bf16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    assert!(
        dst.len() >= src.len(),
        "dst too small: {} < {}",
        dst.len(),
        src.len()
    );
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = bf16_to_f32(s);
    }
}

/// Bulk-convert f32 to bf16 bit patterns (host side, truncation).
pub fn f32_slice_to_bf16(src: &[f32], dst: &mut [u16]) {
    assert!(
        dst.len() >= src.len(),
        "dst too small: {} < {}",
        dst.len(),
        src.len()
    );
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_bf16(s);
    }
}

/// Allocate and convert a bf16 slice to a new `Vec<f32>`.
pub fn bf16_to_f32_vec(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&b| bf16_to_f32(b)).collect()
}

/// Allocate and convert an f32 slice to a new `Vec<u16>` of bf16 bits.
pub fn f32_to_bf16_vec(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_bf16(v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_bf16() {
        let values = [0.0_f32, 1.0, -1.0, 0.5, 42.0, f32::INFINITY, f32::NEG_INFINITY];
        for &v in &values {
            let bits = f32_to_bf16(v);
            let back = bf16_to_f32(bits);
            if v.is_finite() {
                // bf16 truncates the lower 16 mantissa bits, so the round-trip
                // loses precision but should be close.
                assert!(
                    (back - v).abs() <= v.abs() * (1.0 / 128.0) + f32::EPSILON,
                    "roundtrip failed for {v}: got {back}"
                );
            } else {
                assert_eq!(back, v);
            }
        }
    }

    #[test]
    fn zero_bf16() {
        assert_eq!(f32_to_bf16(0.0), 0);
        assert_eq!(bf16_to_f32(0), 0.0);
    }

    #[test]
    fn one_bf16() {
        // f32 1.0 = 0x3F80_0000 -> bf16 = 0x3F80
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
    }

    #[test]
    fn bulk_conversion() {
        let src = vec![0x3F80_u16, 0x4000, 0xBF80]; // 1.0, 2.0, -1.0
        let mut dst = vec![0.0_f32; 3];
        bf16_slice_to_f32(&src, &mut dst);
        assert_eq!(dst, vec![1.0, 2.0, -1.0]);
    }

    #[test]
    fn rne_vs_truncation() {
        // 1.0 should be identical either way
        assert_eq!(f32_to_bf16(1.0), f32_to_bf16_rne(1.0));
    }
}
