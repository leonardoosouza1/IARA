//! Block-wise quantization: Q8_0 and Q4_0.
//!
//! Each format packs a contiguous block of 32 float values into a compact
//! representation with one scale factor per block.
//!
//! # Q8_0
//!
//! 32 values → 34 bytes: 2-byte `f16` scale + 32 × `i8` values.
//! `value[i] = scale * quant[i]`.
//!
//! # Q4_0
//!
//! 32 values → 18 bytes: 2-byte `f16` scale + 16 bytes (two 4-bit values per byte).
//! Low nibble = values[2i], high nibble = values[2i+1], stored as unsigned 0..15
//! with zero-point 8: `value[i] = scale * (quant[i] - 8)`.

/// Number of values per quantization block.
pub const BLOCK_SIZE: usize = 32;

/// Size of one Q8_0 block in bytes: 2 (f16 scale) + 32 (i8 values).
pub const Q8_0_BLOCK_BYTES: usize = 2 + BLOCK_SIZE;

/// Size of one Q4_0 block in bytes: 2 (f16 scale) + 16 (packed nibbles).
pub const Q4_0_BLOCK_BYTES: usize = 2 + BLOCK_SIZE / 2;

// ── F16 helpers (IEEE 754 half) ──────────────────────────────────────────

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;

    if exp == 0xFF {
        // Inf/NaN
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow → inf
    }
    if new_exp <= 0 {
        // Subnormal or zero in f16
        if new_exp < -10 {
            return sign; // too small → zero
        }
        let frac_with_implicit = frac | 0x80_0000;
        let shift = 1 - new_exp;
        let rounded = frac_with_implicit >> (13 + shift);
        return sign | rounded as u16;
    }

    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal
        let mut f = frac;
        let mut shift: u32 = 0;
        while f & (1 << 10) == 0 {
            f <<= 1;
            shift += 1;
        }
        f &= 0x3FF;
        let biased_exp = 113u32.saturating_sub(shift);
        return f32::from_bits((sign << 31) | (biased_exp << 23) | (f << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits((sign << 31) | (0xFF << 23));
        }
        return f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13));
    }

    let new_exp = exp + 127 - 15;
    f32::from_bits((sign << 31) | (new_exp << 23) | (frac << 13))
}

// ── Q8_0 ─────────────────────────────────────────────────────────────────

/// Quantize f32 data to Q8_0 format.
///
/// Input length must be a multiple of [`BLOCK_SIZE`] (32). Each block of 32
/// values becomes [`Q8_0_BLOCK_BYTES`] (34) bytes.
pub fn quantize_q8(data: &[f32]) -> Vec<u8> {
    assert!(
        data.len() % BLOCK_SIZE == 0,
        "quantize_q8: len {} is not a multiple of {BLOCK_SIZE}",
        data.len()
    );
    let n_blocks = data.len() / BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q8_0_BLOCK_BYTES);

    for block in data.chunks_exact(BLOCK_SIZE) {
        let amax = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let scale = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        let scale_f16 = f32_to_f16_bits(scale);
        out.extend_from_slice(&scale_f16.to_le_bytes());

        for &v in block {
            let q = (v * inv_scale).round().clamp(-128.0, 127.0) as i8;
            out.push(q as u8);
        }
    }

    out
}

/// Dequantize Q8_0 data back to f32.
///
/// `n` is the number of f32 values to produce (must be a multiple of
/// [`BLOCK_SIZE`]).
pub fn dequantize_q8(data: &[u8], n: usize) -> Vec<f32> {
    assert!(
        n % BLOCK_SIZE == 0,
        "dequantize_q8: n={n} is not a multiple of {BLOCK_SIZE}"
    );
    let n_blocks = n / BLOCK_SIZE;
    assert!(
        data.len() >= n_blocks * Q8_0_BLOCK_BYTES,
        "dequantize_q8: data too short ({} < {})",
        data.len(),
        n_blocks * Q8_0_BLOCK_BYTES
    );

    let mut out = Vec::with_capacity(n);
    let mut offset = 0;

    for _ in 0..n_blocks {
        let scale_bits = u16::from_le_bytes([data[offset], data[offset + 1]]);
        let scale = f16_bits_to_f32(scale_bits);
        offset += 2;

        for i in 0..BLOCK_SIZE {
            let q = data[offset + i] as i8;
            out.push(scale * q as f32);
        }
        offset += BLOCK_SIZE;
    }

    out
}

// ── Q4_0 ─────────────────────────────────────────────────────────────────

/// Quantize f32 data to Q4_0 format.
///
/// Input length must be a multiple of [`BLOCK_SIZE`] (32). Each block of 32
/// values becomes [`Q4_0_BLOCK_BYTES`] (18) bytes.
///
/// 4-bit unsigned values in range 0..15 with zero-point 8:
/// `quant[i] = round(value[i] / scale + 8)`, clamped to 0..15.
pub fn quantize_q4(data: &[f32]) -> Vec<u8> {
    assert!(
        data.len() % BLOCK_SIZE == 0,
        "quantize_q4: len {} is not a multiple of {BLOCK_SIZE}",
        data.len()
    );
    let n_blocks = data.len() / BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q4_0_BLOCK_BYTES);

    for block in data.chunks_exact(BLOCK_SIZE) {
        let amax = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let scale = if amax == 0.0 { 0.0 } else { amax / 7.0 };
        let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        let scale_f16 = f32_to_f16_bits(scale);
        out.extend_from_slice(&scale_f16.to_le_bytes());

        for pair in block.chunks_exact(2) {
            let q0 = ((pair[0] * inv_scale + 8.0).round().clamp(0.0, 15.0)) as u8;
            let q1 = ((pair[1] * inv_scale + 8.0).round().clamp(0.0, 15.0)) as u8;
            out.push(q0 | (q1 << 4));
        }
    }

    out
}

/// Dequantize Q4_0 data back to f32.
///
/// `n` is the number of f32 values to produce (must be a multiple of
/// [`BLOCK_SIZE`]).
pub fn dequantize_q4(data: &[u8], n: usize) -> Vec<f32> {
    assert!(
        n % BLOCK_SIZE == 0,
        "dequantize_q4: n={n} is not a multiple of {BLOCK_SIZE}"
    );
    let n_blocks = n / BLOCK_SIZE;
    assert!(
        data.len() >= n_blocks * Q4_0_BLOCK_BYTES,
        "dequantize_q4: data too short ({} < {})",
        data.len(),
        n_blocks * Q4_0_BLOCK_BYTES
    );

    let mut out = Vec::with_capacity(n);
    let mut offset = 0;

    for _ in 0..n_blocks {
        let scale_bits = u16::from_le_bytes([data[offset], data[offset + 1]]);
        let scale = f16_bits_to_f32(scale_bits);
        offset += 2;

        for i in 0..(BLOCK_SIZE / 2) {
            let byte = data[offset + i];
            let q0 = (byte & 0x0F) as i32 - 8;
            let q1 = ((byte >> 4) & 0x0F) as i32 - 8;
            out.push(scale * q0 as f32);
            out.push(scale * q1 as f32);
        }
        offset += BLOCK_SIZE / 2;
    }

    out
}

// ── Q8_0 on-the-fly dot product (for CPU reference) ──────────────────────

/// Compute dot product between an f32 vector and a Q8_0-quantized vector.
///
/// Used as CPU reference for validating GPU dequant-GEMV kernels.
/// Both `x` and Q8-encoded `w` have `n` elements.
pub fn dot_q8_f32(x: &[f32], w_q8: &[u8], n: usize) -> f32 {
    assert!(n % BLOCK_SIZE == 0);
    let n_blocks = n / BLOCK_SIZE;
    let mut sum = 0.0_f32;
    let mut w_off = 0;

    for b in 0..n_blocks {
        let scale_bits = u16::from_le_bytes([w_q8[w_off], w_q8[w_off + 1]]);
        let scale = f16_bits_to_f32(scale_bits);
        w_off += 2;

        let x_start = b * BLOCK_SIZE;
        let mut block_sum = 0.0_f32;
        for i in 0..BLOCK_SIZE {
            let q = w_q8[w_off + i] as i8;
            block_sum += x[x_start + i] * q as f32;
        }
        sum += scale * block_sum;
        w_off += BLOCK_SIZE;
    }

    sum
}

/// Compute dot product between an f32 vector and a Q4_0-quantized vector.
pub fn dot_q4_f32(x: &[f32], w_q4: &[u8], n: usize) -> f32 {
    assert!(n % BLOCK_SIZE == 0);
    let n_blocks = n / BLOCK_SIZE;
    let mut sum = 0.0_f32;
    let mut w_off = 0;

    for b in 0..n_blocks {
        let scale_bits = u16::from_le_bytes([w_q4[w_off], w_q4[w_off + 1]]);
        let scale = f16_bits_to_f32(scale_bits);
        w_off += 2;

        let x_start = b * BLOCK_SIZE;
        let mut block_sum = 0.0_f32;
        for i in 0..(BLOCK_SIZE / 2) {
            let byte = w_q4[w_off + i];
            let q0 = (byte & 0x0F) as i32 - 8;
            let q1 = ((byte >> 4) & 0x0F) as i32 - 8;
            block_sum += x[x_start + 2 * i] * q0 as f32;
            block_sum += x[x_start + 2 * i + 1] * q1 as f32;
        }
        sum += scale * block_sum;
        w_off += BLOCK_SIZE / 2;
    }

    sum
}

// ── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_roundtrip_zeros() {
        let data = vec![0.0_f32; 64];
        let q = quantize_q8(&data);
        assert_eq!(q.len(), 2 * Q8_0_BLOCK_BYTES);
        let back = dequantize_q8(&q, 64);
        assert_eq!(back.len(), 64);
        for v in &back {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn q8_roundtrip_known_values() {
        let mut data = vec![0.0_f32; 32];
        data[0] = 1.0;
        data[1] = -1.0;
        data[2] = 0.5;
        data[31] = 0.25;

        let q = quantize_q8(&data);
        let back = dequantize_q8(&q, 32);

        for i in 0..32 {
            let err = (back[i] - data[i]).abs();
            assert!(
                err < 0.02,
                "Q8 roundtrip error at [{}]: expected {}, got {}, err={}",
                i, data[i], back[i], err
            );
        }
    }

    #[test]
    fn q8_roundtrip_random_like() {
        let data: Vec<f32> = (0..128)
            .map(|i| ((i as f32 * 0.317) % 2.0) - 1.0)
            .collect();
        let q = quantize_q8(&data);
        let back = dequantize_q8(&q, 128);

        let max_err = data
            .iter()
            .zip(back.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 0.02,
            "Q8 max roundtrip error: {max_err}"
        );
    }

    #[test]
    fn q4_roundtrip_zeros() {
        let data = vec![0.0_f32; 64];
        let q = quantize_q4(&data);
        assert_eq!(q.len(), 2 * Q4_0_BLOCK_BYTES);
        let back = dequantize_q4(&q, 64);
        assert_eq!(back.len(), 64);
        for v in &back {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn q4_roundtrip_known_values() {
        let mut data = vec![0.0_f32; 32];
        data[0] = 1.0;
        data[1] = -1.0;
        data[2] = 0.5;
        data[31] = 0.25;

        let q = quantize_q4(&data);
        let back = dequantize_q4(&q, 32);

        for i in 0..32 {
            let err = (back[i] - data[i]).abs();
            assert!(
                err < 0.3,
                "Q4 roundtrip error at [{}]: expected {}, got {}, err={}",
                i, data[i], back[i], err
            );
        }
    }

    #[test]
    fn q4_roundtrip_random_like() {
        let data: Vec<f32> = (0..128)
            .map(|i| ((i as f32 * 0.317) % 2.0) - 1.0)
            .collect();
        let q = quantize_q4(&data);
        let back = dequantize_q4(&q, 128);

        let max_err = data
            .iter()
            .zip(back.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 0.5,
            "Q4 max roundtrip error: {max_err}"
        );
    }

    #[test]
    fn q8_block_bytes() {
        assert_eq!(Q8_0_BLOCK_BYTES, 34);
        assert_eq!(Q4_0_BLOCK_BYTES, 18);
    }

    #[test]
    fn dot_q8_reference() {
        let x: Vec<f32> = (0..32).map(|i| i as f32 * 0.1).collect();
        let w: Vec<f32> = (0..32).map(|i| (31 - i) as f32 * 0.1).collect();

        let expected: f32 = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
        let w_q = quantize_q8(&w);
        let got = dot_q8_f32(&x, &w_q, 32);

        let err = (got - expected).abs();
        assert!(
            err < 0.1,
            "dot_q8 error: expected {expected}, got {got}, err={err}"
        );
    }

    #[test]
    fn dot_q4_reference() {
        let x: Vec<f32> = (0..32).map(|i| i as f32 * 0.1).collect();
        let w: Vec<f32> = (0..32).map(|i| (31 - i) as f32 * 0.1).collect();

        let expected: f32 = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
        let w_q = quantize_q4(&w);
        let got = dot_q4_f32(&x, &w_q, 32);

        let err = (got - expected).abs();
        assert!(
            err < 2.0,
            "dot_q4 error: expected {expected}, got {got}, err={err}"
        );
    }

    #[test]
    fn f16_roundtrip() {
        let values = [0.0_f32, 1.0, -1.0, 0.5, 42.0, 0.001, 65504.0];
        for &v in &values {
            let bits = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(bits);
            if v.abs() < 65504.0 {
                let err = (back - v).abs();
                let tol = v.abs() * 0.002 + 1e-5;
                assert!(
                    err < tol,
                    "f16 roundtrip for {v}: got {back}, err={err}"
                );
            }
        }
    }

    #[test]
    fn q8_compression_ratio() {
        let data = vec![1.0_f32; 1024];
        let q = quantize_q8(&data);
        let ratio = (data.len() * 4) as f64 / q.len() as f64;
        assert!(
            (ratio - 4096.0 / 1088.0).abs() < 0.01,
            "Q8 compression ratio: {ratio}"
        );
    }

    #[test]
    fn q4_compression_ratio() {
        let data = vec![1.0_f32; 1024];
        let q = quantize_q4(&data);
        let ratio = (data.len() * 4) as f64 / q.len() as f64;
        assert!(
            (ratio - 4096.0 / 576.0).abs() < 0.01,
            "Q4 compression ratio: {ratio}"
        );
    }
}
