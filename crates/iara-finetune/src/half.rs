//! IEEE F16 conversion on the host (weights are uploaded as F16 when asked).

/// F32 -> F16 bits, round to nearest even; overflow gives infinity.
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127;
    let m = b & 0x7f_ffff;
    if e == 128 { return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 }; }
    if e > 15 { return sign | 0x7c00; }
    if e < -25 { return sign; }
    // Mantissa with the hidden bit, shifted to the F16 (sub)normal grid.
    let full = m | 0x80_0000;
    let shift = if e >= -14 { 13 } else { (13 - 14 - e) as u32 };
    let kept = full >> shift;
    let rest = full & ((1 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let up = rest > half || (rest == half && kept & 1 == 1);
    // A carry out of the mantissa moves into the exponent field by itself.
    let base = if e >= -14 { (((e + 15) as u32) << 10) + (kept - 0x400) } else { kept };
    sign | (base + up as u32) as u16
}

/// F16 bits -> F32.
pub fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let (e, m) = ((h >> 10) & 31, (h & 0x3ff) as f32);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN },
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_f16_round_trips_and_midpoints_go_to_even() {
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            if f.is_nan() { assert!(f16_to_f32(f32_to_f16(f)).is_nan()); } else { assert_eq!(f32_to_f16(f), h, "{f}"); }
        }
        for h in 0..0x7bffu16 {
            let mid = ((f16_to_f32(h) as f64 + f16_to_f32(h + 1) as f64) / 2.0) as f32;
            assert_eq!(f32_to_f16(mid), if h & 1 == 0 { h } else { h + 1 });
        }
        assert_eq!(f32_to_f16(1e6), 0x7c00);
        assert_eq!(f32_to_f16(-1e-9), 0x8000);
    }
}
