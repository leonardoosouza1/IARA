//! Repacking of ggml-format weight matrices into the wave-interleaved layout
//! read by `kernels/qinfer.hip`.
//!
//! The codes are copied bit-exactly: nothing is dequantised to f32 on the way.
//! See the header of `kernels/qinfer.h` for the layout.

use iara_ckpt::{GgmlType, f32_to_f16};

/// Weight encodings understood by the quantised kernels (`QT_*` in `qinfer.hip`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum QType {
    /// ggml Q4_K: 4-bit codes, 6-bit scale and min per 32 columns.
    Q4K = 0,
    /// ggml Q6_K: 6-bit codes, 8-bit scale per 16 columns.
    Q6K = 1,
    /// ggml Q4_0: 4-bit codes, f16 scale per 32 columns.
    Q4_0 = 2,
    /// ggml Q8_0: 8-bit codes, f16 scale per 32 columns.
    Q8_0 = 3,
    /// ggml Q5_K: Q4_K plus a fifth bit per code.
    Q5K = 4,
    /// ggml Q5_0: 5-bit codes, f16 scale per 32 columns.
    Q5_0 = 5,
    /// Raw bfloat16.
    BF16 = 6,
    /// Raw IEEE half.
    F16 = 7,
}

impl QType {
    /// Kernel encoding for a ggml tensor type, if the kernels support it.
    pub fn from_ggml(t: GgmlType) -> Option<Self> {
        Some(match t {
            GgmlType::Q4K => Self::Q4K,
            GgmlType::Q6K => Self::Q6K,
            GgmlType::Q4_0 => Self::Q4_0,
            GgmlType::Q8_0 => Self::Q8_0,
            GgmlType::Q5K => Self::Q5K,
            GgmlType::Q5_0 => Self::Q5_0,
            GgmlType::BF16 => Self::BF16,
            GgmlType::F16 => Self::F16,
            _ => return None,
        })
    }

    /// ggml type with the same source bytes.
    pub fn ggml(self) -> GgmlType {
        match self {
            Self::Q4K => GgmlType::Q4K,
            Self::Q6K => GgmlType::Q6K,
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q5K => GgmlType::Q5K,
            Self::Q5_0 => GgmlType::Q5_0,
            Self::BF16 => GgmlType::BF16,
            Self::F16 => GgmlType::F16,
        }
    }

    /// 16-byte quads per row for each 256-column super-block.
    fn quads(self) -> usize {
        match self {
            Self::Q4K | Self::Q4_0 => 9,
            Self::Q6K => 13,
            Self::Q8_0 => 17,
            Self::Q5K | Self::Q5_0 => 11,
            Self::BF16 | Self::F16 => 32,
        }
    }

    /// The number of columns must be a multiple of this.
    pub fn col_multiple(self) -> usize {
        match self {
            Self::Q4K | Self::Q6K | Self::Q5K => 256,
            _ => 32,
        }
    }

    /// Bytes of one packed group of `wave` rows.
    pub fn group_bytes(self, cols: usize, wave: usize) -> usize {
        let nsb = cols.div_ceil(256);
        let table = if self == Self::Q6K { nsb * wave * 2 } else { 0 };
        nsb * self.quads() * wave * 16 + table
    }

    /// Bytes of a packed `[rows, cols]` matrix (rows are padded to a full group).
    pub fn packed_bytes(self, rows: usize, cols: usize, wave: usize) -> usize {
        rows.div_ceil(wave) * self.group_bytes(cols, wave)
    }
}

/// Nibble slot of column `k` (0..8) inside its 32-bit word.
#[inline]
fn nibble_slot(k: usize) -> usize {
    (k >> 1) + (k & 1) * 4
}

/// Bit of the 32-column high-bit word holding the fifth bit of nibble slot `n` of code
/// word `g` (see the header of `qinfer.h`). The packer uses the table of
/// [`spread_fifth_bits`]; this formula checks it in the tests.
#[cfg(test)]
fn fifth_bit(g: usize, n: usize) -> usize {
    8 * (n >> 1) + 2 * g + (n & 1)
}

/// The low nibbles (`shift` 0) or high nibbles (`shift` 4) of eight bytes, as one 32-bit
/// word with byte `k` in nibble slot [`nibble_slot`]`(k)`: even bytes in slots 0..4, odd
/// bytes in slots 4..8. Same word as the per-nibble loop, in a few shifts and masks.
#[inline]
fn nibble_word(b: &[u8], shift: u32) -> u32 {
    let x = (u64::from_le_bytes(b[..8].try_into().expect("8 bytes")) >> shift) & 0x0F0F_0F0F_0F0F_0F0F;
    // Four 4-bit values at bits 0, 16, 32, 48 -> bits 0, 4, 8, 12.
    let squeeze = |e: u64| {
        let e = (e | (e >> 12)) & 0x0000_00FF_0000_00FF;
        ((e | (e >> 24)) & 0xFFFF) as u32
    };
    squeeze(x & 0x000F_000F_000F_000F) | squeeze((x >> 8) & 0x000F_000F_000F_000F) << 16
}

/// The two high bits (bits 4..6) of eight 6-bit codes, placed as the Q6_K high word
/// expects for code word `wi` (0 or 1): code `k` at bit `(n >> 1) * 8 + ((n & 1) + 2 wi) * 2`
/// with `n = nibble_slot(k)`, i.e. bits 0, 16, 2, 18, 8, 24, 10, 26 (+ 4 wi).
#[inline]
fn q6_high_bits(codes: &[u8], wi: usize) -> u32 {
    let x = (u64::from_le_bytes(codes[..8].try_into().expect("8 bytes")) >> 4) & 0x0303_0303_0303_0303;
    // Four 2-bit values at bits 0, 16, 32, 48 -> bits 0, 2, 8, 10.
    let squeeze = |e: u64| {
        let e = (e | (e >> 14)) & 0x0000_000F_0000_000F;
        ((e | (e >> 24)) & 0xFFF) as u32
    };
    (squeeze(x & 0x0003_0003_0003_0003) | squeeze((x >> 8) & 0x0003_0003_0003_0003) << 16) << (4 * wi)
}

/// All 256 6-bit codes of a Q6_K block (`ql[128] qh[64] scales[16] d`), in column order:
/// the same values as [`iara_ckpt::q6k_code`] for every index, decoded in one pass.
fn q6k_codes(block: &[u8]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for half in 0..2 {
        let ql = &block[half * 64..half * 64 + 64];
        let qh = &block[128 + half * 32..128 + half * 32 + 32];
        let o = &mut out[half * 128..half * 128 + 128];
        for j in 0..32 {
            let h = qh[j];
            o[j] = (ql[j] & 15) | ((h & 3) << 4);
            o[j + 32] = (ql[j + 32] & 15) | (((h >> 2) & 3) << 4);
            o[j + 64] = (ql[j] >> 4) | (((h >> 4) & 3) << 4);
            o[j + 96] = (ql[j + 32] >> 4) | (((h >> 6) & 3) << 4);
        }
    }
    out
}

/// Fifth bits of one Q5_K code word: bit `sb` of the eight `qh` bytes of word `g`, each at
/// [`fifth_bit`]`(g, nibble_slot(k))`.
#[inline]
fn q5_high_bits(qh: &[u8], g: usize, sb: usize) -> u32 {
    let x = (u64::from_le_bytes(qh[g * 8..g * 8 + 8].try_into().expect("8 bytes")) >> sb) & 0x0101_0101_0101_0101;
    // Bit 8k of x -> bit k of the top byte: byte j of the constant is 2^(7-j), so byte 7
    // of the product is the sum of x_k 2^k; lower bytes sum distinct powers of two below
    // 2^8, so no carry reaches it.
    let bits = (x.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32;
    spread_fifth_bits(bits) << (2 * g)
}

/// Eight fifth bits (bit `k` of `bits` for code `k` of one word) at
/// [`fifth_bit`]`(0, nibble_slot(k))`: bits 0, 16, 1, 17, 8, 24, 9, 25.
#[inline]
fn spread_fifth_bits(bits: u32) -> u32 {
    const AT: [u32; 8] = [0, 16, 1, 17, 8, 24, 9, 25];
    let mut high = 0u32;
    for (k, at) in AT.iter().enumerate() {
        high |= ((bits >> k) & 1) << at;
    }
    high
}

/// Eight Q8_0 codes (signed bytes) as the two packed words of their group: each code
/// biased by +128 (`x ^ 0x80`), word 0 = codes 0, 4, 1, 5 and word 1 = codes 2, 6, 3, 7
/// (low byte first).
#[inline]
fn q8_words(b: &[u8]) -> [u32; 2] {
    let x = u64::from_le_bytes(b[..8].try_into().expect("8 bytes")) ^ 0x8080_8080_8080_8080;
    let (lo, hi) = (x as u32, (x >> 32) as u32);
    let byte = |v: u32, i: u32| (v >> (8 * i)) & 0xFF;
    [
        byte(lo, 0) | byte(hi, 0) << 8 | byte(lo, 1) << 16 | byte(hi, 1) << 24,
        byte(lo, 2) | byte(hi, 2) << 8 | byte(lo, 3) << 16 | byte(hi, 3) << 24,
    ]
}

/// Pack one row into its lane of a zeroed group buffer (viewed as u32 words).
fn pack_row(q: QType, row: &[u8], cols: usize, lane: usize, wave: usize, out: &mut [u32]) {
    let nsb = cols.div_ceil(256);
    let quads = q.quads();
    let stride = 4 * wave;
    let at = |s: usize, quad: usize, word: usize| (s * quads + quad) * stride + lane * 4 + word;
    let word = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    match q {
        QType::Q5K => {
            for (s, block) in row.chunks_exact(176).enumerate() {
                for w in 0..4 {
                    out[at(s, 0, w)] = word(block, w * 4);
                }
                let (qh, codes) = (&block[16..48], &block[48..]);
                for sb in 0..8 {
                    let shift = ((sb % 2) * 4) as u32;
                    let mut high = 0u32;
                    for (g, b) in codes[(sb / 2) * 32..(sb / 2) * 32 + 32].chunks_exact(8).enumerate() {
                        out[at(s, 1 + sb, g)] = nibble_word(b, shift);
                        high |= q5_high_bits(qh, g, sb);
                    }
                    out[at(s, 9 + sb / 4, sb % 4)] = high;
                }
            }
        }
        QType::Q5_0 => {
            for (b, block) in row.chunks_exact(22).enumerate() {
                let (s, b) = (b / 8, b % 8);
                let scale = u16::from_le_bytes([block[0], block[1]]) as u32;
                out[at(s, 0, b / 2)] |= scale << ((b & 1) * 16);
                let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                let c = &block[6..22];
                // Codes 0..16 are the low nibbles of c, codes 16..32 the high nibbles.
                out[at(s, 1 + b, 0)] = nibble_word(&c[0..8], 0);
                out[at(s, 1 + b, 1)] = nibble_word(&c[8..16], 0);
                out[at(s, 1 + b, 2)] = nibble_word(&c[0..8], 4);
                out[at(s, 1 + b, 3)] = nibble_word(&c[8..16], 4);
                let mut high = 0u32;
                for g in 0..4 {
                    high |= spread_fifth_bits((qh >> (8 * g)) & 0xFF) << (2 * g);
                }
                out[at(s, 9 + b / 4, b % 4)] = high;
            }
        }
        QType::Q4K => {
            for (s, block) in row.chunks_exact(144).enumerate() {
                for w in 0..4 {
                    out[at(s, 0, w)] = word(block, w * 4);
                }
                let codes = &block[16..];
                for sb in 0..8 {
                    let src = &codes[(sb / 2) * 32..(sb / 2) * 32 + 32];
                    let shift = ((sb % 2) * 4) as u32;
                    for (wi, b) in src.chunks_exact(8).enumerate() {
                        out[at(s, 1 + sb, wi)] = nibble_word(b, shift);
                    }
                }
            }
        }
        QType::Q6K => {
            let table = nsb * quads * stride; // word index of the f16 table
            for (s, block) in row.chunks_exact(210).enumerate() {
                for w in 0..4 {
                    out[at(s, 0, w)] = word(block, 192 + w * 4);
                }
                let codes = q6k_codes(block);
                for b16 in 0..16 {
                    let mut high = 0u32;
                    for wi in 0..2 {
                        let c8 = &codes[b16 * 16 + wi * 8..b16 * 16 + wi * 8 + 8];
                        let w = b16 * 2 + wi;
                        out[at(s, 1 + w / 4, w % 4)] = nibble_word(c8, 0);
                        high |= q6_high_bits(c8, wi);
                    }
                    out[at(s, 9 + b16 / 4, b16 % 4)] = high;
                }
                let d = u16::from_le_bytes([block[208], block[209]]) as u32;
                let i = s * wave + lane;
                out[table + i / 2] |= d << ((i & 1) * 16);
            }
        }
        QType::Q4_0 => {
            for (b, block) in row.chunks_exact(18).enumerate() {
                let (s, b) = (b / 8, b % 8);
                let scale = u16::from_le_bytes([block[0], block[1]]) as u32;
                out[at(s, 0, b / 2)] |= scale << ((b & 1) * 16);
                let c = &block[2..];
                for i in 0..32 {
                    let code = if i < 16 { c[i] & 15 } else { c[i - 16] >> 4 };
                    out[at(s, 1 + b, i / 8)] |= (code as u32) << (4 * nibble_slot(i % 8));
                }
            }
        }
        QType::Q8_0 => {
            for (b, block) in row.chunks_exact(34).enumerate() {
                let (s, b) = (b / 8, b % 8);
                let scale = u16::from_le_bytes([block[0], block[1]]) as u32;
                out[at(s, 0, b / 2)] |= scale << ((b & 1) * 16);
                for g in 0..4 {
                    let [w0, w1] = q8_words(&block[2 + 8 * g..10 + 8 * g]);
                    for (w, v) in [(2 * g, w0), (2 * g + 1, w1)] {
                        out[at(s, 1 + 2 * b + w / 4, w % 4)] = v;
                    }
                }
            }
        }
        QType::BF16 | QType::F16 => {
            for (w, b) in row.chunks_exact(4).enumerate() {
                let (s, w) = (w / 128, w % 128);
                out[at(s, w / 4, w % 4)] = word(b, 0);
            }
        }
    }
}

/// Pack a `[rows, cols]` matrix given as consecutive ggml-format rows.
///
/// Rows missing at the end of the last group are left as zero codes; the kernels
/// never emit them. Work is split over `threads` host threads.
pub fn pack_matrix(q: QType, raw: &[u8], rows: usize, cols: usize, wave: usize, threads: usize) -> Vec<u32> {
    let gw = q.group_bytes(cols, wave) / 4;
    let mut out = vec![0u32; gw * rows.div_ceil(wave)];
    pack_groups(q, raw, |r| r, rows, cols, wave, 0, threads, &mut out);
    out
}

/// Pack the groups `first..first + out.len() / group words` of a `[rows, cols]` matrix
/// into `out` (overwritten). Packed row `r` is source row `source_row(r)` of `raw`
/// (ggml-format rows), so a row permutation costs no copy. Lets a loader stream a
/// matrix through a small buffer.
#[allow(clippy::too_many_arguments)]
pub fn pack_groups(
    q: QType,
    raw: &[u8],
    source_row: impl Fn(usize) -> usize + Sync,
    rows: usize,
    cols: usize,
    wave: usize,
    first: usize,
    threads: usize,
    out: &mut [u32],
) {
    let g = q.ggml();
    assert_eq!(cols % q.col_multiple(), 0, "{q:?} needs cols to be a multiple of {}", q.col_multiple());
    let row_bytes = cols / g.block_size() * g.type_size();
    assert!(raw.len() >= rows * row_bytes, "matrix data too short");
    let gw = q.group_bytes(cols, wave) / 4;
    assert!(out.len().is_multiple_of(gw) && first * wave + out.len() / gw * wave < rows + wave, "group range out of the matrix");
    out.fill(0);
    let groups = out.len() / gw;
    let per = groups.div_ceil(threads.max(1)).max(1);
    let source_row = &source_row;
    std::thread::scope(|scope| {
        for (t, chunk) in out.chunks_mut(per * gw).enumerate() {
            scope.spawn(move || {
                for (i, group) in chunk.chunks_exact_mut(gw).enumerate() {
                    for lane in 0..wave {
                        let r = (first + t * per + i) * wave + lane;
                        if r < rows {
                            let s = source_row(r);
                            assert!(s < rows, "source row {s} out of range");
                            pack_row(q, &raw[s * row_bytes..(s + 1) * row_bytes], cols, lane, wave, group);
                        }
                    }
                }
            });
        }
    });
}

/// Quantise rows of f32 to ggml-format bytes (Q8_0, Q4_0 or BF16), on `threads` threads.
pub fn quantize_parallel(q: QType, data: &[f32], threads: usize) -> Vec<u8> {
    let per = data.len().div_ceil(threads.max(1)).next_multiple_of(256).max(256);
    let parts: Vec<Vec<u8>> = std::thread::scope(|s| {
        let jobs: Vec<_> = data.chunks(per).map(|c| s.spawn(move || quantize_rows(q, c))).collect();
        jobs.into_iter().map(|j| j.join().expect("quantiser thread")).collect()
    });
    parts.concat()
}

/// Single-threaded [`quantize_parallel`].
pub fn quantize_rows(q: QType, data: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    match q {
        QType::Q8_0 => {
            for b in data.chunks_exact(32) {
                let amax = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let scale = amax / 127.0;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
                out.extend(b.iter().map(|v| (v * inv).round() as i8 as u8));
            }
        }
        QType::Q4_0 => {
            for b in data.chunks_exact(32) {
                // ggml convention: the value of largest magnitude maps to code 0 (-8).
                let peak = b.iter().fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
                let scale = peak / -8.0;
                let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
                let code = |v: f32| ((v * inv + 8.5) as i32).clamp(0, 15) as u8;
                out.extend((0..16).map(|i| code(b[i]) | (code(b[i + 16]) << 4)));
            }
        }
        QType::Q5_0 => {
            for b in data.chunks_exact(32) {
                // ggml `quantize_row_q5_0_ref`: the value of largest magnitude maps to code 0.
                let peak = b.iter().fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
                let scale = peak / -16.0;
                let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
                let code = |v: f32| ((v * inv + 16.5) as i32).clamp(0, 31) as u32;
                let mut qh = 0u32;
                let mut qs = [0u8; 16];
                for j in 0..16 {
                    let (lo, hi) = (code(b[j]), code(b[j + 16]));
                    qs[j] = (lo & 15) as u8 | (((hi & 15) as u8) << 4);
                    qh |= ((lo >> 4) << j) | ((hi >> 4) << (j + 16));
                }
                out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
                out.extend_from_slice(&qh.to_le_bytes());
                out.extend_from_slice(&qs);
            }
        }
        QType::Q5K => {
            for sb in data.chunks_exact(256) {
                out.extend_from_slice(&quantize_q5k_block(sb));
            }
        }
        QType::BF16 => {
            for v in data {
                out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        _ => panic!("quantize_rows: {q:?} is not a supported target"),
    }
    out
}

/// Quantise 256 values to one Q5_K block (176 bytes).
///
/// Per 32-value sub-block: offset `m = max(0, -min)`, step `(max + m) / 31`; the eight
/// steps and offsets are coded with 6 bits against the super-block `d` and `dmin`, and
/// every value is then rounded against its decoded step and offset. Simpler than ggml's
/// iterative `make_qkx2_quants`; its error is compared with ggml's in the tests.
pub fn quantize_q5k_block(x: &[f32]) -> [u8; 176] {
    let mut step = [0f32; 8];
    let mut off = [0f32; 8];
    for (i, sub) in x.chunks_exact(32).enumerate() {
        let lo = sub.iter().fold(f32::INFINITY, |a, &v| a.min(v)).min(0.0);
        let hi = sub.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v)).max(0.0);
        off[i] = -lo;
        step[i] = (hi - lo) / 31.0;
    }
    let d = f32_to_f16(step.iter().fold(0.0f32, |a, &v| a.max(v)) / 63.0);
    let dmin = f32_to_f16(off.iter().fold(0.0f32, |a, &v| a.max(v)) / 63.0);
    let (df, mf) = (iara_ckpt::f16_to_f32(d), iara_ckpt::f16_to_f32(dmin));
    let code6 = |v: f32, unit: f32| if unit > 0.0 { (v / unit).round().clamp(0.0, 63.0) as u8 } else { 0 };
    let sc: Vec<u8> = step.iter().map(|&s| code6(s, df)).collect();
    let mn: Vec<u8> = off.iter().map(|&m| code6(m, mf)).collect();
    let mut b = [0u8; 176];
    b[0..2].copy_from_slice(&d.to_le_bytes());
    b[2..4].copy_from_slice(&dmin.to_le_bytes());
    // Inverse of `q4k_scales_mins`.
    for i in 0..4 {
        b[4 + i] = sc[i] | ((sc[4 + i] >> 4) << 6);
        b[8 + i] = mn[i] | ((mn[4 + i] >> 4) << 6);
        b[12 + i] = (sc[4 + i] & 15) | ((mn[4 + i] & 15) << 4);
    }
    for (i, sub) in x.chunks_exact(32).enumerate() {
        let (s, m) = (df * sc[i] as f32, mf * mn[i] as f32);
        for (l, &v) in sub.iter().enumerate() {
            let q = if s > 0.0 { ((v + m) / s).round().clamp(0.0, 31.0) as u8 } else { 0 };
            let byte = &mut b[48 + (i / 2) * 32 + l];
            *byte |= (q & 15) << ((i % 2) * 4);
            b[16 + l] |= (q >> 4) << i;
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use iara_ckpt::q6k_code;

    /// The per-nibble packing of Q4_K, Q5_K and Q6_K as it was before the word-level
    /// version (kept as the reference: the device bytes must not change).
    fn pack_row_reference(q: QType, row: &[u8], cols: usize, lane: usize, wave: usize, out: &mut [u32]) {
        let nsb = cols.div_ceil(256);
        let quads = q.quads();
        let stride = 4 * wave;
        let at = |s: usize, quad: usize, word: usize| (s * quads + quad) * stride + lane * 4 + word;
        let word = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        match q {
            QType::Q5K => {
                for (s, block) in row.chunks_exact(176).enumerate() {
                    for w in 0..4 {
                        out[at(s, 0, w)] = word(block, w * 4);
                    }
                    let (qh, codes) = (&block[16..48], &block[48..]);
                    for sb in 0..8 {
                        let shift = (sb % 2) * 4;
                        let mut high = 0u32;
                        for (g, b) in codes[(sb / 2) * 32..(sb / 2) * 32 + 32].chunks_exact(8).enumerate() {
                            let mut v = 0u32;
                            for (k, &byte) in b.iter().enumerate() {
                                let n = nibble_slot(k);
                                v |= (((byte >> shift) & 15) as u32) << (4 * n);
                                high |= (((qh[g * 8 + k] >> sb) & 1) as u32) << fifth_bit(g, n);
                            }
                            out[at(s, 1 + sb, g)] = v;
                        }
                        out[at(s, 9 + sb / 4, sb % 4)] = high;
                    }
                }
            }
            QType::Q4K => {
                for (s, block) in row.chunks_exact(144).enumerate() {
                    for w in 0..4 {
                        out[at(s, 0, w)] = word(block, w * 4);
                    }
                    let codes = &block[16..];
                    for sb in 0..8 {
                        let src = &codes[(sb / 2) * 32..(sb / 2) * 32 + 32];
                        let shift = (sb % 2) * 4;
                        for (wi, b) in src.chunks_exact(8).enumerate() {
                            let mut v = 0u32;
                            for (k, &byte) in b.iter().enumerate() {
                                v |= (((byte >> shift) & 15) as u32) << (4 * nibble_slot(k));
                            }
                            out[at(s, 1 + sb, wi)] = v;
                        }
                    }
                }
            }
            QType::Q6K => {
                let table = nsb * quads * stride;
                for (s, block) in row.chunks_exact(210).enumerate() {
                    for w in 0..4 {
                        out[at(s, 0, w)] = word(block, 192 + w * 4);
                    }
                    for b16 in 0..16 {
                        let mut high = 0u32;
                        for wi in 0..2 {
                            let mut v = 0u32;
                            for k in 0..8 {
                                let code = q6k_code(block, b16 * 16 + wi * 8 + k) as u32;
                                let n = nibble_slot(k);
                                v |= (code & 15) << (4 * n);
                                high |= (code >> 4) << ((n >> 1) * 8 + ((n & 1) + 2 * wi) * 2);
                            }
                            let w = b16 * 2 + wi;
                            out[at(s, 1 + w / 4, w % 4)] = v;
                        }
                        out[at(s, 9 + b16 / 4, b16 % 4)] = high;
                    }
                    let d = u16::from_le_bytes([block[208], block[209]]) as u32;
                    let i = s * wave + lane;
                    out[table + i / 2] |= d << ((i & 1) * 16);
                }
            }
            QType::Q5_0 => {
                for (b, block) in row.chunks_exact(22).enumerate() {
                    let (s, b) = (b / 8, b % 8);
                    let scale = u16::from_le_bytes([block[0], block[1]]) as u32;
                    out[at(s, 0, b / 2)] |= scale << ((b & 1) * 16);
                    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                    let c = &block[6..];
                    let mut high = 0u32;
                    for i in 0..32 {
                        let code = if i < 16 { c[i] & 15 } else { c[i - 16] >> 4 };
                        let n = nibble_slot(i % 8);
                        out[at(s, 1 + b, i / 8)] |= (code as u32) << (4 * n);
                        high |= ((qh >> i) & 1) << fifth_bit(i / 8, n);
                    }
                    out[at(s, 9 + b / 4, b % 4)] = high;
                }
            }
            QType::Q8_0 => {
                for (b, block) in row.chunks_exact(34).enumerate() {
                    let (s, b) = (b / 8, b % 8);
                    let scale = u16::from_le_bytes([block[0], block[1]]) as u32;
                    out[at(s, 0, b / 2)] |= scale << ((b & 1) * 16);
                    for i in 0..32 {
                        let code = (block[2 + i] as i8 as i32 + 128) as u32;
                        let k = i % 8;
                        let w = (i / 8) * 2 + ((k >> 1) & 1);
                        let byte = (k & 1) * 2 + (k >> 2);
                        out[at(s, 1 + 2 * b + w / 4, w % 4)] |= code << (8 * byte);
                    }
                }
            }
            _ => unreachable!("reference covers the formats with a word-level path only"),
        }
    }

    fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u8
            })
            .collect()
    }

    /// The word-level packing gives the same words as the per-nibble reference, for
    /// every K-quant, both wave sizes, several widths and every lane of a group (random
    /// bytes: every bit pattern of codes, scales and high bits occurs).
    #[test]
    fn word_packing_equals_the_reference() {
        for q in [QType::Q4K, QType::Q5K, QType::Q6K, QType::Q5_0, QType::Q8_0] {
            let (block, per) = (q.ggml().type_size(), q.ggml().block_size());
            for wave in [32, 64] {
                // 96 and 896 (the 0.5B's d_model): a partial last 256-column super-block,
                // only for the 32-column formats.
                let widths: &[usize] = if q.col_multiple() == 32 { &[96, 256, 512, 896, 2560] } else { &[256, 512, 2560] };
                for &cols in widths {
                    let rows = wave + 3;
                    let row_bytes = cols / per * block;
                    let raw = random_bytes(rows * row_bytes, (cols + wave) as u64 * 31 + q as u64);
                    let gw = q.group_bytes(cols, wave) / 4;
                    let mut fast = vec![0u32; gw];
                    let mut slow = vec![0u32; gw];
                    for lane in 0..wave {
                        let r = &raw[lane * row_bytes..(lane + 1) * row_bytes];
                        pack_row(q, r, cols, lane, wave, &mut fast);
                        pack_row_reference(q, r, cols, lane, wave, &mut slow);
                    }
                    assert_eq!(fast, slow, "{q:?} wave {wave} cols {cols}");
                    // And through the threaded entry point (two groups, last one partial).
                    let a = pack_matrix(q, &raw, rows, cols, wave, 3);
                    let mut b = vec![0u32; a.len()];
                    for (g, grp) in b.chunks_exact_mut(gw).enumerate() {
                        for lane in 0..wave {
                            let r = g * wave + lane;
                            if r < rows {
                                pack_row_reference(q, &raw[r * row_bytes..(r + 1) * row_bytes], cols, lane, wave, grp);
                            }
                        }
                    }
                    assert_eq!(a, b, "{q:?} wave {wave} cols {cols} pack_matrix");
                    // Rows taken out of order (the loader permutes rows of some matrices).
                    let perm = |r: usize| (r * 7 + 3) % rows;
                    let mut c = vec![0u32; rows.div_ceil(wave) * gw];
                    pack_groups(q, &raw, perm, rows, cols, wave, 0, 2, &mut c);
                    let mut d = vec![0u32; c.len()];
                    for (g, grp) in d.chunks_exact_mut(gw).enumerate() {
                        for lane in 0..wave {
                            let r = g * wave + lane;
                            if r < rows {
                                let s = perm(r);
                                pack_row_reference(q, &raw[s * row_bytes..(s + 1) * row_bytes], cols, lane, wave, grp);
                            }
                        }
                    }
                    assert_eq!(c, d, "{q:?} wave {wave} cols {cols} permuted rows");
                }
            }
        }
    }

    #[test]
    fn fifth_bit_table_matches_the_formula() {
        for k in 0..8 {
            assert_eq!(spread_fifth_bits(1 << k), 1 << fifth_bit(0, nibble_slot(k)), "code {k}");
            for g in 0..4 {
                assert_eq!(spread_fifth_bits(1 << k) << (2 * g), 1 << fifth_bit(g, nibble_slot(k)));
            }
        }
    }

    #[test]
    fn q6k_codes_equal_q6k_code() {
        for seed in 1..20u64 {
            let b = random_bytes(210, seed);
            let all = q6k_codes(&b);
            for (i, c) in all.iter().enumerate() {
                assert_eq!(*c, q6k_code(&b, i), "index {i}");
            }
        }
    }

    #[test]
    fn packed_sizes() {
        // Qwen3-4B attn_q: 4096 x 2560 Q4_K is 4096 * 10 * 144 bytes.
        assert_eq!(QType::Q4K.packed_bytes(4096, 2560, 32), 4096 * 10 * 144);
        assert_eq!(QType::Q6K.packed_bytes(2560, 9728, 32), 2560 * 38 * 210);
        assert_eq!(QType::Q8_0.packed_bytes(33, 896, 32), 64 * 4 * 17 * 16);
    }

    /// Host mirror of `pack_elem` in `qinfer.h`: element (r, c) of a packed matrix.
    fn packed_elem(q: QType, packed: &[u32], cols: usize, wave: usize, r: usize, c: usize) -> f32 {
        let f16 = |v: u32| iara_ckpt::f16_to_f32((v & 0xFFFF) as u16);
        let gw = q.group_bytes(cols, wave) / 4;
        let g = &packed[(r / wave) * gw..(r / wave + 1) * gw];
        let lane = r % wave;
        let (s, i) = (c >> 8, c & 255);
        let nsb = cols.div_ceil(256);
        let stride = 4 * wave;
        let p = |quad: usize, w: usize| g[(s * q.quads() + quad) * stride + lane * 4 + w];
        let (word, k) = (i >> 3, i & 7);
        let n = nibble_slot(k);
        match q {
            QType::Q4K | QType::Q4_0 | QType::Q6K | QType::Q5K | QType::Q5_0 => {
                let mut lo = (p(1 + (word >> 2), word & 3) >> (4 * n)) & 15;
                let b = i >> 5;
                if matches!(q, QType::Q5K | QType::Q5_0) {
                    lo |= ((p(9 + (b >> 2), b & 3) >> fifth_bit(word & 3, n)) & 1) << 4;
                }
                match q {
                    QType::Q4_0 | QType::Q5_0 => {
                        let zero = if q == QType::Q5_0 { 16.0 } else { 8.0 };
                        f16(p(0, b >> 1) >> ((b & 1) * 16)) * (lo as f32 - zero)
                    }
                    QType::Q4K | QType::Q5K => {
                        let h = [p(0, 0), p(0, 1), p(0, 2), p(0, 3)];
                        let mut bytes = [0u8; 12];
                        for (j, w) in h[1..].iter().enumerate() {
                            bytes[j * 4..j * 4 + 4].copy_from_slice(&w.to_le_bytes());
                        }
                        let (ls, lm) = iara_ckpt::q4k_scales_mins(&bytes);
                        f16(h[0]) * ls[b] as f32 * lo as f32 - f16(h[0] >> 16) * lm[b] as f32
                    }
                    _ => {
                        let b16 = i >> 4;
                        let h = p(9 + (b16 >> 2), b16 & 3);
                        let fld = (n >> 1) * 8 + ((n & 1) + 2 * (word & 1)) * 2;
                        let code = lo | (((h >> fld) & 3) << 4);
                        let sc = (p(0, b16 >> 2) >> (8 * (b16 & 3))) as u8 as i8;
                        let dt = nsb * q.quads() * stride + (s * wave + lane) / 2;
                        let d = f16(g[dt] >> (((s * wave + lane) & 1) * 16));
                        d * sc as f32 * (code as f32 - 32.0)
                    }
                }
            }
            QType::Q8_0 => {
                let b = i >> 5;
                let e = i & 7;
                let half = (e >> 1) & 1;
                let byte = (e & 1) * 2 + (e >> 2);
                let wi = (i >> 3) * 2 + half;
                let v = p(1 + (wi >> 2), wi & 3);
                f16(p(0, b >> 1) >> ((b & 1) * 16)) * (((v >> (8 * byte)) & 255) as f32 - 128.0)
            }
            QType::BF16 | QType::F16 => {
                let v = p(i >> 3, (i & 7) >> 1) >> ((i & 1) * 16);
                if q == QType::BF16 { f32::from_bits((v & 0xFFFF) << 16) } else { f16(v) }
            }
        }
    }

    /// Deterministic bytes.
    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect()
    }

    #[test]
    fn packed_layout_matches_dequantization() {
        let half = |v: f32| iara_ckpt::f32_to_f16(v).to_le_bytes();
        for (q, rows, cols) in [
            (QType::Q4K, 37, 512), (QType::Q5K, 37, 512), (QType::Q6K, 37, 512), (QType::Q4_0, 37, 896),
            (QType::Q5_0, 37, 896), (QType::Q8_0, 37, 896), (QType::BF16, 5, 320), (QType::F16, 5, 320),
        ] {
            let g = q.ggml();
            let mut raw = bytes(rows * cols / g.block_size() * g.type_size(), q as u64 + 3);
            for b in raw.chunks_exact_mut(g.type_size()) {
                match q {
                    QType::Q4K | QType::Q5K => {
                        b[0..2].copy_from_slice(&half(0.02));
                        b[2..4].copy_from_slice(&half(0.3));
                    }
                    QType::Q6K => b[208..210].copy_from_slice(&half(0.01)),
                    QType::Q4_0 | QType::Q5_0 | QType::Q8_0 => b[0..2].copy_from_slice(&half(0.07)),
                    QType::F16 => b.copy_from_slice(&half(f32::from(b[0]) / 64.0 - 2.0)),
                    QType::BF16 => b[1] &= 0x3F,
                }
            }
            let want = iara_ckpt::dequantize_to_f32(&raw, g, rows * cols).unwrap();
            for wave in [32, 64] {
                let packed = pack_matrix(q, &raw, rows, cols, wave, 3);
                assert_eq!(packed.len() * 4, q.packed_bytes(rows, cols, wave));
                for r in 0..rows {
                    for c in 0..cols {
                        let got = packed_elem(q, &packed, cols, wave, r, c);
                        let w = want[r * cols + c];
                        assert!((got - w).abs() <= 1e-6 * w.abs().max(1e-3), "{q:?} wave {wave} ({r},{c}): {got} vs {w}");
                    }
                }
            }
        }
    }

    #[test]
    fn packing_in_pieces_matches_whole() {
        let (rows, cols, wave) = (100, 512, 32);
        let raw = bytes(rows * cols / 256 * 176, 5);
        let whole = pack_matrix(QType::Q5K, &raw, rows, cols, wave, 3);
        let gw = QType::Q5K.group_bytes(cols, wave) / 4;
        let mut pieces = Vec::new();
        let mut buf = vec![0u32; 2 * gw];
        for first in (0..rows.div_ceil(wave)).step_by(2) {
            let n = (rows.div_ceil(wave) - first).min(2);
            pack_groups(QType::Q5K, &raw, |r| r, rows, cols, wave, first, 2, &mut buf[..n * gw]);
            pieces.extend_from_slice(&buf[..n * gw]);
        }
        assert_eq!(pieces, whole);
        // A row permutation equals packing the permuted copy.
        let perm = |r: usize| (r * 7 + 3) % rows;
        let row_bytes = cols / 256 * 176;
        let copy: Vec<u8> = (0..rows).flat_map(|r| raw[perm(r) * row_bytes..(perm(r) + 1) * row_bytes].to_vec()).collect();
        let mut permuted = vec![0u32; whole.len()];
        pack_groups(QType::Q5K, &raw, perm, rows, cols, wave, 0, 4, &mut permuted);
        assert_eq!(permuted, pack_matrix(QType::Q5K, &copy, rows, cols, wave, 1));
    }

    #[test]
    fn nibble_slots_are_a_permutation() {
        let mut seen: Vec<usize> = (0..8).map(nibble_slot).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn parallel_quantiser_matches_serial() {
        let data: Vec<f32> = (0..32 * 37).map(|i| (i as f32 * 0.11).cos()).collect();
        for q in [QType::Q4_0, QType::Q8_0, QType::BF16] {
            assert_eq!(quantize_parallel(q, &data, 5), quantize_rows(q, &data));
        }
    }

    #[test]
    fn q5_quantisers_round_trip() {
        let data: Vec<f32> = (0..512).map(|i| (i as f32 * 0.37).sin() * (1.0 + (i % 7) as f32)).collect();
        for q in [QType::Q5_0, QType::Q5K] {
            let raw = quantize_rows(q, &data);
            assert_eq!(raw.len(), 512 / q.ggml().block_size() * q.ggml().type_size());
            let back = iara_ckpt::dequantize_to_f32(&raw, q.ggml(), 512).unwrap();
            for (blk, (a, b)) in data.chunks(32).zip(back.chunks(32)) .enumerate() {
                let range = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for (x, y) in a.iter().zip(b) {
                    // Half a step of a 5-bit code over the block range, plus f16 scale error.
                    assert!((x - y).abs() <= range / 15.0 + 1e-3, "{q:?} block {blk}: {x} vs {y}");
                }
            }
        }
    }

    #[test]
    fn q4_0_quantiser_round_trips() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
        let raw = quantize_rows(QType::Q4_0, &data);
        let back = iara_ckpt::dequantize_to_f32(&raw, GgmlType::Q4_0, 64).unwrap();
        for (a, b) in data.iter().zip(&back) {
            assert!((a - b).abs() <= 1.0 / 8.0 + 1e-3, "{a} vs {b}");
        }
    }
}
