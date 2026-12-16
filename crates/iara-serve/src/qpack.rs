//! Repacking of ggml-format weight matrices into the wave-interleaved layout
//! read by `kernels/qinfer.hip`.
//!
//! The codes are copied bit-exactly: nothing is dequantised to f32 on the way.
//! See the header of `qinfer.hip` for the layout.

use iara_ckpt::{GgmlType, f32_to_f16, q6k_code};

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
    /// Raw bfloat16.
    BF16 = 4,
    /// Raw IEEE half.
    F16 = 5,
}

impl QType {
    /// Kernel encoding for a ggml tensor type, if the kernels support it.
    pub fn from_ggml(t: GgmlType) -> Option<Self> {
        Some(match t {
            GgmlType::Q4K => Self::Q4K,
            GgmlType::Q6K => Self::Q6K,
            GgmlType::Q4_0 => Self::Q4_0,
            GgmlType::Q8_0 => Self::Q8_0,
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
            Self::BF16 | Self::F16 => 32,
        }
    }

    /// The number of columns must be a multiple of this.
    pub fn col_multiple(self) -> usize {
        match self {
            Self::Q4K | Self::Q6K => 256,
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

/// Pack one row into its lane of a zeroed group buffer (viewed as u32 words).
fn pack_row(q: QType, row: &[u8], cols: usize, lane: usize, wave: usize, out: &mut [u32]) {
    let nsb = cols.div_ceil(256);
    let quads = q.quads();
    let stride = 4 * wave;
    let at = |s: usize, quad: usize, word: usize| (s * quads + quad) * stride + lane * 4 + word;
    let word = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    match q {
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
            let table = nsb * quads * stride; // word index of the f16 table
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
                for i in 0..32 {
                    let code = (block[2 + i] as i8 as i32 + 128) as u32;
                    let k = i % 8;
                    let w = (i / 8) * 2 + ((k >> 1) & 1);
                    let byte = (k & 1) * 2 + (k >> 2);
                    out[at(s, 1 + 2 * b + w / 4, w % 4)] |= code << (8 * byte);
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
    let g = q.ggml();
    assert_eq!(cols % q.col_multiple(), 0, "{q:?} needs cols to be a multiple of {}", q.col_multiple());
    let row_bytes = cols / g.block_size() * g.type_size();
    assert!(raw.len() >= rows * row_bytes, "matrix data too short");
    let gw = q.group_bytes(cols, wave) / 4;
    let groups = rows.div_ceil(wave);
    let mut out = vec![0u32; gw * groups];
    let per = groups.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for (t, chunk) in out.chunks_mut(per * gw).enumerate() {
            scope.spawn(move || {
                for (i, group) in chunk.chunks_exact_mut(gw).enumerate() {
                    for lane in 0..wave {
                        let r = (t * per + i) * wave + lane;
                        if r < rows {
                            pack_row(q, &raw[r * row_bytes..(r + 1) * row_bytes], cols, lane, wave, group);
                        }
                    }
                }
            });
        }
    });
    out
}

/// Quantise rows of f32 to ggml-format bytes (Q8_0, Q4_0 or BF16), on `threads` threads.
pub fn quantize_parallel(q: QType, data: &[f32], threads: usize) -> Vec<u8> {
    let per = data.len().div_ceil(threads.max(1)).next_multiple_of(32).max(32);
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
        QType::BF16 => {
            for v in data {
                out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        _ => panic!("quantize_rows: {q:?} is not a supported target"),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_sizes() {
        // Qwen3-4B attn_q: 4096 x 2560 Q4_K is 4096 * 10 * 144 bytes.
        assert_eq!(QType::Q4K.packed_bytes(4096, 2560, 32), 4096 * 10 * 144);
        assert_eq!(QType::Q6K.packed_bytes(2560, 9728, 32), 2560 * 38 * 210);
        assert_eq!(QType::Q8_0.packed_bytes(33, 896, 32), 64 * 4 * 17 * 16);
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
    fn q4_0_quantiser_round_trips() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
        let raw = quantize_rows(QType::Q4_0, &data);
        let back = iara_ckpt::dequantize_to_f32(&raw, GgmlType::Q4_0, 64).unwrap();
        for (a, b) in data.iter().zip(&back) {
            assert!((a - b).abs() <= 1.0 / 8.0 + 1e-3, "{a} vs {b}");
        }
    }
}
