//! Int8 activations of the batched prompt path (`qb_input8` and `qb_mul8_*` in
//! `kernels/qinfer.hip`): a host mirror of the quantiser and of the buffer layout.
//!
//! Per token and block of 32 columns the input is stored as int8 codes with one step
//! `dx = max |v| / 127` (llama.cpp's `q8_1`), so a word of four weight codes times a word of
//! four input codes is one `v_dot4`. Layout for `T` tokens, `Tp` = `T` rounded up to
//! [`TOKEN_TILE`], `B = cols / 32`:
//!
//! - `xb` bytes `[0, cols Tp)`: codes `[B][Tp][32]`, column `c` of a block at
//!   [`byte_of_column`]`(c)` (the order of the packed weight words);
//! - `xb`, then f32 `[B][Tp]`: `dx`;
//! - `xb`, then f32 `[B][Tp]`: `dx * (sum of the block's codes)`;
//! - `xs`, i32 `[cols / 16][Tp]`: sum of the codes over 16 columns.

/// Tokens per tile of the batched kernels (`QB_TW`).
pub const TOKEN_TILE: usize = 16;

/// Bytes of a 32-column block of one token.
const BLOCK: usize = 32;

/// Byte of column `c` (0..32) inside its block: word `2 g` holds the columns
/// `{0, 4, 1, 5}` of the g-th group of 8, word `2 g + 1` the columns `{2, 6, 3, 7}`.
pub fn byte_of_column(c: usize) -> usize {
    let (g, e) = (c / 8, c % 8);
    (2 * g + ((e >> 1) & 1)) * 4 + (e & 1) * 2 + (e >> 2)
}

/// Whether a matrix input of `cols` columns can be quantised to int8 blocks.
pub fn supports_cols(cols: usize) -> bool {
    cols > 0 && cols % BLOCK == 0
}

/// Bytes of `xb` used by `qb_input8` for `cols` columns and `t` tokens.
pub fn xb_bytes(cols: usize, t: usize) -> usize {
    let tp = t.next_multiple_of(TOKEN_TILE);
    cols * tp + 2 * (cols / BLOCK) * tp * 4
}

/// Bytes of `xs` used by `qb_input8`.
pub fn xs_bytes(cols: usize, t: usize) -> usize {
    cols / 16 * t.next_multiple_of(TOKEN_TILE) * 4
}

/// Quantised input of `t` tokens, in the device layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Input8 {
    /// Columns per token.
    pub cols: usize,
    /// Tokens rounded up to [`TOKEN_TILE`].
    pub tp: usize,
    /// Codes, `[B][Tp][32]`, device byte order.
    pub codes: Vec<i8>,
    /// Steps, `[B][Tp]`.
    pub dx: Vec<f32>,
    /// `dx` times the sum of the block's codes, `[B][Tp]`.
    pub sum32: Vec<f32>,
    /// Sums of the codes over 16 columns, `[cols / 16][Tp]`.
    pub qsum16: Vec<i32>,
}

impl Input8 {
    /// Quantise `x` (`t` rows of `cols`) exactly as `qb_input8` does in mode 2 (copy).
    pub fn quantize(x: &[f32], cols: usize, t: usize) -> Self {
        assert!(supports_cols(cols), "cols {cols} is not a multiple of {BLOCK}");
        assert_eq!(x.len(), cols * t);
        let tp = t.next_multiple_of(TOKEN_TILE);
        let nb = cols / BLOCK;
        let mut me = Self {
            cols,
            tp,
            codes: vec![0; cols * tp],
            dx: vec![0.0; nb * tp],
            sum32: vec![0.0; nb * tp],
            qsum16: vec![0; cols / 16 * tp],
        };
        for (ti, row) in x.chunks_exact(cols).enumerate() {
            for (b, v) in row.chunks_exact(BLOCK).enumerate() {
                let amax = v.iter().fold(0.0f32, |m, a| m.max(a.abs()));
                let dx = amax / 127.0;
                let mut sum = [0i32; 2];
                for (c, &a) in v.iter().enumerate() {
                    let q = if amax > 0.0 { (a / dx).round() as i32 } else { 0 }.clamp(-127, 127);
                    me.codes[(b * tp + ti) * BLOCK + byte_of_column(c)] = q as i8;
                    sum[c / 16] += q;
                }
                me.dx[b * tp + ti] = dx;
                me.sum32[b * tp + ti] = dx * (sum[0] + sum[1]) as f32;
                me.qsum16[(2 * b) * tp + ti] = sum[0];
                me.qsum16[(2 * b + 1) * tp + ti] = sum[1];
            }
        }
        me
    }

    /// Read the buffers written by `qb_input8` (`xb` at least [`xb_bytes`], `xs` at least
    /// [`xs_bytes`] long).
    pub fn from_device(xb: &[u8], xs: &[i32], cols: usize, t: usize) -> Self {
        assert!(supports_cols(cols));
        let tp = t.next_multiple_of(TOKEN_TILE);
        let nb = cols / BLOCK;
        assert!(xb.len() >= xb_bytes(cols, t) && xs.len() * 4 >= xs_bytes(cols, t));
        let f = |o: usize| -> Vec<f32> {
            xb[o..o + nb * tp * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        };
        Self {
            cols,
            tp,
            codes: xb[..cols * tp].iter().map(|b| *b as i8).collect(),
            dx: f(cols * tp),
            sum32: f(cols * tp + nb * tp * 4),
            qsum16: xs[..cols / 16 * tp].to_vec(),
        }
    }

    /// Code of column `c` of token `t`.
    pub fn code(&self, t: usize, c: usize) -> i8 {
        self.codes[((c / BLOCK) * self.tp + t) * BLOCK + byte_of_column(c % BLOCK)]
    }

    /// Step of the block holding column `c` of token `t`.
    pub fn step(&self, t: usize, c: usize) -> f32 {
        self.dx[(c / BLOCK) * self.tp + t]
    }

    /// Dequantised value of column `c` of token `t`, in f64.
    pub fn value(&self, t: usize, c: usize) -> f64 {
        self.step(t, c) as f64 * self.code(t, c) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qpack::{QType, pack_matrix};

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn byte_order_is_a_permutation() {
        let mut seen = [false; 32];
        for c in 0..32 {
            assert!(!seen[byte_of_column(c)]);
            seen[byte_of_column(c)] = true;
        }
        // The documented examples: word 0 = {0, 4, 1, 5}, word 1 = {2, 6, 3, 7}.
        let word0: Vec<usize> = (0..4).map(|k| (0..32).find(|&c| byte_of_column(c) == k).unwrap()).collect();
        let word1: Vec<usize> = (4..8).map(|k| (0..32).find(|&c| byte_of_column(c) == k).unwrap()).collect();
        assert_eq!(word0, [0, 4, 1, 5]);
        assert_eq!(word1, [2, 6, 3, 7]);
    }

    /// Lane 0 of a packed matrix, word `w` (0..4) of quad `quad` of super-block `s`.
    fn packed_word(p: &[u32], q: QType, wave: usize, s: usize, quad: usize, w: usize) -> u32 {
        let quads = q.group_bytes(256, wave) / (16 * wave);
        p[(s * quads + quad) * 4 * wave + w]
    }

    /// The input words line up with the packed weight words the int8 kernels pair them
    /// with: Q8_0 quad `1 + 2 b + j / 4` word `j % 4` (signed by xor 0x80) and Q4_0
    /// quad `1 + b` word `g`, low nibbles for input word `2 g`, high nibbles for `2 g + 1`.
    #[test]
    fn input_words_match_weight_words() {
        let (wave, cols) = (32usize, 256usize);
        // Q8_0, row 0: code of column c = c - 16 within each block; other rows zero.
        let mut raw = vec![0u8; wave * cols / 32 * 34];
        for b in 0..cols / 32 {
            let blk = &mut raw[b * 34..(b + 1) * 34];
            blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for c in 0..32 {
                blk[2 + c] = (c as i32 - 16) as i8 as u8;
            }
        }
        let p = pack_matrix(QType::Q8_0, &raw, wave, cols, wave, 1);
        // Input with the same codes: column c of a block -> c - 16.
        let inp = Input8 {
            cols,
            tp: TOKEN_TILE,
            codes: {
                let mut v = vec![0i8; cols * TOKEN_TILE];
                for b in 0..cols / 32 {
                    for c in 0..32 {
                        v[(b * TOKEN_TILE) * 32 + byte_of_column(c)] = (c as i32 - 16) as i8;
                    }
                }
                v
            },
            dx: vec![1.0; cols / 32 * TOKEN_TILE],
            sum32: vec![0.0; cols / 32 * TOKEN_TILE],
            qsum16: vec![0; cols / 16 * TOKEN_TILE],
        };
        for b in 0..cols / 32 {
            let xw = |j: usize| {
                let o = (b * TOKEN_TILE) * 32 + 4 * j;
                u32::from_le_bytes([inp.codes[o] as u8, inp.codes[o + 1] as u8, inp.codes[o + 2] as u8, inp.codes[o + 3] as u8])
            };
            for j in 0..8 {
                let w = packed_word(&p, QType::Q8_0, wave, b / 8, 1 + 2 * (b % 8) + j / 4, j % 4) ^ 0x8080_8080;
                assert_eq!(w, xw(j), "Q8_0 block {b} word {j}");
            }
        }
        // Q4_0, row 0: code of column c = c % 16.
        let mut raw = vec![0u8; wave * cols / 32 * 18];
        for b in 0..cols / 32 {
            let blk = &mut raw[b * 18..(b + 1) * 18];
            blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for i in 0..16 {
                blk[2 + i] = (i as u8) | ((i as u8) << 4); // column i low, column i + 16 high
            }
        }
        let p = pack_matrix(QType::Q4_0, &raw, wave, cols, wave, 1);
        for b in 0..cols / 32 {
            for g in 0..4 {
                let w = packed_word(&p, QType::Q4_0, wave, b / 8, 1 + b % 8, g);
                for (j, part) in [(2 * g, w & 0x0F0F_0F0F), (2 * g + 1, (w >> 4) & 0x0F0F_0F0F)] {
                    for byte in 0..4 {
                        let c = (0..32).find(|&c| byte_of_column(c) == 4 * j + byte).unwrap();
                        assert_eq!((part >> (8 * byte)) & 255, (c % 16) as u32, "Q4_0 block {b} word {j} byte {byte}");
                    }
                }
            }
        }
    }

    #[test]
    fn quantiser_error_is_at_most_half_a_step() {
        let (cols, t) = (96, 5);
        let mut x = noise(cols * t, 11);
        x[32..64].fill(0.0); // an all-zero block of token 0
        let q = Input8::quantize(&x, cols, t);
        assert_eq!(q.tp, 16);
        for ti in 0..t {
            for b in 0..cols / 32 {
                let dx = q.step(ti, b * 32);
                let mut top = 0i32;
                let mut s = [0i32; 2];
                for c in 0..32 {
                    let col = b * 32 + c;
                    let code = q.code(ti, col) as i32;
                    top = top.max(code.abs());
                    s[c / 16] += code;
                    let err = (x[ti * cols + col] as f64 - q.value(ti, col)).abs();
                    assert!(err <= dx as f64 * 0.5 * (1.0 + 1e-6), "token {ti} col {col}: {err} > {dx}/2");
                }
                if ti == 0 && b == 1 {
                    assert_eq!((dx, top), (0.0, 0));
                } else {
                    assert_eq!(top, 127, "the largest |v| maps to 127");
                }
                assert_eq!(q.qsum16[(2 * b) * q.tp + ti], s[0]);
                assert_eq!(q.qsum16[(2 * b + 1) * q.tp + ti], s[1]);
                assert_eq!(q.sum32[b * q.tp + ti], dx * (s[0] + s[1]) as f32);
            }
        }
        // Padding tokens are zero.
        for ti in t..q.tp {
            assert!((0..cols).all(|c| q.code(ti, c) == 0 && q.step(ti, c) == 0.0));
        }
    }

    #[test]
    fn device_bytes_round_trip() {
        let (cols, t) = (64, 3);
        let q = Input8::quantize(&noise(cols * t, 5), cols, t);
        let mut xb: Vec<u8> = q.codes.iter().map(|c| *c as u8).collect();
        for v in q.dx.iter().chain(&q.sum32) {
            xb.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(xb.len(), xb_bytes(cols, t));
        assert_eq!(Input8::from_device(&xb, &q.qsum16, cols, t), q);
        // The batch buffers hold 2 bytes per column per token for the f16 path.
        assert!(xb_bytes(4864, 512) <= 4864 * 2 * 512);
        assert!(xs_bytes(4864, 512) <= 4864 / 4 * 512);
    }

    #[test]
    fn only_whole_blocks() {
        assert!(supports_cols(896) && supports_cols(4864));
        assert!(!supports_cols(816) && !supports_cols(0)); // 816 = 51 x 16
    }
}
