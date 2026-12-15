//! Bit-aware byte embedding layer.
//!
//! Combines a standard 256-entry lookup table with explicit bit-level
//! features extracted from each byte value. The 8 bits of a byte carry
//! structural information in UTF-8:
//!
//! | Bit | Semantic in ASCII/UTF-8                   |
//! |-----|-------------------------------------------|
//! | 7   | MSB: 0 = ASCII, 1 = multibyte continuation|
//! | 6   | ASCII structure (letter vs control)         |
//! | 5   | **Case bit** (validated: KL=0.003)          |
//! | 4   | Group (vowel/consonant/symbol)              |
//! | 3-0 | Position within group (16 slots)            |
//!
//! The combined representation (lookup_dim + 8 bit features) is projected
//! to d_model via a linear layer.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, TensorView};
use iara_nn::param::Param;
use iara_nn::linear::Linear;

use crate::config::BrasaConfig;

/// Bit-aware byte embedding.
///
/// For each input byte `b`:
/// 1. Look up `embed_table[b]` → `[byte_embed_dim]`
/// 2. Extract 8 bit features: `[(b >> i) & 1 as f32 for i in 0..8]` → `[8]`
/// 3. Concat: `[byte_embed_dim + 8]`
/// 4. Project: `Linear(byte_embed_dim + 8, d_model)` → `[d_model]`
pub struct ByteEmbed {
    /// Embedding lookup table: 256 entries, each `byte_embed_dim` floats.
    pub embed_table: Param,
    /// Projection from raw embedding space to model dimension.
    pub proj: Linear,
    /// Positional embedding: max_seq_len entries of d_model.
    pub pos_embed: Param,
    /// Byte embedding dimension (before bit features).
    pub byte_embed_dim: usize,
    /// Model hidden dimension.
    pub d_model: usize,
}

impl ByteEmbed {
    /// Create a new bit-aware byte embedding layer.
    pub fn new(config: &BrasaConfig) -> Self {
        let dtype = DType::F32;
        let raw_dim = config.raw_embed_dim(); // byte_embed_dim + 8

        Self {
            embed_table: Param::new(
                "brasa.byte_embed",
                &[BrasaConfig::VOCAB_SIZE, config.byte_embed_dim],
                dtype,
            ),
            proj: Linear::new(
                "brasa.embed_proj",
                raw_dim,
                config.d_model,
                false, // no bias (Qwen/LLaMA style)
                dtype,
            ),
            pos_embed: Param::new(
                "brasa.pos_embed",
                &[config.max_seq_len, config.d_model],
                dtype,
            ),
            byte_embed_dim: config.byte_embed_dim,
            d_model: config.d_model,
        }
    }

    /// Collect all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut p = vec![&self.embed_table, &self.pos_embed];
        p.extend(self.proj.params());
        p
    }

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut p: Vec<&mut Param> = vec![&mut self.embed_table, &mut self.pos_embed];
        p.extend(self.proj.params_mut());
        p
    }

    /// Number of trainable parameters.
    pub fn n_params(&self) -> usize {
        let embed = BrasaConfig::VOCAB_SIZE * self.byte_embed_dim;
        let proj = self.proj.in_features() * self.proj.out_features();
        let pos = self.pos_embed.shape().iter().product::<usize>();
        embed + proj + pos
    }

    /// Extract the 8 bit features from a single byte value.
    ///
    /// Returns `[f32; 8]` where each element is 0.0 or 1.0.
    /// Bit 0 is least significant, bit 7 is most significant.
    #[inline]
    pub fn bit_features(byte_val: u8) -> [f32; 8] {
        [
            ((byte_val >> 0) & 1) as f32, // bit 0: position LSB
            ((byte_val >> 1) & 1) as f32, // bit 1: position
            ((byte_val >> 2) & 1) as f32, // bit 2: position
            ((byte_val >> 3) & 1) as f32, // bit 3: position MSB
            ((byte_val >> 4) & 1) as f32, // bit 4: group
            ((byte_val >> 5) & 1) as f32, // bit 5: CASE (validated KL=0.003)
            ((byte_val >> 6) & 1) as f32, // bit 6: ASCII structure
            ((byte_val >> 7) & 1) as f32, // bit 7: UTF-8 MSB
        ]
    }

    /// GPU forward pass: bytes -> bit-aware embedding -> project to d_model.
    ///
    /// **Fully GPU-resident:** a fused kernel does lookup + bit features +
    /// projection + positional add in one pass. The only host→device transfer
    /// is the input bytes themselves (tiny: seq_len u8).
    ///
    /// # Arguments
    ///
    /// - `input_bytes`: raw UTF-8 bytes to embed.
    /// - `_scratch_raw`: unused (kept for API compat).
    /// - `_scratch_proj`: unused (kept for API compat).
    /// - `output`: `[seq_len, d_model]` final output.
    /// - `seq_len`: number of bytes in the input.
    /// - `gpu`: GPU context for dispatch.
    /// - `bytes_dev`: pre-uploaded bytes on GPU (if not null, skips H2D).
    pub fn forward_gpu(
        &self,
        input_bytes: &[u8],
        _scratch_raw: TensorView<'_>,
        _scratch_proj: TensorView<'_>,
        output: TensorView<'_>,
        seq_len: usize,
        gpu: &mut GpuContext,
    ) {
        self.forward_gpu_dev(input_bytes, GpuPtr::null(), output, seq_len, gpu);
    }

    /// GPU forward pass with optional pre-uploaded bytes.
    ///
    /// If `bytes_dev` is non-null, uses it directly (no H2D).
    /// Otherwise uploads `input_bytes` from host.
    pub fn forward_gpu_dev(
        &self,
        input_bytes: &[u8],
        bytes_dev: GpuPtr,
        output: TensorView<'_>,
        seq_len: usize,
        gpu: &mut GpuContext,
    ) {
        let raw_dim = self.byte_embed_dim + BrasaConfig::BIT_FEATURES;

        // Upload bytes if not already on GPU.
        let dev_bytes = if bytes_dev.is_null() {
            let ptr = gpu.alloc_bytes(seq_len)
                .expect("ByteEmbed: alloc bytes");
            unsafe {
                gpu.copy_h2d_bytes(input_bytes, ptr)
                    .expect("ByteEmbed: H2D bytes");
            }
            ptr
        } else {
            bytes_dev
        };

        let embed_ptr = GpuPtr(self.embed_table.weight().ptr() as *mut c_void);
        let proj_ptr = GpuPtr(self.proj.weight.weight().ptr() as *mut c_void);
        let pos_ptr = GpuPtr(self.pos_embed.weight().ptr() as *mut c_void);
        let out_ptr = GpuPtr(output.ptr() as *mut c_void);

        unsafe {
            gpu.byte_embed_fwd(
                dev_bytes,
                embed_ptr,
                proj_ptr,
                pos_ptr,
                out_ptr,
                seq_len,
                self.byte_embed_dim,
                raw_dim,
                self.d_model,
                self.pos_embed.shape()[0], // max_seq_len
            ).expect("ByteEmbed: byte_embed_fwd kernel failed");
        }

        // Free temporary bytes buffer if we allocated it.
        if bytes_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(dev_bytes.0); }
        }
    }

    /// Build the raw embedding matrix on the host for a batch of bytes.
    ///
    /// For each byte in `input_bytes`, concatenates the lookup embedding
    /// with the 8 bit features.
    ///
    /// Returns a flat `Vec<f32>` of shape `[n_bytes, byte_embed_dim + 8]`.
    pub fn build_raw_embed_host(&self, input_bytes: &[u8]) -> Vec<f32> {
        let raw_dim = self.byte_embed_dim + BrasaConfig::BIT_FEATURES;
        let n = input_bytes.len();
        let mut out = vec![0.0f32; n * raw_dim];

        // The embed_table weights are on the GPU in the real path.
        // This host-side method is for testing / CPU oracle only.
        // In the GPU path, embed_fwd kernel handles this.
        for (i, &b) in input_bytes.iter().enumerate() {
            let offset = i * raw_dim;
            // Lookup portion: filled with zeros for now (GPU kernel does the real lookup)
            // Bit features:
            let bits = Self::bit_features(b);
            for (j, &bit_val) in bits.iter().enumerate() {
                out[offset + self.byte_embed_dim + j] = bit_val;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_features_ascii_a() {
        // 'A' = 0x41 = 0b0100_0001
        let bits = ByteEmbed::bit_features(b'A');
        assert_eq!(bits[0], 1.0); // bit 0 = 1
        assert_eq!(bits[1], 0.0); // bit 1 = 0
        assert_eq!(bits[5], 0.0); // bit 5 = 0 (uppercase)
        assert_eq!(bits[6], 1.0); // bit 6 = 1
        assert_eq!(bits[7], 0.0); // bit 7 = 0 (ASCII)
    }

    #[test]
    fn bit_features_ascii_a_lower() {
        // 'a' = 0x61 = 0b0110_0001
        let bits = ByteEmbed::bit_features(b'a');
        assert_eq!(bits[0], 1.0);
        assert_eq!(bits[5], 1.0); // bit 5 = 1 (lowercase) — the validated case bit
        assert_eq!(bits[6], 1.0);
        assert_eq!(bits[7], 0.0); // ASCII
    }

    #[test]
    fn bit_features_case_bit_validated() {
        // The key BRASA insight: bit 5 distinguishes case.
        // Validated on GPU 2026-05-11 with KL=0.003.
        for upper in b'A'..=b'Z' {
            let lower = upper + 32; // 'a' = 'A' + 32
            let bits_upper = ByteEmbed::bit_features(upper);
            let bits_lower = ByteEmbed::bit_features(lower);
            assert_eq!(bits_upper[5], 0.0, "uppercase {upper} should have bit5=0");
            assert_eq!(bits_lower[5], 1.0, "lowercase {lower} should have bit5=1");
        }
    }

    #[test]
    fn bit_features_utf8_continuation() {
        // UTF-8 continuation bytes have bit 7 = 1
        let bits = ByteEmbed::bit_features(0xC0); // 1100_0000
        assert_eq!(bits[7], 1.0); // multibyte
        assert_eq!(bits[6], 1.0);
    }

    #[test]
    fn bit_features_zero() {
        let bits = ByteEmbed::bit_features(0);
        assert!(bits.iter().all(|&b| b == 0.0));
    }

    #[test]
    fn bit_features_0xff() {
        let bits = ByteEmbed::bit_features(0xFF);
        assert!(bits.iter().all(|&b| b == 1.0));
    }

    #[test]
    fn embed_layer_creation() {
        let config = BrasaConfig::tiny();
        let embed = ByteEmbed::new(&config);
        assert_eq!(embed.byte_embed_dim, 64);
        assert_eq!(embed.d_model, 128);
        assert!(embed.n_params() > 0);
    }

    #[test]
    fn raw_embed_shape() {
        let config = BrasaConfig::tiny();
        let embed = ByteEmbed::new(&config);
        let input = b"Hello";
        let raw = embed.build_raw_embed_host(input);
        assert_eq!(raw.len(), 5 * config.raw_embed_dim());
    }
}
