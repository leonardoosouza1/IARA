//! HuggingFace pretrained model weight loader.
//!
//! Maps weight names from the HuggingFace convention
//! (`model.layers.{i}.self_attn.q_proj.weight`) to IARA's internal
//! naming scheme (`layers.{i}.attn.q.weight`), reads safetensors shards
//! via [`iara_ckpt::SafetensorsFile`], and delivers the weights as
//! `HashMap<String, Vec<f32>>`.
//!
//! Supports Qwen2, Llama, and Mistral models (they share the same
//! weight naming convention).

use std::collections::HashMap;
use std::path::Path;

use iara_ckpt::safetensors::{SafetensorsFile, SfDType};

use crate::hf_config::HfModelConfig;
use crate::trainer::TrainError;

// ── HfLoader ──────────────────────────────────────────────────────────────

/// Loads pretrained weights from a HuggingFace model directory.
///
/// The directory must contain:
/// - `config.json` — parsed into [`HfModelConfig`]
/// - One or more `.safetensors` shard files
pub struct HfLoader {
    /// Parsed model architecture config.
    config: HfModelConfig,
    /// Absolute path to the HuggingFace model directory.
    model_dir: String,
}

impl HfLoader {
    /// Open a HuggingFace model directory.
    ///
    /// Reads and parses `config.json` from `model_dir`. Does not load
    /// any weight data yet — call [`load_weights`](Self::load_weights)
    /// for that.
    pub fn new(model_dir: &str) -> Result<Self, TrainError> {
        let config_path = format!("{model_dir}/config.json");
        if !Path::new(model_dir).is_dir() {
            return Err(TrainError::Config(format!(
                "model directory does not exist: {model_dir}"
            )));
        }
        let config = HfModelConfig::from_file(&config_path)?;
        Ok(Self {
            config,
            model_dir: model_dir.to_string(),
        })
    }

    /// Access the parsed model config.
    pub fn config(&self) -> &HfModelConfig {
        &self.config
    }

    /// Map a HuggingFace weight name to IARA's internal name.
    ///
    /// Returns `None` for names that have no IARA equivalent (e.g.
    /// rotary embedding caches that HF sometimes stores).
    ///
    /// # Mapping table
    ///
    /// | HuggingFace | IARA |
    /// |---|---|
    /// | `model.embed_tokens.weight` | `embed.weight` |
    /// | `model.layers.{i}.self_attn.q_proj.weight` | `layers.{i}.attn.q.weight` |
    /// | `model.layers.{i}.self_attn.k_proj.weight` | `layers.{i}.attn.k.weight` |
    /// | `model.layers.{i}.self_attn.v_proj.weight` | `layers.{i}.attn.v.weight` |
    /// | `model.layers.{i}.self_attn.o_proj.weight` | `layers.{i}.attn.out.weight` |
    /// | `model.layers.{i}.mlp.gate_proj.weight` | `layers.{i}.mlp.gate.weight` |
    /// | `model.layers.{i}.mlp.up_proj.weight` | `layers.{i}.mlp.up.weight` |
    /// | `model.layers.{i}.mlp.down_proj.weight` | `layers.{i}.mlp.down.weight` |
    /// | `model.layers.{i}.input_layernorm.weight` | `layers.{i}.norm1.weight` |
    /// | `model.layers.{i}.post_attention_layernorm.weight` | `layers.{i}.norm2.weight` |
    /// | `model.norm.weight` | `final_norm.weight` |
    /// | `lm_head.weight` | `lm_head.weight` |
    pub fn map_name(&self, hf_name: &str) -> Option<String> {
        // Top-level tensors.
        if hf_name == "model.embed_tokens.weight" {
            return Some("embed.weight".to_string());
        }
        if hf_name == "model.norm.weight" {
            return Some("final_norm.weight".to_string());
        }
        if hf_name == "lm_head.weight" {
            return Some("lm_head.weight".to_string());
        }

        // Layer tensors: model.layers.{i}.<suffix>
        if let Some(rest) = hf_name.strip_prefix("model.layers.") {
            // rest = "{i}.self_attn.q_proj.weight" etc.
            let dot_pos = rest.find('.')?;
            let layer_idx = &rest[..dot_pos];
            let suffix = &rest[dot_pos + 1..];

            let mapped_suffix = match suffix {
                "self_attn.q_proj.weight" => "attn.q.weight",
                "self_attn.k_proj.weight" => "attn.k.weight",
                "self_attn.v_proj.weight" => "attn.v.weight",
                "self_attn.o_proj.weight" => "attn.out.weight",
                "self_attn.q_proj.bias" => "attn.q.bias",
                "self_attn.k_proj.bias" => "attn.k.bias",
                "self_attn.v_proj.bias" => "attn.v.bias",
                "self_attn.o_proj.bias" => "attn.out.bias",
                "mlp.gate_proj.weight" => "mlp.gate.weight",
                "mlp.up_proj.weight" => "mlp.up.weight",
                "mlp.down_proj.weight" => "mlp.down.weight",
                "mlp.gate_proj.bias" => "mlp.gate.bias",
                "mlp.up_proj.bias" => "mlp.up.bias",
                "mlp.down_proj.bias" => "mlp.down.bias",
                "input_layernorm.weight" => "norm1.weight",
                "post_attention_layernorm.weight" => "norm2.weight",
                _ => return None,
            };

            return Some(format!("layers.{layer_idx}.{mapped_suffix}"));
        }

        None
    }

    /// List all `.safetensors` shard files in the model directory.
    ///
    /// Finds every `*.safetensors` file of the folder (the index json is not read)
    /// and returns them sorted by name.
    pub fn shard_files(&self) -> Result<Vec<String>, TrainError> {
        let dir = std::fs::read_dir(&self.model_dir)
            .map_err(|e| TrainError::Config(format!("cannot read {}: {e}", self.model_dir)))?;

        let mut shards: Vec<String> = Vec::new();
        for entry in dir {
            let entry = entry
                .map_err(|e| TrainError::Config(format!("readdir error: {e}")))?;
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.ends_with(".safetensors") {
                shards.push(
                    entry.path().to_string_lossy().into_owned(),
                );
            }
        }
        shards.sort();
        if shards.is_empty() {
            return Err(TrainError::Config(format!(
                "no .safetensors files found in {}",
                self.model_dir
            )));
        }
        Ok(shards)
    }

    /// Load all weights from safetensors shards.
    ///
    /// For each tensor in each shard file:
    /// 1. Map the HuggingFace name to IARA name via [`map_name`](Self::map_name).
    /// 2. Convert BF16 data to F32 on the host.
    /// 3. F32 data is kept as-is.
    /// 4. Collect into a `HashMap<String, Vec<f32>>`.
    ///
    /// Tensors whose names cannot be mapped (e.g. rotary caches) are
    /// silently skipped.
    pub fn load_weights(&self) -> Result<HashMap<String, Vec<f32>>, TrainError> {
        let shards = self.shard_files()?;
        let mut weights: HashMap<String, Vec<f32>> = HashMap::new();

        for shard_path in &shards {
            let sf = SafetensorsFile::open(Path::new(shard_path))
                .map_err(TrainError::Checkpoint)?;

            for hf_name in sf.tensor_names() {
                let iara_name = match self.map_name(&hf_name) {
                    Some(n) => n,
                    None => continue, // skip unmapped tensors
                };

                let info = sf.tensor_info(&hf_name)
                    .map_err(TrainError::Checkpoint)?;
                let raw = sf.tensor_data(&hf_name)
                    .map_err(TrainError::Checkpoint)?;

                let f32_data = match info.dtype {
                    SfDType::F32 => {
                        raw.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    }
                    SfDType::BF16 => {
                        raw.chunks_exact(2)
                            .map(|c| {
                                let bits = u16::from_le_bytes([c[0], c[1]]);
                                // BF16 -> F32: shift the 16-bit pattern into the
                                // upper 16 bits of a 32-bit IEEE 754 float.
                                f32::from_bits((bits as u32) << 16)
                            })
                            .collect()
                    }
                    SfDType::F16 => {
                        // F16 -> F32 conversion.
                        raw.chunks_exact(2)
                            .map(|c| {
                                let bits = u16::from_le_bytes([c[0], c[1]]);
                                f16_to_f32(bits)
                            })
                            .collect()
                    }
                };

                weights.insert(iara_name, f32_data);
            }
        }

        Ok(weights)
    }

    /// Load weights from safetensors shards, keeping BF16 as raw `u16` bits.
    ///
    /// Returns two maps:
    /// - `f32_weights`: tensors that were F32 or F16 in the file (converted to F32).
    /// - `bf16_weights`: tensors that were BF16 in the file (kept as raw u16 bits).
    ///
    /// This halves VRAM usage for BF16 models: weights stay as u16 on device
    /// and are dequantized on-the-fly by mixed-precision GEMV kernels.
    pub fn load_weights_bf16(
        &self,
    ) -> Result<(HashMap<String, Vec<f32>>, HashMap<String, Vec<u16>>), TrainError> {
        let shards = self.shard_files()?;
        let mut f32_weights: HashMap<String, Vec<f32>> = HashMap::new();
        let mut bf16_weights: HashMap<String, Vec<u16>> = HashMap::new();

        for shard_path in &shards {
            let sf = SafetensorsFile::open(Path::new(shard_path))
                .map_err(TrainError::Checkpoint)?;

            for hf_name in sf.tensor_names() {
                let iara_name = match self.map_name(&hf_name) {
                    Some(n) => n,
                    None => continue,
                };

                let info = sf.tensor_info(&hf_name)
                    .map_err(TrainError::Checkpoint)?;
                let raw = sf.tensor_data(&hf_name)
                    .map_err(TrainError::Checkpoint)?;

                match info.dtype {
                    SfDType::BF16 => {
                        let bits: Vec<u16> = raw
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]))
                            .collect();
                        bf16_weights.insert(iara_name, bits);
                    }
                    SfDType::F32 => {
                        let data: Vec<f32> = raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        f32_weights.insert(iara_name, data);
                    }
                    SfDType::F16 => {
                        let data: Vec<f32> = raw
                            .chunks_exact(2)
                            .map(|c| {
                                let bits = u16::from_le_bytes([c[0], c[1]]);
                                f16_to_f32(bits)
                            })
                            .collect();
                        f32_weights.insert(iara_name, data);
                    }
                }
            }
        }

        Ok((f32_weights, bf16_weights))
    }

    /// Human-readable summary of the model.
    pub fn summary(&self) -> String {
        let c = &self.config;
        let params = c.approx_params();
        let param_str = if params >= 1_000_000_000 {
            format!("{:.1}B", params as f64 / 1e9)
        } else if params >= 1_000_000 {
            format!("{:.1}M", params as f64 / 1e6)
        } else {
            format!("{params}")
        };
        format!(
            "HfLoader: {} ({}) | {} layers, d_model={}, d_ff={}, \
             n_heads={}, n_kv_heads={}, vocab={}, max_seq={}, \
             params~{}, tie_embed={}",
            c.model_type,
            self.model_dir,
            c.num_hidden_layers,
            c.hidden_size,
            c.intermediate_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.vocab_size,
            c.max_position_embeddings,
            param_str,
            c.tie_word_embeddings,
        )
    }
}

// ── F16 conversion ────────────────────────────────────────────────────────

/// Convert an IEEE 754 half-precision (f16) bit pattern to f32.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;

    if exp == 0 {
        if frac == 0 {
            // Signed zero.
            f32::from_bits(sign << 31)
        } else {
            // Subnormal f16: value = (−1)^s × 2^(−14) × (frac / 1024).
            // Convert to normalized f32 by shifting the fraction until
            // the implicit leading 1 appears at bit 10.
            let mut f = frac;
            let mut shift: u32 = 0;
            while f & (1 << 10) == 0 {
                f <<= 1;
                shift += 1;
            }
            f &= 0x3FF; // remove the implicit leading 1
            // f16 subnormal exponent is -14 (unbiased). After normalizing
            // we consumed `shift` extra powers of 2.
            // f32 biased exponent = (-14 - shift) + 127 = 113 - shift.
            let biased_exp = 113u32.saturating_sub(shift);
            if biased_exp == 0 {
                // Underflow — flush to zero.
                f32::from_bits(sign << 31)
            } else {
                f32::from_bits((sign << 31) | (biased_exp << 23) | (f << 13))
            }
        }
    } else if exp == 31 {
        // Inf or NaN.
        if frac == 0 {
            f32::from_bits((sign << 31) | (0xFF << 23))
        } else {
            f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13))
        }
    } else {
        // Normal number. Rebias exponent: f16 bias=15, f32 bias=127.
        // Add 127 first to avoid u32 underflow when exp < 15.
        let new_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (new_exp << 23) | (frac << 13))
    }
}

// ── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // Helper: build an HfLoader from an in-memory config (no actual files).
    fn test_loader() -> HfLoader {
        let config = HfModelConfig::from_str(
            r#"{
                "model_type": "qwen2",
                "hidden_size": 2048,
                "intermediate_size": 5504,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "vocab_size": 151936,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-06,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": false
            }"#,
        )
        .unwrap();
        HfLoader {
            config,
            model_dir: "/nonexistent".to_string(),
        }
    }

    #[test]
    fn map_name_embed_tokens() {
        let loader = test_loader();
        assert_eq!(
            loader.map_name("model.embed_tokens.weight"),
            Some("embed.weight".to_string()),
        );
    }

    #[test]
    fn map_name_lm_head() {
        let loader = test_loader();
        assert_eq!(
            loader.map_name("lm_head.weight"),
            Some("lm_head.weight".to_string()),
        );
    }

    #[test]
    fn map_name_final_norm() {
        let loader = test_loader();
        assert_eq!(
            loader.map_name("model.norm.weight"),
            Some("final_norm.weight".to_string()),
        );
    }

    #[test]
    fn map_name_all_layer_patterns() {
        let loader = test_loader();
        let cases = [
            ("model.layers.0.self_attn.q_proj.weight", "layers.0.attn.q.weight"),
            ("model.layers.0.self_attn.k_proj.weight", "layers.0.attn.k.weight"),
            ("model.layers.0.self_attn.v_proj.weight", "layers.0.attn.v.weight"),
            ("model.layers.0.self_attn.o_proj.weight", "layers.0.attn.out.weight"),
            ("model.layers.0.mlp.gate_proj.weight", "layers.0.mlp.gate.weight"),
            ("model.layers.0.mlp.up_proj.weight", "layers.0.mlp.up.weight"),
            ("model.layers.0.mlp.down_proj.weight", "layers.0.mlp.down.weight"),
            ("model.layers.0.input_layernorm.weight", "layers.0.norm1.weight"),
            ("model.layers.0.post_attention_layernorm.weight", "layers.0.norm2.weight"),
        ];
        for (hf, expected) in cases {
            assert_eq!(
                loader.map_name(hf),
                Some(expected.to_string()),
                "failed for {hf}",
            );
        }
    }

    #[test]
    fn map_name_various_layer_indices() {
        let loader = test_loader();
        assert_eq!(
            loader.map_name("model.layers.1.self_attn.q_proj.weight"),
            Some("layers.1.attn.q.weight".to_string()),
        );
        assert_eq!(
            loader.map_name("model.layers.23.mlp.down_proj.weight"),
            Some("layers.23.mlp.down.weight".to_string()),
        );
    }

    #[test]
    fn map_name_unknown_returns_none() {
        let loader = test_loader();
        assert_eq!(loader.map_name("model.layers.0.self_attn.rotary_emb.inv_freq"), None);
        assert_eq!(loader.map_name("totally.unknown.tensor"), None);
        assert_eq!(loader.map_name(""), None);
    }

    #[test]
    fn bf16_to_f32_known_patterns() {
        // BF16 for 1.0 = 0x3F80 -> f32 1.0
        let one = f32::from_bits((0x3F80u32) << 16);
        assert_eq!(one, 1.0);

        // BF16 for -1.0 = 0xBF80 -> f32 -1.0
        let neg_one = f32::from_bits((0xBF80u32) << 16);
        assert_eq!(neg_one, -1.0);

        // BF16 for 0.0 = 0x0000 -> f32 0.0
        let zero = f32::from_bits(0u32);
        assert_eq!(zero, 0.0);

        // BF16 for 0.5 = 0x3F00 -> f32 0.5
        let half = f32::from_bits((0x3F00u32) << 16);
        assert_eq!(half, 0.5);
    }

    #[test]
    fn f16_to_f32_conversion() {
        // F16 for 1.0 = 0x3C00
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        // F16 for -1.0 = 0xBC00
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        // F16 for 0.0 = 0x0000
        assert_eq!(f16_to_f32(0x0000), 0.0);
        // F16 for 0.5 = 0x3800
        assert_eq!(f16_to_f32(0x3800), 0.5);
        // F16 for inf = 0x7C00
        assert!(f16_to_f32(0x7C00).is_infinite());
        // F16 for NaN = 0x7C01
        assert!(f16_to_f32(0x7C01).is_nan());
    }

    #[test]
    fn summary_contains_model_info() {
        let loader = test_loader();
        let s = loader.summary();
        assert!(s.contains("qwen2"), "summary should contain model_type: {s}");
        assert!(s.contains("24"), "summary should contain layer count: {s}");
        assert!(s.contains("2048"), "summary should contain d_model: {s}");
        assert!(s.contains("B"), "summary should contain param count with B suffix: {s}");
    }

    #[test]
    fn new_nonexistent_dir_errors() {
        let result = HfLoader::new("/nonexistent/model/dir");
        assert!(result.is_err());
    }

    #[test]
    fn shard_files_nonexistent_dir() {
        let loader = test_loader();
        let result = loader.shard_files();
        assert!(result.is_err());
    }
}
