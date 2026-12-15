// ============================================================================
// model_server.rs — Model serving state
// ============================================================================
// Owns the loaded model weights, tokenizer, and exposes a high-level
// `complete()` API. The GPU forward pass is a placeholder until the full
// transformer pipeline is wired; the loading + tokenization + sampling +
// decoding pipeline is real.
// ============================================================================

use std::collections::HashMap;
use std::path::Path;

use iara_data::BpeTokenizer;
use iara_nn::Layout;
use iara_train::{HfLoader, HfModelConfig};

use crate::generate::{self, ForwardPass, GenerateConfig};

/// Loaded model state for serving inference requests.
pub struct ModelServer {
    /// Model layout (dimensions, vocab, etc.)
    layout: Layout,
    /// Path from which weights were loaded.
    checkpoint_path: String,
    /// BPE tokenizer.
    tokenizer: BpeTokenizer,
    /// Loaded weight tensors (name -> f32 data), on host.
    weights: HashMap<String, Vec<f32>>,
    /// HF model config (rope_theta, rms_norm_eps, etc.)
    hf_config: HfModelConfig,
}

impl ModelServer {
    /// Load a model from a HuggingFace model directory.
    ///
    /// The directory must contain:
    /// - `config.json` — model architecture
    /// - `tokenizer.json` — BPE tokenizer
    /// - One or more `.safetensors` weight files
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let dir_str = model_dir.to_string_lossy();

        // 1. Load HF config.
        let loader = HfLoader::new(&dir_str)
            .map_err(|e| format!("failed to load model config: {e}"))?;
        let hf_config = loader.config().clone();

        let layout = Layout {
            n_layers: hf_config.num_hidden_layers,
            d_model: hf_config.hidden_size,
            n_heads: hf_config.num_attention_heads,
            n_kv_heads: hf_config.num_key_value_heads,
            d_ff: hf_config.intermediate_size,
            vocab_size: hf_config.vocab_size,
            max_seq_len: hf_config.max_position_embeddings,
        };

        eprintln!(
            "[iara-serve] model: {} | {} layers, d={}, heads={}/{}, vocab={}, seq={}",
            hf_config.model_type,
            layout.n_layers,
            layout.d_model,
            layout.n_heads,
            layout.n_kv_heads,
            layout.vocab_size,
            layout.max_seq_len,
        );
        eprintln!(
            "[iara-serve] ~{} parameters",
            layout.n_params(),
        );

        // 2. Load tokenizer.
        let tokenizer_path = format!("{dir_str}/tokenizer.json");
        if !Path::new(&tokenizer_path).exists() {
            return Err(format!("tokenizer.json not found in {dir_str}"));
        }
        let tokenizer = BpeTokenizer::from_file(&tokenizer_path)
            .map_err(|e| format!("failed to load tokenizer: {e}"))?;
        eprintln!(
            "[iara-serve] tokenizer: {} vocab entries",
            tokenizer.vocab_size(),
        );

        // 3. Load weights.
        eprintln!("[iara-serve] loading weights...");
        let weights = loader
            .load_weights()
            .map_err(|e| format!("failed to load weights: {e}"))?;
        let total_params: usize = weights.values().map(|v| v.len()).sum();
        eprintln!(
            "[iara-serve] loaded {} tensors, {} parameters total",
            weights.len(),
            total_params,
        );

        let path_str = dir_str.to_string();
        Ok(Self {
            layout,
            checkpoint_path: path_str,
            tokenizer,
            weights,
            hf_config,
        })
    }

    /// Run a completion: tokenize prompt, generate tokens, decode to string.
    pub fn complete(&mut self, prompt: &str, config: &GenerateConfig) -> CompletionResult {
        // 1. Tokenize.
        let prompt_ids = self.tokenizer.encode(prompt);
        let prompt_tokens = prompt_ids.len();

        // 2. Generate via the ForwardPass trait.
        let mut fwd = HostForwardPass {
            weights: &self.weights,
            layout: &self.layout,
            hf_config: &self.hf_config,
        };
        let generated_ids = generate::generate(&mut fwd, &prompt_ids, config);
        let completion_tokens = generated_ids.len();

        // 3. Decode.
        let text = self.tokenizer.decode(&generated_ids);

        CompletionResult {
            text,
            prompt_tokens,
            completion_tokens,
        }
    }

    /// The model's layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Path from which the model was loaded.
    pub fn checkpoint_path(&self) -> &str {
        &self.checkpoint_path
    }

    /// Vocabulary size from the layout.
    pub fn vocab_size(&self) -> usize {
        self.layout.vocab_size
    }

    /// Model type string.
    pub fn model_type(&self) -> &str {
        &self.hf_config.model_type
    }
}

/// Result of a completion request.
pub struct CompletionResult {
    /// Generated text.
    pub text: String,
    /// Number of prompt tokens.
    pub prompt_tokens: usize,
    /// Number of generated tokens.
    pub completion_tokens: usize,
}

/// Host-side forward pass using loaded weights.
///
/// This is a placeholder that performs a simple linear projection from the
/// embedding layer to get logits. The full transformer stack (attention,
/// MLP, norms) is not yet wired for inference; this gives structurally
/// correct output (real vocab distribution from real weights) but without
/// the transformer computation in between.
struct HostForwardPass<'a> {
    weights: &'a HashMap<String, Vec<f32>>,
    layout: &'a Layout,
    #[allow(dead_code)]
    hf_config: &'a HfModelConfig,
}

impl ForwardPass for HostForwardPass<'_> {
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        let d = self.layout.d_model;
        let v = self.layout.vocab_size;

        // Get the last token's embedding as hidden state.
        let last_token = *tokens.last().unwrap_or(&0) as usize;

        // Look up embedding.
        let embed_w = self.weights.get("tok_embed.weight");
        let hidden: Vec<f32> = if let Some(embed) = embed_w {
            if last_token < v && (last_token + 1) * d <= embed.len() {
                embed[last_token * d..(last_token + 1) * d].to_vec()
            } else {
                vec![0.0; d]
            }
        } else {
            vec![0.0; d]
        };

        // Project through lm_head to get logits.
        // lm_head.weight is [vocab_size, d_model] stored row-major.
        let head_w = self.weights.get("head.weight");
        if let Some(head) = head_w {
            let mut logits = vec![0.0f32; v];
            for i in 0..v {
                let row_start = i * d;
                if row_start + d <= head.len() {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += head[row_start + j] * hidden[j];
                    }
                    logits[i] = dot;
                }
            }
            logits
        } else if let Some(embed) = embed_w {
            // Tied embeddings: lm_head = embed_tokens transposed.
            let mut logits = vec![0.0f32; v];
            for i in 0..v {
                let row_start = i * d;
                if row_start + d <= embed.len() {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += embed[row_start + j] * hidden[j];
                    }
                    logits[i] = dot;
                }
            }
            logits
        } else {
            vec![0.0; v]
        }
    }

    fn vocab_size(&self) -> usize {
        self.layout.vocab_size
    }

    fn reset(&mut self) {}
}
