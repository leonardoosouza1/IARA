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
use iara_hip::dispatch::GpuContext;
use iara_nn::{Layout, NormType};
use iara_tensor::DType;
use iara_train::{create_blocks_inference, HfLoader, HfModelConfig, TransformerModel};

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
    /// GPU forward pass (None if GPU init failed).
    gpu_fwd: Option<GpuInferenceState>,
}

/// GPU state for real transformer forward pass.
struct GpuInferenceState {
    model: TransformerModel,
    gpu: GpuContext,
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
            "[iara-serve] tokenizer: {} vocab entries, byte_level={}",
            tokenizer.vocab_size(), tokenizer.is_byte_level(),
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

        // 4. Initialize GPU and build TransformerModel.
        let gpu_fwd = match Self::init_gpu(&layout, &hf_config, &weights) {
            Ok(state) => {
                eprintln!(
                    "[iara-serve] GPU forward pass ready ({} params loaded)",
                    state.model.n_params(),
                );
                Some(state)
            }
            Err(e) => {
                eprintln!("[iara-serve] GPU init failed, using host fallback: {e}");
                None
            }
        };

        let path_str = dir_str.to_string();
        Ok(Self {
            layout,
            checkpoint_path: path_str,
            tokenizer,
            weights,
            hf_config,
            gpu_fwd,
        })
    }

    /// Initialize GPU context and build a TransformerModel with loaded weights.
    fn init_gpu(
        layout: &Layout,
        hf_config: &HfModelConfig,
        weights: &HashMap<String, Vec<f32>>,
    ) -> Result<GpuInferenceState, String> {
        let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE)
            .map_err(|e| format!("GpuContext: {e}"))?;

        let eps = hf_config.rms_norm_eps as f32;
        let has_bias = true; // Qwen2 uses bias on Q/K/V attention projections
        let blocks = create_blocks_inference(layout, NormType::RmsNorm, eps, has_bias, DType::F32);
        let mut model = TransformerModel::new_inference(
            layout.clone(),
            blocks,
            NormType::RmsNorm,
            eps,
            has_bias,
            DType::F32,
        );

        // Debug: dump a few reference values BEFORE uploading to GPU
        if let Some(emb_data) = weights.get("embed.weight") {
            let d = layout.d_model;
            let tok = 785; // "The" in Qwen2.5
            let start = tok * d;
            eprintln!("[diag] embed.weight[{tok}][0..8] = {:?}", &emb_data[start..start+8]);
        }
        if let Some(norm_data) = weights.get("final_norm.weight") {
            eprintln!("[diag] final_norm.weight[0..8] = {:?}", &norm_data[..8]);
        }
        if let Some(q0) = weights.get("layers.0.attn.q.weight") {
            eprintln!("[diag] layers.0.attn.q.weight[0..8] = {:?}", &q0[..8]);
        }

        let loaded = model.load_hf_weights(weights);
        let expected = weights.len();
        eprintln!("[iara-serve] loaded {loaded}/{expected} weight tensors to GPU");

        // Debug: download first 8 values of tok_embed from GPU and compare
        {
            let emb_w = model.tok_embed.weight();
            let d = layout.d_model;
            let tok = 785usize;
            let mut buf = vec![0.0f32; 8];
            let src_offset = (tok * d) * std::mem::size_of::<f32>();
            unsafe {
                let src = (emb_w.ptr() as *const u8).add(src_offset) as *const f32;
                iara_hip::ffi::hipMemcpy(
                    buf.as_mut_ptr() as *mut std::ffi::c_void,
                    src as *const std::ffi::c_void,
                    8 * std::mem::size_of::<f32>(),
                    iara_hip::ffi::HIP_MEMCPY_D2H,
                );
            }
            eprintln!("[diag] GPU tok_embed[{tok}][0..8] = {:?}", buf);
        }

        let rope_base = hf_config.rope_theta as f32;
        model.init_rope_cache(rope_base, &mut gpu);
        eprintln!("[iara-serve] RoPE cache initialized (base={rope_base})");

        // Initialize KV cache (cap at 2048 for now — fits in <50 MB).
        let kv_max_seq = 2048.min(layout.max_seq_len);
        model.init_kv_cache(kv_max_seq, &mut gpu);

        Ok(GpuInferenceState { model, gpu })
    }

    /// Run a completion: tokenize prompt, generate tokens, decode to string.
    pub fn complete(&mut self, prompt: &str, config: &GenerateConfig) -> CompletionResult {
        let t0 = std::time::Instant::now();

        // 1. Tokenize.
        let prompt_ids = self.tokenizer.encode(prompt);
        let prompt_tokens = prompt_ids.len();

        // 2. Generate via the ForwardPass trait.
        let generated_ids = if let Some(ref mut gpu_state) = self.gpu_fwd {
            let mut fwd = GpuForwardPass {
                model: &mut gpu_state.model,
                gpu: &mut gpu_state.gpu,
            };
            generate::generate(&mut fwd, &prompt_ids, config)
        } else {
            let mut fwd = HostForwardPass {
                weights: &self.weights,
                layout: &self.layout,
                hf_config: &self.hf_config,
            };
            generate::generate(&mut fwd, &prompt_ids, config)
        };
        let completion_tokens = generated_ids.len();

        let elapsed = t0.elapsed();
        let gen_tok_s = if completion_tokens > 0 && elapsed.as_secs_f64() > 0.0 {
            completion_tokens as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };
        eprintln!(
            "[perf] prompt={} gen={} elapsed={:.1}ms  {:.1} tok/s",
            prompt_tokens, completion_tokens, elapsed.as_secs_f64() * 1000.0, gen_tok_s
        );

        // 3. Decode.
        let text = self.tokenizer.decode(&generated_ids);

        CompletionResult {
            text,
            prompt_tokens,
            completion_tokens,
        }
    }

    /// Whether the GPU forward pass is active.
    pub fn has_gpu(&self) -> bool {
        self.gpu_fwd.is_some()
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

/// GPU forward pass using the full TransformerModel.
struct GpuForwardPass<'a> {
    model: &'a mut TransformerModel,
    gpu: &'a mut GpuContext,
}

impl ForwardPass for GpuForwardPass<'_> {
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.model.forward_inference_cached(tokens, self.gpu)
    }

    fn vocab_size(&self) -> usize {
        self.model.layout().vocab_size
    }

    fn reset(&mut self) {
        self.model.reset_kv_cache();
    }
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
