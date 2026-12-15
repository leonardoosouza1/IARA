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
use iara_train::{create_blocks_inference, HfLoader, HfModelConfig, ModelBuffers, TransformerModel};

use crate::generate::{self, ForwardPass, GenerateConfig, SpeculativeForwardPass, SpeculativeResult};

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
    /// Arena allocator — scratch buffers and KV cache live here.
    /// Must outlive model (dropped after model since struct fields drop in order,
    /// and model is declared before _pool).
    _pool: Option<iara_hip::pool::VramPool>,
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

        let loaded = model.load_hf_weights(weights);
        let expected = weights.len();
        eprintln!("[iara-serve] loaded {loaded}/{expected} weight tensors to GPU");

        let rope_base = hf_config.rope_theta as f32;
        model.init_rope_cache(rope_base, &mut gpu);
        eprintln!("[iara-serve] RoPE cache initialized (base={rope_base})");

        // Initialize KV cache (cap at 2048 for now — fits in <50 MB).
        let kv_max_seq = 2048.min(layout.max_seq_len);
        model.init_kv_cache(kv_max_seq, &mut gpu);

        // Try to create a VramPool for scratch buffers (inference activation buffers).
        // Uses up to 80% of remaining free VRAM. Falls back to per-tensor alloc if
        // pool creation fails (not enough free VRAM).
        let pool = match iara_hip::pool::VramPool::auto(0.8) {
            Ok(pool) => {
                let cap_mb = pool.capacity() as f64 / (1024.0 * 1024.0);
                eprintln!("[iara-serve] VramPool created: {cap_mb:.1} MB");
                let pool_buf_seq = 128.min(kv_max_seq);
                let needed = iara_train::ModelBuffers::estimate_bytes(
                    1, pool_buf_seq, layout, DType::F32,
                );
                if needed <= pool.capacity() {
                    model.init_infer_bufs_from_pool(&pool, pool_buf_seq);
                } else {
                    eprintln!(
                        "[iara-serve] pool too small for buffers ({:.1} MB needed, {:.1} MB available), using per-tensor alloc",
                        needed as f64 / (1024.0 * 1024.0),
                        cap_mb,
                    );
                }
                Some(pool)
            }
            Err(e) => {
                eprintln!("[iara-serve] VramPool unavailable ({e}), using per-tensor alloc");
                None
            }
        };

        Ok(GpuInferenceState { model, gpu, _pool: pool })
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

    /// Run a streaming completion: tokenize, generate token-by-token with callback.
    ///
    /// Calls `on_token` for each generated token with the decoded text piece.
    /// Returns the final CompletionResult.
    pub fn complete_streaming<F>(
        &mut self,
        prompt: &str,
        config: &GenerateConfig,
        mut on_token: F,
    ) -> CompletionResult
    where
        F: FnMut(&str) -> bool, // return false to abort
    {
        let t0 = std::time::Instant::now();

        let prompt_ids = self.tokenizer.encode(prompt);
        let prompt_tokens = prompt_ids.len();

        let tokenizer = &self.tokenizer;

        // Accumulate token IDs and decode in bulk to handle multi-byte UTF-8
        // sequences that span token boundaries (e.g. byte-level BPE tokens
        // where a single character like 'e' is split across two tokens).
        let generated_ids = if let Some(ref mut gpu_state) = self.gpu_fwd {
            let mut fwd = GpuForwardPass {
                model: &mut gpu_state.model,
                gpu: &mut gpu_state.gpu,
            };
            let mut all_ids: Vec<u32> = Vec::new();
            let mut prev_len = 0usize;
            generate::generate_streaming(&mut fwd, &prompt_ids, config, |token_id| {
                all_ids.push(token_id);
                let decoded = tokenizer.decode(&all_ids);
                if decoded.len() > prev_len {
                    let new_text = decoded[prev_len..].to_string();
                    prev_len = decoded.len();
                    on_token(&new_text)
                } else {
                    true // partial UTF-8 sequence, keep accumulating
                }
            })
        } else {
            let mut fwd = HostForwardPass {
                weights: &self.weights,
                layout: &self.layout,
                hf_config: &self.hf_config,
            };
            let mut all_ids: Vec<u32> = Vec::new();
            let mut prev_len = 0usize;
            generate::generate_streaming(&mut fwd, &prompt_ids, config, |token_id| {
                all_ids.push(token_id);
                let decoded = tokenizer.decode(&all_ids);
                if decoded.len() > prev_len {
                    let new_text = decoded[prev_len..].to_string();
                    prev_len = decoded.len();
                    on_token(&new_text)
                } else {
                    true // partial UTF-8 sequence, keep accumulating
                }
            })
        };

        let completion_tokens = generated_ids.len();
        let elapsed = t0.elapsed();
        let gen_tok_s = if completion_tokens > 0 && elapsed.as_secs_f64() > 0.0 {
            completion_tokens as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };
        eprintln!(
            "[perf] prompt={} gen={} elapsed={:.1}ms  {:.1} tok/s (streaming)",
            prompt_tokens, completion_tokens, elapsed.as_secs_f64() * 1000.0, gen_tok_s
        );

        let text = self.tokenizer.decode(&generated_ids);

        CompletionResult {
            text,
            prompt_tokens,
            completion_tokens,
        }
    }

    /// Run a speculative completion: tokenize, generate with MTP, decode.
    ///
    /// `n_draft` is how many tokens to draft per step (default: 4).
    /// `draft_layers` is how many layers to use for drafting (default: n_layers/4).
    pub fn complete_speculative(
        &mut self,
        prompt: &str,
        config: &GenerateConfig,
        n_draft: usize,
        draft_layers: Option<usize>,
    ) -> SpeculativeCompletionResult {
        let t0 = std::time::Instant::now();

        let prompt_ids = self.tokenizer.encode(prompt);
        let prompt_tokens = prompt_ids.len();

        let (spec_result, used_speculative) = if let Some(ref mut gpu_state) = self.gpu_fwd {
            let n_layers = gpu_state.model.layout().n_layers;
            let dl = draft_layers.unwrap_or(n_layers / 4);
            let mut fwd = GpuForwardPass {
                model: &mut gpu_state.model,
                gpu: &mut gpu_state.gpu,
            };
            let result = generate::generate_speculative(
                &mut fwd, &prompt_ids, config, n_draft, dl,
            );
            (result, true)
        } else {
            // Fallback: no speculative on host, use normal generation.
            let mut fwd = HostForwardPass {
                weights: &self.weights,
                layout: &self.layout,
                hf_config: &self.hf_config,
            };
            let tokens = generate::generate(&mut fwd, &prompt_ids, config);
            let result = SpeculativeResult { tokens, total_drafted: 0, total_accepted: 0 };
            (result, false)
        };

        let completion_tokens = spec_result.tokens.len();
        let elapsed = t0.elapsed();
        let gen_tok_s = if completion_tokens > 0 && elapsed.as_secs_f64() > 0.0 {
            completion_tokens as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };
        let accept_rate = if spec_result.total_drafted > 0 {
            spec_result.total_accepted as f64 / spec_result.total_drafted as f64
        } else {
            0.0
        };
        eprintln!(
            "[perf:spec] prompt={} gen={} elapsed={:.1}ms  {:.1} tok/s  drafted={} accepted={} rate={:.1}%",
            prompt_tokens, completion_tokens, elapsed.as_secs_f64() * 1000.0, gen_tok_s,
            spec_result.total_drafted, spec_result.total_accepted, accept_rate * 100.0,
        );

        let text = self.tokenizer.decode(&spec_result.tokens);

        SpeculativeCompletionResult {
            text,
            prompt_tokens,
            completion_tokens,
            total_drafted: spec_result.total_drafted,
            total_accepted: spec_result.total_accepted,
            used_speculative,
        }
    }

    /// Load a GGUF model file directly.
    ///
    /// Uses the GGUF parser to load tensor data, mapping GGUF names to IARA
    /// convention. Requires a separate tokenizer path (tokenizer.json) since
    /// GGUF files may not contain tokenizer data compatible with our BPE loader.
    pub fn load_gguf(gguf_path: &Path, tokenizer_path: &Path) -> Result<Self, String> {
        let path_str = gguf_path.to_string_lossy();
        eprintln!("[iara-serve] loading GGUF: {path_str}");

        let weights = iara_ckpt::load_gguf(path_str.as_ref())
            .map_err(|e| format!("GGUF load failed: {e}"))?;

        let total_params: usize = weights.values().map(|v| v.len()).sum();
        eprintln!(
            "[iara-serve] GGUF: {} tensors, {} parameters",
            weights.len(), total_params,
        );

        // We need a config — infer from the weights.
        // For now, require a config.json alongside or use defaults.
        let dir = gguf_path.parent().unwrap_or(Path::new("."));
        let config_path = dir.join("config.json");
        let hf_config = if config_path.exists() {
            let loader = HfLoader::new(&dir.to_string_lossy())
                .map_err(|e| format!("config load: {e}"))?;
            loader.config().clone()
        } else {
            return Err("GGUF loading requires config.json in the same directory".into());
        };

        let layout = Layout {
            n_layers: hf_config.num_hidden_layers,
            d_model: hf_config.hidden_size,
            n_heads: hf_config.num_attention_heads,
            n_kv_heads: hf_config.num_key_value_heads,
            d_ff: hf_config.intermediate_size,
            vocab_size: hf_config.vocab_size,
            max_seq_len: hf_config.max_position_embeddings,
        };

        let tok_str = tokenizer_path.to_string_lossy();
        let tokenizer = BpeTokenizer::from_file(&tok_str)
            .map_err(|e| format!("tokenizer: {e}"))?;

        let gpu_fwd = match Self::init_gpu(&layout, &hf_config, &weights) {
            Ok(state) => {
                eprintln!("[iara-serve] GPU ready (GGUF, {} params)", state.model.n_params());
                Some(state)
            }
            Err(e) => {
                eprintln!("[iara-serve] GPU init failed: {e}");
                None
            }
        };

        Ok(Self {
            layout,
            checkpoint_path: path_str.to_string(),
            tokenizer,
            weights,
            hf_config,
            gpu_fwd,
        })
    }

    /// Quantize all linear layers to Q4_0 for faster decode throughput.
    ///
    /// Must be called after loading and GPU initialization.
    /// Returns (layers_quantized, total_q4_bytes).
    pub fn quantize_q4(&mut self) -> Result<(usize, usize), String> {
        let state = self.gpu_fwd.as_mut()
            .ok_or("cannot quantize: no GPU model loaded")?;
        let result = state.model.quantize_weights(&state.gpu);
        Ok(result)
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

    /// Look up a special token's ID (e.g., `<|im_end|>` for chat stop).
    pub fn special_token_id(&self, content: &str) -> Option<u32> {
        self.tokenizer.special_token_id(content)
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

/// Result of a speculative completion request, with MTP statistics.
pub struct SpeculativeCompletionResult {
    /// Generated text.
    pub text: String,
    /// Number of prompt tokens.
    pub prompt_tokens: usize,
    /// Number of generated tokens.
    pub completion_tokens: usize,
    /// Total draft tokens proposed by the early-exit model.
    pub total_drafted: usize,
    /// Total draft tokens accepted (matched the full model).
    pub total_accepted: usize,
    /// Whether speculative decoding was actually used.
    pub used_speculative: bool,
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

    fn forward_argmax(&mut self, tokens: &[u32]) -> u32 {
        self.model.forward_inference_cached_argmax(tokens, self.gpu)
    }

    fn vocab_size(&self) -> usize {
        self.model.layout().vocab_size
    }

    fn reset(&mut self) {
        self.model.reset_kv_cache();
    }
}

impl SpeculativeForwardPass for GpuForwardPass<'_> {
    fn forward_early_exit(&mut self, tokens: &[u32], n_layers: usize) -> Vec<f32> {
        self.model.forward_inference_early_exit(tokens, n_layers, self.gpu)
    }

    fn forward_validate(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.model.forward_inference_validate(tokens, self.gpu)
    }

    fn rewind_cache(&mut self, len: usize) {
        self.model.rewind_kv_cache(len);
    }

    fn cache_len(&self) -> usize {
        self.model.kv_cache_len()
    }

    fn n_layers(&self) -> usize {
        self.model.layout().n_layers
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
