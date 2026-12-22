// ============================================================================
// model_server.rs — Model serving state
// ============================================================================
// Owns the loaded model, tokenizer, and exposes a high-level `complete()` API.
// Two GPU engines answer: the quantised engine (`QuantModel`: GGUF files, a
// format, or Qwen3) and the f32 engine (`TransformerModel`: other HF folders).
// ============================================================================

use std::collections::HashMap;
use std::path::Path;

use iara_data::BpeTokenizer;
use iara_hip::dispatch::GpuContext;
use iara_nn::{Layout, NormType};
use iara_tensor::DType;
use iara_train::{create_blocks_inference, HfLoader, HfModelConfig, ModelBuffers, TransformerModel};

use crate::qmodel::{self, LoadOptions, PackCacheStatus, QuantConfig, QuantModel, WeightSource};
use crate::qpack::QType;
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
    /// GPU forward pass (None if GPU init failed or `quant` is used).
    gpu_fwd: Option<GpuInferenceState>,
    /// Quantised engine (GGUF files and `--quantize`). Takes precedence.
    quant: Option<QuantModel>,
    /// Keep the quantised engine's cache between requests and reuse the longest
    /// common prefix (off by default: see [`set_prompt_reuse`](Self::set_prompt_reuse)).
    prompt_reuse: bool,
    /// Tokens whose keys and values are in the quantised engine's cache.
    cached: Vec<u32>,
    /// Development and tests only: answer with [`HostForwardPass`] (embedding ->
    /// head, NOT a transformer) when no GPU engine started. Off for every server.
    host_pass: bool,
    /// A request panicked and the engine reset after it failed: the device may be unusable
    /// (a HIP fault), so the server answers `/health` and generations with 503 until restarted.
    faulted: bool,
    /// Tests only ([`break_recovery`](Self::break_recovery)): the next reset after a failure fails.
    recovery_broken: bool,
    /// What the load did with the packed-weight cache.
    pack_cache: PackCacheStatus,
}

/// Default context length of the quantised engine's KV cache.
pub const DEFAULT_CONTEXT: usize = 4096;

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
    ///
    /// Fails when the GPU engine does not start: the host pass is not a
    /// transformer and must never answer a client.
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        Self::load_inner(model_dir, false)
    }

    /// Development and tests only: like [`load`](Self::load), but when the GPU
    /// engine does not start the server answers with the host pass, which maps
    /// the last token's embedding straight to the head (NOT a transformer; its
    /// text means nothing). Every completion prints a warning.
    pub fn load_with_host_pass(model_dir: &Path) -> Result<Self, String> {
        Self::load_inner(model_dir, true)
    }

    fn load_inner(model_dir: &Path, host_pass: bool) -> Result<Self, String> {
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
            Err(e) if host_pass => {
                eprintln!("[iara-serve] GPU init failed ({e}); DEVELOPMENT host pass: embedding -> head, not a transformer");
                None
            }
            Err(e) => {
                return Err(format!(
                    "GPU engine did not start: {e} (no transformer can answer; the host pass is for development only)"
                ));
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
            quant: None,
            prompt_reuse: false,
            cached: Vec::new(),
            host_pass,
            faulted: false,
            recovery_broken: false,
            pack_cache: PackCacheStatus::Off,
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

        // Scratch buffers come from a pool of exactly the size they need (plus
        // alignment slack); the rest of the card stays free.
        let pool_buf_seq = 64.min(kv_max_seq);
        let needed = ModelBuffers::estimate_bytes(1, pool_buf_seq, layout, DType::F32) + (1 << 20);
        let pool = match iara_hip::pool::VramPool::new(needed) {
            Ok(pool) => {
                eprintln!("[iara-serve] VramPool created: {:.1} MB", pool.capacity() as f64 / (1024.0 * 1024.0));
                model.init_infer_bufs_from_pool(&pool, pool_buf_seq);
                Some(pool)
            }
            Err(e) => {
                eprintln!("[iara-serve] VramPool unavailable ({e}), using per-tensor alloc");
                None
            }
        };

        Ok(GpuInferenceState { model, gpu, _pool: pool })
    }

    /// Tokens of a prompt, with the BOS token in front if the model expects one.
    pub fn encode_prompt(&self, prompt: &str) -> Vec<u32> {
        let mut ids = self.tokenizer.encode(prompt);
        if let Some(bos) = self.tokenizer.leading_bos().filter(|b| ids.first() != Some(b)) {
            ids.insert(0, bos);
        }
        ids
    }

    /// End-of-turn token of the chat format.
    pub fn chat_stop_token(&self) -> Option<u32> {
        ["<|im_end|>", "<|eot_id|>", "<|endoftext|>"].iter().find_map(|t| self.special_token_id(t)).or(self.tokenizer.eos_id())
    }

    /// Run `f` on the active forward pass (quantised engine, f32 engine or host).
    fn with_forward<R>(&mut self, f: impl FnOnce(&mut dyn ForwardPass, &BpeTokenizer) -> R) -> R {
        // Whatever runs here resets or changes the cache: the kept prefix is gone.
        self.cached.clear();
        if let Some(q) = self.quant.as_mut() {
            f(q, &self.tokenizer)
        } else if let Some(s) = self.gpu_fwd.as_mut() {
            f(&mut GpuForwardPass { model: &mut s.model, gpu: &mut s.gpu }, &self.tokenizer)
        } else {
            // Only a server built by `load_with_host_pass` gets here.
            assert!(self.host_pass, "no GPU engine and the host pass is not allowed");
            eprintln!("[iara-serve] WARNING: answering with the development host pass (not a transformer)");
            let mut host = HostForwardPass { weights: &self.weights, layout: &self.layout, hf_config: &self.hf_config };
            f(&mut host, &self.tokenizer)
        }
    }

    /// Keep the quantised engine's cache between requests: a prompt that begins like
    /// the previous prompt and answer only computes the rest. Off by default, because
    /// a prompt computed in two parts may round differently from one pass.
    pub fn set_prompt_reuse(&mut self, on: bool) {
        self.prompt_reuse = on && self.quant.is_some();
        self.cached.clear();
    }

    /// Generate from `prompt_ids`, reusing the cache where allowed. Returns the
    /// generated tokens and how many prompt tokens came from the cache.
    fn run_generation(&mut self, prompt_ids: &[u32], config: &GenerateConfig, on_token: &mut dyn FnMut(u32, &BpeTokenizer) -> bool) -> (Vec<u32>, usize) {
        if self.prompt_reuse {
            if let Some(q) = self.quant.as_mut() {
                let common = self.cached.iter().zip(prompt_ids).take_while(|(a, b)| a == b).count();
                // At least one prompt token is computed again, for its logits.
                let keep = common.min(prompt_ids.len().saturating_sub(1)).min(q.cache_len());
                q.rewind(keep).expect("rewind");
                let tokenizer = &self.tokenizer;
                let generated = generate::generate_streaming_from(q, prompt_ids, config, |t| on_token(t, tokenizer));
                let n = q.cache_len();
                self.cached.clear();
                self.cached.extend(prompt_ids.iter().chain(&generated).take(n));
                return (generated, keep);
            }
        }
        let generated = self.with_forward(|fwd, tokenizer| generate::generate_streaming(fwd, prompt_ids, config, |t| on_token(t, tokenizer)));
        (generated, 0)
    }

    /// Run a completion: tokenize prompt, generate tokens, decode to string.
    pub fn complete(&mut self, prompt: &str, config: &GenerateConfig) -> CompletionResult {
        self.complete_streaming(prompt, config, |_| true)
    }

    /// Run a streaming completion: tokenize, generate token-by-token with callback.
    ///
    /// Calls `on_token` with text that is final: whole characters, nothing that could
    /// still become a stop string. A stop string ends the text before it.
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

        let prompt_ids = self.encode_prompt(prompt);
        let prompt_tokens = prompt_ids.len();

        // Accumulate token IDs and decode in bulk to handle multi-byte UTF-8
        // sequences that span token boundaries (e.g. byte-level BPE tokens
        // where a single character like 'e' is split across two tokens).
        let mut pending: Vec<u32> = Vec::new();
        let mut stream = crate::stream::TextStream::new(&config.stops);
        let mut text = String::new();
        let mut out = String::new();
        let mut stop_string = false;
        let (generated_ids, cached_tokens) = self.run_generation(&prompt_ids, config, &mut |token_id, tokenizer| {
            pending.push(token_id);
            let piece = tokenizer.decode(&pending);
            if piece.ends_with('\u{FFFD}') && pending.len() < 4 {
                return true; // partial UTF-8 sequence, keep accumulating
            }
            pending.clear();
            out.clear();
            stop_string = stream.push(piece.as_bytes(), &mut out);
            text.push_str(&out);
            let go_on = out.is_empty() || on_token(&out);
            go_on && !stop_string
        });
        if !stop_string {
            let tail = (!pending.is_empty()).then(|| self.tokenizer.decode(&pending));
            stop_string = flush_tail(&mut stream, tail.as_deref(), &mut |piece| {
                on_token(piece);
                text.push_str(piece);
            });
        }

        let completion_tokens = generated_ids.len();
        let elapsed = t0.elapsed();
        let gen_tok_s = if completion_tokens > 0 && elapsed.as_secs_f64() > 0.0 {
            completion_tokens as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };
        eprintln!(
            "[perf] prompt={} cached={} gen={} elapsed={:.1}ms  {:.1} tok/s",
            prompt_tokens, cached_tokens, completion_tokens, elapsed.as_secs_f64() * 1000.0, gen_tok_s
        );

        // Without stop strings the text is the whole decoding, as before.
        if config.stops.is_empty() {
            text = self.tokenizer.decode(&generated_ids);
        }
        let stopped = stop_string
            || ended_by_stop_token(config, prompt_tokens, completion_tokens, self.context_len());
        CompletionResult {
            text,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            stopped,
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

        let prompt_ids = self.encode_prompt(prompt);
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
            // The quantised engine and the host fallback have no draft path.
            let tokens = self.with_forward(|fwd, _| generate::generate(fwd, &prompt_ids, config));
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
        let stopped = ended_by_stop_token(config, prompt_tokens, completion_tokens, self.context_len());

        SpeculativeCompletionResult {
            text,
            prompt_tokens,
            completion_tokens,
            stopped,
            total_drafted: spec_result.total_drafted,
            total_accepted: spec_result.total_accepted,
            used_speculative,
        }
    }

    /// Open any supported model: a `.gguf` file, or a HuggingFace directory that
    /// runs on the quantised engine when `format` is given (`bf16`, `q8_0`,
    /// `q4_0`) or the model is a Qwen3, and on the f32 engine otherwise.
    pub fn open(path: &Path, format: Option<&str>, context: usize) -> Result<Self, String> {
        Self::open_with(path, format, context, &LoadOptions::default())
    }

    /// [`open`](Self::open) with load options (the packed-weight cache applies to
    /// `.gguf` files only).
    pub fn open_with(path: &Path, format: Option<&str>, context: usize, options: &LoadOptions) -> Result<Self, String> {
        if path.extension().is_some_and(|e| e == "gguf") {
            return Self::load_gguf_with(path, context, options);
        }
        let target = match format {
            // The f32 engine has no q/k norm and no explicit head size.
            None if Self::is_qwen3(path) => QType::BF16,
            None => return Self::load(path),
            Some("bf16") => QType::BF16,
            Some("q8_0") => QType::Q8_0,
            Some("q4_0") => QType::Q4_0,
            Some("q5_0") => QType::Q5_0,
            Some("q5_k") => QType::Q5K,
            Some(other) => return Err(format!("unknown weight format '{other}' (bf16, q8_0, q4_0, q5_0, q5_k)")),
        };
        Self::load_hf_quantized(path, target, context)
    }

    /// Whether `dir` is a HuggingFace folder of a Qwen3 model (runs on the
    /// quantised engine only: the f32 engine has no q/k norm).
    pub fn is_qwen3(dir: &Path) -> bool {
        HfLoader::new(&dir.to_string_lossy()).is_ok_and(|l| l.config().model_type == "qwen3")
    }

    /// Load a GGUF model file; tensors go to the GPU in their file encoding.
    ///
    /// Architecture, tokenizer and chat format come from the file itself. `context`
    /// is the KV-cache length in tokens.
    pub fn load_gguf(path: &Path, context: usize) -> Result<Self, String> {
        Self::load_gguf_with(path, context, &LoadOptions::default())
    }

    /// [`load_gguf`](Self::load_gguf) with load options.
    pub fn load_gguf_with(path: &Path, context: usize, options: &LoadOptions) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        let file = iara_ckpt::GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let cfg = QuantConfig::from_gguf(&file)?;
        let tokenizer = qmodel::tokenizer_from_gguf(&file)?;
        let src = WeightSource::Gguf(file);
        let (model, status) = QuantModel::load_with(cfg, &src, context, iara_kernels::MODULES, iara_kernels::WAVE_SIZE, options)?;
        let (peak, anon, file) = qmodel::host_memory_mb();
        eprintln!(
            "[iara-serve] loaded {} in {:.1} s (pack cache {}) | host memory: peak {peak:.0} MB, now {anon:.0} MB anonymous + {file:.0} MB file pages",
            path.display(),
            t0.elapsed().as_secs_f64(),
            status.as_str(),
        );
        let mut me = Self::from_quant(path, tokenizer, model);
        me.pack_cache = status;
        Ok(me)
    }

    /// What the load did with the packed-weight cache.
    pub fn pack_cache_status(&self) -> PackCacheStatus {
        self.pack_cache
    }

    /// Load a HuggingFace directory into the quantised engine, converting every
    /// matrix to `target` (`BF16` is lossless for bf16 checkpoints).
    pub fn load_hf_quantized(dir: &Path, target: QType, context: usize) -> Result<Self, String> {
        let loader = HfLoader::new(&dir.to_string_lossy()).map_err(|e| format!("failed to load model config: {e}"))?;
        let mut cfg = QuantConfig::from_hf(loader.config());
        let tok = dir.join("tokenizer.json");
        let tokenizer = BpeTokenizer::from_file(&tok.to_string_lossy()).map_err(|e| format!("{}: {e}", tok.display()))?;
        let src = WeightSource::open_hf(dir, target)?;
        if let Some(rows) = src.matrix_rows("blk.0.attn_q.weight", cfg.d_model) {
            cfg.d_head = rows / cfg.n_heads;
        }
        let model = QuantModel::load(cfg, &src, context, iara_kernels::MODULES, iara_kernels::WAVE_SIZE)?;
        let (peak, anon, file) = qmodel::host_memory_mb();
        eprintln!("[iara-serve] host memory after load: peak {peak:.0} MB, now {anon:.0} MB anonymous + {file:.0} MB file pages");
        Ok(Self::from_quant(dir, tokenizer, model))
    }

    fn from_quant(path: &Path, tokenizer: BpeTokenizer, model: QuantModel) -> Self {
        let c = model.config().clone();
        let (w, s) = model.vram_bytes();
        eprintln!(
            "[iara-serve] {} | {} layers, d={}, heads={}/{}x{}, ff={}, vocab={} | weights {:.2} GB + context {} {:.2} GB on GPU",
            c.arch, c.n_layers, c.d_model, c.n_heads, c.n_kv_heads, c.d_head, c.d_ff, c.vocab,
            w as f64 / 1e9, model.max_seq(), s as f64 / 1e9,
        );
        Self {
            layout: Layout {
                n_layers: c.n_layers,
                d_model: c.d_model,
                n_heads: c.n_heads,
                n_kv_heads: c.n_kv_heads,
                d_ff: c.d_ff,
                vocab_size: c.vocab,
                max_seq_len: model.max_seq(),
            },
            checkpoint_path: path.to_string_lossy().into_owned(),
            tokenizer,
            weights: HashMap::new(),
            hf_config: HfModelConfig {
                model_type: c.arch.clone(),
                hidden_size: c.d_model,
                intermediate_size: c.d_ff,
                num_hidden_layers: c.n_layers,
                num_attention_heads: c.n_heads,
                num_key_value_heads: c.n_kv_heads,
                max_position_embeddings: c.max_context,
                rms_norm_eps: c.eps as f64,
                rope_theta: c.rope_base as f64,
                vocab_size: c.vocab,
                tie_word_embeddings: false,
            },
            gpu_fwd: None,
            quant: Some(model),
            prompt_reuse: false,
            cached: Vec::new(),
            host_pass: false,
            faulted: false,
            recovery_broken: false,
            pack_cache: PackCacheStatus::Off,
        }
    }

    /// Take the quantised engine out (for the slot server), if this model runs on it.
    pub fn into_quant(mut self) -> Option<QuantModel> {
        self.quant.take()
    }

    /// The quantised engine, if this model runs on it.
    pub fn quant_mut(&mut self) -> Option<&mut QuantModel> {
        // The caller may change the cache: prompt reuse starts over.
        self.cached.clear();
        self.quant.as_mut()
    }

    /// Tokenizer of the loaded model.
    pub fn tokenizer(&self) -> &BpeTokenizer {
        &self.tokenizer
    }

    /// Whether the GPU forward pass is active.
    pub fn has_gpu(&self) -> bool {
        self.gpu_fwd.is_some() || self.quant.is_some()
    }

    /// After a request panicked (in parsing, the template, sampling or the engine): drop the
    /// kept prompt and the cache, then check that the device still answers (wait for its
    /// queue, reset, wait again). Returns whether it did; only when it did not is the server
    /// marked faulted, so a panic outside the engine costs one 500 and nothing more.
    pub fn forget_after_failure(&mut self) -> bool {
        self.cached.clear();
        let checked = if self.recovery_broken {
            Err("reset made to fail by a test".to_string())
        } else if let Some(q) = self.quant.as_mut() {
            q.recover()
        } else if let Some(s) = self.gpu_fwd.as_mut() {
            s.gpu.synchronize().map_err(|e| e.to_string()).and_then(|()| {
                s.model.reset_kv_cache();
                s.gpu.synchronize().map_err(|e| e.to_string())
            })
        } else {
            Ok(())
        };
        if let Err(e) = checked {
            eprintln!("[iara-serve] the engine did not recover after a failed request: {e}");
            self.faulted = true;
        }
        !self.faulted
    }

    /// The engine did not recover after a failed request
    /// ([`forget_after_failure`](Self::forget_after_failure)): the server stops generating.
    pub fn faulted(&self) -> bool {
        self.faulted
    }

    /// Tests only: make the next [`forget_after_failure`](Self::forget_after_failure) fail,
    /// as a device fault that a reset cannot clear would.
    #[doc(hidden)]
    pub fn break_recovery(&mut self) {
        self.recovery_broken = true;
    }

    /// Longest sequence (prompt + generated) the active engine accepts.
    pub fn context_len(&self) -> usize {
        if let Some(q) = self.quant.as_ref() {
            q.max_seq()
        } else if let Some(s) = self.gpu_fwd.as_ref() {
            s.model.kv_capacity()
        } else {
            usize::MAX
        }
    }

    /// Which engine answers: `quantised`, `f32`, or the development `host-pass`.
    pub fn engine_name(&self) -> &'static str {
        if self.quant.is_some() {
            "quantised"
        } else if self.gpu_fwd.is_some() {
            "f32"
        } else {
            "host-pass (development only, not a transformer)"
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
    /// Prompt tokens whose cache was kept from the previous request.
    pub cached_tokens: usize,
    /// Ended by a stop token or a stop string (else by the length limit or the context).
    pub stopped: bool,
}

/// Whether a generation ended on the stop token. Every loop stops once
/// prompt + generated passes `context`, and that end (like `max_tokens`) is a
/// length end, not a stop, even with fewer than `max_tokens` tokens.
pub fn ended_by_stop_token(config: &GenerateConfig, prompt: usize, completion: usize, context: usize) -> bool {
    config.stop_token.is_some() && completion < config.max_tokens && prompt + completion <= context
}

/// End of a streamed completion: the tokens held back for a whole character
/// (`tail`), then whatever the stop-string stream still holds. The final text goes
/// to `emit` once. True if the tail completed a stop string.
fn flush_tail(stream: &mut crate::stream::TextStream, tail: Option<&str>, emit: &mut dyn FnMut(&str)) -> bool {
    let mut out = String::new();
    let stopped = tail.is_some_and(|t| stream.push(t.as_bytes(), &mut out));
    if !stopped {
        stream.finish(&mut out);
    }
    if !out.is_empty() {
        emit(&out);
    }
    stopped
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
    /// Ended by the stop token (else by the length limit or the context).
    pub stopped: bool,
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

    /// The KV cache size: a longer sequence panics the forward.
    fn context_len(&self) -> usize {
        self.model.kv_capacity()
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

impl ForwardPass for QuantModel {
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.feed(&tokens[self.cache_len()..]);
        self.read_logits()
    }

    fn forward_argmax(&mut self, tokens: &[u32]) -> u32 {
        self.feed(&tokens[self.cache_len()..])
    }

    fn vocab_size(&self) -> usize {
        self.config().vocab
    }

    fn reset(&mut self) {
        QuantModel::reset(self).expect("reset");
    }

    fn context_len(&self) -> usize {
        self.max_seq()
    }

    fn cached_len(&self) -> Option<usize> {
        Some(self.cache_len())
    }

    fn verify_width(&self) -> usize {
        qmodel::VERIFY_TOKENS
    }

    fn verify_greedy(&mut self, tokens: &[u32]) -> Vec<u32> {
        QuantModel::verify_greedy(self, tokens)
    }

    fn rewind_to(&mut self, len: usize) {
        self.rewind(len).expect("rewind");
    }
}

/// Host-side pass for development only (`ModelServer::load_with_host_pass`):
/// the last token's embedding times the head, with no transformer block in
/// between. Its text means nothing; a server never answers with it.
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

#[cfg(test)]
mod tests {
    /// A generation that ended because prompt + generated passed the context
    /// is a length end (finish_reason "length"). Before, any end short of
    /// max_tokens with a stop token set was reported as "stop".
    #[test]
    fn context_end_is_a_length_end() {
        let config = GenerateConfig { max_tokens: 100, stop_token: Some(2), ..Default::default() };
        // context 16: the loop stops when prompt + generated reaches 17.
        assert!(!ended_by_stop_token(&config, 10, 7, 16));
        assert!(!ended_by_stop_token(&config, 40, 0, 16));
        assert!(ended_by_stop_token(&config, 10, 3, 16));
        assert!(!ended_by_stop_token(&config, 10, 100, 1 << 20));
        assert!(!ended_by_stop_token(&GenerateConfig { stop_token: None, ..config.clone() }, 10, 3, 16));
    }

    use super::*;
    use crate::stream::TextStream;

    /// The tokens held back at the end (a character cut by the length limit) reach
    /// the client; before this fix the text they released was cleared unsent.
    #[test]
    fn the_held_tail_is_sent_once() {
        let mut stream = TextStream::new::<&str>(&[]);
        let mut sent = Vec::new();
        assert!(!flush_tail(&mut stream, Some("a\u{FFFD}"), &mut |p| sent.push(p.to_string())));
        assert_eq!(sent, ["a\u{FFFD}"]);
        // A stop string completed by the tail ends the text before it.
        let mut stream = TextStream::new(&["!!"]);
        let mut held = String::new();
        stream.push(b"ok!", &mut held);
        assert_eq!(held, "ok");
        let mut sent = Vec::new();
        assert!(flush_tail(&mut stream, Some("!x"), &mut |p| sent.push(p.to_string())));
        assert!(sent.is_empty());
        // No tail: what the stream holds comes out.
        let mut stream = TextStream::new(&["!!"]);
        stream.push(b"ok!", &mut String::new());
        let mut sent = Vec::new();
        assert!(!flush_tail(&mut stream, None, &mut |p| sent.push(p.to_string())));
        assert_eq!(sent, ["!"]);
    }
}
