//! Quantised inference engine: weights stay in their file encoding (Q4_K, Q6_K,
//! Q4_0, Q8_0, BF16, F16) from disk to the kernels.
//!
//! [`QuantModel`] runs Qwen2 / Qwen3 / Llama style decoders (pre-RMSNorm, RoPE,
//! grouped-query attention, SwiGLU) on the kernels of `kernels/qinfer.hip`. One
//! decode step is five launches per layer plus one for the embedding and one for
//! the output layer; the argmax is computed on the device.

use std::collections::HashMap;
use std::path::Path;

use iara_ckpt::{GgmlType, GgufFile, GgufValue, SafetensorsFile, SfDType, dequantize_to_f32};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_train::HfModelConfig;

use crate::qpack::{self, QType};

/// Architecture parameters of a decoder-only transformer.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantConfig {
    /// Architecture name (`qwen2`, `qwen3`, `llama`).
    pub arch: String,
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Hidden size.
    pub d_model: usize,
    /// Query heads.
    pub n_heads: usize,
    /// Key/value heads.
    pub n_kv_heads: usize,
    /// Dimension of one head (explicit: not always `d_model / n_heads`).
    pub d_head: usize,
    /// MLP hidden size.
    pub d_ff: usize,
    /// Vocabulary size.
    pub vocab: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// RoPE base frequency.
    pub rope_base: f32,
    /// Context length the model was trained with.
    pub max_context: usize,
}

impl QuantConfig {
    /// Read the architecture from GGUF metadata.
    pub fn from_gguf(f: &GgufFile) -> Result<Self, String> {
        let arch = f.architecture().ok_or("GGUF: missing general.architecture")?.to_string();
        if !matches!(arch.as_str(), "qwen2" | "qwen3" | "llama") {
            return Err(format!("GGUF: architecture '{arch}' is not supported (qwen2, qwen3, llama)"));
        }
        let int = |k: &str| f.meta(&format!("{arch}.{k}")).and_then(|v| v.as_u64()).map(|v| v as usize);
        let need = |k: &str| int(k).ok_or(format!("GGUF: missing {arch}.{k}"));
        let float = |k: &str| f.meta(&format!("{arch}.{k}")).and_then(|v| v.as_f32());
        let (d_model, n_heads) = (need("embedding_length")?, need("attention.head_count")?);
        let embd = f.tensors.get("token_embd.weight").ok_or("GGUF: missing token_embd.weight")?;
        Ok(Self {
            n_layers: need("block_count")?,
            d_model,
            n_heads,
            n_kv_heads: int("attention.head_count_kv").unwrap_or(n_heads),
            d_head: int("attention.key_length").unwrap_or(d_model / n_heads),
            d_ff: need("feed_forward_length")?,
            vocab: embd.num_elements() / d_model,
            eps: float("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            rope_base: float("rope.freq_base").unwrap_or(10_000.0),
            max_context: int("context_length").unwrap_or(4096),
            arch,
        })
    }

    /// Convert a HuggingFace config. `d_head` assumes `d_model / n_heads`; models with
    /// an explicit head size (Qwen3) need it corrected from the weights.
    pub fn from_hf(c: &HfModelConfig) -> Self {
        Self {
            arch: c.model_type.clone(),
            n_layers: c.num_hidden_layers,
            d_model: c.hidden_size,
            n_heads: c.num_attention_heads,
            n_kv_heads: c.num_key_value_heads,
            d_head: c.hidden_size / c.num_attention_heads,
            d_ff: c.intermediate_size,
            vocab: c.vocab_size,
            eps: c.rms_norm_eps as f32,
            rope_base: c.rope_theta as f32,
            max_context: c.max_position_embeddings,
        }
    }
}

/// Build the tokenizer stored in a GGUF file.
pub fn tokenizer_from_gguf(f: &GgufFile) -> Result<iara_data::BpeTokenizer, String> {
    let array = |k: &str| match f.meta(k) {
        Some(GgufValue::Array(a)) => Ok(a),
        _ => Err(format!("GGUF: missing {k}")),
    };
    let model = f.meta("tokenizer.ggml.model").and_then(|v| v.as_str()).unwrap_or("");
    if model != "gpt2" {
        return Err(format!("GGUF: tokenizer model '{model}' is not supported (byte-level BPE only)"));
    }
    let tokens = array("tokenizer.ggml.tokens")?.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
    let merges: Vec<&str> = array("tokenizer.ggml.merges")?.iter().filter_map(|v| v.as_str()).collect();
    let types: Vec<i32> = array("tokenizer.ggml.token_type")?
        .iter()
        .map(|v| if let GgufValue::I32(t) = v { *t } else { 1 })
        .collect();
    let id = |k: &str| f.meta(k).and_then(|v| v.as_u32());
    let pre = f.meta("tokenizer.ggml.pre").and_then(|v| v.as_str()).unwrap_or("");
    iara_data::BpeTokenizer::from_gguf_parts(
        tokens, &merges, &types, pre, id("tokenizer.ggml.bos_token_id"), id("tokenizer.ggml.eos_token_id"),
    )
    .map_err(|e| e.to_string())
}

/// Where the weights come from. Tensors are read one at a time.
pub enum WeightSource {
    /// A GGUF file, tensors named in ggml convention.
    Gguf(GgufFile),
    /// HuggingFace safetensors shards; matrices become `target` on load
    /// (`BF16` keeps bf16 checkpoints lossless).
    Hf { shards: Vec<SafetensorsFile>, target: QType },
}

/// Matrix in ggml-format bytes.
struct RawMatrix<'a> {
    q: QType,
    bytes: std::borrow::Cow<'a, [u8]>,
}

/// HuggingFace name of a ggml tensor name.
fn hf_name(gguf: &str) -> String {
    let fixed = match gguf {
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output_norm.weight" => Some("model.norm.weight"),
        "output.weight" => Some("lm_head.weight"),
        _ => None,
    };
    if let Some(n) = fixed {
        return n.into();
    }
    let rest = gguf.strip_prefix("blk.").unwrap_or(gguf);
    let (layer, tail) = rest.split_once('.').unwrap_or((rest, ""));
    let (module, kind) = tail.rsplit_once('.').unwrap_or((tail, "weight"));
    let module = match module {
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        "attn_norm" => "input_layernorm",
        "ffn_norm" => "post_attention_layernorm",
        other => other,
    };
    format!("model.layers.{layer}.{module}.{kind}")
}

impl WeightSource {
    /// Open all safetensors shards of a HuggingFace model directory.
    pub fn open_hf(dir: &Path, target: QType) -> Result<Self, String> {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no .safetensors files in {}", dir.display()));
        }
        let shards = paths
            .iter()
            .map(|p| SafetensorsFile::open(p).map_err(|e| format!("{}: {e}", p.display())))
            .collect::<Result<_, _>>()?;
        Ok(Self::Hf { shards, target })
    }

    fn has(&self, name: &str) -> bool {
        match self {
            Self::Gguf(f) => f.tensors.contains_key(name),
            Self::Hf { shards, .. } => shards.iter().any(|s| s.tensor_info(&hf_name(name)).is_ok()),
        }
    }

    fn hf_tensor<'a>(shards: &'a [SafetensorsFile], name: &str) -> Result<(SfDType, &'a [u8]), String> {
        let hf = hf_name(name);
        for s in shards {
            if let Ok(i) = s.tensor_info(&hf) {
                return Ok((i.dtype, s.tensor_data(&hf).map_err(|e| e.to_string())?));
            }
        }
        Err(format!("tensor {hf} not found"))
    }

    fn hf_f32(dtype: SfDType, raw: &[u8]) -> Result<Vec<f32>, String> {
        let (t, w) = match dtype {
            SfDType::F32 => (GgmlType::F32, 4),
            SfDType::BF16 => (GgmlType::BF16, 2),
            SfDType::F16 => (GgmlType::F16, 2),
            #[allow(unreachable_patterns)]
            other => return Err(format!("unsupported safetensors dtype {other:?}")),
        };
        dequantize_to_f32(raw, t, raw.len() / w).map_err(|e| e.to_string())
    }

    /// A tensor as f32 (norm weights and biases).
    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let v = match self {
            Self::Gguf(f) => {
                let i = f.tensors.get(name).ok_or(format!("tensor {name} not found"))?;
                let raw = f.tensor_data(name).map_err(|e| e.to_string())?;
                dequantize_to_f32(raw, i.ggml_type, i.num_elements()).map_err(|e| e.to_string())?
            }
            Self::Hf { shards, .. } => {
                let (t, raw) = Self::hf_tensor(shards, name)?;
                Self::hf_f32(t, raw)?
            }
        };
        if v.len() != len {
            return Err(format!("{name}: {} elements, expected {len}", v.len()));
        }
        Ok(v)
    }

    /// Row count of a `[rows, cols]` matrix, from its element count.
    pub fn matrix_rows(&self, name: &str, cols: usize) -> Option<usize> {
        let n = match self {
            Self::Gguf(f) => f.tensors.get(name)?.num_elements(),
            Self::Hf { shards, .. } => shards.iter().find_map(|s| s.tensor_info(&hf_name(name)).ok())?.num_elements(),
        };
        Some(n / cols)
    }

    /// Encoding that [`matrix`](Self::matrix) will return.
    fn matrix_type(&self, name: &str, cols: usize) -> Result<QType, String> {
        let q = match self {
            Self::Gguf(f) => {
                let i = f.tensors.get(name).ok_or(format!("tensor {name} not found"))?;
                // Plain f32 matrices are stored as bf16 (no f32 kernel path).
                if i.ggml_type == GgmlType::F32 { QType::BF16 } else {
                    QType::from_ggml(i.ggml_type)
                        .ok_or(format!("{name}: {:?} is not supported by the quantised kernels", i.ggml_type))?
                }
            }
            Self::Hf { target, .. } => *target,
        };
        if cols % q.col_multiple() != 0 {
            return Err(format!("{name}: {cols} columns not a multiple of {}", q.col_multiple()));
        }
        Ok(q)
    }

    /// A `[rows, cols]` matrix in ggml-format bytes.
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<RawMatrix<'_>, String> {
        let q = self.matrix_type(name, cols)?;
        match self {
            Self::Gguf(f) => {
                let i = &f.tensors[name];
                if i.num_elements() != rows * cols {
                    return Err(format!("{name}: shape {:?}, expected [{cols}, {rows}]", i.shape));
                }
                let raw = f.tensor_data(name).map_err(|e| e.to_string())?;
                if i.ggml_type == GgmlType::F32 {
                    let v = dequantize_to_f32(raw, i.ggml_type, rows * cols).map_err(|e| e.to_string())?;
                    return Ok(RawMatrix { q, bytes: qpack::quantize_parallel(q, &v, PACK_THREADS).into() });
                }
                Ok(RawMatrix { q, bytes: raw.into() })
            }
            Self::Hf { shards, .. } => {
                let (t, raw) = Self::hf_tensor(shards, name)?;
                if t == SfDType::BF16 && q == QType::BF16 {
                    return Ok(RawMatrix { q, bytes: raw.into() });
                }
                let v = Self::hf_f32(t, raw)?;
                if v.len() != rows * cols {
                    return Err(format!("{name}: {} elements, expected {rows}x{cols}", v.len()));
                }
                Ok(RawMatrix { q, bytes: qpack::quantize_parallel(q, &v, PACK_THREADS).into() })
            }
        }
    }
}

/// A packed matrix in device memory.
#[derive(Clone, Copy, Debug)]
struct DevMatrix {
    ptr: GpuPtr,
    q: QType,
}

/// Device pointers of one transformer layer.
#[derive(Clone, Copy, Debug)]
struct QLayer {
    q: DevMatrix,
    k: DevMatrix,
    v: DevMatrix,
    o: DevMatrix,
    gate: DevMatrix,
    up: DevMatrix,
    down: DevMatrix,
    /// `[q | k | v]` biases, or null.
    bias: GpuPtr,
    /// RMSNorm weight before the MLP.
    norm_ffn: GpuPtr,
    /// RMSNorm weight before attention.
    norm_in: GpuPtr,
    /// Per-head q/k norm weights, or null.
    q_norm: GpuPtr,
    k_norm: GpuPtr,
}

/// Waves per workgroup for each matrix kernel (speed only, never results).
#[derive(Clone, Copy, Debug)]
pub struct WaveTuning {
    /// Q/K/V projections.
    pub qkv: usize,
    /// Gate+up projections (waves per projection).
    pub gate_up: usize,
    /// Attention output projection.
    pub out: usize,
    /// MLP down projection.
    pub down: usize,
    /// Output layer.
    pub head: usize,
    /// Batched multiplies: token tiles that share one weight fetch.
    pub batch: usize,
    /// Batched multiplies: up to this many token tiles, waves split the columns.
    pub split_tiles: usize,
    /// Batched attention: query tiles per workgroup.
    pub batch_attn: usize,
}

impl Default for WaveTuning {
    fn default() -> Self {
        Self { qkv: 5, gate_up: 5, out: 8, down: 10, head: 2, batch: 8, batch_attn: 1, split_tiles: 2 }
    }
}

/// Buffers of the batched path, sized for [`UBATCH`] tokens.
#[derive(Clone, Copy, Debug)]
struct BatchBuffers {
    /// Hidden states `[T][d]`.
    x: GpuPtr,
    /// Raw projections `[T][q + 2k]`.
    qkv: GpuPtr,
    /// Rotated queries, f16 `[head][T][d_head]`.
    q: GpuPtr,
    /// Attention output `[T][q]`.
    att: GpuPtr,
    /// Gate and up projections `[T][2 ff]`.
    gu: GpuPtr,
    /// f16 multiply input and its column sums.
    xb: GpuPtr,
    xs: GpuPtr,
}

/// Tokens per batched forward pass (prompt processing).
const UBATCH: usize = 512;
/// Token tile of `qb_mul_*` (`QB_TW`).
const TOKEN_TILE: usize = 16;

impl BatchBuffers {
    fn sizes(c: &QuantConfig) -> [usize; 7] {
        let (q, k) = (c.n_heads * c.d_head, c.n_kv_heads * c.d_head);
        let widest = c.d_ff.max(q).max(c.d_model).next_multiple_of(16);
        [c.d_model * 4, (q + 2 * k) * 4, q * 2, q * 4, c.d_ff * 8, widest * 2, widest / 4].map(|b| b * UBATCH)
    }
}

/// Sequential carver for one big device allocation.
struct Arena {
    base: GpuPtr,
    used: usize,
    cap: usize,
}

impl Arena {
    fn take(&mut self, bytes: usize) -> GpuPtr {
        let off = self.used;
        self.used += bytes.div_ceil(4096) * 4096;
        assert!(self.used <= self.cap, "arena overflow: {} > {}", self.used, self.cap);
        offset(self.base, off)
    }
}

/// Byte offset on a device pointer.
fn offset(p: GpuPtr, bytes: usize) -> GpuPtr {
    GpuPtr((p.0 as *mut u8).wrapping_add(bytes) as *mut std::ffi::c_void)
}

fn round4k(b: usize) -> usize {
    b.div_ceil(4096) * 4096
}

/// Quantised decoder model living on one GPU.
pub struct QuantModel {
    cfg: QuantConfig,
    gpu: GpuContext,
    wave: usize,
    /// The two device allocations: weights and state.
    allocs: Vec<GpuPtr>,
    weight_bytes: usize,
    state_bytes: usize,
    layers: Vec<QLayer>,
    embed: DevMatrix,
    head: DevMatrix,
    norm_out: GpuPtr,
    max_seq: usize,
    /// Tokens whose K/V are in the cache (or queued to be).
    len: usize,
    // State buffers.
    x: GpuPtr,
    nb: GpuPtr,
    qkv: GpuPtr,
    att: GpuPtr,
    att16: GpuPtr,
    h: GpuPtr,
    h16: GpuPtr,
    logits: GpuPtr,
    /// Step records, `[max_seq + 1][16 bytes]`, see `qi_embed`.
    steps: GpuPtr,
    /// `QiModel` followed by one `QiLayer` per layer.
    desc: GpuPtr,
    /// Stage timestamps of `qi_step`, null unless a stage profile is being taken.
    trace: GpuPtr,
    /// Partial softmax results of `qi_attn` jobs, counters first.
    part: GpuPtr,
    rope: GpuPtr,
    kv: GpuPtr,
    batch: BatchBuffers,
    /// Variants of the single-launch step for this model's encodings and head size:
    /// for short and for long contexts.
    step_kernel: [&'static str; 2],
    /// Workgroups of the single-launch step (0 = separate kernels).
    pub step_groups: usize,
    /// Typical duration of a single-launch step, to sleep instead of spinning.
    step_seconds: f64,
    /// Position from which the long-context variant of the step is used.
    pub long_context: usize,
    /// Steps that fell back to separate kernels because the single-launch step
    /// could not get all its workgroups on the GPU at once.
    pub cancelled_steps: u64,
    /// Waves per workgroup of the matrix kernels.
    pub tuning: WaveTuning,
    /// Prompts shorter than this run token by token.
    pub min_batch: usize,
    /// When set, every launch is followed by a sync and timed per kernel.
    pub profile: Option<HashMap<&'static str, (u64, f64)>>,
}

/// Bytes of one step record (`STEP_WORDS` in `qinfer.hip`).
const STEP_BYTES: usize = 16;
/// Bytes of `QiModel` and `QiLayer` in `qinfer.hip`.
const DESC_HEAD: usize = 15 * 8 + 12 * 4;
const DESC_LAYER: usize = 14 * 8 + 4 * 4;

/// `qi_step_*` kernel that covers every encoding the model uses.
fn step_kernel_for(layers: &[QLayer], embed: DevMatrix, head: DevMatrix, d_head: usize) -> [&'static str; 2] {
    let mut used: Vec<QType> = layers.iter().flat_map(|l| [l.q.q, l.k.q, l.v.q, l.o.q, l.gate.q, l.up.q, l.down.q]).collect();
    used.extend([embed.q, head.q]);
    let only = |set: &[QType]| used.iter().all(|q| set.contains(q));
    let big = d_head == 128;
    if only(&[QType::Q4K, QType::Q6K]) {
        if big { ["qi_step_k_128", "qi_step_k_128_long"] } else { ["qi_step_k_64", "qi_step_k_64_long"] }
    } else if only(&[QType::Q4_0]) {
        if big { ["qi_step_q4_0_128", "qi_step_q4_0_128_long"] } else { ["qi_step_q4_0_64", "qi_step_q4_0_64_long"] }
    } else if only(&[QType::Q8_0]) {
        if big { ["qi_step_q8_0_128", "qi_step_q8_0_128_long"] } else { ["qi_step_q8_0_64", "qi_step_q8_0_64_long"] }
    } else if only(&[QType::BF16]) {
        if big { ["qi_step_bf16_128", "qi_step_bf16_128_long"] } else { ["qi_step_bf16_64", "qi_step_bf16_64_long"] }
    } else {
        if big { ["qi_step_any_128", "qi_step_any_128_long"] } else { ["qi_step_any_64", "qi_step_any_64_long"] }
    }
}

/// `AH`, `APOS` and `PART_HEAD` of `qinfer.hip`.
const ATTN_HEADS_PER_JOB: usize = 4;
const ATTN_POS_PER_JOB: usize = 512;
const ATTN_COUNTERS: usize = 1024;
/// Workgroups of the decode step: 88 x 8 waves leave a margin for the desktop on a
/// 40-CU card (the handshake fails from about 100 up).
const STEP_GROUPS: usize = 88;
/// Most workgroups the decode attention is ever launched with.
const MAX_STEP_GROUPS: usize = 256;

/// Bytes of the buffer for partial attention results.
fn part_bytes(c: &QuantConfig, max_seq: usize) -> usize {
    let sets = c.n_kv_heads * (c.n_heads / c.n_kv_heads).div_ceil(ATTN_HEADS_PER_JOB);
    let jobs = (sets * max_seq.div_ceil(ATTN_POS_PER_JOB)).max(MAX_STEP_GROUPS);
    (ATTN_COUNTERS + jobs * ATTN_HEADS_PER_JOB * (c.d_head + 2)) * 4
}

/// Host threads used for repacking at load.
const PACK_THREADS: usize = 6;

impl QuantModel {
    /// Total device bytes needed for `cfg` with a context of `max_seq` tokens,
    /// as `(weights, state)`.
    pub fn required_bytes(cfg: &QuantConfig, src: &WeightSource, max_seq: usize, wave: usize) -> Result<(usize, usize), String> {
        let (d, q, k, ff) = (cfg.d_model, cfg.n_heads * cfg.d_head, cfg.n_kv_heads * cfg.d_head, cfg.d_ff);
        let mut w = round4k(d * 4);
        let mut mat = |name: String, r: usize, c: usize| -> Result<(), String> {
            w += round4k(src.matrix_type(&name, c)?.packed_bytes(r, c, wave));
            Ok(())
        };
        mat("token_embd.weight".into(), cfg.vocab, d)?;
        if src.has("output.weight") {
            mat("output.weight".into(), cfg.vocab, d)?;
        }
        for l in 0..cfg.n_layers {
            for (n, r, c) in [("attn_q", q, d), ("attn_k", k, d), ("attn_v", k, d), ("attn_output", d, q),
                              ("ffn_gate", ff, d), ("ffn_up", ff, d), ("ffn_down", d, ff)] {
                mat(format!("blk.{l}.{n}.weight"), r, c)?;
            }
        }
        w += cfg.n_layers * (2 * round4k(d * 4) + 2 * round4k(cfg.d_head * 4) + round4k((q + 2 * k) * 4));
        let kv = round4k(cfg.n_layers * 2 * k * max_seq * 2);
        let nb = d + d / 16 + d.div_ceil(wave);
        let s = kv
            + [d * 4, nb * 4, (q + 2 * k) * 4, q * 4, q / 4, ff.next_multiple_of(wave) * 4, ff.div_ceil(16) * 4,
               cfg.vocab.next_multiple_of(wave) * 4, (max_seq + 1) * STEP_BYTES, DESC_HEAD + cfg.n_layers * DESC_LAYER, max_seq * cfg.d_head * 4, part_bytes(cfg, max_seq)]
                .iter().map(|b| round4k(*b)).sum::<usize>()
            + BatchBuffers::sizes(cfg).iter().map(|b| round4k(*b)).sum::<usize>();
        Ok((w, s))
    }

    /// Load a model. `modules` is normally `iara_kernels::MODULES`.
    ///
    /// Refuses to start when weights + state would push the card above 80 % of
    /// its memory.
    pub fn load(
        cfg: QuantConfig,
        src: &WeightSource,
        max_seq: usize,
        modules: &[(&str, &[u8])],
        wave_size: u32,
    ) -> Result<Self, String> {
        let wave = wave_size as usize;
        let err = |e: iara_hip::HipError| e.to_string();
        let gpu = GpuContext::new(0, modules, wave_size).map_err(err)?;
        let max_seq = max_seq.min(cfg.max_context);
        let (d, q, k, ff) = (cfg.d_model, cfg.n_heads * cfg.d_head, cfg.n_kv_heads * cfg.d_head, cfg.d_ff);
        if cfg.d_head != 64 && cfg.d_head != 128 || d % wave != 0 || ff % 16 != 0 {
            return Err(format!("unsupported dimensions: {cfg:?}"));
        }
        let (weight_bytes, state_bytes) = Self::required_bytes(&cfg, src, max_seq, wave)?;
        let (free, total) = iara_hip::device::mem_info().map_err(err)?;
        let after = total - free + weight_bytes + state_bytes;
        if after > total / 10 * 8 {
            return Err(format!(
                "model needs {:.2} GB (weights {:.2}, context {max_seq}: {:.2}) but only {:.2} GB fit under 80 % of the card",
                (weight_bytes + state_bytes) as f64 / 1e9, weight_bytes as f64 / 1e9, state_bytes as f64 / 1e9,
                (total / 10 * 8).saturating_sub(total - free) as f64 / 1e9,
            ));
        }
        let wbase = gpu.alloc_bytes(weight_bytes).map_err(err)?;
        let sbase = gpu.alloc_bytes(state_bytes).map_err(err)?;
        let mut wa = Arena { base: wbase, used: 0, cap: weight_bytes };
        let mut sa = Arena { base: sbase, used: 0, cap: state_bytes };

        let put_f32 = |a: &mut Arena, v: &[f32]| -> Result<GpuPtr, String> {
            let p = a.take(v.len() * 4);
            // SAFETY: `take` reserved v.len() floats.
            unsafe { gpu.copy_h2d(v, p).map_err(err)? };
            Ok(p)
        };
        let put_matrix = |a: &mut Arena, name: &str, r: usize, c: usize| -> Result<DevMatrix, String> {
            let m = src.matrix(name, r, c)?;
            let packed = qpack::pack_matrix(m.q, &m.bytes, r, c, wave, PACK_THREADS);
            let ptr = a.take(packed.len() * 4);
            // SAFETY: plain u32 data viewed as bytes; `take` reserved the space.
            unsafe {
                let bytes = std::slice::from_raw_parts(packed.as_ptr() as *const u8, packed.len() * 4);
                gpu.copy_h2d_bytes(bytes, ptr).map_err(err)?;
            }
            Ok(DevMatrix { ptr, q: m.q })
        };

        let embed = put_matrix(&mut wa, "token_embd.weight", cfg.vocab, d)?;
        let head = if src.has("output.weight") {
            put_matrix(&mut wa, "output.weight", cfg.vocab, d)?
        } else {
            embed
        };
        let norm_out = put_f32(&mut wa, &src.vector("output_norm.weight", d)?)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let n = |s: &str| format!("blk.{l}.{s}");
            let bias = if src.has(&n("attn_q.bias")) {
                let mut b = src.vector(&n("attn_q.bias"), q)?;
                b.extend(src.vector(&n("attn_k.bias"), k)?);
                b.extend(src.vector(&n("attn_v.bias"), k)?);
                put_f32(&mut wa, &b)?
            } else {
                GpuPtr::null()
            };
            let (q_norm, k_norm) = if src.has(&n("attn_q_norm.weight")) {
                (put_f32(&mut wa, &src.vector(&n("attn_q_norm.weight"), cfg.d_head)?)?,
                 put_f32(&mut wa, &src.vector(&n("attn_k_norm.weight"), cfg.d_head)?)?)
            } else {
                (GpuPtr::null(), GpuPtr::null())
            };
            layers.push(QLayer {
                norm_in: put_f32(&mut wa, &src.vector(&n("attn_norm.weight"), d)?)?,
                norm_ffn: put_f32(&mut wa, &src.vector(&n("ffn_norm.weight"), d)?)?,
                q: put_matrix(&mut wa, &n("attn_q.weight"), q, d)?,
                k: put_matrix(&mut wa, &n("attn_k.weight"), k, d)?,
                v: put_matrix(&mut wa, &n("attn_v.weight"), k, d)?,
                o: put_matrix(&mut wa, &n("attn_output.weight"), d, q)?,
                gate: put_matrix(&mut wa, &n("ffn_gate.weight"), ff, d)?,
                up: put_matrix(&mut wa, &n("ffn_up.weight"), ff, d)?,
                down: put_matrix(&mut wa, &n("ffn_down.weight"), d, ff)?,
                bias,
                q_norm,
                k_norm,
            });
        }

        // RoPE table: [position][d_head / 2][cos, sin].
        let half = cfg.d_head / 2;
        let mut rope_table = Vec::with_capacity(max_seq * cfg.d_head);
        for p in 0..max_seq {
            for i in 0..half {
                let a = p as f64 * (cfg.rope_base as f64).powf(-(2.0 * i as f64) / cfg.d_head as f64);
                rope_table.push(a.cos() as f32);
                rope_table.push(a.sin() as f32);
            }
        }
        let rope = put_f32(&mut sa, &rope_table)?;
        let nb = d + d / 16 + d.div_ceil(wave);
        let [bx, bqkv, bq, batt, bgu, bxb, bxs] = BatchBuffers::sizes(&cfg).map(|b| sa.take(b));
        let step_kernel = step_kernel_for(&layers, embed, head, cfg.d_head);
        let mut me = Self {
            batch: BatchBuffers { x: bx, qkv: bqkv, q: bq, att: batt, gu: bgu, xb: bxb, xs: bxs },
            x: sa.take(d * 4),
            nb: sa.take(nb * 4),
            qkv: sa.take((q + 2 * k) * 4),
            att: sa.take(q * 4),
            att16: sa.take(q / 4),
            h: sa.take(ff.next_multiple_of(wave) * 4),
            h16: sa.take(ff.div_ceil(16) * 4),
            logits: sa.take(cfg.vocab.next_multiple_of(wave) * 4),
            steps: sa.take((max_seq + 1) * STEP_BYTES),
            desc: sa.take(DESC_HEAD + cfg.n_layers * DESC_LAYER),
            trace: GpuPtr::null(),
            part: sa.take(part_bytes(&cfg, max_seq)),
            kv: sa.take(cfg.n_layers * 2 * k * max_seq * 2),
            rope,
            cfg,
            gpu,
            wave,
            allocs: vec![wbase, sbase],
            weight_bytes,
            state_bytes,
            layers,
            embed,
            head,
            norm_out,
            max_seq,
            len: 0,
            step_kernel,
            step_groups: STEP_GROUPS,
            long_context: 1024,
            step_seconds: 0.0,
            cancelled_steps: 0,
            tuning: WaveTuning::default(),
            min_batch: 3,
            profile: None,
        };
        // SAFETY: the counters are the first ATTN_COUNTERS words of `part`.
        unsafe { me.gpu.copy_h2d_bytes(&vec![0u8; ATTN_COUNTERS * 4], me.part).map_err(err)? };
        me.upload_descriptor()?;
        me.reset()?;
        Ok(me)
    }

    /// Architecture of the loaded model.
    pub fn config(&self) -> &QuantConfig {
        &self.cfg
    }

    /// Device bytes held: `(weights, state)`.
    pub fn vram_bytes(&self) -> (usize, usize) {
        (self.weight_bytes, self.state_bytes)
    }

    /// Context length the KV cache was sized for.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Tokens currently in the KV cache.
    pub fn cache_len(&self) -> usize {
        self.len
    }

    /// Forget the current sequence.
    pub fn reset(&mut self) -> Result<(), String> {
        self.rewind(0)
    }

    /// Keep the first `len` cached tokens and drop the rest.
    pub fn rewind(&mut self, len: usize) -> Result<(), String> {
        let top = self.len.max(len);
        self.len = len;
        // The argmax of a step is an atomic max: its slots must start at zero.
        let n = if top == len { self.max_seq + 1 - len } else { top + 1 - len + 1 }.min(self.max_seq + 1 - len);
        let zeros = vec![0u8; n * STEP_BYTES];
        unsafe { self.gpu.copy_h2d_bytes(&zeros, offset(self.steps, len * STEP_BYTES)).map_err(|e| e.to_string()) }
    }

    /// Write the device-side description of the model used by `qi_step`.
    fn upload_descriptor(&self) -> Result<(), String> {
        let c = &self.cfg;
        let k = c.n_kv_heads * c.d_head;
        let mut b: Vec<u8> = Vec::with_capacity(DESC_HEAD + self.layers.len() * DESC_LAYER);
        let ptrs = |b: &mut Vec<u8>, v: &[GpuPtr]| v.iter().for_each(|p| b.extend((p.0 as u64).to_le_bytes()));
        let ints = |b: &mut Vec<u8>, v: &[usize]| v.iter().for_each(|i| b.extend((*i as u32).to_le_bytes()));
        ptrs(&mut b, &[self.steps, self.embed.ptr, self.head.ptr, self.layers[0].norm_in, self.x, self.nb, self.qkv,
                       self.att, self.att16, self.h, self.h16, self.logits, self.rope, self.trace, self.part]);
        ints(&mut b, &[self.layers.len(), c.d_model, c.n_heads * c.d_head, k, c.d_ff, c.vocab,
                       c.n_heads | c.n_kv_heads << 8 | c.d_head << 16, self.max_seq, self.embed.q as usize,
                       self.head.q as usize, c.eps.to_bits() as usize, 0]);
        assert_eq!(b.len(), DESC_HEAD);
        let kv_layer = 2 * k * self.max_seq * 2;
        for (l, y) in self.layers.iter().enumerate() {
            let next = self.layers.get(l + 1).map_or(self.norm_out, |n| n.norm_in);
            let kc = offset(self.kv, l * kv_layer);
            ptrs(&mut b, &[y.q.ptr, y.k.ptr, y.v.ptr, y.o.ptr, y.gate.ptr, y.up.ptr, y.down.ptr, y.bias, y.norm_ffn,
                           next, y.q_norm, y.k_norm, kc, offset(kc, kv_layer / 2)]);
            ints(&mut b, &[y.q.q as usize | (y.k.q as usize) << 8 | (y.v.q as usize) << 16, y.o.q as usize,
                           y.gate.q as usize | (y.up.q as usize) << 8, y.down.q as usize]);
        }
        // SAFETY: `desc` was sized for exactly this layout.
        unsafe { self.gpu.copy_h2d_bytes(&b, self.desc).map_err(|e| e.to_string()) }
    }

    /// Run `steps` greedy tokens after `token` and return the mean microseconds each
    /// stage of the single-launch step takes on the device, summed over the layers:
    /// `[embed, qkv, attention, out, gate+up, down, head]`.
    pub fn stage_profile(&mut self, token: u32, steps: usize) -> Result<[f64; 7], String> {
        let n = self.layers.len() * 5 + 3;
        let buf = self.gpu.alloc_bytes(n * 8).map_err(|e| e.to_string())?;
        self.trace = buf;
        self.upload_descriptor()?;
        let mut sum = [0.0; 7];
        let mut tok = token;
        for _ in 0..steps {
            tok = self.feed(&[tok]);
            let mut raw = vec![0i32; n * 2];
            // SAFETY: `buf` holds n u64 timestamps; the step has completed.
            unsafe { self.gpu.copy_d2h_i32(buf, &mut raw).map_err(|e| e.to_string())? };
            let t: Vec<u64> = raw.chunks_exact(2).map(|c| c[0] as u32 as u64 | (c[1] as u32 as u64) << 32).collect();
            for (i, w) in t.windows(2).enumerate() {
                let stage = if i == 0 { 0 } else if i == n - 2 { 6 } else { 1 + (i - 1) % 5 };
                sum[stage] += w[1].saturating_sub(w[0]) as f64 / 100.0;
            }
        }
        self.trace = GpuPtr::null();
        self.upload_descriptor()?;
        // SAFETY: allocated above, no longer referenced by the descriptor.
        unsafe { self.gpu.free(buf).map_err(|e| e.to_string())? };
        Ok(sum.map(|s| s / steps as f64))
    }

    /// One decode step for the token in `steps[len]`: a single launch when the
    /// GPU can host it, separate kernels otherwise. Returns the next token.
    fn decode_step(&mut self) -> u32 {
        let pos = self.len;
        if self.step_groups > 0 && self.profile.is_none() {
            assert!(pos < self.max_seq, "context of {} tokens is full", self.max_seq);
            let t0 = std::time::Instant::now();
            let kernel = self.step_kernel[(pos >= self.long_context) as usize];
            self.launch(kernel, "step", self.step_groups, 256, Args::new()
                .ptr(self.desc.0 as *const u8).dim(pos));
            // HIP waits by spinning: sleep through most of the step first.
            let nap = self.step_seconds * 0.85 - 2e-4;
            if nap > 1e-3 {
                std::thread::sleep(std::time::Duration::from_secs_f64(nap));
            }
            // Record `pos` (key, barrier counter, state) and the key of `pos + 1`.
            let mut r = [0i32; 6];
            // SAFETY: records pos and pos + 1 exist.
            unsafe { self.gpu.copy_d2h_i32(offset(self.steps, pos * STEP_BYTES), &mut r).expect("step readback") };
            if r[3] == 1 {
                let s = t0.elapsed().as_secs_f64();
                self.step_seconds = if self.step_seconds == 0.0 { s } else { s.min(self.step_seconds * 1.02) };
                self.len += 1;
                return !(r[4] as u32);
            }
            self.cancelled_steps += 1;
        }
        self.queue_step();
        self.read_next()
    }

    fn launch(&mut self, name: &'static str, tag: &'static str, groups: usize, lanes: usize, mut args: Args) {
        let t0 = self.profile.is_some().then(std::time::Instant::now);
        // SAFETY: every caller below passes the argument list of `name` in
        // qinfer.hip with buffers sized in `required_bytes`.
        unsafe {
            self.gpu.qinfer_launch(name, groups as u32, lanes as u32, &mut args)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        if let (Some(t0), Some(p)) = (t0, self.profile.as_mut()) {
            self.gpu.synchronize().expect("sync");
            let e = p.entry(tag).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += t0.elapsed().as_secs_f64() * 1e6;
        }
    }

    /// Queue one decode step for the token stored in `steps[pos]`, where `pos`
    /// is the current cache length. The argmax lands in `steps[pos + 1]`.
    fn queue_step(&mut self) {
        let pos = self.len;
        assert!(pos < self.max_seq, "context of {} tokens is full", self.max_seq);
        let c = self.cfg.clone();
        let (d, q, k, ff, w) = (c.d_model, c.n_heads * c.d_head, c.n_kv_heads * c.d_head, c.d_ff, self.wave);
        let t = self.tuning;
        let f = |p: GpuPtr| p.0 as *const f32;
        let m = |p: GpuPtr| p.0 as *mut f32;
        let first = self.layers[0].norm_in;
        self.launch("qi_embed", "embed", d.div_ceil(w), w, Args::new()
            .ptr(f(self.steps)).dim(pos).i32(self.embed.q as i32).ptr(f(self.embed.ptr)).dim(d)
            .ptr(f(first)).ptr_mut(m(self.x)).ptr_mut(m(self.nb)));
        let kv_layer = 2 * k * self.max_seq * 2;
        for l in 0..self.layers.len() {
            let y = self.layers[l];
            let next = self.layers.get(l + 1).map_or(self.norm_out, |n| n.norm_in);
            let types = y.q.q as i32 | (y.k.q as i32) << 8 | (y.v.q as i32) << 16;
            self.launch("qi_qkv", "qkv", (q + 2 * k) / w, t.qkv * w, Args::new()
                .ptr(f(self.nb)).dim(d).f32(c.eps).ptr(f(y.q.ptr)).ptr(f(y.k.ptr)).ptr(f(y.v.ptr))
                .i32(types).dim(q).dim(k).ptr(f(y.bias)).ptr_mut(m(self.qkv)));
            let kc = offset(self.kv, l * kv_layer);
            let vc = offset(kc, kv_layer / 2);
            let dims = c.n_heads | c.n_kv_heads << 8 | c.d_head << 16;
            self.launch("qi_attn", "attn", STEP_GROUPS, 256, Args::new()
                .ptr(f(self.qkv)).dim(dims).ptr(f(y.q_norm)).ptr(f(y.k_norm)).f32(c.eps).ptr(f(self.rope))
                .ptr_mut(m(kc)).ptr_mut(m(vc)).dim(self.max_seq).dim(pos).ptr_mut(m(self.part)).ptr_mut(m(self.att)).ptr_mut(m(self.att16)));
            self.launch("qi_proj_residual", "out", d.div_ceil(w), t.out * w, Args::new()
                .ptr(f(self.att)).ptr(f(self.att16)).dim(q).ptr(f(y.o.ptr)).i32(y.o.q as i32)
                .ptr_mut(m(self.x)).ptr(f(y.norm_ffn)).dim(d).ptr_mut(m(self.nb)));
            self.launch("qi_gate_up", "gate_up", ff.div_ceil(w), 2 * t.gate_up * w, Args::new()
                .ptr(f(self.nb)).dim(d).f32(c.eps).ptr(f(y.gate.ptr)).ptr(f(y.up.ptr))
                .i32(y.gate.q as i32 | (y.up.q as i32) << 8).dim(ff).ptr_mut(m(self.h)).ptr_mut(m(self.h16)));
            self.launch("qi_proj_residual", "down", d.div_ceil(w), t.down * w, Args::new()
                .ptr(f(self.h)).ptr(f(self.h16)).dim(ff).ptr(f(y.down.ptr)).i32(y.down.q as i32)
                .ptr_mut(m(self.x)).ptr(f(next)).dim(d).ptr_mut(m(self.nb)));
        }
        self.len += 1;
        self.queue_head();
    }

    /// `Y[t][col] = X[t] * W^T` for the batch currently in `xb`.
    #[allow(clippy::too_many_arguments)]
    fn batch_mul(&mut self, tag: &'static str, w: DevMatrix, cols: usize, t: usize, rows: usize, bias: GpuPtr,
                 y: GpuPtr, ldy: usize, add: bool) {
        let names = match w.q {
            QType::Q4K => ["qb_mul_q4k", "qb_mul_q4k_split"],
            QType::Q6K => ["qb_mul_q6k", "qb_mul_q6k_split"],
            QType::Q4_0 => ["qb_mul_q4_0", "qb_mul_q4_0_split"],
            QType::Q8_0 => ["qb_mul_q8_0", "qb_mul_q8_0_split"],
            QType::BF16 => ["qb_mul_bf16", "qb_mul_bf16_split"],
            QType::F16 => ["qb_mul_f16", "qb_mul_f16_split"],
        };
        let tiles = t.div_ceil(TOKEN_TILE);
        // Few tokens: several waves share a token tile (`QB_SPLIT`).
        let split = tiles <= self.tuning.split_tiles;
        let name = names[split as usize];
        let waves = if split { tiles.min(2) } else { tiles.min(self.tuning.batch) };
        let lanes = waves * self.wave * if split { 4 } else { 1 };
        let b = self.batch;
        self.launch(name, tag, rows.div_ceil(self.wave) * tiles.div_ceil(waves), lanes, Args::new()
            .ptr(b.xb.0 as *const u32).ptr(b.xs.0 as *const f32).dim(cols).dim(t).ptr(w.ptr.0 as *const u32).dim(rows)
            .ptr(bias.0 as *const f32).ptr_mut(y.0 as *mut f32).dim(ldy).i32(add as i32));
    }

    /// Queue `t` tokens (already in `steps`) through the batched kernels. The
    /// output layer runs only when `last` is set, for the final token.
    fn queue_batch(&mut self, t: usize, last: bool) {
        let pos = self.len;
        let c = self.cfg.clone();
        let (d, q, k, ff, w) = (c.d_model, c.n_heads * c.d_head, c.n_kv_heads * c.d_head, c.d_ff, self.wave);
        let f = |p: GpuPtr| p.0 as *const f32;
        let m = |p: GpuPtr| p.0 as *mut f32;
        let b = self.batch;
        let tp = t.next_multiple_of(TOKEN_TILE);
        let dims = c.n_heads | c.n_kv_heads << 8 | c.d_head << 16;
        let null = GpuPtr::null();
        let attn_waves = t.div_ceil(w).min(self.tuning.batch_attn);
        let groups = (t * d).div_ceil(256).min(1280);
        self.launch("qb_embed", "b_embed", groups, 256, Args::new()
            .ptr(f(self.steps)).dim(pos).dim(t).i32(self.embed.q as i32).ptr(f(self.embed.ptr)).dim(d).ptr_mut(m(b.x)));
        let kv_layer = 2 * k * self.max_seq * 2;
        for l in 0..self.layers.len() {
            let y = self.layers[l];
            let input = |me: &mut Self, a: GpuPtr, wn: GpuPtr, cols: usize, mode: i32| {
                me.launch("qb_input", "b_input", tp, 256, Args::new()
                    .ptr(f(a)).ptr(f(wn)).f32(c.eps).dim(cols).dim(t).i32(mode).ptr_mut(m(b.xb)).ptr_mut(m(b.xs)));
            };
            let col = |p: GpuPtr, n: usize| if p.is_null() { p } else { offset(p, n * 4) };
            input(self, b.x, y.norm_in, d, 0);
            let ld = q + 2 * k;
            self.batch_mul("b_qkv", y.q, d, t, q, y.bias, b.qkv, ld, false);
            self.batch_mul("b_qkv", y.k, d, t, k, col(y.bias, q), offset(b.qkv, q * 4), ld, false);
            self.batch_mul("b_qkv", y.v, d, t, k, col(y.bias, q + k), offset(b.qkv, (q + k) * 4), ld, false);
            let kc = offset(self.kv, l * kv_layer);
            let vc = offset(kc, kv_layer / 2);
            self.launch("qb_rope", "b_rope", t * (c.n_heads + c.n_kv_heads), 128.max(c.d_head), Args::new()
                .ptr(f(b.qkv)).dim(dims).ptr(f(y.q_norm)).ptr(f(y.k_norm)).f32(c.eps).ptr(f(self.rope))
                .ptr_mut(m(kc)).ptr_mut(m(vc)).dim(self.max_seq).dim(pos).dim(t).ptr_mut(m(b.q)));
            self.launch("qb_attn", "b_attn", c.n_heads * t.div_ceil(w).div_ceil(attn_waves), attn_waves * w, Args::new()
                .ptr(f(b.q)).ptr(f(kc)).ptr(f(vc)).dim(dims).dim(self.max_seq).dim(pos).dim(t).ptr_mut(m(b.att)));
            input(self, b.att, null, q, 2);
            self.batch_mul("b_out", y.o, q, t, d, null, b.x, d, true);
            input(self, b.x, y.norm_ffn, d, 0);
            self.batch_mul("b_gate_up", y.gate, d, t, ff, null, b.gu, 2 * ff, false);
            self.batch_mul("b_gate_up", y.up, d, t, ff, null, offset(b.gu, ff * 4), 2 * ff, false);
            input(self, b.gu, null, ff, 1);
            self.batch_mul("b_down", y.down, ff, t, d, null, b.x, d, true);
        }
        self.len += t;
        if last {
            self.launch("qb_last", "b_last", d.div_ceil(w), w, Args::new()
                .ptr(f(offset(b.x, (t - 1) * d * 4))).ptr(f(self.norm_out)).dim(d).ptr_mut(m(self.x)).ptr_mut(m(self.nb)));
            self.queue_head();
        }
    }

    /// Queue the output layer for the hidden state in the norm buffer.
    fn queue_head(&mut self) {
        let (d, vocab, w) = (self.cfg.d_model, self.cfg.vocab, self.wave);
        self.launch("qi_head", "head", vocab.div_ceil(w), self.tuning.head * w, Args::new()
            .ptr(self.nb.0 as *const f32).dim(d).f32(self.cfg.eps).ptr(self.head.ptr.0 as *const u32)
            .i32(self.head.q as i32).dim(vocab).ptr_mut(self.logits.0 as *mut f32)
            .ptr_mut(self.steps.0 as *mut u64).dim(self.len));
    }

    /// Run the model over `tokens` (appended to the cached sequence) and return
    /// the greedy next token.
    pub fn feed(&mut self, tokens: &[u32]) -> u32 {
        assert!(!tokens.is_empty(), "feed needs at least one token");
        assert!(self.len + tokens.len() <= self.max_seq, "context of {} tokens is full", self.max_seq);
        if (2..self.min_batch).contains(&tokens.len()) {
            // One at a time: a step writes its argmax where the next token goes.
            return tokens.iter().fold(0, |_, t| self.feed(std::slice::from_ref(t)));
        }
        let mut keys = Vec::with_capacity(tokens.len() * STEP_BYTES);
        for &t in tokens {
            assert!((t as usize) < self.cfg.vocab, "token {t} outside the vocabulary");
            keys.extend_from_slice(&((1u64 << 32) | (!t) as u64).to_le_bytes());
            keys.extend_from_slice(&[0u8; 8]);
        }
        // SAFETY: `steps` has max_seq + 1 slots and the range was checked above.
        unsafe { self.gpu.copy_h2d_bytes(&keys, offset(self.steps, self.len * STEP_BYTES)).expect("token upload") };
        if tokens.len() < self.min_batch {
            return self.decode_step();
        } else {
            let mut left = tokens.len();
            while left > 0 {
                let t = left.min(UBATCH);
                left -= t;
                self.queue_batch(t, left == 0);
            }
        }
        self.read_next()
    }

    /// Wait for the queued work and read the argmax after the last cached token.
    pub fn read_next(&mut self) -> u32 {
        let mut v = [0i32; 2];
        unsafe { self.gpu.copy_d2h_i32(offset(self.steps, self.len * STEP_BYTES), &mut v).expect("argmax readback") };
        !(v[0] as u32)
    }

    /// Logits after the last cached token.
    pub fn read_logits(&mut self) -> Vec<f32> {
        let mut v = vec![0.0f32; self.cfg.vocab];
        unsafe { self.gpu.copy_d2h(self.logits, &mut v).expect("logits readback") };
        v
    }

    /// Block until all queued GPU work is done.
    pub fn synchronize(&self) {
        self.gpu.synchronize().expect("sync");
    }
}

impl Drop for QuantModel {
    fn drop(&mut self) {
        let _ = self.gpu.synchronize();
        for p in self.allocs.drain(..) {
            // SAFETY: allocated in `load`, freed exactly once.
            unsafe {
                let _ = self.gpu.free(p);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_names() {
        assert_eq!(hf_name("token_embd.weight"), "model.embed_tokens.weight");
        assert_eq!(hf_name("blk.12.attn_q.bias"), "model.layers.12.self_attn.q_proj.bias");
        assert_eq!(hf_name("blk.0.ffn_norm.weight"), "model.layers.0.post_attention_layernorm.weight");
        assert_eq!(hf_name("blk.3.attn_k_norm.weight"), "model.layers.3.self_attn.k_norm.weight");
    }
}
