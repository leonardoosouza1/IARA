//! Quantised inference engine: weights stay in their file encoding (Q4_K, Q6_K,
//! Q4_0, Q8_0, BF16, F16) from disk to the kernels.
//!
//! [`QuantModel`] runs Qwen2 / Qwen3 / Llama style decoders (pre-RMSNorm, RoPE,
//! grouped-query attention, SwiGLU) on the kernels of `kernels/qinfer.hip`. One
//! decode step is five launches per layer plus one for the embedding and one for
//! the output layer; the argmax is computed on the device.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use iara_ckpt::{GgmlType, GgufFile, GgufValue, SafetensorsFile, SfDType, dequantize_to_f32};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_train::HfModelConfig;

use crate::qint8;
use crate::qpack::{self, QType};
use crate::pack_cache::{self, CacheKey, CacheMode, PlanEntry};
use crate::staging::Staging;

pub mod seqs;
use seqs::{MultiBuffers, SeqSlot};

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
        if d_model == 0 || n_heads == 0 {
            return Err(format!("GGUF: embedding_length {d_model} and head_count {n_heads} must be positive"));
        }
        if embd.shape.len() != 2 || embd.shape[0] != d_model as u64 {
            return Err(format!("GGUF: token_embd.weight has shape {:?}, expected [{d_model}, vocab]", embd.shape));
        }
        let cfg = Self {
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
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Reject sizes that are zero, inconsistent or absurd (the file may be hostile).
    pub fn validate(&self) -> Result<(), String> {
        let c = self;
        let ok = (1..=1024).contains(&c.n_layers)
            && (1..=1 << 16).contains(&c.d_model)
            && (1..=1024).contains(&c.n_heads)
            && (1..=c.n_heads).contains(&c.n_kv_heads)
            && c.n_heads % c.n_kv_heads == 0
            && (1..=1024).contains(&c.d_head)
            && (1..=1 << 20).contains(&c.d_ff)
            && (1..=1 << 22).contains(&c.vocab)
            && c.max_context >= 1
            && c.eps.is_finite()
            && c.eps > 0.0
            && c.rope_base.is_finite()
            && c.rope_base > 0.0;
        if !ok { return Err(format!("unsupported or invalid model dimensions: {c:?}")); }
        // RoPE rotates pairs of channels (`half = d_head / 2` divides the row index of
        // permuted llama Q/K rows): an odd or unit head size has no pairs.
        if c.d_head < 2 || c.d_head % 2 != 0 {
            return Err(format!("head size {} is not an even number of at least 2 (RoPE rotates pairs of channels)", c.d_head));
        }
        norm_buffer_floats(c.d_model, 32)?;
        Ok(())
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
        match f.meta("tokenizer.ggml.add_bos_token") {
            Some(GgufValue::Bool(b)) => Some(*b),
            _ => None,
        },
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
    /// When set, `bytes` are HuggingFace rows of this dtype still to be converted to `q`
    /// (row by row while packing, so the whole matrix never exists as f32).
    convert: Option<SfDType>,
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

    /// Map the pages of a GGUF tensor in one call before it is read (see
    /// [`GgufFile::populate`]); no-op for HuggingFace sources.
    fn populate(&self, name: &str) {
        if let Self::Gguf(f) = self {
            f.populate(name);
        }
    }

    /// Let the pages of a tensor that is now on the GPU leave host memory.
    fn release(&self, name: &str) {
        if let Self::Gguf(f) = self {
            f.release(name);
        }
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

    /// Shape of the HuggingFace tensor of GGUF name `name`, if a shard has it.
    fn hf_shape(shards: &[SafetensorsFile], name: &str) -> Option<Vec<usize>> {
        let hf = hf_name(name);
        shards.iter().find_map(|s| s.tensor_info(&hf).ok().map(|i| i.shape.clone()))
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

    /// llama.cpp stores Q and K of `llama` models with the rows of each head reordered
    /// for a RoPE that rotates neighbours (0,1), (2,3), ...; the kernels rotate
    /// (i, i + d_head/2) as the original checkpoints do.
    fn permuted_rows(&self, name: &str) -> bool {
        matches!(self, Self::Gguf(f) if f.architecture() == Some("llama"))
            && (name.contains(".attn_q.") || name.contains(".attn_k."))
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
                gguf_matrix_shape(name, &i.shape, rows, cols)?;
                let raw = f.tensor_data(name).map_err(|e| e.to_string())?;
                if i.ggml_type == GgmlType::F32 {
                    let v = dequantize_to_f32(raw, i.ggml_type, rows * cols).map_err(|e| e.to_string())?;
                    return Ok(RawMatrix { q, bytes: qpack::quantize_parallel(q, &v, PACK_THREADS).into(), convert: None });
                }
                Ok(RawMatrix { q, bytes: raw.into(), convert: None })
            }
            Self::Hf { shards, .. } => {
                let (t, raw) = Self::hf_tensor(shards, name)?;
                // safetensors order: [out, in] = [rows, cols]; a transposed matrix is refused.
                if let Some(shape) = Self::hf_shape(shards, name) {
                    if shape != [rows, cols] {
                        return Err(format!("{name}: shape {shape:?}, expected [{rows}, {cols}]"));
                    }
                }
                if t == SfDType::BF16 && q == QType::BF16 {
                    return Ok(RawMatrix { q, bytes: raw.into(), convert: None });
                }
                let width = match t {
                    SfDType::F32 => 4,
                    SfDType::BF16 | SfDType::F16 => 2,
                    #[allow(unreachable_patterns)]
                    other => return Err(format!("unsupported safetensors dtype {other:?}")),
                };
                if raw.len() != rows * cols * width {
                    return Err(format!("{name}: {} elements, expected {rows}x{cols}", raw.len() / width));
                }
                Ok(RawMatrix { q, bytes: raw.into(), convert: Some(t) })
            }
        }
    }
}

/// Undo the row order of [`WeightSource::permuted_rows`]: row `2j + b` of a head goes to
/// `b * d_head/2 + j`. `row` is the size of one row in elements of `data`.
fn unpermute_rows<T: Copy>(data: &[T], row: usize, d_head: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(data.len());
    for head in data.chunks_exact(d_head * row) {
        for r in 0..d_head {
            let from = 2 * (r % (d_head / 2)) + r / (d_head / 2);
            out.extend_from_slice(&head[from * row..(from + 1) * row]);
        }
    }
    out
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
    /// Batched attention kernel, see [`AttnMode`]. The grouped kernels are designed to
    /// give the same bits as `qb_attn` (checked by tests/attn_gqa_gpu.rs); off until that
    /// test has passed on the card.
    pub attn_gqa: AttnMode,
    /// Grouped attention: query tiles per workgroup (0 = as many as keep the workgroup at
    /// 8 waves or fewer).
    pub attn_gqa_tiles: usize,
}

impl Default for WaveTuning {
    fn default() -> Self {
        Self { qkv: 5, gate_up: 5, out: 8, down: 10, head: 2, batch: 8, batch_attn: 1, split_tiles: 2, attn_gqa: AttnMode::PerHead, attn_gqa_tiles: 0 }
    }
}

/// Prompt (batched) attention kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnMode {
    /// `qb_attn`: a workgroup holds query tiles of one head; every query head reads the
    /// K/V of its KV head again.
    PerHead,
    /// `qb_attn_gqa`: a workgroup holds the query heads that share one KV head and loads
    /// tiles of K/V into LDS once for all of them.
    Lds,
    /// `qb_attn_grp`: the same grouping, K/V through scalar loads (the scalar cache is
    /// shared by the waves of the group).
    Group,
}

impl AttnMode {
    /// From the command-line number: 0 per head, 1 LDS, 2 grouped scalar.
    pub fn from_index(i: usize) -> Option<Self> {
        [Self::PerHead, Self::Lds, Self::Group].get(i).copied()
    }
}

/// Most waves per workgroup of the prompt attention kernels (`QB_ATTN_WAVES`).
pub fn max_attn_waves(wave: usize) -> usize {
    if wave == 64 { 8 } else { 16 }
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

/// Tokens per verification step (`K` of the `qv_step_*` kernels).
pub const VERIFY_TOKENS: usize = 4;

/// State of the multi-token step: what `qi_step` uses, times [`VERIFY_TOKENS`].
#[derive(Clone, Copy, Debug)]
struct VerifyBuffers {
    /// Step records: the tokens, then their argmax results.
    steps: GpuPtr,
    x: GpuPtr,
    nb: GpuPtr,
    qkv: GpuPtr,
    att: GpuPtr,
    att16: GpuPtr,
    h: GpuPtr,
    h16: GpuPtr,
    logits: GpuPtr,
    part: GpuPtr,
    desc: GpuPtr,
}

impl VerifyBuffers {
    fn sizes(c: &QuantConfig, max_seq: usize, wave: usize) -> [usize; 11] {
        let (d, q, k) = (c.d_model, c.n_heads * c.d_head, c.n_kv_heads * c.d_head);
        // `load` has checked the size (norm_buffer_floats); the same formula.
        let nb = (d + d / 16 + d.div_ceil(wave)).next_multiple_of(16);
        let per_token = [2 * STEP_BYTES, d * 4, nb * 4, (q + 2 * k) * 4, q * 4, q / 4, c.d_ff * 4, c.d_ff / 4,
                         c.vocab.next_multiple_of(wave) * 4, part_bytes(c, max_seq)];
        let mut s = [DESC_HEAD + c.n_layers * DESC_LAYER; 11];
        for (s, b) in s.iter_mut().zip(per_token) {
            *s = b * VERIFY_TOKENS;
        }
        s
    }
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

/// `qb_mul8_*` kernels (plain, split) of an encoding, if it has them. Their input
/// (`qb_input8`) fits the buffers of the f16 path: see [`qint8::xb_bytes`].
fn int8_kernels(q: QType) -> Option<[&'static str; 2]> {
    Some(match q {
        QType::Q4K => ["qb_mul8_q4k", "qb_mul8_q4k_split"],
        QType::Q6K => ["qb_mul8_q6k", "qb_mul8_q6k_split"],
        QType::Q4_0 => ["qb_mul8_q4_0", "qb_mul8_q4_0_split"],
        QType::Q8_0 => ["qb_mul8_q8_0", "qb_mul8_q8_0_split"],
        QType::Q5K => ["qb_mul8_q5k", "qb_mul8_q5k_split"],
        QType::Q5_0 => ["qb_mul8_q5_0", "qb_mul8_q5_0_split"],
        QType::BF16 | QType::F16 => return None,
    })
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
    verify: VerifyBuffers,
    /// Step records at or beyond this index are zero.
    dirty: usize,
    /// Variants of the single-launch step for this model's encodings and head size:
    /// for short and for long contexts.
    step_kernel: [&'static str; 2],
    /// The same for the multi-token step.
    verify_kernel: [&'static str; 2],
    /// The same for the batched step over several sequences (`multi_fused`).
    rows_kernel: [&'static str; 2],
    /// Workgroups of the single-launch step (0 = separate kernels).
    pub step_groups: usize,
    /// Optional workgroup count by context position, `(from_pos, groups)` sorted by
    /// position (see [`set_step_table`](Self::set_step_table)); empty = `step_groups`
    /// everywhere.
    step_table: Vec<StepEntry>,
    /// Typical duration of a single-launch step, to sleep instead of spinning.
    step_seconds: f64,
    /// The same for a step of [`VERIFY_TOKENS`] tokens.
    verify_seconds: f64,
    /// The same for the batched step over several sequences (`multi_fused`).
    rows_seconds: f64,
    /// Position from which the long-context variant of the step is used.
    pub long_context: usize,
    /// Launches of the single-launch step that were cancelled because not all its
    /// workgroups got on the GPU at once (each retry counts again).
    pub cancelled_steps: u64,
    /// Decode steps that ran on the separate kernels after a cancelled launch. Those
    /// kernels split the sums across other wave counts, so from such a step on the logits
    /// may differ in the last bits from a run without one (the tokens in practice do not).
    pub fallback_steps: u64,
    /// Relaunches of a cancelled single-launch step before falling back to the separate
    /// kernels. A cancelled launch touched nothing, so a relaunch that succeeds gives the
    /// bits of an uncancelled step. 0 (default) = fall back at once, as before.
    pub step_retries: u32,
    /// Test hook: cancel the next this many single-launch steps on purpose (the host marks
    /// the step cancelled before launching it; the kernel returns at the handshake).
    pub force_cancels: u32,
    /// Waves per workgroup of the matrix kernels.
    pub tuning: WaveTuning,
    /// Prompts shorter than this run token by token.
    pub min_batch: usize,
    /// Batched prompt multiplies with int8 activations (`qb_input8` + `qb_mul8_*`) where
    /// every consumer of an input has an int8 kernel. Off by default: the activations are
    /// rounded per block of 32 columns, so logits differ from the f16 path.
    pub int8_prompt: bool,
    /// When set, every launch is followed by a sync and timed per kernel.
    pub profile: Option<HashMap<&'static str, (u64, f64)>>,
    /// Where the load spent its time and host memory (cumulative), for measurements.
    pub load_phases: Vec<LoadPhase>,
    /// Breakdown of the `weights` phase of the load (see [`LoadStats`]).
    pub load_stats: LoadStats,
    /// Caches of every sequence (empty until `set_sequences`); the entry of the active
    /// one is stale while it is active (its buffers are the fields above).
    seqs: Vec<SeqSlot>,
    /// Sequence whose buffers are `kv`, `steps`, `len`, `dirty`.
    active: usize,
    /// Buffers of `decode_batch`, allocated by `set_sequences`.
    multi: Option<MultiBuffers>,
    /// When set, `decode_batch` times its phases (wall clock, one extra sync per step before
    /// the logits copy); `None` (default) leaves the step as it is.
    pub multi_phases: Option<seqs::MultiPhases>,
    /// `decode_batch` runs the attention of all its rows in one launch per layer
    /// (`qd_attn_rows`, the jobs of `qi_attn` for each row) instead of a RoPE and an
    /// attention launch per row. Off by default.
    pub multi_attn_rows: bool,
    /// `decode_batch` with fewer rows than this runs each row on the single-sequence
    /// path. 0 (default) = never.
    pub multi_single_below: usize,
    /// `decode_batch` of at most [`VERIFY_TOKENS`] rows runs as ONE single-launch step for
    /// all of them (`qv_rows_step_*`: the K-token step with each token in its own sequence),
    /// on the buffers of `verify_greedy`. A cancelled launch is relaunched up to
    /// `step_retries` times, then the step runs on the batched kernels. Off by default.
    pub multi_fused: bool,
    /// Buffers of `multi_attn_rows`, allocated on its first use.
    multi_rows: Option<seqs::RowBuffers>,
}

/// What the `weights` phase of a load did with its time.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadStats {
    /// Host time filling the staging buffers (reading mapped pages, repacking, cache reads)
    /// and waiting for copies the fills did not hide.
    pub staging: crate::staging::StagingStats,
    /// Seconds of `MADV_POPULATE_READ` calls ([`LoadOptions::populate`]; 0 when off).
    pub populate_s: f64,
    /// Seconds spent in `GpuContext::new` (device selection + kernel modules).
    pub gpu_context_s: f64,
    /// Kernel modules loaded.
    pub modules: usize,
}

/// Kernel modules the quantised engine launches (`qinfer_launch`).
const QUANT_MODULES: [&str; 2] = ["qinfer", "qspec"];

/// One mark of [`QuantModel::load_phases`]: seconds since the load started and the
/// resident host memory at that point.
#[derive(Clone, Copy, Debug)]
pub struct LoadPhase {
    /// `gpu_context` (device + kernel modules), `weights` (matrices on the device),
    /// `state` (RoPE table, buffers, descriptors: load finished).
    pub name: &'static str,
    /// Seconds since the start of the load.
    pub seconds: f64,
    /// Anonymous resident memory (MB).
    pub rss_anon_mb: f64,
    /// File-backed resident memory (MB): mapped model pages and libraries.
    pub rss_file_mb: f64,
}

/// Bytes of one step record (`STEP_WORDS` in `qinfer.hip`).
const STEP_BYTES: usize = 16;
/// Bytes of `QiModel` and `QiLayer` in `qinfer.hip`.
const DESC_HEAD: usize = 15 * 8 + 12 * 4;
const DESC_LAYER: usize = 14 * 8 + 4 * 4;

/// Smallest specialised family of single-launch step kernels that covers every
/// encoding in `used`, by name stem (`step_k`, ..., `step_any`). The families and
/// their sets must match the `QI_STEPS` lines of qinfer.hip and qspec.hip. Every
/// family runs the same per-type code (`row_dot_t`); a smaller set only removes
/// cases from the runtime type switch, so the results are the same to the bit.
pub fn step_family(used: &[QType]) -> &'static str {
    let only = |set: &[QType]| used.iter().all(|q| set.contains(q));
    use QType::*;
    if only(&[Q4K, Q6K]) {
        "step_k"
    } else if only(&[Q5K, Q6K]) {
        "step_k5"
    } else if only(&[Q4K, Q5K, Q6K]) {
        "step_k456"
    } else if only(&[Q4_0]) {
        "step_q4_0"
    } else if only(&[Q8_0]) {
        "step_q8_0"
    } else if only(&[BF16]) {
        "step_bf16"
    } else if only(&[Q4K, Q6K, Q5_0, Q8_0]) {
        "step_mix"
    } else {
        "step_any"
    }
}

/// `qi_step_*`, `qv_step_*` and `qv_rows_step_*` kernels (short, long context) that cover
/// every encoding the model uses; with `generic` the all-encodings family.
fn step_kernels_for(layers: &[QLayer], embed: DevMatrix, head: DevMatrix, d_head: usize, generic: bool) -> [[&'static str; 2]; 3] {
    let mut used: Vec<QType> = layers.iter().flat_map(|l| [l.q.q, l.k.q, l.v.q, l.o.q, l.gate.q, l.up.q, l.down.q]).collect();
    used.extend([embed.q, head.q]);
    let family = if generic { "step_any" } else { step_family(&used) };
    macro_rules! names {
        ($n:literal) => {
            if d_head == 128 {
                [[concat!("qi_", $n, "_128"), concat!("qi_", $n, "_128_long")],
                 [concat!("qv_", $n, "_128"), concat!("qv_", $n, "_128_long")],
                 [concat!("qv_rows_", $n, "_128"), concat!("qv_rows_", $n, "_128_long")]]
            } else {
                [[concat!("qi_", $n, "_64"), concat!("qi_", $n, "_64_long")],
                 [concat!("qv_", $n, "_64"), concat!("qv_", $n, "_64_long")],
                 [concat!("qv_rows_", $n, "_64"), concat!("qv_rows_", $n, "_64_long")]]
            }
        };
    }
    match family {
        "step_k" => names!("step_k"),
        "step_k5" => names!("step_k5"),
        "step_k456" => names!("step_k456"),
        "step_q4_0" => names!("step_q4_0"),
        "step_q8_0" => names!("step_q8_0"),
        "step_bf16" => names!("step_bf16"),
        "step_mix" => names!("step_mix"),
        _ => names!("step_any"),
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

/// Query tiles per workgroup of the grouped attention kernels for `r` query heads per KV
/// head and `tiles` query tiles, or `None` to use `qb_attn` (option off, or `r` larger
/// than one workgroup of at most `max_waves` waves).
pub fn gqa_tiles(t: WaveTuning, r: usize, tiles: usize, max_waves: usize) -> Option<usize> {
    if t.attn_gqa == AttnMode::PerHead || r == 0 || r > max_waves {
        return None;
    }
    let want = if t.attn_gqa_tiles > 0 { t.attn_gqa_tiles } else { (8 / r).max(1) };
    Some(want.min(max_waves / r).min(tiles).max(1))
}

/// Launch of a grouped prompt attention kernel (`qb_attn_gqa` / `qb_attn_grp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GqaLaunch {
    /// Workgroups: KV heads x query-tile groups.
    pub blocks: usize,
    /// Threads per workgroup: `r` query heads x `tpg` tiles x wave.
    pub threads: usize,
    /// Query tiles per workgroup.
    pub tpg: usize,
}

/// Geometry of the grouped prompt attention for `t` tokens at position `pos`, checked on
/// the host before any launch: `Ok(None)` means "use `qb_attn`" (option off or the group
/// does not fit one workgroup). `q_bytes` / `att_bytes` are the sizes of the f16 query
/// buffer and the f32 output buffer. Errors instead of launching out of bounds: more
/// threads than the kernel's launch bound, a token not covered by a tile, query rows or
/// outputs past their buffers, or K/V rows past the cache (`pos + t > max_seq`).
#[allow(clippy::too_many_arguments)]
pub fn gqa_launch(
    tuning: WaveTuning,
    n_heads: usize,
    n_kv_heads: usize,
    d_head: usize,
    t: usize,
    pos: usize,
    max_seq: usize,
    wave: usize,
    q_bytes: usize,
    att_bytes: usize,
) -> Result<Option<GqaLaunch>, String> {
    if tuning.attn_gqa == AttnMode::PerHead {
        return Ok(None);
    }
    if n_kv_heads == 0 || n_heads % n_kv_heads != 0 || t == 0 {
        return Err(format!("grouped attention: {n_heads} heads / {n_kv_heads} KV heads, {t} tokens"));
    }
    let r = n_heads / n_kv_heads;
    let tiles = t.div_ceil(wave);
    let Some(tpg) = gqa_tiles(tuning, r, tiles, max_attn_waves(wave)) else { return Ok(None) };
    let l = GqaLaunch { blocks: n_kv_heads * tiles.div_ceil(tpg), threads: r * tpg * wave, tpg };
    let q = n_heads * d_head;
    if l.threads > max_attn_waves(wave) * wave || tiles.div_ceil(tpg) * tpg * wave < t {
        return Err(format!("grouped attention: {r} heads x {tpg} tiles of {wave} for {t} tokens"));
    }
    if t * q * 2 > q_bytes || t * q * 4 > att_bytes {
        return Err(format!("grouped attention: {t} tokens x {q} exceed the batch buffers"));
    }
    if pos.checked_add(t).is_none_or(|e| e > max_seq) {
        return Err(format!("grouped attention: positions {pos} + {t} past the cache of {max_seq}"));
    }
    Ok(Some(l))
}

/// One row of a decode step table: from position `from` on, `groups` workgroups and,
/// when set, the attention variant (`long`: 4 query heads per job read the K/V once;
/// short: one head per job, shorter critical path). `None` keeps the rule
/// `pos >= long_context`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepEntry {
    /// First position of the row.
    pub from: usize,
    /// Workgroups of the single-launch step.
    pub groups: usize,
    /// Attention variant, or `None` for the default rule.
    pub long: Option<bool>,
}

/// Validate a step table: positions strictly increasing from 0, groups in
/// `1..=MAX_STEP_GROUPS` (the partial-result buffer is sized for that many).
pub fn check_step_table(table: &[StepEntry]) -> Result<(), String> {
    if table.len() > 64 {
        return Err(format!("step table has {} entries (at most 64)", table.len()));
    }
    for (i, &StepEntry { from: p, groups: g, .. }) in table.iter().enumerate() {
        if !(1..=MAX_STEP_GROUPS).contains(&g) {
            return Err(format!("step table entry {i}: {g} workgroups (1..={MAX_STEP_GROUPS})"));
        }
        if i == 0 && p != 0 {
            return Err("step table must start at position 0".into());
        }
        if i > 0 && p <= table[i - 1].from {
            return Err(format!("step table entry {i}: position {p} not after {}", table[i - 1].from));
        }
    }
    Ok(())
}

/// Parse a step table file: `from_pos groups [short|long]` per line; `#` comments and
/// blank lines ignored; a line `card <name>` names the GPU it was measured on (returned).
pub fn parse_step_table(text: &str) -> Result<(Option<String>, Vec<StepEntry>), String> {
    let (mut card, mut t) = (None, Vec::new());
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(c) = line.strip_prefix("card ") {
            card = Some(c.trim().to_string());
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("line {}: expected 'from_pos groups [short|long]'", n + 1);
        let num = |i: usize| f.get(i).and_then(|v| v.parse::<usize>().ok()).ok_or_else(bad);
        let long = match f.get(2) {
            None => None,
            Some(&"long") => Some(true),
            Some(&"short") => Some(false),
            Some(_) => return Err(bad()),
        };
        if f.len() > 3 {
            return Err(bad());
        }
        t.push(StepEntry { from: num(0)?, groups: num(1)?, long });
    }
    check_step_table(&t)?;
    Ok((card, t))
}

/// Workgroups of the single-launch step at `pos` for `step_groups` and the step table.
/// Panics above [`MAX_STEP_GROUPS`]: the partial-result buffers are sized for that many
/// (the table is checked when set; the plain count is a public field).
fn groups_at(step_groups: usize, table: &[StepEntry], pos: usize) -> usize {
    if step_groups == 0 {
        return 0;
    }
    let g = table.iter().rev().find(|e| e.from <= pos).map_or(step_groups, |e| e.groups);
    assert!(g <= MAX_STEP_GROUPS, "{g} step workgroups: at most {MAX_STEP_GROUPS}");
    g
}

/// Bytes of the buffer for partial attention results.
fn part_bytes(c: &QuantConfig, max_seq: usize) -> usize {
    let sets = c.n_kv_heads * (c.n_heads / c.n_kv_heads).div_ceil(ATTN_HEADS_PER_JOB);
    let jobs = (sets * max_seq.div_ceil(ATTN_POS_PER_JOB)).max(MAX_STEP_GROUPS);
    (ATTN_COUNTERS + jobs * ATTN_HEADS_PER_JOB * (c.d_head + 2)) * 4
}

/// Step record holding a known token (the key is the inverted token, see `qi_embed`).
fn token_record(t: u32) -> [u8; STEP_BYTES] {
    let mut r = [0u8; STEP_BYTES];
    r[..8].copy_from_slice(&((1u64 << 32) | (!t) as u64).to_le_bytes());
    r
}

/// HIP waits by spinning: sleep through most of a step that typically takes `seconds`.
fn nap(seconds: f64) {
    let s = seconds * 0.85 - 2e-4;
    if s > 1e-3 {
        std::thread::sleep(std::time::Duration::from_secs_f64(s));
    }
}

/// Track the typical (near-minimum) duration of a step.
fn typical(old: f64, new: f64) -> f64 {
    if old == 0.0 { new } else { new.min(old * 1.02) }
}

/// Host threads used for repacking at load.
const PACK_THREADS: usize = 6;
/// Largest piece of a packed matrix staged in host memory at load (bytes).
const PACK_CHUNK: usize = 32 << 20;

/// Resident host memory of this process from `/proc/self/status`, in MB:
/// A GGUF matrix of `rows` outputs and `cols` inputs is stored `[cols, rows]` (ggml
/// order, the contiguous input dimension first; trailing dimensions of 1 allowed).
/// Checking the dimensions and not only the element count refuses a transposed
/// matrix, except a square one, which no shape can tell apart.
fn gguf_matrix_shape(name: &str, shape: &[u64], rows: usize, cols: usize) -> Result<(), String> {
    let ok = shape.first() == Some(&(cols as u64))
        && shape.get(1).map_or(rows == 1, |&r| r == rows as u64)
        && shape.iter().skip(2).all(|&d| d == 1);
    if ok { Ok(()) } else { Err(format!("{name}: shape {shape:?}, expected [{cols}, {rows}]")) }
}

/// Floats of the norm buffer of a hidden state of `d` channels on waves of `wave`
/// lanes: the products `[0, d)`, one sum per 16 channels `[d, d + d / 16)`, then one
/// partial sum of squares per wave of rows. The kernels (`emit_hidden` and
/// `norm_inv_rms` in kernels/qinfer.h) write the sum of channels `r..r + 16` at
/// `d + r / 16`: with `d % 16 != 0` the last of those lands on the first sum of
/// squares and the two writes race. Such sizes are refused here, with an error.
pub fn norm_buffer_floats(d: usize, wave: usize) -> Result<usize, String> {
    if d == 0 || !d.is_multiple_of(16) {
        return Err(format!("hidden size {d} is not a positive multiple of 16, which the norm buffer of the quantised kernels needs"));
    }
    Ok(d + d / 16 + d.div_ceil(wave))
}

/// `(peak VmHWM, RssAnon, RssFile)`. Zeros where unavailable.
pub fn host_memory_mb() -> (f64, f64, f64) {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |k: &str| {
        text.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(0.0, |kb| kb / 1024.0)
    };
    (field("VmHWM:"), field("RssAnon:"), field("RssFile:"))
}

/// Options of [`QuantModel::load_with`].
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Directory of the packed-weight cache (GGUF sources only; `None`: no cache).
    /// The first load writes the repacked matrices there, later loads of the same
    /// file read them instead of repacking. See [`crate::pack_cache`].
    pub pack_cache: Option<PathBuf>,
    /// Map the pages of each GGUF matrix with one `MADV_POPULATE_READ` call before it is
    /// packed, instead of one page fault per 4 KB page inside the packing threads (what
    /// llama.cpp gets from `MAP_POPULATE`, but one matrix at a time, so the resident
    /// memory stays bounded). Same bytes on the device; off until measured.
    pub populate: bool,
}

/// What a load did with the packed-weight cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PackCacheStatus {
    /// No cache directory, or a source the cache does not cover.
    #[default]
    Off,
    /// The matrices came from a valid cache file.
    Hit,
    /// The matrices were packed (and the cache file written, unless that failed).
    Miss,
}

impl PackCacheStatus {
    /// `off`, `hit` or `miss`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Hit => "hit",
            Self::Miss => "miss",
        }
    }
}

/// Result of [`pack_bench`].
#[derive(Clone, Debug, Default)]
pub struct PackBench {
    /// Seconds of `MADV_POPULATE_READ` calls (0 unless asked for).
    pub populate_s: f64,
    /// Seconds packing (page faults included when not populated).
    pub pack_s: f64,
    /// Source bytes read and packed bytes written.
    pub bytes_in: usize,
    /// Packed bytes.
    pub bytes_out: usize,
    /// Matrices packed.
    pub matrices: usize,
    /// FNV-1a hash of every packed piece in load order: equal hashes = same device bytes.
    pub hash: u64,
    /// Per encoding: (encoding, pack seconds, source bytes).
    pub by_type: Vec<(QType, f64, usize)>,
}

/// Repack every matrix of a GGUF model on the host only (no GPU), piece by piece through
/// one buffer of the loader's piece size, as [`QuantModel::load_with`] does, and time it.
/// Each matrix's pages are released afterwards (as the loader does), so every run reads
/// the mapped file the same way. HuggingFace sources are refused (they convert on load).
pub fn pack_bench(cfg: &QuantConfig, src: &WeightSource, wave: usize, populate: bool, threads: usize) -> Result<PackBench, String> {
    if !matches!(src, WeightSource::Gguf(_)) {
        return Err("pack_bench reads GGUF files only".into());
    }
    let mut out = PackBench { hash: 0xcbf2_9ce4_8422_2325, ..PackBench::default() };
    let mut buf = vec![0u32; PACK_CHUNK / 4];
    let half = cfg.d_head / 2;
    for (name, r, c) in matrix_list(cfg, src) {
        let q = src.matrix_type(&name, c)?;
        if populate {
            let t = std::time::Instant::now();
            src.populate(&name);
            out.populate_s += t.elapsed().as_secs_f64();
        }
        let m = src.matrix(&name, r, c)?;
        if m.convert.is_some() {
            return Err(format!("{name}: converted on load, not a plain repack"));
        }
        let permuted = src.permuted_rows(&name);
        let source_row = |row: usize| {
            if permuted {
                let (head, i) = (row / cfg.d_head, row % cfg.d_head);
                head * cfg.d_head + 2 * (i % half) + i / half
            } else {
                row
            }
        };
        let gw = q.group_bytes(c, wave) / 4;
        let groups = r.div_ceil(wave);
        let per = (PACK_CHUNK / (gw * 4)).clamp(1, groups);
        let mut dt = 0.0;
        for first in (0..groups).step_by(per) {
            let n = per.min(groups - first);
            if buf.len() < n * gw {
                buf.resize(n * gw, 0);
            }
            let piece = &mut buf[..n * gw];
            let t = std::time::Instant::now();
            qpack::pack_groups(m.q, &m.bytes, source_row, r, c, wave, first, threads, piece);
            dt += t.elapsed().as_secs_f64();
            for w in piece.iter() {
                out.hash = (out.hash ^ *w as u64).wrapping_mul(0x0100_0000_01b3);
            }
        }
        out.pack_s += dt;
        out.bytes_in += m.bytes.len();
        out.bytes_out += groups * gw * 4;
        out.matrices += 1;
        match out.by_type.iter_mut().find(|e| e.0 == q) {
            Some(e) => {
                e.1 += dt;
                e.2 += m.bytes.len();
            }
            None => out.by_type.push((q, dt, m.bytes.len())),
        }
        drop(m);
        src.release(&name);
    }
    Ok(out)
}

/// Matrices of a model in load order: `(name, rows, cols)`.
fn matrix_list(cfg: &QuantConfig, src: &WeightSource) -> Vec<(String, usize, usize)> {
    let (d, q, k, ff) = (cfg.d_model, cfg.n_heads * cfg.d_head, cfg.n_kv_heads * cfg.d_head, cfg.d_ff);
    let mut v = vec![("token_embd.weight".to_string(), cfg.vocab, d)];
    if src.has("output.weight") {
        v.push(("output.weight".into(), cfg.vocab, d));
    }
    for l in 0..cfg.n_layers {
        for (n, r, c) in [("attn_q", q, d), ("attn_k", k, d), ("attn_v", k, d), ("attn_output", d, q),
                          ("ffn_gate", ff, d), ("ffn_up", ff, d), ("ffn_down", d, ff)] {
            v.push((format!("blk.{l}.{n}.weight"), r, c));
        }
    }
    v
}

/// What the packed-weight cache must hold for this model: every matrix with the
/// encoding, shape and packed size the loader expects (shapes checked against the
/// GGUF tensor table, as [`WeightSource::matrix`] does).
fn pack_plan(cfg: &QuantConfig, src: &WeightSource, wave: usize) -> Result<Vec<PlanEntry>, String> {
    matrix_list(cfg, src)
        .into_iter()
        .map(|(name, rows, cols)| {
            let q = src.matrix_type(&name, cols)?;
            if let WeightSource::Gguf(f) = src {
                gguf_matrix_shape(&name, &f.tensors[&name].shape, rows, cols)?;
            }
            let bytes = q.packed_bytes(rows, cols, wave) as u64;
            Ok(PlanEntry { name, qtype: q as i32 as u32, rows: rows as u64, cols: cols as u64, bytes })
        })
        .collect()
}

/// Failure while uploading the weights.
enum UploadError {
    /// The cache file failed a check while streaming: pack instead.
    Cache(String),
    /// Anything else: the load fails.
    Fatal(String),
}

impl From<String> for UploadError {
    fn from(e: String) -> Self {
        Self::Fatal(e)
    }
}

/// Device pointers of all weights.
struct Weights {
    embed: DevMatrix,
    head: DevMatrix,
    norm_out: GpuPtr,
    layers: Vec<QLayer>,
}

/// Puts the weights of one model in device memory.
struct Uploader<'a, 'g> {
    gpu: &'g GpuContext,
    cfg: &'a QuantConfig,
    src: &'a WeightSource,
    wave: usize,
    staging: Staging<'g>,
    cache: CacheMode,
    /// Cache entry index of each matrix name (empty without a cache).
    plan_index: HashMap<String, usize>,
    /// [`LoadOptions::populate`].
    populate: bool,
    /// Seconds spent populating.
    populate_s: f64,
}

impl Uploader<'_, '_> {
    fn put_f32(&self, a: &mut Arena, v: &[f32]) -> Result<GpuPtr, String> {
        let p = a.take(v.len() * 4);
        // SAFETY: `take` reserved v.len() floats. Blocking copy, ordered after the
        // staging copies on the default stream.
        unsafe { self.gpu.copy_h2d(v, p).map_err(|e| e.to_string())? };
        Ok(p)
    }

    /// Pack (or read from the cache) and upload the `[r, c]` matrix `name`.
    fn put_matrix(&mut self, a: &mut Arena, name: &str, r: usize, c: usize) -> Result<DevMatrix, UploadError> {
        let (cfg, src, wave) = (self.cfg, self.src, self.wave);
        let q = src.matrix_type(name, c)?;
        let gw = q.group_bytes(c, wave) / 4;
        let groups = r.div_ceil(wave);
        let total = groups * gw * 4;
        let ptr = a.take(total);

        if let CacheMode::Hit(reader) = &self.cache {
            let i = reader.entry_index(name).ok_or_else(|| UploadError::Cache(format!("{name} is not in the cache")))?;
            if reader.entry_len(i) != total as u64 {
                return Err(UploadError::Cache(format!("{name}: {} bytes in the cache, {total} expected", reader.entry_len(i))));
            }
            let mut stream = reader.stream(i);
            let mut done = 0;
            while done < total {
                // Pieces are multiples of 16 bytes: PACK_CHUNK and every packed size are.
                let n = PACK_CHUNK.min(total - done);
                self.staging.put(n / 4, offset(ptr, done), |buf: &mut [u32]| {
                    // SAFETY: plain u32 data viewed as bytes.
                    let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, buf.len() * 4) };
                    stream.read(bytes).map_err(UploadError::Cache)
                })?;
                done += n;
            }
            stream.finish().map_err(|e| UploadError::Cache(format!("{name}: {e}")))?;
            return Ok(DevMatrix { ptr, q });
        }

        if self.populate {
            let t = std::time::Instant::now();
            src.populate(name);
            self.populate_s += t.elapsed().as_secs_f64();
        }
        let m = src.matrix(name, r, c)?;
        let half = cfg.d_head / 2;
        let permuted = src.permuted_rows(name);
        // Row order of `unpermute_rows`: row `2j + b` of a head goes to `b * half + j`.
        let source_row = |row: usize| {
            if permuted {
                let (head, i) = (row / cfg.d_head, row % cfg.d_head);
                head * cfg.d_head + 2 * (i % half) + i / half
            } else {
                row
            }
        };
        let writing = match (&mut self.cache, self.plan_index.get(name)) {
            (CacheMode::Miss(Some(w)), Some(&i)) => match w.begin(i) {
                Ok(()) => true,
                Err(e) => {
                    eprintln!("[iara-serve] warning: pack cache not written ({e})");
                    self.cache = CacheMode::Miss(None);
                    false
                }
            },
            _ => false,
        };
        let per = (PACK_CHUNK / (gw * 4)).clamp(1, groups);
        for first in (0..groups).step_by(per) {
            let n = per.min(groups - first);
            let cache = &mut self.cache;
            // `take` reserved groups * gw words at `ptr`.
            self.staging.put(n * gw, offset(ptr, first * gw * 4), |buf: &mut [u32]| -> Result<(), UploadError> {
                if let Some(dtype) = m.convert {
                    // Convert just these rows: f32, then the target encoding.
                    let (r0, r1) = (first * wave, ((first + n) * wave).min(r));
                    let w = m.bytes.len() / (r * c);
                    let rows_f32 = WeightSource::hf_f32(dtype, &m.bytes[r0 * c * w..r1 * c * w])?;
                    let coded = qpack::quantize_parallel(m.q, &rows_f32, PACK_THREADS);
                    qpack::pack_groups(m.q, &coded, |x| x, r1 - r0, c, wave, 0, PACK_THREADS, buf);
                } else {
                    qpack::pack_groups(m.q, &m.bytes, source_row, r, c, wave, first, PACK_THREADS, buf);
                }
                // The disk write runs while the previous piece is being copied.
                if let (true, CacheMode::Miss(Some(w))) = (writing, &mut *cache) {
                    // SAFETY: plain u32 data viewed as bytes.
                    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 4) };
                    if let Err(e) = w.write(bytes) {
                        eprintln!("[iara-serve] warning: pack cache not written ({e})");
                        *cache = CacheMode::Miss(None);
                    }
                }
                Ok(())
            })?;
        }
        if let (true, CacheMode::Miss(Some(w))) = (writing, &mut self.cache)
            && let Err(e) = w.end()
        {
            eprintln!("[iara-serve] warning: pack cache not written ({e})");
            self.cache = CacheMode::Miss(None);
        }
        drop(m);
        src.release(name);
        Ok(DevMatrix { ptr, q })
    }

    /// Upload every weight, in the order of [`matrix_list`].
    fn upload_all(&mut self, wa: &mut Arena) -> Result<Weights, UploadError> {
        let (cfg, src) = (self.cfg, self.src);
        let (d, q, k, ff) = (cfg.d_model, cfg.n_heads * cfg.d_head, cfg.n_kv_heads * cfg.d_head, cfg.d_ff);
        let embed = self.put_matrix(wa, "token_embd.weight", cfg.vocab, d)?;
        let head = if src.has("output.weight") {
            self.put_matrix(wa, "output.weight", cfg.vocab, d)?
        } else {
            embed
        };
        let norm_out = self.put_f32(wa, &src.vector("output_norm.weight", d)?)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let n = |s: &str| format!("blk.{l}.{s}");
            let bias = if src.has(&n("attn_q.bias")) {
                let part = |name: &str, len: usize| -> Result<Vec<f32>, String> {
                    let v = src.vector(&n(name), len)?;
                    Ok(if src.permuted_rows(&n(name)) { unpermute_rows(&v, 1, cfg.d_head) } else { v })
                };
                let mut b = part("attn_q.bias", q)?;
                b.extend(part("attn_k.bias", k)?);
                b.extend(src.vector(&n("attn_v.bias"), k)?);
                self.put_f32(wa, &b)?
            } else {
                GpuPtr::null()
            };
            let (q_norm, k_norm) = if src.has(&n("attn_q_norm.weight")) {
                (self.put_f32(wa, &src.vector(&n("attn_q_norm.weight"), cfg.d_head)?)?,
                 self.put_f32(wa, &src.vector(&n("attn_k_norm.weight"), cfg.d_head)?)?)
            } else {
                (GpuPtr::null(), GpuPtr::null())
            };
            layers.push(QLayer {
                norm_in: self.put_f32(wa, &src.vector(&n("attn_norm.weight"), d)?)?,
                norm_ffn: self.put_f32(wa, &src.vector(&n("ffn_norm.weight"), d)?)?,
                q: self.put_matrix(wa, &n("attn_q.weight"), q, d)?,
                k: self.put_matrix(wa, &n("attn_k.weight"), k, d)?,
                v: self.put_matrix(wa, &n("attn_v.weight"), k, d)?,
                o: self.put_matrix(wa, &n("attn_output.weight"), d, q)?,
                gate: self.put_matrix(wa, &n("ffn_gate.weight"), ff, d)?,
                up: self.put_matrix(wa, &n("ffn_up.weight"), ff, d)?,
                down: self.put_matrix(wa, &n("ffn_down.weight"), d, ff)?,
                bias,
                q_norm,
                k_norm,
            });
        }
        Ok(Weights { embed, head, norm_out, layers })
    }
}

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
        let nb = norm_buffer_floats(d, wave)?;
        let s = kv
            + [d * 4, nb * 4, (q + 2 * k) * 4, q * 4, q / 4, ff.next_multiple_of(wave) * 4, ff.div_ceil(16) * 4,
               cfg.vocab.next_multiple_of(wave) * 4, (max_seq + 1) * STEP_BYTES, DESC_HEAD + cfg.n_layers * DESC_LAYER, max_seq * cfg.d_head * 4, part_bytes(cfg, max_seq)]
                .iter().map(|b| round4k(*b)).sum::<usize>()
            + BatchBuffers::sizes(cfg).iter().map(|b| round4k(*b)).sum::<usize>()
            + VerifyBuffers::sizes(cfg, max_seq, wave).iter().map(|b| round4k(*b)).sum::<usize>();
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
        Self::load_with(cfg, src, max_seq, modules, wave_size, &LoadOptions::default()).map(|(m, _)| m)
    }

    /// [`load`](Self::load) with options; also says what happened with the
    /// packed-weight cache.
    pub fn load_with(
        cfg: QuantConfig,
        src: &WeightSource,
        max_seq: usize,
        modules: &[(&str, &[u8])],
        wave_size: u32,
        options: &LoadOptions,
    ) -> Result<(Self, PackCacheStatus), String> {
        let wave = wave_size as usize;
        cfg.validate()?;
        let err = |e: iara_hip::HipError| e.to_string();
        let t0 = std::time::Instant::now();
        let mut phases = Vec::new();
        let mark = |phases: &mut Vec<LoadPhase>, name: &'static str| {
            let (_, anon, file) = host_memory_mb();
            phases.push(LoadPhase { name, seconds: t0.elapsed().as_secs_f64(), rss_anon_mb: anon, rss_file_mb: file });
        };
        // Only the two modules this engine launches: loading every code object of the
        // crate (training, BRASA, ...) cost start-up time and host memory for nothing.
        let mine: Vec<(&str, &[u8])> = modules.iter().copied().filter(|(n, _)| QUANT_MODULES.contains(n)).collect();
        let chosen = if mine.len() == QUANT_MODULES.len() { &mine[..] } else { modules };
        let gpu = GpuContext::new(0, chosen, wave_size).map_err(err)?;
        mark(&mut phases, "gpu_context");
        let mut stats = LoadStats { gpu_context_s: t0.elapsed().as_secs_f64(), modules: chosen.len(), ..LoadStats::default() };
        let max_seq = max_seq.min(cfg.max_context);
        let (d, q, k, ff) = (cfg.d_model, cfg.n_heads * cfg.d_head, cfg.n_kv_heads * cfg.d_head, cfg.d_ff);
        if !matches!(cfg.d_head, 64 | 128) || d % wave != 0 || ff % 16 != 0 || cfg.n_heads % cfg.n_kv_heads != 0 || cfg.n_heads > 255 {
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

        // Packed-weight cache: GGUF sources only (HF matrices are converted on the fly).
        let mut status = PackCacheStatus::Off;
        let mut cache = CacheMode::Off;
        let mut plan_index = HashMap::new();
        let mut rebuild = None;
        if let (Some(dir), WeightSource::Gguf(f)) = (&options.pack_cache, src) {
            let plan = pack_plan(&cfg, src, wave)?;
            let key = CacheKey::gguf(f, wave_size);
            plan_index = plan.iter().enumerate().map(|(i, p)| (p.name.clone(), i)).collect();
            cache = pack_cache::open_or_create(dir, key, &plan);
            status = if matches!(cache, CacheMode::Hit(_)) { PackCacheStatus::Hit } else { PackCacheStatus::Miss };
            rebuild = Some((dir.clone(), key, plan));
        }

        let wbase = gpu.alloc_bytes(weight_bytes).map_err(err)?;
        let sbase = gpu.alloc_bytes(state_bytes).map_err(err)?;
        let mut sa = Arena { base: sbase, used: 0, cap: state_bytes };
        let put_f32 = |a: &mut Arena, v: &[f32]| -> Result<GpuPtr, String> {
            let p = a.take(v.len() * 4);
            // SAFETY: `take` reserved v.len() floats.
            unsafe { gpu.copy_h2d(v, p).map_err(err)? };
            Ok(p)
        };

        // Matrices are packed (or read from the cache) and uploaded in pieces of at most
        // PACK_CHUNK bytes through two pinned host buffers: one is filled while the other
        // is copied, and host memory does not grow with the largest tensor.
        let mut up = Uploader { gpu: &gpu, cfg: &cfg, src, wave, staging: Staging::new(&gpu, PACK_CHUNK / 4), cache, plan_index,
                               populate: options.populate, populate_s: 0.0 };
        let weights = loop {
            let mut wa = Arena { base: wbase, used: 0, cap: weight_bytes };
            match up.upload_all(&mut wa) {
                Ok(w) => break w,
                // A cache entry failed its content check: the matrices uploaded so far
                // may be wrong. Pack everything again, over the same device memory.
                Err(UploadError::Cache(e)) if matches!(up.cache, CacheMode::Hit(_)) => {
                    let (dir, key, plan) = rebuild.as_ref().expect("a hit has a cache directory");
                    eprintln!("[iara-serve] pack cache refused while loading ({e}); packing again and rebuilding it");
                    up.staging.finish()?;
                    up.cache = pack_cache::create_writer(dir, *key, plan);
                    status = PackCacheStatus::Miss;
                }
                Err(UploadError::Cache(e) | UploadError::Fatal(e)) => return Err(e),
            }
        };
        // Every weight copy has landed; the pinned buffers can go.
        up.staging.finish()?;
        stats.staging = up.staging.stats;
        stats.populate_s = up.populate_s;
        if let CacheMode::Miss(Some(w)) = std::mem::replace(&mut up.cache, CacheMode::Off) {
            match w.finish() {
                Ok(p) => eprintln!("[iara-serve] pack cache written: {}", p.display()),
                Err(e) => eprintln!("[iara-serve] warning: pack cache not written ({e})"),
            }
        }
        drop(up);
        let Weights { embed, head, norm_out, layers } = weights;

        // RoPE table: [position][d_head / 2][cos, sin].
        let half = cfg.d_head / 2;
        // Llama 3.1 and later stretch the low frequencies by per-dimension factors.
        let factors = if src.has("rope_freqs.weight") { src.vector("rope_freqs.weight", half)? } else { vec![1.0; half] };
        let mut rope_table = Vec::with_capacity(max_seq * cfg.d_head);
        for p in 0..max_seq {
            for i in 0..half {
                let a = p as f64 * (cfg.rope_base as f64).powf(-(2.0 * i as f64) / cfg.d_head as f64) / factors[i] as f64;
                rope_table.push(a.cos() as f32);
                rope_table.push(a.sin() as f32);
            }
        }
        mark(&mut phases, "weights");
        let rope = put_f32(&mut sa, &rope_table)?;
        let nb = norm_buffer_floats(d, wave)?;
        let [bx, bqkv, bq, batt, bgu, bxb, bxs] = BatchBuffers::sizes(&cfg).map(|b| sa.take(b));
        let [vs, vx, vnb, vqkv, vatt, vatt16, vh, vh16, vlogits, vpart, vdesc] =
            VerifyBuffers::sizes(&cfg, max_seq, wave).map(|b| sa.take(b));
        let [step_kernel, verify_kernel, rows_kernel] = step_kernels_for(&layers, embed, head, cfg.d_head, false);
        let mut me = Self {
            batch: BatchBuffers { x: bx, qkv: bqkv, q: bq, att: batt, gu: bgu, xb: bxb, xs: bxs },
            verify: VerifyBuffers {
                steps: vs, x: vx, nb: vnb, qkv: vqkv, att: vatt, att16: vatt16, h: vh, h16: vh16, logits: vlogits,
                part: vpart, desc: vdesc,
            },
            dirty: max_seq + 1,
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
            verify_kernel,
            rows_kernel,
            step_groups: STEP_GROUPS,
            step_table: Vec::new(),
            long_context: 1024,
            step_seconds: 0.0,
            verify_seconds: 0.0,
            rows_seconds: 0.0,
            cancelled_steps: 0,
            fallback_steps: 0,
            step_retries: 0,
            force_cancels: 0,
            tuning: WaveTuning::default(),
            min_batch: 3,
            int8_prompt: false,
            profile: None,
            load_phases: Vec::new(),
            load_stats: stats,
            seqs: Vec::new(),
            active: 0,
            multi: None,
            multi_phases: None,
            multi_attn_rows: false,
            multi_fused: false,
            multi_single_below: 0,
            multi_rows: None,
        };
        // SAFETY: each token's counters are the first ATTN_COUNTERS words of its part buffer.
        unsafe {
            let zeros = vec![0u8; ATTN_COUNTERS * 4];
            me.gpu.copy_h2d_bytes(&zeros, me.part).map_err(err)?;
            for k in 0..VERIFY_TOKENS {
                let p = offset(me.verify.part, k * part_bytes(&me.cfg, max_seq));
                me.gpu.copy_h2d_bytes(&zeros, p).map_err(err)?;
            }
        }
        me.upload_descriptor()?;
        me.reset()?;
        mark(&mut phases, "state");
        me.load_phases = phases;
        Ok((me, status))
    }

    /// Run the decode step with the all-encodings kernel family (`qi_step_any`) instead of
    /// the smallest one that covers the model's encodings. For tests and measurements:
    /// both give the same bits.
    pub fn use_generic_step(&mut self, generic: bool) {
        let [s, v, r] = step_kernels_for(&self.layers, self.embed, self.head, self.cfg.d_head, generic);
        self.step_kernel = s;
        self.verify_kernel = v;
        self.rows_kernel = r;
        self.step_seconds = 0.0;
        self.verify_seconds = 0.0;
        self.rows_seconds = 0.0;
    }

    /// Use a measured workgroup count per context position for the single-launch step
    /// and optionally the attention variant (the last entry with `from <= pos` applies; an
    /// empty table restores the fixed `step_groups` and the `long_context` rule). Opt-in: the decode attention cuts
    /// the positions into as many ranges as the workgroups allow, so another count
    /// changes the summation order of the softmax (not the tokens in practice, but not
    /// the same bits either). Too many groups for the card are safe: the handshake fails
    /// and the step reruns on separate kernels (counted in `cancelled_steps`).
    pub fn set_step_table(&mut self, table: &[StepEntry]) -> Result<(), String> {
        check_step_table(table)?;
        self.step_table = table.to_vec();
        self.step_seconds = 0.0;
        self.verify_seconds = 0.0;
        self.rows_seconds = 0.0;
        Ok(())
    }

    /// Workgroups of the single-launch step at position `pos` (0 = separate kernels).
    pub fn step_groups_at(&self, pos: usize) -> usize {
        groups_at(self.step_groups, &self.step_table, pos)
    }

    /// Whether the step at position `pos` uses the long-context attention variant.
    pub fn long_at(&self, pos: usize) -> bool {
        self.step_table.iter().rev().find(|e| e.from <= pos).and_then(|e| e.long).unwrap_or(pos >= self.long_context)
    }

    /// Name of the short-context single-launch step kernel in use.
    pub fn step_kernel_name(&self) -> &'static str {
        self.step_kernel[0]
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
        self.len = len;
        if self.dirty <= len {
            return Ok(());
        }
        // The argmax of a step is an atomic max: its slot must start at zero.
        let n = self.dirty - len;
        self.dirty = len;
        let zeros = vec![0u8; n * STEP_BYTES];
        unsafe { self.gpu.copy_h2d_bytes(&zeros, offset(self.steps, len * STEP_BYTES)).map_err(|e| e.to_string()) }
    }

    /// Write the device-side descriptions of the model: one for `qi_step`, one with
    /// the buffers of the multi-token step.
    fn upload_descriptor(&self) -> Result<(), String> {
        let v = &self.verify;
        self.write_descriptor(self.desc, [self.steps, self.x, self.nb, self.qkv, self.att, self.att16, self.h,
                                          self.h16, self.logits, self.trace, self.part])?;
        self.write_descriptor(v.desc, [v.steps, v.x, v.nb, v.qkv, v.att, v.att16, v.h, v.h16, v.logits,
                                       GpuPtr::null(), v.part])
    }

    /// `s` = `[steps, x, nb, qkv, att, att16, h, h16, logits, trace, part]`.
    fn write_descriptor(&self, at: GpuPtr, s: [GpuPtr; 11]) -> Result<(), String> {
        let c = &self.cfg;
        let k = c.n_kv_heads * c.d_head;
        let mut b: Vec<u8> = Vec::with_capacity(DESC_HEAD + self.layers.len() * DESC_LAYER);
        let ptrs = |b: &mut Vec<u8>, v: &[GpuPtr]| v.iter().for_each(|p| b.extend((p.0 as u64).to_le_bytes()));
        let ints = |b: &mut Vec<u8>, v: &[usize]| v.iter().for_each(|i| b.extend((*i as u32).to_le_bytes()));
        ptrs(&mut b, &[s[0], self.embed.ptr, self.head.ptr, self.layers[0].norm_in, s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                       s[8], self.rope, s[9], s[10]]);
        ints(&mut b, &[self.layers.len(), c.d_model, c.n_heads * c.d_head, k, c.d_ff, c.vocab,
                       c.n_heads | c.n_kv_heads << 8 | c.d_head << 16, self.max_seq, self.embed.q as usize,
                       self.head.q as usize, c.eps.to_bits() as usize, part_bytes(c, self.max_seq) / 4]);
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
        // SAFETY: descriptor buffers are sized for exactly this layout.
        unsafe { self.gpu.copy_h2d_bytes(&b, at).map_err(|e| e.to_string()) }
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
        let groups = self.step_groups_at(pos);
        if groups > 0 && self.profile.is_none() {
            assert!(pos < self.max_seq, "context of {} tokens is full", self.max_seq);
            let kernel = self.step_kernel[self.long_at(pos) as usize];
            for attempt in 0..=self.step_retries {
                if attempt > 0 || self.force_cancels > 0 {
                    // Barrier counter and state of record `pos`: zero for a relaunch (the
                    // cancelled launch has completed: the readback below waited for it), or
                    // ST_CANCEL to make the kernel return at the handshake.
                    let force = self.force_cancels > 0;
                    self.force_cancels -= force as u32;
                    let words = [0u32, if force { 2 } else { 0 }];
                    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
                    // SAFETY: record `pos` exists; words 2 and 3 are its counter and state.
                    unsafe { self.gpu.copy_h2d_bytes(&bytes, offset(self.steps, pos * STEP_BYTES + 8)).expect("step reset") };
                }
                let t0 = std::time::Instant::now();
                self.launch(kernel, "step", groups, 256, Args::new()
                    .ptr(self.desc.0 as *const u8).dim(pos));
                nap(self.step_seconds);
                // Record `pos` (key, barrier counter, state) and the key of `pos + 1`.
                let mut r = [0i32; 6];
                // SAFETY: records pos and pos + 1 exist.
                unsafe { self.gpu.copy_d2h_i32(offset(self.steps, pos * STEP_BYTES), &mut r).expect("step readback") };
                if r[3] == 1 {
                    self.step_seconds = typical(self.step_seconds, t0.elapsed().as_secs_f64());
                    self.len += 1;
                    return !(r[4] as u32);
                }
                self.cancelled_steps += 1;
            }
            self.fallback_steps += 1;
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

    /// `Y[t][col] = X[t] * W^T` for the batch currently in `xb`; `int8`: `xb` holds the int8
    /// form of the input (`qb_input8`), else f16 (`qb_input`). Passed by the caller that wrote
    /// the input, so no state crosses calls.
    #[allow(clippy::too_many_arguments)]
    fn batch_mul(&mut self, tag: &'static str, int8: bool, w: DevMatrix, cols: usize, t: usize, rows: usize, bias: GpuPtr,
                 y: GpuPtr, ldy: usize, add: bool) {
        let names = match w.q {
            QType::Q4K => ["qb_mul_q4k", "qb_mul_q4k_split"],
            QType::Q6K => ["qb_mul_q6k", "qb_mul_q6k_split"],
            QType::Q4_0 => ["qb_mul_q4_0", "qb_mul_q4_0_split"],
            QType::Q8_0 => ["qb_mul_q8_0", "qb_mul_q8_0_split"],
            QType::Q5K => ["qb_mul_q5k", "qb_mul_q5k_split"],
            QType::Q5_0 => ["qb_mul_q5_0", "qb_mul_q5_0_split"],
            QType::BF16 => ["qb_mul_bf16", "qb_mul_bf16_split"],
            QType::F16 => ["qb_mul_f16", "qb_mul_f16_split"],
        };
        let tiles = t.div_ceil(TOKEN_TILE);
        // Few tokens: several waves share a token tile (`QB_SPLIT`).
        let split = tiles <= self.tuning.split_tiles;
        let names = if int8 { int8_kernels(w.q).expect("int8 input for a matrix without an int8 kernel") } else { names };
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
        let attn_waves = t.div_ceil(w).min(self.tuning.batch_attn).clamp(1, max_attn_waves(w));
        // Host-side bounds of every batch kernel, checked before anything is queued: the
        // batch buffers hold UBATCH tokens (padded to TOKEN_TILE), the cache max_seq rows.
        let sizes = BatchBuffers::sizes(&c);
        assert!(t > 0 && tp <= UBATCH && pos + t <= self.max_seq, "batch of {t} tokens at {pos} (max {UBATCH}, context {})", self.max_seq);
        let groups = (t * d).div_ceil(256).min(1280);
        self.launch("qb_embed", "b_embed", groups, 256, Args::new()
            .ptr(f(self.steps)).dim(pos).dim(t).i32(self.embed.q as i32).ptr(f(self.embed.ptr)).dim(d).ptr_mut(m(b.x)));
        let kv_layer = 2 * k * self.max_seq * 2;
        for l in 0..self.layers.len() {
            let y = self.layers[l];
            // `users`: the matrices that read this input; int8 only if all of them can.
            // Returns whether it wrote the int8 form (the products that read it are told so).
            let input = |me: &mut Self, a: GpuPtr, wn: GpuPtr, cols: usize, mode: i32, users: &[DevMatrix]| -> bool {
                let int8 = me.int8_prompt && qint8::supports_cols(cols)
                    && users.iter().all(|u| int8_kernels(u.q).is_some());
                if int8 {
                    assert!(qint8::xb_bytes(cols, tp) <= sizes[5] && qint8::xs_bytes(cols, tp) <= sizes[6], "int8 input {cols} x {tp} exceeds the batch buffers");
                }
                let name = if int8 { "qb_input8" } else { "qb_input" };
                me.launch(name, "b_input", tp, 256, Args::new()
                    .ptr(f(a)).ptr(f(wn)).f32(c.eps).dim(cols).dim(t).i32(mode).ptr_mut(m(b.xb)).ptr_mut(m(b.xs)));
                int8
            };
            let col = |p: GpuPtr, n: usize| if p.is_null() { p } else { offset(p, n * 4) };
            let i8 = input(self, b.x, y.norm_in, d, 0, &[y.q, y.k, y.v]);
            let ld = q + 2 * k;
            self.batch_mul("b_qkv", i8, y.q, d, t, q, y.bias, b.qkv, ld, false);
            self.batch_mul("b_qkv", i8, y.k, d, t, k, col(y.bias, q), offset(b.qkv, q * 4), ld, false);
            self.batch_mul("b_qkv", i8, y.v, d, t, k, col(y.bias, q + k), offset(b.qkv, (q + k) * 4), ld, false);
            let kc = offset(self.kv, l * kv_layer);
            let vc = offset(kc, kv_layer / 2);
            self.launch("qb_rope", "b_rope", t * (c.n_heads + c.n_kv_heads), 128.max(c.d_head), Args::new()
                .ptr(f(b.qkv)).dim(dims).ptr(f(y.q_norm)).ptr(f(y.k_norm)).f32(c.eps).ptr(f(self.rope))
                .ptr_mut(m(kc)).ptr_mut(m(vc)).dim(self.max_seq).dim(pos).dim(t).ptr_mut(m(b.q)));
            // Launch bounds of the kernel (QB_ATTN_WAVES waves), every query tile covered,
            // query rows (f16), outputs (f32) and K/V rows inside their buffers.
            let grouped = gqa_launch(self.tuning, c.n_heads, c.n_kv_heads, c.d_head, t, pos, self.max_seq, w, sizes[2], sizes[3])
                .unwrap_or_else(|e| panic!("{e}"));
            if let Some(g) = grouped {
                let name = if self.tuning.attn_gqa == AttnMode::Lds { "qb_attn_gqa" } else { "qb_attn_grp" };
                self.launch(name, "b_attn", g.blocks, g.threads, Args::new()
                    .ptr(f(b.q)).ptr(f(kc)).ptr(f(vc)).dim(dims).dim(self.max_seq).dim(pos).dim(t).dim(g.tpg).ptr_mut(m(b.att)));
            } else {
                self.launch("qb_attn", "b_attn", c.n_heads * t.div_ceil(w).div_ceil(attn_waves), attn_waves * w, Args::new()
                    .ptr(f(b.q)).ptr(f(kc)).ptr(f(vc)).dim(dims).dim(self.max_seq).dim(pos).dim(t).ptr_mut(m(b.att)));
            }
            let i8 = input(self, b.att, null, q, 2, &[y.o]);
            self.batch_mul("b_out", i8, y.o, q, t, d, null, b.x, d, true);
            let i8 = input(self, b.x, y.norm_ffn, d, 0, &[y.gate, y.up]);
            self.batch_mul("b_gate_up", i8, y.gate, d, t, ff, null, b.gu, 2 * ff, false);
            self.batch_mul("b_gate_up", i8, y.up, d, t, ff, null, offset(b.gu, ff * 4), 2 * ff, false);
            let i8 = input(self, b.gu, null, ff, 1, &[y.down]);
            self.batch_mul("b_down", i8, y.down, ff, t, d, null, b.x, d, true);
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
        for &t in tokens {
            assert!((t as usize) < self.cfg.vocab, "token {t} outside the vocabulary");
        }
        if tokens.len() < self.min_batch {
            // One at a time: a step writes its argmax where the next token goes.
            let mut next = 0;
            for t in tokens {
                self.put_tokens(std::slice::from_ref(t));
                next = self.decode_step();
            }
            return next;
        }
        self.put_tokens(tokens);
        let mut left = tokens.len();
        while left > 0 {
            let t = left.min(UBATCH);
            left -= t;
            self.queue_batch(t, left == 0);
        }
        self.read_next()
    }

    /// Write the step records of the next tokens.
    fn put_tokens(&mut self, tokens: &[u32]) {
        let records: Vec<u8> = tokens.iter().flat_map(|t| token_record(*t)).collect();
        self.dirty = self.dirty.max(self.len + tokens.len() + 1);
        // SAFETY: `steps` has max_seq + 1 records and the callers check the range.
        unsafe { self.gpu.copy_h2d_bytes(&records, offset(self.steps, self.len * STEP_BYTES)).expect("token upload") };
    }

    /// Append up to [`VERIFY_TOKENS`] tokens and return the greedy next token after
    /// each of them. The results are those of feeding the tokens one by one, to the
    /// bit, at little more than the cost of one; drop rejected ones with
    /// [`rewind`](Self::rewind).
    pub fn verify_greedy(&mut self, tokens: &[u32]) -> Vec<u32> {
        let (n, pos) = (tokens.len(), self.len);
        assert!((1..=VERIFY_TOKENS).contains(&n), "verify_greedy takes 1 to {VERIFY_TOKENS} tokens");
        // All tokens of a step share one attention variant and need room in the cache.
        let last = pos + VERIFY_TOKENS - 1;
        let long = self.long_at(pos);
        let groups = self.step_groups_at(pos);
        // The table may change variant or groups inside the step: then token by token.
        let same = last < self.max_seq && long == self.long_at(last) && groups == self.step_groups_at(last);
        if n > 1 && groups > 0 && same {
            let mut rec: Vec<u8> = (0..VERIFY_TOKENS).flat_map(|k| token_record(*tokens.get(k).unwrap_or(&0))).collect();
            rec.resize(2 * VERIFY_TOKENS * STEP_BYTES, 0);
            // SAFETY: `verify.steps` holds 2 * VERIFY_TOKENS records.
            unsafe { self.gpu.copy_h2d_bytes(&rec, self.verify.steps).expect("token upload") };
            let t0 = std::time::Instant::now();
            self.launch(self.verify_kernel[long as usize], "verify", groups, 256, Args::new()
                .ptr(self.verify.desc.0 as *const u8).dim(pos));
            nap(self.verify_seconds);
            let mut r = [0i32; 2 * VERIFY_TOKENS * STEP_BYTES / 4];
            // SAFETY: same buffer as above.
            unsafe { self.gpu.copy_d2h_i32(self.verify.steps, &mut r).expect("verify readback") };
            if r[3] == 1 {
                self.verify_seconds = typical(self.verify_seconds, t0.elapsed().as_secs_f64());
                self.len += n;
                return (0..n).map(|k| !(r[(VERIFY_TOKENS + k) * STEP_BYTES / 4] as u32)).collect();
            }
            self.cancelled_steps += 1;
        }
        tokens.iter().map(|t| self.feed(std::slice::from_ref(t))).collect()
    }

    /// Logits after token `k` of the last [`verify_greedy`](Self::verify_greedy) that
    /// ran as one step.
    pub fn read_verify_logits(&mut self, k: usize) -> Vec<f32> {
        assert!(k < VERIFY_TOKENS);
        let mut v = vec![0.0f32; self.cfg.vocab];
        let at = k * self.cfg.vocab.next_multiple_of(self.wave) * 4;
        // SAFETY: `verify.logits` holds VERIFY_TOKENS padded rows.
        unsafe { self.gpu.copy_d2h(offset(self.verify.logits, at), &mut v).expect("logits readback") };
        v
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

    /// Logits after the last cached token, into `out` (`vocab` floats).
    pub fn read_logits_into(&mut self, out: &mut [f32]) -> Result<(), String> {
        if out.len() != self.cfg.vocab {
            return Err(format!("logits buffer holds {}, the vocabulary is {}", out.len(), self.cfg.vocab));
        }
        // SAFETY: `logits` holds at least `vocab` floats.
        unsafe { self.gpu.copy_d2h(self.logits, out).map_err(|e| e.to_string()) }
    }

    /// After a failed request: wait for the queued GPU work, forget the sequence and wait
    /// again. An error means the device no longer answers.
    pub fn recover(&mut self) -> Result<(), String> {
        self.gpu.synchronize().map_err(|e| e.to_string())?;
        self.reset()?;
        self.gpu.synchronize().map_err(|e| e.to_string())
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
    fn step_groups_follow_the_table_and_stay_bounded() {
        let t = [StepEntry { from: 0, groups: 64, long: None }, StepEntry { from: 2048, groups: 128, long: None }];
        assert_eq!(groups_at(0, &t, 5000), 0);
        assert_eq!(groups_at(88, &[], 10), 88);
        assert_eq!((groups_at(88, &t, 10), groups_at(88, &t, 3000)), (64, 128));
        assert_eq!(groups_at(MAX_STEP_GROUPS, &[], 0), MAX_STEP_GROUPS);
        assert!(std::panic::catch_unwind(|| groups_at(MAX_STEP_GROUPS + 1, &[], 0)).is_err());
    }

    #[test]
    fn unpermute_inverts_the_converter() {
        // The converter's reshape(heads, 2, d_head/2).swapaxes(1, 2) on row numbers.
        let (heads, dh) = (2, 8);
        let original: Vec<usize> = (0..heads * dh).collect();
        let mut stored = Vec::new();
        for h in 0..heads {
            for j in 0..dh / 2 {
                for b in 0..2 {
                    stored.push(original[h * dh + b * dh / 2 + j]);
                }
            }
        }
        assert_ne!(stored, original);
        assert_eq!(unpermute_rows(&stored, 1, dh), original);
    }

    fn qwen_like() -> QuantConfig {
        QuantConfig { arch: "llama".into(), n_layers: 2, d_model: 896, n_heads: 14, n_kv_heads: 2, d_head: 64, d_ff: 4864,
            vocab: 1000, eps: 1e-6, rope_base: 1e6, max_context: 4096 }
    }

    /// d_head = 1 made `half = 0` and the permuted-row formula divide by zero; odd sizes
    /// have no RoPE pairs. Both are errors now, not panics.
    #[test]
    fn validate_refuses_head_sizes_without_pairs() {
        assert!(qwen_like().validate().is_ok());
        for dh in [1, 3, 63] {
            let e = QuantConfig { d_head: dh, ..qwen_like() }.validate().unwrap_err();
            assert!(e.contains("head size"), "{dh}: {e}");
        }
        // The same through the size derived from embedding_length / head_count.
        let c = QuantConfig { d_model: 32, n_heads: 32, n_kv_heads: 32, d_head: 32 / 32, ..qwen_like() };
        assert!(c.validate().is_err());
    }

    /// A transposed matrix (ffn_up stored [d_ff, d] instead of [d, d_ff]) has the right
    /// element count and used to load as garbage; it is refused now.
    #[test]
    fn transposed_gguf_matrices_are_refused() {
        let (d, ff) = (896usize, 4864usize);
        assert!(gguf_matrix_shape("ffn_up", &[d as u64, ff as u64], ff, d).is_ok());
        assert!(gguf_matrix_shape("ffn_up", &[d as u64, ff as u64, 1, 1], ff, d).is_ok());
        let e = gguf_matrix_shape("ffn_up", &[ff as u64, d as u64], ff, d).unwrap_err();
        assert!(e.contains("expected [896, 4864]"), "{e}");
        assert!(gguf_matrix_shape("x", &[d as u64 * ff as u64], ff, d).is_err());
        assert!(gguf_matrix_shape("x", &[d as u64, ff as u64, 2], ff, d).is_err());
        assert!(gguf_matrix_shape("v", &[d as u64], 1, d).is_ok());
    }

    /// The norm buffer layout needs a hidden size that is a multiple of 16.
    #[test]
    fn norm_buffer_refuses_sizes_that_are_not_multiples_of_16() {
        assert_eq!(norm_buffer_floats(48, 32), Ok(48 + 3 + 2));
        assert_eq!(norm_buffer_floats(896, 64), Ok(896 + 56 + 14));
        for d in [0, 40, 8, 900] {
            let e = norm_buffer_floats(d, 32).unwrap_err();
            assert!(e.contains("multiple of 16"), "{d}: {e}");
        }
        let e = QuantConfig { d_model: 904, n_heads: 113, n_kv_heads: 113, d_head: 8, ..qwen_like() }.validate().unwrap_err();
        assert!(e.contains("multiple of 16"), "{e}");
    }

    /// The families picked for the llama.cpp mixes (Q5_K_M: Q5_K + Q6_K; Q4_K_M of
    /// Qwen2.5-0.5B: Q4_K, Q6_K, Q5_0, Q8_0) and the fallbacks.
    #[test]
    fn step_family_covers_the_mixes() {
        use QType::*;
        assert_eq!(step_family(&[Q4K, Q6K, Q4K]), "step_k");
        assert_eq!(step_family(&[Q5K, Q6K]), "step_k5");
        assert_eq!(step_family(&[Q5K]), "step_k5");
        assert_eq!(step_family(&[Q4K, Q5K, Q6K]), "step_k456");
        assert_eq!(step_family(&[Q5_0, Q8_0, Q4K, Q6K]), "step_mix");
        assert_eq!(step_family(&[Q5_0, Q8_0]), "step_mix");
        assert_eq!(step_family(&[Q8_0]), "step_q8_0");
        assert_eq!(step_family(&[Q5K, Q5_0]), "step_any");
        assert_eq!(step_family(&[BF16, Q4K]), "step_any");
        assert_eq!(step_family(&[F16]), "step_any");
        // Every family chosen above is defined in both kernel files, both head sizes.
        let src = concat!(include_str!("../../../kernels/qinfer.hip"), include_str!("../../../kernels/qspec.hip"));
        for f in ["step_k", "step_k5", "step_k456", "step_q4_0", "step_q8_0", "step_bf16", "step_mix", "step_any"] {
            for p in ["qi_", "qv_"] {
                assert!(src.contains(&format!("QI_STEPS({p}{f},")), "{p}{f} missing");
            }
        }
    }

    #[test]
    fn gqa_tiles_fit_one_workgroup() {
        let on = WaveTuning { attn_gqa: AttnMode::Lds, ..WaveTuning::default() };
        assert_eq!(gqa_tiles(WaveTuning::default(), 4, 16, 16), None);
        assert_eq!(gqa_tiles(on, 4, 16, 16), Some(2));
        assert_eq!(gqa_tiles(on, 7, 16, 16), Some(1));
        assert_eq!(gqa_tiles(on, 1, 16, 16), Some(8));
        assert_eq!(gqa_tiles(on, 1, 3, 16), Some(3));
        assert_eq!(gqa_tiles(on, 17, 16, 16), None);
        assert_eq!(gqa_tiles(on, 9, 16, 8), None);
        assert_eq!(gqa_tiles(WaveTuning { attn_gqa_tiles: 9, ..on }, 2, 64, 16), Some(8));
        assert_eq!(gqa_tiles(WaveTuning { attn_gqa_tiles: 9, ..on }, 2, 64, 8), Some(4));
        for mw in [8, 16] {
            for r in 1..=mw {
                for tiles in 1..40 {
                    let p = gqa_tiles(on, r, tiles, mw).unwrap();
                    assert!(p >= 1 && r * p <= mw && p <= tiles);
                }
            }
        }
        assert_eq!(max_attn_waves(32), 16);
        assert_eq!(max_attn_waves(64), 8);
        assert!(include_str!("../../../kernels/qinfer.hip").contains("#define QB_ATTN_WAVES (WAVE == 64 ? 8 : 16)"));
    }

    /// The grouped prompt attention at the head counts of the real models: Qwen2.5-0.5B
    /// (14/2, R 7), Qwen2.5-1.5B (12/2, R 6), Qwen2.5-7B (28/4, R 7), Qwen3-4B (32/8, R 4):
    /// for every token count of a batch, both wave sizes and both grouped kernels, the
    /// launch stays inside the kernel's bound, covers every token and every buffer; with
    /// the option off nothing is checked (the default path is untouched); a batch past the
    /// end of the cache is refused before any launch.
    #[test]
    fn gqa_launch_at_real_head_counts() {
        let max_seq = 4096;
        for (h, kh, dh, d, ff) in [(14, 2, 64, 896, 4864), (12, 2, 128, 1536, 8960), (28, 4, 128, 3584, 18944), (32, 8, 128, 2560, 9728),
                                    (16, 2, 64, 1024, 2816), (64, 8, 128, 8192, 28672)] {
            let c = QuantConfig { n_heads: h, n_kv_heads: kh, d_head: dh, d_model: d, d_ff: ff, ..qwen_like() };
            let s = BatchBuffers::sizes(&c);
            let r = h / kh;
            for wave in [32, 64] {
                for mode in [AttnMode::Lds, AttnMode::Group] {
                    let tun = WaveTuning { attn_gqa: mode, ..WaveTuning::default() };
                    for t in 1..=UBATCH {
                        for pos in [0, max_seq - t] {
                            let g = gqa_launch(tun, h, kh, dh, t, pos, max_seq, wave, s[2], s[3]).unwrap().unwrap();
                            assert!(g.threads <= max_attn_waves(wave) * wave && g.threads == r * g.tpg * wave);
                            assert_eq!(g.blocks % kh, 0);
                            assert!((g.blocks / kh) * g.tpg * wave >= t, "{h}/{kh} t {t}: tokens not covered");
                            assert!(g.tpg >= 1 && (g.blocks / kh - 1) * g.tpg * wave < t, "{h}/{kh} t {t}: empty workgroup");
                        }
                        assert!(gqa_launch(tun, h, kh, dh, t, max_seq - t + 1, max_seq, wave, s[2], s[3]).is_err());
                    }
                    assert!(gqa_launch(tun, h, kh, dh, UBATCH + 1, 0, max_seq, wave, s[2], s[3]).is_err(), "past the batch buffers");
                }
                // Option off: never an error, never a grouped launch (whatever the shape).
                assert_eq!(gqa_launch(WaveTuning::default(), h, kh, dh, UBATCH + 1, max_seq, max_seq, wave, 0, 0), Ok(None));
            }
        }
        // R 7 with the default 8 / r rule: one tile per workgroup, 7 waves.
        let on = WaveTuning { attn_gqa: AttnMode::Lds, ..WaveTuning::default() };
        assert_eq!(gqa_launch(on, 14, 2, 64, 512, 0, 4096, 32, 1 << 30, 1 << 30).unwrap(), Some(GqaLaunch { blocks: 32, threads: 224, tpg: 1 }));
        assert_eq!(gqa_launch(on, 12, 2, 128, 100, 0, 4096, 32, 1 << 30, 1 << 30).unwrap(), Some(GqaLaunch { blocks: 8, threads: 192, tpg: 1 }));
        assert_eq!(gqa_launch(on, 32, 8, 128, 100, 0, 4096, 32, 1 << 30, 1 << 30).unwrap(), Some(GqaLaunch { blocks: 16, threads: 256, tpg: 2 }));
        // R 8: the whole workgroup is one tile of the group (8 waves of 32, or of 64).
        assert_eq!(gqa_launch(on, 16, 2, 64, 100, 0, 4096, 32, 1 << 30, 1 << 30).unwrap(), Some(GqaLaunch { blocks: 8, threads: 256, tpg: 1 }));
        assert_eq!(gqa_launch(on, 64, 8, 128, 100, 0, 4096, 64, 1 << 30, 1 << 30).unwrap(), Some(GqaLaunch { blocks: 16, threads: 512, tpg: 1 }));
    }

    #[test]
    fn step_tables_are_checked() {
        let (card, t) = parse_step_table("# tuned\ncard AMD Radeon RX 6750 XT\n0 88 short\n1024 112 # long\n3968 128 long\n").unwrap();
        assert_eq!(card.as_deref(), Some("AMD Radeon RX 6750 XT"));
        let e = |from, groups, long| StepEntry { from, groups, long };
        assert_eq!(t, vec![e(0, 88, Some(false)), e(1024, 112, None), e(3968, 128, Some(true))]);
        for bad in ["0 0", "0 257", "5 88", "0 88\n0 96", "0 88\n100 90\n50 96", "0", "x y", "0 -1", "0 88 medium", "0 88 long x"] {
            assert!(parse_step_table(bad).is_err(), "{bad:?} accepted");
        }
        assert!(check_step_table(&[]).is_ok());
        assert!(check_step_table(&vec![e(0, 1, None); 65]).is_err());
    }

    /// The int8 batch input (`qb_input8`) of every batched multiply fits the buffers sized
    /// for the f16 input, for every token count a batch can have.
    #[test]
    fn int8_input_fits_the_batch_buffers() {
        for c in [qwen_like(), QuantConfig { d_model: 2560, n_heads: 32, n_kv_heads: 8, d_head: 128, d_ff: 9728, ..qwen_like() }] {
            let [.., xb, xs] = BatchBuffers::sizes(&c);
            for cols in [c.d_model, c.n_heads * c.d_head, c.d_ff] {
                for t in [1, 15, 16, 17, UBATCH] {
                    assert!(qint8::xb_bytes(cols, t) <= xb, "xb {cols} x {t}");
                    assert!(qint8::xs_bytes(cols, t) <= xs, "xs {cols} x {t}");
                }
            }
        }
        assert_eq!(int8_kernels(QType::BF16), None);
        assert!(int8_kernels(QType::Q6K).is_some());
    }

    #[test]
    fn hf_names() {
        assert_eq!(hf_name("token_embd.weight"), "model.embed_tokens.weight");
        assert_eq!(hf_name("blk.12.attn_q.bias"), "model.layers.12.self_attn.q_proj.bias");
        assert_eq!(hf_name("blk.0.ffn_norm.weight"), "model.layers.0.post_attention_layernorm.weight");
        assert_eq!(hf_name("blk.3.attn_k_norm.weight"), "model.layers.3.self_attn.k_norm.weight");
    }
}
