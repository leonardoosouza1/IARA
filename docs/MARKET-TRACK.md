# IARA — Market Track: Standard Model Training

> The path to proving the IARA engine on real-world models.
> Updated: 2026-12-14.

---

## 1. Goal

Prove that IARA trains and serves standard transformer models (Llama, Qwen, Mistral)
faster than PyTorch+ROCm on AMD GPUs. Open-source, production-quality.

**Target users:**
- ML engineers with AMD GPUs who can't use CUDA
- Companies with MI300X clusters wanting native AMD performance
- Researchers who want a lightweight, hackable training engine

---

## 2. What "Works in the Market" Means

Models people actually use and fine-tune today:

| Model Family | Sizes | Tokenizer | Attention | Norm | Activation |
|-------------|-------|-----------|-----------|------|------------|
| Llama 3.x | 1B, 3B, 8B, 70B | BPE (128k vocab) | GQA | RMSNorm | SwiGLU |
| Qwen 2.5 | 0.5B, 1.5B, 3B, 7B, 14B, 72B | BPE (151k vocab) | GQA | RMSNorm | SwiGLU |
| Mistral | 7B, 8×7B | BPE (32k vocab) | GQA + SWA | RMSNorm | SwiGLU |
| Gemma 2 | 2B, 9B, 27B | BPE (256k vocab) | GQA | RMSNorm | GELU |
| Phi-3/4 | 3.8B, 14B | BPE (32k vocab) | GQA | RMSNorm | SwiGLU |

**Common denominator:** GQA attention, RMSNorm, SwiGLU, BPE tokenizer, safetensors format.

We already have RMSNorm and SwiGLU. Missing: GQA, RoPE, BPE tokenizer, model loading.

---

## 3. What IARA Already Supports

| Component | Status | Notes |
|-----------|--------|-------|
| RMSNorm | ✅ | Forward + backward, f64 reference |
| LayerNorm | ✅ | Forward + backward, f64 reference |
| SwiGLU / GELU / SiLU | ✅ | Forward + backward |
| Multi-Head Attention (MHA) | ✅ | But NOT GQA |
| Linear layer | ✅ | GEMM forward + backward |
| AdamW optimizer | ✅ | + fused single-pass kernel |
| Safetensors read/write | ✅ | Compatible with HuggingFace |
| Cosine LR schedule | ✅ | Warmup + cosine decay |
| Gradient clipping | ✅ | Global norm |
| Data loading (mmap) | ✅ | Shuffle, batching |
| HTTP server | ✅ | OpenAI-compatible API |
| Sampling (temp/top-k/top-p) | ✅ | Fully implemented |
| BPE Tokenizer | ❌ | **Need to build** |
| Grouped Query Attention (GQA) | ❌ | **Need to build** |
| RoPE (Rotary Position Embedding) | ❌ | **Need to build** |
| HF model name mapping | ❌ | **Need to build** |
| FP8 training | ❌ | Planned (Tier 1.5) |
| FlashAttention | ❌ | Planned (Tier 2) |

---

## 4. Implementation Plan

### Phase 1: Load & Fine-tune (Critical Path)

#### 4.1 BPE Tokenizer (iara-data)

Load HuggingFace `tokenizer.json` files. These use the BPE algorithm with:
- A vocabulary (token → id mapping)
- Merge rules (byte pairs to merge in order)
- Special tokens (BOS, EOS, PAD, UNK)
- Pre-tokenization rules (split on whitespace, punctuation)

**What to build:**
- JSON parser for tokenizer.json (we already have a JSON parser in iara-ckpt)
- BPE encode: text → token ids (apply merge rules greedily)
- BPE decode: token ids → text
- Special token handling (BOS/EOS)
- Fast lookup via hash map (pure Rust, no external crates)

**Test:** Load Qwen2.5 tokenizer, encode "Olá mundo", verify same token ids as
Python `transformers.AutoTokenizer`.

#### 4.2 GQA — Grouped Query Attention (iara-nn)

Modern models use GQA to reduce KV cache size:
- Q has `n_heads` heads (e.g. 32)
- K and V have `n_kv_heads` heads (e.g. 8)
- Each KV head is shared by `n_heads / n_kv_heads` Q heads (e.g. 4)

**What to change:**
- `Attention` struct: add `n_kv_heads` field
- QKV projection: Q is [d_model, d_model], K/V are [d_model, d_kv] where d_kv = n_kv_heads × d_head
- In attention computation: repeat/broadcast K/V to match Q head count
- Backward pass: aggregate gradients back to the smaller KV dimensions

**Kernel impact:** Attention score kernel needs to handle the head count mismatch.
Add a `gqa_repeat` kernel or handle in the attention kernel itself.

**Reference:** Llama uses n_heads=32, n_kv_heads=8 for 7B.

#### 4.3 RoPE — Rotary Position Embedding (iara-kernels + iara-nn)

Every modern model uses RoPE instead of absolute position embeddings:
- Apply rotation to Q and K based on position
- Rotation angle = position × frequency (geometric series)
- Frequencies: theta_i = base^(-2i/d_head), base typically 10000 or 500000

**What to build:**
- `rope_fwd_f32` kernel: apply rotary embedding to Q and K in-place
- `rope_bwd_f32` kernel: backward pass (rotation is its own inverse with negated angle)
- Precompute cos/sin tables on init (one per position × d_head/2)
- Support for different RoPE variants: standard, NTK-aware, YaRN (for extended context)

**Kernel:**
```
For each position p, head dimension pair (2i, 2i+1):
  cos_θ = cos(p / base^(2i/d))
  sin_θ = sin(p / base^(2i/d))
  q_new[2i]   = q[2i] * cos_θ - q[2i+1] * sin_θ
  q_new[2i+1] = q[2i] * sin_θ + q[2i+1] * cos_θ
```

#### 4.4 HuggingFace Model Loader (iara-train or new module)

Map HuggingFace weight names to IARA parameter names:

**Qwen2.5 naming:**
```
model.embed_tokens.weight                    → embed.weight
model.layers.{i}.self_attn.q_proj.weight     → blocks.{i}.attn.q.weight
model.layers.{i}.self_attn.k_proj.weight     → blocks.{i}.attn.k.weight
model.layers.{i}.self_attn.v_proj.weight     → blocks.{i}.attn.v.weight
model.layers.{i}.self_attn.o_proj.weight     → blocks.{i}.attn.out.weight
model.layers.{i}.mlp.gate_proj.weight        → blocks.{i}.mlp.gate.weight
model.layers.{i}.mlp.up_proj.weight          → blocks.{i}.mlp.up.weight
model.layers.{i}.mlp.down_proj.weight        → blocks.{i}.mlp.down.weight
model.layers.{i}.input_layernorm.weight      → blocks.{i}.norm1.weight
model.layers.{i}.post_attention_layernorm.weight → blocks.{i}.norm2.weight
model.norm.weight                            → final_norm.weight
lm_head.weight                               → lm_head.weight
```

**What to build:**
- Read `config.json` from model directory (parse hidden_size, num_layers, etc.)
- Build Layout from config
- Load safetensors shards (model-00001-of-00004.safetensors etc.)
- Map weight names and copy into IARA Param structures

---

## 5. Training Recipes

### Recipe A: Fine-tune Qwen2.5-0.5B (Local, 12 GB)

**Purpose:** First end-to-end proof that IARA can fine-tune a real model.

```toml
[model]
family = "qwen2.5"
size = "0.5b"
checkpoint = "/media/llm-data/models/qwen2.5-0.5b/"

[optimizer]
type = "adamw"
lr = 2e-5
weight_decay = 0.01

[schedule]
warmup_steps = 100
total_steps = 1000

[data]
dataset = "portuguese_instruction_set"
batch_size = 4
seq_len = 2048

[hardware]
gpu_arch = "gfx1030"
mixed_precision = true  # BF16
```

**Memory estimate:** 0.5B × 16 bytes = 8 GB. Fits in 12 GB with batch=4.

### Recipe B: Fine-tune Qwen2.5-7B FP8 (MI300X)

```toml
[model]
family = "qwen2.5"
size = "7b"
checkpoint = "/media/llm-data/models/qwen2.5-7b/"

[optimizer]
type = "adamw"
lr = 1e-5

[hardware]
gpu_arch = "gfx942"
precision = "fp8"  # E4M3 forward, E5M2 backward
```

**Memory:** 7B × 14 bytes = 98 GB. Batch=64 × seq=2048 activations ≈ 40 GB.
Total ≈ 138 GB / 192 GB available. Comfortable.

### Recipe C: Train from Scratch 3B (MI300X)

For when we want a model that's fully ours (not fine-tuned from someone else's).

**Architecture:** Llama-style 3B
- d_model=3072, n_heads=24, n_kv_heads=8, n_layers=28
- SwiGLU MLP, RMSNorm, RoPE
- BPE tokenizer (custom or borrowed)
- Context: 4096 tokens

**Data needed:** ~60B tokens (Chinchilla scaling). ~60 GB raw text.
**Training time estimate:** ~50 hours on MI300X at FP8.

---

## 6. Benchmark Plan

To prove IARA is faster than PyTorch+ROCm, measure:

| Metric | How | Target |
|--------|-----|--------|
| Tokens/second (training) | Log throughput during training | >PyTorch baseline |
| Time to convergence | Same model, same data, same hyperparams | ≤PyTorch |
| Peak VRAM usage | Monitor during training | <PyTorch (arena allocator) |
| Kernel utilization | rocprofv3 hardware counters | >85% compute, >80% memory BW |
| Startup time | Load model + first forward pass | <PyTorch (no Python overhead) |

---

## 7. Downloading Models (Needs Leonardo's OK)

To fine-tune, we need to download model weights:

| Model | Size on Disk | Source | Downloaded? |
|-------|-------------|--------|-------------|
| Qwen2.5-0.5B | ~1 GB | HuggingFace | ❌ |
| Qwen2.5-1.5B | ~3 GB | HuggingFace | ❌ (have GGUF in llm-lab) |
| Qwen2.5-7B | ~15 GB | HuggingFace | ❌ |
| Llama-3.2-1B | ~2 GB | HuggingFace (gated) | ❌ |
| Llama-3.2-3B | ~6 GB | HuggingFace (gated) | ❌ |

Storage goes to `/media/llm-data/models/`. Currently ~12 GB free — need to
check/clean before downloading larger models.
