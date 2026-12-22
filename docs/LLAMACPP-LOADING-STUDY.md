# How llama.cpp loads and runs quantized models, and what IARA does

Read-only study of a llama.cpp tree (commit `c351b7e30` of a fork with extra "turbo" types; the upstream types
and ids are unchanged). File
references are to that tree. Every layout below is also implemented in
`crates/iara-ckpt/src/gguf.rs` and checked against ggml's own compiled `dequantize_row_*`
(test `dequant_matches_ggml_on_random_blocks`).

## 1. The GGUF container (`ggml/src/gguf.cpp`)

All integers little-endian.

| Field | Type | Notes |
|---|---|---|
| magic | 4 bytes `GGUF` | |
| version | u32 | 1 rejected; 2 and 3 accepted (3 = current) |
| n_tensors | i64 | must be `0..SIZE_MAX/sizeof(info)` |
| n_kv | i64 | same bound |
| n_kv x key/value | string key, i32 type, value | |
| n_tensors x info | string name, u32 n_dims, n_dims x i64 ne, i32 type, u64 offset | |
| padding | to `general.alignment` (u32, default 32) | |
| data | tensors | |

- **String**: u64 length + bytes, no terminator. ggml caps a string at 1 GiB and at the bytes
  left in the file (`gguf.cpp:338-345`).
- **Value types**: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array,
  10 u64, 11 i64, 12 f64. An array is element type (i32) + count (u64) + elements. **Arrays of
  arrays are rejected** (`gguf.cpp:521-545`). Arrays are capped at 2^30 elements.
- **Keys** must be unique (`gguf.cpp:513`); tensor names unique (`:596`) and shorter than
  `GGML_MAX_NAME` = 64.
- **alignment** must be a non-zero power of two (`:563`). It is read with
  `gguf_get_val_u32`, which asserts the type is u32.
- **Tensor info checks** (`:610-690`): `n_dims <= 4`; every `ne >= 0`; the product must not
  overflow int64; `ne[0]` must be a multiple of the block size; the byte size must fit `size_t`.
- **Offsets**: the data section starts at the header end rounded up to the alignment. Tensor `i`
  must start exactly at the running sum of the previous tensors' sizes, each padded to the
  alignment (`:714-731`): tensors are back to back, in directory order.
- Shapes are in ggml order: `ne[0]` is the contiguous row length. A Hugging Face weight
  `[out, in]` is stored as `ne = [in, out]`.

## 2. Block layouts and dequantization

`d`, `dmin`, `m` are IEEE half (f16). A "row" in ggml is `ne[0]` elements and always a whole
number of blocks. Below, `q` is the stored code and `x` the dequantized value.

### 2.1 Blocks of 32 (`ggml-common.h:173-235`)

| Type | id | Bytes | Layout | Element `j` (0..16) and `j + 16` |
|---|---|---|---|---|
| Q4_0 | 2 | 18 | `d`, `qs[16]` | `q = qs[j] & 15` / `qs[j] >> 4`; `x = d (q - 8)` |
| Q4_1 | 3 | 20 | `d`, `m`, `qs[16]` | same codes; `x = d q + m` |
| Q5_0 | 6 | 22 | `d`, `qh[4]` (u32), `qs[16]` | low 4 bits as Q4_0, bit 4 = bit `j` / bit `j + 16` of `qh`; `x = d (q - 16)` |
| Q5_1 | 7 | 24 | `d`, `m`, `qh[4]`, `qs[16]` | as Q5_0; `x = d q + m` |
| Q8_0 | 8 | 34 | `d`, `qs[32]` i8 | element `j` (0..32): `x = d qs[j]` |
| IQ4_NL | 20 | 18 | `d`, `qs[16]` | codes as Q4_0; `x = d T[q]`, `T = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}` |

Note the element order: the low nibbles of the 16 bytes are elements 0..15, the high nibbles
16..31 (not interleaved).

### 2.2 K-quants: super-blocks of 256 (`ggml-common.h:360-438`, `ggml-quants.c`)

**Q4_K** (id 12, 144 bytes): `d`, `dmin`, `scales[12]`, `qs[128]`. Eight sub-blocks of 32.
Six-bit scale `sc[i]` and min `mn[i]` from `scales` (`get_scale_min_k4`, `ggml-quants.c:763`):

```
i < 4:  sc = s[i] & 63;                        mn = s[i + 4] & 63
i >= 4: sc = (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4)
        mn = (s[i + 4] >> 4)  | ((s[i]     >> 6) << 4)
```

Sub-blocks come in pairs sharing 32 bytes: element `l` of sub-block `2p` is `qs[32 p + l] & 15`,
of sub-block `2p + 1` is `qs[32 p + l] >> 4`. `x = d sc[i] q - dmin mn[i]`.

**Q5_K** (id 13, 176 bytes): `d`, `dmin`, `scales[12]`, `qh[32]`, `qs[128]`. As Q4_K, plus a
fifth bit: element `l` (0..32) of sub-block `i` takes bit `i` of `qh[l]` as bit 4
(`dequantize_row_q5_K`, `ggml-quants.c:1614`, where `u1, u2` walk the bits two at a time).
`x = d sc[i] q - dmin mn[i]`, `q` in 0..31.

**Q6_K** (id 14, 210 bytes): `ql[128]`, `qh[64]`, `scales[16]` (i8), `d`. Element
`i = 128 h + 32 r + l` (`h` half, `r` 0..3, `l` 0..31): low nibble from `ql[64 h + l]`
(`r` = 0, 2) or `ql[64 h + 32 + l]` (`r` = 1, 3), low nibble for `r` < 2, high nibble for
`r` >= 2; bits 4-5 = `(qh[32 h + l] >> 2 r) & 3`. Scale `scales[8 h + 2 r + l / 16]`.
`x = d scale (q - 32)`.

**Q2_K** (id 10, 84 bytes): `scales[16]`, `qs[64]`, `d`, `dmin`. Element
`i = 128 h + 32 j + 16 k + l` (`j` 0..3, `k` 0..1, `l` 0..15): `q = (qs[32 h + 16 k + l] >> 2 j) & 3`,
pair `s = scales[8 h + 2 j + k]`; `x = d (s & 15) q - dmin (s >> 4)`.

**Q3_K** (id 11, 110 bytes): `hmask[32]`, `qs[64]`, `scales[12]`, `d`. Same `h, j, k, l` split:
low bits `(qs[32 h + 16 k + l] >> 2 j) & 3`, minus 4 when bit `4 h + j` of `hmask[16 k + l]` is
clear. Sixteen 6-bit scales: low 4 bits from nibble `i % 8` of `scales[i % 8]` (low nibble for
`i < 8`, high for `i >= 8`), high 2 bits = `(scales[8 + i % 4] >> 2 (i / 4)) & 3`; signed scale
`s - 32`. `x = d (s - 32) q`.

Other ids, accepted by IARA's parser with their sizes but not dequantized: Q8_1 (9, 36 B /32),
Q8_K (15, 292 B /256), IQ2_XXS 16 (66), IQ2_XS 17 (74), IQ3_XXS 18 (98), IQ1_S 19 (50), IQ3_S 21
(110), IQ2_S 22 (82), IQ4_XS 23 (136), IQ1_M 29 (56), TQ1_0 34 (54), TQ2_0 35 (66), MXFP4 39
(17 per 32). IQ types use code books (`iq2xxs_grid` etc. in `ggml-common.h`) and are not
needed for the Q4_K_M / Q5_K_M / Q6_K / Q8_0 files used here.

### 2.3 Which types a "Q4_K_M" file really contains (`src/llama-quant.cpp`)

- Q4_K_M: Q4_K everywhere, Q6_K for `attn_v` and `ffn_down` of half the layers
  (`use_more_bits`: the first and last eighth and every third in between) and for `output`.
- Q4_K_S: Q5_K for `ffn_down` of the first eighth of the layers (`:604`).
- Q5_K_M: Q5_K, Q6_K as above. Q3_K_M/L: Q3_K with Q4_K/Q5_K for `attn_output` and `attn_v`.
- **Fallback when a row is not a multiple of 256** (`tensor_type_fallback`, `:362-390`):
  Q4_K -> **Q5_0**, Q5_K -> **Q5_1**, Q6_K -> **Q8_0**, Q2_K/Q3_K -> Q4_0, IQ -> IQ4_NL.
  Qwen2.5-0.5B has `d_model = 896 = 3.5 x 256`, so every matrix with 896 columns of its Q4_K_M
  file is Q5_0 and its Q5_K_M file uses Q5_1.

So a loader that handles Q4_K, Q6_K, Q4_0, Q8_0 (IARA before this work) rejects Q4_K_S,
Q5_K_M, Q5_K_S, Q3_K files and any Q4_K_M of a model with rows not a multiple of 256.

## 3. Loading (`src/llama-model-loader.cpp`, `src/llama-mmap.cpp`)

1. `gguf_init_from_file(no_alloc = true)` parses only the header; tensors are created as
   metadata (`ggml_context` without data).
2. Weights are assigned to backend buffers (GPU per layer with `-ngl`).
3. **mmap path (default)**: the whole file is mapped read-only (`llama_mmap`, with
   `POSIX_MADV_WILLNEED` prefetch or `MADV_RANDOM` under NUMA, `llama-mmap.cpp:489-508`). For a
   tensor on the GPU, `ggml_backend_tensor_set(cur, mmap_ptr, ...)` copies straight from the
   page cache to VRAM (`llama-model-loader.cpp:1571`); for a tensor on the CPU, the buffer
   *is* the mapping (zero copy). Afterwards the ranges no CPU tensor uses are unmapped
   (`unmap_fragment`), so the file pages leave the process.
4. **no-mmap path**: four 64 MiB pinned host buffers in a ring; read a chunk with `read_raw`,
   `ggml_backend_tensor_set_async`, record an event, reuse the buffer once its event is done
   (`:1427-1630`). Peak host memory: 256 MiB of pinned buffers, independent of model size.
5. `--check-tensors` runs `ggml_validate_row_data` (NaN/Inf in scales) on a thread pool.

Weights stay in their file encoding in VRAM: llama.cpp never repacks K-quants for the GPU
(only the CPU backend has "repack" buffer types for some types).

## 4. Quantized matrix products on HIP/CUDA (`ggml/src/ggml-cuda/`)

`ggml_cuda_mul_mat` (`ggml-cuda.cu:2336-2405`) chooses per product:

- **MMVQ** (`mmvq.cu`), batch <= 8 (`MMVQ_MAX_BATCH_SIZE`): the activations are first
  quantized to **Q8_1** blocks (int8 + f16 scale + f16 sum), then each thread does integer dot
  products (`dp4a` / `v_dot4`) of weight codes against int8 activations (`vecdotq.cuh`, e.g.
  `vec_dot_q4_K_q8_1` at :816, `vec_dot_q5_K_q8_1` at :862). The K-quant min term uses the
  Q8_1 block sum.
- **MMQ** (`mmq.cu`/`mmq.cuh`), larger batches: tiles of weights are dequantized to int8 in
  shared memory, multiplied with Q8_1 activations by MMA/WMMA/MFMA or dp4a. On AMD it is used
  for CDNA3 always, for <= 128 tokens otherwise, and for Q4_0/Q4_1/Q5_0/Q5_1 and small Q4_K/Q5_K
  batches (`ggml_cuda_should_use_mmq`, `mmq.cu:265-345`).
- **Dequantize + hipBLAS**: for big batches of other types the weights are converted to f16
  (`convert.cu`) into a temporary buffer and a BLAS GEMM runs.

## 5. Activation memory: the graph allocator (`ggml/src/ggml-alloc.c`)

The forward pass is a static graph. `ggml_gallocr_reserve` walks it once in topological order
with reference counts (`n_children`, `n_views`), places each intermediate tensor in a best-fit
free block (`ggml_dyn_tallocr_alloc`, `:200`), frees a tensor when its last consumer has run
(`ggml_gallocr_free_node`, `:689`), and reuses a parent's memory in place when the operation
allows it (`ggml_op_can_inplace`, `:21`, `:630-660`). The peak of this simulation sizes one
compute buffer per backend, allocated once; later graphs of the same shape reuse it.

## 6. IARA today and the gaps

### 6.1 What IARA had before this work (the previous public version, 12ef792)

| Area | IARA | File |
|---|---|---|
| GGUF parse | mmap + header parse; reads v2/v3, metadata, tensor directory | `crates/iara-ckpt/src/gguf.rs` |
| Host dequant | F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, Q6_K | same |
| GPU encodings | Q4_K, Q6_K, Q4_0, Q8_0, BF16, F16 (weights stay quantized, repacked into a wave-interleaved layout) | `kernels/qinfer.h`, `kernels/qinfer.hip`, `crates/iara-serve/src/qpack.rs` |
| Safetensors | mmap, BF16/F16/F32 | `crates/iara-ckpt/src/safetensors.rs` |
| HF -> GPU | quantize on load to Q8_0 / Q4_0 / BF16 | `crates/iara-serve/src/qmodel.rs` (`WeightSource::Hf`) |
| Architectures | `qwen2`, `qwen3`, `llama` (dense, head size 64/128) | `qmodel.rs` `QuantConfig::from_gguf` |
| Loading | tensor by tensor from the mapping: whole tensor repacked into a host `Vec<u32>`, then one host-to-device copy | `QuantModel::load` |
| Fine-tune | HF safetensors only (Qwen2), bf16 | `crates/iara-finetune` |
| BRASA | own safetensors checkpoints | `crates/iara-brasa` |

### 6.2 Gap table

| # | Gap | Effect | Where | Status in `main` |
|---|---|---|---|---|
| G1 | Parser: `general.alignment = 0` divides by zero (panic); `n_dims` up to 2^32 allocates up to 32 GB; nested arrays recurse without limit; shape product overflows; partial blocks accepted; duplicate names silently overwrite; misaligned / overlapping tensors accepted; tensor ranges only checked on read | crash or abort on malformed files | `gguf.rs` `GgufFile::open` | **fixed**, 9 hostile-input tests |
| G2 | `as_u32()` truncated u64 and wrapped negative i32 | wrong token ids / sizes from bad metadata | `GgufValue::as_u32` | **fixed** (checked conversion) |
| G3 | Any tensor of an IQ/TQ/MXFP4 type made the whole file unreadable (unknown type at open) | cannot even read metadata | `GgmlType::from_u32` | **fixed** (sizes known, dequant still refused) |
| G4 | No Q5_0, Q5_1, Q5_K, Q2_K, Q3_K, IQ4_NL host dequant | | `dequantize_to_f32` | **added**, checked bit-for-bit against ggml |
| G5 | No GPU path for Q5_K / Q5_0 | Q4_K_S, Q5_K_M/S, Q3_K_L files and Qwen2.5-0.5B Q4_K_M refused | `qinfer.h`, `qinfer.hip`, `qpack.rs` | **added** (single-token, batched, embedding); GPU test queued |
| G6 | Q5_1, Q3_K, Q2_K, IQ types on the GPU | Q5_K_M of 0.5B, Q3_K files, IQ files refused | | open |
| G7 | Host RAM at load: one full repacked copy of each tensor (largest: the embedding) | measured below | `QuantModel::load` | see §6.3 |
| G8 | Config from GGUF trusted: `head_count = 0` or `embedding_length = 0` divides by zero | panic on bad file | `QuantConfig::from_gguf` | **fixed** (validated) |
| G9 | No GGUF writer | cannot export or requantize | | **added** `GgufBuilder` (streaming) |
| G10 | Graph memory planner | IARA sizes every buffer by hand (`required_bytes`); fine for the fixed decoder, no planner | `qmodel.rs` | not needed now |
| G11 | MMVQ-style int8 activations | IARA keeps f32 inputs in scalar registers and converts codes to f32/f16 instead; faster at batch 1 on RDNA2 (README), batched path uses f16 `v_dot2` | | design difference, not a gap |
| G12 | Qwen2.5 GGUF and Llama 3 GGUF never tried with a real file | | README | open (no such file on the machine; no downloads) |
| G13 | `f32_to_f16` truncated and flushed values below 6.1e-5 to zero | quantize-at-load (HF -> q8_0 / q4_0) zeroed every Q8_0 block whose largest weight was below 0.0078 and every Q4_0 block below 4.9e-4; found when the Q5_K quantiser (scales near 2e-5) gave 18x ggml's error | `gguf.rs` `f32_to_f16` | **fixed**: round to nearest even with subnormals, exhaustive test over all 65,536 f16 values |
| G14 | No Q5_0 / Q5_K targets for HuggingFace weights | | `qpack::quantize_rows`, `--format` | **added** `q5_0` (bit-identical codes to ggml's `quantize_row_q5_0_ref`) and `q5_k` (RMS error 1.05x ggml's) |

### 6.3 Host memory while loading

`QuantModel::load` now packs each matrix in pieces of at most 32 MB through one reused host
buffer and uploads each piece; HuggingFace rows are converted to the target encoding piece by
piece too (before: the whole matrix as f32, then quantized, then packed). After a GGUF tensor is
on the GPU its mapped pages are dropped (`GgufFile::release`, `MADV_DONTNEED`), so the file does
not stay resident in the process. Peak resident memory is printed after every load
(`[iara-serve] ... host memory: peak ...`).
