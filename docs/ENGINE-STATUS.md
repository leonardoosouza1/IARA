# Engine status (`main`, 2026-12-22)

What the IARA engine can do, and how far each piece is proven.

Status words:
- **implemented**: the code is in `main`.
- **CPU-tested**: a test that runs without a GPU covers it (`cargo test --workspace` with the GPU hidden).
- **GPU-tested (gfx1030)**: a GPU test passed on an RX 6750 XT (gfx1031 run as gfx1030, wave32).
  **GPU-tested (gfx942)**: it also passed on an MI300X. Where only one is named, the other was not run.
- **missing**: not in `main`.

## Models

| Model | Run | Train | Status |
|---|---|---|---|
| Qwen3-4B, GGUF Q4_K_M | yes | no | checked against llama.cpp and an exact forward pass |
| Qwen2.5-0.5B and 1.5B, GGUF (Q4_K_M, Q5_K_M) | yes | no | measured against llama.cpp on the same files |
| Qwen2.5-0.5B and 1.5B, Hugging Face (bf16, q8_0, q4_0) | yes | fine-tuning: LoRA or all weights | checked; gradients compared with an independent 64-bit model |
| Qwen2.5-7B-Instruct, GGUF Q4_K_M | yes, on the MI300X | LoRA tried on the MI300X, correctness there not checked | speed measured; answers not reviewed |
| Llama 3 / 3.1 8B, GGUF | should load | no | only the file layout is tested; no real file tried |
| BRASA 9.4 M to 177 M (byte-level) | yes | from scratch | see [BRASA.md](BRASA.md) |

Not supported: Mistral, Gemma, Llama 2, mixture-of-experts, several GPUs. GGUF types that run on the GPU: Q4_K, Q5_K,
Q6_K, Q4_0, Q5_0, Q8_0, F16, BF16, F32. Other types are refused with an error that names them.

## Capabilities

| Capability | Status | Tests |
|---|---|---|
| Load safetensors (Qwen2.5/Qwen3, Hugging Face folder) for `iara serve` | implemented, GPU-tested (gfx1030) | server smoke tests: greedy answers of the old and new server identical |
| Load BRASA checkpoints (`load_weights`, trainer `load_checkpoint`) | implemented, CPU-tested, GPU-tested (gfx1030) | `iara-brasa/tests/contracts.rs`, `tests/gpu_checkpoint.rs` |
| GGUF reader on hostile files (alignment, dims, nested arrays, overflow, partial blocks, budget) | implemented, CPU-tested | `iara-ckpt/tests/gguf_hostile.rs`, `iara-ckpt/tests/contracts.rs` |
| GGUF host dequantization: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL | implemented, CPU-tested | `ggml_dequant_reference.rs` (with `IARA_GGML_BASE_SO` it compares against ggml itself, else built-in cases) |
| GGUF types on the GPU: Q4_0, Q8_0, Q4_K, Q5_K, Q5_0, Q6_K, BF16, F16 (F32 stored as BF16) | implemented, GPU-tested (gfx1030) | quantised-inference tests against a scalar reference; real loads of bf16 and Q4_K_M files |
| Other GGUF types on the GPU (Q4_1, Q5_1, Q2_K, Q3_K, IQ*) | missing (refused with an error naming the type) | |
| GGUF writer, Hugging Face → GGUF converter | implemented, CPU-tested | `gguf_write.rs` tests; `examples/hf_to_gguf.rs` |
| Word-level repacking of Q4_K/Q5_K/Q6_K/Q5_0/Q8_0, overlapped upload, opt-in pack cache | implemented, CPU-tested, GPU-tested (gfx1030) | packer tests with partial super-blocks and permuted rows; same output bits as the previous loader |
| Qwen generation with KV cache (`iara serve`, `iara bench`) | implemented, GPU-tested (gfx1030) | server smoke tests; `iara-versus` head-to-head runs |
| Single-launch decode step, with optional relaunch of a cancelled step (`step_retries`) | implemented, GPU-tested (gfx1030) | same bits with and without the relaunch; cancelled steps counted by `iara bench` |
| int8 prompt products, per-position decode table, grouped prompt attention (all opt-in) | implemented, GPU-tested (gfx1030) | `qinfer_int8_gpu` against f64; decode table logits identical to the default path |
| BRASA generation with KV cache (`CachedGenerator`, `brasa generate`) | implemented, GPU-tested (gfx1030) | `tests/gpu_cache.rs` (every byte equals a full forward); `tests/gpu_oracle.rs` (cached generation against the CPU oracle) |
| Sampling chain (llama.cpp order and maths: penalties, DRY, top-n-sigma, top-k, typical, top-p, min-p, XTC, temperature, dynatemp, Mirostat 1/2, logit bias) | implemented, CPU-tested | `iara-serve/src/sampler/tests.rs` (hand cases against llama.cpp; MT19937 against libstdc++) |
| Stop strings, UTF-8-safe streaming | implemented, CPU-tested | `stream.rs` tests (20,000 random strings) |
| Random seed per request when none is named; an explicit seed always wins | implemented, CPU-tested | `seed_is_random_unless_the_request_names_one`, `a_seed_the_caller_holds_wins_unless_the_body_names_one`, `generate_sampling_keeps_the_cli_seed` |
| BRASA server (`iara brasa serve`): /v1/completions, /v1/chat/completions (stream), /v1/models, /health, /metrics; 1–8 slots | implemented, CPU-tested end to end with a host engine | `brasa_server/tests.rs` `end_to_end` (see below) |
| `iara serve` stops at the context (f32 engine and speculative loop); a panicking request answers 500 | implemented, CPU-tested, GPU-tested (gfx1030) | serve tests; a 2,100-token prompt against a 2,048-position cache answers `length` and the server keeps serving |
| Server without a GPU engine refuses to start | implemented, CPU-tested | serve tests |
| Prompt reuse across requests | implemented, off by default (`--reuse-max 0`; `iara serve --prompt-reuse` opt-in) | `brasa_serve_reuse_is_off_by_default` |
| API key (Bearer); the key file must be private (no group/other bits) | implemented, CPU-tested | `api_key_file_must_be_private`; server tests |
| HTTP request checks (repeated or malformed Host/Content-Length, header names, numeric port in the localhost check, strict JSON numbers) | implemented, CPU-tested | `brasa_server/tests.rs`, `server.rs` tests |
| Train BRASA (`iara brasa train`): F32 / fp16 / bf16, cosine and warmup-stable-decay schedules, stress arms, garimpo, memories, pieces | implemented, GPU-tested (gfx1030 and gfx942) | `tests/gpu_batched.rs`, `gpu_gradcheck.rs`, `gpu_memory.rs`, `gpu_precision.rs` |
| Default training bit-identical to the previous public version | implemented, GPU-tested (gfx1030) | `tests/gpu_golden.rs` with `tests/golden/default_path.txt` (gfx942 lines pending) |
| Whole BRASA model against an f64 CPU oracle (logits, cached generation, gradients, AdamW steps, initialisation, a real 177 M checkpoint, planted mistakes) | implemented, CPU-tested, GPU-tested (gfx1030) | `tests/oracle_cpu.rs`, `tests/gpu_oracle.rs`; derivation in [BRASA-ORACLE.md](BRASA-ORACLE.md) |
| A short sequence after a long one, single-sequence and batched paths | implemented, GPU-tested (gfx1030) | `tests/gpu_short_after_long.rs` (bit for bit; n == capacity pinned to the code before the fix) |
| GPU layers of `iara-nn` against its f64 reference module | implemented, GPU-tested (gfx1030) | `iara-nn/src/reference_gpu.rs` |
| Column split of the attention backward (default on RDNA2, dh 64, shared KV heads; `IARA_NO_COL_SPLIT` turns it off) | implemented, GPU-tested (gfx1030) | `gpu_merged.rs` `col_split_*` (bit-identical to the joint kernel) |
| `--attention-half` (fp16 scores), `--fast-train-kernels`, `--gemm-plan` (all opt-in) | implemented, GPU-tested (gfx1030) | `gpu_merged.rs`, `gpu_fast_kernels.rs` |
| Resume (weights, moments, scalars, decay inside the decay phase) | implemented, CPU-tested, GPU-tested (gfx1030) | `gpu_checkpoint.rs`; stop and resume give identical weights |
| Checkpoint write/read (safetensors, optimizer state, refusal of what cannot read back) | implemented, CPU-tested | `iara-ckpt` tests, `tests/contracts.rs` |
| Contracts (`iara-contract`: pre/postconditions, launch shapes, grid bounds, hostile files) | implemented, CPU-tested; cost measured on the GPU | [CONTRACTS.md](CONTRACTS.md); `gpu_contract_cost.rs` |
| A training step of a model with block or copy tables refuses to launch without the tables of every step of its window | implemented, CPU-tested | `arch::tests::training_steps_need_their_tables` |
| Byte bank (`.bmem`, suffix array, pins, navigation) with a hostile-length reader | implemented, CPU-tested | `byte_memory.rs` tests |
| `iara-versus` (head-to-head with llama.cpp: speed, greedy ids, teacher-forced logits, load phases) | implemented, used for the README measurements | `crates/iara-cli/src/bin/iara-versus.rs` |
| Slots server for Qwen (`iara serve --slots N`, 1–16): continuous batching, grammar, JSON schema, logprobs, context shift, `/tokenize`, `/slots`, `/metrics`, per-address limits | implemented, CPU-tested, GPU-tested (gfx1030) | `token_server/tests.rs`, `token_sched/tests.rs`, `engine_fault_health.rs`; limits and their tests in [LLAMACPP-ARCHITECTURE.md](LLAMACPP-ARCHITECTURE.md#3b-limits-against-hostile-requests) |
| Batched decoding of many sequences (`decode_batch`) | implemented, GPU-tested (gfx1030) | `parity_gpu.rs`, `single_seq_golden.rs`: each checked sequence equals the single-sequence path |
| Attention of all rows in one launch (`--multi-attn-rows`), fused step for up to 4 rows (`--multi-fused`), both off by default | implemented, GPU-tested (gfx1030) | `parity_gpu.rs` (rows at different positions, after int8 prompts, forced cancels); speed in [PERFORMANCE.md](PERFORMANCE.md#2-many-clients-consumer-card) |
| BRASA fused generation step (`--fused step --device-pick`: one launch per byte, byte picked on the GPU), off by default | implemented, GPU-tested (gfx1030) | same bytes as the default path, greedy and sampled; cancel recovery tests |
| Profiles with the AMD tools | not run on the RX 6750 XT (unsupported by the counter tools; a counter run coincided with a GPU hang); to be run on an MI300X | |
| Multi-GPU, tensor parallel | missing | |

## One end-to-end path you can check on any CPU

Serving, from the TCP socket to the streamed answer, with a deterministic byte engine in place of the GPU model:

```bash
HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= cargo test -p iara-serve --lib brasa_server::tests::end_to_end -- --nocapture
```

It starts `serve_listener` on a free local port with a host `ByteEngine` that cycles "ola mund\n", then sends real HTTP
requests: a greedy completion cut by a stop string, a chat completion through the template, a streamed completion with
usage and `[DONE]`, a prompt that extends what a slot read, and the refusals (unsupported `n`, wrong method, unknown path,
foreign `Host`). Everything on the path is the production code (request reader, strict JSON, sampler chain, scheduler,
stop stream, SSE writer); only the logits come from the host engine.

Loading, on the CPU: `cargo test -p iara-ckpt --test gguf_hostile` writes GGUF images with the crate's writer, reads them
back with the hostile-input reader and dequantizes them.

Everything that multiplies on the device needs a GPU: `cargo test --release --features gpu-tests -p <crate> --test <name>`,
one test binary per process for new kernels.

## Crates

| Crate | Job |
|---|---|
| `iara-hip`, `iara-kernels`, `iara-tensor` | GPU access, HIP kernels, tensors |
| `iara-contract` | pre- and postconditions checked before launches, copies and file reads |
| `iara-nn`, `iara-optim`, `iara-train` | layers, AdamW, training loop |
| `iara-data`, `iara-ckpt` | text, tokenizer, safetensors and GGUF files |
| `iara-serve` | GGUF and Hugging Face inference, sampler, grammars, HTTP servers |
| `iara-finetune` | LoRA and full fine-tuning of Qwen2.5 |
| `iara-brasa` | the byte-level model |
| `iara-cli` | the `iara` command and `iara-versus`, the head-to-head tool |

## Roadmap

- [x] Training from scratch in fp16 and bf16, with checkpoints
- [x] 4-bit inference ahead of llama.cpp for one user on the RX 6750 XT
- [x] Fine-tuning of Qwen2.5
- [x] Faster MI300X training and cached BRASA generation
- [x] llama.cpp's sampler chain, a hardened server and hostile-file readers
- [x] A whole-model CPU oracle that checks BRASA on the GPU
- [x] A llama.cpp-style server with continuous batching, ahead of `llama-server` at 16 clients with an opt-in option
- [ ] Make the faster batched path the default, win at 2 to 4 clients, and close the gap to llama.cpp and vLLM on the MI300X
- [ ] Load as fast as llama.cpp (0.83 to 1.0 s against 0.62 s on Qwen3-4B)
- [x] BRASA V2: design chosen with three seeds
- [ ] Finish the large V2 run (254,000 steps planned; stopped at 216,000 when the rented card was gone)
- [x] BRASA that answers in Brazilian Portuguese, stops by itself and says when a passage lacks the answer
- [ ] BRASA whose conversation answers are mostly correct (30.7 % today, strict judge)
- [x] Byte bank on the GPU: build, search, pins, cached reading
- [ ] Byte bank that helps conversation, not only short facts (31 % on never-taught facts today)
- [ ] Train the next BRASA with the norm gains starting at 1, once more seeds confirm it
