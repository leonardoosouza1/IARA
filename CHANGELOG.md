# Changelog

What changed in IARA and in BRASA, newest first. No version has been released yet: `main` is 0.1.0 in development.
Speeds and their conditions are in [docs/PERFORMANCE.md](docs/PERFORMANCE.md), BRASA results in
[docs/BRASA.md](docs/BRASA.md). Work that was only on working branches when an entry was written is listed under
"Research" with its measured state; everything else in an entry is in `main`.

## Highlights

- **2026-12-14:** first commit: Rust crates, HIP kernels, tensors, layers, AdamW, safetensors, tokenizer.
- **2026-12-16:** 4-bit GGUF inference, faster than llama.cpp for one user on an RX 6750 XT (Qwen3-4B 137.7 against 91.3 tokens/s).
- **2026-12-16:** the BRASA trainer sends the whole batch to each kernel and uses 16-bit products: 100x the first version on the consumer card.
- **2026-12-17 and 18:** attention on the MI300X's matrix cores (2.4x training speed); BRASA writes 10x faster with a cache.
- **2026-12-17 and 18:** BRASA learns to answer: the best 177 M model gets 75.5 % of taught facts and 30.7 % under a strict judge.
- **2026-12-18 to 21:** llama.cpp's sampler chain, a hardened server and hostile-file readers.
- **2026-12-22:** GGUF loading 2.7x faster with 3x less host memory; a whole-model CPU oracle checks BRASA on the GPU.
- **Unreleased:** a llama.cpp-style server with continuous batching; ahead of `llama-server` at 16 clients with an opt-in option (1.15x).

## Unreleased (in `main` after the 2026-12-22 snapshot)

A llama.cpp-style server for Qwen models with continuous batching, grammars and hardening against hostile requests;
batched decoding with two opt-in faster paths; and BRASA generation with 2 kernel launches per byte. The new fast
paths are off by default.

### Server
- `iara serve --slots N` (1 to 16): parallel requests with continuous batching on the quantised engine.
  `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/slots`,
  `/metrics`. Chat templates are read from the GGUF and run by a small Jinja interpreter; Qwen tool calls and the
  reasoning split work for non-streamed answers. Request cancellation when the client leaves.
- GBNF grammars with llama.cpp's semantics and JSON schema (common subset), in both servers. The sampled token is
  checked first and the logits are masked only when it is refused, as llama.cpp does.
- `n_probs` / OpenAI `logprobs` (normalised over the tokenizer's tokens), `n_keep` and context shift (the kept tail is
  recomputed, so the state equals a fresh run of the shortened text). `iara inspect` shows a model file without
  loading its weights.
- Limits against hostile requests: grammar and schema size, a work budget and a 100 ms wall-clock limit per token for
  the grammar, a grammar time share per turn across slots, character classes capped at 1,024 elements, a linear BPE
  for long words and control-token text. Two limiters, the identity never taken from the body: server-wide and per
  remote address (requests in progress, grammar time per 10 s). A request ended by a limit answers 422 or 429 with
  its partial text. `/slots` and `/metrics` are answered by default only on a server listening on this machine
  (`--stats-endpoints`). Control-token text inside chat messages cannot open a new turn.
- A panic inside the engine ends only the requests of that turn, with 500. The one-request `iara serve` then resets
  and checks the device and keeps serving; it answers 503 only when the device does not recover. The slots servers
  answer 503 until a restart after an engine fault.
- Every limit and its regression test: [docs/LLAMACPP-ARCHITECTURE.md](docs/LLAMACPP-ARCHITECTURE.md#3b-limits-against-hostile-requests).

### Engine
- Batched decoding (`decode_batch`): one step for the next token of up to 16 sequences, each with its own KV cache;
  weights are read once for all rows. Each checked sequence equals the single-sequence path (257 of 257 tokens on
  Qwen2.5-0.5B).
- `--multi-attn-rows` (`iara serve --slots`, `iara bench --seqs`; off by default): the attention of all rows in one
  launch per layer, 291 launches per step at any row count on Qwen2.5-0.5B. With 16 clients on the RX 6750 XT,
  Qwen2.5-0.5B serves 1,269 tokens/s against 1,104 for `llama-server` (1.15x); Qwen2.5-1.5B 668.8 against 464.0. With 2
  and 4 clients it is still slower than llama.cpp (304 against 373, 544 against 614). Without the option the batched
  path stays near 110–125 tokens/s.
- `--multi-fused` (off by default): batched steps of up to 4 rows as one single-launch step, with relaunch on cancel
  and the batched kernels as fallback. Checked against the single step; no speed result yet.
- `iara bench --seqs LIST` measures batched decoding; `--kernel-times` ranks its kernels; `--multi-single-below N`
  sends small batches to the single-sequence path. `iara serve --phase-timing` reports step phases in `/metrics`.
- Host-side checks before the new launches: the number of workgroups of a step is refused above what its
  partial-result buffers hold; every batch is validated before anything runs.

### BRASA
- `brasa generate --fused step --device-pick` (off by default): 2 kernel launches per byte instead of 123, the byte
  picked on the GPU. 177 M model, 256 bytes, RX 6750 XT: 596.4 → 742.0 bytes/s (1.244x), same bytes as the default
  path. A timed-out wait rebuilds the slot instead of panicking.

### Docs
- Shorter README with summary tables; new [docs/PERFORMANCE.md](docs/PERFORMANCE.md),
  [docs/INSTALL.md](docs/INSTALL.md), [docs/USAGE.md](docs/USAGE.md) and [docs/BRASA.md](docs/BRASA.md) take the
  details. `docs/BENCHMARKS.md` now points to them.

## 2026-12-22: public snapshot

Faster GGUF loading with less host memory, opt-in faster prompt and decode paths, a server that survives
over-long prompts and panicking requests, and a whole-model CPU oracle that found and pinned a BRASA backward bug.

### Engine
- Faster loading of GGUF models: matrices repacked word by word, packing overlapped with the upload (two pinned
  buffers), only the needed kernel modules loaded, hipBLAS opened lazily. Qwen3-4B Q4_K_M on the RX 6750 XT loads in
  0.83 to 1.0 s (was 2.4 to 2.9 s) with 557 MB of host memory (was 1,674 MB). llama.cpp still loads it in 0.62 s.
- Opt-in disk cache of repacked matrices, keyed on the file identity, sampled tensor data and the packer version, in a
  private folder.
- Opt-in int8 activations for the prompt products (1.16x to 1.19x faster reading of a 512-token prompt than the default path; same greedy
  tokens, logits not bit-identical) and a per-position decode table (`iara-versus tune-groups`; logits identical).
- Grouped prompt attention by KV head (opt-in), with its launch geometry checked in one function before the launch.
- The single-launch decode step can be cancelled by the card; an optional relaunch (`step_retries`, default 0) redoes
  it, and `iara bench` shows how many steps were cancelled.
- `iara-versus`: head-to-head runs against llama.cpp (speed, greedy ids, teacher-forced logits, load phases).
- Host-side size checks before launches: `gemv_shmem_f32` checks its LDS size, `alloc_pinned` refuses a size that
  overflows the pool.
- Measured on the RX 6750 XT against llama.cpp build 8746 in the same job (the card runs at a reduced clock): Qwen3-4B
  generates 132.6 against 85.0 tokens/s (1.56x), Qwen2.5-1.5B 276.0 against 155.2, Qwen2.5-0.5B 605.6 against 275.1.

### Server
- `iara serve` with the f32 engine: a prompt, or prompt plus answer, longer than the KV cache used to hit an assert and
  end the whole process (a 2,100-token prompt against 2,048 positions did it). The engine and the speculative loop now
  stop at the context and answer with finish reason `length`.
- A request that panics answers HTTP 500 and the server keeps serving.
- A server without a GPU engine refuses to start (before, a silent host pass looked up wrong weight names and answered
  zeros). `iara bench` times a Qwen3 Hugging Face folder on the quantised engine, not the f32 one.
- Pool-backed inference buffers survive a prompt longer than they hold; a full forward after an early exit recomputes
  the positions it left partial (it differed from a clean cache by 4.4e-2 before).

### BRASA model code
- Fixed: on the single-sequence path (forward, trunk and backward), a sequence shorter than the longest one seen
  before re-propagated the stale rows of the longer one in the backward pass (relative gradient error 0.99 in a gate
  test). Every row view now uses the current number of rows. The normal trainer fills every window; a golden test pins
  that case to the hashes of the code before the fix, so no published training number is affected.

### Tests and correctness
- Whole-model CPU oracle of BRASA in f64 with its own reverse pass, and GPU tests of the whole engine against it: logits,
  cached generation with window rebuilds, gradients and AdamW steps in 10 configurations. On the real 177 M model the
  f32 logits are within 2.9e-6 of the oracle (probabilistic tolerance 1.25e-4) and the top-1 byte agrees at 256 of 256
  positions in f32, fp16 and bf16. Planted mistakes in the real model are caught at 12x to 3,408x the tolerance in f32;
  in fp16 and bf16 only the large ones (an MLP skipped, the liquid branch dropped) are visible. A hand-computed
  two-byte case anchors the oracle itself. Derivation of the tolerances: [docs/BRASA-ORACLE.md](docs/BRASA-ORACLE.md).
- GPU layers and kernels of `iara-nn` against its f64 reference module.
- Short-after-long test: a short sequence after a long one equals the short one alone, bit for bit, on three
  architectures, on the single-sequence and batched paths.
- No test writes to the system temporary folder.

### Research results (working branches at the time; details in [docs/BRASA.md](docs/BRASA.md) and [docs/PERFORMANCE.md](docs/PERFORMANCE.md))
- Published byte-level designs at 9.4 M, same text and held-out line: BRASA two scales 1.532 ± 0.002 bits per byte
  (3 seeds) is not beaten by our reimplementations of SpaceByte (1.577) or MegaByte (1.615); both train faster.
  The liquid layer helps both (1.541 and 1.605).
- The gains of BRASA's block norms started random around zero instead of at 1 (an initialiser rule by name). Starting
  them at 1 lowers the error of the plain 9.4 M model from 1.578 to 1.512 bits per byte (1 seed); the size of the gains
  matters, not their sign. All BRASA models so far carry the defect; the default has not changed yet.
- BRASA generation with a fused step and the byte picked on the GPU: 177 M 591.7 → 746.6 bytes/s, 9.4 M 2,362 → 4,788,
  same bytes as the default path. Now in `main` (see Unreleased).
- Batched decoding for many clients is correct but slower than one at a time (16 clients: 104.8 tokens/s against
  1,132.8 for llama.cpp); per-row attention takes 99.9 of 116.7 ms per step. A one-launch attention for all rows is
  written and reviewed, not yet measured. Now in `main` and measured (see Unreleased).
- Notebook of validated facts, selection instead of generation, a bridge to a frozen Qwen, word hooks, time scales and
  the training laws: state in [docs/BRASA.md](docs/BRASA.md#research-in-progress), no final result yet.

## 2026-12-18 to 21: merged into `main`

Generation and serving like llama.cpp, a GGUF reader that treats every file as hostile, Q5_K and Q5_0 on the
GPU, the byte bank for BRASA, a strict judge for conversations, and the closing runs that made the best BRASA.

### Engine and server

- **Generation and serving like llama.cpp.** Its sampler chain, in its order and with its maths: penalties, DRY, top-n-sigma, top-k, typical, top-p, min-p, XTC, temperature, Mirostat and logit bias, with the same random draws for a seed. Stop strings, and streamed text that never cuts a character in half. `iara brasa serve` answers OpenAI completions and chat for up to 8 people at once and reuses a conversation already read. `iara serve` gets the same sampler, stop strings, request limits, and an opt-in `--prompt-reuse`. Study and gap table in [docs/LLAMACPP-GENERATION-STUDY.md](docs/LLAMACPP-GENERATION-STUDY.md). Note: `brasa generate` with a temperature above 0 draws different bytes for the same seed than before (new random generator); greedy output is unchanged.
  - After review: `iara brasa serve --reuse-max` is now 0 (off) by default, because the reported `cached_tokens` and the latency tell a client whether another client's text starts its prompt; turn it on only for a single user. Both servers draw a fresh random seed when a request names none or a negative one (llama.cpp's `-1`); before, `iara brasa serve` used 0 and `iara serve` used 42, so equal prompts gave every client the same sampled answer. `iara serve` sampled answers with a given seed also differ from `main` (new sampler); greedy answers do not. `--api-key-file` is refused when the group or other users can read or write it (`chmod 600`).
- **Merged together:** generation and serving, faster RDNA2 attention, faster cached generation, GGUF loading with Q5_K/Q5_0, byte-bank contracts and `iara-versus`. Fixes on the merged code: the `bank_shifted` control's lag is now a saved config value (`bank_lag`, default 256; it was `min(T/2, 256)`, so generation and training disagreed on windows shorter than 512 bytes); trainer checkpoint loads and resume uploads count as weight writes (fp16 copies of a generator refresh); `IARA_NO_COL_SPLIT` turns the default column split off; `iara-hip` `stream_synchronize` and `set_stream` are `unsafe` with safety contracts; an explicit seed always wins (`brasa generate --seed N --sampling '{…}'` had become random). A training step of a model with block or copy tables now refuses to launch unless `upload_side` gave every step of the window its tables (two GPU tests had trained without them and read uninitialised device memory: a page fault). New GPU tests: split column backward bit-identical to the joint kernel, fp16-score kernels against F32 and without look-ahead, and `gpu_golden` (default training on a generated text, trained twice, hashed against golden values recorded by the previous public version; no lines = failure). Status table: [docs/ENGINE-STATUS.md](docs/ENGINE-STATUS.md).
### BRASA

- **Byte bank for BRASA.** Suffix array over raw bytes in a block container, GPU and CPU search (identical on 4,304 of 4,304 questions), pins, cached reading state, and five ways to use it. Only navigating from the question beat its control: never-taught facts 26.5 % → 31.3 % (control 25.0 %). Reading a passage in front, sentences shaped like answers, a byte-level second voice, and fine-tuning on retrieved passages all gave no gain over their controls.
- **Strict judge for conversations.** Qwen2.5-7B grades against the reference answer, with separate marks for topic and facts and automatic failure for looping answers. The earlier lenient judge gave the closed V2 82 %; the strict one gives 27.3 %.
- **Closing runs of the V2.** 55,000 steps on clean Brazilian text with 5 % lessons and a learning rate falling to 1 % of its peak: held-out error 1.071 → 0.982, taught facts 72.5 %, stops by itself 100 %. A second closing run after the long V2 read on to step 202,000 (16,000 steps, 10 % lessons and conversation) gave the best BRASA so far: strict judge 30.7 %, taught facts 75.5 %, never-taught 27.5 %, reading 94.8 %.

### Model files

- **Model files.** The GGUF reader treats every file as hostile: no panic and bounded memory on truncated or corrupted headers (fuzzed on 24,000 damaged copies and on llama.cpp's vocabulary files), checks every tensor range when the file opens, and refuses what llama.cpp refuses. Q5_K and Q5_0 now run on the GPU (Q4_K_S, Q5_K_M files; Qwen2.5-0.5B Q4_K_M), and Q5_0/Q5_1/Q5_K/Q2_K/Q3_K/IQ4_NL dequantize on the host bit for bit like ggml. Loading packs and uploads in 32 MB pieces and drops the file pages of each tensor once it is on the GPU. Fixed: converting to f16 flushed small values to zero, which zeroed Q8_0 blocks of small weights when quantizing at load. New: GGUF writer, `--format q5_0 | q5_k`, `docs/LLAMACPP-LOADING-STUDY.md`.
### Research

- **Many users at once** (then on a working branch; merged later, see Unreleased). Batched decoding and a new server. Still well behind llama.cpp and vLLM on the MI300X, and slower than one user at a time at home (see 2026-12-22).

## 2026-12-17 and 18: the previous public version

Attention on the MI300X's matrix cores, BRASA generation with a cache, the V2 pieces chosen with three seeds,
and the first lessons that taught BRASA to answer.

### Engine

- **Faster training on the MI300X.** Attention runs on the matrix cores. The 9.4 M model went from 1.06 to 2.49 million bytes per second at batch 64.
### BRASA

- **BRASA writes 10 times faster.** Keys, values and layer states are cached, so a new byte no longer recomputes the whole window. The 171 M model went from 39 to 385 bytes per second on an RX 6750 XT, with the same text.
- **BRASA V2 pieces**, all off by default and experimental: longer window, liquid layer beside the attention, copier, two or three reading scales, adaptive boundaries, memory in GPU RAM.
### Command line

- **`iara brasa train` always saves the last step**, and fails if it cannot. It now needs `--output` (or `--no-save`).
- **`iara serve` listens on this machine only** unless `--host` says otherwise.
- `iara bench` writes its results to a file only with `--save <DIR>`.

### BRASA starts to answer

A copy of the 177 M V2 was taught with short lessons in Brazilian Portuguese. One run.

- Taught facts asked in new words: 0.1 % to 66.2 %. Questions about a passage: 0 % to 93.3 %.
- It now ends its answers by itself. Before, it repeated a sentence until it was cut off.
- Everyday conversation is still poor. With an unrelated passage, an earlier version invented an answer 42 % of the time.
- New example program `ask` gives a model an exam or a list of questions.
- Details: [docs/BRASA-LEARNING-TO-ANSWER.md](docs/BRASA-LEARNING-TO-ANSWER.md).

### BRASA V2, results

9.4 M parameters, 953 MB of Portuguese text. Error in bits per byte on unseen text, lower is better.
Every version uses the same learning rate, the best of the rates tried.

**Three seeds each:**

| Version | Mean error | Against the baseline | Each seed |
|---|---|---|---|
| Baseline, window of 1,024 bytes | 1.304 | | |
| Window of 4,096 bytes | 1.262 | -0.042 | -0.048, -0.036, -0.044 |
| Two scales, second design | 1.234 | -0.071 | -0.071, -0.070, -0.071 |
| Window of 4,096 + liquid layer | 1.226 | -0.078 | -0.082, -0.080, -0.072 |
| **Two scales + liquid layer** | **1.219** | **-0.086** | -0.086, -0.085, -0.086 |

On a second held-out text the last two swap places (1.440 for window + liquid, 1.448 for scales + liquid), so they count as a tie.
The two-scale versions also use the window of 4,096 bytes.

**One seed only, not conclusions:**

| Version | Error | Against the baseline |
|---|---|---|
| Copier | 1.303 | -0.001 (no gain) |
| Two scales, first design | 1.281 | -0.023, but worse than the longer window alone |
| Liquid layer, window of 1,024 | 1.278 | -0.027 |
| Window of 8,192 bytes | 1.248 | -0.057 |
| Window of 4,096 + liquid layer + copier | 1.220 | -0.085 (a tie with the same version without the copier) |

We first credited the two scales with a gain that came from their longer window. A control with the same window showed it.

### BRASA V2 at full size, in training

Window of 4,096 + liquid layer, 177 M parameters, on the same text as the first 171 M model. One run each.

| Text read | First model | V2 |
|---|---|---|
| 0.26 GB | 1.550 | 1.415 |
| 1.05 GB | 1.309 | 1.223 |
| 1.57 GB | 1.257 | 1.168 |
| 1.79 GB (first model paused) | 1.242 | |
| 4.72 GB | | 1.081 |
| 5.51 GB | | 1.071 |

## 2026-12-17

First lessons for BRASA, the first full README and this changelog.

- BRASA V2 received its first lessons and exams (see above).
- Documentation: new README with the models that run, speeds against llama.cpp, vLLM and PyTorch, and current limits.
- This changelog.
- A 171 M BRASA V2 (window of 4,096 + liquid layer) started training on the MI300X. The first 171 M model stays paused at 9 % of its planned run.

## 2026-12-16

The 4-bit GGUF engine (faster than llama.cpp for one user), fine-tuning of Qwen2.5, 16-bit BRASA training with the
whole batch per kernel, and fixes to wrong gradients.

### Added
- 4-bit and 8-bit inference engine for GGUF files, with Qwen3 and the Llama file layout. On an RX 6750 XT it generates Qwen3-4B Q4_K_M text at 137.7 tokens per second, against 91.3 for llama.cpp.
- Prompt lookup: faster greedy text when it repeats the prompt, with the same output.
- Fine-tuning of Qwen2.5: LoRA or all weights.
- BRASA: training in fp16 and bf16, and a trainer that sends the whole batch to each kernel.
- Every kernel launch is checked against the compiled signature.
- Benchmarks on two cards, including our own mistakes.

### Fixed
- The general trainer did not really train: wrong gradients.
- BRASA had errors in its backward pass.
- `brasa generate` could wait forever, and it accepted checkpoints from other models.

## 2026-12-15

First correct text from a model on the GPU and the first BRASA training.

- First correct text from a model on the GPU (Qwen2.5-0.5B), then a key/value cache.
- First BRASA training on the GPU, at 1,632 bytes per second (steps 5 to 10 of a short run; longer runs that day logged 892 to 960).
- First GGUF loader, streaming server and benchmark suite.

## 2026-12-14

The project starts.

- First commit: Rust crates, HIP kernels, tensors, layers, AdamW, safetensors, tokenizer.
