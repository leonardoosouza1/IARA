# Changelog

What changed in IARA and in BRASA, newest first. No version has been released yet: `main` is 0.1.0 in development.
Speeds are explained in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Unreleased: on work branches, not in `main` yet

- **Byte bank for BRASA** (`exp/byte-memory`). Suffix array over raw bytes in a block container, GPU and CPU search (identical on 4,304 of 4,304 questions), pins, cached reading state, and five ways to use it. Only navigating from the question beat its control: never-taught facts 26.5 % → 31.3 % (control 25.0 %). Reading a passage in front, sentences shaped like answers, a byte-level second voice, and fine-tuning on retrieved passages all gave no gain over their controls.
- **Strict judge for conversations.** Qwen2.5-7B grades against the reference answer, with separate marks for topic and facts and automatic failure for looping answers. The earlier lenient judge gave the closed V2 82 %; the strict one gives 27.3 %.
- **Closing run of the V2.** 55,000 steps on clean Brazilian text with 5 % lessons and a falling learning rate: held-out error 1.071 → 0.982, taught facts 72.5 %, stops by itself 100 %.

- **Many users at once.** Batched decoding and a new server. Still well behind llama.cpp and vLLM on the MI300X.

## Unreleased: in this version

- **Faster training on the MI300X.** Attention runs on the matrix cores. The 9.4 M model went from 1.06 to 2.49 million bytes per second at batch 64.
- **BRASA writes 10 times faster.** Keys, values and layer states are cached, so a new byte no longer recomputes the whole window. The 171 M model went from 39 to 385 bytes per second on an RX 6750 XT, with the same text.
- **BRASA V2 pieces**, all off by default and experimental: longer window, liquid layer beside the attention, copier, two or three reading scales, adaptive boundaries, memory in GPU RAM.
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

- BRASA V2 received its first lessons and exams (see above).
- Documentation: new README with the models that run, speeds against llama.cpp, vLLM and PyTorch, and current limits.
- This changelog.
- A 171 M BRASA V2 (window of 4,096 + liquid layer) started training on the MI300X. The first 171 M model stays paused at 9 % of its planned run.

## 2026-12-16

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

- First correct text from a model on the GPU (Qwen2.5-0.5B), then a key/value cache.
- First BRASA training on the GPU, at 1,632 bytes per second.
- First GGUF loader, streaming server and benchmark suite.

## 2026-12-14

- First commit: Rust crates, HIP kernels, tensors, layers, AdamW, safetensors, tokenizer.
