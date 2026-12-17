# Changelog

What changed in IARA and in BRASA, newest first. No version has been released yet: `main` is 0.1.0 in development.
Speeds are explained in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Unreleased: on work branches, not in `main` yet

- **Many users at once.** Batched decoding and a new server. Still well behind llama.cpp and vLLM on the MI300X.

## Unreleased: in this version

- **Faster training on the MI300X.** Attention runs on the matrix cores. The 9.4 M model went from 1.06 to 2.49 million bytes per second at batch 64.
- **BRASA writes 10 times faster.** Keys, values and layer states are cached, so a new byte no longer recomputes the whole window. The 171 M model went from 39 to 385 bytes per second on an RX 6750 XT, with the same text.
- **BRASA V2 pieces**, all off by default and experimental: longer window, liquid layer beside the attention, copier, two or three reading scales, adaptive boundaries, memory in GPU RAM.
- **`iara brasa train` always saves the last step**, and fails if it cannot. It now needs `--output` (or `--no-save`).
- **`iara serve` listens on this machine only** unless `--host` says otherwise.
- `iara bench` writes its results to a file only with `--save <DIR>`.

### BRASA V2, first results

9.4 M parameters, 953 MB of Portuguese text, **one seed each**, so these are not conclusions yet. Error in bits per byte on unseen text, lower is better.

| Version | Error | Against the baseline |
|---|---|---|
| Baseline, window of 1,024 bytes | 1.304 | |
| Copier | 1.303 | -0.001 (no gain) |
| Two scales, first design | 1.281 | -0.023, but worse than the longer window alone |
| Liquid layer | 1.278 | -0.027 |
| Window of 4,096 bytes | 1.257 | -0.048 |
| Window of 8,192 bytes | 1.248 | -0.057 |
| Two scales, second design | 1.233 | -0.071 |
| **Window of 4,096 + liquid layer** | **1.223** | **-0.082** |
| The same + copier | 1.220 | -0.085 |

We first credited the two scales with a gain that came from their longer window. A control with the same window showed it.

## 2026-12-17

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
