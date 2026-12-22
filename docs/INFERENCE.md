# Inference

IARA runs GGUF files and HuggingFace checkpoints on one AMD GPU. GGUF weights stay in
their file encoding from disk to the kernels.

## Run it

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCR_VISIBLE_DEVICES=0   # RX 6750 XT only
cargo build --release

# HTTP server (OpenAI-style)
./target/release/iara serve Qwen3-4B-Q4_K_M.gguf --port 8080 --context 4096

# Chat
curl http://localhost:8080/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Por que o ceu e azul?"}],
  "max_tokens": 200, "temperature": 0, "enable_thinking": false, "stream": false}'

# Speed: prompt processing, decoding, VRAM
./target/release/iara bench Qwen3-4B-Q4_K_M.gguf --seq-len 512 --n-tokens 100
# ... plus greedy generation from a text, with and without prompt lookup
./target/release/iara bench Qwen3-4B-Q4_K_M.gguf --prompt "$(cat prompt.txt)"
```

There is no terminal chat command; use the server.

| Request field | Meaning |
|---|---|
| `temperature`, `top_k`, `top_p`, `seed`, `max_tokens`, `stream` | as usual; `temperature: 0` is greedy |
| `enable_thinking` | Qwen3 only, default `true` |
| `lookup` | prompt lookup for greedy requests, default `true`; does not change the text |

A HuggingFace directory works too: `iara serve <dir> --format bf16` (lossless for bf16
checkpoints), `q8_0`, `q5_k`, `q5_0` or `q4_0`. Without `--format` it uses the older f32 engine (Qwen3
always uses the new one).

## What loads

| | Supported |
|---|---|
| Architectures | `qwen2`, `qwen3`, `llama` |
| GGUF tensor types | Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q8_0, F16, BF16, F32 (stored as bf16); enough for Q4_K_M, Q4_K_S, Q5_K_M, Q5_K_S, Q6_K and Q8_0 files, and for Q4_K_M files of models whose rows are not a multiple of 256 (Qwen2.5-0.5B: llama.cpp falls back to Q5_0 and Q8_0; follows from its quantizer rules, no such file tried yet) |
| Tokenizer | byte-level BPE with the `qwen2` or `llama-bpe` splitter |
| Head size | 64 or 128 |

How each was checked:

| Model | Status |
|---|---|
| Qwen3-4B Q4_K_M GGUF | tested against llama.cpp and an exact scalar forward pass |
| Qwen2.5-0.5B, 1.5B (HuggingFace, bf16 / q8_0 / q4_0) | tested; bf16 gives the f32 engine's greedy tokens (last of 30 differs on the 1.5B) |
| Llama layout (permuted Q/K, RoPE factors, 3-digit tokenizer) | tested with a GGUF made from Qwen2.5-0.5B weights, against llama.cpp |
| Qwen2.5-0.5B-Instruct Q4_K_M, Qwen2.5-1.5B Q5_K_M GGUF | measured against llama.cpp ([PERFORMANCE.md](PERFORMANCE.md#1-one-user-consumer-card)) |
| Qwen2.5-7B-Instruct Q4_K_M GGUF | speed measured on the MI300X; answers not reviewed |
| Llama 3 / 3.1 8B | should load; **no real file has been tried** |

Not supported on the GPU: Q5_1 (the Q5_K_M fallback for rows not a multiple of 256), Q4_1, Q3_K, Q2_K, IQ types (all of these except the IQ code-book types dequantize on the host), SentencePiece tokenizers (Llama 2, Mistral),
mixture-of-experts, sliding-window attention, several GPUs. Parallel requests need `iara serve --slots N`
([USAGE.md](USAGE.md#serve-a-model)).

## Speed

The newest numbers, many clients and training are in [PERFORMANCE.md](PERFORMANCE.md). This section keeps
the first full measurement.

Qwen3-4B Q4_K_M (2.49 GB read per token), measured 2026-12-16:

- RX 6750 XT 12 GB, power cap 188 W, 2450 MHz, -25 mV; monitor at 120 Hz; no other job on
  the GPU.
- llama.cpp build 8746 (0893f50f2, ROCm) at its best options:
  `llama-bench -ngl 99 -fa 1 -ub 2048 -t 1`.
- Means of 5 rounds, the two programs alternating on the same file.

| tok/s | IARA | llama.cpp | |
|---|---|---|---|
| decode, 100 tokens | 137.7 | 91.3 | 1.51x |
| decode after a 1797-token prompt (*) | 120 | 84 | 1.42x |
| prompt, 512 tokens | 1975 | 1497 | 1.32x |
| prompt, 2048 tokens | 1613 | 1455 | 1.11x |

(*) Measured separately, with an earlier prompt kernel and llama.cpp's library defaults.

`llama-bench` without `-fa 1` is slower (83 tok/s decode, 1239 and 917 tok/s prompt): do
not compare against its defaults.

- VRAM: 2.49 GB of weights plus 0.24 GB for a 1024-token context; 2.99 GB in use on the
  card, desktop included.
- Host CPU while decoding: 17 % of one core. One kernel launch per token.
- Accuracy: mean error of the top-10 logits against an exact forward pass is 0.003
  (llama.cpp: 0.104), over 56 positions.

Prompt lookup, greedy, 256 tokens, same tokens with and without it:

| Text | Speed | Guesses accepted |
|---|---|---|
| Editing code given in the prompt | 1.38x | 54 % |
| Continuing a Portuguese text | 1.35x | 71 % |
| Chat answer | 1.03x | 38 % |
| Writing new code | 1.00x | 20 % |

Other models, decode of 100 tokens (before the last kernel changes):

| | bf16 | q8_0 | q4_0 |
|---|---|---|---|
| Qwen2.5-0.5B | 292 | 567 | 775 |
| Qwen2.5-1.5B | 111 | 222 | 356 |

The monitor refresh rate matters: at 200 Hz the memory clock of this card stays low. The
older f32 engine dropped from 143 to 70 tok/s on the 0.5B.

## How it works

- **Layout.** Weights are repacked at load so that one wave reads 32 rows at once and the
  input vector comes from scalar registers (`kernels/qinfer.h`).
- **One launch per token.** All workgroups stay on the GPU for the whole token and
  synchronise through device memory. A handshake cancels the step within 2 ms if they do
  not all fit (another job on the GPU); the token is then computed with separate kernels.
- **Prompts** run in batches of 512 tokens with f16 activations.
- **Prompt lookup.** When the last 2 or 3 tokens occurred before, the tokens that followed
  are checked together, 4 tokens per step. The 4-token step gives the same bits as four
  single steps, so greedy output does not change. (A cancelled step falls back to kernels
  that may round differently; the choice could then change on a near-tie.)

## Limits

- VRAM: the engine refuses to load if the card would exceed 80 % of its memory.
- The context length is fixed at start (`--context`, default 4096, 2 bytes per K/V value).
- One request at a time without `--slots`; with `--slots N`, up to 16 with continuous batching.
- Sampling with `temperature > 0` reads all logits back each token and does not use lookup.

## Tests

```bash
cargo test                                        # no GPU
IARA_GGUF=<file.gguf> IARA_HF=<qwen2.5 dir> \
  cargo test -p iara-serve --features gpu-tests --release -- --nocapture
```

| Test | Checks |
|---|---|
| `qinfer_gpu` | every encoding against a scalar f64 product, on real tensors |
| `paths_agree` | batched prompt, one-launch step and separate kernels give the same logits |
| `lookup_identical` | the 4-token step is bit-identical; lookup does not change the text |
| `reference_tokens` | tokens and logits recorded from llama.cpp (`IARA_REF`) |
| `scalar_forward` | logits of IARA and llama.cpp against an exact forward pass (`IARA_REF`) |
| `llama_gguf` | llama tensor layout (`IARA_VOCAB_GGUF`, `IARA_SCRATCH`) |
