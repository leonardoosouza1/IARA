# Usage

Every command of `iara`, with the options that matter. Build and setup: [INSTALL.md](INSTALL.md). Each command
prints its full option list with `--help` (`iara serve --help`, `iara brasa train --help`, ...).

On an RX 6700 / 6750 XT, export `HSA_OVERRIDE_GFX_VERSION=10.3.0` first. On an MI300X, `ROCBLAS_USE_HIPBLASLT=1`
gives much faster matrix products.

| Command | What it does |
|---|---|
| `iara serve` | HTTP server for Qwen models (GGUF or Hugging Face folder) |
| `iara bench` | Prompt and decode speed of a model; batched decoding with `--seqs` |
| `iara inspect` | Architecture, tokenizer, chat template and tensor types of a file, without loading weights |
| `iara brasa` | Train, write with, serve and inspect BRASA byte-level models |
| `iara finetune` | LoRA or full fine-tuning of Qwen2.5 |
| `iara train` | The general trainer, driven by a TOML file (example: `examples/train_byte_model.toml`) |
| `iara info`, `iara check`, `iara version` | GPU information, checkpoint hash check, build information |
| `iara-versus` | Head-to-head runs against llama.cpp |

## Serve a model

```bash
# One request at a time (simplest)
./target/release/iara serve Qwen3-4B-Q4_K_M.gguf --port 8080 --context 4096

# Up to N requests at once, llama.cpp-style server with continuous batching
./target/release/iara serve Qwen3-4B-Q4_K_M.gguf --port 8080 --slots 4

# A Hugging Face folder, encoded at load time
./target/release/iara serve ./qwen2.5-0.5b --format bf16
```

| Option | Meaning |
|---|---|
| `--port N` | TCP port (default 8080) |
| `--host ADDR` | Default `127.0.0.1` (this machine only). Any other address needs an API key. |
| `--context N` | Context length of the quantised engine (default 4096) |
| `--format F` | Hugging Face folders: `bf16` (lossless for bf16 checkpoints), `q8_0`, `q5_k`, `q5_0`, `q4_0`. Without it, the older f32 engine (Qwen3 always uses the quantised one). GGUF files keep their encoding. `--quantize` = `--format q4_0`. |
| `--slots N` | 1 to 16 parallel requests with continuous batching: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/slots`, `/metrics`; grammar, `json_schema`, logprobs, context shift |
| `--multi-attn-rows` | With `--slots`: the attention of all rows of a batched step in one launch per layer. Much faster than the default batched step from 2 clients on ([numbers](PERFORMANCE.md#2-many-clients-consumer-card)). Off by default. |
| `--multi-fused` | With `--slots`: batched steps of up to 4 rows as one single-launch step. Experimental, off by default. |
| `--prompt-reuse` | Keep the KV cache between requests and compute only what follows a shared prefix. Off by default: it lets one client learn what another one asked. |
| `--stats-endpoints on\|off` | With `--slots`: answer `/slots` and `/metrics` (default: on only when listening on 127.0.0.1). Pass `off` behind a reverse proxy on the same host. |
| `--phase-timing` | With `--slots`: time each batched step's phases and report them in `/metrics` (one extra sync per step) |
| `--api-key-file F` | Clients must send this key (`Authorization: Bearer`). The file must be readable by its owner only (`chmod 600`). Also read from `IARA_API_KEY`. |

Ask it:

```bash
curl http://localhost:8080/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Por que o ceu e azul?"}],
  "max_tokens": 200, "temperature": 0, "enable_thinking": false, "stream": false}'
```

Requests take the sampler settings of the llama.cpp server (penalties, DRY, top-n-sigma, top-k, typical, top-p,
min-p, XTC, temperature, Mirostat, logit bias), `seed` (random when absent or negative), `stop`, `stream`,
`enable_thinking` (Qwen3, default `true`) and, on the one-request server, `lookup` (prompt lookup for greedy
requests, default `true`; it does not change the text). With `--slots` they also take `grammar`, `json_schema`,
`n_probs` / `logprobs`, `n_keep`, `cache_prompt` and `context_shift`. There is no terminal chat command: use the
server.

**Security.** There is no encryption: keep the port behind a firewall or a TLS proxy. Every input a client controls
is bounded (body size, grammar size and time, JSON schema size, requests in progress per address), and a request
that panics answers 500 while the server keeps serving. The limits, and what an operator must do behind a reverse
proxy, are in [LLAMACPP-ARCHITECTURE.md](LLAMACPP-ARCHITECTURE.md#3b-limits-against-hostile-requests).

## Measure speed

```bash
# Prompt processing and decoding
./target/release/iara bench Qwen3-4B-Q4_K_M.gguf --seq-len 512 --n-tokens 100

# ... plus greedy generation from a text, with and without prompt lookup
./target/release/iara bench Qwen3-4B-Q4_K_M.gguf --prompt "$(cat prompt.txt)"

# Batched decoding with 1 to 16 sequences, against the single-sequence path
./target/release/iara bench qwen2.5-0.5b-instruct-q4_k_m.gguf --seqs 1,2,4,8,16 --multi-attn-rows
```

| Option | Meaning |
|---|---|
| `--n-tokens N`, `--seq-len N` | Tokens generated, prompt length (defaults 128 and 512) |
| `--warmup N`, `--steps N` | Untimed and timed iterations (defaults 3 and 10) |
| `--format F` | Bench the quantised engine on a Hugging Face folder with this encoding |
| `--save DIR` | Hugging Face folders: write the result as JSON and compare with the newest one there |
| `--seqs LIST` | Aggregate decode speed of batched decoding for each number of sequences |
| `--multi-attn-rows`, `--multi-fused` | With `--seqs`: the opt-in batched paths, as in `iara serve` |
| `--multi-single-below N` | With `--seqs`: batches of fewer than N rows run on the single-sequence path |
| `--kernel-times` | With `--seqs`: time each kernel of a few batched steps (a sync after each launch; a ranking, not a profile) |

## Head-to-head with llama.cpp (`iara-versus`)

The IARA side of a comparison with `llama-bench`. The model is always a `.gguf` file; every number goes to standard
output as `key value` lines.

```bash
# Prompt and decode speed, same protocol as llama-bench
./target/release/iara-versus Qwen3-4B-Q4_K_M.gguf speed --pp 512,2048 --tg 128 --depth 0,3968 --reps 5

# Load time, host and card memory, greedy tokens from the prompt ids in the first line of a file
./target/release/iara-versus Qwen3-4B-Q4_K_M.gguf gen --ids prompt.ids --n 128 --out run

# Logits along a fixed token sequence, then compare two logits files
./target/release/iara-versus Qwen3-4B-Q4_K_M.gguf teacher --ids prompt.ids --n 128 --out iara
./target/release/iara-versus cmp iara.logits llama.logits --vocab 151936 --n 128 --ref-ids prompt.ids

# Tune the per-position decode table for this card
./target/release/iara-versus Qwen3-4B-Q4_K_M.gguf tune-groups --groups 48,64,88,112,128 --depth 0,512,1024,3968 --tg 48 --reps 3 --out table.txt
```

Engine options for every mode: `--int8 1` (int8 activations in the prompt products: faster, same greedy tokens,
logits not bit-identical), `--step-table F` (the table from `tune-groups`), `--step-retries N` (relaunch a
cancelled single-launch step), `--pack-cache DIR` or `IARA_PACK_CACHE` (cache the repacked matrices on disk; later
loads of the same file read them back), `--load-phases 1` (where the load time goes). The full list is at the top of
`crates/iara-cli/src/bin/iara-versus.rs`.

## BRASA

```bash
# Train from scratch on any text file (use --precision bf16 on the MI300X)
./target/release/iara brasa train --preset medium --data text.txt --val-data heldout.txt \
  --batch-size 8 --precision fp16 --lr 4.8e-3 --epochs 1 --ckpt-every 1000 --output out

# Stopped in the middle? Same command with --resume: it continues from the newest checkpoint, bit-identical
./target/release/iara brasa train --preset medium --data text.txt --val-data heldout.txt \
  --batch-size 8 --precision fp16 --lr 4.8e-3 --epochs 1 --ckpt-every 1000 --resume out

# Write with it (the last step is always saved; --ckpt-every adds more on the way)
./target/release/iara brasa generate --preset medium --checkpoint out/brasa-step-1000.safetensors \
  --prompt "A cidade de São Paulo" --max-bytes 300 --temperature 0.7

# Serve a checkpoint (OpenAI-style completions and chat, up to 8 requests at once)
./target/release/iara brasa serve --config cfg.json --checkpoint out/brasa-step-1000.safetensors --slots 4

# Model shape and parameter count
./target/release/iara brasa info --preset medium
```

`brasa train`, options that matter:

| Option | Meaning |
|---|---|
| `--preset tiny\|medium\|small` or `--config F` | Model shape: 1.4 M, 9.4 M, 53 M parameters, or a JSON shape (the larger models use one) |
| `--data F`, `--val-data F` | Training text and held-out text (raw bytes) |
| `--output DIR` | Where checkpoints go (needed unless `--resume` or `--no-save`) |
| `--precision f32\|fp16\|bf16` | Format of the matrix products; weights, AdamW, norms and the loss stay F32. fp16 on RDNA2, bf16 on CDNA3. |
| `--batch-size N`, `--lr X`, `--epochs N` | Batch, peak learning rate, passes over the data |
| `--schedule cosine\|wsd`, `--total-steps N`, `--warmup-steps N` | Learning-rate schedule; `wsd` with `--decay-from-step` / `--decay-steps` closes a plateau later |
| `--ckpt-every N`, `--keep-last N` | Extra checkpoints and how many to keep |
| `--resume DIR` | Continue from the newest checkpoint, bit-identical to an uninterrupted run |
| `--stop-at HH:MM`, `--stop-file F` | End cleanly with a final checkpoint |
| `--gemm-plan F` | Parts per matrix product: tuned once, then read |
| `--attention-half`, `--fast-train-kernels` | Opt-in faster kernels (RDNA2); see `--help` for what each changes |

Research options (stress-guided training, garimpo, liquid layers, memories, cohesion twins) are listed under
"EXPERIMENTAL" in `iara brasa train --help`; most do not work with `--resume`.

`brasa generate`, options that matter:

| Option | Meaning |
|---|---|
| `--temperature X`, `--seed N` | 0 = most likely byte (default 0.8, seed 1) |
| `--sampling JSON` | More sampler settings with the names of the llama.cpp server, e.g. `'{"top_k":40,"min_p":0.05}'` |
| `--stop TEXT` | End before this text (repeatable) |
| `--half-weights` | The cached step reads fp16 copies of the matrices: faster, logits move by about 5e-4 relative |
| `--fused block\|step` | The cached step in one launch per block or per byte (same logits bit for bit; one sequence, one scale, no copier) |
| `--device-pick`, `--top-k N` | Draw each byte on the GPU (top-k with temperature): no host round-trip per byte. Its random stream differs from the default sampler, so the same seed gives a different sampled text (greedy text is the same). |

The fastest writing is `--fused step --device-pick`: 2 kernel launches per byte instead of 123
([numbers](PERFORMANCE.md#6-brasa-generation-speed)).

`brasa serve`: `--slots` 1 to 8 (default 4), `--host`, `--port`, `--api-key-file`, `--max-bytes-cap` (default
4096), `--request-timeout` (seconds, default 300), `--reuse-max N` (default 0 = off; single-user servers only,
because the reported cached bytes and the latency tell a client whether another client's text starts its prompt).
Chat turns are written "Pergunta: ..." and "Resposta: ...", as in the lessons.

The byte bank (build, search, navigation exam) has its own commands: [BYTE-BANK.md](BYTE-BANK.md). Asking a model an
exam or a list of questions: the `ask` example of `iara-brasa`, see [BRASA-LEARNING-TO-ANSWER.md](BRASA-LEARNING-TO-ANSWER.md).

## Fine-tune Qwen2.5

```bash
# LoRA on prompt/response pairs (.jsonl: one {"prompt": .., "response": ..} per line)
./target/release/iara finetune train --model Qwen2.5-0.5B --data pairs.jsonl --output run

# Held-out loss with the adapter (written to run/adapter), merge it, or sample from the base model
./target/release/iara finetune eval --model Qwen2.5-0.5B --adapter run/adapter --val test=heldout.txt
./target/release/iara finetune merge --model Qwen2.5-0.5B --adapter run/adapter --output merged
./target/release/iara finetune sample --model Qwen2.5-0.5B --prompt "Olá" --max-tokens 50 --chat
```

Options that matter: `--full` (train every weight instead of LoRA), `--rank R` / `--alpha A` / `--targets LIST`
(LoRA shape), `--batch B --seq T --accum N`, `--lr X`, `--epochs E`, `--max-steps N`, `--val NAME=FILE`, `--merged`
(also write a complete model folder), `--budget F` (largest share of the card's memory, default 0.8). Everything:
`iara finetune --help`.

## Inspect and check files

```bash
./target/release/iara inspect Qwen3-4B-Q4_K_M.gguf            # architecture, tokenizer, chat template, metadata
./target/release/iara inspect Qwen3-4B-Q4_K_M.gguf --tensors  # ... and every tensor with its type
./target/release/iara check out/brasa-step-1000.safetensors  # recompute the FNV-1a hash against its .fnv1a file
./target/release/iara info                                    # visible GPUs, memory, compiled architecture
```
