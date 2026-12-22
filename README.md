# IARA

**Independent Acceleration — Rust Architected.** A training and inference engine for AMD GPUs, written from
scratch in Rust with hand-written HIP kernels.

> 🇧🇷 Named after [Iara](https://en.wikipedia.org/wiki/Iara_(mythology)), the enchanting siren of Brazilian mythology.

**In short**

- **One user, Radeon RX 6750 XT:** faster than llama.cpp on the same GGUF file, measured back to back: Qwen3-4B
  generates 132.6 against 85.0 tokens/s (1.56x); Qwen2.5-0.5B 2.2x.
- **Sixteen clients, same card:** with the opt-in batched attention, Qwen2.5-0.5B serves 1,269 tokens/s against
  1,104 for `llama-server` (1.15x). With 2 and 4 clients it is still slower.
- **Training, Instinct MI300X:** 12 to 19 % faster than PyTorch on our byte-level model at batch 64 and above; a tie at batch 8.
- **Training, consumer card:** 100x faster than the first version (1,632 → 163,200 bytes/s, 9.4 M model).
- **Correctness:** a whole-model 64-bit CPU oracle checks the GPU engine; it found and pinned a real backward-pass bug.
- **[BRASA](https://github.com/leonardoosouza1/BRASA)**, a byte-level language model, was born on this engine and is trained from scratch with it.

The home card runs at a reduced clock, so its absolute speeds are below what an RX 6750 XT can do. Every
comparison with another engine on that card was made in the same job, on the same card state.

## The idea

Most AI software for AMD GPUs is a port: a framework written for another vendor, with a compatibility layer
underneath. IARA starts from the other end. It is a self-contained engine: no PyTorch, no Python, no CUDA, and
`libc` as the only external crate. The kernels are written in HIP for AMD hardware and embedded in the binary.

The same source builds for a consumer Radeon (RDNA2) and a datacenter Instinct MI300X (CDNA3). The same engine
trains models from scratch, fine-tunes existing ones and serves them over an OpenAI-style HTTP API. Fast paths
are checked against slower exact ones: a scalar forward pass, a 64-bit CPU model, llama.cpp's own outputs.

## What it does today

| | What | Details |
|---|---|---|
| **Run** | Qwen3-4B and Qwen2.5 (0.5B, 1.5B) from GGUF (Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q8_0, F16, BF16) or Hugging Face folders | [Inference](docs/INFERENCE.md) |
| **Train** | BRASA from scratch (fp16 / bf16); LoRA or full fine-tuning of Qwen2.5 | [Usage](docs/USAGE.md) |
| **Serve** | OpenAI-style completions and chat, up to 16 parallel requests with continuous batching, llama.cpp's sampler chain, grammars and JSON schema | [Server](docs/LLAMACPP-ARCHITECTURE.md) |

Not supported: Mistral, Gemma, Llama 2, mixture-of-experts, several GPUs. Llama 3 files load in tests, but no real
file was tried. What is proven by which test: [docs/ENGINE-STATUS.md](docs/ENGINE-STATUS.md).

## Challenges overcome

- **Training was 100x too slow.** The first trainer sent one text at a time to the GPU. Sending the whole batch to
  each kernel, fusing kernels and using 16-bit products took the 9.4 M model from 1,632 to 163,200 bytes/s on the
  RX 6750 XT. On the MI300X, moving attention to the matrix cores gave another 2.4x. [Details](docs/PERFORMANCE.md#5-training-speed-how-it-got-there)
- **Writing text recomputed the whole window for every byte.** Caching keys, values and layer states made BRASA
  write 10x faster (39 → 385 bytes/s, same text). Fusing the 123 kernel launches per byte into 2, with the byte
  picked on the GPU, added 1.24x (596.4 → 742.0 bytes/s, same bytes). [Details](docs/PERFORMANCE.md#6-brasa-generation-speed)
- **Loading a 4B model was slow and memory-hungry.** Packing matrices word by word, overlapping packing with the
  upload and loading only the needed kernel modules took Qwen3-4B from 2.4–2.9 s to 0.83–1.0 s, with 3x less host
  memory (1,674 → 557 MB). [Details](docs/LLAMACPP-LOADING-STUDY.md)
- **Model files are untrusted input.** The GGUF, safetensors and checkpoint readers bound their memory and never
  panic (24,000 damaged GGUF copies tested), and the `iara-contract` crate checks shapes and buffer sizes on the
  host before every launch. [Details](docs/CONTRACTS.md)
- **A fast kernel can be fast and wrong.** A whole-model BRASA oracle in 64-bit floats, with its own backward
  pass, checks logits, gradients and optimizer steps. On the real 177 M model the logits stay within 2.9e-6 of
  it, and it found a backward-pass bug that gave a relative gradient error of 0.99. [Details](docs/BRASA-ORACLE.md)
- **Serving many clients was 10x slower than llama.cpp.** Batched decoding ran attention as a separate chain of
  kernels per row. One attention launch for all rows took 16 clients from 104.8 tokens/s (llama.cpp: 1,132.8) to
  1,269 (llama.cpp: 1,104) on Qwen2.5-0.5B. [Details](docs/PERFORMANCE.md#2-many-clients-consumer-card)
- **A public server meets hostile requests.** Grammars, JSON schemas and long prompts have time and size limits,
  each address has its own limiter, and a request that panics answers 500 while the server keeps serving.
  [Details](docs/LLAMACPP-ARCHITECTURE.md#3b-limits-against-hostile-requests)

## Performance

RX 6750 XT unless noted, where IARA and the other engine were measured in the same job. Tokens per second unless noted.

| Test | IARA | Other engine | Ratio |
|---|---|---|---|
| Qwen3-4B Q4_K_M, one user, generate 128 tokens | **132.6** | llama.cpp 85.0 | 1.56x |
| Qwen3-4B Q4_K_M, one user, read a 512-token prompt | **1,660** | llama.cpp 1,275 | 1.30x |
| Qwen2.5-0.5B Q4_K_M, one user, generate 128 tokens | **605.6** | llama.cpp 275.1 | 2.20x |
| Qwen2.5-0.5B Q4_K_M, 16 clients (opt-in batched attention) | **1,269** | llama-server 1,104 | 1.15x |
| BRASA 9.4 M training, MI300X, batch 64 (million bytes/s) | **2.490** | PyTorch 2.097 | +19 % |
| Qwen3-4B, 128 users, MI300X (earlier batched engine) | 481 | llama.cpp **1,716**, vLLM **6,100** | 0.28x, 0.08x |

Gaps: with 2 and 4 clients IARA loses (304 against 373, 544 against 614 tokens/s on Qwen2.5-0.5B); without the
opt-in option, batched serving stays near 110–125 tokens/s. llama.cpp loads Qwen3-4B faster (0.62 s against
0.83–1.0 s). On the MI300X, IARA is behind llama.cpp and vLLM at every load tested.

**Full numbers, conditions and method → [docs/PERFORMANCE.md](docs/PERFORMANCE.md)**

## Quick start

Needs Linux, an AMD GPU, Rust 1.85+ and ROCm with `hipcc` and hipBLAS (used here: 7.2.1 and 7.2.4).

```bash
git clone https://github.com/leonardoosouza1/IARA && cd IARA
cargo build --release                           # Radeon RDNA2 (default target gfx1030)
IARA_GPU_ARCH=gfx942 cargo build --release      # Instinct MI300X
export HSA_OVERRIDE_GFX_VERSION=10.3.0          # RX 6700 / 6750 XT only: they run as gfx1030

./target/release/iara info                                                  # is the GPU seen?
./target/release/iara bench Qwen3-4B-Q4_K_M.gguf --seq-len 512 --n-tokens 100
./target/release/iara serve Qwen3-4B-Q4_K_M.gguf --port 8080 --slots 4      # OpenAI-style API
```

Full guide → [docs/INSTALL.md](docs/INSTALL.md) · Every command and option → [docs/USAGE.md](docs/USAGE.md)

The servers listen on this machine only unless `--host` says otherwise, and have no encryption: keep the port
behind a firewall or a TLS proxy.

## BRASA

BRASA (**B**yte-**R**aw **A**daptive **S**equence **A**rchitecture) reads and writes raw bytes: no tokenizer, a
vocabulary of 256 values. It was born on this engine and is trained from scratch with it, from 9.4 M to 177 M
parameters, on Portuguese text. It is a research model, not an assistant. If you want an example of a complete
model built on IARA, or want to use BRASA, see its own repository:
**[leonardoosouza1/BRASA](https://github.com/leonardoosouza1/BRASA)**. Its code lives here, in `crates/iara-brasa`.

| Best BRASA so far (177 M), exam questions kept apart from training | Result |
|---|---|
| Taught facts, asked in new words | 75.5 % |
| Answers from a short passage | 94.8 % |
| Conversation answers on topic and correct (strict judge) | 30.7 % |
| Facts it was never taught | 27.5 % |

Engine side of BRASA (trainer, generation, byte bank, oracle, comparison with published byte-level designs):
[docs/BRASA.md](docs/BRASA.md).

## Documentation

- **Getting started:** [Install](docs/INSTALL.md) · [Usage](docs/USAGE.md) · [Engine status](docs/ENGINE-STATUS.md)
- **Engine:** [Inference](docs/INFERENCE.md) · [Server and llama.cpp parity](docs/LLAMACPP-ARCHITECTURE.md) ·
  [Generation and sampling study](docs/LLAMACPP-GENERATION-STUDY.md) · [Loading and quant formats](docs/LLAMACPP-LOADING-STUDY.md) ·
  [Contracts](docs/CONTRACTS.md) · [Architecture and roadmap (2026-12-14)](docs/ARCHITECTURE.md)
- **Performance:** [All numbers](docs/PERFORMANCE.md) · [Profiling playbook](docs/PROFILING-PLAYBOOK.md)
- **BRASA:** [Overview and results](docs/BRASA.md) · [Teaching it to answer](docs/BRASA-LEARNING-TO-ANSWER.md) ·
  [Byte bank](docs/BYTE-BANK.md) · [CPU oracle](docs/BRASA-ORACLE.md)
- **Research notes:** [Byte-model design](docs/RESEARCH-BYTE-MODEL.md) · [Experiment list](docs/BRASA-EXPERIMENTS-TODO.md) ·
  [Market track](docs/MARKET-TRACK.md) · [Maths notes](docs/research/) (mostly in Portuguese)

## What's new

- `iara serve --slots N`: a llama.cpp-style server with continuous batching, grammars, JSON schema, logprobs and context shift.
- Hardening: time and size limits on grammars, a limiter per client address, 500 for a request that panics, 503 only when the GPU does not recover.
- Batched attention for all rows in one launch (`--multi-attn-rows`) and a fused step for up to 4 rows (`--multi-fused`), both off by default.
- BRASA writes with 2 kernel launches per byte instead of 123, the byte picked on the GPU (`--fused step --device-pick`), off by default.
- Batched decoding with the opt-in attention keeps the tokens of the single-sequence path (257 of 257 on Qwen2.5-0.5B with 16 rows).

Full changelog → [CHANGELOG.md](CHANGELOG.md)

## Known gaps and next

- **Many users:** on the consumer card, ahead at 16 clients and level at 8 only with an opt-in option, behind at 2–4; on the
  MI300X, behind llama.cpp and vLLM. Next: make the batched path the default and close the gap at few clients.
- **Loading:** 0.83–1.0 s against llama.cpp's 0.62 s on Qwen3-4B; most of it is still the weight phase on the CPU.
- **Long context:** generation slows more than llama.cpp's (Qwen3-4B at 3,968 tokens of context: 1.23x, against 1.56x at the start).
- **Speculative decoding** (f32 engine) accepted 0 of 242 drafted tokens on Qwen2.5-0.5B, 3x slower than plain decoding.
- **Profiles:** the AMD counter tools do not support the home card, so speed work there is timed by wall clock and launch counts.

## Hardware

| GPU | Target | Memory | Training format | Used for |
|---|---|---|---|---|
| Radeon RX 6750 XT | gfx1031, runs as gfx1030 | 12 GB | fp16 | development, inference, serving |
| Instinct MI300X | gfx942 | 192 GB | bf16 | large training runs, many-user tests |

Other AMD cards have not been tried.

## Acknowledgements

IARA reads the GGUF file format and reimplements several algorithms of [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT licence): the quantised block layouts and their dequantization, the order and maths of the sampler chain, and
the grammar format. No code was copied verbatim; the JSON-schema converter is a port of llama.cpp's and keeps its licence notice, and the comments name the reference where a piece follows it. The grammar test
files come from llama.cpp, with its licence. Qwen models are by the Qwen team at Alibaba.

## License

MIT or [Apache 2.0](LICENSE-APACHE), at your choice.
