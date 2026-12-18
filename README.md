# IARA

**Independent Acceleration — Rust Architected.**

IARA trains and runs language models on AMD GPUs. It is written in Rust with hand-written HIP kernels:
no PyTorch, no Python, and `libc` as the only external crate. The same source runs on a consumer Radeon and on a datacenter Instinct MI300X.

> 🇧🇷 Named after [Iara](https://en.wikipedia.org/wiki/Iara), the enchanting siren of Brazilian mythology.

**In short** (measured 2026-12-16 to 18, conditions below)

- **One user on a Radeon RX 6750 XT:** 1.51x the speed of llama.cpp on the same Qwen3-4B file (137.7 against 91.3 tokens/s).
- **Training on an MI300X:** 12 to 19 % faster than PyTorch on our byte-level model at batch 64 and above; a tie at batch 8.
- **[BRASA](https://github.com/leonardoosouza1/BRASA), our own model trained from scratch with IARA:** after a closing run on clean Brazilian text with lessons, it answers 72.5 % of taught facts asked in new words (0.1 % before), reads a passage and answers 94 % of the time, and stops by itself. A strict judge still finds only 27 % of its conversation answers both on topic and correct.
- **A byte bank beside BRASA (experimental):** 10 GB of raw text indexed on the GPU, searched in under half a millisecond per question. Navigating it from the question lifted never-taught facts from 26.5 % to 31.3 %.
- **Many users on an MI300X:** IARA loses clearly to llama.cpp and vLLM. This is the main thing to fix.

## What runs today

| Model | Run | Train | Status |
|---|---|---|---|
| Qwen3-4B, GGUF Q4_K_M | yes | no | checked against llama.cpp and an exact forward pass |
| Qwen2.5-0.5B and 1.5B, Hugging Face (bf16, q8_0, q4_0) | yes | fine-tuning: LoRA or all weights | checked; gradients compared with an independent 64-bit model |
| Qwen2.5-7B-Instruct, GGUF Q4_K_M | yes, on the MI300X | LoRA tried on the MI300X, correctness there not checked | speed measured on a work branch; answers not reviewed |
| Llama 3 / 3.1 8B, GGUF | should load | no | only the file layout is tested; no real file tried |
| **BRASA** 9.4 M to 177 M (our own byte-level model) | yes | **from scratch** | see [below](#brasa-our-own-model) |

Not supported: Mistral, Gemma, Llama 2, mixture-of-experts, several GPUs.
Accepted GGUF types: Q4_K, Q6_K, Q4_0, Q8_0, F16, BF16, F32. Details in [docs/INFERENCE.md](docs/INFERENCE.md).

## How far it has come

| What | First version | Now | Gain |
|---|---|---|---|
| Training, 9.4 M, RX 6750 XT, batch 8 (bytes/s) | 1,632 | 163,200 | 100x |
| Training, 9.4 M, MI300X, batch 64 (bytes/s) | 1,056,000 | 2,490,000 | 2.4x |
| BRASA 171 M writing text, RX 6750 XT (bytes/s) | 39 | 385 | 10x |
| BRASA V2, error after about 1.8 GB of text (bits per byte, second test text) | 1.242 | 1.164 | 6 % lower |
| BRASA V2, taught facts asked in new words | 0.1 % | 72.5 % | closing run with lessons |
| BRASA V2, conversation answers on topic and correct (strict judge) | 4.5 % | 27.3 % | 6x |

- **100x in training** came from sending the whole batch to each kernel, fusing kernels and using 16-bit products.
- **2.4x on the MI300X** came mostly from moving attention to the card's matrix cores.
- **10x in writing** came from caching: each new byte used to recompute the whole window. The 500-byte text is the same, byte for byte.

## Performance against other engines

### One user, consumer card

Qwen3-4B Q4_K_M, same file, RX 6750 XT, five alternating rounds. llama.cpp build 8746 at the best options we found.

| Tokens/s | IARA | llama.cpp | Ratio |
|---|---|---|---|
| Generate 100 tokens | **137.7** | 91.3 | 1.51x |
| Read 512 tokens | **1,975** | 1,497 | 1.32x |
| Read 2,048 tokens | **1,613** | 1,455 | 1.11x |

Smaller models on the same card, generating 100 tokens (earlier kernels, no comparison made):

| Tokens/s | bf16 | q8_0 | q4_0 |
|---|---|---|---|
| Qwen2.5-0.5B | 292 | 567 | 775 |
| Qwen2.5-1.5B | 111 | 222 | 356 |

### Many users, MI300X

Output tokens per second for all users together: 512 tokens read and 128 written per user, 4-bit weights.

| Model | Engine | 1 user | 8 | 32 | 128 |
|---|---|---|---|---|---|
| Qwen3-4B | IARA (work branch) | 167 | 281 | 457 | 481 |
| | llama.cpp | **249** | 744 | 1,550 | 1,716 |
| | vLLM | 158 | **1,115** | **3,189** | **6,100** |
| Qwen2.5-7B | IARA (work branch) | 163 | 277 | 437 | 440 |
| | llama.cpp | **226** | **685** | 1,330 | 1,439 |
| | vLLM | 90 | 662 | **2,067** | **4,424** |

- IARA is behind llama.cpp in every case here, and vLLM is about 10 to 13 times faster at 128 users.
- IARA and llama.cpp were measured inside the process. vLLM answered over local HTTP and used another 4-bit format (AWQ).
- All requests started together. Text quality was not compared.
- The server in this version answers **one request at a time**. The engine for many users measured here is on a work branch, not merged yet.

### Training, MI300X

BRASA with the same weights, data and bf16 format. Million bytes of text per second, higher is better.

| Model | Batch | IARA | Best PyTorch | Difference |
|---|---|---|---|---|
| 9.4 M | 8 | 1.272 | 1.286 | tie |
| 9.4 M | 64 | **2.490** | 2.097 | +19 % |
| 9.4 M | 256 | **2.568** | 2.257 | +14 % |
| 118 M | 8 | 0.293 | 0.291 | tie |
| 118 M | 64 | **0.393** | 0.350 | +12 % |
| 118 M | 128 | **0.404** | 0.347 | +16 % |

- PyTorch is the better of 2.10 and 2.15, with `torch.compile` and the best of about 15 settings.
- Both engines start from the same loss (5.985 for 9.4 M in bf16) and stay within 0.0013 over 200 steps (checked with an earlier IARA build).
- IARA was written and tuned for this model; PyTorch is a general framework. Some rows are single runs.
- IARA used more card memory (10.4 against 8.2 GB for 9.4 M at batch 64) and less CPU (4 % of a core against 199 %).

## BRASA, our own model

> **BRASA has its own repository: [leonardoosouza1/BRASA](https://github.com/leonardoosouza1/BRASA)**, with its configurations, results and the byte-bank design. Its code stays here, in the `iara-brasa` crate.

BRASA (**B**yte-**R**aw **A**daptive **S**equence **A**rchitecture) reads and writes raw bytes. It has no tokenizer:
its vocabulary is the 256 byte values. We train it from scratch on Portuguese text.

Error on text it never saw, in bits per byte. Lower is better; `bzip2 -9` gets 2.40.

| Parameters | Text read | Card | Error |
|---|---|---|---|
| 9.4 M | 52 MB | RX 6750 XT | 1.890 |
| 9.4 M | 953 MB | MI300X | 1.532 |
| 118 M | 953 MB | MI300X | 1.443 |
| 171 M | 1.8 GB, paused at 9 % of the planned run | MI300X | 1.394 |
| 177 M, **V2** | 5.5 GB, still training, 33 % of the planned run | MI300X | **1.227** |

These are single runs. Learning rate and batch differ between rows, and 10 % of the text of the last two models is repeated passages.
BRASA writes real words and mostly correct grammar,
but its facts are often wrong and the text loses the thread. It is a research model, not an assistant.

### V2: what we changed and what it gave

We tested new pieces one at a time on the 9.4 M model, each against a tuned baseline, with three seeds.

| Version | Error | Against the baseline |
|---|---|---|
| Baseline, window of 1,024 bytes | 1.304 | |
| Window of 4,096 bytes | 1.262 | -0.042 |
| Window of 4,096 + liquid layer beside the attention | 1.226 | -0.078 |
| Two reading scales + liquid layer | **1.219** | **-0.086** |

These errors use a second test text, so they do not compare with the table above. The large V2 uses the third row.
Pieces that gave nothing, and one gain we had credited to the wrong piece, are in the [changelog](CHANGELOG.md#brasa-v2-results).

### From continuing text to answering

A model that only read text does not know how to answer. On 2026-12-17 we taught a copy of the V2 with short lessons in Brazilian Portuguese:

| Exam, questions kept apart from the lessons | Before | After |
|---|---|---|
| Taught fact, asked in new words | 0.1 % | **66.2 %** |
| Answer is in the passage | 0 % | **93.3 %** |
| Says "I don't know" when the passage has no answer | 0 % | **98.0 %** |
| Fact never taught | 0 % | 20.2 % |

This is one run. The model still gets easy questions wrong ("7 plus 5" gives "7"), and two harder checks on an earlier version failed.
Real answers, failures and method: [Teaching BRASA to answer](docs/BRASA-LEARNING-TO-ANSWER.md).

**Closing the V2 (2026-12-17).** Instead of one more pass of the same web text, the V2 finished on 3.6 GB of clean Brazilian text with document ends marked, plus 5 % lessons, while the learning rate fell to zero.

| Exam | Reading only | Closed V2 |
|---|---|---|
| Error on held-out text (bits per byte) | 1.071 | **0.982** |
| Taught fact, asked in new words | 0.1 % | **72.5 %** |
| Answer is in the passage / says "I don't know" when it is not | 0 % / 0 % | **94.2 % / 96.4 %** |
| Stops by itself in conversation | 22 % | **100 %** |
| Conversation answer on topic and correct (strict judge) | 4.5 % | **27.3 %** |

**Reading longer, then closing again (2026-12-18).** The long V2 read on to step 202,000 (held-out error 0.978), then got the same kind of closing run with 10 % lessons and conversation. Against the closed V2, in the same judge call: conversation answers on topic and correct 27.1 → **30.7 %**, taught facts 72.5 → **75.5 %**, never-taught 26.5 → 27.5 %, "I don't know" when the passage lacks the answer 96.4 → **99.6 %**. One run each.

The strict judge is Qwen2.5-7B with the reference answer, three separate marks and automatic failure for answers that loop. Its own checks: the reference against itself 95.5 %, another question's reference 1.5 %, a reference with a planted error 33 % (so it still lets one error in three pass).

### A byte bank beside the model (experimental, branch `exp/byte-memory`)

The idea: keep the model small and let it learn to read and decide, while facts live in a large bank of raw bytes it consults.

- **The bank:** a suffix array over the word starts of 10.26 GB of Brazilian text, stored as one container of raw blocks (text, index, pins). It loads into the MI300X's memory in 0.8 s (18.25 GB) and answers a batch of questions in 0.3 to 0.4 ms each. Search on the GPU returns the same windows as on the CPU for 4,304 of 4,304 questions.
- **Pins and cached reading:** searches and the model's reading state are kept for reuse. Answers are byte-identical with and without them.

What we measured (close V2, never-taught facts, every third exam row, a control that consults the bank with another question):

| How the bank is used | Never-taught facts | Control | Conversations, strict judge |
|---|---|---|---|
| Not used | 26.5 % | | 27.3 % |
| Passage of 1,500 bytes in front of the question | 19.0 % | | 13.8 % |
| Short sentences shaped like answers | 28.3 % | 23.7 % | 28.3 % (control 28.8 %) |
| Bank as a second voice on every byte | 26.5 % | 26.5 % | 27.1 % |
| **Navigating from the question:** words found right after anchors like "capital do Paquistão," compete with BRASA's first word, a small learned gate picks | **31.3 %** | 25.0 % | no gain |

- The last row is the first gain over its control: 31 answers turned right, 6 turned wrong (sign test p = 4·10⁻⁵), with no loss on taught facts (73.1 %). Examples: "Cabul" became "Islamabad", "Vinicius de Moraes" became "Pedro Álvares Cabral".
- Why the others failed: a passage of web text is not an answer and the model either copies it or ignores it; a voice keyed on the last bytes written almost never sees the question (0.4 % of bytes).
- Limits: the right word is among the bank's 40 best candidates for only 26 % of questions, and conversation answers are explanations, where the bank does not help yet. One seed each.

## Use it

Needs Linux, an AMD GPU, Rust 1.85+ and ROCm with hipcc and hipBLAS (used here: 7.2.1 and 7.2.4).

```bash
cargo build --release                          # Radeon (default target: gfx1030)
IARA_GPU_ARCH=gfx942 cargo build --release     # Instinct MI300X

# RX 6700 / 6750 XT only: these cards run as gfx1030
export HSA_OVERRIDE_GFX_VERSION=10.3.0
# MI300X: much faster matrix products
export ROCBLAS_USE_HIPBLASLT=1
```

```bash
# Serve a model with an OpenAI-style API
./target/release/iara serve Qwen3-4B-Q4_K_M.gguf --port 8080 --context 4096

# Measure its speed
./target/release/iara bench Qwen3-4B-Q4_K_M.gguf --seq-len 512 --n-tokens 100

# Train BRASA from scratch on any text file (use --precision bf16 on the MI300X)
./target/release/iara brasa train --preset medium --data text.txt --val-data heldout.txt \
  --batch-size 8 --precision fp16 --lr 4.8e-3 --epochs 1 --ckpt-every 1000 --output out

# Stopped in the middle? Same command plus --resume: it continues from the newest checkpoint
./target/release/iara brasa train --preset medium --data text.txt --val-data heldout.txt \
  --batch-size 8 --precision fp16 --lr 4.8e-3 --epochs 1 --ckpt-every 1000 --resume out

# Write with it (the last step is always saved; --ckpt-every adds more on the way)
./target/release/iara brasa generate --preset medium --checkpoint out/brasa-step-1000.safetensors \
  --prompt "A cidade de São Paulo" --max-bytes 300 --temperature 0.7

# Fine-tune Qwen2.5 (all options: iara finetune --help)
./target/release/iara finetune train --model Qwen2.5-0.5B --data pairs.jsonl --output adapter
```

The server listens on this machine only. `--host 0.0.0.0` opens it to the network, but it has no login and no encryption: keep its port behind a firewall.

## Hardware

| GPU | Target | Memory | Training format | Used for |
|---|---|---|---|---|
| Radeon RX 6750 XT | gfx1031, runs as gfx1030 | 12 GB | fp16 | development, one-user inference |
| Instinct MI300X | gfx942 | 192 GB | bf16 | large training runs, many-user tests |

Other AMD cards have not been tried.

## Code

| Crate | Job |
|---|---|
| `iara-hip`, `iara-kernels`, `iara-tensor` | GPU access, HIP kernels, tensors |
| `iara-nn`, `iara-optim`, `iara-train` | layers, AdamW, training loop |
| `iara-data`, `iara-ckpt` | text, tokenizer, safetensors files |
| `iara-serve` | GGUF and Hugging Face inference, HTTP server |
| `iara-finetune` | LoRA and full fine-tuning of Qwen2.5 |
| `iara-brasa` | the byte-level model |
| `iara-cli` | the `iara` command |

## Next

- [x] Training from scratch in fp16 and bf16, with checkpoints
- [x] 4-bit inference ahead of llama.cpp for one user on the RX 6750 XT
- [x] Fine-tuning of Qwen2.5
- [x] Faster MI300X training and cached BRASA generation
- [ ] Serve many users at once, and close the gap to llama.cpp and vLLM
- [x] BRASA V2: design chosen with three seeds
- [ ] Finish the large V2 run (254,000 steps; about 170,000 done)
- [x] BRASA that answers in Brazilian Portuguese, stops by itself and says when a passage lacks the answer
- [ ] BRASA whose conversation answers are mostly correct (27 % today, strict judge)
- [x] Byte bank on the GPU: build, search, pins, cached reading
- [ ] Byte bank that helps conversation, not only short facts (31 % on never-taught facts today)
- [ ] Next BRASA: cleaner Brazilian text, with document ends marked (text ready, 10 GB)

More: [BRASA repository](https://github.com/leonardoosouza1/BRASA) · [changelog](CHANGELOG.md) · [teaching BRASA](docs/BRASA-LEARNING-TO-ANSWER.md) · [benchmarks and mistakes](docs/BENCHMARKS.md) · [inference](docs/INFERENCE.md) · [architecture](docs/ARCHITECTURE.md) · [byte-model research](docs/RESEARCH-BYTE-MODEL.md)

## License

MIT or [Apache 2.0](LICENSE-APACHE), at your choice.
