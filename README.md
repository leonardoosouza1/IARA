# IARA

**Independent Acceleration — Rust Architected.**

IARA trains and runs language models on AMD GPUs. It is written in Rust with hand-written HIP kernels:
no PyTorch, no Python, and `libc` as the only external crate. The same source runs on a consumer Radeon and on a datacenter Instinct MI300X.

> 🇧🇷 Named after [Iara](https://en.wikipedia.org/wiki/Iara), the enchanting siren of Brazilian mythology.

**In short** (measured 2026-12-16 to 22, conditions below)

- **One user on a Radeon RX 6750 XT:** faster than llama.cpp on the same GGUF files, measured back to back in the same job (2026-12-22). Generating 128 tokens: 1.56x on Qwen3-4B (132.6 against 85.0 tokens/s), 1.8x on Qwen2.5-1.5B, 2.2x on Qwen2.5-0.5B. Reading a 512-token prompt: 1.12x to 1.30x. llama.cpp still loads faster (0.62 against 0.83 to 1.0 s for Qwen3-4B); IARA uses less host memory (557 against 2,584 MB).
- **Training on an MI300X:** 12 to 19 % faster than PyTorch on our byte-level model at batch 64 and above; a tie at batch 8.
- **[BRASA](https://github.com/leonardoosouza1/BRASA), our own model trained from scratch with IARA:** the best version (177 M parameters) answers 75.5 % of taught facts asked in new words, answers from a short passage 94.8 % of the time, says "Não sei" when the passage lacks the answer 99.6 % of the time, and stops by itself. A strict judge finds only 30.7 % of its conversation answers both on topic and correct, and it gets only 27.5 % of facts it was never taught.
- **A byte bank beside BRASA (experimental):** 10 GB of raw text indexed on the GPU, searched at about 0.3 to 0.4 ms per question when 400 to 4,304 questions go to an MI300X together (one question alone: about 17 ms on that GPU, 1.4 ms on the CPU). Navigating it from the question lifted never-taught facts from 26.5 % to 31.3 %.
- **Many users:** IARA loses clearly to llama.cpp and vLLM on an MI300X. At home, batched decoding (on a working branch) gives the right answers but is slower than serving one user at a time: 104.8 tokens/s for 16 clients together, against 1,132.8 for llama.cpp. This is the main thing to fix.

The home card runs at a reduced clock, so its absolute speeds are below what an RX 6750 XT can do. Every comparison with llama.cpp below was made in the same job, on the same card state.

## What runs today

| Model | Run | Train | Status |
|---|---|---|---|
| Qwen3-4B, GGUF Q4_K_M | yes | no | checked against llama.cpp and an exact forward pass |
| Qwen2.5-0.5B and 1.5B, Hugging Face (bf16, q8_0, q4_0) | yes | fine-tuning: LoRA or all weights | checked; gradients compared with an independent 64-bit model |
| Qwen2.5-7B-Instruct, GGUF Q4_K_M | yes, on the MI300X | LoRA tried on the MI300X, correctness there not checked | speed measured on a work branch; answers not reviewed |
| Llama 3 / 3.1 8B, GGUF | should load | no | only the file layout is tested; no real file tried |
| **BRASA** 9.4 M to 177 M (our own byte-level model) | yes | **from scratch** | see [below](#brasa-our-own-model) |

Not supported: Mistral, Gemma, Llama 2, mixture-of-experts, several GPUs.
GGUF types that run on the GPU: Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q8_0, F16, BF16, F32. Other types are refused with an error that names them. Details in [docs/INFERENCE.md](docs/INFERENCE.md) and, for the file formats, [docs/LLAMACPP-LOADING-STUDY.md](docs/LLAMACPP-LOADING-STUDY.md).

## How far it has come

| What | First version | Now | Gain |
|---|---|---|---|
| Training, 9.4 M, RX 6750 XT, batch 8 (bytes/s) | 1,632 (see note) | 163,200 | 100x |
| Training, 9.4 M, MI300X, batch 64 (bytes/s) | 1,056,000 | 2,490,000 | 2.4x |
| BRASA 171 M writing text, RX 6750 XT (bytes/s) | 39 | 385 | 10x |
| BRASA 177 M writing 256 bytes, RX 6750 XT, fp16 (bytes/s) | 591.7 (`main`) | 746.6 (working branch) | 1.26x, same bytes |
| Loading Qwen3-4B Q4_K_M, RX 6750 XT (seconds; host memory) | 2.4 to 2.9 s; 1,674 MB | 0.83 to 1.0 s; 557 MB | about 2.7x; 3x less memory |
| BRASA V2, error after about 1.8 GB of text (bits per byte, second test text) | 1.242 | 1.164 | 6 % lower |
| BRASA, taught facts asked in new words | 0.1 % | 75.5 % | closing runs with lessons |
| BRASA, conversation answers on topic and correct (strict judge) | 4.5 % | 30.7 % | 6.8x |

- **100x in training** came from sending the whole batch to each kernel, fusing kernels and using 16-bit products.
  The first-version number is steps 5 to 10 of a short run (5.0 s per step of 8,192 bytes); a retime the next day gave
  1,503 to 1,523 (against that, the gain is 107x to 109x). Longer runs of the same first day logged 892 to
  960 bytes/s while the card was shared with another program, so they are not a baseline.
- **2.4x on the MI300X** came mostly from moving attention to the card's matrix cores.
- **10x in writing** came from caching: each new byte used to recompute the whole window. The 500-byte text is the same, byte for byte.
- **The next 26 % in writing** comes from fewer kernel launches: the default path launches 123 kernels per byte, the
  fused step plus picking the byte on the GPU launches 2. Every mode wrote the same bytes as the default path (median
  of repeated runs, greedy and sampled). On 2,048 bytes the gain is 506.3 to 613.1 bytes/s (1.21x); on the 9.4 M model
  it is 2,362 to 4,788 bytes/s (2.03x), below the 9,000 we expected. This is on a working branch, not in `main` yet.
- **Faster loading** came from packing the matrices word by word, overlapping packing with the upload, loading only
  the kernel modules the model needs, and an opt-in disk cache of packed matrices. This is in `main`.

## Performance against other engines

### One user, consumer card

RX 6750 XT, 2026-12-22. Each model was measured by IARA (code now in `main`) and by llama.cpp (build 8746, `llama-bench`, the faster
of its runs with flash attention off and on, which was always "on") in the same job, on the same GGUF file, one after the
other. Tokens per second; "gen @ 3,968" means generating 128 tokens after 3,968 tokens of context.

| Model | Test | IARA | llama.cpp | Ratio |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct Q4_K_M | read 512 | **11,405** | 9,898 | 1.15x |
| | read 2,048 | **9,342** | 8,578 | 1.09x |
| | generate 128 | **605.6** | 275.1 | 2.20x |
| | gen @ 3,968 | **457.2** | 248.5 | 1.84x |
| Qwen2.5-1.5B Q5_K_M | read 512 | **3,826** | 3,405 | 1.12x |
| | read 2,048 | **3,279** | 3,199 | 1.03x |
| | generate 128 | **276.0** | 155.2 | 1.78x |
| | gen @ 3,968 | **211.5** | 139.8 | 1.51x |
| Qwen3-4B Q4_K_M | read 512 | **1,660** | 1,275 | 1.30x |
| | read 2,048 | **1,381** | 1,182 | 1.17x |
| | generate 128 | **132.6** | 85.0 | 1.56x |
| | gen @ 3,968 | **91.9** | 74.5 | 1.23x |

- Opt-in options in `main` help further: int8 activations for the prompt products read 512 tokens at 13,265 / 4,533 /
  1,929 tokens/s (0.5B / 1.5B / 4B; 1.34x / 1.33x / 1.51x llama.cpp). They keep the same greedy tokens (128 of 128 on
  Qwen3-4B), but the logits are not bit-identical (mean KL 1.4e-4 against IARA's default path). A tuned per-position
  decode table gives 100.4 tokens/s at 3,968 tokens of context on Qwen3-4B, with logits identical bit for bit.
- Loading, three repeats, warm file cache (seconds): 0.5B 0.27 to 0.32 against 0.28 for llama.cpp; 1.5B 0.58 to 0.62
  against 0.39; Qwen3-4B 0.83 to 1.01 against 0.62 to 0.63. llama.cpp still loads larger models 1.3x to 1.6x faster.
- Host memory of the process: 391 / 436 / 557 MB for IARA against 604 / 1,298 / 2,584 MB for llama.cpp.
- The home card runs at a reduced clock set on purpose, so these absolute speeds are below the card's ceiling; the
  ratios compare the two engines in the same card state. An earlier run (2026-12-16, five alternating rounds) gave
  Qwen3-4B 137.7 against 91.3 tokens/s generating 100 tokens. Agreement with llama.cpp was checked on 2026-12-19
  by forcing both engines along llama.cpp's own greedy sequence of 128 tokens: the most likely token agreed at 128 of
  128 positions on a bf16 file, and at 119 to 126 on the quantised files, the same spread as llama.cpp with flash
  attention on against itself with it off (121 to 125).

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
- In `main`, `iara serve` (Qwen) answers **one request at a time**; `iara brasa serve` keeps up to 8 BRASA requests in
  flight. The engine for many users measured here is on a working branch, not merged yet.

### Many users, consumer card (known gap)

Qwen2.5-0.5B Q4_K_M, RX 6750 XT, 2026-12-22, a working branch with batched decoding behind an OpenAI-style server,
against `llama-server` in the same job. 256 tokens per client, all clients at once; tokens per second for all clients
together.

| Clients | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| IARA | **468.6** | 103.4 | 111.9 | 104.8 |
| llama.cpp | 241.5 | **632.6** | **875.6** | **1,132.8** |

- The answers are right: the checked sequence of each batch (1 to 16 rows) equals the single-sequence path for 257 of
  257 tokens.
- It is slow because the batched step runs attention as a separate chain of kernels per row. With 16 rows, per-row
  attention takes 99.9 ms of a 116.7 ms step (384 launches; timed with a sync after each launch). With one row, the
  batched step costs 14.2 ms against about 1.9 ms on the single-sequence path, so the matrix products for few rows
  also need work.
- In progress: one kernel launch for the attention of all rows (written, independently reviewed as safe to run, not yet
  measured), then matrix products shaped for a few rows.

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

## The engine in `main` (2026-12-22)

What changed since the previous public version, all in `main` (details in the [changelog](CHANGELOG.md)):

- **Serving.** The sampler chain of llama.cpp in its order and with its maths (penalties, DRY, top-n-sigma, top-k,
  typical, top-p, min-p, XTC, temperature, Mirostat, logit bias), stop strings, UTF-8-safe streaming, strict JSON and
  request limits. `iara brasa serve` answers OpenAI-style completions and chat for up to 8 requests at once. Prompt
  reuse is off by default (it can tell one client what another one asked); a request without a seed gets a random one;
  an API key file readable by others is refused.
- **Robustness.** An over-long prompt to the f32 engine used to end the whole `iara serve` process (a prompt of 2,100
  tokens against a 2,048-position cache); it now answers with finish reason `length` and keeps serving. A request that
  panics answers HTTP 500 instead of taking the server down. A server without a GPU engine refuses to start instead
  of answering with zeros. The GGUF, safetensors, optimizer-state and checkpoint readers treat every file as hostile
  (bounded memory, no panic; 24,000 damaged GGUF copies), and a new crate, `iara-contract`, checks launch shapes and
  buffer sizes on the host before a kernel runs.
- **Model files and loading.** Q5_K and Q5_0 on the GPU; host dequantization of more GGUF types checked against ggml;
  a GGUF writer; faster loading (word-level repacking, packing overlapped with the upload, an opt-in disk cache of
  packed matrices); int8 prompt products and a per-position decode table as opt-in options; `iara-versus`, a tool for
  head-to-head runs against llama.cpp (speed, greedy ids, teacher-forced logits).
- **Correctness tests.** A whole-model CPU oracle of BRASA in 64-bit floats, with its own reverse pass, checks the GPU
  engine: on the real 177 M model the f32 logits stay within 2.9e-6 of the oracle (tolerance 1.25e-4), and planted
  mistakes (two key rows swapped, a head masked, an MLP skipped, the liquid branch dropped, a position shifted) are
  caught at 12x to 3,408x the tolerance. In fp16 and bf16 only the large planted mistakes rise above rounding noise.
  `gpu_golden` pins the default training path bit for bit to hashes recorded by the previous public version. The GPU
  layers of `iara-nn` are tested against its f64 reference module.
- **A real bug found and fixed.** On BRASA's single-sequence path, a sequence shorter than the longest one seen before
  re-propagated the stale rows of the longer one in the backward pass (relative gradient error 0.99 in a gate test).
  The forward pass was right. The normal trainer fills every window, and a new test pins that case to the result of
  the code before the fix, so no published training number is affected. A GPU test now checks a short sequence after
  a long one, bit for bit, on three architectures.

## Known gaps

- **Many users.** Batched decoding is correct but slower than one user at a time (see above). On the MI300X, IARA is
  behind llama.cpp and vLLM at every load tested.
- **Load time.** llama.cpp loads Qwen3-4B in 0.62 s, IARA in 0.83 to 1.0 s; most of IARA's time is still the
  weight phase on the CPU.
- **Long context.** Generation slows more than llama.cpp's as the context grows (Qwen3-4B at 3,968 tokens of context:
  1.23x llama.cpp, against 1.56x at the start).
- **Speculative decoding** (f32 engine) accepted 0 of 242 drafted tokens on Qwen2.5-0.5B, so it ran 3x slower than
  plain decoding there (9.3 against 29 tokens/s). Do not use it on that model.
- **Profiles.** The AMD profilers that count hardware events do not support the home card, and a counter run coincided
  with a GPU hang there, so speed work at home is timed with wall clock and launch counts only.
- **Formats and models.** No Mistral, Gemma, Llama 2, mixture-of-experts or multi-GPU; Llama 3 files load in tests but
  no real file was tried.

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
| 177 M, **V2** | 5.5 GB, at 33 % of the planned run | MI300X | **1.227** |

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

**Closing the V2 (2026-12-17).** Instead of one more pass of the same web text, the V2 finished on 3.6 GB of clean Brazilian text with document ends marked, plus 5 % lessons, while the learning rate fell along a cosine to 1 % of its peak (1.8e-5, the floor of the trainer's
schedule; it did not reach zero).

| Exam | Reading only | Closed V2 |
|---|---|---|
| Error on held-out text (bits per byte) | 1.071 | **0.982** |
| Taught fact, asked in new words | 0.1 % | **72.5 %** |
| Answer is in the passage / says "I don't know" when it is not | 0 % / 0 % | **94.2 % / 96.4 %** |
| Stops by itself in conversation | 22 % | **100 %** |
| Conversation answer on topic and correct (strict judge) | 4.5 % | **27.3 %** |

**Reading longer, then closing again (2026-12-18).** The long V2 read on to step 202,000 (held-out error 0.978), then got the same kind of closing run (16,000 steps on 1.2 GB, 10 % of it lessons and conversation, learning rate falling to 1 % of its peak). Against the closed V2, in the same judge call: conversation answers on topic and correct 27.1 → **30.7 %**, taught facts 72.5 → **75.5 %**, never-taught 26.5 → 27.5 %, "I don't know" when the passage lacks the answer 96.4 → **99.6 %**, answers from the passage 94.2 → **94.8 %**. One run each. This model is the best BRASA so far. The long run itself stopped at step 216,000 of about 254,000 planned, when the rented MI300X was no longer available; its cosine never reached the end.

The strict judge is Qwen2.5-7B with the reference answer, three separate marks and automatic failure for answers that loop. Its own checks: the reference against itself 95.5 %, another question's reference 1.5 %, a reference with a planted error 32 % and 37.5 % in the two calls quoted here (so it still lets about one error in three pass).

### A byte bank beside the model (experimental; code in `main`)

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
- Facts added without training: 300 invented facts were written into a 1 GB bank and asked 600 ways. A later navigation
  version (working branch; 1 seed) answered 84.2 % of them (0.2 % without the bank), and declined 78 of 100 questions about
  people who do not exist. This exam is easier than real facts: an invented name is a unique word in the bank. With
  common names the score is 71.3 %, below the bank alone (78.0 %).

### Published byte-level designs against BRASA, at 9.4 M (2026-12-18 and 19)

We reimplemented the ideas of MegaByte (Yu et al., 2023) and SpaceByte (Slagle, 2024) inside the same trainer and
compared them with BRASA at about 9.4 M parameters: the same 273 MB of Portuguese text (4,164 steps of 64 x 1,024
bytes), the same learning rate (4.8e-3; 2.4e-3 was worse for both published designs), and the same held-out file read
at the last step. Bits per byte, lower is better; speed is training bytes per second on the home RX 6750 XT at step
4,100.

| Design | Parameters | Seeds | Held-out error | Training bytes/s |
|---|---|---|---|---|
| BRASA plain (one scale) | 9.15 M | 1 | 1.578 | 153,400 |
| **BRASA two scales, word cuts by a fixed rule** | 9.35 M | 3 | **1.532 ± 0.002** | 231,100 |
| SpaceByte (our reimplementation) | 9.15 M | 2 | 1.577 | 300,200 to 300,900 |
| SpaceByte + BRASA's liquid layer | 10.20 M | 2 | 1.541 ± 0.006 | 270,300 to 271,400 |
| MegaByte (our reimplementation) | 9.18 M | 1 | 1.615 | 329,100 |
| MegaByte + liquid layer | 9.71 M | 2 | 1.605 | 320,300 |

- At this size and length, none of the published designs beat BRASA's two scales in quality; both train faster.
- The liquid layer helped both published designs (SpaceByte 1.577 → 1.541, MegaByte 1.615 → 1.605), partly with more
  parameters.
- Small models, short runs, one text. All of these runs also carried the defect described next, and they have not
  been repeated without it.
- One correction we made on the way: our first table compared the new designs on a second held-out text and the
  controls on the first. The table above reads the same held-out line for every row.

### A defect in how the norms start (2026-12-21 and 22)

While writing the CPU oracle we found that the gains of the block norms of BRASA never started at 1. The initialiser
gives 1 only to parameters whose name contains `norm`; the block norms are called `ln1`/`ln2`, so their gains were
drawn like weights: uniform in ±sqrt(3/d), about ±0.11 at d = 256, half of them negative. Every BRASA so far, the
177 M models included, was trained this way. In the trained 177 M model the block gains still average zero.

Plain 9.4 M BRASA, 4,164 steps, learning rate 4.8e-3, one seed, same held-out line:

| Gains of the block norms start | Weight decay on the gains | Held-out error |
|---|---|---|
| random, as so far (control) | yes | 1.578 |
| random, as so far | no (matrices only) | 1.577 |
| **at 1** | yes | **1.512** |
| at 1 | no | 1.525 |
| random size, all positive | yes | 1.574 |
| all 0.1 | yes | 1.575 |

- Starting the gains at 1 lowers the error by 0.066 bits per byte, as much as the best architecture change we have
  measured. The sign does not matter (all-positive gains of the same size give the control's result); the size does:
  a block whose gains are about 0.1 contributes almost nothing at the start, and the gains never catch up.
- One seed, one learning rate, one design. More seeds, a learning-rate sweep and the two-scale design are queued.
  `--norm-init ones` exists as an option on a working branch; the default has not changed yet.

## In progress on working branches

Each line is research that runs now. None of it is in `main`, and none of it has a final result.

- **A notebook written only with validated facts.** The model would keep a key → value table of facts that passed a
  check, and read it when it answers. First step, with the best 177 M model frozen and the right record in front of
  the question: the best of six reading formats reaches 76.2 % (122 of 160), below the 80 % gate. The frozen model
  keeps its own guess about real people and places, because the reading lessons it learned from used invented names.
  The rule we use to build keys gives the same key for only 40.8 % of rephrased or inverted never-taught questions (72.3 % rephrased, 3.1 %
  inverted; a random word gives 29.9 %). Next: a reader
  trained to read records, and records written in both directions.
- **Selection instead of generation.** The bank proposes candidate answers and BRASA chooses. Our first scoring rule
  was biased toward the model's own word: on 700 questions about facts that exist only in the bank, the model alone
  got 86, the bank's first candidate 592, and our "choose word by word" arm 540, because it took a piece of the bank
  in only 10 of 700 answers (a short known name like "Dublin" beat the long, exact invented one). Unbiased scoring arms
  and an arm trained to select are queued; the trained arm's gradient check now passes.
- **A bridge to a frozen Qwen.** BRASA reads the answer of a frozen Qwen2.5-1.5B as a passage before the question. It
  helps where BRASA does not know (never-taught facts where Qwen's text holds the right answer: 77 → 136 of 245 right)
  and hurts where it does (taught facts where Qwen's text is wrong: 244 → 134 of 397), because BRASA copies any text
  in front of it without judging it. Overall it lost (801 → 723 of 1,435). Next: consult Qwen only when BRASA is unsure
  of its own answer.
- **Word hooks as search anchors.** Weighting the words of a question by how rare they are in the bank and searching
  from the rarest one: on 536 real never-taught facts, the right answer is found 38.1 points above chance, against 8.2
  for the current navigation rule and 25.9 for a random word of the question, though it reads about ten times more
  text per question (118 against 12 KB). This is a CPU count of retrieval only, with no model in the loop.
- **Time scales and the project's laws.** Liquid neurons grouped by time scale, a state carried across windows, and the
  laws the author proposed for training (stress chooses what to learn, an energy account, sleep that consolidates a
  notebook, parts that die when they do not pay). The code is written and its GPU correctness gates pass; the first
  comparison runs are queued. No result yet.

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

# Serve a BRASA checkpoint (OpenAI-style completions and chat, up to 8 requests at once)
./target/release/iara brasa serve --config cfg.json --checkpoint out/brasa-step-1000.safetensors --slots 4

# Fine-tune Qwen2.5 (all options: iara finetune --help)
./target/release/iara finetune train --model Qwen2.5-0.5B --data pairs.jsonl --output adapter
```

Both servers listen on this machine only unless `--host` says otherwise. `--api-key-file` (a file only its owner can read) makes them check a Bearer key, but there is no encryption: keep the port behind a firewall or a TLS proxy.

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
| `iara-contract` | pre- and postconditions checked before launches, copies and file reads |
| `iara-nn`, `iara-optim`, `iara-train` | layers, AdamW, training loop |
| `iara-data`, `iara-ckpt` | text, tokenizer, safetensors and GGUF files |
| `iara-serve` | GGUF and Hugging Face inference, sampler, HTTP servers |
| `iara-finetune` | LoRA and full fine-tuning of Qwen2.5 |
| `iara-brasa` | the byte-level model |
| `iara-cli` | the `iara` command and `iara-versus`, the head-to-head tool |

## Next

- [x] Training from scratch in fp16 and bf16, with checkpoints
- [x] 4-bit inference ahead of llama.cpp for one user on the RX 6750 XT
- [x] Fine-tuning of Qwen2.5
- [x] Faster MI300X training and cached BRASA generation
- [x] llama.cpp's sampler chain, a hardened server and hostile-file readers
- [x] A whole-model CPU oracle that checks BRASA on the GPU
- [ ] Serve many users at once (batched decoding is correct but slow), and close the gap to llama.cpp and vLLM
- [ ] Load as fast as llama.cpp (0.83 to 1.0 s against 0.62 s on Qwen3-4B)
- [x] BRASA V2: design chosen with three seeds
- [ ] Finish the large V2 run (254,000 steps planned; stopped at 216,000 when the rented card was gone)
- [x] BRASA that answers in Brazilian Portuguese, stops by itself and says when a passage lacks the answer
- [ ] BRASA whose conversation answers are mostly correct (30.7 % today, strict judge)
- [x] Byte bank on the GPU: build, search, pins, cached reading
- [ ] Byte bank that helps conversation, not only short facts (31 % on never-taught facts today)
- [ ] Train the next BRASA with the norm gains starting at 1, once more seeds confirm it

More: [BRASA repository](https://github.com/leonardoosouza1/BRASA) · [changelog](CHANGELOG.md) · [teaching BRASA](docs/BRASA-LEARNING-TO-ANSWER.md) · [benchmarks and mistakes](docs/BENCHMARKS.md) · [inference](docs/INFERENCE.md) · [architecture](docs/ARCHITECTURE.md) · [byte-model research](docs/RESEARCH-BYTE-MODEL.md)

## Acknowledgements

IARA reads the GGUF file format and reimplements several algorithms of [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
(MIT licence): the quantised block layouts and their dequantization, and the order and maths of the sampler chain.
No code was copied; the comments name the reference where a piece follows it. The byte-level designs compared above
follow the MegaByte (Yu et al., 2023) and SpaceByte (Slagle, 2024) papers. Qwen models are by the Qwen team at Alibaba.

## License

MIT or [Apache 2.0](LICENSE-APACHE), at your choice.
