# Performance

Every speed of IARA, with the conditions and the method behind it. The [README](../README.md#performance) has a
short summary. Numbers were read from run logs; a row marked "reported" was measured but not yet checked a second
time against its log.

**Read this first.** The home Radeon RX 6750 XT runs at a reduced clock set on purpose, so its absolute speeds are
below what the card can do. Every comparison between IARA and another engine was made in the same job, one after
the other, on the same card state and the same model file. Compare ratios, not absolute numbers across sections.

Contents:
[1. One user, consumer card](#1-one-user-consumer-card) ·
[2. Many clients, consumer card](#2-many-clients-consumer-card) ·
[3. Many users, MI300X](#3-many-users-mi300x) ·
[4. Training against PyTorch, MI300X](#4-training-against-pytorch-mi300x) ·
[5. Training speed: how it got there](#5-training-speed-how-it-got-there) ·
[6. BRASA generation speed](#6-brasa-generation-speed) ·
[7. How far it has come](#7-how-far-it-has-come) ·
[8. Known slow spots](#8-known-slow-spots) ·
[9. The two cards](#9-the-two-cards) ·
[10. Method and mistakes worth knowing](#10-method-and-mistakes-worth-knowing)

## 1. One user, consumer card

RX 6750 XT, 2026-12-22. Each model was measured by IARA (code now in `main`) and by llama.cpp (build 8746,
`llama-bench`, the faster of its runs with flash attention off and on, which was always "on") in the same job, on
the same GGUF file, one after the other. Tokens per second; "gen @ 3,968" means generating 128 tokens after 3,968
tokens of context.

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

- **Opt-in options** help further. int8 activations for the prompt products read 512 tokens at 13,265 / 4,533 /
  1,929 tokens/s (0.5B / 1.5B / 4B; 1.34x / 1.33x / 1.51x llama.cpp). They keep the same greedy tokens (128 of 128
  on Qwen3-4B), but the logits are not bit-identical (mean KL 1.4e-4 against IARA's default path). A tuned
  per-position decode table gives 100.4 tokens/s at 3,968 tokens of context on Qwen3-4B, with logits identical bit
  for bit.
- **Loading**, three repeats, warm file cache (seconds): 0.5B 0.27 to 0.32 against 0.28 for llama.cpp; 1.5B 0.58 to
  0.62 against 0.39; Qwen3-4B 0.83 to 1.01 against 0.62 to 0.63. llama.cpp still loads larger models 1.3x to 1.6x
  faster. Before the loader work, Qwen3-4B took 2.4 to 2.9 s and 1,674 MB of host memory.
- **Host memory** of the process: 391 / 436 / 557 MB for IARA against 604 / 1,298 / 2,584 MB for llama.cpp.
- **Agreement with llama.cpp** was checked on 2026-12-19 by forcing both engines along llama.cpp's own greedy
  sequence of 128 tokens: the most likely token agreed at 128 of 128 positions on a bf16 file, and at 119 to 126 on
  the quantised files, the same spread as llama.cpp with flash attention on against itself with it off (121 to 125).

### Earlier measurement (2026-12-16)

Qwen3-4B Q4_K_M, five alternating rounds, llama.cpp build 8746 at its best options (`llama-bench -ngl 99 -fa 1 -ub
2048 -t 1`), the card then at a 188 W power cap and 2,450 MHz. Earlier kernels than the table above.

| Tokens/s | IARA | llama.cpp | Ratio |
|---|---|---|---|
| Generate 100 tokens | **137.7** | 91.3 | 1.51x |
| Generate after a 1,797-token prompt (*) | **120** | 84 | 1.42x |
| Read 512 tokens | **1,975** | 1,497 | 1.32x |
| Read 2,048 tokens | **1,613** | 1,455 | 1.11x |

(*) Measured separately, with an earlier prompt kernel and llama.cpp's library defaults. `llama-bench` without
`-fa 1` is slower (83 tokens/s decode, 1,239 and 917 tokens/s prompt): do not compare against its defaults. More on
this run (VRAM, accuracy of the logits, prompt lookup): [INFERENCE.md](INFERENCE.md#speed).

Smaller models on the same card, generating 100 tokens (earlier kernels, no comparison made):

| Tokens/s | bf16 | q8_0 | q4_0 |
|---|---|---|---|
| Qwen2.5-0.5B | 292 | 567 | 775 |
| Qwen2.5-1.5B | 111 | 222 | 356 |

## 2. Many clients, consumer card

`iara serve <model> --slots 16 --context 2048` against `llama-server -np 16 -c 32768 -ngl 99 -fa on`, same GGUF,
RX 6750 XT, 2026-12-22. Each client asks for 256 greedy tokens after a prompt of about 200 tokens; all clients start
together. Three rounds per engine in one job, interleaved (A B C / C B A / B A C). Tokens per second for all clients
together, mean of the three rounds.

- **IARA, rows option** = `--multi-attn-rows`: the attention of all rows of a batched step in one launch per layer.
  Off by default.
- **IARA, default** = the batched step without it: attention runs as a separate chain of kernels per row.

**Qwen2.5-0.5B-Instruct Q4_K_M**

| Clients | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| IARA, rows option | **426.9** | 303.8 | 544.0 | **880.7** | **1,269.0** |
| IARA, default | 465.9 | 110.3 | 108.3 | 120.0 | 123.4 |
| llama.cpp | 230.9 | **372.9** | **614.4** | 849.0 | 1,104.1 |

At 16 clients the three rounds gave 1,342 / 1,222 / 1,243 for IARA with the rows option and 1,111 / 1,116 / 1,085
for llama.cpp: 1.15x. At 8 clients the two are within their spread (a tie). At 2 and 4 clients IARA loses. At one
client the rows option varied between rounds (364.8 to 469.2).

**Qwen2.5-1.5B Q5_K_M**

| Clients | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| IARA, rows option | **164.0** | 137.4 | 252.5 | **432.6** | **668.8** |
| IARA, default | 164.1 | 46.0 | 53.9 | 58.8 | 61.6 |
| llama.cpp | 115.1 | **184.3** | **281.6** | 332.7 | 464.0 |

At 16 clients llama.cpp's rounds spread from 399.8 to 558.3, and in each round some of its clients stopped before
256 tokens (4,036, 3,893 and 3,776 tokens in total instead of 4,096).

**Qwen3-4B Q4_K_M**

| Clients | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| IARA, rows option | **79.6** | 76.4 | 138.1 | **232.9** | **355.1** |
| IARA, default | 79.3 | 31.4 | 38.5 | 43.3 | 46.1 |
| llama.cpp | 61.7 | **99.8** | **139.3** | 148.3 | 303.5 |

At 16 clients: 1.17x; at 4 clients a tie; at 2 clients IARA loses. The card's memory clock stayed at 675 MHz for
this whole job, and the job's reference decode ran slower than in the 0.5B job (438 against 598 tokens/s), so
compare these numbers only within this table.

The memory clock varied between rounds of these jobs (456 to 1124 MHz). IARA with the rows option and llama.cpp
ran at the same clock in each round; the default path, which is bound by kernel launches, ran mostly at the lowest
clock, which makes the gain over it look somewhat larger than it is.

**Correctness.** In every batch of 1 to 16 rows, the checked sequence equals the single-sequence path for 257 of
257 tokens (Qwen2.5-0.5B; 65 of 65 on the 1.5B and 4B).

### Batched decoding alone (`iara bench --seqs`)

The engine without the HTTP server: one step for all rows, 256 tokens. Aggregate tokens per second at 16 rows,
same job, default batched step against the rows option:

| Model | Default | Rows option | Single-sequence path (logits to host) |
|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | 151.3 | **1,768.5** | 530.4 |
| Qwen2.5-1.5B Q5_K_M | 116.6 | **1,022.4** | 256.9 |
| Qwen3-4B Q4_K_M | 88.3 | **607.4** | 127.5 |

With one row the rows option is slower than the single-sequence path (167.4 against 530.4 tokens/s on the 0.5B):
`--multi-single-below 2` sends batches of one row to the single-sequence path (533.0 tokens/s).

### How it got here

An earlier measurement of the same comparison (Qwen2.5-0.5B, before the rows option) gave IARA 468.6 / 103.4 /
111.9 / 104.8 tokens/s at 1 / 4 / 8 / 16 clients, against 241.5 / 632.6 / 875.6 / 1,132.8 for llama.cpp. A
per-launch timing (a sync after each launch) showed why: with 16 rows, per-row attention took 99.9 ms of a 116.7 ms
step, in 384 launches. With one row the batched step cost 14.2 ms against about 1.9 ms on the single-sequence path.
One attention launch for all rows brought the step to 291 launches at any row count (Qwen2.5-0.5B; the default
batched step needs 1,035 at 16 rows).

The fused step for up to 4 rows (`--multi-fused`: the rows run as one single-launch step) is in `main`, off by
default, and checked against the single step; it has no speed result yet.

## 3. Many users, MI300X

Output tokens per second for all users together: 512 tokens read and 128 written per user, 4-bit weights. IARA here
is an earlier version of the batched engine, before the rows option.

| Model | Engine | 1 user | 8 | 32 | 128 |
|---|---|---|---|---|---|
| Qwen3-4B | IARA | 167 | 281 | 457 | 481 |
| | llama.cpp | **249** | 744 | 1,550 | 1,716 |
| | vLLM | 158 | **1,115** | **3,189** | **6,100** |
| Qwen2.5-7B | IARA | 163 | 277 | 437 | 440 |
| | llama.cpp | **226** | **685** | 1,330 | 1,439 |
| | vLLM | 90 | 662 | **2,067** | **4,424** |

- IARA is behind llama.cpp in every case here, and vLLM is about 10 to 13 times faster at 128 users.
- IARA and llama.cpp were measured inside the process. vLLM answered over local HTTP and used another 4-bit format (AWQ).
- All requests started together. Text quality was not compared. Not repeated since the rows option.

## 4. Training against PyTorch, MI300X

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
- Both engines start from the same loss (5.985 for 9.4 M in bf16) and stay within 0.0013 over 200 steps (checked
  with an earlier IARA build).
- IARA was written and tuned for this model; PyTorch is a general framework. Some rows are single runs.
- IARA used more card memory (10.4 against 8.2 GB for 9.4 M at batch 64) and less CPU (4 % of a core against 199 %).

## 5. Training speed: how it got there

BRASA, a byte-level transformer. Bytes of text per second.

**9.4 M parameters**

| Card | Version | Batch | Format | Bytes/s |
|---|---|---|---|---|
| RX 6750 XT | first trainer, one sample at a time | 8 | F32 | 1,632 (steps 5–10 of a short run; see below) |
| RX 6750 XT | whole batch per kernel | 8 | F32 | 88,700 |
| RX 6750 XT | split matrix products, fused kernels | 8 | F32 | 113,400 |
| RX 6750 XT | mixed precision | 8 | fp16 | 163,200 |
| RX 6750 XT | mixed precision | 32 | fp16 | 176,500 (reported) |
| MI300X | same code | 8 | bf16 | 189,800 (278,600 with hipBLASLt) |
| MI300X | same code | 64 | bf16 | 1,056,000 |
| MI300X | same code | 256 | bf16 | 1,176,000 (hipBLASLt) |
| MI300X | attention on the matrix cores | 64 | bf16 | 2,490,000 |

**118 M parameters**

| Card | Batch | Format | Bytes/s |
|---|---|---|---|
| MI300X | 64 | bf16 | 149,100 |
| MI300X, attention on the matrix cores | 64 | bf16 | 393,000 |

Why each step helped:

- **Whole batch per kernel (54x).** The first trainer sent one text at a time, and its attention gave each GPU
  thread a long serial loop. The card showed 99 % use and drew 70 W while reaching about 1 % of the card's
  theoretical peak (our estimate).
- **Mixed precision (1.44x).** Matrix products run in 16 bits; sums, norms, the loss and the master weights stay in
  32 bits. Held-out loss after 640 steps is unchanged on three seeds (largest gap 0.00005 bits per byte).
- **A bigger card needs a bigger batch.** At batch 8 the MI300X is 1.2 to 1.7 times faster than the consumer card;
  at batch 64 it is about 6 times faster than that card's best.
- **Matrix cores (2.4x on the MI300X).** On the MI300X (batch 64, bf16 products, attention still in F32) a profile
  put attention at 59 % of the time, because it did not use them. *Not reproduced*: that profile was reported, its
  output was not kept. What was measured with logs, on the RX 6750 XT and the batched trainer: attention kernels
  32 % of the step at 9.4 M, window 1024, fp16, batch 8, and 69 % at window 4096 (medium V2, fp16, batch 16). The
  share depends on the window and the card: always quote it with them.
- **The first trainer.** 1,632 bytes/s is steps 5 to 10 of a short run (5.0 s per step of 8,192 bytes). A retime the
  next day gave 1,503 to 1,523 (against that, the gain is 107x to 109x). Longer runs of the first day logged 892 to
  960 bytes/s while the card was shared with another program, so they are not a baseline.

## 6. BRASA generation speed

Writing text with a trained BRASA, one sequence, RX 6750 XT, bytes per second.

| Model | What changed | Before | After | Gain |
|---|---|---|---|---|
| 171 M | keys, values and layer states cached | 39 | 385 | 10x, same 500-byte text |
| 177 M, 256 bytes, fp16, greedy | fused step + byte picked on the GPU, measured in `main` | 596.4 | **742.0** | 1.244x, same bytes |
| 177 M, 256 bytes | same, measured before the merge | 591.7 | 746.6 | 1.26x |
| 177 M, 2,048 bytes | same, before the merge | 506.3 | 613.1 | 1.21x |
| 9.4 M | same, before the merge | 2,362 | 4,788 | 2.03x |

- **Caching.** Each new byte used to recompute the whole window; now it reads the cached state.
- **Fewer launches.** The default cached path launches 123 kernels per byte; `brasa generate --fused step
  --device-pick` launches 2 and does not copy the logits to the host. It is off by default. Every mode wrote the same
  bytes as the default path (median of repeated runs, greedy and sampled). On the 9.4 M model the gain is below the
  9,000 bytes/s we expected.

## 7. How far it has come

| What | First version | Now | Gain |
|---|---|---|---|
| Training, 9.4 M, RX 6750 XT, batch 8 (bytes/s) | 1,632 | 163,200 | 100x |
| Training, 9.4 M, MI300X, batch 64 (bytes/s) | 1,056,000 | 2,490,000 | 2.4x |
| BRASA 171 M writing text, RX 6750 XT (bytes/s) | 39 | 385 | 10x |
| BRASA 177 M writing 256 bytes, RX 6750 XT, fp16 (bytes/s) | 596.4 | 742.0 (opt-in) | 1.24x, same bytes |
| Loading Qwen3-4B Q4_K_M, RX 6750 XT (seconds; host memory) | 2.4 to 2.9 s; 1,674 MB | 0.83 to 1.0 s; 557 MB | about 2.7x; 3x less memory |
| Qwen2.5-0.5B, 16 clients, RX 6750 XT (tokens/s) | 104.8 | 1,269 (opt-in) | 12x (different jobs; 10.3x over the default path in the same job) |

**Faster loading** came from packing the matrices word by word, overlapping packing with the upload (two pinned
buffers), loading only the kernel modules the model needs, opening hipBLAS only when needed, and an opt-in disk
cache of packed matrices. Details: [LLAMACPP-LOADING-STUDY.md](LLAMACPP-LOADING-STUDY.md).

Model quality over time (error in bits per byte, exam scores) is in [BRASA.md](BRASA.md).

## 8. Known slow spots

- **Few clients.** With 2 and 4 clients IARA is slower than llama.cpp (table above), and without the rows option the
  batched path stays near 110–125 tokens/s on Qwen2.5-0.5B whatever the number of clients.
- **Load time.** llama.cpp loads Qwen3-4B in 0.62 s, IARA in 0.83 to 1.0 s; most of IARA's time is still the weight
  phase on the CPU.
- **Long context.** Generation slows more than llama.cpp's as the context grows (Qwen3-4B at 3,968 tokens of
  context: 1.23x llama.cpp, against 1.56x at the start).
- **Speculative decoding** (f32 engine) accepted 0 of 242 drafted tokens on Qwen2.5-0.5B, so it ran 3x slower than
  plain decoding there (9.3 against 29 tokens/s). Do not use it on that model.
- **MI300X serving.** Behind llama.cpp and vLLM at every load tested (section 3).
- **Profiles.** The AMD profilers that count hardware events do not support the home card, and a counter run
  coincided with a GPU hang there, so speed work at home is timed with wall clock and launch counts only. See
  [PROFILING-PLAYBOOK.md](PROFILING-PLAYBOOK.md).

## 9. The two cards

| | Radeon RX 6750 XT | Instinct MI300X |
|---|---|---|
| Kind | consumer, RDNA2 (gfx1031) | datacenter, CDNA3 (gfx942) |
| Compute units | 40 | 304 |
| Memory | 12 GB | 192 GB |
| Memory bandwidth | about 0.42 TB/s | 5.3 TB/s (vendor); about 4.0 TB/s measured by [others](https://github.com/alpharomercoma/MI300X-vs-H200) |
| Power limit in the training runs | 188 W | 750 W |
| ROCm | 7.2.1 | 7.2.4 |
| Matrix format used for training | fp16 (bf16 is emulated) | bf16 (matrix cores) |

The same source builds for both. The first 50 training steps in F32 print the same losses on both cards (5.7705,
4.7302, 3.3763, 2.6417 at steps 5, 10, 20, 50).

## 10. Method and mistakes worth knowing

- **Same job, same card state.** Engines are run back to back in one job, rounds interleaved where possible, and the
  clock samples are printed with the results.
- **Same text.** A speed-up of generation counts only if the output bytes or tokens are the same as on the default
  path; every gain above says whether they are.
- **Tune the baseline.** The first comparison of BRASA architectures reported a gain of 0.107 bits per byte. The
  baseline's learning rate had never been tuned. At its best rate, 16 times higher, the gain became 0.044. Seeds and
  extra held-out files do not catch this; a separate review did.
- **Watch the monitor.** A monitor at 200 Hz pinned the consumer card's memory clock and halved inference speed (the
  older f32 engine dropped from 143 to 70 tokens/s on Qwen2.5-0.5B).
- **Weighting the loss by "surprise"** (per window, per byte, proportional) did not help; these runs used the
  untuned learning rate and have not been repeated.

### Reproduce

Head-to-head runs against llama.cpp use `iara-versus` (see [USAGE.md](USAGE.md#head-to-head-with-llamacpp-iara-versus))
next to `llama-bench`. Server runs use `iara serve --slots N` and `llama-server -np N` with the flags given in
section 2. Batched decoding alone: `iara bench <model.gguf> --seqs 1,2,4,8,16 [--multi-attn-rows]`.

Training data for the BRASA speed and quality runs: the public Portuguese corpus `Polygl0t/gigaverbo-v2`, subset
`edu_high`.

```bash
iara brasa train --preset medium --data TEXT --val-data HELDOUT --batch-size 64 \
  --precision bf16 --lr 4.8e-3 --epochs 1 --gemm-plan plan.txt --output OUT
```
