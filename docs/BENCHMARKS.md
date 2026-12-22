# Benchmarks

Status: **in progress**, started 2026-12-16. Rows marked *pending* are not results.
Every number below was read from a run log unless the row says "reported", which means
it was measured but not yet checked a second time against the log.

## The two cards

| | Radeon RX 6750 XT | Instinct MI300X |
|---|---|---|
| Kind | consumer, RDNA2 (gfx1031) | datacenter, CDNA3 (gfx942) |
| Compute units | 40 | 304 |
| Memory | 12 GB | 192 GB |
| Memory bandwidth | about 0.42 TB/s | 5.3 TB/s (vendor); about 4.0 TB/s measured by [others](https://github.com/alpharomercoma/MI300X-vs-H200) |
| Power limit in these runs | 188 W | 750 W |
| ROCm | 7.2.1 | 7.2.4 |
| Matrix format used for training | fp16 (bf16 is emulated) | bf16 (matrix cores) |

The same source builds for both. The first 50 training steps in F32 print the same
losses on both cards (5.7705, 4.7302, 3.3763, 2.6417 at steps 5, 10, 20, 50).

## Training speed

BRASA, a byte-level transformer. Bytes of text per second.

### 9.4 M parameters

| Card | Version | Batch | Format | Bytes/s |
|---|---|---|---|---|
| RX 6750 XT | first trainer, one sample at a time | 8 | F32 | 1,632 (steps 5-10 of a short run; see below) |
| RX 6750 XT | whole batch per kernel | 8 | F32 | 88,700 |
| RX 6750 XT | split matrix products, fused kernels | 8 | F32 | 113,400 |
| RX 6750 XT | mixed precision | 8 | fp16 | 163,200 |
| RX 6750 XT | mixed precision | 32 | fp16 | 176,500 (reported) |
| MI300X | same code | 8 | bf16 | 189,800 (278,600 with hipBLASLt) |
| MI300X | same code | 64 | bf16 | 1,056,000 |
| MI300X | same code | 256 | bf16 | 1,176,000 (hipBLASLt) |
| MI300X | attention on the matrix cores | 64 | bf16 | 2,490,000 |

Why each step helped:

- **Whole batch per kernel (54x).** The first trainer sent one text at a time, and its
  attention gave each GPU thread a long serial loop. The card showed 99 % use and drew 70 W
  while reaching about 1 % of the card's theoretical peak (our estimate).
- **Mixed precision (1.44x).** Matrix products run in 16 bits; sums, norms, the loss and the
  master weights stay in 32 bits. Held-out loss after 640 steps is unchanged on three seeds
  (largest gap 0.00005 bits per byte).
- **A bigger card needs a bigger batch.** At batch 8 the MI300X is 1.2 to 1.7 times faster than
  the consumer card; at batch 64 it is about 6 times faster than that card's best.
- **Matrix cores.** On the MI300X (batch 64, bf16 products, attention still in F32) a profile put attention at 59 % of
  the time, because it did not use them. *Not reproduced*: that profile was reported, its output was not kept. What
  was measured with logs, on the RX 6750 XT and the batched trainer: attention kernels 32 % of the step at 9.4 M,
  window 1024, fp16, batch 8, and 69 % at window 4096 (medium V2, fp16, batch 16). The share depends on the window and
  the card: always quote it with them.
- **The first trainer.** 1,632 bytes/s is steps 5 to 10 of a short run (5.0 s per step of 8,192 bytes). A retime
  the next day gave 1,503 to 1,523; longer runs of the first day logged 892 to 960 bytes/s while the card was
  shared with another program, so they are not a baseline.

### 118 M parameters

| Card | Batch | Format | Bytes/s |
|---|---|---|---|
| MI300X | 64 | bf16 | 149,100 |
| MI300X, attention on the matrix cores | 64 | bf16 | 393,000 |

## What the model learns

Held-out loss in bits per byte (bpb), lower is better. `bzip2 -9` reaches 2.40 on the same file.

### More text, same model (9.4 M parameters, seed 1)

| Text | Card | Time | Held-out bpb |
|---|---|---|---|
| 52 MB | RX 6750 XT | about 8 min | 1.890 |
| 953 MB | MI300X | 15 min | **1.532** |

Batch size (8 against 64) and number of steps also differ between the two rows.

### Better architecture, same text (52 MB, three seeds, each arm at the best learning rate tried)

| Model | Parameters | Seed 1 | Seed 2 | Seed 3 | Mean gain |
|---|---|---|---|---|---|
| Baseline transformer | 9.4 M | 1.890 | 1.898 | 1.884 | |
| Same trained size, wider MLP | 12.6 M | 1.881 | 1.891 | 1.883 | 0.006 |
| Liquid layers + word-address dictionary | 12.6 M | **1.841** | **1.858** | **1.842** | 0.044 |

The wider MLP was best at the highest rate tried (4.8e-3), so its tuning is not closed.

On a second held-out file of 4 MB, scored in a separate review (done with AI agents), the mean gain is 0.057 (0.051 against the
equal-size model), in 16 of 16 pieces for every seed.
At seed 1, liquid layers alone give 0.038 with exactly the baseline's parameter count, so they
carry most of the gain. The dictionary also keeps a 403 MB table of counts.

*Liquid layers* replace attention in half of the blocks with a gated running summary, a close
relative of published hybrid models (Griffin, Jamba). The *dictionary* looks up what usually
follows an address made of the previous words, a relative of hashed n-gram embeddings.

### Does the gain survive more text?

On 52 MB the gap shrinks during training (about 0.20 at step 1,000, 0.044 at the end), so a longer run was needed.
Same 9.4 M parameters, 953 MB of text, batch 64, learning rate 4.8e-3, one seed, first held-out file:

| Step | Baseline | Liquid layers | Difference |
|---|---|---|---|
| 1,000 | 1.948 | 1.888 | -0.060 |
| 4,000 | 1.742 | 1.688 | -0.054 |
| 8,000 | 1.622 | 1.587 | -0.035 |
| 12,000 | 1.546 | 1.516 | -0.030 |
| 14,524 (end) | 1.532 | **1.501** | **-0.032** |

The gain levels off near 0.03 from step 6,000 on. *Pending:* other learning rates at this batch size, more seeds,
the second held-out file, and the version with the dictionary.

### Larger model

First held-out file, one run each. 10 % of the 171 M model's text is repeated passages.

| Parameters | Text read | Held-out bpb |
|---|---|---|
| 118 M | 953 MB | 1.443 |
| 171 M | 1.8 GB (paused at step 27,250 of 304,493) | 1.394 |

## Inference

Qwen3-4B, Q4_K_M, same GGUF file, RX 6750 XT, five alternating rounds. llama.cpp build 8746 with
flash attention on. Conditions in [INFERENCE.md](INFERENCE.md).

| Tokens/s | llama.cpp | IARA | Ratio |
|---|---|---|---|
| Generate 100 tokens | 91.3 | **137.7** | 1.51x |
| Read 512 tokens | 1,497 | **1,975** | 1.32x |
| Read 2,048 tokens | 1,455 | **1,613** | 1.11x |

On the MI300X, IARA is slower than llama.cpp with the same file, and far slower than vLLM with many users. The
tables for serving and for training against PyTorch are in the [README](../README.md#performance-against-other-engines).

## Mistakes worth knowing

- The first comparison of architectures reported a gain of 0.107 bpb. The baseline's learning rate
  had never been tuned. At its best rate, 16 times higher, the gain became 0.044. Seeds and extra
  held-out files do not catch this; a separate review, done with AI agents, did.
- A monitor at 200 Hz pinned the consumer card's memory clock and halved inference speed.
- Weighting the loss by "surprise" (per window, per byte, proportional) did not help; these runs used the
  untuned learning rate and have not been repeated.

## Reproduce

Data: the public Portuguese corpus `Polygl0t/gigaverbo-v2`, subset `edu_high`. The exact flags of
each run are in the first lines of its log.

```bash
iara brasa train --preset medium --data TEXT --val-data HELDOUT --batch-size 64 \
  --precision bf16 --lr 4.8e-3 --epochs 1 --gemm-plan plan.txt --output OUT
```
