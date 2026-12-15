# IARA Training Examples

## Preparing a byte-level dataset

A byte-level dataset is simply raw text stored as a flat binary file of `u8` values
(one byte per position, no tokenizer needed).

```bash
# Concatenate your text sources into a single binary file
cat corpus_part1.txt corpus_part2.txt > /media/llm-data/datasets/byte_corpus.bin

# Verify: file size in bytes = number of training positions
ls -l /media/llm-data/datasets/byte_corpus.bin
```

No special encoding step is required. Every byte in the file (0-255) becomes one
input position. UTF-8 text works as-is since each byte of a multi-byte character
is a valid training target.

## Running training

```bash
# From the iara project root
iara train examples/train_byte_model.toml
```

The config file controls everything: model architecture, optimizer, data paths,
and hardware target. See `train_byte_model.toml` for a 40M-parameter byte model
and `train_qwen_finetune.toml` for fine-tuning Qwen2.5-1.5B.

## Monitoring training

Training writes metrics to `<output_dir>/metrics.jsonl` every `log_every_steps`
steps. Each line is a JSON object:

```json
{"step": 100, "loss": 4.312, "lr": 3.0e-05, "tokens_per_sec": 48200, "grad_norm": 0.87, "wall_secs": 142.5}
```

Fields:
- `step` — global training step
- `loss` — cross-entropy loss (nats for byte models, lower is better)
- `lr` — current learning rate
- `tokens_per_sec` — throughput (bytes/sec for byte models)
- `grad_norm` — gradient L2 norm (before clipping)
- `wall_secs` — elapsed wall time since start

## Resuming from a checkpoint

Checkpoints are saved every `checkpoint_every_steps` steps inside `output_dir`:

```
/media/llm-data/universe-runs/iara-train/
  checkpoint-5000/
  checkpoint-10000/
  metrics.jsonl
```

To resume:

```bash
iara train --resume /media/llm-data/universe-runs/iara-train/checkpoint-10000
```

This restores model weights, optimizer state, learning rate schedule position,
and the random seed state. Training continues from the saved step.

## Hardware requirements

| Config                  | GPU VRAM    | ROCm   | Notes                              |
|-------------------------|-------------|--------|------------------------------------|
| `train_byte_model.toml` | 8 GB+      | 6.0+   | 40M params, fits RX 6750 XT       |
| `train_qwen_finetune.toml` | 12 GB+ | 6.0+   | 1.5B params, needs grad checkpoint |

Environment variables for AMD GPUs:

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0   # Required for RX 6750 XT (gfx1031 -> gfx1030)
export ROCR_VISIBLE_DEVICES=0             # Select GPU index
```
