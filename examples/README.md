# Examples

## Train a byte-level model from a config file

`train_byte_model.toml` trains a plain transformer on raw bytes with `iara train`. Any file
works as data: every byte is one token, so no tokenizer is needed.

```bash
cat part1.txt part2.txt > text.txt
iara train examples/train_byte_model.toml
iara train --resume runs/byte-model
```

Checkpoints (`step_NNNNNN.safetensors` and the optimizer state) and a copy of the config go
to `out_dir`. This trainer uses 32-bit floats only.

## BRASA and Qwen2.5

These have their own commands, with everything on the command line. See the
[README](../README.md) and `iara brasa train --help` or `iara finetune --help`.
