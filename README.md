# IARA

**Independent Acceleration — Rust Architected.**

A native Rust + HIP engine for GPU training and inference. Built from scratch for AMD GPUs. No PyTorch. No CUDA. No wrappers.

> 🇧🇷 Named after [Iara](https://en.wikipedia.org/wiki/Iara), the enchanting siren of Brazilian mythology.

## What is IARA?

IARA is a GPU compute engine written entirely in Rust with hand-written HIP kernels. It targets AMD GPUs natively — from consumer cards (RDNA2+) to datacenter accelerators (MI300X, 192 GB HBM3).

There is no Rust-based training engine for AMD GPUs. IARA fills that gap.

### Goals

- **Train and serve transformer models** on AMD hardware with native performance
- **bf16 mixed precision** leveraging AMD's matrix cores (1300+ TFLOPS on MI300X)
- **Clean, modular architecture** — each crate does one thing well
- **Zero Python dependency** — pure Rust from data loading to gradient update
- **Portable** — same codebase compiles for RDNA2 (gfx1030) and CDNA3 (gfx942)

## Architecture

```
iara/
├── crates/
│   ├── iara-hip/        # HIP FFI: device management, memory, kernel launch
│   ├── iara-kernels/    # Hand-written HIP kernels (GEMM, attention, norms, adam)
│   ├── iara-tensor/     # GPU tensors (bf16/f32), basic operations
│   ├── iara-nn/         # Layers: Linear, LayerNorm, Attention, MoE, Embedding
│   ├── iara-optim/      # AdamW, gradient clipping, mixed precision scaler
│   ├── iara-data/       # Data loading, tokenization, batching to VRAM
│   ├── iara-ckpt/       # Checkpoint I/O (safetensors compatible)
│   ├── iara-train/      # Training loop, gradient accumulation, warmup, logging
│   ├── iara-serve/      # HTTP inference server
│   └── iara-cli/        # `iara train`, `iara serve`, `iara bench`
└── kernels/             # HIP kernel source files (.hip)
```

## Hardware

| Target | GPU | Wave size | Status |
|--------|-----|-----------|--------|
| gfx1030 | RX 6750 XT (12 GB GDDR6) | wave32 | Development |
| gfx942 | MI300X (192 GB HBM3) | wave64 | Primary target |

The build system auto-detects the target via `IARA_GPU_ARCH` and sets wave size, compiler flags, and kernel compilation accordingly.

## Building

```bash
# For local AMD GPU (default: gfx1030)
cargo build --release

# For MI300X
IARA_GPU_ARCH=gfx942 cargo build --release
```

### Requirements

- Rust 1.85+ (edition 2024)
- ROCm 6.x+ (hipcc, hipBLAS)
- AMD GPU with ROCm support

## Roadmap

- [x] Portable build system (gfx1030 ↔ gfx942, wave32 ↔ wave64)
- [ ] v0.1 — bf16 training loop, hipBLAS GEMM, transformer forward+backward, checkpoint
- [ ] v0.2 — FlashAttention in HIP, Mixture of Experts (MoE)
- [ ] v0.3 — Inference server, multi-GPU (RCCL)

## Contributing

Contributions are welcome. Each crate is independent — you can work on `iara-kernels` without touching `iara-nn`.

## License

Dual-licensed under [MIT](LICENSE-MIT) and [Apache 2.0](LICENSE-APACHE).
