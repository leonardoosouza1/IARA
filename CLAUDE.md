# IARA — CLAUDE.md

**Independent Acceleration — Rust Architected.**
Native Rust + HIP training/inference engine for AMD GPUs. No PyTorch, no CUDA, no wrappers.

Repository: https://github.com/leonardoosouza1/IARA
License: MIT OR Apache-2.0

## Architecture (10 crates)

Dependency chain (bottom to top):

```
iara-hip          HIP FFI: device, memory, streams, kernel launch, hipBLAS, hipSOLVER
  └─ iara-kernels Compiled .hip kernels (embedded HSACO). GEMM, attention, norms, adam, MoE
  └─ iara-tensor  GPU tensors (bf16/f32), basic ops, autograd tape
       └─ iara-nn       Layers: Linear, LayerNorm, RMSNorm, Attention, MLP, SwiGLU, MoE, Transformer
       └─ iara-optim    AdamW, gradient clipping, mixed-precision scaler
       └─ iara-data     Data loading, tokenization, batching to VRAM
       └─ iara-ckpt     Checkpoint I/O (safetensors compatible)
            └─ iara-train  Training loop, gradient accumulation, warmup, logging
            └─ iara-serve  HTTP inference server
            └─ iara-cli    CLI: `iara train`, `iara serve`, `iara bench`
```

`iara-hip` is the ONLY crate that calls the HIP runtime. Everything else goes through `iara-tensor` or higher.

## Building

```bash
# Local dev (RX 6750 XT, gfx1030 — default)
cargo build --release

# MI300X datacenter target
IARA_GPU_ARCH=gfx942 cargo build --release

# Check without GPU (type checking only)
cargo check
```

Requirements: Rust 1.85+ (edition 2024), ROCm 6.x+ (hipcc, hipBLAS), AMD GPU.

## GPU targeting

Controlled by environment variables consumed by `build_common.rs`:

| Variable | Default | Purpose |
|---|---|---|
| `IARA_GPU_ARCH` | `gfx1030` | Target GPU arch (gfx1030=RDNA2, gfx942=CDNA3/MI300X) |
| `IARA_WAVE` | `native` | Wave size: `32`, `64`, or `native` (auto from arch) |
| `ROCM_PATH` | `/opt/rocm` | ROCm install root (auto-detects `/opt/rocm-7.2.1`) |
| `HIPCC` | `$ROCM_PATH/bin/hipcc` | HIP compiler path |
| `IARA_HIPCC_EXTRA` | (none) | Additional hipcc flags |

Each crate with a `build.rs` pulls in the shared logic via `include!("../../build_common.rs")`.

Local dev machine: RX 6750 XT (12 GB GDDR6, gfx1031 running as gfx1030 via `HSA_OVERRIDE_GFX_VERSION=10.3.0`), wave32 native.

## Kernel conventions

All HIP kernels live in `kernels/*.hip` and include `kernels/common.h`.

- **WAVE macro**: The build system passes `-DWAVE=32` or `-DWAVE=64`. Use `WAVE` for all wave-level operations. Never hardcode 32 or 64 in kernel code.
- **Wave-aware reductions**: Use `wave_sum_f32`, `wave_max_f32`, `block_sum_f32`, `block_max_f32` from `common.h`. These are correct for both wave sizes.
- **Grid-stride loops**: Use the `GS_LOOP(i, n)` macro for element-wise kernels.
- **Deterministic reductions**: Block reductions use shared memory with deterministic ordering. No atomics for final reductions unless explicitly needed.
- **Embedding**: Kernels are compiled to HSACO code objects by `build.rs` and embedded in the binary via `include_bytes!`. No external files at runtime.

## Code conventions

- **Rust edition 2024** — `unsafe` blocks must be explicit even inside `unsafe fn`.
- **No external crates** except `libc`. The engine is self-contained. Do not add dependencies without discussion.
- **English only** — all code, comments, variable names, error messages, and log output.
- **Doc comments** — all public types and functions need at least a one-line `///` doc comment.
- **bf16 on device, f32 on host.** Conversion: `f32::from_bits((bf16_bits as u32) << 16)`.
- **No Python.** Everything is Rust, from data loading to gradient update.

## Testing

```bash
# CPU-side unit tests (no GPU needed)
cargo test

# GPU tests require ROCm + AMD GPU physically present
cargo test --features gpu-tests
```

- Never mock GPU operations. GPU tests run on real hardware or they don't run.
- `iara-nn` has a `reference` module (CPU f64 oracle) for gradient correctness tests.

## Storage

Checkpoints, runs, corpora and models do not belong in the repository, and no path of one machine
belongs in the source: programs take folders as options, tests read them from the environment
(`IARA_TEST_TEXT`, `IARA_QWEN_DIR`, `IARA_GGUF`, ...). Heavy data goes to the disk the owner of
the machine sets aside for it, never to `/tmp`.

## Contributing

- PRs welcome. Each crate is independent — you can work on `iara-kernels` without touching `iara-nn`.
- Keep the crate dependency chain clean. No circular dependencies.
- One concern per crate. If a change doesn't fit an existing crate, propose a new one.

## GPU Architecture Rules (MANDATORY for all agents)

The training/inference hot loop MUST NOT touch the CPU. CPU loads data and orchestrates; once data is in VRAM, everything runs on GPU until end of step. The only D2H allowed in the hot loop is 1 loss scalar (4 bytes) per step.

**The 7 sins (all were real bugs in this project):**

1. **hipMalloc/hipFree in hot loop** — ~100-200μs each + implicit GPU sync. Pre-allocate once, reuse with lazy grow pattern (`if new_size > cap { realloc }`).
2. **D2H in forward/backward** — Each `copy_d2h` forces sync. Accumulate on GPU with `axpy_f32`, read ONCE at end of step.
3. **CPU loop over GPU params** — Each iteration dispatches 1+ kernels sequentially. Fuse into single kernel when possible.
4. **Separate kernels sharing data** — ~5-10μs launch overhead on AMD + data re-read. Fuse: `norm+save` → `fused_rmsnorm_residual`, `add+norm+save` → `fused_residual_add_rmsnorm`, etc.
5. **Training-only work in inference path** — Don't save activations (residual, gate_pre_act) during inference. Separate paths.
6. **Heap allocation in hot loop** — `Vec::new()`/`Vec::with_capacity()` per step. Pre-allocate buffer in struct, reuse.
7. **Byte-by-byte data copy** — Use `copy_from_slice` / `extend_from_slice`, not `push` in a loop.

**Diagnosis:** CPU >50% in htop during training = CPU bottleneck. GPU utilization low in `rocm-smi` = launch overhead or syncs. Throughput drops with batch size = D2H proportional to batch.

## What NOT to do

- **Never hardcode wave size** (32 or 64) in kernels. Use `WAVE` from the build system.
- **Never add external crates** without discussion. The engine must stay self-contained.
- **Never use Python.** This is a Rust-only project.
- **Never mock GPU tests.** Real hardware or skip the test.
- **Never write heavy data to `/tmp`**, and never hardcode a path of your machine.
- **Never introduce circular crate dependencies.** The chain flows one way: hip -> kernels/tensor -> nn/optim/data/ckpt -> train/serve/cli.
- **Never allocate memory (GPU or heap) in the training/inference hot loop.** Pre-allocate everything.
- **Never copy data D2H mid-forward.** Accumulate on GPU, read once at the end.
