# IARA — Architecture & Roadmap

> Master document for the IARA engine.
> Updated: 2026-12-14. Maintained every session.

---

## 1. Vision

**IARA = Independent Acceleration — Rust Architected.**

A Rust + HIP native training/inference engine that saturates AMD GPUs at 95%+.
No PyTorch, no CUDA, no wrappers. Hand-written kernels per architecture.

**Differentiator:** While PyTorch+ROCm translates CUDA, and Burn generates
cross-platform JIT kernels, IARA writes HIP kernels tuned per AMD architecture
(RDNA vs CDNA), uses HSA direct dispatch, and runs entirely in Rust.

---

## 2. Hardware Targets

| Target | Arch | Wave | Matrix Unit | Memory | Use Case |
|--------|------|------|-------------|--------|----------|
| RX 6750 XT | gfx1030 (RDNA2) | 32 | — (no WMMA) | 12 GB GDDR6, about 420 GB/s | Local dev, small models |
| RX 7900 XTX | gfx1100 (RDNA3) | 32 | WMMA (FP16/BF16/INT8) | 24 GB GDDR6X, 960 GB/s | Prosumer training |
| MI300X | gfx942 (CDNA3) | 64 | MFMA (BF16/FP8/INT8) | 192 GB HBM3, 5.3 TB/s | Datacenter |
| MI355X | gfx950 (CDNA4) | 64 | MFMA (FP4/FP8/BF16) | 288 GB HBM3e, 8 TB/s | Next-gen datacenter |

**Key principle:** Wave size, matrix intrinsics, and memory strategy differ per
arch family. Kernels are parametrized at compile time, never hardcoded.

---

## 3. Crate Architecture (10 crates)

```
                    ┌──────────┐
                    │ iara-cli │  CLI: train, serve, bench, info
                    └────┬─────┘
                 ┌───────┼───────┐
           ┌─────┴──┐  ┌┴──────┐│
           │  train  │  │ serve ││  Training loop, HTTP server
           └────┬────┘  └──┬───┘│
        ┌───────┼──────────┼────┘
   ┌────┴──┐ ┌─┴────┐ ┌───┴──┐ ┌──────┐
   │  nn   │ │optim │ │ data │ │ ckpt │  Layers, optimizer, data, checkpoints
   └───┬───┘ └──┬───┘ └──┬───┘ └──┬───┘
       └────────┼────────┼────────┘
            ┌───┴────┐
            │ tensor │  GPU tensors, bf16/f32, autograd
            └───┬────┘
       ┌────────┼────────┐
   ┌───┴────┐ ┌┴───────┐│
   │  hip   │ │kernels ││  HIP FFI (dlopen), compiled .hip → .hsaco
   └────────┘ └────────┘│
                        │
                   ┌────┴───┐
                   │ libc   │  Only external dependency
                   └────────┘
```

**Rules:**
- `iara-hip` is the ONLY crate that touches HIP runtime
- No external crates except `libc`
- Dependency chain flows one way (no cycles)
- dlopen: compiles and tests WITHOUT ROCm installed

---

## 4. Current State (v0.1 — 2026-12-14)

### What exists and works

| Crate | Lines | Tests | Key Feature |
|-------|-------|-------|-------------|
| iara-hip | ~1,900 | 3 | dlopen HIP/BLAS/Solver, RAII, streams, graphs |
| iara-kernels | 1,082 HIP | — | 56 kernels in 9 HSACO modules |
| iara-tensor | ~400 | 13 | Tensor with device memory, bf16/f32 |
| iara-nn | 1,875 | 11 | Transformer, Attention, MLP, SwiGLU, norms + f64 reference oracle |
| iara-optim | ~500 | 8 | AdamW, grad clipping, LR schedules (cosine, linear, constant) |
| iara-data | ~500 | 16 | mmap dataset, DataLoader with shuffle, ByteTokenizer |
| iara-ckpt | ~800 | 31 | Safetensors reader/writer, optimizer state, FNV-1a hash |
| iara-train | ~1,400 | 18 | TOML config, Trainer loop, metrics, deterministic init |
| iara-serve | ~1,400 | 38 | HTTP/1.1 server, sampling (temp/top-k/top-p), OpenAI-compat API |
| iara-cli | ~700 | 0 | `iara train/serve/bench/info/check/version` |
| **Total** | **~10,500 Rust + 1,082 HIP** | **138** | |

### What's been code-reviewed and fixed

- **data+ckpt:** assert→Result, overflow checked_mul, alignment fix
- **hip+kernels:** memory leak in qr_f32, bf16 NaN preservation
- **nn+optim:** norm weight=ones, zero_grad mutability

### Reference material studied

| Source | Location | Key Takeaways |
|--------|----------|---------------|
| hipfire | reference clone, not in this repository | dlopen pattern (adopted), HSA dispatch, per-arch tables, PeaceMaker |
| Burn | reference clone, not in this repository | async checkpoint, cautious weight decay, gradient checkpointing, autotuning |

---

## 5. GPU Optimization Roadmap

Three tiers: Foundation → Competitive → Scale.

### Tier 1 — Foundation (saturate the silicon)

Without these, the GPU idles waiting for the CPU or reads memory 4× slower than it could.

| # | Feature | What It Does | Crate | Est. Lines | Priority |
|---|---------|-------------|-------|-----------|----------|
| T1.1 | **VramPool** (arena allocator) | Single hipMalloc at boot, zero-cost slice allocation at runtime. No hipMalloc/hipFree in hot loop. | iara-hip | ~300 | **NOW** |
| T1.2 | **Vectorized 128-bit loads** | `float4` / `uint4` in all element-wise, norm, adam kernels. 4× fewer address instructions, saturates HBM bandwidth. | iara-kernels | ~200 delta | **NOW** |
| T1.3 | **GEMM with matrix intrinsics** | WMMA (`__builtin_amdgcn_wmma_*`) for RDNA3+, MFMA (`__builtin_amdgcn_mfma_*`) for CDNA. Abstraction layer picks at compile time. | iara-kernels | ~800 | **NOW** |
| T1.4 | **LDS swizzling** | `col ^ (row & 7)` in GEMM/attention LDS access. Zeroes bank conflicts (32 banks × 4B). | iara-kernels | ~50 delta | **NOW** |
| T1.5 | **`__launch_bounds__`** | Control VGPR budget on all heavy kernels. Prevents occupancy collapse from register spilling. | iara-kernels | ~20 delta | **NOW** |

### Tier 2 — Competitive Advantage

These make IARA faster than generic PyTorch+ROCm for real workloads.

| # | Feature | What It Does | Crate |
|---|---------|-------------|-------|
| T2.1 | **FlashAttention** (fused) | QKV→scores→online softmax→output all in LDS/regs. No intermediate VRAM writes. Forward + backward. | iara-kernels |
| T2.2 | **Fused AdamW** | Single kernel: reads grad+weight+m+v, writes all updated. 1 memory pass instead of 5. | iara-kernels |
| T2.3 | **Multi-stream overlap** | 3 streams (compute, transfer, comm) with hipEvent synchronization. Overlap DMA with compute. | iara-hip, iara-train |
| T2.4 | **Activation checkpointing** | Recompute norms/activations in backward instead of saving. ~60% VRAM savings. | iara-train |
| T2.5 | **LDS double buffering** | While MFMA processes block K, async-load block K+1 from VRAM to LDS. Hides 100% memory latency. | iara-kernels |
| T2.6 | **HIP Graphs for training** | Capture full forward+backward+optimizer as graph. Single `hipGraphLaunch` per step. Eliminates CPU dispatch overhead. | iara-train |

### Tier 3 — Scale & Polish

| # | Feature | What It Does | Crate |
|---|---------|-------------|-------|
| T3.1 | **hiprtc JIT compilation** | Inject model dimensions as compile-time constants. No branches in inner loops. Cache compiled .hsaco per model+arch. | iara-hip |
| T3.2 | **Autotuning framework** | Vary BLOCK_M/N/K, benchmark each, store best per GPU. Micro-benchmark on first run. | iara-kernels |
| T3.3 | **On-the-fly dequantization** | INT4/FP8 → BF16 in registers via `__builtin_amdgcn_ubfe`. Never materialize full tensor. | iara-kernels |
| T3.4 | **PagedAttention** | KV cache in fixed blocks (16/32 tokens). Eliminates VRAM fragmentation for multi-stream serving. | iara-serve |
| T3.5 | **Multi-GPU / RCCL** | AllReduce overlapped with backward. P2P over Infinity Fabric/XGMI. | iara-hip |
| T3.6 | **rocprofv3 integration** | Hardware counters: SQ_WAVES (occupancy), TCC (bandwidth), LDS conflicts. Validate kernel quality. | iara-hip |

---

## 6. Precision Strategy (FP8/FP4/BF16)

### Training precision per hardware

| GPU | Forward | Backward | Master Weights | Optimizer | MFMA TFLOPS |
|-----|---------|----------|---------------|-----------|-------------|
| RX 6750 XT (RDNA2) | BF16 | BF16 | FP32 | FP32 | — (no matrix cores) |
| MI300X (CDNA3) | **FP8 E4M3** | **FP8 E5M2** | FP32 | FP32 | **1,300** |
| MI355X (CDNA4) | **FP4** | FP8 E5M2 | FP32 | FP32 | **~2,600** |

### Why FP8 for training

- MI300X peak: FP8 2,615 TFLOPS, BF16 1,307 TFLOPS; about 620 TFLOPS is reached in BF16 products in practice
- Activations in FP8 = half the VRAM of BF16
- FP8 E4M3 (forward): 4-bit exponent, 3-bit mantissa — good dynamic range
- FP8 E5M2 (backward): 5-bit exponent, 2-bit mantissa — better for gradients
- Master weights stay FP32 for stable optimizer updates
- Dynamic loss scaling required to avoid gradient underflow

### Memory per param by precision

| Precision | Weights | Grads | Master | Optim m+v | Total/param |
|-----------|---------|-------|--------|-----------|-------------|
| FP32 | 4B | 4B | — | 8B | 16B |
| BF16 | 2B | 2B | 4B | 8B | 16B |
| **FP8** | **1B** | **1B** | **4B** | **8B** | **14B** |
| **FP4** | **0.5B** | **1B** | **4B** | **8B** | **13.5B** |

### What IARA needs for FP8

1. `DType::FP8E4M3` and `DType::FP8E5M2` in iara-tensor
2. FP8 cast kernels: f32↔fp8, bf16↔fp8 in elementwise.hip
3. MFMA FP8 intrinsics in gemm_matcore.hip
4. Dynamic loss scaler in iara-train (auto-scale gradients)
5. FP8 tensors in safetensors checkpoint format

### Training targets with FP8 on MI300X (192 GB)

| Model | Params | Fixed VRAM | Free for batch | Fits? |
|-------|--------|-----------|---------------|-------|
| 40M byte | 40M | 0.6 GB | 191 GB | ✅✅ |
| 1B byte | 1B | 14 GB | 178 GB | ✅✅ |
| 3B byte | 3B | 42 GB | 150 GB | ✅✅ |
| 7B byte | 7B | 98 GB | 94 GB | ✅ |
| 13B byte | 13B | 182 GB | 10 GB | ⚠️ needs act.ckpt |

---

## 7. Two Regimes: Training vs Inference

The GPU bottleneck is fundamentally different:

### Training (compute-bound)
- Bottleneck: matrix multiply throughput (TFLOPS)
- Strategy: maximize MFMA/WMMA utilization, large batch sizes
- Key kernels: GEMM, FlashAttention backward, fused AdamW
- Precision: BF16 compute, FP32 master weights
- Memory: activation checkpointing to fit larger batches

### Inference (memory-bound)
- Bottleneck: memory bandwidth (GB/s) for weight loading
- Strategy: fuse everything, never write intermediates to VRAM
- Key kernels: fused attention+norm+MLP mega-kernels
- Precision: FP8/INT4 weights → dequant on-the-fly in registers
- Memory: PagedAttention for KV cache, speculative decoding

---

## 7. AMD vs NVIDIA — Where IARA Wins

| Aspect | PyTorch+ROCm | Burn | IARA |
|--------|-------------|------|------|
| Kernel origin | CUDA→hipify translation | CubeCL JIT (cross-platform) | Hand-written HIP per arch |
| Matrix intrinsics | Via rocBLAS (generic) | Via CubeCL emit | Direct WMMA/MFMA calls |
| Dispatch overhead | Python→C++→driver | Rust→driver | Rust→dlopen→driver / HSA direct |
| Wave size handling | Framework handles it | CubeCL handles it | Per-kernel compile-time constant |
| Build portability | Needs ROCm to build | Needs ROCm to build | dlopen: builds ANYWHERE |
| Custom ops | Write C++ extension | Write CubeCL kernel | Write HIP kernel directly |
| Training support | Full | Full | In progress (kernels ready) |

---

## 8. Compilation Pipeline

```
                      ┌─────────────────────────┐
                      │   build_common.rs        │
                      │   IARA_GPU_ARCH=gfx942   │
                      │   → -DWAVE=64            │
                      │   → --offload-arch=gfx942│
                      └──────────┬──────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                   ▼
     ┌────────────────┐ ┌───────────────┐  ┌────────────────┐
     │ AOT (build.rs) │ │ JIT (hiprtc)  │  │ Autotuner      │
     │ hipcc → .hsaco │ │ Runtime comp  │  │ Bench variants  │
     │ include_bytes! │ │ Cache on disk │  │ Store best JSON │
     └────────────────┘ └───────────────┘  └────────────────┘
              │                  │                   │
              └──────────────────┼──────────────────┘
                                 ▼
                      ┌─────────────────────────┐
                      │  hipModuleLoadData()     │
                      │  hipModuleGetFunction()  │
                      │  hipModuleLaunchKernel() │
                      └─────────────────────────┘
```

Currently: AOT only. JIT and Autotuner are Tier 3.

---

## 9. Memory Architecture

```
Boot time:
  ┌─────────────────────────────────────────────────┐
  │ hipMalloc( 90% of free VRAM )  → VramPool       │
  │                                                  │
  │  ┌──────┬──────┬──────┬──────┬────────┬───────┐ │
  │  │Params│Grads │ M/V  │Activ.│KV Cache│Scratch│ │
  │  │(pin) │(pin) │(pin) │(ring)│(paged) │(temp) │ │
  │  └──────┴──────┴──────┴──────┴────────┴───────┘ │
  └─────────────────────────────────────────────────┘

Runtime: zero hipMalloc/hipFree. All allocations are offset slices.
```

Pinned regions: model weights, gradients, optimizer state (lifetime = training run).
Ring buffer: activations for forward/backward (reused every step).
Paged: KV cache blocks for inference serving.
Scratch: temporary buffers for reductions, workspace.

---

## 10. Kernel Design Rules

1. **Never hardcode wave size.** Use `WAVE` macro from build system.
2. **128-bit vectorized loads.** `float4` / `uint4` for all data movement.
3. **LDS swizzling.** `col ^ (row & 7)` to avoid bank conflicts.
4. **`__launch_bounds__`** on every kernel >100 lines.
5. **Deterministic reductions.** Block-level shared memory, no atomics.
6. **One kernel, one memory pass.** Fuse operations that share data.
7. **Matrix intrinsics via arch.** WMMA for RDNA3+, MFMA for CDNA, scalar fallback for RDNA2.
8. **BF16 on device, FP32 on host.** FP16 matrix inputs with FP32 sums and dynamic loss scaling are used on RDNA2, where BF16 is emulated.

---

## 11. Good News & Achievements

| Date | Achievement |
|------|-------------|
| 2026-12-14 | 10 crates, 138 tests, 56 kernels, 10k+ lines Rust — built in one session |
| 2026-12-14 | dlopen: IARA compiles and tests on any Linux without ROCm |
| 2026-12-14 | 3 independent code reviews completed, 8 bugs found and fixed |
| 2026-12-14 | hipfire and Burn reference maps — know what exists, know our edge |
| 2026-12-14 | TOML config parser, HTTP server, sampling — all pure Rust, zero deps |
| 2026-12-14 | f64 CPU reference oracle for gradient correctness testing |
| 2026-12-14 | Safetensors read/write compatible with HuggingFace ecosystem |

---

## 12. Known Gaps & Decisions Pending

| Gap | Impact | Decision Needed |
|-----|--------|----------------|
| Duplicate `Param` type (nn vs optim) | Will collide when wiring | Unify into one `Param` in iara-nn |
| No GQA (Grouped Query Attention) | Can't run Llama/Qwen efficiently | Add to iara-nn attention |
| No RoPE in kernels | Positional encoding is placeholder | Add to attention.hip |
| RDNA2 has no WMMA | gfx1030 can't use matrix intrinsics | Scalar GEMM fallback (already works) |
| JSON parser lacks surrogate pairs | Edge case for HF model metadata | Low priority |
| Missing dtypes in safetensors (I32/I64) | Some HF models won't load | Medium priority |

---

## 13. Disk & Storage

No data in the repository and no machine-specific path in the source. Programs take folders as
options; tests read them from the environment.

---

## 14. Build & Test

```bash
# Build (local GPU)
cargo build --release

# Build (MI300X)
IARA_GPU_ARCH=gfx942 cargo build --release

# Test (no GPU needed — dlopen)
cargo test

# Test on the GPU (one test at a time). Tests that need a text or a model say which variable to set.
IARA_TEST_TEXT=text.txt cargo test --release -p iara-brasa --features gpu-tests -- --test-threads=1

# Single crate
cargo test -p iara-nn
```

---

## 15. Repository

- GitHub: https://github.com/leonardoosouza1/IARA
- License: MIT OR Apache-2.0
- Language: Rust (edition 2024) + HIP C++
- External deps: libc only
