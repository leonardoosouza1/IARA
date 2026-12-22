# Install

How to build IARA, run it on a supported card, and check that it works. Commands to use it afterwards:
[USAGE.md](USAGE.md).

## Requirements

| | Needed |
|---|---|
| System | Linux |
| GPU | An AMD GPU supported by ROCm. Tried: Radeon RX 6750 XT (RDNA2) and Instinct MI300X (CDNA3). Other cards have not been tried. |
| ROCm | `hipcc` (kernels are compiled at build time) and the HIP runtime with hipBLAS. Used here: ROCm 7.2.1 (RX 6750 XT) and 7.2.4 (MI300X). hipSOLVER is loaded only by the parts that use it. |
| Rust | 1.85 or newer (edition 2024) |
| Crates | none to download: `libc` is the only external crate |

The HIP libraries are opened at run time (`libamdhip64.so`, `libhipblas.so`), from the library path or
`/opt/rocm/lib`. Nothing else is needed: no Python, no PyTorch.

## Build

```bash
git clone https://github.com/leonardoosouza1/IARA
cd IARA
cargo build --release                         # Radeon RDNA2: default target gfx1030
IARA_GPU_ARCH=gfx942 cargo build --release    # Instinct MI300X
```

The binaries are `target/release/iara` (the command line) and `target/release/iara-versus` (the head-to-head tool
against llama.cpp). The kernels are compiled for **one** GPU architecture and embedded in the binary: rebuild when
you change card.

Build variables (read by `build_common.rs`):

| Variable | Default | Purpose |
|---|---|---|
| `IARA_GPU_ARCH` | `gfx1030` | Target GPU, one architecture (`gfx1030` = RDNA2, `gfx942` = MI300X). `rocminfo` shows yours. |
| `IARA_WAVE` | `native` | Wave size of the kernels: `32`, `64` or `native` (32 on RDNA, 64 on CDNA) |
| `ROCM_PATH` | `/opt/rocm-7.2.1` if it exists, else `/opt/rocm` | ROCm install root |
| `HIPCC` | `$ROCM_PATH/bin/hipcc` | HIP compiler |
| `IARA_HIPCC_EXTRA` | none | Extra `hipcc` flags, space separated |

## Run-time settings

| Variable | When |
|---|---|
| `HSA_OVERRIDE_GFX_VERSION=10.3.0` | **RX 6700 / 6750 XT (gfx1031) only.** These cards run the gfx1030 kernels through this override. Leave it unset on other cards. |
| `ROCBLAS_USE_HIPBLASLT=1` | MI300X: much faster matrix products in training. |
| `ROCR_VISIBLE_DEVICES` | Choose the GPU. To hide every GPU (CPU-only tests), set `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` both empty. |
| `IARA_WAIT=spin` | The host busy-waits on the GPU instead of sleeping: about 20 µs less latency per wait, one CPU core burned. Default: sleep. |
| `IARA_API_KEY` | Key for the servers, instead of `--api-key-file`. |

## Check that it works

```bash
./target/release/iara info        # name, memory, compiled architecture and wave size of every visible GPU
./target/release/iara version
```

Tests that need no GPU:

```bash
HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= cargo test --workspace
```

One end-to-end check you can run on any CPU (HTTP server, sampler, streaming, with a host engine in place of the
model): see [ENGINE-STATUS.md](ENGINE-STATUS.md#one-end-to-end-path-you-can-check-on-any-cpu).

GPU tests need the card and real model files, given by environment variables (for example `IARA_GGUF=<file.gguf>`,
`IARA_HF=<Qwen2.5 folder>`, `IARA_TEST_TEXT=<text file>`). Run one crate and one test binary at a time; new kernels
one test per process:

```bash
cargo test --release --features gpu-tests -p iara-serve --test qinfer_gpu -- --nocapture
cargo test --release --features gpu-tests -p iara-brasa --test gpu_oracle -- --test-threads 1
```

The test of each capability is listed in [ENGINE-STATUS.md](ENGINE-STATUS.md).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `failed to load libamdhip64.so` | ROCm is not installed or not on the library path. Install ROCm, or add its `lib` folder to `LD_LIBRARY_PATH`. |
| `kernel module '...' does not load on ...` | The binary was built for another architecture. Rebuild with `IARA_GPU_ARCH=<arch from rocminfo>`, and set `HSA_OVERRIDE_GFX_VERSION` only on a card that needs it. |
| RX 6700 / 6750 XT: no kernel runs | Export `HSA_OVERRIDE_GFX_VERSION=10.3.0` and build for the default `gfx1030`. |
| `model needs ... GB ... but only ... GB fit under 80 % of the card` | The quantised engine refuses to use more than 80 % of the card. Use a smaller `--context`, a smaller model or a more compressed file. |
| Inference is about half as fast as expected (consumer card) | A monitor at a high refresh rate (200 Hz here) can hold the card's memory clock low. Check the refresh rate before measuring. |
| `iara serve` refuses to start without a GPU engine | By design: a server without the GPU would answer zeros. Check `iara info`. |
| The API key file is refused | It must be readable by its owner only: `chmod 600 <file>`. |
| Build fails in `build.rs` | `hipcc` was not found: set `ROCM_PATH` or `HIPCC`. |
