//! Linear (fully-connected) layer: y = x W^T + b.
//! Dispatches GEMM via iara-hip GpuContext.
//!
//! Supports optional quantized weights (Q4_0 / Q8_0) for faster inference.
//! When quantized, the N=1 GEMV decode path uses on-the-fly dequantization
//! kernels; N>1 prefill falls back to the F32 GEMM path.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, TensorView};

use crate::param::Param;

fn vptr(v: TensorView<'_>) -> GpuPtr {
    GpuPtr(v.ptr() as *mut c_void)
}

fn pptr(p: &Param) -> GpuPtr {
    GpuPtr(p.weight().ptr() as *mut c_void)
}

fn gptr(p: &Param) -> GpuPtr {
    GpuPtr(p.grad().ptr() as *mut c_void)
}

// ── Quantization types ──────────────────────────────────────────────────

/// Quantization type for compressed weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    /// 4-bit quantization: 32 elements per block, 18 bytes per block.
    Q4_0,
    /// 8-bit quantization: 32 elements per block, 34 bytes per block.
    Q8_0,
}

/// Quantized weight stored on GPU in packed format.
///
/// The raw bytes are in GGML block layout (scale + quantized values per block).
/// Does NOT free on drop — the caller (TransformerModel) owns the lifecycle.
pub struct QuantWeight {
    /// GPU pointer to packed quantized bytes.
    pub ptr: GpuPtr,
    /// Total byte count of the allocation.
    pub byte_count: usize,
    /// Quantization format.
    pub qtype: QuantType,
    /// Number of logical float elements this represents.
    pub n_elements: usize,
}

// ── Linear layer ────────────────────────────────────────────────────────

/// Fully-connected linear layer: y = x W^T + b.
///
/// Weight layout follows PyTorch convention: W is `[out_features, in_features]`.
/// Bias is `[1, out_features]`.
pub struct Linear {
    /// Weight parameter W [out_features, in_features].
    pub weight: Param,
    /// Optional bias parameter b [1, out_features].
    pub bias: Option<Param>,
    /// Optional quantized weight for fast GEMV inference.
    /// When present, the N=1 forward path dispatches to the dequant kernel.
    pub quant: Option<QuantWeight>,
}

impl Linear {
    /// Create a new linear layer with zero-initialized parameters.
    pub fn new(name: &str, in_features: usize, out_features: usize, bias: bool, dtype: DType) -> Self {
        Self::create(name, in_features, out_features, bias, dtype, false)
    }

    /// Create an inference-only linear layer (no grad/m/v to save VRAM).
    pub fn new_inference(name: &str, in_features: usize, out_features: usize, bias: bool, dtype: DType) -> Self {
        Self::create(name, in_features, out_features, bias, dtype, true)
    }

    fn create(name: &str, in_features: usize, out_features: usize, bias: bool, dtype: DType, infer_only: bool) -> Self {
        let mk = |n: String, s: &[usize]| -> Param {
            if infer_only { Param::inference_only(n, s, dtype) } else { Param::new(n, s, dtype) }
        };
        let w = mk(format!("{name}.weight"), &[out_features, in_features]);
        let b = if bias {
            Some(mk(format!("{name}.bias"), &[1, out_features]))
        } else {
            None
        };
        Self { weight: w, bias: b, quant: None }
    }

    /// Create a linear layer from host f32 data.
    pub fn from_f32(
        name: &str,
        in_features: usize,
        out_features: usize,
        weight_data: &[f32],
        bias_data: Option<&[f32]>,
    ) -> Self {
        let w = Param::from_f32(
            format!("{name}.weight"),
            &[out_features, in_features],
            weight_data,
        );
        let b = bias_data.map(|bd| {
            Param::from_f32(format!("{name}.bias"), &[1, out_features], bd)
        });
        Self { weight: w, bias: b, quant: None }
    }

    /// Input feature dimension.
    pub fn in_features(&self) -> usize {
        self.weight.shape()[1]
    }

    /// Output feature dimension.
    pub fn out_features(&self) -> usize {
        self.weight.shape()[0]
    }

    /// Whether this layer has quantized weights.
    pub fn is_quantized(&self) -> bool {
        self.quant.is_some()
    }

    /// Set pre-quantized Q4_0 weight bytes already on the GPU.
    ///
    /// The caller is responsible for quantizing + uploading. Only
    /// `TransformerModel::quantize_weights()` in `iara-train` calls it, and
    /// nothing calls that today.
    pub fn set_quant(&mut self, ptr: GpuPtr, byte_count: usize, qtype: QuantType, n_elements: usize) {
        self.quant = Some(QuantWeight {
            ptr,
            byte_count,
            qtype,
            n_elements,
        });
    }

    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = vec![&self.weight];
        if let Some(ref b) = self.bias {
            ps.push(b);
        }
        ps
    }

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut ps: Vec<&mut Param> = vec![&mut self.weight];
        if let Some(ref mut b) = self.bias {
            ps.push(b);
        }
        ps
    }

    /// Forward pass: y [N, out] = x [N, in] @ W^T + b.
    ///
    /// When N=1 (autoregressive decode) and quantized weights are available,
    /// dispatches the dequant GEMV kernel (Q4_0 or Q8_0) for ~2x throughput.
    /// Otherwise dispatches F32 GEMV (N=1) or hipBLAS GEMM (N>1).
    pub fn forward(&self, gpu: &mut GpuContext, x: TensorView<'_>, y: TensorView<'_>) {
        let n = x.rows();
        let k = self.in_features();
        let m = self.out_features();
        if n == 1 {
            let bias_ptr = self.bias.as_ref()
                .map(|b| GpuPtr(b.weight().ptr() as *mut c_void))
                .unwrap_or(GpuPtr(std::ptr::null_mut()));

            if let Some(ref q) = self.quant {
                // Quantized GEMV path: dequantize on-the-fly in registers.
                match q.qtype {
                    QuantType::Q4_0 => unsafe {
                        gpu.gemv_dequant_q4(vptr(x), q.ptr, bias_ptr, vptr(y), m, k)
                            .expect("Linear::forward: gemv_dequant_q4");
                    },
                    QuantType::Q8_0 => unsafe {
                        gpu.gemv_dequant_q8(vptr(x), q.ptr, bias_ptr, vptr(y), m, k)
                            .expect("Linear::forward: gemv_dequant_q8");
                    },
                }
            } else if k <= 5120 {
                // F32 GEMV with shared memory for x (covers d_model and intermediate).
                unsafe {
                    gpu.gemv_shmem_f32(vptr(x), pptr(&self.weight), bias_ptr, vptr(y), m, k)
                        .expect("Linear::forward: gemv_shmem");
                }
            } else {
                // F32 GEMV fallback for very large K.
                unsafe {
                    gpu.gemv_f32(vptr(x), pptr(&self.weight), bias_ptr, vptr(y), m, k)
                        .expect("Linear::forward: gemv");
                }
            }
        } else {
            // N>1 prefill: always use F32 GEMM (no quantized GEMM kernel yet).
            unsafe {
                gpu.gemm_f32(
                    vptr(x), pptr(&self.weight), vptr(y),
                    n, m, k,
                    1.0, 0.0,
                    false, true,
                ).expect("Linear::forward: gemm");
            }
            if let Some(ref bias) = self.bias {
                unsafe {
                    gpu.bias_add(
                        vptr(y), GpuPtr(bias.weight().ptr() as *mut c_void),
                        n, m,
                    ).expect("Linear::forward: bias_add");
                }
            }
        }
    }

    /// Backward pass: compute dW, db, and optionally dx.
    ///
    /// Gradients are ACCUMULATED into the parameter grad tensors (beta=1).
    /// - dW += dy^T @ x
    /// - db += col_sum(dy)
    /// - dx = dy @ W (if `dx` is Some, OVERWRITTEN)
    pub fn backward(
        &self,
        gpu: &mut GpuContext,
        x: TensorView<'_>,
        dy: TensorView<'_>,
        dx: Option<TensorView<'_>>,
    ) {
        let n = x.rows();
        let k = self.in_features();
        let m = self.out_features();

        // dW[m,k] += dy^T[m,n] @ x[n,k]
        unsafe {
            gpu.gemm_f32(
                vptr(dy), vptr(x), gptr(&self.weight),
                m, k, n,
                1.0, 1.0,
                true, false,
            ).expect("Linear::backward: dW");
        }

        // db[m] += col_sum(dy[n,m])
        if let Some(ref bias) = self.bias {
            let bg = GpuPtr(bias.grad().ptr() as *mut c_void);
            unsafe {
                gpu.col_sum(vptr(dy), bg, n, m)
                    .expect("Linear::backward: db");
            }
        }

        // dx[n,k] = dy[n,m] @ W[m,k]
        if let Some(dx_view) = dx {
            unsafe {
                gpu.gemm_f32(
                    vptr(dy), pptr(&self.weight), vptr(dx_view),
                    n, k, m,
                    1.0, 0.0,
                    false, false,
                ).expect("Linear::backward: dx");
            }
        }
    }
}
