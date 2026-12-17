//! Causal convolutional n-gram front-end.
//!
//! Captures local byte patterns before the transformer layers.
//! Uses multiple causal 1D convolutions with different kernel sizes
//! (default: 3, 5, 7) to capture trigrams, pentagrams, and heptagrams.
//!
//! The outputs are gated and combined into a single d_model representation.
//! Causal masking ensures that position i only sees bytes 0..=i.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, Tensor, TensorView};
use iara_nn::param::Param;
use iara_nn::linear::Linear;

use crate::config::BrasaConfig;

/// One causal 1D convolution with a specific kernel size.
///
/// Weight shape: `[d_model, d_model, kernel_size]`.
/// For position i, computes: `sum_{j=0}^{k-1} W[:,:,j] @ x[i-j]`
/// (only looking backward — causal).
pub struct CausalConv1d {
    /// Convolution weights: [out_channels, in_channels, kernel_size].
    pub weight: Param,
    /// Bias: [1, out_channels].
    pub bias: Param,
    /// Kernel size (e.g. 3 for trigrams).
    pub kernel_size: usize,
    /// Number of channels (= d_model in BRASA).
    pub channels: usize,
}

impl CausalConv1d {
    /// Create a new causal 1D convolution.
    pub fn new(name: &str, channels: usize, kernel_size: usize, dtype: DType) -> Self {
        Self {
            weight: Param::new(
                format!("{name}.weight"),
                &[channels, channels, kernel_size],
                dtype,
            ),
            bias: Param::new(
                format!("{name}.bias"),
                &[1, channels],
                dtype,
            ),
            kernel_size,
            channels,
        }
    }

    /// Collect trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        vec![&self.weight, &self.bias]
    }

    /// Collect mutable references to trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        vec![&mut self.weight, &mut self.bias]
    }

    /// Number of trainable parameters.
    pub fn n_params(&self) -> usize {
        self.channels * self.channels * self.kernel_size + self.channels
    }

    /// GPU forward pass: dispatch the causal 1D convolution kernel.
    ///
    /// - `x`: input `[seq_len, channels]` on GPU.
    /// - `y`: output `[seq_len, channels]` on GPU (pre-allocated).
    /// - `seq_len`: number of time steps.
    /// - `gpu`: GPU context for dispatch.
    pub fn forward_gpu(
        &self,
        x: TensorView<'_>,
        y: TensorView<'_>,
        seq_len: usize,
        gpu: &mut GpuContext,
    ) {
        let w_ptr = GpuPtr(self.weight.weight().ptr() as *mut c_void);
        let b_ptr = GpuPtr(self.bias.weight().ptr() as *mut c_void);
        unsafe {
            gpu.causal_conv1d_f32(
                GpuPtr(x.ptr() as *mut c_void),
                w_ptr,
                b_ptr,
                GpuPtr(y.ptr() as *mut c_void),
                seq_len,
                self.channels,
                self.kernel_size,
            )
            .expect("CausalConv1d::forward_gpu: kernel dispatch failed");
        }
    }

    /// Forward pass on the host (CPU oracle for testing).
    ///
    /// Input: `x` of shape `[seq_len, channels]` (row-major).
    /// Output: `y` of shape `[seq_len, channels]` (row-major).
    ///
    /// Causal: position i only uses x[max(0, i-k+1)..=i].
    /// Left-pads with zeros for the first k-1 positions.
    pub fn forward_host(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let d = self.channels;
        let k = self.kernel_size;
        let mut y = vec![0.0f32; seq_len * d];

        // Get weight data from GPU to host (unwrap: test-only path)
        let w = self.weight.weight().to_host_f32()
            .expect("conv weight D2H failed");
        let b = self.bias.weight().to_host_f32()
            .expect("conv bias D2H failed");

        for t in 0..seq_len {
            for out_c in 0..d {
                let mut sum = b[out_c];
                for j in 0..k {
                    if t >= j {
                        let src_t = t - j;
                        for in_c in 0..d {
                            let w_idx = out_c * d * k + in_c * k + j;
                            let x_idx = src_t * d + in_c;
                            sum += w[w_idx] * x[x_idx];
                        }
                    }
                    // else: left-pad with zero (implicit)
                }
                y[t * d + out_c] = sum;
            }
        }
        y
    }
}

/// Multi-scale causal convolution front-end.
///
/// Runs multiple causal convolutions (default: k=3,5,7) in parallel,
/// gates each output with a learned projection, and sums them into
/// a single d_model representation. This captures byte n-grams at
/// multiple scales before the transformer sees them.
pub struct ConvNgram {
    /// Individual causal convolutions, one per kernel size.
    pub convs: Vec<CausalConv1d>,
    /// Gate projection: maps concatenated conv outputs to d_model.
    /// Input: n_kernels * d_model, output: d_model.
    pub gate: Linear,
    /// Model dimension.
    pub d_model: usize,
}

impl ConvNgram {
    /// Create a new multi-scale conv n-gram layer from config.
    pub fn new(config: &BrasaConfig) -> Self {
        let dtype = DType::F32;
        let convs: Vec<CausalConv1d> = config.conv_kernels.iter()
            .enumerate()
            .map(|(_i, &k)| {
                CausalConv1d::new(
                    &format!("brasa.conv{k}"),
                    config.d_model,
                    k,
                    dtype,
                )
            })
            .collect();

        let n_kernels = config.conv_kernels.len();
        let gate = Linear::new(
            "brasa.conv_gate",
            n_kernels * config.d_model,
            config.d_model,
            true, // bias for the gate
            dtype,
        );

        Self {
            convs,
            gate,
            d_model: config.d_model,
        }
    }

    /// Collect all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut p = Vec::new();
        for conv in &self.convs {
            p.extend(conv.params());
        }
        p.extend(self.gate.params());
        p
    }

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut p = Vec::new();
        for conv in &mut self.convs {
            p.extend(conv.params_mut());
        }
        p.extend(self.gate.params_mut());
        p
    }

    /// Number of trainable parameters.
    pub fn n_params(&self) -> usize {
        let conv_params: usize = self.convs.iter().map(|c| c.n_params()).sum();
        let gate_params = self.gate.in_features() * self.gate.out_features()
            + self.gate.out_features(); // + bias
        conv_params + gate_params
    }

    /// GPU forward pass: run each causal conv, concatenate outputs, gate project.
    ///
    /// - `x`: input `[seq_len, d_model]` on GPU.
    /// - `conv_scratches`: one `[seq_len, d_model]` tensor per conv kernel (on GPU).
    /// - `concat_scratch`: `[seq_len, n_kernels * d_model]` on GPU.
    /// - `output`: `[seq_len, d_model]` final gated output on GPU.
    /// - `seq_len`: number of time steps.
    /// - `gpu`: GPU context for dispatch.
    ///
    /// The row-by-row D2D copy for concatenation is acceptable for F0.
    /// The transformer blocks dominate compute.
    pub fn forward_gpu(
        &self,
        x: TensorView<'_>,
        conv_scratches: &[Tensor],
        concat_scratch: TensorView<'_>,
        output: TensorView<'_>,
        seq_len: usize,
        gpu: &mut GpuContext,
    ) {
        let d = self.d_model;
        let n_k = self.convs.len();

        // Run each causal convolution.
        for (i, conv) in self.convs.iter().enumerate() {
            conv.forward_gpu(x, conv_scratches[i].view(), seq_len, gpu);
        }

        // Concatenate conv outputs into concat_scratch via fused kernel.
        // concat_scratch[t, ki*d + c] = conv_scratches[ki][t, c]
        // One kernel launch replaces 3*seq_len tiny D2D copies.
        assert_eq!(n_k, 3, "interleave_concat3 requires exactly 3 conv kernels");
        unsafe {
            gpu.interleave_concat3_f32(
                GpuPtr(conv_scratches[0].ptr() as *mut c_void),
                GpuPtr(conv_scratches[1].ptr() as *mut c_void),
                GpuPtr(conv_scratches[2].ptr() as *mut c_void),
                GpuPtr(concat_scratch.ptr() as *mut c_void),
                seq_len,
                d,
            )
            .expect("ConvNgram::forward_gpu: interleave concat failed");
        }

        // Gate projection: [seq_len, n_k * d] -> [seq_len, d].
        self.gate.forward(gpu, concat_scratch, output);
    }

    /// Forward pass on the host (CPU oracle for testing).
    ///
    /// Input: `x` of shape `[seq_len, d_model]`.
    /// Output: gated combination of shape `[seq_len, d_model]`.
    pub fn forward_host(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let d = self.d_model;
        let n_k = self.convs.len();

        // Run each conv independently
        let conv_outs: Vec<Vec<f32>> = self.convs.iter()
            .map(|conv| conv.forward_host(x, seq_len))
            .collect();

        // Concatenate: [seq_len, n_kernels * d_model]
        let mut concat = vec![0.0f32; seq_len * n_k * d];
        for t in 0..seq_len {
            for (ki, out) in conv_outs.iter().enumerate() {
                for c in 0..d {
                    concat[t * (n_k * d) + ki * d + c] = out[t * d + c];
                }
            }
        }

        // Gate projection (simplified — in real path this is a GPU GEMM)
        // For now return the first conv output as placeholder
        // The real gate uses self.gate.forward() on GPU
        conv_outs.into_iter().next().unwrap_or_else(|| vec![0.0; seq_len * d])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn causal_conv_creation() {
        let conv = CausalConv1d::new("test_conv", 64, 3, DType::F32);
        assert_eq!(conv.kernel_size, 3);
        assert_eq!(conv.channels, 64);
        assert_eq!(conv.n_params(), 64 * 64 * 3 + 64);
    }

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn conv_ngram_creation() {
        let config = BrasaConfig::tiny();
        let ngram = ConvNgram::new(&config);
        assert_eq!(ngram.convs.len(), 3); // k=3,5,7
        assert_eq!(ngram.d_model, 128);
        assert!(ngram.n_params() > 0);
    }

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn conv_ngram_param_count() {
        let config = BrasaConfig::tiny();
        let ngram = ConvNgram::new(&config);
        let p = ngram.n_params();
        // 3 convs * (128*128*k + 128) + gate (3*128*128 + 128)
        let expected_convs = 128 * 128 * 3 + 128
            + 128 * 128 * 5 + 128
            + 128 * 128 * 7 + 128;
        assert!(p >= expected_convs, "params {p} should be >= conv params {expected_convs}");
    }
}
