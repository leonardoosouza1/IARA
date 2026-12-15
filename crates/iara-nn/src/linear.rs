//! Linear (fully-connected) layer: y = x W^T + b.

use iara_tensor::{DType, TensorView};

use crate::param::Param;

/// Fully-connected linear layer: y = x W^T + b.
///
/// Weight layout follows PyTorch convention: W is `[out_features, in_features]`.
/// Bias is `[1, out_features]`.
pub struct Linear {
    /// Weight parameter W [out_features, in_features].
    pub weight: Param,
    /// Optional bias parameter b [1, out_features].
    pub bias: Option<Param>,
}

impl Linear {
    /// Create a new linear layer with zero-initialized parameters.
    pub fn new(name: &str, in_features: usize, out_features: usize, bias: bool, dtype: DType) -> Self {
        let w = Param::new(
            format!("{name}.weight"),
            &[out_features, in_features],
            dtype,
        );
        let b = if bias {
            Some(Param::new(
                format!("{name}.bias"),
                &[1, out_features],
                dtype,
            ))
        } else {
            None
        };
        Self { weight: w, bias: b }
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
        Self { weight: w, bias: b }
    }

    /// Input feature dimension.
    pub fn in_features(&self) -> usize {
        self.weight.shape()[1]
    }

    /// Output feature dimension.
    pub fn out_features(&self) -> usize {
        self.weight.shape()[0]
    }

    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = vec![&self.weight];
        if let Some(ref b) = self.bias {
            ps.push(b);
        }
        ps
    }

    /// Forward pass: y [N, out] = x [N, in] @ W^T + b.
    ///
    /// Uses hipBLAS GEMM. `y` must be pre-allocated with shape `[N, out_features]`.
    pub fn forward(&self, _x: TensorView<'_>, _y: TensorView<'_>) {
        // y = x @ W^T  =>  GEMM(trans_a=false, trans_b=true, x, W, y)
        // Then add bias rows if present.
        todo!("Linear::forward: GEMM + bias via iara-hip blas")
    }

    /// Backward pass: compute dW, db, and optionally dx.
    ///
    /// Gradients are ACCUMULATED into the parameter grad tensors (beta=1).
    /// - dW += dy^T @ x
    /// - db += col_sum(dy)
    /// - dx = dy @ W (if `dx` is Some, OVERWRITTEN)
    pub fn backward(
        &self,
        _x: TensorView<'_>,
        _dy: TensorView<'_>,
        _dx: Option<TensorView<'_>>,
    ) {
        // dW: GEMM(trans_a=true, trans_b=false, dy, x) with beta=1 into weight.grad
        // db: column sum of dy into bias.grad (if bias present)
        // dx: GEMM(trans_a=false, trans_b=false, dy, W) with beta=0 into dx
        todo!("Linear::backward: weight/bias gradients + optional dx via iara-hip blas")
    }
}
