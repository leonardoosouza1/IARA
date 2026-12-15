//! CPU f64 oracle for gradient verification (pure Rust math, no GPU needed).
//!
//! Same layouts as the GPU side: row-major matrices, `[rows, cols]`.
//! This module is the ground truth for testing that GPU kernels compute
//! correct gradients — every backward pass can be checked against
//! central finite differences in f64.
//!
//! Used in tests only (`#[cfg(test)]`).

// ════════════════════════════════════════════════════════════════════════════
// Mat — row-major f64 matrix
// ════════════════════════════════════════════════════════════════════════════

/// Row-major f64 matrix for CPU reference computations.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Flat row-major data.
    pub data: Vec<f64>,
}

impl Mat {
    /// Create a zero-filled matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    /// Create from a pre-built Vec.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols, "Mat::from_vec: {rows}x{cols} vs {}", data.len());
        Self { rows, cols, data }
    }

    /// Create from f32 data (upcast to f64).
    pub fn from_f32(rows: usize, cols: usize, data: &[f32]) -> Self {
        Self::from_vec(rows, cols, data.iter().map(|&x| x as f64).collect())
    }

    /// Convert back to f32.
    pub fn to_f32(&self) -> Vec<f32> {
        self.data.iter().map(|&x| x as f32).collect()
    }

    /// Element at (row, col).
    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Mutable reference to element at (row, col).
    #[inline]
    pub fn at_mut(&mut self, r: usize, c: usize) -> &mut f64 {
        &mut self.data[r * self.cols + c]
    }

    /// Extract rows `[r0 .. r0 + n)` as a new matrix.
    pub fn rows_slice(&self, r0: usize, n: usize) -> Mat {
        Mat::from_vec(n, self.cols, self.data[r0 * self.cols..(r0 + n) * self.cols].to_vec())
    }

    /// Element-wise add-assign.
    pub fn add_assign(&mut self, other: &Mat) {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        for (a, b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }

    /// Scale every element by `s`.
    pub fn scale(&mut self, s: f64) {
        for x in &mut self.data {
            *x *= s;
        }
    }

    /// Fill with a constant.
    pub fn fill(&mut self, val: f64) {
        self.data.fill(val);
    }

    /// Transpose (new allocation).
    pub fn transpose(&self) -> Mat {
        let mut out = Mat::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.at(r, c);
            }
        }
        out
    }
}

// ════════════════════════════════════════════════════════════════════════════
// GEMM
// ════════════════════════════════════════════════════════════════════════════

/// General matrix multiply: C = op(A) * op(B).
///
/// trans_a: A is stored `[k, m]` (transposed). trans_b: B is stored `[n, k]` (transposed).
/// Result is `[m, n]`.
pub fn gemm(trans_a: bool, trans_b: bool, a: &Mat, b: &Mat) -> Mat {
    let (m, k) = if trans_a { (a.cols, a.rows) } else { (a.rows, a.cols) };
    let (kb, n) = if trans_b { (b.cols, b.rows) } else { (b.rows, b.cols) };
    assert_eq!(k, kb, "gemm inner dims: {k} vs {kb}");
    let mut c = Mat::zeros(m, n);
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0;
            for p in 0..k {
                let av = if trans_a { a.at(p, i) } else { a.at(i, p) };
                let bv = if trans_b { b.at(j, p) } else { b.at(p, j) };
                s += av * bv;
            }
            c.data[i * n + j] = s;
        }
    }
    c
}

/// Column sums: x [N, C] -> [1, C].
pub fn col_sum(x: &Mat) -> Mat {
    let mut out = Mat::zeros(1, x.cols);
    for r in 0..x.rows {
        for c in 0..x.cols {
            out.data[c] += x.at(r, c);
        }
    }
    out
}

// ════════════════════════════════════════════════════════════════════════════
// Elementwise operations
// ════════════════════════════════════════════════════════════════════════════

/// Numerically stable sigmoid.
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Sigmoid over a slice.
pub fn sigmoid_vec(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| sigmoid(v)).collect()
}

/// Tanh over a slice.
pub fn tanh_vec(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| v.tanh()).collect()
}

/// Elementwise multiply.
pub fn mul_vec(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

/// y += a * x (axpy).
pub fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// Add bias to every row: y[r, c] += b[c].
pub fn add_bias_rows(y: &mut Mat, b: &[f64]) {
    assert_eq!(b.len(), y.cols);
    for r in 0..y.rows {
        for c in 0..y.cols {
            y.data[r * y.cols + c] += b[c];
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Activation functions
// ════════════════════════════════════════════════════════════════════════════

/// GELU (erf variant): 0.5 * x * (1 + erf(x / sqrt(2))).
pub fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

/// GELU derivative.
pub fn gelu_deriv(x: f64) -> f64 {
    let s2 = std::f64::consts::SQRT_2;
    let cdf = 0.5 * (1.0 + erf(x / s2));
    let pdf = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    cdf + x * pdf
}

/// Apply GELU element-wise.
pub fn gelu_vec(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| gelu(v)).collect()
}

/// Apply GELU derivative element-wise.
pub fn gelu_deriv_vec(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| gelu_deriv(v)).collect()
}

/// SiLU / Swish: x * sigmoid(x).
pub fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// SiLU derivative: sigmoid(x) * (1 + x * (1 - sigmoid(x))).
pub fn silu_deriv(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

/// Error function (Abramowitz and Stegun approximation 7.1.26, max error ~1.5e-7).
pub fn erf(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592
        + t * (-0.284496736
            + t * (1.421413741
                + t * (-1.453152027
                    + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

// ════════════════════════════════════════════════════════════════════════════
// LayerNorm
// ════════════════════════════════════════════════════════════════════════════

/// LayerNorm forward: y = gain * (x - mean) / sqrt(var + eps) + bias.
///
/// x [N, D], gain [D], bias [D]. Returns (y [N, D], mean [N], rstd [N]).
pub fn layernorm_fwd(x: &Mat, gain: &[f64], bias: &[f64], eps: f64) -> (Mat, Vec<f64>, Vec<f64>) {
    let (n, d) = (x.rows, x.cols);
    assert_eq!(gain.len(), d);
    assert_eq!(bias.len(), d);
    let mut y = Mat::zeros(n, d);
    let mut mean = vec![0.0; n];
    let mut rstd = vec![0.0; n];
    for r in 0..n {
        let row = &x.data[r * d..(r + 1) * d];
        let mu: f64 = row.iter().sum::<f64>() / d as f64;
        let var: f64 = row.iter().map(|&v| (v - mu) * (v - mu)).sum::<f64>() / d as f64;
        let rs = 1.0 / (var + eps).sqrt();
        mean[r] = mu;
        rstd[r] = rs;
        for c in 0..d {
            y.data[r * d + c] = gain[c] * (row[c] - mu) * rs + bias[c];
        }
    }
    (y, mean, rstd)
}

/// LayerNorm backward.
///
/// Returns (dx [N, D], dgain [D], dbias [D]).
pub fn layernorm_bwd(
    dy: &Mat,
    x: &Mat,
    mean: &[f64],
    rstd: &[f64],
    gain: &[f64],
) -> (Mat, Vec<f64>, Vec<f64>) {
    let (n, d) = (x.rows, x.cols);
    let mut dx = Mat::zeros(n, d);
    let mut dgain = vec![0.0; d];
    let mut dbias = vec![0.0; d];
    let df = d as f64;
    for r in 0..n {
        let mu = mean[r];
        let rs = rstd[r];
        // Accumulate dgain and dbias
        for c in 0..d {
            let xhat = (x.at(r, c) - mu) * rs;
            dgain[c] += dy.at(r, c) * xhat;
            dbias[c] += dy.at(r, c);
        }
        // Compute dx: standard LayerNorm backward formula
        // dx = rstd * (gain * dy - mean(gain * dy) - xhat * mean(gain * dy * xhat))
        let mut sum_gdy = 0.0;
        let mut sum_gdy_xhat = 0.0;
        for c in 0..d {
            let xhat = (x.at(r, c) - mu) * rs;
            let gdy = gain[c] * dy.at(r, c);
            sum_gdy += gdy;
            sum_gdy_xhat += gdy * xhat;
        }
        for c in 0..d {
            let xhat = (x.at(r, c) - mu) * rs;
            let gdy = gain[c] * dy.at(r, c);
            dx.data[r * d + c] = rs * (gdy - sum_gdy / df - xhat * sum_gdy_xhat / df);
        }
    }
    (dx, dgain, dbias)
}

// ════════════════════════════════════════════════════════════════════════════
// RMSNorm
// ════════════════════════════════════════════════════════════════════════════

/// RMSNorm forward: y = gain * x / sqrt(mean(x^2) + eps).
///
/// x [N, D], gain [D]. Returns (y [N, D], rstd [N]).
pub fn rmsnorm_fwd(x: &Mat, gain: &[f64], eps: f64) -> (Mat, Vec<f64>) {
    let (n, d) = (x.rows, x.cols);
    assert_eq!(gain.len(), d);
    let mut y = Mat::zeros(n, d);
    let mut rstd = vec![0.0; n];
    for r in 0..n {
        let row = &x.data[r * d..(r + 1) * d];
        let ms: f64 = row.iter().map(|&v| v * v).sum::<f64>() / d as f64;
        let rs = 1.0 / (ms + eps).sqrt();
        rstd[r] = rs;
        for c in 0..d {
            y.data[r * d + c] = gain[c] * row[c] * rs;
        }
    }
    (y, rstd)
}

/// RMSNorm backward.
///
/// Returns (dx [N, D], dgain [D]).
pub fn rmsnorm_bwd(
    dy: &Mat,
    x: &Mat,
    rstd: &[f64],
    gain: &[f64],
) -> (Mat, Vec<f64>) {
    let (n, d) = (x.rows, x.cols);
    let mut dx = Mat::zeros(n, d);
    let mut dgain = vec![0.0; d];
    let df = d as f64;
    for r in 0..n {
        let rs = rstd[r];
        // Accumulate dgain
        for c in 0..d {
            dgain[c] += dy.at(r, c) * x.at(r, c) * rs;
        }
        // dx: d/dx [ gain * x * rstd ] with rstd = 1/sqrt(mean(x^2) + eps)
        let mut sum_gdy_x = 0.0;
        for c in 0..d {
            sum_gdy_x += gain[c] * dy.at(r, c) * x.at(r, c);
        }
        for c in 0..d {
            let gdy = gain[c] * dy.at(r, c);
            dx.data[r * d + c] = rs * (gdy - x.at(r, c) * sum_gdy_x * rs * rs / df);
        }
    }
    (dx, dgain)
}

// ════════════════════════════════════════════════════════════════════════════
// Linear
// ════════════════════════════════════════════════════════════════════════════

/// Linear forward: y = x @ W^T + b. x [N, in], W [out, in], b [out].
pub fn linear_fwd(x: &Mat, w: &Mat, b: &[f64]) -> Mat {
    let mut y = gemm(false, true, x, w);
    add_bias_rows(&mut y, b);
    y
}

/// Linear backward. Returns (dx [N, in], dW [out, in], db [1, out]).
pub fn linear_bwd(x: &Mat, w: &Mat, dy: &Mat) -> (Mat, Mat, Mat) {
    (gemm(false, false, dy, w), gemm(true, false, dy, x), col_sum(dy))
}

// ════════════════════════════════════════════════════════════════════════════
// Softmax + Cross-Entropy
// ════════════════════════════════════════════════════════════════════════════

/// Row-wise softmax.
pub fn softmax(logits: &Mat) -> Mat {
    let (n, v) = (logits.rows, logits.cols);
    let mut out = Mat::zeros(n, v);
    for r in 0..n {
        let row = &logits.data[r * v..(r + 1) * v];
        let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = row.iter().map(|x| (x - max).exp()).sum();
        for c in 0..v {
            out.data[r * v + c] = (row[c] - max).exp() / sum;
        }
    }
    out
}

/// Softmax + cross-entropy loss + gradient.
///
/// targets < 0 or >= V are ignored (loss = 0, grad = 0 for that row).
/// Returns (loss_per_row [N], dlogits [N, V]).
pub fn softmax_ce(logits: &Mat, targets: &[i32], scale: f64) -> (Vec<f64>, Mat) {
    let (n, v) = (logits.rows, logits.cols);
    assert_eq!(targets.len(), n);
    let mut loss = vec![0.0; n];
    let mut d = Mat::zeros(n, v);
    for r in 0..n {
        let t = targets[r];
        if t < 0 || t as usize >= v {
            continue;
        }
        let row = &logits.data[r * v..(r + 1) * v];
        let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = row.iter().map(|x| (x - max).exp()).sum();
        loss[r] = max + sum.ln() - row[t as usize];
        for c in 0..v {
            let p = (row[c] - max).exp() / sum;
            d.data[r * v + c] = scale * (p - if c == t as usize { 1.0 } else { 0.0 });
        }
    }
    (loss, d)
}

// ════════════════════════════════════════════════════════════════════════════
// Causal self-attention (single-head, then multi-head)
// ════════════════════════════════════════════════════════════════════════════

/// Causal mask: -infinity for positions where query attends to future keys.
fn causal_mask(seq_len: usize) -> Mat {
    let mut mask = Mat::zeros(seq_len, seq_len);
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            mask.data[i * seq_len + j] = f64::NEG_INFINITY;
        }
    }
    mask
}

/// Single-head scaled dot-product attention with causal mask.
///
/// Q [T, hd], K [T, hd], V [T, hd]. Returns (output [T, hd], attn_weights [T, T]).
pub fn sdpa_causal(q: &Mat, k: &Mat, v: &Mat) -> (Mat, Mat) {
    let (t, hd) = (q.rows, q.cols);
    let scale = 1.0 / (hd as f64).sqrt();
    // scores = Q @ K^T * scale + causal_mask
    let mut scores = gemm(false, true, q, k);
    let mask = causal_mask(t);
    for i in 0..scores.data.len() {
        scores.data[i] = scores.data[i] * scale + mask.data[i];
    }
    // softmax row-wise
    let attn = softmax(&scores);
    // out = attn @ V
    let out = gemm(false, false, &attn, v);
    (out, attn)
}

/// Multi-head causal self-attention forward.
///
/// x [N, d_model] where N = batch * seq_len.
/// w_qkv [3*d, d], b_qkv [3*d], w_o [d, d], b_o [d].
/// Returns (output [N, d], QKV [N, 3d], attn_weights [batch, n_heads, T, T]).
pub fn mha_causal_fwd(
    x: &Mat,
    w_qkv: &Mat,
    b_qkv: &[f64],
    w_o: &Mat,
    b_o: &[f64],
    batch: usize,
    seq_len: usize,
    n_heads: usize,
) -> (Mat, Mat, Vec<Mat>) {
    let d = x.cols;
    let hd = d / n_heads;
    let n = batch * seq_len;
    assert_eq!(x.rows, n);

    // QKV projection
    let qkv = linear_fwd(x, w_qkv, b_qkv); // [N, 3d]

    // Per-head attention
    let mut attn_out = Mat::zeros(n, d);
    let mut all_attn = Vec::new();

    for bi in 0..batch {
        let mut head_attns = Mat::zeros(n_heads * seq_len, seq_len);
        for h in 0..n_heads {
            // Extract Q, K, V for this head
            let mut q = Mat::zeros(seq_len, hd);
            let mut k = Mat::zeros(seq_len, hd);
            let mut v = Mat::zeros(seq_len, hd);
            for t in 0..seq_len {
                let row = bi * seq_len + t;
                for d_i in 0..hd {
                    q.data[t * hd + d_i] = qkv.at(row, h * hd + d_i);
                    k.data[t * hd + d_i] = qkv.at(row, d + h * hd + d_i);
                    v.data[t * hd + d_i] = qkv.at(row, 2 * d + h * hd + d_i);
                }
            }
            let (head_out, attn_w) = sdpa_causal(&q, &k, &v);
            // Write head output back
            for t in 0..seq_len {
                let row = bi * seq_len + t;
                for d_i in 0..hd {
                    attn_out.data[row * d + h * hd + d_i] = head_out.at(t, d_i);
                }
            }
            // Store attention weights
            head_attns.data[h * seq_len * seq_len..(h + 1) * seq_len * seq_len]
                .copy_from_slice(&attn_w.data);
        }
        all_attn.push(head_attns);
    }

    // Output projection
    let out = linear_fwd(&attn_out, w_o, b_o);
    (out, qkv, all_attn)
}

// ════════════════════════════════════════════════════════════════════════════
// SwiGLU
// ════════════════════════════════════════════════════════════════════════════

/// SwiGLU forward: `out_i = silu(gate_i) * up_i`.
///
/// gate [N], up [N]. Returns out [N].
pub fn swiglu_fwd_vec(gate: &[f64], up: &[f64]) -> Vec<f64> {
    gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect()
}

/// SwiGLU backward: given d_out, returns (d_gate, d_up).
///
/// d_gate_i = d_out_i * up_i * silu'(gate_i)
/// d_up_i   = d_out_i * silu(gate_i)
pub fn swiglu_bwd_vec(gate: &[f64], up: &[f64], d_out: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let d_gate: Vec<f64> = gate
        .iter()
        .zip(up)
        .zip(d_out)
        .map(|((&g, &u), &dy)| dy * u * silu_deriv(g))
        .collect();
    let d_up: Vec<f64> = gate
        .iter()
        .zip(d_out)
        .map(|(&g, &dy)| dy * silu(g))
        .collect();
    (d_gate, d_up)
}

/// SwiGLU MLP forward: gate = x @ W_gate^T, up = x @ W_up^T,
/// hidden = silu(gate) * up, out = hidden @ W_down^T.
///
/// x [N, d], W_gate [d_ff, d], W_up [d_ff, d], W_down [d, d_ff].
/// Returns (out [N, d], gate [N, d_ff], up [N, d_ff], hidden [N, d_ff]).
pub fn swiglu_mlp_fwd(
    x: &Mat,
    w_gate: &Mat,
    w_up: &Mat,
    w_down: &Mat,
) -> (Mat, Mat, Mat, Mat) {
    let gate = gemm(false, true, x, w_gate);
    let up = gemm(false, true, x, w_up);
    let n = gate.rows;
    let d_ff = gate.cols;
    let mut hidden = Mat::zeros(n, d_ff);
    for i in 0..n * d_ff {
        hidden.data[i] = silu(gate.data[i]) * up.data[i];
    }
    let out = gemm(false, true, &hidden, w_down);
    (out, gate, up, hidden)
}

/// SwiGLU MLP backward.
///
/// Returns (dx [N, d], dW_gate [d_ff, d], dW_up [d_ff, d], dW_down [d, d_ff]).
pub fn swiglu_mlp_bwd(
    dy: &Mat,
    x: &Mat,
    w_gate: &Mat,
    w_up: &Mat,
    w_down: &Mat,
    gate: &Mat,
    up: &Mat,
) -> (Mat, Mat, Mat, Mat) {
    let n = dy.rows;
    let d_ff = gate.cols;

    // d_hidden = dy @ W_down  (note: W_down is [d, d_ff], we need dy [N, d] @ W_down [d, d_ff])
    let d_hidden = gemm(false, false, dy, w_down);

    // dW_down = dy^T @ hidden  =>  [d, N] @ [N, d_ff] = [d, d_ff]
    let mut hidden = Mat::zeros(n, d_ff);
    for i in 0..n * d_ff {
        hidden.data[i] = silu(gate.data[i]) * up.data[i];
    }
    let dw_down = gemm(true, false, dy, &hidden);

    // Through SwiGLU: d_gate, d_up
    let mut d_gate = Mat::zeros(n, d_ff);
    let mut d_up = Mat::zeros(n, d_ff);
    for i in 0..n * d_ff {
        d_gate.data[i] = d_hidden.data[i] * up.data[i] * silu_deriv(gate.data[i]);
        d_up.data[i] = d_hidden.data[i] * silu(gate.data[i]);
    }

    // dx = d_gate @ W_gate + d_up @ W_up
    let dx_gate = gemm(false, false, &d_gate, w_gate);
    let dx_up = gemm(false, false, &d_up, w_up);
    let mut dx = dx_gate;
    dx.add_assign(&dx_up);

    // dW_gate = d_gate^T @ x
    let dw_gate = gemm(true, false, &d_gate, x);
    // dW_up = d_up^T @ x
    let dw_up = gemm(true, false, &d_up, x);

    (dx, dw_gate, dw_up, dw_down)
}

// ════════════════════════════════════════════════════════════════════════════
// GQA Attention backward
// ════════════════════════════════════════════════════════════════════════════

/// Single-head scaled dot-product attention backward.
///
/// Given d_out [T, hd], returns (dQ [T, hd], dK [T, hd], dV [T, hd]).
pub fn sdpa_causal_bwd(
    d_out: &Mat,
    q: &Mat,
    k: &Mat,
    v: &Mat,
    attn: &Mat,
) -> (Mat, Mat, Mat) {
    let (t, hd) = (q.rows, q.cols);
    let scale = 1.0 / (hd as f64).sqrt();

    // d_attn = d_out @ V^T  [T, T]
    let d_attn = gemm(false, true, d_out, v);

    // dV = attn^T @ d_out  [T, hd]
    let dv = gemm(true, false, attn, d_out);

    // d_scores: softmax backward (each row independently)
    // d_scores_ij = attn_ij * (d_attn_ij - sum_k(attn_ik * d_attn_ik))
    let mut d_scores = Mat::zeros(t, t);
    for i in 0..t {
        let dot: f64 = (0..t).map(|j| attn.at(i, j) * d_attn.at(i, j)).sum();
        for j in 0..t {
            if j <= i {
                d_scores.data[i * t + j] = attn.at(i, j) * (d_attn.at(i, j) - dot);
            }
            // j > i: causal mask → attn = 0, so d_scores = 0
        }
    }

    // Scale d_scores
    d_scores.scale(scale);

    // dQ = d_scores @ K  [T, hd]
    let dq = gemm(false, false, &d_scores, k);
    // dK = d_scores^T @ Q  [T, hd]
    let dk = gemm(true, false, &d_scores, q);

    (dq, dk, dv)
}

/// GQA multi-head attention forward with separate Q/K/V projections.
///
/// x [N, d], W_q [n_heads*hd, d], W_k [n_kv*hd, d], W_v [n_kv*hd, d],
/// W_o [d, n_heads*hd]. No bias (Llama/Qwen style).
///
/// Returns (out [N, d], Q [N, n_heads*hd], K [N, n_kv*hd], V [N, n_kv*hd],
///          attn_weights: Vec of [n_heads, T, T] per batch item).
pub fn gqa_fwd(
    x: &Mat,
    w_q: &Mat,
    w_k: &Mat,
    w_v: &Mat,
    w_o: &Mat,
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
) -> (Mat, Mat, Mat, Mat, Vec<Vec<Mat>>) {
    let d = x.cols;
    let hd = d / n_heads;
    let n_rep = n_heads / n_kv_heads;
    let n = batch * seq_len;

    // Projections (no bias)
    let q_proj = gemm(false, true, x, w_q); // [N, n_heads*hd]
    let k_proj = gemm(false, true, x, w_k); // [N, n_kv*hd]
    let v_proj = gemm(false, true, x, w_v); // [N, n_kv*hd]

    let mut attn_out = Mat::zeros(n, n_heads * hd);
    let mut all_attns: Vec<Vec<Mat>> = Vec::new();

    for bi in 0..batch {
        let mut batch_attns = Vec::new();
        for h in 0..n_heads {
            let kv_h = h / n_rep;

            let mut q = Mat::zeros(seq_len, hd);
            let mut k = Mat::zeros(seq_len, hd);
            let mut v = Mat::zeros(seq_len, hd);
            for t in 0..seq_len {
                let row = bi * seq_len + t;
                for di in 0..hd {
                    q.data[t * hd + di] = q_proj.at(row, h * hd + di);
                    k.data[t * hd + di] = k_proj.at(row, kv_h * hd + di);
                    v.data[t * hd + di] = v_proj.at(row, kv_h * hd + di);
                }
            }

            let (head_out, attn_w) = sdpa_causal(&q, &k, &v);
            batch_attns.push(attn_w);

            for t in 0..seq_len {
                let row = bi * seq_len + t;
                for di in 0..hd {
                    attn_out.data[row * (n_heads * hd) + h * hd + di] = head_out.at(t, di);
                }
            }
        }
        all_attns.push(batch_attns);
    }

    let out = gemm(false, true, &attn_out, w_o); // [N, d]
    (out, q_proj, k_proj, v_proj, all_attns)
}

/// GQA multi-head attention backward.
///
/// Returns (dx [N, d], dW_q, dW_k, dW_v, dW_o).
pub fn gqa_bwd(
    dy: &Mat,
    x: &Mat,
    w_q: &Mat,
    w_k: &Mat,
    w_v: &Mat,
    w_o: &Mat,
    q_proj: &Mat,
    k_proj: &Mat,
    v_proj: &Mat,
    all_attns: &[Vec<Mat>],
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
) -> (Mat, Mat, Mat, Mat, Mat) {
    let d = x.cols;
    let hd = d / n_heads;
    let n_rep = n_heads / n_kv_heads;
    let n = batch * seq_len;

    // d_attn_out = dy @ W_o  [N, n_heads*hd]
    let d_attn_out = gemm(false, false, dy, w_o);

    // Reconstruct attn_out for dW_o
    let mut attn_out = Mat::zeros(n, n_heads * hd);
    // We need to recompute attn_out from Q,K,V + attns
    for bi in 0..batch {
        for h in 0..n_heads {
            let kv_h = h / n_rep;
            let mut q = Mat::zeros(seq_len, hd);
            let mut k = Mat::zeros(seq_len, hd);
            let mut v = Mat::zeros(seq_len, hd);
            for t in 0..seq_len {
                let row = bi * seq_len + t;
                for di in 0..hd {
                    q.data[t * hd + di] = q_proj.at(row, h * hd + di);
                    k.data[t * hd + di] = k_proj.at(row, kv_h * hd + di);
                    v.data[t * hd + di] = v_proj.at(row, kv_h * hd + di);
                }
            }
            let (head_out, _) = sdpa_causal(&q, &k, &v);
            for t in 0..seq_len {
                let row = bi * seq_len + t;
                for di in 0..hd {
                    attn_out.data[row * (n_heads * hd) + h * hd + di] = head_out.at(t, di);
                }
            }
        }
    }

    // dW_o = dy^T @ attn_out  [d, n_heads*hd]
    let dw_o = gemm(true, false, dy, &attn_out);

    // Per-head backward
    let mut dq_proj = Mat::zeros(n, n_heads * hd);
    let mut dk_proj = Mat::zeros(n, n_kv_heads * hd);
    let mut dv_proj = Mat::zeros(n, n_kv_heads * hd);

    for bi in 0..batch {
        for h in 0..n_heads {
            let kv_h = h / n_rep;

            let mut q = Mat::zeros(seq_len, hd);
            let mut k = Mat::zeros(seq_len, hd);
            let mut v = Mat::zeros(seq_len, hd);
            let mut d_head_out = Mat::zeros(seq_len, hd);

            for t in 0..seq_len {
                let row = bi * seq_len + t;
                for di in 0..hd {
                    q.data[t * hd + di] = q_proj.at(row, h * hd + di);
                    k.data[t * hd + di] = k_proj.at(row, kv_h * hd + di);
                    v.data[t * hd + di] = v_proj.at(row, kv_h * hd + di);
                    d_head_out.data[t * hd + di] =
                        d_attn_out.at(row, h * hd + di);
                }
            }

            let attn_w = &all_attns[bi][h];
            let (dq, dk, dv) = sdpa_causal_bwd(&d_head_out, &q, &k, &v, attn_w);

            for t in 0..seq_len {
                let row = bi * seq_len + t;
                for di in 0..hd {
                    dq_proj.data[row * (n_heads * hd) + h * hd + di] += dq.at(t, di);
                    dk_proj.data[row * (n_kv_heads * hd) + kv_h * hd + di] += dk.at(t, di);
                    dv_proj.data[row * (n_kv_heads * hd) + kv_h * hd + di] += dv.at(t, di);
                }
            }
        }
    }

    // dW_q = dq_proj^T @ x, dW_k = dk_proj^T @ x, dW_v = dv_proj^T @ x
    let dw_q = gemm(true, false, &dq_proj, x);
    let dw_k = gemm(true, false, &dk_proj, x);
    let dw_v = gemm(true, false, &dv_proj, x);

    // dx = dq_proj @ W_q + dk_proj @ W_k + dv_proj @ W_v
    let dx_q = gemm(false, false, &dq_proj, w_q);
    let dx_k = gemm(false, false, &dk_proj, w_k);
    let dx_v = gemm(false, false, &dv_proj, w_v);
    let mut dx = dx_q;
    dx.add_assign(&dx_k);
    dx.add_assign(&dx_v);

    (dx, dw_q, dw_k, dw_v, dw_o)
}

// ════════════════════════════════════════════════════════════════════════════
// Adam optimizer
// ════════════════════════════════════════════════════════════════════════════

/// Adam hyperparameters.
#[derive(Clone, Copy, Debug)]
pub struct AdamHyper {
    /// Learning rate.
    pub lr: f64,
    /// First moment decay.
    pub b1: f64,
    /// Second moment decay.
    pub b2: f64,
    /// Epsilon for numerical stability.
    pub eps: f64,
    /// Weight decay (decoupled / AdamW).
    pub wd: f64,
}

impl Default for AdamHyper {
    fn default() -> Self {
        Self { lr: 1e-3, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.0 }
    }
}

/// One Adam(W) update at step t (t >= 1).
pub fn adam_step(p: &mut [f64], g: &[f64], m: &mut [f64], v: &mut [f64], t: u32, h: AdamHyper) {
    let bc1 = 1.0 - h.b1.powi(t as i32);
    let bc2 = 1.0 - h.b2.powi(t as i32);
    let step = h.lr / bc1;
    for i in 0..p.len() {
        m[i] = h.b1 * m[i] + (1.0 - h.b1) * g[i];
        v[i] = h.b2 * v[i] + (1.0 - h.b2) * g[i] * g[i];
        p[i] = p[i] * (1.0 - h.lr * h.wd) - step * m[i] / (v[i].sqrt() / bc2.sqrt() + h.eps);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Finite difference gradient verification
// ════════════════════════════════════════════════════════════════════════════

/// Relative error between analytic and numeric gradients, with an absolute
/// floor for near-zero entries.
pub fn rel_err(analytic: &[f64], numeric: &[f64]) -> f64 {
    analytic
        .iter()
        .zip(numeric)
        .map(|(a, n)| (a - n).abs() / a.abs().max(n.abs()).max(1e-3))
        .fold(0.0, f64::max)
}

/// Central finite difference: df/dx_i for each coordinate.
pub fn num_grad(x: &mut [f64], f: &mut dyn FnMut(&[f64]) -> f64) -> Vec<f64> {
    let eps = 1e-5;
    (0..x.len())
        .map(|i| {
            let orig = x[i];
            x[i] = orig + eps;
            let fp = f(x);
            x[i] = orig - eps;
            let fm = f(x);
            x[i] = orig;
            (fp - fm) / (2.0 * eps)
        })
        .collect()
}

// ════════════════════════════════════════════════════════════════════════════
// Simple deterministic RNG for reproducible tests
// ════════════════════════════════════════════════════════════════════════════

/// Minimal xoshiro256** RNG for reproducible tests (no external deps).
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Seed the RNG.
    pub fn new(seed: u64) -> Self {
        // SplitMix64 to initialize state from a single seed.
        let mut z = seed;
        let mut s = [0u64; 4];
        for si in &mut s {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut r = z;
            r = (r ^ (r >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            r = (r ^ (r >> 27)).wrapping_mul(0x94d049bb133111eb);
            *si = r ^ (r >> 31);
        }
        Self { s }
    }

    /// Next u64.
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform f64 in [lo, hi).
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }

    /// Random Mat with elements in [-scale, scale].
    pub fn rand_mat(&mut self, rows: usize, cols: usize, scale: f64) -> Mat {
        Mat::from_vec(
            rows,
            cols,
            (0..rows * cols).map(|_| self.uniform(-scale, scale)).collect(),
        )
    }

    /// Random Vec<f64> with elements in [-scale, scale].
    pub fn rand_vec(&mut self, len: usize, scale: f64) -> Vec<f64> {
        (0..len).map(|_| self.uniform(-scale, scale)).collect()
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Tests — CPU-only gradient verification
// ════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_transposes_agree() {
        let mut rng = Rng::new(3);
        let a = rng.rand_mat(2, 3, 1.0);
        let b = rng.rand_mat(3, 4, 1.0);
        let c = gemm(false, false, &a, &b);
        // Build transposes manually
        let at = a.transpose();
        let bt = b.transpose();
        assert_eq!(gemm(true, false, &at, &b), c);
        assert_eq!(gemm(false, true, &a, &bt), c);
        assert_eq!(gemm(true, true, &at, &bt), c);
    }

    #[test]
    fn linear_backward_matches_finite_differences() {
        let mut rng = Rng::new(42);
        let (n, din, dout) = (3, 5, 4);
        let x = rng.rand_mat(n, din, 1.0);
        let w = rng.rand_mat(dout, din, 1.0);
        let b: Vec<f64> = rng.rand_vec(dout, 0.5);
        let wh = rng.rand_mat(n, dout, 1.0); // dL/dy weight

        let probe = |x: &Mat, w: &Mat, b: &[f64]| -> f64 {
            let y = linear_fwd(x, w, b);
            y.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        };

        let dy = wh.clone();
        let (dx, dw, db) = linear_bwd(&x, &w, &dy);

        // Check dx
        let mut xd = x.data.clone();
        let n_dx = num_grad(&mut xd, &mut |v| {
            probe(&Mat::from_vec(n, din, v.to_vec()), &w, &b)
        });
        assert!(rel_err(&dx.data, &n_dx) < 1e-6, "dx");

        // Check dw
        let mut wd = w.data.clone();
        let n_dw = num_grad(&mut wd, &mut |v| {
            probe(&x, &Mat::from_vec(dout, din, v.to_vec()), &b)
        });
        assert!(rel_err(&dw.data, &n_dw) < 1e-6, "dw");

        // Check db
        let mut bd = b.clone();
        let n_db = num_grad(&mut bd, &mut |v| probe(&x, &w, v));
        assert!(rel_err(&db.data, &n_db) < 1e-6, "db");
    }

    #[test]
    fn layernorm_backward_matches_finite_differences() {
        let mut rng = Rng::new(17);
        let (n, d) = (4, 6);
        let eps = 1e-5;
        let x = rng.rand_mat(n, d, 2.0);
        let gain = rng.rand_vec(d, 1.0);
        let bias = rng.rand_vec(d, 0.5);
        let wh = rng.rand_mat(n, d, 1.0);

        let probe_x = |x: &Mat| -> f64 {
            let (y, _, _) = layernorm_fwd(x, &gain, &bias, eps);
            y.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        };

        let (_, mean, rstd) = layernorm_fwd(&x, &gain, &bias, eps);
        let (dx, dgain, dbias) = layernorm_bwd(&wh, &x, &mean, &rstd, &gain);

        // Check dx
        let mut xd = x.data.clone();
        let n_dx = num_grad(&mut xd, &mut |v| {
            probe_x(&Mat::from_vec(n, d, v.to_vec()))
        });
        let e = rel_err(&dx.data, &n_dx);
        assert!(e < 1e-5, "layernorm dx: rel err {e:e}");

        // Check dgain
        let mut gd = gain.clone();
        let n_dg = num_grad(&mut gd, &mut |v| {
            let (y, _, _) = layernorm_fwd(&x, v, &bias, eps);
            y.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        });
        let e = rel_err(&dgain, &n_dg);
        assert!(e < 1e-5, "layernorm dgain: rel err {e:e}");

        // Check dbias
        let mut bd = bias.clone();
        let n_db = num_grad(&mut bd, &mut |v| {
            let (y, _, _) = layernorm_fwd(&x, &gain, v, eps);
            y.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        });
        let e = rel_err(&dbias, &n_db);
        assert!(e < 1e-5, "layernorm dbias: rel err {e:e}");
    }

    #[test]
    fn rmsnorm_backward_matches_finite_differences() {
        let mut rng = Rng::new(29);
        let (n, d) = (3, 5);
        let eps = 1e-5;
        let x = rng.rand_mat(n, d, 2.0);
        let gain = rng.rand_vec(d, 1.0);
        let wh = rng.rand_mat(n, d, 1.0);

        let probe_x = |x: &Mat| -> f64 {
            let (y, _) = rmsnorm_fwd(x, &gain, eps);
            y.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        };

        let (_, rstd) = rmsnorm_fwd(&x, &gain, eps);
        let (dx, dgain) = rmsnorm_bwd(&wh, &x, &rstd, &gain);

        let mut xd = x.data.clone();
        let n_dx = num_grad(&mut xd, &mut |v| {
            probe_x(&Mat::from_vec(n, d, v.to_vec()))
        });
        let e = rel_err(&dx.data, &n_dx);
        assert!(e < 1e-5, "rmsnorm dx: rel err {e:e}");

        let mut gd = gain.clone();
        let n_dg = num_grad(&mut gd, &mut |v| {
            let (y, _) = rmsnorm_fwd(&x, v, eps);
            y.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        });
        let e = rel_err(&dgain, &n_dg);
        assert!(e < 1e-5, "rmsnorm dgain: rel err {e:e}");
    }

    #[test]
    fn gelu_backward_matches_finite_differences() {
        let mut rng = Rng::new(5);
        let n = 20;
        let x: Vec<f64> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let dy: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();

        let analytic: Vec<f64> = x.iter().zip(&dy).map(|(&xi, &dyi)| dyi * gelu_deriv(xi)).collect();

        let mut xd = x.clone();
        let numeric = num_grad(&mut xd, &mut |v| {
            v.iter().zip(&dy).map(|(&vi, &dyi)| dyi * gelu(vi)).sum()
        });

        let e = rel_err(&analytic, &numeric);
        assert!(e < 1e-5, "gelu backward: rel err {e:e}");
    }

    #[test]
    fn silu_backward_matches_finite_differences() {
        let mut rng = Rng::new(13);
        let n = 20;
        let x: Vec<f64> = (0..n).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let dy: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();

        let analytic: Vec<f64> = x.iter().zip(&dy).map(|(&xi, &dyi)| dyi * silu_deriv(xi)).collect();

        let mut xd = x.clone();
        let numeric = num_grad(&mut xd, &mut |v| {
            v.iter().zip(&dy).map(|(&vi, &dyi)| dyi * silu(vi)).sum()
        });

        let e = rel_err(&analytic, &numeric);
        assert!(e < 1e-5, "silu backward: rel err {e:e}");
    }

    #[test]
    fn softmax_ce_backward_matches_finite_differences() {
        let mut rng = Rng::new(11);
        let (n, v) = (4, 7);
        let logits = rng.rand_mat(n, v, 3.0);
        let targets = [2, -1, 6, 0];
        let scale = 1.0 / 3.0;

        let (_, d) = softmax_ce(&logits, &targets, scale);
        let mut xd = logits.data.clone();
        let numeric = num_grad(&mut xd, &mut |vv| {
            let (rows, _) = softmax_ce(&Mat::from_vec(n, v, vv.to_vec()), &targets, scale);
            rows.iter().sum::<f64>() * scale
        });
        let e = rel_err(&d.data, &numeric);
        assert!(e < 1e-6, "softmax-CE dlogits: rel err {e:e}");
        // Ignored row must have zero grad
        assert!(
            d.data[v..2 * v].iter().all(|&x| x == 0.0),
            "ignored row must have zero grad"
        );
    }

    #[test]
    fn swiglu_backward_matches_finite_differences() {
        let mut rng = Rng::new(31);
        let n = 20;
        let gate: Vec<f64> = (0..n).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let up: Vec<f64> = (0..n).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let dy: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();

        let (d_gate, d_up) = swiglu_bwd_vec(&gate, &up, &dy);

        // Finite diff for gate
        let mut gd = gate.clone();
        let n_dg = num_grad(&mut gd, &mut |g| {
            swiglu_fwd_vec(g, &up)
                .iter()
                .zip(&dy)
                .map(|(o, d)| o * d)
                .sum()
        });
        let e = rel_err(&d_gate, &n_dg);
        assert!(e < 1e-5, "swiglu d_gate: rel err {e:e}");

        // Finite diff for up
        let mut ud = up.clone();
        let n_du = num_grad(&mut ud, &mut |u| {
            swiglu_fwd_vec(&gate, u)
                .iter()
                .zip(&dy)
                .map(|(o, d)| o * d)
                .sum()
        });
        let e = rel_err(&d_up, &n_du);
        assert!(e < 1e-5, "swiglu d_up: rel err {e:e}");
    }

    #[test]
    fn swiglu_mlp_backward_matches_finite_differences() {
        let mut rng = Rng::new(53);
        let (n, d, d_ff) = (3, 8, 12);
        let x = rng.rand_mat(n, d, 1.0);
        let w_gate = rng.rand_mat(d_ff, d, 0.5);
        let w_up = rng.rand_mat(d_ff, d, 0.5);
        let w_down = rng.rand_mat(d, d_ff, 0.5);
        let wh = rng.rand_mat(n, d, 1.0);

        let probe = |x: &Mat, wg: &Mat, wu: &Mat, wd: &Mat| -> f64 {
            let (out, _, _, _) = swiglu_mlp_fwd(x, wg, wu, wd);
            out.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        };

        let (_, gate, up, _) = swiglu_mlp_fwd(&x, &w_gate, &w_up, &w_down);
        let (dx, dw_gate, dw_up, dw_down) =
            swiglu_mlp_bwd(&wh, &x, &w_gate, &w_up, &w_down, &gate, &up);

        // Check dx
        let mut xd = x.data.clone();
        let n_dx = num_grad(&mut xd, &mut |v| {
            probe(&Mat::from_vec(n, d, v.to_vec()), &w_gate, &w_up, &w_down)
        });
        let e = rel_err(&dx.data, &n_dx);
        assert!(e < 1e-4, "swiglu_mlp dx: rel err {e:e}");

        // Check dW_gate
        let mut wgd = w_gate.data.clone();
        let n_dwg = num_grad(&mut wgd, &mut |v| {
            probe(&x, &Mat::from_vec(d_ff, d, v.to_vec()), &w_up, &w_down)
        });
        let e = rel_err(&dw_gate.data, &n_dwg);
        assert!(e < 1e-4, "swiglu_mlp dW_gate: rel err {e:e}");

        // Check dW_up
        let mut wud = w_up.data.clone();
        let n_dwu = num_grad(&mut wud, &mut |v| {
            probe(&x, &w_gate, &Mat::from_vec(d_ff, d, v.to_vec()), &w_down)
        });
        let e = rel_err(&dw_up.data, &n_dwu);
        assert!(e < 1e-4, "swiglu_mlp dW_up: rel err {e:e}");

        // Check dW_down
        let mut wdd = w_down.data.clone();
        let n_dwd = num_grad(&mut wdd, &mut |v| {
            probe(&x, &w_gate, &w_up, &Mat::from_vec(d, d_ff, v.to_vec()))
        });
        let e = rel_err(&dw_down.data, &n_dwd);
        assert!(e < 1e-4, "swiglu_mlp dW_down: rel err {e:e}");
    }

    #[test]
    fn sdpa_causal_backward_matches_finite_differences() {
        let mut rng = Rng::new(67);
        let (t, hd) = (4, 6);
        let q = rng.rand_mat(t, hd, 1.0);
        let k = rng.rand_mat(t, hd, 1.0);
        let v = rng.rand_mat(t, hd, 1.0);
        let wh = rng.rand_mat(t, hd, 1.0);

        let (_, attn) = sdpa_causal(&q, &k, &v);
        let (dq, dk, dv) = sdpa_causal_bwd(&wh, &q, &k, &v, &attn);

        // Finite diff for Q
        let mut qd = q.data.clone();
        let n_dq = num_grad(&mut qd, &mut |vv| {
            let (out, _) = sdpa_causal(&Mat::from_vec(t, hd, vv.to_vec()), &k, &v);
            out.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        });
        let e = rel_err(&dq.data, &n_dq);
        assert!(e < 1e-4, "sdpa dQ: rel err {e:e}");

        // Finite diff for K
        let mut kd = k.data.clone();
        let n_dk = num_grad(&mut kd, &mut |vv| {
            let (out, _) = sdpa_causal(&q, &Mat::from_vec(t, hd, vv.to_vec()), &v);
            out.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        });
        let e = rel_err(&dk.data, &n_dk);
        assert!(e < 1e-4, "sdpa dK: rel err {e:e}");

        // Finite diff for V
        let mut vd = v.data.clone();
        let n_dv = num_grad(&mut vd, &mut |vv| {
            let (out, _) = sdpa_causal(&q, &k, &Mat::from_vec(t, hd, vv.to_vec()));
            out.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        });
        let e = rel_err(&dv.data, &n_dv);
        assert!(e < 1e-4, "sdpa dV: rel err {e:e}");
    }

    #[test]
    fn gqa_backward_matches_finite_differences() {
        let mut rng = Rng::new(89);
        let (batch, seq_len, n_heads, n_kv_heads) = (1, 3, 4, 2);
        let d = 8;
        let hd = d / n_heads; // 2
        let n = batch * seq_len;

        let x = rng.rand_mat(n, d, 0.5);
        let w_q = rng.rand_mat(n_heads * hd, d, 0.3);
        let w_k = rng.rand_mat(n_kv_heads * hd, d, 0.3);
        let w_v = rng.rand_mat(n_kv_heads * hd, d, 0.3);
        let w_o = rng.rand_mat(d, n_heads * hd, 0.3);
        let wh = rng.rand_mat(n, d, 1.0);

        let probe = |x: &Mat, wq: &Mat, wk: &Mat, wv: &Mat, wo: &Mat| -> f64 {
            let (out, _, _, _, _) =
                gqa_fwd(x, wq, wk, wv, wo, batch, seq_len, n_heads, n_kv_heads);
            out.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        };

        let (_, q_proj, k_proj, v_proj, all_attns) =
            gqa_fwd(&x, &w_q, &w_k, &w_v, &w_o, batch, seq_len, n_heads, n_kv_heads);
        let (dx, dw_q, dw_k, dw_v, dw_o) = gqa_bwd(
            &wh, &x, &w_q, &w_k, &w_v, &w_o, &q_proj, &k_proj, &v_proj,
            &all_attns, batch, seq_len, n_heads, n_kv_heads,
        );

        // Check dx
        let mut xd = x.data.clone();
        let n_dx = num_grad(&mut xd, &mut |v| {
            probe(&Mat::from_vec(n, d, v.to_vec()), &w_q, &w_k, &w_v, &w_o)
        });
        let e = rel_err(&dx.data, &n_dx);
        assert!(e < 1e-3, "gqa dx: rel err {e:e}");

        // Check dW_q
        let mut wqd = w_q.data.clone();
        let n_dwq = num_grad(&mut wqd, &mut |v| {
            probe(
                &x,
                &Mat::from_vec(n_heads * hd, d, v.to_vec()),
                &w_k,
                &w_v,
                &w_o,
            )
        });
        let e = rel_err(&dw_q.data, &n_dwq);
        assert!(e < 1e-3, "gqa dW_q: rel err {e:e}");

        // Check dW_k
        let mut wkd = w_k.data.clone();
        let n_dwk = num_grad(&mut wkd, &mut |v| {
            probe(
                &x,
                &w_q,
                &Mat::from_vec(n_kv_heads * hd, d, v.to_vec()),
                &w_v,
                &w_o,
            )
        });
        let e = rel_err(&dw_k.data, &n_dwk);
        assert!(e < 1e-3, "gqa dW_k: rel err {e:e}");

        // Check dW_v
        let mut wvd = w_v.data.clone();
        let n_dwv = num_grad(&mut wvd, &mut |v| {
            probe(
                &x,
                &w_q,
                &w_k,
                &Mat::from_vec(n_kv_heads * hd, d, v.to_vec()),
                &w_o,
            )
        });
        let e = rel_err(&dw_v.data, &n_dwv);
        assert!(e < 1e-3, "gqa dW_v: rel err {e:e}");

        // Check dW_o
        let mut wod = w_o.data.clone();
        let n_dwo = num_grad(&mut wod, &mut |v| {
            probe(&x, &w_q, &w_k, &w_v, &Mat::from_vec(d, n_heads * hd, v.to_vec()))
        });
        let e = rel_err(&dw_o.data, &n_dwo);
        assert!(e < 1e-3, "gqa dW_o: rel err {e:e}");
    }

    #[test]
    fn gqa_mqa_single_kv_head() {
        // MQA: n_kv_heads=1, all Q heads share the same KV
        let mut rng = Rng::new(101);
        let (batch, seq_len, n_heads, n_kv_heads) = (1, 3, 4, 1);
        let d = 8;
        let hd = d / n_heads;
        let n = batch * seq_len;

        let x = rng.rand_mat(n, d, 0.5);
        let w_q = rng.rand_mat(n_heads * hd, d, 0.3);
        let w_k = rng.rand_mat(n_kv_heads * hd, d, 0.3);
        let w_v = rng.rand_mat(n_kv_heads * hd, d, 0.3);
        let w_o = rng.rand_mat(d, n_heads * hd, 0.3);
        let wh = rng.rand_mat(n, d, 1.0);

        let (_, q_proj, k_proj, v_proj, all_attns) =
            gqa_fwd(&x, &w_q, &w_k, &w_v, &w_o, batch, seq_len, n_heads, n_kv_heads);
        let (dx, _, _, _, _) = gqa_bwd(
            &wh, &x, &w_q, &w_k, &w_v, &w_o, &q_proj, &k_proj, &v_proj,
            &all_attns, batch, seq_len, n_heads, n_kv_heads,
        );

        let mut xd = x.data.clone();
        let n_dx = num_grad(&mut xd, &mut |v| {
            let (out, _, _, _, _) = gqa_fwd(
                &Mat::from_vec(n, d, v.to_vec()),
                &w_q, &w_k, &w_v, &w_o,
                batch, seq_len, n_heads, n_kv_heads,
            );
            out.data.iter().zip(&wh.data).map(|(a, b)| a * b).sum()
        });
        let e = rel_err(&dx.data, &n_dx);
        assert!(e < 1e-3, "gqa mqa dx: rel err {e:e}");
    }

    #[test]
    fn adam_first_step_is_lr_sign() {
        let h = AdamHyper { lr: 0.01, ..Default::default() };
        let mut p = vec![1.0, -2.0, 0.5];
        let g = vec![0.3, -4.0, 1e-3];
        let (mut m, mut v) = (vec![0.0; 3], vec![0.0; 3]);
        adam_step(&mut p, &g, &mut m, &mut v, 1, h);
        // First step with default betas: m_hat = g, v_hat = g^2 -> step ~= lr * sign(g)
        let want = [1.0 - 0.01, -2.0 + 0.01, 0.5 - 0.01];
        for (a, b) in p.iter().zip(want) {
            assert!((a - b).abs() < 1e-7, "{a} vs {b}");
        }
    }

    #[test]
    fn erf_matches_known_values() {
        // erf(0) = 0, erf(inf) = 1, erf(-inf) = -1
        assert!((erf(0.0)).abs() < 1e-10);
        assert!((erf(5.0) - 1.0).abs() < 1e-6);
        assert!((erf(-5.0) + 1.0).abs() < 1e-6);
        // erf(1) ~ 0.8427
        assert!((erf(1.0) - 0.8427007929).abs() < 1e-6);
    }

    #[test]
    fn causal_attention_basic() {
        // Simple test: single-head attention on a 3-token sequence
        let mut rng = Rng::new(77);
        let (t, hd) = (3, 4);
        let q = rng.rand_mat(t, hd, 1.0);
        let k = rng.rand_mat(t, hd, 1.0);
        let v = rng.rand_mat(t, hd, 1.0);
        let (out, attn) = sdpa_causal(&q, &k, &v);
        assert_eq!(out.rows, t);
        assert_eq!(out.cols, hd);
        assert_eq!(attn.rows, t);
        assert_eq!(attn.cols, t);
        // Causal: first row attends only to position 0 -> attn[0, 0] = 1.0
        assert!((attn.at(0, 0) - 1.0).abs() < 1e-10, "first row must attend only to pos 0");
        // All attention rows must sum to 1
        for r in 0..t {
            let sum: f64 = (0..t).map(|c| attn.at(r, c)).sum();
            assert!((sum - 1.0).abs() < 1e-10, "attn row {r} sums to {sum}");
        }
    }

    #[test]
    fn rng_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }
}
