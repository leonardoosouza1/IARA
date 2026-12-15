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
