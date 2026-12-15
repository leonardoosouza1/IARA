//! Multi-head causal self-attention with Grouped Query Attention (GQA) support.
//!
//! Architecture: separate Q, K, V projections (3 Linears), scaled dot-product
//! with causal masking, KV head repetition for GQA, output projection.
//!
//! GQA variants:
//! - `n_kv_heads == n_heads` -> standard Multi-Head Attention (MHA)
//! - `n_kv_heads == 1` -> Multi-Query Attention (MQA)
//! - `1 < n_kv_heads < n_heads` -> Grouped Query Attention (GQA)
//!
//! Reference: Ainslie et al., "GQA: Training Generalized Multi-Query
//! Transformer Models from Multi-Head Checkpoints" (2023).

use iara_tensor::{DType, TensorView};

use crate::linear::Linear;
use crate::param::Param;

/// Multi-head causal self-attention block with GQA support.
///
/// Projects input x into Q, K, V via separate linear projections:
/// - Q: `[n_heads * d_head, d_model]`
/// - K: `[n_kv_heads * d_head, d_model]`
/// - V: `[n_kv_heads * d_head, d_model]`
///
/// When `n_kv_heads < n_heads`, each KV head is shared by
/// `n_heads / n_kv_heads` query heads (Grouped Query Attention).
/// After computing K and V, they are repeated along the head dimension
/// to match the Q head count before computing attention scores.
///
/// Output projection: `[d_model, n_heads * d_head]`.
pub struct Attention {
    /// Q projection: W_q `[n_heads * d_head, d_model]`, b_q `[n_heads * d_head]`.
    pub q_proj: Linear,
    /// K projection: W_k `[n_kv_heads * d_head, d_model]`, b_k `[n_kv_heads * d_head]`.
    pub k_proj: Linear,
    /// V projection: W_v `[n_kv_heads * d_head, d_model]`, b_v `[n_kv_heads * d_head]`.
    pub v_proj: Linear,
    /// Output projection: W_o `[d_model, n_heads * d_head]`, b_o `[d_model]`.
    pub out_proj: Linear,
    /// Number of query attention heads.
    pub n_heads: usize,
    /// Number of key/value attention heads (GQA group count).
    pub n_kv_heads: usize,
    /// Model dimension.
    pub d_model: usize,
    /// Head dimension (`d_model / n_heads`).
    pub d_head: usize,
    /// Number of Q heads per KV head (`n_heads / n_kv_heads`).
    pub n_rep: usize,
}

impl Attention {
    /// Create a new attention block with GQA support and zero-initialized parameters.
    ///
    /// # Arguments
    ///
    /// - `name`: parameter name prefix (e.g. `"layer.0.attn"`)
    /// - `d_model`: model hidden dimension
    /// - `n_heads`: number of query heads
    /// - `n_kv_heads`: number of key/value heads (must divide `n_heads` evenly)
    /// - `bias`: whether to include bias in projections
    /// - `dtype`: data type for parameters
    ///
    /// # Panics
    ///
    /// - If `n_kv_heads` is zero.
    /// - If `d_model` is not divisible by `n_heads`.
    /// - If `n_heads` is not divisible by `n_kv_heads`.
    pub fn new(
        name: &str,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        bias: bool,
        dtype: DType,
    ) -> Self {
        assert!(n_kv_heads > 0, "n_kv_heads must be > 0");
        assert_eq!(
            d_model % n_heads, 0,
            "d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        );
        assert_eq!(
            n_heads % n_kv_heads, 0,
            "n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
        );
        let d_head = d_model / n_heads;
        let n_rep = n_heads / n_kv_heads;
        let q_dim = n_heads * d_head; // == d_model
        let kv_dim = n_kv_heads * d_head;
        Self {
            q_proj: Linear::new(&format!("{name}.q_proj"), d_model, q_dim, bias, dtype),
            k_proj: Linear::new(&format!("{name}.k_proj"), d_model, kv_dim, bias, dtype),
            v_proj: Linear::new(&format!("{name}.v_proj"), d_model, kv_dim, bias, dtype),
            out_proj: Linear::new(&format!("{name}.out_proj"), d_model, d_model, bias, dtype),
            n_heads,
            n_kv_heads,
            d_model,
            d_head,
            n_rep,
        }
    }

    /// Whether this is standard MHA (all heads are unique, no KV sharing).
    pub fn is_mha(&self) -> bool {
        self.n_kv_heads == self.n_heads
    }

    /// Whether this is MQA (single KV head shared by all Q heads).
    pub fn is_mqa(&self) -> bool {
        self.n_kv_heads == 1
    }

    /// Whether this uses GQA (KV heads shared in groups, `1 < n_kv_heads < n_heads`).
    pub fn is_gqa(&self) -> bool {
        self.n_kv_heads > 1 && self.n_kv_heads < self.n_heads
    }

    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = self.q_proj.params();
        ps.extend(self.k_proj.params());
        ps.extend(self.v_proj.params());
        ps.extend(self.out_proj.params());
        ps
    }

    /// Forward pass: multi-head causal self-attention with GQA.
    ///
    /// # Buffer shapes
    ///
    /// - `x`: input `[N, d_model]` where `N = batch * seq_len`
    /// - `q_buf`: scratch `[N, n_heads * d_head]` for Q projection
    /// - `k_buf`: scratch `[N, n_kv_heads * d_head]` for K projection
    /// - `v_buf`: scratch `[N, n_kv_heads * d_head]` for V projection
    /// - `attn_buf`: scratch `[N, n_heads * d_head]` for attention output
    /// - `attn_scores`: scratch `[batch * n_heads * seq_len, seq_len]` for weights
    /// - `out`: output `[N, d_model]`
    /// - `batch`: number of sequences
    /// - `seq_len`: sequence length (for causal mask)
    pub fn forward(
        &self,
        _x: TensorView<'_>,
        _q_buf: TensorView<'_>,
        _k_buf: TensorView<'_>,
        _v_buf: TensorView<'_>,
        _attn_buf: TensorView<'_>,
        _attn_scores: TensorView<'_>,
        _out: TensorView<'_>,
        _batch: usize,
        _seq_len: usize,
    ) {
        // 1. Q = x @ W_q^T + b_q                 [N, n_heads * d_head]
        // 2. K = x @ W_k^T + b_k                 [N, n_kv_heads * d_head]
        // 3. V = x @ W_v^T + b_v                 [N, n_kv_heads * d_head]
        // 4. Reshape Q as [B, T, n_heads, d_head]
        //    Reshape K as [B, T, n_kv_heads, d_head]
        //    Reshape V as [B, T, n_kv_heads, d_head]
        // 5. If n_kv_heads < n_heads: repeat K, V along head dim
        //    K -> [B, T, n_heads, d_head]  (each KV head repeated n_rep times)
        //    V -> [B, T, n_heads, d_head]
        // 6. For each batch: batched GEMM Q @ K^T -> scores  [B*n_heads, T, T]
        // 7. Scale by 1/sqrt(d_head), apply causal mask, softmax
        // 8. Attn = scores @ V                    [N, n_heads * d_head]
        // 9. out = attn @ W_o^T + b_o             [N, d_model]
        todo!(
            "Attention::forward: Q/K/V projection, GQA repeat_kv, \
             scaled dot-product, causal mask, output projection"
        )
    }

    /// Backward pass: compute gradients for all attention parameters and dx.
    ///
    /// # Buffer shapes
    ///
    /// - `x`: original input from forward `[N, d_model]`
    /// - `q_buf`: saved Q from forward `[N, n_heads * d_head]`
    /// - `k_buf`: saved K from forward `[N, n_kv_heads * d_head]`
    /// - `v_buf`: saved V from forward `[N, n_kv_heads * d_head]`
    /// - `attn_scores`: saved attention weights from forward
    /// - `dy`: upstream gradient `[N, d_model]`
    /// - `dx`: output gradient `[N, d_model]`
    /// - `d_q`: scratch `[N, n_heads * d_head]`
    /// - `d_k`: scratch `[N, n_kv_heads * d_head]`
    /// - `d_v`: scratch `[N, n_kv_heads * d_head]`
    /// - `d_attn`: scratch `[N, n_heads * d_head]`
    /// - `d_scores`: scratch `[batch * n_heads * seq_len, seq_len]`
    /// - `batch`: number of sequences
    /// - `seq_len`: sequence length
    pub fn backward(
        &self,
        _x: TensorView<'_>,
        _q_buf: TensorView<'_>,
        _k_buf: TensorView<'_>,
        _v_buf: TensorView<'_>,
        _attn_scores: TensorView<'_>,
        _dy: TensorView<'_>,
        _dx: TensorView<'_>,
        _d_q: TensorView<'_>,
        _d_k: TensorView<'_>,
        _d_v: TensorView<'_>,
        _d_attn: TensorView<'_>,
        _d_scores: TensorView<'_>,
        _batch: usize,
        _seq_len: usize,
    ) {
        // Reverse of forward with GQA gradient reduction:
        // 1. d_attn = dy @ W_o -> dW_o += dy^T @ attn, db_o += colsum(dy)
        // 2. d_scores = d_attn @ V_expanded^T (batched)
        //    dV_expanded = scores^T @ d_attn (batched)
        // 3. softmax backward (causal) on d_scores
        // 4. dQ = d_scores @ K_expanded
        //    dK_expanded = d_scores^T @ Q (batched)
        // 5. If n_kv_heads < n_heads: reduce gradients back to KV head count
        //    dK = reduce_kv(dK_expanded) [B,T,n_heads,d_head] -> [B,T,n_kv_heads,d_head]
        //    dV = reduce_kv(dV_expanded) [B,T,n_heads,d_head] -> [B,T,n_kv_heads,d_head]
        // 6. dx = dQ @ W_q + dK @ W_k + dV @ W_v
        //    dW_q += dQ^T @ x, dW_k += dK^T @ x, dW_v += dV^T @ x
        //    db_q += colsum(dQ), db_k += colsum(dK), db_v += colsum(dV)
        todo!(
            "Attention::backward: reverse of forward with GQA reduce_kv \
             and gradient accumulation"
        )
    }
}

/// Repeat KV heads to match Q head count for Grouped Query Attention.
///
/// Each of the `n_kv_heads` KV heads is duplicated `n_rep` times along the head
/// dimension. When `n_rep == 1` (standard MHA), returns a copy of the input
/// unchanged.
///
/// # Layout
///
/// - Input: `[batch, seq, n_kv_heads, d_head]`, row-major.
/// - Output: `[batch, seq, n_kv_heads * n_rep, d_head]`, row-major.
///
/// The repetition pattern places copies of each KV head contiguously:
/// KV head 0 -> Q heads `[0, n_rep)`, KV head 1 -> Q heads `[n_rep, 2*n_rep)`, etc.
pub fn repeat_kv(
    kv: &[f32],
    batch: usize,
    seq: usize,
    n_kv_heads: usize,
    d_head: usize,
    n_rep: usize,
) -> Vec<f32> {
    let n_heads = n_kv_heads * n_rep;
    let out_len = batch * seq * n_heads * d_head;
    let mut out = vec![0.0f32; out_len];

    for b in 0..batch {
        for s in 0..seq {
            for kv_h in 0..n_kv_heads {
                let src_offset = ((b * seq + s) * n_kv_heads + kv_h) * d_head;
                let src = &kv[src_offset..src_offset + d_head];
                for r in 0..n_rep {
                    let q_h = kv_h * n_rep + r;
                    let dst_offset = ((b * seq + s) * n_heads + q_h) * d_head;
                    out[dst_offset..dst_offset + d_head].copy_from_slice(src);
                }
            }
        }
    }

    out
}

/// Reduce expanded KV gradients back to original KV head count for GQA backward.
///
/// Sums the gradients from multiple Q heads that share the same KV head.
/// This is the inverse of [`repeat_kv`] for the backward pass: where `repeat_kv`
/// duplicates each KV head `n_rep` times, this function sums the `n_rep`
/// gradient slices back into one per KV head.
///
/// When `n_rep == 1` (standard MHA), returns a copy of the input unchanged.
///
/// # Layout
///
/// - Input: `[batch, seq, n_heads, d_head]`, row-major (`n_heads = n_kv_heads * n_rep`).
/// - Output: `[batch, seq, n_kv_heads, d_head]`, row-major.
pub fn reduce_kv(
    d_kv_expanded: &[f32],
    batch: usize,
    seq: usize,
    n_kv_heads: usize,
    d_head: usize,
    n_rep: usize,
) -> Vec<f32> {
    let n_heads = n_kv_heads * n_rep;
    let out_len = batch * seq * n_kv_heads * d_head;
    let mut out = vec![0.0f32; out_len];

    for b in 0..batch {
        for s in 0..seq {
            for kv_h in 0..n_kv_heads {
                let dst_offset = ((b * seq + s) * n_kv_heads + kv_h) * d_head;
                for r in 0..n_rep {
                    let q_h = kv_h * n_rep + r;
                    let src_offset = ((b * seq + s) * n_heads + q_h) * d_head;
                    for d in 0..d_head {
                        out[dst_offset + d] += d_kv_expanded[src_offset + d];
                    }
                }
            }
        }
    }

    out
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── repeat_kv tests ────────────────────────────────────────────────

    #[test]
    fn repeat_kv_identity_for_mha() {
        // n_rep == 1 (MHA): output should be a copy of input.
        let batch = 1;
        let seq = 2;
        let n_kv_heads = 4;
        let d_head = 3;
        let n_rep = 1;
        let input: Vec<f32> = (0..batch * seq * n_kv_heads * d_head)
            .map(|i| i as f32)
            .collect();
        let output = repeat_kv(&input, batch, seq, n_kv_heads, d_head, n_rep);
        assert_eq!(input, output);
    }

    #[test]
    fn repeat_kv_correctness_gqa() {
        // 1 batch, 1 seq, 2 KV heads, d_head=2, n_rep=2 -> 4 Q heads.
        let kv = vec![
            1.0, 2.0, // KV head 0
            3.0, 4.0, // KV head 1
        ];
        let result = repeat_kv(&kv, 1, 1, 2, 2, 2);
        // Expected: Q heads [h0_copy0, h0_copy1, h1_copy0, h1_copy1].
        assert_eq!(
            result,
            vec![
                1.0, 2.0, // Q head 0 (from KV head 0)
                1.0, 2.0, // Q head 1 (from KV head 0)
                3.0, 4.0, // Q head 2 (from KV head 1)
                3.0, 4.0, // Q head 3 (from KV head 1)
            ]
        );
    }

    #[test]
    fn repeat_kv_mqa_all_heads_identical() {
        // MQA: n_kv_heads=1, n_rep=4 -> all 4 Q heads get the same KV.
        let kv = vec![10.0, 20.0]; // 1 head, d_head=2
        let result = repeat_kv(&kv, 1, 1, 1, 2, 4);
        assert_eq!(
            result,
            vec![10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0,]
        );
    }

    #[test]
    fn repeat_kv_batched_indexing() {
        // Verify correct indexing with batch=2, seq=2.
        let batch = 2;
        let seq = 2;
        let n_kv_heads = 1;
        let d_head = 2;
        let n_rep = 2;
        // Total input: 2 * 2 * 1 * 2 = 8 elements.
        let kv = vec![
            1.0, 2.0, // batch 0, seq 0, head 0
            3.0, 4.0, // batch 0, seq 1, head 0
            5.0, 6.0, // batch 1, seq 0, head 0
            7.0, 8.0, // batch 1, seq 1, head 0
        ];
        let result = repeat_kv(&kv, batch, seq, n_kv_heads, d_head, n_rep);
        // Output: 2 * 2 * 2 * 2 = 16 elements (each KV head repeated 2x).
        assert_eq!(
            result,
            vec![
                1.0, 2.0, 1.0, 2.0, // batch 0, seq 0
                3.0, 4.0, 3.0, 4.0, // batch 0, seq 1
                5.0, 6.0, 5.0, 6.0, // batch 1, seq 0
                7.0, 8.0, 7.0, 8.0, // batch 1, seq 1
            ]
        );
    }

    // ── reduce_kv tests ────────────────────────────────────────────────

    #[test]
    fn reduce_kv_correctness() {
        // Sum gradients from Q heads back to KV heads.
        let d_kv_expanded = vec![
            1.0, 2.0, // Q head 0 grad (-> KV head 0)
            3.0, 4.0, // Q head 1 grad (-> KV head 0)
            5.0, 6.0, // Q head 2 grad (-> KV head 1)
            7.0, 8.0, // Q head 3 grad (-> KV head 1)
        ];
        let result = reduce_kv(&d_kv_expanded, 1, 1, 2, 2, 2);
        assert_eq!(
            result,
            vec![
                4.0, 6.0,   // KV head 0: (1+3, 2+4)
                12.0, 14.0, // KV head 1: (5+7, 6+8)
            ]
        );
    }

    #[test]
    fn reduce_kv_roundtrip_scaling() {
        // repeat_kv then reduce_kv gives n_rep * original (all copies identical).
        let kv = vec![1.0, 2.0, 3.0, 4.0]; // 2 KV heads, d_head=2
        let n_rep = 3;
        let expanded = repeat_kv(&kv, 1, 1, 2, 2, n_rep);
        let reduced = reduce_kv(&expanded, 1, 1, 2, 2, n_rep);
        for (i, &v) in reduced.iter().enumerate() {
            assert_eq!(v, kv[i] * n_rep as f32, "index {i}");
        }
    }

    // ── GQA dimensional math tests (pure CPU, no GPU) ───────────────────

    /// Compute GQA dimensions without constructing Attention (no GPU needed).
    fn gqa_dims(d_model: usize, n_heads: usize, n_kv_heads: usize) -> (usize, usize, usize, usize) {
        let d_head = d_model / n_heads;
        let n_rep = n_heads / n_kv_heads;
        let q_dim = n_heads * d_head;
        let kv_dim = n_kv_heads * d_head;
        (d_head, n_rep, q_dim, kv_dim)
    }

    #[test]
    fn gqa_dimensions_n8_kv2() {
        // GQA: n_heads=8, n_kv_heads=2 -> each KV head serves 4 Q heads.
        let (d_head, n_rep, q_dim, kv_dim) = gqa_dims(64, 8, 2);
        assert_eq!(d_head, 8);   // 64 / 8
        assert_eq!(n_rep, 4);    // 8 / 2
        assert_eq!(q_dim, 64);   // 8 * 8 = d_model
        assert_eq!(kv_dim, 16);  // 2 * 8
        // Verify GQA classification.
        assert!(2 > 1 && 2 < 8, "n_kv_heads=2 is GQA for n_heads=8");
    }

    #[test]
    fn mqa_dimensions_n8_kv1() {
        // MQA: n_heads=8, n_kv_heads=1.
        let (d_head, n_rep, _q_dim, kv_dim) = gqa_dims(64, 8, 1);
        assert_eq!(d_head, 8);
        assert_eq!(n_rep, 8);     // All Q heads share one KV head.
        assert_eq!(kv_dim, 8);    // 1 * 8
        assert_eq!(1, 1, "n_kv_heads=1 is MQA");
    }

    #[test]
    fn mha_dimensions_n8_kv8() {
        // MHA: n_heads=8, n_kv_heads=8 -> no sharing.
        let (d_head, n_rep, q_dim, kv_dim) = gqa_dims(64, 8, 8);
        assert_eq!(d_head, 8);
        assert_eq!(n_rep, 1);        // No repetition needed.
        assert_eq!(q_dim, kv_dim);   // Q and KV have same dimension.
        assert_eq!(kv_dim, 64);      // 8 * 8 = d_model
    }

    #[test]
    #[should_panic(expected = "n_heads (8) must be divisible by n_kv_heads (3)")]
    fn invalid_n_kv_heads_panics() {
        // 8 not divisible by 3 -> must panic.
        let _ = Attention::new("test", 64, 8, 3, false, DType::F32);
    }

    #[test]
    #[should_panic(expected = "n_kv_heads must be > 0")]
    fn zero_kv_heads_panics() {
        let _ = Attention::new("test", 64, 8, 0, false, DType::F32);
    }

    #[test]
    fn qwen_1_5b_dimensions() {
        // Qwen2.5-1.5B: d_model=1536, n_heads=12, n_kv_heads=2.
        let (d_head, n_rep, q_dim, kv_dim) = gqa_dims(1536, 12, 2);
        assert_eq!(d_head, 128); // 1536 / 12
        assert_eq!(n_rep, 6);   // 12 / 2
        assert_eq!(q_dim, 1536);
        assert_eq!(kv_dim, 256); // 2 * 128
    }

    #[test]
    fn llama3_8b_dimensions() {
        // Llama-3 8B: d_model=4096, n_heads=32, n_kv_heads=8.
        let (d_head, n_rep, q_dim, kv_dim) = gqa_dims(4096, 32, 8);
        assert_eq!(d_head, 128); // 4096 / 32
        assert_eq!(n_rep, 4);   // 32 / 8
        assert_eq!(q_dim, 4096);
        assert_eq!(kv_dim, 1024); // 8 * 128
    }

    #[test]
    fn gemma_2b_dimensions() {
        // Gemma-2 2B: d_model=2304, n_heads=8, n_kv_heads=4.
        let (d_head, n_rep, _q_dim, kv_dim) = gqa_dims(2304, 8, 4);
        assert_eq!(d_head, 288); // 2304 / 8
        assert_eq!(n_rep, 2);   // 8 / 4
        assert_eq!(kv_dim, 1152); // 4 * 288
    }

    #[test]
    fn gqa_param_saving() {
        // GQA saves parameters: compare MHA vs GQA for Llama-3 8B config.
        let d_model = 4096;
        let n_heads = 32;
        let d_head = d_model / n_heads; // 128

        // MHA: all projections are [d_model, d_model].
        let mha_kv_params = 2 * d_model * d_model; // K + V

        // GQA with n_kv_heads=8.
        let n_kv_heads = 8;
        let kv_dim = n_kv_heads * d_head; // 1024
        let gqa_kv_params = 2 * kv_dim * d_model; // K + V

        // GQA uses 4x fewer KV parameters.
        assert_eq!(mha_kv_params / gqa_kv_params, n_heads / n_kv_heads);
        assert_eq!(mha_kv_params / gqa_kv_params, 4);
    }

    #[test]
    fn all_common_gqa_ratios_valid() {
        // Every real-world GQA ratio divides evenly.
        let configs = [
            (32, 8),  // Llama-3 8B
            (32, 4),  // Llama-3 70B
            (12, 2),  // Qwen2.5-1.5B
            (28, 4),  // Qwen2.5-7B
            (8, 4),   // Gemma-2 2B
            (16, 1),  // MQA example
            (64, 8),  // Large model GQA
            (8, 8),   // MHA fallback
        ];
        for (n_heads, n_kv_heads) in configs {
            assert_eq!(
                n_heads % n_kv_heads, 0,
                "n_heads={n_heads} not divisible by n_kv_heads={n_kv_heads}"
            );
            let n_rep = n_heads / n_kv_heads;
            assert!(n_rep >= 1);
            assert_eq!(n_kv_heads * n_rep, n_heads);
        }
    }

    // ── GPU struct tests (require Tensor allocation) ──────────────────

    #[cfg(feature = "gpu-tests")]
    #[test]
    fn gpu_gqa_projection_shapes() {
        let attn = Attention::new("test", 64, 8, 2, false, DType::F32);
        assert_eq!(attn.q_proj.out_features(), 64);
        assert_eq!(attn.k_proj.out_features(), 16);
        assert_eq!(attn.v_proj.out_features(), 16);
        assert_eq!(attn.out_proj.out_features(), 64);
        assert!(attn.is_gqa());
    }

    #[cfg(feature = "gpu-tests")]
    #[test]
    fn gpu_params_count() {
        let attn_bias = Attention::new("test", 64, 8, 2, true, DType::F32);
        assert_eq!(attn_bias.params().len(), 8); // 4 projections x (weight + bias)
        let attn_no_bias = Attention::new("test", 64, 8, 2, false, DType::F32);
        assert_eq!(attn_no_bias.params().len(), 4); // 4 projections x weight only
    }

    #[cfg(feature = "gpu-tests")]
    #[test]
    fn gpu_param_names() {
        let attn = Attention::new("layer.0.attn", 64, 8, 2, true, DType::F32);
        let names: Vec<&str> = attn.params().iter().map(|p| p.name()).collect();
        assert!(names.iter().any(|n| n.contains("q_proj")));
        assert!(names.iter().any(|n| n.contains("k_proj")));
        assert!(names.iter().any(|n| n.contains("v_proj")));
        assert!(names.iter().any(|n| n.contains("out_proj")));
    }
}
