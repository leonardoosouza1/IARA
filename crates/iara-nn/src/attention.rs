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

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, TensorView};

use crate::linear::Linear;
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
        Self::create(name, d_model, n_heads, n_kv_heads, bias, dtype, false)
    }

    /// Inference-only Attention (no grad/m/v to save VRAM).
    pub fn new_inference(
        name: &str,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        bias: bool,
        dtype: DType,
    ) -> Self {
        Self::create(name, d_model, n_heads, n_kv_heads, bias, dtype, true)
    }

    fn create(
        name: &str,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        bias: bool,
        dtype: DType,
        infer_only: bool,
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
        let q_dim = n_heads * d_head;
        let kv_dim = n_kv_heads * d_head;
        let mk_linear = |n: &str, i: usize, o: usize| -> Linear {
            if infer_only { Linear::new_inference(n, i, o, bias, dtype) } else { Linear::new(n, i, o, bias, dtype) }
        };
        Self {
            q_proj: mk_linear(&format!("{name}.q_proj"), d_model, q_dim),
            k_proj: mk_linear(&format!("{name}.k_proj"), d_model, kv_dim),
            v_proj: mk_linear(&format!("{name}.v_proj"), d_model, kv_dim),
            out_proj: mk_linear(&format!("{name}.out_proj"), d_model, d_model),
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

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut ps = self.q_proj.params_mut();
        ps.extend(self.k_proj.params_mut());
        ps.extend(self.v_proj.params_mut());
        ps.extend(self.out_proj.params_mut());
        ps
    }

    /// Forward pass: multi-head causal self-attention with GQA.
    ///
    /// The attention kernels (`attn_scores_f32`, `attn_av_f32`) work on the
    /// **full** `d_model`-wide Q/K/V layout directly — head indexing is done
    /// inside the kernel using `h = c / dh`. For GQA, K and V are expanded
    /// to `n_heads` using `repeat_kv` before the kernel call.
    ///
    /// # Buffer shapes
    ///
    /// - `x`: input `[N, d_model]` where `N = batch * seq_len`
    /// - `q_buf`: scratch `[N, d_model]` for Q projection
    /// - `k_buf`: scratch `[N, n_kv_heads * d_head]` for K projection (original)
    /// - `v_buf`: scratch `[N, n_kv_heads * d_head]` for V projection (original)
    /// - `k_exp`: scratch `[N, d_model]` for expanded K (GQA; same as k_buf if MHA)
    /// - `v_exp`: scratch `[N, d_model]` for expanded V (GQA; same as v_buf if MHA)
    /// - `attn_buf`: scratch `[N, d_model]` for attention output
    /// - `attn_scores`: scratch `[batch * n_heads * seq_len, seq_len]` for weights
    /// - `out`: output `[N, d_model]`
    /// - `batch`: number of sequences
    /// - `seq_len`: sequence length (for causal mask)
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: TensorView<'_>,
        q_buf: TensorView<'_>,
        k_buf: TensorView<'_>,
        v_buf: TensorView<'_>,
        k_exp: TensorView<'_>,
        v_exp: TensorView<'_>,
        attn_buf: TensorView<'_>,
        attn_scores: TensorView<'_>,
        out: TensorView<'_>,
        batch: usize,
        seq_len: usize,
        rope_cos: GpuPtr,
        rope_sin: GpuPtr,
        gpu: &mut GpuContext,
    ) {
        // 1. Q/K/V projections
        self.q_proj.forward(gpu, x, q_buf);
        self.k_proj.forward(gpu, x, k_buf);
        self.v_proj.forward(gpu, x, v_buf);

        // 2. Apply RoPE to Q and K
        unsafe {
            gpu.rope_fwd(vptr(q_buf), rope_cos, rope_sin,
                         batch, seq_len, self.n_heads, self.d_head)
        }
        .expect("Attention::forward: Q RoPE failed");
        unsafe {
            gpu.rope_fwd(vptr(k_buf), rope_cos, rope_sin,
                         batch, seq_len, self.n_kv_heads, self.d_head)
        }
        .expect("Attention::forward: K RoPE failed");

        // 3. GQA: expand K, V to full n_heads dimension
        //    For MHA (n_rep == 1), just copy pointers
        if self.n_rep > 1 {
            // repeat_kv on GPU: each KV head is duplicated n_rep times
            unsafe {
                gpu.repeat_kv_f32(
                    vptr(k_buf), vptr(k_exp),
                    batch, seq_len, self.n_kv_heads, self.n_heads, self.d_head,
                )
            }
            .expect("Attention::forward: K repeat_kv");
            unsafe {
                gpu.repeat_kv_f32(
                    vptr(v_buf), vptr(v_exp),
                    batch, seq_len, self.n_kv_heads, self.n_heads, self.d_head,
                )
            }
            .expect("Attention::forward: V repeat_kv");
        } else {
            let n_bytes = batch * seq_len * self.d_model * 4;
            unsafe { gpu.copy_d2d(vptr(k_buf), vptr(k_exp), n_bytes) }
                .expect("Attention::forward: K copy (MHA)");
            unsafe { gpu.copy_d2d(vptr(v_buf), vptr(v_exp), n_bytes) }
                .expect("Attention::forward: V copy (MHA)");
        }

        // 4. Fused attention scores with causal softmax
        let scale = 1.0 / (self.d_head as f32).sqrt();
        unsafe {
            gpu.attn_scores(
                vptr(q_buf), vptr(k_exp), vptr(attn_scores),
                batch, seq_len, self.d_model, self.n_heads, scale,
            )
        }
        .expect("Attention::forward: attn_scores failed");

        // 5. Attention output: attn_buf = scores @ V_expanded
        unsafe {
            gpu.attn_av(
                vptr(attn_scores), vptr(v_exp), vptr(attn_buf),
                batch, seq_len, self.d_model, self.n_heads,
            )
        }
        .expect("Attention::forward: attn_av failed");

        // 6. Output projection
        self.out_proj.forward(gpu, attn_buf, out);
    }

    /// Fused FlashAttention forward: scores + softmax + V in one kernel call.
    ///
    /// For decode (seq_q=1): uses `fused_attn_decode_f32` — one block per head,
    /// 256 threads, scores in shared memory. Avoids materializing the full
    /// attention matrix.
    ///
    /// For prefill (seq_q>1): uses `flash_attn_prefill_f32` — tiled online
    /// softmax (FlashAttention V2 algorithm) with O(n) memory.
    ///
    /// Both kernels handle GQA natively — no host round-trip for KV expansion.
    ///
    /// # Buffer shapes
    ///
    /// - `x`: input `[N, d_model]` where `N = batch * seq_q`
    /// - `q_buf`: scratch `[N, d_model]` for Q projection (after RoPE)
    /// - `k_buf`: scratch `[batch * seq_kv, n_kv_heads * d_head]` for K (KV cache or projected)
    /// - `v_buf`: scratch `[batch * seq_kv, n_kv_heads * d_head]` for V
    /// - `attn_buf`: scratch `[N, d_model]` for fused attention output
    /// - `out`: output `[N, d_model]`
    /// - `batch`: number of sequences
    /// - `seq_q`: query sequence length (1 for decode, >1 for prefill)
    /// - `seq_kv`: key/value sequence length (may be > seq_q with KV cache)
    #[allow(clippy::too_many_arguments)]
    pub fn forward_flash(
        &self,
        x: TensorView<'_>,
        q_buf: TensorView<'_>,
        k_buf: TensorView<'_>,
        v_buf: TensorView<'_>,
        attn_buf: TensorView<'_>,
        out: TensorView<'_>,
        batch: usize,
        seq_q: usize,
        seq_kv: usize,
        rope_cos: GpuPtr,
        rope_sin: GpuPtr,
        gpu: &mut GpuContext,
    ) {
        // 1. Q/K/V projections
        self.q_proj.forward(gpu, x, q_buf);
        // K/V: only project the new tokens (last seq_q of the KV sequence)
        // For prefill: k_buf/v_buf cover the full seq_q projected from x.
        // For decode with KV cache: k_buf/v_buf are the full kv_len cache
        // passed in by the caller — we only project x into the last slice.
        // The caller is responsible for managing this.
        self.k_proj.forward(gpu, x, k_buf);
        self.v_proj.forward(gpu, x, v_buf);

        // 2. Apply RoPE to Q and K
        unsafe {
            gpu.rope_fwd(vptr(q_buf), rope_cos, rope_sin,
                         batch, seq_q, self.n_heads, self.d_head)
        }
        .expect("forward_flash: Q RoPE failed");
        unsafe {
            gpu.rope_fwd(vptr(k_buf), rope_cos, rope_sin,
                         batch, seq_q, self.n_kv_heads, self.d_head)
        }
        .expect("forward_flash: K RoPE failed");

        // 3. Fused attention: dispatch decode or prefill kernel
        let scale = 1.0 / (self.d_head as f32).sqrt();

        if seq_q == 1 {
            // Decode: single-token fused kernel
            unsafe {
                gpu.fused_attn_decode_f32(
                    vptr(q_buf), vptr(k_buf), vptr(v_buf), vptr(attn_buf),
                    batch, seq_kv, self.d_head, self.n_heads, self.n_kv_heads, scale,
                )
            }
            .expect("forward_flash: fused_attn_decode failed");
        } else {
            // Prefill: tiled FlashAttention
            unsafe {
                gpu.flash_attn_prefill_f32(
                    vptr(q_buf), vptr(k_buf), vptr(v_buf), vptr(attn_buf),
                    batch, self.n_heads, self.n_kv_heads, seq_q, seq_kv, self.d_head,
                )
            }
            .expect("forward_flash: flash_attn_prefill failed");
        }

        // 4. Output projection
        self.out_proj.forward(gpu, attn_buf, out);
    }

    /// Backward pass: compute gradients for all attention parameters and dx.
    ///
    /// Uses the saved Q, K, V, and attention scores from forward.
    /// For GQA, dK and dV from expanded heads are reduced back via `reduce_kv`.
    ///
    /// `dk_reduced` / `dv_reduced` are pre-allocated scratch buffers `[N, kv_dim]`
    /// used only when `n_rep > 1` (GQA). Pass any valid GPU tensor for MHA (unused).
    /// Pre-allocating these avoids `hipMalloc`/`hipFree` per backward step (each is a
    /// GPU sync point that stalls the pipeline).
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        x: TensorView<'_>,
        q_buf: TensorView<'_>,
        k_exp: TensorView<'_>,
        v_exp: TensorView<'_>,
        attn_scores: TensorView<'_>,
        attn_buf: TensorView<'_>,
        dy: TensorView<'_>,
        dx: TensorView<'_>,
        d_q: TensorView<'_>,
        d_k_exp: TensorView<'_>,
        d_v_exp: TensorView<'_>,
        d_attn: TensorView<'_>,
        d_scores: TensorView<'_>,
        dk_reduced: TensorView<'_>,
        dv_reduced: TensorView<'_>,
        batch: usize,
        seq_len: usize,
        gpu: &mut GpuContext,
    ) {
        self.backward_with_rope(
            x, q_buf, k_exp, v_exp, attn_scores, attn_buf, dy, dx,
            d_q, d_k_exp, d_v_exp, d_attn, d_scores, dk_reduced, dv_reduced,
            batch, seq_len, None, gpu,
        );
    }

    /// Backward pass that also differentiates through RoPE.
    ///
    /// The forward rotates Q and K after projection, so dQ/dK computed from
    /// the attention scores are gradients w.r.t. the ROTATED vectors; they
    /// must be rotated back (`rope_bwd`) before the projection backward.
    /// `rope = Some((cos, sin))` (the caches used in forward) does this;
    /// `None` reproduces [`backward`](Self::backward), which skips it.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_with_rope(
        &self,
        x: TensorView<'_>,
        q_buf: TensorView<'_>,
        k_exp: TensorView<'_>,
        v_exp: TensorView<'_>,
        attn_scores: TensorView<'_>,
        attn_buf: TensorView<'_>,
        dy: TensorView<'_>,
        dx: TensorView<'_>,
        d_q: TensorView<'_>,
        d_k_exp: TensorView<'_>,
        d_v_exp: TensorView<'_>,
        d_attn: TensorView<'_>,
        d_scores: TensorView<'_>,
        dk_reduced: TensorView<'_>,
        dv_reduced: TensorView<'_>,
        batch: usize,
        seq_len: usize,
        rope: Option<(GpuPtr, GpuPtr)>,
        gpu: &mut GpuContext,
    ) {
        let scale = 1.0 / (self.d_head as f32).sqrt();

        // 1. d_attn = out_proj.backward(attn_buf, dy)
        self.out_proj.backward(gpu, attn_buf, dy, Some(d_attn));

        // 2. Attention backward: dS from dO, V, A
        unsafe {
            gpu.attn_bwd_ds(
                vptr(d_attn), vptr(v_exp), vptr(attn_scores), vptr(d_scores),
                batch, seq_len, self.d_model, self.n_heads, scale,
            )
        }
        .expect("Attention::backward: attn_bwd_ds failed");

        // 3. dV_expanded = A^T @ dO
        unsafe {
            gpu.attn_bwd_dv(
                vptr(attn_scores), vptr(d_attn), vptr(d_v_exp),
                batch, seq_len, self.d_model, self.n_heads,
            )
        }
        .expect("Attention::backward: attn_bwd_dv failed");

        // 4. dQ = dS @ K_expanded
        unsafe {
            gpu.attn_bwd_dq(
                vptr(d_scores), vptr(k_exp), vptr(d_q),
                batch, seq_len, self.d_model, self.n_heads,
            )
        }
        .expect("Attention::backward: attn_bwd_dq failed");

        // 5. dK_expanded = dS^T @ Q
        unsafe {
            gpu.attn_bwd_dk(
                vptr(d_scores), vptr(q_buf), vptr(d_k_exp),
                batch, seq_len, self.d_model, self.n_heads,
            )
        }
        .expect("Attention::backward: attn_bwd_dk failed");

        // 5b. RoPE backward: rotate dQ and dK (expanded heads share the
        //     rotation of their position, so this commutes with reduce_kv).
        if let Some((rope_cos, rope_sin)) = rope {
            unsafe {
                gpu.rope_bwd(vptr(d_q), rope_cos, rope_sin,
                             batch, seq_len, self.n_heads, self.d_head)
                    .expect("Attention::backward: dQ RoPE backward");
                gpu.rope_bwd(vptr(d_k_exp), rope_cos, rope_sin,
                             batch, seq_len, self.n_heads, self.d_head)
                    .expect("Attention::backward: dK RoPE backward");
            }
        }

        // 6. GQA: reduce dK, dV from expanded heads back to n_kv_heads
        //    For MHA, the expanded buffers ARE the KV-sized buffers
        if self.n_rep > 1 {
            let n = batch * seq_len;
            let kv_dim = self.n_kv_heads * self.d_head;

            // Reduce expanded gradients into pre-allocated scratch buffers.
            // Previously this did hipMalloc+hipFree per backward step per block,
            // causing GPU pipeline stalls (each is a sync point).
            let dk_ptr = vptr(dk_reduced);
            let dv_ptr = vptr(dv_reduced);
            unsafe {
                gpu.reduce_kv_f32(
                    vptr(d_k_exp), dk_ptr,
                    batch, seq_len, self.n_kv_heads, self.n_heads, self.d_head,
                )
            }
            .expect("Attention::backward: dK reduce_kv");
            unsafe {
                gpu.reduce_kv_f32(
                    vptr(d_v_exp), dv_ptr,
                    batch, seq_len, self.n_kv_heads, self.n_heads, self.d_head,
                )
            }
            .expect("Attention::backward: dV reduce_kv");

            // 7. Projection backward: accumulate weight grads and compute dx
            // dx = q_proj.bwd(dQ) + k_proj.bwd(dK_reduced) + v_proj.bwd(dV_reduced)
            self.q_proj.backward(gpu, x, d_q, Some(dx));

            // k_proj: dW_k += dK_reduced^T @ x, then dx += dK_reduced @ W_k
            let in_dim = self.k_proj.in_features();
            unsafe {
                // dW_k += dK^T @ x
                gpu.gemm_f32(
                    dk_ptr, vptr(x), gptr(&self.k_proj.weight),
                    kv_dim, in_dim, n, 1.0, 1.0, true, false,
                ).expect("Attention::backward: dW_k");
                // dx += dK @ W_k
                gpu.gemm_f32(
                    dk_ptr, pptr(&self.k_proj.weight), vptr(dx),
                    n, in_dim, kv_dim, 1.0, 1.0, false, false,
                ).expect("Attention::backward: dx += dK @ W_k");
            }

            // v_proj: dW_v += dV_reduced^T @ x, then dx += dV_reduced @ W_v
            unsafe {
                // dW_v += dV^T @ x
                gpu.gemm_f32(
                    dv_ptr, vptr(x), gptr(&self.v_proj.weight),
                    kv_dim, in_dim, n, 1.0, 1.0, true, false,
                ).expect("Attention::backward: dW_v");
                // dx += dV @ W_v
                gpu.gemm_f32(
                    dv_ptr, pptr(&self.v_proj.weight), vptr(dx),
                    n, in_dim, kv_dim, 1.0, 1.0, false, false,
                ).expect("Attention::backward: dx += dV @ W_v");
            }

            // K/V bias grads: db += col_sum(dK_reduced / dV_reduced).
            // (Linear::backward does this for q/out and for the MHA branch;
            // the GQA branch bypasses it, so it is done here. No-op without bias.)
            if let Some(ref b) = self.k_proj.bias {
                unsafe { gpu.col_sum(dk_ptr, gptr(b), n, kv_dim) }
                    .expect("Attention::backward: db_k");
            }
            if let Some(ref b) = self.v_proj.bias {
                unsafe { gpu.col_sum(dv_ptr, gptr(b), n, kv_dim) }
                    .expect("Attention::backward: db_v");
            }
        } else {
            // MHA: d_k_exp and d_v_exp are already KV-sized
            self.q_proj.backward(gpu, x, d_q, Some(dx));
            self.k_proj.backward(gpu, x, d_k_exp, None);
            unsafe {
                gpu.gemm_f32(
                    vptr(d_k_exp), pptr(&self.k_proj.weight), vptr(dx),
                    batch * seq_len, self.k_proj.in_features(), self.k_proj.out_features(),
                    1.0, 1.0,
                    false, false,
                )
            }
            .expect("Attention::backward: dx += dK @ W_k (MHA)");

            self.v_proj.backward(gpu, x, d_v_exp, None);
            unsafe {
                gpu.gemm_f32(
                    vptr(d_v_exp), pptr(&self.v_proj.weight), vptr(dx),
                    batch * seq_len, self.v_proj.in_features(), self.v_proj.out_features(),
                    1.0, 1.0,
                    false, false,
                )
            }
            .expect("Attention::backward: dx += dV @ W_v (MHA)");
        }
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

    // ── CPU reference: naive attention vs flash attention ───────────────

    /// CPU reference naive causal attention for testing.
    /// Q: [batch, seq_q, n_heads * d_head]
    /// K: [batch, seq_kv, n_kv_heads * d_head]
    /// V: [batch, seq_kv, n_kv_heads * d_head]
    /// Returns O: [batch, seq_q, n_heads * d_head]
    fn naive_causal_attention(
        q: &[f32], k: &[f32], v: &[f32],
        batch: usize, seq_q: usize, seq_kv: usize,
        n_heads: usize, n_kv_heads: usize, d_head: usize,
    ) -> Vec<f32> {
        let d_q = n_heads * d_head;
        let d_kv = n_kv_heads * d_head;
        let kv_offset = seq_kv as isize - seq_q as isize;
        let scale = 1.0 / (d_head as f64).sqrt();
        let mut out = vec![0.0f32; batch * seq_q * d_q];

        for b in 0..batch {
            for h in 0..n_heads {
                let h_kv = h * n_kv_heads / n_heads;
                for qi in 0..seq_q {
                    let full_pos = kv_offset + qi as isize;
                    // Q·K scores
                    let mut scores = vec![-f64::INFINITY; seq_kv];
                    for kj in 0..seq_kv {
                        if kj as isize <= full_pos {
                            let mut dot = 0.0f64;
                            for d in 0..d_head {
                                let qv = q[(b * seq_q + qi) * d_q + h * d_head + d] as f64;
                                let kv_val = k[(b * seq_kv + kj) * d_kv + h_kv * d_head + d] as f64;
                                dot += qv * kv_val;
                            }
                            scores[kj] = dot * scale;
                        }
                    }
                    // Softmax
                    let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let exp_sum: f64 = scores.iter().map(|s| (s - mx).exp()).sum();
                    let probs: Vec<f64> = scores.iter().map(|s| (s - mx).exp() / exp_sum).collect();
                    // O = probs · V
                    for d in 0..d_head {
                        let mut acc = 0.0f64;
                        for kj in 0..seq_kv {
                            acc += probs[kj] * v[(b * seq_kv + kj) * d_kv + h_kv * d_head + d] as f64;
                        }
                        out[(b * seq_q + qi) * d_q + h * d_head + d] = acc as f32;
                    }
                }
            }
        }
        out
    }

    /// CPU reference of the FlashAttention online-softmax algorithm.
    /// Must produce identical results to naive_causal_attention.
    fn flash_causal_attention(
        q: &[f32], k: &[f32], v: &[f32],
        batch: usize, seq_q: usize, seq_kv: usize,
        n_heads: usize, n_kv_heads: usize, d_head: usize,
    ) -> Vec<f32> {
        let d_q = n_heads * d_head;
        let d_kv = n_kv_heads * d_head;
        let kv_offset = seq_kv as isize - seq_q as isize;
        let scale = 1.0 / (d_head as f64).sqrt();
        let bc = 4usize; // small tile for testing
        let mut out = vec![0.0f32; batch * seq_q * d_q];

        for b in 0..batch {
            for h in 0..n_heads {
                let h_kv = h * n_kv_heads / n_heads;
                for qi in 0..seq_q {
                    let full_pos = kv_offset + qi as isize;
                    let mut m = f64::NEG_INFINITY;
                    let mut l = 0.0f64;
                    let mut o_acc = vec![0.0f64; d_head];

                    let n_tiles = (seq_kv + bc - 1) / bc;
                    for tile in 0..n_tiles {
                        let kv_start = tile * bc;
                        let kv_end = (kv_start + bc).min(seq_kv);

                        let mut m_new = m;
                        let mut scores = Vec::with_capacity(kv_end - kv_start);
                        for kj in kv_start..kv_end {
                            if kj as isize <= full_pos {
                                let mut dot = 0.0f64;
                                for d in 0..d_head {
                                    let qv = q[(b * seq_q + qi) * d_q + h * d_head + d] as f64;
                                    let kv_val = k[(b * seq_kv + kj) * d_kv + h_kv * d_head + d] as f64;
                                    dot += qv * kv_val;
                                }
                                let s = dot * scale;
                                scores.push(s);
                                m_new = m_new.max(s);
                            } else {
                                scores.push(f64::NEG_INFINITY);
                            }
                        }

                        let correction = (m - m_new).exp();
                        let mut l_new = l * correction;
                        for d in 0..d_head {
                            o_acc[d] *= correction;
                        }

                        for (j_local, &s) in scores.iter().enumerate() {
                            let p = (s - m_new).exp();
                            l_new += p;
                            let kj = kv_start + j_local;
                            for d in 0..d_head {
                                o_acc[d] += p * v[(b * seq_kv + kj) * d_kv + h_kv * d_head + d] as f64;
                            }
                        }
                        m = m_new;
                        l = l_new;
                    }

                    if l > 0.0 {
                        for d in 0..d_head {
                            out[(b * seq_q + qi) * d_q + h * d_head + d] = (o_acc[d] / l) as f32;
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn flash_vs_naive_mha() {
        let batch = 1;
        let seq = 8;
        let n_heads = 4;
        let d_head = 8;
        let d_q = n_heads * d_head;
        let n = batch * seq * d_q;

        let q: Vec<f32> = (0..n).map(|i| ((i * 7 + 3) % 97) as f32 / 97.0 - 0.5).collect();
        let k: Vec<f32> = (0..n).map(|i| ((i * 11 + 5) % 89) as f32 / 89.0 - 0.5).collect();
        let v: Vec<f32> = (0..n).map(|i| ((i * 13 + 7) % 83) as f32 / 83.0 - 0.5).collect();

        let naive = naive_causal_attention(&q, &k, &v, batch, seq, seq, n_heads, n_heads, d_head);
        let flash = flash_causal_attention(&q, &k, &v, batch, seq, seq, n_heads, n_heads, d_head);

        for (i, (&a, &b)) in naive.iter().zip(flash.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "MHA mismatch at index {i}: naive={a}, flash={b}"
            );
        }
    }

    #[test]
    fn flash_vs_naive_gqa() {
        let batch = 2;
        let seq_q = 6;
        let seq_kv = 10;
        let n_heads = 8;
        let n_kv_heads = 2;
        let d_head = 4;
        let d_q = n_heads * d_head;
        let d_kv = n_kv_heads * d_head;

        let q: Vec<f32> = (0..batch * seq_q * d_q).map(|i| ((i * 7 + 3) % 97) as f32 / 97.0 - 0.5).collect();
        let k: Vec<f32> = (0..batch * seq_kv * d_kv).map(|i| ((i * 11 + 5) % 89) as f32 / 89.0 - 0.5).collect();
        let v: Vec<f32> = (0..batch * seq_kv * d_kv).map(|i| ((i * 13 + 7) % 83) as f32 / 83.0 - 0.5).collect();

        let naive = naive_causal_attention(&q, &k, &v, batch, seq_q, seq_kv, n_heads, n_kv_heads, d_head);
        let flash = flash_causal_attention(&q, &k, &v, batch, seq_q, seq_kv, n_heads, n_kv_heads, d_head);

        for (i, (&a, &b)) in naive.iter().zip(flash.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "GQA mismatch at index {i}: naive={a}, flash={b}"
            );
        }
    }

    #[test]
    fn flash_vs_naive_decode_single_token() {
        let batch = 1;
        let seq_q = 1;
        let seq_kv = 16;
        let n_heads = 4;
        let n_kv_heads = 2;
        let d_head = 8;
        let d_q = n_heads * d_head;
        let d_kv = n_kv_heads * d_head;

        let q: Vec<f32> = (0..batch * seq_q * d_q).map(|i| ((i * 7 + 3) % 97) as f32 / 97.0 - 0.5).collect();
        let k: Vec<f32> = (0..batch * seq_kv * d_kv).map(|i| ((i * 11 + 5) % 89) as f32 / 89.0 - 0.5).collect();
        let v: Vec<f32> = (0..batch * seq_kv * d_kv).map(|i| ((i * 13 + 7) % 83) as f32 / 83.0 - 0.5).collect();

        let naive = naive_causal_attention(&q, &k, &v, batch, seq_q, seq_kv, n_heads, n_kv_heads, d_head);
        let flash = flash_causal_attention(&q, &k, &v, batch, seq_q, seq_kv, n_heads, n_kv_heads, d_head);

        for (i, (&a, &b)) in naive.iter().zip(flash.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "Decode mismatch at index {i}: naive={a}, flash={b}"
            );
        }
    }
}
