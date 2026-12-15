//! Rotary Position Embedding (RoPE).
//!
//! Used by all modern transformer architectures (Llama, Qwen, Mistral, Gemma, Phi)
//! to inject position information into Q and K tensors before attention.
//!
//! For each position `p` and dimension pair `(2i, 2i+1)` within a head:
//! ```text
//! theta  = p / base^(2i / d_head)
//! q[2i]' = q[2i] * cos(theta) - q[2i+1] * sin(theta)
//! q[2i+1]' = q[2i] * sin(theta) + q[2i+1] * cos(theta)
//! ```
//!
//! The backward pass is the inverse rotation (negate the sin terms).
//!
//! This module provides the CPU reference implementation. GPU dispatch is wired
//! through `iara-kernels` (see `kernels/rope.hip`).

/// Rotary Position Embedding (RoPE) with precomputed cos/sin cache.
///
/// The cache is computed once at construction for all positions up to `max_seq_len`
/// and reused across forward/backward calls. Base frequency controls how quickly
/// rotation frequencies decay across dimension pairs: 10000 for Llama, 1000000 for Qwen.
pub struct RoPE {
    /// Head dimension (must be even).
    d_head: usize,
    /// Maximum sequence length the cache covers.
    max_seq_len: usize,
    /// Base frequency for the rotation (e.g. 10000.0 for Llama, 1000000.0 for Qwen).
    base: f32,
    /// Precomputed cosines, shape `[max_seq_len, d_head/2]`, row-major.
    cos_cache: Vec<f32>,
    /// Precomputed sines, shape `[max_seq_len, d_head/2]`, row-major.
    sin_cache: Vec<f32>,
}

impl RoPE {
    /// Create a new RoPE instance with precomputed cos/sin cache.
    ///
    /// # Panics
    ///
    /// Panics if `d_head` is zero or odd, or if `max_seq_len` is zero.
    pub fn new(d_head: usize, max_seq_len: usize, base: f32) -> Self {
        assert!(d_head > 0 && d_head % 2 == 0, "d_head must be positive and even");
        assert!(max_seq_len > 0, "max_seq_len must be positive");

        let half_d = d_head / 2;
        let total = max_seq_len * half_d;
        let mut cos_cache = vec![0.0f32; total];
        let mut sin_cache = vec![0.0f32; total];

        for p in 0..max_seq_len {
            for i in 0..half_d {
                // freq = 1 / base^(2i / d_head) = exp(-log(base) * 2i / d_head)
                let freq = (-(base.ln()) * (2.0 * i as f32 / d_head as f32)).exp();
                let angle = p as f32 * freq;
                let idx = p * half_d + i;
                cos_cache[idx] = angle.cos();
                sin_cache[idx] = angle.sin();
            }
        }

        Self {
            d_head,
            max_seq_len,
            base,
            cos_cache,
            sin_cache,
        }
    }

    /// Head dimension.
    pub fn d_head(&self) -> usize {
        self.d_head
    }

    /// Maximum sequence length the cache covers.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Base frequency.
    pub fn base(&self) -> f32 {
        self.base
    }

    /// Read-only access to the precomputed cosine cache `[max_seq_len, d_head/2]`.
    pub fn cos_cache(&self) -> &[f32] {
        &self.cos_cache
    }

    /// Read-only access to the precomputed sine cache `[max_seq_len, d_head/2]`.
    pub fn sin_cache(&self) -> &[f32] {
        &self.sin_cache
    }

    /// Apply RoPE forward pass in-place to Q and K tensors (CPU reference).
    ///
    /// # Layout
    ///
    /// - `q`: `[batch, seq_len, n_heads, d_head]`, row-major, mutated in-place.
    /// - `k`: `[batch, seq_len, n_kv_heads, d_head]`, row-major, mutated in-place.
    ///
    /// Q and K may have different head counts (GQA/MQA): `n_heads` for Q,
    /// `n_kv_heads` for K.
    ///
    /// # Panics
    ///
    /// Panics if `seq_len > max_seq_len` or if tensor sizes are inconsistent.
    pub fn apply_forward(
        &self,
        q: &mut [f32],
        k: &mut [f32],
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
    ) {
        assert!(seq_len <= self.max_seq_len, "seq_len exceeds max_seq_len");
        assert_eq!(q.len(), batch * seq_len * n_heads * self.d_head);
        assert_eq!(k.len(), batch * seq_len * n_kv_heads * self.d_head);

        Self::rotate_forward(&self.cos_cache, &self.sin_cache, q, batch, seq_len, n_heads, self.d_head);
        Self::rotate_forward(&self.cos_cache, &self.sin_cache, k, batch, seq_len, n_kv_heads, self.d_head);
    }

    /// Apply RoPE backward pass in-place (inverse rotation) to dQ and dK gradients.
    ///
    /// This is the transpose of the rotation matrix (negate sin terms), which
    /// undoes the forward rotation.
    ///
    /// # Layout
    ///
    /// Same as `apply_forward`.
    pub fn apply_backward(
        &self,
        dq: &mut [f32],
        dk: &mut [f32],
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
    ) {
        assert!(seq_len <= self.max_seq_len, "seq_len exceeds max_seq_len");
        assert_eq!(dq.len(), batch * seq_len * n_heads * self.d_head);
        assert_eq!(dk.len(), batch * seq_len * n_kv_heads * self.d_head);

        Self::rotate_backward(&self.cos_cache, &self.sin_cache, dq, batch, seq_len, n_heads, self.d_head);
        Self::rotate_backward(&self.cos_cache, &self.sin_cache, dk, batch, seq_len, n_kv_heads, self.d_head);
    }

    /// Forward rotation: x[2i]' = x[2i]*cos - x[2i+1]*sin, x[2i+1]' = x[2i]*sin + x[2i+1]*cos.
    fn rotate_forward(
        cos_cache: &[f32],
        sin_cache: &[f32],
        data: &mut [f32],
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        d_head: usize,
    ) {
        let half_d = d_head / 2;
        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..n_heads {
                    let head_off = ((b * seq_len + s) * n_heads + h) * d_head;
                    let cache_off = s * half_d;
                    for i in 0..half_d {
                        let c = cos_cache[cache_off + i];
                        let sn = sin_cache[cache_off + i];
                        let x0 = data[head_off + 2 * i];
                        let x1 = data[head_off + 2 * i + 1];
                        data[head_off + 2 * i] = x0 * c - x1 * sn;
                        data[head_off + 2 * i + 1] = x0 * sn + x1 * c;
                    }
                }
            }
        }
    }

    /// Backward rotation (inverse): x[2i]' = x[2i]*cos + x[2i+1]*sin, x[2i+1]' = -x[2i]*sin + x[2i+1]*cos.
    fn rotate_backward(
        cos_cache: &[f32],
        sin_cache: &[f32],
        data: &mut [f32],
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        d_head: usize,
    ) {
        let half_d = d_head / 2;
        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..n_heads {
                    let head_off = ((b * seq_len + s) * n_heads + h) * d_head;
                    let cache_off = s * half_d;
                    for i in 0..half_d {
                        let c = cos_cache[cache_off + i];
                        let sn = sin_cache[cache_off + i];
                        let g0 = data[head_off + 2 * i];
                        let g1 = data[head_off + 2 * i + 1];
                        data[head_off + 2 * i] = g0 * c + g1 * sn;
                        data[head_off + 2 * i + 1] = -g0 * sn + g1 * c;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() < tol
    }

    // ---- Test 1: cos^2 + sin^2 = 1 for all cached positions ----
    #[test]
    fn cache_pythagorean_identity() {
        let rope = RoPE::new(64, 512, 10000.0);
        let half_d = rope.d_head() / 2;
        for p in 0..rope.max_seq_len() {
            for i in 0..half_d {
                let idx = p * half_d + i;
                let c = rope.cos_cache()[idx];
                let s = rope.sin_cache()[idx];
                let sum = c * c + s * s;
                assert!(
                    approx_eq(sum, 1.0, EPS),
                    "cos^2+sin^2 != 1 at pos={p}, dim_pair={i}: got {sum}"
                );
            }
        }
    }

    // ---- Test 2: known output for d_head=4, seq=2 (hand-computed) ----
    #[test]
    fn forward_known_values() {
        // d_head=4, so half_d=2, dim pairs i=0 and i=1
        // base=10000
        // freq(i=0) = 1/10000^(0/4) = 1.0
        // freq(i=1) = 1/10000^(2/4) = 1/100 = 0.01
        //
        // Position 0: angle(i=0)=0, angle(i=1)=0 => cos=1, sin=0 (identity)
        // Position 1: angle(i=0)=1.0, angle(i=1)=0.01
        //   cos(1.0) = 0.5403023, sin(1.0) = 0.8414710
        //   cos(0.01) = 0.9999500, sin(0.01) = 0.0099998
        let rope = RoPE::new(4, 2, 10000.0);

        // Input: 1 batch, 2 positions, 1 head, d_head=4
        // q = [1.0, 2.0, 3.0, 4.0,   5.0, 6.0, 7.0, 8.0]
        //      pos=0, head=0           pos=1, head=0
        let mut q = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut k = vec![0.0; 8]; // zeros for K, just to exercise apply_forward

        rope.apply_forward(&mut q, &mut k, 1, 2, 1, 1);

        // Position 0: identity (cos=1, sin=0)
        assert!(approx_eq(q[0], 1.0, EPS), "pos0 d0: got {}", q[0]);
        assert!(approx_eq(q[1], 2.0, EPS), "pos0 d1: got {}", q[1]);
        assert!(approx_eq(q[2], 3.0, EPS), "pos0 d2: got {}", q[2]);
        assert!(approx_eq(q[3], 4.0, EPS), "pos0 d3: got {}", q[3]);

        // Position 1, pair i=0: angle=1.0
        // q_new[0] = 5*cos(1) - 6*sin(1) = 5*0.5403023 - 6*0.8414710 = 2.7015 - 5.0488 = -2.3473
        // q_new[1] = 5*sin(1) + 6*cos(1) = 5*0.8414710 + 6*0.5403023 = 4.2074 + 3.2418 = 7.4492
        let cos1 = 1.0f32.cos();
        let sin1 = 1.0f32.sin();
        let expected_0 = 5.0 * cos1 - 6.0 * sin1;
        let expected_1 = 5.0 * sin1 + 6.0 * cos1;
        assert!(approx_eq(q[4], expected_0, EPS), "pos1 d0: expected {expected_0}, got {}", q[4]);
        assert!(approx_eq(q[5], expected_1, EPS), "pos1 d1: expected {expected_1}, got {}", q[5]);

        // Position 1, pair i=1: angle=0.01
        let cos2 = 0.01f32.cos();
        let sin2 = 0.01f32.sin();
        let expected_2 = 7.0 * cos2 - 8.0 * sin2;
        let expected_3 = 7.0 * sin2 + 8.0 * cos2;
        assert!(approx_eq(q[6], expected_2, EPS), "pos1 d2: expected {expected_2}, got {}", q[6]);
        assert!(approx_eq(q[7], expected_3, EPS), "pos1 d3: expected {expected_3}, got {}", q[7]);
    }

    // ---- Test 3: backward is inverse of forward ----
    #[test]
    fn backward_inverts_forward() {
        let rope = RoPE::new(8, 16, 10000.0);
        let batch = 2;
        let seq_len = 8;
        let n_heads = 4;
        let n_kv_heads = 2;

        let q_orig: Vec<f32> = (0..batch * seq_len * n_heads * 8)
            .map(|i| (i as f32) * 0.1 + 0.5)
            .collect();
        let k_orig: Vec<f32> = (0..batch * seq_len * n_kv_heads * 8)
            .map(|i| (i as f32) * -0.07 + 1.0)
            .collect();

        let mut q = q_orig.clone();
        let mut k = k_orig.clone();

        rope.apply_forward(&mut q, &mut k, batch, seq_len, n_heads, n_kv_heads);

        // Values should have changed (except position 0 which is identity)
        let changed = q.iter().zip(q_orig.iter()).any(|(a, b)| (a - b).abs() > EPS);
        assert!(changed, "forward should modify q");

        // Now apply backward — should recover the original
        rope.apply_backward(&mut q, &mut k, batch, seq_len, n_heads, n_kv_heads);

        for (i, (&got, &expected)) in q.iter().zip(q_orig.iter()).enumerate() {
            assert!(
                approx_eq(got, expected, 1e-4),
                "q[{i}]: expected {expected}, got {got}"
            );
        }
        for (i, (&got, &expected)) in k.iter().zip(k_orig.iter()).enumerate() {
            assert!(
                approx_eq(got, expected, 1e-4),
                "k[{i}]: expected {expected}, got {got}"
            );
        }
    }

    // ---- Test 4: base=10000 vs base=1000000 produce different frequencies ----
    #[test]
    fn different_bases_different_frequencies() {
        let rope_llama = RoPE::new(8, 4, 10000.0);
        let rope_qwen = RoPE::new(8, 4, 1000000.0);

        // At position 1, dim pair 1, the rotation angle differs
        // Llama: angle = 1 / 10000^(2/8) = 1/10 = 0.1
        // Qwen:  angle = 1 / 1000000^(2/8) = 1/31.62.. ~ 0.0316
        let half_d = 4;
        let idx = 1 * half_d + 1; // pos=1, pair=1
        let sin_llama = rope_llama.sin_cache()[idx];
        let sin_qwen = rope_qwen.sin_cache()[idx];

        // Qwen's larger base means slower rotation (smaller angle, smaller sin)
        assert!(
            sin_llama.abs() > sin_qwen.abs(),
            "Llama base=10000 should rotate faster than Qwen base=1000000: \
             sin_llama={sin_llama}, sin_qwen={sin_qwen}"
        );

        // Verify the actual values
        let angle_llama = 1.0f32 / 10000.0f32.powf(2.0 / 8.0);
        let angle_qwen = 1.0f32 / 1000000.0f32.powf(2.0 / 8.0);
        assert!(approx_eq(sin_llama, angle_llama.sin(), EPS));
        assert!(approx_eq(sin_qwen, angle_qwen.sin(), EPS));
    }

    // ---- Test 5: position 0 is identity (cos=1, sin=0) ----
    #[test]
    fn position_zero_is_identity() {
        let rope = RoPE::new(16, 8, 10000.0);
        let half_d = 8;

        for i in 0..half_d {
            let idx = 0 * half_d + i; // pos=0
            assert!(
                approx_eq(rope.cos_cache()[idx], 1.0, EPS),
                "cos[0,{i}] should be 1.0, got {}", rope.cos_cache()[idx]
            );
            assert!(
                approx_eq(rope.sin_cache()[idx], 0.0, EPS),
                "sin[0,{i}] should be 0.0, got {}", rope.sin_cache()[idx]
            );
        }

        // Applying forward to data at position 0 should not change it
        let mut q = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                         9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0];
        let mut k = q.clone();
        let orig = q.clone();

        rope.apply_forward(&mut q, &mut k, 1, 1, 1, 1);

        for (i, (&got, &expected)) in q.iter().zip(orig.iter()).enumerate() {
            assert!(
                approx_eq(got, expected, EPS),
                "position 0 should be identity: q[{i}] expected {expected}, got {got}"
            );
        }
    }

    // ---- Test 6: large d_head (128) has no numerical issues ----
    #[test]
    fn large_d_head_no_numerical_issues() {
        let d_head = 128;
        let rope = RoPE::new(d_head, 2048, 10000.0);
        let half_d = d_head / 2;

        // Check all cached values are finite
        for val in rope.cos_cache().iter().chain(rope.sin_cache().iter()) {
            assert!(val.is_finite(), "cache contains non-finite value: {val}");
        }

        // Check pythagorean identity at a few extreme positions
        for p in [0, 1, 1023, 2047] {
            for i in [0, 1, half_d / 2, half_d - 1] {
                let idx = p * half_d + i;
                let c = rope.cos_cache()[idx];
                let s = rope.sin_cache()[idx];
                assert!(
                    approx_eq(c * c + s * s, 1.0, EPS),
                    "identity violation at pos={p}, pair={i}"
                );
            }
        }

        // Forward + backward roundtrip
        let n = 1 * 4 * 2 * d_head; // batch=1, seq=4, heads=2
        let orig: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        let mut q = orig.clone();
        let mut k = vec![0.0; 1 * 4 * 1 * d_head]; // 1 kv head

        rope.apply_forward(&mut q, &mut k, 1, 4, 2, 1);
        rope.apply_backward(&mut q, &mut k, 1, 4, 2, 1);

        for (i, (&got, &expected)) in q.iter().zip(orig.iter()).enumerate() {
            assert!(
                approx_eq(got, expected, 1e-3),
                "roundtrip failed at q[{i}]: expected {expected}, got {got}"
            );
        }
    }

    // ---- Test 7: batch dimension — same rotation per batch element ----
    #[test]
    fn batch_same_rotation() {
        let rope = RoPE::new(8, 4, 10000.0);
        let seq_len = 3;
        let n_heads = 2;
        let d_head = 8;
        let elems_per_batch = seq_len * n_heads * d_head;

        // Two identical batch elements
        let single: Vec<f32> = (0..elems_per_batch).map(|i| i as f32 + 1.0).collect();
        let mut q_batched: Vec<f32> = single.iter().chain(single.iter()).cloned().collect();
        let mut k_batched = vec![0.0; 2 * seq_len * 1 * d_head];

        rope.apply_forward(&mut q_batched, &mut k_batched, 2, seq_len, n_heads, 1);

        // Batch 0 and batch 1 should produce identical results
        let (b0, b1) = q_batched.split_at(elems_per_batch);
        for (i, (&a, &b)) in b0.iter().zip(b1.iter()).enumerate() {
            assert!(
                approx_eq(a, b, EPS),
                "batch elements differ at index {i}: b0={a}, b1={b}"
            );
        }
    }

    // ---- Test 8: n_heads vs n_kv_heads ----
    #[test]
    fn q_and_k_different_head_counts() {
        let rope = RoPE::new(8, 4, 10000.0);
        let batch = 1;
        let seq_len = 2;
        let n_heads = 8;
        let n_kv_heads = 2;
        let d_head = 8;

        let mut q = vec![1.0; batch * seq_len * n_heads * d_head];
        let mut k = vec![1.0; batch * seq_len * n_kv_heads * d_head];

        // Should not panic — Q and K have different sizes
        rope.apply_forward(&mut q, &mut k, batch, seq_len, n_heads, n_kv_heads);

        assert_eq!(q.len(), batch * seq_len * n_heads * d_head);
        assert_eq!(k.len(), batch * seq_len * n_kv_heads * d_head);

        // Q at position 1 should be rotated (not all 1.0 anymore)
        let any_changed_q = q[n_heads * d_head..].iter().any(|&v| (v - 1.0).abs() > EPS);
        assert!(any_changed_q, "Q at position 1 should be rotated");

        let any_changed_k = k[n_kv_heads * d_head..].iter().any(|&v| (v - 1.0).abs() > EPS);
        assert!(any_changed_k, "K at position 1 should be rotated");
    }

    // ---- Test 9: frequencies decrease with dimension index ----
    #[test]
    fn frequencies_decrease_with_dim_index() {
        let rope = RoPE::new(32, 8, 10000.0);
        let half_d = 16;
        // At position 1, the rotation angle for each dim pair is:
        //   angle(i) = 1 / base^(2i/d_head)
        // These angles decrease with i (higher dims rotate slower).
        // So |sin(angle(i))| should decrease (for small enough angles).
        let pos = 1;
        let mut prev_sin_abs = f32::MAX;
        for i in 0..half_d {
            let idx = pos * half_d + i;
            let sin_abs = rope.sin_cache()[idx].abs();
            assert!(
                sin_abs <= prev_sin_abs + EPS,
                "sin should decrease with dim pair: pair {i} has |sin|={sin_abs}, \
                 but prev was {prev_sin_abs}"
            );
            prev_sin_abs = sin_abs;
        }

        // The last dim pair should have near-zero rotation at position 1
        let last_sin = rope.sin_cache()[pos * half_d + half_d - 1].abs();
        assert!(
            last_sin < 0.01,
            "last dim pair should rotate very slowly: |sin|={last_sin}"
        );
    }

    // ---- Test 10: edge case seq_len=1 ----
    #[test]
    fn seq_len_one() {
        let rope = RoPE::new(8, 4, 10000.0);
        let d_head = 8;
        let n_heads = 2;

        // seq_len=1 means only position 0, which is identity
        let orig: Vec<f32> = (0..n_heads * d_head).map(|i| i as f32 + 1.0).collect();
        let mut q = orig.clone();
        let mut k = orig.clone();

        rope.apply_forward(&mut q, &mut k, 1, 1, n_heads, n_heads);

        for (i, (&got, &expected)) in q.iter().zip(orig.iter()).enumerate() {
            assert!(
                approx_eq(got, expected, EPS),
                "seq_len=1 should be identity: q[{i}] expected {expected}, got {got}"
            );
        }
    }

    // ---- Test 11: forward preserves vector magnitude ----
    #[test]
    fn forward_preserves_magnitude() {
        // Rotation is an orthogonal transformation: it preserves norms.
        // For each pair (x0, x1), the rotated (x0', x1') should have the same L2 norm.
        let rope = RoPE::new(8, 8, 10000.0);
        let d_head = 8;
        let half_d = 4;

        let mut q = vec![3.0, 4.0, 1.0, 2.0, 5.0, 12.0, 7.0, 24.0]; // known norms: 5, sqrt(5), 13, 25
        let mut k = vec![0.0; d_head];

        // Apply at position 3 (non-trivial rotation)
        rope.apply_forward(&mut q, &mut k, 1, 1, 1, 1);
        // Wait — position is always 0 for seq_len=1. Let me use seq_len > 1.

        // Reset and use multiple positions
        let mut q2 = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // pos 0 (placeholder)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // pos 1
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // pos 2
            3.0, 4.0, 1.0, 2.0, 5.0, 12.0, 7.0, 24.0, // pos 3
        ];
        let mut k2 = vec![0.0; 4 * d_head];

        let norms_before: Vec<f32> = (0..half_d)
            .map(|i| {
                let off = 3 * d_head + 2 * i;
                let sum: f32 = q2[off] * q2[off] + q2[off + 1] * q2[off + 1];
                sum.sqrt()
            })
            .collect();

        rope.apply_forward(&mut q2, &mut k2, 1, 4, 1, 1);

        for i in 0..half_d {
            let off = 3 * d_head + 2 * i;
            let norm_after = (q2[off] * q2[off] + q2[off + 1] * q2[off + 1]).sqrt();
            assert!(
                approx_eq(norm_after, norms_before[i], 1e-4),
                "pair {i}: magnitude changed from {} to {norm_after}",
                norms_before[i]
            );
        }
    }

    // ---- Test 12: cache values match analytical formula ----
    #[test]
    fn cache_matches_analytical() {
        let d_head = 16;
        let max_seq = 10;
        let base = 10000.0f32;
        let rope = RoPE::new(d_head, max_seq, base);
        let half_d = d_head / 2;

        for p in 0..max_seq {
            for i in 0..half_d {
                let freq = 1.0 / base.powf(2.0 * i as f32 / d_head as f32);
                let angle = p as f32 * freq;
                let idx = p * half_d + i;
                assert!(
                    approx_eq(rope.cos_cache()[idx], angle.cos(), EPS),
                    "cos mismatch at p={p}, i={i}"
                );
                assert!(
                    approx_eq(rope.sin_cache()[idx], angle.sin(), EPS),
                    "sin mismatch at p={p}, i={i}"
                );
            }
        }
    }
}
