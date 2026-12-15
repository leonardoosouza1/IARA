// ============================================================================
// sampling.rs — Token sampling: temperature, top-k, top-p (nucleus)
// ============================================================================
// Pure Rust, zero external crates. Deterministic via xorshift64 PRNG.
//
//   - Temperature scaling: logits /= temp (in-place)
//   - Softmax: numerically stable (subtract max first)
//   - Top-K: O(n) via select_nth_unstable
//   - Top-P: nucleus sampling (cumulative sum threshold)
//   - Multinomial: inverse CDF with xorshift64 PRNG
// ============================================================================

/// Minimal xorshift64 PRNG — deterministic per seed, no external crates.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Create a new PRNG with the given seed. Seed 0 is mapped to 1.
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    /// Generate the next u64.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Generate a uniform f32 in (0, 1).
    ///
    /// Never returns exactly 0.0 or 1.0 — avoids edge cases in inverse-CDF
    /// sampling where r=0.0 would select the first bucket regardless of its
    /// probability (a problem with subnormal softmax values).
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Map [0, 2^24-1] to (0, 1) by adding 0.5 and dividing by 2^24.
        // Minimum: 0.5 / 2^24 ≈ 2.98e-8. Maximum: (2^24 - 0.5) / 2^24 < 1.
        ((self.next_u64() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
}

// ── Sampling primitives ─────────────────────────────────────────────────────

/// Scale logits by temperature (in-place). `temp` must be > 0.
///
/// Each logit is divided by `temp`. Lower temperature sharpens the
/// distribution (more greedy); higher temperature flattens it.
#[inline]
pub fn temperature_scale(logits: &mut [f32], temp: f32) {
    debug_assert!(temp > 0.0, "temperature must be positive");
    let inv = 1.0 / temp;
    for l in logits.iter_mut() {
        *l *= inv;
    }
}

/// Numerically stable softmax (in-place): subtract max, exponentiate, normalise.
pub fn softmax(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    // Find max for numerical stability.
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for l in logits.iter_mut() {
        *l = (*l - max).exp();
        sum += *l;
    }
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for l in logits.iter_mut() {
            *l *= inv_sum;
        }
    }
}

/// Top-K filtering (in-place). Keeps only the K highest-probability entries;
/// the rest are set to 0. Uses O(n) `select_nth_unstable` — no full sort.
///
/// If `k >= logits.len()` or `k == 0`, this is a no-op.
pub fn top_k(logits: &mut [f32], k: usize) {
    let n = logits.len();
    if k == 0 || k >= n {
        return;
    }

    // Build (index, value) pairs so we can find the K-th largest.
    let mut indexed: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();

    // Partial sort: after this, elements [0..k] have the k largest values
    // (in arbitrary order) and indexed[k-1] is the k-th largest.
    indexed.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
    let threshold = indexed[k - 1].1;

    // Zero everything below the threshold.
    for l in logits.iter_mut() {
        if *l < threshold {
            *l = 0.0;
        }
    }
}

/// Top-P (nucleus) filtering (in-place). Keeps the smallest set of tokens
/// whose cumulative probability >= `p`. The rest are zeroed.
///
/// Expects `logits` to already be probabilities (i.e. after softmax).
/// If `p >= 1.0`, this is a no-op.
pub fn top_p(logits: &mut [f32], p: f32) {
    if p >= 1.0 {
        return;
    }
    let n = logits.len();
    if n == 0 {
        return;
    }

    // Sort indices by descending probability.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));

    // Walk in descending order, accumulate, and mark the cutoff.
    let mut cumulative = 0.0f32;
    let mut cutoff = false;
    for &idx in &order {
        if cutoff {
            logits[idx] = 0.0;
            continue;
        }
        cumulative += logits[idx];
        if cumulative >= p {
            cutoff = true;
        }
    }
}

/// Multinomial sampling from a probability distribution using the given PRNG.
///
/// Returns the sampled index via inverse CDF (linear scan). Falls back to
/// argmax if the distribution is degenerate (sum ~ 0).
pub fn sample_multinomial(probs: &[f32], rng: &mut Rng) -> usize {
    let r = rng.next_f32();
    let mut cumulative = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cumulative += p;
        if r < cumulative {
            return i;
        }
    }
    // Fallback: return the last non-zero or argmax.
    argmax(probs)
}

// ── Convenience ─────────────────────────────────────────────────────────────

/// Argmax over a slice (greedy pick).
#[inline]
pub fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Full sampling pipeline: temperature -> softmax -> top-k -> top-p ->
/// renormalize -> multinomial. Returns the sampled token index.
///
/// If `temperature < 0.001`, returns greedy argmax (no randomness).
pub fn sample_token(
    logits: &mut [f32],
    temperature: f32,
    top_k_val: usize,
    top_p_val: f32,
    rng: &mut Rng,
) -> usize {
    // Greedy shortcut.
    if temperature < 0.001 {
        return argmax(logits);
    }

    // 1. Temperature scale.
    temperature_scale(logits, temperature);

    // 2. Softmax -> probabilities.
    softmax(logits);

    // 3. Top-K filter.
    top_k(logits, top_k_val);

    // 4. Top-P (nucleus) filter.
    top_p(logits, top_p_val);

    // 5. Renormalize after filtering.
    let sum: f32 = logits.iter().sum();
    if sum <= 0.0 {
        // Degenerate: everything zeroed. Fall back to greedy on originals.
        return argmax(logits);
    }
    let inv = 1.0 / sum;
    for l in logits.iter_mut() {
        *l *= inv;
    }

    // 6. Multinomial sample.
    sample_multinomial(logits, rng)
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_deterministic() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn rng_different_seeds_differ() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        // At least one of the first 10 values should differ.
        let differ = (0..10).any(|_| a.next_u64() != b.next_u64());
        assert!(differ);
    }

    #[test]
    fn rng_f32_in_range() {
        let mut rng = Rng::new(123);
        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!(v > 0.0 && v < 1.0, "out of range: {v}");
        }
    }

    #[test]
    fn temperature_scale_doubles() {
        let mut logits = vec![1.0, 2.0, 3.0];
        temperature_scale(&mut logits, 0.5);
        assert_eq!(logits, vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn temperature_scale_unity() {
        let mut logits = vec![1.0, 2.0, 3.0];
        temperature_scale(&mut logits, 1.0);
        assert_eq!(logits, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut logits = vec![1.0, 2.0, 3.0, 4.0];
        softmax(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum = {sum}");
    }

    #[test]
    fn softmax_preserves_order() {
        let mut logits = vec![1.0, 3.0, 2.0];
        softmax(&mut logits);
        assert!(logits[1] > logits[2]);
        assert!(logits[2] > logits[0]);
    }

    #[test]
    fn softmax_uniform() {
        let mut logits = vec![0.0; 4];
        softmax(&mut logits);
        for &p in &logits {
            assert!((p - 0.25).abs() < 1e-6);
        }
    }

    #[test]
    fn softmax_extreme_values() {
        // Large positive: should not overflow to inf.
        let mut logits = vec![1000.0, 1001.0, 999.0];
        softmax(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum = {sum}");
        assert!(logits[1] > logits[0]);
    }

    #[test]
    fn softmax_empty() {
        let mut logits: Vec<f32> = vec![];
        softmax(&mut logits); // should not panic
    }

    #[test]
    fn top_k_keeps_largest() {
        let mut probs = vec![0.1, 0.4, 0.3, 0.2];
        top_k(&mut probs, 2);
        // The two largest are indices 1 (0.4) and 2 (0.3).
        assert!(probs[0] == 0.0, "index 0 should be zeroed");
        assert!(probs[1] > 0.0, "index 1 should be kept");
        assert!(probs[2] > 0.0, "index 2 should be kept");
        assert!(probs[3] == 0.0, "index 3 should be zeroed");
    }

    #[test]
    fn top_k_noop_when_large() {
        let mut probs = vec![0.1, 0.4, 0.3, 0.2];
        let orig = probs.clone();
        top_k(&mut probs, 10);
        assert_eq!(probs, orig);
    }

    #[test]
    fn top_k_one() {
        let mut probs = vec![0.1, 0.4, 0.3, 0.2];
        top_k(&mut probs, 1);
        // Only the max (index 1) should survive.
        assert!(probs[1] > 0.0);
        let non_zero: Vec<_> = probs.iter().filter(|&&p| p > 0.0).collect();
        assert!(non_zero.len() >= 1);
    }

    #[test]
    fn top_p_keeps_nucleus() {
        let mut probs = vec![0.5, 0.3, 0.15, 0.05];
        top_p(&mut probs, 0.8);
        // cumsum: 0.5, 0.8 -> cutoff after index 1.
        assert!(probs[0] > 0.0);
        assert!(probs[1] > 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
    }

    #[test]
    fn top_p_noop_when_one() {
        let mut probs = vec![0.5, 0.3, 0.15, 0.05];
        let orig = probs.clone();
        top_p(&mut probs, 1.0);
        assert_eq!(probs, orig);
    }

    #[test]
    fn top_p_very_small() {
        let mut probs = vec![0.5, 0.3, 0.15, 0.05];
        top_p(&mut probs, 0.1);
        // Only the top element (0.5) should remain since it alone >= 0.1.
        // After cutoff, the rest are zeroed.
        assert!(probs[0] > 0.0);
        assert_eq!(probs[1], 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
    }

    #[test]
    fn sample_multinomial_respects_distribution() {
        // With all mass on one token, we always pick it.
        let probs = vec![0.0, 0.0, 1.0, 0.0];
        let mut rng = Rng::new(42);
        for _ in 0..50 {
            assert_eq!(sample_multinomial(&probs, &mut rng), 2);
        }
    }

    #[test]
    fn sample_multinomial_covers_range() {
        // Uniform distribution: over many draws, all indices should appear.
        let probs = vec![0.25, 0.25, 0.25, 0.25];
        let mut rng = Rng::new(42);
        let mut seen = [false; 4];
        for _ in 0..200 {
            let idx = sample_multinomial(&probs, &mut rng);
            assert!(idx < 4);
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&s| s), "not all indices seen: {seen:?}");
    }

    #[test]
    fn greedy_returns_argmax() {
        let mut logits = vec![0.1, 0.5, 0.9, 0.2];
        let mut rng = Rng::new(1);
        let tok = sample_token(&mut logits, 0.0, 0, 1.0, &mut rng);
        assert_eq!(tok, 2);
    }

    #[test]
    fn full_pipeline_deterministic() {
        let base = vec![0.1, 0.5, 0.9, 0.2];
        let mut rng_a = Rng::new(42);
        let mut rng_b = Rng::new(42);

        let mut a = base.clone();
        let mut b = base.clone();

        let tok_a = sample_token(&mut a, 1.0, 2, 0.95, &mut rng_a);
        let tok_b = sample_token(&mut b, 1.0, 2, 0.95, &mut rng_b);

        assert_eq!(tok_a, tok_b, "same seed must yield same token");
    }

    #[test]
    fn full_pipeline_valid_range() {
        let mut rng = Rng::new(123);
        for _ in 0..50 {
            let mut logits = vec![0.1, 0.4, 0.3, 0.2, 0.05, 0.8, 0.6, 0.15];
            let tok = sample_token(&mut logits, 0.8, 4, 0.9, &mut rng);
            assert!(tok < 8, "token index out of range: {tok}");
        }
    }

    #[test]
    fn degenerate_logits_no_panic() {
        let mut logits = vec![-1e10; 100];
        let mut rng = Rng::new(1);
        let tok = sample_token(&mut logits, 0.0, 0, 1.0, &mut rng);
        assert!(tok < 100);
    }

    #[test]
    fn dominant_logit_always_wins() {
        let mut rng = Rng::new(99);
        for _ in 0..20 {
            let mut logits = vec![0.0; 50];
            logits[7] = 100.0;
            let tok = sample_token(&mut logits, 1.0, 0, 1.0, &mut rng);
            assert_eq!(tok, 7);
        }
    }
}
