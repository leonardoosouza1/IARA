// ============================================================================
// generate.rs — Autoregressive text generation loop
// ============================================================================
// Wraps the sampling pipeline into a generation config + loop.
// Model forward pass is `todo!()` until iara-nn has a full forward.
// ============================================================================

use crate::sampling::{self, Rng};

/// Configuration for text generation.
#[derive(Clone, Debug)]
pub struct GenerateConfig {
    /// Maximum number of tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature. 0.0 = greedy.
    pub temperature: f32,
    /// Top-K filtering. 0 = disabled.
    pub top_k: usize,
    /// Top-P (nucleus) filtering. 1.0 = disabled.
    pub top_p: f32,
    /// PRNG seed for deterministic generation.
    pub seed: u64,
    /// Stop token id (EOS). Generation halts when this token is produced.
    pub stop_token: Option<u32>,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            seed: 42,
            stop_token: None,
        }
    }
}

/// Trait abstracting a model's forward pass for generation.
///
/// Implementations feed token ids and get back logits over the vocabulary.
pub trait ForwardPass {
    /// Run one step of the model: given the full sequence so far (including
    /// the most recently appended token), return logits for the next token.
    ///
    /// `tokens` is the complete sequence (prompt + generated so far).
    /// Returns a Vec<f32> of length vocab_size.
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32>;

    /// GPU-side argmax: run forward and return only the token index with the
    /// highest logit value, without transferring the full logits vector to host.
    ///
    /// Default implementation falls back to `forward()` + CPU argmax.
    /// GPU implementations override this to avoid the ~600 KB D2H per token.
    fn forward_argmax(&mut self, tokens: &[u32]) -> u32 {
        let logits = self.forward(tokens);
        sampling::argmax(&logits) as u32
    }

    /// Vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Reset any internal state (e.g. KV cache) before a new generation.
    fn reset(&mut self);

    /// Longest sequence (prompt + generated) the model can process.
    fn context_len(&self) -> usize {
        usize::MAX
    }
}

/// Extended trait for models that support speculative (MTP) decoding.
pub trait SpeculativeForwardPass: ForwardPass {
    /// Forward through only the first `n_layers` blocks (early-exit).
    /// Does NOT advance the KV cache — the caller manages that.
    fn forward_early_exit(&mut self, tokens: &[u32], n_layers: usize) -> Vec<f32>;

    /// Forward through ALL layers, processing multiple new tokens at once.
    /// Returns logits for each new token (not just the last).
    /// Updates the KV cache to include all new tokens.
    fn forward_validate(&mut self, tokens: &[u32]) -> Vec<Vec<f32>>;

    /// Rewind KV cache to a given length (discard draft token entries).
    fn rewind_cache(&mut self, len: usize);

    /// Current KV cache length.
    fn cache_len(&self) -> usize;

    /// Total number of transformer layers.
    fn n_layers(&self) -> usize;
}

/// Autoregressive generation loop.
///
/// Given a model that implements `ForwardPass`, a prompt (as token ids), and
/// a `GenerateConfig`, produces up to `max_tokens` new token ids.
///
/// The loop:
/// 1. Feed prompt tokens through the model (prefill).
/// 2. Sample next token from the output logits.
/// 3. Append to sequence, repeat until max_tokens or stop_token.
pub fn generate(
    model: &mut dyn ForwardPass,
    prompt_tokens: &[u32],
    config: &GenerateConfig,
) -> Vec<u32> {
    model.reset();

    let mut rng = Rng::new(config.seed);
    let mut sequence: Vec<u32> = prompt_tokens.to_vec();
    let mut generated: Vec<u32> = Vec::with_capacity(config.max_tokens);

    // Greedy decoding: use GPU argmax to avoid D2H of full logits.
    let is_greedy = config.temperature < 0.001;

    for _ in 0..config.max_tokens {
        if sequence.len() > model.context_len() {
            break; // context full: there is no room to feed the last token
        }
        let token_id = if is_greedy {
            model.forward_argmax(&sequence)
        } else {
            let mut logits = model.forward(&sequence);
            sampling::sample_token(
                &mut logits,
                config.temperature,
                config.top_k,
                config.top_p,
                &mut rng,
            ) as u32
        };

        // Check stop condition.
        if let Some(eos) = config.stop_token {
            if token_id == eos {
                break;
            }
        }

        generated.push(token_id);
        sequence.push(token_id);
    }

    generated
}

/// Self-speculative generation with early-exit drafting.
///
/// Uses the first `draft_layers` transformer blocks as a cheap "draft model"
/// to predict `n_draft` tokens at a time, then validates all candidates in one
/// full forward pass. Accepted tokens skip full re-computation.
///
/// For greedy decoding (temperature=0), this produces **identical** output to
/// normal generation. For stochastic sampling, results may differ slightly
/// because the rejection step uses the full model's distribution.
///
/// **Speedup mechanism:** Each draft step costs ~(draft_layers/total_layers)
/// of a full step. If K out of N drafts are accepted, we save
/// K full forward passes at the cost of N cheap + 1 full pass.
/// Typical acceptance rate is 50-80% for early-exit with ~25% of layers.
pub fn generate_speculative(
    model: &mut dyn SpeculativeForwardPass,
    prompt_tokens: &[u32],
    config: &GenerateConfig,
    n_draft: usize,
    draft_layers: usize,
) -> SpeculativeResult {
    model.reset();

    let mut rng = Rng::new(config.seed);
    let mut sequence: Vec<u32> = prompt_tokens.to_vec();
    let mut generated: Vec<u32> = Vec::with_capacity(config.max_tokens);
    let mut total_drafted: usize = 0;
    let mut total_accepted: usize = 0;

    // Prefill: run full model on the prompt to populate KV cache.
    // Sample the first token from the prefill logits.
    {
        let mut prefill_logits = model.forward(&sequence);
        let first_token = sampling::sample_token(
            &mut prefill_logits,
            config.temperature, config.top_k, config.top_p, &mut rng,
        ) as u32;
        if config.stop_token == Some(first_token) {
            return SpeculativeResult { tokens: generated, total_drafted, total_accepted };
        }
        sequence.push(first_token);
        generated.push(first_token);
    }

    while generated.len() < config.max_tokens && sequence.len() <= model.context_len() {
        let draft_count = n_draft.min(config.max_tokens - generated.len() - 1);

        // Draft with the first layers only, then drop their K/V entries: the full model
        // writes its own.
        let cached = model.cache_len();
        let mut drafts: Vec<u32> = Vec::with_capacity(draft_count);
        for _ in 0..draft_count {
            let logits = model.forward_early_exit(&sequence, draft_layers);
            let token = sampling::argmax(&logits) as u32;
            drafts.push(token);
            sequence.push(token);
        }
        model.rewind_cache(cached);
        total_drafted += drafts.len();

        // Full model over the last known token and all drafts: entry i of the result
        // predicts what follows draft i - 1.
        let all_logits = model.forward_validate(&sequence);
        sequence.truncate(sequence.len() - drafts.len());

        for (i, mut logits) in all_logits.into_iter().enumerate() {
            let token = sampling::sample_token(
                &mut logits, config.temperature, config.top_k, config.top_p, &mut rng,
            ) as u32;
            if config.stop_token == Some(token) {
                return SpeculativeResult { tokens: generated, total_drafted, total_accepted };
            }
            sequence.push(token);
            generated.push(token);
            if drafts.get(i) != Some(&token) {
                break; // correction, or the bonus token after the last draft
            }
            total_accepted += 1;
        }
        // The newest token is never in the cache; everything after it was a wrong draft.
        model.rewind_cache(sequence.len() - 1);
    }

    SpeculativeResult { tokens: generated, total_drafted, total_accepted }
}

/// Streaming generation loop — calls `on_token` for each generated token.
///
/// Returns the full list of generated tokens. The callback receives each token
/// as it is produced, enabling SSE streaming.
pub fn generate_streaming<F>(
    model: &mut dyn ForwardPass,
    prompt_tokens: &[u32],
    config: &GenerateConfig,
    mut on_token: F,
) -> Vec<u32>
where
    F: FnMut(u32) -> bool, // return false to abort early
{
    model.reset();

    let mut rng = Rng::new(config.seed);
    let mut sequence: Vec<u32> = prompt_tokens.to_vec();
    let mut generated: Vec<u32> = Vec::with_capacity(config.max_tokens);

    let is_greedy = config.temperature < 0.001;

    for _ in 0..config.max_tokens {
        if sequence.len() > model.context_len() {
            break; // context full: there is no room to feed the last token
        }
        let token_id = if is_greedy {
            model.forward_argmax(&sequence)
        } else {
            let mut logits = model.forward(&sequence);
            sampling::sample_token(
                &mut logits,
                config.temperature,
                config.top_k,
                config.top_p,
                &mut rng,
            ) as u32
        };

        if let Some(eos) = config.stop_token {
            if token_id == eos {
                break;
            }
        }

        generated.push(token_id);
        sequence.push(token_id);

        if !on_token(token_id) {
            break;
        }
    }

    generated
}

/// Result of speculative generation, with acceptance statistics.
pub struct SpeculativeResult {
    /// Generated token IDs.
    pub tokens: Vec<u32>,
    /// Total draft tokens proposed.
    pub total_drafted: usize,
    /// Total draft tokens accepted (matched full model).
    pub total_accepted: usize,
}

// ── Stub model for testing ──────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// A trivial "model" that always returns logits where token 3 dominates.
    struct ConstantModel;

    impl ForwardPass for ConstantModel {
        fn forward(&mut self, _tokens: &[u32]) -> Vec<f32> {
            let mut logits = vec![0.0f32; 10];
            logits[3] = 100.0; // token 3 always wins
            logits
        }

        fn vocab_size(&self) -> usize {
            10
        }

        fn reset(&mut self) {}
    }

    /// Deterministic toy model with a real token cache. The draft (early exit) is
    /// wrong at every third position, so steps end in full, partial and no acceptance.
    struct CachedModel {
        cache: Vec<u32>,
    }

    impl CachedModel {
        fn next(seq: &[u32]) -> u32 {
            seq.iter().rev().take(5).enumerate().map(|(i, t)| (t + 1) * (i as u32 + 3)).sum::<u32>() % 11
        }

        fn logits(token: u32) -> Vec<f32> {
            (0..11).map(|i| if i == token { 5.0 } else { 0.0 }).collect()
        }

        fn extend(&mut self, tokens: &[u32]) -> usize {
            let from = self.cache.len();
            assert!(from < tokens.len(), "no new tokens");
            assert_eq!(self.cache, tokens[..from], "stale cache entries");
            self.cache = tokens.to_vec();
            from
        }
    }

    impl ForwardPass for CachedModel {
        fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
            self.extend(tokens);
            Self::logits(Self::next(tokens))
        }
        fn vocab_size(&self) -> usize {
            11
        }
        fn reset(&mut self) {
            self.cache.clear();
        }
    }

    impl SpeculativeForwardPass for CachedModel {
        fn forward_early_exit(&mut self, tokens: &[u32], _n_layers: usize) -> Vec<f32> {
            self.extend(tokens);
            let t = Self::next(tokens);
            Self::logits(if tokens.len() % 3 == 0 { (t + 1) % 11 } else { t })
        }
        fn forward_validate(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
            let from = self.extend(tokens);
            (from..tokens.len()).map(|i| Self::logits(Self::next(&tokens[..=i]))).collect()
        }
        fn rewind_cache(&mut self, len: usize) {
            self.cache.truncate(len);
        }
        fn cache_len(&self) -> usize {
            self.cache.len()
        }
        fn n_layers(&self) -> usize {
            4
        }
    }

    #[test]
    fn speculative_greedy_equals_plain_greedy() {
        for prompt in [vec![1u32, 2, 3], vec![4, 4], vec![9, 0, 7, 5, 2]] {
            for max_tokens in [1, 2, 7, 40] {
                for stop_token in [None, Some(6)] {
                    for n_draft in [1, 2, 3, 5] {
                        let config = GenerateConfig { max_tokens, temperature: 0.0, stop_token, ..Default::default() };
                        let plain = generate(&mut CachedModel { cache: vec![] }, &prompt, &config);
                        let spec = generate_speculative(&mut CachedModel { cache: vec![] }, &prompt, &config, n_draft, 1);
                        assert_eq!(spec.tokens, plain, "prompt {prompt:?} max {max_tokens} stop {stop_token:?} draft {n_draft}");
                    }
                }
            }
        }
    }

    #[test]
    fn generate_constant_model() {
        let mut model = ConstantModel;
        let config = GenerateConfig {
            max_tokens: 5,
            temperature: 1.0,
            ..Default::default()
        };
        let result = generate(&mut model, &[1, 2], &config);
        assert_eq!(result.len(), 5);
        assert!(result.iter().all(|&t| t == 3));
    }

    #[test]
    fn generate_stops_on_eos() {
        /// Model that returns token 3 twice, then EOS (token 9).
        struct EosModel {
            call_count: usize,
        }
        impl ForwardPass for EosModel {
            fn forward(&mut self, _tokens: &[u32]) -> Vec<f32> {
                self.call_count += 1;
                let mut logits = vec![0.0f32; 10];
                if self.call_count <= 2 {
                    logits[3] = 100.0;
                } else {
                    logits[9] = 100.0; // EOS
                }
                logits
            }
            fn vocab_size(&self) -> usize {
                10
            }
            fn reset(&mut self) {
                self.call_count = 0;
            }
        }

        let mut model = EosModel { call_count: 0 };
        let config = GenerateConfig {
            max_tokens: 100,
            temperature: 1.0,
            stop_token: Some(9),
            ..Default::default()
        };
        let result = generate(&mut model, &[1], &config);
        assert_eq!(result, vec![3, 3]); // stops before EOS is appended
    }

    #[test]
    fn generate_deterministic_with_seed() {
        /// Model with a non-trivial distribution.
        struct SoftModel;
        impl ForwardPass for SoftModel {
            fn forward(&mut self, _tokens: &[u32]) -> Vec<f32> {
                vec![1.0, 2.0, 3.0, 2.5, 1.5, 0.5, 0.1, 0.1, 0.1, 0.1]
            }
            fn vocab_size(&self) -> usize {
                10
            }
            fn reset(&mut self) {}
        }

        let config = GenerateConfig {
            max_tokens: 10,
            temperature: 1.0,
            seed: 12345,
            ..Default::default()
        };

        let mut model_a = SoftModel;
        let mut model_b = SoftModel;
        let result_a = generate(&mut model_a, &[0], &config);
        let result_b = generate(&mut model_b, &[0], &config);
        assert_eq!(result_a, result_b, "same seed must produce same output");
    }

    // ── Speculative decoding tests ────────────────────────────────────────

    /// Mock model supporting speculative (early-exit) decoding.
    /// The "draft" (early-exit) and "full" models agree perfectly —
    /// acceptance rate should be 100%.
    struct SpecConstantModel {
        cache_len: usize,
    }

    impl ForwardPass for SpecConstantModel {
        fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
            self.cache_len = tokens.len();
            let mut logits = vec![0.0f32; 10];
            logits[3] = 100.0;
            logits
        }
        fn vocab_size(&self) -> usize { 10 }
        fn reset(&mut self) { self.cache_len = 0; }
    }

    impl SpeculativeForwardPass for SpecConstantModel {
        fn forward_early_exit(&mut self, tokens: &[u32], _n_layers: usize) -> Vec<f32> {
            self.cache_len = tokens.len();
            let mut logits = vec![0.0f32; 10];
            logits[3] = 100.0; // draft agrees with full
            logits
        }
        fn forward_validate(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
            let old = self.cache_len;
            let new_count = tokens.len() - old;
            self.cache_len = tokens.len();
            (0..new_count).map(|_| {
                let mut logits = vec![0.0f32; 10];
                logits[3] = 100.0;
                logits
            }).collect()
        }
        fn rewind_cache(&mut self, len: usize) { self.cache_len = len; }
        fn cache_len(&self) -> usize { self.cache_len }
        fn n_layers(&self) -> usize { 24 }
    }

    #[test]
    fn speculative_matches_normal_greedy() {
        // With temperature=0 (greedy), speculative and normal must produce
        // the same token values. Speculative may generate 1 bonus token per
        // round when all drafts are accepted, so we compare the shared prefix.
        let config = GenerateConfig {
            max_tokens: 10,
            temperature: 0.0,
            ..Default::default()
        };

        let mut normal_model = ConstantModel;
        let normal_result = generate(&mut normal_model, &[1, 2], &config);

        let mut spec_model = SpecConstantModel { cache_len: 0 };
        let spec_result = generate_speculative(
            &mut spec_model, &[1, 2], &config, 4, 6,
        );

        // Speculative may overshoot by 1 bonus token per all-accepted round.
        assert!(
            spec_result.tokens.len() >= normal_result.len(),
            "speculative should generate at least as many tokens as normal"
        );
        // The first max_tokens tokens must match.
        let prefix = &spec_result.tokens[..normal_result.len()];
        assert_eq!(
            normal_result, prefix,
            "speculative greedy must match normal greedy on shared prefix"
        );
        // With a constant model, all drafts should be accepted.
        assert!(spec_result.total_accepted > 0, "should accept drafts");
    }

    #[test]
    fn speculative_acceptance_stats() {
        let mut model = SpecConstantModel { cache_len: 0 };
        let config = GenerateConfig {
            max_tokens: 20,
            temperature: 0.0,
            ..Default::default()
        };
        let result = generate_speculative(&mut model, &[1], &config, 4, 6);

        // Speculative may overshoot by 1 bonus token per all-accepted round.
        assert!(
            result.tokens.len() >= 20,
            "should generate at least max_tokens (got {})", result.tokens.len(),
        );
        // Perfect agreement: acceptance rate should be 100%.
        assert_eq!(
            result.total_accepted, result.total_drafted,
            "constant model should have 100% acceptance"
        );
    }

    #[test]
    fn speculative_with_rejection() {
        /// Model where draft (early-exit) always predicts token 5,
        /// but the full model always predicts token 3.
        /// Every draft should be rejected.
        struct DisagreeModel {
            cache_len: usize,
        }

        impl ForwardPass for DisagreeModel {
            fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
                self.cache_len = tokens.len();
                let mut logits = vec![0.0f32; 10];
                logits[3] = 100.0;
                logits
            }
            fn vocab_size(&self) -> usize { 10 }
            fn reset(&mut self) { self.cache_len = 0; }
        }

        impl SpeculativeForwardPass for DisagreeModel {
            fn forward_early_exit(&mut self, tokens: &[u32], _n_layers: usize) -> Vec<f32> {
                self.cache_len = tokens.len();
                let mut logits = vec![0.0f32; 10];
                logits[5] = 100.0; // draft picks token 5
                logits
            }
            fn forward_validate(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
                let old = self.cache_len;
                let new_count = tokens.len() - old;
                self.cache_len = tokens.len();
                (0..new_count).map(|_| {
                    let mut logits = vec![0.0f32; 10];
                    logits[3] = 100.0; // full picks token 3
                    logits
                }).collect()
            }
            fn rewind_cache(&mut self, len: usize) { self.cache_len = len; }
            fn cache_len(&self) -> usize { self.cache_len }
            fn n_layers(&self) -> usize { 24 }
        }

        let mut model = DisagreeModel { cache_len: 0 };
        let config = GenerateConfig {
            max_tokens: 5,
            temperature: 0.0,
            ..Default::default()
        };
        let result = generate_speculative(&mut model, &[1], &config, 4, 6);

        // Output should still be all token 3 (from the full model).
        assert!(result.tokens.iter().all(|&t| t == 3),
                "rejected drafts should use full model's token");
        // Zero acceptance because draft and full disagree.
        assert_eq!(result.total_accepted, 0, "should have 0 acceptance");
        assert!(result.total_drafted > 0, "should have drafted tokens");
    }
}
