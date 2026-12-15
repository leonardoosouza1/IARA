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

    /// Vocabulary size.
    fn vocab_size(&self) -> usize;

    /// Reset any internal state (e.g. KV cache) before a new generation.
    fn reset(&mut self);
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

    for _ in 0..config.max_tokens {
        // Forward pass: get logits for next token.
        let mut logits = model.forward(&sequence);

        // Sample.
        let token_id = sampling::sample_token(
            &mut logits,
            config.temperature,
            config.top_k,
            config.top_p,
            &mut rng,
        );
        let token_id = token_id as u32;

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
}
