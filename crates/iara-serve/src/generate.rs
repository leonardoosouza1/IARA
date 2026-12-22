// ============================================================================
// generate.rs — Autoregressive text generation loop
// ============================================================================
// Wraps the sampling pipeline into a generation config + loop, over any engine
// that implements `ForwardPass` (plain, prompt lookup and speculative loops).
// ============================================================================

use std::collections::HashMap;

use crate::sampler::{SamplerChain, SamplingParams};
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
    /// Prompt lookup for greedy decoding: guess the next tokens from earlier text and
    /// check several per step. Faster on repetitive text, never changes the output.
    pub lookup: bool,
    /// The llama.cpp sampler chain; `None` keeps the sampler above (temperature,
    /// top-k, top-p, xorshift). Greedy chains use the same argmax path either way.
    pub sampling: Option<SamplingParams>,
    /// Stop strings (applied to the decoded text by `ModelServer`).
    pub stops: Vec<String>,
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
            lookup: true,
            sampling: None,
            stops: Vec::new(),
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

    /// Most tokens [`verify_greedy`](Self::verify_greedy) takes; 1 = not supported.
    fn verify_width(&self) -> usize {
        1
    }

    /// Append `tokens` to the cached sequence and return the greedy next token after
    /// each, exactly as feeding them one by one would.
    fn verify_greedy(&mut self, _tokens: &[u32]) -> Vec<u32> {
        unimplemented!("verify_width() is 1")
    }

    /// Keep only the first `len` cached tokens.
    fn rewind_to(&mut self, _len: usize) {
        unimplemented!("verify_width() is 1")
    }

    /// Longest sequence (prompt + generated) the model can process.
    fn context_len(&self) -> usize {
        usize::MAX
    }

    /// Tokens whose keys and values are in the cache, if the model can keep them
    /// between generations and [`rewind_to`](Self::rewind_to) a shorter prefix.
    fn cached_len(&self) -> Option<usize> {
        None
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
    generate_streaming(model, prompt_tokens, config, |_| true)
}

/// Earlier positions of every 2- and 3-gram of a token sequence.
#[derive(Default)]
struct NgramIndex {
    /// n-gram -> index of the token that followed its latest occurrence.
    after: [HashMap<[u32; 3], usize>; 2],
    indexed: usize,
}

impl NgramIndex {
    /// Key of the `n` tokens before `end` (shorter keys are padded with MAX).
    fn key(seq: &[u32], end: usize, n: usize) -> [u32; 3] {
        let mut k = [u32::MAX; 3];
        k[..n].copy_from_slice(&seq[end - n..end]);
        k
    }

    /// Add the n-grams whose following token is already known.
    fn extend(&mut self, seq: &[u32]) {
        for i in self.indexed.max(2)..seq.len() {
            for n in [2, 3] {
                if i >= n {
                    self.after[n - 2].insert(Self::key(seq, i, n), i);
                }
            }
        }
        self.indexed = seq.len();
    }

    /// Guess up to `count` tokens after `seq` from the latest occurrence of its last
    /// `n` tokens. A match that reaches the end of `seq` continues periodically.
    fn guess(&self, seq: &[u32], n: usize, count: usize) -> Vec<u32> {
        let Some(&at) = (seq.len() > n).then(|| self.after[n - 2].get(&Self::key(seq, seq.len(), n))).flatten() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(count);
        for i in at..at + count {
            out.push(if i < seq.len() { seq[i] } else { out[i - seq.len()] });
        }
        out
    }
}

/// Counters of a prompt-lookup run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookupStats {
    /// Model steps with a single token.
    pub plain_steps: usize,
    /// Model steps that checked guesses.
    pub verify_steps: usize,
    /// Guessed tokens.
    pub guessed: usize,
    /// Guessed tokens the model agreed with.
    pub accepted: usize,
}

/// Accepted guesses per verification below which an n-gram length is not used. A
/// verification of 4 tokens costs about 1.6 plain steps (Qwen3-4B Q4_K_M: 12 ms against
/// 7.3), so it needs more than 0.6 accepted guesses to pay off.
const LOOKUP_MIN_GAIN: f32 = 0.8;

/// Greedy generation with prompt lookup: the continuation of the latest occurrence of
/// the last tokens is checked `width - 1` tokens at a time.
///
/// `sequence` is the prompt; the model must be reset. The tokens are those of plain
/// greedy decoding as long as `verify_greedy` keeps its contract.
pub fn generate_lookup<F>(
    model: &mut dyn ForwardPass,
    mut sequence: Vec<u32>,
    config: &GenerateConfig,
    width: usize,
    mut on_token: F,
) -> (Vec<u32>, LookupStats)
where
    F: FnMut(u32) -> bool,
{
    let prompt_len = sequence.len();
    let mut stats = LookupStats::default();
    let mut index = NgramIndex::default();
    // Expected accepted guesses per verification, by n-gram length.
    let mut gain = [1.0f32, 1.5];
    let mut first = true;
    while sequence.len() - prompt_len < config.max_tokens && sequence.len() <= model.context_len() {
        let room = (config.max_tokens - (sequence.len() - prompt_len)).min(model.context_len() + 1 - sequence.len());
        let mut guess = Vec::new();
        let mut used = 0;
        if !first && room > 1 && width > 1 {
            index.extend(&sequence);
            for n in [3, 2] {
                guess = index.guess(&sequence, n, (width - 1).min(room - 1));
                if guess.is_empty() {
                    continue;
                }
                used = n - 2;
                if gain[used] < LOOKUP_MIN_GAIN {
                    gain[used] += 0.02; // try again after a while
                    guess.clear();
                }
                break;
            }
        }
        first = false;

        let next = if guess.is_empty() {
            stats.plain_steps += 1;
            vec![model.forward_argmax(&sequence)]
        } else {
            let mut tokens = vec![sequence[sequence.len() - 1]];
            tokens.extend_from_slice(&guess);
            let mut next = model.verify_greedy(&tokens);
            let agreed = guess.iter().zip(&next).take_while(|(g, t)| g == t).count();
            stats.verify_steps += 1;
            stats.guessed += guess.len();
            stats.accepted += agreed;
            gain[used] += 0.2 * (agreed as f32 - gain[used]);
            model.rewind_to(sequence.len() + agreed);
            next.truncate(agreed + 1);
            next
        };
        for token in next {
            if config.stop_token == Some(token) {
                return (sequence.split_off(prompt_len), stats);
            }
            sequence.push(token);
            if !on_token(token) {
                return (sequence.split_off(prompt_len), stats);
            }
        }
    }
    (sequence.split_off(prompt_len), stats)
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

    // A prompt longer than the context has no room: nothing is generated.
    if sequence.len() > model.context_len() {
        return SpeculativeResult { tokens: generated, total_drafted, total_accepted };
    }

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
        // The drafts and the validation write positions up to len + draft_count.
        let room = model.context_len() - sequence.len();
        let draft_count = n_draft.min(config.max_tokens - generated.len() - 1).min(room);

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
    on_token: F,
) -> Vec<u32>
where
    F: FnMut(u32) -> bool, // return false to abort early
{
    model.reset();
    generate_streaming_from(model, prompt_tokens, config, on_token)
}

/// Like [`generate_streaming`], but the model is not reset: whatever prefix of
/// `prompt_tokens` its cache already holds ([`ForwardPass::cached_len`] after a
/// [`rewind_to`](ForwardPass::rewind_to)) is not computed again.
pub fn generate_streaming_from<F>(
    model: &mut dyn ForwardPass,
    prompt_tokens: &[u32],
    config: &GenerateConfig,
    mut on_token: F,
) -> Vec<u32>
where
    F: FnMut(u32) -> bool,
{
    let mut rng = Rng::new(config.seed);
    let mut sequence: Vec<u32> = prompt_tokens.to_vec();
    let mut generated: Vec<u32> = Vec::with_capacity(config.max_tokens);
    let mut chain = match config.sampling.as_ref().map(|p| SamplerChain::new(p, model.vocab_size(), model.context_len().min(1 << 20))) {
        None => None,
        Some(Ok(c)) => Some(c),
        Some(Err(e)) => {
            eprintln!("[generate] sampler settings refused: {e}");
            return generated;
        }
    };
    if let Some(c) = chain.as_mut() {
        // The penalties see the prompt, as in llama.cpp.
        for &t in &sequence[sequence.len().saturating_sub(model.context_len().min(1 << 20))..] {
            c.accept(t);
        }
    }

    // Greedy decoding: use GPU argmax to avoid D2H of full logits.
    let is_greedy = chain.as_ref().map_or(config.temperature < 0.001, |c| c.is_plain_greedy());
    let width = if is_greedy && config.lookup { model.verify_width() } else { 1 };
    if width > 1 {
        return generate_lookup(model, sequence, config, width, on_token).0;
    }

    for _ in 0..config.max_tokens {
        if sequence.len() > model.context_len() {
            break; // context full: there is no room to feed the last token
        }
        let token_id = if is_greedy {
            model.forward_argmax(&sequence)
        } else if let Some(c) = chain.as_mut() {
            let logits = model.forward(&sequence);
            match c.sample(&logits) {
                Ok(t) => { c.accept(t); t }
                Err(e) => {
                    eprintln!("[generate] {e}");
                    break;
                }
            }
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
    use crate::sampler::SamplingParams;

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
        fn rewind_to(&mut self, len: usize) {
            self.cache.truncate(len);
        }
        fn cached_len(&self) -> Option<usize> {
            Some(self.cache.len())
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

    /// The toy model with batched verification.
    struct VerifyingModel(CachedModel);

    impl ForwardPass for VerifyingModel {
        fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
            self.0.forward(tokens)
        }
        fn vocab_size(&self) -> usize {
            11
        }
        fn reset(&mut self) {
            self.0.reset();
        }
        fn verify_width(&self) -> usize {
            4
        }
        fn verify_greedy(&mut self, tokens: &[u32]) -> Vec<u32> {
            assert!(tokens.len() <= 4);
            let from = self.0.cache.len();
            self.0.cache.extend_from_slice(tokens);
            (from..self.0.cache.len()).map(|i| CachedModel::next(&self.0.cache[..=i])).collect()
        }
        fn rewind_to(&mut self, len: usize) {
            self.0.cache.truncate(len);
        }
        fn context_len(&self) -> usize {
            60
        }
    }

    /// Panics exactly where `QuantModel::feed` asserts: a sequence longer than
    /// the context (`len + new tokens > max_seq`).
    struct FullContextModel {
        cache: usize,
        context: usize,
    }

    impl FullContextModel {
        fn feed(&mut self, tokens: &[u32]) -> u32 {
            assert!(tokens.len() <= self.context, "context of {} tokens is full", self.context);
            self.cache = tokens.len();
            (tokens.len() % 7) as u32
        }
    }

    impl ForwardPass for FullContextModel {
        fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
            let t = self.feed(tokens);
            (0..10).map(|i| if i == t { 5.0 } else { 0.0 }).collect()
        }
        fn forward_argmax(&mut self, tokens: &[u32]) -> u32 {
            self.feed(tokens)
        }
        fn vocab_size(&self) -> usize {
            10
        }
        fn reset(&mut self) {
            self.cache = 0;
        }
        fn context_len(&self) -> usize {
            self.context
        }
        fn cached_len(&self) -> Option<usize> {
            Some(self.cache)
        }
        fn verify_width(&self) -> usize {
            4
        }
        fn verify_greedy(&mut self, tokens: &[u32]) -> Vec<u32> {
            assert!(self.cache + tokens.len() <= self.context, "context of {} tokens is full", self.context);
            (0..tokens.len()).map(|_| { self.cache += 1; (self.cache % 7) as u32 }).collect()
        }
        fn rewind_to(&mut self, len: usize) {
            self.cache = len;
        }
    }

    /// Risk "a full context brings the quantised engine down": every generation
    /// loop stops before feeding past the context, for prompts that leave no room,
    /// fill the context or pass it, greedy, with prompt lookup and sampled.
    #[test]
    fn generation_never_feeds_past_the_context() {
        let context = 16;
        for prompt_len in [1usize, 12, 15, 16, 17, 40] {
            let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| i % 10).collect();
            for (temperature, lookup) in [(0.0, false), (0.0, true), (0.8, false)] {
                let config = GenerateConfig { max_tokens: 50, temperature, lookup, ..Default::default() };
                let out = generate_streaming(&mut FullContextModel { cache: 0, context }, &prompt, &config, |_| true);
                // No panic is the result; and nothing is generated past the context.
                assert!(prompt_len + out.len() <= (context + 1).max(prompt_len), "prompt {prompt_len}: {} tokens", out.len());
            }
        }
    }

    impl SpeculativeForwardPass for FullContextModel {
        fn forward_early_exit(&mut self, tokens: &[u32], _n_layers: usize) -> Vec<f32> {
            self.forward(tokens)
        }
        fn forward_validate(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
            let from = self.cache;
            self.feed(tokens);
            (from..tokens.len()).map(|i| (0..10).map(|j| if j == i % 7 { 5.0 } else { 0.0 }).collect()).collect()
        }
        fn rewind_cache(&mut self, len: usize) {
            self.cache = len;
        }
        fn cache_len(&self) -> usize {
            self.cache
        }
        fn n_layers(&self) -> usize {
            4
        }
    }

    /// Risk 10 for the f32 engine: the speculative loop drafted `n_draft` tokens
    /// with no room check and fed a prompt longer than the context, which panics
    /// the model (`total_len <= cache.max_seq` in `TransformerModel`). It must stop
    /// at the context like the plain loop, greedy and sampled.
    #[test]
    fn speculative_generation_never_feeds_past_the_context() {
        let context = 16;
        for prompt_len in [1usize, 9, 12, 15, 16, 17, 40] {
            let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| i % 10).collect();
            for temperature in [0.0, 0.8] {
                for n_draft in [1, 4, 16] {
                    let config = GenerateConfig { max_tokens: 50, temperature, ..Default::default() };
                    let out = generate_speculative(&mut FullContextModel { cache: 0, context }, &prompt, &config, n_draft, 1);
                    assert!(
                        prompt_len + out.tokens.len() <= (context + 1).max(prompt_len),
                        "prompt {prompt_len} draft {n_draft}: {} tokens", out.tokens.len()
                    );
                }
            }
        }
    }

    #[test]
    fn lookup_equals_plain_greedy() {
        let mut accepted = 0;
        for prompt in [vec![1u32, 2, 3], vec![4, 4], vec![5], vec![9, 0, 7, 5, 2, 9, 0, 7, 5, 2]] {
            for max_tokens in [1, 2, 3, 7, 40, 200] {
                for stop_token in [None, Some(6)] {
                    let config = GenerateConfig { max_tokens, temperature: 0.0, stop_token, lookup: false, ..Default::default() };
                    let plain = generate(&mut VerifyingModel(CachedModel { cache: vec![] }), &prompt, &config);
                    let mut seen = Vec::new();
                    let (got, stats) = generate_lookup(
                        &mut VerifyingModel(CachedModel { cache: vec![] }), prompt.clone(), &config, 4,
                        |t| { seen.push(t); true },
                    );
                    assert_eq!(got, plain, "prompt {prompt:?} max {max_tokens} stop {stop_token:?}");
                    assert_eq!(seen, got);
                    accepted += stats.accepted;
                }
            }
        }
        assert!(accepted > 0, "the test never accepted a guess");
    }

    #[test]
    fn ngram_guess_continues_a_period() {
        let seq = [7, 1, 2, 1, 2];
        let mut i = NgramIndex::default();
        i.extend(&seq);
        assert_eq!(i.guess(&seq, 2, 4), [1, 2, 1, 2]);
        assert!(i.guess(&[7, 1, 2, 1, 9], 2, 4).is_empty());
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

    /// The llama.cpp chain at temperature 0 gives the tokens of the old greedy path.
    #[test]
    fn the_greedy_chain_matches_the_old_greedy_path() {
        let prompt = [1, 4, 2];
        let old = GenerateConfig { max_tokens: 30, temperature: 0.0, lookup: false, ..Default::default() };
        let new = GenerateConfig { sampling: Some(SamplingParams { temperature: 0.0, ..Default::default() }), ..old.clone() };
        let a = generate(&mut CachedModel { cache: vec![] }, &prompt, &old);
        let b = generate(&mut CachedModel { cache: vec![] }, &prompt, &new);
        assert_eq!(a, b);
        assert_eq!(a.len(), 30);
    }

    /// A sampled chain is deterministic given its seed, and a seed changes the draw.
    #[test]
    fn a_sampled_chain_is_deterministic() {
        let prompt = [1, 4, 2];
        let config = |seed| GenerateConfig {
            max_tokens: 40,
            sampling: Some(SamplingParams { temperature: 3.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed, ..Default::default() }),
            ..Default::default()
        };
        let a = generate(&mut CachedModel { cache: vec![] }, &prompt, &config(7));
        assert_eq!(a, generate(&mut CachedModel { cache: vec![] }, &prompt, &config(7)));
        assert_ne!(a, generate(&mut CachedModel { cache: vec![] }, &prompt, &config(8)));
    }

    /// Continuing from a kept prefix gives what a fresh run gives, and the model
    /// is only asked for the tokens after the prefix (its `extend` checks that the
    /// cached entries match).
    #[test]
    fn a_kept_prefix_gives_the_same_tokens() {
        let config = GenerateConfig { max_tokens: 20, temperature: 0.0, lookup: false, ..Default::default() };
        let mut model = CachedModel { cache: vec![] };
        let first = generate(&mut model, &[3, 1, 4], &config);
        let mut next: Vec<u32> = vec![3, 1, 4];
        next.extend(&first[..10]);
        next.push(9);
        model.rewind_to(13);
        let reused = generate_streaming_from(&mut model, &next, &config, |_| true);
        let fresh = generate(&mut CachedModel { cache: vec![] }, &next, &config);
        assert_eq!(reused, fresh);
    }
}
