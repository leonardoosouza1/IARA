//! Slots and continuous batching for a token model (Qwen-family on [`QuantModel`]),
//! after the `update_slots` loop of the llama.cpp server (`tools/server/server-context.cpp`).
//!
//! Each slot holds one sequence of the engine. A request is admitted into a free
//! slot; its prompt is read in one pass (`prefill`), reusing the longest prefix the
//! slot already holds when `cache_prompt` is set (at least one prompt token is always
//! computed again so that logits exist, as llama.cpp's `n_past--`). Then every turn
//! of [`TokenScheduler::tick`] samples one token for every generating slot and feeds
//! all of them back in ONE batched engine step (`step`), each at its own position.
//!
//! When a sequence reaches the context size, the context shift of llama.cpp is
//! applied: keep the first `n_keep` tokens, drop half of the rest, and recompute the
//! kept tail (llama.cpp re-rotates the cached keys instead; recomputing gives the
//! state a fresh run of the shortened text would have). Without `context_shift` the
//! answer ends with `length`, as llama.cpp's `--no-context-shift`.
//!
//! Sampling runs on the host over the logits of each slot: the sampler chain
//! ([`SamplerChain`]), an optional [`Constraint`] (a GBNF grammar), stop strings and
//! whole UTF-8 characters ([`TextStream`]), end-of-generation tokens, `n_probs`.
//! A request whose receiver is dropped (the client went away) is cancelled at the
//! next turn.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::time::{Duration, Instant};

use crate::bytes_sched::FinishReason;
use crate::sampler::{SamplerChain, SamplingParams};
use crate::stream::TextStream;

/// A model that continues up to [`slots`](TokenEngine::slots) token sequences.
pub trait TokenEngine {
    /// Sequences it holds.
    fn slots(&self) -> usize;
    /// Tokens of context per sequence.
    fn n_ctx(&self) -> usize;
    /// Vocabulary size (length of a logits row).
    fn n_vocab(&self) -> usize;
    /// Append `tokens` (at least one) to `slot` and compute the logits after the last.
    fn prefill(&mut self, slot: usize, tokens: &[u32]) -> Result<(), String>;
    /// Append one token to each listed slot in one pass; logits after each.
    fn step(&mut self, items: &[(usize, u32)]) -> Result<(), String>;
    /// Keep the first `n` cached tokens of `slot`.
    fn truncate(&mut self, slot: usize, n: usize) -> Result<(), String>;
    /// Logits after the last token of `slot`.
    fn logits(&self, slot: usize) -> &[f32];
    /// The engine's phase timers, `(name, value)`, written into `out` (cleared first);
    /// nothing by default.
    fn phases(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
    }
}

/// A rule over the next token (a grammar): it masks logits and follows the tokens
/// that were picked.
pub trait Constraint: Send {
    /// Set to `-inf` the logit of every token the rule does not allow next. An error (for
    /// example a step over its work budget) ends this request only.
    fn apply(&self, logits: &mut [f32]) -> Result<(), String>;
    /// Would the rule take `token` next (no mutation)? Lets the scheduler sample first and mask
    /// the whole vocabulary only when the pick is refused (llama.cpp `common_sampler_sample` with
    /// `grammar_first = false`). The default answers false: always mask.
    fn allows(&self, _token: u32) -> Result<bool, String> {
        Ok(false)
    }
    /// Follow `token`; false if it was not allowed.
    fn accept(&mut self, token: u32) -> bool;
    /// True when the text so far is a complete match.
    fn complete(&self) -> bool;
    /// Why the last [`accept`](Self::accept) failed when it was not a plain refusal (for example
    /// a work or time limit); `None` = the rule refused the token.
    fn failure(&self) -> Option<String> {
        None
    }
}

/// Probability of the picked token and of the most likely alternatives. By default from the
/// model's logits over the tokenizer's tokens, before logit bias, grammar and sampler stages
/// (llama.cpp server `n_probs` with `post_sampling_probs: false`); with `post_sampling_probs`
/// from the candidates the sampler chain drew from (after the grammar, when it masked).
#[derive(Clone, Debug, PartialEq)]
pub struct TokenProbs {
    /// Picked token.
    pub id: u32,
    /// Its natural log probability.
    pub logprob: f32,
    /// `(token, log probability)` of the most likely tokens, most likely first.
    pub top: Vec<(u32, f32)>,
}

/// Log-softmax of `logits` at `id` and the `n` largest entries (ties: lower id first).
pub fn token_probs(logits: &[f32], id: u32, n: usize) -> TokenProbs {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    let lp = |x: f32| (x as f64 - lse) as f32;
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(n);
    if n > 0 {
        // Partial selection: keep the n best seen so far, sorted.
        for (i, &x) in logits.iter().enumerate() {
            if top.len() == n && x <= top[n - 1].1 {
                continue;
            }
            let at = top.partition_point(|&(_, v)| v >= x);
            top.insert(at, (i as u32, x));
            top.truncate(n);
        }
    }
    TokenProbs { id, logprob: lp(logits[id as usize]), top: top.into_iter().map(|(i, x)| (i, lp(x))).collect() }
}

/// What the scheduler tells the client side.
#[derive(Debug)]
pub enum TokenEvent {
    /// Text that is final, with the probabilities of the tokens that produced it
    /// (empty unless `n_probs > 0`).
    Text(String, Vec<TokenProbs>),
    /// The end; nothing follows.
    Done(TokenFinish),
}

/// Totals of one finished request.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenFinish {
    /// Why it ended.
    pub reason: FinishReason,
    /// Tokens of the prompt.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the slot's cache.
    pub cached_tokens: usize,
    /// Tokens sampled.
    pub completion_tokens: usize,
    /// Context shifts applied.
    pub shifts: usize,
    /// Seconds from admission to the first sampled token.
    pub prompt_seconds: f64,
    /// Seconds from the first sampled token to the end.
    pub generation_seconds: f64,
}

/// A constraint factory: builds the request's constraint on the engine thread.
pub type MakeConstraint = Box<dyn FnOnce() -> Result<Box<dyn Constraint>, String> + Send>;

/// One request.
pub struct TokenJob {
    /// Tokens to continue (at least one).
    pub prompt: Vec<u32>,
    /// Sampler settings.
    pub sampling: SamplingParams,
    /// Grammar or other constraint, if any.
    pub constraint: Option<MakeConstraint>,
    /// Stop strings.
    pub stops: Vec<String>,
    /// End-of-generation tokens: the answer ends (as `stop`) when one is picked.
    pub eog: Vec<u32>,
    /// Most tokens to sample.
    pub max_tokens: usize,
    /// Report probabilities of this many alternatives per token (0: none).
    pub n_probs: usize,
    /// Report them after the sampler chain (and grammar) instead of from the model's logits.
    pub post_sampling_probs: bool,
    /// Tokens kept at the start on a context shift.
    pub n_keep: usize,
    /// Shift the context when full instead of ending with `length`.
    pub context_shift: bool,
    /// Reuse the prefix a slot already holds.
    pub cache_prompt: bool,
    /// The answer is cut at this time.
    pub deadline: Instant,
    /// Where text goes; a closed receiver cancels the request.
    pub events: Sender<TokenEvent>,
    /// The request's place in its identities' ledgers: held while the job lives (queued or in a
    /// slot), released when the engine drops it, not when the HTTP thread returns.
    pub guards: crate::key_limits::Guards,
}

/// The error of every request once the engine has panicked: a HIP failure can leave the device
/// unusable, so the server stops generating (and `/health` fails) until it is restarted.
pub const ENGINE_FAULT: &str = "engine fault: a model pass failed inside the engine; restart the server";

/// Grammar time (masks and checks) one turn may take across all slots before the remaining
/// constrained slots wait for the next turn (they take turns going first).
pub const TICK_GRAMMAR_TIME: Duration = Duration::from_millis(50);

struct Active {
    job: TokenJob,
    chain: SamplerChain,
    constraint: Option<Box<dyn Constraint>>,
    stream: TextStream,
    generated: usize,
    cached: usize,
    shifts: usize,
    admitted: Instant,
    first: Option<Instant>,
    probs: Vec<TokenProbs>,
}

/// State of a slot as `/slots` shows it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotInfo {
    /// Slot index.
    pub id: usize,
    /// Serving a request.
    pub busy: bool,
    /// Tokens in its cache.
    pub n_cached: usize,
    /// Prompt tokens of the current request.
    pub n_prompt: usize,
    /// Tokens generated so far for the current request.
    pub n_decoded: usize,
}

/// Running totals (llama.cpp `/metrics` names).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TokenMetrics {
    /// Requests admitted.
    pub requests: u64,
    /// Requests that ended with an error.
    pub errors: u64,
    /// Requests whose client went away.
    pub cancelled: u64,
    /// Prompt tokens (`prompt_tokens_total`), cached ones included.
    pub prompt_tokens: u64,
    /// Prompt tokens served from a slot's cache.
    pub cached_tokens: u64,
    /// Tokens sampled (`tokens_predicted_total`).
    pub predicted_tokens: u64,
    /// Batched decode steps (`n_decode_total`).
    pub steps: u64,
    /// Sum over steps of the sequences in them.
    pub busy_slot_steps: u64,
    /// Context shifts.
    pub shifts: u64,
    /// Seconds reading prompts (`prompt_seconds_total`).
    pub prompt_seconds: f64,
    /// Seconds generating (`tokens_predicted_seconds_total`).
    pub generation_seconds: f64,
    /// Engine-thread seconds admitting requests (prompt passes included).
    pub admit_seconds: f64,
    /// Engine-thread seconds sampling (chain, grammar, probabilities, stops), the GPU idle.
    pub sample_seconds: f64,
    /// Engine-thread seconds in the model step.
    pub step_seconds: f64,
    /// Engine-thread seconds in turns that did work (sampling, shifts and the step).
    pub tick_seconds: f64,
    /// The engine's own phase timers ([`TokenEngine::phases`]).
    pub engine_phases: Vec<(&'static str, f64)>,
    /// The engine panicked: no request is served any more ([`ENGINE_FAULT`]).
    pub engine_fault: bool,
    /// Constrained slots that waited a turn because the turn's grammar time was spent.
    pub grammar_deferrals: u64,
}

/// Slots over a [`TokenEngine`].
pub struct TokenScheduler<E: TokenEngine> {
    engine: E,
    active: Vec<Option<Active>>,
    /// Tokens each slot's cache holds.
    cache: Vec<Vec<u32>>,
    /// Bytes of every token id (special tokens included).
    vocab: Arc<Vec<Vec<u8>>>,
    /// Tokens whose text is never shown (control tokens).
    hidden: Arc<Vec<bool>>,
    /// Last use of each slot (for least-recently-used choice).
    used: Vec<u64>,
    clock: u64,
    batch: Vec<(usize, u32)>,
    scratch: Vec<f32>,
    /// Ids below this have text; the model's rows past it (padding) are never sampled.
    n_text: usize,
    /// Running totals.
    pub metrics: TokenMetrics,
    /// Turns so far (which constrained slot goes first).
    turns: usize,
    /// See [`TICK_GRAMMAR_TIME`].
    tick_grammar_time: Duration,
}

impl<E: TokenEngine> TokenScheduler<E> {
    /// Slots over `engine`. `vocab[i]` = bytes of token `i`; `hidden[i]` = token `i` is
    /// a control token whose text is not sent.
    ///
    /// The model may have more rows than the tokenizer has tokens (Qwen2.5: 151 936 rows,
    /// 151 665 tokens): the extra ids get an empty hidden piece here and are masked out before
    /// every sample, so no id without text can be picked or looked up.
    pub fn new(engine: E, vocab: Arc<Vec<Vec<u8>>>, hidden: Arc<Vec<bool>>) -> Self {
        let n = engine.slots();
        let n_vocab = engine.n_vocab();
        let n_text = vocab.len().min(n_vocab);
        let vocab = if vocab.len() < n_vocab {
            let mut v = vocab.as_ref().clone();
            v.resize(n_vocab, Vec::new());
            Arc::new(v)
        } else {
            vocab
        };
        let hidden = if hidden.len() < n_vocab {
            let mut h = hidden.as_ref().clone();
            h.resize(n_text, false);
            h.resize(n_vocab, true);
            Arc::new(h)
        } else {
            hidden
        };
        Self {
            n_text,
            active: (0..n).map(|_| None).collect(),
            cache: vec![Vec::new(); n],
            used: vec![0; n],
            clock: 0,
            batch: Vec::with_capacity(n),
            scratch: Vec::new(),
            metrics: TokenMetrics::default(),
            turns: 0,
            tick_grammar_time: TICK_GRAMMAR_TIME,
            engine,
            vocab,
            hidden,
        }
    }

    /// Grammar time one turn may take across slots (default [`TICK_GRAMMAR_TIME`]).
    pub fn set_tick_grammar_time(&mut self, t: Duration) {
        self.tick_grammar_time = t;
    }

    /// After a panic in the engine: every active request ends with [`ENGINE_FAULT`], every slot is
    /// emptied, and later requests are refused (the device may be unusable).
    fn fault(&mut self) {
        eprintln!("[iara-serve] the engine panicked: ending every request; restart the server");
        self.metrics.engine_fault = true;
        self.batch.clear();
        for s in 0..self.active.len() {
            self.cache[s].clear();
            let engine = &mut self.engine;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.truncate(s, 0)));
            if self.active[s].is_some() {
                self.end(s, FinishReason::Error(ENGINE_FAULT.into()));
            }
        }
    }

    /// The engine.
    pub fn engine(&self) -> &E {
        &self.engine
    }

    /// Requests being served.
    pub fn busy(&self) -> usize {
        self.active.iter().filter(|a| a.is_some()).count()
    }

    /// True if a request can be admitted now.
    pub fn has_free_slot(&self) -> bool {
        self.active.iter().any(|a| a.is_none())
    }

    /// Slot states for `/slots`.
    pub fn slot_info(&self) -> Vec<SlotInfo> {
        (0..self.active.len()).map(|s| SlotInfo {
            id: s,
            busy: self.active[s].is_some(),
            n_cached: self.cache[s].len(),
            n_prompt: self.active[s].as_ref().map_or(0, |a| a.job.prompt.len()),
            n_decoded: self.active[s].as_ref().map_or(0, |a| a.generated),
        }).collect()
    }

    /// Free slot for `prompt` and the prefix it can reuse: the one sharing the most
    /// (when `reuse`), else the least recently used. As llama.cpp, at least one
    /// prompt token is computed again.
    fn choose(&self, prompt: &[u32], reuse: bool) -> Option<(usize, usize)> {
        let free: Vec<usize> = (0..self.active.len()).filter(|&s| self.active[s].is_none()).collect();
        let lcp = |s: usize| self.cache[s].iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
        if reuse {
            if let Some(&s) = free.iter().filter(|&&s| lcp(s) > 0).max_by_key(|&&s| (lcp(s), std::cmp::Reverse(s))) {
                return Some((s, lcp(s)));
            }
        }
        free.iter().min_by_key(|&&s| (self.used[s], s)).map(|&s| (s, 0))
    }

    /// Admit `job` into a free slot; `Err(job)` if all are busy. Errors end the job
    /// with an error event.
    pub fn admit(&mut self, job: TokenJob) -> Result<(), TokenJob> {
        let Some((slot, reused)) = self.choose(&job.prompt, job.cache_prompt) else { return Err(job) };
        let admitted = Instant::now();
        let fail = |job: &TokenJob, e: String| {
            let _ = job.events.send(TokenEvent::Done(finish(FinishReason::Error(e), job, 0, 0, 0, admitted, None)));
        };
        if self.metrics.engine_fault {
            fail(&job, ENGINE_FAULT.into());
            return Ok(());
        }
        let n_ctx = self.engine.n_ctx();
        if job.prompt.is_empty() {
            fail(&job, "the prompt is empty".into());
            return Ok(());
        }
        if job.prompt.len() >= n_ctx {
            fail(&job, format!("the prompt has {} tokens, the context holds {n_ctx}", job.prompt.len()));
            return Ok(());
        }
        let n_vocab = self.engine.n_vocab();
        if let Some(t) = job.prompt.iter().find(|&&t| t as usize >= n_vocab) {
            fail(&job, format!("token {t} is outside the vocabulary"));
            return Ok(());
        }
        let mut job = job;
        let mut chain = match SamplerChain::new(&job.sampling, n_vocab, n_ctx) {
            Ok(c) => c,
            Err(e) => { fail(&job, e); return Ok(()); }
        };
        let constraint = match job.constraint.take().map(|make| make()) {
            None => None,
            Some(Ok(c)) => Some(c),
            Some(Err(e)) => { fail(&job, e); return Ok(()); }
        };
        for &t in &job.prompt {
            chain.accept(t);
        }
        self.metrics.requests += 1;
        self.metrics.prompt_tokens += job.prompt.len() as u64;
        self.metrics.cached_tokens += reused as u64;
        // A panic in the engine (an assert, a HIP error) must not end the engine thread (every
        // request would hang); the device may be unusable, so it faults the server (see `fault`).
        let engine = &mut self.engine;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.truncate(slot, reused).and_then(|_| engine.prefill(slot, &job.prompt[reused..]))
        }));
        let Ok(r) = r else {
            self.metrics.errors += 1;
            fail(&job, ENGINE_FAULT.into());
            self.fault();
            return Ok(());
        };
        self.cache[slot].truncate(reused);
        if let Err(e) = r {
            self.metrics.errors += 1;
            self.cache[slot].clear();
            let _ = self.engine.truncate(slot, 0);
            fail(&job, format!("prompt pass failed: {e}"));
            return Ok(());
        }
        self.cache[slot].extend_from_slice(&job.prompt[reused..]);
        self.clock += 1;
        self.used[slot] = self.clock;
        let stream = TextStream::new(&job.stops);
        self.active[slot] = Some(Active { job, chain, constraint, stream, generated: 0, cached: reused, shifts: 0, admitted, first: None, probs: Vec::new() });
        Ok(())
    }

    /// One turn: sample for every busy slot, then one batched step for all that go
    /// on. Returns false when no slot is busy.
    pub fn tick(&mut self) -> bool {
        if self.busy() == 0 {
            return false;
        }
        let now = Instant::now();
        self.batch.clear();
        let n_ctx = self.engine.n_ctx();
        let sampling = Instant::now();
        // Grammar time of this turn across slots: past `tick_grammar_time` the other
        // constrained slots wait a turn; the slot that goes first turns round, so none starves.
        let n = self.active.len();
        let first = self.turns % n.max(1);
        self.turns = self.turns.wrapping_add(1);
        let mut grammar_time = Duration::ZERO;
        for k in 0..n {
            let s = (first + k) % n;
            let Some(a) = self.active[s].as_ref() else { continue };
            let constrained = a.constraint.is_some();
            if constrained && grammar_time >= self.tick_grammar_time {
                self.metrics.grammar_deferrals += 1;
                continue;
            }
            let started = Instant::now();
            // Request data (grammar, sampling options, token ids) must never take the engine
            // thread down: a panic while sampling ends this request only.
            let end = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.sample_slot(s, now, n_ctx))) {
                Ok(end) => end,
                Err(_) => {
                    self.batch.retain(|&(b, _)| b != s);
                    self.cache[s].clear();
                    let _ = self.engine.truncate(s, 0);
                    Some(FinishReason::Error("internal error while sampling".into()))
                }
            };
            if constrained {
                grammar_time += started.elapsed();
            }
            if let Some(reason) = end {
                self.end(s, reason);
            }
        }
        // Steps take the slots in order, whoever sampled first.
        self.batch.sort_unstable_by_key(|&(s, _)| s);
        self.metrics.sample_seconds += sampling.elapsed().as_secs_f64();
        // Context shift for full sequences (before the step adds their token).
        let mut i = 0;
        while i < self.batch.len() {
            let s = self.batch[i].0;
            if self.cache[s].len() < n_ctx {
                i += 1;
                continue;
            }
            match self.shift(s) {
                Ok(()) => i += 1,
                Err(e) => {
                    self.batch.remove(i);
                    // The engine and the token list may disagree now: start this slot afresh.
                    self.cache[s].clear();
                    let _ = self.engine.truncate(s, 0);
                    self.end(s, FinishReason::Error(format!("context shift failed: {e}")));
                }
            }
        }
        if !self.batch.is_empty() {
            self.metrics.steps += 1;
            self.metrics.busy_slot_steps += self.batch.len() as u64;
            let stepping = Instant::now();
            let (engine, batch) = (&mut self.engine, &self.batch);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.step(batch)));
            self.metrics.step_seconds += stepping.elapsed().as_secs_f64();
            let Ok(r) = r else {
                self.fault();
                return true;
            };
            match r {
                Ok(()) => {
                    for &(s, t) in &self.batch {
                        self.cache[s].push(t);
                    }
                }
                Err(e) => {
                    let failed: Vec<usize> = self.batch.iter().map(|&(s, _)| s).collect();
                    for s in failed {
                        self.cache[s].clear();
                        let _ = self.engine.truncate(s, 0);
                        self.end(s, FinishReason::Error(format!("model step failed: {e}")));
                    }
                }
            }
        }
        true
    }

    /// Samples the next token of busy slot `s`; `Some(reason)` when the request ends.
    fn sample_slot(&mut self, s: usize, now: Instant, n_ctx: usize) -> Option<FinishReason> {
        let a = self.active[s].as_mut()?;
        let end = if now >= a.job.deadline {
            Some(FinishReason::Timeout)
        } else if a.generated >= a.job.max_tokens {
            Some(FinishReason::Length)
        } else {
            let logits = self.engine.logits(s);
            let picked = if a.constraint.is_some() || self.n_text < logits.len() {
                self.scratch.clear();
                self.scratch.extend_from_slice(logits);
                for l in self.scratch.iter_mut().skip(self.n_text) {
                    *l = f32::NEG_INFINITY;
                }
                match &a.constraint {
                    // Sample first; only a refused pick costs the mask over the whole vocabulary,
                    // then the chain draws again: llama.cpp parity (`grammar_first = false`), not
                    // distribution equality with masking first. Equal for greedy, top-k 1 and
                    // untruncated `dist`; with a truncating stage (top-k > 1, top-p, min-p, ...) it
                    // differs: A 0.6 (refused), B 0.3, C 0.1 with top-k 2 gives B 0.833 / C 0.167
                    // here and B 0.75 / C 0.25 masking first. llama.cpp does the same.
                    Some(c) => {
                        let first = a.chain.sample(&self.scratch);
                        match first.as_ref().map(|&t| c.allows(t)) {
                            Ok(Ok(true)) => first,
                            Ok(Err(e)) => Err(e),
                            _ => match c.apply(&mut self.scratch) {
                                // Every token masked: the client's grammar has no way on here
                                // (before: "the model gave no token a finite logit").
                                Ok(()) if !self.scratch.iter().any(|l| l.is_finite()) => {
                                    Err(format!("{}the grammar allows no token at this point (dead end)", crate::key_limits::GRAMMAR_LIMIT))
                                }
                                Ok(()) => a.chain.sample(&self.scratch),
                                Err(e) => Err(e),
                            },
                        }
                    }
                    None => a.chain.sample(&self.scratch),
                }
            } else {
                a.chain.sample(logits)
            };
            match picked {
                Err(e) => Some(FinishReason::Error(e)),
                Ok(t) => {
                    a.first.get_or_insert(now);
                    if a.job.n_probs > 0 {
                        // Rows past the tokenizer are padding, not tokens: never listed.
                        let p = if a.job.post_sampling_probs {
                            let (logprob, top) = a.chain.drawn_probs(t, a.job.n_probs);
                            TokenProbs { id: t, logprob, top }
                        } else {
                            token_probs(&logits[..self.n_text.min(logits.len())], t, a.job.n_probs)
                        };
                        a.probs.push(p);
                    }
                    a.chain.accept(t);
                    a.generated += 1;
                    let allowed = a.constraint.as_mut().is_none_or(|c| c.accept(t));
                    if !allowed {
                        let why = a.constraint.as_ref().and_then(|c| c.failure());
                        Some(FinishReason::Error(why.unwrap_or_else(|| format!("the grammar refused token {t}"))))
                    } else if a.job.eog.contains(&t) {
                        Some(FinishReason::Stop)
                    } else {
                        let mut piece = String::new();
                        let shown: &[u8] = if self.hidden.get(t as usize).copied().unwrap_or(true) { &[] } else { self.vocab.get(t as usize).map_or(&[][..], Vec::as_slice) };
                        let stopped = a.stream.push(shown, &mut piece);
                        // A token without visible text still sends an empty event (no allocation):
                        // that is how a client that left is noticed while only hidden tokens come.
                        let sent = if piece.is_empty() && !stopped {
                            a.job.events.send(TokenEvent::Text(String::new(), Vec::new())).is_ok()
                        } else {
                            a.job.events.send(TokenEvent::Text(piece, std::mem::take(&mut a.probs))).is_ok()
                        };
                        if !sent {
                            Some(FinishReason::Error("client gone".into()))
                        } else if stopped {
                            Some(FinishReason::Stop)
                        } else if a.constraint.as_ref().is_some_and(|c| c.complete()) && a.job.eog.is_empty() {
                            // A grammar without an end token to pick ends where it is complete.
                            Some(FinishReason::Stop)
                        } else if a.generated >= a.job.max_tokens {
                            Some(FinishReason::Length)
                        } else if self.cache[s].len() >= n_ctx && !a.job.context_shift {
                            Some(FinishReason::Length)
                        } else {
                            self.batch.push((s, t));
                            None
                        }
                    }
                }
            }
        };
        end
    }

    /// Keep `n_keep`, drop half of the rest, recompute the kept tail.
    fn shift(&mut self, s: usize) -> Result<(), String> {
        let a = self.active[s].as_mut().expect("busy slot");
        let len = self.cache[s].len();
        let (keep, discard) = crate::qmodel::seqs::shift_plan(len, a.job.n_keep, 0)?;
        let new = crate::qmodel::seqs::shifted_tokens(&self.cache[s], keep, discard);
        a.shifts += 1;
        self.metrics.shifts += 1;
        self.engine.truncate(s, keep)?;
        self.cache[s].truncate(keep);
        if new.len() > keep {
            self.engine.prefill(s, &new[keep..])?;
        }
        self.cache[s] = new;
        Ok(())
    }

    fn end(&mut self, slot: usize, reason: FinishReason) {
        let mut a = self.active[slot].take().expect("busy slot");
        // A limit the client went over keeps the text so far, held-back bytes included.
        let keeps_text = match &reason {
            FinishReason::Stop => false,
            FinishReason::Error(m) => crate::key_limits::limit_status(m).is_some(),
            _ => true,
        };
        if keeps_text || !a.probs.is_empty() {
            let mut text = String::new();
            if keeps_text {
                a.stream.finish(&mut text);
            }
            if !text.is_empty() || !a.probs.is_empty() {
                let _ = a.job.events.send(TokenEvent::Text(text, std::mem::take(&mut a.probs)));
            }
        }
        match &reason {
            FinishReason::Error(m) if m == "client gone" => self.metrics.cancelled += 1,
            FinishReason::Error(_) => self.metrics.errors += 1,
            _ => {}
        }
        let f = finish(reason, &a.job, a.cached, a.generated, a.shifts, a.admitted, a.first);
        self.metrics.predicted_tokens += a.generated as u64;
        self.metrics.prompt_seconds += f.prompt_seconds;
        self.metrics.generation_seconds += f.generation_seconds;
        let _ = a.job.events.send(TokenEvent::Done(f));
    }

    /// Serve jobs from `jobs` until it closes and every slot is idle. `on_turn` sees
    /// the totals, the busy count and the slot states after every turn.
    pub fn run(&mut self, jobs: &Receiver<TokenJob>, mut on_turn: impl FnMut(&TokenMetrics, &[SlotInfo])) {
        let mut waiting: VecDeque<TokenJob> = VecDeque::new();
        let mut closed = false;
        loop {
            while self.has_free_slot() {
                let job = match waiting.pop_front() {
                    Some(j) => j,
                    None if closed => break,
                    None if self.busy() == 0 => match jobs.recv_timeout(Duration::from_millis(200)) {
                        Ok(j) => j,
                        Err(RecvTimeoutError::Timeout) => break,
                        Err(RecvTimeoutError::Disconnected) => { closed = true; break }
                    },
                    None => match jobs.try_recv() {
                        Ok(j) => j,
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => { closed = true; break }
                    },
                };
                let admitting = Instant::now();
                let r = self.admit(job);
                self.metrics.admit_seconds += admitting.elapsed().as_secs_f64();
                if let Err(j) = r {
                    waiting.push_front(j);
                    break;
                }
            }
            let ticking = Instant::now();
            let worked = self.tick();
            if worked {
                self.metrics.tick_seconds += ticking.elapsed().as_secs_f64();
            }
            self.engine.phases(&mut self.metrics.engine_phases);
            on_turn(&self.metrics, &self.slot_info());
            if !worked && closed && waiting.is_empty() {
                return;
            }
        }
    }
}

fn finish(reason: FinishReason, job: &TokenJob, cached: usize, generated: usize, shifts: usize, admitted: Instant, first: Option<Instant>) -> TokenFinish {
    let now = Instant::now();
    let first = first.unwrap_or(now);
    TokenFinish {
        reason,
        prompt_tokens: job.prompt.len(),
        cached_tokens: cached,
        completion_tokens: generated,
        shifts,
        prompt_seconds: first.saturating_duration_since(admitted).as_secs_f64(),
        generation_seconds: now.saturating_duration_since(first).as_secs_f64(),
    }
}

/// Offer `job` without waiting: `Err` when the queue is full.
pub fn offer(jobs: &SyncSender<TokenJob>, job: TokenJob) -> Result<(), &'static str> {
    match jobs.try_send(job) {
        Ok(()) => Ok(()),
        Err(TrySendError::Full(_)) => Err("busy: too many requests are waiting"),
        Err(TrySendError::Disconnected(_)) => Err("the model is not running"),
    }
}

#[cfg(test)]
mod tests;
