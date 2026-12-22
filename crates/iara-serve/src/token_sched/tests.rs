use super::*;
use std::sync::mpsc::{channel, sync_channel};

/// A model whose logits depend only on the cached tokens: the next token is
/// `(sum of the last two tokens + position) % V`, by a wide margin. It records every
/// call, so tests can check what was recomputed.
struct Fake {
    slots: usize,
    n_ctx: usize,
    vocab: usize,
    cache: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
    prefills: Vec<(usize, usize)>,
    steps: Vec<usize>,
    /// Prefill calls past this many fail (tests of the error paths).
    prefill_limit: usize,
    /// This id gets the highest logit whatever the cache (tests of masking).
    favour: Option<u32>,
    /// The engine panics (an assert, a HIP error) on a prompt or step holding this id.
    boom: Option<u32>,
}

impl Fake {
    fn new(slots: usize, n_ctx: usize, vocab: usize) -> Self {
        Self { slots, n_ctx, vocab, cache: vec![Vec::new(); slots], logits: vec![vec![0.0; vocab]; slots], prefills: Vec::new(), steps: Vec::new(), prefill_limit: usize::MAX, favour: None, boom: None }
    }

    fn next_of(cache: &[u32], vocab: usize) -> u32 {
        let n = cache.len();
        let a = cache[n - 1] as usize;
        let b = if n > 1 { cache[n - 2] as usize } else { 0 };
        ((a + b + n) % vocab) as u32
    }

    fn refresh(&mut self, slot: usize) {
        let want = Self::next_of(&self.cache[slot], self.vocab);
        for (i, l) in self.logits[slot].iter_mut().enumerate() {
            *l = if i as u32 == want { 5.0 } else { -(i as f32) * 0.01 };
        }
        if let Some(f) = self.favour {
            self.logits[slot][f as usize] = 100.0;
        }
    }
}

impl TokenEngine for Fake {
    fn slots(&self) -> usize { self.slots }
    fn n_ctx(&self) -> usize { self.n_ctx }
    fn n_vocab(&self) -> usize { self.vocab }
    fn prefill(&mut self, slot: usize, tokens: &[u32]) -> Result<(), String> {
        assert!(!tokens.is_empty());
        assert!(self.cache[slot].len() + tokens.len() <= self.n_ctx, "prefill past the context");
        assert!(self.boom.is_none_or(|b| !tokens.contains(&b)), "engine assert in the prompt pass");
        if self.prefills.len() >= self.prefill_limit {
            return Err("prefill refused".into());
        }
        self.prefills.push((slot, tokens.len()));
        self.cache[slot].extend_from_slice(tokens);
        self.refresh(slot);
        Ok(())
    }
    fn step(&mut self, items: &[(usize, u32)]) -> Result<(), String> {
        self.steps.push(items.len());
        assert!(self.boom.is_none_or(|b| items.iter().all(|&(_, t)| t != b)), "engine assert in the step");
        for &(s, t) in items {
            assert!(self.cache[s].len() < self.n_ctx, "step past the context");
            self.cache[s].push(t);
            self.refresh(s);
        }
        Ok(())
    }
    fn truncate(&mut self, slot: usize, n: usize) -> Result<(), String> {
        self.cache[slot].truncate(n);
        Ok(())
    }
    fn logits(&self, slot: usize) -> &[f32] { &self.logits[slot] }
}

const V: usize = 50;

/// Token i is the letter 'a' + i % 26 (token 49 is a control token).
fn vocab() -> (Arc<Vec<Vec<u8>>>, Arc<Vec<bool>>) {
    let v: Vec<Vec<u8>> = (0..V).map(|i| if i == 49 { b"<|end|>".to_vec() } else { vec![b'a' + (i % 26) as u8] }).collect();
    let mut h = vec![false; V];
    h[49] = true;
    (Arc::new(v), Arc::new(h))
}

fn greedy() -> SamplingParams {
    SamplingParams { temperature: 0.0, ..Default::default() }
}

fn job(prompt: Vec<u32>, max: usize) -> (TokenJob, Receiver<TokenEvent>) {
    let (tx, rx) = channel();
    (TokenJob {
        prompt, sampling: greedy(), constraint: None, stops: Vec::new(), eog: Vec::new(), max_tokens: max, n_probs: 0, post_sampling_probs: false,
        n_keep: 0, context_shift: true, cache_prompt: true, deadline: Instant::now() + Duration::from_secs(60), events: tx,
        guards: Vec::new(),
    }, rx)
}

fn drain(rx: &Receiver<TokenEvent>) -> (String, Option<TokenFinish>, Vec<TokenProbs>) {
    let (mut text, mut done, mut probs) = (String::new(), None, Vec::new());
    while let Ok(ev) = rx.try_recv() {
        match ev {
            TokenEvent::Text(t, p) => { text.push_str(&t); probs.extend(p); }
            TokenEvent::Done(f) => done = Some(f),
        }
    }
    (text, done, probs)
}

/// Expected greedy text of the fake model continuing `prompt` for `n` tokens.
fn reference(prompt: &[u32], n: usize) -> String {
    let mut c = prompt.to_vec();
    let mut s = String::new();
    for _ in 0..n {
        let t = Fake::next_of(&c, V);
        if t != 49 {
            s.push((b'a' + (t % 26) as u8) as char);
        }
        c.push(t);
    }
    s
}

fn run_all<E: TokenEngine>(sched: &mut TokenScheduler<E>) {
    while sched.tick() {}
}

#[test]
fn batched_slots_give_each_request_its_own_answer() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(3, 64, V), v, h);
    let prompts = [vec![1, 2, 3], vec![7, 8], vec![10, 11, 12, 13]];
    let rxs: Vec<_> = prompts.iter().map(|p| {
        let (j, rx) = job(p.clone(), 10);
        assert!(sched.admit(j).is_ok());
        rx
    }).collect();
    run_all(&mut sched);
    for (p, rx) in prompts.iter().zip(&rxs) {
        let (text, done, _) = drain(rx);
        assert_eq!(text, reference(p, 10));
        let f = done.unwrap();
        assert_eq!(f.reason, FinishReason::Length);
        assert_eq!(f.completion_tokens, 10);
    }
    // All three advanced together: steps of 3 sequences.
    assert!(sched.engine().steps.iter().all(|&n| n == 3));
    assert_eq!(sched.metrics.steps, 9, "the 10th token is sampled, not fed");
}

#[test]
fn prompt_reuse_reads_only_the_new_tokens() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(2, 64, V), v, h);
    let (j, rx) = job(vec![1, 2, 3, 4, 5], 3);
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    drain(&rx);
    // Slot 0 now holds 1..5 plus two fed tokens. A prompt extending 1..5 reuses 5.
    let (j, rx) = job(vec![1, 2, 3, 4, 5, 9, 9], 4);
    sched.admit(j).ok().unwrap();
    assert_eq!(*sched.engine().prefills.last().unwrap(), (0, 2));
    run_all(&mut sched);
    let (text, done, _) = drain(&rx);
    assert_eq!(done.unwrap().cached_tokens, 5);
    assert_eq!(text, reference(&[1, 2, 3, 4, 5, 9, 9], 4));
    // The same prompt again: everything but one token is cached.
    let (j, rx) = job(vec![1, 2, 3, 4, 5, 9, 9], 4);
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (text2, done, _) = drain(&rx);
    assert_eq!(done.unwrap().cached_tokens, 6);
    assert_eq!(text2, text);
    // Without cache_prompt nothing is reused.
    let (mut j, rx) = job(vec![1, 2, 3, 4, 5, 9, 9], 1);
    j.cache_prompt = false;
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    assert_eq!(drain(&rx).1.unwrap().cached_tokens, 0);
}

#[test]
fn context_shift_keeps_n_keep_and_recomputes() {
    let (v, h) = vocab();
    let n_ctx = 16;
    let mut sched = TokenScheduler::new(Fake::new(1, n_ctx, V), v, h);
    let prompt: Vec<u32> = (1..=6).collect();
    let (mut j, rx) = job(prompt.clone(), 40);
    j.n_keep = 2;
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (text, done, _) = drain(&rx);
    let f = done.unwrap();
    assert_eq!(f.completion_tokens, 40);
    assert!(f.shifts >= 2, "shifts {}", f.shifts);
    // Reference with the same shift rule applied to a plain token list.
    let mut c = prompt.clone();
    let mut want = String::new();
    for i in 0..40 {
        let t = Fake::next_of(&c, V);
        if t != 49 {
            want.push((b'a' + (t % 26) as u8) as char);
        }
        if i == 39 {
            break;
        }
        if c.len() >= n_ctx {
            let (k, d) = crate::qmodel::seqs::shift_plan(c.len(), 2, 0).unwrap();
            c = crate::qmodel::seqs::shifted_tokens(&c, k, d);
        }
        c.push(t);
    }
    assert_eq!(text, want);
    assert_eq!(sched.engine().cache[0][..2], [1, 2], "n_keep tokens stay");
    assert!(sched.engine().cache[0].len() <= n_ctx);

    // Without context shift: ends with length at the context end.
    let (mut j, rx) = job(prompt, 40);
    j.context_shift = false;
    j.cache_prompt = false;
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let f = drain(&rx).1.unwrap();
    assert_eq!(f.reason, FinishReason::Length);
    assert_eq!(f.shifts, 0);
    assert_eq!(f.completion_tokens, n_ctx - 6 + 1);
}

#[test]
fn stop_strings_end_of_generation_and_hidden_tokens() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
    let full = reference(&[1, 2], 12);
    let stop = full[5..7].to_string();
    let (mut j, rx) = job(vec![1, 2], 12);
    j.stops = vec![stop.clone()];
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (text, done, _) = drain(&rx);
    assert_eq!(done.unwrap().reason, FinishReason::Stop);
    assert_eq!(text, full[..full.find(&stop).unwrap()]);

    // An end-of-generation token: the fake's 3rd token after [1, 2].
    let mut c = vec![1u32, 2];
    for _ in 0..2 {
        let t = Fake::next_of(&c, V);
        c.push(t);
    }
    let third = Fake::next_of(&c, V);
    let (mut j, rx) = job(vec![1, 2], 12);
    j.eog = vec![third];
    j.cache_prompt = false;
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (text, done, _) = drain(&rx);
    let f = done.unwrap();
    assert_eq!(f.reason, FinishReason::Stop);
    assert_eq!(f.completion_tokens, 3);
    assert_eq!(text, full[..2]);
}

#[test]
fn closed_receiver_cancels_and_frees_the_slot() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
    let (j, rx) = job(vec![1, 2], 30);
    sched.admit(j).ok().unwrap();
    sched.tick();
    drop(rx);
    sched.tick();
    assert_eq!(sched.busy(), 0);
    assert_eq!(sched.metrics.cancelled, 1);
    assert_eq!(sched.metrics.errors, 0);
}

#[test]
fn n_probs_match_a_direct_log_softmax() {
    let logits = [1.0f32, 3.0, 2.0, 3.0, -1.0];
    let p = token_probs(&logits, 2, 3);
    let lse = logits.iter().map(|&x| (x as f64).exp()).sum::<f64>().ln();
    assert!((p.logprob as f64 - (2.0 - lse)).abs() < 1e-6);
    assert_eq!(p.top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1, 3, 2], "ties: lower id first");
    assert!((p.top[0].1 as f64 - (3.0 - lse)).abs() < 1e-6);
    assert!(token_probs(&logits, 0, 0).top.is_empty());
    let all = token_probs(&logits, 0, 10);
    assert_eq!(all.top.len(), 5);

    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
    let (mut j, rx) = job(vec![1, 2], 4);
    j.n_probs = 2;
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (_, _, probs) = drain(&rx);
    assert_eq!(probs.len(), 4);
    assert!(probs.iter().all(|p| p.top[0].0 == p.id && p.top.len() == 2));
}

/// Allows only even tokens; complete after 3 tokens.
struct Even(usize);
impl Constraint for Even {
    fn apply(&self, logits: &mut [f32]) -> Result<(), String> {
        for (i, l) in logits.iter_mut().enumerate() {
            if i % 2 == 1 { *l = f32::NEG_INFINITY; }
        }
        Ok(())
    }
    fn accept(&mut self, token: u32) -> bool { self.0 += 1; token % 2 == 0 }
    fn complete(&self) -> bool { self.0 >= 3 }
}

#[test]
fn a_constraint_masks_and_ends_when_complete() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
    let (mut j, rx) = job(vec![1, 2], 20);
    j.constraint = Some(Box::new(|| Ok(Box::new(Even(0)) as Box<dyn Constraint>)));
    j.n_probs = 1;
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (text, done, probs) = drain(&rx);
    let f = done.unwrap();
    assert_eq!(f.reason, FinishReason::Stop);
    assert_eq!(f.completion_tokens, 3);
    assert_eq!(text.len(), 3);
    assert!(probs.iter().all(|p| p.id % 2 == 0));
    // A failing constraint factory ends the job with an error, not a panic.
    let (mut j, rx) = job(vec![1, 2], 20);
    j.constraint = Some(Box::new(|| Err("bad grammar".to_string())));
    sched.admit(j).ok().unwrap();
    assert!(matches!(drain(&rx).1.unwrap().reason, FinishReason::Error(m) if m == "bad grammar"));
}

#[test]
fn bad_prompts_are_refused() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 8, V), v, h);
    for p in [vec![], vec![1; 8], vec![999]] {
        let (j, rx) = job(p, 2);
        sched.admit(j).ok().unwrap();
        assert!(matches!(drain(&rx).1.unwrap().reason, FinishReason::Error(_)));
    }
    assert_eq!(sched.busy(), 0);
}

#[test]
fn run_serves_a_queue_larger_than_the_slots() {
    let (v, h) = vocab();
    let (tx, rx) = sync_channel::<TokenJob>(16);
    let mut rxs = Vec::new();
    for i in 0..5u32 {
        let (j, r) = job(vec![i + 1, i + 2], 5);
        offer(&tx, j).unwrap();
        rxs.push((i, r));
    }
    drop(tx);
    let mut sched = TokenScheduler::new(Fake::new(2, 64, V), v, h);
    let mut most_busy = 0;
    sched.run(&rx, |_, slots| most_busy = most_busy.max(slots.iter().filter(|s| s.busy).count()));
    assert_eq!(most_busy, 2);
    for (i, r) in rxs {
        assert_eq!(drain(&r).0, reference(&[i + 1, i + 2], 5));
    }
    assert_eq!(sched.metrics.requests, 5);
}

#[test]
fn deadline_ends_with_timeout() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
    let (mut j, rx) = job(vec![1, 2], 10);
    j.deadline = Instant::now();
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    assert_eq!(drain(&rx).1.unwrap().reason, FinishReason::Timeout);
}

// The model has more rows than the tokenizer has tokens and favours a row without
// text. It must never be sampled (it used to index past the vocabulary and kill the engine).
#[test]
fn vocab_shorter_than_model_never_samples_textless_ids() {
    let (v, h) = vocab();
    let short: Vec<Vec<u8>> = v[..V - 10].to_vec();
    let hid: Vec<bool> = h[..V - 10].to_vec();
    let mut fake = Fake::new(1, 64, V);
    fake.favour = Some((V - 3) as u32);
    let mut sched = TokenScheduler::new(fake, Arc::new(short), Arc::new(hid));
    let (mut j, rx) = job(vec![1, 2, 3], 20);
    j.sampling = SamplingParams { temperature: 5.0, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() };
    j.n_probs = 5;
    assert!(sched.admit(j).is_ok());
    run_all(&mut sched);
    let (_, done, probs) = drain(&rx);
    assert_eq!(done.unwrap().reason, FinishReason::Length);
    assert!(sched.engine().cache[0][3..].iter().all(|&t| (t as usize) < V - 10), "{:?}", sched.engine().cache[0]);
    assert!(probs.iter().all(|p| (p.id as usize) < V - 10));
}

/// A constraint that fails (`Err`) or panics in `apply`.
struct Broken(bool);

impl Constraint for Broken {
    fn apply(&self, _logits: &mut [f32]) -> Result<(), String> {
        if self.0 {
            panic!("broken constraint");
        }
        Err("grammar step needs more than 30000000 units of work".into())
    }
    fn accept(&mut self, _token: u32) -> bool { true }
    fn complete(&self) -> bool { false }
}

// A grammar step over its budget (or any panic while sampling) ends that request
// only; the other slots keep going and the scheduler keeps running.
#[test]
fn failing_or_panicking_constraint_ends_only_its_request() {
    for panics in [false, true] {
        let (v, h) = vocab();
        let mut sched = TokenScheduler::new(Fake::new(2, 64, V), v, h);
        let (mut bad, bad_rx) = job(vec![1, 2], 10);
        bad.constraint = Some(Box::new(move || Ok(Box::new(Broken(panics)) as Box<dyn Constraint>)));
        let (good, good_rx) = job(vec![7, 8], 10);
        assert!(sched.admit(bad).is_ok());
        assert!(sched.admit(good).is_ok());
        run_all(&mut sched);
        let (_, done, _) = drain(&bad_rx);
        match done.unwrap().reason {
            FinishReason::Error(m) => assert!(if panics { m.contains("internal error") } else { m.contains("work") }, "{m}"),
            r => panic!("{r:?}"),
        }
        let (text, done, _) = drain(&good_rx);
        assert_eq!(text, reference(&[7, 8], 10));
        assert_eq!(done.unwrap().reason, FinishReason::Length);
        assert!(sched.has_free_slot() && sched.busy() == 0);
        assert!(sched.slot_info()[0].n_cached == 0 || !panics);
    }
}

// When the recomputation of a context shift fails, the slot is emptied on both
// sides, so a later request cannot reuse a token list the engine no longer holds.
#[test]
fn shift_failure_clears_the_slot() {
    let (v, h) = vocab();
    let mut fake = Fake::new(1, 12, V);
    fake.prefill_limit = 1; // the prompt pass works, the shift's recomputation fails
    let mut sched = TokenScheduler::new(fake, v, h);
    let (mut j, rx) = job(vec![1, 2, 3, 4, 5, 6, 7, 8], 30);
    j.n_keep = 2;
    assert!(sched.admit(j).is_ok());
    run_all(&mut sched);
    let (_, done, _) = drain(&rx);
    match done.unwrap().reason {
        FinishReason::Error(m) => assert!(m.contains("context shift failed"), "{m}"),
        r => panic!("{r:?}"),
    }
    assert_eq!(sched.slot_info()[0].n_cached, 0);
    assert!(sched.engine().cache[0].is_empty());
}

// Rows of the model past the tokenizer are padding, not tokens. They were
// masked before sampling but still listed in `top_logprobs` (with empty text).
#[test]
fn logprobs_never_list_padding_rows() {
    let (v, h) = vocab();
    let mut fake = Fake::new(1, 64, V + 10);
    fake.favour = Some(V as u32 + 3);
    let mut sched = TokenScheduler::new(fake, v, h);
    let (mut j, rx) = job(vec![1, 2], 4);
    j.n_probs = 5;
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (_, done, probs) = drain(&rx);
    assert_eq!(done.unwrap().completion_tokens, 4);
    assert_eq!(probs.len(), 4);
    for p in &probs {
        assert!((p.id as usize) < V);
        assert!(p.top.iter().all(|&(id, lp)| (id as usize) < V && lp.is_finite() && lp <= 0.0), "{p:?}");
        // Over the real tokens only, the listed probabilities sum to at most 1.
        assert!(p.top.iter().map(|&(_, lp)| (lp as f64).exp()).sum::<f64>() <= 1.0 + 1e-5);
    }
}

/// Allows only even tokens and counts how often it masked the whole vocabulary.
struct EvenCounted(Arc<std::sync::atomic::AtomicUsize>, bool);
impl Constraint for EvenCounted {
    fn apply(&self, logits: &mut [f32]) -> Result<(), String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for (i, l) in logits.iter_mut().enumerate() {
            if i % 2 == 1 { *l = f32::NEG_INFINITY; }
        }
        Ok(())
    }
    fn allows(&self, token: u32) -> Result<bool, String> {
        if self.1 { Ok(token % 2 == 0) } else { Ok(false) }
    }
    fn accept(&mut self, token: u32) -> bool { token % 2 == 0 }
    fn complete(&self) -> bool { false }
}

// As in llama.cpp (grammar_first = false), the pick is checked first and the
// vocabulary is masked only when the grammar refuses it. Greedy answers are the same as when
// masking first; the full mask runs only on refused picks.
#[test]
fn constraint_checks_the_pick_before_masking() {
    let mut answers = Vec::new();
    for check_first in [false, true] {
        let (v, h) = vocab();
        let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
        let masks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (mut j, rx) = job(vec![1, 2], 30);
        let m = masks.clone();
        j.constraint = Some(Box::new(move || Ok(Box::new(EvenCounted(m, check_first)) as Box<dyn Constraint>)));
        sched.admit(j).ok().unwrap();
        run_all(&mut sched);
        let (text, done, _) = drain(&rx);
        assert_eq!(done.unwrap().completion_tokens, 30);
        let masks = masks.load(std::sync::atomic::Ordering::Relaxed);
        answers.push((text, masks));
    }
    assert_eq!(answers[0].0, answers[1].0, "same greedy answer");
    assert_eq!(answers[0].1, 30, "masking first: every token");
    assert!(answers[1].1 < 30, "checking first masks only refused picks: {}", answers[1].1);
}

// llama.cpp `post_sampling_probs`: probabilities of what the chain drew from, after the grammar;
// by default the model's own probabilities (before the grammar), as llama.cpp.
#[test]
fn post_sampling_probs_come_after_the_grammar() {
    for post in [false, true] {
        let (v, h) = vocab();
        let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
        let (mut j, rx) = job(vec![1, 2], 20);
        j.sampling = SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 3, ..Default::default() };
        j.n_probs = 6;
        j.post_sampling_probs = post;
        j.constraint = Some(Box::new(|| Ok(Box::new(EvenCounted(Arc::default(), false)) as Box<dyn Constraint>)));
        sched.admit(j).ok().unwrap();
        run_all(&mut sched);
        let (_, _, probs) = drain(&rx);
        assert_eq!(probs.len(), 20);
        let odd_listed = probs.iter().any(|p| p.top.iter().any(|&(id, _)| id % 2 == 1));
        assert_eq!(odd_listed, !post, "post={post}");
        for p in &probs {
            assert!(p.id % 2 == 0 && p.logprob.is_finite());
            if post {
                let sum: f64 = p.top.iter().map(|&(_, lp)| (lp as f64).exp()).sum();
                assert!(sum <= 1.0 + 1e-5 && p.top.windows(2).all(|w| w[0].1 >= w[1].1), "{p:?}");
            }
        }
    }
}

/// A model with the same logits for every slot and position.
struct Fixed {
    logits: Vec<f32>,
    n: usize,
}

impl TokenEngine for Fixed {
    fn slots(&self) -> usize { 1 }
    fn n_ctx(&self) -> usize { 64 }
    fn n_vocab(&self) -> usize { self.logits.len() }
    fn prefill(&mut self, _slot: usize, tokens: &[u32]) -> Result<(), String> { self.n += tokens.len(); Ok(()) }
    fn step(&mut self, items: &[(usize, u32)]) -> Result<(), String> { self.n += items.len(); Ok(()) }
    fn truncate(&mut self, _slot: usize, n: usize) -> Result<(), String> { self.n = n; Ok(()) }
    fn logits(&self, _slot: usize) -> &[f32] { &self.logits }
}

/// Refuses token 0; `check_first` = answers `allows` (else every pick costs a mask).
struct NotZero(bool);

impl Constraint for NotZero {
    fn apply(&self, logits: &mut [f32]) -> Result<(), String> {
        logits[0] = f32::NEG_INFINITY;
        Ok(())
    }
    fn allows(&self, token: u32) -> Result<bool, String> { Ok(self.0 && token != 0) }
    fn accept(&mut self, token: u32) -> bool { token != 0 }
    fn complete(&self) -> bool { false }
}

// Checking the pick first is llama.cpp's order, not the distribution of
// masking first. A 0.6 (refused), B 0.3, C 0.1, top-k 2: masking first gives B 0.75; checking
// first gives B 0.333 + 0.667 x 0.75 = 0.833 (what llama.cpp's `grammar_first = false` gives).
#[test]
fn sampled_distribution_is_llama_cpp_s_not_mask_first() {
    let (v, h) = vocab();
    let mut logits = vec![-1e30f32; V];
    logits[0] = 0.6f32.ln();
    logits[1] = 0.3f32.ln();
    logits[2] = 0.1f32.ln();
    let n = 4000;
    let mut share = Vec::new();
    for check_first in [false, true] {
        let mut sched = TokenScheduler::new(Fixed { logits: logits.clone(), n: 0 }, v.clone(), h.clone());
        let mut b = 0;
        for seed in 0..n {
            let (mut j, rx) = job(vec![5], 1);
            j.sampling = SamplingParams { temperature: 1.0, top_k: 2, top_p: 1.0, min_p: 0.0, seed: seed as u64 + 1, ..Default::default() };
            j.constraint = Some(Box::new(move || Ok(Box::new(NotZero(check_first)) as Box<dyn Constraint>)));
            sched.admit(j).ok().unwrap();
            run_all(&mut sched);
            let (text, done, _) = drain(&rx);
            assert_eq!(done.unwrap().completion_tokens, 1);
            b += (text == "b") as usize;
        }
        share.push(b as f64 / n as f64);
    }
    println!("B share: mask first {:.3}, check first {:.3}", share[0], share[1]);
    // 4000 draws: standard error about 0.007.
    assert!((share[0] - 0.75).abs() < 0.03, "{share:?}");
    assert!((share[1] - 0.8333).abs() < 0.03, "{share:?}");
}

// Logprobs are normalised over the tokenizer's rows (the ones IARA can emit), not over every
// model row as llama.cpp's `get_token_probabilities`: here the padding rows hold most of the mass,
// so the two normalisations differ by ln(Z_all / Z_text) on every value.
#[test]
fn logprobs_are_normalised_over_the_tokenizer_rows() {
    let (v, h) = vocab();
    let mut logits: Vec<f32> = (0..V).map(|i| -(i as f32) * 0.1).collect();
    logits.extend(std::iter::repeat_n(1.0f32, 10));
    let lse = |l: &[f32]| { let m = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64; m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() };
    let (text_lse, all_lse) = (lse(&logits[..V]), lse(&logits));
    let mut sched = TokenScheduler::new(Fixed { logits: logits.clone(), n: 0 }, v, h);
    let (mut j, rx) = job(vec![5], 1);
    j.n_probs = 3;
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (_, _, probs) = drain(&rx);
    let p = &probs[0];
    assert_eq!(p.id, 0, "greedy over the text rows (padding rows are never drawn)");
    assert!((p.logprob as f64 - (0.0 - text_lse)).abs() < 1e-5, "{p:?} vs {}", -text_lse);
    assert!((p.logprob as f64 - (0.0 - all_lse)) > 1.0, "llama.cpp's value would be {}", -all_lse);
}

// A grammar that allows no token ended with "the model gave no token a finite
// logit", blaming the model. Now the grammar is named, and it is a client error (422).
#[test]
fn grammar_dead_end_is_named_as_the_grammar() {
    struct Nothing;
    impl Constraint for Nothing {
        fn apply(&self, logits: &mut [f32]) -> Result<(), String> {
            logits.iter_mut().for_each(|l| *l = f32::NEG_INFINITY);
            Ok(())
        }
        fn accept(&mut self, _token: u32) -> bool { false }
        fn complete(&self) -> bool { false }
    }
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
    let (mut j, rx) = job(vec![1, 2], 5);
    j.constraint = Some(Box::new(|| Ok(Box::new(Nothing) as Box<dyn Constraint>)));
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (_, done, _) = drain(&rx);
    match done.unwrap().reason {
        FinishReason::Error(m) => {
            assert!(m.contains("grammar allows no token") && !m.contains("model"), "{m}");
            assert_eq!(crate::key_limits::limit_status(&m), Some((422, "grammar_limit_exceeded")));
        }
        r => panic!("{r:?}"),
    }
}

// An earlier fix made a panicking request a 500 in the one-request server; the slots server
// caught panics only while sampling, so one in the prompt pass or the model step ended the engine
// thread and every request hung. A panic there may come from a HIP failure that
// leaves the device unusable, so it ends EVERY active request and refuses later ones
// (ENGINE_FAULT, /health fails) instead of serving on.
#[test]
fn engine_panic_faults_the_server() {
    for in_step in [false, true] {
        let (v, h) = vocab();
        let mut fake = Fake::new(3, 64, V);
        fake.boom = Some(40);
        let mut sched = TokenScheduler::new(fake, v, h);
        let (other, other_rx) = job(vec![7, 8], 30);
        assert!(sched.admit(other).is_ok());
        sched.tick();
        // Prompt pass: the prompt holds 40. Step: a prompt whose next greedy token is 40
        // (next = (a + b + n) % V: 19 + 18 + 3 = 40).
        let (bad, bad_rx) = if in_step { job(vec![1, 18, 19], 5) } else { job(vec![3, 40], 5) };
        assert!(sched.admit(bad).is_ok());
        run_all(&mut sched);
        for rx in [&bad_rx, &other_rx] {
            let (_, done, _) = drain(rx);
            match done.unwrap().reason {
                FinishReason::Error(m) => assert_eq!(m, ENGINE_FAULT, "in_step={in_step}"),
                r => panic!("in_step={in_step}: {r:?}"),
            }
        }
        assert!(sched.metrics.engine_fault);
        assert!(sched.busy() == 0 && sched.slot_info().iter().all(|s| s.n_cached == 0));
        // Later requests are refused, not run on a device that may be broken.
        let (later, later_rx) = job(vec![7, 8], 3);
        assert!(sched.admit(later).is_ok());
        let (_, done, _) = drain(&later_rx);
        assert!(matches!(done.unwrap().reason, FinishReason::Error(m) if m == ENGINE_FAULT));
    }
}

// A request's place in its identity's ledger was released when the HTTP thread
// returned (a client that left), while the engine still ran its job until the next send failed.
// The place now lives in the job: released when the engine drops it, not before.
#[test]
fn ledger_place_is_released_when_the_engine_ends_the_job() {
    let ledger = crate::key_limits::KeyLedger::new(crate::key_limits::KeyLimits { max_requests: 1, ..Default::default() });
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
    let (mut j, rx) = job(vec![1, 2], 6);
    j.guards = crate::key_limits::enter_all(&[(ledger.clone(), "k".into())]).unwrap();
    assert!(sched.admit(j).is_ok());
    sched.tick();
    sched.tick();
    assert!(ledger.enter("k").is_err(), "the job is still running");
    run_all(&mut sched);
    let (_, done, _) = drain(&rx);
    assert_eq!(done.unwrap().reason, FinishReason::Length);
    assert!(ledger.enter("k").is_ok(), "released at the end of the job");
}

/// Busy-waits `ms` in every check and mask: a slow grammar.
struct Slow(u64);
impl Constraint for Slow {
    fn apply(&self, _logits: &mut [f32]) -> Result<(), String> {
        let t = Instant::now();
        while t.elapsed() < Duration::from_millis(self.0) {}
        Ok(())
    }
    fn allows(&self, _token: u32) -> Result<bool, String> {
        self.apply(&mut [])?;
        Ok(true)
    }
    fn accept(&mut self, _token: u32) -> bool { true }
    fn complete(&self) -> bool { false }
}

// With 16 hostile slots each grammar step (up to 100 ms) was paid by every slot's next
// step: a turn could hold the engine thread for seconds. A turn's grammar time is now capped
// across slots (TICK_GRAMMAR_TIME); constrained slots past it wait a turn, taking turns going
// first, and unconstrained slots never wait.
#[test]
fn a_turn_s_grammar_time_is_shared_across_slots() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(5, 64, V), v, h);
    sched.set_tick_grammar_time(Duration::from_millis(15));
    let mut rxs = Vec::new();
    for i in 0..4 {
        let (mut j, rx) = job(vec![1, 2 + i], 6);
        j.constraint = Some(Box::new(|| Ok(Box::new(Slow(10)) as Box<dyn Constraint>)));
        assert!(sched.admit(j).is_ok());
        rxs.push(rx);
    }
    let (plain, plain_rx) = job(vec![5, 6], 6);
    assert!(sched.admit(plain).is_ok());
    let mut worst = Duration::ZERO;
    let mut turns = 0;
    loop {
        let t = Instant::now();
        if !sched.tick() {
            break;
        }
        worst = worst.max(t.elapsed());
        turns += 1;
    }
    // At most two slow slots per turn (the second starts before 15 ms are spent): ~20 ms, not 40.
    assert!(worst < Duration::from_millis(28), "a turn took {worst:?}");
    assert!(sched.metrics.grammar_deferrals > 0);
    for rx in &rxs {
        let (_, done, _) = drain(rx);
        assert_eq!(done.unwrap().completion_tokens, 6, "no constrained slot starves");
    }
    let (text, done, _) = drain(&plain_rx);
    assert_eq!(done.unwrap().completion_tokens, 6);
    assert_eq!(text, reference(&[5, 6], 6), "the unconstrained slot's answer is the same");
    assert!(turns > 10, "{turns}");
}

// `post_sampling_probs` when the first pick was ACCEPTED (no mask ran) lists the
// chain's candidates, grammar-refused ones included: llama.cpp `common_sampler_get_candidates`
// does the same (the grammar is applied only on the rejection path). When the pick was refused,
// the mask ran and no refused token is listed.
#[test]
fn post_sampling_probs_on_the_accepted_path_list_the_chain_s_candidates() {
    let (v, h) = vocab();
    let mut sched = TokenScheduler::new(Fake::new(1, 64, V), v, h);
    let (mut j, rx) = job(vec![1, 2], 40);
    j.sampling = SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 5, ..Default::default() };
    j.n_probs = 6;
    j.post_sampling_probs = true;
    let masks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let m = masks.clone();
    j.constraint = Some(Box::new(move || Ok(Box::new(EvenCounted(m, true)) as Box<dyn Constraint>)));
    sched.admit(j).ok().unwrap();
    run_all(&mut sched);
    let (_, _, probs) = drain(&rx);
    assert_eq!(probs.len(), 40);
    let masked = masks.load(std::sync::atomic::Ordering::Relaxed);
    let with_odd = probs.iter().filter(|p| p.top.iter().any(|&(id, _)| id % 2 == 1)).count();
    assert!(masked > 0 && masked < 40, "both paths ran: {masked} masks");
    assert_eq!(with_odd, 40 - masked, "refused tokens listed exactly on the accepted path");
    for p in &probs {
        assert!(p.id % 2 == 0 && p.logprob.is_finite(), "{p:?}");
    }
}
