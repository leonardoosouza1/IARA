//! The scheduler over a host model whose next byte is a function of the context.

use super::*;
use std::sync::mpsc::{channel, sync_channel, Receiver};

/// Next byte: a mix of the last three bytes, mapped onto 'a'..='z', ' ' and '\n'.
fn next_byte(ctx: &[u8]) -> u8 {
    let h = ctx.iter().rev().take(3).fold(7u32, |h, &b| h.wrapping_mul(31).wrapping_add(b as u32));
    match h % 29 { 26 => b' ', 27 => b'\n', 28 => 0xC3, k => b'a' + k as u8 }
}

struct Fake {
    window: usize,
    ctx: Vec<Vec<u8>>,
    logits: Vec<Vec<f32>>,
    starts: usize,
    steps: usize,
}

impl Fake {
    fn new(slots: usize, window: usize) -> Self {
        Self { window, ctx: vec![Vec::new(); slots], logits: vec![vec![0.0; 256]; slots], starts: 0, steps: 0 }
    }
    fn refresh(&mut self, s: usize) {
        let l = &mut self.logits[s];
        l.iter_mut().enumerate().for_each(|(i, x)| *x = -((i % 7) as f32));
        l[next_byte(&self.ctx[s]) as usize] = 5.0;
    }
}

impl ByteEngine for Fake {
    fn slots(&self) -> usize { self.ctx.len() }
    fn window(&self) -> usize { self.window }
    fn start(&mut self, slot: usize, text: &[u8]) -> Result<(), String> {
        self.starts += 1;
        self.ctx[slot] = text[text.len().saturating_sub(self.window)..].to_vec();
        self.refresh(slot);
        Ok(())
    }
    fn step(&mut self, bytes: &[Option<u8>]) -> Result<(), String> {
        self.steps += 1;
        for (s, b) in bytes.iter().enumerate() {
            let Some(b) = *b else { continue };
            assert!(!self.ctx[s].is_empty(), "slot {s} was not started");
            if self.ctx[s].len() == self.window {
                let keep = self.ctx[s].split_off(self.window + 1 - self.window / 2);
                self.ctx[s] = keep;
            }
            self.ctx[s].push(b);
            self.refresh(s);
        }
        Ok(())
    }
    fn logits(&self, slot: usize) -> &[f32] { &self.logits[slot] }
    fn context(&self, slot: usize) -> &[u8] { &self.ctx[slot] }
}

/// Greedy continuation by hand, `n` bytes.
fn by_hand(prompt: &[u8], n: usize, window: usize) -> Vec<u8> {
    let mut ctx = prompt[prompt.len().saturating_sub(window)..].to_vec();
    let mut out = Vec::new();
    for _ in 0..n {
        let b = next_byte(&ctx);
        out.push(b);
        if ctx.len() == window { ctx = ctx.split_off(window + 1 - window / 2); }
        ctx.push(b);
    }
    out
}

fn job(prompt: &[u8], max: usize, stops: &[&str]) -> (Job, Receiver<Event>) {
    let (tx, rx) = channel();
    let sampling = SamplingParams { temperature: 0.0, ..Default::default() };
    let j = Job { prompt: prompt.to_vec(), sampling, stops: stops.iter().map(|s| s.to_string()).collect(), max_bytes: max, deadline: Instant::now() + Duration::from_secs(60), events: tx, constraint: None, guards: Vec::new() };
    (j, rx)
}

fn collect(rx: &Receiver<Event>) -> (String, Finish) {
    let mut text = String::new();
    loop {
        match rx.try_recv().expect("an event") {
            Event::Text(t) => text.push_str(&t),
            Event::Done(f) => return (text, f),
        }
    }
}

fn drain<E: ByteEngine>(s: &mut Scheduler<E>) {
    for _ in 0..100_000 {
        if !s.tick() { return; }
    }
    panic!("never idle");
}

#[test]
fn one_request_is_the_greedy_text() {
    let mut s = Scheduler::new(Fake::new(1, 64), 0);
    let (j, rx) = job(b"Pergunta: oi\nResposta:", 40, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let (text, f) = collect(&rx);
    assert_eq!(text, String::from_utf8_lossy(&by_hand(b"Pergunta: oi\nResposta:", 40, 64)));
    assert_eq!((f.reason, f.generated_bytes, f.prompt_bytes), (FinishReason::Length, 40, 22));
}

#[test]
fn stop_strings_end_the_answer() {
    let want = by_hand(b"abc", 300, 64);
    let at = (5..299).find(|&i| want[i].is_ascii_lowercase() && want[i + 1].is_ascii_lowercase()).expect("two letters");
    let stop = String::from_utf8(want[at..at + 2].to_vec()).unwrap();
    let end = (2..=300).find(|&e| want[..e].ends_with(stop.as_bytes())).unwrap();
    let mut s = Scheduler::new(Fake::new(1, 64), 0);
    let (j, rx) = job(b"abc", 300, &[&stop]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let (text, f) = collect(&rx);
    assert_eq!(text, String::from_utf8_lossy(&want[..end - 2]));
    assert_eq!((f.reason, f.generated_bytes), (FinishReason::Stop, end));
}

#[test]
fn batched_slots_write_what_each_writes_alone() {
    let prompts: [&[u8]; 3] = [b"um", b"dois tres", b"quatro\n"];
    let mut s = Scheduler::new(Fake::new(3, 32), 0);
    let rxs: Vec<_> = prompts.iter().enumerate().map(|(i, p)| { let (j, rx) = job(p, 50 + 10 * i, &[]); s.admit(j).ok().unwrap(); rx }).collect();
    drain(&mut s);
    for (i, (p, rx)) in prompts.iter().zip(&rxs).enumerate() {
        assert_eq!(collect(rx).0, String::from_utf8_lossy(&by_hand(p, 50 + 10 * i, 32)), "slot {i}");
    }
    // Steps carried several slots at once.
    assert!(s.metrics.busy_slot_steps > s.metrics.steps);
    assert_eq!(s.engine().steps as u64, s.metrics.steps);
}

#[test]
fn a_longer_prompt_reuses_the_slot() {
    let mut s = Scheduler::new(Fake::new(2, 256), 64);
    let (j, rx) = job(b"Pergunta: a\nResposta:", 20, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let (first, _) = collect(&rx);
    // The next turn: everything the slot read, plus a new question.
    let mut next = s.engine().context(0).to_vec();
    next.extend_from_slice(b"\nPergunta: b\nResposta:");
    let starts = s.engine().starts;
    let (j, rx) = job(&next, 30, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let (text, f) = collect(&rx);
    assert_eq!(s.engine().starts, starts, "no whole-window pass");
    assert_eq!(f.reused_bytes, next.len() - 22);
    assert_eq!(text, String::from_utf8_lossy(&by_hand(&next, 30, 256)));
    assert!(!first.is_empty());
    // Without reuse the same text comes from a new pass.
    let mut cold = Scheduler::new(Fake::new(2, 256), 0);
    let (j, rx) = job(&next, 30, &[]);
    cold.admit(j).ok().unwrap();
    drain(&mut cold);
    assert_eq!(collect(&rx).0, text);
    assert_eq!(cold.engine().starts, 1);
}

#[test]
fn a_diverging_prompt_starts_over() {
    let mut s = Scheduler::new(Fake::new(1, 256), 64);
    let (j, _rx) = job(b"abcdef", 5, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let (j, rx) = job(b"abcxyz", 5, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    assert_eq!(collect(&rx).1.reused_bytes, 0);
    assert_eq!(s.engine().starts, 2);
}

#[test]
fn cancel_timeout_and_zero_length() {
    let mut s = Scheduler::new(Fake::new(2, 64), 0);
    let (j, rx) = job(b"abc", 1000, &[]);
    s.admit(j).ok().unwrap();
    drop(rx); // the client left
    let (mut j, rx2) = job(b"abc", 1000, &[]);
    j.deadline = Instant::now();
    s.admit(j).ok().unwrap();
    drain(&mut s);
    assert_eq!(collect(&rx2).1.reason, FinishReason::Timeout);
    assert_eq!(s.busy(), 0);
    let (j, rx) = job(b"abc", 0, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let (text, f) = collect(&rx);
    assert_eq!((text.as_str(), f.reason, f.generated_bytes), ("", FinishReason::Length, 0));
}

#[test]
fn bad_settings_end_with_an_error_not_a_panic() {
    let mut s = Scheduler::new(Fake::new(1, 64), 0);
    let (mut j, rx) = job(b"abc", 10, &[]);
    j.sampling.temperature = f32::NAN;
    s.admit(j).ok().unwrap();
    assert!(matches!(collect(&rx).1.reason, FinishReason::Error(_)));
    assert!(s.has_free_slot());
}

#[test]
fn the_run_loop_serves_more_requests_than_slots() {
    let (tx, jobs) = sync_channel::<Job>(16);
    let mut rxs = Vec::new();
    for i in 0..10u8 {
        let (j, rx) = job(&[b'a' + i, b'b'], 25, &[]);
        tx.try_send(j).ok().unwrap();
        rxs.push(rx);
    }
    drop(tx);
    let mut s = Scheduler::new(Fake::new(3, 64), 0);
    s.run(&jobs, |_, busy| assert!(busy <= 3));
    for (i, rx) in rxs.iter().enumerate() {
        assert_eq!(collect(rx).0, String::from_utf8_lossy(&by_hand(&[b'a' + i as u8, b'b'], 25, 64)));
    }
    assert_eq!(s.metrics.requests, 10);
    assert_eq!(s.metrics.generated_bytes, 250);
}

// ── Review cases ─────────────────────────────────────────────

#[test]
fn review_two_slots_end_in_the_same_step() {
    let mut s = Scheduler::new(Fake::new(2, 64), 0);
    let (a, ra) = job(b"xy", 7, &[]);
    let (b, rb) = job(b"pq", 7, &[]);
    s.admit(a).ok().unwrap();
    s.admit(b).ok().unwrap();
    let mut ticks = 0;
    while s.busy() == 2 { s.tick(); ticks += 1; }
    assert_eq!(s.busy(), 0, "both ended in the same tick ({ticks})");
    assert_eq!(collect(&ra).0, String::from_utf8_lossy(&by_hand(b"xy", 7, 64)));
    assert_eq!(collect(&rb).0, String::from_utf8_lossy(&by_hand(b"pq", 7, 64)));
}

#[test]
fn review_cancel_mid_batch_leaves_the_others_intact() {
    let mut s = Scheduler::new(Fake::new(3, 64), 0);
    let prompts: [&[u8]; 3] = [b"one", b"two", b"three"];
    let mut rxs: Vec<Option<Receiver<Event>>> = prompts.iter().map(|p| { let (j, rx) = job(p, 120, &[]); s.admit(j).ok().unwrap(); Some(rx) }).collect();
    for _ in 0..30 { s.tick(); }
    rxs[1] = None; // the middle client leaves
    drain(&mut s);
    for i in [0, 2] {
        let (text, f) = collect(rxs[i].as_ref().unwrap());
        assert_eq!(text, String::from_utf8_lossy(&by_hand(prompts[i], 120, 64)), "slot {i}");
        assert_eq!(f.reason, FinishReason::Length);
    }
    assert_eq!(s.metrics.errors, 1, "the cancelled one ends as an error (client gone)");
}

#[test]
fn review_deadline_mid_answer_flushes_what_was_held() {
    let mut s = Scheduler::new(Fake::new(1, 64), 0);
    // A stop that can never complete but whose first byte is held back often.
    // The byte budget must outlast the 30 ms deadline on any build: a release
    // build writes 10 000 bytes of the fake engine in under 10 ms and ended on
    // Length, so the budget is effectively unbounded (the 10 s guard below
    // still catches a deadline that never fires).
    let (mut j, rx) = job(b"abc", usize::MAX, &["a\x01"]);
    j.deadline = Instant::now() + Duration::from_millis(30);
    s.admit(j).ok().unwrap();
    let t0 = Instant::now();
    while s.busy() > 0 {
        s.tick();
        assert!(t0.elapsed() < Duration::from_secs(10), "deadline never fired");
    }
    let (text, f) = collect(&rx);
    assert_eq!(f.reason, FinishReason::Timeout);
    let want = by_hand(b"abc", f.generated_bytes, 64);
    assert_eq!(text, String::from_utf8_lossy(&want), "every generated byte reaches the client");
}

#[test]
fn review_prompt_longer_than_the_window() {
    let mut s = Scheduler::new(Fake::new(1, 64), 1000);
    let long: Vec<u8> = (0..200u32).map(|i| b'a' + (i * 7 % 26) as u8).collect();
    let (j, rx) = job(&long, 30, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    assert_eq!(collect(&rx).0, String::from_utf8_lossy(&by_hand(&long, 30, 64)));
    // A longer prompt that extends it is not reused (it does not fit the window).
    let mut next = long.clone();
    next.extend_from_slice(b" more");
    let (j, rx) = job(&next, 30, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let (text, f) = collect(&rx);
    assert_eq!(f.reused_bytes, 0);
    assert_eq!(text, String::from_utf8_lossy(&by_hand(&next, 30, 64)));
}

#[test]
fn review_a_shorter_shared_prefix_never_reuses_stale_state() {
    let mut s = Scheduler::new(Fake::new(1, 256), 256);
    let (j, _rx) = job(b"Pergunta: segredo de A\nResposta:", 20, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let starts = s.engine().starts;
    // Shares only "Pergunta: " with the slot.
    let (j, rx) = job(b"Pergunta: ", 20, &[]);
    s.admit(j).ok().unwrap();
    drain(&mut s);
    let (text, f) = collect(&rx);
    assert_eq!((f.reused_bytes, s.engine().starts), (0, starts + 1));
    assert_eq!(text, String::from_utf8_lossy(&by_hand(b"Pergunta: ", 20, 256)));
}

/// Many requests through the run loop with reuse on, prompts that often extend an
/// earlier text, stops, several slots: every answer equals the answer of that
/// prompt alone, so no state or text crosses between requests.
#[test]
fn review_no_state_crosses_between_requests() {
    let window = 512;
    let mut x: u64 = 77;
    let mut next = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
    let mut texts: Vec<Vec<u8>> = vec![b"Pergunta: ".to_vec()];
    let mut s = Scheduler::new(Fake::new(3, window), 64);
    for _round in 0..6 {
        let (tx, jobs) = sync_channel::<Job>(64);
        let mut expect = Vec::new();
        for _ in 0..12 {
            // Mostly the newest texts: the slots still hold them.
            let back = if next() % 4 == 0 { next() % texts.len() as u64 } else { next() % 3.min(texts.len() as u64) };
            let base = texts[texts.len() - 1 - back as usize].clone();
            let mut p = base;
            for _ in 0..(next() % 6) { p.push(b'a' + (next() % 26) as u8); }
            if p.len() > window + 20 { p.drain(..p.len() - window); }
            let max = 1 + (next() % 40) as usize;
            let stop = if next() % 3 == 0 { vec!["e"] } else { vec![] };
            let (j, rx) = job(&p, max, &stop);
            tx.try_send(j).ok().unwrap();
            expect.push((p, max, stop, rx));
        }
        drop(tx);
        s.run(&jobs, |_, _| {});
        for (p, max, stop, rx) in &expect {
            let (text, f) = collect(rx);
            let mut want = by_hand(p, *max, window);
            if let Some(e) = stop.first().and_then(|st| want.iter().position(|&b| b == st.as_bytes()[0])) {
                want.truncate(e);
            }
            assert_eq!(text, String::from_utf8_lossy(&want), "prompt {:?} max {max} stop {stop:?} reused {}", String::from_utf8_lossy(p), f.reused_bytes);
            let mut full = p.clone();
            full.extend(by_hand(p, *max, window));
            texts.push(full);
        }
    }
    assert!(s.metrics.reused_bytes > 0, "reuse was exercised");
}
