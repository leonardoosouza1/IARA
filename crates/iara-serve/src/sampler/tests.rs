//! Hand-computed cases for every stage, and the random streams against known values.

use super::*;

fn cands(logits: &[f32]) -> Candidates {
    let mut c = Candidates::default();
    c.fill(logits);
    c
}

fn ids(c: &Candidates) -> Vec<u32> {
    c.data.iter().map(|c| c.id).collect()
}

fn ln_probs(p: &[f32]) -> Vec<f32> {
    p.iter().map(|x| x.ln()).collect()
}

/// Only the given stages, then `dist`.
fn only(order: &[StageKind]) -> SamplingParams {
    SamplingParams { order: order.to_vec(), temperature: 1.0, ..Default::default() }
}

#[test]
fn mt19937_matches_the_standard() {
    // C++ [rand.predef]: the 10000th output of a default-constructed mt19937.
    let mut r = Mt19937::new(5489);
    assert_eq!(r.next_u32(), 3_499_211_612);
    for _ in 1..9999 {
        r.next_u32();
    }
    assert_eq!(r.next_u32(), 4_123_659_995);
}

#[test]
fn uniform_numbers_use_libstdcxx_words() {
    let (mut a, mut b) = (Mt19937::new(7), Mt19937::new(7));
    let (lo, hi) = (b.next_u32() as f64, b.next_u32() as f64);
    assert_eq!(a.uniform_f64(), (lo + hi * 4294967296.0) / 18446744073709551616.0);
    let w = b.next_u32();
    assert_eq!(a.uniform_f32(), w as f32 / 4294967296.0);
    for _ in 0..10_000 {
        let u = a.uniform_f64();
        assert!((0.0..1.0).contains(&u));
    }
}

#[test]
fn penalties_by_hand() {
    // History 0 1 0; repeat 2, frequency 0.5, presence 1.
    let mut p = Penalties { last_n: 64, repeat: 2.0, freq: 0.5, present: 1.0, prev: VecDeque::new(), count: HashMap::new() };
    for t in [0, 1, 0] {
        p.accept(t);
    }
    let mut c = cands(&[2.0, -1.0, 0.5, 3.0]);
    p.apply(&mut c);
    // 0: 2/2 - 2*0.5 - 1 = -1;  1: -1*2 - 0.5 - 1 = -3.5;  2 and 3 unchanged.
    assert_eq!(c.data.iter().map(|c| c.logit).collect::<Vec<_>>(), [-1.0, -3.5, 0.5, 3.0]);
    // The window forgets: last_n 2 keeps only "1 0".
    let mut p = Penalties { last_n: 2, repeat: 1.0, freq: 1.0, present: 0.0, prev: VecDeque::new(), count: HashMap::new() };
    for t in [0, 0, 1, 0] {
        p.accept(t);
    }
    assert_eq!(p.count.get(&0), Some(&1));
    assert_eq!(p.count.get(&1), Some(&1));
}

#[test]
fn top_k_keeps_the_k_largest_sorted() {
    let mut c = cands(&[1.0, 3.0, 2.0, 0.0]);
    top_k(2, &mut c);
    assert_eq!(ids(&c), [1, 2]);
    assert!(c.sorted);
    let mut c = cands(&[1.0, 3.0]);
    top_k(0, &mut c);
    assert_eq!(ids(&c), [0, 1]);
}

#[test]
fn top_p_min_p_typical_by_hand() {
    let p = [0.5f32, 0.3, 0.15, 0.05];
    let mut c = cands(&ln_probs(&p));
    top_p(0.75, 0, &mut c);
    assert_eq!(ids(&c), [0, 1], "0.5 + 0.3 reaches 0.75");
    let mut c = cands(&ln_probs(&p));
    top_p(0.75, 3, &mut c);
    assert_eq!(ids(&c), [0, 1, 2], "min_keep 3");

    // Min-p 0.25 of the top 0.5 is 0.125: three survive, in their original order.
    let mut c = cands(&ln_probs(&[0.15, 0.5, 0.05, 0.3]));
    min_p(0.25, 0, &mut c);
    assert_eq!(ids(&c), [0, 1, 3]);
    assert!(!c.sorted);

    // Typical: p = 0.5, 0.25, 0.25 have entropy H = 1.0397 and |-ln p - H| = 0.3466 for
    // all three: ties keep their order, and 0.5 + 0.25 > 0.6 stops at two.
    let mut c = cands(&ln_probs(&[0.5, 0.25, 0.25]));
    typical(0.6, 0, &mut c);
    assert_eq!(ids(&c), [0, 1]);
}

#[test]
fn top_n_sigma_by_hand() {
    // Mean 1.5, deviation sqrt(1.25) = 1.118: with n = 1 the bar is 3 - 1.118 = 1.882.
    let mut c = cands(&[0.0, 1.0, 2.0, 3.0]);
    top_n_sigma(1.0, &mut c);
    let kept: Vec<u32> = c.data.iter().filter(|c| c.logit.is_finite()).map(|c| c.id).collect();
    assert_eq!(kept, [3, 2]);
    assert!((c.data[0].p - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-6);
}

#[test]
fn xtc_removes_top_choices() {
    // Above 0.1: 0.5, 0.3, 0.15. All but the least likely of them go.
    let mut c = cands(&ln_probs(&[0.5, 0.3, 0.15, 0.05]));
    xtc(1.0, 0.1, 0, &mut Mt19937::new(1), &mut c);
    assert_eq!(ids(&c), [2, 3]);
    let mut c = cands(&ln_probs(&[0.5, 0.3, 0.15, 0.05]));
    xtc(1.0, 0.1, 3, &mut Mt19937::new(1), &mut c);
    assert_eq!(ids(&c).len(), 4, "min_keep 3 would be broken");
}

#[test]
fn temperatures() {
    let mut c = cands(&[1.0, 2.0]);
    temperature_ext(0.5, 0.0, 1.0, &mut c);
    assert_eq!(c.data.iter().map(|c| c.logit).collect::<Vec<_>>(), [2.0, 4.0]);
    let mut c = cands(&[1.0, 3.0, 3.0, 2.0]);
    temperature_ext(0.0, 0.0, 1.0, &mut c);
    let finite: Vec<u32> = c.data.iter().filter(|c| c.logit.is_finite()).map(|c| c.id).collect();
    assert_eq!(finite, [1], "the first of two equal maxima");
    // Uniform logits have normalised entropy 1: the dynamic temperature is temp + range.
    let mut c = cands(&[0.0, 0.0, 0.0, 0.0]);
    temperature_ext(1.0, 0.5, 1.0, &mut c);
    assert!(c.data.iter().all(|c| (c.p - 0.25).abs() < 1e-6));
    let mut c = cands(&[0.0, 0.0, 0.0, 0.0]);
    c.data[0].logit = 1.5;
    temperature_ext(1.0, 0.5, 1.0, &mut c);
    assert!(c.data[0].logit < 1.5, "some entropy: temperature above 0.5");
}

#[test]
fn dry_by_hand() {
    let dry = |breakers: Vec<(u32, Vec<u32>)>| Dry {
        multiplier: 1.0, base: 2.0, allowed: 2, penalty_last_n: -1, context: 4096, breakers,
        last: VecDeque::new(), capacity: 4096, repeat_count: Vec::new(), max_repeat: HashMap::new(),
    };
    // "1 2 3 1 2": the suffix "1 2" was followed by 3, so 3 extends a repeat of 2 (exponent 0).
    let mut d = dry(Vec::new());
    for t in [1, 2, 3, 1, 2] {
        d.accept(t);
    }
    let mut c = cands(&[0.0; 5]);
    d.apply(&mut c);
    assert_eq!(c.data.iter().map(|c| c.logit).collect::<Vec<_>>(), [0.0, 0.0, 0.0, -1.0, 0.0]);
    // "1 2 3 1 2 3 1 2": repeat of 5 before 3: 2^(5 - 2) = 8.
    let mut d = dry(Vec::new());
    for t in [1, 2, 3, 1, 2, 3, 1, 2] {
        d.accept(t);
    }
    let mut c = cands(&[0.0; 5]);
    d.apply(&mut c);
    assert_eq!(c.data[3].logit, -8.0);
    // A breaker at the end stops every repeat.
    let mut d = dry(vec![(2, Vec::new())]);
    for t in [1, 2, 3, 1, 2] {
        d.accept(t);
    }
    let mut c = cands(&[0.0; 5]);
    d.apply(&mut c);
    assert!(c.data.iter().all(|c| c.logit == 0.0));
}

#[test]
fn dist_draws_where_the_uniform_number_falls() {
    // p = 0.25, 0.75: index 0 iff u * sum <= 0.25 * sum.
    for seed in 0..50u32 {
        let mut c = cands(&[0.0, 3f32.ln()]);
        let mut r = Mt19937::new(seed);
        let u = r.clone().uniform_f64();
        let want = if u * (1.0 + 3.0f64) <= 1.0 { 0 } else { 1 };
        assert_eq!(dist(&mut c, &mut r), want, "seed {seed}, u {u}");
    }
}

#[test]
fn chain_frequencies_follow_the_distribution() {
    let p = [0.1f32, 0.2, 0.3, 0.4];
    let mut chain = SamplerChain::new(&only(&[StageKind::Temperature]), 4, 16).unwrap();
    let mut n = [0usize; 4];
    for _ in 0..40_000 {
        n[chain.sample(&ln_probs(&p)).unwrap() as usize] += 1;
    }
    for (i, &c) in n.iter().enumerate() {
        let got = c as f64 / 40_000.0;
        assert!((got - p[i] as f64).abs() < 0.01, "token {i}: {got}");
    }
}

#[test]
fn same_seed_same_tokens() {
    let logits: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32) / 20.0).collect();
    let run = |seed| {
        let params = SamplingParams { seed, repeat_penalty: 1.1, dry_multiplier: 0.8, dry_breakers: byte_breakers(&DEFAULT_DRY_BREAKERS), ..Default::default() };
        let mut c = SamplerChain::new(&params, 256, 4096).unwrap();
        (0..200).map(|_| { let t = c.sample(&logits).unwrap(); c.accept(t); t }).collect::<Vec<_>>()
    };
    assert_eq!(run(3), run(3));
    assert_ne!(run(3), run(4));
}

#[test]
fn greedy_and_its_exceptions() {
    let params = SamplingParams { temperature: 0.0, ..Default::default() };
    let mut c = SamplerChain::new(&params, 4, 16).unwrap();
    assert!(c.is_plain_greedy());
    assert_eq!(c.sample(&[1.0, 5.0, 5.0, 2.0]).unwrap(), 1, "first of the maxima, as brasa draw");
    // A penalty changes the winner: greedy over the penalised logits.
    let params = SamplingParams { temperature: 0.0, repeat_penalty: 2.0, ..Default::default() };
    let mut c = SamplerChain::new(&params, 4, 16).unwrap();
    assert!(!c.is_plain_greedy());
    c.accept(1);
    assert_eq!(c.sample(&[1.0, 5.0, 4.0, 2.0]).unwrap(), 2);
    // Logit bias bans the top token.
    let params = SamplingParams { temperature: 0.0, logit_bias: vec![(1, f32::NEG_INFINITY)], ..Default::default() };
    let mut c = SamplerChain::new(&params, 4, 16).unwrap();
    assert_eq!(c.sample(&[1.0, 5.0, 4.0, 2.0]).unwrap(), 2);
}

#[test]
fn mirostat_runs_and_adapts() {
    for version in [1u8, 2] {
        let params = SamplingParams { mirostat: version, seed: 9, ..Default::default() };
        let mut c = SamplerChain::new(&params, 256, 4096).unwrap();
        let logits: Vec<f32> = (0..256).map(|i| -(i as f32) / 30.0).collect();
        for _ in 0..100 {
            let t = c.sample(&logits).unwrap();
            assert!(t < 256);
        }
        let mu = match c.pick { Pick::Mirostat { mu, .. } | Pick::MirostatV2 { mu, .. } => mu, Pick::Dist => unreachable!() };
        assert!(mu != 10.0 && mu.is_finite(), "mu moved: {mu}");
    }
}

#[test]
fn bad_input_is_an_error() {
    let mut c = SamplerChain::new(&SamplingParams::default(), 3, 16).unwrap();
    assert!(c.sample(&[0.0, f32::NAN, 0.0]).unwrap_err().contains("token 1"));
    assert!(c.sample(&[f32::INFINITY, 0.0, 0.0]).is_err());
    assert!(c.sample(&[f32::NEG_INFINITY; 3]).is_err());
    assert!(c.sample(&[0.0; 4]).is_err());
    for bad in [
        SamplingParams { temperature: f32::NAN, ..Default::default() },
        SamplingParams { logit_bias: vec![(3, 1.0)], ..Default::default() },
        SamplingParams { mirostat: 3, ..Default::default() },
        SamplingParams { repeat_penalty: 0.0, ..Default::default() },
        SamplingParams { dry_breakers: vec![vec![]], ..Default::default() },
    ] {
        assert!(SamplerChain::new(&bad, 3, 16).is_err(), "{bad:?}");
    }
}

#[test]
fn stage_names() {
    assert_eq!(StageKind::parse("top_k"), Some(StageKind::TopK));
    assert_eq!(StageKind::parse("typ_p"), Some(StageKind::Typical));
    assert_eq!(StageKind::parse("rm -rf"), None);
}

// ── Review cases, computed by hand against llama.cpp c351b7e30 ──

/// Top-p with a tie on the boundary: four equal logits, p = 0.5. The cumulative
/// sum reaches 0.25 then exactly 0.5 (`>=` keeps two), ties by the lower id.
#[test]
fn review_top_p_boundary_tie() {
    let mut c = cands(&[0.0, 0.0, 0.0, 0.0]);
    top_p(0.5, 0, &mut c);
    assert_eq!(ids(&c), [0, 1]);
    // Just above 0.5: a third one is needed.
    let mut c = cands(&[0.0, 0.0, 0.0, 0.0]);
    top_p(0.500_001, 0, &mut c);
    assert_eq!(ids(&c), [0, 1, 2]);
    // min_keep wins over p.
    let mut c = cands(&[5.0, 0.0, 0.0, 0.0]);
    top_p(0.1, 3, &mut c);
    assert_eq!(ids(&c), [0, 1, 2]);
}

/// Min-p keeps p_i >= min_p * p_max, the boundary included, sorted or not.
#[test]
fn review_min_p_boundary() {
    let half = 0.5f32.ln();
    let logits = [half, 0.0, 0.1f32.ln(), half - 1e-3];
    for sorted in [false, true] {
        let mut c = cands(&logits);
        if sorted { c.partial_sort(4); }
        min_p(0.5, 0, &mut c);
        let mut got = ids(&c);
        got.sort();
        assert_eq!(got, [0, 1], "sorted {sorted}");
    }
    // min_keep 3 forces the sorted path and keeps three.
    let mut c = cands(&logits);
    min_p(0.5, 3, &mut c);
    assert_eq!(ids(&c), [1, 0, 3]);
}

/// Repetition penalty multiplies negative (and zero) logits and divides positive
/// ones; frequency and presence subtract count * f + p.
#[test]
fn review_repeat_penalty_on_negative_logits() {
    let params = SamplingParams { repeat_penalty: 2.0, frequency_penalty: 0.5, presence_penalty: 0.25, repeat_last_n: 3, ..Default::default() };
    let mut ch = SamplerChain::new(&params, 4, 16).unwrap();
    // Seen: 0 twice, 1 once, 2 once; the ring of 3 drops the first 2.
    for t in [2, 0, 1, 0] { ch.accept(t); }
    let mut c = cands(&[-2.0, 1.0, 0.0, 3.0]);
    ch.penalties.apply(&mut c);
    let l: Vec<f32> = c.data.iter().map(|x| x.logit).collect();
    // 0: -2*2 - (2*0.5 + 0.25) = -5.25; 1: 1/2 - 0.75 = -0.25; 2: dropped from the ring -> 0; 3: unseen.
    assert_eq!(l, [-5.25, -0.25, 0.0, 3.0]);
}

/// Typical sampling by hand: p = [0.4, 0.06 x 10]. Entropy 2.0546 nats; the
/// surprise of the 0.06 tokens (2.813) is nearer to it than that of 0.4 (0.916),
/// so with typical_p = 0.5 nine small tokens are kept (0.54 > 0.5) and the most
/// likely token is dropped.
#[test]
fn review_typical_drops_the_most_likely() {
    let mut p = vec![0.4f32];
    p.extend([0.06f32; 10]);
    let mut c = cands(&ln_probs(&p));
    typical(0.5, 0, &mut c);
    assert_eq!(ids(&c), (1..=9).collect::<Vec<u32>>());
}

/// Plain greedy: argmax with the first maximum, and the random stream is untouched.
#[test]
fn review_plain_greedy_is_argmax_and_draws_nothing() {
    let params = SamplingParams { temperature: 0.0, seed: 5, ..Default::default() };
    let mut ch = SamplerChain::new(&params, 5, 16).unwrap();
    assert!(ch.is_plain_greedy());
    assert_eq!(ch.sample(&[-1.0, 3.0, 2.0, 3.0, f32::NEG_INFINITY]).unwrap(), 1);
    let mut fresh = Mt19937::new(5);
    assert_eq!(ch.rng.next_u32(), fresh.next_u32(), "dist stream not consumed");
    let mut fresh = Mt19937::new(5);
    assert_eq!(ch.xtc_rng.next_u32(), fresh.next_u32(), "XTC stream not consumed");
}

/// Mirostat 2 by hand: p = [0.5, 0.25, 0.25] (surprises 1, 2, 2 bits), mu = 2 tau = 10
/// keeps all three; the pick is where the libstdc++ uniform number falls in the
/// cumulative [0.5, 0.75, 1]; then mu -= eta * (surprise - tau).
#[test]
fn review_mirostat2_state_update() {
    let logits = ln_probs(&[0.5, 0.25, 0.25]);
    for seed in [1u64, 2, 3, 4, 5, 6] {
        let params = SamplingParams { mirostat: 2, mirostat_tau: 5.0, mirostat_eta: 0.1, temperature: 1.0, seed, ..Default::default() };
        let mut ch = SamplerChain::new(&params, 3, 16).unwrap();
        let u = Mt19937::new(seed as u32).uniform_f64();
        let want = if u <= 0.5 { 0 } else if u <= 0.75 { 1 } else { 2 };
        let t = ch.sample(&logits).unwrap();
        assert_eq!(t, want, "seed {seed} u {u}");
        let surprise = if t == 0 { 1.0 } else { 2.0 };
        let mu = match ch.pick { Pick::MirostatV2 { mu, .. } => mu, _ => unreachable!() };
        assert!((mu - (10.0 - 0.1 * (surprise - 5.0))).abs() < 1e-5, "seed {seed}: mu {mu}");
    }
    // mu below every surprise: only the top token is left (llama.cpp keeps one).
    let params = SamplingParams { mirostat: 2, mirostat_tau: 0.1, mirostat_eta: 0.0, temperature: 1.0, ..Default::default() };
    let mut ch = SamplerChain::new(&params, 3, 16).unwrap();
    for _ in 0..20 { assert_eq!(ch.sample(&logits).unwrap(), 0); }
}

/// Mirostat 1 by hand on a Zipf-like distribution p_i ∝ 1/(i+1): every b_i = t_i, so
/// s_hat = 1 exactly-ish, and mu moves by eta * (tau - surprise).
#[test]
fn review_mirostat1_state_update() {
    let n = 50;
    let logits: Vec<f32> = (0..n).map(|i| -((i + 1) as f32).ln()).collect();
    let params = SamplingParams { mirostat: 1, mirostat_tau: 3.0, mirostat_eta: 0.5, temperature: 1.0, seed: 11, ..Default::default() };
    let mut ch = SamplerChain::new(&params, n, 64).unwrap();
    let t = ch.sample(&logits).unwrap() as usize;
    let mu = match ch.pick { Pick::Mirostat { mu, .. } => mu, _ => unreachable!() };
    // The pick's probability within the kept top-k (renormalised) gives the surprise.
    let k = ch.cur.data.len();
    let z: f64 = (1..=k).map(|i| 1.0 / i as f64).sum();
    let p = (1.0 / (t + 1) as f64) / z;
    let want = 6.0 - 0.5 * (-p.log2() - 3.0);
    assert!(t < k && (mu as f64 - want).abs() < 1e-3, "t {t} k {k} mu {mu} want {want}");
}

/// A banned token (-inf) gives p = 0 and makes llama.cpp's entropy NaN (0 * ln 0).
/// Here it must not panic and must keep the top token.
#[test]
fn review_typical_with_a_banned_token_does_not_panic() {
    let params = SamplingParams { typical_p: 0.9, logit_bias: vec![(2, f32::NEG_INFINITY)], seed: 1, ..Default::default() };
    let mut ch = SamplerChain::new(&params, 4, 16).unwrap();
    for _ in 0..50 {
        assert_ne!(ch.sample(&[1.0, 0.5, 3.0, 0.2]).unwrap(), 2);
    }
}

/// llama.cpp at temperature 0 still runs typical and XTC before the temperature
/// stage; the most likely token can be gone by then. The greedy shortcut must not
/// skip them.
#[test]
fn review_greedy_shortcut_respects_typical_and_xtc() {
    let mut p = vec![0.4f32];
    p.extend([0.06f32; 10]);
    let logits = ln_probs(&p);
    let params = SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, typical_p: 0.5, ..Default::default() };
    let mut ch = SamplerChain::new(&params, 11, 16).unwrap();
    assert_eq!(ch.sample(&logits).unwrap(), 1, "typical removed token 0; the first of the equal rest wins");
    // XTC with probability 1: p = [0.5, 0.3, 0.2] all above 0.1, the two top ones go.
    let logits = ln_probs(&[0.5, 0.3, 0.2]);
    let params = SamplingParams { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, xtc_probability: 1.0, xtc_threshold: 0.1, ..Default::default() };
    let mut ch = SamplerChain::new(&params, 3, 16).unwrap();
    assert_eq!(ch.sample(&logits).unwrap(), 2);
}
