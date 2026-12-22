//! Sequences, batched decoding, sequence copy, sessions and context shift of the
//! quantised engine on the real GPU.
//!
//! `IARA_GGUF=<model> IARA_SCRATCH=<dir for a session file> cargo test -p iara-serve
//! --features gpu-tests --release --test parity_gpu -- --nocapture --test-threads 1`
#![cfg(feature = "gpu-tests")]

use iara_serve::ModelServer;
use iara_serve::qmodel::seqs::{model_fingerprint, shift_plan, shifted_tokens};
use std::path::Path;

fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    let d = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    (d.clone().fold(0.0, f32::max), d.sum::<f32>() / a.len() as f32)
}

fn argmax(l: &[f32]) -> usize {
    l.iter().enumerate().fold(0, |b, (i, v)| if *v > l[b] { i } else { b })
}

/// The model of `IARA_GGUF`; without it the test prints SKIP, and fails when
/// `IARA_REQUIRE_GGUF=1` (so a queued job cannot pass while testing nothing).
fn open() -> Option<(ModelServer, Vec<Vec<u32>>)> {
    open_ctx(1024)
}

/// [`open`] with a KV cache of `ctx` tokens.
fn open_ctx(ctx: usize) -> Option<(ModelServer, Vec<Vec<u32>>)> {
    let Ok(path) = std::env::var("IARA_GGUF") else {
        assert!(std::env::var("IARA_REQUIRE_GGUF").as_deref() != Ok("1"), "IARA_REQUIRE_GGUF=1 but IARA_GGUF is not set");
        eprintln!("SKIP: IARA_GGUF not set");
        return None;
    };
    let server = ModelServer::open(Path::new(&path), None, ctx).unwrap();
    let texts = [
        "The capital of France is",
        "Um dois três quatro cinco seis sete oito nove",
        "fn main() { println!(\"hello\"); }\n// the next line",
        "Water boils at a temperature of",
    ];
    let prompts = texts.iter().map(|t| server.tokenizer().encode(t)).collect();
    Some((server, prompts))
}

/// One batched step over several sequences gives each the logits of its own run.
#[test]
fn batched_decode_matches_single_sequences() {
    batched_vs_single(false);
}

/// The same after prompt passes with int8 activations (`int8_prompt`, opt-in on main): the
/// batched step writes f16 input and must not run the int8 kernels the prompt pass selected.
#[test]
fn batched_decode_after_int8_prompts() {
    batched_vs_single(true);
}

/// The rows option (`multi_attn_rows`: one attention launch per layer for all rows) gives
/// each sequence the logits of its own run, as the per-row launches do.
#[test]
fn batched_decode_rows_option_matches_single_sequences() {
    batched_vs_single_with(false, true, 4);
}

/// The rows option with a full batch of 16 sequences at 16 different positions.
#[test]
fn batched_decode_rows_option_sixteen_sequences() {
    batched_vs_single_with(false, true, iara_serve::qmodel::seqs::MAX_MULTI);
}

/// `n` prompts: prompt `i` is one of the four texts with `13 i` of its tokens repeated in
/// front, so every sequence sits at its own position and the longest ones pass 128 tokens
/// (where the decode attention splits the positions into several parts).
fn prompts_for(base: &[Vec<u32>], n: usize) -> Vec<Vec<u32>> {
    (0..n)
        .map(|i| {
            let p = &base[i % base.len()];
            let mut v: Vec<u32> = p.iter().cycle().take(13 * i).copied().collect();
            v.extend_from_slice(p);
            v
        })
        .collect()
}

/// Free-running greedy decode of 16 sequences for 48 tokens with the rows option against
/// each sequence decoded alone on the single path: the tokens must be equal.
#[test]
fn batched_rows_option_tokens_equal_single_path() {
    let Some((mut server, base)) = open() else { return };
    let prompts = prompts_for(&base, iara_serve::qmodel::seqs::MAX_MULTI);
    let m = server.quant_mut().unwrap();
    m.step_retries = 3;
    m.multi_attn_rows = true;
    m.set_sequences(prompts.len()).unwrap();
    let vocab = m.config().vocab;
    let steps = 48;
    let mut single = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        m.select(s).unwrap();
        m.reset().unwrap();
        let mut t = m.feed(p);
        let mut v = vec![t];
        for _ in 0..steps {
            t = m.feed(&[t]);
            v.push(t);
        }
        single.push(v);
    }
    let mut next = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        m.select(s).unwrap();
        m.reset().unwrap();
        next.push(m.feed(p));
    }
    let mut batched: Vec<Vec<u32>> = next.iter().map(|&t| vec![t]).collect();
    let mut rows = vec![0.0f32; prompts.len() * vocab];
    for _ in 0..steps {
        let items: Vec<(usize, u32)> = next.iter().enumerate().map(|(s, &t)| (s, t)).collect();
        m.decode_batch(&items, &mut rows).unwrap();
        for (s, t) in next.iter_mut().enumerate() {
            *t = argmax(&rows[s * vocab..(s + 1) * vocab]) as u32;
            batched[s].push(*t);
        }
    }
    let mut equal = 0;
    for s in 0..prompts.len() {
        let same = batched[s].iter().zip(&single[s]).take_while(|(a, b)| a == b).count();
        println!("ROWS-EQUAL seq {s}: {same} of {} tokens equal to the single path", steps + 1);
        equal += (same == steps + 1) as usize;
    }
    println!("ROWS-EQUAL total {equal} of {} sequences (cancelled {} fallback {})", prompts.len(), m.cancelled_steps, m.fallback_steps);
    assert_eq!(equal, prompts.len(), "a sequence of the rows option left the single path's tokens");
}

/// Batches below `multi_single_below` run each row on the single path: bit-equal logits.
#[test]
fn batched_decode_below_threshold_is_the_single_path() {
    let Some((mut server, prompts)) = open() else { return };
    let m = server.quant_mut().unwrap();
    m.step_retries = 3;
    m.multi_single_below = 3;
    m.set_sequences(2).unwrap();
    let vocab = m.config().vocab;
    let mut next = Vec::new();
    for s in 0..2 {
        m.select(s).unwrap();
        m.reset().unwrap();
        next.push(m.feed(&prompts[s]));
    }
    let items: Vec<(usize, u32)> = next.iter().enumerate().map(|(s, &t)| (s, t)).collect();
    let mut rows = vec![0.0f32; 2 * vocab];
    m.decode_batch(&items, &mut rows).unwrap();
    for (s, &(_, t)) in items.iter().enumerate() {
        m.select(s).unwrap();
        assert_eq!(m.cache_len(), prompts[s].len() + 1);
        let len = m.cache_len();
        m.rewind(len - 1).unwrap();
        m.feed(&[t]);
        let want = m.read_logits();
        let same = rows[s * vocab..(s + 1) * vocab].iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("BELOW seq {s}: bit-equal {same} (fallback {})", m.fallback_steps);
        assert!(same || m.fallback_steps > 0, "single-path row differs without a fallback step");
    }
}

fn batched_vs_single(int8_prompt: bool) {
    batched_vs_single_with(int8_prompt, false, 0);
}

/// `n == 0`: the four prompts as they are.
fn batched_vs_single_with(int8_prompt: bool, rows_option: bool, n: usize) {
    let Some((server, base)) = open() else { return };
    let prompts = if n == 0 { base } else { prompts_for(&base, n) };
    batched_vs_single_on(server, prompts, int8_prompt, rows_option);
}

/// The rows option after prompt passes with int8 activations (the batched step must still
/// write and read f16 input).
#[test]
fn batched_decode_rows_option_after_int8_prompts() {
    batched_vs_single_with(true, true, 4);
}

/// The rows option at context 4096 with rows near positions 100, 1500 and 3000 in ONE batch:
/// positions past 1024 and several attention jobs per workgroup (88 workgroups per row).
#[test]
fn batched_decode_rows_option_long_context() {
    let Some((server, base)) = open_ctx(4096) else { return };
    let all: Vec<u32> = base.concat();
    let prompts: Vec<Vec<u32>> = [100usize, 1500, 3000, 37].iter().map(|&n| all.iter().cycle().take(n).copied().collect()).collect();
    batched_vs_single_on(server, prompts, false, true);
}

fn batched_vs_single_on(server: ModelServer, prompts: Vec<Vec<u32>>, int8_prompt: bool, rows_option: bool) {
    batched_vs_single_opts(server, prompts, int8_prompt, rows_option, false);
}

/// The fused option (`multi_fused`: up to 4 rows in ONE single-launch step) with 4, 3, 2 and
/// 1 rows (padding rows must not be stored anywhere).
#[test]
fn batched_decode_fused_matches_single_sequences() {
    for n in [4, 3, 2, 1] {
        let Some((server, base)) = open() else { return };
        let prompts = prompts_for(&base, n);
        batched_vs_single_opts(server, prompts, false, false, true);
    }
}

/// The fused option after prompt passes with int8 activations.
#[test]
fn batched_decode_fused_after_int8_prompts() {
    let Some((server, base)) = open() else { return };
    let prompts = prompts_for(&base, 4);
    batched_vs_single_opts(server, prompts, true, false, true);
}

/// Forced cancels of the fused step: one cancel is relaunched (same tokens, `cancelled`
/// moves, nothing falls back); cancels past `step_retries` fall back to the batched kernels
/// (`fallback` moves). Each step advances every sequence by exactly one token.
#[test]
fn batched_fused_forced_cancels_relaunch_then_fall_back() {
    let Some((mut server, base)) = open() else { return };
    let prompts = prompts_for(&base, 3);
    let m = server.quant_mut().unwrap();
    m.multi_fused = true;
    m.step_retries = 2;
    m.set_sequences(prompts.len()).unwrap();
    let vocab = m.config().vocab;
    let run = |m: &mut iara_serve::QuantModel, cancels: &[u32]| -> Vec<Vec<u32>> {
        let mut next = Vec::new();
        for (s, p) in prompts.iter().enumerate() {
            m.select(s).unwrap();
            m.reset().unwrap();
            next.push(m.feed(p));
        }
        let mut out: Vec<Vec<u32>> = next.iter().map(|&t| vec![t]).collect();
        let mut rows = vec![0.0f32; prompts.len() * vocab];
        for &c in cancels {
            m.force_cancels = c;
            let items: Vec<(usize, u32)> = next.iter().enumerate().map(|(s, &t)| (s, t)).collect();
            let before: Vec<usize> = (0..prompts.len()).map(|s| m.seq_len(s)).collect();
            m.decode_batch(&items, &mut rows).unwrap();
            for s in 0..prompts.len() {
                assert_eq!(m.seq_len(s), before[s] + 1, "sequence {s} did not advance by exactly one token");
            }
            assert_eq!(m.force_cancels, 0, "not every forced cancel was used");
            for (s, t) in next.iter_mut().enumerate() {
                *t = argmax(&rows[s * vocab..(s + 1) * vocab]) as u32;
                out[s].push(*t);
            }
        }
        out
    };
    let plain = run(m, &[0; 6]);
    let (c0, f0) = (m.cancelled_steps, m.fallback_steps);
    // Step 1: one cancel, relaunched. Step 3: three cancels = 1 + step_retries, falls back.
    let forced = run(m, &[0, 1, 0, 3, 0, 0]);
    let (dc, df) = (m.cancelled_steps - c0, m.fallback_steps - f0);
    println!("FORCED cancelled +{dc} fallback +{df}; tokens equal: {}", plain == forced);
    assert!(dc >= 4 && df >= 1, "forced cancels not counted (cancelled +{dc}, fallback +{df})");
    assert_eq!(plain, forced, "a relaunch or a fallback changed the greedy tokens");
}

/// The fused option at context 4096 with rows near positions 100, 1500, 3000 and 37.
#[test]
fn batched_decode_fused_long_context() {
    let Some((server, base)) = open_ctx(4096) else { return };
    let all: Vec<u32> = base.concat();
    let prompts: Vec<Vec<u32>> = [100usize, 1500, 3000, 37].iter().map(|&n| all.iter().cycle().take(n).copied().collect()).collect();
    batched_vs_single_opts(server, prompts, false, true, true);
}

/// Free-running greedy decode of 4 sequences for 64 tokens with the fused option against each
/// decoded alone on the single path: tokens equal; the steps that ran fused are counted.
#[test]
fn batched_fused_tokens_equal_single_path() {
    let Some((mut server, base)) = open() else { return };
    let prompts = prompts_for(&base, 4);
    let m = server.quant_mut().unwrap();
    m.step_retries = 3;
    m.multi_fused = true;
    m.set_sequences(prompts.len()).unwrap();
    let vocab = m.config().vocab;
    let steps = 64;
    let mut single = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        m.select(s).unwrap();
        m.reset().unwrap();
        let mut t = m.feed(p);
        let mut v = vec![t];
        for _ in 0..steps {
            t = m.feed(&[t]);
            v.push(t);
        }
        single.push(v);
    }
    let mut next = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        m.select(s).unwrap();
        m.reset().unwrap();
        next.push(m.feed(p));
    }
    let mut batched: Vec<Vec<u32>> = next.iter().map(|&t| vec![t]).collect();
    let mut rows = vec![0.0f32; prompts.len() * vocab];
    let (fb0, c0) = (m.fallback_steps, m.cancelled_steps);
    iara_hip::reset_launch_count();
    for _ in 0..steps {
        let items: Vec<(usize, u32)> = next.iter().enumerate().map(|(s, &t)| (s, t)).collect();
        m.decode_batch(&items, &mut rows).unwrap();
        for (s, t) in next.iter_mut().enumerate() {
            *t = argmax(&rows[s * vocab..(s + 1) * vocab]) as u32;
            batched[s].push(*t);
        }
    }
    let launches = iara_hip::launch_count();
    let mut equal = 0;
    for s in 0..prompts.len() {
        let same = batched[s].iter().zip(&single[s]).take_while(|(a, b)| a == b).count();
        println!("FUSED-EQUAL seq {s}: {same} of {} tokens equal to the single path", steps + 1);
        equal += (same == steps + 1) as usize;
    }
    println!("FUSED-EQUAL total {equal} of {} sequences; {launches} launches for {steps} steps; cancelled {} fallback {} (fallbacks in the batched loop: {})",
             prompts.len(), m.cancelled_steps, m.fallback_steps, m.fallback_steps - fb0);
    assert_eq!(equal, prompts.len(), "a sequence of the fused option left the single path's tokens");
    // One launch per step plus one per relaunch, unless a step fell back to the batched kernels.
    if m.fallback_steps == fb0 {
        assert_eq!(launches, steps as u64 + (m.cancelled_steps - c0), "the fused step did not run as one launch per step");
    }
}

fn batched_vs_single_opts(mut server: ModelServer, prompts: Vec<Vec<u32>>, int8_prompt: bool, rows_option: bool, fused: bool) {
    let m = server.quant_mut().unwrap();
    m.multi_fused = fused;
    m.multi_attn_rows = rows_option;
    m.int8_prompt = int8_prompt;
    m.step_retries = 3;
    m.set_sequences(prompts.len()).unwrap();
    let vocab = m.config().vocab;
    // Each sequence reads its prompt; the next token is its greedy pick.
    let mut next = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        m.select(s).unwrap();
        m.reset().unwrap();
        next.push(m.feed(p));
    }
    for round in 0..6 {
        let items: Vec<(usize, u32)> = next.iter().enumerate().map(|(s, &t)| (s, t)).collect();
        let mut rows = vec![0.0f32; items.len() * vocab];
        // The fused step uses the attention variant and workgroups of its longest row; a row
        // at a position with the same variant and workgroups gets the bits of its own single
        // step, unless one of the two steps fell back to the separate kernels.
        let top = items.iter().map(|&(s, _)| m.seq_len(s)).max().unwrap();
        let (top_long, top_groups) = (m.long_at(top), m.step_groups_at(top));
        let fb = m.fallback_steps;
        m.decode_batch(&items, &mut rows).unwrap();
        let fused_ran = fused && items.len() <= iara_serve::qmodel::VERIFY_TOKENS && top_groups > 0 && m.fallback_steps == fb;
        for (s, p) in prompts.iter().enumerate() {
            assert_eq!(m.seq_len(s), p.len() + round + 1);
        }
        // Reference: the same tokens fed to a fresh copy of each sequence, one at a time.
        let mut new_next = Vec::new();
        for (s, &(_, t)) in items.iter().enumerate() {
            let row = &rows[s * vocab..(s + 1) * vocab];
            let (want, by, pos, ref_fb) = {
                m.select(s).unwrap();
                let len = m.cache_len();
                m.rewind(len - 1).unwrap();
                let fb = m.fallback_steps;
                m.feed(&[t]);
                (m.read_logits(), "step", len - 1, m.fallback_steps != fb)
            };
            let (mx, mean) = diff(row, &want);
            let exact = fused_ran && !ref_fb && m.long_at(pos) == top_long && m.step_groups_at(pos) == top_groups;
            let bits = row.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("round {round} seq {s}: batched vs {by}: max {mx:.4} mean {mean:.5} argmax {} / {}{}", argmax(row), argmax(&want),
                     if exact { format!(" BITS {bits}") } else { String::new() });
            if exact {
                assert!(bits, "fused row on its own step's variant and workgroups is not bit-equal");
            }
            assert!(mx < 0.5 && mean < 0.1, "batched decode differs from the single sequence");
            assert_eq!(argmax(row), argmax(&want), "greedy pick differs");
            new_next.push(argmax(&want) as u32);
        }
        next = new_next;
    }
}

/// `seq_cp` gives a sequence that continues exactly like its source.
#[test]
fn sequence_copy_continues_identically() {
    let Some((mut server, prompts)) = open() else { return };
    let m = server.quant_mut().unwrap();
    // A cancelled single-launch step that falls back changes the last bits:
    // relaunch it, and print the counts next to the verdict.
    m.step_retries = 3;
    m.set_sequences(2).unwrap();
    m.select(0).unwrap();
    m.reset().unwrap();
    let t = m.feed(&prompts[1]);
    m.seq_cp(0, 1, prompts[1].len()).unwrap();
    assert_eq!(m.seq_len(1), prompts[1].len());
    m.feed(&[t]);
    let a = m.read_logits();
    m.select(1).unwrap();
    m.feed(&[t]);
    let b = m.read_logits();
    assert_eq!(a, b, "copied sequence differs (CANCELS cancelled={} fallback={})", m.cancelled_steps, m.fallback_steps);
    // seq_rm then the same token again: same logits as before.
    m.seq_rm(1, prompts[1].len()).unwrap();
    assert_eq!(m.seq_len(1), prompts[1].len());
    m.select(1).unwrap();
    m.feed(&[t]);
    assert_eq!(m.read_logits(), b);
    println!("seq_cp / seq_rm: bit-identical; CANCELS cancelled={} fallback={}", m.cancelled_steps, m.fallback_steps);
}

/// A session saved to a file and loaded back gives bit-identical logits; a wrong
/// fingerprint and a damaged file are refused before the cache is touched.
#[test]
fn session_save_load_is_exact() {
    let Some((mut server, prompts)) = open() else { return };
    let dir = std::env::var("IARA_SCRATCH").expect("IARA_SCRATCH: a folder for the session file");
    let path = Path::new(&dir).join("parity-session.kv");
    let m = server.quant_mut().unwrap();
    m.step_retries = 3;
    let fp = model_fingerprint(m.config(), &[b"test"]);
    m.reset().unwrap();
    let mut toks = prompts[2].clone();
    let t = m.feed(&toks);
    toks.push(t);
    let t2 = m.feed(&[t]);
    let before = m.read_logits();
    let bytes = m.save_session(&path, &toks, fp).unwrap();
    println!("session: {} tokens, {bytes} bytes", toks.len());
    m.reset().unwrap();
    m.feed(&prompts[0]);
    assert!(m.load_session(&path, fp ^ 1).unwrap_err().contains("fingerprint"));
    let got = m.load_session(&path, fp).unwrap();
    assert_eq!(got, toks);
    assert_eq!(m.cache_len(), toks.len());
    let t2b = m.refeed_last(*toks.last().unwrap());
    let after = m.read_logits();
    assert_eq!(t2, t2b);
    assert_eq!(before, after, "logits after load differ (CANCELS cancelled={} fallback={})", m.cancelled_steps, m.fallback_steps);
    let mut raw = std::fs::read(&path).unwrap();
    raw[60] ^= 0x40;
    std::fs::write(&path, &raw).unwrap();
    assert!(m.load_session(&path, fp).unwrap_err().contains("checksum"));
    assert_eq!(m.cache_len(), toks.len(), "a refused file leaves the cache alone");
    let _ = std::fs::remove_file(&path);
    println!("session save/load: bit-identical, refusals ok; CANCELS cancelled={} fallback={}", m.cancelled_steps, m.fallback_steps);
}

/// Context shift by recomputation equals a fresh run of the shortened text.
#[test]
fn context_shift_equals_fresh_run() {
    let Some((mut server, _)) = open() else { return };
    let text = "One two three four five six seven eight nine ten. ".repeat(60);
    let ids = server.tokenizer().encode(&text);
    let m = server.quant_mut().unwrap();
    let n = 900.min(ids.len());
    m.reset().unwrap();
    m.feed(&ids[..n]);
    let (keep, discard) = shift_plan(n, 32, 0).unwrap();
    let shifted = shifted_tokens(&ids[..n], keep, discard);
    m.rewind(keep).unwrap();
    m.feed(&shifted[keep..]);
    let a = m.read_logits();
    m.reset().unwrap();
    m.feed(&shifted);
    let b = m.read_logits();
    let (mx, mean) = diff(&a, &b);
    println!("context shift keep {keep} discard {discard}: vs fresh max {mx:.5} mean {mean:.6}");
    assert!(mx < 0.5 && mean < 0.1);
    assert_eq!(argmax(&a), argmax(&b));
}
