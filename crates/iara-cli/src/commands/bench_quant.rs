//! `iara bench` for the quantised engine: decode and prompt speed, VRAM.
//!
//! Same protocol as `llama-bench`: every repetition starts from an empty cache;
//! "prompt" processes `--seq-len` tokens in batches, "decode" feeds one token at a
//! time for `--n-tokens` steps and reads one scalar back per step.

use std::path::Path;
use std::time::Instant;

use crate::args::BenchArgs;

fn mean_sd(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64;
    (m, var.sqrt())
}

/// User + system CPU seconds consumed by this process.
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let after = stat.rsplit(") ").next().unwrap_or("");
    let f: Vec<&str> = after.split(' ').collect();
    let ticks = |i: usize| f.get(i).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    (ticks(11) + ticks(12)) / 100.0
}

/// Greedy generation from `--prompt`, without and with prompt lookup.
fn lookup_speed(model: &mut iara_serve::QuantModel, ids: &[u32], args: &BenchArgs) -> Result<String, String> {
    use iara_serve::generate::{GenerateConfig, generate_lookup};
    let config = GenerateConfig { max_tokens: args.n_tokens, temperature: 0.0, ..Default::default() };
    let (mut plain, mut fast, mut stats, mut same) = (Vec::new(), Vec::new(), Default::default(), true);
    for step in 0..args.warmup_steps + args.bench_steps {
        // Width 1 never guesses: plain greedy decoding through the same loop.
        let mut run = |width: usize| -> Result<(Vec<u32>, f64), String> {
            model.reset()?;
            let mut first = None;
            let (out, s) = generate_lookup(model, ids.to_vec(), &config, width, |_| {
                first.get_or_insert_with(Instant::now);
                true
            });
            stats = s;
            let seconds = first.map_or(f64::INFINITY, |t| t.elapsed().as_secs_f64());
            Ok((out, (args.n_tokens - 1) as f64 / seconds))
        };
        let (a, p) = run(1)?;
        let (b, f) = run(iara_serve::qmodel::VERIFY_TOKENS)?;
        same &= a == b;
        if step >= args.warmup_steps {
            plain.push(p);
            fast.push(f);
        }
    }
    let ((p, ps), (f, fs)) = (mean_sd(&plain), mean_sd(&fast));
    Ok(format!(
        "from --prompt             plain {p:.2} +- {ps:.2}, prompt lookup {f:.2} +- {fs:.2} tok/s ({:.2}x), same tokens: {same}\n\
         \x20                         {} guesses accepted of {} ({:.0} %), {} plain + {} verifying steps",
        f / p, stats.accepted, stats.guessed, stats.accepted as f64 / stats.guessed.max(1) as f64 * 100.0,
        stats.plain_steps, stats.verify_steps,
    ))
}

/// The decode steps whose single launch was cancelled (its workgroups were not
/// all resident within the handshake) and redone with separate kernels: their
/// time is inside the decode tok/s above, so it is shown next to it.
fn cancelled_line(cancelled: u64, steps: u64, step_groups: usize) -> String {
    if step_groups == 0 {
        return "single-launch step       off (separate kernels)".to_string();
    }
    let pct = cancelled as f64 / steps.max(1) as f64 * 100.0;
    format!("single-launch cancelled  {cancelled:9} of {steps} decode steps ({pct:.1} %, redone with separate kernels)")
}

/// Run the benchmark and print a short report.
/// Index of the first largest value.
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// `--seqs`: aggregate greedy decode speed of `decode_batch` with `n` sequences (logits of every
/// row read to the host and argmax there, as the token server does) against the single-sequence
/// path, with its argmax on the device and with its logits read to the host. Every sequence
/// starts from its own `prompt` variant; sequence 0's prompt is `prompt` itself, so its tokens
/// are compared with those of the single-sequence path.
fn seqs_speed(model: &mut iara_serve::QuantModel, prompt: &[u32], args: &BenchArgs) -> Result<(), String> {
    let vocab = model.config().vocab;
    let most = *args.seqs.iter().max().ok_or("--seqs is empty")?;
    model.set_sequences(most)?;
    model.select(0)?;
    let n_tok = args.n_tokens;
    let mut row = vec![0.0f32; vocab];
    let (mut device, mut host) = (Vec::new(), Vec::new());
    let mut single_tokens = Vec::new();
    for step in 0..args.warmup_steps + args.bench_steps {
        model.seq_rm(0, 0)?;
        let mut tok = model.feed(prompt);
        let t = Instant::now();
        for _ in 0..n_tok {
            tok = model.feed(&[tok]);
        }
        let d = n_tok as f64 / t.elapsed().as_secs_f64();
        model.seq_rm(0, 0)?;
        model.feed(prompt);
        model.read_logits_into(&mut row)?;
        let mut tok = argmax(&row);
        let mut toks = vec![tok];
        let t = Instant::now();
        for _ in 0..n_tok {
            model.feed(&[tok]);
            model.read_logits_into(&mut row)?;
            tok = argmax(&row);
            toks.push(tok);
        }
        let h = n_tok as f64 / t.elapsed().as_secs_f64();
        if step >= args.warmup_steps {
            device.push(d);
            host.push(h);
        }
        single_tokens = toks;
    }
    let ((d, ds), (h, hs)) = (mean_sd(&device), mean_sd(&host));
    println!("seqs single path, argmax on device      {d:9.2} +- {ds:5.2} tok/s");
    println!("seqs single path, logits to host        {h:9.2} +- {hs:5.2} tok/s");
    // A cancelled single-launch step waits for the handshake, then reruns on separate kernels.
    println!("seqs single path CANCELS cancelled={} fallback={} (step_retries {})", model.cancelled_steps, model.fallback_steps, model.step_retries);
    let mut rows = vec![0.0f32; most * vocab];
    for &n in &args.seqs {
        let mut agg = Vec::new();
        let mut launches = 0;
        let mut same = 0;
        for step in 0..args.warmup_steps + args.bench_steps {
            let mut toks: Vec<u32> = Vec::with_capacity(n);
            for s in 0..n {
                model.seq_rm(s, 0)?;
                model.select(s)?;
                let mut p = prompt.to_vec();
                p[0] = ((p[0] as usize + s * 7919) % vocab) as u32;
                model.feed(&p);
                model.read_logits_into(&mut row)?;
                toks.push(argmax(&row));
            }
            model.select(0)?;
            let mut seq0 = vec![toks[0]];
            let mut items: Vec<(usize, u32)> = toks.iter().enumerate().map(|(s, &t)| (s, t)).collect();
            iara_hip::reset_launch_count();
            let t = Instant::now();
            for _ in 0..n_tok {
                model.decode_batch(&items, &mut rows[..n * vocab])?;
                for (s, it) in items.iter_mut().enumerate() {
                    it.1 = argmax(&rows[s * vocab..(s + 1) * vocab]);
                }
                seq0.push(items[0].1);
            }
            let secs = t.elapsed().as_secs_f64();
            launches = iara_hip::launch_count() / n_tok as u64;
            if step >= args.warmup_steps {
                agg.push((n * n_tok) as f64 / secs);
            }
            same = seq0.iter().zip(&single_tokens).take_while(|(a, b)| a == b).count();
        }
        if args.kernel_times {
            kernel_times(model, n, &mut rows, vocab)?;
        }
        let (m, sd) = mean_sd(&agg);
        println!(
            "seqs decode_batch n={n:<2} aggregate {m:9.2} +- {sd:5.2} tok/s ({:.2}x the single path to host), {launches} launches/step, sequence 0 equal to the single path for {same} of {} tokens",
            m / h, n_tok + 1,
        );
    }
    Ok(())
}

/// `--kernel-times`: a few more `decode_batch` steps of `n` rows (after the timed ones, which
/// are not affected) with a sync after every launch, and per kernel tag: launches per step,
/// microseconds per launch, milliseconds per step. Each time includes one launch and one
/// sync (about 10-20 us of host overhead per launch): a ranking, not a profile.
fn kernel_times(model: &mut iara_serve::QuantModel, n: usize, rows: &mut [f32], vocab: usize) -> Result<(), String> {
    let room = (0..n).map(|s| model.max_seq() - model.seq_len(s)).min().unwrap_or(0);
    let steps = 8.min(room);
    if steps == 0 {
        println!("seqs kernel-times n={n}: no room left in the cache, skipped");
        return Ok(());
    }
    let mut items: Vec<(usize, u32)> = (0..n).map(|s| (s, 0)).collect();
    for it in items.iter_mut() {
        it.1 = argmax(&rows[it.0 * vocab..(it.0 + 1) * vocab]);
    }
    model.profile = Some(Default::default());
    let t = Instant::now();
    let mut run = || -> Result<(), String> {
        for _ in 0..steps {
            model.decode_batch(&items, &mut rows[..n * vocab])?;
            for (s, it) in items.iter_mut().enumerate() {
                it.1 = argmax(&rows[s * vocab..(s + 1) * vocab]);
            }
        }
        Ok(())
    };
    let r = run();
    let wall = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
    // Off again whatever happened: the timer syncs after every launch.
    let prof = model.profile.take().unwrap_or_default();
    r?;
    let mut v: Vec<_> = prof.into_iter().collect();
    v.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let total: f64 = v.iter().map(|(_, (_, us))| us).sum::<f64>() / 1e3 / steps as f64;
    println!("seqs kernel-times n={n} steps={steps} synced step {wall:.2} ms, sum of kernels {total:.2} ms (sync after each launch)");
    for (tag, (count, us)) in v {
        println!(
            "seqs kernel-times n={n} {tag:<14} {:6.1} launches/step {:8.1} us/launch {:7.3} ms/step",
            count as f64 / steps as f64, us / count as f64, us / 1e3 / steps as f64,
        );
    }
    Ok(())
}

pub fn run(args: &BenchArgs) -> Result<(), String> {
    let format = args.format.as_deref().or(args.quantize.then_some("q4_0"));
    let context = (args.seq_len + args.n_tokens + 1).max(1024);
    let t0 = Instant::now();
    let mut server = iara_serve::ModelServer::open(Path::new(&args.model_path), format, context)?;
    println!("load: {:.2} s", t0.elapsed().as_secs_f64());
    let text_ids = server.tokenizer().encode(&args.prompt);
    let model = server.quant_mut().ok_or("not running on the quantised engine")?;
    let vocab = model.config().vocab as u64;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let prompt: Vec<u32> = (0..args.seq_len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 20) % vocab) as u32
        })
        .collect();

    let (mut pp, mut tg, mut cpu) = (Vec::new(), Vec::new(), Vec::new());
    let mut launches = 0;
    let (mut cancelled, mut decode_steps) = (0u64, 0u64);
    for step in 0..args.warmup_steps + args.bench_steps {
        let measured = step >= args.warmup_steps;
        model.reset()?;
        let t = Instant::now();
        model.feed(&prompt);
        let p = args.seq_len as f64 / t.elapsed().as_secs_f64();

        model.reset()?;
        let (c0, t) = (cpu_seconds(), Instant::now());
        iara_hip::reset_launch_count();
        let cancelled_before = model.cancelled_steps;
        let mut tok = text_ids.first().copied().unwrap_or(0);
        for _ in 0..args.n_tokens {
            tok = model.feed(&[tok]);
        }
        let s = t.elapsed().as_secs_f64();
        launches = iara_hip::launch_count() / args.n_tokens as u64;
        if measured {
            cancelled += model.cancelled_steps - cancelled_before;
            decode_steps += args.n_tokens as u64;
            pp.push(p);
            tg.push(args.n_tokens as f64 / s);
            cpu.push((cpu_seconds() - c0) / s * 100.0);
        }
    }
    let guided = (args.prompt != BenchArgs::DEFAULT_PROMPT).then(|| lookup_speed(model, &text_ids, args)).transpose()?;
    if !args.seqs.is_empty() {
        model.multi_attn_rows = args.multi_attn_rows;
        model.multi_single_below = args.multi_single_below;
        model.multi_fused = args.multi_fused;
        println!("seqs options: multi_attn_rows={} multi_fused={} multi_single_below={}", model.multi_attn_rows, model.multi_fused, model.multi_single_below);
        seqs_speed(model, &prompt, args)?;
    }
    let (w, s) = model.vram_bytes();
    let (free, total) = iara_hip::mem_info().map_err(|e| e.to_string())?;
    let show = |name: &str, v: &[f64], unit: &str| {
        let (m, sd) = mean_sd(v);
        println!("{name:<24} {m:9.2} +- {sd:5.2} {unit}");
    };
    show(&format!("prompt ({} tokens)", args.seq_len), &pp, "tok/s");
    show(&format!("decode ({} tokens)", args.n_tokens), &tg, "tok/s");
    show("host CPU while decoding", &cpu, "% of one core");
    if let Some(line) = guided {
        println!("{line}");
    }
    println!("kernel launches/token    {launches:9}");
    println!("{}", cancelled_line(cancelled, decode_steps, model.step_groups));
    println!("weight bytes/token       {:9.3} GB -> {:.0} GB/s", w as f64 / 1e9, w as f64 / 1e9 * mean_sd(&tg).0);
    println!(
        "VRAM                     model {:.2} GB + context {context} {:.2} GB; card in use {:.2} of {:.2} GB ({:.0} %)",
        w as f64 / 1e9, s as f64 / 1e9, (total - free) as f64 / 1e9, total as f64 / 1e9,
        (total - free) as f64 / total as f64 * 100.0,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::cancelled_line;

    /// The cancelled single-launch steps are printed with the decode timing.
    #[test]
    fn cancelled_steps_are_shown_in_the_timing_report() {
        let line = cancelled_line(3, 1280, 88);
        assert!(line.contains("cancelled") && line.contains(" 3 of 1280") && line.contains("0.2 %"), "{line}");
        assert!(cancelled_line(0, 1280, 88).contains(" 0 of 1280"));
        assert!(cancelled_line(0, 0, 0).contains("off"));
    }
}
