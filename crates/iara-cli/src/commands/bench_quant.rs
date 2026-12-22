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
