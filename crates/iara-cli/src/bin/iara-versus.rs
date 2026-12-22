//! `iara-versus`: the IARA side of the head-to-head benchmark against llama.cpp.
//!
//! Modes (the model is always a `.gguf` file, the first argument):
//! - `speed --pp 512,2048 --tg 128 --depth 0,3968 --reps 5`: prompt and decode speed,
//!   same protocol as `llama-bench` (empty cache per repetition; decode at a depth
//!   first fills the cache with that many tokens, untimed).
//! - `gen --ids F --n 128 --out P`: load time, host RAM, VRAM, time to first token,
//!   greedy decoding from the prompt ids in the first line of `F`; writes `P.ids`
//!   and `P.times` (milliseconds per generated token).
//! - `teacher --ids F --n 128 --out P`: feed the prompt (line 1 of `F`) and then the
//!   tokens of line 2 one by one; writes the logits before each of them to `P.logits`
//!   (f32, `n` rows of the vocabulary).
//! - `cmp A B --vocab V --n N --ref-ids F`: compare two logits files position by position.
//! - `prof --pp 512 --tg 64 [--skip-split 1]`: one prompt pass and one decode run for an external
//!   profiler, then the in-kernel stage profile and the per-kernel split profile.
//!
//! - `tune-groups --groups 48,64,88,112,128 --depth 0,512,1024,3968 --tg 48 --reps 3 --out F`:
//!   decode speed of the single-launch step for each workgroup count and attention variant
//!   (short / long) at each depth;
//!   writes the fastest per depth as a step table (`card <name>`, `from_pos groups short|long`).
//!
//! Engine options (every mode): `--step-groups N`, `--step-table F` (from tune-groups;
//! refused when measured on another card unless `--any-card 1`), `--generic-step 1`
//! (all-encodings step kernel instead of the specialised one), `--attn-gqa 1|2` (prompt
//! attention grouped by KV head: 1 = K/V tiles in LDS, 2 = scalar loads shared by the
//! group; `--attn-gqa-tiles N` query tiles per workgroup), `--long-context N` (position
//! from which the decode attention shares K/V reads between 4 query heads; default 1024).
//! `--step-retries N`: relaunch a cancelled single-launch step up to N times before the
//! separate kernels take the token (default 0). `teacher` also takes `--force-cancel-rows
//! a,b` (cancel the decode step of those rows on purpose) and prints `cancelled_steps`,
//! `fallback_steps` and the rows where each happened.
//! `--int8 1` (any mode but `cmp`): int8 activations in the batched prompt multiplies
//! (`QuantModel::int8_prompt`); default 0, the f16 path.
//! Every mode that loads the model also takes `--pack-cache DIR` (or the environment
//! variable `IARA_PACK_CACHE`): repacked matrices are cached in `DIR` and read back by
//! later loads of the same file. `pack_cache hit|miss|off` is printed after `load_s`.
//!
//! `--populate 1`: map each matrix's pages in one call before packing it
//! (`LoadOptions::populate`). `--load-phases 1`: also print where the load went:
//! `hip_init_s` (first HIP call, before the load clock, as llama.cpp's tool does),
//! `load_phase` marks, `load_stat` lines (pack/fill, upload wait, populate, modules),
//! `load_open_s` (GGUF header, tokenizer, config: the time before `load_with`), and
//! `first_token_ms` (first decode step after the load, kernels' first launch included).
//!
//! - `pack-bench [--populate 1] [--threads N] [--reps R] [--wave W]`: CPU only, no GPU: repack
//!   every matrix of the file as the loader does and print seconds per encoding and the hash
//!   of the packed bytes (equal hash = same bytes on the device).
//!
//! Every number goes to standard output as `key value` lines.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use iara_serve::qmodel::StepEntry;
use iara_serve::{LoadOptions, ModelServer, QuantModel};

/// Load options from the command line (`--pack-cache`), set once in `main`.
static LOAD_OPTIONS: OnceLock<LoadOptions> = OnceLock::new();

fn usage() -> ! {
    eprintln!("usage: iara-versus <model.gguf> speed|gen|teacher|prof|tune-groups [--pack-cache DIR] [options] [--int8 1]  |  iara-versus cmp <a> <b> --vocab V --n N --ref-ids F");
    std::process::exit(2)
}

/// Value of `--name`, if given.
fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn opt_usize(args: &[String], name: &str, default: usize) -> usize {
    opt(args, name).map_or(default, |v| v.parse().unwrap_or_else(|_| panic!("{name}: not a number: {v}")))
}

fn opt_list(args: &[String], name: &str, default: &str) -> Vec<usize> {
    opt(args, name).unwrap_or_else(|| default.to_string()).split(',').map(|v| v.parse().expect("number list")).collect()
}

fn mean_sd(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64;
    (m, var.sqrt())
}

/// `n` pseudo-random tokens; the same generator as `iara bench` and the llama.cpp side tool.
fn random_tokens(n: usize, vocab: u64) -> Vec<u32> {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 20) % vocab) as u32
        })
        .collect()
}

/// Token lines of an id file: whitespace-separated numbers, one sequence per line.
fn read_ids(path: &str) -> Vec<Vec<u32>> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .map(|l| l.split_whitespace().map(|t| t.parse().expect("token id")).collect())
        .collect()
}

fn status_mb(key: &str) -> f64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    text.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(0.0, |kb| kb / 1024.0)
}

fn vram_used_mb() -> f64 {
    let (free, total) = iara_hip::mem_info().expect("mem_info");
    (total - free) as f64 / 1048576.0
}

/// `--load-phases 1` given (set once in `main`).
static LOAD_PHASES: OnceLock<bool> = OnceLock::new();

/// Open the model and print load time, host memory and VRAM.
fn open(path: &str, context: usize) -> ModelServer {
    let phases = *LOAD_PHASES.get().unwrap_or(&false);
    // The first HIP call loads and starts the runtime; outside the load clock, as in
    // llama.cpp's measurement tool.
    let th = Instant::now();
    let before = vram_used_mb();
    if phases {
        println!("hip_init_s {:.3}", th.elapsed().as_secs_f64());
    }
    let t0 = Instant::now();
    let options = LOAD_OPTIONS.get_or_init(LoadOptions::default);
    let mut server = ModelServer::open_with(Path::new(path), None, context, options).unwrap_or_else(|e| {
        eprintln!("load failed: {e}");
        std::process::exit(3)
    });
    let load_s = t0.elapsed().as_secs_f64();
    println!("load_s {load_s:.3}");
    println!("pack_cache {}", server.pack_cache_status().as_str());
    if phases && let Some(m) = server.quant_mut() {
        for p in &m.load_phases {
            println!("load_phase {} {:.3} s rss_anon_mb {:.0} rss_file_mb {:.0}", p.name, p.seconds, p.rss_anon_mb, p.rss_file_mb);
        }
        let s = m.load_stats;
        // Everything the quantised load did not time: GGUF header, tokenizer, config.
        println!("load_open_s {:.3}", load_s - m.load_phases.last().map_or(0.0, |p| p.seconds));
        println!("load_stat gpu_context_s {:.3} modules {}", s.gpu_context_s, s.modules);
        println!("load_stat fill_s {:.3} upload_wait_s {:.3} populate_s {:.3} pieces {} bytes {}",
                 s.staging.fill_s, s.staging.wait_s, s.populate_s, s.staging.pieces, s.staging.bytes);
        // First decode step: the first launch of the step kernel pays its code-object setup.
        let t = Instant::now();
        m.feed(&[0]);
        println!("first_token_ms {:.2}", t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        m.feed(&[0]);
        println!("second_token_ms {:.2}", t.elapsed().as_secs_f64() * 1e3);
        m.reset().expect("reset");
    }
    println!("vram_before_mb {before:.0}");
    println!("vram_after_load_mb {:.0}", vram_used_mb());
    println!("rss_peak_after_load_mb {:.0}", status_mb("VmHWM:"));
    println!("rss_anon_after_load_mb {:.0}", status_mb("RssAnon:"));
    println!("context {context}");
    server
}

/// The quantised model, with the engine options of the command line applied.
fn model<'a>(server: &'a mut ModelServer, args: &[String]) -> &'a mut QuantModel {
    let m = server.quant_mut().expect("not running on the quantised engine");
    if let Some(g) = opt(args, "--step-groups") {
        m.step_groups = g.parse().expect("--step-groups");
    }
    if opt_usize(args, "--generic-step", 0) == 1 {
        m.use_generic_step(true);
    }
    if let Some(l) = opt(args, "--long-context") {
        m.long_context = l.parse().expect("--long-context N");
    }
    println!("long_context {}", m.long_context);
    m.int8_prompt = opt_usize(args, "--int8", 0) == 1;
    println!("int8_prompt {}", m.int8_prompt as u8);
    m.tuning.attn_gqa = iara_serve::AttnMode::from_index(opt_usize(args, "--attn-gqa", 0)).expect("--attn-gqa 0|1|2");
    m.tuning.attn_gqa_tiles = opt_usize(args, "--attn-gqa-tiles", 0);
    println!("attn_gqa {:?} tiles {}", m.tuning.attn_gqa, m.tuning.attn_gqa_tiles);
    if let Some(f) = opt(args, "--step-table") {
        let text = std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("{f}: {e}"));
        let (card, table) = iara_serve::qmodel::parse_step_table(&text).unwrap_or_else(|e| panic!("{f}: {e}"));
        let here = card_name();
        if card.as_deref() != Some(here.as_str()) && opt_usize(args, "--any-card", 0) != 1 {
            eprintln!("{f} was measured on {card:?}, this card is {here:?}: refused (--any-card 1 to force)");
            std::process::exit(4);
        }
        m.set_step_table(&table).expect("step table");
        println!("step_table {table:?}");
    }
    m.step_retries = opt_usize(args, "--step-retries", 0) as u32;
    println!("step_kernel {}", m.step_kernel_name());
    println!("step_groups {}", m.step_groups);
    println!("step_retries {}", m.step_retries);
    m
}

/// Name of GPU 0 as HIP reports it.
fn card_name() -> String {
    iara_hip::device::device_info(0).map(|i| i.name).unwrap_or_default()
}

/// Fastest (workgroup count, attention variant) of the single-launch step per depth,
/// written as a step table. Both variants are measured at every depth: the default rule
/// switches to the long variant (up to 4 query heads share each K/V read) only at 1024;
/// with 7 query heads per KV head (Qwen2.5-0.5B) the short one reads the cache 7 times.
fn tune_groups(path: &str, args: &[String]) {
    let groups = opt_list(args, "--groups", "48,64,80,88,96,112,128");
    let depths = opt_list(args, "--depth", "0,256,512,1024,2048,3968");
    let tg = opt_usize(args, "--tg", 48);
    let reps = opt_usize(args, "--reps", 3);
    let out = opt(args, "--out").expect("--out");
    let context = depths.iter().max().unwrap_or(&0) + tg + 2;
    let mut server = open(path, context);
    let m = model(&mut server, args);
    let vocab = m.config().vocab as u64;
    let mut table: Vec<StepEntry> = Vec::new();
    for &d in &depths {
        m.step_groups = 88;
        m.set_step_table(&[]).unwrap();
        m.reset().expect("reset");
        let fill = random_tokens(d.max(1), vocab);
        let first = if d > 0 { m.feed(&fill) } else { 0 };
        let mut best = (StepEntry { from: d, groups: 0, long: None }, 0.0f64);
        for long in [false, true] {
            for &g in &groups {
                let e = StepEntry { from: 0, groups: g, long: Some(long) };
                m.set_step_table(&[e]).unwrap();
                let cancelled = m.cancelled_steps;
                let mut v = Vec::new();
                for r in 0..reps + 1 {
                    m.rewind(d).expect("rewind");
                    let t = Instant::now();
                    let mut tok = first;
                    for _ in 0..tg {
                        tok = m.feed(&[tok]);
                    }
                    if r > 0 {
                        v.push(tg as f64 / t.elapsed().as_secs_f64());
                    }
                }
                let (a, sd) = mean_sd(&v);
                let fell_back = m.cancelled_steps - cancelled;
                let variant = if long { "long" } else { "short" };
                println!("tune depth {d} {variant} groups {g} tok/s {a:.2} sd {sd:.2} cancelled {fell_back}");
                // A count the card cannot host falls back to separate kernels: not a candidate.
                if fell_back == 0 && a > best.1 {
                    best = (StepEntry { from: d, ..e }, a);
                }
            }
        }
        println!("best depth {d} groups {} long {:?} tok/s {:.2}", best.0.groups, best.0.long, best.1);
        if best.0.groups > 0 {
            table.push(best.0);
        }
    }
    // Rows start where they were measured; the first starts at 0; equal neighbours merge.
    if let Some(f) = table.first_mut() {
        f.from = 0;
    }
    table.dedup_by(|b, a| a.groups == b.groups && a.long == b.long);
    let mut text = format!("# iara-versus tune-groups on {path}, tg {tg}, reps {reps}\ncard {}\n", card_name());
    for e in &table {
        text += &format!("{} {} {}\n", e.from, e.groups, if e.long == Some(true) { "long" } else { "short" });
    }
    std::fs::write(&out, text).unwrap_or_else(|e| panic!("{out}: {e}"));
    println!("table_written {out} {table:?}");
}

fn speed(path: &str, args: &[String]) {
    let pps = opt_list(args, "--pp", "512,2048");
    let tg = opt_usize(args, "--tg", 128);
    let depths = opt_list(args, "--depth", "0,3968");
    let reps = opt_usize(args, "--reps", 5);
    let context = pps.iter().copied().max().unwrap_or(0).max(depths.iter().max().unwrap_or(&0) + tg) + 1;
    let mut server = open(path, context);
    let m = model(&mut server, args);
    let vocab = m.config().vocab as u64;
    for &pp in &pps {
        let prompt = random_tokens(pp, vocab);
        let mut v = Vec::new();
        for r in 0..reps + 1 {
            m.reset().expect("reset");
            let t = Instant::now();
            m.feed(&prompt);
            let s = t.elapsed().as_secs_f64();
            if r > 0 {
                v.push(pp as f64 / s);
            }
        }
        let (a, b) = mean_sd(&v);
        println!("pp{pp} {a:.2} {b:.2} tok/s  reps {v:.1?}");
    }
    for &d in &depths {
        let fill = random_tokens(d.max(1), vocab);
        let mut v = Vec::new();
        for r in 0..reps + 1 {
            m.reset().expect("reset");
            if d > 0 {
                m.feed(&fill);
            }
            let t = Instant::now();
            let mut tok = 0u32;
            for _ in 0..tg {
                tok = m.feed(&[tok]);
            }
            let s = t.elapsed().as_secs_f64();
            if r > 0 {
                v.push(tg as f64 / s);
            }
        }
        let (a, b) = mean_sd(&v);
        println!("tg{tg}@d{d} {a:.2} {b:.2} tok/s  reps {v:.1?}  cancelled_steps {}", m.cancelled_steps);
    }
    println!("vram_end_mb {:.0}", vram_used_mb());
    println!("rss_peak_end_mb {:.0}", status_mb("VmHWM:"));
}

fn generate(path: &str, args: &[String]) {
    let ids = read_ids(&opt(args, "--ids").expect("--ids"));
    let n = opt_usize(args, "--n", 128);
    let out = opt(args, "--out").expect("--out");
    let ttft_len = opt_usize(args, "--ttft-len", 512);
    let prompt = ids[0].clone();
    let context = (prompt.len() + n + 1).max(ttft_len + 1);
    let mut server = open(path, context);
    if let Some(text) = opt(args, "--text") {
        let mine = server.tokenizer().encode(&std::fs::read_to_string(&text).expect("text file"));
        println!("tokenizer_same_ids {}", mine == prompt);
        if mine != prompt {
            println!("tokenizer_iara {mine:?}");
        }
    }
    let m = model(&mut server, args);
    // Time to first token on a prompt of `ttft_len` tokens: prompt pass plus the first token on the host.
    let long = random_tokens(ttft_len, m.config().vocab as u64);
    let mut ttft = Vec::new();
    for r in 0..6 {
        m.reset().expect("reset");
        let t = Instant::now();
        let _ = m.feed(&long);
        if r > 0 {
            ttft.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let (a, b) = mean_sd(&ttft);
    println!("ttft{ttft_len}_ms {a:.2} {b:.2}");
    // Greedy decoding from the shared prompt.
    m.reset().expect("reset");
    let t = Instant::now();
    let mut tok = m.feed(&prompt);
    println!("ttft_prompt{}_ms {:.2}", prompt.len(), t.elapsed().as_secs_f64() * 1e3);
    let mut out_ids = vec![tok];
    let mut times = Vec::new();
    while out_ids.len() < n {
        let t = Instant::now();
        tok = m.feed(&[tok]);
        times.push(t.elapsed().as_secs_f64() * 1e3);
        out_ids.push(tok);
    }
    let join = |v: &[u32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
    std::fs::write(format!("{out}.ids"), format!("{}\n{}\n", join(&prompt), join(&out_ids))).expect("write ids");
    std::fs::write(format!("{out}.times"), times.iter().map(|x| format!("{x:.4}\n")).collect::<String>()).expect("write times");
    let window = |s: &[f64]| s.len() as f64 / (s.iter().sum::<f64>() / 1e3);
    let w = times.len().min(128);
    println!("gen_tokens {}", out_ids.len());
    println!("gen_toks_all {:.2}", window(&times));
    println!("gen_toks_first{w} {:.2}", window(&times[..w]));
    println!("gen_toks_last{w} {:.2}", window(&times[times.len() - w..]));
    println!("cancelled_steps {}", m.cancelled_steps);
    println!("fallback_steps {}", m.fallback_steps);
    println!("text {:?}", server.tokenizer().decode(&out_ids));
    println!("vram_end_mb {:.0}", vram_used_mb());
    println!("rss_peak_end_mb {:.0}", status_mb("VmHWM:"));
}

fn teacher(path: &str, args: &[String]) {
    let ids = read_ids(&opt(args, "--ids").expect("--ids"));
    let n = opt_usize(args, "--n", 128);
    let out = opt(args, "--out").expect("--out");
    let (prompt, forced) = (&ids[0], &ids[1]);
    let mut server = open(path, prompt.len() + n + 1);
    let m = model(&mut server, args);
    // Rows whose decode step is cancelled on purpose (row j > 0 comes from the step of
    // forced token j - 1): reproduces a handshake failure at a known place.
    let force: Vec<usize> = opt(args, "--force-cancel-rows")
        .map(|v| v.split(',').map(|x| x.parse().expect("--force-cancel-rows a,b,..")).collect())
        .unwrap_or_default();
    m.reset().expect("reset");
    let mut bytes = Vec::new();
    let (mut cancelled_rows, mut fallback_rows) = (Vec::new(), Vec::new());
    m.feed(prompt);
    for j in 0..n {
        bytes.extend(m.read_logits().iter().flat_map(|x| x.to_le_bytes()));
        if j + 1 < n {
            let (c, f) = (m.cancelled_steps, m.fallback_steps);
            m.force_cancels = force.contains(&(j + 1)) as u32;
            m.feed(&[forced[j]]);
            if m.cancelled_steps > c { cancelled_rows.push(j + 1); }
            if m.fallback_steps > f { fallback_rows.push(j + 1); }
        }
    }
    std::fs::write(format!("{out}.logits"), bytes).expect("write logits");
    println!("teacher_rows {n}");
    println!("cancelled_steps {}", m.cancelled_steps);
    println!("fallback_steps {}", m.fallback_steps);
    println!("cancelled_rows {cancelled_rows:?}");
    println!("fallback_rows {fallback_rows:?}");
}

/// Compare two logits files row by row. The reference (`a`) chose the tokens of
/// line 2 of `--ref-ids` when it was decoding greedily.
fn cmp(args: &[String]) {
    let (a, b) = (&args[1], &args[2]);
    let vocab = opt_usize(args, "--vocab", 0);
    let n = opt_usize(args, "--n", 128);
    let read = |p: &str| -> Vec<f32> {
        let raw = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let (la, lb) = (read(a), read(b));
    let va = if vocab > 0 { vocab } else { la.len() / n };
    let vb = lb.len() / n;
    assert!(va <= vb, "vocabulary sizes differ: {va} vs {vb}");
    let argmax = |r: &[f32]| r.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let lse = |r: &[f32]| {
        let mx = r.iter().cloned().fold(f32::MIN, f32::max) as f64;
        mx + r.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln()
    };
    let (mut agree, mut kls, mut maxd) = (0, Vec::new(), Vec::new());
    let mut first_diff = None;
    println!("pos\ttop_a\ttop_b\tmargin_a\tgap_b(a-b)\tmax_abs\tmean_abs\tkl_a_b");
    for j in 0..n {
        let ra = &la[j * va..(j + 1) * va];
        let rb = &lb[j * vb..j * vb + va];
        let (ta, tb) = (argmax(ra), argmax(rb));
        let second = ra.iter().enumerate().filter(|(i, _)| *i != ta).fold(f32::MIN, |m, (_, &x)| m.max(x));
        let (za, zb) = (lse(ra), lse(rb));
        let mut kl = 0.0;
        let (mut mx, mut sum) = (0.0f64, 0.0f64);
        for i in 0..va {
            let (x, y) = (ra[i] as f64, rb[i] as f64);
            let p = (x - za).exp();
            kl += p * ((x - za) - (y - zb));
            mx = mx.max((x - y).abs());
            sum += (x - y).abs();
        }
        agree += (ta == tb) as usize;
        if first_diff.is_none() && ra.iter().zip(rb).any(|(x, y)| x.to_bits() != y.to_bits()) {
            first_diff = Some(j);
        }
        kls.push(kl);
        maxd.push(mx);
        println!("{j}\t{ta}\t{tb}\t{:.4}\t{:.4}\t{mx:.4}\t{:.5}\t{kl:.3e}", ra[ta] - second, rb[ta] - rb[tb], sum / va as f64);
    }
    kls.sort_by(|x, y| x.partial_cmp(y).unwrap());
    maxd.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!("SUMMARY top1_agree {agree}/{n} kl_mean {:.3e} kl_median {:.3e} kl_max {:.3e} maxabs_median {:.4} maxabs_max {:.4}",
             kls.iter().sum::<f64>() / n as f64, kls[n / 2], kls[n - 1], maxd[n / 2], maxd[n - 1]);
    // First row whose bits differ (none = the two files hold the same rows to the bit).
    match first_diff {
        Some(j) => println!("SUMMARY first_bit_diff_row {j}"),
        None => println!("SUMMARY first_bit_diff_row none"),
    }
    if let Some(f) = opt(args, "--free-ids") {
        // First position where the free-running sequence of `b` left the reference sequence.
        let r = read_ids(&opt(args, "--ref-ids").expect("--ref-ids"));
        let fr = read_ids(&f);
        let k = r[1].iter().zip(&fr[1]).position(|(x, y)| x != y);
        match k {
            None => println!("SUMMARY free_run identical {} tokens", r[1].len().min(fr[1].len())),
            Some(k) => println!("SUMMARY free_run first_divergence {k} (ref token {} vs {})", r[1][k], fr[1][k]),
        }
    }
}

fn prof(path: &str, args: &[String]) {
    let pp = opt_usize(args, "--pp", 512);
    let tg = opt_usize(args, "--tg", 64);
    let mut server = open(path, pp + tg + 40);
    let m = model(&mut server, args);
    let prompt = random_tokens(pp, m.config().vocab as u64);
    // Pass 1: normal path (for rocprofv3 kernel traces).
    m.reset().expect("reset");
    let t = Instant::now();
    let mut tok = m.feed(&prompt);
    println!("prof_prompt_ms {:.2}", t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    for _ in 0..tg {
        tok = m.feed(&[tok]);
    }
    println!("prof_decode_toks {:.2}", tg as f64 / t.elapsed().as_secs_f64());
    // Pass 2: stage profile of the single-launch step, at the end of the prompt.
    let stages = m.stage_profile(tok, 16).expect("stage profile");
    let names = ["embed", "qkv", "attention", "out", "gate_up", "down", "head"];
    let total: f64 = stages.iter().sum();
    for (n, s) in names.iter().zip(stages) {
        println!("stage {n:<10} {s:9.1} us  {:5.1} %", s / total * 100.0);
    }
    // Pass 3: split kernels, each synchronized and timed (decode and prompt).
    if opt_usize(args, "--skip-split", 0) == 1 {
        return;
    }
    for (label, run_prompt) in [("decode", false), ("prompt", true)] {
        m.reset().expect("reset");
        if !run_prompt {
            m.feed(&prompt);
        }
        m.profile = Some(Default::default());
        if run_prompt {
            m.feed(&prompt);
        } else {
            let mut t2 = tok;
            for _ in 0..16 {
                t2 = m.feed(&[t2]);
            }
        }
        let p = m.profile.take().unwrap_or_default();
        let total: f64 = p.values().map(|v| v.1).sum();
        let mut rows: Vec<_> = p.into_iter().collect();
        rows.sort_by(|x, y| y.1.1.partial_cmp(&x.1.1).unwrap());
        for (k, (c, us)) in rows {
            println!("split_{label} {k:<12} calls {c:6} total_us {us:10.1} {:5.1} %", us / total * 100.0);
        }
    }
}

/// `pack-bench`: host-only repacking of every matrix (no GPU call at all).
fn pack_bench(path: &str, args: &[String]) {
    let wave = opt_usize(args, "--wave", iara_kernels::WAVE_SIZE as usize);
    let threads = opt_usize(args, "--threads", 6);
    let reps = opt_usize(args, "--reps", 3);
    let populate = opt_usize(args, "--populate", 0) == 1;
    let t = Instant::now();
    let f = iara_ckpt::GgufFile::open(Path::new(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    let cfg = iara_serve::QuantConfig::from_gguf(&f).unwrap_or_else(|e| panic!("{path}: {e}"));
    println!("open_s {:.3}", t.elapsed().as_secs_f64());
    let src = iara_serve::WeightSource::Gguf(f);
    println!("wave {wave} threads {threads} populate {}", populate as u8);
    for r in 0..reps + 1 {
        let b = iara_serve::qmodel::pack_bench(&cfg, &src, wave, populate, threads).unwrap_or_else(|e| panic!("{e}"));
        // Repetition 0 warms the page cache (a cold file measures the disk).
        let tag = if r == 0 { "warmup" } else { "rep" };
        println!("{tag} {r} populate_s {:.3} pack_s {:.3} in_gb {:.3} out_gb {:.3} matrices {} hash {:016x} pack_gb_per_s {:.2}",
                 b.populate_s, b.pack_s, b.bytes_in as f64 / 1e9, b.bytes_out as f64 / 1e9, b.matrices, b.hash,
                 b.bytes_in as f64 / 1e9 / b.pack_s);
        if r == reps {
            for (q, s, n) in &b.by_type {
                println!("by_type {q:?} pack_s {s:.3} in_gb {:.3} gb_per_s {:.2}", *n as f64 / 1e9, *n as f64 / 1e9 / s);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("cmp") {
        return cmp(&args);
    }
    if args.len() < 2 {
        usage();
    }
    let path = args[0].clone();
    let pack_cache = opt(&args, "--pack-cache").or_else(|| std::env::var("IARA_PACK_CACHE").ok()).filter(|d| !d.is_empty());
    let populate = opt_usize(&args, "--populate", 0) == 1;
    LOAD_OPTIONS.set(LoadOptions { pack_cache: pack_cache.map(PathBuf::from), populate }).expect("options set once");
    LOAD_PHASES.set(opt_usize(&args, "--load-phases", 0) == 1).expect("set once");
    match args[1].as_str() {
        "pack-bench" => pack_bench(&path, &args),
        "speed" => speed(&path, &args),
        "gen" => generate(&path, &args),
        "teacher" => teacher(&path, &args),
        "prof" => prof(&path, &args),
        "tune-groups" => tune_groups(&path, &args),
        _ => usage(),
    }
}
