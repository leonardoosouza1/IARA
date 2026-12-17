//! `iara brasa` subcommand implementations.

use std::io::Write;
use std::time::Instant;

use crate::args::{BrasaArgs, BrasaTrainArgs, BrasaGenerateArgs, BrasaBenchArgs, BrasaInfoArgs, BrasaProbeArgs};
use iara_brasa::config::BrasaConfig;
use iara_brasa::cache::CachedGenerator;
use iara_brasa::generate::{check_temperature, draw, Generator};
use iara_brasa::model::{BrasaModel, SimpleRng};

/// Dispatch a BRASA subcommand.
pub fn run(args: &BrasaArgs) {
    match args {
        BrasaArgs::Train(a) => run_train(a),
        BrasaArgs::Generate(a) => run_generate(a),
        BrasaArgs::Bench(a) => run_bench(a),
        BrasaArgs::Info(a) => run_info(a),
        BrasaArgs::Probe(a) => run_probe(a),
        BrasaArgs::MemoryEval(a) => run_memory_eval(a),
    }
}

/// Where a training run keeps its checkpoints; `None` with `--no-save`. A run
/// that would end with nothing saved has to say so.
fn output_dir(args: &BrasaTrainArgs) -> Result<Option<String>, String> {
    if args.no_save {
        let kept = args.output.is_some() || args.ckpt_every.unwrap_or(0) > 0 || args.sample_every > 0 || args.extra_val.is_some();
        return if kept { Err("--no-save cannot be combined with --output, --ckpt-every, --sample-every or --extra-val".into()) } else { Ok(None) };
    }
    args.output.clone().or_else(|| args.resume.clone()).map(Some)
        .ok_or_else(|| "--output <dir> is required: the trained model is saved there (--no-save to keep nothing)".into())
}

// ── Train ────────────────────────────────────────────────────────────────────

fn run_train(args: &BrasaTrainArgs) {
    let mut model_config = resolve_config(args);
    model_config.liquid_layers = args.liquid_layers;
    model_config.liquid_frozen = args.liquid_frozen;
    model_config.liquid_gate_random = args.liquid_gate_random;
    if model_config.n_layers < 64 && args.liquid_layers >> model_config.n_layers != 0 {
        eprintln!("error: --liquid-layers names a block the model does not have ({} blocks)", model_config.n_layers);
        std::process::exit(1);
    }

    println!("╔═══════════════════════════════════════════════════╗");
    println!("║          BRASA — Byte-Raw Adaptive Sequence       ║");
    println!("╚═══════════════════════════════════════════════════╝");
    println!();

    let data_path = match &args.data {
        Some(p) => p.clone(),
        None => {
            eprintln!("error: --data <path> is required");
            std::process::exit(1);
        }
    };

    match std::fs::metadata(&data_path) {
        Ok(m) => {
            let size_mb = m.len() as f64 / (1024.0 * 1024.0);
            println!("data: {} ({:.1} MB, {} bytes)", data_path, size_mb, m.len());
        }
        Err(e) => {
            eprintln!("error: cannot read data file '{data_path}': {e}");
            std::process::exit(1);
        }
    }

    let output = output_dir(args).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    if output.is_none() { println!("note: --no-save: nothing of this run is kept"); }
    let ckpt_dir = output.clone().unwrap_or_default();

    let epochs = args.epochs.unwrap_or(5);
    let lr = args.lr.unwrap_or(1e-3);
    let batch_size = args.batch_size.unwrap_or(1);
    let log_every = args.log_every.unwrap_or(1);
    let ckpt_every = args.ckpt_every.unwrap_or(0);
    let max_grad_norm = args.max_grad_norm.unwrap_or(0.0);

    // Warmup proportional to expected steps.
    let data_len = std::fs::metadata(&data_path).map(|m| m.len() as usize).unwrap_or(0);
    let seq_len = model_config.max_seq_len;
    let window = seq_len + 1;
    let samples = if window > 0 { data_len / window } else { 0 };
    let batches = if batch_size > 0 { (samples + batch_size - 1) / batch_size } else { 0 };
    let total_steps = args.total_steps.unwrap_or((batches * epochs) as u64);
    let warmup_steps = args.warmup_steps.unwrap_or((total_steps / 20).clamp(10, 200));

    use iara_brasa::stress::StressMode;
    use iara_brasa::garimpo::{GarimpoMode, SigmaSource};
    let stress_mode = match (args.stress_mode.as_deref(), args.stress_guided.unwrap_or(false)) {
        (Some(m), _) => StressMode::parse(m).unwrap_or_else(|| {
            eprintln!("error: bad --stress-mode '{m}'");
            std::process::exit(1);
        }),
        (None, true) => StressMode::Scale,
        (None, false) => StressMode::Off,
    };
    let garimpo_enabled = args.garimpo.unwrap_or(false);
    let garimpo_mode = match args.garimpo_mode.as_deref() {
        None | Some("ric") => GarimpoMode::Ric,
        Some("magnitude") => GarimpoMode::Magnitude,
        Some(_) => GarimpoMode::Random,
    };
    let garimpo_sigma = match args.garimpo_sigma.as_deref() {
        Some("loss") => SigmaSource::Loss,
        _ => SigmaSource::Grad,
    };
    if stress_mode != StressMode::Off && garimpo_enabled {
        eprintln!("error: stress and garimpo arms cannot be combined (separate experiments)");
        std::process::exit(1);
    }
    if garimpo_enabled && memory_config(args).enabled() {
        eprintln!("error: garimpo and memory arms cannot be combined (separate experiments)");
        std::process::exit(1);
    }
    if garimpo_mode != GarimpoMode::Ric && args.garimpo_replay.is_none() {
        eprintln!("error: --garimpo-mode magnitude|random needs --garimpo-replay <ric log>");
        std::process::exit(1);
    }
    if stress_mode.needs_replay() && args.stress_replay.is_none() {
        eprintln!("error: --stress-mode random|s2-weight-random|s2-select-random needs --stress-replay <paired run's stress log>");
        std::process::exit(1);
    }
    let twins = args.twins.as_ref().map(|k| {
        let kind = iara_brasa::twins::Corruption::parse(k);
        let (Some(kind), Some(lambda), Some(margin)) = (kind, args.twin_lambda, args.twin_margin) else {
            eprintln!("error: --twins needs a known kind, --twin-lambda and --twin-margin");
            std::process::exit(1);
        };
        iara_brasa::trainer::TwinConfig { kind, lambda, margin }
    });
    let garimpo_stop = args.garimpo_stop.unwrap_or(false);
    if garimpo_stop && (args.val_data.is_none() || args.val_every.unwrap_or(0) == 0) {
        eprintln!("error: --garimpo-stop needs --val-data and --val-every N > 0");
        std::process::exit(1);
    }
    // S2 arms update their EMA once per step (CPU screening: 0.01); the
    // per-sample select arm keeps its 0.1 default.
    let default_ema = if stress_mode.is_s2() { 0.01 } else { 0.1 };

    let train_config = iara_brasa::BrasaTrainConfig {
        model: model_config,
        data_path: std::path::PathBuf::from(&data_path),
        batch_size,
        epochs,
        lr,
        lr_min: lr * 0.01, // 1% of peak
        warmup_steps,
        weight_decay: 0.01,
        log_every,
        ckpt_every,
        ckpt_dir: std::path::PathBuf::from(&ckpt_dir),
        save_final: output.is_some(),
        max_grad_norm,
        grad_accum_steps: 1,
        profile: args.profile.unwrap_or(false),
        gemm_plan: args.gemm_plan.as_ref().map(std::path::PathBuf::from),
        precision: args.precision.as_deref().map_or(Default::default(), |p| {
            iara_brasa::precision::Precision::parse(p).unwrap_or_else(|| {
                eprintln!("error: --precision must be f32, fp16 or bf16");
                std::process::exit(1);
            })
        }),
        recorded_step: !args.no_recorded_step,
        seed: args.seed.unwrap_or(42),
        max_steps: args.max_steps,
        keep_last: args.keep_last,
        resume: args.resume.as_ref().map(std::path::PathBuf::from),
        stop: iara_brasa::resume::StopRule {
            at: args.stop_at.as_ref().map(|s| iara_brasa::resume::StopRule::parse_clock(s).unwrap_or_else(|| {
                eprintln!("error: --stop-at needs HH:MM, got '{s}'");
                std::process::exit(1);
            })),
            file: args.stop_file.as_ref().map(std::path::PathBuf::from)
                .or_else(|| output.as_ref().map(|d| std::path::Path::new(d).join("STOP"))),
        },
        val2_path: args.val_data2.as_ref().map(std::path::PathBuf::from),
        val2_bytes: args.val_data2_bytes,
        sample_every: args.sample_every,
        sample_bytes: args.sample_bytes.unwrap_or(200),
        total_steps: args.total_steps,
        val_path: args.val_data.as_ref().map(std::path::PathBuf::from),
        val_every: args.val_every.unwrap_or(0),
        stress_mode,
        stress_threshold: args.stress_threshold.unwrap_or(2.0),
        stress_max_scale: args.stress_max_scale.unwrap_or(3.0),
        stress_ema_alpha: args.stress_ema_alpha.unwrap_or(default_ema),
        stress_gate_factor: args.stress_gate_factor.unwrap_or(1.0),
        stress_warmup: args.stress_warmup.unwrap_or(20),
        stress_log: args.stress_log.as_ref().map(std::path::PathBuf::from),
        stress_replay: args.stress_replay.as_ref().map(std::path::PathBuf::from),
        stress_s2_weight: args.stress_s2_weight.unwrap_or(2.0),
        garimpo_stop,
        garimpo_stop_act: args.garimpo_stop_act.unwrap_or(false),
        garimpo_enabled,
        garimpo_warmup: args.garimpo_warmup.unwrap_or(200),
        garimpo_interval: args.garimpo_interval.unwrap_or(100),
        garimpo_sigma,
        garimpo_mode,
        garimpo_log: args.garimpo_log.as_ref().map(std::path::PathBuf::from),
        garimpo_replay: args.garimpo_replay.as_ref().map(std::path::PathBuf::from),
        garimpo_check: args.garimpo_check.unwrap_or(false),
        twins,
        memory: memory_config(args),
        init_from: args.init_from.as_ref().map(std::path::PathBuf::from),
        counts_from: args.counts_from.as_ref().map(std::path::PathBuf::from),
        fit_mixer: args.fit_mixer,
        extra_val: args.extra_val.as_ref().map(std::path::PathBuf::from),
    };

    // Before the first HIP call: training waits once per logging window.
    iara_hip::device::sleep_between_submissions();
    let mut trainer = iara_brasa::BrasaTrainer::new(train_config);

    // Initialize GPU context
    let mut gpu = iara_hip::dispatch::GpuContext::new(
        0,
        iara_kernels::MODULES,
        iara_kernels::WAVE_SIZE,
    ).unwrap_or_else(|e| {
        eprintln!("error: cannot initialize GPU: {e}");
        std::process::exit(1);
    });

    println!("GPU: device {} (wave size {})", gpu.device_id(), gpu.wave_size());
    if stress_mode == StressMode::Scale {
        println!("stress-guided LR: threshold={:.1}, max_scale={:.1}",
            args.stress_threshold.unwrap_or(2.0),
            args.stress_max_scale.unwrap_or(3.0));
    }
    if args.garimpo.unwrap_or(false) {
        println!("garimpo-guided: warmup={}, interval={}",
            args.garimpo_warmup.unwrap_or(200),
            args.garimpo_interval.unwrap_or(100));
    }
    println!();

    match trainer.train(&mut gpu) {
        Ok(metrics) => {
            println!();
            println!("final bpb: {:.4}", metrics.bpb);
        }
        Err(e) => {
            eprintln!("error: training failed: {e}");
            std::process::exit(1);
        }
    }
}

fn resolve_config(args: &BrasaTrainArgs) -> BrasaConfig {
    if let Some(ref path) = args.config {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("error: cannot read config '{path}': {e}");
            std::process::exit(1);
        });
        BrasaConfig::from_json(&text).unwrap_or_else(|e| {
            eprintln!("error: invalid BRASA config: {e}");
            std::process::exit(1);
        })
    } else if let Some(ref preset) = args.preset {
        match preset.as_str() {
            "tiny" => BrasaConfig::tiny(),
            "medium" => BrasaConfig::medium(),
            "small" => BrasaConfig::small(),
            _ => { eprintln!("error: unknown preset '{preset}'"); std::process::exit(1); }
        }
    } else {
        BrasaConfig::tiny()
    }
}

// ── Generate ─────────────────────────────────────────────────────────────────

fn run_generate(args: &BrasaGenerateArgs) {
    println!("╔═══════════════════════════════════════════════════╗");
    println!("║          BRASA — Byte Generation                   ║");
    println!("╚═══════════════════════════════════════════════════╝");
    println!();

    // Resolve model config.
    let mut model_config = if let Some(ref path) = args.config {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("error: cannot read config '{path}': {e}");
            std::process::exit(1);
        });
        BrasaConfig::from_json(&text).unwrap_or_else(|e| {
            eprintln!("error: invalid BRASA config: {e}");
            std::process::exit(1);
        })
    } else if let Some(ref preset) = args.preset {
        match preset.as_str() {
            "tiny" => BrasaConfig::tiny(),
            "medium" => BrasaConfig::medium(),
            "small" => BrasaConfig::small(),
            _ => { eprintln!("error: unknown preset '{preset}'"); std::process::exit(1); }
        }
    } else {
        BrasaConfig::tiny()
    };

    model_config.liquid_layers = args.liquid_layers;
    model_config.liquid_frozen = args.liquid_frozen;
    if model_config.n_layers < 64 && args.liquid_layers >> model_config.n_layers != 0 {
        eprintln!("error: --liquid-layers names a block the model does not have ({} blocks)", model_config.n_layers);
        std::process::exit(1);
    }

    if let Err(e) = check_temperature(args.temperature as f64) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }

    // Before the model: its tensors are the first GPU work of the process.
    let mut gpu = iara_hip::dispatch::GpuContext::new(
        0,
        iara_kernels::MODULES,
        iara_kernels::WAVE_SIZE,
    ).unwrap_or_else(|e| {
        eprintln!("error: cannot initialize GPU: {e}");
        std::process::exit(1);
    });

    let mut model = BrasaModel::new(model_config.clone());
    println!("{}", model.summary());
    println!();

    // Initialize model.
    model.init_weights(42, &mut gpu);
    model.init_rope_cache(10000.0, &mut gpu);
    gpu.synchronize().expect("GPU sync after init");

    println!("loading checkpoint: {}", args.checkpoint);
    match model.load_weights(std::path::Path::new(&args.checkpoint), &mut gpu) {
        Ok(missing) if missing.is_empty() => {}
        // Anything left at its random initial value would only produce noise.
        Ok(missing) => {
            eprintln!("error: {} tensors of this configuration are not in the checkpoint (first: {}); check --preset, --config and --liquid-layers",
                missing.len(), missing[0]);
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
    println!();

    println!("prompt: {:?} ({} bytes)", args.prompt, args.prompt.len());
    println!("generating {} bytes at temperature {:.2}, seed {}...", args.max_bytes, args.temperature, args.seed);
    println!();
    print!("{}", args.prompt);

    // An empty prompt continues a line break.
    let mut text = if args.prompt.is_empty() { vec![b'\n'] } else { args.prompt.as_bytes().to_vec() };
    let start_len = text.len();
    let mut rng = SimpleRng::new(args.seed);
    // One row of work per byte where the model allows it, else the whole window.
    let (mut cached, mut whole) = match CachedGenerator::new(&mut model, 1, &mut gpu) {
        Ok(g) => (Some(g), None),
        Err(why) => {
            eprintln!("note: no incremental generation for this model ({why}); every byte runs the whole window");
            (None, Some(Generator::new(&mut model, &mut gpu)))
        }
    };
    let mut out = std::io::stdout().lock();

    let start = Instant::now();
    for _ in 0..args.max_bytes {
        let logits = match (&mut cached, &mut whole) {
            (Some(g), _) => g.next_logits(&mut model, &text, &mut gpu),
            (None, Some(g)) => g.next_logits(&mut model, &text, &mut gpu),
            (None, None) => unreachable!("one of the two generators exists"),
        };
        let byte = draw(logits, args.temperature as f64, &mut rng).unwrap_or_else(|e| {
            let _ = writeln!(out);
            eprintln!("error: after {} generated bytes: {e}", text.len() - start_len);
            std::process::exit(1);
        });
        // Raw bytes: a UTF-8 character may span several of them.
        let _ = out.write_all(&[byte]);
        let _ = out.flush();
        text.push(byte);
    }
    let elapsed = start.elapsed().as_secs_f64();
    drop(out);
    if let Some(g) = cached { g.free(&mut model, &mut gpu); }
    if let Some(g) = whole { g.free(&mut model, &mut gpu); }

    println!();
    println!();
    println!("generated {} bytes in {elapsed:.2}s ({:.1} bytes/s)", args.max_bytes, args.max_bytes as f64 / elapsed);
}

// ── Probe ────────────────────────────────────────────────────────────────────

fn run_probe(args: &BrasaProbeArgs) {
    let fail = |e: String| -> ! {
        eprintln!("error: {e}");
        std::process::exit(1);
    };
    let mut config = match args.preset.as_str() {
        "tiny" => BrasaConfig::tiny(),
        "medium" => BrasaConfig::medium(),
        "small" => BrasaConfig::small(),
        p => fail(format!("unknown preset '{p}'")),
    };
    config.liquid_layers = args.liquid_layers;
    config.liquid_frozen = args.liquid_frozen;
    let data = std::fs::read(&args.data).unwrap_or_else(|e| fail(format!("cannot read '{}': {e}", args.data)));
    let mut gpu = iara_hip::dispatch::GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE)
        .unwrap_or_else(|e| fail(format!("cannot initialize GPU: {e}")));
    let memory = memory_config(&BrasaTrainArgs { memory_keys: args.memory_keys.clone(), memory_keys_seen: args.memory_keys_seen,
        memory_trust: args.memory_trust.clone(), ..Default::default() });
    let opts = iara_brasa::probe::ProbeOptions {
        draws: args.draws, seed: args.seed, samples: args.samples, sample_bytes: args.sample_bytes,
    };
    println!("checkpoint: {}", args.checkpoint);
    if let Err(e) = iara_brasa::probe::run(config, memory, args.seen_in.as_deref().map(std::path::Path::new), std::path::Path::new(&args.checkpoint), &data, &opts, &mut gpu) {
        fail(e);
    }
}

// ── Bench ────────────────────────────────────────────────────────────────────

fn run_bench(args: &BrasaBenchArgs) {
    println!("╔═══════════════════════════════════════════════════╗");
    println!("║       BRASA Byte vs BPE Tokenization Bench        ║");
    println!("╚═══════════════════════════════════════════════════╝");
    println!();

    let repeat_count = 1000;
    let large_text = args.prompt.repeat(repeat_count);
    let total_bytes = large_text.len();
    let n_byte_tokens = total_bytes;

    // ── Byte tokenization (BRASA) ─────────────────────────────────────
    println!("── Byte tokenization (BRASA: vocab 256) ──");

    let mut _sink: u64 = 0;
    for &b in large_text.as_bytes().iter().take(1000) {
        _sink = _sink.wrapping_add(b as u64);
    }

    let mut best_byte_time = std::time::Duration::MAX;
    for _ in 0..5 {
        let start = Instant::now();
        let _ids: Vec<u32> = large_text.as_bytes().iter().map(|&b| b as u32).collect();
        let elapsed = start.elapsed();
        if elapsed < best_byte_time {
            best_byte_time = elapsed;
        }
    }

    let byte_tps = n_byte_tokens as f64 / best_byte_time.as_secs_f64();
    println!("  tokens:     {n_byte_tokens} ({total_bytes} bytes, 1:1 ratio)");
    println!("  time:       {:.3} ms", best_byte_time.as_secs_f64() * 1000.0);
    println!("  throughput: {:.2}M tok/s", byte_tps / 1e6);
    println!();

    // ── BPE tokenization ──────────────────────────────────────────────
    if let Some(ref model_path) = args.model_path {
        let tokenizer_path = format!("{model_path}/tokenizer.json");
        if !std::path::Path::new(&tokenizer_path).exists() {
            eprintln!("warning: {tokenizer_path} not found, skipping BPE");
            return;
        }

        println!("── BPE tokenization (HuggingFace tokenizer) ──");
        let load_start = Instant::now();
        let tokenizer = iara_data::BpeTokenizer::from_file(&tokenizer_path)
            .unwrap_or_else(|e| {
                eprintln!("error loading tokenizer: {e}");
                std::process::exit(1);
            });
        let load_time = load_start.elapsed();
        println!("  vocab:      {} tokens", tokenizer.vocab_size());
        println!("  load time:  {:.1} ms", load_time.as_secs_f64() * 1000.0);

        let _ = tokenizer.encode(&large_text);

        let mut best_bpe_time = std::time::Duration::MAX;
        let mut bpe_count = 0;
        for _ in 0..3 {
            let start = Instant::now();
            let ids = tokenizer.encode(&large_text);
            let elapsed = start.elapsed();
            bpe_count = ids.len();
            if elapsed < best_bpe_time {
                best_bpe_time = elapsed;
            }
        }

        let bpe_tps = bpe_count as f64 / best_bpe_time.as_secs_f64();
        let ratio = total_bytes as f64 / bpe_count as f64;
        println!("  tokens:     {} ({:.2}:1 compression)", bpe_count, ratio);
        println!("  time:       {:.3} ms", best_bpe_time.as_secs_f64() * 1000.0);
        println!("  throughput: {:.2}M tok/s", bpe_tps / 1e6);
        println!();

        println!("── Comparison ──");
        println!("  BRASA encode:  {:.1}× faster than BPE", byte_tps / bpe_tps);
        println!("  BRASA tokens:  {:.1}× more (no compression)", n_byte_tokens as f64 / bpe_count as f64);
        println!("  BPE compress:  {:.2}:1 bytes/token", ratio);
        println!();
        println!("  Trade-off: BRASA trades sequence length for");
        println!("  zero tokenizer cost + universal vocab (256).");
        println!("  Adaptive pooling (F1+) recovers the length.");
    } else {
        println!("── No BPE comparison (use --model <path>) ──");
        println!("  iara brasa bench --model ./qwen2.5-0.5b");
    }
    println!();
}

// ── Info ──────────────────────────────────────────────────────────────────────

fn run_info(args: &BrasaInfoArgs) {
    println!("╔═══════════════════════════════════════════════════╗");
    println!("║          BRASA — Model Configurations             ║");
    println!("╚═══════════════════════════════════════════════════╝");
    println!();

    if let Some(path) = &args.config {
        let shape = std::fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|t| BrasaConfig::from_json(&t)).unwrap_or_else(|e| {
            eprintln!("error: model shape '{path}': {e}");
            std::process::exit(1);
        });
        let model = BrasaModel::new(shape);
        println!("{}", model.summary());
        println!("parameters: {}", model.n_params());
        return;
    }

    let show_all = args.preset.is_none();
    let show_tiny = show_all || args.preset.as_deref() == Some("tiny");
    let show_medium = show_all || args.preset.as_deref() == Some("medium");
    let show_small = show_all || args.preset.as_deref() == Some("small");

    if show_tiny {
        let model = BrasaModel::new(BrasaConfig::tiny());
        println!("── Preset: tiny ──");
        println!("{}", model.summary());
        println!("  param tensors: {}", model.params().len());
        println!();
    }

    if show_medium {
        let model = BrasaModel::new(BrasaConfig::medium());
        println!("── Preset: medium ──");
        println!("{}", model.summary());
        println!("  param tensors: {}", model.params().len());
        println!();
    }

    if show_small {
        let model = BrasaModel::new(BrasaConfig::small());
        println!("── Preset: small ──");
        println!("{}", model.summary());
        println!("  param tensors: {}", model.params().len());
        println!();
    }

    println!("Key BRASA properties:");
    println!("  - Vocab is ALWAYS 256 (raw bytes)");
    println!("  - Embedding table: 256 entries (vs 151k for Qwen BPE)");
    println!("  - Bit 5 = case (a<->A), validated GPU KL=0.003");
    println!("  - Causal conv n-grams capture local byte patterns");
    println!("  - Universal: any language without retrain");
}

// ── Memories ─────────────────────────────────────────────────────────────────

fn memory_config(args: &BrasaTrainArgs) -> iara_brasa::MemoryConfig {
    use iara_brasa::KeyKind;
    let kind = |k: &Option<String>| match k.as_deref() {
        Some("pins") => KeyKind::Pins,
        Some("ngram") => KeyKind::Ngram,
        Some("words") => KeyKind::Words,
        Some("board") => KeyKind::Board,
        Some("mix24") => KeyKind::Mix24,
        Some("mix4") => KeyKind::Mix4,
        _ => KeyKind::Off,
    };
    iara_brasa::MemoryConfig {
        keys: kind(&args.memory_keys),
        count_keys: kind(&args.count_keys),
        keys_wrong: args.memory_keys_wrong,
        keys_checked: args.memory_keys_checked,
        keys_seen: args.memory_keys_seen,
        trust: match args.memory_trust.as_deref() {
            Some("evidence") => iara_brasa::memory::Trust::Evidence,
            Some("garimpo") => iara_brasa::memory::Trust::Garimpo,
            Some("garimpo-rows") => iara_brasa::memory::Trust::GarimpoRows,
            _ => iara_brasa::memory::Trust::Full,
        },
        trust_k: args.memory_trust_k.unwrap_or(8.0),
        slots_log2: match args.memory_slots_log2 {
            Some(n) if !(10..=32).contains(&n) => { eprintln!("error: --memory-slots-log2 must be between 10 and 32"); std::process::exit(1) }
            n => n,
        },
        row_decay: args.memory_row_decay.unwrap_or(0.0),
        drop: args.memory_drop.unwrap_or(0.0),
        table_lr_mult: args.memory_lr_mult.unwrap_or(10.0),
        gate_init: args.memory_gate_init.unwrap_or(1.0),
        counts: args.count_memory,
        counts_wrong: args.count_memory_wrong,
        count_met: args.count_met,
        count_features: args.count_features,
        alpha_init: args.count_alpha_init.unwrap_or(0.0),
    }
}

/// Prompts of the sampled texts (the same for every arm).
const PROMPTS: [&str; 4] = [
    "A inclusão de pessoas com deficiência na escola ",
    "O time venceu por 2 a 1 e ",
    "Segundo o presidente, ",
    "Para fazer o bolo, misture ",
];

fn run_memory_eval(args: &BrasaTrainArgs) {
    use iara_brasa::memory_eval::{bits_where, copied_runs, seen_contexts, target_kinds};
    let fail = |e: String| -> ! { eprintln!("error: memory-eval: {e}"); std::process::exit(1) };
    let read = |p: &str| std::fs::read(p).unwrap_or_else(|e| fail(format!("cannot read {p}: {e}")));
    let config = resolve_config(args);
    let (t, batch) = (config.max_seq_len, args.batch_size.unwrap_or(8));
    let mut gpu = iara_hip::dispatch::GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE)
        .unwrap_or_else(|e| fail(format!("cannot initialize GPU: {e}")));
    let mut model = BrasaModel::with_memory(config, memory_config(args));
    model.init_weights(args.seed.unwrap_or(42), &mut gpu);
    model.init_rope_cache(10000.0, &mut gpu);
    if let Some(p) = &args.init_from {
        let missing = model.load_weights(std::path::Path::new(p), &mut gpu).unwrap_or_else(|e| fail(e));
        // The memories may be new; a network left at its random start would only give wrong numbers.
        if let Some(name) = missing.iter().find(|n| !n.starts_with("brasa.mem.")) { fail(format!("{p} has no {name}: not a checkpoint of this model")); }
        println!("weights: {p} | not in the file: {missing:?}");
    }
    if let Some(p) = &args.counts_from {
        let n = model.build_counts(std::path::Path::new(p), batch, &mut gpu).unwrap_or_else(|e| fail(e));
        println!("counts: {n} batches of {p}");
    }
    if args.memory_keys_seen || args.memory_trust.as_deref() == Some("evidence") {
        let p = args.seen_in.as_ref().unwrap_or_else(|| fail("--memory-keys-seen and --memory-trust evidence need --seen-in <training file>".into()));
        let n = model.build_seen(std::path::Path::new(p), batch, &mut gpu).unwrap_or_else(|e| fail(e));
        println!("addresses met in {n} batches of {p}");
    }
    if let Some(m) = model.memory.as_mut() { m.alone = args.count_alone; m.online = args.count_online; }
    if let Some(t) = model.memory.as_ref().and_then(|m| m.tables.as_ref()) {
        use iara_brasa::memory::{KEYS, LOG2_ROWS, ROW_DIM};
        let (w, g) = (t.table.to_host_f32().expect("D2H tables"), t.gate.weight().to_host_f32().expect("D2H gate"));
        for (k, tab) in w.chunks_exact(ROW_DIM << LOG2_ROWS).enumerate() {
            let used = tab.chunks_exact(ROW_DIM).filter(|r| r.iter().any(|x| *x != 0.0)).count();
            let rms = (tab.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / (used * ROW_DIM).max(1) as f64).sqrt();
            println!("table {k} of {KEYS} | rows used {used} of {} | rms of used rows {rms:.4}", 1 << LOG2_ROWS);
        }
        println!("gate | mean absolute value {:.4}", g.iter().map(|x| x.abs()).sum::<f32>() / g.len() as f32);
    }
    // Counts are replayed with the training batch; the scoring batch can be smaller (less VRAM).
    let batch = args.eval_batch.unwrap_or(batch);

    if let Some(p) = &args.val_data {
        let held = read(p);
        let mut alpha = Vec::new();
        let loss = model.position_losses(&held, batch, Some(&mut alpha), &mut gpu).unwrap_or_else(|e| fail(e));
        let (bpb, n) = bits_where(&loss, |_| true);
        println!("all | bpb {bpb:.6} | positions {n}");
        let kinds = target_kinds(&held, t);
        for (k, name) in ["pin", "first letter", "inside word"].iter().enumerate() {
            let (b, n) = bits_where(&loss, |i| kinds[i] as usize == k);
            println!("target {name} | bpb {b:.6} | positions {n}");
        }
        if let Some(tr) = args.seen_in.as_ref().or(args.counts_from.as_ref()) {
            let seen = seen_contexts(&read(tr), &held, t, 6);
            for (want, name) in [(true, "seen"), (false, "unseen")] {
                let (b, n) = bits_where(&loss, |i| seen[i] == want);
                let a: f64 = alpha.iter().zip(&seen).filter(|x| *x.1 == want).map(|x| *x.0 as f64).sum::<f64>() / n.max(1) as f64;
                let a = if alpha.is_empty() { String::new() } else { format!(" | mean alpha {a:.4}") };
                println!("last 6 bytes {name} in training | bpb {b:.6} | positions {n}{a}");
            }
        }
        // Per-position losses of another arm on the same file, for paired differences by class.
        let other: Option<Vec<f32>> = args.compare.as_ref().map(|p| read(p).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect());
        if let (true, Some(tr)) = (args.address_report, args.seen_in.as_ref()) {
            let known = model.known_addresses(&read(tr), &held, batch, &mut gpu).unwrap_or_else(|e| fail(e));
            for c in 0..8u8 {
                let (b, n) = bits_where(&loss, |i| known[i] == c);
                let d = other.as_ref().map_or(String::new(), |o| format!(" | other arm {:.6}", bits_where(o, |i| known[i] == c).0));
                println!("addresses known in training (k0 k1 k2) = {}{}{} | bpb {b:.6}{d} | positions {n}", c & 1, c >> 1 & 1, c >> 2 & 1);
            }
        }
        if let Some(out) = &args.dump {
            let raw: Vec<u8> = loss.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(out, raw).unwrap_or_else(|e| fail(format!("cannot write {out}: {e}")));
        }
    }
    // Copying check: longest runs shared with the training file, for samples and for real held-out text.
    let corpus = args.seen_in.as_ref().or(args.counts_from.as_ref()).filter(|_| args.sample > 0).map(|p| read(p));
    let copy_line = |s: &[u8]| corpus.as_ref().map_or(String::new(), |c| {
        let r = copied_runs(s, c);
        let distinct: std::collections::HashSet<&[u8]> = s.windows(8).collect();
        format!("longest run in training {} bytes | mean run {:.1} | distinct 8-grams {:.3}", r.iter().max().unwrap_or(&0),
            r.iter().sum::<usize>() as f64 / r.len().max(1) as f64, distinct.len() as f64 / s.len().saturating_sub(7).max(1) as f64)
    });
    if let (true, Some(p)) = (args.sample > 0, &args.val_data) {
        let held = read(p);
        for s in held.chunks_exact(args.sample).step_by((held.len() / args.sample / 4).max(1)).take(4) { println!("real held-out text | {}", copy_line(s)); }
    }
    for (i, p) in PROMPTS.iter().enumerate().take(if args.sample > 0 { PROMPTS.len() } else { 0 }) {
        let text = model.sample_bytes(p.as_bytes(), args.sample, 0.8, 1000 + i as u64, &mut gpu).unwrap_or_else(|e| fail(e));
        println!("--- sample {i} (temperature 0.8, seed {})\n{}", 1000 + i, String::from_utf8_lossy(&text));
        println!("copy check | {}", copy_line(&text[p.len()..]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_tiny() {
        let a = BrasaTrainArgs {
            config: None, preset: Some("tiny".into()), data: None, output: None,
            ..Default::default()
        };
        let c = resolve_config(&a);
        assert_eq!(c.d_model, 128);
    }

    #[test]
    fn resolve_small() {
        let a = BrasaTrainArgs {
            config: None, preset: Some("small".into()), data: None, output: None,
            ..Default::default()
        };
        let c = resolve_config(&a);
        assert_eq!(c.d_model, 512);
    }

    #[test]
    fn json_basic() {
        let c = BrasaConfig::from_json(r#"{"d_model": 256, "n_layers": 6, "n_heads": 4, "n_kv_heads": 2}"#).unwrap();
        assert_eq!(c.d_model, 256);
        assert_eq!(c.n_layers, 6);
    }

    #[test]
    fn json_defaults() {
        let c = BrasaConfig::from_json("{}").unwrap();
        assert_eq!(c.d_model, 128);
    }

    #[test]
    fn json_bad_divisibility() {
        assert!(BrasaConfig::from_json(r#"{"d_model": 100, "n_heads": 3}"#).is_err());
    }

    #[test]
    fn a_run_that_keeps_nothing_has_to_say_so() {
        let a = |f: &dyn Fn(&mut BrasaTrainArgs)| { let mut a = BrasaTrainArgs::default(); f(&mut a); output_dir(&a) };
        assert!(a(&|_| ()).unwrap_err().contains("--output"));
        assert!(a(&|a| a.ckpt_every = Some(100)).is_err());
        assert_eq!(a(&|a| a.output = Some("out".into())), Ok(Some("out".into())));
        assert_eq!(a(&|a| a.resume = Some("old".into())), Ok(Some("old".into())));
        assert_eq!(a(&|a| { a.resume = Some("old".into()); a.output = Some("new".into()) }), Ok(Some("new".into())));
        assert_eq!(a(&|a| a.no_save = true), Ok(None));
        assert!(a(&|a| { a.no_save = true; a.ckpt_every = Some(100) }).is_err());
    }
}
