//! `iara brasa` subcommand implementations.

use std::time::Instant;

use crate::args::{BrasaArgs, BrasaTrainArgs, BrasaGenerateArgs, BrasaBenchArgs, BrasaInfoArgs};
use iara_brasa::config::BrasaConfig;
use iara_brasa::model::BrasaModel;

/// Dispatch a BRASA subcommand.
pub fn run(args: &BrasaArgs) {
    match args {
        BrasaArgs::Train(a) => run_train(a),
        BrasaArgs::Generate(a) => run_generate(a),
        BrasaArgs::Bench(a) => run_bench(a),
        BrasaArgs::Info(a) => run_info(a),
    }
}

// ── Train ────────────────────────────────────────────────────────────────────

fn run_train(args: &BrasaTrainArgs) {
    let model_config = resolve_config(args);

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

    let ckpt_dir = args.output.clone()
        .unwrap_or_else(|| "/media/llm-data/models/brasa-ckpt".to_string());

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
    let total_steps = batches * epochs;
    let warmup_steps = (total_steps / 20).max(10).min(200) as u64;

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
    if garimpo_mode != GarimpoMode::Ric && args.garimpo_replay.is_none() {
        eprintln!("error: --garimpo-mode magnitude|random needs --garimpo-replay <ric log>");
        std::process::exit(1);
    }
    if stress_mode.needs_replay() && args.stress_replay.is_none() {
        eprintln!("error: --stress-mode random|s2-weight-random|s2-select-random needs --stress-replay <paired run's stress log>");
        std::process::exit(1);
    }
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
        parse_brasa_json(&text).unwrap_or_else(|e| {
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

fn parse_brasa_json(json: &str) -> Result<BrasaConfig, String> {
    fn get_val<'a>(json: &'a str, key: &str) -> Option<&'a str> {
        let needle = format!("\"{key}\"");
        let pos = json.find(&needle)?;
        let after = &json[pos + needle.len()..];
        let colon = after.find(':')?;
        let value = after[colon + 1..].trim_start();
        let end = value.find(|c: char| c == ',' || c == '}' || c == ']')
            .unwrap_or(value.len());
        Some(value[..end].trim().trim_matches('"'))
    }
    fn get_usize(json: &str, key: &str) -> Result<Option<usize>, String> {
        match get_val(json, key) {
            Some(v) => v.parse().map(Some).map_err(|_| format!("'{key}': expected integer, got '{v}'")),
            None => Ok(None),
        }
    }
    fn get_f32(json: &str, key: &str) -> Result<Option<f32>, String> {
        match get_val(json, key) {
            Some(v) => v.parse().map(Some).map_err(|_| format!("'{key}': expected number, got '{v}'")),
            None => Ok(None),
        }
    }

    let mut c = BrasaConfig::tiny();
    if let Some(v) = get_usize(json, "d_model")? { c.d_model = v; }
    if let Some(v) = get_usize(json, "n_layers")? { c.n_layers = v; }
    if let Some(v) = get_usize(json, "n_heads")? { c.n_heads = v; }
    if let Some(v) = get_usize(json, "n_kv_heads")? { c.n_kv_heads = v; }
    if let Some(v) = get_usize(json, "d_ff")? { c.d_ff = v; }
    if let Some(v) = get_usize(json, "max_seq_len")? { c.max_seq_len = v; }
    if let Some(v) = get_f32(json, "norm_eps")? { c.norm_eps = v; }
    if let Some(v) = get_usize(json, "byte_embed_dim")? { c.byte_embed_dim = v; }

    if c.d_model % c.n_heads != 0 {
        return Err(format!("d_model ({}) not divisible by n_heads ({})", c.d_model, c.n_heads));
    }
    if c.n_heads % c.n_kv_heads != 0 {
        return Err(format!("n_heads ({}) not divisible by n_kv_heads ({})", c.n_heads, c.n_kv_heads));
    }
    Ok(c)
}

// ── Generate ─────────────────────────────────────────────────────────────────

fn run_generate(args: &BrasaGenerateArgs) {
    println!("╔═══════════════════════════════════════════════════╗");
    println!("║          BRASA — Byte Generation                   ║");
    println!("╚═══════════════════════════════════════════════════╝");
    println!();

    // Resolve model config.
    let model_config = if let Some(ref path) = args.config {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("error: cannot read config '{path}': {e}");
            std::process::exit(1);
        });
        parse_brasa_json(&text).unwrap_or_else(|e| {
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

    let mut model = BrasaModel::new(model_config.clone());
    println!("{}", model.summary());
    println!();

    // Initialize GPU.
    let mut gpu = iara_hip::dispatch::GpuContext::new(
        0,
        iara_kernels::MODULES,
        iara_kernels::WAVE_SIZE,
    ).unwrap_or_else(|e| {
        eprintln!("error: cannot initialize GPU: {e}");
        std::process::exit(1);
    });

    // Initialize model.
    model.init_weights(42, &mut gpu);
    model.init_rope_cache(10000.0, &mut gpu);
    gpu.synchronize().expect("GPU sync after init");

    // Load checkpoint weights.
    println!("loading checkpoint: {}", args.checkpoint);
    let ckpt = iara_ckpt::SafetensorsFile::open(std::path::Path::new(&args.checkpoint))
        .unwrap_or_else(|e| {
            eprintln!("error: cannot open checkpoint '{}': {e}", args.checkpoint);
            std::process::exit(1);
        });

    let mut loaded = 0usize;
    for p in model.params_mut() {
        let name = p.name().to_string();
        match ckpt.tensor_data(&name) {
            Ok(raw_bytes) => {
                // Convert raw bytes to f32 slice.
                let n_floats = raw_bytes.len() / 4;
                let data: Vec<f32> = (0..n_floats)
                    .map(|i| {
                        let b = [raw_bytes[i*4], raw_bytes[i*4+1], raw_bytes[i*4+2], raw_bytes[i*4+3]];
                        f32::from_le_bytes(b)
                    })
                    .collect();
                unsafe {
                    gpu.copy_h2d(
                        &data,
                        iara_hip::dispatch::GpuPtr(p.weight().ptr() as *mut std::ffi::c_void),
                    ).expect("H2D checkpoint weight");
                }
                loaded += 1;
            }
            Err(_) => {
                // Tensor not in checkpoint, keep initialized weights.
            }
        }
    }
    println!("loaded {loaded} tensors from checkpoint");
    println!();

    // Build prompt bytes.
    let mut context: Vec<u8> = args.prompt.as_bytes().to_vec();
    let max_seq = model_config.max_seq_len;
    let temp = args.temperature;

    println!("prompt: {:?} ({} bytes)", args.prompt, context.len());
    println!("generating {} bytes at temperature {:.2}...", args.max_bytes, temp);
    println!();
    print!("{}", args.prompt);

    // Simple RNG for sampling.
    let mut rng_state: u64 = 0xdeadbeef12345678;
    let rng_next = |state: &mut u64| -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as f32) / (u32::MAX as f32)
    };

    // Autoregressive generation loop.
    let start = Instant::now();
    for _ in 0..args.max_bytes {
        // Use at most the last max_seq bytes as context.
        let ctx_start = if context.len() > max_seq { context.len() - max_seq } else { 0 };
        let ctx = &context[ctx_start..];

        // Forward pass: get logits for the last position.
        let logits = model.forward_gpu(ctx, &mut gpu);
        let last_pos = ctx.len() - 1;
        let logit_offset = last_pos * 256;
        let last_logits = &logits[logit_offset..logit_offset + 256];

        // Apply temperature and softmax.
        let max_logit = last_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = last_logits.iter()
            .map(|&x| ((x - max_logit) / temp).exp())
            .collect();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }

        // Sample from the distribution.
        let r = rng_next(&mut rng_state);
        let mut cumsum = 0.0f32;
        let mut sampled_byte = 0u8;
        for (i, &p) in probs.iter().enumerate() {
            cumsum += p;
            if cumsum >= r {
                sampled_byte = i as u8;
                break;
            }
        }

        // Output the byte.
        if sampled_byte.is_ascii() && !sampled_byte.is_ascii_control() {
            print!("{}", sampled_byte as char);
        } else if sampled_byte == b'\n' || sampled_byte == b'\t' {
            print!("{}", sampled_byte as char);
        } else {
            // Multi-byte UTF-8 or non-printable: output raw.
            use std::io::Write;
            let _ = std::io::stdout().write_all(&[sampled_byte]);
        }
        let _ = std::io::Write::flush(&mut std::io::stdout());

        context.push(sampled_byte);
    }

    let elapsed = start.elapsed();
    println!();
    println!();
    println!("generated {} bytes in {:.2}s ({:.1} bytes/s)",
        args.max_bytes, elapsed.as_secs_f64(),
        args.max_bytes as f64 / elapsed.as_secs_f64());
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
        println!("  iara brasa bench --model /media/llm-data/models/qwen2.5-0.5b");
    }
    println!();
}

// ── Info ──────────────────────────────────────────────────────────────────────

fn run_info(args: &BrasaInfoArgs) {
    println!("╔═══════════════════════════════════════════════════╗");
    println!("║          BRASA — Model Configurations             ║");
    println!("╚═══════════════════════════════════════════════════╝");
    println!();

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
        let c = parse_brasa_json(r#"{"d_model": 256, "n_layers": 6, "n_heads": 4, "n_kv_heads": 2}"#).unwrap();
        assert_eq!(c.d_model, 256);
        assert_eq!(c.n_layers, 6);
    }

    #[test]
    fn json_defaults() {
        let c = parse_brasa_json("{}").unwrap();
        assert_eq!(c.d_model, 128);
    }

    #[test]
    fn json_bad_divisibility() {
        assert!(parse_brasa_json(r#"{"d_model": 100, "n_heads": 3}"#).is_err());
    }
}
