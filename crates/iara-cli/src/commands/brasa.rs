//! `iara brasa` subcommand implementations.

use std::time::Instant;

use crate::args::{BrasaArgs, BrasaTrainArgs, BrasaBenchArgs, BrasaInfoArgs};
use iara_brasa::config::BrasaConfig;
use iara_brasa::model::BrasaModel;

/// Dispatch a BRASA subcommand.
pub fn run(args: &BrasaArgs) {
    match args {
        BrasaArgs::Train(a) => run_train(a),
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

    let train_config = iara_brasa::BrasaTrainConfig {
        model: model_config,
        data_path: std::path::PathBuf::from(&data_path),
        batch_size: 1,
        epochs: 5,
        lr: 1e-3,
        lr_min: 1e-5,
        warmup_steps: 10,
        weight_decay: 0.01,
        log_every: 1,
        ckpt_every: 0,
        ckpt_dir: std::path::PathBuf::from(&ckpt_dir),
        max_grad_norm: 1.0,
        grad_accum_steps: 1,
    };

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

    let show_tiny = args.preset.is_none() || args.preset.as_deref() == Some("tiny");
    let show_small = args.preset.is_none() || args.preset.as_deref() == Some("small");

    if show_tiny {
        let model = BrasaModel::new(BrasaConfig::tiny());
        println!("── Preset: tiny ──");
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
        let a = BrasaTrainArgs { config: None, preset: Some("tiny".into()), data: None, output: None };
        let c = resolve_config(&a);
        assert_eq!(c.d_model, 128);
    }

    #[test]
    fn resolve_small() {
        let a = BrasaTrainArgs { config: None, preset: Some("small".into()), data: None, output: None };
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
