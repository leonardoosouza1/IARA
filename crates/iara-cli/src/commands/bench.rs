//! `iara bench` -- benchmark model loading, tokenization, and forward-pass throughput.
//!
//! Phases:
//! 1. **Load model** -- parse config.json, load tokenizer, open safetensors.
//! 2. **Tokenize** -- encode a large text, measure tokens/sec.
//! 3. **Forward pass** -- (pending GPU dispatch) placeholder for forward-pass timing.
//! 4. **Report** -- structured output comparing against baselines.

use std::path::Path;
use std::time::Instant;

use iara_ckpt::safetensors::SafetensorsFile;
use iara_data::BpeTokenizer;
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_train::hf_config::HfModelConfig;
use iara_train::HfLoader;

use crate::args::BenchArgs;

// ── BenchConfig ──────────────────────────────────────────────────────────

/// Full benchmark configuration.
///
/// Built from CLI [`BenchArgs`] plus any defaults. All timing-critical
/// fields (steps, warmup, batch, seq_len) have sensible defaults for
/// reproducible single-GPU benchmarks.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    /// Path to the HuggingFace model directory.
    pub model_path: String,
    /// Prompt text used for tokenizer throughput measurement.
    pub prompt: String,
    /// Number of tokens to generate during forward-pass benchmark.
    pub n_tokens: usize,
    /// Number of warmup iterations (not measured).
    pub warmup_steps: usize,
    /// Number of measurement iterations.
    pub bench_steps: usize,
    /// Batch size for forward-pass benchmark.
    pub batch_size: usize,
    /// Sequence length for forward-pass benchmark.
    pub seq_len: usize,
}

impl BenchConfig {
    /// Create a `BenchConfig` from parsed CLI arguments.
    pub fn from_args(args: &BenchArgs) -> Self {
        Self {
            model_path: args.model_path.clone(),
            prompt: args.prompt.clone(),
            n_tokens: args.n_tokens,
            warmup_steps: args.warmup_steps,
            bench_steps: args.bench_steps,
            batch_size: args.batch_size,
            seq_len: args.seq_len,
        }
    }

    /// Create a `BenchConfig` with defaults for unit testing.
    #[cfg(test)]
    pub fn default_test() -> Self {
        Self {
            model_path: "/nonexistent".to_string(),
            prompt: BenchArgs::DEFAULT_PROMPT.to_string(),
            n_tokens: 128,
            warmup_steps: 3,
            bench_steps: 10,
            batch_size: 1,
            seq_len: 512,
        }
    }
}

// ── BenchResult ──────────────────────────────────────────────────────────

/// Results from a single benchmark run.
#[derive(Debug)]
pub struct BenchResult {
    /// Model metadata.
    pub model_info: ModelInfo,
    /// Tokenizer throughput measurement.
    pub tokenizer: TokenizerResult,
    /// Weight loading measurement.
    pub weights: WeightResult,
    /// GPU forward pass benchmark (`None` when no GPU is available).
    pub gpu: Option<GpuResult>,
}

/// Model architecture metadata extracted from config.json.
#[derive(Debug)]
pub struct ModelInfo {
    /// Model family name (e.g. "qwen2").
    pub model_type: String,
    /// Approximate total parameter count.
    pub approx_params: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Hidden dimension.
    pub hidden_size: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key-value heads (for GQA).
    pub num_kv_heads: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
}

/// Tokenizer throughput results.
#[derive(Debug)]
pub struct TokenizerResult {
    /// BPE vocabulary size loaded from tokenizer.json.
    pub vocab_size: usize,
    /// Total tokens produced during the benchmark.
    pub total_tokens: usize,
    /// Total bytes of text encoded.
    pub total_bytes: usize,
    /// Encoding throughput in tokens per second.
    pub tokens_per_sec: f64,
    /// Time spent on tokenizer loading.
    pub load_time_ms: f64,
    /// Time spent on encoding.
    pub encode_time_ms: f64,
}

/// Weight loading results.
#[derive(Debug)]
pub struct WeightResult {
    /// Total file size on disk (sum of all safetensors shards).
    pub total_bytes: u64,
    /// Number of safetensors shard files.
    pub num_shards: usize,
    /// Number of tensors across all shards.
    pub num_tensors: usize,
    /// Time to open and parse all shard headers.
    pub parse_time_ms: f64,
}

/// GPU benchmark results (Phase 4).
#[derive(Debug)]
pub struct GpuResult {
    /// GPU architecture string (e.g. "gfx1030").
    pub gpu_arch: String,
    /// Wave size used (32 or 64).
    pub wave_size: u32,
    /// Time to decode all weights from safetensors to host f32 (ms).
    pub weight_decode_ms: f64,
    /// Total f32 elements loaded.
    pub total_elements: usize,
    /// Time to upload all weights host -> device (ms).
    pub h2d_upload_ms: f64,
    /// H2D bandwidth achieved (GB/s).
    pub h2d_bandwidth_gbs: f64,
    /// GEMM size used for benchmark: M dimension.
    pub gemm_m: usize,
    /// GEMM size used for benchmark: N dimension.
    pub gemm_n: usize,
    /// GEMM size used for benchmark: K dimension.
    pub gemm_k: usize,
    /// GEMM throughput in GFLOPS (best of bench_steps iterations).
    pub gemm_gflops: f64,
    /// GEMM time in ms (best iteration).
    pub gemm_time_ms: f64,
}

// ── Bench runner ─────────────────────────────────────────────────────────

/// Run the benchmark suite and print a structured report.
///
/// Phases:
/// 1. Load and parse `config.json` for model metadata.
/// 2. Load BPE tokenizer and measure encoding throughput.
/// 3. Open safetensors files and measure header parse time.
/// 4. Print a formatted comparison report.
pub fn run_bench(config: &BenchConfig) -> Result<BenchResult, String> {
    // ── Phase 1: Load model config ──────────────────────────────────────
    let config_path = format!("{}/config.json", config.model_path);
    let hf_config = HfModelConfig::from_file(&config_path)
        .map_err(|e| format!("failed to load config.json: {e}"))?;

    let model_info = ModelInfo {
        model_type: hf_config.model_type.clone(),
        approx_params: hf_config.approx_params(),
        num_layers: hf_config.num_hidden_layers,
        hidden_size: hf_config.hidden_size,
        num_heads: hf_config.num_attention_heads,
        num_kv_heads: hf_config.num_key_value_heads,
        vocab_size: hf_config.vocab_size,
    };

    // ── Phase 2: Tokenizer throughput ───────────────────────────────────
    let tokenizer_path = format!("{}/tokenizer.json", config.model_path);
    let tokenizer_result = bench_tokenizer(&tokenizer_path, &config.prompt)?;

    // ── Phase 3: Weight loading ─────────────────────────────────────────
    let weight_result = bench_weights(&config.model_path)?;

    // ── Phase 4: GPU benchmark (graceful skip if no GPU) ──────────────
    let gpu_result = match bench_gpu(&config.model_path, config) {
        Ok(r) => Some(r),
        Err(e) => {
            println!("  [GPU bench skipped: {e}]");
            None
        }
    };

    let result = BenchResult {
        model_info,
        tokenizer: tokenizer_result,
        weights: weight_result,
        gpu: gpu_result,
    };

    Ok(result)
}

/// Benchmark the BPE tokenizer: load time and encoding throughput.
fn bench_tokenizer(tokenizer_path: &str, prompt: &str) -> Result<TokenizerResult, String> {
    if !Path::new(tokenizer_path).exists() {
        return Err(format!("tokenizer.json not found: {tokenizer_path}"));
    }

    // Measure tokenizer load time.
    let load_start = Instant::now();
    let tokenizer = BpeTokenizer::from_file(tokenizer_path)
        .map_err(|e| format!("failed to load tokenizer: {e}"))?;
    let load_time = load_start.elapsed();

    let vocab_size = tokenizer.vocab_size();

    // Build a large text: repeat the prompt 1000x for aggressive throughput measurement.
    let repeat_count = 1000;
    let large_text = prompt.repeat(repeat_count);
    let total_bytes = large_text.len();

    // Warmup: encode once to warm caches.
    let _ = tokenizer.encode(&large_text);

    // Measure encoding: run 3 iterations and take the best (lowest) time
    // to minimize scheduling noise.
    let mut best_time = std::time::Duration::MAX;
    let mut total_tokens = 0;
    let iters = 3;

    for _ in 0..iters {
        let enc_start = Instant::now();
        let ids = tokenizer.encode(&large_text);
        let enc_time = enc_start.elapsed();
        total_tokens = ids.len();
        if enc_time < best_time {
            best_time = enc_time;
        }
    }

    let tokens_per_sec = if best_time.as_secs_f64() > 0.0 {
        total_tokens as f64 / best_time.as_secs_f64()
    } else {
        0.0
    };

    Ok(TokenizerResult {
        vocab_size,
        total_tokens,
        total_bytes,
        tokens_per_sec,
        load_time_ms: load_time.as_secs_f64() * 1000.0,
        encode_time_ms: best_time.as_secs_f64() * 1000.0,
    })
}

/// Benchmark safetensors weight file parsing (header parse, no data copy).
fn bench_weights(model_dir: &str) -> Result<WeightResult, String> {
    // Discover safetensors shards.
    let dir = std::fs::read_dir(model_dir)
        .map_err(|e| format!("cannot read model directory: {e}"))?;

    let mut shards: Vec<String> = Vec::new();
    for entry in dir {
        let entry = entry.map_err(|e| format!("readdir error: {e}"))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.ends_with(".safetensors") {
            shards.push(entry.path().to_string_lossy().into_owned());
        }
    }
    shards.sort();

    if shards.is_empty() {
        return Err(format!("no .safetensors files found in {model_dir}"));
    }

    // Measure total file size.
    let mut total_bytes: u64 = 0;
    for shard in &shards {
        let meta = std::fs::metadata(shard)
            .map_err(|e| format!("cannot stat {shard}: {e}"))?;
        total_bytes += meta.len();
    }

    // Measure header parse time (open + parse, no data copy).
    let parse_start = Instant::now();
    let mut num_tensors = 0;
    for shard in &shards {
        let sf = SafetensorsFile::open(Path::new(shard))
            .map_err(|e| format!("failed to open {shard}: {e}"))?;
        num_tensors += sf.len();
    }
    let parse_time = parse_start.elapsed();

    Ok(WeightResult {
        total_bytes,
        num_shards: shards.len(),
        num_tensors,
        parse_time_ms: parse_time.as_secs_f64() * 1000.0,
    })
}

/// Benchmark GPU operations: weight upload + GEMM throughput.
fn bench_gpu(model_dir: &str, config: &BenchConfig) -> Result<GpuResult, String> {
    let gpu_arch = iara_kernels::GPU_ARCH.to_string();
    let wave_size = iara_kernels::WAVE_SIZE;

    println!("  GPU: {} (wave{})", gpu_arch, wave_size);

    // 1. Init GPU context.
    let gpu = GpuContext::new(0, iara_kernels::MODULES, wave_size)
        .map_err(|e| format!("GpuContext init failed: {e}"))?;

    // 2. Load weights to host (decode safetensors → f32).
    let loader = HfLoader::new(model_dir)
        .map_err(|e| format!("HfLoader::new failed: {e}"))?;

    let decode_start = Instant::now();
    let weights = loader.load_weights()
        .map_err(|e| format!("load_weights failed: {e}"))?;
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

    let total_elements: usize = weights.values().map(|v| v.len()).sum();
    let total_bytes_f32 = (total_elements * 4) as f64;

    println!("  weights decoded: {} tensors, {} elements ({:.1} MB f32) in {:.0} ms",
        weights.len(), total_elements,
        total_bytes_f32 / 1_048_576.0, decode_ms);

    // 3. Upload all weights to GPU, measure H2D bandwidth.
    let mut gpu_ptrs: Vec<GpuPtr> = Vec::with_capacity(weights.len());

    let h2d_start = Instant::now();
    for data in weights.values() {
        let ptr = gpu.alloc_f32(data.len())
            .map_err(|e| format!("alloc_f32 failed: {e}"))?;
        unsafe {
            gpu.copy_h2d(data, ptr)
                .map_err(|e| format!("copy_h2d failed: {e}"))?;
        }
        gpu_ptrs.push(ptr);
    }
    gpu.synchronize().map_err(|e| format!("sync after H2D: {e}"))?;
    let h2d_ms = h2d_start.elapsed().as_secs_f64() * 1000.0;

    let h2d_bandwidth = total_bytes_f32 / (h2d_ms / 1000.0) / 1e9;
    println!("  H2D upload: {:.1} ms ({:.1} GB/s)", h2d_ms, h2d_bandwidth);

    // 4. GEMM benchmark: simulate the dominant operation of forward pass.
    //    Use the model's actual hidden dimension for realistic measurement.
    let hf_config = loader.config();
    let m = config.batch_size * config.seq_len;
    let n = hf_config.hidden_size;
    let k = hf_config.hidden_size;

    let a = gpu.alloc_f32(m * k).map_err(|e| format!("alloc A: {e}"))?;
    let b = gpu.alloc_f32(k * n).map_err(|e| format!("alloc B: {e}"))?;
    let c = gpu.alloc_f32(m * n).map_err(|e| format!("alloc C: {e}"))?;

    // Warmup.
    for _ in 0..config.warmup_steps {
        unsafe {
            gpu.gemm_f32(a, b, c, m, n, k, 1.0, 0.0, false, false)
                .map_err(|e| format!("gemm warmup: {e}"))?;
        }
    }
    gpu.synchronize().map_err(|e| format!("sync after warmup: {e}"))?;

    // Timed iterations — take the best.
    let mut best_time = std::time::Duration::MAX;
    let steps = config.bench_steps.max(1);
    for _ in 0..steps {
        let t0 = Instant::now();
        unsafe {
            gpu.gemm_f32(a, b, c, m, n, k, 1.0, 0.0, false, false)
                .map_err(|e| format!("gemm bench: {e}"))?;
        }
        gpu.synchronize().map_err(|e| format!("sync after gemm: {e}"))?;
        let elapsed = t0.elapsed();
        if elapsed < best_time {
            best_time = elapsed;
        }
    }

    let gemm_ms = best_time.as_secs_f64() * 1000.0;
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    let gflops = flops / (best_time.as_secs_f64()) / 1e9;

    println!("  GEMM [{m}x{k}] x [{k}x{n}]: {:.2} ms, {:.1} GFLOPS", gemm_ms, gflops);

    // Free GPU allocations.
    unsafe {
        let _ = gpu.free(a);
        let _ = gpu.free(b);
        let _ = gpu.free(c);
        for ptr in &gpu_ptrs {
            let _ = gpu.free(*ptr);
        }
    }

    Ok(GpuResult {
        gpu_arch,
        wave_size,
        weight_decode_ms: decode_ms,
        total_elements,
        h2d_upload_ms: h2d_ms,
        h2d_bandwidth_gbs: h2d_bandwidth,
        gemm_m: m,
        gemm_n: n,
        gemm_k: k,
        gemm_gflops: gflops,
        gemm_time_ms: gemm_ms,
    })
}

// ── Report formatting ────────────────────────────────────────────────────

/// Format a human-readable parameter count string (e.g. "494M", "1.5B").
fn format_params(params: usize) -> String {
    if params >= 1_000_000_000 {
        format!("{:.1}B", params as f64 / 1e9)
    } else if params >= 1_000_000 {
        format!("{}M", params / 1_000_000)
    } else if params >= 1_000 {
        format!("{}K", params / 1_000)
    } else {
        format!("{params}")
    }
}

/// Format a bytes count as a human-readable string (e.g. "943 MB").
fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.1} GB", bytes as f64 / 1_073_741_824.0)
    } else if bytes >= 1_048_576 {
        format!("{} MB", bytes / 1_048_576)
    } else if bytes >= 1024 {
        format!("{} KB", bytes / 1024)
    } else {
        format!("{bytes} B")
    }
}

/// Format tokenizer throughput with appropriate scale suffix.
fn format_throughput(tokens_per_sec: f64) -> String {
    if tokens_per_sec >= 1_000_000.0 {
        format!("{:.1}M tokens/sec", tokens_per_sec / 1_000_000.0)
    } else if tokens_per_sec >= 1_000.0 {
        format!("{:.1}K tokens/sec", tokens_per_sec / 1_000.0)
    } else {
        format!("{:.0} tokens/sec", tokens_per_sec)
    }
}

/// Print the formatted benchmark report to stdout.
fn print_report(result: &BenchResult, config: &BenchConfig) {
    let mi = &result.model_info;
    let tr = &result.tokenizer;
    let wr = &result.weights;

    let w = 50; // box width (inner)
    let border = "=".repeat(w);

    println!();
    println!("  +{border}+");
    println!("  |{:^w$}|", "IARA Benchmark Report");
    println!("  +{border}+");

    // Model info section.
    println!("  |{:^w$}|", "MODEL");
    println!("  |{:-<w$}|", "");
    println!("  |  {:<20}{:>w2$}  |", "Type:", mi.model_type, w2 = w - 24);
    println!("  |  {:<20}{:>w2$}  |", "Params:", format_params(mi.approx_params), w2 = w - 24);
    println!("  |  {:<20}{:>w2$}  |", "Layers:", mi.num_layers, w2 = w - 24);
    println!("  |  {:<20}{:>w2$}  |", "Hidden:", mi.hidden_size, w2 = w - 24);
    println!(
        "  |  {:<20}{:>w2$}  |",
        "Heads:",
        format!("{} (KV: {})", mi.num_heads, mi.num_kv_heads),
        w2 = w - 24
    );
    println!("  |  {:<20}{:>w2$}  |", "Vocab:", mi.vocab_size, w2 = w - 24);

    // Tokenizer section.
    println!("  +{border}+");
    println!("  |{:^w$}|", "TOKENIZER");
    println!("  |{:-<w$}|", "");
    println!("  |  {:<20}{:>w2$}  |", "Vocab:", format!("{} tokens", tr.vocab_size), w2 = w - 24);
    println!("  |  {:<20}{:>w2$}  |", "Load:", format!("{:.1} ms", tr.load_time_ms), w2 = w - 24);
    println!("  |  {:<20}{:>w2$}  |", "Encode:", format_throughput(tr.tokens_per_sec), w2 = w - 24);
    println!(
        "  |  {:<20}{:>w2$}  |",
        "Input:",
        format!("{} bytes -> {} tokens", tr.total_bytes, tr.total_tokens),
        w2 = w - 24
    );
    println!(
        "  |  {:<20}{:>w2$}  |",
        "Encode time:",
        format!("{:.1} ms", tr.encode_time_ms),
        w2 = w - 24
    );

    // Weights section.
    println!("  +{border}+");
    println!("  |{:^w$}|", "WEIGHTS");
    println!("  |{:-<w$}|", "");
    println!(
        "  |  {:<20}{:>w2$}  |",
        "Size:",
        format!("{} (safetensors)", format_bytes(wr.total_bytes)),
        w2 = w - 24
    );
    println!("  |  {:<20}{:>w2$}  |", "Shards:", wr.num_shards, w2 = w - 24);
    println!("  |  {:<20}{:>w2$}  |", "Tensors:", wr.num_tensors, w2 = w - 24);
    println!("  |  {:<20}{:>w2$}  |", "Parse:", format!("{:.1} ms", wr.parse_time_ms), w2 = w - 24);

    // GPU section.
    println!("  +{border}+");
    if let Some(ref gr) = result.gpu {
        println!("  |{:^w$}|", format!("GPU ({}  wave{})", gr.gpu_arch, gr.wave_size));
        println!("  |{:-<w$}|", "");
        println!("  |  {:<20}{:>w2$}  |", "Weight decode:", format!("{:.0} ms", gr.weight_decode_ms), w2 = w - 24);
        println!("  |  {:<20}{:>w2$}  |", "Elements:", format!("{}", gr.total_elements), w2 = w - 24);
        println!("  |  {:<20}{:>w2$}  |", "H2D upload:", format!("{:.1} ms ({:.1} GB/s)", gr.h2d_upload_ms, gr.h2d_bandwidth_gbs), w2 = w - 24);
        println!("  |  {:<20}{:>w2$}  |", "GEMM size:",
            format!("[{}x{}] x [{}x{}]", gr.gemm_m, gr.gemm_k, gr.gemm_k, gr.gemm_n), w2 = w - 24);
        println!("  |  {:<20}{:>w2$}  |", "GEMM:", format!("{:.2} ms ({:.1} GFLOPS)", gr.gemm_time_ms, gr.gemm_gflops), w2 = w - 24);
    } else {
        println!("  |{:^w$}|", "GPU (not available)");
        println!("  |{:-<w$}|", "");
        println!("  |  {:<w3$}  |", "No AMD GPU / ROCm detected", w3 = w - 4);
    }

    // Config section.
    println!("  +{border}+");
    println!("  |{:^w$}|", "CONFIG");
    println!("  |{:-<w$}|", "");
    println!(
        "  |  {:<20}{:>w2$}  |",
        "Bench:",
        format!("batch={} seq={} steps={}", config.batch_size, config.seq_len, config.bench_steps),
        w2 = w - 24
    );
    println!("  +{border}+");
    println!();
}

// ── CLI entry point ──────────────────────────────────────────────────────

/// Entry point from the CLI dispatcher.
///
/// Validates the model path, runs the benchmark, and prints the report.
/// Exits with a clear error message on failure (never panics on missing files).
pub fn run(args: &BenchArgs) {
    let config = BenchConfig::from_args(args);

    // Validate model directory exists.
    let path = Path::new(&config.model_path);
    if !path.exists() {
        eprintln!("error: model path not found: {}", config.model_path);
        std::process::exit(1);
    }
    if !path.is_dir() {
        eprintln!("error: model path is not a directory: {}", config.model_path);
        eprintln!("hint: provide a HuggingFace model directory containing config.json");
        std::process::exit(1);
    }

    // Check for required files.
    let config_json = path.join("config.json");
    if !config_json.exists() {
        eprintln!("error: config.json not found in {}", config.model_path);
        std::process::exit(1);
    }

    println!("IARA Benchmark");
    println!("  model: {}", config.model_path);
    println!("  steps: {} (warmup: {})", config.bench_steps, config.warmup_steps);
    println!("  batch: {} x seq_len {}", config.batch_size, config.seq_len);
    println!();

    match run_bench(&config) {
        Ok(result) => print_report(&result, &config),
        Err(e) => {
            eprintln!("error: benchmark failed: {e}");
            std::process::exit(1);
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── BenchConfig tests ────────────────────────────────────────────────

    #[test]
    fn bench_config_from_args_defaults() {
        let args = BenchArgs {
            model_path: "/media/llm-data/models/qwen2.5-0.5b".to_string(),
            prompt: BenchArgs::DEFAULT_PROMPT.to_string(),
            n_tokens: 128,
            warmup_steps: 3,
            bench_steps: 10,
            batch_size: 1,
            seq_len: 512,
        };
        let config = BenchConfig::from_args(&args);
        assert_eq!(config.model_path, "/media/llm-data/models/qwen2.5-0.5b");
        assert_eq!(config.n_tokens, 128);
        assert_eq!(config.warmup_steps, 3);
        assert_eq!(config.bench_steps, 10);
        assert_eq!(config.batch_size, 1);
        assert_eq!(config.seq_len, 512);
        assert!(!config.prompt.is_empty());
    }

    #[test]
    fn bench_config_from_args_custom() {
        let args = BenchArgs {
            model_path: "/my/model".to_string(),
            prompt: "Hello world".to_string(),
            n_tokens: 256,
            warmup_steps: 5,
            bench_steps: 20,
            batch_size: 4,
            seq_len: 1024,
        };
        let config = BenchConfig::from_args(&args);
        assert_eq!(config.model_path, "/my/model");
        assert_eq!(config.prompt, "Hello world");
        assert_eq!(config.n_tokens, 256);
        assert_eq!(config.warmup_steps, 5);
        assert_eq!(config.bench_steps, 20);
        assert_eq!(config.batch_size, 4);
        assert_eq!(config.seq_len, 1024);
    }

    #[test]
    fn bench_config_default_test_values() {
        let config = BenchConfig::default_test();
        assert_eq!(config.n_tokens, 128);
        assert_eq!(config.warmup_steps, 3);
        assert_eq!(config.bench_steps, 10);
        assert_eq!(config.batch_size, 1);
        assert_eq!(config.seq_len, 512);
    }

    // ── Formatting tests ─────────────────────────────────────────────────

    #[test]
    fn format_params_millions() {
        assert_eq!(format_params(494_000_000), "494M");
        assert_eq!(format_params(1_500_000_000), "1.5B");
        assert_eq!(format_params(7_000_000_000), "7.0B");
    }

    #[test]
    fn format_params_small() {
        assert_eq!(format_params(500_000), "500K");
        assert_eq!(format_params(42), "42");
    }

    #[test]
    fn format_bytes_scales() {
        assert_eq!(format_bytes(500), "500 B");
        assert_eq!(format_bytes(2048), "2 KB");
        assert_eq!(format_bytes(943_718_400), "900 MB");
        assert_eq!(format_bytes(2_147_483_648), "2.0 GB");
    }

    #[test]
    fn format_throughput_scales() {
        assert_eq!(format_throughput(500.0), "500 tokens/sec");
        assert_eq!(format_throughput(50_000.0), "50.0K tokens/sec");
        assert_eq!(format_throughput(1_200_000.0), "1.2M tokens/sec");
    }

    // ── Error path tests ─────────────────────────────────────────────────

    #[test]
    fn run_bench_missing_config() {
        let config = BenchConfig {
            model_path: "/nonexistent/model/dir".to_string(),
            prompt: "test".to_string(),
            n_tokens: 1,
            warmup_steps: 0,
            bench_steps: 1,
            batch_size: 1,
            seq_len: 64,
        };
        let result = run_bench(&config);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.contains("config.json"),
            "error should mention config.json: {err}"
        );
    }

    #[test]
    fn bench_tokenizer_missing_file() {
        let result = bench_tokenizer("/nonexistent/tokenizer.json", "hello");
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.contains("not found"),
            "error should mention file not found: {err}"
        );
    }

    #[test]
    fn bench_weights_missing_dir() {
        let result = bench_weights("/nonexistent/model/dir");
        assert!(result.is_err());
    }
}
