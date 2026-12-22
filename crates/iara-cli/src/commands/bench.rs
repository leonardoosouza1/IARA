//! `iara bench` — full benchmark suite: inference, kernels, memory, tokenizer.
//!
//! Phases (in `run_bench` order), for HF folders on the f32 engine; GGUF files,
//! `--format`/`--quantize` and Qwen3 go to `bench_quant`:
//! 1. **Config** — parse config.json.
//! 2. **Tokenizer** — encode throughput (tokens/sec).
//! 3. **Weights** — read the safetensors headers.
//! 4. **GPU** — device info, GEMM GFLOPS, H2D bandwidth.
//! 5. **Inference** — end-to-end token generation (tok/s, TTFT, percentiles).
//! 6. **Kernels** — GEMM/GEMV/softmax/RMSNorm/RoPE/embed at multiple sizes.
//! 7. **Memory** — estimated VRAM breakdown (computed, not measured).
//! Then the report, with JSON persistence and delta comparison (`--save`).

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
#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub model_path: String,
    pub prompt: String,
    pub n_tokens: usize,
    pub warmup_steps: usize,
    pub bench_steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
}

impl BenchConfig {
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

// ── Result structs ───────────────────────────────────────────────────────

/// Results from the full benchmark suite.
#[derive(Debug)]
pub struct BenchResult {
    pub model_info: ModelInfo,
    pub tokenizer: TokenizerResult,
    pub gpu: Option<GpuResult>,
    pub inference: Option<InferenceResult>,
    pub kernels: Option<KernelResults>,
    pub memory: Option<MemoryResult>,
}

#[derive(Debug)]
pub struct ModelInfo {
    pub model_type: String,
    pub approx_params: usize,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub vocab_size: usize,
}

#[derive(Debug)]
pub struct TokenizerResult {
    pub vocab_size: usize,
    pub tokens_per_sec: f64,
    pub load_time_ms: f64,
}

#[derive(Debug)]
pub struct GpuResult {
    pub gpu_arch: String,
    pub gpu_name: String,
    pub wave_size: u32,
    pub vram_total_mb: usize,
    pub vram_free_mb: usize,
    pub h2d_upload_ms: f64,
    pub h2d_bandwidth_gbs: f64,
    pub gemm_gflops: f64,
}

#[derive(Debug)]
pub struct InferenceResult {
    pub n_tokens: usize,
    pub runs: usize,
    pub ttft_ms: f64,
    pub tok_s_mean: f64,
    pub tok_s_p50: f64,
    pub tok_s_p95: f64,
    pub tok_s_p99: f64,
    pub tok_s_min: f64,
    pub tok_s_max: f64,
}

#[derive(Debug)]
pub struct KernelResults {
    pub gemm: Vec<KernelBench>,
    pub gemv: Vec<KernelBench>,
    pub softmax: Vec<KernelBench>,
    pub rms_norm: Vec<KernelBench>,
    pub rope: Vec<KernelBench>,
    pub embed: Vec<KernelBench>,
    pub bandwidth: BandwidthResult,
}

#[derive(Debug)]
pub struct KernelBench {
    pub label: String,
    pub time_ms: f64,
    pub gflops: f64,
    pub gbs: f64,
}

#[derive(Debug)]
pub struct BandwidthResult {
    pub h2d_gbs: f64,
    pub d2h_gbs: f64,
    pub d2d_gbs: f64,
    pub h2d_size_mb: f64,
}

#[derive(Debug)]
pub struct MemoryResult {
    pub weights_mb: f64,
    pub kv_cache_mb: f64,
    pub buffers_mb: f64,
    pub total_mb: f64,
    pub vram_total_mb: f64,
    pub utilization_pct: f64,
}

// ── Bench runner ─────────────────────────────────────────────────────────

pub fn run_bench(config: &BenchConfig) -> Result<BenchResult, String> {
    // Phase 1: Load model config.
    let config_path = format!("{}/config.json", config.model_path);
    let hf_config = HfModelConfig::from_file(&config_path)
        .map_err(|e| format!("failed to load config.json: {e}"))?;
    if hf_config.model_type == "qwen3" {
        // The f32 engine has no q/k norm: it would time a different model.
        return Err("qwen3 runs on the quantised engine only (`iara bench` routes it there; \
                    the f32 suite has no q/k norm)".into());
    }

    let model_info = ModelInfo {
        model_type: hf_config.model_type.clone(),
        approx_params: hf_config.approx_params(),
        num_layers: hf_config.num_hidden_layers,
        hidden_size: hf_config.hidden_size,
        num_heads: hf_config.num_attention_heads,
        num_kv_heads: hf_config.num_key_value_heads,
        vocab_size: hf_config.vocab_size,
    };

    // Phase 2: Tokenizer throughput.
    let tokenizer_path = format!("{}/tokenizer.json", config.model_path);
    let tokenizer_result = bench_tokenizer(&tokenizer_path, &config.prompt)?;

    // Phase 3: Weight loading.
    bench_weights(&config.model_path)?;

    // Phase 4: GPU benchmark.
    let gpu_result = match bench_gpu(&config.model_path, config) {
        Ok(r) => Some(r),
        Err(e) => {
            println!("  [GPU bench skipped: {e}]");
            None
        }
    };

    // Phase 5: Inference benchmark (requires full model load).
    let inference_result = match bench_inference(&config.model_path, config) {
        Ok(r) => Some(r),
        Err(e) => {
            println!("  [inference bench skipped: {e}]");
            None
        }
    };

    // Phase 6: Kernel microbenchmarks.
    let kernel_results = match bench_kernels(&hf_config) {
        Ok(r) => Some(r),
        Err(e) => {
            println!("  [kernel bench skipped: {e}]");
            None
        }
    };

    // Phase 7: Memory accounting.
    let memory_result = match bench_memory(&config.model_path, &hf_config) {
        Ok(r) => Some(r),
        Err(e) => {
            println!("  [memory bench skipped: {e}]");
            None
        }
    };

    Ok(BenchResult {
        model_info,
        tokenizer: tokenizer_result,
        gpu: gpu_result,
        inference: inference_result,
        kernels: kernel_results,
        memory: memory_result,
    })
}

// ── Tokenizer bench ─────────────────────────────────────────────────────

fn bench_tokenizer(tokenizer_path: &str, prompt: &str) -> Result<TokenizerResult, String> {
    if !Path::new(tokenizer_path).exists() {
        return Err(format!("tokenizer.json not found: {tokenizer_path}"));
    }

    let load_start = Instant::now();
    let tokenizer = BpeTokenizer::from_file(tokenizer_path)
        .map_err(|e| format!("failed to load tokenizer: {e}"))?;
    let load_time = load_start.elapsed();

    let vocab_size = tokenizer.vocab_size();

    let large_text = prompt.repeat(1000);

    let _ = tokenizer.encode(&large_text);

    let mut best_time = std::time::Duration::MAX;
    let mut total_tokens = 0;
    for _ in 0..3 {
        let t = Instant::now();
        let ids = tokenizer.encode(&large_text);
        let elapsed = t.elapsed();
        total_tokens = ids.len();
        if elapsed < best_time {
            best_time = elapsed;
        }
    }

    let tokens_per_sec = if best_time.as_secs_f64() > 0.0 {
        total_tokens as f64 / best_time.as_secs_f64()
    } else {
        0.0
    };

    Ok(TokenizerResult {
        vocab_size,
        tokens_per_sec,
        load_time_ms: load_time.as_secs_f64() * 1000.0,
    })
}

// ── Weights bench ───────────────────────────────────────────────────────

fn bench_weights(model_dir: &str) -> Result<(), String> {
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

    let mut total_bytes: u64 = 0;
    for shard in &shards {
        let meta = std::fs::metadata(shard)
            .map_err(|e| format!("cannot stat {shard}: {e}"))?;
        total_bytes += meta.len();
    }

    let parse_start = Instant::now();
    let mut num_tensors = 0;
    for shard in &shards {
        let sf = SafetensorsFile::open(Path::new(shard))
            .map_err(|e| format!("failed to open {shard}: {e}"))?;
        num_tensors += sf.len();
    }
    let parse_time = parse_start.elapsed();

    println!("  files: {:.1} MB in {} shards, {num_tensors} tensors, headers read in {:.1} ms",
        total_bytes as f64 / 1_048_576.0, shards.len(), parse_time.as_secs_f64() * 1000.0);
    Ok(())
}

// ── GPU bench ───────────────────────────────────────────────────────────

fn bench_gpu(model_dir: &str, config: &BenchConfig) -> Result<GpuResult, String> {
    let gpu_arch = iara_kernels::GPU_ARCH.to_string();
    let wave_size = iara_kernels::WAVE_SIZE;

    let dev_info = iara_hip::device_info(0)
        .map_err(|e| format!("device_info failed: {e}"))?;

    println!("  GPU: {} ({}, wave{})", dev_info.name, gpu_arch, wave_size);

    let gpu = GpuContext::new(0, iara_kernels::MODULES, wave_size)
        .map_err(|e| format!("GpuContext init failed: {e}"))?;

    let loader = HfLoader::new(model_dir)
        .map_err(|e| format!("HfLoader::new failed: {e}"))?;

    let decode_start = Instant::now();
    let weights = loader.load_weights()
        .map_err(|e| format!("load_weights failed: {e}"))?;
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

    let total_elements: usize = weights.values().map(|v| v.len()).sum();
    let total_bytes_f32 = (total_elements * 4) as f64;

    println!("  weights: {} tensors, {} elements ({:.1} MB) in {:.0} ms",
        weights.len(), total_elements,
        total_bytes_f32 / 1_048_576.0, decode_ms);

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
    println!("  H2D: {:.1} ms ({:.1} GB/s)", h2d_ms, h2d_bandwidth);

    // GEMM benchmark at model's hidden dim.
    let hf_config = loader.config();
    let m = config.batch_size * config.seq_len;
    let n = hf_config.hidden_size;
    let k = hf_config.hidden_size;

    let a = gpu.alloc_f32(m * k).map_err(|e| format!("alloc A: {e}"))?;
    let b = gpu.alloc_f32(k * n).map_err(|e| format!("alloc B: {e}"))?;
    let c = gpu.alloc_f32(m * n).map_err(|e| format!("alloc C: {e}"))?;

    for _ in 0..config.warmup_steps {
        unsafe {
            gpu.gemm_f32(a, b, c, m, n, k, 1.0, 0.0, false, false)
                .map_err(|e| format!("gemm warmup: {e}"))?;
        }
    }
    gpu.synchronize().map_err(|e| format!("sync after warmup: {e}"))?;

    let mut best_time = std::time::Duration::MAX;
    for _ in 0..config.bench_steps.max(1) {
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
    let gflops = flops / best_time.as_secs_f64() / 1e9;

    println!("  GEMM [{m}x{k}]x[{k}x{n}]: {:.2} ms, {:.1} GFLOPS", gemm_ms, gflops);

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
        gpu_name: dev_info.name.clone(),
        wave_size,
        vram_total_mb: dev_info.total_mem / (1024 * 1024),
        vram_free_mb: dev_info.free_mem / (1024 * 1024),
        h2d_upload_ms: h2d_ms,
        h2d_bandwidth_gbs: h2d_bandwidth,
        gemm_gflops: gflops,
    })
}

// ── Inference bench ─────────────────────────────────────────────────────

fn bench_inference(model_dir: &str, config: &BenchConfig) -> Result<InferenceResult, String> {
    use iara_serve::ModelServer;
    use iara_serve::generate::GenerateConfig;

    println!("  inference: loading model for end-to-end generation...");
    let mut server = ModelServer::load(Path::new(model_dir))
        .map_err(|e| format!("model load failed: {e}"))?;

    let gen_config = GenerateConfig {
        max_tokens: config.n_tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 42,
        stop_token: None,
        lookup: false,
        sampling: None,
        stops: Vec::new(),
    };

    let prompt = "The theory of relativity explains that";
    let runs = config.bench_steps.max(3);

    // Warmup.
    for _ in 0..config.warmup_steps.max(1) {
        let _ = server.complete(prompt, &gen_config);
    }

    // Measure TTFT: single-token generation.
    let ttft_config = GenerateConfig {
        max_tokens: 1,
        ..gen_config.clone()
    };
    let t0 = Instant::now();
    let _ = server.complete(prompt, &ttft_config);
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Measure tok/s across multiple runs.
    let mut all_tok_s: Vec<f64> = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        let result = server.complete(prompt, &gen_config);
        let elapsed = t0.elapsed().as_secs_f64();
        let n = result.completion_tokens;
        if n > 0 && elapsed > 0.0 {
            all_tok_s.push(n as f64 / elapsed);
        }
    }

    if all_tok_s.is_empty() {
        return Err("no valid inference runs".to_string());
    }

    all_tok_s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mean = all_tok_s.iter().sum::<f64>() / all_tok_s.len() as f64;
    let p50 = percentile(&all_tok_s, 50.0);
    let p95 = percentile(&all_tok_s, 95.0);
    let p99 = percentile(&all_tok_s, 99.0);
    let min = all_tok_s[0];
    let max = all_tok_s[all_tok_s.len() - 1];

    println!("  inference: {runs} runs, {:.1} tok/s mean, {:.1} TTFT ms",
        mean, ttft_ms);

    Ok(InferenceResult {
        n_tokens: config.n_tokens,
        runs,
        ttft_ms,
        tok_s_mean: mean,
        tok_s_p50: p50,
        tok_s_p95: p95,
        tok_s_p99: p99,
        tok_s_min: min,
        tok_s_max: max,
    })
}

// ── Kernel microbenchmarks ──────────────────────────────────────────────

fn bench_kernels(hf_config: &HfModelConfig) -> Result<KernelResults, String> {
    let wave_size = iara_kernels::WAVE_SIZE;
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, wave_size)
        .map_err(|e| format!("GpuContext init failed: {e}"))?;

    let d = hf_config.hidden_size;

    // ── GEMM at multiple sizes ──
    let gemm_sizes: Vec<(usize, usize, usize)> = vec![
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (d, d, d),              // model hidden dim squared
        (1, d, d),              // decode-step GEMV-like via GEMM
        (d, 4 * d, d),          // MLP up projection
    ];

    let gemm = bench_gemm_sizes(&gpu, &gemm_sizes, 3, 10)?;

    // ── GEMV (M=1) at model-relevant sizes ──
    let gemv_sizes: Vec<(usize, usize)> = vec![
        (d, d),
        (d, 4 * d),
        (4 * d, d),
        (hf_config.vocab_size, d),
    ];

    let gemv = bench_gemv_sizes(&gpu, &gemv_sizes, 3, 10)?;

    // ── Softmax ──
    let softmax = bench_softmax_sizes(&mut gpu, d, hf_config, 3, 10)?;

    // ── RMSNorm ──
    let rms_norm = bench_rmsnorm_sizes(&mut gpu, d, 3, 10)?;

    // ── RoPE ──
    let rope = bench_rope_sizes(&mut gpu, hf_config, 3, 10)?;

    // ── Embed ──
    let embed = bench_embed_sizes(&mut gpu, hf_config, 3, 10)?;

    // ── Bandwidth ──
    let bandwidth = bench_bandwidth(&gpu)?;

    Ok(KernelResults { gemm, gemv, softmax, rms_norm, rope, embed, bandwidth })
}

fn bench_gemm_sizes(
    gpu: &GpuContext,
    sizes: &[(usize, usize, usize)],
    warmup: usize,
    steps: usize,
) -> Result<Vec<KernelBench>, String> {
    let mut results = Vec::new();
    for &(m, n, k) in sizes {
        if m == 0 || n == 0 || k == 0 { continue; }
        let a = gpu.alloc_f32(m * k).map_err(|e| format!("alloc: {e}"))?;
        let b = gpu.alloc_f32(k * n).map_err(|e| format!("alloc: {e}"))?;
        let c = gpu.alloc_f32(m * n).map_err(|e| format!("alloc: {e}"))?;

        for _ in 0..warmup {
            unsafe { gpu.gemm_f32(a, b, c, m, n, k, 1.0, 0.0, false, false).ok(); }
        }
        gpu.synchronize().ok();

        let mut best = std::time::Duration::MAX;
        for _ in 0..steps {
            let t = Instant::now();
            unsafe { gpu.gemm_f32(a, b, c, m, n, k, 1.0, 0.0, false, false).ok(); }
            gpu.synchronize().ok();
            let e = t.elapsed();
            if e < best { best = e; }
        }

        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        let secs = best.as_secs_f64();
        let gflops = if secs > 0.0 { flops / secs / 1e9 } else { 0.0 };
        let bytes_moved = ((m * k + k * n + m * n) * 4) as f64;
        let gbs = if secs > 0.0 { bytes_moved / secs / 1e9 } else { 0.0 };

        results.push(KernelBench {
            label: format!("GEMM {m}x{n}x{k}"),
            time_ms: secs * 1000.0,
            gflops,
            gbs,
        });

        unsafe { let _ = gpu.free(a); let _ = gpu.free(b); let _ = gpu.free(c); }
    }
    Ok(results)
}

fn bench_gemv_sizes(
    gpu: &GpuContext,
    sizes: &[(usize, usize)],
    warmup: usize,
    steps: usize,
) -> Result<Vec<KernelBench>, String> {
    let mut results = Vec::new();
    for &(n, k) in sizes {
        if n == 0 || k == 0 { continue; }
        let a = gpu.alloc_f32(n * k).map_err(|e| format!("alloc: {e}"))?;
        let x = gpu.alloc_f32(k).map_err(|e| format!("alloc: {e}"))?;
        let y = gpu.alloc_f32(n).map_err(|e| format!("alloc: {e}"))?;

        // Use GEMM with M=1 as GEMV baseline.
        for _ in 0..warmup {
            unsafe { gpu.gemm_f32(x, a, y, 1, n, k, 1.0, 0.0, false, true).ok(); }
        }
        gpu.synchronize().ok();

        let mut best = std::time::Duration::MAX;
        for _ in 0..steps {
            let t = Instant::now();
            unsafe { gpu.gemm_f32(x, a, y, 1, n, k, 1.0, 0.0, false, true).ok(); }
            gpu.synchronize().ok();
            let e = t.elapsed();
            if e < best { best = e; }
        }

        let flops = 2.0 * n as f64 * k as f64;
        let secs = best.as_secs_f64();
        let gflops = if secs > 0.0 { flops / secs / 1e9 } else { 0.0 };
        let bytes_moved = ((n * k + k + n) * 4) as f64;
        let gbs = if secs > 0.0 { bytes_moved / secs / 1e9 } else { 0.0 };

        results.push(KernelBench {
            label: format!("GEMV 1x{n} @ {k}"),
            time_ms: secs * 1000.0,
            gflops,
            gbs,
        });

        unsafe { let _ = gpu.free(a); let _ = gpu.free(x); let _ = gpu.free(y); }
    }
    Ok(results)
}

fn bench_softmax_sizes(
    gpu: &mut GpuContext,
    _d: usize,
    hf_config: &HfModelConfig,
    warmup: usize,
    steps: usize,
) -> Result<Vec<KernelBench>, String> {
    let mut results = Vec::new();

    for &vocab in &[1024usize, 4096, hf_config.vocab_size] {
        let x = gpu.alloc_f32(vocab).map_err(|e| format!("alloc: {e}"))?;
        let y = gpu.alloc_f32(vocab).map_err(|e| format!("alloc: {e}"))?;

        for _ in 0..warmup {
            unsafe { gpu.softmax_fwd(x, y, vocab, 1.0).ok(); }
        }
        gpu.synchronize().ok();

        let mut best = std::time::Duration::MAX;
        for _ in 0..steps {
            let t = Instant::now();
            unsafe { gpu.softmax_fwd(x, y, vocab, 1.0).ok(); }
            gpu.synchronize().ok();
            let e = t.elapsed();
            if e < best { best = e; }
        }

        let secs = best.as_secs_f64();
        let bytes_moved = (vocab * 4 * 2) as f64;
        let gbs = if secs > 0.0 { bytes_moved / secs / 1e9 } else { 0.0 };

        results.push(KernelBench {
            label: format!("softmax V={vocab}"),
            time_ms: secs * 1000.0,
            gflops: 0.0,
            gbs,
        });

        unsafe { let _ = gpu.free(x); let _ = gpu.free(y); }
    }
    Ok(results)
}

fn bench_rmsnorm_sizes(
    gpu: &mut GpuContext,
    d: usize,
    warmup: usize,
    steps: usize,
) -> Result<Vec<KernelBench>, String> {
    let mut results = Vec::new();

    for &rows in &[1usize, 32, 128, 512] {
        let n = rows * d;
        let x = gpu.alloc_f32(n).map_err(|e| format!("alloc: {e}"))?;
        let w = gpu.alloc_f32(d).map_err(|e| format!("alloc: {e}"))?;
        let y = gpu.alloc_f32(n).map_err(|e| format!("alloc: {e}"))?;
        let rstd = gpu.alloc_f32(rows).map_err(|e| format!("alloc: {e}"))?;

        for _ in 0..warmup {
            unsafe { gpu.rms_norm_fwd(x, y, w, rstd, rows, d, 1e-6).ok(); }
        }
        gpu.synchronize().ok();

        let mut best = std::time::Duration::MAX;
        for _ in 0..steps {
            let t = Instant::now();
            unsafe { gpu.rms_norm_fwd(x, y, w, rstd, rows, d, 1e-6).ok(); }
            gpu.synchronize().ok();
            let e = t.elapsed();
            if e < best { best = e; }
        }

        let secs = best.as_secs_f64();
        let bytes_moved = ((n + d + n) * 4) as f64;
        let gbs = if secs > 0.0 { bytes_moved / secs / 1e9 } else { 0.0 };

        results.push(KernelBench {
            label: format!("rmsnorm {rows}x{d}"),
            time_ms: secs * 1000.0,
            gflops: 0.0,
            gbs,
        });

        unsafe { let _ = gpu.free(x); let _ = gpu.free(w); let _ = gpu.free(y); let _ = gpu.free(rstd); }
    }
    Ok(results)
}

fn bench_rope_sizes(
    gpu: &mut GpuContext,
    hf_config: &HfModelConfig,
    warmup: usize,
    steps: usize,
) -> Result<Vec<KernelBench>, String> {
    let mut results = Vec::new();
    let d_head = hf_config.hidden_size / hf_config.num_attention_heads;
    let half = d_head / 2;

    for &seq in &[1usize, 32, 128, 512] {
        let nh = hf_config.num_attention_heads;
        let batch = 1usize;
        let n_elements = batch * seq * nh * d_head;
        let q = gpu.alloc_f32(n_elements).map_err(|e| format!("alloc: {e}"))?;
        let cos = gpu.alloc_f32(seq * half).map_err(|e| format!("alloc: {e}"))?;
        let sin = gpu.alloc_f32(seq * half).map_err(|e| format!("alloc: {e}"))?;

        for _ in 0..warmup {
            unsafe { gpu.rope_fwd(q, cos, sin, batch, seq, nh, d_head).ok(); }
        }
        gpu.synchronize().ok();

        let mut best = std::time::Duration::MAX;
        for _ in 0..steps {
            let t = Instant::now();
            unsafe { gpu.rope_fwd(q, cos, sin, batch, seq, nh, d_head).ok(); }
            gpu.synchronize().ok();
            let e = t.elapsed();
            if e < best { best = e; }
        }

        let secs = best.as_secs_f64();
        let bytes_moved = (n_elements * 4 * 2 + seq * half * 4 * 2) as f64;
        let gbs = if secs > 0.0 { bytes_moved / secs / 1e9 } else { 0.0 };

        results.push(KernelBench {
            label: format!("rope {seq}x{nh}x{d_head}"),
            time_ms: secs * 1000.0,
            gflops: 0.0,
            gbs,
        });

        unsafe { let _ = gpu.free(q); let _ = gpu.free(cos); let _ = gpu.free(sin); }
    }
    Ok(results)
}

fn bench_embed_sizes(
    gpu: &mut GpuContext,
    hf_config: &HfModelConfig,
    warmup: usize,
    steps: usize,
) -> Result<Vec<KernelBench>, String> {
    let mut results = Vec::new();
    let vocab = hf_config.vocab_size;
    let d = hf_config.hidden_size;

    let table = gpu.alloc_f32(vocab * d).map_err(|e| format!("alloc: {e}"))?;
    let null_pos = GpuPtr::null();

    for &seq in &[1usize, 32, 128, 512] {
        let ids = gpu.alloc_i32(seq).map_err(|e| format!("alloc: {e}"))?;
        let out = gpu.alloc_f32(seq * d).map_err(|e| format!("alloc: {e}"))?;

        for _ in 0..warmup {
            unsafe { gpu.embed_fwd(ids, table, null_pos, out, seq, 0, d).ok(); }
        }
        gpu.synchronize().ok();

        let mut best = std::time::Duration::MAX;
        for _ in 0..steps {
            let t = Instant::now();
            unsafe { gpu.embed_fwd(ids, table, null_pos, out, seq, 0, d).ok(); }
            gpu.synchronize().ok();
            let e = t.elapsed();
            if e < best { best = e; }
        }

        let secs = best.as_secs_f64();
        let bytes_moved = (seq * d * 4 + seq * 4) as f64;
        let gbs = if secs > 0.0 { bytes_moved / secs / 1e9 } else { 0.0 };

        results.push(KernelBench {
            label: format!("embed {seq}x{d} (V={vocab})"),
            time_ms: secs * 1000.0,
            gflops: 0.0,
            gbs,
        });

        unsafe { let _ = gpu.free(ids); let _ = gpu.free(out); }
    }

    unsafe { let _ = gpu.free(table); }
    Ok(results)
}

fn bench_bandwidth(gpu: &GpuContext) -> Result<BandwidthResult, String> {
    let n_mb = 64.0;
    let n_elements = (n_mb * 1_048_576.0 / 4.0) as usize;
    let host_data = vec![1.0f32; n_elements];

    let d1 = gpu.alloc_f32(n_elements).map_err(|e| format!("alloc: {e}"))?;
    let d2 = gpu.alloc_f32(n_elements).map_err(|e| format!("alloc: {e}"))?;

    // H2D
    let warmup_runs = 2;
    for _ in 0..warmup_runs {
        unsafe { gpu.copy_h2d(&host_data, d1).ok(); }
    }
    gpu.synchronize().ok();

    let t = Instant::now();
    for _ in 0..5 {
        unsafe { gpu.copy_h2d(&host_data, d1).ok(); }
    }
    gpu.synchronize().ok();
    let h2d_secs = t.elapsed().as_secs_f64() / 5.0;
    let h2d_gbs = (n_elements * 4) as f64 / h2d_secs / 1e9;

    // D2H
    let mut host_out = vec![0.0f32; n_elements];
    for _ in 0..warmup_runs {
        unsafe { gpu.copy_d2h(d1, &mut host_out).ok(); }
    }
    gpu.synchronize().ok();

    let t = Instant::now();
    for _ in 0..5 {
        unsafe { gpu.copy_d2h(d1, &mut host_out).ok(); }
    }
    gpu.synchronize().ok();
    let d2h_secs = t.elapsed().as_secs_f64() / 5.0;
    let d2h_gbs = (n_elements * 4) as f64 / d2h_secs / 1e9;

    // D2D
    for _ in 0..warmup_runs {
        unsafe { gpu.copy_d2d(d1, d2, n_elements * 4).ok(); }
    }
    gpu.synchronize().ok();

    let t = Instant::now();
    for _ in 0..5 {
        unsafe { gpu.copy_d2d(d1, d2, n_elements * 4).ok(); }
    }
    gpu.synchronize().ok();
    let d2d_secs = t.elapsed().as_secs_f64() / 5.0;
    let d2d_gbs = (n_elements * 4) as f64 / d2d_secs / 1e9;

    unsafe { let _ = gpu.free(d1); let _ = gpu.free(d2); }

    Ok(BandwidthResult {
        h2d_gbs,
        d2h_gbs,
        d2d_gbs,
        h2d_size_mb: n_mb,
    })
}

// ── Memory bench ────────────────────────────────────────────────────────

fn bench_memory(_model_dir: &str, hf_config: &HfModelConfig) -> Result<MemoryResult, String> {
    let (_, total) = iara_hip::mem_info()
        .map_err(|e| format!("mem_info failed: {e}"))?;

    // Weight memory: total params * 4 bytes (f32).
    let n_params = hf_config.approx_params();
    let weights_mb = (n_params * 4) as f64 / 1_048_576.0;

    // KV cache memory estimate.
    let n_layers = hf_config.num_hidden_layers;
    let d_head = hf_config.hidden_size / hf_config.num_attention_heads;
    let n_kv = hf_config.num_key_value_heads;
    let max_seq = 2048usize.min(hf_config.max_position_embeddings); // cap for estimate
    // Per layer: 2 (K+V) * max_seq * n_kv * d_head * 4 bytes
    let kv_per_layer = 2 * max_seq * n_kv * d_head * 4;
    let kv_cache_mb = (n_layers * kv_per_layer) as f64 / 1_048_576.0;

    // Activation buffer estimate (single forward pass).
    // Rough: batch * seq * d_model * 4 bytes * ~6 (activations in flight)
    let batch = 1usize;
    let seq = 128usize;
    let d = hf_config.hidden_size;
    let buffers_mb = (batch * seq * d * 4 * 6) as f64 / 1_048_576.0;

    let total_mb = weights_mb + kv_cache_mb + buffers_mb;
    let vram_total_mb = total as f64 / 1_048_576.0;
    let utilization_pct = total_mb / vram_total_mb * 100.0;

    // After-load free VRAM is estimated (we don't want to load model twice).

    Ok(MemoryResult {
        weights_mb,
        kv_cache_mb,
        buffers_mb,
        total_mb,
        vram_total_mb,
        utilization_pct,
    })
}

// ── Report formatting ───────────────────────────────────────────────────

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

fn format_throughput(tokens_per_sec: f64) -> String {
    if tokens_per_sec >= 1_000_000.0 {
        format!("{:.1}M tok/s", tokens_per_sec / 1_000_000.0)
    } else if tokens_per_sec >= 1_000.0 {
        format!("{:.1}K tok/s", tokens_per_sec / 1_000.0)
    } else {
        format!("{:.0} tok/s", tokens_per_sec)
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() { return 0.0; }
    if sorted.len() == 1 { return sorted[0]; }
    let idx = (p / 100.0 * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn delta_str(current: f64, previous: f64) -> String {
    if previous == 0.0 { return String::new(); }
    let pct = ((current - previous) / previous) * 100.0;
    if pct > 1.0 {
        format!(" (+{pct:.1}%)")
    } else if pct < -1.0 {
        format!(" ({pct:.1}%)")
    } else {
        String::new()
    }
}

fn print_report(result: &BenchResult, _config: &BenchConfig, prev: &Option<PrevResult>) {
    let mi = &result.model_info;
    let tr = &result.tokenizer;

    println!();
    println!("╔══════════════════════════════════════════════════════╗");
    println!("║            IARA Benchmark Suite                     ║");
    println!("╠══════════════════════════════════════════════════════╣");

    // Model.
    println!("║ MODEL                                               ║");
    println!("║  Type:    {:<43}║", mi.model_type);
    println!("║  Params:  {:<43}║", format_params(mi.approx_params));
    println!("║  Layers:  {:<43}║", mi.num_layers);
    println!("║  Hidden:  {:<43}║", mi.hidden_size);
    println!("║  Heads:   {:<43}║", format!("{} (KV: {})", mi.num_heads, mi.num_kv_heads));
    println!("║  Vocab:   {:<43}║", mi.vocab_size);

    // Tokenizer.
    println!("╠══════════════════════════════════════════════════════╣");
    println!("║ TOKENIZER                                           ║");
    println!("║  Vocab:   {:<43}║", format!("{} tokens", tr.vocab_size));
    println!("║  Load:    {:<43}║", format!("{:.1} ms", tr.load_time_ms));
    println!("║  Encode:  {:<43}║", format_throughput(tr.tokens_per_sec));

    // GPU.
    println!("╠══════════════════════════════════════════════════════╣");
    if let Some(ref gr) = result.gpu {
        println!("║ GPU: {} (wave{})                           ║", gr.gpu_arch, gr.wave_size);
        println!("║  Device:  {:<43}║", gr.gpu_name);
        println!("║  VRAM:    {:<43}║",
            format!("{} MB free / {} MB total", gr.vram_free_mb, gr.vram_total_mb));
        println!("║  H2D:     {:<43}║",
            format!("{:.1} GB/s ({:.1} ms)", gr.h2d_bandwidth_gbs, gr.h2d_upload_ms));
        let gemm_delta = prev.as_ref().map_or(String::new(), |p| delta_str(gr.gemm_gflops, p.gemm_gflops));
        println!("║  GEMM:    {:<43}║",
            format!("{:.1} GFLOPS{gemm_delta}", gr.gemm_gflops));
    } else {
        println!("║ GPU: not available                                  ║");
    }

    // Inference.
    println!("╠══════════════════════════════════════════════════════╣");
    if let Some(ref ir) = result.inference {
        let tok_delta = prev.as_ref().map_or(String::new(), |p| delta_str(ir.tok_s_mean, p.tok_s_mean));
        println!("║ INFERENCE ({} runs x {} tokens)                    ║", ir.runs, ir.n_tokens);
        println!("║  tok/s mean: {:<40}║", format!("{:.1}{tok_delta}", ir.tok_s_mean));
        println!("║  tok/s p50:  {:<40}║", format!("{:.1}", ir.tok_s_p50));
        println!("║  tok/s p95:  {:<40}║", format!("{:.1}", ir.tok_s_p95));
        println!("║  tok/s p99:  {:<40}║", format!("{:.1}", ir.tok_s_p99));
        println!("║  tok/s range:{:<40}║", format!("{:.1} — {:.1}", ir.tok_s_min, ir.tok_s_max));
        let ttft_delta = prev.as_ref().map_or(String::new(), |p| delta_str(p.ttft_ms, ir.ttft_ms)); // inverted: lower is better
        println!("║  TTFT:       {:<40}║", format!("{:.1} ms{ttft_delta}", ir.ttft_ms));
    } else {
        println!("║ INFERENCE: skipped                                  ║");
    }

    // Kernels.
    if let Some(ref kr) = result.kernels {
        println!("╠══════════════════════════════════════════════════════╣");
        println!("║ KERNELS                                             ║");

        for kb in &kr.gemm {
            if kb.gflops > 0.0 {
                println!("║  {:<18} {:.2} ms  {:.1} GFLOPS  {:.1} GB/s ║",
                    kb.label, kb.time_ms, kb.gflops, kb.gbs);
            }
        }
        for kb in &kr.gemv {
            println!("║  {:<18} {:.3} ms  {:.1} GFLOPS  {:.1} GB/s ║",
                kb.label, kb.time_ms, kb.gflops, kb.gbs);
        }
        for kb in &kr.softmax {
            println!("║  {:<18} {:.3} ms            {:.1} GB/s ║",
                kb.label, kb.time_ms, kb.gbs);
        }
        for kb in &kr.rms_norm {
            println!("║  {:<18} {:.3} ms            {:.1} GB/s ║",
                kb.label, kb.time_ms, kb.gbs);
        }
        for kb in &kr.rope {
            println!("║  {:<18} {:.3} ms            {:.1} GB/s ║",
                kb.label, kb.time_ms, kb.gbs);
        }
        for kb in &kr.embed {
            println!("║  {:<18} {:.3} ms            {:.1} GB/s ║",
                kb.label, kb.time_ms, kb.gbs);
        }

        println!("║ BANDWIDTH ({:.0} MB)                                  ║", kr.bandwidth.h2d_size_mb);
        println!("║  H2D: {:.1} GB/s   D2H: {:.1} GB/s   D2D: {:.1} GB/s    ║",
            kr.bandwidth.h2d_gbs, kr.bandwidth.d2h_gbs, kr.bandwidth.d2d_gbs);
    }

    // Memory.
    if let Some(ref mr) = result.memory {
        println!("╠══════════════════════════════════════════════════════╣");
        println!("║ MEMORY                                              ║");
        println!("║  Weights:   {:<41}║", format!("{:.1} MB", mr.weights_mb));
        println!("║  KV cache:  {:<41}║", format!("{:.1} MB", mr.kv_cache_mb));
        println!("║  Buffers:   {:<41}║", format!("{:.1} MB", mr.buffers_mb));
        println!("║  Total:     {:<41}║",
            format!("{:.1} MB / {:.0} MB ({:.1}%)", mr.total_mb, mr.vram_total_mb, mr.utilization_pct));
    }

    println!("╚══════════════════════════════════════════════════════╝");
    println!();
}

// ── JSON persistence ────────────────────────────────────────────────────

#[derive(Debug)]
struct PrevResult {
    gemm_gflops: f64,
    tok_s_mean: f64,
    ttft_ms: f64,
}

fn save_json(result: &BenchResult, dir: &Path) {
    if std::fs::create_dir_all(dir).is_err() {
        eprintln!("  [warn] cannot create {}, skipping JSON save", dir.display());
        return;
    }

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let ts = now.as_secs();
    let filename = dir.join(format!("iara-{ts}.json"));

    let mut json = String::with_capacity(4096);
    json.push_str("{\n");
    json.push_str(&format!("  \"timestamp\": {ts},\n"));
    json.push_str(&format!("  \"model\": \"{}\",\n", result.model_info.model_type));
    json.push_str(&format!("  \"params\": {},\n", result.model_info.approx_params));

    if let Some(ref ir) = result.inference {
        json.push_str("  \"inference\": {\n");
        json.push_str(&format!("    \"tok_s_mean\": {:.2},\n", ir.tok_s_mean));
        json.push_str(&format!("    \"tok_s_p50\": {:.2},\n", ir.tok_s_p50));
        json.push_str(&format!("    \"tok_s_p95\": {:.2},\n", ir.tok_s_p95));
        json.push_str(&format!("    \"tok_s_p99\": {:.2},\n", ir.tok_s_p99));
        json.push_str(&format!("    \"ttft_ms\": {:.2},\n", ir.ttft_ms));
        json.push_str(&format!("    \"n_tokens\": {},\n", ir.n_tokens));
        json.push_str(&format!("    \"runs\": {}\n", ir.runs));
        json.push_str("  },\n");
    }

    if let Some(ref gr) = result.gpu {
        json.push_str("  \"gpu\": {\n");
        json.push_str(&format!("    \"arch\": \"{}\",\n", gr.gpu_arch));
        json.push_str(&format!("    \"name\": \"{}\",\n", gr.gpu_name));
        json.push_str(&format!("    \"wave_size\": {},\n", gr.wave_size));
        json.push_str(&format!("    \"vram_total_mb\": {},\n", gr.vram_total_mb));
        json.push_str(&format!("    \"gemm_gflops\": {:.1},\n", gr.gemm_gflops));
        json.push_str(&format!("    \"h2d_gbs\": {:.1}\n", gr.h2d_bandwidth_gbs));
        json.push_str("  },\n");
    }

    json.push_str("  \"tokenizer\": {\n");
    json.push_str(&format!("    \"tokens_per_sec\": {:.0}\n", result.tokenizer.tokens_per_sec));
    json.push_str("  }\n");
    json.push_str("}\n");

    match std::fs::write(&filename, &json) {
        Ok(()) => println!("  saved: {}", filename.display()),
        Err(e) => eprintln!("  [warn] failed to save JSON: {e}"),
    }
}

fn load_prev(dir: &Path) -> Option<PrevResult> {
    if !dir.exists() { return None; }

    let mut files: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("iara-") && name.ends_with(".json") {
                files.push(entry.path().to_string_lossy().into_owned());
            }
        }
    }
    files.sort();

    let last = files.last()?;
    let content = std::fs::read_to_string(last).ok()?;

    // Minimal JSON parsing (no serde).
    let gemm_gflops = extract_json_f64(&content, "gemm_gflops").unwrap_or(0.0);
    let tok_s_mean = extract_json_f64(&content, "tok_s_mean").unwrap_or(0.0);
    let ttft_ms = extract_json_f64(&content, "ttft_ms").unwrap_or(0.0);

    Some(PrevResult { gemm_gflops, tok_s_mean, ttft_ms })
}

fn extract_json_f64(json: &str, key: &str) -> Option<f64> {
    let pattern = format!("\"{key}\":");
    let idx = json.find(&pattern)?;
    let after = &json[idx + pattern.len()..];
    let trimmed = after.trim_start();
    let end = trimmed.find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
        .unwrap_or(trimmed.len());
    trimmed[..end].parse().ok()
}

// ── CLI entry point ─────────────────────────────────────────────────────

/// Whether the model is timed on the quantised engine: a format was asked for,
/// the file is a GGUF, or the folder holds a Qwen3, which only the quantised
/// engine runs correctly (the same rule as `ModelServer::open`).
fn uses_quant_engine(args: &BenchArgs, path: &Path) -> bool {
    args.quantize
        || args.format.is_some()
        || path.extension().is_some_and(|e| e == "gguf")
        || iara_serve::ModelServer::is_qwen3(path)
}

pub fn run(args: &BenchArgs) {
    let config = BenchConfig::from_args(args);

    let path = Path::new(&config.model_path);
    if !path.exists() {
        eprintln!("error: model path not found: {}", config.model_path);
        std::process::exit(1);
    }
    if uses_quant_engine(args, path) {
        if let Err(e) = super::bench_quant::run(args) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    if !path.is_dir() {
        eprintln!("error: model path is not a directory: {}", config.model_path);
        std::process::exit(1);
    }

    let config_json = path.join("config.json");
    if !config_json.exists() {
        eprintln!("error: config.json not found in {}", config.model_path);
        std::process::exit(1);
    }

    println!("IARA Benchmark Suite");
    println!("  model: {}", config.model_path);
    println!("  steps: {} (warmup: {})", config.bench_steps, config.warmup_steps);
    println!("  tokens: {}", config.n_tokens);
    println!();

    let save = args.save.as_ref().map(Path::new);
    let prev = save.and_then(load_prev);
    if prev.is_some() {
        println!("  [comparing against previous benchmark]");
    }

    match run_bench(&config) {
        Ok(result) => {
            print_report(&result, &config, &prev);
            if let Some(dir) = save { save_json(&result, dir); }
        }
        Err(e) => {
            eprintln!("error: benchmark failed: {e}");
            std::process::exit(1);
        }
    }
}

// ── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder next to the test binary (inside the build folder, never `/tmp`).
    fn qwen3_folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::current_exe().unwrap().parent().unwrap().join("test-scratch").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{\"model_type\":\"qwen3\",\"hidden_size\":64,\
            \"intermediate_size\":128,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":32}").unwrap();
        dir
    }

    fn args_for(path: &std::path::Path) -> BenchArgs {
        BenchArgs {
            model_path: path.to_string_lossy().into_owned(),
            prompt: BenchArgs::DEFAULT_PROMPT.to_string(),
            n_tokens: 4, warmup_steps: 0, bench_steps: 1, batch_size: 1, seq_len: 8,
            seqs: Vec::new(), multi_attn_rows: false, multi_fused: false, multi_single_below: 0, kernel_times: false, quantize: false, format: None, save: None,
        }
    }

    /// A Qwen3 folder without `--format` is timed on the quantised engine (the f32
    /// suite has no q/k norm and would time another model), and the f32 suite
    /// refuses it before loading anything.
    #[test]
    fn qwen3_without_format_is_not_timed_on_the_f32_engine() {
        let dir = qwen3_folder("bench-qwen3");
        let args = args_for(&dir);
        assert!(uses_quant_engine(&args, &dir), "a qwen3 folder went to the f32 suite");
        let err = run_bench(&BenchConfig::from_args(&args)).err().expect("the f32 suite accepted qwen3");
        assert!(err.contains("qwen3"), "{err}");
        // A qwen2 folder still goes to the f32 suite.
        let other = qwen3_folder("bench-qwen2");
        std::fs::write(other.join("config.json"), std::fs::read_to_string(dir.join("config.json")).unwrap().replace("qwen3", "qwen2")).unwrap();
        assert!(!uses_quant_engine(&args_for(&other), &other));
    }

    #[test]
    fn bench_config_from_args_defaults() {
        let args = BenchArgs {
            model_path: "models/qwen2.5-0.5b".to_string(),
            prompt: BenchArgs::DEFAULT_PROMPT.to_string(),
            n_tokens: 128,
            warmup_steps: 3,
            bench_steps: 10,
            batch_size: 1,
            seq_len: 512,
            quantize: false,
            format: None,
            save: None,
            seqs: Vec::new(), multi_attn_rows: false, multi_fused: false, multi_single_below: 0, kernel_times: false,
        };
        let config = BenchConfig::from_args(&args);
        assert_eq!(config.model_path, "models/qwen2.5-0.5b");
        assert_eq!(config.n_tokens, 128);
        assert_eq!(config.warmup_steps, 3);
        assert_eq!(config.bench_steps, 10);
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
            quantize: false,
            format: None,
            save: None,
            seqs: Vec::new(), multi_attn_rows: false, multi_fused: false, multi_single_below: 0, kernel_times: false,
        };
        let config = BenchConfig::from_args(&args);
        assert_eq!(config.model_path, "/my/model");
        assert_eq!(config.prompt, "Hello world");
        assert_eq!(config.n_tokens, 256);
    }

    #[test]
    fn bench_config_default_test_values() {
        let config = BenchConfig::default_test();
        assert_eq!(config.n_tokens, 128);
        assert_eq!(config.warmup_steps, 3);
        assert_eq!(config.bench_steps, 10);
    }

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
    fn format_throughput_scales() {
        assert_eq!(format_throughput(500.0), "500 tok/s");
        assert_eq!(format_throughput(50_000.0), "50.0K tok/s");
        assert_eq!(format_throughput(1_200_000.0), "1.2M tok/s");
    }

    #[test]
    fn percentile_basic() {
        let data = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        assert_eq!(percentile(&data, 50.0), 30.0);
        assert_eq!(percentile(&data, 0.0), 10.0);
        assert_eq!(percentile(&data, 100.0), 50.0);
    }

    #[test]
    fn percentile_single() {
        assert_eq!(percentile(&[42.0], 50.0), 42.0);
    }

    #[test]
    fn percentile_empty() {
        let empty: Vec<f64> = vec![];
        assert_eq!(percentile(&empty, 50.0), 0.0);
    }

    #[test]
    fn delta_str_increase() {
        let s = delta_str(110.0, 100.0);
        assert!(s.contains("+10.0%"), "got: {s}");
    }

    #[test]
    fn delta_str_decrease() {
        let s = delta_str(90.0, 100.0);
        assert!(s.contains("-10.0%"), "got: {s}");
    }

    #[test]
    fn delta_str_no_change() {
        assert_eq!(delta_str(100.0, 100.0), "");
    }

    #[test]
    fn extract_json_f64_basic() {
        let json = r#"{ "gemm_gflops": 1816.5, "tok_s_mean": 27.5 }"#;
        assert_eq!(extract_json_f64(json, "gemm_gflops"), Some(1816.5));
        assert_eq!(extract_json_f64(json, "tok_s_mean"), Some(27.5));
        assert_eq!(extract_json_f64(json, "nonexistent"), None);
    }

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
        assert!(result.unwrap_err().contains("config.json"));
    }

    #[test]
    fn bench_tokenizer_missing_file() {
        let result = bench_tokenizer("/nonexistent/tokenizer.json", "hello");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("not found"));
    }

    #[test]
    fn bench_weights_missing_dir() {
        assert!(bench_weights("/nonexistent/model/dir").is_err());
    }
}
