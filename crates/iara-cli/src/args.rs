//! Hand-written argument parser for the IARA CLI.
//!
//! No external dependencies — parses `iara <command> [options]` from
//! `std::env::args()` with per-command help text.

use std::process;

// ── Top-level command ──────────────────────────────────────────────────────

/// Parsed CLI invocation.
#[derive(Debug)]
pub enum Cli {
    Train(TrainArgs),
    Serve(ServeArgs),
    Bench(BenchArgs),
    Brasa(BrasaArgs),
    /// `iara finetune`: raw arguments, parsed by the command itself.
    Finetune(Vec<String>),
    Info,
    Check(CheckArgs),
    Version,
}


// ── Per-command arguments ──────────────────────────────────────────────────

#[derive(Debug)]
pub struct TrainArgs {
    /// Path to the TOML config file.
    pub config: Option<String>,
    /// Resume from this checkpoint directory or `.safetensors` file.
    pub resume: Option<String>,
    /// Override `[training] max_steps`.
    pub max_steps: Option<u64>,
    /// Override `[training] seed`.
    pub seed: Option<u64>,
    /// Only evaluate the held-out loss of the (resumed) model, then exit.
    pub eval_only: bool,
}

#[derive(Debug)]
pub struct ServeArgs {
    /// Path to the model (checkpoint or directory).
    pub model_path: String,
    /// TCP port for the HTTP server.
    pub port: u16,
    /// Quantise HuggingFace weights to Q4_0 at load (same as `--format q4_0`).
    pub quantize: bool,
    /// Weight encoding for HuggingFace checkpoints on the quantised engine:
    /// `bf16` (lossless), `q8_0` or `q4_0`. GGUF files keep their own encoding.
    pub format: Option<String>,
    /// KV-cache length in tokens of the quantised engine.
    pub context: usize,
}

/// Benchmark configuration parsed from CLI arguments.
#[derive(Debug)]
pub struct BenchArgs {
    /// Path to the model directory (must contain config.json + safetensors).
    pub model_path: String,
    /// Prompt text used for tokenizer benchmarking.
    pub prompt: String,
    /// Number of tokens to generate in forward-pass benchmark (default 128).
    pub n_tokens: usize,
    /// Number of warmup iterations before measurement (default 3).
    pub warmup_steps: usize,
    /// Number of measurement iterations (default 10).
    pub bench_steps: usize,
    /// Batch size (default 1).
    pub batch_size: usize,
    /// Sequence length (default 512).
    pub seq_len: usize,
    /// Quantise HuggingFace weights to Q4_0 at load (same as `--format q4_0`).
    pub quantize: bool,
    /// Run the quantised engine with this encoding (`bf16`, `q8_0`, `q4_0`).
    pub format: Option<String>,
}

impl BenchArgs {
    /// Default prompt used when none is supplied via `--prompt`.
    pub const DEFAULT_PROMPT: &str =
        "The quick brown fox jumps over the lazy dog. \
         A journey of a thousand miles begins with a single step.";
}

#[derive(Debug)]
pub struct CheckArgs {
    /// Path to the .safetensors file to verify.
    pub path: String,
}

/// BRASA subcommand.
#[derive(Debug)]
pub enum BrasaArgs {
    /// Train a BRASA byte model.
    Train(BrasaTrainArgs),
    /// Generate text from a trained BRASA model.
    Generate(BrasaGenerateArgs),
    /// Benchmark byte tokenization vs BPE.
    Bench(BrasaBenchArgs),
    /// Show BRASA model info.
    Info(BrasaInfoArgs),
}

/// Arguments for `iara brasa train`.
#[derive(Debug, Default)]
pub struct BrasaTrainArgs {
    /// Path to a JSON config file (mutually exclusive with `preset`).
    pub config: Option<String>,
    /// Preset name: "tiny" or "small".
    pub preset: Option<String>,
    /// Path to raw byte training data (a text file read as bytes).
    pub data: Option<String>,
    /// Output directory for checkpoints.
    pub output: Option<String>,
    /// Number of training epochs (default: 5).
    pub epochs: Option<usize>,
    /// Peak learning rate (default: 1e-3).
    pub lr: Option<f32>,
    /// Batch size (default: 1).
    pub batch_size: Option<usize>,
    /// Log metrics every N steps (default: 1).
    pub log_every: Option<usize>,
    /// Save checkpoint every N steps (0 = only at end, default: 0).
    pub ckpt_every: Option<usize>,
    /// Maximum gradient norm for clipping (default: 1.0).
    pub max_grad_norm: Option<f32>,
    /// Print GPU profiling for first 10 steps.
    pub profile: Option<bool>,
    /// Enable stress-guided learning rate.
    pub stress_guided: Option<bool>,
    /// Loss threshold for stress-guided LR (default: 2.0).
    pub stress_threshold: Option<f32>,
    /// Max gradient scale for stress-guided LR (default: 3.0).
    pub stress_max_scale: Option<f32>,
    /// Enable Garimpo-Guided Training (prune neurons during training).
    pub garimpo: Option<bool>,
    /// Warmup steps before Garimpo evaluation (default: 200).
    pub garimpo_warmup: Option<u64>,
    /// Steps between Garimpo evaluations (default: 100).
    pub garimpo_interval: Option<u64>,
    /// Seed for weight init and all PRNGs (default: 42).
    pub seed: Option<u64>,
    /// Stop after N optimizer steps.
    pub max_steps: Option<u64>,
    /// Held-out byte file.
    pub val_data: Option<String>,
    /// Evaluate held-out loss every N steps (0 = only at the end).
    pub val_every: Option<usize>,
    /// Stress arm: scale | select | random.
    pub stress_mode: Option<String>,
    /// Select mode: EMA coefficient of the per-sample loss (default: 0.1).
    pub stress_ema_alpha: Option<f32>,
    /// Select mode: gate factor on the EMA (default: 1.0).
    pub stress_gate_factor: Option<f32>,
    /// Select mode: warm-up steps where all samples train (default: 20).
    pub stress_warmup: Option<u64>,
    /// Per-step selected-count log file.
    pub stress_log: Option<String>,
    /// Random mode: per-step counts from a select run.
    pub stress_replay: Option<String>,
    /// S2 weight arms: weight of gated samples (default: 2.0).
    pub stress_s2_weight: Option<f32>,
    /// G5 stop test on the held-out loss (log only unless `garimpo_stop_act`).
    pub garimpo_stop: Option<bool>,
    /// Actually stop at the first G5 stop decision.
    pub garimpo_stop_act: Option<bool>,
    /// Garimpo sigma source: grad | loss.
    pub garimpo_sigma: Option<String>,
    /// Garimpo mode: ric | magnitude | random.
    pub garimpo_mode: Option<String>,
    /// Per-evaluation frozen-count log file.
    pub garimpo_log: Option<String>,
    /// Control modes: frozen counts from a ric run.
    pub garimpo_replay: Option<String>,
    /// Debug: verify frozen rows are bit-identical between evaluations.
    pub garimpo_check: Option<bool>,
    /// GEMM plan file: read if it exists, tuned once and written otherwise.
    pub gemm_plan: Option<String>,
    /// Format of the matrix products: f32 (default), fp16 or bf16.
    pub precision: Option<String>,
    /// Launch every kernel on every step instead of replaying a recorded step.
    pub no_recorded_step: bool,
}

/// Take the value after flag `args[*i]`, parsed as `T`, or exit with an error.
fn take_val<T: std::str::FromStr>(args: &[String], i: &mut usize, flag: &str) -> T {
    *i += 1;
    if *i >= args.len() {
        eprintln!("error: {flag} requires a value");
        process::exit(1);
    }
    args[*i].parse().unwrap_or_else(|_| {
        eprintln!("error: invalid value '{}' for {flag}", args[*i]);
        process::exit(1);
    })
}

/// Arguments for `iara brasa generate`.
#[derive(Debug)]
pub struct BrasaGenerateArgs {
    /// Path to checkpoint file.
    pub checkpoint: String,
    /// Preset name ("tiny" or "small") for model config.
    pub preset: Option<String>,
    /// Path to a JSON config file.
    pub config: Option<String>,
    /// Prompt bytes (UTF-8 string).
    pub prompt: String,
    /// Number of bytes to generate (default: 200).
    pub max_bytes: usize,
    /// Sampling temperature (default: 0.8; 0 takes the most likely byte).
    pub temperature: f32,
    /// Sampling seed (default: 1).
    pub seed: u64,
}

/// Arguments for `iara brasa bench`.
#[derive(Debug)]
pub struct BrasaBenchArgs {
    /// Path to a HuggingFace model directory with tokenizer.json (for BPE comparison).
    pub model_path: Option<String>,
    /// Text to benchmark on.
    pub prompt: String,
}

/// Arguments for `iara brasa info`.
#[derive(Debug)]
pub struct BrasaInfoArgs {
    /// Preset to show info for ("tiny" or "small"). Default: both.
    pub preset: Option<String>,
}

// ── Help text ──────────────────────────────────────────────────────────────

const MAIN_HELP: &str = "\
IARA -- Independent Acceleration, Rust Architected
Native Rust + HIP engine for AMD GPU training and inference.

USAGE:
    iara <COMMAND> [OPTIONS]

COMMANDS:
    train   Start or resume a training run
    serve   Start the HTTP inference server
    bench   Benchmark forward-pass throughput
    brasa   BRASA byte-level model (train, bench, info)
    finetune  Fine-tune a pretrained Qwen2.5 model (train, eval, merge, sample)
    info    Show GPU device information
    check   Verify checkpoint integrity (FNV-1a hash)
    version Print version and build info

OPTIONS:
    --help  Show this help message

Run `iara <command> --help` for per-command details.";

const TRAIN_HELP: &str = "\
iara train -- start or resume a training run

USAGE:
    iara train <config.toml>
    iara train --resume <checkpoint_dir>

ARGUMENTS:
    <config.toml>       Path to the TOML training configuration file

OPTIONS:
    --resume <path>     Resume from a checkpoint directory (latest step_*.safetensors)
                        or a .safetensors file; config.toml is read from its directory
    --max-steps <n>     Override [training] max_steps
    --seed <n>          Override [training] seed (new runs)
    --eval-only         Load (or init) the model, print the held-out loss, exit
    --help              Show this help message

EXAMPLES:
    iara train run.toml
    iara train --resume /media/llm-data/universe-runs/my-run
    iara train --resume /media/llm-data/universe-runs/my-run --eval-only";

const SERVE_HELP: &str = "\
iara serve -- start the HTTP inference server

USAGE:
    iara serve <model_path> [--port PORT] [--context N] [--format F]

ARGUMENTS:
    <model_path>        A .gguf file or a HuggingFace model directory

OPTIONS:
    --port <PORT>       TCP port to listen on (default: 8080)
    --context <N>       Context length of the quantised engine (default: 4096)
    --format <F>        Encoding for HuggingFace weights: bf16 (lossless), q8_0, q4_0
                        (default: the f32 engine; GGUF files keep their encoding)
    --quantize          Same as --format q4_0
    --help              Show this help message

EXAMPLES:
    iara serve /media/llm-data/models/qwen2.5-1.5b
    iara serve ./Qwen3-4B-Q4_K_M.gguf --context 8192
    iara serve /media/llm-data/models/qwen2.5-0.5b --format bf16
    iara serve ./checkpoint.safetensors --port 3000";

const BENCH_HELP: &str = "\
iara bench -- benchmark model loading, tokenization, and forward-pass throughput

USAGE:
    iara bench <model_path> [OPTIONS]

ARGUMENTS:
    <model_path>        HuggingFace model directory (config.json + *.safetensors),
                        or a .gguf file (decode and prompt speed only)

OPTIONS:
    --prompt <TEXT>      Prompt text for the tokenizer benchmark; on the quantised
                        engine also compares greedy generation with and without
                        prompt lookup
    --n-tokens <N>      Tokens to generate in forward pass (default: 128)
    --warmup <N>        Warmup iterations before measurement (default: 3)
    --steps <N>         Measurement iterations (default: 10)
    --batch-size <N>    Batch size (default: 1)
    --seq-len <N>       Sequence length (default: 512)
    --format <F>        Bench the quantised engine on a HuggingFace directory with
                        this encoding: bf16, q8_0, q4_0
    --quantize          Same as --format q4_0
    --help              Show this help message

EXAMPLES:
    iara bench /media/llm-data/models/qwen2.5-0.5b
    iara bench /media/llm-data/models/qwen2.5-1.5b --steps 20
    iara bench ./model --prompt 'Hello world' --seq-len 1024";

const INFO_HELP: &str = "\
iara info -- show GPU device information

USAGE:
    iara info

Queries all HIP-visible GPUs and prints: device name, VRAM (total/free),
compiled GPU architecture, and wave size.

OPTIONS:
    --help              Show this help message";

const CHECK_HELP: &str = "\
iara check -- verify checkpoint integrity

USAGE:
    iara check <checkpoint.safetensors>

ARGUMENTS:
    <checkpoint.safetensors>  Path to the safetensors file to verify

Reads the checkpoint and its .fnv1a sidecar, recomputes the FNV-1a hash
over the file contents, and reports whether they match. Also prints a
summary of tensors found in the file.

OPTIONS:
    --help              Show this help message";

const VERSION_HELP: &str = "\
iara version -- print version and build info

USAGE:
    iara version

OPTIONS:
    --help              Show this help message";

const BRASA_HELP: &str = "\
iara brasa -- BRASA byte-level model tools

BRASA (Byte-Raw Adaptive Sequence Architecture) operates on raw bytes
(vocab 256) with bit-aware embeddings and causal conv n-grams.

USAGE:
    iara brasa <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    train      Train a BRASA byte model
    generate   Generate text from a trained checkpoint
    bench      Benchmark byte tokenization vs BPE
    info       Show BRASA model configuration and parameter counts

Run `iara brasa <subcommand> --help` for details.";

const BRASA_TRAIN_HELP: &str = "\
iara brasa train -- train a BRASA byte model

USAGE:
    iara brasa train --preset tiny --data <path>
    iara brasa train --config <config.json> --data <path>

OPTIONS:
    --preset <NAME>     Use preset config: tiny (~2M), small (~50M)
    --config <PATH>     Path to a JSON config file (overrides --preset)
    --data <PATH>       Path to raw byte training data (text file)
    --output <DIR>      Checkpoint output directory
    --epochs <N>        Number of training epochs (default: 5)
    --lr <RATE>         Peak learning rate (default: 1e-3)
    --batch-size <N>    Batch size (default: 1)
    --log-every <N>     Log metrics every N steps (default: 1)
    --ckpt-every <N>    Save checkpoint every N steps (0 = end only)
    --max-grad-norm <V> Global-norm gradient clipping (0 or absent = no clipping)
    --seed <N>          Seed for weight init and all PRNGs (default: 42)
    --max-steps <N>     Stop after N steps (cosine horizon unchanged)
    --val-data <PATH>   Held-out byte file (non-overlapping windows, forward only)
    --val-every <N>     Held-out eval every N steps (0 = only at the end)

  E1 stress:
    --stress-mode <M>   scale | select | random | s2-weight | s2-select |
                        s2-weight-random | s2-select-random  (--stress-guided = scale)
                        s2-*: signal = window mean NLL - online byte-trigram NLL;
                        gated if signal > EMA of the per-step mean signal (on device)
    --stress-s2-weight <W>  s2-weight: weight of gated samples, others 1 (default 2.0);
                        gradient divided by the sum of weights
    --stress-threshold <V>  scale: weight = clamp(loss/V, 0.1, max) (default 2.0)
    --stress-max-scale <V>  scale: max weight (default 3.0)
    --stress-ema-alpha <V>  select: EMA coefficient of per-sample loss (default 0.1);
                            s2-*: per-step EMA coefficient (default 0.01)
    --stress-gate-factor <V> select: train if loss > V * EMA (default 1.0);
                            s2-*: gated if s2 > EMA + (V-1)*|EMA|
    --stress-warmup <N>     select, s2-*: first N steps train every sample with weight 1 (default 20);
                            s2-*: during warm-up the EMA is held at the step mean
    --stress-log <FILE>     write '<step> <selected>' per step (s2-*: + gated trained weight_sum mean_s2 ema)
    --stress-replay <FILE>  random / s2-*-random: per-step counts from the paired run's log

  G5 garimpo stop:
    --garimpo-stop          RIC 'still learning?' test on the held-out loss after each
                            --val-every evaluation; logs every decision, keeps training
    --garimpo-stop-act      same, and stop training at the first STOP decision

  E2 garimpo:
    --garimpo               enable Garimpo-Guided Training (MLP rows)
    --garimpo-warmup <N>    no evaluation at or before step N (default 200)
    --garimpo-interval <P>  evaluate when step % P == 0 (default 100)
    --garimpo-sigma <S>     grad (per-layer, main) | loss (global, suggestion)
    --garimpo-mode <M>      ric | magnitude | random (controls need --garimpo-replay)
    --garimpo-log <FILE>    write per-evaluation per-layer frozen counts
    --garimpo-replay <FILE> controls: counts from a ric run's --garimpo-log
    --garimpo-check         verify frozen rows are bit-identical between evaluations
    --gemm-plan <file>      parts per matrix product: read if it exists, else tuned once and written
    --precision <P>         f32 (default) | fp16 | bf16: format of the matrix products. Weights,
                            AdamW, norms, softmax, loss and sums stay F32. fp16 uses dynamic
                            loss scaling; bf16 is for CDNA3 (slow on RDNA2)
    --no-recorded-step      launch every kernel on every step (default: record the step once,
                            replay it with one call; same results)
    --help              Show this help message

EXAMPLES:
    iara brasa train --preset tiny --data corpus.txt
    iara brasa train --preset small --data data.txt --epochs 10 --lr 3e-4 --batch-size 4";

const BRASA_GENERATE_HELP: &str = "\
iara brasa generate -- generate text from a trained BRASA checkpoint

USAGE:
    iara brasa generate --checkpoint <path> --preset <name> [OPTIONS]

OPTIONS:
    --checkpoint <PATH> Path to a .safetensors checkpoint file
    --preset <NAME>     Model preset (tiny or small)
    --config <PATH>     JSON config file (overrides --preset)
    --prompt <TEXT>     Prompt text (default: empty)
    --max-bytes <N>     Bytes to generate (default: 200)
    --temperature <V>   Sampling temperature (default: 0.8; 0 = most likely byte)
    --seed <N>          Sampling seed (default: 1)
    --help              Show this help message

EXAMPLES:
    iara brasa generate --checkpoint /media/llm-data/models/brasa-ckpt/brasa-step-100.safetensors --preset small
    iara brasa generate --checkpoint ckpt.safetensors --preset tiny --prompt 'O que' --max-bytes 500";

const BRASA_BENCH_HELP: &str = "\
iara brasa bench -- benchmark byte tokenization vs BPE

USAGE:
    iara brasa bench [OPTIONS]

Compares BRASA's byte tokenization (zero-cost: just memcpy) against
BPE tokenization from a HuggingFace tokenizer.json. Demonstrates the
fundamental speed advantage of byte-level vocabulary.

OPTIONS:
    --model <PATH>      Path to HF model dir with tokenizer.json (for BPE comparison)
    --prompt <TEXT>      Text to benchmark (default: built-in)
    --help              Show this help message

EXAMPLES:
    iara brasa bench
    iara brasa bench --model /media/llm-data/models/qwen2.5-0.5b";

const BRASA_INFO_HELP: &str = "\
iara brasa info -- show BRASA model info

USAGE:
    iara brasa info [--preset tiny|small]

Shows model configuration, parameter count breakdown, and architecture
details. Without --preset, shows both tiny and small configurations.

OPTIONS:
    --preset <NAME>     Show only this preset (tiny or small)
    --help              Show this help message";

// ── Parser implementation ──────────────────────────────────────────────────

/// Parse CLI arguments. Prints help/error and exits on invalid input.
pub fn parse() -> Cli {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        eprintln!("{MAIN_HELP}");
        process::exit(1);
    }

    let cmd = args[1].as_str();

    // Global --help or -h anywhere
    if cmd == "--help" || cmd == "-h" || cmd == "help" {
        println!("{MAIN_HELP}");
        process::exit(0);
    }

    match cmd {
        "train" => parse_train(&args[2..]),
        "serve" => parse_serve(&args[2..]),
        "bench" => parse_bench(&args[2..]),
        "brasa" => parse_brasa(&args[2..]),
        "finetune" => Cli::Finetune(args[2..].to_vec()),
        "info" => parse_info(&args[2..]),
        "check" => parse_check(&args[2..]),
        "version" | "--version" | "-V" => parse_version(&args[2..]),
        other => {
            eprintln!("error: unknown command '{other}'");
            eprintln!();
            eprintln!("{MAIN_HELP}");
            process::exit(1);
        }
    }
}

fn has_help(args: &[String]) -> bool {
    args.iter().any(|a| a == "--help" || a == "-h")
}

fn parse_train(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{TRAIN_HELP}");
        process::exit(0);
    }

    let mut config: Option<String> = None;
    let mut resume: Option<String> = None;
    let mut max_steps: Option<u64> = None;
    let mut seed: Option<u64> = None;
    let mut eval_only = false;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--resume" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --resume requires a checkpoint directory path");
                    process::exit(1);
                }
                resume = Some(args[i].clone());
            }
            "--max-steps" | "--seed" => {
                let flag = args[i].clone();
                i += 1;
                let v = args.get(i).and_then(|s| s.parse::<u64>().ok()).unwrap_or_else(|| {
                    eprintln!("error: {flag} requires a non-negative integer");
                    process::exit(1);
                });
                if flag == "--seed" { seed = Some(v) } else { max_steps = Some(v) }
            }
            "--eval-only" => eval_only = true,
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option '{arg}' for train");
                eprintln!();
                eprintln!("{TRAIN_HELP}");
                process::exit(1);
            }
            _ => {
                if config.is_some() {
                    eprintln!("error: unexpected argument '{}' (config already set)", args[i]);
                    process::exit(1);
                }
                config = Some(args[i].clone());
            }
        }
        i += 1;
    }

    if config.is_none() && resume.is_none() {
        eprintln!("error: train requires a config file or --resume <dir>");
        eprintln!();
        eprintln!("{TRAIN_HELP}");
        process::exit(1);
    }

    Cli::Train(TrainArgs { config, resume, max_steps, seed, eval_only })
}

fn parse_serve(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{SERVE_HELP}");
        process::exit(0);
    }

    let mut model_path: Option<String> = None;
    let mut port: u16 = 8080;
    let mut quantize = false;
    let mut format = None;
    let mut context = iara_serve::model_server::DEFAULT_CONTEXT;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--port" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --port requires a number");
                    process::exit(1);
                }
                port = match args[i].parse() {
                    Ok(p) => p,
                    Err(_) => {
                        eprintln!("error: invalid port number '{}'", args[i]);
                        process::exit(1);
                    }
                };
            }
            "--format" => {
                i += 1;
                if i >= args.len() || !matches!(args[i].as_str(), "bf16" | "q8_0" | "q4_0") {
                    eprintln!("error: --format requires bf16, q8_0 or q4_0");
                    process::exit(1);
                }
                format = Some(args[i].clone());
            }
            "--context" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --context requires a number");
                    process::exit(1);
                }
                context = parse_positive_usize(&args[i], "--context");
            }
            "--quantize" => {
                quantize = true;
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option '{arg}' for serve");
                eprintln!();
                eprintln!("{SERVE_HELP}");
                process::exit(1);
            }
            _ => {
                if model_path.is_some() {
                    eprintln!("error: unexpected argument '{}' (model_path already set)", args[i]);
                    process::exit(1);
                }
                model_path = Some(args[i].clone());
            }
        }
        i += 1;
    }

    let Some(model_path) = model_path else {
        eprintln!("error: serve requires a model path");
        eprintln!();
        eprintln!("{SERVE_HELP}");
        process::exit(1);
    };

    Cli::Serve(ServeArgs { model_path, port, quantize, format, context })
}

fn parse_bench(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{BENCH_HELP}");
        process::exit(0);
    }

    let mut model_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut n_tokens: usize = 128;
    let mut warmup_steps: usize = 3;
    let mut bench_steps: usize = 10;
    let mut batch_size: usize = 1;
    let mut seq_len: usize = 512;
    let mut quantize = false;
    let mut format = None;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--format" => {
                i += 1;
                if i >= args.len() || !matches!(args[i].as_str(), "bf16" | "q8_0" | "q4_0") {
                    eprintln!("error: --format requires bf16, q8_0 or q4_0");
                    process::exit(1);
                }
                format = Some(args[i].clone());
            }
            "--quantize" => {
                quantize = true;
            }
            "--prompt" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --prompt requires a text argument");
                    process::exit(1);
                }
                prompt = Some(args[i].clone());
            }
            "--n-tokens" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --n-tokens requires a number");
                    process::exit(1);
                }
                n_tokens = parse_positive_usize(&args[i], "--n-tokens");
            }
            "--warmup" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --warmup requires a number");
                    process::exit(1);
                }
                warmup_steps = parse_positive_usize(&args[i], "--warmup");
            }
            "--steps" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --steps requires a number");
                    process::exit(1);
                }
                bench_steps = parse_positive_usize(&args[i], "--steps");
            }
            "--batch-size" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --batch-size requires a number");
                    process::exit(1);
                }
                batch_size = parse_positive_usize(&args[i], "--batch-size");
            }
            "--seq-len" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --seq-len requires a number");
                    process::exit(1);
                }
                seq_len = parse_positive_usize(&args[i], "--seq-len");
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option '{arg}' for bench");
                eprintln!();
                eprintln!("{BENCH_HELP}");
                process::exit(1);
            }
            _ => {
                if model_path.is_some() {
                    eprintln!("error: unexpected argument '{}' (model_path already set)", args[i]);
                    process::exit(1);
                }
                model_path = Some(args[i].clone());
            }
        }
        i += 1;
    }

    let Some(model_path) = model_path else {
        eprintln!("error: bench requires a model path");
        eprintln!();
        eprintln!("{BENCH_HELP}");
        process::exit(1);
    };

    Cli::Bench(BenchArgs {
        model_path,
        prompt: prompt.unwrap_or_else(|| BenchArgs::DEFAULT_PROMPT.to_string()),
        n_tokens,
        warmup_steps,
        bench_steps,
        batch_size,
        seq_len,
        quantize,
        format,
    })
}

/// Parse a positive usize from a CLI argument string, exiting on error.
fn parse_positive_usize(s: &str, flag: &str) -> usize {
    match s.parse::<usize>() {
        Ok(v) if v > 0 => v,
        _ => {
            eprintln!("error: {flag} must be a positive integer, got '{s}'");
            process::exit(1);
        }
    }
}

fn parse_info(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{INFO_HELP}");
        process::exit(0);
    }
    if !args.is_empty() {
        eprintln!("error: info takes no arguments");
        process::exit(1);
    }
    Cli::Info
}

fn parse_check(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{CHECK_HELP}");
        process::exit(0);
    }

    let mut path: Option<String> = None;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option '{arg}' for check");
                eprintln!();
                eprintln!("{CHECK_HELP}");
                process::exit(1);
            }
            _ => {
                if path.is_some() {
                    eprintln!("error: unexpected argument '{}' (path already set)", args[i]);
                    process::exit(1);
                }
                path = Some(args[i].clone());
            }
        }
        i += 1;
    }

    let Some(path) = path else {
        eprintln!("error: check requires a safetensors file path");
        eprintln!();
        eprintln!("{CHECK_HELP}");
        process::exit(1);
    };

    Cli::Check(CheckArgs { path })
}

fn parse_version(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{VERSION_HELP}");
        process::exit(0);
    }
    Cli::Version
}

fn parse_brasa(args: &[String]) -> Cli {
    if args.is_empty() || has_help(args) {
        if args.is_empty() {
            eprintln!("error: brasa requires a subcommand (train, bench, info)");
            eprintln!();
        }
        println!("{BRASA_HELP}");
        process::exit(if args.is_empty() { 1 } else { 0 });
    }

    let sub = args[0].as_str();
    match sub {
        "train" => parse_brasa_train(&args[1..]),
        "generate" => parse_brasa_generate(&args[1..]),
        "bench" => parse_brasa_bench(&args[1..]),
        "info" => parse_brasa_info(&args[1..]),
        other => {
            eprintln!("error: unknown brasa subcommand '{other}'");
            eprintln!();
            eprintln!("{BRASA_HELP}");
            process::exit(1);
        }
    }
}

fn parse_brasa_train(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{BRASA_TRAIN_HELP}");
        process::exit(0);
    }

    let mut config: Option<String> = None;
    let mut preset: Option<String> = None;
    let mut data: Option<String> = None;
    let mut output: Option<String> = None;
    let mut epochs: Option<usize> = None;
    let mut lr: Option<f32> = None;
    let mut batch_size: Option<usize> = None;
    let mut log_every: Option<usize> = None;
    let mut ckpt_every: Option<usize> = None;
    let mut max_grad_norm: Option<f32> = None;
    let mut profile: Option<bool> = None;
    let mut stress_guided: Option<bool> = None;
    let mut stress_threshold: Option<f32> = None;
    let mut stress_max_scale: Option<f32> = None;
    let mut garimpo: Option<bool> = None;
    let mut garimpo_warmup: Option<u64> = None;
    let mut garimpo_interval: Option<u64> = None;
    let mut extra = BrasaTrainArgs::default();
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --config requires a path");
                    process::exit(1);
                }
                config = Some(args[i].clone());
            }
            "--preset" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --preset requires a name (tiny or small)");
                    process::exit(1);
                }
                let name = args[i].as_str();
                if name != "tiny" && name != "medium" && name != "small" {
                    eprintln!("error: unknown preset '{name}' (use tiny, medium or small)");
                    process::exit(1);
                }
                preset = Some(args[i].clone());
            }
            "--data" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --data requires a path");
                    process::exit(1);
                }
                data = Some(args[i].clone());
            }
            "--output" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --output requires a directory path");
                    process::exit(1);
                }
                output = Some(args[i].clone());
            }
            "--epochs" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --epochs requires a number");
                    process::exit(1);
                }
                epochs = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --epochs must be a positive integer");
                    process::exit(1);
                }));
            }
            "--lr" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --lr requires a number");
                    process::exit(1);
                }
                lr = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --lr must be a floating point number");
                    process::exit(1);
                }));
            }
            "--batch-size" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --batch-size requires a number");
                    process::exit(1);
                }
                batch_size = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --batch-size must be a positive integer");
                    process::exit(1);
                }));
            }
            "--log-every" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --log-every requires a number");
                    process::exit(1);
                }
                log_every = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --log-every must be a positive integer");
                    process::exit(1);
                }));
            }
            "--ckpt-every" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --ckpt-every requires a number");
                    process::exit(1);
                }
                ckpt_every = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --ckpt-every must be a positive integer");
                    process::exit(1);
                }));
            }
            "--max-grad-norm" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --max-grad-norm requires a number");
                    process::exit(1);
                }
                max_grad_norm = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --max-grad-norm must be a floating point number");
                    process::exit(1);
                }));
            }
            "--profile" => {
                profile = Some(true);
            }
            "--stress-guided" => {
                // Alias of --stress-mode scale.
                stress_guided = Some(true);
            }
            "--seed" => extra.seed = Some(take_val(args, &mut i, "--seed")),
            "--max-steps" => extra.max_steps = Some(take_val(args, &mut i, "--max-steps")),
            "--val-data" => extra.val_data = Some(take_val(args, &mut i, "--val-data")),
            "--val-every" => extra.val_every = Some(take_val(args, &mut i, "--val-every")),
            "--stress-mode" => {
                let m: String = take_val(args, &mut i, "--stress-mode");
                if !matches!(m.as_str(), "scale" | "select" | "random"
                    | "s2-weight" | "s2-select" | "s2-weight-random" | "s2-select-random") {
                    eprintln!("error: --stress-mode must be scale, select, random, s2-weight, s2-select, s2-weight-random or s2-select-random");
                    process::exit(1);
                }
                extra.stress_mode = Some(m);
            }
            "--stress-ema-alpha" => extra.stress_ema_alpha = Some(take_val(args, &mut i, "--stress-ema-alpha")),
            "--stress-gate-factor" => extra.stress_gate_factor = Some(take_val(args, &mut i, "--stress-gate-factor")),
            "--stress-warmup" => extra.stress_warmup = Some(take_val(args, &mut i, "--stress-warmup")),
            "--stress-log" => extra.stress_log = Some(take_val(args, &mut i, "--stress-log")),
            "--stress-replay" => extra.stress_replay = Some(take_val(args, &mut i, "--stress-replay")),
            "--stress-s2-weight" => extra.stress_s2_weight = Some(take_val(args, &mut i, "--stress-s2-weight")),
            "--garimpo-stop" => extra.garimpo_stop = Some(true),
            "--garimpo-stop-act" => {
                extra.garimpo_stop = Some(true);
                extra.garimpo_stop_act = Some(true);
            }
            "--garimpo-sigma" => {
                let m: String = take_val(args, &mut i, "--garimpo-sigma");
                if !matches!(m.as_str(), "grad" | "loss") {
                    eprintln!("error: --garimpo-sigma must be grad or loss");
                    process::exit(1);
                }
                extra.garimpo_sigma = Some(m);
            }
            "--garimpo-mode" => {
                let m: String = take_val(args, &mut i, "--garimpo-mode");
                if !matches!(m.as_str(), "ric" | "magnitude" | "random") {
                    eprintln!("error: --garimpo-mode must be ric, magnitude or random");
                    process::exit(1);
                }
                extra.garimpo_mode = Some(m);
            }
            "--garimpo-log" => extra.garimpo_log = Some(take_val(args, &mut i, "--garimpo-log")),
            "--garimpo-replay" => extra.garimpo_replay = Some(take_val(args, &mut i, "--garimpo-replay")),
            "--garimpo-check" => extra.garimpo_check = Some(true),
            "--gemm-plan" => extra.gemm_plan = Some(take_val(args, &mut i, "--gemm-plan")),
            "--precision" => extra.precision = Some(take_val(args, &mut i, "--precision")),
            "--no-recorded-step" => extra.no_recorded_step = true,
            "--stress-threshold" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --stress-threshold requires a number");
                    process::exit(1);
                }
                stress_threshold = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --stress-threshold must be a floating point number");
                    process::exit(1);
                }));
            }
            "--stress-max-scale" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --stress-max-scale requires a number");
                    process::exit(1);
                }
                stress_max_scale = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --stress-max-scale must be a floating point number");
                    process::exit(1);
                }));
            }
            "--garimpo" => {
                garimpo = Some(true);
            }
            "--garimpo-warmup" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --garimpo-warmup requires a number");
                    process::exit(1);
                }
                garimpo_warmup = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --garimpo-warmup must be a positive integer");
                    process::exit(1);
                }));
            }
            "--garimpo-interval" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --garimpo-interval requires a number");
                    process::exit(1);
                }
                garimpo_interval = Some(args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --garimpo-interval must be a positive integer");
                    process::exit(1);
                }));
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option '{arg}' for brasa train");
                eprintln!();
                eprintln!("{BRASA_TRAIN_HELP}");
                process::exit(1);
            }
            _ => {
                eprintln!("error: unexpected argument '{}'", args[i]);
                eprintln!();
                eprintln!("{BRASA_TRAIN_HELP}");
                process::exit(1);
            }
        }
        i += 1;
    }

    if config.is_none() && preset.is_none() {
        eprintln!("error: brasa train requires --preset or --config");
        eprintln!();
        eprintln!("{BRASA_TRAIN_HELP}");
        process::exit(1);
    }

    Cli::Brasa(BrasaArgs::Train(BrasaTrainArgs {
        config, preset, data, output, epochs, lr, batch_size,
        log_every, ckpt_every, max_grad_norm, profile,
        stress_guided, stress_threshold, stress_max_scale,
        garimpo, garimpo_warmup, garimpo_interval,
        ..extra
    }))
}

fn parse_brasa_generate(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{BRASA_GENERATE_HELP}");
        process::exit(0);
    }

    let mut checkpoint: Option<String> = None;
    let mut preset: Option<String> = None;
    let mut config: Option<String> = None;
    let mut prompt = String::new();
    let mut max_bytes: usize = 200;
    let mut temperature: f32 = 0.8;
    let mut seed: u64 = 1;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --checkpoint requires a path");
                    process::exit(1);
                }
                checkpoint = Some(args[i].clone());
            }
            "--preset" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --preset requires a name");
                    process::exit(1);
                }
                preset = Some(args[i].clone());
            }
            "--config" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --config requires a path");
                    process::exit(1);
                }
                config = Some(args[i].clone());
            }
            "--prompt" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --prompt requires text");
                    process::exit(1);
                }
                prompt = args[i].clone();
            }
            "--max-bytes" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --max-bytes requires a number");
                    process::exit(1);
                }
                max_bytes = args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --max-bytes must be a positive integer");
                    process::exit(1);
                });
            }
            "--temperature" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --temperature requires a number");
                    process::exit(1);
                }
                temperature = args[i].parse().unwrap_or_else(|_| {
                    eprintln!("error: --temperature must be a floating point number");
                    process::exit(1);
                });
            }
            "--seed" => seed = take_val(args, &mut i, "--seed"),
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option '{arg}' for brasa generate");
                eprintln!();
                eprintln!("{BRASA_GENERATE_HELP}");
                process::exit(1);
            }
            _ => {
                eprintln!("error: unexpected argument '{}'", args[i]);
                process::exit(1);
            }
        }
        i += 1;
    }

    let checkpoint = checkpoint.unwrap_or_else(|| {
        eprintln!("error: --checkpoint is required");
        process::exit(1);
    });

    Cli::Brasa(BrasaArgs::Generate(BrasaGenerateArgs {
        checkpoint, preset, config, prompt, max_bytes, temperature, seed,
    }))
}

fn parse_brasa_bench(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{BRASA_BENCH_HELP}");
        process::exit(0);
    }

    let mut model_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --model requires a path");
                    process::exit(1);
                }
                model_path = Some(args[i].clone());
            }
            "--prompt" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --prompt requires text");
                    process::exit(1);
                }
                prompt = Some(args[i].clone());
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option '{arg}' for brasa bench");
                eprintln!();
                eprintln!("{BRASA_BENCH_HELP}");
                process::exit(1);
            }
            _ => {
                eprintln!("error: unexpected argument '{}'", args[i]);
                process::exit(1);
            }
        }
        i += 1;
    }

    let prompt = prompt.unwrap_or_else(|| BenchArgs::DEFAULT_PROMPT.to_string());
    Cli::Brasa(BrasaArgs::Bench(BrasaBenchArgs { model_path, prompt }))
}

fn parse_brasa_info(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{BRASA_INFO_HELP}");
        process::exit(0);
    }

    let mut preset: Option<String> = None;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --preset requires a name");
                    process::exit(1);
                }
                let name = args[i].as_str();
                if name != "tiny" && name != "medium" && name != "small" {
                    eprintln!("error: unknown preset '{name}' (use tiny, medium or small)");
                    process::exit(1);
                }
                preset = Some(args[i].clone());
            }
            arg if arg.starts_with('-') => {
                eprintln!("error: unknown option '{arg}' for brasa info");
                process::exit(1);
            }
            _ => {
                eprintln!("error: unexpected argument '{}'", args[i]);
                process::exit(1);
            }
        }
        i += 1;
    }

    Cli::Brasa(BrasaArgs::Info(BrasaInfoArgs { preset }))
}
