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
    Info,
    Check(CheckArgs),
    Version,
}


// ── Per-command arguments ──────────────────────────────────────────────────

#[derive(Debug)]
pub struct TrainArgs {
    /// Path to the TOML config file.
    pub config: Option<String>,
    /// Resume from this checkpoint directory.
    pub resume: Option<String>,
}

#[derive(Debug)]
pub struct ServeArgs {
    /// Path to the model (checkpoint or directory).
    pub model_path: String,
    /// TCP port for the HTTP server.
    pub port: u16,
    /// Quantize weights to Q4_0 after loading for faster decode.
    pub quantize: bool,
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
#[derive(Debug)]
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
    /// Sampling temperature (default: 0.8).
    pub temperature: f32,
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
    --resume <dir>      Resume training from a checkpoint directory
    --help              Show this help message

EXAMPLES:
    iara train configs/qwen-1.5b.toml
    iara train --resume /media/llm-data/checkpoints/step-5000";

const SERVE_HELP: &str = "\
iara serve -- start the HTTP inference server

USAGE:
    iara serve <model_path> [--port PORT] [--quantize]

ARGUMENTS:
    <model_path>        Path to the model checkpoint or directory

OPTIONS:
    --port <PORT>       TCP port to listen on (default: 8080)
    --quantize          Quantize weights to Q4_0 after loading (~2x decode speed)
    --help              Show this help message

EXAMPLES:
    iara serve /media/llm-data/models/qwen2.5-1.5b
    iara serve /media/llm-data/models/qwen2.5-0.5b --quantize
    iara serve ./checkpoint.safetensors --port 3000";

const BENCH_HELP: &str = "\
iara bench -- benchmark model loading, tokenization, and forward-pass throughput

USAGE:
    iara bench <model_path> [OPTIONS]

ARGUMENTS:
    <model_path>        Path to the HuggingFace model directory
                        (must contain config.json and *.safetensors)

OPTIONS:
    --prompt <TEXT>      Prompt text for tokenizer benchmark (default: built-in)
    --n-tokens <N>      Tokens to generate in forward pass (default: 128)
    --warmup <N>        Warmup iterations before measurement (default: 3)
    --steps <N>         Measurement iterations (default: 10)
    --batch-size <N>    Batch size (default: 1)
    --seq-len <N>       Sequence length (default: 512)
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
    --max-grad-norm <V> Max gradient norm for clipping (default: 1.0)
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
    --temperature <V>   Sampling temperature (default: 0.8)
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

    Cli::Train(TrainArgs { config, resume })
}

fn parse_serve(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{SERVE_HELP}");
        process::exit(0);
    }

    let mut model_path: Option<String> = None;
    let mut port: u16 = 8080;
    let mut quantize = false;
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

    Cli::Serve(ServeArgs { model_path, port, quantize })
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
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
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
                if name != "tiny" && name != "small" {
                    eprintln!("error: unknown preset '{name}' (use tiny or small)");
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
        checkpoint, preset, config, prompt, max_bytes, temperature,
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
                if name != "tiny" && name != "small" {
                    eprintln!("error: unknown preset '{name}' (use tiny or small)");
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
