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
    iara serve <model_path> [--port PORT]

ARGUMENTS:
    <model_path>        Path to the model checkpoint or directory

OPTIONS:
    --port <PORT>       TCP port to listen on (default: 8080)
    --help              Show this help message

EXAMPLES:
    iara serve /media/llm-data/models/qwen2.5-1.5b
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

    Cli::Serve(ServeArgs { model_path, port })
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
