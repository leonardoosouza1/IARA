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
    /// `iara inspect`: raw arguments.
    Inspect(Vec<String>),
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
    /// Address to listen on.
    pub host: String,
    /// Quantise HuggingFace weights to Q4_0 at load (same as `--format q4_0`).
    pub quantize: bool,
    /// Weight encoding for HuggingFace checkpoints on the quantised engine:
    /// `bf16` (lossless), `q8_0`, `q4_0`, `q5_0` or `q5_k`. GGUF files keep their own encoding.
    pub format: Option<String>,
    /// KV-cache length in tokens of the quantised engine.
    pub context: usize,
    /// Keep the KV cache between requests and reuse the common prefix.
    pub prompt_reuse: bool,
    /// `--slots` server: time the phases of every batched step (wall clock, in `/metrics`).
    pub phase_timing: bool,
    /// `--slots` server: answer `/slots` and `/metrics` (`None`: only when listening on this
    /// machine; they show the length and timing of other clients' requests).
    pub stats_endpoints: Option<bool>,
    /// `--slots` server: run each batched step's attention for all rows in one launch per layer.
    pub multi_attn_rows: bool,
    /// `--slots` server: batched steps of up to 4 rows run as one single-launch step.
    pub multi_fused: bool,
    /// File holding the API key clients must send.
    pub api_key_file: Option<String>,
    /// Parallel slots with continuous batching (quantised engine); `None` keeps the
    /// one-request-at-a-time server.
    pub slots: Option<usize>,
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
    /// Run the quantised engine with this encoding (`bf16`, `q8_0`, `q4_0`, `q5_0`, `q5_k`).
    pub format: Option<String>,
    /// Folder of earlier results: compare with the newest, then add this one.
    pub save: Option<String>,
    /// Quantised engine: also measure `decode_batch` with each of these numbers of sequences.
    pub seqs: Vec<usize>,
    /// `--seqs`: run each batched step's attention for all rows in one launch per layer.
    pub multi_attn_rows: bool,
    /// `--seqs`: batches of up to 4 rows run as one single-launch step.
    pub multi_fused: bool,
    /// `--seqs`: batches of fewer rows than this run each row on the single-sequence path.
    pub multi_single_below: usize,
    /// `--seqs`: after each timed batch size, time every kernel of a few steps (sync per launch).
    pub kernel_times: bool,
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
    /// Measure a checkpoint on broken text and sample from it.
    Probe(BrasaProbeArgs),
    /// Evaluate a checkpoint with byte-addressed memories.
    MemoryEval(BrasaTrainArgs),
    /// Serve a checkpoint over HTTP (OpenAI-style), several requests at once.
    Serve(BrasaServeArgs),
}

/// Arguments for `iara brasa serve`.
#[derive(Debug)]
pub struct BrasaServeArgs {
    /// Model shape (JSON).
    pub config: String,
    /// Checkpoint file.
    pub checkpoint: String,
    /// Sequences served at once (1 to 8).
    pub slots: usize,
    /// Address and port.
    pub host: String,
    pub port: u16,
    /// File holding the API key (else `IARA_API_KEY`).
    pub api_key_file: Option<String>,
    /// New prompt bytes read one per step on top of a slot's earlier text (0: never reuse).
    pub reuse_max: usize,
    /// Largest `max_tokens` (bytes) a request may get.
    pub max_bytes_cap: usize,
    /// Seconds an answer may take.
    pub request_timeout: u64,
    /// Name reported for the model.
    pub name: String,
}

/// Arguments for `iara brasa probe`.
#[derive(Debug, Default)]
pub struct BrasaProbeArgs {
    /// Path to checkpoint file.
    pub checkpoint: String,
    /// Held-out byte file.
    pub data: String,
    /// Preset name.
    pub preset: String,
    /// Blocks that are liquid layers (bit mask).
    pub liquid_layers: u64,
    /// Liquid gates frozen at their initial constants.
    pub liquid_frozen: bool,
    /// Address tables the checkpoint was trained with (as in training).
    pub memory_keys: Option<String>,
    /// Addresses never met in training read nothing, and the training file that tells which were met.
    pub memory_keys_seen: bool,
    pub memory_trust: Option<String>,
    pub seen_in: Option<String>,
    /// Broken versions per window and kind.
    pub draws: usize,
    /// Seed of the corruptions and of the sampling.
    pub seed: u64,
    /// Texts to continue (0 = none).
    pub samples: usize,
    /// Bytes generated per text.
    pub sample_bytes: usize,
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
    /// Maximum gradient norm for clipping (absent: `iara_brasa::trainer::DEFAULT_MAX_GRAD_NORM`,
    /// 0 = no clipping).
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
    /// Newest checkpoints to keep besides one per hour (0 = all).
    pub keep_last: usize,
    /// Continue from the newest checkpoint of this directory.
    pub resume: Option<String>,
    /// Accept an older checkpoint when the newest one is refused (default: stop with an error).
    pub resume_allow_older: bool,
    /// Local clock time `HH:MM` at which the run ends with a checkpoint.
    pub stop_at: Option<String>,
    /// File whose appearance ends the run (default: `STOP` in the output directory).
    pub stop_file: Option<String>,
    /// Second held-out file and how many of its bytes to use.
    pub val_data2: Option<String>,
    pub val_data2_bytes: Option<usize>,
    /// Continue the fixed prompts every N steps, M bytes each.
    pub sample_every: usize,
    pub sample_bytes: Option<usize>,
    /// Length of the run in steps: cosine horizon and end.
    pub total_steps: Option<u64>,
    /// Linear warm-up steps (default: total / 20, between 10 and 200).
    pub warmup_steps: Option<u64>,
    /// Learning-rate schedule: `cosine` (default) or `wsd`.
    pub schedule: Option<String>,
    /// WSD: first step of the linear decay.
    pub decay_from_step: Option<u64>,
    /// WSD: length of the decay in steps.
    pub decay_steps: Option<u64>,
    /// Held-out byte file.
    pub val_data: Option<String>,
    /// Byte bank container for a copier in `bank` mode.
    pub bank: Option<String>,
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
    /// Blocks whose attention becomes a liquid layer (bit mask).
    pub liquid_layers: u64,
    /// Keep the liquid gates at their initial constants.
    pub liquid_frozen: bool,
    /// Start the liquid gates with random input weights.
    pub liquid_gate_random: bool,
    /// Cohesion loss: kind of twin (see `twins.rs`).
    pub twins: Option<String>,
    /// Cohesion loss: weight lambda.
    pub twin_lambda: Option<f32>,
    /// Cohesion loss: margin in nats per window.
    pub twin_margin: Option<f32>,
    /// Address tables: off | pins | ngram, and the wrong-address control.
    pub memory_keys: Option<String>,
    pub memory_keys_wrong: bool,
    pub memory_keys_checked: bool,
    pub memory_keys_seen: bool,
    /// Trust in looked-up rows: full | evidence | garimpo | garimpo-rows, and k of evidence.
    pub memory_trust: Option<String>,
    pub memory_trust_k: Option<f32>,
    /// log2 of the evidence slots per table.
    pub memory_slots_log2: Option<usize>,
    /// Weight decay of touched rows; fraction of training samples that read nothing.
    pub memory_row_decay: Option<f32>,
    pub memory_drop: Option<f32>,
    /// Second held-out file, scored once after training; both are dumped per position.
    pub extra_val: Option<String>,
    /// Learning rate of the tables relative to the model (default 10).
    pub memory_lr_mult: Option<f32>,
    /// Initial gate of the tables (default 1).
    pub memory_gate_init: Option<f32>,
    /// Count memory in the logits, its wrong-context control and initial coefficient.
    pub count_memory: bool,
    pub count_memory_wrong: bool,
    /// Contexts of the counts: raw (default) | pins | ngram | words.
    pub count_keys: Option<String>,
    pub count_alpha_init: Option<f32>,
    /// Skip contexts never met; let the coefficient see the memory features.
    pub count_met: bool,
    pub count_features: bool,
    /// Start from the weights of a checkpoint.
    pub init_from: Option<String>,
    /// Build the counts from this file, then freeze them.
    pub counts_from: Option<String>,
    /// Train only the count coefficient.
    pub fit_mixer: bool,
    /// memory-eval: write the per-position losses here (f32).
    pub dump: Option<String>,
    /// memory-eval: training file for the seen/unseen split (default: --counts-from).
    pub seen_in: Option<String>,
    /// memory-eval: the count memory alone, without the network.
    pub count_alone: bool,
    /// memory-eval: the counts keep learning from the held-out windows already scored.
    pub count_online: bool,
    /// memory-eval: split by which table addresses occur in the --seen-in file.
    pub address_report: bool,
    /// memory-eval: per-position losses (--dump) of another arm.
    pub compare: Option<String>,
    /// memory-eval: bytes to sample after each built-in prompt.
    pub sample: usize,
    /// memory-eval: scoring batch (default: --batch-size).
    pub eval_batch: Option<usize>,
    /// Format of the matrix products: f32 (default), fp16 or bf16.
    pub precision: Option<String>,
    /// fp16 attention scores (fp16 dot products, F32 sums; head width 64).
    pub attention_half: bool,
    /// Keep nothing (measurements).
    pub no_save: bool,
    /// Launch every kernel on every step instead of replaying a recorded step.
    pub no_recorded_step: bool,
    /// Opt-in training kernels (RMSNorm backward in registers, AdamW with 16-byte accesses).
    pub fast_train_kernels: bool,
}

/// Block list such as `1,3,5,7` as a bit mask.
fn parse_layer_mask(list: &str) -> u64 {
    list.split(',').fold(0, |m, s| match s.trim().parse::<u32>() {
        Ok(i) if i < 64 => m | 1 << i,
        _ => {
            eprintln!("error: bad block index '{s}' in --liquid-layers");
            process::exit(1);
        }
    })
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
    /// Liquid layers the model was trained with.
    pub liquid_layers: u64,
    pub liquid_frozen: bool,
    /// Prompt bytes (UTF-8 string).
    pub prompt: String,
    /// Number of bytes to generate (default: 200).
    pub max_bytes: usize,
    /// Sampling temperature (default: 0.8; 0 takes the most likely byte).
    pub temperature: f32,
    /// Sampling seed (default: 1).
    pub seed: u64,
    /// More sampler settings as a JSON object with the names of the llama.cpp server.
    pub sampling: Option<String>,
    /// Stop strings: generation ends before the first one.
    pub stops: Vec<String>,
    /// Cached step reads fp16 copies of the matrices (`DecodeOptions::half_weights`).
    pub half_weights: bool,
    /// Fused cached step: `block` (one launch per block) or `step` (one launch per byte).
    pub fused: Option<String>,
    /// The byte is drawn on the device (top-k with temperature) and fed to the next step.
    pub device_pick: bool,
    /// Top-k of the device draw (default 40).
    pub top_k: usize,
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
    /// Model shape (JSON) to show instead.
    pub config: Option<String>,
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
    brasa   BRASA byte-level model (train, generate, bench, info)
    finetune  Fine-tune a pretrained Qwen2.5 model (train, eval, merge, sample)
    info    Show GPU device information
    inspect Show a model file: architecture, tokenizer, chat template, tensors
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
    iara train --resume runs/my-run
    iara train --resume runs/my-run --eval-only";

const SERVE_HELP: &str = "\
iara serve -- start the HTTP inference server

USAGE:
    iara serve <model_path> [--port PORT] [--host ADDR] [--context N] [--format F]

ARGUMENTS:
    <model_path>        A .gguf file or a HuggingFace model directory

OPTIONS:
    --port <PORT>       TCP port to listen on (default: 8080)
    --host <ADDR>       Address to listen on (default: 127.0.0.1, this machine only).
                        0.0.0.0 opens it to the network: the server has no login and no
                        encryption, so never do that on a machine with a public address
    --context <N>       Context length of the quantised engine (default: 4096)
    --format <F>        Encoding for HuggingFace weights: bf16 (lossless), q8_0, q4_0, q5_0, q5_k
                        (default: the f32 engine; GGUF files keep their encoding)
    --quantize          Same as --format q4_0
    --prompt-reuse      Keep the KV cache between requests and compute only what
                        follows the prefix shared with the previous request
    --phase-timing      With --slots: time each batched step's phases (wall clock, one
                        extra sync per step) and report them in /metrics
    --stats-endpoints <on|off>
                        With --slots: answer /slots and /metrics (default: on only when
                        listening on 127.0.0.1; they show other clients' request lengths).
                        Behind a reverse proxy on this host pass off, and limit clients at
                        the proxy: every proxied client arrives from loopback
    --multi-attn-rows   With --slots: the attention of all rows of a batched step in one
                        launch per layer instead of two launches per row (experimental)
    --multi-fused       With --slots: batched steps of up to 4 rows as ONE single-launch
                        step for all rows (experimental)
    --api-key-file <F>  Clients must send this key (Authorization: Bearer); also
                        read from IARA_API_KEY. Needed for addresses other than 127.0.0.1.
                        The file must be readable by its owner only (chmod 600)
    --slots <N>         N parallel requests (1-16) with continuous batching on the
                        quantised engine, llama.cpp-style server: /v1/chat/completions,
                        /v1/completions, /v1/models, /health, /tokenize, /detokenize,
                        /slots, /metrics; grammar, json_schema, logprobs, context shift
    --help              Show this help message

EXAMPLES:
    iara serve ./Qwen2.5-1.5B
    iara serve ./Qwen3-4B-Q4_K_M.gguf --context 8192
    iara serve ./qwen2.5-0.5b --format bf16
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
                        this encoding: bf16, q8_0, q4_0, q5_0, q5_k
    --save <DIR>        HuggingFace directories: write the result to DIR as JSON and
                        compare it with the newest one there (default: nothing is written)
    --quantize          Same as --format q4_0
    --seqs <LIST>       Quantised engine: aggregate decode speed of decode_batch with each
                        number of sequences in LIST (e.g. 1,2,4,8,16), against the
                        single-sequence path with and without the logits read to the host
    --multi-attn-rows   With --seqs: the attention of all rows in one launch per layer
    --multi-fused       With --seqs: batches of up to 4 rows as one single-launch step
    --kernel-times      With --seqs: then time each kernel of a few batched steps (a sync
                        after every launch; ranking only, not a profile)
    --multi-single-below <N>  With --seqs: batches of fewer than N rows run each row on
                        the single-sequence path (default 0: never)
    --help              Show this help message

EXAMPLES:
    iara bench ./qwen2.5-0.5b
    iara bench ./qwen2.5-1.5b --steps 20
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
    train        Train a BRASA byte model
    generate     Generate text from a trained checkpoint
    serve        Serve a checkpoint over HTTP (OpenAI completions and chat, slots)
    bench        Benchmark byte tokenization vs BPE
    info         Show BRASA model configuration and parameter counts
    probe        Experimental: loss of a checkpoint on real and on broken text
    memory-eval  Experimental: score the byte-addressed memories (options in train --help)

Run `iara brasa <subcommand> --help` for details.";

const BRASA_TRAIN_HELP: &str = "\
iara brasa train -- train a BRASA byte model

USAGE:
    iara brasa train --preset tiny --data <path> --output <dir>
    iara brasa train --config <config.json> --data <path> --output <dir>

OPTIONS:
    --help              Show this help message
    --preset <NAME>     Use preset config: tiny (1.4 M parameters), medium (9.4 M), small (53 M)
    --config <PATH>     Path to a JSON config file (overrides --preset)
    --data <PATH>       Path to raw byte training data (text file)
    --output <DIR>      Where checkpoints go. Needed, unless --resume names the folder or --no-save is given
    --no-save           Measure only: keep nothing
    --epochs <N>        Number of training epochs (default: 5)
    --lr <RATE>         Peak learning rate (default: 1e-3)
    --batch-size <N>    Batch size (default: 1)
    --log-every <N>     Log metrics every N steps (default: 1)
    --ckpt-every <N>    Also save every N steps (default 0: only the last step is saved)
    --max-grad-norm <V> Global-norm gradient clipping (0 or absent = no clipping)
    --seed <N>          Seed for weight init and all PRNGs (default: 42)
    --max-steps <N>     Stop after N steps (cosine horizon unchanged)
    --keep-last <N>     Keep the N newest checkpoints and the first of every hour (default 0 = keep all)
    --resume <DIR>      Continue from the newest checkpoint in DIR (baseline and liquid runs); same flags as
                        the first run: bit-identical to a run that was never interrupted. A refused newest
                        checkpoint (damaged, incomplete, other shape) stops the run with an error naming it
    --resume-allow-older  With --resume: continue from the newest checkpoint that IS usable when newer ones
                        are refused (the refused files and reasons are printed; their steps are trained again)
    --stop-at <HH:MM>   End at this local clock time with a final checkpoint (the schedule keeps its length)
    --stop-file <PATH>  End when this file appears (default: STOP in --output)
    --val-data2 <PATH>  Second held-out file, logged as 'val2 step'
    --val-data2-bytes <N>  Use only its first N bytes
    --sample-every <N>  Every N steps continue 3 fixed prompts into samples.txt in --output (0 = never)
    --sample-bytes <N>  Bytes per continuation (default 200)
    --total-steps <N>   Length of the run: cosine horizon and end (default: all the data)
    --warmup-steps <N>  Linear warm-up (default: total / 20, between 10 and 200)
    --schedule <S>      cosine (default): warm-up, then cosine to 1 % of --lr at --total-steps.
                        wsd: warm-up, then constant --lr (plateau); needs --warmup-steps. Stop the plateau
                        with --max-steps / --stop-at / STOP and continue it later with --resume (the data
                        file may grow at its end). Close any checkpoint with a short decay branch:
                        --resume <plateau dir> --output <new dir> --decay-from-step S --decay-steps D
                        (S >= the checkpoint step; linear to 1 % of --lr; the run ends at step S + D)
    --decay-from-step <S>  wsd: first step of the linear decay (absent = plateau only)
    --decay-steps <D>   wsd: length of the decay in steps
    --val-data <PATH>   Held-out byte file (non-overlapping windows, forward only)
    --bank <PATH>       Byte bank container (.bmem) for a model whose config has copier bank or bank_shifted
    --val-every <N>     Held-out eval every N steps (0 = only at the end)
    --gemm-plan <file>      parts per matrix product: read if it exists, else tuned once and written
    --precision <P>         f32 (default) | fp16 | bf16: format of the matrix products. Weights,
                            AdamW, norms, softmax, loss and sums stay F32. fp16 uses dynamic
                            loss scaling; bf16 is for CDNA3 (slow on RDNA2)
    --attention-half        with --precision fp16 and head width 64: attention scores from Q, K, V
                            and dO rounded to fp16, two products per instruction (faster on RDNA2;
                            weighted sums stay F32; changes the rounding, so off by default)
    --no-recorded-step      launch every kernel on every step (default: record the step once,
                            replay it with one call; same results)
    --fast-train-kernels    opt-in: RMSNorm backward in registers and AdamW with 16-byte accesses
                            (same bits as the default kernels on gfx1030 / ROCm 7.2.1; the
                            equality depends on the compiler, check it on other cards)

EXPERIMENTAL, all off by default. Research arms and their controls: they can change or
go away, and most do not work with --resume. The model shape of --config can also name
experimental pieces (copier, liquid_parallel, scales, boundaries, hippocampus).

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

  Liquid layers:
    --liquid-layers <LIST>  blocks whose attention is replaced by a liquid layer, e.g. 1,3,5,7
                            (same number of weights)
    --liquid-frozen         control: the time gates stay at their initial constants
    --liquid-gate-random    start the time gates with random input weights instead of zero

  Cohesion loss:
    --twins <KIND>          cohesion loss: every window trains with a broken twin; loss =
                            NLL_real + lambda * softplus(margin - (NLL_twin - NLL_real)).
                            swap | shuffle-words | foreign-sentence | agreement | other-window
    --twin-lambda <L>       weight of the cohesion term (needed with --twins)
    --twin-margin <M>       margin in nats per window (needed with --twins)

  Memories (whole-batch step only):
    --memory-keys <K>       off | pins | ngram | words | board | mix24 | mix4: three trained tables addressed by the bytes so far
    --memory-keys-wrong     control: addresses of another window of the batch
    --memory-keys-seen      an address never met in an earlier batch reads zeros (memory-eval: needs --seen-in)
    --memory-trust <T>      full (default) | evidence: row x n/(n+k) | garimpo: row used only if the mean benefit of its
                            address beats 2 ln(M) x variance of the mean | garimpo-rows: the same, one record per row
    --memory-trust-k <V>    k of evidence (default 8)
    --memory-slots-log2 <N> evidence slots per table = 2^N, 4 bytes each, 3 tables (default 25; addresses that
                            share a slot add up their counts: long corpora need more slots)
    --memory-row-decay <V>  weight decay of touched rows (default 0)
    --memory-drop <P>       fraction of training samples that read nothing from the tables (default 0)
    --extra-val <file>      second held-out file scored after training; both files dumped per position
    --memory-keys-checked   a row answers only to the address that owns it (majority vote), others read zeros
    --memory-lr-mult <V>    learning rate of the tables relative to --lr (default 10)
    --memory-gate-init <V>  initial per-channel gate (default 1; tables start at zero)
    --count-memory          add alpha(h) * log p of online next-byte counts (orders 3, 4, 6) to the logits
    --count-memory-wrong    control: counts queried with the contexts of another window
    --count-keys <K>        contexts of the counts: raw (default) | pins | ngram | words | board | mix24 | mix4
    --count-met             skip contexts never met in an earlier batch (they read another context sharing the row)
    --count-features        alpha also sees the evidence per order and how the memory did on the last 32 bytes
    --count-alpha-init <V>  initial alpha (default 0)
    --init-from <ckpt>      start from the weights of a checkpoint
    --counts-from <file>    build the counts from this training file, then keep them frozen
    --fit-mixer             train only alpha (needs --init-from and --counts-from)

  iara brasa memory-eval, experimental (same model flags, --init-from, --counts-from, --val-data):
    --dump <file>           per-position losses (f32, nats)
    --seen-in <file>        split positions by whether their last 6 bytes occur in this file
    --count-alone           the count memory without the network
    --address-report        split by which table addresses occur in the --seen-in file
    --compare <file>        losses (--dump) of another arm, shown next to the address report
    --count-online          add each scored held-out batch to the counts (score first)
    --sample <N>            sample N bytes after each built-in prompt
    --eval-batch <N>        scoring batch (default: --batch-size, which also sets the count replay)

EXAMPLES:
    iara brasa train --preset tiny --data corpus.txt --output runs/tiny
    iara brasa train --preset tiny --data corpus.txt --resume runs/tiny
    iara brasa train --preset small --data data.txt --output runs/small --epochs 10 --lr 3e-4 --batch-size 4";

const BRASA_GENERATE_HELP: &str = "\
iara brasa generate -- generate text from a trained BRASA checkpoint

USAGE:
    iara brasa generate --checkpoint <path> --preset <name> [OPTIONS]

OPTIONS:
    --checkpoint <PATH> Path to a .safetensors checkpoint file
    --preset <NAME>     Model preset: tiny, medium or small (the one it was trained with)
    --config <PATH>     JSON config file (overrides --preset)
    --liquid-layers <LIST>, --liquid-frozen
                        Experimental: the same values as in training
    --prompt <TEXT>     Prompt text (default: empty)
    --max-bytes <N>     Bytes to generate (default: 200)
    --temperature <V>   Sampling temperature (default: 0.8; 0 = most likely byte)
    --seed <N>          Sampling seed (default: 1)
    --sampling <JSON>   More sampler settings, names as in the llama.cpp server, e.g.
                        '{\"top_k\":40,\"min_p\":0.05,\"repeat_penalty\":1.1,\"dry_multiplier\":0.8}'
                        (default: temperature alone, the whole distribution)
    --stop <TEXT>       End before this text (repeatable)
    --half-weights      Cached step reads fp16 copies of the matrices (sums stay F32): faster,
                        logits move by about 5e-4 relative, so sampled text can differ
    --fused <block|step>
                        Cached step in one launch per block or one launch per byte (same
                        logits bit for bit; one sequence, one scale, no copier)
    --device-pick       Draw each byte on the device (top-k with --temperature, --top-k) and
                        feed it to the next step: no host round-trip per byte; the text is
                        printed at the end. Not with --sampling. NOTE: its random stream is
                        not that of the default sampler, so the same --seed gives a DIFFERENT
                        sampled text than without --device-pick (greedy text is the same)
    --top-k <N>         Top-k of --device-pick (default: 40)
    --help              Show this help message

EXAMPLES:
    iara brasa generate --checkpoint runs/small/brasa-step-100.safetensors --preset small
    iara brasa generate --checkpoint ckpt.safetensors --preset tiny --prompt 'O que' --max-bytes 500";

const BRASA_BENCH_HELP: &str = "\
iara brasa bench -- benchmark byte tokenization vs BPE

USAGE:
    iara brasa bench [OPTIONS]

Compares BRASA's byte tokenization (each byte widened to a u32 id) against
BPE tokenization from a HuggingFace tokenizer.json. Demonstrates the
fundamental speed advantage of byte-level vocabulary.

OPTIONS:
    --model <PATH>      Path to HF model dir with tokenizer.json (for BPE comparison)
    --prompt <TEXT>      Text to benchmark (default: built-in)
    --help              Show this help message

EXAMPLES:
    iara brasa bench
    iara brasa bench --model ./qwen2.5-0.5b";

const BRASA_INFO_HELP: &str = "\
iara brasa info -- show BRASA model info

USAGE:
    iara brasa info [--preset tiny|medium|small | --config FILE]

Shows model configuration, parameter count breakdown, and architecture
details. Without --preset, shows all three.

OPTIONS:
    --preset <NAME>     Show only this preset (tiny, medium or small)
    --config <FILE>     Show the model of this JSON shape and its exact parameter count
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
        "inspect" => {
            if args.len() < 3 || has_help(&args[2..]) {
                println!("iara inspect <model.gguf | model dir> [--tensors]\n\nPrint architecture, tokenizer, chat template, metadata and tensor types without loading weights.");
                process::exit(0);
            }
            Cli::Inspect(args[2..].to_vec())
        }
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
    let mut host = iara_serve::ServerConfig::default().host;
    let mut quantize = false;
    let mut format = None;
    let mut context = iara_serve::model_server::DEFAULT_CONTEXT;
    let mut prompt_reuse = false;
    let mut multi_attn_rows = false;
    let mut multi_fused = false;
    let mut phase_timing = false;
    let mut stats_endpoints = None;
    let mut api_key_file = None;
    let mut slots = None;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--slots" => {
                let n = parse_positive_usize(&take_val::<String>(args, &mut i, "--slots"), "--slots");
                if n > 16 {
                    eprintln!("error: --slots must be 1 to 16");
                    process::exit(1);
                }
                slots = Some(n);
            }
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
            "--host" => host = take_val(args, &mut i, "--host"),
            "--format" => {
                i += 1;
                if i >= args.len() || !matches!(args[i].as_str(), "bf16" | "q8_0" | "q4_0" | "q5_0" | "q5_k") {
                    eprintln!("error: --format requires bf16, q8_0, q4_0, q5_0 or q5_k");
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
            "--prompt-reuse" => prompt_reuse = true,
            "--phase-timing" => phase_timing = true,
            "--stats-endpoints" => stats_endpoints = match take_val::<String>(args, &mut i, "--stats-endpoints").as_str() {
                "on" => Some(true),
                "off" => Some(false),
                v => {
                    eprintln!("error: --stats-endpoints takes on or off, not '{v}'");
                    std::process::exit(2);
                }
            },
            "--multi-attn-rows" => multi_attn_rows = true,
            "--multi-fused" => multi_fused = true,
            "--api-key-file" => api_key_file = Some(take_val(args, &mut i, "--api-key-file")),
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

    Cli::Serve(ServeArgs { model_path, port, host, quantize, format, context, prompt_reuse, phase_timing, stats_endpoints, multi_attn_rows, multi_fused, api_key_file, slots })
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
    let mut save = None;
    let mut seqs = Vec::new();
    let mut multi_attn_rows = false;
    let mut multi_fused = false;
    let mut multi_single_below = 0;
    let mut kernel_times = false;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--save" => save = Some(take_val(args, &mut i, "--save")),
            "--multi-attn-rows" => multi_attn_rows = true,
            "--multi-fused" => multi_fused = true,
            "--kernel-times" => kernel_times = true,
            "--multi-single-below" => {
                let v: String = take_val(args, &mut i, "--multi-single-below");
                multi_single_below = parse_positive_usize(v.trim(), "--multi-single-below");
            }
            "--seqs" => {
                let v: String = take_val(args, &mut i, "--seqs");
                seqs = v.split(',').map(|s| parse_positive_usize(s.trim(), "--seqs")).collect();
                if seqs.iter().any(|&n| n > 16) {
                    eprintln!("error: --seqs takes 1 to 16 sequences per batch");
                    process::exit(1);
                }
            }
            "--format" => {
                i += 1;
                if i >= args.len() || !matches!(args[i].as_str(), "bf16" | "q8_0" | "q4_0" | "q5_0" | "q5_k") {
                    eprintln!("error: --format requires bf16, q8_0, q4_0, q5_0 or q5_k");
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
        save,
        seqs,
        multi_attn_rows,
        multi_fused,
        multi_single_below,
        kernel_times,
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

/// `iara brasa --help` is the help of the group, `iara brasa train --help` that of `train`.
fn parse_brasa(args: &[String]) -> Cli {
    if args.is_empty() || has_help(&args[..1]) {
        if args.is_empty() {
            eprintln!("error: brasa requires a subcommand (train, generate, bench, info, probe, memory-eval)");
            eprintln!();
        }
        println!("{BRASA_HELP}");
        process::exit(if args.is_empty() { 1 } else { 0 });
    }

    let sub = args[0].as_str();
    match sub {
        "train" => parse_brasa_train(&args[1..]),
        "generate" => parse_brasa_generate(&args[1..]),
        "memory-eval" => match parse_brasa_train(&args[1..]) {
            Cli::Brasa(BrasaArgs::Train(a)) => Cli::Brasa(BrasaArgs::MemoryEval(a)),
            other => other,
        },
        "bench" => parse_brasa_bench(&args[1..]),
        "info" => parse_brasa_info(&args[1..]),
        "probe" => parse_brasa_probe(&args[1..]),
        "serve" => parse_brasa_serve(&args[1..]),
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
                    eprintln!("error: --preset requires a name (tiny, medium or small)");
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
                epochs = Some(parse_positive_usize(&args[i], "--epochs"));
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
                batch_size = Some(parse_positive_usize(&args[i], "--batch-size"));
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
            "--memory-keys" => {
                let m: String = take_val(args, &mut i, "--memory-keys");
                if !matches!(m.as_str(), "off" | "pins" | "ngram" | "words" | "board" | "mix24" | "mix4") {
                    eprintln!("error: --memory-keys must be off, pins, ngram, words, board, mix24 or mix4");
                    process::exit(1);
                }
                extra.memory_keys = Some(m);
            }
            "--memory-keys-wrong" => extra.memory_keys_wrong = true,
            "--memory-trust" => {
                let m: String = take_val(args, &mut i, "--memory-trust");
                if !matches!(m.as_str(), "full" | "evidence" | "garimpo" | "garimpo-rows") {
                    eprintln!("error: --memory-trust must be full, evidence, garimpo or garimpo-rows");
                    process::exit(1);
                }
                extra.memory_trust = Some(m);
            }
            "--memory-trust-k" => extra.memory_trust_k = Some(take_val(args, &mut i, "--memory-trust-k")),
            "--memory-row-decay" => extra.memory_row_decay = Some(take_val(args, &mut i, "--memory-row-decay")),
            "--memory-drop" => extra.memory_drop = Some(take_val(args, &mut i, "--memory-drop")),
            "--extra-val" => extra.extra_val = Some(take_val(args, &mut i, "--extra-val")),
            "--memory-keys-seen" => extra.memory_keys_seen = true,
            "--memory-keys-checked" => extra.memory_keys_checked = true,
            "--memory-lr-mult" => extra.memory_lr_mult = Some(take_val(args, &mut i, "--memory-lr-mult")),
            "--memory-gate-init" => extra.memory_gate_init = Some(take_val(args, &mut i, "--memory-gate-init")),
            "--count-memory" => extra.count_memory = true,
            "--count-memory-wrong" => {
                extra.count_memory = true;
                extra.count_memory_wrong = true;
            }
            "--count-keys" => {
                let m: String = take_val(args, &mut i, "--count-keys");
                if !matches!(m.as_str(), "raw" | "pins" | "ngram" | "words" | "board" | "mix24" | "mix4") {
                    eprintln!("error: --count-keys must be raw, pins, ngram, words, board, mix24 or mix4");
                    process::exit(1);
                }
                extra.count_memory = true;
                extra.count_keys = Some(m);
            }
            "--count-met" => extra.count_met = true,
            "--count-features" => extra.count_features = true,
            "--count-alpha-init" => extra.count_alpha_init = Some(take_val(args, &mut i, "--count-alpha-init")),
            "--init-from" => extra.init_from = Some(take_val(args, &mut i, "--init-from")),
            "--counts-from" => extra.counts_from = Some(take_val(args, &mut i, "--counts-from")),
            "--fit-mixer" => extra.fit_mixer = true,
            "--dump" => extra.dump = Some(take_val(args, &mut i, "--dump")),
            "--seen-in" => extra.seen_in = Some(take_val(args, &mut i, "--seen-in")),
            "--address-report" => extra.address_report = true,
            "--compare" => extra.compare = Some(take_val(args, &mut i, "--compare")),
            "--count-online" => extra.count_online = true,
            "--count-alone" => extra.count_alone = true,
            "--eval-batch" => extra.eval_batch = Some(take_val(args, &mut i, "--eval-batch")),
            "--sample" => extra.sample = take_val(args, &mut i, "--sample"),
            "--seed" => extra.seed = Some(take_val(args, &mut i, "--seed")),
            "--max-steps" => extra.max_steps = Some(take_val(args, &mut i, "--max-steps")),
            "--keep-last" => extra.keep_last = take_val(args, &mut i, "--keep-last"),
            "--resume" => extra.resume = Some(take_val(args, &mut i, "--resume")),
            "--resume-allow-older" => extra.resume_allow_older = true,
            "--stop-at" => extra.stop_at = Some(take_val(args, &mut i, "--stop-at")),
            "--stop-file" => extra.stop_file = Some(take_val(args, &mut i, "--stop-file")),
            "--val-data2" => extra.val_data2 = Some(take_val(args, &mut i, "--val-data2")),
            "--val-data2-bytes" => extra.val_data2_bytes = Some(take_val(args, &mut i, "--val-data2-bytes")),
            "--sample-every" => extra.sample_every = take_val(args, &mut i, "--sample-every"),
            "--sample-bytes" => extra.sample_bytes = Some(take_val(args, &mut i, "--sample-bytes")),
            "--total-steps" => extra.total_steps = Some(take_val(args, &mut i, "--total-steps")),
            "--warmup-steps" => extra.warmup_steps = Some(take_val(args, &mut i, "--warmup-steps")),
            "--schedule" => extra.schedule = Some(take_val(args, &mut i, "--schedule")),
            "--decay-from-step" => extra.decay_from_step = Some(take_val(args, &mut i, "--decay-from-step")),
            "--decay-steps" => extra.decay_steps = Some(take_val(args, &mut i, "--decay-steps")),
            "--memory-slots-log2" => extra.memory_slots_log2 = Some(take_val(args, &mut i, "--memory-slots-log2")),
            "--val-data" => extra.val_data = Some(take_val(args, &mut i, "--val-data")),
            "--bank" => extra.bank = Some(take_val(args, &mut i, "--bank")),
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
            "--liquid-layers" => extra.liquid_layers = parse_layer_mask(&take_val::<String>(args, &mut i, "--liquid-layers")),
            "--liquid-frozen" => extra.liquid_frozen = true,
            "--liquid-gate-random" => extra.liquid_gate_random = true,
            "--twins" => extra.twins = Some(take_val(args, &mut i, "--twins")),
            "--twin-lambda" => extra.twin_lambda = Some(take_val(args, &mut i, "--twin-lambda")),
            "--twin-margin" => extra.twin_margin = Some(take_val(args, &mut i, "--twin-margin")),
            "--gemm-plan" => extra.gemm_plan = Some(take_val(args, &mut i, "--gemm-plan")),
            "--precision" => extra.precision = Some(take_val(args, &mut i, "--precision")),
            "--no-save" => extra.no_save = true,
            "--attention-half" => extra.attention_half = true,
            "--no-recorded-step" => extra.no_recorded_step = true,
            "--fast-train-kernels" => extra.fast_train_kernels = true,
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
    let (mut liquid_layers, mut liquid_frozen) = (0, false);
    let (mut sampling, mut stops) = (None, Vec::new());
    let (mut half_weights, mut fused, mut device_pick, mut top_k) = (false, None, false, 40usize);
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--sampling" => sampling = Some(take_val::<String>(args, &mut i, "--sampling")),
            "--half-weights" => half_weights = true,
            "--fused" => fused = Some(take_val::<String>(args, &mut i, "--fused")),
            "--device-pick" => device_pick = true,
            "--top-k" => top_k = take_val(args, &mut i, "--top-k"),
            "--stop" => stops.push(take_val::<String>(args, &mut i, "--stop")),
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
            "--liquid-layers" => liquid_layers = parse_layer_mask(&take_val::<String>(args, &mut i, "--liquid-layers")),
            "--liquid-frozen" => liquid_frozen = true,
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
        checkpoint, preset, config, liquid_layers, liquid_frozen, prompt, max_bytes, temperature, seed, sampling, stops,
        half_weights, fused, device_pick, top_k,
    }))
}

fn parse_brasa_serve(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{BRASA_SERVE_HELP}");
        process::exit(0);
    }
    let mut a = BrasaServeArgs {
        config: String::new(), checkpoint: String::new(), slots: 4, host: "127.0.0.1".into(), port: 8080, api_key_file: None,
        reuse_max: 0, max_bytes_cap: 4096, request_timeout: 300, name: "brasa".into(),
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => a.config = take_val(args, &mut i, "--config"),
            "--checkpoint" => a.checkpoint = take_val(args, &mut i, "--checkpoint"),
            "--slots" => a.slots = take_val(args, &mut i, "--slots"),
            "--host" => a.host = take_val(args, &mut i, "--host"),
            "--port" => a.port = take_val(args, &mut i, "--port"),
            "--api-key-file" => a.api_key_file = Some(take_val(args, &mut i, "--api-key-file")),
            "--reuse-max" => a.reuse_max = take_val(args, &mut i, "--reuse-max"),
            "--max-bytes-cap" => a.max_bytes_cap = take_val(args, &mut i, "--max-bytes-cap"),
            "--request-timeout" => a.request_timeout = take_val(args, &mut i, "--request-timeout"),
            "--name" => a.name = take_val(args, &mut i, "--name"),
            other => {
                eprintln!("error: unknown option '{other}' for brasa serve");
                eprintln!();
                eprintln!("{BRASA_SERVE_HELP}");
                process::exit(1);
            }
        }
        i += 1;
    }
    if a.config.is_empty() || a.checkpoint.is_empty() || !(1..=8).contains(&a.slots) {
        eprintln!("error: brasa serve needs --config and --checkpoint, and --slots from 1 to 8");
        process::exit(1);
    }
    Cli::Brasa(BrasaArgs::Serve(a))
}

const BRASA_SERVE_HELP: &str = "\
iara brasa serve -- serve a BRASA checkpoint with an OpenAI-style API

USAGE:
    iara brasa serve --config <cfg.json> --checkpoint <file.safetensors> [OPTIONS]

    POST /v1/completions, POST /v1/chat/completions (stream, stop, max_tokens = bytes,
    and the sampler settings of the llama.cpp server), GET /v1/models, /health, /metrics.
    Chat turns are written \"Pergunta: ...\" and \"Resposta: ...\", as in the lessons.

OPTIONS:
    --slots <N>             Requests served at once, 1 to 8 (default 4)
    --host <ADDR>           Default 127.0.0.1; any other address needs an API key
    --port <N>              Default 8080
    --api-key-file <PATH>   Key clients send as `Authorization: Bearer` (or IARA_API_KEY)
    --reuse-max <N>         A prompt that extends a slot's text by at most N bytes reads only
                            those bytes (default 0 = off). Single-user servers only: the
                            reported cached_tokens and the latency tell a client whether
                            another client's prompt and answer start its own prompt
    --max-bytes-cap <N>     Most bytes per answer (default 4096)
    --request-timeout <S>   Seconds per answer (default 300)
    --name <NAME>           Model name in answers (default brasa)";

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

const BRASA_PROBE_HELP: &str = "\
iara brasa probe -- surprise of a checkpoint on broken held-out text, and samples

USAGE:
    iara brasa probe --checkpoint <path> --data <held-out file> [OPTIONS]

OPTIONS:
    --preset <NAME>         Model preset (default: medium)
    --liquid-layers <LIST>  as in training
    --liquid-frozen         as in training
    --memory-keys <K>       as in training
    --memory-keys-seen      as in training; needs --seen-in <training file>
    --memory-trust <T>      as in training (k = 8); evidence needs --seen-in <training file>
    --draws <N>             broken versions per window and kind (default: 2; 0 = loss only)
    --seed <N>              corruption and sampling seed (default: 1)
    --samples <N>           continue N held-out prompts of 256 bytes (default: 0)
    --sample-bytes <N>      bytes per continuation (default: 400)";

fn parse_brasa_probe(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{BRASA_PROBE_HELP}");
        process::exit(0);
    }
    let mut a = BrasaProbeArgs { preset: "medium".into(), draws: 2, seed: 1, sample_bytes: 400, ..Default::default() };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--checkpoint" => a.checkpoint = take_val(args, &mut i, "--checkpoint"),
            "--data" => a.data = take_val(args, &mut i, "--data"),
            "--preset" => a.preset = take_val(args, &mut i, "--preset"),
            "--liquid-layers" => a.liquid_layers = parse_layer_mask(&take_val::<String>(args, &mut i, "--liquid-layers")),
            "--liquid-frozen" => a.liquid_frozen = true,
            "--memory-keys-seen" => a.memory_keys_seen = true,
            "--memory-trust" => {
                let m: String = take_val(args, &mut i, "--memory-trust");
                if !matches!(m.as_str(), "full" | "evidence" | "garimpo" | "garimpo-rows") {
                    eprintln!("error: --memory-trust must be full, evidence, garimpo or garimpo-rows");
                    process::exit(1);
                }
                a.memory_trust = Some(m);
            }
            "--seen-in" => a.seen_in = Some(take_val(args, &mut i, "--seen-in")),
            "--memory-keys" => {
                let m: String = take_val(args, &mut i, "--memory-keys");
                if !matches!(m.as_str(), "off" | "pins" | "ngram" | "words" | "board" | "mix24" | "mix4") {
                    eprintln!("error: --memory-keys must be off, pins, ngram, words, board, mix24 or mix4");
                    process::exit(1);
                }
                a.memory_keys = Some(m);
            }
            "--draws" => a.draws = take_val(args, &mut i, "--draws"),
            "--seed" => a.seed = take_val(args, &mut i, "--seed"),
            "--samples" => a.samples = take_val(args, &mut i, "--samples"),
            "--sample-bytes" => a.sample_bytes = take_val(args, &mut i, "--sample-bytes"),
            other => {
                eprintln!("error: unknown option '{other}' for brasa probe\n\n{BRASA_PROBE_HELP}");
                process::exit(1);
            }
        }
        i += 1;
    }
    if a.checkpoint.is_empty() || a.data.is_empty() {
        eprintln!("error: brasa probe needs --checkpoint and --data\n\n{BRASA_PROBE_HELP}");
        process::exit(1);
    }
    Cli::Brasa(BrasaArgs::Probe(a))
}

fn parse_brasa_info(args: &[String]) -> Cli {
    if has_help(args) {
        println!("{BRASA_INFO_HELP}");
        process::exit(0);
    }

    let mut preset: Option<String> = None;
    let mut config: Option<String> = None;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--config" => config = Some(take_val(args, &mut i, "--config")),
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

    Cli::Brasa(BrasaArgs::Info(BrasaInfoArgs { preset, config }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--max-grad-norm` has one default, `iara_brasa::trainer::DEFAULT_MAX_GRAD_NORM`:
    /// the help, the doc of the field and the value applied when the flag is
    /// absent all say the same (the field doc once said 1.0 while 0 was applied).
    #[test]
    fn max_grad_norm_default_has_one_source() {
        let default = iara_brasa::trainer::DEFAULT_MAX_GRAD_NORM;
        assert_eq!(default, 0.0);
        let help = BRASA_TRAIN_HELP.lines().find(|l| l.contains("--max-grad-norm")).expect("help line");
        assert!(help.contains("0 or absent = no clipping"), "{help}");
        let args_src = include_str!("args.rs");
        let field = args_src.find("pub max_grad_norm: Option<f32>").expect("field");
        let doc = &args_src[args_src[..field].rfind("pub ").unwrap_or(0)..field];
        assert!(doc.contains("DEFAULT_MAX_GRAD_NORM") && !doc.contains("1.0"), "field doc: {doc}");
        let cli_src = include_str!("commands/brasa.rs");
        assert!(cli_src.contains("max_grad_norm.unwrap_or(iara_brasa::trainer::DEFAULT_MAX_GRAD_NORM)"),
            "the CLI applies another default when the flag is absent");
        assert_eq!(BrasaTrainArgs::default().max_grad_norm, None);
    }

    #[test]
    fn experimental_options_are_labelled_and_off() {
        let at = |t: &str| BRASA_TRAIN_HELP.find(t).unwrap_or_else(|| panic!("{t} is not in the help"));
        let from = at("EXPERIMENTAL");
        for o in ["--stress-mode", "--garimpo ", "--liquid-layers", "--twins", "--memory-keys", "--count-memory", "--fit-mixer"] {
            assert!(at(o) > from, "{o}");
        }
        for o in ["--output", "--resume", "--precision", "--no-save", "--gemm-plan", "--schedule", "--decay-from-step", "--decay-steps"] { assert!(at(o) < from, "{o}"); }
        let a = BrasaTrainArgs::default();
        assert!(a.twins.is_none() && a.memory_keys.is_none() && a.stress_mode.is_none() && a.garimpo.is_none() && a.liquid_layers == 0 && !a.count_memory);
    }
}

#[cfg(test)]
mod serve_tests {
    use super::*;

    /// `brasa generate` parses the cached-step flags; they are off without them.
    #[test]
    fn brasa_generate_parses_the_step_flags() {
        let args = |extra: &[&str]| -> Vec<String> {
            ["--checkpoint", "w.safetensors", "--preset", "tiny"].iter().chain(extra).map(|s| s.to_string()).collect()
        };
        match parse_brasa_generate(&args(&[])) {
            Cli::Brasa(BrasaArgs::Generate(a)) => assert!(!a.half_weights && a.fused.is_none() && !a.device_pick && a.top_k == 40),
            other => panic!("unexpected {other:?}"),
        }
        match parse_brasa_generate(&args(&["--half-weights", "--fused", "step", "--device-pick", "--top-k", "7"])) {
            Cli::Brasa(BrasaArgs::Generate(a)) => {
                assert!(a.half_weights && a.fused.as_deref() == Some("step") && a.device_pick && a.top_k == 7)
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    /// Prompt reuse is opt-in: by default no slot state is kept for a later
    /// request (from a review: reuse tells one client what another one asked).
    #[test]
    fn brasa_serve_reuse_is_off_by_default() {
        let args: Vec<String> = ["--config", "c.json", "--checkpoint", "w.safetensors"].iter().map(|s| s.to_string()).collect();
        match parse_brasa_serve(&args) {
            Cli::Brasa(BrasaArgs::Serve(a)) => assert_eq!(a.reuse_max, 0),
            other => panic!("unexpected {other:?}"),
        }
        let mut on = args.clone();
        on.extend(["--reuse-max".to_string(), "256".to_string()]);
        match parse_brasa_serve(&on) {
            Cli::Brasa(BrasaArgs::Serve(a)) => assert_eq!(a.reuse_max, 256),
            other => panic!("unexpected {other:?}"),
        }
    }
}
