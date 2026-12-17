//! `iara finetune` — fine-tune a pretrained Qwen2.5 model.

use std::path::PathBuf;
use std::process;

use iara_finetune::checkpoint::{load_adapter, load_model, merge_adapter, read_adapter_config, SaveType};
use iara_finetune::data::{default_cache_dir, ChatTemplate};
use iara_finetune::model::{LoraSpec, Method, Options, Precision};
use iara_finetune::sample::Sampler;
use iara_finetune::signal;
use iara_finetune::trainer::{load_set, train, TokenWeights, TrainConfig, ValSet};
use iara_hip::dispatch::GpuContext;

const HELP: &str = "\
iara finetune -- fine-tune a pretrained Qwen2.5 model (Hugging Face directory)

USAGE:
    iara finetune train  --model DIR --data FILE --output DIR [options]
    iara finetune eval   --model DIR [--adapter DIR] --val NAME=FILE [options]
    iara finetune merge  --model DIR --adapter DIR --output DIR [--save-dtype T]
    iara finetune sample --model DIR --prompt TEXT [--prompt TEXT ..] [--max-tokens N] [--chat]

DATA:
    --data FILE          .jsonl: one {\"prompt\": .., \"response\": ..} per line (optional \"system\"),
                         loss on the response only; any other extension: plain text
    --max-bytes N        Use only the first N bytes of a training text
    --val NAME=FILE      Held-out set, repeatable; evaluated before and after (--val-every N: also during)
    --val-windows N      At most N windows per held-out set (default: 256)
    --cache DIR          Cache of tokenised texts (default: ~/.cache/iara)

WHAT IS TRAINED:
    --targets LIST       LoRA projections: all, attn, mlp, or q_proj,v_proj,.. (default: all)
    --rank R             LoRA rank (default: 16)
    --alpha A            LoRA scale numerator, scale = A / R (default: 2 R)
    --adapter DIR        Continue from these adapters (rank, alpha and targets come from it)
    --full               Train every weight instead (F32; needs 16 bytes per parameter)
    --freeze-embed       With --full: keep the embedding matrix fixed

STEPS:
    --batch B --seq T    Samples and tokens per micro-batch (default: 8 x 512)
    --accum N            Micro-batches per step (default: 1)
    --epochs E           Passes over the data (default: 1); --max-steps N limits it
    --lr X               Peak learning rate (default: 2e-4)
    --lr-end F           Final learning rate as a share of the peak (default: 0.1)
    --warmup N           Linear warm-up steps (default: 20)
    --clip X             Gradient norm limit (default: 1.0, 0 = off)
    --weight-decay X     (default: 0.01)
    --seed N             Adapter init and sample order (default: 1)
    --log-every N        (default: 10)

TOKEN WEIGHTS (plain text, --accum 1; the loss is divided by the sum of weights):
    --alarm-reference DIR  Raise the tokens where KL(reference || model) is above its running mean
    --alarm-weight X     Weight of the raised tokens (default: 2)
    --alarm-alpha X      Coefficient of the running mean (default: 0.1)
    --alarm-warmup N     Steps in which nothing is raised (default: 20)
    --random-like LOG    Control: as many raised tokens per step as in this log.jsonl, at random

SIGNAL CHECK (no training: does the signal of the model before locate the loss drop?):
    iara finetune signal --model DIR --reference DIR --after ADAPTER --data TEXT --output FILE
                         [--skip-windows N] [--val-windows N]
    iara finetune signal-report --file FILE [--file FILE ..]

MEMORY:
    --dtype f16|f32      Element type of the matrix products (default: f16 for LoRA)
    --store-layers N     Blocks that keep their activations (default: as many as fit)
    --logit-rows N       Rows of logits held at a time (default: 1024)
    --budget F           Largest share of the card's memory in use (default: 0.8)

SAVING:
    --output DIR         adapter/ (PEFT layout), log.jsonl, summary.json
    --merged             Also write merged/, a complete model directory
    --save-dtype T       f32 (exact, default), bf16 or f16";

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    process::exit(1);
}

/// Flags as `(name, value)`; switches have an empty value.
struct Flags(Vec<(String, String)>);

const SWITCHES: [&str; 4] = ["--full", "--freeze-embed", "--merged", "--chat"];
const VALUES: [&str; 40] = ["--alarm-reference", "--alarm-weight", "--alarm-alpha", "--alarm-warmup", "--random-like", "--reference", "--after",
    "--skip-windows", "--file","--model", "--data", "--max-bytes", "--val", "--val-windows", "--val-every", "--cache", "--targets", "--rank",
    "--alpha", "--adapter", "--batch", "--seq", "--accum", "--epochs", "--max-steps", "--lr", "--lr-end", "--warmup", "--clip",
    "--weight-decay", "--seed", "--log-every", "--dtype", "--store-layers", "--logit-rows", "--budget", "--output", "--save-dtype",
    "--prompt", "--max-tokens"];

impl Flags {
    fn parse(args: &[String]) -> Self {
        let mut v = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if SWITCHES.contains(&a.as_str()) {
                v.push((a.clone(), String::new()));
            } else if VALUES.contains(&a.as_str()) {
                match it.next() { Some(x) => v.push((a.clone(), x.clone())), None => fail(&format!("{a} needs a value")) }
            } else {
                fail(&format!("unknown option '{a}' (see iara finetune --help)"));
            }
        }
        Self(v)
    }

    fn has(&self, name: &str) -> bool { self.0.iter().any(|f| f.0 == name) }

    fn text(&self, name: &str) -> Option<&str> { self.0.iter().rev().find(|f| f.0 == name).map(|f| f.1.as_str()) }

    fn num<T: std::str::FromStr>(&self, name: &str) -> Option<T> {
        self.text(name).map(|v| v.parse().unwrap_or_else(|_| fail(&format!("{name}: invalid value '{v}'"))))
    }

    fn path(&self, name: &str) -> PathBuf {
        PathBuf::from(self.text(name).unwrap_or_else(|| fail(&format!("{name} is required"))))
    }

    fn vals(&self) -> Vec<(String, PathBuf)> {
        self.0.iter().filter(|f| f.0 == "--val").map(|f| match f.1.split_once('=') {
            Some((n, p)) => (n.to_string(), PathBuf::from(p)),
            None => ("val".to_string(), PathBuf::from(&f.1)),
        }).collect()
    }

    fn save_type(&self) -> SaveType { SaveType::parse(self.text("--save-dtype").unwrap_or("f32")).unwrap_or_else(|e| fail(&e)) }

    fn token_weights(&self) -> TokenWeights {
        let gain = self.num("--alarm-weight").unwrap_or(2.0);
        match (self.text("--alarm-reference"), self.text("--random-like")) {
            (None, None) => TokenWeights::Uniform,
            (Some(r), None) => TokenWeights::Alarm {
                reference: PathBuf::from(r), gain, alpha: self.num("--alarm-alpha").unwrap_or(0.1), warmup: self.num("--alarm-warmup").unwrap_or(20),
            },
            (None, Some(l)) => TokenWeights::Random { paired: PathBuf::from(l), gain },
            _ => fail("--alarm-reference and --random-like exclude each other"),
        }
    }

    fn options(&self) -> Options { self.options_for(self.text("--adapter").map(std::path::Path::new)) }

    /// Options for a model that takes the adapters in `adapter`, if any.
    fn options_for(&self, adapter: Option<&std::path::Path>) -> Options {
        let full = self.has("--full");
        let method = if full {
            if adapter.is_some() { fail("--full and --adapter exclude each other"); }
            Method::Full { train_embed: !self.has("--freeze-embed") }
        } else if let Some(dir) = adapter {
            Method::Lora(read_adapter_config(dir).unwrap_or_else(|e| fail(&e)).0)
        } else {
            let rank = self.num("--rank").unwrap_or(16);
            if rank == 0 { fail("--rank must be positive"); }
            let targets = LoraSpec::parse_targets(self.text("--targets").unwrap_or("all")).unwrap_or_else(|e| fail(&e));
            Method::Lora(LoraSpec { rank, alpha: self.num("--alpha").unwrap_or(2.0 * rank as f32), targets })
        };
        let precision = match self.text("--dtype") {
            Some("f32") => Precision::F32,
            Some("f16") => Precision::F16,
            None => if full { Precision::F32 } else { Precision::F16 },
            Some(x) => fail(&format!("--dtype: unknown type '{x}'")),
        };
        Options {
            method, precision, batch: self.num("--batch").unwrap_or(8), seq: self.num("--seq").unwrap_or(512),
            logit_rows: self.num("--logit-rows").unwrap_or(1024), stored_layers: self.num("--store-layers"),
            budget: self.num("--budget").unwrap_or(0.8),
        }
    }
}

/// Run `iara finetune <args>`.
pub fn run(args: &[String]) {
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        process::exit(if args.is_empty() { 1 } else { 0 });
    }
    let f = Flags::parse(&args[1..]);
    if args[0] == "signal-report" {
        // No GPU needed.
        let files: Vec<PathBuf> = f.0.iter().filter(|x| x.0 == "--file").map(|x| PathBuf::from(&x.1)).collect();
        if let Err(e) = signal::report(&files) { fail(&e); }
        return;
    }
    iara_hip::device::sleep_between_submissions();
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap_or_else(|e| fail(&e.to_string()));
    let result = match args[0].as_str() {
        "train" => run_train(&f, &mut gpu),
        "eval" => run_eval(&f, &mut gpu),
        "merge" => merge_adapter(&f.path("--model"), &f.path("--adapter"), &f.path("--output"), f.save_type(), &mut gpu)
            .map(|_| println!("merged model written to {}", f.path("--output").display())),
        "sample" => run_sample(&f, &mut gpu),
        "signal" => run_signal(&f, &mut gpu),
        other => Err(format!("unknown subcommand '{other}' (train, eval, merge, sample, signal, signal-report)")),
    };
    if let Err(e) = result { fail(&e); }
}

fn cache(f: &Flags) -> PathBuf { f.text("--cache").map_or_else(default_cache_dir, PathBuf::from) }

fn run_train(f: &Flags, gpu: &mut GpuContext) -> Result<(), String> {
    let cfg = TrainConfig {
        model: f.path("--model"), data: f.path("--data"), max_bytes: f.num("--max-bytes"), val: f.vals(),
        val_windows: f.num("--val-windows").unwrap_or(256), val_every: f.num("--val-every").unwrap_or(0),
        out: f.path("--output"), adapter: f.text("--adapter").map(PathBuf::from),
        merged: f.has("--merged").then(|| f.save_type()), token_weights: f.token_weights(), opts: f.options(), accum: f.num("--accum").unwrap_or(1),
        epochs: f.num("--epochs").unwrap_or(1.0), max_steps: f.num("--max-steps"), lr: f.num("--lr").unwrap_or(2e-4),
        lr_end: f.num("--lr-end").unwrap_or(0.1), warmup: f.num("--warmup").unwrap_or(20), clip: f.num("--clip").unwrap_or(1.0),
        weight_decay: f.num("--weight-decay").unwrap_or(0.01), seed: f.num("--seed").unwrap_or(1),
        log_every: f.num("--log-every").unwrap_or(10), cache: cache(f),
    };
    train(&cfg, gpu).map(|_| ())
}

fn run_eval(f: &Flags, gpu: &mut GpuContext) -> Result<(), String> {
    let (dir, opts) = (f.path("--model"), f.options());
    let tok = iara_finetune::tokenizer::load(&dir)?;
    let windows = f.num("--val-windows").unwrap_or(256);
    let sets = f.vals().iter().map(|(n, p)| ValSet::load(n, p, windows, opts.seq, &dir, &tok, &cache(f), gpu)).collect::<Result<Vec<_>, _>>()?;
    if sets.is_empty() { return Err("--val is required".into()); }
    let mut m = load_model(&dir, opts, 1, gpu)?;
    if let Some(a) = f.text("--adapter") { load_adapter(&mut m, &PathBuf::from(a), gpu)?; }
    for s in &sets {
        let e = s.evaluate(&mut m, 0, gpu);
        println!("held-out {:12} loss {:.5}  ({:.0} tokens)", e.name, e.loss, e.tokens);
    }
    Ok(())
}

fn run_signal(f: &Flags, gpu: &mut GpuContext) -> Result<(), String> {
    let (dir, opts) = (f.path("--model"), f.options_for(Some(&f.path("--after"))));
    let tok = iara_finetune::tokenizer::load(&dir)?;
    let set = load_set(&f.path("--data"), f.num("--max-bytes"), opts.seq, &dir, &tok, &cache(f))?;
    println!("text: {}", set.note);
    signal::measure(&dir, &f.path("--reference"), &f.path("--after"), &set, f.num("--skip-windows").unwrap_or(0),
        f.num("--val-windows").unwrap_or(256), &opts, &f.path("--output"), gpu)
}

fn run_sample(f: &Flags, gpu: &mut GpuContext) -> Result<(), String> {
    let dir = f.path("--model");
    let n = f.num("--max-tokens").unwrap_or(60);
    let mut s = Sampler::load(&dir, 2048, gpu)?;
    let chat = if f.has("--chat") { Some(ChatTemplate::from_dir(&dir, &s.tok)?) } else { None };
    let prompts: Vec<&String> = f.0.iter().filter(|x| x.0 == "--prompt").map(|x| &x.1).collect();
    if prompts.is_empty() { return Err("--prompt is required".into()); }
    for p in prompts { println!("PROMPT {p:?}\nOUTPUT {:?}", s.greedy(p, n, chat.as_ref(), gpu)); }
    Ok(())
}
