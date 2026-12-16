//! Fine-tuning loop: data, schedule, held-out evaluation, logs, saving.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use iara_hip::dispatch::{GpuContext, GpuPtr};

use crate::checkpoint::{load_adapter, load_model, save_adapter, save_merged, SaveType};
use crate::data::{ChatTemplate, DeviceSet, TokenSet};
use crate::json::quote;
use crate::model::{Batch, Method, Options, QwenModel, Signals, RECORD};
use iara_data::tokenizer::BpeTokenizer;

/// How the tokens of a step are weighted. The loss is always
/// `sum(w * l) / sum(w)`.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenWeights {
    /// Every target token counts once.
    Uniform,
    /// Token-level alarm: weight `gain` where KL(reference || model) is above the
    /// running mean of earlier steps. The target token is never looked at.
    Alarm {
        /// Frozen, stronger model of the same vocabulary.
        reference: PathBuf,
        /// Weight of the raised tokens.
        gain: f32,
        /// Coefficient of the running mean.
        alpha: f32,
        /// Steps at the start in which nothing is raised.
        warmup: usize,
    },
    /// Control for [`TokenWeights::Alarm`]: as many raised tokens in every step
    /// as the paired run had, at random positions.
    Random {
        /// `log.jsonl` of the paired alarm run.
        paired: PathBuf,
        /// Weight of the raised tokens.
        gain: f32,
    },
}

/// Raised tokens per step of an alarm run.
fn read_raised(path: &std::path::Path) -> Result<Vec<usize>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut v = Vec::new();
    for line in text.lines() {
        let j = crate::json::Json::parse(line).map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(r) = j.get("raised").and_then(|r| r.as_f64()) { v.push(r as usize); }
    }
    if v.is_empty() { Err(format!("{}: not the log of an alarm run", path.display())) } else { Ok(v) }
}

/// Everything that defines a fine-tuning run.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// Base model (Hugging Face directory, read-only).
    pub model: PathBuf,
    /// Training file: `.jsonl` = prompt/response examples, anything else = text.
    pub data: PathBuf,
    /// Use only the first bytes of a training text.
    pub max_bytes: Option<u64>,
    /// Held-out sets: `(name, file)`, never trained on.
    pub val: Vec<(String, PathBuf)>,
    /// Largest number of windows per held-out set.
    pub val_windows: usize,
    /// Evaluate every N steps (0 = only before and after).
    pub val_every: usize,
    /// Output directory.
    pub out: PathBuf,
    /// Continue from these adapters.
    pub adapter: Option<PathBuf>,
    /// Also write a merged model with this element type.
    pub merged: Option<SaveType>,
    /// Model and memory options.
    pub opts: Options,
    /// Token weighting.
    pub token_weights: TokenWeights,
    /// Micro-batches per optimizer step.
    pub accum: usize,
    /// Passes over the data.
    pub epochs: f64,
    /// Upper limit on optimizer steps.
    pub max_steps: Option<usize>,
    /// Peak learning rate.
    pub lr: f32,
    /// Final learning rate as a share of the peak (cosine decay; 1 = constant).
    pub lr_end: f32,
    /// Linear warm-up steps.
    pub warmup: usize,
    /// Gradient norm limit (<= 0: none).
    pub clip: f32,
    /// Weight decay (matrices and adapters only).
    pub weight_decay: f32,
    /// Seed of the adapter init and the window order.
    pub seed: u64,
    /// Log every N steps.
    pub log_every: usize,
    /// Token cache directory.
    pub cache: PathBuf,
}

/// Held-out loss of one set.
#[derive(Clone, Debug)]
pub struct Eval {
    /// Set name.
    pub name: String,
    /// Optimizer steps done.
    pub step: usize,
    /// Mean loss per target token, nats.
    pub loss: f64,
    /// Target tokens.
    pub tokens: f64,
}

/// Result of a run.
#[derive(Clone, Debug)]
pub struct Summary {
    /// Optimizer steps.
    pub steps: usize,
    /// Every evaluation, in order.
    pub evals: Vec<Eval>,
    /// Training loss of every step.
    pub losses: Vec<f32>,
    /// Training throughput without evaluation and loading, tokens per second.
    pub tokens_per_s: f64,
    /// Device memory in use by everything, bytes.
    pub vram_used: usize,
    /// Steps skipped because of a non-finite gradient.
    pub skipped: usize,
}

/// Learning rate of step `k` (0-based) of `steps`.
pub fn lr_at(c: &TrainConfig, k: usize, steps: usize) -> f32 {
    if k < c.warmup { return c.lr * (k + 1) as f32 / c.warmup as f32; }
    let x = (k - c.warmup) as f32 / steps.saturating_sub(c.warmup).max(1) as f32;
    c.lr * (c.lr_end + (1.0 - c.lr_end) * 0.5 * (1.0 + (std::f32::consts::PI * x).cos()))
}

/// Load a data file by its extension.
pub fn load_set(path: &std::path::Path, max_bytes: Option<u64>, seq: usize, model: &std::path::Path, tok: &BpeTokenizer, cache: &std::path::Path) -> Result<TokenSet, String> {
    if path.extension().is_some_and(|e| e == "jsonl") {
        TokenSet::from_jsonl(path, seq, tok, &ChatTemplate::from_dir(model, tok)?)
    } else {
        TokenSet::from_text(path, max_bytes, seq, tok, &model.join("tokenizer.json"), cache)
    }
}

/// A held-out set on the device.
pub struct ValSet {
    name: String,
    set: DeviceSet,
}

impl ValSet {
    /// Load, limit and upload a held-out file.
    #[allow(clippy::too_many_arguments)]
    pub fn load(name: &str, path: &std::path::Path, windows: usize, seq: usize, model: &std::path::Path, tok: &BpeTokenizer,
                cache: &std::path::Path, gpu: &mut GpuContext) -> Result<Self, String> {
        let mut s = load_set(path, None, seq, model, tok, cache)?;
        s.limit(windows);
        println!("held-out '{name}': {} ({} windows used)", s.note, s.windows.len());
        Ok(Self { name: name.to_string(), set: DeviceSet::new(&s, &s.windows, gpu)? })
    }

    /// Mean loss per target token.
    pub fn evaluate(&self, m: &mut QwenModel, step: usize, gpu: &mut GpuContext) -> Eval {
        let (b, t) = (m.opts.batch, m.opts.seq);
        m.eval_begin(gpu);
        for k in (0..self.set.samples).step_by(b) {
            m.eval_batch(&self.set.batch(k, b.min(self.set.samples - k), t), gpu);
        }
        let (sum, tokens) = m.eval_end(gpu);
        Eval { name: self.name.clone(), step, loss: sum / tokens, tokens }
    }
}

/// Called between the forward and the backward of every micro-batch with the
/// step number: may read `loss_rows_dev()` and rewrite `weights_dev()` (token
/// selection). Must stay on the device: launch a kernel, copy nothing.
pub type WeightHook<'a> = &'a mut dyn FnMut(&mut QwenModel, &Batch, usize, &mut GpuContext);

/// Run a fine-tuning job.
pub fn train(c: &TrainConfig, gpu: &mut GpuContext) -> Result<Summary, String> {
    train_with(c, None, gpu)
}

/// [`train`] with a token-weight hook.
pub fn train_with(c: &TrainConfig, mut hook: Option<WeightHook<'_>>, gpu: &mut GpuContext) -> Result<Summary, String> {
    let err = |e: std::io::Error| format!("{}: {e}", c.out.display());
    let tok = crate::tokenizer::load(&c.model)?;
    let (b, t) = (c.opts.batch, c.opts.seq);
    let data = load_set(&c.data, c.max_bytes, t, &c.model, &tok, &c.cache)?;
    println!("training data: {}", data.note);
    let per_step = b * c.accum.max(1);
    let mut steps = ((data.windows.len() as f64 * c.epochs) as usize / per_step).max(1);
    if let Some(m) = c.max_steps { steps = steps.min(m); }
    let order = data.schedule(steps * per_step, c.seed);
    let lens: Vec<usize> = order.chunks_exact(b).map(|s| data.used_len(s, t)).collect();
    let train = DeviceSet::new(&data, &order, gpu)?;
    let vals = c.val.iter().map(|(n, p)| ValSet::load(n, p, c.val_windows, t, &c.model, &tok, &c.cache, gpu)).collect::<Result<Vec<_>, _>>()?;
    let masked = data.mask.is_some();
    drop(data);

// The reference comes first: the model then plans its stored activations
    // with the memory that is left.
    let weighted = c.token_weights != TokenWeights::Uniform;
    if weighted && (c.accum > 1 || masked) {
        return Err("token weights need plain text and one micro-batch per step".into());
    }
    if let TokenWeights::Alarm { gain, .. } | TokenWeights::Random { gain, .. } = &c.token_weights {
        if !(*gain > 0.0 && *gain != 1.0) { return Err("the weight of raised tokens must be positive and not 1".into()); }
    }
    let reference = match &c.token_weights {
        TokenWeights::Alarm { reference, .. } => {
            let r = load_model(reference, Options { method: Method::Frozen, ..c.opts.clone() }, 0, gpu)?;
            println!("reference: {} ({})", reference.display(), r.plan.summary());
            Some(r)
        }
        _ => None,
    };
    let raised = match &c.token_weights {
        TokenWeights::Random { paired, .. } => {
            let v = read_raised(paired)?;
            if v.len() != steps { return Err(format!("{}: {} steps, this run has {steps}", paired.display(), v.len())); }
            v
        }
        _ => Vec::new(),
    };
    let signals = if weighted { Some(Signals::new(b * t)?) } else { None };

    let t0 = Instant::now();
    let mut m = load_model(&c.model, c.opts.clone(), c.seed, gpu)?;
    m.dynamic_weights = weighted || hook.is_some();
    if let Some(a) = &c.adapter { load_adapter(&mut m, a, gpu)?; }
    println!("model: {} loaded in {:.1} s, {} trained parameters", c.model.display(), t0.elapsed().as_secs_f64(), m.trainable_params());
    println!("memory: {}", m.plan.summary());
    println!("run: {steps} steps of {per_step} x {t} tokens, peak lr {:e}, seed {}", c.lr, c.seed);
    std::fs::create_dir_all(&c.out).map_err(err)?;
    let mut log = std::fs::File::create(c.out.join("log.jsonl")).map_err(err)?;

    let mut s = Summary { steps, evals: Vec::new(), losses: Vec::with_capacity(steps), tokens_per_s: 0.0, vram_used: 0, skipped: 0 };
    let evaluate = |m: &mut QwenModel, step: usize, s: &mut Summary, log: &mut std::fs::File, gpu: &mut GpuContext| -> Result<(), String> {
        for v in &vals {
            let e = v.evaluate(m, step, gpu);
            println!("step {step:5}  held-out {:12} loss {:.5}  ({:.0} tokens)", e.name, e.loss, e.tokens);
            writeln!(log, "{{\"step\":{step},\"val\":{},\"loss\":{:.6},\"tokens\":{:.0}}}", quote(&e.name), e.loss, e.tokens).map_err(err)?;
            s.evals.push(e);
        }
        Ok(())
    };
    evaluate(&mut m, 0, &mut s, &mut log, gpu)?;

    // One record per step on the device, read on logging steps only.
    let window = c.log_every.max(1);
    let ring = iara_hip::memory::DeviceBuffer::<f32>::alloc(window * RECORD).map_err(|e| e.to_string())?;
    let mut host = vec![0.0f32; window * RECORD];
    let mut busy = 0.0f64;
    let mut mark = Instant::now();
    for k in 0..steps {
        for a in 0..c.accum.max(1) {
            let batch = train.batch(k * per_step + a * b, b, lens[k * c.accum.max(1) + a]);
            match (&c.token_weights, &reference, &signals) {
                (TokenWeights::Alarm { gain, alpha, warmup, .. }, Some(r), Some(s)) => {
                    m.forward_with_reference(&batch, a > 0, r, s, gpu);
                    s.raise_alarmed(&m, &batch, *gain, *alpha, k < *warmup, true, gpu);
                }
                (TokenWeights::Random { gain, .. }, _, Some(s)) => {
                    m.forward(&batch, a > 0, gpu);
                    let draw = iara_train::Rng::new(c.seed ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)).next_u64();
                    s.raise_random(&m, &batch, *gain, raised[k], draw as u32, gpu);
                }
                _ => m.forward(&batch, a > 0, gpu),
            }
            if let Some(h) = &mut hook { h(&mut m, &batch, k, gpu); }
            m.backward(a > 0, gpu);
        }
        let slot = k % window;
        m.optimizer_step(lr_at(c, k, steps), c.clip, c.weight_decay, GpuPtr((ring.as_ptr() as usize + slot * RECORD * 4) as *mut _), gpu);
        let val_now = c.val_every > 0 && (k + 1) % c.val_every == 0 && k + 1 < steps;
        if slot + 1 == window || k + 1 == steps {
            unsafe { gpu.copy_d2h(GpuPtr(ring.as_ptr() as *mut _), &mut host[..(slot + 1) * RECORD]).map_err(|e| e.to_string())?; }
            let dt = mark.elapsed().as_secs_f64();
            busy += dt;
            for (i, r) in host[..(slot + 1) * RECORD].chunks_exact(RECORD).enumerate() {
                let loss = r[0] / r[1].max(1.0);
                if r[3] == 0.0 { s.skipped += 1; }
                s.losses.push(loss);
                // Raised tokens follow from the sum of weights of an unmasked step.
                let note = match &c.token_weights {
                    TokenWeights::Uniform => String::new(),
                    TokenWeights::Alarm { gain, .. } | TokenWeights::Random { gain, .. } =>
                        format!(",\"raised\":{:.0}", (r[1] - (b * t) as f32) / (gain - 1.0)),
                };
                writeln!(log, "{{\"step\":{},\"loss\":{loss:.6},\"tokens\":{},\"grad_norm\":{:.5},\"clip\":{:.5},\"lr\":{:e},\"grad_scale\":{}{note}}}",
                    k - slot + i + 1, r[1], r[2], r[3], r[4], r[6]).map_err(err)?;
            }
            let r = &host[slot * RECORD..];
            let mean = s.losses[s.losses.len() - slot - 1..].iter().sum::<f32>() / (slot + 1) as f32;
            println!("step {:5}/{steps}  loss {mean:.4}  grad {:.3}  lr {:.2e}  {:.0} tok/s", k + 1, r[2], r[4], lens[(k - slot) * c.accum.max(1)..(k + 1) * c.accum.max(1)].iter().map(|l| l * b).sum::<usize>() as f64 / dt);
            if !mean.is_finite() { return Err(format!("the loss is not finite at step {}", k + 1)); }
            mark = Instant::now();
        }
        if val_now {
            gpu.synchronize().map_err(|e| e.to_string())?;
            busy += mark.elapsed().as_secs_f64();
            evaluate(&mut m, k + 1, &mut s, &mut log, gpu)?;
            mark = Instant::now();
        }
    }
    s.tokens_per_s = lens.iter().map(|l| l * b).sum::<usize>() as f64 / busy;
    evaluate(&mut m, steps, &mut s, &mut log, gpu)?;
    let (free, total) = iara_hip::device::mem_info().map_err(|e| e.to_string())?;
    s.vram_used = total - free;

    if m.lora().is_some() { save_adapter(&m, &c.model.to_string_lossy(), &c.out.join("adapter"), gpu)?; }
    if let Some(ty) = c.merged { save_merged(&m, &c.model, &c.out.join("merged"), ty, gpu)?; }
    let evals: Vec<String> = s.evals.iter().map(|e| format!("{{\"name\":{},\"step\":{},\"loss\":{:.6},\"tokens\":{:.0}}}", quote(&e.name), e.step, e.loss, e.tokens)).collect();
    let text = format!("{{\"steps\":{steps},\"seed\":{},\"lr\":{:e},\"tokens_per_s\":{:.1},\"vram_used_mib\":{},\"skipped_steps\":{},\"evals\":[{}],\"config\":{}}}\n",
        c.seed, c.lr, s.tokens_per_s, s.vram_used >> 20, s.skipped, evals.join(","), quote(&format!("{c:?}")));
    std::fs::write(c.out.join("summary.json"), text).map_err(err)?;
    println!("done: {:.0} tok/s, {} MiB of VRAM in use, {} steps skipped, output in {}", s.tokens_per_s, s.vram_used >> 20, s.skipped, c.out.display());
    Ok(s)
}
