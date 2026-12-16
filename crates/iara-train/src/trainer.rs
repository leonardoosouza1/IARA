//! Training loop orchestrator.
//!
//! [`Trainer`] owns ONE parameter set: the [`TransformerModel`]'s own
//! [`Param`]s (weight, grad, Adam m, Adam v, all on the device). The forward,
//! the backward, gradient clipping, the AdamW update and the checkpoint
//! writer/loader all address those same device tensors; there is no second
//! copy.
//!
//! Hot loop (one optimizer step), all on the device after one H2D:
//!
//! 1. Host samples `grad_accum_steps * batch_size` random windows from the
//!    resident host token array into a pre-allocated i32 buffer; ONE H2D
//!    copies inputs and targets of every micro-batch.
//! 2. Per micro-batch: [`TransformerModel::forward_device`] (loss sum stays in
//!    a device scalar, added into a device accumulator) and `backward`
//!    (gradients accumulate across micro-batches).
//! 3. Accumulated gradients are scaled by `1 / grad_accum_steps` (multi-tensor
//!    kernel, device scalar), then global-L2-norm clipped (multi-tensor sum of
//!    squares -> device norm/scale -> multi-tensor scale; no D2H).
//! 4. AdamW (decoupled weight decay on matrices only, see [`decays`]; device
//!    step counter), zero grads.
//!
//! The only D2H in training is on logging steps: the accumulated loss sum and
//! the last pre-clip gradient norm (two 4-byte reads). Held-out evaluation
//! reads one scalar per evaluation.

use std::ffi::c_void;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use iara_ckpt::{CheckpointWriter, SfDType};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_nn::NormType;
use iara_optim::{LrSchedule, WarmupCosineLr};
use iara_tensor::DType;

use crate::config::{TokenFormat, TrainConfig};
use crate::init::{self, Rng};
use crate::model::TransformerModel;

/// Blocks used by the multi-tensor gradient-norm reduction.
const CLIP_BLOCKS: u32 = 256;

/// Standard deviation of the normal init of embeddings and linear weights.
pub const INIT_STD: f64 = 0.02;

// ── Error type ────────────────────────────────────────────────────────────

/// Training errors.
#[derive(Debug)]
pub enum TrainError {
    /// Data pipeline error.
    Data(std::io::Error),
    /// Checkpoint I/O error.
    Checkpoint(iara_ckpt::CkptError),
    /// Tensor allocation or shape error.
    Tensor(iara_tensor::TensorError),
    /// GPU runtime error.
    Gpu(String),
    /// Configuration error.
    Config(String),
}

impl std::fmt::Display for TrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrainError::Data(e) => write!(f, "data error: {e}"),
            TrainError::Checkpoint(e) => write!(f, "checkpoint error: {e}"),
            TrainError::Tensor(e) => write!(f, "tensor error: {e}"),
            TrainError::Gpu(msg) => write!(f, "gpu error: {msg}"),
            TrainError::Config(msg) => write!(f, "config error: {msg}"),
        }
    }
}

impl std::error::Error for TrainError {}

impl From<std::io::Error> for TrainError {
    fn from(e: std::io::Error) -> Self {
        TrainError::Data(e)
    }
}

impl From<iara_ckpt::CkptError> for TrainError {
    fn from(e: iara_ckpt::CkptError) -> Self {
        TrainError::Checkpoint(e)
    }
}

impl From<iara_tensor::TensorError> for TrainError {
    fn from(e: iara_tensor::TensorError) -> Self {
        TrainError::Tensor(e)
    }
}

impl From<iara_hip::HipError> for TrainError {
    fn from(e: iara_hip::HipError) -> Self {
        TrainError::Gpu(format!("{e:?}"))
    }
}

/// Training result type.
pub type TrainResult<T> = Result<T, TrainError>;

// ── Host-side data helpers (pure, unit-tested) ─────────────────────────────

/// Decode a token file's bytes into i32 token ids.
///
/// Fails if the byte length is not a multiple of the token width or if any
/// id is `>= vocab_size`.
pub fn decode_tokens(bytes: &[u8], format: TokenFormat, vocab_size: usize) -> Result<Vec<i32>, String> {
    let out: Vec<i32> = match format {
        TokenFormat::Bytes => bytes.iter().map(|&b| b as i32).collect(),
        TokenFormat::U16 => {
            if bytes.len() % 2 != 0 {
                return Err(format!("u16 token file: {} bytes is not a multiple of 2", bytes.len()));
            }
            bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as i32).collect()
        }
        TokenFormat::U32 => {
            if bytes.len() % 4 != 0 {
                return Err(format!("u32 token file: {} bytes is not a multiple of 4", bytes.len()));
            }
            let mut v = Vec::with_capacity(bytes.len() / 4);
            for c in bytes.chunks_exact(4) {
                let t = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if t > i32::MAX as u32 {
                    return Err(format!("token id {t} does not fit in i32"));
                }
                v.push(t as i32);
            }
            v
        }
    };
    if let Some(&bad) = out.iter().find(|&&t| t < 0 || t as usize >= vocab_size) {
        return Err(format!("token id {bad} is outside the vocabulary (size {vocab_size})"));
    }
    Ok(out)
}

/// Number of tokens kept for training when the last `val_fraction` of a
/// stream of `n` tokens is held out (the held-out part is `n - result`).
pub fn train_split_len(n: usize, val_fraction: f32) -> usize {
    if val_fraction <= 0.0 {
        return n;
    }
    let n_val = ((n as f64) * val_fraction as f64).round() as usize;
    n - n_val.min(n)
}

/// Fill one micro-batch of `rows` random windows of `seq_len + 1` tokens.
///
/// `inputs` and `targets` must each hold exactly `rows * seq_len` slots;
/// row `r` gets `tokens[o..o+seq_len]` and `tokens[o+1..o+seq_len+1]` for a
/// uniformly drawn start `o` in `[0, tokens.len() - seq_len - 1]`. No
/// allocation.
pub fn fill_random_windows(
    tokens: &[i32],
    seq_len: usize,
    rows: usize,
    rng: &mut Rng,
    inputs: &mut [i32],
    targets: &mut [i32],
) {
    assert!(tokens.len() > seq_len, "token stream shorter than one window");
    assert_eq!(inputs.len(), rows * seq_len);
    assert_eq!(targets.len(), rows * seq_len);
    let n_starts = (tokens.len() - seq_len) as u64; // starts 0..=len-seq_len-1
    for r in 0..rows {
        let o = (rng.next_u64() % n_starts) as usize;
        inputs[r * seq_len..(r + 1) * seq_len].copy_from_slice(&tokens[o..o + seq_len]);
        targets[r * seq_len..(r + 1) * seq_len].copy_from_slice(&tokens[o + 1..o + seq_len + 1]);
    }
}

/// Optimizer steps in one pass over `n_tokens` training tokens.
pub fn steps_per_epoch(n_tokens: usize, batch_size: usize, seq_len: usize, accum: u32) -> u64 {
    let per_step = batch_size * seq_len * accum as usize;
    ((n_tokens / per_step.max(1)) as u64).max(1)
}

/// Init rule for one parameter, by name (GPT-2 scheme).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InitRule {
    /// All ones (norm gains).
    Ones,
    /// All zeros (biases, norm shifts).
    Zeros,
    /// Normal with mean 0 and this standard deviation.
    Normal(f64),
}

/// GPT-2-style init rule for a parameter of the training model.
///
/// Norm gains 1, biases 0, embeddings and linear weights N(0, 0.02), and the
/// two residual-branch output projections (`attn.out_proj`, `mlp.fc2` /
/// `mlp.down_proj`) N(0, 0.02 / sqrt(2 * n_layers)).
pub fn init_rule(name: &str, n_layers: usize) -> InitRule {
    let is_norm = name.contains(".ln") || name.contains(".norm") || name.starts_with("ln_f")
        || name.contains("ln1") || name.contains("ln2");
    if name.ends_with(".bias") {
        return InitRule::Zeros;
    }
    if is_norm {
        return InitRule::Ones;
    }
    if name.contains("out_proj") || name.contains("mlp.fc2") || name.contains("down_proj") {
        return InitRule::Normal(INIT_STD / (2.0 * n_layers.max(1) as f64).sqrt());
    }
    InitRule::Normal(INIT_STD)
}

/// Whether AdamW decays this parameter: embeddings and linear weights do,
/// norm gains and every bias do not. Decided by name because norm parameters
/// are stored as `[1, d_model]`, so their rank does not tell them apart.
pub fn decays(name: &str) -> bool {
    matches!(init_rule(name, 1), InitRule::Normal(_))
}

/// One logged point of the training curve.
#[derive(Debug, Clone, Copy)]
pub struct LogRecord {
    /// Optimizer step after which this was logged.
    pub step: u64,
    /// Mean training cross-entropy (nats/token) over the logging interval.
    pub train_loss: f64,
    /// Pre-clip global gradient norm at this step.
    pub grad_norm: f32,
    /// Learning rate used at this step.
    pub lr: f32,
    /// Training tokens per second over the interval (eval time excluded).
    pub tokens_per_sec: f64,
}

// ── Trainer ──────────────────────────────────────────────────────────────

/// Training loop orchestrator (see the module documentation).
pub struct Trainer {
    config: TrainConfig,
    gpu: GpuContext,
    /// The model; its `params()` are THE parameter set.
    model: TransformerModel,
    lr_schedule: WarmupCosineLr,
    /// Current optimizer step (number of completed updates).
    global_step: u64,
    /// Optimizer steps to run in total (from `max_steps` or `epochs`).
    total_steps: u64,
    steps_per_epoch: u64,
    checkpoint_dir: PathBuf,

    // Data.
    train_tokens: Vec<i32>,
    /// Held-out tokens resident on the device (i32), and their count.
    val_dev: GpuPtr,
    val_len: usize,
    /// Batch sampler RNG (state saved in checkpoints).
    data_rng: Rng,
    /// Host staging for one optimizer step: inputs then targets of every
    /// micro-batch, `[accum][2][batch*seq]`.
    batch_host: Vec<i32>,
    batch_dev: GpuPtr,

    // Device scalars / tables.
    /// `[0]` train loss-sum accumulator, `[1]` val loss-sum accumulator.
    loss_acc_dev: GpuPtr,
    grad_ptrs_dev: GpuPtr,
    grad_lens_dev: GpuPtr,
    n_param_tensors: usize,
    clip_partial_dev: GpuPtr,
    /// `[norm, scale]` written by `clip_scale`.
    clip_out_dev: GpuPtr,
    /// `[unused, 1/grad_accum_steps]`, constant.
    accum_scale_dev: GpuPtr,
    adam_step_dev: GpuPtr,
    /// Per parameter tensor: (weight, grad, m, v, len, decay), built once. The
    /// device addresses never move, so the hot loop needs no `params()` Vec.
    param_table: Vec<ParamPtrs>,

    // Logging.
    interval_tokens: u64,
    interval_steps: u64,
    interval_start: Instant,
    history: Vec<LogRecord>,
    val_history: Vec<(u64, f64)>,
    last_val_step: u64,
    vram_free_before: usize,
}

impl Trainer {
    /// Create a trainer: GPU context, model, seeded init, data, device buffers.
    pub fn new(config: TrainConfig) -> TrainResult<Self> {
        validate(&config)?;
        let lay = config.model.clone();
        println!("initializing model: {} layers, d_model={}, n_heads={}, n_kv_heads={}, d_ff={}, vocab={}, max_seq_len={}",
            lay.n_layers, lay.d_model, lay.n_heads, lay.n_kv_heads, lay.d_ff, lay.vocab_size, lay.max_seq_len);

        let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE)
            .map_err(|e| TrainError::Gpu(format!("GpuContext::new: {e:?}")))?;
        let vram_free_before = iara_hip::mem_info().map(|(f, _)| f).unwrap_or(0);

        // Architecture: pre-LN LayerNorm + GELU MLP + biases, learned
        // positions + RoPE (what the gradient check covers as `ln`).
        let b = config.data.batch_size;
        let t = config.data.seq_len;
        let blocks = init::create_blocks(&lay, NormType::LayerNorm, 1e-5, true, DType::F32);
        let mut model = TransformerModel::new(lay.clone(), blocks, NormType::LayerNorm, 1e-5, true, DType::F32, b, t);
        model.init_rope_cache(config.training.rope_base, &mut gpu);

        // Seeded init, written straight into the model's own tensors.
        let mut rng = Rng::new(config.training.seed);
        for p in model.params_mut() {
            let n = p.len();
            let data: Vec<f32> = match init_rule(p.name(), lay.n_layers) {
                InitRule::Ones => vec![1.0; n],
                InitRule::Zeros => vec![0.0; n],
                InitRule::Normal(std) => (0..n).map(|_| (rng.normal() * std) as f32).collect(),
            };
            p.weight_mut().upload_f32(&data)?;
            p.zero_grad();
            p.m_mut().upload_f32(&vec![0.0; n])?;
            p.v_mut().upload_f32(&vec![0.0; n])?;
        }
        let n_params = model.n_params();
        println!("  {} parameters in {} tensors (init: GPT-2 normal std {INIT_STD}, residual projections /sqrt(2L), seed {})",
            n_params, model.params().len(), config.training.seed);

        // Data: train tokens on the host, held-out tokens on the device.
        let bytes = std::fs::read(&config.data.dataset_path)?;
        let mut all = decode_tokens(&bytes, config.data.format, lay.vocab_size).map_err(TrainError::Config)?;
        drop(bytes);
        let val_tokens: Vec<i32> = if let Some(vp) = &config.data.val_path {
            if std::fs::canonicalize(vp)? == std::fs::canonicalize(&config.data.dataset_path)? {
                return Err(TrainError::Config(format!(
                    "val_path is the training file itself ({}); use val_fraction to hold out its tail", vp.display())));
            }
            let vb = std::fs::read(vp)?;
            decode_tokens(&vb, config.data.format, lay.vocab_size).map_err(TrainError::Config)?
        } else if config.data.val_fraction > 0.0 {
            let keep = train_split_len(all.len(), config.data.val_fraction);
            all.split_off(keep)
        } else {
            Vec::new()
        };
        if all.len() <= t {
            return Err(TrainError::Config(format!("training stream has {} tokens, need > seq_len {t}", all.len())));
        }
        let wants_val = config.data.val_path.is_some() || config.data.val_fraction > 0.0;
        if wants_val && val_tokens.len() <= t {
            return Err(TrainError::Config(format!(
                "held-out stream has {} tokens, need > seq_len {t}", val_tokens.len())));
        }
        println!("  data: {} train tokens from {} (format {}), {} held-out tokens",
            all.len(), config.data.dataset_path.display(), config.data.format.as_str(), val_tokens.len());

        let accum = config.training.grad_accum_steps as usize;
        let spe = steps_per_epoch(all.len(), b, t, config.training.grad_accum_steps);
        let total_steps = if config.training.max_steps > 0 {
            config.training.max_steps
        } else {
            spe * config.training.epochs as u64
        };

        let (val_dev, val_len) = if val_tokens.len() > t {
            let p = gpu.alloc_i32(val_tokens.len())?;
            unsafe { gpu.copy_h2d_i32(&val_tokens, p)?; }
            (p, val_tokens.len())
        } else {
            (GpuPtr::null(), 0)
        };

        // Per-step staging buffers (allocated once).
        let batch_elems = accum * 2 * b * t;
        let batch_host = vec![0i32; batch_elems];
        let batch_dev = gpu.alloc_i32(batch_elems)?;

        // Gradient pointer table for the multi-tensor norm / scale kernels.
        let mut ptrs: Vec<u8> = Vec::new();
        let mut lens: Vec<i32> = Vec::new();
        for p in model.params() {
            ptrs.extend_from_slice(&(p.grad().ptr() as usize as u64).to_le_bytes());
            lens.push(i32::try_from(p.len()).map_err(|_| TrainError::Config(format!("{} too large", p.name())))?);
        }
        let n_param_tensors = lens.len();
        let param_table: Vec<ParamPtrs> = model.params().iter().map(|p| ParamPtrs {
            w: GpuPtr(p.weight().ptr() as *mut c_void),
            g: GpuPtr(p.grad().ptr() as *mut c_void),
            m: GpuPtr(p.m().ptr() as *mut c_void),
            v: GpuPtr(p.v().ptr() as *mut c_void),
            n: p.len(),
            wd: if decays(p.name()) { config.optimizer.weight_decay } else { 0.0 },
        }).collect();
        let grad_ptrs_dev = gpu.alloc_bytes(n_param_tensors * 8)?;
        let grad_lens_dev = gpu.alloc_i32(n_param_tensors)?;
        let clip_partial_dev = gpu.alloc_f32(CLIP_BLOCKS as usize)?;
        let clip_out_dev = gpu.alloc_f32(2)?;
        let accum_scale_dev = gpu.alloc_f32(2)?;
        let adam_step_dev = gpu.alloc_f32(1)?;
        let loss_acc_dev = gpu.alloc_f32(2)?;
        unsafe {
            gpu.copy_h2d_bytes(&ptrs, grad_ptrs_dev)?;
            gpu.copy_h2d_i32(&lens, grad_lens_dev)?;
            gpu.fill_f32(clip_out_dev, 0.0, 2)?;
            gpu.copy_h2d(&[0.0, 1.0 / accum as f32], accum_scale_dev)?;
            gpu.fill_f32(adam_step_dev, 0.0, 1)?;
            gpu.fill_f32(loss_acc_dev, 0.0, 2)?;
        }
        gpu.synchronize()?;

        let lr_schedule = WarmupCosineLr {
            warmup_steps: config.lr_schedule.warmup_steps,
            total_steps: config.lr_schedule.total_steps,
            lr_max: config.lr_schedule.lr_max,
            lr_min: config.lr_schedule.lr_min,
        };

        let checkpoint_dir = match &config.training.out_dir {
            Some(d) => d.clone(),
            None => config.data.dataset_path.parent().unwrap_or(Path::new(".")).join("checkpoints"),
        };
        let data_rng = Rng::new(config.training.seed ^ 0xD1B5_4A32_D192_ED03);

        Ok(Self {
            config,
            gpu,
            model,
            lr_schedule,
            global_step: 0,
            total_steps,
            steps_per_epoch: spe,
            checkpoint_dir,
            train_tokens: all,
            val_dev,
            val_len,
            data_rng,
            batch_host,
            batch_dev,
            loss_acc_dev,
            grad_ptrs_dev,
            grad_lens_dev,
            n_param_tensors,
            clip_partial_dev,
            clip_out_dev,
            accum_scale_dev,
            adam_step_dev,
            param_table,
            interval_tokens: 0,
            interval_steps: 0,
            interval_start: Instant::now(),
            history: Vec::new(),
            val_history: Vec::new(),
            last_val_step: u64::MAX,
            vram_free_before,
        })
    }

    /// Run training until `total_steps` optimizer steps are done.
    ///
    /// Evaluates the held-out loss at the start, every `val_every` steps and
    /// at the end; checkpoints every `checkpoint_every_steps` and at the end.
    pub fn train(&mut self) -> TrainResult<()> {
        let total_start = Instant::now();
        let c = &self.config;
        println!(
            "starting training: steps {}..{} ({} per epoch), batch_size={}, seq_len={}, grad_accum={}, clip={}",
            self.global_step, self.total_steps, self.steps_per_epoch,
            c.data.batch_size, c.data.seq_len, c.training.grad_accum_steps, c.training.grad_clip_norm,
        );
        println!(
            "  AdamW b1={} b2={} eps={:e} wd={} (norms and biases exempt); LR warmup {} steps, cosine to step {}, max={:.3e} min={:.3e}",
            c.optimizer.beta1, c.optimizer.beta2, c.optimizer.eps, c.optimizer.weight_decay,
            c.lr_schedule.warmup_steps, c.lr_schedule.total_steps, c.lr_schedule.lr_max, c.lr_schedule.lr_min,
        );
        if c.optimizer.lr != c.lr_schedule.lr_max {
            println!("  note: [optimizer] lr = {:e} is unused, the schedule's lr_max = {:e} applies", c.optimizer.lr, c.lr_schedule.lr_max);
        }
        std::fs::create_dir_all(&self.checkpoint_dir)?;
        self.config.to_file(&self.checkpoint_dir.join("config.toml"))
            .map_err(|e| TrainError::Config(format!("write config.toml: {e}")))?;

        if self.val_len > 0 && self.last_val_step != self.global_step {
            self.record_val()?;
        }
        self.interval_start = Instant::now();
        let mut vram_reported = false;

        while self.global_step < self.total_steps {
            self.train_step()?;
            if !vram_reported {
                self.gpu.synchronize()?;
                let free_now = iara_hip::mem_info().map(|(f, _)| f).unwrap_or(0);
                let (_, total) = iara_hip::mem_info().unwrap_or((0, 0));
                println!("  vram: this process ~{:.1} MiB (free {:.0} -> {:.0} MiB of {:.0} MiB)",
                    (self.vram_free_before.saturating_sub(free_now)) as f64 / 1048576.0,
                    self.vram_free_before as f64 / 1048576.0, free_now as f64 / 1048576.0, total as f64 / 1048576.0);
                vram_reported = true;
            }
            let log_every = self.config.training.log_every_steps.max(1);
            if self.global_step % log_every == 0 || self.global_step == self.total_steps {
                self.log_interval()?;
            }
            let ve = self.config.training.val_every;
            if self.val_len > 0 && ve > 0 && self.global_step % ve == 0 {
                self.record_val()?;
            }
            let ce = self.config.training.checkpoint_every_steps;
            if ce > 0 && self.global_step % ce == 0 && self.global_step < self.total_steps {
                self.save_checkpoint()?;
            }
        }

        if self.val_len > 0 && self.last_val_step != self.global_step {
            self.record_val()?;
        }
        self.save_checkpoint()?;
        println!("\ntraining complete: {} steps, {:.1} s wall time", self.global_step, total_start.elapsed().as_secs_f64());
        Ok(())
    }

    /// One optimizer step (all micro-batches). No allocation, no D2H.
    fn train_step(&mut self) -> TrainResult<()> {
        let b = self.config.data.batch_size;
        let t = self.config.data.seq_len;
        let n = b * t;
        let accum = self.config.training.grad_accum_steps as usize;

        // 1. Sample every micro-batch into the host staging buffer; one H2D.
        for k in 0..accum {
            let base = k * 2 * n;
            let (inp, tgt) = self.batch_host[base..base + 2 * n].split_at_mut(n);
            fill_random_windows(&self.train_tokens, t, b, &mut self.data_rng, inp, tgt);
        }
        unsafe { self.gpu.copy_h2d_i32(&self.batch_host, self.batch_dev)?; }

        // 2. Forward + backward per micro-batch; gradients accumulate.
        for k in 0..accum {
            let inp = offset_i32(self.batch_dev, k * 2 * n);
            let tgt = offset_i32(self.batch_dev, k * 2 * n + n);
            self.model.forward_device(inp, tgt, b, t, &mut self.gpu);
            unsafe { self.gpu.axpy_f32(self.model.loss_sum_dev(), self.loss_acc_dev, 1.0, 1)?; }
            self.model.backward(&mut self.gpu);
        }

        unsafe {
            // 3. Mean over micro-batches (each backward already used 1/n).
            if accum > 1 {
                self.gpu.multi_scale_dev(self.grad_ptrs_dev, self.grad_lens_dev, self.n_param_tensors,
                    self.accum_scale_dev, CLIP_BLOCKS * 4)?;
            }
            // 4. Global-norm clipping on the device (scale 1 when clip <= 0).
            self.gpu.multi_sumsq_partial(self.grad_ptrs_dev, self.grad_lens_dev, self.n_param_tensors,
                self.clip_partial_dev, CLIP_BLOCKS)?;
            self.gpu.clip_scale(self.clip_partial_dev, self.clip_out_dev, CLIP_BLOCKS,
                self.config.training.grad_clip_norm)?;
            self.gpu.multi_scale_dev(self.grad_ptrs_dev, self.grad_lens_dev, self.n_param_tensors,
                self.clip_out_dev, CLIP_BLOCKS * 4)?;
        }

        // 5. AdamW with the scheduled LR, then zero the gradients.
        let lr = self.lr_schedule.get_lr(self.global_step);
        let o = self.config.optimizer;
        unsafe { self.gpu.adam_tick(self.adam_step_dev)?; }
        for p in &self.param_table {
            unsafe {
                self.gpu.adam_step(p.w, p.g, p.m, p.v, self.adam_step_dev, p.n, lr, o.beta1, o.beta2, o.eps, p.wd)?;
                self.gpu.fill_f32(p.g, 0.0, p.n)?;
            }
        }

        self.global_step += 1;
        self.interval_steps += 1;
        self.interval_tokens += (accum * n) as u64;
        Ok(())
    }

    /// Read the interval loss and the last grad norm (the only training D2H).
    fn log_interval(&mut self) -> TrainResult<()> {
        let mut acc = [0.0f32; 1];
        let mut norm = [0.0f32; 1];
        unsafe {
            self.gpu.copy_d2h(self.loss_acc_dev, &mut acc)?;
            self.gpu.copy_d2h(self.clip_out_dev, &mut norm)?;
            self.gpu.fill_f32(self.loss_acc_dev, 0.0, 1)?;
        }
        let secs = self.interval_start.elapsed().as_secs_f64().max(1e-9);
        let loss = acc[0] as f64 / self.interval_tokens.max(1) as f64;
        let lr = self.lr_schedule.get_lr(self.global_step - 1);
        let rec = LogRecord {
            step: self.global_step,
            train_loss: loss,
            grad_norm: norm[0],
            lr,
            tokens_per_sec: self.interval_tokens as f64 / secs,
        };
        println!("step {} | epoch {:.2} | loss {:.6} | bpt {:.4} | gnorm {:.4} | lr {:.3e} | tok/s {:.0}",
            rec.step, rec.step as f64 / self.steps_per_epoch as f64, rec.train_loss,
            rec.train_loss / std::f64::consts::LN_2, rec.grad_norm, rec.lr, rec.tokens_per_sec);
        self.append_csv(&format!("train,{},{:.9},{:.6},{:.6e},{:.1}", rec.step, rec.train_loss, rec.grad_norm, rec.lr, rec.tokens_per_sec))?;
        self.history.push(rec);
        self.interval_tokens = 0;
        self.interval_steps = 0;
        self.interval_start = Instant::now();
        Ok(())
    }

    /// Mean cross-entropy (nats/token) over every non-overlapping window of
    /// the held-out set. Windows point straight into the resident device
    /// copy (inputs `[base, base+b*t)`, targets shifted by one), one D2H.
    /// Writes no file and touches no weight, gradient or optimizer state.
    pub fn evaluate_val(&mut self) -> TrainResult<Option<f64>> {
        if self.val_len == 0 {
            return Ok(None);
        }
        let b = self.config.data.batch_size;
        let t = self.config.data.seq_len;
        let n_win = (self.val_len - 1) / t;
        let acc = offset_f32(self.loss_acc_dev, 1);
        unsafe { self.gpu.fill_f32(acc, 0.0, 1)?; }
        let mut w = 0;
        while w < n_win {
            let rows = b.min(n_win - w);
            let inp = offset_i32(self.val_dev, w * t);
            let tgt = offset_i32(self.val_dev, w * t + 1);
            self.model.forward_device(inp, tgt, rows, t, &mut self.gpu);
            unsafe { self.gpu.axpy_f32(self.model.loss_sum_dev(), acc, 1.0, 1)?; }
            w += rows;
        }
        let mut buf = [0.0f32; 1];
        unsafe { self.gpu.copy_d2h(acc, &mut buf)?; }
        let loss = buf[0] as f64 / (n_win * t) as f64;
        println!("val step {} | loss {:.6} | bpt {:.4} | tokens {}",
            self.global_step, loss, loss / std::f64::consts::LN_2, n_win * t);
        Ok(Some(loss))
    }

    /// Evaluate and record the result in the history and the CSV log.
    fn record_val(&mut self) -> TrainResult<()> {
        let t0 = Instant::now();
        if let Some(loss) = self.evaluate_val()? {
            self.append_csv(&format!("val,{},{:.9},,,", self.global_step, loss))?;
            self.val_history.push((self.global_step, loss));
            self.last_val_step = self.global_step;
        }
        // Keep the training throughput free of evaluation time.
        self.interval_start += t0.elapsed();
        Ok(())
    }

    fn append_csv(&self, line: &str) -> TrainResult<()> {
        std::fs::create_dir_all(&self.checkpoint_dir)?;
        let path = self.checkpoint_dir.join("train_log.csv");
        let new = !path.exists();
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        if new {
            writeln!(f, "kind,step,loss,grad_norm,lr,tokens_per_sec")?;
        }
        writeln!(f, "{line}")?;
        Ok(())
    }

    /// Resume from a checkpoint written by [`save_checkpoint`](Self::save_checkpoint).
    ///
    /// Restores weights, Adam moments, the device Adam step counter, the
    /// global step and the batch-sampler state into the model's own tensors.
    pub fn resume(config: TrainConfig, checkpoint_path: &Path) -> TrainResult<Self> {
        println!("resuming from checkpoint: {}", checkpoint_path.display());
        let mut trainer = Self::new(config)?;
        trainer.load_checkpoint(checkpoint_path)?;
        Ok(trainer)
    }

    /// Load weights (+ optimizer and sampler state when present).
    pub fn load_checkpoint(&mut self, checkpoint_path: &Path) -> TrainResult<()> {
        let sf = iara_ckpt::SafetensorsFile::open(checkpoint_path)?;
        let mut loaded = 0usize;
        let n_model = self.model.params().len();
        for p in self.model.params_mut() {
            let name = p.name().to_string();
            let Ok(info) = sf.tensor_info(&name) else {
                return Err(TrainError::Config(format!("checkpoint is missing tensor '{name}'")));
            };
            let data = sf.tensor_data(&name)?;
            let host = match info.dtype {
                SfDType::F32 => bytes_to_f32(data),
                SfDType::BF16 => bf16_bytes_to_f32(data),
                SfDType::F16 => return Err(TrainError::Config(format!("'{name}': F16 not supported"))),
            };
            if host.len() != p.len() || info.shape.iter().product::<usize>() != p.len() {
                return Err(TrainError::Config(format!(
                    "checkpoint tensor '{name}': shape {:?} does not match model {:?}", info.shape, p.shape())));
            }
            p.weight_mut().upload_f32(&host)?;
            p.zero_grad();
            loaded += 1;
        }
        println!("  weights: {loaded}/{n_model} tensors loaded");

        let opt_path = checkpoint_path.with_extension("optstate");
        if opt_path.exists() {
            let states = iara_ckpt::load_optimizer_state(&opt_path)?;
            let step = states.first().map(|s| s.step).unwrap_or(0);
            for p in self.model.params_mut() {
                let name = p.name().to_string();
                let Some(os) = states.iter().find(|s| s.name == name) else {
                    return Err(TrainError::Config(format!("optimizer state is missing '{name}'")));
                };
                p.m_mut().upload_f32(&os.m)?;
                p.v_mut().upload_f32(&os.v)?;
            }
            unsafe { self.gpu.copy_h2d(&[step as f32], self.adam_step_dev)?; }
            self.global_step = step;
            println!("  optimizer state loaded: Adam step {step}");
        } else {
            println!("  WARNING: no {}: Adam restarts from zero", opt_path.display());
        }
        let ts_path = checkpoint_path.with_extension("trainstate");
        if let Ok(text) = std::fs::read_to_string(&ts_path) {
            let (step, rng_state) = parse_trainstate(&text).map_err(TrainError::Config)?;
            self.global_step = step;
            self.data_rng = Rng(rng_state);
            println!("  sampler state loaded: step {step}");
        } else {
            println!("  WARNING: no {}: batch sampling restarts from the seed", ts_path.display());
        }
        self.gpu.synchronize()?;
        Ok(())
    }

    /// Save weights (`.safetensors`), Adam moments (`.optstate`) and the
    /// step + sampler state (`.trainstate`) of THE parameter set. The
    /// `.trainstate` is written last: its presence marks a complete checkpoint.
    pub fn save_checkpoint(&mut self) -> TrainResult<PathBuf> {
        self.gpu.synchronize()?;
        std::fs::create_dir_all(&self.checkpoint_dir)?;
        let model_path = self.checkpoint_dir.join(format!("step_{:06}.safetensors", self.global_step));
        let mut writer = CheckpointWriter::new(&model_path);
        let mut opt = Vec::new();
        for p in self.model.params() {
            let raw = p.weight().to_host_raw()?;
            writer.write_tensor(p.name(), &raw, p.shape(), dtype_to_sf(p.dtype()));
            opt.push(iara_ckpt::OptimizerParam {
                name: p.name().to_string(),
                step: self.global_step,
                m: p.m().to_host_f32()?,
                v: p.v().to_host_f32()?,
            });
        }
        writer.finish()?;
        iara_ckpt::save_optimizer_state(&model_path.with_extension("optstate"), &opt)?;
        std::fs::write(model_path.with_extension("trainstate"), format_trainstate(self.global_step, self.data_rng.0))?;
        println!("  checkpoint saved: {}", model_path.display());
        Ok(model_path)
    }

    /// Current global optimizer step.
    pub fn global_step(&self) -> u64 {
        self.global_step
    }

    /// Total optimizer steps this run will reach.
    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }

    /// Logged training-loss curve.
    pub fn history(&self) -> &[LogRecord] {
        &self.history
    }

    /// Held-out evaluations `(step, loss)`.
    pub fn val_history(&self) -> &[(u64, f64)] {
        &self.val_history
    }

    /// Borrow the configuration.
    pub fn config(&self) -> &TrainConfig {
        &self.config
    }

    /// Borrow the model.
    pub fn model(&self) -> &TransformerModel {
        &self.model
    }

    /// Number of model parameters.
    pub fn n_params(&self) -> usize {
        self.model.n_params()
    }
}

impl Drop for Trainer {
    fn drop(&mut self) {
        let _ = self.gpu.synchronize();
        for p in [
            self.val_dev, self.batch_dev, self.loss_acc_dev, self.grad_ptrs_dev, self.grad_lens_dev,
            self.clip_partial_dev, self.clip_out_dev, self.accum_scale_dev, self.adam_step_dev,
        ] {
            if !p.is_null() {
                unsafe { let _ = self.gpu.free(p); }
            }
        }
    }
}

// ── Helpers ─────────────────────────────────────────────────────────────

/// Device addresses of one parameter tensor and its optimizer buffers.
#[derive(Clone, Copy)]
struct ParamPtrs {
    w: GpuPtr,
    g: GpuPtr,
    m: GpuPtr,
    v: GpuPtr,
    n: usize,
    /// Weight decay of this tensor (0 for norm gains and biases).
    wd: f32,
}

fn validate(c: &TrainConfig) -> TrainResult<()> {
    let m = &c.model;
    if m.n_heads == 0 || m.d_model % m.n_heads != 0 {
        return Err(TrainError::Config(format!("d_model ({}) must be divisible by n_heads ({})", m.d_model, m.n_heads)));
    }
    if m.n_kv_heads == 0 || m.n_heads % m.n_kv_heads != 0 {
        return Err(TrainError::Config(format!("n_heads ({}) must be divisible by n_kv_heads ({})", m.n_heads, m.n_kv_heads)));
    }
    if c.training.grad_accum_steps == 0 {
        return Err(TrainError::Config("grad_accum_steps must be > 0".into()));
    }
    if c.data.batch_size == 0 || c.data.seq_len == 0 || c.data.seq_len > m.max_seq_len {
        return Err(TrainError::Config(format!(
            "need batch_size > 0 and 0 < seq_len ({}) <= max_seq_len ({})", c.data.seq_len, m.max_seq_len)));
    }
    if c.lr_schedule.total_steps == 0 || c.lr_schedule.warmup_steps > c.lr_schedule.total_steps {
        return Err(TrainError::Config("lr_schedule: need total_steps > 0 and warmup_steps <= total_steps".into()));
    }
    if c.hardware.mixed_precision {
        return Err(TrainError::Config("hardware.mixed_precision = true is not implemented by this trainer (F32 only)".into()));
    }
    Ok(())
}

/// `ptr + elems * 4` bytes.
fn offset_i32(p: GpuPtr, elems: usize) -> GpuPtr {
    GpuPtr((p.0 as usize + elems * 4) as *mut c_void)
}

/// `ptr + elems * 4` bytes.
fn offset_f32(p: GpuPtr, elems: usize) -> GpuPtr {
    GpuPtr((p.0 as usize + elems * 4) as *mut c_void)
}

/// Serialize the step and sampler state of a checkpoint.
pub fn format_trainstate(step: u64, rng_state: u64) -> String {
    format!("step = {step}\ndata_rng = {rng_state}\n")
}

/// Parse [`format_trainstate`] output.
pub fn parse_trainstate(text: &str) -> Result<(u64, u64), String> {
    let mut step = None;
    let mut rng = None;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        let v: u64 = v.trim().parse().map_err(|e| format!("trainstate '{line}': {e}"))?;
        match k.trim() {
            "step" => step = Some(v),
            "data_rng" => rng = Some(v),
            _ => {}
        }
    }
    Ok((step.ok_or("trainstate: missing step")?, rng.ok_or("trainstate: missing data_rng")?))
}

/// Convert iara-tensor DType to safetensors SfDType.
fn dtype_to_sf(dt: DType) -> SfDType {
    match dt {
        DType::F32 => SfDType::F32,
        DType::BF16 => SfDType::BF16,
    }
}

/// Convert raw little-endian bytes to `Vec<f32>`.
fn bytes_to_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Convert raw little-endian BF16 bytes to `Vec<f32>`.
fn bf16_bytes_to_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(2)
        .map(|c| iara_tensor::dtype::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_bytes_u16_u32() {
        assert_eq!(decode_tokens(b"Ab", TokenFormat::Bytes, 256).unwrap(), vec![65, 98]);
        assert_eq!(decode_tokens(&[1, 0, 2, 1], TokenFormat::U16, 1000).unwrap(), vec![1, 258]);
        assert_eq!(decode_tokens(&[7, 0, 0, 0, 0, 1, 0, 0], TokenFormat::U32, 300).unwrap(), vec![7, 256]);
        assert!(decode_tokens(&[1, 0, 2], TokenFormat::U16, 1000).is_err());
        assert!(decode_tokens(&[0, 1, 0, 0], TokenFormat::U32, 256).is_err(), "id 256 >= vocab 256");
        assert!(decode_tokens(b"\xff", TokenFormat::Bytes, 128).is_err());
    }

    #[test]
    fn split_lengths() {
        assert_eq!(train_split_len(1000, 0.0), 1000);
        assert_eq!(train_split_len(1000, 0.05), 950);
        assert_eq!(train_split_len(10, 0.99), 0);
    }

    #[test]
    fn random_windows_are_shifted_slices() {
        let tokens: Vec<i32> = (0..100).collect();
        let mut rng = Rng::new(3);
        let (b, t) = (4, 7);
        let mut inp = vec![0; b * t];
        let mut tgt = vec![0; b * t];
        fill_random_windows(&tokens, t, b, &mut rng, &mut inp, &mut tgt);
        for r in 0..b {
            let row = &inp[r * t..(r + 1) * t];
            let o = row[0] as usize;
            assert!(o + t < tokens.len());
            for j in 0..t {
                assert_eq!(row[j], (o + j) as i32);
                assert_eq!(tgt[r * t + j], (o + j + 1) as i32);
            }
        }
        // Same seed, same windows.
        let mut rng2 = Rng::new(3);
        let mut inp2 = vec![0; b * t];
        let mut tgt2 = vec![0; b * t];
        fill_random_windows(&tokens, t, b, &mut rng2, &mut inp2, &mut tgt2);
        assert_eq!(inp, inp2);
        assert_eq!(tgt, tgt2);
    }

    #[test]
    fn windows_cover_last_start() {
        // tokens.len() == seq_len + 1: only start 0 is valid.
        let tokens: Vec<i32> = (0..5).collect();
        let mut rng = Rng::new(9);
        let mut inp = vec![0; 4];
        let mut tgt = vec![0; 4];
        for _ in 0..10 {
            fill_random_windows(&tokens, 4, 1, &mut rng, &mut inp, &mut tgt);
            assert_eq!(inp, vec![0, 1, 2, 3]);
            assert_eq!(tgt, vec![1, 2, 3, 4]);
        }
    }

    #[test]
    fn epoch_steps() {
        assert_eq!(steps_per_epoch(10_000, 4, 100, 1), 25);
        assert_eq!(steps_per_epoch(10_000, 4, 100, 5), 5);
        assert_eq!(steps_per_epoch(10, 4, 100, 1), 1);
    }

    #[test]
    fn init_rules_by_name() {
        assert_eq!(init_rule("layer.0.ln1.weight", 4), InitRule::Ones);
        assert_eq!(init_rule("layer.0.ln1.bias", 4), InitRule::Zeros);
        assert_eq!(init_rule("ln_f.weight", 4), InitRule::Ones);
        assert_eq!(init_rule("layer.1.attn.q_proj.bias", 4), InitRule::Zeros);
        assert_eq!(init_rule("tok_embed", 4), InitRule::Normal(INIT_STD));
        assert_eq!(init_rule("layer.1.attn.q_proj.weight", 4), InitRule::Normal(INIT_STD));
        assert_eq!(init_rule("layer.1.attn.out_proj.weight", 2), InitRule::Normal(INIT_STD / 2.0));
        assert_eq!(init_rule("layer.1.mlp.fc2.weight", 2), InitRule::Normal(INIT_STD / 2.0));
        assert_eq!(init_rule("head.weight", 4), InitRule::Normal(INIT_STD));
    }

    #[test]
    fn decay_exempts_norms_and_biases() {
        for n in ["tok_embed", "pos_embed", "layer.0.attn.q_proj.weight", "layer.1.mlp.fc2.weight", "head.weight"] {
            assert!(decays(n), "{n} must decay");
        }
        for n in ["layer.0.ln1.weight", "layer.0.ln2.bias", "ln_f.weight", "ln_f.bias", "layer.0.attn.q_proj.bias", "head.bias"] {
            assert!(!decays(n), "{n} must not decay");
        }
    }

    #[test]
    fn trainstate_roundtrip() {
        let s = format_trainstate(123, u64::MAX - 5);
        assert_eq!(parse_trainstate(&s).unwrap(), (123, u64::MAX - 5));
        assert!(parse_trainstate("step = 1\n").is_err());
    }
}
