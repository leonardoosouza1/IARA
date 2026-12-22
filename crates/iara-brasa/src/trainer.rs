//! BRASA training loop.
//!
//! Simpler than the standard Trainer — no tokenizer, no HF loader.
//! Raw bytes go in, cross-entropy over 256 classes comes out.
//!
//! The key metric is **bits-per-byte** (`bpb = loss / ln(2)`), the
//! standard measure for byte-level language models.

use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

use iara_hip::dispatch::{GpuContext, GpuPtr};

use crate::batched::{BatchInput, StepCtl, STATE_WORDS};
use crate::config::BrasaConfig;
use crate::data::ByteDataset;
use crate::model::BrasaModel;
use crate::precision::Precision;

// ── Training config ──────────────────────────────────────────────────────

/// Cohesion loss: every real window is trained together with a twin.
#[derive(Clone, Copy, Debug)]
pub struct TwinConfig {
    /// How the twins are made.
    pub kind: crate::twins::Corruption,
    /// Weight of the cohesion term.
    pub lambda: f32,
    /// Wanted gap between twin and real window, in nats per window.
    pub margin: f32,
}

/// Learning-rate schedule of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LrSchedule {
    /// Linear warm-up from `lr_min` to `lr`, then cosine to `lr_min` at `total_steps` (default).
    #[default]
    Cosine,
    /// Warmup-stable-decay: the same linear warm-up, then constant `lr` (plateau). With
    /// `decay_from = Some(S)`, linear decay from `lr` at step `S` to `lr_min` at step
    /// `S + decay_steps`, where the run ends. A decay can be started as a short branch
    /// (`--resume`) from any plateau checkpoint at or before `S`; the plateau run itself
    /// can be continued (and its data file grown at the end) without changing its past.
    Wsd {
        /// First step of the decay (`None` = plateau only).
        decay_from: Option<u64>,
        /// Length of the decay in steps.
        decay_steps: u64,
    },
}

impl LrSchedule {
    /// Name stored in the checkpoint state (`cosine` / `wsd`).
    pub fn name(&self) -> &'static str {
        match self { LrSchedule::Cosine => "cosine", LrSchedule::Wsd { .. } => "wsd" }
    }

    /// Step at which the run ends because the decay is over (`None` = no such end).
    pub fn decay_end(&self) -> Option<u64> {
        match *self { LrSchedule::Wsd { decay_from: Some(s), decay_steps } => Some(s + decay_steps), _ => None }
    }
}

/// Learning rate of step index `step`. `total_steps` is the cosine horizon
/// (ignored by WSD). The cosine branch is the arithmetic the trainer always used.
pub fn lr_value(schedule: LrSchedule, lr: f32, lr_min: f32, warmup_steps: u64, total_steps: u64, step: u64) -> f32 {
    let step_u = step;
    let step = step as f32;
    let warmup = warmup_steps as f32;

    if step < warmup {
        // Linear warmup.
        let t = step / warmup;
        return lr_min + t * (lr - lr_min);
    }
    match schedule {
        LrSchedule::Cosine => {
            // Cosine decay over the remaining steps after warmup.
            // total_steps is set at the start of train() from the actual
            // dataset size. Fall back to warmup * 100 if not yet known.
            let decay_steps = if total_steps > warmup_steps {
                (total_steps - warmup_steps) as f32
            } else {
                warmup * 100.0
            };
            let t = ((step - warmup) / decay_steps).min(1.0);
            let cos_decay = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            lr_min + cos_decay * (lr - lr_min)
        }
        LrSchedule::Wsd { decay_from, decay_steps } => match decay_from {
            Some(s) if step_u >= s => {
                if decay_steps == 0 || step_u - s >= decay_steps { return lr_min; }
                let t = (step_u - s) as f64 / decay_steps as f64;
                (lr_min as f64 + (1.0 - t) * (lr as f64 - lr_min as f64)) as f32
            }
            _ => lr,
        },
    }
}

/// Decay of a saved WSD state: `(decay_from, decay_steps)` read from its header keys
/// `decay_from` (`none` or a step) and `decay_steps`. `Ok(None)` = plateau (or no WSD entry).
pub fn saved_decay(header: &crate::resume::Header) -> Result<Option<(u64, u64)>, String> {
    match header.get("decay_from") {
        Err(_) | Ok("none") => Ok(None),
        Ok(_) => Ok(Some((header.num("decay_from")?, header.num("decay_steps")?))),
    }
}

/// Write the schedule into a state header (keys read back by [`saved_decay`] and
/// [`resume_schedule`]). Cosine writes nothing, as before the WSD schedule existed.
pub fn schedule_into_header(schedule: LrSchedule, h: &mut crate::resume::Header) {
    if let LrSchedule::Wsd { decay_from, decay_steps } = schedule {
        h.set("schedule", "wsd");
        h.set("decay_from", decay_from.map_or("none".into(), |s| s.to_string()));
        h.set("decay_steps", decay_steps);
    }
}

fn describe_decay(d: Option<(u64, u64)>) -> String {
    d.map_or("plateau (no decay)".into(), |(s, n)| format!("decay from step {s} for {n} steps"))
}

/// Whether a run with `schedule` (from the flags), now at `data_len` bytes, may continue a
/// saved state: `saved_schedule` / `saved_decay` / `saved_data_len` / `saved_step` come from
/// its header (a state without a schedule entry is `cosine`, see [`saved_decay`]).
/// The saved schedule is the source of truth:
/// - a state saved with a decay (`saved_decay = Some`) continues only with the same
///   `--decay-from-step` / `--decay-steps`, at any step (also inside the decay), so the
///   resumed rate equals the uninterrupted run's; other flags are an error naming both;
/// - a plateau state may start a decay branch at or after its saved step (the steps before
///   ran on the plateau), or continue the plateau.
/// WSD runs may grow their data file (one epoch: the windows already read stay the same).
/// Returns a note to print.
pub fn check_schedule_resume(schedule: LrSchedule, epochs: usize, data_len: usize, saved_schedule: Option<&str>,
                             saved_decay: Option<(u64, u64)>, saved_data_len: usize, saved_step: u64)
                             -> Result<Option<String>, String> {
    let saved = saved_schedule.unwrap_or("cosine");
    if saved != schedule.name() {
        return Err(format!("--resume: schedule was '{saved}', now '{}'", schedule.name()));
    }
    let mut note = None;
    if data_len != saved_data_len {
        let grown = matches!(schedule, LrSchedule::Wsd { .. }) && epochs == 1 && data_len > saved_data_len;
        if !grown { return Err(format!("--resume: data_bytes was '{saved_data_len}', now '{data_len}'")); }
        note = Some(format!("data file grew from {saved_data_len} to {data_len} bytes: the plateau continues on the new end"));
    }
    if let LrSchedule::Wsd { decay_from, decay_steps } = schedule {
        let now = decay_from.map(|s| (s, decay_steps));
        match saved_decay {
            Some(_) if now != saved_decay => {
                return Err(format!("--resume: the state (step {saved_step}) was saved with {}, the flags say {}: \
                    resume with the saved --decay-from-step/--decay-steps (the state's schedule is kept)",
                    describe_decay(saved_decay), describe_decay(now)));
            }
            Some(_) => {}
            None => if let Some((s, _)) = now {
                if s < saved_step {
                    return Err(format!("--decay-from-step {s} is before the saved step {saved_step} (those steps ran on the plateau)"));
                }
            },
        }
    }
    Ok(note)
}

/// Configuration for a BRASA training run.
#[derive(Clone, Debug)]
pub struct BrasaTrainConfig {
    /// Model architecture.
    pub model: BrasaConfig,
    /// Path to the raw byte training data file.
    pub data_path: PathBuf,
    /// Batch size (number of byte sequences per step).
    pub batch_size: usize,
    /// Number of training epochs.
    pub epochs: usize,
    /// Peak learning rate.
    pub lr: f32,
    /// Minimum learning rate (after cosine decay).
    pub lr_min: f32,
    /// Number of linear warmup steps.
    pub warmup_steps: u64,
    /// Learning-rate schedule after the warm-up (default: cosine).
    pub schedule: LrSchedule,
    /// Weight decay for AdamW.
    pub weight_decay: f32,
    /// Log metrics every N steps.
    pub log_every: usize,
    /// Save checkpoint every N steps (0 = only at end).
    pub ckpt_every: usize,
    /// Checkpoint output directory.
    pub ckpt_dir: PathBuf,
    /// Save a checkpoint of the last step when the run ends.
    pub save_final: bool,
    /// Keep this many newest checkpoints plus the first of every clock hour (0 = keep all).
    pub keep_last: usize,
    /// Continue from the newest checkpoint of this directory.
    pub resume: Option<PathBuf>,
    /// Accept an older checkpoint when newer ones are refused (default false: error).
    pub resume_allow_older: bool,
    /// End early, with a final checkpoint, at a time or when a file appears.
    pub stop: crate::resume::StopRule,
    /// Second held-out file, evaluated with the first one, and how many of its bytes to use.
    pub val2_path: Option<PathBuf>,
    /// Bytes of `val2_path` to use (`None` = all).
    pub val2_bytes: Option<usize>,
    /// Every N steps continue three fixed prompts into `samples.txt` of the output directory (0 = never).
    pub sample_every: usize,
    /// Bytes per continuation.
    pub sample_bytes: usize,
    /// Maximum gradient norm for clipping (`<= 0` = no clipping; default
    /// [`DEFAULT_MAX_GRAD_NORM`]).
    pub max_grad_norm: f32,
    /// Gradient accumulation steps.
    pub grad_accum_steps: usize,
    /// Print per-step GPU profiling for first 10 steps.
    pub profile: bool,
    /// GEMM plan file (see `gemm_plan.rs`): read if it exists, tuned and
    /// written otherwise. `None` = the built-in table.
    pub gemm_plan: Option<PathBuf>,
    /// Format of the matrix products (see `precision.rs`).
    pub precision: crate::precision::Precision,
    /// fp16 attention scores (see [`BrasaModel::half_scores`]); needs `Fp16`.
    pub half_scores: bool,
    /// Record the launches of a step once and replay them with one call per
    /// step (same results; `false` = launch every kernel on every step).
    pub recorded_step: bool,
    /// Opt-in training kernels (see `BrasaModel::fast_train_kernels`); off by default.
    pub fast_train_kernels: bool,
    /// Seed for weight init and every PRNG of the run (default 42).
    pub seed: u64,
    /// Stop after this many optimizer steps (None = full epochs). The cosine
    /// horizon is still computed from the full dataset.
    pub max_steps: Option<u64>,
    /// Length of the run in optimizer steps: cosine horizon and stopping point
    /// (None = the whole dataset times `epochs`).
    pub total_steps: Option<u64>,
    /// Held-out byte file (consecutive non-overlapping windows).
    pub val_path: Option<PathBuf>,
    /// Evaluate on the held-out file every N steps (0 = only at the end).
    pub val_every: usize,
    /// Stress arm (E1). `Off` = baseline.
    pub stress_mode: crate::stress::StressMode,
    /// Scale mode: weight = clamp(loss / threshold, 0.1, max_scale).
    pub stress_threshold: f32,
    /// Scale mode: maximum weight.
    pub stress_max_scale: f32,
    /// Select mode: EMA coefficient for the per-sample loss threshold.
    pub stress_ema_alpha: f32,
    /// Select mode: a sample trains if loss > factor * EMA.
    pub stress_gate_factor: f32,
    /// Select mode: steps (from 1) during which every sample trains.
    pub stress_warmup: u64,
    /// Write per-step selected counts here (`<step> <count>` lines).
    pub stress_log: Option<PathBuf>,
    /// Random mode: per-step counts written by a select run.
    pub stress_replay: Option<PathBuf>,
    /// S2 weight arms: weight of gated samples (`w_hi`); others get 1.
    pub stress_s2_weight: f32,
    /// G5 stop test on the held-out loss series (needs `val_every > 0`).
    pub garimpo_stop: bool,
    /// Actually stop training at the first G5 stop decision (else log only).
    pub garimpo_stop_act: bool,
    /// Enable Garimpo-Guided Training (prune neurons during training).
    pub garimpo_enabled: bool,
    /// Warmup steps before first Garimpo evaluation.
    pub garimpo_warmup: u64,
    /// Steps between Garimpo evaluations.
    pub garimpo_interval: u64,
    /// sigma^2 source (grad = per-layer gradient norm variance, main arm).
    pub garimpo_sigma: crate::garimpo::SigmaSource,
    /// Freeze rule (ric = the method; magnitude/random = count-matched controls).
    pub garimpo_mode: crate::garimpo::GarimpoMode,
    /// Write per-evaluation per-layer frozen counts here.
    pub garimpo_log: Option<PathBuf>,
    /// Control modes: frozen counts from a ric run's log.
    pub garimpo_replay: Option<PathBuf>,
    /// Debug: verify at every evaluation that frozen rows did not change
    /// since the previous evaluation (hash of their weights; eval-only D2H).
    pub garimpo_check: bool,
    /// Cohesion loss (the batch then holds `batch_size` real windows and as many twins).
    pub twins: Option<TwinConfig>,
    /// Byte-addressed memories (all off = plain BRASA).
    pub memory: crate::memory::MemoryConfig,
    /// Start from the weights of this checkpoint (optimizer state and step start fresh).
    pub init_from: Option<PathBuf>,
    /// Build the counts from this file first (batches as in training) and then keep them frozen.
    pub counts_from: Option<PathBuf>,
    /// After training: also score this file, and write the per-position losses
    /// of both held-out files next to the checkpoint (`val.f32`, `extra.f32`).
    pub extra_val: Option<PathBuf>,
    /// Train only the count coefficient; needs `init_from` and `counts_from`.
    pub fit_mixer: bool,
}

/// Gradient clipping when `--max-grad-norm` is absent: 0 = no clipping. The one
/// source of this default (CLI, help text and test configs follow it).
pub const DEFAULT_MAX_GRAD_NORM: f32 = 0.0;

impl BrasaTrainConfig {
    /// A minimal config for quick testing.
    pub fn tiny_test(data_path: impl Into<PathBuf>) -> Self {
        Self {
            model: BrasaConfig::tiny(),
            data_path: data_path.into(),
            batch_size: 4,
            epochs: 1,
            lr: 3e-4,
            lr_min: 1e-5,
            warmup_steps: 10,
            schedule: LrSchedule::Cosine,
            weight_decay: 0.01,
            log_every: 10,
            ckpt_every: 0,
            // Next to the test binary: never the system temp dir. Tests that save set their own.
            ckpt_dir: std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("iara-brasa-test"))).unwrap_or_default(),
            save_final: false,
            keep_last: 0,
            resume: None,
            resume_allow_older: false,
            stop: Default::default(),
            val2_path: None,
            val2_bytes: None,
            sample_every: 0,
            sample_bytes: 200,
            max_grad_norm: DEFAULT_MAX_GRAD_NORM,
            grad_accum_steps: 1,
            profile: false,
            gemm_plan: None,
            precision: Default::default(),
            half_scores: false,
            recorded_step: true,
            fast_train_kernels: false,
            seed: 42,
            max_steps: None,
            total_steps: None,
            val_path: None,
            val_every: 0,
            stress_mode: crate::stress::StressMode::Off,
            stress_threshold: 2.0,
            stress_max_scale: 3.0,
            stress_ema_alpha: 0.1,
            stress_gate_factor: 1.0,
            stress_warmup: 20,
            stress_log: None,
            stress_replay: None,
            stress_s2_weight: 2.0,
            garimpo_stop: false,
            garimpo_stop_act: false,
            garimpo_enabled: false,
            garimpo_warmup: 200,
            garimpo_interval: 100,
            garimpo_sigma: crate::garimpo::SigmaSource::Grad,
            garimpo_mode: crate::garimpo::GarimpoMode::Ric,
            garimpo_log: None,
            garimpo_replay: None,
            garimpo_check: false,
            twins: None,
            memory: Default::default(),
            init_from: None,
            counts_from: None,
            extra_val: None,
            fit_mixer: false,
        }
    }

    /// Total tokens per step (batch_size * seq_len * grad_accum_steps).
    pub fn tokens_per_step(&self) -> usize {
        self.batch_size * self.model.max_seq_len * self.grad_accum_steps
    }
}

// ── Metrics ──────────────────────────────────────────────────────────────

/// Training metrics for one logging interval.
#[derive(Debug, Clone)]
pub struct BrasaMetrics {
    /// Current global step.
    pub step: u64,
    /// Current epoch.
    pub epoch: usize,
    /// Mean cross-entropy loss over the interval.
    pub loss: f64,
    /// Bits-per-byte: `loss / ln(2)`.
    pub bpb: f64,
    /// Bytes processed per second.
    pub bytes_per_sec: f64,
    /// Current learning rate.
    pub lr: f32,
    /// Number of active parameters (for future Garimpo pruning).
    pub active_params: usize,
}

impl BrasaMetrics {
    /// Format as a compact log line.
    pub fn log_line(&self) -> String {
        format!(
            "step {:>6} | epoch {} | loss {:.4} | bpb {:.4} | {:.0} bytes/s | lr {:.2e} | params {}",
            self.step, self.epoch, self.loss, self.bpb,
            self.bytes_per_sec, self.lr, self.active_params,
        )
    }
}

// ── Trainer ──────────────────────────────────────────────────────────────

/// BRASA training loop.
///
/// Orchestrates the data pipeline, model, optimizer, and metrics.
/// Designed for byte-level training: no tokenizer, bits-per-byte as
/// the primary metric.
///
/// The training step dispatches the full pipeline on GPU:
/// forward (ByteEmbed + ConvNgram + Transformer + Head) ->
/// cross-entropy loss -> backward -> AdamW update.
pub struct BrasaTrainer {
    /// Training configuration.
    config: BrasaTrainConfig,
    /// The BRASA model.
    model: BrasaModel,
    /// Global optimizer step counter.
    global_step: u64,
    /// Accumulated loss within a logging interval.
    accum_loss: f64,
    /// Number of forward passes within a logging interval.
    accum_count: usize,
    /// Wall time at the start of the current logging interval.
    interval_start: Instant,
    /// Total bytes processed in the current logging interval.
    interval_bytes: usize,
    /// Whether the model has been initialized for GPU training.
    gpu_initialized: bool,
    /// Total training steps (epochs * steps_per_epoch), set at train() start.
    /// Used for cosine decay horizon instead of the warmup * 100 heuristic.
    total_steps: u64,
    /// Pre-allocated GPU buffer for batch input bytes (avoids hipMalloc per step).
    batch_input_dev: GpuPtr,
    /// Pre-allocated GPU buffer for batch target bytes.
    batch_target_dev: GpuPtr,
    /// Capacity of the pre-allocated batch buffers (in bytes).
    batch_buf_cap: usize,
    /// Garimpo scheduler (if enabled).
    garimpo: Option<crate::garimpo::GarimpoScheduler>,
    /// Per-step device stats: [0] batch loss sum, [1] contributing-sample
    /// count, [2] current sample weight, [3] select EMA, [4] EMA init flag,
    /// [5] val loss accumulator, S2 arms: [6] step signal sum, [7] S2 EMA,
    /// [8] S2 EMA init flag, [9] gated count, [10] weight sum. 16 floats,
    /// allocated once.
    stats_dev: GpuPtr,
    /// Random-mode per-sample 0/1 mask on device `[batch_size]`.
    mask_dev: GpuPtr,
    /// Host mirror of the random-mode mask.
    mask_host: Vec<f32>,
    /// Scratch for random selection.
    idx_scratch: Vec<usize>,
    /// PRNG for the random stress arm (derived from the seed).
    stress_rng: crate::model::SimpleRng,
    /// Replayed per-step counts (random mode).
    stress_replay: Vec<u32>,
    /// Stress log writer.
    stress_log: Option<std::io::BufWriter<std::fs::File>>,
    /// Interval/cumulative stress counters.
    interval_selected: u64,
    interval_samples: u64,
    cum_contrib: u64,
    skipped_steps: u64,
    /// Held-out data on device (whole file, uploaded once) and its length.
    val_dev: GpuPtr,
    val_len: usize,
    val2_dev: GpuPtr,
    val2_len: usize,
    last_val_bpb: f64,
    last_sample_step: u64,
    last_ckpt_step: u64,
    /// Step at which val was last evaluated.
    last_val_step: u64,
    /// garimpo-check state: per-layer hash of frozen rows at the previous evaluation.
    check_prev: Vec<Option<(u64, u64, usize)>>,
    check_buf: Vec<f32>,
    /// S2 arms: online byte-trigram reference (host, data-loader side).
    s2_ref: Option<crate::stress::TrigramRef>,
    /// S2 arms: per-sample reference NLL on device `[batch_size]`.
    ref_dev: GpuPtr,
    /// S2 arms: interval sums for the stdout log.
    interval_gated: u64,
    interval_signal: f64,
    interval_wsum: f64,
    last_s2_ema: f32,
    /// 16-bit runs: loss scale of the last step, steps skipped after an overflow
    /// (total, and at the previous log line).
    last_loss_scale: f32,
    overflow_skips: u64,
    overflow_skips_logged: u64,
    /// Pre-clip gradient norm of the last step that trained.
    last_grad_norm: f32,
    /// G5 stop test state (if enabled).
    ric_stop: Option<crate::garimpo::RicStop>,
    /// Cohesion loss, sums over the logging interval: pair gap (nats per
    /// window), gate g, mean twin loss, pairs.
    interval_twins: [f64; 4],
}

/// FNV-1a hash of selected rows of a `[n_out, fan_in]` matrix (rows where
/// `select(j)` is true). Returns `(hash, rows_hashed)`.
fn hash_rows(w: &[f32], n_out: usize, fan_in: usize, select: impl Fn(usize) -> bool) -> (u64, usize) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut rows = 0;
    for j in 0..n_out {
        if !select(j) { continue; }
        rows += 1;
        for &x in &w[j * fan_in..(j + 1) * fan_in] {
            for b in x.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    (h, rows)
}

/// Most steps queued between two host synchronisations.
const MAX_WINDOW: usize = 64;

/// Most threads that prepare the tables of the architecture pieces.
const SIDE_THREADS: usize = 6;

/// Largest part of the corpus kept in VRAM at once (bytes).
const CORPUS_VRAM_BYTES: usize = 512 << 20;

/// The training corpus (or a sliding segment of it, when the file is larger
/// than [`CORPUS_VRAM_BYTES`]) in VRAM, addressed in windows of `stride` bytes.
struct Corpus<'a> {
    data: &'a ByteDataset,
    dev: GpuPtr,
    stride: usize,
    /// Windows that fit in the device buffer.
    cap: usize,
    /// First window in the device buffer and how many are loaded.
    first: usize,
    loaded: usize,
}

/// A recorded training step and the conditions it was recorded under. Buffers
/// and batch size are frozen in the recording, so any change needs a new one.
struct StepRecorder {
    enabled: bool,
    /// Batch size and buffer generation of the last normally launched step.
    launched: Option<(usize, u64)>,
    recorded: Option<((usize, u64), iara_hip::RecordedStep)>,
}

impl<'a> Corpus<'a> {
    fn new(data: &'a ByteDataset, stride: usize, min_windows: usize, gpu: &mut GpuContext) -> Result<Self, String> {
        let total = data.len() / stride;
        if total == 0 {
            return Err(format!("training file has {} bytes, one window needs {stride}", data.len()));
        }
        let cap = (CORPUS_VRAM_BYTES / stride).max(min_windows).min(total);
        let dev = gpu.alloc_bytes(cap * stride).map_err(|e| format!("alloc corpus: {e}"))?;
        Ok(Self { data, dev, stride, cap, first: 0, loaded: 0 })
    }

    /// Make windows `[start, start + n)` resident. Returns the window index
    /// that sits at the start of the device buffer.
    fn ensure(&mut self, start: usize, n: usize, gpu: &mut GpuContext) -> Result<usize, String> {
        if start < self.first || start + n > self.first + self.loaded {
            let total = self.data.len() / self.stride;
            let count = self.cap.min(total - start);
            assert!(n <= count, "corpus segment too small: need {n} windows, have {count}");
            // The whole file fits: load it from the start, once.
            let first = if self.cap == total { 0 } else { start };
            let count = if self.cap == total { total } else { count };
            let bytes = &self.data.as_slice()[first * self.stride..(first + count) * self.stride];
            unsafe { gpu.copy_h2d_bytes(bytes, self.dev).map_err(|e| format!("H2D corpus: {e}"))?; }
            self.first = first;
            self.loaded = count;
        }
        Ok(self.first)
    }
}

impl Drop for Corpus<'_> {
    fn drop(&mut self) {
        unsafe { iara_hip::ffi::hipFree(self.dev.0); }
    }
}

impl BrasaTrainer {
    /// Create a new trainer from configuration.
    pub fn new(config: BrasaTrainConfig) -> Self {
        let model = BrasaModel::with_memory(config.model.clone(), config.memory);

        println!("BRASA trainer initialized:");
        println!("  {}", model.summary());
        println!("  data: {}", config.data_path.display());
        println!("  batch_size={}, seq_len={}, epochs={}",
            config.batch_size, config.model.max_seq_len, config.epochs);
        println!("  tokens_per_step={}", config.tokens_per_step());
        if let Some(m) = &model.memory {
            println!("  memory: {:?} | {} trained parameters on top of the model", m.cfg, m.n_params());
        }

        Self {
            model,
            global_step: 0,
            accum_loss: 0.0,
            accum_count: 0,
            interval_start: Instant::now(),
            interval_bytes: 0,
            gpu_initialized: false,
            total_steps: 0,
            batch_input_dev: GpuPtr(std::ptr::null_mut()),
            batch_target_dev: GpuPtr(std::ptr::null_mut()),
            batch_buf_cap: 0,
            garimpo: None,
            stats_dev: GpuPtr::null(),
            mask_dev: GpuPtr::null(),
            mask_host: vec![0.0; config.batch_size.max(1)],
            idx_scratch: vec![0; config.batch_size.max(1)],
            stress_rng: crate::model::SimpleRng::new(config.seed ^ 0xbb67_ae85_84ca_a73b),
            stress_replay: Vec::new(),
            stress_log: None,
            interval_selected: 0,
            interval_samples: 0,
            cum_contrib: 0,
            skipped_steps: 0,
            val_dev: GpuPtr::null(),
            val_len: 0,
            val2_dev: GpuPtr::null(),
            val2_len: 0,
            last_val_bpb: f64::NAN,
            last_sample_step: u64::MAX,
            last_ckpt_step: u64::MAX,
            last_val_step: u64::MAX,
            check_prev: Vec::new(),
            check_buf: Vec::new(),
            s2_ref: None,
            ref_dev: GpuPtr::null(),
            interval_gated: 0,
            interval_signal: 0.0,
            interval_wsum: 0.0,
            last_s2_ema: f32::NAN,
            last_loss_scale: 1.0,
            overflow_skips: 0,
            overflow_skips_logged: 0,
            last_grad_norm: f32::NAN,
            ric_stop: None,
            interval_twins: [0.0; 4],
            config,
        }
    }

    /// Access the model.
    pub fn model(&self) -> &BrasaModel {
        &self.model
    }

    /// Current global step.
    pub fn step(&self) -> u64 {
        self.global_step
    }

    /// Initialize the model for GPU training: random weights, RoPE cache, Adam state.
    fn ensure_gpu_init(&mut self, gpu: &mut GpuContext) {
        if self.gpu_initialized {
            return;
        }
        println!("  initializing weights (Kaiming uniform, seed={})...", self.config.seed);
        self.model.init_weights(self.config.seed, gpu);
        println!("  initializing RoPE cache...");
        self.model.init_rope_cache(10000.0, gpu);
        println!("  initializing Adam optimizer state...");
        self.model.init_adam(gpu);
        if let Some(path) = &self.config.init_from {
            let missing = self.model.load_weights(path, gpu).expect("--init-from");
            println!("  weights from {} | not in the file: {missing:?}", path.display());
        }
        // Per-step stats buffer + random-mode mask (allocated once).
        // Layout: see the `stats_dev` field and `stress_s2_weight_f32` ([6..11) S2 slots).
        self.stats_dev = gpu.alloc_f32(16).expect("alloc stats");
        unsafe { gpu.fill_f32(self.stats_dev, 0.0, 16).expect("zero stats"); }
        let b = self.config.batch_size.max(1);
        self.mask_dev = gpu.alloc_f32(b).expect("alloc stress mask");
        unsafe { gpu.fill_f32(self.mask_dev, 1.0, b).expect("init stress mask"); }
        self.ref_dev = gpu.alloc_f32(b).expect("alloc s2 reference");
        unsafe { gpu.fill_f32(self.ref_dev, 0.0, b).expect("zero s2 reference"); }
        gpu.synchronize().expect("GPU sync after init");
        self.init_garimpo(gpu);
        self.gpu_initialized = true;
    }

    /// Initialize Garimpo scheduler if enabled (device buffers allocated once).
    fn init_garimpo(&mut self, gpu: &mut GpuContext) {
        if !self.config.garimpo_enabled { return; }
        let cfg = crate::garimpo::GarimpoConfig {
            warmup_steps: self.config.garimpo_warmup,
            prune_interval: self.config.garimpo_interval.max(1),
            sigma: self.config.garimpo_sigma,
            mode: self.config.garimpo_mode,
            seed: self.config.seed,
            ..Default::default()
        };
        let mut sched = crate::garimpo::GarimpoScheduler::new(cfg);
        // Track gate_proj [d_ff, d], up_proj [d_ff, d], down_proj [d, d_ff]
        // of every block; rows = output neurons, fan_in = input dim.
        for block in &self.model.blocks {
            for p in block.mlp.params() {
                let shape = p.shape();
                assert_eq!(shape.len(), 2, "garimpo expects 2-D MLP weights, got {:?} for {}", shape, p.name());
                let (n_out, fan_in) = (shape[0], shape[1]);
                sched.add_layer(
                    n_out, fan_in,
                    GpuPtr(p.weight().ptr() as *mut c_void),
                    GpuPtr(p.grad().ptr() as *mut c_void),
                    GpuPtr(p.m().ptr() as *mut c_void),
                    GpuPtr(p.v().ptr() as *mut c_void),
                    gpu,
                );
            }
        }
        println!("  garimpo: {} matrices, {} rows tracked, {} params tracked, sigma={:?}, mode={:?}",
            sched.n_layers(), sched.total_count(), sched.total_tracked_params(),
            self.config.garimpo_sigma, self.config.garimpo_mode);
        if let Some(path) = &self.config.garimpo_log {
            let f = std::fs::File::create(path).expect("cannot create --garimpo-log file");
            sched.set_log(f);
        }
        if let Some(path) = &self.config.garimpo_replay {
            let text = std::fs::read_to_string(path).expect("cannot read --garimpo-replay file");
            let rp = crate::garimpo::GarimpoReplay::parse(&text).expect("bad --garimpo-replay file");
            println!("  garimpo replay: {} evaluations from {}", rp.entries.len(), path.display());
            sched.set_replay(rp);
        }
        self.check_prev = vec![None; sched.n_layers()];
        if self.config.garimpo_check {
            let max = (0..sched.n_layers())
                .filter_map(|i| sched.layer_weight(i).map(|(_, n, f)| n * f)).max().unwrap_or(0);
            self.check_buf = vec![0.0; max];
        }
        self.garimpo = Some(sched);
    }

    /// garimpo-check: hash frozen and active rows of every tracked matrix.
    /// When `verify`, compare against the hashes recorded at the previous
    /// evaluation (frozen set unchanged in between) and print the result.
    fn garimpo_check(&mut self, step: u64, verify: bool, gpu: &mut GpuContext) {
        let Some(sched) = self.garimpo.as_ref() else { return; };
        let mut all_equal = true;
        let mut frozen_rows = 0usize;
        let mut active_changed = 0usize;
        let mut layers_with_frozen = 0usize;
        for li in 0..sched.n_layers() {
            let (w, n_out, fan_in) = sched.layer_weight(li).unwrap();
            let buf = &mut self.check_buf[..n_out * fan_in];
            unsafe { gpu.copy_d2h(w, buf).expect("D2H garimpo-check weights"); }
            let mask = sched.frozen_mask(li).unwrap();
            if verify {
                if let Some((hf_prev, ha_prev, rows_prev)) = self.check_prev[li] {
                    // Hash the rows that were frozen when recorded (same mask: decisions only change at evaluations).
                    let (hf, rows) = hash_rows(buf, n_out, fan_in, |j| mask[j]);
                    let (ha, _) = hash_rows(buf, n_out, fan_in, |j| !mask[j]);
                    if rows > 0 {
                        layers_with_frozen += 1;
                        frozen_rows += rows;
                        if hf != hf_prev || rows != rows_prev { all_equal = false; }
                    }
                    if ha != ha_prev { active_changed += 1; }
                }
            } else {
                let (hf, rows) = hash_rows(buf, n_out, fan_in, |j| mask[j]);
                let (ha, _) = hash_rows(buf, n_out, fan_in, |j| !mask[j]);
                self.check_prev[li] = Some((hf, ha, rows));
            }
        }
        if verify {
            println!(
                "garimpo-check step {} | frozen rows {} in {} matrices | frozen weights bit-identical since previous eval: {} | matrices whose active rows changed: {}/{}",
                step, frozen_rows, layers_with_frozen, if all_equal { "YES" } else { "NO" },
                active_changed, sched.n_layers(),
            );
        }
    }

    /// Forward-only loss over consecutive non-overlapping windows of the
    /// held-out file, in whole batches. One scalar D2H. Prints a `val step ...` line.
    pub fn evaluate_val(&mut self, gpu: &mut GpuContext) -> Option<f64> {
        let t_val = Instant::now();
        let loss = self.evaluate_file("val", self.val_dev, self.val_len, gpu);
        self.evaluate_file("val2", self.val2_dev, self.val2_len, gpu);
        if let Some(l) = self.model.hippo_stats(gpu) { println!("  {l}"); }
        if let Some(l) = loss { self.last_val_bpb = l / std::f64::consts::LN_2; }
        self.last_val_step = self.global_step;
        // Keep training throughput (bytes/s) free of eval time.
        self.interval_start += t_val.elapsed();
        loss
    }

    fn evaluate_file(&mut self, name: &str, dev: GpuPtr, len: usize, gpu: &mut GpuContext) -> Option<f64> {
        if dev.is_null() { return None; }
        let seq_len = self.config.model.max_seq_len;
        let window = seq_len + 1;
        let n_win = len / window;
        if n_win == 0 { return None; }
        let target = GpuPtr((dev.0 as usize + 1) as *mut c_void);
        let sum = self.model.eval_batches(dev, target, window, seq_len, n_win, self.config.batch_size.max(1), gpu);
        let loss = sum as f64 / n_win as f64;
        println!("{name} step {} | loss {:.6} | bpb {:.6} | windows {}",
            self.global_step, loss, loss / std::f64::consts::LN_2, n_win);
        use std::io::Write;
        std::io::stdout().flush().ok();
        Some(loss)
    }

    /// Append continuations of the fixed prompts to `samples.txt`.
    fn write_samples(&mut self, gpu: &mut GpuContext) -> Result<(), String> {
        use std::io::Write;
        let t = Instant::now();
        let text = crate::resume::continue_prompts(&mut self.model, self.config.batch_size, self.config.seed, self.global_step, self.config.sample_bytes, gpu)?;
        let path = self.config.ckpt_dir.join("samples.txt");
        let mut out = format!("=== step {} | {:.2} GB read | last val bpb {:.4} ===\n", self.global_step,
            self.global_step as f64 * self.config.tokens_per_step() as f64 / 1e9, self.last_val_bpb);
        for s in text { out += &format!("- {}\n", s.replace('\n', " / ")); }
        let r = std::fs::create_dir_all(&self.config.ckpt_dir)
            .and_then(|()| std::fs::OpenOptions::new().create(true).append(true).open(&path))
            .and_then(|mut f| f.write_all((out + "\n").as_bytes()));
        match r {
            Ok(()) => println!("samples step {} | {} | {:.1} s", self.global_step, path.display(), t.elapsed().as_secs_f64()),
            Err(e) => println!("SAMPLES FAILED, the run goes on: {}: {e}", path.display()),
        }
        self.last_sample_step = self.global_step;
        self.interval_start += t.elapsed();
        Ok(())
    }

    /// Whether this run can be continued bit for bit: the baseline and liquid
    /// models with the plain loss.
    fn resumable(&self) -> bool {
        // The entries of the hippocampus are not saved.
        self.model.arch.as_ref().is_none_or(|a| a.hippo.is_none()) && self.model.memory.is_none() && !self.config.garimpo_enabled && self.config.twins.is_none()
            && self.config.stress_mode == crate::stress::StressMode::Off
    }

    /// Settings that a resumed run must share with the saved one: (must match, may change).
    fn run_settings(&self, data_len: usize) -> [Vec<(&'static str, String)>; 2] {
        let c = &self.config;
        [vec![
            ("model", format!("{:?}", c.model)), ("precision", format!("{}{}", c.precision.name(), if c.half_scores { "+half-scores" } else { "" })), ("data_bytes", data_len.to_string()),
            ("batch", c.batch_size.to_string()), ("seed", c.seed.to_string()),
        ], vec![
            ("total_steps", self.total_steps.to_string()), ("lr", c.lr.to_string()), ("lr_min", c.lr_min.to_string()),
            ("warmup", c.warmup_steps.to_string()), ("weight_decay", c.weight_decay.to_string()),
            ("clip", c.max_grad_norm.to_string()), ("arch", format!("{} wave{}", iara_kernels::GPU_ARCH, iara_kernels::WAVE_SIZE)),
        ]]
    }

    /// State of the host side at the current step.
    fn state_header(&self, data_len: usize) -> crate::resume::Header {
        let mut h = crate::resume::Header::default();
        for (k, v) in self.run_settings(data_len).into_iter().flatten() { h.set(k, v); }
        schedule_into_header(self.config.schedule, &mut h);
        h.set("recompute", self.model.recompute_blocks);
        h.set("gemm_plan", self.model.gemm_plan.to_text());
        h.set("accum_count", self.accum_count);
        h.set_f64("accum_loss", self.accum_loss);
        h.set_f64("last_grad_norm", self.last_grad_norm as f64);
        h.set_f64("last_val_bpb", self.last_val_bpb);
        h.set("skips", self.overflow_skips);
        h.set("skips_logged", self.overflow_skips_logged);
        h
    }

    /// Take over the host side of a saved state.
    fn apply_header(&mut self, l: &crate::resume::Loaded, data_len: usize) -> Result<(), String> {
        let [must, may] = self.run_settings(data_len);
        let saved_len: usize = l.header.num("data_bytes")?;
        if let Some(note) = check_schedule_resume(self.config.schedule, self.config.epochs, data_len,
            l.header.get("schedule").ok(), saved_decay(&l.header)?, saved_len, l.step)? {
            println!("  resume: {note}");
        }
        if let LrSchedule::Wsd { decay_from: Some(s), decay_steps } = self.config.schedule {
            println!("  resume: decay branch, linear from step {s} for {decay_steps} steps (state at step {})", l.step);
        }
        for (k, v) in must {
            if k == "data_bytes" { continue; } // checked above
            let old = l.header.get(k)?;
            if old != v { return Err(format!("--resume: {k} was '{old}', now '{v}'")); }
        }
        for (k, v) in may {
            let old = l.header.get(k)?;
            if old != v { println!("  WARNING: {k} was '{old}', now '{v}': the run continues, but not as the uninterrupted one"); }
        }
        self.model.gemm_plan = crate::gemm_plan::GemmPlan::parse(&l.header.get("gemm_plan")?.replace(';', "\n"))?;
        self.accum_count = l.header.num("accum_count")?;
        self.accum_loss = l.header.f64("accum_loss")?;
        self.last_grad_norm = l.header.f64("last_grad_norm")? as f32;
        self.last_val_bpb = l.header.f64("last_val_bpb")?;
        self.overflow_skips = l.header.num("skips")?;
        self.overflow_skips_logged = l.header.num("skips_logged")?;
        self.global_step = l.step;
        self.last_ckpt_step = l.step;
        Ok(())
    }

    /// Error when a held-out text of `len` bytes is too short to be scored.
    fn one_window(&self, path: &std::path::Path, len: usize) -> Result<(), String> {
        let window = self.config.model.max_seq_len + 1;
        if len >= window { return Ok(()); }
        Err(format!("held-out text {}: {len} bytes, one window takes {window}", path.display()))
    }

    /// Upload the held-out file once and set up stress logging/replay.
    fn prepare_run(&mut self, gpu: &mut GpuContext) -> Result<(), String> {
        if let Some(a) = self.model.arch.as_mut().filter(|a| a.hippo.is_some()) {
            let mut texts = Vec::new();
            for p in [&self.config.val_path, &self.config.val2_path, &self.config.extra_val].into_iter().flatten() {
                texts.push(std::fs::read(p).map_err(|e| format!("cannot read held-out text: {e}"))?);
            }
            a.held_out = Some(std::sync::Arc::new(crate::hippo::HeldOut::new(&texts.iter().map(|t| &t[..]).collect::<Vec<_>>())));
            println!("  hippocampus: training windows that share {} bytes with the {} held-out texts are never written", crate::hippo::HeldOut::LEN, texts.len());
        }
        if let Some(path) = &self.config.val_path {
            let data = std::fs::read(path).map_err(|e| format!("cannot read val data: {e}"))?;
            self.one_window(path, data.len())?;
            let ptr = gpu.alloc_bytes(data.len()).map_err(|e| format!("alloc val: {e}"))?;
            let t = self.config.model.max_seq_len;
            self.model.upload_windows(&data, ptr, t + 1, data.len() / (t + 1), t, gpu)?;
            self.val_dev = ptr;
            self.val_len = data.len();
            println!("  val: {} ({} bytes, {} windows of {})", path.display(), data.len(),
                data.len() / (self.config.model.max_seq_len + 1), self.config.model.max_seq_len + 1);
        }
        if let Some(path) = &self.config.val2_path {
            let mut data = std::fs::read(path).map_err(|e| format!("cannot read second val data: {e}"))?;
            data.truncate(self.config.val2_bytes.unwrap_or(usize::MAX));
            self.one_window(path, data.len())?;
            let ptr = gpu.alloc_bytes(data.len()).map_err(|e| format!("alloc val2: {e}"))?;
            let t = self.config.model.max_seq_len;
            self.model.upload_windows(&data, ptr, t + 1, data.len() / (t + 1), t, gpu)?;
            self.val2_dev = ptr;
            self.val2_len = data.len();
            println!("  val2: {} (first {} bytes, {} windows)", path.display(), data.len(), data.len() / (self.config.model.max_seq_len + 1));
        }
        use crate::stress::StressMode;
        let mode = self.config.stress_mode;
        if mode != StressMode::Off {
            println!("  stress: mode={:?} threshold={} max_scale={} ema_alpha={} gate_factor={} warmup={}",
                mode, self.config.stress_threshold, self.config.stress_max_scale,
                self.config.stress_ema_alpha, self.config.stress_gate_factor, self.config.stress_warmup);
        }
        if mode.needs_replay() {
            let path = self.config.stress_replay.as_ref()
                .ok_or("--stress-mode random|s2-*-random needs --stress-replay FILE")?;
            let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read stress replay: {e}"))?;
            self.stress_replay = crate::stress::parse_stress_replay(&text)?;
            println!("  stress replay: {} steps from {}", self.stress_replay.len(), path.display());
        }
        if mode.is_s2() {
            let (w_lo, w_hi) = mode.s2_weights(self.config.stress_s2_weight);
            println!("  stress s2: w_lo={} w_hi={} normalisation={:?} replay/log count = {} | reference = online byte trigram (k=4, back-off to bigram/unigram)",
                w_lo, w_hi, mode.normalisation(),
                if mode.s2_count_is_gated() { "gated (up-weighted) samples" } else { "trained samples" });
            self.s2_ref = Some(crate::stress::TrigramRef::new());
        }
        if let Some(path) = &self.config.stress_log {
            let f = std::fs::File::create(path).map_err(|e| format!("cannot create stress log: {e}"))?;
            let mut w = std::io::BufWriter::new(f);
            if mode.is_s2() {
                use std::io::Write;
                writeln!(w, "# step count gated trained weight_sum mean_s2 ema_s2_after_step | count = {} | mode {:?}",
                    if mode.s2_count_is_gated() { "gated" } else { "trained" }, mode)
                    .map_err(|e| format!("stress log: {e}"))?;
            }
            self.stress_log = Some(w);
        }
        if self.config.garimpo_stop {
            if self.val_dev.is_null() || self.config.val_every == 0 {
                return Err("--garimpo-stop needs --val-data and --val-every N > 0".into());
            }
            println!("  garimpo-stop (G5): test on the held-out loss every {} steps from the 20th check; act={}",
                self.config.val_every, self.config.garimpo_stop_act);
            self.ric_stop = Some(crate::garimpo::RicStop::new());
        }
        Ok(())
    }

    /// Stress arm of this run in the form the batched kernel takes.
    fn stress_args(&self) -> crate::batched::StressArgs {
        use crate::stress::{Normalisation, StressMode};
        let c = &self.config;
        if let Some(t) = &c.twins {
            return crate::batched::StressArgs::cohesion(t.lambda, t.margin);
        }
        let mode = c.stress_mode;
        if mode == StressMode::Off {
            return crate::batched::StressArgs::OFF;
        }
        let norm = match mode.normalisation() {
            Normalisation::BatchSize => 0,
            Normalisation::Count => 1,
            Normalisation::WeightSum => 2,
        };
        let (family, p0, p1, p2) = if mode.is_s2() {
            let (w_lo, w_hi) = mode.s2_weights(c.stress_s2_weight);
            (2, w_lo, w_hi, 0.0)
        } else {
            (1, c.stress_threshold, 0.1, c.stress_max_scale)
        };
        crate::batched::StressArgs {
            code: family | mode.kernel_code() << 4 | norm << 8,
            p0, p1, p2,
            ema_alpha: c.stress_ema_alpha,
            gate_factor: c.stress_gate_factor,
        }
    }

    /// Number of steps that can be queued before the host must look at the
    /// device: up to the next logging / evaluation / checkpoint boundary.
    fn window_len(&self, full_batches_left: usize, max_steps: u64) -> usize {
        if self.garimpo.is_some() || (self.config.profile && self.global_step < 10) {
            return 1;
        }
        let g = self.global_step;
        let mut w = MAX_WINDOW as u64;
        for every in [self.config.log_every, self.config.val_every, self.config.ckpt_every, self.config.sample_every].map(|e| e as u64) {
            if every > 0 { w = w.min(every - g % every); }
        }
        w.min(max_steps - g).min(full_batches_left as u64).max(1) as usize
    }

    /// Per-sample REFERENCE path (not used by `train`; kept so tests can
    /// compare the batched step against it).
    ///
    /// Forward + (weighted) backward for every sample of the batch already
    /// in `batch_input_dev`/`batch_target_dev`. Gradients accumulate; the
    /// batch loss sum goes to `stats[0]`, the contributing count to `stats[1]`.
    /// No D2H. Returns (fwd, bwd) host times (only meaningful when profiling).
    fn accumulate_batch_reference(
        &mut self,
        batch_size: usize,
        seq_len: usize,
        profiling: bool,
        gpu: &mut GpuContext,
    ) -> (std::time::Duration, std::time::Duration) {
        use crate::stress::StressMode;
        let mode = self.config.stress_mode;
        let stress_on = mode != StressMode::Off;
        let warmup = self.global_step < self.config.stress_warmup;
        let w_dev = GpuPtr((self.stats_dev.0 as usize + 2 * 4) as *mut c_void);
        let mut t_fwd = std::time::Duration::ZERO;
        let mut t_bwd = std::time::Duration::ZERO;
        for s in 0..batch_size {
            let offset = s * seq_len;
            let in_ptr = GpuPtr((self.batch_input_dev.0 as usize + offset) as *mut c_void);
            let tgt_ptr = GpuPtr((self.batch_target_dev.0 as usize + offset) as *mut c_void);

            let tf = Instant::now();
            self.model.forward_loss_gpu_dev_accum(in_ptr, tgt_ptr, seq_len, self.stats_dev, gpu);
            if profiling { gpu.synchronize().ok(); }
            t_fwd += tf.elapsed();

            if mode.is_s2() {
                // S2 = loss - ref_nll[s], gate and EMA on device; the weight
                // scales only this sample's backward seed.
                let (w_lo, w_hi) = mode.s2_weights(self.config.stress_s2_weight);
                unsafe {
                    gpu.stress_s2_weight(
                        self.model.last_loss_sum_dev(), self.stats_dev, self.mask_dev, self.ref_dev,
                        s, batch_size, mode.kernel_code(), 1.0 / seq_len as f32,
                        w_lo, w_hi, self.config.stress_ema_alpha, self.config.stress_gate_factor, warmup,
                    ).expect("stress_s2_weight");
                }
                self.model.scale_backward_seed(w_dev, gpu);
            } else if stress_on {
                // Weight computed on device from this sample's loss; it scales
                // only this sample's backward seed (backward is linear in it).
                unsafe {
                    gpu.stress_sample_weight(
                        self.model.last_loss_sum_dev(), self.stats_dev, self.mask_dev,
                        s, mode.kernel_code(), 1.0 / seq_len as f32,
                        self.config.stress_threshold, 0.1, self.config.stress_max_scale,
                        self.config.stress_ema_alpha, self.config.stress_gate_factor, warmup,
                    ).expect("stress_sample_weight");
                }
                self.model.scale_backward_seed(w_dev, gpu);
            }

            let tb = Instant::now();
            self.model.backward_gpu(gpu);
            if profiling { gpu.synchronize().ok(); }
            t_bwd += tb.elapsed();
        }
        (t_fwd, t_bwd)
    }

    /// Test/diagnostic helper (not used in training): run the batched training
    /// forward/backward (`one_call`) or the per-sample reference path on a host batch with an optional random-mode mask, and return all
    /// parameter gradients concatenated plus the per-sample weights (read
    /// back one D2H per sample — diagnostic only).
    pub fn debug_accumulate(
        &mut self,
        input: &[u8],
        target: &[u8],
        batch_size: usize,
        seq_len: usize,
        mask: Option<&[f32]>,
        one_call: bool,
        gpu: &mut GpuContext,
    ) -> (Vec<f32>, Vec<f32>) {
        self.ensure_gpu_init(gpu);
        let total = batch_size * seq_len;
        if total > self.batch_buf_cap {
            self.batch_input_dev = gpu.alloc_bytes(total).expect("alloc");
            self.batch_target_dev = gpu.alloc_bytes(total).expect("alloc");
            self.batch_buf_cap = total;
        }
        unsafe {
            gpu.copy_h2d_bytes(&input[..total], self.batch_input_dev).unwrap();
            gpu.copy_h2d_bytes(&target[..total], self.batch_target_dev).unwrap();
            gpu.fill_f32(self.stats_dev, 0.0, 5).unwrap();
            if let Some(m) = mask { gpu.copy_h2d(m, self.mask_dev).unwrap(); }
        }
        self.model.zero_grad(gpu);
        let mut weights = Vec::new();
        // Same per-sample path as training, one sample at a time so the weight can be read.
        let saved_in = self.batch_input_dev;
        let saved_tgt = self.batch_target_dev;
        if one_call {
            // Exactly the training calls: whole batch, one forward and one backward.
            let stress = self.stress_args();
            self.model.ensure_batch(batch_size, seq_len, 1, gpu);
            self.model.begin_window(&[StepCtl::default()], mask, None, gpu);
            let io = BatchInput {
                input: saved_in, target: saved_tgt, stride: seq_len, batch: batch_size, seq_len,
            };
            self.model.forward_batch(&io, &stress, gpu);
            self.model.backward_batch(false, gpu);
            weights = self.model.sample_weights(batch_size);
        }
        for s in 0..(if one_call { 0 } else { batch_size }) {
            // Shift the batch pointers so the reference path sees sample s as index 0,
            // but the kernel must see the real sample index for the mask: handled by
            // passing a 1-sample batch whose mask slot 0 holds mask[s].
            self.batch_input_dev = GpuPtr((saved_in.0 as usize + s * seq_len) as *mut c_void);
            self.batch_target_dev = GpuPtr((saved_tgt.0 as usize + s * seq_len) as *mut c_void);
            if let Some(m) = mask {
                unsafe { gpu.copy_h2d(&m[s..s + 1], self.mask_dev).unwrap(); }
            }
            self.accumulate_batch_reference(1, seq_len, false, gpu);
            let mut w = [0.0f32; 1];
            unsafe { gpu.copy_d2h(GpuPtr((self.stats_dev.0 as usize + 8) as *mut c_void), &mut w).unwrap(); }
            weights.push(w[0]);
        }
        self.batch_input_dev = saved_in;
        self.batch_target_dev = saved_tgt;
        let mut grads = Vec::new();
        for p in self.model.params() {
            let mut g = vec![0.0f32; p.len()];
            unsafe { gpu.copy_d2h(GpuPtr(p.grad().ptr() as *mut c_void), &mut g).unwrap(); }
            grads.extend_from_slice(&g);
        }
        (grads, weights)
    }

    /// Learning rate at the current step.
    fn current_lr(&self) -> f32 {
        self.lr_at(self.global_step)
    }

    /// Learning rate of step index `step` (see [`lr_value`]).
    fn lr_at(&self, step: u64) -> f32 {
        let c = &self.config;
        lr_value(c.schedule, c.lr, c.lr_min, c.warmup_steps, self.total_steps, step)
    }

    /// Run the full training loop.
    ///
    /// Opens the data file, iterates through epochs, and trains the model.
    /// Returns the final metrics.
    ///
    /// Steps are issued in windows that end at the next logging, evaluation
    /// or checkpoint boundary. The corpus lives in VRAM, and everything the
    /// steps of a window need from the host (learning rates, corpus
    /// positions, random-arm masks, S2 reference NLLs) is uploaded once before
    /// the window; the per-step records are read back once after it. Inside a
    /// window the host only queues launches. Garimpo runs use windows of one
    /// step (the scheduler needs the loss of every step).
    pub fn train(&mut self, gpu: &mut GpuContext) -> Result<BrasaMetrics, String> {
        let prec = self.config.precision;
        if prec != Precision::F32 && self.config.garimpo_enabled {
            return Err("--garimpo needs --precision f32 (it reads unscaled gradients from memory)".into());
        }
        self.model.precision = prec;
        if self.config.half_scores {
            let c = &self.config.model;
            if prec != Precision::Fp16 || c.d_model / c.n_heads != 64 || c.liquid_layers != 0 {
                return Err("--attention-half needs --precision fp16, head width 64 and no --liquid-layers".into());
            }
        }
        self.model.half_scores = self.config.half_scores;
        self.model.fast_train_kernels = self.config.fast_train_kernels;
        if self.config.fast_train_kernels { println!("training kernels: RMSNorm backward in registers, AdamW with 16-byte accesses (opt-in)"); }
        self.ensure_gpu_init(gpu);
        if self.config.save_final || self.config.ckpt_every > 0 { crate::resume::check_writable(&self.config.ckpt_dir)?; }
        self.prepare_run(gpu)?;
        if prec != Precision::F32 {
            println!("  precision: {} matrix products with F32 sums; everything else F32; initial loss scale {}",
                prec.name(), prec.initial_scale());
        }

        let dataset = ByteDataset::open(&self.config.data_path)
            .map_err(|e| format!("cannot open data: {e}"))?;

        println!("  dataset: {} bytes ({:.1} MB)",
            dataset.len(), dataset.len() as f64 / 1e6);

        // Cohesion loss: the batch becomes [real windows | their twins], built
        // once here. Steps, learning rates and real windows stay the same.
        let mut bsz = self.config.batch_size.max(1);
        let dataset = match self.config.twins {
            None => dataset,
            Some(tw) => {
                if self.config.stress_mode != crate::stress::StressMode::Off || self.config.garimpo_enabled {
                    return Err("twins cannot be combined with stress or garimpo arms".into());
                }
                let window = self.config.model.max_seq_len + 1;
                let (bytes, changed) = crate::twins::twin_corpus(dataset.as_slice(), window, bsz, tw.kind, self.config.seed);
                println!("  twins: {} | lambda {} | margin {} nats per window | {changed}/{} windows have a twin",
                    tw.kind.name(), tw.lambda, tw.margin, bytes.len() / window / 2);
                bsz *= 2;
                ByteDataset::from_bytes(bytes)
            }
        };
        // Stress arms and memories run with the pieces (tests/gpu_arch.rs, together cases); twins and garimpo were never checked with them.
        if self.model.arch.is_some() && (self.config.twins.is_some() || self.config.garimpo_enabled) {
            return Err("the architecture pieces are not tested together with twins or garimpo".into());
        }
        // Physical windows per real window.
        let copies = bsz / self.config.batch_size.max(1);

        let n_params = self.model.n_params();
        let seq_len = self.config.model.max_seq_len;
        let stride = seq_len + 1;
        let n_samples = dataset.num_samples(seq_len);
        let batches_per_epoch = dataset.num_batches(bsz, seq_len);

        // Total training steps for the cosine decay horizon.
        self.total_steps = batches_per_epoch as u64 * self.config.epochs as u64;
        if let Some(n) = self.config.total_steps {
            if n == 0 || n > self.total_steps {
                return Err(format!("--total-steps {n}: the data gives {} steps in {} epoch(s)", self.total_steps, self.config.epochs));
            }
            self.total_steps = n;
        }
        if self.total_steps == 0 {
            return Err(format!("nothing to train on: {} bytes and {} epoch(s), one window takes {stride} bytes", dataset.len(), self.config.epochs));
        }
        match self.config.schedule {
            LrSchedule::Cosine => println!("  total_steps={} (cosine decay horizon)", self.total_steps),
            LrSchedule::Wsd { decay_from, decay_steps } => println!("  total_steps={} | schedule wsd: warm-up {}, plateau lr {}, decay {}",
                self.total_steps, self.config.warmup_steps, self.config.lr,
                decay_from.map_or("none (plateau only)".into(), |s| format!("linear from step {s} to lr_min {} at step {}", self.config.lr_min, s + decay_steps))),
        }

        // Resume: weights and moments now, the small device blocks after the buffers exist.
        let data_len = dataset.len();
        let resumed = match self.config.resume.clone() {
            None => None,
            Some(dir) => {
                if !self.resumable() { return Err("--resume works for baseline and liquid runs only (no tables, garimpo, stress or twins)".into()); }
                let t = Instant::now();
                let l = crate::resume::Loaded::newest(&dir, &self.model, self.config.resume_allow_older)?;
                l.upload_buffers(&self.model, gpu)?;
                println!("  resume: step {} of {} from {} ({:.1} s)", l.step, self.total_steps, dir.display(), t.elapsed().as_secs_f64());
                Some(l)
            }
        };

        let mut last_metrics = BrasaMetrics {
            step: 0,
            epoch: 0,
            loss: f64::NAN,
            bpb: f64::NAN,
            bytes_per_sec: 0.0,
            lr: self.config.lr,
            active_params: n_params,
        };

        if let Some(l) = &resumed { self.apply_header(l, data_len)?; }
        // Parts per matrix product: built-in table, or the given file (tuned
        // and written on first use, then only read: same file, same results).
        {
            let work = self.model.gemm_work(bsz, seq_len);
            if let Some(path) = self.config.gemm_plan.as_ref().filter(|_| resumed.is_none()) {
                let mut plan = match std::fs::read_to_string(path) {
                    Ok(t) => crate::gemm_plan::GemmPlan::parse(&t)?,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Default::default(),
                    Err(e) => return Err(format!("cannot read GEMM plan {}: {e}", path.display())),
                };
                for (n, shapes) in &work {
                    let n = *n;
                    if plan.covers(prec, n, shapes) { continue; }
                    let t = Instant::now();
                    plan.tune(prec, n, shapes, gpu)?;
                    // Written aside and renamed: a concurrent run never reads half a file.
                    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
                    std::fs::write(&tmp, plan.to_text()).and_then(|()| std::fs::rename(&tmp, path))
                        .map_err(|e| format!("cannot write GEMM plan {}: {e}", path.display()))?;
                    println!("  gemm plan: tuned for {n} rows in {:.1} s, written to {}", t.elapsed().as_secs_f64(), path.display());
                }
                self.model.gemm_plan = plan;
            }
            for (n, shapes) in work {
            let known = shapes.iter().filter(|s| self.model.gemm_plan.get(prec, n, s.0, s.1).is_some()).count();
            let derived = shapes.iter().filter(|s| self.model.gemm_plan.parts(prec, n, s.0, s.1).is_some()).count() - known;
            println!("  gemm plan: {known}/{} products planned for {n} rows on {} {}{}", shapes.len(), iara_kernels::GPU_ARCH, prec.name(),
                if derived > 0 { " (the others cut like the nearest measured size; --gemm-plan FILE tunes them once)" }
                else if known < shapes.len() { " (the others run as plain GEMMs, possibly several times slower; --gemm-plan FILE tunes them once)" }
                else { "" });
            }
        }
        // Store every activation when that keeps the card under 80 % of its
        // VRAM; otherwise keep block inputs only and recompute in the backward.
        let (free, total) = iara_hip::mem_info().map_err(|e| format!("VRAM query: {e}"))?;
        let used = total - free;
        let budget = total / 5 * 4;
        if !self.model.batch_indexable(bsz, seq_len) {
            return Err(format!("batch {bsz} x {seq_len} overflows the 32-bit kernel indices; use a smaller --batch-size"));
        }
        let parts = self.model.plan_bytes(bsz * seq_len);
        let stored = self.model.batch_bytes(bsz, seq_len, false).saturating_add(parts);
        let lean = self.model.batch_bytes(bsz, seq_len, true).saturating_add(parts);
        // A resumed run keeps the choice of the first one: the two modes round differently.
        let recompute = match &resumed {
            Some(l) => l.header.num("recompute")?,
            None => used + stored > budget,
        };
        if recompute && used + lean > budget {
            return Err(format!("batch {bsz} needs {:.1} GB of activations even with recompute; 80 % of VRAM leaves {:.1} GB",
                lean as f64 / 1e9, budget.saturating_sub(used) as f64 / 1e9));
        }
        self.model.set_recompute_blocks(recompute);
        println!("  activations: {} ({:.2} GB for batch {bsz})",
            if recompute { "block inputs stored, blocks recomputed in backward" } else { "stored" },
            (if recompute { lean } else { stored }) as f64 / 1e9);
        // Everything the loop needs is allocated here, once.
        self.model.ensure_batch(bsz, seq_len, MAX_WINDOW, gpu);
        if self.model.arch.is_some() {
            let (free, _) = iara_hip::mem_info().map_err(|e| format!("VRAM query: {e}"))?;
            println!("  device memory taken for them: {:.2} GB", (total - free).saturating_sub(used) as f64 / 1e9);
        }
        if let Some(l) = resumed { l.upload_scalars(&mut self.model, gpu); }
        let mut writer = crate::resume::CheckpointWriter::new(&self.config.ckpt_dir, self.config.keep_last);
        if let Some(path) = self.config.counts_from.clone() {
            let t = Instant::now();
            let n = self.model.build_counts(&path, bsz, gpu)?;
            println!("  counts: {n} batches of {} replayed in {:.1} s, frozen from here", path.display(), t.elapsed().as_secs_f64());
        }
        if self.config.fit_mixer && (self.config.init_from.is_none() || self.config.counts_from.is_none()) {
            return Err("--fit-mixer needs --init-from and --counts-from".into());
        }
        let stress = self.stress_args();
        let is_s2 = self.config.stress_mode.is_s2();
        let needs_replay = self.config.stress_mode.needs_replay();
        let mut corpus = Corpus::new(&dataset, stride, bsz * MAX_WINDOW, gpu)?;
        let mut ctl = vec![StepCtl::default(); MAX_WINDOW];
        let mut records = vec![0.0f32; MAX_WINDOW * STATE_WORDS];
        let mut mask_tab = vec![0.0f32; if needs_replay { MAX_WINDOW * bsz } else { 0 }];
        let mut ref_tab = vec![0.0f32; if is_s2 { MAX_WINDOW * bsz } else { 0 }];
        let mut host_batch = crate::data::ByteBatch {
            input: Vec::new(), target: Vec::new(), seq_len, batch_size: bsz,
        };

        let max_steps = self.config.max_steps.unwrap_or(u64::MAX).min(self.total_steps)
            .min(self.config.schedule.decay_end().unwrap_or(u64::MAX));
        // Copy and block tables of the coming steps, prepared on other threads.
        let side = (self.model.side_len(seq_len) > 0).then(|| {
            let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
            let threads = cores.saturating_sub(2).clamp(1, SIDE_THREADS);
            println!("  copy and block tables: {threads} threads, {:.2} MB per step", (bsz * self.model.side_len(seq_len) * 2) as f64 / 1e6);
            // SAFETY: `dataset` is declared before and dropped after `side`, and never changes.
            unsafe { crate::side::Prefetcher::new(self.config.model.arch, self.model.arch.as_ref().and_then(|a| a.surprise.clone()), self.model.arch.as_ref().and_then(|a| a.held_out.clone()), dataset.as_slice(), seq_len, bsz, batches_per_epoch,
                (self.global_step, max_steps), 3 * MAX_WINDOW, threads) }
        });
        let mut side_waits = 0u64;

        // The per-kernel profiler needs separate launches.
        let mut recorder = StepRecorder {
            enabled: self.config.recorded_step && !iara_hip::kprof::enabled(),
            launched: None,
            recorded: None,
        };

        self.interval_start = Instant::now();

        let mut stopped_early = false;
        let mut stopped: Option<String> = None;
        let (epoch0, batch0) = match batches_per_epoch as u64 {
            0 => (0, 0),
            n => ((self.global_step / n) as usize, (self.global_step % n) as usize),
        };
        'epochs: for epoch in epoch0..self.config.epochs {
            println!("epoch {}/{}: {} batches",
                epoch + 1, self.config.epochs, batches_per_epoch);

            let mut batch_idx = if epoch == epoch0 { batch0 } else { 0 };
            while batch_idx < batches_per_epoch {
                if self.global_step >= max_steps {
                    break 'epochs;
                }
                // ── 1. Window: full batches, or the short last batch alone ──
                let full_left = (n_samples / bsz).saturating_sub(batch_idx);
                let (b, k) = if full_left > 0 {
                    (bsz, self.window_len(full_left, max_steps))
                } else {
                    (n_samples - batch_idx * bsz, 1)
                };
                let sample0 = batch_idx * bsz;
                let base = corpus.ensure(sample0, b * k, gpu)?;

                // ── 2. Host inputs of every step, one upload ────────
                for i in 0..k {
                    let step = self.global_step + i as u64;
                    ctl[i] = StepCtl {
                        lr: self.lr_at(step),
                        clip: self.config.max_grad_norm,
                        warmup: step < self.config.stress_warmup,
                        sample0: sample0 + i * b - base,
                    };
                    if needs_replay {
                        // Random arms: k = count replayed from the paired run for this step.
                        let cnt = *self.stress_replay.get(step as usize)
                            .ok_or_else(|| format!("stress replay has no entry for step {}", step + 1))?;
                        if cnt as usize > b {
                            return Err(format!("stress replay count {cnt} > batch {b} at step {}", step + 1));
                        }
                        crate::stress::random_mask(&mut self.mask_host, b, cnt as usize,
                            &mut self.stress_rng, &mut self.idx_scratch);
                        mask_tab[i * b..(i + 1) * b].copy_from_slice(&self.mask_host[..b]);
                    }
                    if let Some(r) = self.s2_ref.as_mut() {
                        // Scored with the counts of previous steps, then added.
                        // Depends on the data only, so a window can be prepared ahead.
                        dataset.fill_batch(batch_idx + i, bsz, seq_len, &mut host_batch);
                        let n = b * seq_len;
                        r.score_then_add(&host_batch.input[..n], &host_batch.target[..n],
                            b, seq_len, &mut ref_tab[i * b..(i + 1) * b]);
                    }
                }
                self.model.begin_window(&ctl[..k],
                    needs_replay.then(|| &mask_tab[..k * b]), is_s2.then(|| &ref_tab[..k * b]), gpu);
                if let Some(p) = &side {
                    for i in 0..k {
                        let mut sent = Ok(());
                        side_waits += p.take(self.global_step + i as u64, b, |r| sent = self.model.upload_side(i, r, gpu))? as u64;
                        sent?;
                    }
                }

                // ── 3. Queue the steps ──────────────────────────────
                let io = BatchInput {
                    input: corpus.dev,
                    target: GpuPtr((corpus.dev.0 as usize + 1) as *mut c_void),
                    stride, batch: b, seq_len,
                };
                if self.garimpo.is_some() {
                    self.garimpo_step(&io, &stress, &mut records[..STATE_WORDS], gpu)?;
                } else {
                    let profiling = self.config.profile && self.global_step < 10;
                    for _ in 0..k {
                        self.issue_step(&io, &stress, profiling, &mut recorder, gpu)?;
                    }
                    // ── 4. One read-back for the whole window ───────
                    self.model.read_window(&mut records[..k * STATE_WORDS], gpu);
                }

                // ── 5. Bookkeeping, step by step ────────────────────
                for rec in records[..k * STATE_WORDS].chunks_exact(STATE_WORDS) {
                    self.record_step(rec, b / copies)?;
                    self.interval_bytes += b / copies * seq_len;
                    self.global_step += 1;
                }
                batch_idx += k;

                // Logging.
                if self.config.log_every > 0
                    && self.global_step % self.config.log_every as u64 == 0
                {
                    last_metrics = self.emit_metrics(epoch);
                    println!("{}", last_metrics.log_line());
                    self.log_interval();
                }

                // Held-out evaluation.
                if self.config.val_every > 0
                    && self.global_step % self.config.val_every as u64 == 0
                {
                    let v = self.evaluate_val(gpu);
                    // G5 stop test: host arithmetic on the scalar just read.
                    if let (Some(rs), Some(v)) = (self.ric_stop.as_mut(), v) {
                        if let Some(d) = rs.observe(self.global_step, v) {
                            println!("{}", d.log_line(rs.first_stop()));
                            use std::io::Write;
                            std::io::stdout().flush().ok();
                            if d.stop && self.config.garimpo_stop_act {
                                println!("garimpo-stop: stopping training at step {} (--garimpo-stop-act)", self.global_step);
                                stopped_early = true;
                            }
                        }
                    }
                }

                // Checkpoint.
                if self.config.ckpt_every > 0
                    && self.global_step % self.config.ckpt_every as u64 == 0
                {
                    self.checkpoint(&mut writer, data_len, gpu)?;
                }
                if self.config.sample_every > 0 && self.global_step % self.config.sample_every as u64 == 0 {
                    self.write_samples(gpu)?;
                }
                stopped = self.config.stop.check();
                if let Some(why) = &stopped {
                    println!("stopping at step {} of {}: {why}", self.global_step, self.total_steps);
                    break 'epochs;
                }
                if stopped_early {
                    break 'epochs;
                }
            }
        }
        if side.is_some() { println!("copy and block tables: {side_waits} steps waited for them"); }
        drop(side);
        if let Some(rs) = self.ric_stop.as_ref() {
            println!("garimpo-stop summary | first_stop {} | checks {} | acted {}",
                rs.first_stop().map_or("none".to_string(), |s| s.to_string()),
                rs.checks(), stopped_early);
        }

        if let Some(w) = self.stress_log.as_mut() {
            use std::io::Write;
            w.flush().map_err(|e| format!("stress log: {e}"))?;
        }

        // Final held-out evaluation (skip if just evaluated at this step).
        if self.config.val_path.is_some() && self.last_val_step != self.global_step {
            self.evaluate_val(gpu);
        }

        if let Some(extra) = self.config.extra_val.clone() {
            std::fs::create_dir_all(&self.config.ckpt_dir).map_err(|e| format!("cannot create output dir: {e}"))?;
            for (path, name) in self.config.val_path.clone().iter().map(|p| (p, "val.f32")).chain([(&extra, "extra.f32")]) {
                let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
                let loss = self.model.position_losses(&bytes, bsz, None, gpu)?;
                let (bpb, n) = crate::memory_eval::bits_where(&loss, |_| true);
                println!("{} step {} | bpb {bpb:.6} | positions {n}", if name == "val.f32" { "dumped val" } else { "extra val" }, self.global_step);
                let raw: Vec<u8> = loss.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(self.config.ckpt_dir.join(name), raw).map_err(|e| format!("cannot write {name}: {e}"))?;
            }
        }

        // Final checkpoint.
        if self.config.sample_every > 0 && self.last_sample_step != self.global_step {
            self.write_samples(gpu)?;
        }
        if self.config.save_final || self.config.ckpt_every > 0 || stopped.is_some() {
            self.checkpoint(&mut writer, data_len, gpu)?;
        }
        // The run goes on after a failed write, but must not end as a success without its last checkpoint.
        writer.finish()?;

        // Final metrics.
        if self.accum_count > 0 {
            last_metrics = self.emit_metrics(self.config.epochs.saturating_sub(1));
        }

        match &stopped {
            None => println!("\ntraining complete: {} steps", self.global_step),
            Some(why) => println!("\ntraining stopped: {} of {} steps ({why}); continue with --resume {}",
                self.global_step, self.total_steps, self.config.ckpt_dir.display()),
        }
        if prec != Precision::F32 {
            println!("{}: {} of {} steps skipped after an overflow, final loss scale {}",
                prec.name(), self.overflow_skips, self.global_step, self.last_loss_scale);
        }
        println!("final: {}", last_metrics.log_line());

        Ok(last_metrics)
    }

    /// Issue one step: replay its recording when there is a valid one, else
    /// launch it. The first step of a batch size always runs normally (it loads
    /// the kernels and the hipBLAS code); the second is recorded, then replayed.
    fn issue_step(&mut self, io: &BatchInput, stress: &crate::batched::StressArgs, profiling: bool,
                  rec: &mut StepRecorder, gpu: &mut GpuContext) -> Result<(), String> {
        let key = (io.batch, self.model.batch_generation());
        if !rec.enabled || profiling || rec.launched != Some(key) {
            self.train_step(io, stress, profiling, gpu);
            if !profiling { rec.launched = Some(key); }
            return Ok(());
        }
        if rec.recorded.as_ref().is_none_or(|r| r.0 != key) {
            // SAFETY: the batch buffers, the arena and the corpus outlive the
            // recorder, and only this thread uses the device.
            let step = unsafe {
                gpu.record_step(|g| {
                    self.train_step(io, stress, false, g);
                    Ok(())
                })
            };
            match step {
                Ok((step, ())) => {
                    println!("  recorded step: {} kernels plus the matrix products, batch {}", step.kernels(), io.batch);
                    rec.recorded = Some((key, step));
                }
                Err(e) => {
                    println!("  recorded step: not available ({e}); launching every kernel");
                    rec.enabled = false;
                    self.train_step(io, stress, false, gpu);
                    return Ok(());
                }
            }
        }
        let (_, step) = rec.recorded.as_ref().expect("recorded above");
        // The replay runs the optimizer without passing through the model's methods.
        self.model.weights_changed();
        // SAFETY: the key matches, so every recorded pointer is still valid.
        unsafe { step.replay().map_err(|e| format!("replay of the recorded step: {e}")) }
    }

    /// One optimizer step over the whole batch: launches only, no upload, no
    /// read-back, no allocation. With `profiling`, waits after each phase and
    /// prints its time.
    fn train_step(&mut self, io: &BatchInput, stress: &crate::batched::StressArgs, profiling: bool, gpu: &mut GpuContext) {
        let t0 = Instant::now();
        let mut mark = [std::time::Duration::ZERO; 3];
        self.model.forward_batch(io, stress, gpu);
        if self.config.fit_mixer {
            self.model.mixer_step_batch(0.9, 0.999, 1e-8, self.config.weight_decay, gpu);
            return;
        }
        if profiling { gpu.synchronize().ok(); mark[0] = t0.elapsed(); }
        self.model.backward_batch(false, gpu);
        if profiling { gpu.synchronize().ok(); mark[1] = t0.elapsed(); }
        self.model.optimizer_step_batch(0.9, 0.999, 1e-8, self.config.weight_decay, gpu);
        if profiling {
            gpu.synchronize().ok();
            mark[2] = t0.elapsed();
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            eprintln!("[profile step {}] total={:.1}ms | fwd={:.1}ms bwd={:.1}ms opt={:.1}ms | batch={}",
                self.global_step, ms(mark[2]), ms(mark[0]), ms(mark[1] - mark[0]), ms(mark[2] - mark[1]), io.batch);
        }
    }

    /// One step of a Garimpo run: the same batched forward/backward, then
    /// tracking, evaluation and the masked per-parameter AdamW.
    fn garimpo_step(&mut self, io: &BatchInput, stress: &crate::batched::StressArgs, rec: &mut [f32], gpu: &mut GpuContext) -> Result<(), String> {
        let step_no = self.global_step + 1;
        self.model.forward_batch(io, stress, gpu);
        self.model.backward_batch(false, gpu);
        self.model.normalise_grads_batch(gpu);
        self.model.read_window(rec, gpu);
        let mean_loss = rec[0] as f64 / io.batch as f64;
        // EMA sees the normalised gradient before any freeze mask and
        // the weights before this step's AdamW update.
        let is_eval = {
            let sched = self.garimpo.as_mut().unwrap();
            sched.record_loss(mean_loss as f32);
            sched.track(gpu);
            sched.should_evaluate(step_no)
        };
        if is_eval {
            if self.config.garimpo_check {
                self.garimpo_check(step_no, true, gpu);
            }
            let stats = self.garimpo.as_mut().unwrap().evaluate(step_no, gpu)?;
            println!("{}", stats.log_line());
            if self.config.garimpo_check {
                self.garimpo_check(step_no, false, gpu);
            }
            use std::io::Write;
            std::io::stdout().flush().ok();
        }
        // After normalisation and tracking, before AdamW.
        self.model.clip_grad_norm(self.config.max_grad_norm, gpu);
        if self.config.max_grad_norm > 0.0
            && self.config.log_every > 0 && step_no % self.config.log_every as u64 == 0
        {
            rec[12] = self.model.last_grad_norm(gpu).unwrap_or(f32::NAN);
        }
        let lr = self.lr_at(self.global_step);
        let masks = self.garimpo.as_ref().unwrap().masks();
        self.model.adam_step_masked(lr, 0.9, 0.999, 1e-8, self.config.weight_decay, masks, gpu);
        Ok(())
    }

    /// Host bookkeeping of one finished step from its device record.
    fn record_step(&mut self, rec: &[f32], bsz: usize) -> Result<(), String> {
        let step_no = self.global_step + 1;
        let mode = self.config.stress_mode;
        let is_s2 = mode.is_s2();
        let mean_loss = rec[0] as f64 / bsz as f64;
        let count = rec[1] as u64;
        let gated = if is_s2 { rec[9] as u64 } else { 0 };
        let wsum = rec[10];
        // Count written to the log and replayed by the paired control.
        let log_count = if is_s2 && mode.s2_count_is_gated() { gated } else { count };
        if mode.needs_replay() {
            let k = self.stress_replay[self.global_step as usize];
            if log_count != k as u64 {
                return Err(format!("random arm: device counted {log_count} samples, replay says {k} (step {step_no})"));
            }
        }
        self.interval_selected += count;
        self.interval_samples += bsz as u64;
        self.cum_contrib += count;
        if self.config.twins.is_some() {
            for (sum, v) in self.interval_twins.iter_mut().zip([rec[6], rec[9], rec[10], rec[1]]) { *sum += v as f64; }
        }
        if is_s2 {
            self.interval_gated += gated;
            self.interval_signal += rec[6] as f64;
            self.interval_wsum += wsum as f64;
            self.last_s2_ema = rec[7];
        }
        if self.config.precision != Precision::F32 {
            self.last_loss_scale = rec[13];
            self.overflow_skips = rec[14] as u64;
        }
        if rec[11] == 0.0 {
            // Nothing selected: the device skipped the optimizer step.
            self.skipped_steps += 1;
        } else if rec[12].is_finite() || self.config.precision == Precision::F32 {
            self.last_grad_norm = rec[12];
        }
        if let Some(w) = self.stress_log.as_mut() {
            use std::io::Write;
            if is_s2 {
                writeln!(w, "{step_no} {log_count} {gated} {count} {wsum} {:.6} {:.6}",
                    rec[6] / bsz as f32, rec[7])
                    .map_err(|e| format!("stress log: {e}"))?;
            } else {
                writeln!(w, "{step_no} {count}").map_err(|e| format!("stress log: {e}"))?;
            }
        }
        self.accum_loss += mean_loss;
        self.accum_count += 1;
        Ok(())
    }

    /// Gradient-norm and stress lines of a logging step; resets the interval counters.
    fn log_interval(&mut self) {
        if self.config.max_grad_norm > 0.0 {
            println!("grad step {} | pre-clip norm {:.4} | max {}",
                self.global_step, self.last_grad_norm, self.config.max_grad_norm);
        }
        if self.config.precision != Precision::F32 {
            println!("{} step {} | loss_scale {} | overflow_skips {} | overflow_skips_total {}",
                self.config.precision.name(), self.global_step, self.last_loss_scale,
                self.overflow_skips - self.overflow_skips_logged, self.overflow_skips);
            self.overflow_skips_logged = self.overflow_skips;
        }
        if self.config.stress_mode != crate::stress::StressMode::Off {
            println!(
                "stress step {} | selected_frac {:.4} | selected {}/{} | contrib_backward_cum {} | skipped_steps {}",
                self.global_step,
                self.interval_selected as f64 / self.interval_samples.max(1) as f64,
                self.interval_selected, self.interval_samples,
                self.cum_contrib, self.skipped_steps,
            );
            if self.config.stress_mode.is_s2() {
                let n = self.interval_samples.max(1) as f64;
                println!(
                    "s2 step {} | gated_frac {:.4} | gated {}/{} | trained {}/{} | mean_s2 {:.5} | ema_s2 {:.5} | mean_weight {:.4}",
                    self.global_step,
                    self.interval_gated as f64 / n,
                    self.interval_gated, self.interval_samples,
                    self.interval_selected, self.interval_samples,
                    self.interval_signal / n, self.last_s2_ema,
                    self.interval_wsum / n,
                );
            }
            if let Some(w) = self.stress_log.as_mut() {
                use std::io::Write;
                w.flush().ok();
            }
        }
        if self.config.twins.is_some() {
            let [gap, g, twin, n] = self.interval_twins;
            println!("twins step {} | gap {:.4} nats/window | g {:.4} | twin loss {:.4}",
                self.global_step, gap / n, g / n, twin / n);
            self.interval_twins = [0.0; 4];
        }
        self.interval_selected = 0;
        self.interval_samples = 0;
        self.interval_gated = 0;
        self.interval_signal = 0.0;
        self.interval_wsum = 0.0;
        use std::io::Write;
        std::io::stdout().flush().ok();
    }

    /// Compute and reset metrics for the current logging interval.
    fn emit_metrics(&mut self, epoch: usize) -> BrasaMetrics {
        let mean_loss = if self.accum_count > 0 {
            self.accum_loss / self.accum_count as f64
        } else {
            f64::NAN
        };
        let bpb = mean_loss / std::f64::consts::LN_2;

        let elapsed = self.interval_start.elapsed().as_secs_f64();
        let bytes_per_sec = if elapsed > 0.0 {
            self.interval_bytes as f64 / elapsed
        } else {
            0.0
        };

        let m = BrasaMetrics {
            step: self.global_step,
            epoch,
            loss: mean_loss,
            bpb,
            bytes_per_sec,
            lr: self.current_lr(),
            active_params: self.model.n_params(),
        };

        // Reset accumulators.
        self.accum_loss = 0.0;
        self.accum_count = 0;
        self.interval_bytes = 0;
        self.interval_start = Instant::now();

        m
    }

    /// Save the current step: the resumable format where it applies.
    fn checkpoint(&mut self, writer: &mut crate::resume::CheckpointWriter, data_len: usize, gpu: &mut GpuContext) -> Result<(), String> {
        if self.last_ckpt_step == self.global_step { return Ok(()); }
        if !self.resumable() {
            self.save_checkpoint()?;
            self.last_ckpt_step = self.global_step;
            return Ok(());
        }
        let t = Instant::now();
        writer.save(self.global_step, self.state_header(data_len), &self.model, gpu)?;
        self.last_ckpt_step = self.global_step;
        self.interval_start += t.elapsed();
        Ok(())
    }

    /// Save a checkpoint of model weights and optimizer state.
    ///
    /// Writes the safetensors file for model weights, plus a companion
    /// `.optstate` file with Adam m/v moments so training can resume
    /// without losing momentum.
    fn save_checkpoint(&self) -> Result<(), String> {
        // Arms with state that the resumable format does not hold.
        let dir = &self.config.ckpt_dir;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create checkpoint dir: {e}"))?;

        let path = dir.join(format!("brasa-step-{}.safetensors", self.global_step));

        // 1. Save model weights.
        let params = self.model.params();
        let mut writer = iara_ckpt::CheckpointWriter::new(&path);

        for p in &params {
            let data = p.weight().to_host_raw()
                .map_err(|e| format!("D2H failed for {}: {e}", p.name()))?;
            // A zero-element parameter stores 0 bytes (its 1-float device slot is padding).
            let stored = crate::resume::stored_len(p.weight().shape()) * 4;
            writer.write_tensor(
                p.name(),
                &data[..stored],
                &crate::resume::stored_shape(p.name(), p.weight().shape()),
                iara_ckpt::SfDType::F32,
            );
        }
        if let Some(t) = self.model.memory.as_ref().and_then(|m| m.tables.as_ref()) {
            let data = t.table.to_host_raw().map_err(|e| format!("D2H failed for the address tables: {e}"))?;
            writer.write_tensor(crate::memory::TABLE_NAME, &data, t.table.shape(), iara_ckpt::SfDType::F32);
            if self.config.memory.keys_checked {
                // u32 tags, stored bit for bit.
                let data = t.owner.to_host_raw().map_err(|e| format!("D2H failed for the row owners: {e}"))?;
                writer.write_tensor(crate::memory::OWNER_NAME, &data, t.owner.shape(), iara_ckpt::SfDType::F32);
            }
        }

        writer.finish()
            .map_err(|e| format!("checkpoint write failed: {e}"))?;

        // 2. Save optimizer state (Adam m and v moments).
        let opt_path = path.with_extension("optstate");
        // Contract: the file holds the moments that are on the device; a failed
        // read is an error, never moments silently replaced by zeros.
        let opt_params: Vec<iara_ckpt::OptimizerParam> = params
            .iter()
            .map(|p| {
                let m = p.m().to_host_f32().map_err(|e| format!("D2H failed for the m of {}: {e}", p.name()))?;
                let v = p.v().to_host_f32().map_err(|e| format!("D2H failed for the v of {}: {e}", p.name()))?;
                Ok(iara_ckpt::OptimizerParam {
                    name: p.name().to_string(),
                    step: self.global_step,
                    m,
                    v,
                })
            })
            .collect::<Result<_, String>>()?;
        iara_ckpt::save_optimizer_state(&opt_path, &opt_params)
            .map_err(|e| format!("optimizer state save failed: {e}"))?;

        println!("  checkpoint saved: {} + {}", path.display(), opt_path.display());
        Ok(())
    }

    /// Load model weights and optimizer state from a checkpoint.
    ///
    /// Loads the safetensors file for model weights, and the companion
    /// `.optstate` file for Adam m/v moments (if present). Old checkpoints
    /// without an `.optstate` file are supported: m/v stay zero-initialized
    /// (backward compatible).
    ///
    /// Returns the restored global step (0 if no optimizer state was found).
    ///
    /// Every check (dtype and size of each weight, names and lengths of the
    /// moments, see [`check_checkpoint_fit`]) runs on the host before the first
    /// copy to the device, so a refused file leaves the model untouched. Only a
    /// failing host-to-device copy in the middle can still leave the weights
    /// half-loaded; that error is returned and the trainer must not be used
    /// for training afterwards (reload or rebuild it).
    pub fn load_checkpoint(
        &mut self,
        path: &std::path::Path,
        gpu: &mut GpuContext,
    ) -> Result<u64, String> {
        self.ensure_gpu_init(gpu);

        let ckpt = iara_ckpt::SafetensorsFile::open(path)
            .map_err(|e| format!("cannot open checkpoint: {e}"))?;
        let opt_path = path.with_extension("optstate");
        let opt_states = if opt_path.exists() {
            Some(iara_ckpt::load_optimizer_state(&opt_path)
                .map_err(|e| format!("cannot load optimizer state {}: {e}", opt_path.display()))?)
        } else {
            None
        };

        // 1. All checks, before anything reaches the device.
        let shapes: Vec<(String, usize, usize)> = self.model.params().iter()
            .map(|p| (p.name().to_string(), crate::resume::stored_len(p.shape()), p.len())).collect();
        check_checkpoint_fit(&shapes, |name| {
            let info = ckpt.tensor_info(name).ok()?;
            Some((info.dtype == iara_ckpt::SfDType::F32, info.dtype.as_str().to_string(), ckpt.tensor_data(name).ok()?.len()))
        }, opt_states.as_deref())
        .map_err(|e| format!("{}: {e}", path.display()))?;

        // 2. Weights. Counted as a write first: fp16 copies of a generator made
        // from the old weights must be refreshed, even if the load fails half way.
        self.model.weights_changed();
        let mut loaded = 0usize;
        for p in self.model.params_mut() {
            let name = p.name().to_string();
            if let Ok(raw_bytes) = ckpt.tensor_data(&name) {
                let data: Vec<f32> = raw_bytes.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                if data.is_empty() { loaded += 1; continue; } // zero-element parameter
                unsafe {
                    gpu.copy_h2d(&data, GpuPtr(p.weight().ptr() as *mut c_void))
                        .map_err(|e| format!("H2D weight '{name}' (weights now half-loaded): {e}"))?;
                }
                loaded += 1;
            }
        }
        println!("  loaded {loaded} weight tensors from checkpoint");

        // 3. Optimizer state (names and lengths already checked).
        let mut restored_step = 0u64;
        match &opt_states {
            Some(states) if !states.is_empty() => {
                restored_step = states[0].step;
                for (os, p) in states.iter().zip(self.model.params_mut()) {
                    unsafe {
                        gpu.copy_h2d(&os.m, GpuPtr(p.m().ptr() as *mut c_void))
                            .map_err(|e| format!("H2D m '{}' (state now half-loaded): {e}", os.name))?;
                        gpu.copy_h2d(&os.v, GpuPtr(p.v().ptr() as *mut c_void))
                            .map_err(|e| format!("H2D v '{}' (state now half-loaded): {e}", os.name))?;
                    }
                }
                println!("  optimizer state loaded: {} params, resuming from step {}", states.len(), restored_step);
            }
            Some(_) => {}
            None => println!("  no optimizer state found (old checkpoint), m/v stay zero"),
        }

        self.global_step = restored_step;
        Ok(restored_step)
    }
}

/// Checks of [`BrasaTrainer::load_checkpoint`], all on the host before any copy.
///
/// `params`: (name, stored elements, device slot length) of the model's
/// parameters in order; the two lengths differ only for a zero-element
/// parameter (0 stored, a 1-float slot whose moments are still saved).
/// `tensor(name)`: `None` when the file has no such tensor (the parameter keeps
/// its value), else (is F32, dtype name, data bytes).
/// `moments`: the optimizer state file, when there is one.
///
/// Contracts: a weight in the file is F32 and exactly the parameter's size (a
/// larger one would be copied past its slot into the neighbours in the arena);
/// the moments list this model's parameters by name in order, and each `m` and
/// `v` has exactly the parameter's length (a different length is an error, never
/// a silent skip).
pub(crate) fn check_checkpoint_fit(
    params: &[(String, usize, usize)],
    tensor: impl Fn(&str) -> Option<(bool, String, usize)>,
    moments: Option<&[iara_ckpt::OptimizerParam]>,
) -> Result<(), String> {
    for (name, len, _) in params {
        if let Some((is_f32, dtype, bytes)) = tensor(name) {
            if !is_f32 || bytes != len * 4 {
                return Err(format!("'{name}': {bytes} bytes of {dtype} in the checkpoint, {len} F32 values expected"));
            }
        }
    }
    let Some(states) = moments else { return Ok(()) };
    if states.is_empty() { return Ok(()); }
    // Contract: moments go to the parameter of the same name, never by position alone.
    if states.len() != params.len() || states.iter().zip(params).any(|(os, p)| os.name != p.0) {
        return Err("the optimizer state does not list this model's parameters in order".into());
    }
    for (os, (name, _, len)) in states.iter().zip(params) {
        if os.m.len() != *len || os.v.len() != *len {
            return Err(format!("optimizer state of '{name}': m has {} and v {} values, the parameter {len}", os.m.len(), os.v.len()));
        }
    }
    Ok(())
}

impl Drop for BrasaTrainer {
    fn drop(&mut self) {
        if !self.batch_input_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.batch_input_dev.0); }
        }
        if !self.batch_target_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.batch_target_dev.0); }
        }
        for p in [self.stats_dev, self.mask_dev, self.val_dev, self.val2_dev, self.ref_dev] {
            if !p.is_null() {
                unsafe { iara_hip::ffi::hipFree(p.0); }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_bpb_conversion() {
        let m = BrasaMetrics {
            step: 100,
            epoch: 0,
            loss: std::f64::consts::LN_2 * 8.0, // 8 bpb
            bpb: 8.0,
            bytes_per_sec: 1_000_000.0,
            lr: 3e-4,
            active_params: 2_000_000,
        };
        assert!((m.bpb - 8.0).abs() < 0.001);
        assert!(m.log_line().contains("bpb 8.0000"));
    }

    #[test]
    fn metrics_bpb_formula() {
        // bits-per-byte = cross_entropy_loss / ln(2)
        let loss = 2.0 * std::f64::consts::LN_2;
        let bpb = loss / std::f64::consts::LN_2;
        assert!((bpb - 2.0).abs() < 1e-10);
    }

    /// The trainer's learning rate before the schedule option existed (reference copy).
    fn old_lr_at(lr: f32, lr_min: f32, warmup_steps: u64, total_steps: u64, step: u64) -> f32 {
        let step = step as f32;
        let warmup = warmup_steps as f32;
        if step < warmup {
            let t = step / warmup;
            lr_min + t * (lr - lr_min)
        } else {
            let decay_steps = if total_steps > warmup_steps { (total_steps - warmup_steps) as f32 } else { warmup * 100.0 };
            let t = ((step - warmup) / decay_steps).min(1.0);
            let cos_decay = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            lr_min + cos_decay * (lr - lr_min)
        }
    }

    #[test]
    fn cosine_is_bit_identical_to_the_old_schedule() {
        for &(lr, warm, total) in &[(1e-3f32, 10u64, 1000u64), (2.4e-3, 200, 253_864), (3e-4, 10, 5), (1e-3, 0, 0), (6e-4, 2000, 16_000)] {
            let lr_min = lr * 0.01;
            let last = total.max(warm) + 50;
            let mut steps: Vec<u64> = (0..last.min(20_000)).collect();
            steps.extend([216_000, 253_863, 253_864, 300_000]);
            for s in steps {
                assert_eq!(lr_value(LrSchedule::Cosine, lr, lr_min, warm, total, s).to_bits(), old_lr_at(lr, lr_min, warm, total, s).to_bits(), "step {s}");
            }
        }
    }

    #[test]
    fn wsd_values_at_the_boundaries() {
        let (lr, lr_min, warm) = (1e-3f32, 1e-5f32, 100u64);
        let plateau = LrSchedule::Wsd { decay_from: None, decay_steps: 0 };
        // Warm-up equals the cosine warm-up.
        for s in [0, 1, 50, 99] {
            assert_eq!(lr_value(plateau, lr, lr_min, warm, 1000, s).to_bits(), lr_value(LrSchedule::Cosine, lr, lr_min, warm, 1000, s).to_bits());
        }
        assert_eq!(lr_value(plateau, lr, lr_min, warm, 1000, 0), lr_min);
        // Plateau: exactly lr from the end of the warm-up, forever, whatever the horizon.
        for s in [100, 101, 999, 1000, 10_000_000] { assert_eq!(lr_value(plateau, lr, lr_min, warm, 1000, s), lr); }
        let d = LrSchedule::Wsd { decay_from: Some(1000), decay_steps: 200 };
        assert_eq!(lr_value(d, lr, lr_min, warm, 5, 999), lr, "plateau before the decay");
        assert_eq!(lr_value(d, lr, lr_min, warm, 5, 1000), lr, "decay starts at lr");
        let mid = lr_value(d, lr, lr_min, warm, 5, 1100);
        assert!((mid - (lr + lr_min) / 2.0).abs() < 1e-9, "{mid}");
        let last = lr_value(d, lr, lr_min, warm, 5, 1199);
        assert!((last - (lr_min + (lr - lr_min) / 200.0)).abs() < 1e-9, "{last}");
        assert_eq!(lr_value(d, lr, lr_min, warm, 5, 1200), lr_min);
        assert_eq!(lr_value(d, lr, lr_min, warm, 5, 99_999), lr_min);
        // Monotone non-increasing after the warm-up.
        let mut prev = f32::INFINITY;
        for s in 100..1300 { let v = lr_value(d, lr, lr_min, warm, 5, s); assert!(v <= prev); prev = v; }
        assert_eq!(d.decay_end(), Some(1200));
        assert_eq!(plateau.decay_end(), None);
        assert_eq!(LrSchedule::Cosine.decay_end(), None);
        // A branch of the same plateau: identical values up to its decay start.
        let branch = LrSchedule::Wsd { decay_from: Some(1100), decay_steps: 10 };
        for s in 0..1100 { assert_eq!(lr_value(branch, lr, lr_min, warm, 0, s).to_bits(), lr_value(plateau, lr, lr_min, warm, 0, s).to_bits()); }
    }

    #[test]
    fn which_resumes_are_accepted() {
        let plateau = LrSchedule::Wsd { decay_from: None, decay_steps: 0 };
        let branch = LrSchedule::Wsd { decay_from: Some(4000), decay_steps: 500 };
        let c = |f, sch, dec, step| check_schedule_resume(f, 1, 100, sch, dec, 100, step);
        // Old states have no schedule entry: they are cosine.
        assert_eq!(c(LrSchedule::Cosine, None, None, 7), Ok(None));
        assert!(c(plateau, None, None, 7).is_err(), "wsd cannot continue a cosine state");
        assert!(c(LrSchedule::Cosine, Some("wsd"), None, 7).is_err());
        assert_eq!(c(plateau, Some("wsd"), None, 3000), Ok(None));
        // A decay branch from a plateau checkpoint at or before its start.
        assert_eq!(c(branch, Some("wsd"), None, 4000), Ok(None));
        assert_eq!(c(branch, Some("wsd"), None, 3000), Ok(None));
        assert!(c(branch, Some("wsd"), None, 4001).is_err());
        // A state saved inside (or before) the decay continues with its own flags only.
        for step in [3500, 4000, 4001, 4100, 4499] {
            assert_eq!(c(branch, Some("wsd"), Some((4000, 500)), step), Ok(None), "step {step}");
        }
        let shifted = LrSchedule::Wsd { decay_from: Some(4100), decay_steps: 400 };
        let e = c(shifted, Some("wsd"), Some((4000, 500)), 4100).unwrap_err();
        assert!(e.contains("decay from step 4000 for 500 steps") && e.contains("decay from step 4100 for 400 steps"), "{e}");
        let e = c(plateau, Some("wsd"), Some((4000, 500)), 4100).unwrap_err();
        assert!(e.contains("decay from step 4000 for 500 steps") && e.contains("plateau"), "{e}");
        assert!(c(LrSchedule::Wsd { decay_from: Some(4000), decay_steps: 600 }, Some("wsd"), Some((4000, 500)), 4100).is_err());
        // Data: cosine never changes length; wsd may grow (one epoch), never shrink.
        assert!(check_schedule_resume(LrSchedule::Cosine, 1, 200, None, None, 100, 7).is_err());
        assert!(check_schedule_resume(plateau, 1, 200, Some("wsd"), None, 100, 7).unwrap().is_some());
        assert!(check_schedule_resume(plateau, 1, 50, Some("wsd"), None, 100, 7).is_err());
        assert!(check_schedule_resume(plateau, 2, 200, Some("wsd"), None, 100, 7).is_err());
    }

    /// Learning rate of every step of a whole run against the same run stopped at a step,
    /// its header written and parsed back as the state file does, checked and resumed with
    /// the same flags: bit-identical at every step, also when stopped inside the decay.
    #[test]
    fn a_resumed_run_has_the_rate_of_the_uninterrupted_run() {
        let (lr, lr_min, warm) = (3e-3f32, 3e-4f32, 50u64);
        let plateau = LrSchedule::Wsd { decay_from: None, decay_steps: 0 };
        let branch = LrSchedule::Wsd { decay_from: Some(4000), decay_steps: 500 };
        let end = branch.decay_end().unwrap();
        let whole: Vec<u32> = (0..end).map(|s| lr_value(branch, lr, lr_min, warm, 0, s).to_bits()).collect();
        // Saves of the plateau run (the branch then starts from them) and of the branch itself.
        let stops = [(plateau, 30u64), (plateau, 1000), (plateau, 4000), (branch, 3500), (branch, 4000),
                     (branch, 4001), (branch, 4137), (branch, 4250), (branch, 4499)];
        for (saved_with, stop) in stops {
            let mut h = crate::resume::Header::default();
            schedule_into_header(saved_with, &mut h);
            let h = crate::resume::Header::parse(&h.text());
            let note = check_schedule_resume(branch, 1, 100, h.get("schedule").ok(), saved_decay(&h).unwrap(), 100, stop);
            assert_eq!(note, Ok(None), "stop {stop}");
            let mut resumed: Vec<u32> = (0..stop).map(|s| lr_value(saved_with, lr, lr_min, warm, 0, s).to_bits()).collect();
            resumed.extend((stop..branch.decay_end().unwrap()).map(|s| lr_value(branch, lr, lr_min, warm, 0, s).to_bits()));
            assert_eq!(resumed.len(), whole.len());
            for (s, (a, b)) in resumed.iter().zip(&whole).enumerate() { assert_eq!(a, b, "stop {stop}, step {s}"); }
            // A shifted decay (what the old code accepted inside the decay) is refused.
            if stop > 4000 {
                let shifted = LrSchedule::Wsd { decay_from: Some(stop), decay_steps: end - stop };
                assert!(check_schedule_resume(shifted, 1, 100, h.get("schedule").ok(), saved_decay(&h).unwrap(), 100, stop).is_err());
            }
        }
        // Cosine states keep writing no schedule keys (old states are cosine).
        let mut h = crate::resume::Header::default();
        schedule_into_header(LrSchedule::Cosine, &mut h);
        assert!(h.0.is_empty());
        assert_eq!(saved_decay(&h), Ok(None));
    }

    #[test]
    fn tiny_config_valid() {
        let cfg = BrasaTrainConfig::tiny_test("/dev/null");
        assert_eq!(cfg.batch_size, 4);
        assert_eq!(cfg.epochs, 1);
        assert!(cfg.tokens_per_step() > 0);
    }

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn lr_warmup() {
        let cfg = BrasaTrainConfig::tiny_test("/dev/null");
        let mut trainer = BrasaTrainer::new(cfg);

        // At step 0: lr = lr_min
        let lr0 = trainer.current_lr();
        assert!((lr0 - 1e-5).abs() < 1e-6, "lr at step 0 should be lr_min, got {lr0}");

        // At step = warmup: lr ≈ lr_max
        trainer.global_step = 10;
        let lr_peak = trainer.current_lr();
        assert!((lr_peak - 3e-4).abs() < 1e-5, "lr at warmup end should be lr_max, got {lr_peak}");
    }

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn lr_cosine_decay() {
        let cfg = BrasaTrainConfig::tiny_test("/dev/null");
        let mut trainer = BrasaTrainer::new(cfg);

        // Well past warmup: lr should be between lr_min and lr_max.
        trainer.global_step = 500;
        let lr = trainer.current_lr();
        assert!(lr >= 1e-5, "lr should be >= lr_min");
        assert!(lr <= 3e-4, "lr should be <= lr_max");
    }

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn model_summary_prints() {
        let cfg = BrasaTrainConfig::tiny_test("/dev/null");
        let trainer = BrasaTrainer::new(cfg);
        let summary = trainer.model().summary();
        assert!(summary.contains("BRASA F0"));
    }
    #[test]
    fn checkpoint_fit_is_checked_before_any_copy() {
        let params = vec![("a".to_string(), 4usize, 4usize), ("b".to_string(), 2, 2)];
        let os = |name: &str, m: usize, v: usize| iara_ckpt::OptimizerParam { name: name.into(), step: 9, m: vec![0.0; m], v: vec![0.0; v] };
        let file_ok = |n: &str| Some((true, "F32".to_string(), if n == "a" { 16 } else { 8 }));
        assert_eq!(check_checkpoint_fit(&params, file_ok, None), Ok(()));
        assert_eq!(check_checkpoint_fit(&params, |_| None, None), Ok(()), "absent tensors keep their values");
        // Weights: wrong size or dtype.
        assert!(check_checkpoint_fit(&params, |n: &str| Some((true, "F32".into(), if n == "a" { 20 } else { 8 })), None).is_err());
        assert!(check_checkpoint_fit(&params, |_: &str| Some((false, "F16".into(), 8)), None).is_err());
        // Moments: right ones pass; the same names with another length are an error (no silent skip).
        let good = [os("a", 4, 4), os("b", 2, 2)];
        assert_eq!(check_checkpoint_fit(&params, file_ok, Some(&good)), Ok(()));
        for bad in [[os("a", 4, 4), os("b", 3, 2)], [os("a", 4, 5), os("b", 2, 2)], [os("a", 0, 0), os("b", 2, 2)]] {
            let e = check_checkpoint_fit(&params, file_ok, Some(&bad)).unwrap_err();
            assert!(e.contains("optimizer state of"), "{e}");
        }
        assert!(check_checkpoint_fit(&params, file_ok, Some(&[os("b", 2, 2), os("a", 4, 4)])).is_err(), "order");
        assert!(check_checkpoint_fit(&params, file_ok, Some(&[os("a", 4, 4)])).is_err(), "count");
        assert_eq!(check_checkpoint_fit(&params, file_ok, Some(&[])), Ok(()), "empty file = no moments");
        // A zero-element parameter: 0 bytes stored, moments of its 1-float slot.
        let zp = vec![("z".to_string(), 0usize, 1usize)];
        assert_eq!(check_checkpoint_fit(&zp, |_: &str| Some((true, "F32".into(), 0)), Some(&[os("z", 1, 1)])), Ok(()));
        assert!(check_checkpoint_fit(&zp, |_: &str| Some((true, "F32".into(), 4)), None).is_err());
    }

}

/// Windows far inside large files, on the real device.
#[cfg(all(test, feature = "gpu-tests"))]
mod large_file_tests {
    use super::*;
    use std::io::{Seek, SeekFrom, Write};

    /// A sparse file of 17.5 GB with known text at a few places: the segment
    /// loader must put the right bytes on the device and the model must give them
    /// the loss it gives the same bytes at the start of a small file.
    #[test]
    fn windows_past_4_and_16_gb() {
        let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
        let (b, stride) = (2usize, 1025usize);
        let text = std::fs::read(std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more")).expect("corpus");
        let dir = std::env::var("IARA_TEST_DIR").expect("set IARA_TEST_DIR to a folder with sparse-file support");
        let path = std::path::Path::new(&dir).join("iara_sparse.bin");
        let mut f = std::fs::File::create(&path).unwrap();
        f.set_len(17_500_000_000).unwrap();
        let total = 17_500_000_000usize / stride;
        // Window numbers around 2^31 and 2^32 bytes, beyond 16 GB, and the last ones.
        let places: Vec<usize> = [0usize, 1 << 31, 1 << 32, 16 << 30].iter().map(|x| x / stride).chain([total - b]).collect();
        for (i, w) in places.iter().enumerate() {
            f.seek(SeekFrom::Start((w * stride) as u64)).unwrap();
            f.write_all(&text[i * 4 * stride..(i * 4 + b) * stride]).unwrap();
        }
        f.sync_all().unwrap();
        let data = ByteDataset::open(&path).unwrap();
        assert_eq!(data.num_samples(stride - 1), total);
        let mut model = BrasaModel::new(BrasaConfig::tiny());
        model.init_weights(1, &mut gpu);
        model.init_rope_cache(10000.0, &mut gpu);
        model.init_adam(&mut gpu);
        let seq = model.config.max_seq_len;
        model.ensure_batch(b, seq, 1, &mut gpu);
        let mut loss = |input: GpuPtr, sample0: usize, gpu: &mut GpuContext| {
            model.begin_window(&[StepCtl { lr: 0.0, clip: 1.0, sample0, ..Default::default() }], None, None, gpu);
            let target = GpuPtr((input.0 as usize + 1) as *mut c_void);
            model.forward_batch(&BatchInput { input, target, stride, batch: b, seq_len: seq }, &crate::batched::StressArgs::OFF, gpu);
            model.sample_losses(b)
        };
        let small = gpu.alloc_bytes(b * stride).unwrap();
        let mut corpus = Corpus::new(&data, stride, 64 * b, &mut gpu).unwrap();
        for (i, &w) in places.iter().enumerate() {
            let want = &text[i * 4 * stride..(i * 4 + b) * stride];
            let base = corpus.ensure(w, b, &mut gpu).unwrap();
            let mut got = vec![0.0f32; b * stride / 4];
            let at = GpuPtr((corpus.dev.0 as usize + (w - base) * stride) as *mut c_void);
            unsafe { gpu.copy_d2h(at, &mut got).unwrap(); }
            let got: Vec<u8> = got.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert!(got[..] == want[..got.len()], "wrong bytes at window {w}");
            unsafe { gpu.copy_h2d_bytes(want, small).unwrap(); }
            let (big, reference) = (loss(corpus.dev, w - base, &mut gpu), loss(small, 0, &mut gpu));
            println!("window {w} (byte {}): loss sums {big:?}", w * stride);
            assert_eq!(big, reference, "window {w}");
        }
        drop(corpus);
        // The file stays sparse (a few blocks on disk); it is emptied here.
        std::fs::File::create(&path).unwrap();
    }

}
