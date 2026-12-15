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

use crate::config::BrasaConfig;
use crate::data::{ByteDataset, ByteLoader};
use crate::model::BrasaModel;

// ── Training config ──────────────────────────────────────────────────────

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
    /// Weight decay for AdamW.
    pub weight_decay: f32,
    /// Log metrics every N steps.
    pub log_every: usize,
    /// Save checkpoint every N steps (0 = only at end).
    pub ckpt_every: usize,
    /// Checkpoint output directory.
    pub ckpt_dir: PathBuf,
    /// Maximum gradient norm for clipping.
    pub max_grad_norm: f32,
    /// Gradient accumulation steps.
    pub grad_accum_steps: usize,
    /// Print per-step GPU profiling for first 10 steps.
    pub profile: bool,
}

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
            weight_decay: 0.01,
            log_every: 10,
            ckpt_every: 0,
            ckpt_dir: PathBuf::from("/media/llm-data/models/brasa-ckpt"),
            max_grad_norm: 1.0,
            grad_accum_steps: 1,
            profile: false,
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
}

impl BrasaTrainer {
    /// Create a new trainer from configuration.
    pub fn new(config: BrasaTrainConfig) -> Self {
        let model = BrasaModel::new(config.model.clone());

        println!("BRASA trainer initialized:");
        println!("  {}", model.summary());
        println!("  data: {}", config.data_path.display());
        println!("  batch_size={}, seq_len={}, epochs={}",
            config.batch_size, config.model.max_seq_len, config.epochs);
        println!("  tokens_per_step={}", config.tokens_per_step());

        Self {
            config,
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
        println!("  initializing weights (Kaiming uniform, seed=42)...");
        self.model.init_weights(42, gpu);
        println!("  initializing RoPE cache...");
        self.model.init_rope_cache(10000.0, gpu);
        println!("  initializing Adam optimizer state...");
        self.model.init_adam(gpu);
        gpu.synchronize().expect("GPU sync after init");
        self.gpu_initialized = true;
    }

    /// Compute the learning rate for the current step (warmup + cosine).
    fn current_lr(&self) -> f32 {
        let step = self.global_step as f32;
        let warmup = self.config.warmup_steps as f32;

        if step < warmup {
            // Linear warmup.
            let t = step / warmup;
            self.config.lr_min + t * (self.config.lr - self.config.lr_min)
        } else {
            // Cosine decay over the remaining steps after warmup.
            // total_steps is set at the start of train() from the actual
            // dataset size. Fall back to warmup * 100 if not yet known.
            let decay_steps = if self.total_steps > self.config.warmup_steps {
                (self.total_steps - self.config.warmup_steps) as f32
            } else {
                warmup * 100.0
            };
            let t = ((step - warmup) / decay_steps).min(1.0);
            let cos_decay = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            self.config.lr_min + cos_decay * (self.config.lr - self.config.lr_min)
        }
    }

    /// Run the full training loop.
    ///
    /// Opens the data file, iterates through epochs, and trains the model.
    /// Returns the final metrics.
    pub fn train(&mut self, gpu: &mut GpuContext) -> Result<BrasaMetrics, String> {
        self.ensure_gpu_init(gpu);

        let dataset = ByteDataset::open(&self.config.data_path)
            .map_err(|e| format!("cannot open data: {e}"))?;

        println!("  dataset: {} bytes ({:.1} MB)",
            dataset.len(), dataset.len() as f64 / 1e6);

        let n_params = self.model.n_params();
        let seq_len = self.config.model.max_seq_len;

        // Compute total training steps for cosine decay horizon.
        {
            let probe_loader = ByteLoader::new(&dataset, self.config.batch_size, seq_len);
            let steps_per_epoch = probe_loader.batches_per_epoch() as u64;
            self.total_steps = steps_per_epoch * self.config.epochs as u64;
            println!("  total_steps={} (cosine decay horizon)", self.total_steps);
        }
        let mut last_metrics = BrasaMetrics {
            step: 0,
            epoch: 0,
            loss: f64::NAN,
            bpb: f64::NAN,
            bytes_per_sec: 0.0,
            lr: self.config.lr,
            active_params: n_params,
        };

        self.interval_start = Instant::now();

        for epoch in 0..self.config.epochs {
            let mut loader = ByteLoader::new(&dataset, self.config.batch_size, seq_len);

            println!("epoch {}/{}: {} batches",
                epoch + 1, self.config.epochs, loader.batches_per_epoch());

            while let Some(batch) = loader.next_batch() {
                let bytes_in_batch = batch.batch_size * batch.seq_len;
                let profiling = self.config.profile && self.global_step < 10;

                // ── 1. Zero gradients ───────────────────────────────
                let t0 = Instant::now();
                self.model.zero_grad(gpu);
                if profiling { gpu.synchronize().ok(); }
                let t_zero_grad = t0.elapsed();

                // ── 2. Forward + loss on GPU ────────────────────────
                let t1 = Instant::now();
                let total_bytes = batch.batch_size * batch.seq_len;
                if total_bytes > self.batch_buf_cap {
                    if !self.batch_input_dev.is_null() {
                        unsafe {
                            iara_hip::ffi::hipFree(self.batch_input_dev.0);
                            iara_hip::ffi::hipFree(self.batch_target_dev.0);
                        }
                    }
                    self.batch_input_dev = gpu.alloc_bytes(total_bytes)
                        .expect("alloc batch input bytes");
                    self.batch_target_dev = gpu.alloc_bytes(total_bytes)
                        .expect("alloc batch target bytes");
                    self.batch_buf_cap = total_bytes;
                }
                unsafe {
                    gpu.copy_h2d_bytes(&batch.input[..total_bytes], self.batch_input_dev)
                        .expect("H2D batch input");
                    gpu.copy_h2d_bytes(&batch.target[..total_bytes], self.batch_target_dev)
                        .expect("H2D batch target");
                }
                if profiling { gpu.synchronize().ok(); }
                let t_h2d = t1.elapsed();

                let loss_accum_dev = self.model.loss_accum_dev(gpu);
                unsafe {
                    gpu.fill_f32(loss_accum_dev, 0.0, 1)
                        .expect("zero loss accumulator");
                }

                let t2 = Instant::now();
                let mut t_fwd_total = std::time::Duration::ZERO;
                let mut t_bwd_total = std::time::Duration::ZERO;

                for s in 0..batch.batch_size {
                    let offset = s * batch.seq_len;
                    let in_ptr = GpuPtr((self.batch_input_dev.0 as usize + offset) as *mut c_void);
                    let tgt_ptr = GpuPtr((self.batch_target_dev.0 as usize + offset) as *mut c_void);

                    let tf = Instant::now();
                    self.model.forward_loss_gpu_dev_accum(
                        in_ptr, tgt_ptr, batch.seq_len, loss_accum_dev, gpu,
                    );
                    if profiling { gpu.synchronize().ok(); }
                    t_fwd_total += tf.elapsed();

                    let tb = Instant::now();
                    self.model.backward_gpu(gpu);
                    if profiling { gpu.synchronize().ok(); }
                    t_bwd_total += tb.elapsed();
                }
                let t_fwd_bwd = t2.elapsed();

                // Single D2H for the entire batch loss.
                let mut batch_loss_buf = [0.0f32; 1];
                unsafe {
                    gpu.copy_d2h(loss_accum_dev, &mut batch_loss_buf)
                        .expect("D2H batch loss");
                }
                let mean_loss = batch_loss_buf[0] as f64 / batch.batch_size as f64;

                // ── 3b. Scale gradients by 1/batch_size ────────────
                let t3 = Instant::now();
                if batch.batch_size > 1 {
                    let scale = 1.0 / batch.batch_size as f32;
                    for p in self.model.params_mut() {
                        let n = p.len();
                        let g_ptr = GpuPtr(p.grad().ptr() as *mut c_void);
                        unsafe {
                            gpu.scale_f32(g_ptr, g_ptr, scale, n)
                                .expect("scale gradients by 1/batch_size");
                        }
                    }
                }
                if profiling { gpu.synchronize().ok(); }
                let t_grad_scale = t3.elapsed();

                // ── 4. AdamW optimizer step ──────────────────────────
                let t4 = Instant::now();
                let lr = self.current_lr();
                self.model.adam_step(
                    lr, 0.9, 0.999, 1e-8, self.config.weight_decay, gpu,
                );
                if profiling { gpu.synchronize().ok(); }
                let t_adam = t4.elapsed();

                if profiling {
                    let t_total = t0.elapsed();
                    eprintln!("[profile step {}] total={:.1}ms | zero_grad={:.1}ms h2d={:.1}ms fwd={:.1}ms bwd={:.1}ms grad_scale={:.1}ms adam={:.1}ms | fwd/sample={:.1}ms bwd/sample={:.1}ms",
                        self.global_step,
                        t_total.as_secs_f64() * 1000.0,
                        t_zero_grad.as_secs_f64() * 1000.0,
                        t_h2d.as_secs_f64() * 1000.0,
                        t_fwd_total.as_secs_f64() * 1000.0,
                        t_bwd_total.as_secs_f64() * 1000.0,
                        t_grad_scale.as_secs_f64() * 1000.0,
                        t_adam.as_secs_f64() * 1000.0,
                        t_fwd_total.as_secs_f64() * 1000.0 / batch.batch_size as f64,
                        t_bwd_total.as_secs_f64() * 1000.0 / batch.batch_size as f64,
                    );
                }

                // Accumulate metrics.
                self.accum_loss += mean_loss;
                self.accum_count += 1;
                self.interval_bytes += bytes_in_batch;

                self.global_step += 1;

                // Logging.
                if self.config.log_every > 0
                    && self.global_step % self.config.log_every as u64 == 0
                {
                    last_metrics = self.emit_metrics(epoch);
                    println!("{}", last_metrics.log_line());
                    use std::io::Write;
                    std::io::stdout().flush().ok();
                }

                // Checkpoint.
                if self.config.ckpt_every > 0
                    && self.global_step % self.config.ckpt_every as u64 == 0
                {
                    self.save_checkpoint()?;
                }
            }
        }

        // Final checkpoint.
        if self.config.ckpt_every > 0 {
            self.save_checkpoint()?;
        }

        // Final metrics.
        if self.accum_count > 0 {
            last_metrics = self.emit_metrics(self.config.epochs.saturating_sub(1));
        }

        println!("\ntraining complete: {} steps", self.global_step);
        println!("final: {}", last_metrics.log_line());

        Ok(last_metrics)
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

    /// Save a checkpoint of model weights and optimizer state.
    ///
    /// Writes the safetensors file for model weights, plus a companion
    /// `.optstate` file with Adam m/v moments so training can resume
    /// without losing momentum.
    fn save_checkpoint(&self) -> Result<(), String> {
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
            writer.write_tensor(
                p.name(),
                &data,
                p.weight().shape(),
                iara_ckpt::SfDType::F32,
            );
        }

        writer.finish()
            .map_err(|e| format!("checkpoint write failed: {e}"))?;

        // 2. Save optimizer state (Adam m and v moments).
        let opt_path = path.with_extension("optstate");
        let opt_params: Vec<iara_ckpt::OptimizerParam> = params
            .iter()
            .map(|p| {
                let m = p.m().to_host_f32().unwrap_or_else(|_| vec![0.0; p.len()]);
                let v = p.v().to_host_f32().unwrap_or_else(|_| vec![0.0; p.len()]);
                iara_ckpt::OptimizerParam {
                    name: p.name().to_string(),
                    step: self.global_step,
                    m,
                    v,
                }
            })
            .collect();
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
    pub fn load_checkpoint(
        &mut self,
        path: &std::path::Path,
        gpu: &mut GpuContext,
    ) -> Result<u64, String> {
        self.ensure_gpu_init(gpu);

        let ckpt = iara_ckpt::SafetensorsFile::open(path)
            .map_err(|e| format!("cannot open checkpoint: {e}"))?;

        // 1. Load model weights.
        let mut loaded = 0usize;
        for p in self.model.params_mut() {
            let name = p.name().to_string();
            if let Ok(raw_bytes) = ckpt.tensor_data(&name) {
                let n_floats = raw_bytes.len() / 4;
                let data: Vec<f32> = (0..n_floats)
                    .map(|i| {
                        let b = [
                            raw_bytes[i * 4],
                            raw_bytes[i * 4 + 1],
                            raw_bytes[i * 4 + 2],
                            raw_bytes[i * 4 + 3],
                        ];
                        f32::from_le_bytes(b)
                    })
                    .collect();
                unsafe {
                    gpu.copy_h2d(
                        &data,
                        GpuPtr(p.weight().ptr() as *mut c_void),
                    )
                    .map_err(|e| format!("H2D weight '{}': {e}", name))?;
                }
                loaded += 1;
            }
        }
        println!("  loaded {loaded} weight tensors from checkpoint");

        // 2. Load optimizer state if the companion file exists.
        let opt_path = path.with_extension("optstate");
        let mut restored_step = 0u64;
        if opt_path.exists() {
            let opt_states = iara_ckpt::load_optimizer_state(&opt_path)
                .map_err(|e| format!("cannot load optimizer state: {e}"))?;
            if !opt_states.is_empty() {
                restored_step = opt_states[0].step;
                let params = self.model.params_mut();
                for (os, p) in opt_states.iter().zip(params.into_iter()) {
                    if os.m.len() == p.len() {
                        unsafe {
                            gpu.copy_h2d(
                                &os.m,
                                GpuPtr(p.m().ptr() as *mut c_void),
                            )
                            .map_err(|e| format!("H2D m '{}': {e}", os.name))?;
                        }
                    }
                    if os.v.len() == p.len() {
                        unsafe {
                            gpu.copy_h2d(
                                &os.v,
                                GpuPtr(p.v().ptr() as *mut c_void),
                            )
                            .map_err(|e| format!("H2D v '{}': {e}", os.name))?;
                        }
                    }
                }
                println!(
                    "  optimizer state loaded: {} params, resuming from step {}",
                    opt_states.len(),
                    restored_step,
                );
            }
        } else {
            println!("  no optimizer state found (old checkpoint), m/v stay zero");
        }

        self.global_step = restored_step;
        Ok(restored_step)
    }
}

impl Drop for BrasaTrainer {
    fn drop(&mut self) {
        if !self.batch_input_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.batch_input_dev.0); }
        }
        if !self.batch_target_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.batch_target_dev.0); }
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

    #[test]
    fn tiny_config_valid() {
        let cfg = BrasaTrainConfig::tiny_test("/dev/null");
        assert_eq!(cfg.batch_size, 4);
        assert_eq!(cfg.epochs, 1);
        assert!(cfg.tokens_per_step() > 0);
    }

    #[test]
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
    fn model_summary_prints() {
        let cfg = BrasaTrainConfig::tiny_test("/dev/null");
        let trainer = BrasaTrainer::new(cfg);
        let summary = trainer.model().summary();
        assert!(summary.contains("BRASA F0"));
    }
}
