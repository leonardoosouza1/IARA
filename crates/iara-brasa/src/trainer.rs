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

            while let Some(batch) = loader.next() {
                let bytes_in_batch = batch.batch_size * batch.seq_len;

                // ── 1. Zero gradients ───────────────────────────────
                self.model.zero_grad(gpu);

                // ── 2. Forward + loss on GPU ────────────────────────
                // Upload full batch bytes to GPU once, then process each sample
                // from GPU memory — eliminates per-sample H2D round-trips.
                let total_bytes = batch.batch_size * batch.seq_len;
                let input_dev = gpu.alloc_bytes(total_bytes)
                    .expect("alloc batch input bytes");
                let target_dev = gpu.alloc_bytes(total_bytes)
                    .expect("alloc batch target bytes");
                unsafe {
                    gpu.copy_h2d_bytes(&batch.input[..total_bytes], input_dev)
                        .expect("H2D batch input");
                    gpu.copy_h2d_bytes(&batch.target[..total_bytes], target_dev)
                        .expect("H2D batch target");
                }

                let mut batch_loss = 0.0;
                for s in 0..batch.batch_size {
                    let offset = s * batch.seq_len;
                    let in_ptr = GpuPtr((input_dev.0 as usize + offset) as *mut c_void);
                    let tgt_ptr = GpuPtr((target_dev.0 as usize + offset) as *mut c_void);
                    let loss = self.model.forward_loss_gpu_dev(
                        in_ptr, tgt_ptr, batch.seq_len, gpu,
                    );
                    batch_loss += loss;

                    // ── 3. Backward ─────────────────────────────────
                    self.model.backward_gpu(gpu);
                }
                let mean_loss = batch_loss / batch.batch_size as f64;

                // Free batch device buffers.
                unsafe {
                    iara_hip::ffi::hipFree(input_dev.0);
                    iara_hip::ffi::hipFree(target_dev.0);
                }

                // ── 3b. Scale gradients by 1/batch_size ────────────
                // The backward pass accumulates gradients across samples
                // but does not divide, so effective LR would scale with
                // batch_size without this normalization.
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

                // ── 4. AdamW optimizer step ──────────────────────────
                let lr = self.current_lr();
                self.model.adam_step(
                    lr, 0.9, 0.999, 1e-8, self.config.weight_decay, gpu,
                );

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

    /// Save a checkpoint of the model weights.
    fn save_checkpoint(&self) -> Result<(), String> {
        let dir = &self.config.ckpt_dir;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create checkpoint dir: {e}"))?;

        let path = dir.join(format!("brasa-step-{}.safetensors", self.global_step));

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

        println!("  checkpoint saved: {}", path.display());
        Ok(())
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
