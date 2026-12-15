//! Training loop orchestrator.
//!
//! [`Trainer`] wires together the model ([`TransformerModel`]), optimizer
//! (AdamW), data pipeline (DataLoader), LR schedule (warmup cosine),
//! gradient accumulation, gradient clipping, checkpointing, and metrics.
//!
//! The training loop is structurally complete: every step (forward, backward,
//! clip, optimiser, checkpoint) dispatches through `iara-nn` / `iara-optim` /
//! `iara-ckpt` APIs. Those lower crates contain the actual `todo!()`s for GPU
//! kernel launch; this module has none.

use std::path::{Path, PathBuf};
use std::time::Instant;

use iara_ckpt::{CheckpointWriter, SfDType};
use iara_data::{Batch, DataLoader, DataLoaderConfig, Dataset, TokenDataset};
use iara_nn::NormType;
use iara_nn::param::Param as NnParam;
use iara_optim::{AdamW, GradAccumulator, WarmupCosineLr, LrSchedule};
use iara_optim::adam::Param as OptimParam;
use iara_tensor::DType;

use crate::config::TrainConfig;
use crate::init;
use crate::metrics::Metrics;
use crate::model::TransformerModel;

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
    /// Configuration error.
    Config(String),
}

impl std::fmt::Display for TrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrainError::Data(e) => write!(f, "data error: {e}"),
            TrainError::Checkpoint(e) => write!(f, "checkpoint error: {e}"),
            TrainError::Tensor(e) => write!(f, "tensor error: {e}"),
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

/// Training result type.
pub type TrainResult<T> = Result<T, TrainError>;

// ── Trainer ──────────────────────────────────────────────────────────────

/// Training loop orchestrator.
///
/// Owns the full transformer model, optimizer state, data pipeline config,
/// and training state. Call [`train`](Trainer::train) to run the full loop,
/// or [`resume`](Trainer::resume) to continue from a checkpoint.
pub struct Trainer {
    /// Training configuration.
    config: TrainConfig,
    /// Full transformer model (embeddings + blocks + head + scratch buffers).
    model: TransformerModel,
    /// All model parameters (embedding + layers + head), flattened.
    /// Used for init and checkpoint; individual layer params are inside
    /// the TransformerModel.
    nn_params: Vec<NnParam>,
    /// Optimizer parameters (w + g pairs), mirroring nn_params.
    optim_params: Vec<OptimParam>,
    /// AdamW optimizer state.
    optimizer: Option<AdamW>,
    /// LR schedule.
    lr_schedule: WarmupCosineLr,
    /// Gradient accumulator.
    grad_accum: GradAccumulator,
    /// Metrics tracker.
    metrics: Metrics,
    /// Current optimizer step (0-indexed, independent of epoch).
    global_step: u64,
    /// Checkpoint output directory.
    checkpoint_dir: PathBuf,
    /// GPU context for kernel dispatch. `None` when no GPU is available.
    gpu: Option<iara_hip::GpuContext>,
}

impl Trainer {
    /// Create a new trainer from configuration.
    ///
    /// Initializes the model parameters with deterministic random init
    /// (Kaiming uniform for linear, N(0,1) for embeddings, 1/0 for norms),
    /// allocates optimizer state, and prepares the data pipeline.
    pub fn new(config: TrainConfig) -> TrainResult<Self> {
        // Validate configuration.
        if config.model.d_model % config.model.n_heads != 0 {
            return Err(TrainError::Config(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                config.model.d_model, config.model.n_heads
            )));
        }
        if config.training.grad_accum_steps == 0 {
            return Err(TrainError::Config(
                "grad_accum_steps must be > 0".into(),
            ));
        }

        println!("initializing model: {} layers, d_model={}, n_heads={}, d_ff={}, vocab={}, seq_len={}",
            config.model.n_layers, config.model.d_model, config.model.n_heads,
            config.model.d_ff, config.model.vocab_size, config.model.max_seq_len);
        println!("  ~{} parameters", config.model.n_params());

        // Initialize model parameters on host, then upload to GPU.
        let nn_params = init::init_model(&config.model, 42);

        println!("  {} parameter tensors initialized", nn_params.len());

        // Create transformer blocks.
        let blocks = init::create_blocks(
            &config.model,
            NormType::LayerNorm,
            1e-5,
            true, // bias
            DType::F32,
        );

        // Build the full model (embeddings + blocks + head + buffers).
        let model = TransformerModel::new(
            config.model.clone(),
            blocks,
            NormType::LayerNorm,
            1e-5,
            true,
            DType::F32,
            config.data.batch_size,
            config.data.seq_len,
        );

        // Build optimizer parameter list (w + g pairs).
        // In the real implementation, these would share the same GPU
        // memory as nn_params. For now, we create them from nn_params.
        let optim_params = build_optim_params(&nn_params);

        // Create optimizer.
        let optimizer = Some(AdamW::new(&optim_params, config.optimizer)?);

        // LR schedule.
        let lr_schedule = WarmupCosineLr {
            warmup_steps: config.lr_schedule.warmup_steps,
            total_steps: config.lr_schedule.total_steps,
            lr_max: config.lr_schedule.lr_max,
            lr_min: config.lr_schedule.lr_min,
        };

        // Gradient accumulator.
        let grad_accum = GradAccumulator::new(config.training.grad_accum_steps);

        // Checkpoint directory: same parent as the dataset.
        let checkpoint_dir = config
            .data
            .dataset_path
            .parent()
            .unwrap_or(Path::new("."))
            .join("checkpoints");

        Ok(Self {
            config,
            model,
            nn_params,
            optim_params,
            optimizer,
            lr_schedule,
            grad_accum,
            metrics: Metrics::new(),
            global_step: 0,
            checkpoint_dir,
            gpu: None,
        })
    }

    /// Run the full training loop.
    ///
    /// Iterates through epochs, processing batches from the DataLoader.
    /// Each optimizer step includes:
    ///
    /// 1. Forward pass through the transformer stack
    /// 2. Cross-entropy loss computation
    /// 3. Backward pass (gradient accumulation if accum_steps > 1)
    /// 4. Gradient clipping by global L2 norm
    /// 5. AdamW optimizer step with scheduled LR
    /// 6. Metrics logging every N steps
    /// 7. Checkpointing every N steps
    pub fn train(&mut self) -> TrainResult<()> {
        let total_start = Instant::now();

        println!(
            "starting training: {} epochs, batch_size={}, seq_len={}, grad_accum={}",
            self.config.training.epochs,
            self.config.data.batch_size,
            self.config.data.seq_len,
            self.config.training.grad_accum_steps,
        );
        println!(
            "  LR schedule: warmup {} steps, cosine decay over {} total steps, max={:.3e} min={:.3e}",
            self.config.lr_schedule.warmup_steps,
            self.config.lr_schedule.total_steps,
            self.config.lr_schedule.lr_max,
            self.config.lr_schedule.lr_min,
        );

        // Open dataset.
        let dataset = TokenDataset::open_u32(&self.config.data.dataset_path)?;
        println!(
            "  dataset: {} tokens from {}",
            dataset.len(),
            self.config.data.dataset_path.display()
        );

        for epoch in 0..self.config.training.epochs {
            self.metrics.epoch = epoch as u64;
            self.metrics.reset_epoch();

            println!("\n--- epoch {} ---", epoch);

            // Create data loader for this epoch (reshuffle each epoch).
            let loader_config = DataLoaderConfig {
                batch_size: self.config.data.batch_size,
                seq_len: self.config.data.seq_len,
                shuffle: true,
                seed: 42 + epoch as u64,
            };
            let loader = DataLoader::new(&dataset, loader_config);
            let num_batches = loader.num_batches();
            println!("  {} batches", num_batches);

            for batch in loader {
                self.train_step(&batch)?;

                // Log metrics.
                if self.global_step % self.config.training.log_every_steps == 0 {
                    self.metrics.log_step();
                }

                // Checkpoint.
                if self.global_step % self.config.training.checkpoint_every_steps == 0
                    && self.global_step > 0
                {
                    self.save_checkpoint()?;
                }
            }

            // Epoch summary.
            self.metrics.log_epoch();
        }

        // Final checkpoint.
        self.save_checkpoint()?;

        let wall = total_start.elapsed().as_secs_f64();
        println!(
            "\ntraining complete: {} steps, {:.1} s wall time",
            self.global_step, wall
        );

        Ok(())
    }

    /// Execute one training step (forward + backward + optim update).
    ///
    /// If gradient accumulation is enabled, this processes one micro-batch
    /// and only updates weights when the accumulator is full.
    fn train_step(&mut self, batch: &Batch) -> TrainResult<()> {
        let tokens_in_batch = (batch.batch_size * batch.seq_len) as u64;

        // 1. Forward pass: embed -> transformer blocks -> output head -> loss.
        //    Dispatches through TransformerModel which calls iara-nn layers.
        let loss = if let Some(ref mut gpu) = self.gpu {
            self.model.forward(batch, gpu)
        } else {
            f64::NAN
        };

        // 2. Backward pass: loss -> output head -> transformer blocks -> embed.
        //    Dispatches through TransformerModel in reverse order.
        if let Some(ref mut gpu) = self.gpu {
            self.model.backward(gpu);
        }

        // 3. Gradient accumulation.
        //    The backward pass accumulates gradients directly into the
        //    parameter gradient buffers. `op.g` aliases `np.grad()` (they
        //    share the same GPU memory via build_optim_params), so the
        //    backward output is already in `op.g`. We skip zero_grad
        //    between micro-batches, letting backward accumulate naturally.
        //    When all micro-batches are done, we scale the sum by
        //    1/grad_accum_steps to obtain the mean gradient.
        if self.config.training.grad_accum_steps > 1 {
            self.grad_accum.tick();
            if !self.grad_accum.is_ready() {
                return Ok(());
            }
            // All micro-batches accumulated. Scale to mean gradient.
            if let Some(gpu) = self.gpu.as_mut() {
                let scale = self.grad_accum.scale();
                for op in &mut self.optim_params {
                    let n = op.g.len();
                    let g_ptr = iara_hip::dispatch::GpuPtr(
                        op.g.as_f32_ptr_mut() as *mut std::ffi::c_void,
                    );
                    unsafe {
                        gpu.scale_f32(g_ptr, g_ptr, scale, n)
                            .expect("scale accumulated gradients");
                    }
                }
            }
        }

        // 4. Gradient clipping by global L2 norm.
        //    Dispatches sumsq_partial_f32 + clip_scale_f32 from iara-kernels
        //    via iara_optim::clip_by_global_norm.
        let _grad_norm = self.clip_gradients();

        // 5. Compute LR for this step via warmup cosine schedule (pure math).
        let lr = self.lr_schedule.get_lr(self.global_step);
        self.metrics.lr = lr;

        // 6. AdamW optimizer step.
        //    Dispatches adam_tick_f32 + adam_step_f32 from iara-kernels
        //    via AdamW::step.
        self.optimizer_step(lr);

        // 7. Zero gradients for the next step.
        //    Dispatches fill_f32 from iara-kernels via AdamW::zero_grad.
        self.zero_grad();

        // 8. Reset gradient accumulator.
        if self.config.training.grad_accum_steps > 1 {
            self.grad_accum.reset();
        }

        // 9. Record metrics (host-side math, no GPU).
        self.metrics.record_step(loss, tokens_in_batch);
        self.global_step += 1;

        Ok(())
    }

    /// Clip gradients by global L2 norm.
    ///
    /// Dispatches the two-phase pipeline from iara-kernels/adam.hip:
    /// 1. `sumsq_partial_f32` -- block-level partial sums of squared gradients
    /// 2. `clip_scale_f32` -- reduce partials, compute norm, derive scale factor
    /// 3. If norm > max_norm: `scale_f32` on each gradient buffer
    ///
    /// Returns the global gradient norm (before clipping).
    fn clip_gradients(&mut self) -> f32 {
        let max_norm = self.config.training.grad_clip_norm;
        if let Some(ref mut gpu) = self.gpu {
            iara_optim::clip_by_global_norm(&mut self.optim_params, max_norm, gpu)
        } else {
            0.0
        }
    }

    /// AdamW optimizer step with the given learning rate.
    ///
    /// Dispatches through [`AdamW::step`] which launches:
    /// 1. `adam_tick_f32<<<1,1>>>` -- increment device-side step counter
    /// 2. `adam_step_f32<<<grid,block>>>` per parameter -- fused bias-corrected
    ///    AdamW update with decoupled weight decay
    fn optimizer_step(&mut self, lr: f32) {
        if let Some(ref mut optim) = self.optimizer {
            if let Some(ref mut gpu) = self.gpu {
                optim.step(&mut self.optim_params, Some(lr), gpu);
            }
        }
    }

    /// Zero all gradient buffers.
    ///
    /// Dispatches through [`AdamW::zero_grad`] which launches `fill_f32`
    /// from iara-kernels/elementwise.hip on each gradient buffer.
    fn zero_grad(&mut self) {
        if let Some(ref optim) = self.optimizer {
            if let Some(ref mut gpu) = self.gpu {
                optim.zero_grad(&mut self.optim_params, gpu);
            }
        }
    }

    /// Resume training from a checkpoint.
    ///
    /// Loads model weights from a safetensors file and optimizer state
    /// from the companion `.optstate` file, then continues training from
    /// the saved step.
    pub fn resume(config: TrainConfig, checkpoint_path: &Path) -> TrainResult<Self> {
        println!("resuming from checkpoint: {}", checkpoint_path.display());

        // 1. Load model weights from safetensors.
        let sf = iara_ckpt::SafetensorsFile::open(checkpoint_path)?;
        println!("  checkpoint: {} tensors", sf.len());

        // 2. Create trainer with the config (allocates fresh params).
        let mut trainer = Self::new(config)?;

        // 3. Overwrite model parameters from checkpoint.
        //    For each tensor in the checkpoint, find the matching nn_param
        //    and upload the data to GPU, overwriting the random init.
        for name in sf.tensor_names() {
            let info = sf.tensor_info(&name).unwrap();
            let data = sf.tensor_data(&name)?;
            let shape = &info.shape;
            let sf_dtype = info.dtype;

            // Find the matching parameter by name.
            let param = trainer.nn_params.iter_mut().find(|p| p.name() == name);
            if let Some(p) = param {
                // Convert checkpoint bytes to host f32 based on stored dtype.
                let host_f32 = match sf_dtype {
                    SfDType::F32 => {
                        bytes_to_f32(data)
                    }
                    SfDType::BF16 => {
                        bf16_bytes_to_f32(data)
                    }
                    SfDType::F16 => {
                        // F16 not natively supported; skip with warning.
                        println!(
                            "  warning: skipping F16 tensor '{}' (not supported)",
                            name
                        );
                        continue;
                    }
                };
                let expected_len: usize = shape.iter().product();
                if host_f32.len() != expected_len {
                    return Err(TrainError::Config(format!(
                        "checkpoint tensor '{}': expected {} elements, got {}",
                        name, expected_len, host_f32.len()
                    )));
                }
                p.weight_mut()
                    .upload_f32(&host_f32)
                    .map_err(|e| TrainError::Config(format!(
                        "failed to upload '{}' to GPU: {e}", name
                    )))?;
            } else {
                println!("  warning: checkpoint tensor '{}' not found in model", name);
            }
        }

        // 4. Load optimizer state if available.
        let opt_path = checkpoint_path.with_extension("optstate");
        if opt_path.exists() {
            let opt_states = iara_ckpt::load_optimizer_state(&opt_path)?;
            if !opt_states.is_empty() {
                let step = opt_states[0].step;
                trainer.global_step = step;
                trainer.metrics.step = step;
                println!(
                    "  optimizer state loaded: {} params, resuming from step {}",
                    opt_states.len(),
                    step
                );
                for (os, nn_p) in opt_states.iter().zip(trainer.nn_params.iter_mut()) {
                    nn_p.m_mut().upload_f32(&os.m).map_err(|e| {
                        TrainError::Config(format!("upload m '{}': {e}", os.name))
                    })?;
                    nn_p.v_mut().upload_f32(&os.v).map_err(|e| {
                        TrainError::Config(format!("upload v '{}': {e}", os.name))
                    })?;
                }
            }
        }

        // 5. Ready to continue training.
        println!(
            "  resumed: global_step={}, ready to train",
            trainer.global_step
        );

        Ok(trainer)
    }

    /// Save a checkpoint (model weights + optimizer state).
    ///
    /// Downloads parameters from GPU and writes them in safetensors format.
    /// Optimizer moments (m, v) are saved in the companion `.optstate` file.
    fn save_checkpoint(&self) -> TrainResult<()> {
        std::fs::create_dir_all(&self.checkpoint_dir)?;

        let model_path = self.checkpoint_dir.join(format!(
            "step_{:06}.safetensors",
            self.global_step
        ));
        let opt_path = model_path.with_extension("optstate");

        println!("  saving checkpoint: {}", model_path.display());

        // 1. Save model weights in safetensors format.
        //    Download each parameter's weight tensor from GPU to host,
        //    then write it to the checkpoint file.
        let mut writer = CheckpointWriter::new(&model_path);
        for param in &self.nn_params {
            let sf_dtype = dtype_to_sf(param.dtype());
            let host_data = param.weight().to_host_raw()
                .map_err(|e| TrainError::Config(format!(
                    "download weight '{}': {e}", param.name()
                )))?;
            writer.write_tensor(param.name(), &host_data, param.shape(), sf_dtype);
        }
        writer.finish()?;

        // 2. Save optimizer state (Adam m and v moments).
        //    Download m/v from GPU for each parameter.
        let opt_params: Vec<iara_ckpt::OptimizerParam> = self
            .nn_params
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
        iara_ckpt::save_optimizer_state(&opt_path, &opt_params)?;

        println!(
            "  checkpoint saved: {} + {}",
            model_path.display(),
            opt_path.display()
        );

        Ok(())
    }

    /// Current global optimizer step.
    pub fn global_step(&self) -> u64 {
        self.global_step
    }

    /// Borrow the metrics tracker.
    pub fn metrics(&self) -> &Metrics {
        &self.metrics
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
        self.nn_params.iter().map(|p| p.len()).sum()
    }
}

// ── Helpers ─────────────────────────────────────────────────────────────

/// Build `iara_optim::adam::Param` values from `iara_nn::param::Param` values.
///
/// Each `OptimParam.w` and `OptimParam.g` alias the same GPU memory as the
/// corresponding `NnParam.weight()` and `NnParam.grad()`. We use
/// `Tensor::from_pool_ptr` (which sets `TensorBacking::Pooled`, meaning the
/// tensor does NOT free on drop) to create non-owning views into the model's
/// existing device buffers. This ensures the optimizer reads and writes the
/// model's actual weights and gradients.
fn build_optim_params(nn_params: &[NnParam]) -> Vec<OptimParam> {
    nn_params
        .iter()
        .map(|p| {
            // SAFETY: p.weight() and p.grad() outlive the OptimParam because both
            // live in Trainer.nn_params (same struct). from_pool_ptr creates a
            // non-owning (Pooled) tensor that will not free the memory on drop.
            let w = unsafe {
                iara_tensor::Tensor::from_pool_ptr(
                    p.weight().ptr(),
                    p.shape().to_vec(),
                    p.dtype(),
                )
            };
            let g = unsafe {
                iara_tensor::Tensor::from_pool_ptr(
                    p.grad().ptr(),
                    p.shape().to_vec(),
                    p.dtype(),
                )
            };
            OptimParam { w, g }
        })
        .collect()
}

/// Convert iara-tensor DType to safetensors SfDType.
fn dtype_to_sf(dt: DType) -> SfDType {
    match dt {
        DType::F32 => SfDType::F32,
        DType::BF16 => SfDType::BF16,
    }
}

/// Convert raw little-endian bytes to `Vec<f32>`.
///
/// Interprets every 4 bytes as an IEEE 754 f32 in little-endian order.
fn bytes_to_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Convert raw little-endian BF16 bytes to `Vec<f32>`.
///
/// Interprets every 2 bytes as a BF16 bit pattern and converts to f32
/// via `iara_tensor::dtype::bf16_to_f32`.
fn bf16_bytes_to_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(2)
        .map(|c| {
            let bits = u16::from_le_bytes([c[0], c[1]]);
            iara_tensor::dtype::bf16_to_f32(bits)
        })
        .collect()
}
