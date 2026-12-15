//! Training loop orchestrator.
//!
//! [`Trainer`] wires together the model (transformer block stack), optimizer
//! (AdamW), data pipeline (DataLoader), LR schedule (warmup cosine),
//! gradient accumulation, gradient clipping, checkpointing, and metrics.
//!
//! GPU kernel dispatch uses `todo!()` — the full logic flow is wired up
//! so that replacing each `todo!()` with the real kernel call completes
//! the training loop.

use std::path::{Path, PathBuf};
use std::time::Instant;

use iara_ckpt::CheckpointWriter;
use iara_data::{Batch, DataLoader, DataLoaderConfig, Dataset, TokenDataset};
use iara_nn::{NormType, TransformerBlock};
use iara_nn::param::Param as NnParam;
use iara_optim::{AdamW, GradAccumulator, WarmupCosineLr, LrSchedule};
use iara_optim::adam::Param as OptimParam;
use iara_tensor::DType;

use crate::config::TrainConfig;
use crate::init;
use crate::metrics::Metrics;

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
/// Owns the model parameters, optimizer, and training state. Call
/// [`train`](Trainer::train) to run the full loop, or
/// [`resume`](Trainer::resume) to continue from a checkpoint.
pub struct Trainer {
    /// Training configuration.
    config: TrainConfig,
    /// Transformer block stack.
    #[allow(dead_code)] // used once GPU kernel dispatch replaces todo!()
    blocks: Vec<TransformerBlock>,
    /// All model parameters (embedding + layers + head), flattened.
    /// Used for init and checkpoint; individual layer params are inside
    /// the TransformerBlock values.
    nn_params: Vec<NnParam>,
    /// Optimizer parameters (w + g pairs), mirroring nn_params.
    #[allow(dead_code)] // used once GPU kernel dispatch replaces todo!()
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
            blocks,
            nn_params,
            optim_params,
            optimizer,
            lr_schedule,
            grad_accum,
            metrics: Metrics::new(),
            global_step: 0,
            checkpoint_dir,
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
        let loss = self.forward(batch);

        // 2. Backward pass: loss -> output head -> transformer blocks -> embed.
        self.backward();

        // 3. Gradient accumulation.
        if self.config.training.grad_accum_steps > 1 {
            // The accumulator tracks whether we have enough micro-batches.
            // When we have accumulated enough, proceed to the optimizer step.
            // For now: accumulate gradients scaled by 1/accum_steps.
            // In the real implementation, the backward pass already wrote
            // into the gradient buffers; the accumulator adds them up.
            if !self.grad_accum.is_ready() {
                // Not enough micro-batches yet — skip the optimizer step.
                return Ok(());
            }
        }

        // 4. Gradient clipping by global L2 norm.
        let _grad_norm = self.clip_gradients();

        // 5. Compute LR for this step.
        let lr = self.lr_schedule.get_lr(self.global_step);
        self.metrics.lr = lr;

        // 6. AdamW optimizer step.
        self.optimizer_step(lr);

        // 7. Zero gradients for the next step.
        self.zero_grad();

        // 8. Reset gradient accumulator.
        if self.config.training.grad_accum_steps > 1 {
            self.grad_accum.reset();
        }

        // 9. Record metrics.
        self.metrics.record_step(loss, tokens_in_batch);
        self.global_step += 1;

        Ok(())
    }

    /// Forward pass through the full model.
    ///
    /// Returns the cross-entropy loss (nats).
    fn forward(&self, batch: &Batch) -> f64 {
        let _batch_size = batch.batch_size;
        let _seq_len = batch.seq_len;
        let _input_ids = &batch.input_ids;
        let _target_ids = &batch.target_ids;

        // 1. Token embedding lookup: input_ids -> [B, T, D]
        //    pos embedding: [T, D]
        //    x = tok_embed[input_ids] + pos_embed[0..T]
        todo!("forward: token + positional embedding lookup via iara-kernels/embed.hip")

        // 2. For each transformer block:
        //    x = block.forward(x)
        //    (pre-norm: LN -> Attention -> residual -> LN -> MLP -> residual)

        // 3. Final layer norm.
        //    h = layer_norm(x)

        // 4. Output projection (logits).
        //    logits = h @ head_weight^T + head_bias   [B, T, V]

        // 5. Cross-entropy loss vs target_ids (with masking for padding).
        //    loss = cross_entropy(logits, target_ids) / num_valid_tokens
    }

    /// Backward pass: reverse of forward with gradient accumulation.
    fn backward(&self) {
        // Reverse of forward:
        // 1. d_loss/d_logits (softmax gradient)
        // 2. d_logits/d_h -> head weight/bias gradients
        // 3. Final layer norm backward
        // 4. For each block (reversed):
        //    block.backward() -> accumulates into param grads
        // 5. Embedding gradients
        todo!("backward: full reverse pass via iara-kernels")
    }

    /// Clip gradients by global L2 norm.
    ///
    /// Returns the global gradient norm (before clipping).
    fn clip_gradients(&mut self) -> f32 {
        let max_norm = self.config.training.grad_clip_norm;
        // In the real implementation: dispatch sumsq + clip_scale kernels
        // from iara-kernels/adam.hip via iara-optim::clip_by_global_norm.
        //
        // clip_by_global_norm(&mut self.optim_params, max_norm)
        let _ = max_norm;
        todo!("clip_gradients: dispatch clip_by_global_norm via iara-optim")
    }

    /// AdamW optimizer step with the given learning rate.
    fn optimizer_step(&mut self, lr: f32) {
        if let Some(ref mut _optim) = self.optimizer {
            // The real implementation dispatches adam_tick + adam_step kernels
            // from iara-kernels/adam.hip via AdamW::step.
            //
            // _optim.step(&mut self.optim_params, Some(lr));
            let _ = lr;
            todo!("optimizer_step: dispatch AdamW::step via iara-optim")
        }
    }

    /// Zero all gradient buffers.
    fn zero_grad(&mut self) {
        if let Some(ref _optim) = self.optimizer {
            // The real implementation dispatches fill_f32 from
            // iara-kernels/elementwise.hip.
            //
            // _optim.zero_grad(&mut self.optim_params);
            todo!("zero_grad: dispatch AdamW::zero_grad via iara-optim")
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
        for name in sf.tensor_names() {
            let info = sf.tensor_info(&name).unwrap();
            let _data = sf.tensor_data(&name)?;
            let _shape = &info.shape;
            let _dtype = info.dtype;
            // In the real implementation: find the matching nn_param by name,
            // upload the checkpoint data to GPU, overwriting the random init.
            //
            // let param = trainer.nn_params.iter_mut().find(|p| p.name() == name);
            // if let Some(p) = param {
            //     let host_f32 = match dtype {
            //         SfDType::F32 => bytes_to_f32(data),
            //         SfDType::BF16 => bf16_bytes_to_f32(data),
            //         _ => return Err(TrainError::Config(...)),
            //     };
            //     p.weight_mut().upload_f32(&host_f32)?;
            // }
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
                // In the real implementation: upload m/v to the optimizer's
                // moment buffers on GPU.
                //
                // for (os, mom) in opt_states.iter().zip(trainer.optimizer.moments.iter_mut()) {
                //     mom.m.upload_f32(&os.m)?;
                //     mom.v.upload_f32(&os.v)?;
                // }
            }
        }

        // 5. Continue training.
        println!(
            "  resumed: global_step={}, ready to train",
            trainer.global_step
        );

        Ok(trainer)
    }

    /// Save a checkpoint (model weights + optimizer state).
    fn save_checkpoint(&self) -> TrainResult<()> {
        std::fs::create_dir_all(&self.checkpoint_dir)?;

        let model_path = self.checkpoint_dir.join(format!(
            "step_{:06}.safetensors",
            self.global_step
        ));
        let opt_path = model_path.with_extension("optstate");

        println!("  saving checkpoint: {}", model_path.display());

        // 1. Save model weights in safetensors format.
        let writer = CheckpointWriter::new(&model_path);
        for param in &self.nn_params {
            // In the real implementation: download weights from GPU.
            //
            // let host_data = param.weight().to_host_raw()?;
            // let dtype = match param.dtype() {
            //     DType::F32 => SfDType::F32,
            //     DType::BF16 => SfDType::BF16,
            // };
            // writer.write_tensor(param.name(), &host_data, param.shape(), dtype);
            let _ = param;
            todo!("save_checkpoint: download param weights from GPU for safetensors write")
        }
        writer.finish()?;

        // 2. Save optimizer state.
        let opt_params: Vec<iara_ckpt::OptimizerParam> = self
            .nn_params
            .iter()
            .map(|p| {
                // In the real implementation: download m/v from GPU.
                //
                // let m = p.m().to_host_f32().unwrap();
                // let v = p.v().to_host_f32().unwrap();
                iara_ckpt::OptimizerParam {
                    name: p.name().to_string(),
                    step: self.global_step,
                    m: vec![0.0; p.len()],  // placeholder until GPU download
                    v: vec![0.0; p.len()],  // placeholder until GPU download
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

    /// Number of model parameters.
    pub fn n_params(&self) -> usize {
        self.nn_params.iter().map(|p| p.len()).sum()
    }
}

// ── Helpers ─────────────────────────────────────────────────────────────

/// Build `iara_optim::adam::Param` values from `iara_nn::param::Param` values.
///
/// In the real implementation these would share GPU memory. For now, we
/// create separate zero-filled tensors to satisfy the type system.
fn build_optim_params(nn_params: &[NnParam]) -> Vec<OptimParam> {
    nn_params
        .iter()
        .map(|p| {
            // In the real implementation: construct OptimParam that points to
            // the same weight/grad GPU buffers as the NnParam.
            //
            // For now, allocate fresh tensors (they'll be todo!() anyway).
            let w = iara_tensor::Tensor::zeros(p.shape(), p.dtype())
                .unwrap_or_else(|e| panic!("build_optim_params: w alloc for {}: {e}", p.name()));
            let g = iara_tensor::Tensor::zeros(p.shape(), p.dtype())
                .unwrap_or_else(|e| panic!("build_optim_params: g alloc for {}: {e}", p.name()));
            OptimParam { w, g }
        })
        .collect()
}
