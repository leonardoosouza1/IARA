//! `iara train` — start or resume a training run.

use crate::args::TrainArgs;

/// Start or resume training from a TOML config or checkpoint directory.
pub fn run(args: &TrainArgs) {
    if let Some(resume_dir) = &args.resume {
        println!("Resuming training from checkpoint: {resume_dir}");

        let ckpt_path = std::path::Path::new(resume_dir);
        if !ckpt_path.exists() {
            eprintln!("error: checkpoint path not found: {resume_dir}");
            std::process::exit(1);
        }

        // Find the config.toml in the checkpoint directory (saved alongside weights).
        let config_path = ckpt_path.join("config.toml");
        let config = if config_path.exists() {
            match iara_train::TrainConfig::from_file(&config_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: failed to parse config from checkpoint: {e}");
                    std::process::exit(1);
                }
            }
        } else {
            eprintln!(
                "error: no config.toml found in checkpoint directory: {}",
                config_path.display()
            );
            eprintln!("hint: provide a config file alongside --resume, or place config.toml in the checkpoint dir");
            std::process::exit(1);
        };

        // Find the safetensors checkpoint file.
        let sf_path = find_safetensors(ckpt_path);
        let sf_path = match sf_path {
            Some(p) => p,
            None => {
                eprintln!(
                    "error: no .safetensors file found in checkpoint directory: {resume_dir}"
                );
                std::process::exit(1);
            }
        };

        let mut trainer = match iara_train::Trainer::resume(config, &sf_path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: failed to resume training: {e}");
                std::process::exit(1);
            }
        };

        println!(
            "  resumed at step {}, {} params",
            trainer.global_step(),
            trainer.n_params(),
        );

        if let Err(e) = trainer.train() {
            eprintln!("error: training failed: {e}");
            std::process::exit(1);
        }

        println!("training complete.");
        return;
    }

    if let Some(config_path) = &args.config {
        println!("Starting training with config: {config_path}");

        let path = std::path::Path::new(config_path);
        if !path.exists() {
            eprintln!("error: config file not found: {config_path}");
            std::process::exit(1);
        }

        let config = match iara_train::TrainConfig::from_file(path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: failed to parse training config: {e}");
                std::process::exit(1);
            }
        };

        println!(
            "  model: {} layers, d_model={}, n_heads={}, vocab={}, seq_len={}",
            config.model.n_layers,
            config.model.d_model,
            config.model.n_heads,
            config.model.vocab_size,
            config.model.max_seq_len,
        );
        println!(
            "  data: batch_size={}, seq_len={}, dataset={}",
            config.data.batch_size,
            config.data.seq_len,
            config.data.dataset_path.display(),
        );
        println!(
            "  training: epochs={}, grad_accum={}, lr_max={:.3e}",
            config.training.epochs,
            config.training.grad_accum_steps,
            config.lr_schedule.lr_max,
        );
        println!("  hardware: gpu_arch={}", config.hardware.gpu_arch);

        let mut trainer = match iara_train::Trainer::new(config) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: failed to initialize trainer: {e}");
                std::process::exit(1);
            }
        };

        println!("  {} parameters initialized", trainer.n_params());

        if let Err(e) = trainer.train() {
            eprintln!("error: training failed: {e}");
            std::process::exit(1);
        }

        println!("training complete.");
    }
}

/// Find the first `.safetensors` file in a directory.
fn find_safetensors(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.ends_with(".safetensors") {
            return Some(entry.path());
        }
    }
    None
}
