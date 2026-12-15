//! `iara train` — start or resume a training run.

use crate::args::TrainArgs;

/// Start or resume training from a TOML config or checkpoint directory.
///
/// The actual training loop is in `iara-train`, which is being built in
/// parallel. This function parses and validates args, then delegates.
pub fn run(args: &TrainArgs) {
    if let Some(resume_dir) = &args.resume {
        println!("Resuming training from checkpoint: {resume_dir}");
        // TODO: load checkpoint, reconstruct TrainConfig, resume Trainer
        todo!("iara-train resume not yet implemented");
    }

    if let Some(config_path) = &args.config {
        println!("Starting training with config: {config_path}");

        // Verify the config file exists before handing off.
        if !std::path::Path::new(config_path).exists() {
            eprintln!("error: config file not found: {config_path}");
            std::process::exit(1);
        }

        // TODO: parse TOML config into TrainConfig, build model, start Trainer
        // let config = iara_train::TrainConfig::from_toml(config_path);
        // let mut trainer = iara_train::Trainer::new(config);
        // trainer.run();
        todo!("iara-train config parsing and training loop not yet implemented");
    }
}
