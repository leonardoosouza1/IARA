//! `iara train` — start or resume a training run.

use std::path::{Path, PathBuf};

use crate::args::TrainArgs;

fn die(msg: String) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

/// Start or resume training from a TOML config or a checkpoint.
pub fn run(args: &TrainArgs) {
    // Resolve the checkpoint (if resuming) and the config to use.
    let ckpt: Option<PathBuf> = args.resume.as_ref().map(|r| {
        let p = Path::new(r);
        if p.is_file() {
            p.to_path_buf()
        } else if p.is_dir() {
            latest_checkpoint(p).unwrap_or_else(|| die(format!("no step_*.safetensors in {r}")))
        } else {
            die(format!("checkpoint path not found: {r}"))
        }
    });
    let config_path: PathBuf = match (&args.config, &ckpt) {
        (Some(c), _) => PathBuf::from(c),
        (None, Some(ck)) => ck.parent().unwrap_or(Path::new(".")).join("config.toml"),
        (None, None) => die("train requires a config file or --resume <path>".into()),
    };
    let mut config = iara_train::TrainConfig::from_file(&config_path)
        .unwrap_or_else(|e| die(format!("failed to parse {}: {e}", config_path.display())));
    if let Some(n) = args.max_steps {
        config.training.max_steps = n;
    }
    if let Some(s) = args.seed {
        config.training.seed = s;
    }
    println!("config: {}", config_path.display());

    let mut trainer = match &ckpt {
        Some(ck) => iara_train::Trainer::resume(config, ck),
        None => iara_train::Trainer::new(config),
    }
    .unwrap_or_else(|e| die(format!("failed to initialize trainer: {e}")));
    println!("  {} parameters, step {}", trainer.n_params(), trainer.global_step());

    if args.eval_only {
        match trainer.evaluate_val() {
            Ok(Some(_)) => {}
            Ok(None) => die("no held-out data configured (val_path or val_fraction)".into()),
            Err(e) => die(format!("evaluation failed: {e}")),
        }
        return;
    }
    if let Err(e) = trainer.train() {
        die(format!("training failed: {e}"));
    }
}

/// The complete checkpoint (`step_NNNNNN.safetensors`) with the highest step in
/// `dir`. The trainer writes `.trainstate` last, so a checkpoint without it was
/// cut off while being saved and is skipped.
fn latest_checkpoint(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(step) = name.strip_prefix("step_").and_then(|s| s.strip_suffix(".safetensors"))
            .and_then(|s| s.parse::<u64>().ok()) else { continue };
        if !entry.path().with_extension("trainstate").exists() {
            eprintln!("skipping incomplete checkpoint {} (no .trainstate)", entry.path().display());
            continue;
        }
        if best.as_ref().is_none_or(|(b, _)| step > *b) {
            best = Some((step, entry.path()));
        }
    }
    best.map(|(_, p)| p)
}

#[cfg(test)]
mod tests {
    use super::latest_checkpoint;

    #[test]
    fn latest_checkpoint_skips_incomplete() {
        let d = crate::test_scratch().join(format!("iara-latest-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in ["step_000100.safetensors", "step_000100.trainstate", "step_000200.safetensors", "step_000200.trainstate",
                  "step_000300.safetensors", "other.safetensors"] {
            std::fs::write(d.join(f), b"").unwrap();
        }
        let got = latest_checkpoint(&d);
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(got, Some(d.join("step_000200.safetensors")));
    }
}
