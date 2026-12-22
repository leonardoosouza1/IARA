//! IARA CLI — `iara train`, `iara serve`, `iara bench`, `iara info`, `iara check`.
//!
//! Entry point for the IARA command-line tool. Dispatches to subcommands
//! for training, inference serving, benchmarking, GPU info, and checkpoint
//! verification.

mod args;
mod commands;

use args::Cli;

fn main() {
    let cli = args::parse();

    match &cli {
        Cli::Train(a) => commands::train::run(a),
        Cli::Serve(a) => commands::serve::run(a),
        Cli::Bench(a) => commands::bench::run(a),
        Cli::Brasa(a) => commands::brasa::run(a),
        Cli::Finetune(a) => commands::finetune::run(a),
        Cli::Info =>commands::info::run(),
        Cli::Inspect(a) => commands::inspect::run(a),
        Cli::Check(a) => commands::check::run(&a.path),
        Cli::Version => commands::version::run(),
    }
}

/// Scratch folder of the unit tests: `IARA_SCRATCH` when set, else a folder next
/// to the test binary (inside the build folder, never the system temp dir).
#[cfg(test)]
pub(crate) fn test_scratch() -> std::path::PathBuf {
    let dir = std::env::var_os("IARA_SCRATCH").map(std::path::PathBuf::from).unwrap_or_else(|| {
        std::env::current_exe().expect("test binary").parent().expect("test binary folder").join("test-scratch")
    });
    std::fs::create_dir_all(&dir).expect("test scratch folder");
    dir
}
