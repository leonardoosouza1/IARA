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
        Cli::Check(a) => commands::check::run(&a.path),
        Cli::Version => commands::version::run(),
    }
}
