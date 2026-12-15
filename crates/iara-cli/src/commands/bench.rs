//! `iara bench` — benchmark forward-pass throughput.

use crate::args::BenchArgs;

/// Load a model and run N forward passes, reporting tok/s.
///
/// The actual forward pass goes through `iara-nn` on `iara-hip` GPU kernels.
/// This command validates args and delegates to the model runtime.
pub fn run(args: &BenchArgs) {
    println!("IARA Benchmark");
    println!("  model: {}", args.model_path);
    println!("  steps: {}", args.steps);

    // Verify the model path exists.
    let path = std::path::Path::new(&args.model_path);
    if !path.exists() {
        eprintln!("error: model path not found: {}", args.model_path);
        std::process::exit(1);
    }

    // TODO: load model, warm up GPU, run forward passes, measure wall time
    // let model = load_model(&args.model_path);
    // iara_hip::synchronize().unwrap();
    //
    // let start = std::time::Instant::now();
    // for _ in 0..args.steps {
    //     model.forward(&input);
    //     iara_hip::synchronize().unwrap();
    // }
    // let elapsed = start.elapsed();
    // let tok_per_sec = (args.steps as f64 * seq_len as f64) / elapsed.as_secs_f64();
    // println!("  {tok_per_sec:.1} tok/s  ({elapsed:.2?} for {} steps)", args.steps);
    todo!("benchmark forward pass not yet implemented");
}
