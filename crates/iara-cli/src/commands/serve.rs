//! `iara serve` — start the HTTP inference server.

use crate::args::ServeArgs;

/// Load a model and start the HTTP inference server.
pub fn run(args: &ServeArgs) {
    println!("Starting IARA inference server");
    println!("  model: {}", args.model_path);
    println!("  port:  {}", args.port);
    if args.quantize {
        println!("  quantize: Q4_0 (runtime)");
    }

    let path = std::path::Path::new(&args.model_path);
    if !path.exists() {
        eprintln!("error: model path not found: {}", args.model_path);
        std::process::exit(1);
    }

    // Load model (config + tokenizer + weights).
    let mut model = match iara_serve::ModelServer::load(path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: failed to load model: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "  loaded: {} ({} params, vocab {})",
        model.model_type(),
        model.layout().n_params(),
        model.vocab_size(),
    );

    // Quantize weights if requested.
    if args.quantize {
        match model.quantize_q4() {
            Ok((count, bytes)) => {
                println!(
                    "  quantized: {} layers, {:.1} MB Q4_0",
                    count,
                    bytes as f64 / (1024.0 * 1024.0),
                );
            }
            Err(e) => {
                eprintln!("error: quantization failed: {e}");
                std::process::exit(1);
            }
        }
    }

    let config = iara_serve::ServerConfig {
        host: "0.0.0.0".to_string(),
        port: args.port,
    };

    if let Err(e) = iara_serve::serve(&config, Some(&mut model)) {
        eprintln!("error: server failed: {e}");
        std::process::exit(1);
    }
}
