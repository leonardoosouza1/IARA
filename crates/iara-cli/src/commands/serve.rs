//! `iara serve` — start the HTTP inference server.

use crate::args::ServeArgs;

/// Load a model and start the HTTP inference server.
pub fn run(args: &ServeArgs) {
    println!("Starting IARA inference server");
    println!("  model: {}", args.model_path);
    println!("  address: {}:{}", args.host, args.port);
    if !matches!(args.host.as_str(), "127.0.0.1" | "localhost" | "::1") {
        eprintln!("warning: other machines can reach this address, and the server has no login and no encryption");
    }
    let format = args.format.as_deref().or(args.quantize.then_some("q4_0"));
    if let Some(f) = format {
        println!("  format: {f}");
    }

    let path = std::path::Path::new(&args.model_path);
    if !path.exists() {
        eprintln!("error: model path not found: {}", args.model_path);
        std::process::exit(1);
    }

    // Load model (a .gguf file, or config + tokenizer + safetensors).
    let mut model = match iara_serve::ModelServer::open(path, format, args.context) {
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

    let config = iara_serve::ServerConfig {
        host: args.host.clone(),
        port: args.port,
    };

    if let Err(e) = iara_serve::serve(&config, Some(&mut model)) {
        eprintln!("error: server failed: {e}");
        std::process::exit(1);
    }
}
