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
        "  loaded: {} ({} params, vocab {}), engine: {}",
        model.model_type(),
        model.layout().n_params(),
        model.vocab_size(),
        model.engine_name(),
    );

    let api_key = match super::brasa::api_key(args.api_key_file.as_deref()) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let loopback = args.host.parse::<std::net::IpAddr>().is_ok_and(|a| a.is_loopback());
    if !loopback && api_key.is_none() {
        eprintln!("error: listening on {} needs an API key (--api-key-file or IARA_API_KEY)", args.host);
        std::process::exit(1);
    }
    model.set_prompt_reuse(args.prompt_reuse);
    let config = iara_serve::ServerConfig {
        host: args.host.clone(),
        port: args.port,
        api_key,
        ..Default::default()
    };

    if let Err(e) = iara_serve::serve(&config, Some(&mut model)) {
        eprintln!("error: server failed: {e}");
        std::process::exit(1);
    }
}
