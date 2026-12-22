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

    if let Some(slots) = args.slots {
        return run_slots(args, format, slots);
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

/// `--slots N`: the llama.cpp-style server (parallel slots, continuous batching).
fn run_slots(args: &ServeArgs, format: Option<&str>, slots: usize) {
    let fail = |e: String| -> ! {
        eprintln!("error: {e}");
        std::process::exit(1);
    };
    let api_key = super::brasa::api_key(args.api_key_file.as_deref()).unwrap_or_else(|e| fail(e));
    let loopback = args.host.parse::<std::net::IpAddr>().is_ok_and(|a| a.is_loopback());
    if !loopback && api_key.is_none() {
        fail(format!("listening on {} needs an API key (--api-key-file or IARA_API_KEY)", args.host));
    }
    let path = std::path::PathBuf::from(&args.model_path);
    let tokenizer = iara_serve::model_info::tokenizer_of(&path).unwrap_or_else(|e| fail(e));
    let template = iara_serve::model_info::chat_template_of(&path);
    let n_ctx = args.context;
    let text = iara_serve::token_server::ModelText::new(tokenizer, &[], template.as_deref(), n_ctx);
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "iara".into());
    let cfg = iara_serve::token_server::TokenServeConfig { host: args.host.clone(), port: args.port, api_key, model_name: name, prompt_reuse: args.prompt_reuse, stats_endpoints: args.stats_endpoints, ..Default::default() };
    let format = format.map(str::to_string);
    let phase_timing = args.phase_timing;
    let multi_attn_rows = args.multi_attn_rows;
    let multi_fused = args.multi_fused;
    let make = move || {
        let server = iara_serve::ModelServer::open(&path, format.as_deref(), n_ctx)?;
        let mut model = server.into_quant().ok_or("--slots needs the quantised engine (a GGUF file, or --format for a HuggingFace folder)")?;
        model.multi_attn_rows = multi_attn_rows;
        model.multi_fused = multi_fused;
        let mut engine = iara_serve::quant_engine::QuantEngine::new(model, slots)?;
        if phase_timing {
            engine.time_phases();
        }
        Ok(engine)
    };
    if let Err(e) = iara_serve::token_server::serve_tokens(cfg, text, make) {
        fail(e);
    }
}
