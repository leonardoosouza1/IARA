//! `iara serve` — start the HTTP inference server.

use crate::args::ServeArgs;

/// Load a model and start the HTTP inference server.
///
/// The server implementation is in `iara-serve`, which is being built
/// in parallel. This function validates the model path and delegates.
pub fn run(args: &ServeArgs) {
    println!("Starting IARA inference server");
    println!("  model: {}", args.model_path);
    println!("  port:  {}", args.port);

    // Verify the model path exists.
    let path = std::path::Path::new(&args.model_path);
    if !path.exists() {
        eprintln!("error: model path not found: {}", args.model_path);
        std::process::exit(1);
    }

    // TODO: load model weights via iara-ckpt, build inference model, start server
    // let server = iara_serve::ModelServer::new(&args.model_path, args.port);
    // server.run();
    todo!("iara-serve model loading and HTTP server not yet implemented");
}
