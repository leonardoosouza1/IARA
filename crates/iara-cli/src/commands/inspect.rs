//! `iara inspect` — describe a model file without loading its weights.

/// Print architecture, tokenizer, chat template, metadata and tensor types.
pub fn run(args: &[String]) {
    let tensors = args.iter().any(|a| a == "--tensors");
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    if paths.is_empty() {
        eprintln!("error: inspect needs a model path");
        std::process::exit(1);
    }
    let mut failed = false;
    for p in paths {
        match iara_serve::model_info::describe(std::path::Path::new(p), tensors) {
            Ok(text) => print!("{text}"),
            Err(e) => { eprintln!("error: {e}"); failed = true; }
        }
    }
    if failed {
        std::process::exit(1);
    }
}
