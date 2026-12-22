//! What a model file says about itself, read without loading weights (llama.cpp
//! `llama_model_loader` prints the same at load; `gguf-dump` / `llama-gguf` list it).

use std::path::{Path, PathBuf};

use iara_ckpt::{GgufFile, GgufValue, SafetensorsFile};

use crate::json::Json;
use crate::qmodel::{self, QuantConfig};

/// Chat template (Jinja text) stored with the model: `tokenizer.chat_template` of a
/// GGUF file, or `chat_template` of `tokenizer_config.json` in a HuggingFace folder.
pub fn chat_template_of(path: &Path) -> Option<String> {
    if path.extension().is_some_and(|e| e == "gguf") {
        let f = GgufFile::open(path).ok()?;
        return f.meta("tokenizer.chat_template").and_then(GgufValue::as_str).map(str::to_string);
    }
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent()?.to_path_buf() };
    let text = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok()?;
    if text.len() > 64 << 20 {
        return None;
    }
    let j = Json::parse(&text).ok()?;
    j.get("chat_template").and_then(Json::as_str).map(str::to_string)
}

/// Tokenizer of a GGUF file or a HuggingFace folder (`tokenizer.json`).
pub fn tokenizer_of(path: &Path) -> Result<iara_data::BpeTokenizer, String> {
    if path.extension().is_some_and(|e| e == "gguf") {
        let f = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        return qmodel::tokenizer_from_gguf(&f);
    }
    let dir: PathBuf = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    iara_data::BpeTokenizer::from_file(&dir.join("tokenizer.json").to_string_lossy()).map_err(|e| e.to_string())
}

/// Fingerprint of the weights of a GGUF file for session files: architecture, file
/// size and the first 64 KiB of the first, middle and last tensors.
pub fn gguf_fingerprint(f: &GgufFile, cfg: &QuantConfig) -> u64 {
    let names = f.tensor_order();
    let size = (f.file_len() as u64).to_le_bytes();
    let mut parts: Vec<&[u8]> = vec![&size];
    for i in [0, names.len() / 2, names.len().saturating_sub(1)] {
        if let Some(d) = names.get(i).and_then(|n| f.tensor_data(n).ok()) {
            parts.push(&d[..d.len().min(64 << 10)]);
        }
    }
    crate::qmodel::seqs::model_fingerprint(cfg, &parts)
}

fn value(v: &GgufValue) -> String {
    match v {
        GgufValue::Array(a) => format!("[{} values; first {:?}]", a.len(), a.first()),
        GgufValue::Str(s) if s.len() > 100 => format!("{:?}... ({} bytes)", &s[..s.floor_char_boundary(100)], s.len()),
        v => format!("{v:?}"),
    }
}

/// Human-readable report of a model file or folder. `tensors`: list every tensor.
pub fn describe(path: &Path, tensors: bool) -> Result<String, String> {
    let mut o = String::new();
    use std::fmt::Write;
    if path.extension().is_some_and(|e| e == "gguf") {
        let f = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let _ = writeln!(o, "file:        {} ({:.1} MB, GGUF v{}, alignment {})", path.display(), f.file_len() as f64 / 1e6, f.version, f.alignment());
        let _ = writeln!(o, "name:        {}", f.model_name().unwrap_or("-"));
        let _ = writeln!(o, "arch:        {}", f.architecture().unwrap_or("-"));
        match QuantConfig::from_gguf(&f) {
            Ok(c) => {
                let _ = writeln!(o, "layers {} | d_model {} | heads {} (kv {}) x {} | d_ff {} | vocab {} | context {} | rope base {} | eps {:e}",
                    c.n_layers, c.d_model, c.n_heads, c.n_kv_heads, c.d_head, c.d_ff, c.vocab, c.max_context, c.rope_base, c.eps);
                let _ = writeln!(o, "fingerprint: {:#018x}", gguf_fingerprint(&f, &c));
                let _ = writeln!(o, "runs on IARA: {}", c.validate().map(|_| "yes (quantised engine)".to_string()).unwrap_or_else(|e| format!("no: {e}")));
            }
            Err(e) => { let _ = writeln!(o, "config:      not a supported decoder ({e})"); }
        }
        match qmodel::tokenizer_from_gguf(&f) {
            Ok(t) => {
                let _ = writeln!(o, "tokenizer:   byte-level BPE, {} tokens, pre {:?}, bos {:?}, eos {:?}",
                    t.vocab_size(), f.meta("tokenizer.ggml.pre").and_then(GgufValue::as_str).unwrap_or("-"), t.bos_id(), t.eos_id());
            }
            Err(e) => { let _ = writeln!(o, "tokenizer:   {e}"); }
        }
        report_template(&mut o, f.meta("tokenizer.chat_template").and_then(GgufValue::as_str));
        let mut keys: Vec<&String> = f.metadata.keys().collect();
        keys.sort();
        let _ = writeln!(o, "metadata ({} keys):", keys.len());
        for k in keys {
            if k == "tokenizer.chat_template" { continue; }
            let _ = writeln!(o, "  {k} = {}", value(&f.metadata[k]));
        }
        let mut hist: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
        for t in f.tensors.values() {
            let e = hist.entry(format!("{:?}", t.ggml_type)).or_default();
            e.0 += 1;
            e.1 += t.byte_size();
        }
        let _ = writeln!(o, "tensors ({}):", f.len());
        for (t, (n, b)) in hist {
            let _ = writeln!(o, "  {t:8} {n:5} tensors {:9.1} MB", b as f64 / 1e6);
        }
        if tensors {
            for name in f.tensor_order() {
                let t = &f.tensors[name];
                let _ = writeln!(o, "  {name:48} {:?} {:?}", t.ggml_type, t.shape);
            }
        }
        return Ok(o);
    }
    // A safetensors file (BRASA checkpoints) or a HuggingFace folder.
    let files: Vec<PathBuf> = if path.is_dir() {
        let mut v: Vec<PathBuf> = std::fs::read_dir(path).map_err(|e| e.to_string())?.filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
        v.sort();
        v
    } else {
        vec![path.to_path_buf()]
    };
    if path.is_dir() {
        if let Ok(c) = iara_train::HfModelConfig::from_file(&path.join("config.json").to_string_lossy()) {
            let _ = writeln!(o, "config.json: {} | layers {} | hidden {} | heads {} (kv {}) | d_ff {} | vocab {}",
                c.model_type, c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.intermediate_size, c.vocab_size);
        }
        match tokenizer_of(path) {
            Ok(t) => { let _ = writeln!(o, "tokenizer:   {} tokens, bos {:?}, eos {:?}", t.vocab_size(), t.bos_id(), t.eos_id()); }
            Err(e) => { let _ = writeln!(o, "tokenizer:   {e}"); }
        }
        report_template(&mut o, chat_template_of(path).as_deref());
    }
    let (mut count, mut bytes) = (0usize, 0usize);
    for file in &files {
        let sf = SafetensorsFile::open(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let _ = writeln!(o, "file:        {} ({:.1} MB, {} tensors)", file.display(), sf.file_size() as f64 / 1e6, sf.len());
        let mut names = sf.tensor_names();
        names.sort();
        count += names.len();
        for n in &names {
            let t = sf.tensor_info(n).map_err(|e| e.to_string())?;
            bytes += t.byte_len();
            if tensors {
                let _ = writeln!(o, "  {n:48} {:?} {:?}", t.dtype, t.shape);
            }
        }
    }
    let _ = writeln!(o, "total:       {count} tensors, {:.1} MB", bytes as f64 / 1e6);
    Ok(o)
}

fn report_template(o: &mut String, t: Option<&str>) {
    use std::fmt::Write;
    match t {
        None => { let _ = writeln!(o, "chat:        no template stored (ChatML is used)"); }
        Some(t) => {
            let ok = crate::chat_template::ChatTemplate::parse(t).map(|_| "runs on IARA's interpreter".to_string()).unwrap_or_else(|e| format!("not supported: {e}"));
            let _ = writeln!(o, "chat:        template of {} bytes ({:?}), {ok}", t.len(), crate::chat_template::detect(t));
        }
    }
}
