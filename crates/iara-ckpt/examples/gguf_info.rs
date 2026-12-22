//! Print the metadata (arrays summarised) and a tensor-type histogram of GGUF files.
//!
//! ```text
//! gguf_info <file.gguf>...
//! ```

use iara_ckpt::{GgufFile, GgufValue};
use std::collections::BTreeMap;

fn main() {
    for path in std::env::args().skip(1) {
        let f = match GgufFile::open(std::path::Path::new(&path)) {
            Ok(f) => f,
            Err(e) => {
                println!("{path}: {e}");
                continue;
            }
        };
        println!("{path}: GGUF v{}, {} tensors, {} keys, alignment {}", f.version, f.len(), f.metadata.len(), f.alignment());
        let mut keys: Vec<_> = f.metadata.keys().collect();
        keys.sort();
        for k in keys {
            match &f.metadata[k] {
                GgufValue::Array(a) => println!("  {k} = [{} values; first {:?}]", a.len(), a.first()),
                GgufValue::Str(s) if s.len() > 80 => println!("  {k} = {:?}... ({} bytes)", &s[..s.floor_char_boundary(80)], s.len()),
                v => println!("  {k} = {v:?}"),
            }
        }
        let mut hist: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for t in f.tensors.values() {
            let e = hist.entry(format!("{:?}", t.ggml_type)).or_default();
            e.0 += 1;
            e.1 += t.byte_size();
        }
        for (t, (n, b)) in hist {
            println!("  type {t:6}: {n:4} tensors, {:.1} MB", b as f64 / 1e6);
        }
    }
}
