//! Token ids of IARA's BPE tokenizer against ids recorded from llama.cpp (CPU only).
//!
//! - `IARA_GGUF=<a Qwen2/2.5 GGUF>`: the multilingual set in
//!   `fixtures/tokenizer-qwen2-llamacpp-b8694.json`, recorded once with llama.cpp
//!   build b8694 (`llama-server /tokenize`, `add_special: false`, special tokens parsed).
//! - `IARA_VOCAB_DIR=<llama.cpp/models>`: llama.cpp's own tokenizer tests,
//!   `ggml-vocab-{qwen2,llama-bpe}.gguf` with their `.inp` / `.out` files.
//!
//! Each test is skipped (passes with a note) when its variable is unset.

use iara_serve::json::Json;
use std::path::Path;

fn tokenizer(path: &Path) -> iara_data::BpeTokenizer {
    let f = iara_ckpt::GgufFile::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    iara_serve::qmodel::tokenizer_from_gguf(&f).unwrap()
}

/// `encode` without the BOS the tokenizer may add (llama.cpp's tests use add_special = false).
fn encode(t: &iara_data::BpeTokenizer, text: &str) -> Vec<u32> {
    let mut ids = t.encode(text);
    if let (Some(b), Some(&first)) = (t.leading_bos(), ids.first()) {
        if b == first {
            ids.remove(0);
        }
    }
    ids
}

#[test]
fn multilingual_set_matches_llama_cpp() {
    let Ok(path) = std::env::var("IARA_GGUF") else {
        eprintln!("IARA_GGUF not set: skipped");
        return;
    };
    let t = tokenizer(Path::new(&path));
    let fixture = Json::parse(include_str!("fixtures/tokenizer-qwen2-llamacpp-b8694.json")).unwrap();
    let mut bad = Vec::new();
    let cases = fixture.as_list().unwrap();
    for case in cases {
        let text = case.get("text").unwrap().as_str().unwrap();
        let want: Vec<u32> = case.get("ids").unwrap().as_list().unwrap().iter().map(|i| i.as_i64().unwrap() as u32).collect();
        let got = encode(&t, text);
        if got != want {
            bad.push(format!("{text:?}\n  llama.cpp {want:?}\n  iara      {got:?}"));
        }
        // Bytes of the ids give the text back (byte fallback included).
        let bytes: Vec<u8> = want.iter().flat_map(|&i| t.token_bytes(i)).collect();
        assert_eq!(String::from_utf8_lossy(&bytes), text, "decode of llama.cpp's ids");
    }
    eprintln!("{} of {} texts identical", cases.len() - bad.len(), cases.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn llama_cpp_vocab_tests() {
    let Ok(dir) = std::env::var("IARA_VOCAB_DIR") else {
        eprintln!("IARA_VOCAB_DIR not set: skipped");
        return;
    };
    for name in ["ggml-vocab-qwen2.gguf", "ggml-vocab-llama-bpe.gguf"] {
        let base = Path::new(&dir).join(name);
        let t = tokenizer(&base);
        let inp = std::fs::read_to_string(base.with_extension("gguf.inp")).unwrap();
        let out = std::fs::read_to_string(base.with_extension("gguf.out")).unwrap();
        let texts: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
        let ids: Vec<Vec<u32>> = out.lines().map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect()).collect();
        let mut bad = Vec::new();
        for (text, want) in texts.iter().zip(&ids) {
            let got = encode(&t, text);
            if &got != want {
                bad.push(format!("{text:?}: llama.cpp {want:?} iara {got:?}"));
            }
        }
        eprintln!("{name}: {} of {} identical", texts.len().min(ids.len()) - bad.len(), texts.len().min(ids.len()));
        assert!(bad.is_empty(), "{name}:\n{}", bad.join("\n"));
    }
}
