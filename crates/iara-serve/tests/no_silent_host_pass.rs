//! A server never answers with the host pass (embedding -> head, not a
//! transformer) unless a developer asked for it.
//!
//! Runs on the CPU: the test hides the GPU itself (`HIP_VISIBLE_DEVICES` and
//! `CUDA_VISIBLE_DEVICES` set empty before the HIP runtime starts in this
//! process), so the GPU engine cannot start on any machine and the test never
//! passes by skipping.

use std::path::{Path, PathBuf};

use iara_ckpt::{CheckpointWriter, SfDType};
use iara_serve::ModelServer;

/// Hide every GPU from this test process, once, before any HIP call.
fn hide_gpu() {
    static HIDE: std::sync::Once = std::sync::Once::new();
    HIDE.call_once(|| {
        // SAFETY: runs once, before this process starts the HIP runtime; the
        // other test thread waits on the same `Once` before reading anything.
        unsafe {
            std::env::set_var("HIP_VISIBLE_DEVICES", "");
            std::env::set_var("CUDA_VISIBLE_DEVICES", "");
        }
    });
}

/// A two-layer qwen2 folder with 27 tokens (a-z, space) and random weights.
fn tiny_model(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let (d, ff, layers, vocab) = (16usize, 32usize, 2usize, 27usize);
    std::fs::write(dir.join("config.json"), format!(
        "{{\"model_type\":\"qwen2\",\"hidden_size\":{d},\"intermediate_size\":{ff},\
         \"num_hidden_layers\":{layers},\"num_attention_heads\":2,\"num_key_value_heads\":1,\
         \"vocab_size\":{vocab},\"max_position_embeddings\":64,\"tie_word_embeddings\":true}}"
    )).unwrap();
    let vocab_json: Vec<String> = (b'a'..=b'z').map(|b| format!("\"{}\":{}", b as char, b - b'a'))
        .chain(std::iter::once("\" \":26".to_string())).collect();
    std::fs::write(dir.join("tokenizer.json"), format!(
        "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{}}},\"merges\":[]}},\"added_tokens\":[]}}",
        vocab_json.join(",")
    )).unwrap();
    let mut seed = 7u32;
    let mut random = |n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5).to_le_bytes()
        }).collect()
    };
    let mut w = CheckpointWriter::new(&dir.join("model.safetensors"));
    w.write_tensor("model.embed_tokens.weight", &random(vocab * d), &[vocab, d], SfDType::F32);
    w.finish().unwrap();
    dir
}

#[test]
fn no_gpu_engine_is_a_start_up_error() {
    hide_gpu();
    let dir = tiny_model("no-silent-host-pass");
    match ModelServer::load(&dir) {
        Ok(server) => panic!(
            "the server started without a GPU engine and would answer with '{}' (has_gpu = {})",
            server.engine_name(), server.has_gpu()
        ),
        Err(e) => assert!(e.contains("GPU engine did not start"), "unexpected error: {e}"),
    }
    match ModelServer::open(&dir, None, 64) {
        Ok(_) => panic!("open started a server without a GPU engine"),
        Err(e) => assert!(e.contains("GPU engine did not start"), "unexpected error: {e}"),
    }
}

#[test]
fn the_host_pass_needs_the_explicit_development_flag() {
    hide_gpu();
    let dir = tiny_model("host-pass-flag");
    let mut server = ModelServer::load_with_host_pass(&dir).expect("development load");
    assert!(!server.has_gpu());
    assert!(server.engine_name().starts_with("host-pass"), "{}", server.engine_name());
    let config = iara_serve::generate::GenerateConfig { max_tokens: 3, temperature: 0.0, lookup: false, ..Default::default() };
    let out = server.complete("ab", &config);
    assert_eq!(out.completion_tokens, 3);
}
