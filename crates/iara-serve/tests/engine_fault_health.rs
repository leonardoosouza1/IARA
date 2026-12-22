//! What the one-request `iara serve` does after a request panics. The client gets a 500 and the
//! engine is reset and checked. Only a reset that fails marks the server faulted: `/health` and generations then answer 503 until a
//! restart, other routes still answer. A panic the reset clears (a parsing or template bug) must
//! not become a remote kill switch.

use std::path::{Path, PathBuf};

use iara_ckpt::{CheckpointWriter, SfDType};
use iara_serve::ModelServer;
use std::io::Read;
use std::net::{TcpListener, TcpStream};

use iara_serve::server::{HttpRequest, Method, answer, answer_with, route};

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

fn get(path: &str) -> HttpRequest {
    HttpRequest { method: Method::Get, path: path.into(), version: "HTTP/1.1".into(), headers: Default::default(), body: Vec::new() }
}

fn completion() -> HttpRequest {
    HttpRequest {
        method: Method::Post, path: "/v1/completions".into(), version: "HTTP/1.1".into(), headers: Default::default(),
        body: br#"{"prompt":"ab","max_tokens":2}"#.to_vec(),
    }
}

/// Run one request through the `serve` loop's answer path and return what the client read.
fn exchange(m: &mut ModelServer, req: HttpRequest, boom: bool) -> (bool, String) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server_side, _) = listener.accept().unwrap();
    let failed = if boom {
        answer_with(server_side, req, Some(m), |_, _, _| panic!("injected: a bug while parsing the request"))
    } else {
        answer(server_side, req, Some(m))
    };
    let mut got = String::new();
    client.read_to_string(&mut got).unwrap();
    (failed, got)
}

#[test]
fn a_panic_the_reset_clears_is_a_500_and_serving_goes_on() {
    hide_gpu();
    let dir = tiny_model("engine-fault-cleared");
    let mut m = ModelServer::load_with_host_pass(&dir).unwrap();
    let (failed, got) = exchange(&mut m, completion(), true);
    assert!(failed);
    assert!(got.starts_with("HTTP/1.1 500"), "{got}");
    assert!(!m.faulted());
    assert_eq!(route(&get("/health"), Some(&mut m)).status, 200);
    let (failed, got) = exchange(&mut m, completion(), false);
    assert!(!failed);
    assert!(got.starts_with("HTTP/1.1 200"), "{got}");
    assert!(got.contains("\"choices\""), "{got}");
}

#[test]
fn a_fault_the_reset_cannot_clear_answers_503_until_a_restart() {
    hide_gpu();
    let dir = tiny_model("engine-fault-stuck");
    let mut m = ModelServer::load_with_host_pass(&dir).unwrap();
    assert_eq!(route(&get("/health"), Some(&mut m)).status, 200);
    m.break_recovery();
    let (failed, got) = exchange(&mut m, completion(), true);
    assert!(failed);
    assert!(got.starts_with("HTTP/1.1 500"), "{got}");
    assert!(m.faulted());
    let h = route(&get("/health"), Some(&mut m));
    assert_eq!(h.status, 503);
    assert!(String::from_utf8_lossy(&h.body).contains("engine fault"), "{}", String::from_utf8_lossy(&h.body));
    assert_eq!(route(&completion(), Some(&mut m)).status, 503);
    let (_, got) = exchange(&mut m, completion(), false);
    assert!(got.starts_with("HTTP/1.1 503"), "{got}");
    assert_eq!(route(&get("/nope"), Some(&mut m)).status, 404);
}
