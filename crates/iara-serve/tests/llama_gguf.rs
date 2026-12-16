//! Llama-architecture GGUF files, tested without a Llama checkpoint.
//!
//! Rewrites a Qwen2 HuggingFace checkpoint (same block structure) as a `llama` GGUF the
//! way llama.cpp's converter does: Q and K rows permuted per head. Loading it must give
//! the logits of the original, to the bit. A second file adds `rope_freqs.weight` as in
//! Llama 3.1; run llama.cpp on it and check with `reference_tokens`.
//!
//! `IARA_HF=<qwen2 dir> IARA_VOCAB_GGUF=<any qwen gguf> IARA_SCRATCH=<dir>`, feature
//! `gpu-tests`. The files stay in IARA_SCRATCH (about 0.6 GB each for the 0.5B).
#![cfg(feature = "gpu-tests")]

use iara_ckpt::{GgufFile, GgufValue, SafetensorsFile, dequantize_to_f32};
use iara_serve::ModelServer;
use iara_serve::qpack::{QType, quantize_parallel};
use iara_train::HfLoader;
use std::path::Path;

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// Type tag and payload of a metadata value.
fn value(v: &GgufValue) -> (u32, Vec<u8>) {
    let mut b = Vec::new();
    let t = match v {
        GgufValue::U32(x) => { b.extend(x.to_le_bytes()); 4 }
        GgufValue::I32(x) => { b.extend(x.to_le_bytes()); 5 }
        GgufValue::F32(x) => { b.extend(x.to_le_bytes()); 6 }
        GgufValue::Bool(x) => { b.push(*x as u8); 7 }
        GgufValue::Str(s) => { put_str(&mut b, s); 8 }
        GgufValue::Array(a) => {
            b.extend(value(&a[0]).0.to_le_bytes());
            b.extend((a.len() as u64).to_le_bytes());
            a.iter().for_each(|x| b.extend(value(x).1));
            9
        }
        other => panic!("not needed here: {other:?}"),
    };
    (t, b)
}

/// The converter's `reshape(heads, 2, dh / 2).swapaxes(1, 2)` on rows of `cols`.
fn permute(v: &[f32], cols: usize, dh: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(v.len());
    for head in v.chunks_exact(dh * cols) {
        for j in 0..dh / 2 {
            for b in 0..2 {
                let r = b * dh / 2 + j;
                out.extend_from_slice(&head[r * cols..(r + 1) * cols]);
            }
        }
    }
    out
}

fn write_llama(hf: &str, vocab: &str, out: &Path, factors: Option<Vec<f32>>) {
    let cfg = HfLoader::new(hf).unwrap().config().clone();
    let st = SafetensorsFile::open(&Path::new(hf).join("model.safetensors")).unwrap();
    let voc = GgufFile::open(Path::new(vocab)).unwrap();
    let (d, dh) = (cfg.hidden_size, cfg.hidden_size / cfg.num_attention_heads);
    let mut meta = vec![
        ("general.architecture", GgufValue::Str("llama".into())),
        ("llama.block_count", GgufValue::U32(cfg.num_hidden_layers as u32)),
        ("llama.context_length", GgufValue::U32(4096)),
        ("llama.embedding_length", GgufValue::U32(d as u32)),
        ("llama.feed_forward_length", GgufValue::U32(cfg.intermediate_size as u32)),
        ("llama.attention.head_count", GgufValue::U32(cfg.num_attention_heads as u32)),
        ("llama.attention.head_count_kv", GgufValue::U32(cfg.num_key_value_heads as u32)),
        ("llama.attention.layer_norm_rms_epsilon", GgufValue::F32(cfg.rms_norm_eps as f32)),
        ("llama.rope.freq_base", GgufValue::F32(cfg.rope_theta as f32)),
        ("llama.rope.dimension_count", GgufValue::U32(dh as u32)),
        ("tokenizer.ggml.model", GgufValue::Str("gpt2".into())),
        ("tokenizer.ggml.pre", GgufValue::Str("llama-bpe".into())),
        ("tokenizer.ggml.add_bos_token", GgufValue::Bool(false)),
    ];
    for k in ["tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
              "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"] {
        meta.push((k, voc.metadata[k].clone()));
    }
    // (name, ggml dims, type id, bytes)
    let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
    let read = |n: &str| {
        let raw = st.tensor_data(n).unwrap();
        dequantize_to_f32(raw, iara_ckpt::GgmlType::BF16, raw.len() / 2).unwrap()
    };
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut matrix = |name: String, v: Vec<f32>, cols: usize| {
        tensors.push((name, vec![cols, v.len() / cols], 8, quantize_parallel(QType::Q8_0, &v, 6)));
    };
    matrix("token_embd.weight".into(), read("model.embed_tokens.weight"), d);
    let mut vectors = vec![("output_norm.weight".to_string(), read("model.norm.weight"))];
    for l in 0..cfg.num_hidden_layers {
        for (g, h) in [("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"),
                       ("attn_output", "self_attn.o_proj"), ("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"),
                       ("ffn_down", "mlp.down_proj")] {
            let cols = if g == "ffn_down" { cfg.intermediate_size } else { d };
            let swap = g == "attn_q" || g == "attn_k";
            let w = read(&format!("model.layers.{l}.{h}.weight"));
            matrix(format!("blk.{l}.{g}.weight"), if swap { permute(&w, cols, dh) } else { w }, cols);
            if matches!(g, "attn_q" | "attn_k" | "attn_v") {
                let b = read(&format!("model.layers.{l}.{h}.bias"));
                vectors.push((format!("blk.{l}.{g}.bias"), if swap { permute(&b, 1, dh) } else { b }));
            }
        }
        vectors.push((format!("blk.{l}.attn_norm.weight"), read(&format!("model.layers.{l}.input_layernorm.weight"))));
        vectors.push((format!("blk.{l}.ffn_norm.weight"), read(&format!("model.layers.{l}.post_attention_layernorm.weight"))));
    }
    vectors.extend(factors.map(|f| ("rope_freqs.weight".to_string(), f)));
    tensors.extend(vectors.into_iter().map(|(n, v)| (n, vec![v.len()], 0, bytes(&v))));

    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        let (t, payload) = value(v);
        put_str(&mut b, k);
        b.extend(t.to_le_bytes());
        b.extend(payload);
    }
    let mut at = 0usize;
    for (n, dims, t, data) in &tensors {
        put_str(&mut b, n);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|x| b.extend((*x as u64).to_le_bytes()));
        b.extend(t.to_le_bytes());
        b.extend((at as u64).to_le_bytes());
        at += data.len().next_multiple_of(32);
    }
    b.resize(b.len().next_multiple_of(32), 0);
    for (.., data) in &tensors {
        b.extend(data);
        b.resize(b.len().next_multiple_of(32), 0);
    }
    std::fs::write(out, b).unwrap();
}

#[test]
fn llama_layout_gives_the_same_logits() {
    let var = |k: &str| std::env::var(k);
    let (Ok(hf), Ok(vocab), Ok(dir)) = (var("IARA_HF"), var("IARA_VOCAB_GGUF"), var("IARA_SCRATCH")) else {
        eprintln!("skipped: set IARA_HF, IARA_VOCAB_GGUF and IARA_SCRATCH");
        return;
    };
    let plain = Path::new(&dir).join("as-llama-q8_0.gguf");
    write_llama(&hf, &vocab, &plain, None);
    // Real factors only touch slow dimensions, which hardly matter over a short prompt.
    // These change every dimension, so that ignoring them is visible in the logits.
    let factors = (0..32).map(|i| 1.0 + 0.15 * i as f32).collect();
    write_llama(&hf, &vocab, &Path::new(&dir).join("as-llama-ropefreqs-q8_0.gguf"), Some(factors));

    let logits = |path: &str, format: Option<&str>| {
        let mut s = ModelServer::open(Path::new(path), format, 1024).unwrap();
        let ids = s.tokenizer().encode("The river runs to the sea and the wind blows over the hills");
        let m = s.quant_mut().unwrap();
        m.step_groups = 0; // separate kernels: no dependence on what else uses the GPU
        m.feed(&ids[..ids.len() - 1]);
        m.feed(&ids[ids.len() - 1..]);
        m.read_logits()
    };
    let (a, b) = (logits(&hf, Some("q8_0")), logits(plain.to_str().unwrap(), None));
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "logits differ");
    println!("llama-layout GGUF: {} logits bit-identical to the original checkpoint", a.len());
}
