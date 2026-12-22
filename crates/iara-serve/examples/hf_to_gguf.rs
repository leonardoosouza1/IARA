//! Convert a HuggingFace Qwen2 / Qwen2.5 directory to a GGUF file in llama.cpp's layout.
//!
//! ```text
//! hf_to_gguf <hf dir> <out.gguf> --type bf16|f16|q8_0|q4_0|q5_0|q5_k --tokenizer-from <file.gguf>
//! ```
//!
//! Matrices get `--type` (a K type falls back to Q5_0 / Q8_0 when a row is not a
//! multiple of 256, like llama.cpp's fallback for Q4_K / Q6_K); norms and biases are F32.
//! The `tokenizer.*` keys are copied from another GGUF file of the same tokenizer
//! family. Tensors are converted and written one at a time, in pieces of 4096 rows, so
//! host memory stays small whatever the model size. A BF16 or F16 output is a valid
//! input for llama.cpp's `llama-quantize`.

use std::io::{BufWriter, Write};
use std::path::Path;

use iara_ckpt::{GgmlType, GgufBuilder, GgufFile, GgufValue, SafetensorsFile, SfDType, dequantize_to_f32};
use iara_serve::qpack::{QType, quantize_rows};
use iara_train::HfModelConfig;

/// GGUF name of a HuggingFace tensor name.
fn gguf_name(hf: &str) -> Option<String> {
    match hf {
        "model.embed_tokens.weight" => return Some("token_embd.weight".into()),
        "model.norm.weight" => return Some("output_norm.weight".into()),
        "lm_head.weight" => return Some("output.weight".into()),
        _ => {}
    }
    let rest = hf.strip_prefix("model.layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    let (module, kind) = tail.rsplit_once('.')?;
    let m = match module {
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        "input_layernorm" => "attn_norm",
        "post_attention_layernorm" => "ffn_norm",
        _ => return None,
    };
    Some(format!("blk.{layer}.{m}.{kind}"))
}

fn to_f32(dtype: SfDType, raw: &[u8]) -> Vec<f32> {
    let (t, w) = match dtype {
        SfDType::F32 => (GgmlType::F32, 4),
        SfDType::BF16 => (GgmlType::BF16, 2),
        SfDType::F16 => (GgmlType::F16, 2),
        #[allow(unreachable_patterns)]
        other => panic!("unsupported dtype {other:?}"),
    };
    dequantize_to_f32(raw, t, raw.len() / w).expect("whole elements")
}

fn encode(ty: GgmlType, x: &[f32]) -> Vec<u8> {
    match ty {
        GgmlType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::F16 => x.iter().flat_map(|v| iara_ckpt::f32_to_f16(*v).to_le_bytes()).collect(),
        GgmlType::BF16 => quantize_rows(QType::BF16, x),
        GgmlType::Q8_0 => quantize_rows(QType::Q8_0, x),
        GgmlType::Q4_0 => quantize_rows(QType::Q4_0, x),
        GgmlType::Q5_0 => quantize_rows(QType::Q5_0, x),
        GgmlType::Q5K => quantize_rows(QType::Q5K, x),
        other => panic!("no encoder for {other:?}"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let (Some(dir), Some(out), Some(ty), Some(tok)) = (args.get(1), args.get(2), opt("--type"), opt("--tokenizer-from")) else {
        eprintln!("usage: hf_to_gguf <hf dir> <out.gguf> --type bf16|f16|q8_0|q4_0|q5_0|q5_k --tokenizer-from <file.gguf>");
        std::process::exit(2);
    };
    let target = match ty.as_str() {
        "bf16" => GgmlType::BF16,
        "f16" => GgmlType::F16,
        "q8_0" => GgmlType::Q8_0,
        "q4_0" => GgmlType::Q4_0,
        "q5_0" => GgmlType::Q5_0,
        "q5_k" => GgmlType::Q5K,
        _ => panic!("unknown --type {ty}"),
    };
    let dir = Path::new(dir);
    let cfg = HfModelConfig::from_file(&dir.join("config.json").to_string_lossy()).expect("config.json");
    assert!(cfg.model_type == "qwen2", "only qwen2 checkpoints are converted (got {})", cfg.model_type);
    let mut shards: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    shards.sort();
    let shards: Vec<SafetensorsFile> = shards.iter().map(|p| SafetensorsFile::open(p).unwrap()).collect();

    let mut b = GgufBuilder::new();
    let a = "qwen2";
    b.set("general.architecture", GgufValue::Str(a.into()))
        .set("general.name", GgufValue::Str(dir.file_name().unwrap().to_string_lossy().into_owned()))
        .set(&format!("{a}.block_count"), GgufValue::U32(cfg.num_hidden_layers as u32))
        .set(&format!("{a}.context_length"), GgufValue::U32(cfg.max_position_embeddings as u32))
        .set(&format!("{a}.embedding_length"), GgufValue::U32(cfg.hidden_size as u32))
        .set(&format!("{a}.feed_forward_length"), GgufValue::U32(cfg.intermediate_size as u32))
        .set(&format!("{a}.attention.head_count"), GgufValue::U32(cfg.num_attention_heads as u32))
        .set(&format!("{a}.attention.head_count_kv"), GgufValue::U32(cfg.num_key_value_heads as u32))
        .set(&format!("{a}.rope.freq_base"), GgufValue::F32(cfg.rope_theta as f32))
        .set(&format!("{a}.attention.layer_norm_rms_epsilon"), GgufValue::F32(cfg.rms_norm_eps as f32));
    let donor = GgufFile::open(Path::new(&tok)).expect("tokenizer GGUF");
    let mut keys: Vec<_> = donor.metadata.keys().filter(|k| k.starts_with("tokenizer.")).cloned().collect();
    keys.sort();
    for k in keys {
        b.set(&k, donor.metadata[&k].clone());
    }

    // (gguf name, shard, hf name, rows, cols, type)
    let mut plan = Vec::new();
    let mut names: Vec<(usize, String)> =
        shards.iter().enumerate().flat_map(|(i, s)| s.tensor_names().into_iter().map(move |n| (i, n))).collect();
    names.sort_by_key(|(_, n)| {
        // llama.cpp order: token_embd, layers in order, output_norm, output.
        let g = gguf_name(n).unwrap_or_default();
        let layer = g.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|l| l.parse::<usize>().ok());
        (match (g.as_str(), layer) {
            ("token_embd.weight", _) => 0,
            (_, Some(l)) => 1 + l,
            _ => usize::MAX,
        }, g)
    });
    let mut fallbacks = 0;
    for (si, hf) in names {
        let Some(g) = gguf_name(&hf) else {
            eprintln!("skipping {hf}");
            continue;
        };
        let info = shards[si].tensor_info(&hf).unwrap();
        let (rows, cols) = match info.shape.as_slice() {
            [n] => (1, *n),
            [r, c] => (*r, *c),
            s => panic!("{hf}: shape {s:?}"),
        };
        let mut t = if info.shape.len() == 2 { target } else { GgmlType::F32 };
        if cols % t.block_size() != 0 {
            t = match t {
                GgmlType::Q5K => GgmlType::Q5_0,
                _ => GgmlType::Q8_0,
            };
            fallbacks += 1;
        }
        let shape: Vec<u64> = if info.shape.len() == 2 { vec![cols as u64, rows as u64] } else { vec![cols as u64] };
        b.add_tensor(&g, &shape, t).unwrap();
        plan.push((si, hf, rows, cols, t));
    }

    let file = std::fs::File::create(out).expect("create output");
    let mut w = BufWriter::with_capacity(8 << 20, file);
    b.write(&mut w, |i, sink| {
        let (si, hf, rows, cols, t) = &plan[i];
        let info = shards[*si].tensor_info(hf).unwrap();
        let raw = shards[*si].tensor_data(hf).unwrap();
        let width = info.byte_len() / (rows * cols);
        for r0 in (0..*rows).step_by(4096) {
            let r1 = (r0 + 4096).min(*rows);
            let x = to_f32(info.dtype, &raw[r0 * cols * width..r1 * cols * width]);
            sink.write_all(&encode(*t, &x))?;
        }
        Ok(())
    })
    .expect("write GGUF");
    w.flush().unwrap();
    let (peak, _, _) = iara_serve::qmodel::host_memory_mb();
    println!("{out}: {} tensors ({fallbacks} with a fallback type), host peak {peak:.0} MB", plan.len());
}
