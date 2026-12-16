//! Greedy-decode token dump for a real HF model (inference regression check).
//!
//! Loads the model in `IARA_QWEN_DIR` (read-only), runs 30 greedy decode
//! steps with the KV-cached argmax path (fused QKV decode, LM head on the last
//! prompt row), and prints the token ids and text. Compare the printed line
//! before and after a change to shared code. Skipped when the variable is unset.
//!
//! Run: `IARA_QWEN_DIR=/media/llm-data/models/qwen2.5-0.5b cargo test -p iara-train --features gpu-tests --release --test gpu_greedy_dump -- --nocapture`
#![cfg(feature = "gpu-tests")]

use iara_data::tokenizer::BpeTokenizer;
use iara_hip::dispatch::GpuContext;
use iara_nn::transformer::{Layout, NormType};
use iara_tensor::DType;
use iara_train::{create_blocks_inference, HfLoader, TransformerModel};

#[test]
fn greedy_tokens_dump() {
    let Ok(dir) = std::env::var("IARA_QWEN_DIR") else {
        println!("IARA_QWEN_DIR unset: skipped");
        return;
    };
    let loader = HfLoader::new(&dir).expect("hf loader");
    let cfg = loader.config().clone();
    let layout = Layout {
        n_layers: cfg.num_hidden_layers,
        d_model: cfg.hidden_size,
        n_heads: cfg.num_attention_heads,
        n_kv_heads: cfg.num_key_value_heads,
        d_ff: cfg.intermediate_size,
        vocab_size: cfg.vocab_size,
        max_seq_len: cfg.max_position_embeddings,
    };
    let tok = BpeTokenizer::from_file(&format!("{dir}/tokenizer.json")).expect("tokenizer");
    let weights = loader.load_weights().expect("weights");

    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let eps = cfg.rms_norm_eps as f32;
    let blocks = create_blocks_inference(&layout, NormType::RmsNorm, eps, true, DType::F32);
    let mut model = TransformerModel::new_inference(layout.clone(), blocks, NormType::RmsNorm, eps, true, DType::F32);
    let loaded = model.load_hf_weights(&weights);
    drop(weights);
    model.init_rope_cache(cfg.rope_theta as f32, &mut gpu);
    model.init_kv_cache(256.min(layout.max_seq_len), &mut gpu);
    println!("loaded {loaded} tensors");

    let prompt = "The theory of relativity explains that";
    let mut ids = tok.encode(prompt);
    let n_prompt = ids.len();
    model.reset_kv_cache();
    for _ in 0..30 {
        let next = model.forward_inference_cached_argmax(&ids, &mut gpu);
        ids.push(next);
    }
    let generated = &ids[n_prompt..];
    println!("prompt ids {:?}", &ids[..n_prompt]);
    println!("GREEDY_IDS {generated:?}");
    println!("GREEDY_TEXT {:?}", tok.decode(generated));
}
