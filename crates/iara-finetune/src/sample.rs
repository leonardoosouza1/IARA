//! Greedy continuations through the engine's inference path.

use std::path::Path;

use iara_hip::dispatch::GpuContext;
use iara_nn::transformer::{Layout, NormType};
use iara_tensor::DType;
use iara_train::{create_blocks_inference, HfLoader, TransformerModel};

use crate::data::ChatTemplate;
use iara_data::tokenizer::BpeTokenizer;

/// The inference model of a Hugging Face directory (F32).
pub struct Sampler {
    /// The engine's inference model.
    pub model: TransformerModel,
    /// Tokenizer of the directory.
    pub tok: BpeTokenizer,
    max_seq: usize,
}

impl Sampler {
    /// Load a model directory for sequences of at most `max_seq` tokens.
    pub fn load(dir: &Path, max_seq: usize, gpu: &mut GpuContext) -> Result<Self, String> {
        let loader = HfLoader::new(&dir.to_string_lossy()).map_err(|e| e.to_string())?;
        let c = loader.config().clone();
        let layout = Layout {
            n_layers: c.num_hidden_layers, d_model: c.hidden_size, n_heads: c.num_attention_heads, n_kv_heads: c.num_key_value_heads,
            d_ff: c.intermediate_size, vocab_size: c.vocab_size, max_seq_len: max_seq.min(c.max_position_embeddings),
        };
        let eps = c.rms_norm_eps as f32;
        let blocks = create_blocks_inference(&layout, NormType::RmsNorm, eps, true, DType::F32);
        let mut model = TransformerModel::new_inference(layout, blocks, NormType::RmsNorm, eps, true, DType::F32);
        model.load_hf_weights(&loader.load_weights().map_err(|e| e.to_string())?);
        model.init_rope_cache(c.rope_theta as f32, gpu);
        model.init_kv_cache(max_seq, gpu);
        Ok(Self { model, tok: crate::tokenizer::load(dir)?, max_seq })
    }

    /// Greedy continuation of `prompt` (as plain text, or as a chat turn).
    pub fn greedy(&mut self, prompt: &str, n: usize, chat: Option<&ChatTemplate>, gpu: &mut GpuContext) -> String {
        let mut ids = match chat { Some(c) => c.prompt(&self.tok, None, prompt), None => self.tok.encode_ordinary(prompt) };
        let start = ids.len();
        let stop = [self.tok.special_token_id("<|endoftext|>"), self.tok.special_token_id("<|im_end|>")];
        self.model.reset_kv_cache();
        while ids.len() < self.max_seq && ids.len() < start + n {
            let next = self.model.forward_inference_cached_argmax(&ids, gpu);
            if stop.contains(&Some(next)) { break; }
            ids.push(next);
        }
        self.tok.decode(&ids[start..])
    }
}
