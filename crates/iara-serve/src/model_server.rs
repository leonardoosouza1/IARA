// ============================================================================
// model_server.rs — Model serving state
// ============================================================================
// Owns the loaded model and exposes a high-level `complete()` API.
// GPU paths use `todo!()` until iara-nn has a full forward pass.
// ============================================================================

use std::path::Path;

use iara_nn::Layout;

use crate::generate::{ForwardPass, GenerateConfig};

/// Loaded model state for serving inference requests.
pub struct ModelServer {
    /// Model layout (dimensions, vocab, etc.)
    layout: Layout,
    /// Path from which weights were loaded.
    checkpoint_path: String,
    // TODO: TransformerBlock layers, embedding weights, lm_head, KV cache, etc.
}

impl ModelServer {
    /// Load a model from a safetensors checkpoint.
    ///
    /// `checkpoint_path` should point to a directory containing safetensors
    /// shard files and a config.json describing the model layout.
    pub fn load(_checkpoint_path: &Path, layout: Layout) -> Self {
        // TODO: load safetensors via iara-ckpt, allocate GPU tensors, build
        // TransformerBlock layers from weights, allocate KV cache.
        let path_str = _checkpoint_path.to_string_lossy().to_string();
        Self {
            layout,
            checkpoint_path: path_str,
        }
    }

    /// Run a completion: take a prompt string, tokenize, generate, decode.
    ///
    /// For now this is a skeleton — the actual model forward pass is `todo!()`.
    pub fn complete(&mut self, _prompt: &str, config: &GenerateConfig) -> String {
        // TODO: tokenize prompt -> token ids
        // TODO: build a ForwardPass implementation over the loaded model
        // TODO: call generate::generate() with the model
        // TODO: decode token ids back to string
        let _ = config;
        todo!("ModelServer::complete: requires tokenizer + GPU forward pass")
    }

    /// The model's layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Path from which the model was loaded.
    pub fn checkpoint_path(&self) -> &str {
        &self.checkpoint_path
    }

    /// Vocabulary size from the layout.
    pub fn vocab_size(&self) -> usize {
        self.layout.vocab_size
    }
}

/// Placeholder forward-pass implementation for a loaded model.
///
/// When the full GPU pipeline is wired up, this will own references to
/// the model weights and KV cache and call iara-nn's TransformerBlock::forward.
#[allow(dead_code)]
struct GpuForwardPass<'a> {
    server: &'a mut ModelServer,
}

#[allow(dead_code)]
impl ForwardPass for GpuForwardPass<'_> {
    fn forward(&mut self, _tokens: &[u32]) -> Vec<f32> {
        todo!("GpuForwardPass::forward: embed -> N x transformer blocks -> lm_head -> logits")
    }

    fn vocab_size(&self) -> usize {
        self.server.layout.vocab_size
    }

    fn reset(&mut self) {
        // TODO: reset KV cache
    }
}
