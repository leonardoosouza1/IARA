//! [`QuantModel`] behind the token scheduler: one model sequence per slot.

use crate::qmodel::QuantModel;
use crate::qmodel::seqs::MAX_MULTI;
use crate::token_sched::TokenEngine;

/// A quantised model serving `slots` sequences.
pub struct QuantEngine {
    model: QuantModel,
    logits: Vec<Vec<f32>>,
    rows: Vec<f32>,
    /// Seconds copying batched rows into the per-slot buffers (timed with the model's phases).
    rows_copy_s: f64,
}

impl QuantEngine {
    /// Give `model` `slots` sequences (1 to [`MAX_MULTI`]).
    pub fn new(mut model: QuantModel, slots: usize) -> Result<Self, String> {
        if slots == 0 || slots > MAX_MULTI {
            return Err(format!("slots must be 1 to {MAX_MULTI}"));
        }
        model.set_sequences(slots)?;
        let v = model.config().vocab;
        Ok(Self { model, logits: vec![vec![0.0; v]; slots], rows: vec![0.0; slots * v], rows_copy_s: 0.0 })
    }

    /// Time the phases of every batched step (see [`crate::qmodel::seqs::MultiPhases`]);
    /// reported by [`TokenEngine::phases`]. Adds one stream sync per batched step.
    pub fn time_phases(&mut self) {
        self.model.multi_phases = Some(Default::default());
    }

    /// The model.
    pub fn model(&mut self) -> &mut QuantModel {
        &mut self.model
    }
}

impl TokenEngine for QuantEngine {
    fn slots(&self) -> usize {
        self.logits.len()
    }

    fn n_ctx(&self) -> usize {
        self.model.max_seq()
    }

    fn n_vocab(&self) -> usize {
        self.model.config().vocab
    }

    fn prefill(&mut self, slot: usize, tokens: &[u32]) -> Result<(), String> {
        self.model.select(slot)?;
        if tokens.is_empty() || self.model.cache_len() + tokens.len() > self.model.max_seq() {
            return Err(format!("{} tokens do not fit after {} of {}", tokens.len(), self.model.cache_len(), self.model.max_seq()));
        }
        let v = self.model.config().vocab;
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= v) {
            return Err(format!("token {t} outside the vocabulary"));
        }
        self.model.feed(tokens);
        self.model.read_logits_into(&mut self.logits[slot])
    }

    fn step(&mut self, items: &[(usize, u32)]) -> Result<(), String> {
        let v = self.model.config().vocab;
        let n = items.len();
        if let [(s, t)] = items {
            // One sequence: the single-launch decode step is the fastest path.
            self.model.select(*s)?;
            if self.model.cache_len() >= self.model.max_seq() || *t as usize >= v {
                return Err("sequence full or token outside the vocabulary".into());
            }
            self.model.feed(&[*t]);
            return self.model.read_logits_into(&mut self.logits[*s]);
        }
        self.model.decode_batch(items, &mut self.rows[..n * v])?;
        let t = self.model.multi_phases.is_some().then(std::time::Instant::now);
        for (i, &(s, _)) in items.iter().enumerate() {
            self.logits[s].copy_from_slice(&self.rows[i * v..(i + 1) * v]);
        }
        if let Some(t) = t {
            self.rows_copy_s += t.elapsed().as_secs_f64();
        }
        Ok(())
    }

    fn phases(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        // Single-launch steps cancelled (handshake missed) and those that fell back to the
        // separate kernels, whose last bits differ.
        out.extend([("cancelled_steps", self.model.cancelled_steps as f64), ("fallback_steps", self.model.fallback_steps as f64)]);
        if let Some(p) = self.model.multi_phases {
            out.extend([
                ("batch_steps", p.steps as f64),
                ("batch_rows", p.rows as f64),
                ("batch_upload_seconds", p.upload_s),
                ("batch_queue_seconds", p.queue_s),
                ("batch_gpu_seconds", p.gpu_s),
                ("batch_logits_copy_seconds", p.copy_s),
                ("batch_rows_copy_seconds", self.rows_copy_s),
                ("fused_steps", p.fused_steps as f64),
                ("fused_rows", p.fused_rows as f64),
                ("fused_seconds", p.fused_s),
            ]);
        }
    }

    fn truncate(&mut self, slot: usize, n: usize) -> Result<(), String> {
        self.model.seq_rm(slot, n)
    }

    fn logits(&self, slot: usize) -> &[f32] {
        &self.logits[slot]
    }
}
