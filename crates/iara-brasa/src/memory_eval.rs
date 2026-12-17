//! Evaluation of BRASA checkpoints with byte-addressed let mem = self.memory.as_mut().ok_or("no memory in this model")?;emories.
//!
//! Counts are not stored in checkpoints: they are a function of the training
//! file, so they are rebuilt by feeding its batches in the training order.

use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;

use iara_hip::dispatch::{GpuContext, GpuPtr};

use crate::batched::BatchInput;
use crate::config::BrasaConfig;
use crate::model::BrasaModel;

fn at(p: GpuPtr, bytes: usize) -> GpuPtr {
    GpuPtr((p.0 as usize + bytes) as *mut c_void)
}

/// Windows `[k, k + b)` of a device buffer of `T + 1` byte windows.
fn window_batch(dev: GpuPtr, k: usize, b: usize, t: usize) -> BatchInput {
    let p = at(dev, k * (t + 1));
    BatchInput { input: p, target: at(p, 1), stride: t + 1, batch: b, seq_len: t }
}

impl BrasaModel {
    /// Fill the count memory with the batches of a training file, in training
    /// order, and freeze it. Returns the number of batches.
    pub fn build_counts(&mut self, path: &Path, batch: usize, gpu: &mut GpuContext) -> Result<usize, String> {
        self.memory.as_ref().filter(|m| m.counts.is_some()).ok_or("no count memory in this model")?;
        let n = self.replay(path, batch, gpu, crate::memory::Memory::replay_counts)?;
        self.memory.as_mut().expect("memory").frozen = true;
        Ok(n)
    }

    /// Mark every table address of a training file as met (`keys_seen`).
    pub fn build_seen(&mut self, path: &Path, batch: usize, gpu: &mut GpuContext) -> Result<usize, String> {
        self.replay(path, batch, gpu, crate::memory::Memory::replay_seen)
    }

    fn replay(&mut self, path: &Path, batch: usize, gpu: &mut GpuContext,
              step: fn(&mut crate::memory::Memory, &BatchInput, &mut GpuContext)) -> Result<usize, String> {
        let t = self.config.max_seq_len;
        let mem = self.memory.as_mut().ok_or("no memory in this model")?;
        let data = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let windows = data.len() / (t + 1);
        let dev = gpu.alloc_bytes(data.len()).map_err(|e| format!("alloc corpus: {e}"))?;
        unsafe { gpu.copy_h2d_bytes(&data, dev).map_err(|e| format!("H2D corpus: {e}"))?; }
        for k in (0..windows).step_by(batch) {
            step(mem, &window_batch(dev, k, batch.min(windows - k), t), gpu);
        }
        gpu.synchronize().map_err(|e| e.to_string())?;
        unsafe { gpu.free(dev).map_err(|e| e.to_string())?; }
        Ok(windows.div_ceil(batch))
    }

    /// For every held-out position, which of its three table addresses (bit k)
    /// occur somewhere in the training file. Compares row and tag (47 bits).
    pub fn known_addresses(&mut self, train: &[u8], held: &[u8], batch: usize, gpu: &mut GpuContext) -> Result<Vec<u8>, String> {
        let t = self.config.max_seq_len;
        self.ensure_batch(batch, t, 1, gpu);
        let mem = self.memory.as_ref().filter(|m| m.tables.is_some()).ok_or("no address tables in this model")?;
        let each = |data: &[u8], gpu: &mut GpuContext, f: &mut dyn FnMut(usize, usize, u64)| -> Result<(), String> {
            let dev = gpu.alloc_bytes(batch * (t + 1)).map_err(|e| format!("alloc windows: {e}"))?;
            for (c, chunk) in data.chunks(batch * (t + 1)).enumerate() {
                let b = chunk.len() / (t + 1);
                if b == 0 { break; }
                unsafe { gpu.copy_h2d_bytes(&chunk[..b * (t + 1)], dev).map_err(|e| format!("H2D windows: {e}"))?; }
                let rows = mem.debug_rows(&window_batch(dev, 0, b, t), gpu);
                let tags = mem.debug_tags(b * t, gpu);
                for (i, (r, g)) in rows.iter().zip(&tags).enumerate() {
                    f(c * batch * t + i / crate::memory::KEYS, i % crate::memory::KEYS, (*r as u64) << 32 | *g as u64);
                }
            }
            unsafe { gpu.free(dev).map_err(|e| e.to_string()) }
        };
        let mut wanted: [HashSet<u64>; crate::memory::KEYS] = Default::default();
        each(held, gpu, &mut |_, k, a| { wanted[k].insert(a); })?;
        let mut found: [HashSet<u64>; crate::memory::KEYS] = Default::default();
        each(train, gpu, &mut |_, k, a| if wanted[k].contains(&a) { found[k].insert(a); })?;
        let mut out = vec![0u8; held.len() / (t + 1) * t];
        each(held, gpu, &mut |i, k, a| out[i] |= (found[k].contains(&a) as u8) << k)?;
        Ok(out)
    }

    /// Loss (nats) of every predicted byte of `bytes`, cut in windows of `T + 1`.
    /// With `alpha`, also the coefficient of the count memory at each of them.
    pub fn position_losses(&mut self, bytes: &[u8], batch: usize, mut alpha: Option<&mut Vec<f32>>, gpu: &mut GpuContext) -> Result<Vec<f32>, String> {
        let t = self.config.max_seq_len;
        let windows = bytes.len() / (t + 1);
        let dev = gpu.alloc_bytes(bytes.len()).map_err(|e| format!("alloc held-out data: {e}"))?;
        self.upload_windows(bytes, dev, t + 1, windows, t, gpu)?;
        self.ensure_batch(batch, t, 1, gpu);
        let mut out = vec![0.0f32; windows * t];
        for k in (0..windows).step_by(batch) {
            let b = batch.min(windows - k);
            self.eval_rows(&window_batch(dev, k, b, t), &mut out[k * t..(k + b) * t], None, gpu);
            // Online scoring: the windows just scored enter the counts before the next ones.
            if let Some(m) = self.memory.as_ref().filter(|m| m.online) {
                m.add_counts(&window_batch(dev, k, b, t), GpuPtr::null(), gpu);
            }
            if let (Some(a), Some(c)) = (alpha.as_deref_mut(), self.memory.as_ref().and_then(|m| m.counts.as_ref())) {
                a.extend_from_slice(&c.alpha.to_host_f32().map_err(|e| e.to_string())?[..b * t]);
            }
        }
        self.forget_windows(dev, gpu);
        unsafe { gpu.free(dev).map_err(|e| e.to_string())?; }
        Ok(out)
    }

    /// Sample `n` bytes after `prompt`. Contexts longer than `T` keep their last `T` bytes.
    pub fn sample_bytes(&mut self, prompt: &[u8], n: usize, temperature: f32, seed: u64, gpu: &mut GpuContext) -> Result<Vec<u8>, String> {
        let t = self.config.max_seq_len;
        let dev = gpu.alloc_bytes(t).map_err(|e| format!("alloc context: {e}"))?;
        let mut rng = crate::model::SimpleRng::new(seed);
        let mut text = prompt.to_vec();
        let mut rows = vec![0.0f32; t];
        let mut logits = vec![0.0f32; BrasaConfig::VOCAB_SIZE];
        for _ in 0..n {
            let ctx = &text[text.len().saturating_sub(t)..];
            self.upload_windows(ctx, dev, ctx.len(), 1, ctx.len(), gpu)?;
            // The target only feeds the (unused) loss.
            let io = BatchInput { input: dev, target: dev, stride: ctx.len(), batch: 1, seq_len: ctx.len() };
            self.eval_rows(&io, &mut rows, Some(&mut logits), gpu);
            let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f64> = logits.iter().map(|&x| (((x - top) / temperature) as f64).exp()).collect();
            let mut u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * p.iter().sum::<f64>();
            let pick = p.iter().position(|&x| { u -= x; u < 0.0 }).unwrap_or(b' ' as usize);
            text.push(pick as u8);
        }
        self.forget_windows(dev, gpu);
        unsafe { gpu.free(dev).map_err(|e| e.to_string())?; }
        Ok(text)
    }
}

/// For every predicted position of `held`, whether the `order` bytes before
/// the target occur (inside one window, with a next byte) in `train`. Exact, no hashing of contexts.
pub fn seen_contexts(train: &[u8], held: &[u8], t: usize, order: usize) -> Vec<bool> {
    assert!(order <= 8);
    let key = |s: &[u8]| s.iter().fold(0u64, |h, &b| h << 8 | b as u64);
    let each = |data: &[u8], f: &mut dyn FnMut(usize, Option<u64>)| {
        for (w, win) in data.chunks_exact(t + 1).enumerate() {
            for i in 0..t {
                f(w * t + i, (i + 1 >= order).then(|| key(&win[i + 1 - order..=i])));
            }
        }
    };
    let mut wanted = HashSet::new();
    each(held, &mut |_, k| { wanted.extend(k); });
    let mut found = HashSet::new();
    each(train, &mut |_, k| { if let Some(k) = k.filter(|k| wanted.contains(k)) { found.insert(k); } });
    let mut out = vec![false; held.len() / (t + 1) * t];
    each(held, &mut |i, k| out[i] = k.is_some_and(|k| found.contains(&k)));
    out
}

/// For every position of `text`, the length of the longest run starting there
/// that also occurs in `corpus` (0 when shorter than 12 bytes). Copying check of sampled text.
pub fn copied_runs(text: &[u8], corpus: &[u8]) -> Vec<usize> {
    const K: usize = 12;
    let mut at: std::collections::HashMap<&[u8], Vec<usize>> = Default::default();
    for (i, w) in text.windows(K).enumerate() { at.entry(w).or_default().push(i); }
    let mut best = vec![0; text.len()];
    for (j, w) in corpus.windows(K).enumerate() {
        let Some(starts) = at.get(w) else { continue };
        for &i in starts {
            let n = text[i..].iter().zip(&corpus[j..]).take_while(|(a, b)| a == b).count();
            best[i] = best[i].max(n);
        }
    }
    best
}

/// Mean bits per byte over the positions where `keep` holds, and their number.
pub fn bits_where(loss: &[f32], keep: impl Fn(usize) -> bool) -> (f64, usize) {
    let (mut s, mut n) = (0.0f64, 0usize);
    for (i, &l) in loss.iter().enumerate() {
        if keep(i) { s += l as f64; n += 1; }
    }
    (s / n.max(1) as f64 / std::f64::consts::LN_2, n)
}

/// Kind of the byte to predict: 0 = a pin, 1 = first letter after a pin, 2 = letter inside a word.
pub fn target_kinds(held: &[u8], t: usize) -> Vec<u8> {
    let letter = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    held.chunks_exact(t + 1).flat_map(|w| (0..t).map(move |i| match (letter(w[i]), letter(w[i + 1])) {
        (_, false) => 0,
        (false, true) => 1,
        (true, true) => 2,
    })).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seen_contexts_is_exact() {
        // Windows of 5 bytes (T = 4), order 3: contexts end at i = 2, 3.
        let seen = seen_contexts(b"abcdeXYZWV", b"abcXX.bcde", 4, 3);
        assert_eq!(seen, [false, false, true, false, false, false, false, true]);
        let (b, n) = bits_where(&[std::f32::consts::LN_2, 5.0], |i| i == 0);
        assert!((b - 1.0).abs() < 1e-6 && n == 1);
        let runs = copied_runs(b"xx0123456789abcYY", b"..0123456789abc..");
        assert_eq!((runs[1], runs[2], runs[3], runs[4]), (0, 13, 12, 0));
        assert_eq!(target_kinds(b"a bc.", 4), [0, 1, 2, 0]);
    }
}
