//! Measurements of a trained checkpoint on held-out text: loss on real
//! windows, extra surprise on broken versions of the same windows, and text
//! continued from held-out prompts. Not part of the training loop.

use std::ffi::c_void;
use std::path::Path;

use iara_hip::dispatch::{GpuContext, GpuPtr};

use crate::batched::BatchInput;
use crate::config::BrasaConfig;
use crate::model::{BrasaModel, SimpleRng};
use crate::twins::{make_twin, Corruption, SentencePool};

/// Windows per forward (small: the probe can share the card with a training run).
const BATCH: usize = 4;
/// Windows per reported piece of a large held-out file.
const PIECE: usize = 256;
/// Bytes of held-out text given before a continuation.
const PROMPT: usize = 256;
/// Sampling temperature of the continuations.
const TEMPERATURE: f64 = 0.8;

/// What to measure.
#[derive(Clone, Copy, Debug)]
pub struct ProbeOptions {
    /// Broken versions per window and kind (0 = score the real windows only).
    pub draws: usize,
    /// Seed of the corruptions and of the sampling.
    pub seed: u64,
    /// Held-out prompts to continue.
    pub samples: usize,
    /// Bytes per continuation.
    pub sample_bytes: usize,
}

/// Loss in nats summed over each window of `bytes`.
fn window_losses(model: &mut BrasaModel, bytes: &[u8], dev: GpuPtr, seq_len: usize, gpu: &mut GpuContext) -> Result<Vec<f64>, String> {
    let stride = seq_len + 1;
    let mut out = Vec::with_capacity(bytes.len() / stride);
    for chunk in bytes.chunks(BATCH * stride) {
        let batch = chunk.len() / stride;
        model.upload_windows(&chunk[..batch * stride], dev, stride, batch, seq_len, gpu)?;
        let target = GpuPtr((dev.0 as usize + 1) as *mut c_void);
        model.forward_eval(&BatchInput { input: dev, target, stride, batch, seq_len }, gpu);
        out.extend(model.sample_losses(batch).iter().map(|x| *x as f64));
    }
    Ok(out)
}

/// Run every measurement and print one line per result.
pub fn run(config: BrasaConfig, memory: crate::memory::MemoryConfig, seen_in: Option<&Path>, ckpt: &Path, data: &[u8], opts: &ProbeOptions, gpu: &mut GpuContext) -> Result<(), String> {
    let seq_len = config.max_seq_len;
    let window = seq_len + 1;
    let n = data.len() / window;
    if n == 0 { return Err(format!("the held-out file is shorter than one window ({window} bytes)")); }
    if opts.samples > 0 && seq_len < PROMPT { return Err(format!("samples start from {PROMPT} bytes: windows of {seq_len} are too short")); }
    let mut model = BrasaModel::with_memory(config, memory);
    println!("{}", model.summary());
    model.init_weights(1, gpu);
    model.init_rope_cache(10000.0, gpu);
    let missing = model.load_weights(ckpt, gpu)?;
    if !missing.is_empty() { return Err(format!("the checkpoint lacks {missing:?}")); }
    if memory.keys_seen || memory.trust == crate::memory::Trust::Evidence {
        // Met addresses and their use counts are not in the checkpoint: rebuilt from the training file.
        let p = seen_in.ok_or("--memory-keys-seen and --memory-trust evidence need --seen-in <training file>")?;
        println!("addresses met in {} batches", model.build_seen(p, BATCH, gpu)?);
    }
    let dev = gpu.alloc_bytes(BATCH * window).map_err(|e| e.to_string())?;

    let real = window_losses(&mut model, &data[..n * window], dev, seq_len, gpu)?;
    let bits = |nats: f64| nats / seq_len as f64 / std::f64::consts::LN_2;
    println!("probe real | windows {n} | bpb {:.6}", bits(real.iter().sum::<f64>() / n as f64));

    for (p, piece) in real.chunks(PIECE).enumerate().filter(|_| n > PIECE) {
        println!("piece {p} | windows {} | bpb {:.6}", piece.len(), bits(piece.iter().sum::<f64>() / piece.len() as f64));
    }
    mechanism(&mut model, &data[..n * window], dev, seq_len, opts.draws > 0, gpu)?;

    let pool = if opts.draws > 0 { SentencePool::new(data, window) } else { SentencePool::new(&[], window) };
    for kind in Corruption::PROBED.into_iter().filter(|_| opts.draws > 0) {
        let mut rng = SimpleRng::new(opts.seed ^ (kind as u64 + 1) << 32);
        let (mut bytes, mut source) = (Vec::new(), Vec::new());
        let mut twin = vec![0u8; window];
        for _ in 0..opts.draws {
            for k in 0..n {
                if make_twin(data, window, k, kind, Some(&pool), &mut rng, &mut twin) {
                    bytes.extend_from_slice(&twin);
                    source.push(k);
                }
            }
        }
        if source.is_empty() { println!("probe {} | pairs 0", kind.name()); continue; }
        let gaps: Vec<f64> = window_losses(&mut model, &bytes, dev, seq_len, gpu)?.iter()
            .zip(&source).map(|(l, &k)| l - real[k]).collect();
        let c = gaps.len() as f64;
        let mean = gaps.iter().sum::<f64>() / c;
        let sd = (gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / (c - 1.0).max(1.0)).sqrt();
        let mut sorted = gaps.clone();
        sorted.sort_by(f64::total_cmp);
        println!("probe {} | pairs {} | gap {mean:.4} nats/window | se {:.4} | median {:.4} | gap {:.6} bpb | twin worse {:.4}",
            kind.name(), gaps.len(), sd / c.sqrt(), sorted[gaps.len() / 2], bits(mean),
            gaps.iter().filter(|g| **g > 0.0).count() as f64 / c);
    }
    if opts.samples > 0 { sample(&mut model, data, n, window, opts, dev, gpu)?; }
    model.forget_windows(dev, gpu);
    unsafe { gpu.free(dev).map_err(|e| e.to_string())?; }
    Ok(())
}

/// Where in the window the loss is, and what the liquid gates do on real text.
///
/// - `position`: loss in bits per byte for positions `[2^(k-1), 2^k)`, then the
///   second half of the window in four equal parts.
/// - `gates`: per block, channels counted by the time constant of their mean
///   gate, `tau = -1 / ln(1 - mean a)`, in powers of two; the same count at
///   the start of training; how much the gate moves in time (median over the
///   channels of the standard deviation of the logit) and how often it opens
///   (share of steps with `a > 0.5` in channels that started with tau >= 8).
fn mechanism(model: &mut BrasaModel, data: &[u8], dev: GpuPtr, seq_len: usize, gates: bool, gpu: &mut GpuContext) -> Result<(), String> {
    let stride = seq_len + 1;
    let s = model.config.liquid_dim();
    let blocks: Vec<usize> = (0..model.config.n_layers).filter(|&i| gates && model.config.is_liquid(i) && !model.config.liquid_frozen).collect();
    let mut by_pos = vec![0.0f64; seq_len];
    // Per block and channel: sums of a, logit, logit^2 and open steps.
    let mut sums = vec![[0.0f64; 4]; blocks.len() * s];
    for chunk in data.chunks(BATCH * stride) {
        let batch = chunk.len() / stride;
        model.upload_windows(&chunk[..batch * stride], dev, stride, batch, seq_len, gpu)?;
        let target = GpuPtr((dev.0 as usize + 1) as *mut c_void);
        model.forward_eval(&BatchInput { input: dev, target, stride, batch, seq_len }, gpu);
        for (i, l) in model.row_losses(batch * seq_len).iter().enumerate() { by_pos[i % seq_len] += *l as f64; }
        for (k, &blk) in blocks.iter().enumerate() {
            let rows = model.liquid_projection(blk, batch * seq_len);
            let sums = &mut sums[k * s..(k + 1) * s];
            for row in rows.chunks_exact(3 * s) {
                for (acc, &l) in sums.iter_mut().zip(&row[2 * s..]) {
                    let l = l as f64;
                    *acc = [acc[0] + 1.0 / (1.0 + (-l).exp()), acc[1] + l, acc[2] + l * l, acc[3] + (l > 0.0) as u8 as f64];
                }
            }
        }
    }
    let windows = (data.len() / stride) as f64;
    let mean = |a: usize, b: usize| by_pos[a..b].iter().sum::<f64>() / ((b - a) as f64 * windows) / std::f64::consts::LN_2;
    let mut edges = vec![0usize, 1];
    while edges.last().unwrap() * 2 <= seq_len / 2 { edges.push(edges.last().unwrap() * 2); }
    edges.extend((5..=8).map(|q| seq_len * q / 8));
    let text: Vec<String> = edges.windows(2).map(|e| format!("{}-{} {:.4}", e[0], e[1] - 1, mean(e[0], e[1]))).collect();
    println!("position | {}", text.join(" | "));

    let steps = windows * seq_len as f64;
    let bins = |taus: &mut dyn Iterator<Item = f64>| -> String {
        let mut h = [0usize; 12];
        for t in taus { h[t.max(1.0).log2().round().clamp(0.0, 11.0) as usize] += 1; }
        h.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" ")
    };
    let tau = |a: f64| -1.0 / (1.0 - a).ln();
    let logistic = |l: f64| 1.0 / (1.0 + (-l).exp());
    let start: Vec<f64> = (0..s).map(|c| tau(logistic(model.config.liquid_bias(c) as f64))).collect();
    if !blocks.is_empty() {
        println!("gates tau bins      | 1 2 4 8 16 32 64 128 256 512 1024 2048+");
        println!("gates start         | {}", bins(&mut start.iter().copied()));
    }
    for (k, blk) in blocks.iter().enumerate() {
        let ch = &sums[k * s..(k + 1) * s];
        let mut sd: Vec<f64> = ch.iter().map(|c| (c[2] / steps - (c[1] / steps).powi(2)).max(0.0).sqrt()).collect();
        sd.sort_by(f64::total_cmp);
        let slow: Vec<f64> = ch.iter().zip(&start).filter(|x| *x.1 >= 8.0).map(|x| x.0[3] / steps).collect();
        println!("gates block {blk:<2} end    | {} | logit sd {:.3} | open {:.4} of steps in channels that started at tau >= 8",
            bins(&mut ch.iter().map(|c| tau(c[0] / steps))), sd[s / 2], slow.iter().sum::<f64>() / slow.len() as f64);
    }
    Ok(())
}

/// Continue evenly spaced held-out prompts, `BATCH` at a time.
fn sample(model: &mut BrasaModel, data: &[u8], n: usize, window: usize, opts: &ProbeOptions, dev: GpuPtr, gpu: &mut GpuContext) -> Result<(), String> {
    let max_seq = window - 1;
    let total = (PROMPT + opts.sample_bytes).min(max_seq);
    let mut rng = SimpleRng::new(opts.seed ^ 0x7361_6d70);
    let mut row = vec![0.0f32; 256];
    for first in (0..opts.samples).step_by(BATCH) {
        let b = BATCH.min(opts.samples - first);
        // One buffer of b rows; position t of a row depends only on bytes up to t.
        let mut text = vec![b' '; b * window];
        let at = |k: usize| (first + k) * n / opts.samples * window;
        for k in 0..b { text[k * window..k * window + PROMPT].copy_from_slice(&data[at(k)..at(k) + PROMPT]); }
        for len in PROMPT..total {
            let seq_len = len.next_multiple_of(128).min(max_seq);
            model.upload_windows(&text, dev, window, b, seq_len, gpu)?;
            model.forward_eval(&BatchInput {
                input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: window, batch: b, seq_len,
            }, gpu);
            for k in 0..b {
                model.logits_row(k * seq_len + len - 1, &mut row, gpu);
                text[k * window + len] = draw(&row, &mut rng);
            }
        }
        for k in 0..b {
            let t = &text[k * window..k * window + total];
            println!("--- sample {} | held-out window {} ---\n[prompt] {}\n[model]  {}", first + k, at(k) / window,
                String::from_utf8_lossy(&t[..PROMPT]), String::from_utf8_lossy(&t[PROMPT..]));
        }
    }
    Ok(())
}

/// One byte from `softmax(logits / TEMPERATURE)`.
pub(crate) fn draw(logits: &[f32], rng: &mut SimpleRng) -> u8 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f64> = logits.iter().map(|x| ((x - max) as f64 / TEMPERATURE).exp()).collect();
    let mut u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * p.iter().sum::<f64>();
    for (v, q) in p.iter().enumerate() {
        u -= q;
        if u < 0.0 { return v as u8; }
    }
    b' '
}
