//! Does a signal read WITHOUT the target token tell where a model is about to
//! learn? A check that needs no training: it takes the model before and after a
//! run that already exists and a stronger frozen reference.
//!
//! [`measure`] writes, for every position, the loss before and after and the
//! signals of the model before. [`report`] ranks the positions by each signal and
//! gives the share of the total loss drop inside the top half and top fifth, the
//! Spearman correlation, and standard errors from a bootstrap over windows.

use std::path::{Path, PathBuf};

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_train::Rng;

use crate::checkpoint::{load_adapter, load_model};
use crate::data::{DeviceSet, TokenSet};
use crate::model::{Method, Options, QwenModel, Signals};

/// Values stored per position: loss before, KL, model entropy, reference
/// entropy, loss after.
const COLUMNS: usize = 5;

/// Measure `windows` of `set` (from window `skip` on) and write them to `out`:
/// `[seq: u32, windows: u32]`, then `COLUMNS` F32 planes of `windows * seq`.
#[allow(clippy::too_many_arguments)]
pub fn measure(model: &Path, reference: &Path, after: &Path, set: &TokenSet, skip: usize, windows: usize, opts: &Options,
               out: &Path, gpu: &mut GpuContext) -> Result<(), String> {
    let starts: Vec<i32> = set.windows.iter().skip(skip).take(windows).copied().collect();
    if starts.is_empty() { return Err(format!("no window from {skip} on")); }
    let (b, t) = (opts.batch, opts.seq);
    let dev = DeviceSet::new(set, &starts, gpu)?;
    let big = load_model(reference, Options { method: Method::Frozen, ..opts.clone() }, 0, gpu)?;
    let mut m = load_model(model, opts.clone(), 0, gpu)?;
    println!("model {}\nreference {}", m.plan.summary(), big.plan.summary());
    let signals = Signals::new(b * t)?;
    let total = starts.len() * t;
    let mut planes = vec![0.0f32; COLUMNS * total];
    let pass = |m: &mut QwenModel, planes: &mut [f32], with: bool, gpu: &mut GpuContext| -> Result<(), String> {
        for k in (0..starts.len()).step_by(b) {
            let n = b.min(starts.len() - k);
            m.compare(&dev.batch(k, n, t), with.then_some((&big, &signals)), gpu);
            let mut take = |column: usize, src: GpuPtr| unsafe {
                let o = column * total + k * t;
                gpu.copy_d2h(src, &mut planes[o..o + n * t]).map_err(|e| e.to_string())
            };
            if with {
                take(0, m.loss_rows_dev())?;
                take(1, signals.kl_dev())?;
                take(2, signals.model_entropy_dev())?;
                take(3, signals.reference_entropy_dev())?;
            } else {
                take(4, m.loss_rows_dev())?;
            }
        }
        Ok(())
    };
    pass(&mut m, &mut planes, true, gpu)?;
    load_adapter(&mut m, after, gpu)?;
    pass(&mut m, &mut planes, false, gpu)?;
    let mut raw = Vec::with_capacity(8 + 4 * planes.len());
    raw.extend_from_slice(&(t as u32).to_le_bytes());
    raw.extend_from_slice(&(starts.len() as u32).to_le_bytes());
    raw.extend(planes.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(out, raw).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{} windows written to {}", starts.len(), out.display());
    Ok(())
}

/// Positions sorted from the largest to the smallest value (ties: by position).
fn ranking(v: &[f32]) -> Vec<u32> {
    let mut i: Vec<u32> = (0..v.len() as u32).collect();
    i.sort_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]).then(a.cmp(&b)));
    i
}

/// Average rank of every element (ties share their mean rank).
fn ranks(v: &[f32]) -> Vec<f64> {
    let order = ranking(v);
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j < order.len() && v[order[j] as usize] == v[order[i] as usize] { j += 1; }
        for &k in &order[i..j] { r[k as usize] = (i + j - 1) as f64 / 2.0; }
        i = j;
    }
    r
}

/// Spearman correlation; positive when large `a` goes with large `b`.
fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let mean = (n - 1.0) / 2.0;
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| (x - mean) * (y - mean)).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// Loss drop per window, in total and inside a chosen set of positions.
struct PerWindow {
    total: Vec<f64>,
    inside: Vec<Vec<f64>>,
}

impl PerWindow {
    /// Share of the total drop for set `s`, over the windows `pick`.
    fn share(&self, s: usize, pick: &[usize]) -> f64 {
        pick.iter().map(|&w| self.inside[s][w]).sum::<f64>() / pick.iter().map(|&w| self.total[w]).sum::<f64>()
    }
}

/// Read measured files (windows are appended) and print the table.
pub fn report(files: &[PathBuf]) -> Result<(), String> {
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); COLUMNS];
    let (mut seq, mut windows) = (0usize, 0usize);
    for f in files {
        let raw = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let word = |i: usize| raw.get(4 * i..4 * i + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let (Some(t), Some(w)) = (word(0), word(1)) else { return Err(format!("{}: too short", f.display())) };
        let (t, w) = (t as usize, w as usize);
        if raw.len() != 8 + 4 * COLUMNS * t * w || (seq != 0 && seq != t) { return Err(format!("{}: unexpected size", f.display())); }
        for (c, p) in planes.iter_mut().enumerate() {
            p.extend((0..t * w).map(|i| f32::from_bits(word(2 + c * t * w + i).expect("size checked"))));
        }
        seq = t;
        windows += w;
    }
    let n = seq * windows;
    if n == 0 { return Err("nothing measured".into()); }
    let [before, kl, hs, hr, after] = &planes[..] else { unreachable!() };
    let drop: Vec<f32> = before.iter().zip(after).map(|(a, b)| a - b).collect();
    let mean = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>() / n as f64;
    println!("{windows} windows x {seq} tokens: loss {:.5} -> {:.5}, drop {:+.5} nats per token; mean KL {:.4}, entropy model {:.4} reference {:.4}",
        mean(before), mean(after), mean(&drop), mean(kl), mean(hs), mean(hr));

    let mut rng = Rng::new(17);
    let random: Vec<f32> = (0..n).map(|_| rng.f() as f32).collect();
    let gap: Vec<f32> = hs.iter().zip(hr).map(|(a, b)| a - b).collect();
    let signals: [(&str, &[f32]); 5] = [
        ("KL(reference || model)", kl), ("entropy model - reference", &gap), ("entropy of the model", hs),
        ("random positions", &random), ("own loss (reads the token: biased)", before),
    ];
    let orders: Vec<Vec<u32>> = signals.iter().map(|s| ranking(s.1)).collect();
    let drop_ranks = ranks(&drop);
    let all: Vec<usize> = (0..windows).collect();
    let resamples: Vec<Vec<usize>> = (0..1000).map(|_| (0..windows).map(|_| (rng.next_u64() % windows as u64) as usize).collect()).collect();
    let se = |v: &[f64]| { let m = v.iter().sum::<f64>() / v.len() as f64; (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() };
    let by_window = |order: &[u32]| {
        let mut w = vec![0.0f64; windows];
        for &i in order { w[i as usize / seq] += drop[i as usize] as f64; }
        w
    };
    for (label, fraction) in [("top half", 0.5), ("top fifth", 0.2)] {
        let k = (n as f64 * fraction) as usize;
        let p = PerWindow { total: by_window(&orders[0]), inside: orders.iter().map(|o| by_window(&o[..k])).collect() };
        println!("share of the loss drop inside the {label} of positions");
        for (s, (name, v)) in signals.iter().enumerate() {
            let boot: Vec<f64> = resamples.iter().map(|r| p.share(s, r)).collect();
            let diff: Vec<f64> = resamples.iter().map(|r| p.share(0, r) - p.share(s, r)).collect();
            print!("  {name:<36} {:6.1} % (se {:4.1})", 100.0 * p.share(s, &all), 100.0 * se(&boot));
            if s > 0 { print!("   KL minus this: {:+6.1} (se {:4.1})", 100.0 * (p.share(0, &all) - p.share(s, &all)), 100.0 * se(&diff)); }
            if fraction == 0.5 { print!("   Spearman {:+.3}", spearman(&ranks(v), &drop_ranks)); }
            println!();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_and_correlation() {
        assert_eq!(ranking(&[1.0, 3.0, 2.0]), [1, 2, 0]);
        assert_eq!(ranks(&[1.0, 3.0, 1.0]), [1.5, 0.0, 1.5]);
        let a = ranks(&[1.0, 2.0, 3.0, 4.0]);
        assert!((spearman(&a, &ranks(&[10.0, 20.0, 30.0, 40.0])) - 1.0).abs() < 1e-12);
        assert!((spearman(&a, &ranks(&[4.0, 3.0, 2.0, 1.0])) + 1.0).abs() < 1e-12);
    }
}
