//! T2/T3: stress-guided sample selection on a tiny byte-level next-byte predictor.

use crate::rng::{axpy, dot, Rng};

/// Context length in bytes.
pub const CTX: usize = 8;
/// Embedding size per byte.
pub const EMB: usize = 16;
/// Concatenated input size.
pub const IN: usize = CTX * EMB;
/// Hidden width.
pub const HID: usize = 256;
/// Vocabulary (bytes).
pub const V: usize = 256;

/// Embedding + one tanh hidden layer + softmax. w1 is [IN][HID], w2 is [HID][V].
#[derive(Clone)]
pub struct Model {
    pub(crate) e: Vec<f32>,
    pub(crate) w1: Vec<f32>,
    pub(crate) b1: Vec<f32>,
    pub(crate) w2: Vec<f32>,
    pub(crate) b2: Vec<f32>,
}

impl Model {
    /// Random init: output weights small so the untrained model is near uniform (8 bits).
    pub fn new(rng: &mut Rng) -> Self {
        let mut m = Model { e: vec![0.0; V * EMB], w1: vec![0.0; IN * HID], b1: vec![0.0; HID], w2: vec![0.0; HID * V], b2: vec![0.0; V] };
        for v in m.e.iter_mut() {
            *v = rng.gauss(0.5);
        }
        let s1 = 1.0 / (IN as f32).sqrt();
        for v in m.w1.iter_mut() {
            *v = rng.gauss(s1);
        }
        for v in m.w2.iter_mut() {
            *v = rng.gauss(0.01);
        }
        m
    }

    fn nparams(&self) -> usize {
        self.e.len() + self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }
}

/// Per-sample activations kept for backward.
pub(crate) struct Act {
    pub(crate) x: Vec<f32>,
    pub(crate) h: Vec<f32>,
    pub(crate) p: Vec<f32>,
}

impl Act {
    pub(crate) fn new() -> Self {
        Act { x: vec![0.0; IN], h: vec![0.0; HID], p: vec![0.0; V] }
    }
}

/// Forward one context; returns CE in nats of `target`.
pub(crate) fn forward(m: &Model, ctx: &[u8], target: u8, a: &mut Act) -> f32 {
    for (k, &c) in ctx.iter().enumerate() {
        a.x[k * EMB..(k + 1) * EMB].copy_from_slice(&m.e[c as usize * EMB..(c as usize + 1) * EMB]);
    }
    a.h.copy_from_slice(&m.b1);
    for i in 0..IN {
        axpy(&mut a.h, a.x[i], &m.w1[i * HID..(i + 1) * HID]);
    }
    for v in a.h.iter_mut() {
        *v = v.tanh();
    }
    a.p.copy_from_slice(&m.b2);
    for k in 0..HID {
        axpy(&mut a.p, a.h[k], &m.w2[k * V..(k + 1) * V]);
    }
    let mx = a.p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut z = 0f32;
    for v in a.p.iter_mut() {
        *v = (*v - mx).exp();
        z += *v;
    }
    let invz = 1.0 / z;
    for v in a.p.iter_mut() {
        *v *= invz;
    }
    -(a.p[target as usize].max(1e-30)).ln()
}

/// Gradient buffers (same layout as Model).
pub(crate) struct Grad {
    pub(crate) e: Vec<f32>,
    pub(crate) w1: Vec<f32>,
    pub(crate) b1: Vec<f32>,
    pub(crate) w2: Vec<f32>,
    pub(crate) b2: Vec<f32>,
    pub(crate) dl: Vec<f32>,
    pub(crate) dz: Vec<f32>,
}

impl Grad {
    pub(crate) fn new() -> Self {
        Grad { e: vec![0.0; V * EMB], w1: vec![0.0; IN * HID], b1: vec![0.0; HID], w2: vec![0.0; HID * V], b2: vec![0.0; V], dl: vec![0.0; V], dz: vec![0.0; HID] }
    }
    pub(crate) fn zero(&mut self) {
        for b in [&mut self.e, &mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2] {
            b.iter_mut().for_each(|v| *v = 0.0);
        }
    }
}

/// Accumulate weight * dCE/dparams for one sample.
pub(crate) fn backward(m: &Model, ctx: &[u8], target: u8, a: &Act, wgt: f32, g: &mut Grad) {
    for v in 0..V {
        g.dl[v] = a.p[v] * wgt;
    }
    g.dl[target as usize] -= wgt;
    axpy(&mut g.b2, 1.0, &g.dl);
    for k in 0..HID {
        axpy(&mut g.w2[k * V..(k + 1) * V], a.h[k], &g.dl);
        let dh = dot(&m.w2[k * V..(k + 1) * V], &g.dl);
        g.dz[k] = dh * (1.0 - a.h[k] * a.h[k]);
    }
    axpy(&mut g.b1, 1.0, &g.dz);
    for i in 0..IN {
        axpy(&mut g.w1[i * HID..(i + 1) * HID], a.x[i], &g.dz);
        let dx = dot(&m.w1[i * HID..(i + 1) * HID], &g.dz);
        let c = ctx[i / EMB] as usize;
        g.e[c * EMB + i % EMB] += dx;
    }
}

/// Adam state over all parameters.
pub(crate) struct Adam {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    t: i32,
}

impl Adam {
    pub(crate) fn new(model: &Model) -> Self {
        let sizes = [model.e.len(), model.w1.len(), model.b1.len(), model.w2.len(), model.b2.len()];
        Adam { m: sizes.iter().map(|&n| vec![0.0; n]).collect(), v: sizes.iter().map(|&n| vec![0.0; n]).collect(), t: 0 }
    }
    pub(crate) fn step(&mut self, model: &mut Model, g: &Grad, lr: f32) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(self.t);
        let bc2 = 1.0 - b2.powi(self.t);
        let params: [(&mut Vec<f32>, &Vec<f32>); 5] =
            [(&mut model.e, &g.e), (&mut model.w1, &g.w1), (&mut model.b1, &g.b1), (&mut model.w2, &g.w2), (&mut model.b2, &g.b2)];
        for (pi, (w, gr)) in params.into_iter().enumerate() {
            let (mm, vv) = (&mut self.m[pi], &mut self.v[pi]);
            for k in 0..w.len() {
                mm[k] = b1 * mm[k] + (1.0 - b1) * gr[k];
                vv[k] = b2 * vv[k] + (1.0 - b2) * gr[k] * gr[k];
                w[k] -= lr * (mm[k] / bc1) / ((vv[k] / bc2).sqrt() + eps);
            }
        }
    }
}

/// Stress arms.
#[derive(Clone)]
pub enum Arm {
    /// (a) every sample, weight 1/B.
    Uniform,
    /// (b) LITERAL scale: weight clamp(loss/thr, 0.1, 3)/B.
    Scale,
    /// (c) only samples with loss > running mean; normalised by the count.
    Select,
    /// (d) same per-step count as Select, chosen at random from the batch.
    RandomPaired(Vec<u16>),
    /// (e) only samples with loss < running mean.
    Inverse,
    /// (f) SUGGESTION: draw the same per-step count as Select, with probability proportional to loss, and weight each
    /// draw by 1/(B*p*n) so the expected gradient equals the uniform one (unbiased importance sampling).
    Importance(Vec<u16>),
}

impl Arm {
    /// Short label.
    pub fn label(&self) -> &'static str {
        match self {
            Arm::Uniform => "a_uniform",
            Arm::Scale => "b_scale_literal",
            Arm::Select => "c_select",
            Arm::RandomPaired(_) => "d_random_paired",
            Arm::Inverse => "e_inverse",
            Arm::Importance(_) => "f_importance_SUGGESTION",
        }
    }
}

/// Run configuration.
#[derive(Clone)]
pub struct Cfg {
    pub seed: u64,
    pub steps: usize,
    pub batch: usize,
    pub lr: f32,
    pub eval_every: usize,
    pub eval_n: usize,
    /// T3: switch the training stream to the transformed text at this step.
    pub shift_at: Option<usize>,
    pub ema: f64,
}

/// One curve point.
#[derive(Clone, Debug)]
pub struct Point {
    pub step: usize,
    pub contrib: u64,
    pub bpb: f64,
    pub bpb_shift: f64,
    pub thr: f64,
}

/// Run output.
pub struct RunOut {
    pub points: Vec<Point>,
    pub counts: Vec<u16>,
    pub final_bpb: f64,
    pub final_bpb_shift: f64,
    pub untrained_bpb: f64,
    pub contrib: u64,
    pub mean_selected_frac: f64,
    pub nparams: usize,
}

/// Text corpora used by T2/T3.
pub struct Corpus {
    pub train: Vec<u8>,
    pub val: Vec<u8>,
    pub train_up: Vec<u8>,
    pub val_up: Vec<u8>,
}

/// Upper-case ASCII and Latin-1 lowercase letters encoded as UTF-8 (C3 A0..BE, except B7).
pub fn upper(b: &[u8]) -> Vec<u8> {
    let mut o = b.to_vec();
    for i in 0..o.len() {
        let c = o[i];
        if c.is_ascii_lowercase() {
            o[i] = c - 32;
        } else if i > 0 && b[i - 1] == 0xC3 && (0xA0..=0xBE).contains(&c) && c != 0xB7 {
            o[i] = c - 0x20;
        }
    }
    o
}

/// Load the first 1 MiB as train and the last 128 KiB as validation.
pub fn load(path: &str) -> Corpus {
    let all = std::fs::read(path).expect("read dataset");
    assert!(all.len() >= (1 << 20) + (128 << 10) * 2, "dataset too small");
    let train = all[..1 << 20].to_vec();
    let val = all[all.len() - (128 << 10)..].to_vec();
    let train_up = upper(&train);
    let val_up = upper(&val);
    Corpus { train, val, train_up, val_up }
}

/// Mean bits per byte over `n` evenly spaced positions of `text` (all if n >= len).
pub fn eval_bpb(m: &Model, text: &[u8], n: usize, a: &mut Act) -> f64 {
    let total = text.len() - CTX;
    let n = n.min(total);
    let stride = total as f64 / n as f64;
    let mut acc = 0f64;
    for k in 0..n {
        let p = CTX + (k as f64 * stride) as usize;
        acc += forward(m, &text[p - CTX..p], text[p], a) as f64;
    }
    acc / n as f64 / std::f64::consts::LN_2
}

/// Train one arm.
pub fn run(cfg: &Cfg, c: &Corpus, arm: &Arm) -> RunOut {
    let mut irng = Rng::new(cfg.seed.wrapping_mul(9_999_991).wrapping_add(3));
    let mut model = Model::new(&mut irng);
    let mut drng = Rng::new(cfg.seed.wrapping_mul(123_457).wrapping_add(17));
    let mut srng = Rng::new(cfg.seed.wrapping_mul(55_555).wrapping_add(29));
    let mut opt = Adam::new(&model);
    let mut g = Grad::new();
    let mut acts: Vec<Act> = (0..cfg.batch).map(|_| Act::new()).collect();
    let mut pos = vec![0usize; cfg.batch];
    let mut losses = vec![0f32; cfg.batch];
    let mut wts = vec![0f32; cfg.batch];
    let mut idx: Vec<usize> = (0..cfg.batch).collect();
    let mut ea = Act::new();
    let shift_eval = cfg.shift_at.is_some();
    let untrained_bpb = eval_bpb(&model, &c.val, cfg.eval_n, &mut ea);
    let mut points = vec![Point {
        step: 0,
        contrib: 0,
        bpb: untrained_bpb,
        bpb_shift: if shift_eval { eval_bpb(&model, &c.val_up, cfg.eval_n, &mut ea) } else { f64::NAN },
        thr: f64::NAN,
    }];
    let mut counts = Vec::with_capacity(cfg.steps);
    let mut thr: f64 = f64::NAN;
    let mut contrib: u64 = 0;
    let mut sel_frac_sum = 0f64;
    for t in 1..=cfg.steps {
        let text = match cfg.shift_at {
            Some(s) if t > s => &c.train_up,
            _ => &c.train,
        };
        for b in 0..cfg.batch {
            pos[b] = CTX + drng.below(text.len() - CTX);
        }
        let mut bmean = 0f64;
        for b in 0..cfg.batch {
            let p = pos[b];
            losses[b] = forward(&model, &text[p - CTX..p], text[p], &mut acts[b]);
            bmean += losses[b] as f64;
        }
        bmean /= cfg.batch as f64;
        if thr.is_nan() {
            thr = bmean;
        }
        let bf = cfg.batch as f32;
        wts.iter_mut().for_each(|w| *w = 0.0);
        let mut n_used = 0usize;
        match arm {
            Arm::Uniform => {
                wts.iter_mut().for_each(|w| *w = 1.0 / bf);
                n_used = cfg.batch;
            }
            Arm::Scale => {
                for b in 0..cfg.batch {
                    wts[b] = ((losses[b] as f64 / thr).clamp(0.1, 3.0) as f32) / bf;
                }
                n_used = cfg.batch;
            }
            Arm::Select | Arm::Inverse => {
                let hi = matches!(arm, Arm::Select);
                for b in 0..cfg.batch {
                    let l = losses[b] as f64;
                    if (hi && l > thr) || (!hi && l < thr) {
                        wts[b] = 1.0;
                        n_used += 1;
                    }
                }
                if n_used > 0 {
                    wts.iter_mut().for_each(|w| *w /= n_used as f32);
                }
            }
            Arm::Importance(cnt) => {
                let want = cnt[t - 1] as usize;
                let tot: f64 = losses.iter().map(|&l| l as f64).sum();
                for _ in 0..want {
                    let mut u = srng.uniform() * tot;
                    let mut k = 0;
                    while k + 1 < cfg.batch && u >= losses[k] as f64 {
                        u -= losses[k] as f64;
                        k += 1;
                    }
                    let p = losses[k] as f64 / tot;
                    wts[k] += (1.0 / (cfg.batch as f64 * p * want as f64)) as f32;
                }
                n_used = want;
            }
            Arm::RandomPaired(cnt) => {
                let want = cnt[t - 1] as usize;
                // partial Fisher-Yates
                for (k, v) in idx.iter_mut().enumerate() {
                    *v = k;
                }
                for k in 0..want {
                    let r = k + srng.below(cfg.batch - k);
                    idx.swap(k, r);
                }
                for k in 0..want {
                    wts[idx[k]] = 1.0 / want as f32;
                }
                n_used = want;
            }
        }
        counts.push(n_used as u16);
        sel_frac_sum += n_used as f64 / cfg.batch as f64;
        contrib += n_used as u64;
        thr = cfg.ema * bmean + (1.0 - cfg.ema) * thr;
        if n_used > 0 {
            g.zero();
            for b in 0..cfg.batch {
                if wts[b] != 0.0 {
                    let p = pos[b];
                    backward(&model, &text[p - CTX..p], text[p], &acts[b], wts[b], &mut g);
                }
            }
            opt.step(&mut model, &g, cfg.lr);
        }
        if t % cfg.eval_every == 0 && t != cfg.steps {
            points.push(Point {
                step: t,
                contrib,
                bpb: eval_bpb(&model, &c.val, cfg.eval_n, &mut ea),
                bpb_shift: if shift_eval { eval_bpb(&model, &c.val_up, cfg.eval_n, &mut ea) } else { f64::NAN },
                thr,
            });
        }
    }
    let final_bpb = eval_bpb(&model, &c.val, usize::MAX, &mut ea);
    let final_bpb_shift = if shift_eval { eval_bpb(&model, &c.val_up, usize::MAX, &mut ea) } else { f64::NAN };
    let sub = eval_bpb(&model, &c.val, cfg.eval_n, &mut ea);
    let sub_s = if shift_eval { eval_bpb(&model, &c.val_up, cfg.eval_n, &mut ea) } else { f64::NAN };
    points.push(Point { step: cfg.steps, contrib, bpb: sub, bpb_shift: sub_s, thr });
    RunOut {
        points,
        counts,
        final_bpb,
        final_bpb_shift,
        untrained_bpb,
        contrib,
        mean_selected_frac: sel_frac_sum / cfg.steps as f64,
        nparams: model.nparams(),
    }
}
