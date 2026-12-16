//! Round 2 stress forms: S1 reducible surprise (NLL - own entropy), S2 excess loss over a count reference,
//! S3 global regime-change alarm that boosts the learning rate; plus the learnability calibration test.

use crate::rng::Rng;
use crate::t2::{backward, eval_bpb, forward, Act, Adam, Corpus, Grad, Model, CTX, V};

/// Interpolated trigram/bigram/unigram count model with leave-one-out evaluation.
pub struct RefModel {
    c1: Vec<u32>,
    n: u64,
    c2: Vec<u32>,
    c2t: Vec<u32>,
    c3: Vec<u32>,
    c3t: Vec<u32>,
    k: f64,
}

impl RefModel {
    /// Count all trigrams of the given texts.
    pub fn build(texts: &[&[u8]]) -> Self {
        let mut r = RefModel { c1: vec![0; V], n: 0, c2: vec![0; V * V], c2t: vec![0; V], c3: vec![0; V * V * V], c3t: vec![0; V * V], k: 4.0 };
        for t in texts {
            for p in 2..t.len() {
                let (a, b, x) = (t[p - 2] as usize, t[p - 1] as usize, t[p] as usize);
                r.c1[x] += 1;
                r.n += 1;
                r.c2[b * V + x] += 1;
                r.c2t[b] += 1;
                r.c3[(a * V + b) * V + x] += 1;
                r.c3t[a * V + b] += 1;
            }
        }
        r
    }

    /// NLL in nats of x after (a, b), with this occurrence removed from the counts (leave-one-out).
    pub fn nll_loo(&self, a: u8, b: u8, x: u8) -> f64 {
        let (a, b, x) = (a as usize, b as usize, x as usize);
        let p1 = (self.c1[x].saturating_sub(1) as f64 + 1.0) / ((self.n - 1) as f64 + V as f64);
        let p2 = (self.c2[b * V + x].saturating_sub(1) as f64 + self.k * p1) / (self.c2t[b].saturating_sub(1) as f64 + self.k);
        let p3 = (self.c3[(a * V + b) * V + x].saturating_sub(1) as f64 + self.k * p2) / (self.c3t[a * V + b].saturating_sub(1) as f64 + self.k);
        -p3.ln()
    }
}

/// Interpolated trigram model whose counts grow with the stream (no leave-one-out needed: a sample is scored
/// before it is added).
pub struct OnlineRef {
    c1: Vec<u32>,
    n: u64,
    c2: Vec<u32>,
    c2t: Vec<u32>,
    c3: Vec<u32>,
    c3t: Vec<u32>,
    k: f64,
}

impl OnlineRef {
    /// Empty counts.
    pub fn new() -> Self {
        OnlineRef { c1: vec![0; V], n: 0, c2: vec![0; V * V], c2t: vec![0; V], c3: vec![0; V * V * V], c3t: vec![0; V * V], k: 4.0 }
    }
    /// NLL in nats of x after (a, b) under the counts so far.
    pub fn nll(&self, a: u8, b: u8, x: u8) -> f64 {
        let (a, b, x) = (a as usize, b as usize, x as usize);
        let p1 = (self.c1[x] as f64 + 1.0) / (self.n as f64 + V as f64);
        let p2 = (self.c2[b * V + x] as f64 + self.k * p1) / (self.c2t[b] as f64 + self.k);
        let p3 = (self.c3[(a * V + b) * V + x] as f64 + self.k * p2) / (self.c3t[a * V + b] as f64 + self.k);
        -p3.ln()
    }
    /// Add one observed trigram.
    pub fn add(&mut self, a: u8, b: u8, x: u8) {
        let (a, b, x) = (a as usize, b as usize, x as usize);
        self.c1[x] += 1;
        self.n += 1;
        self.c2[b * V + x] += 1;
        self.c2t[b] += 1;
        self.c3[(a * V + b) * V + x] += 1;
        self.c3t[a * V + b] += 1;
    }
}

/// Which stress signal.
#[derive(Clone, Copy, PartialEq)]
pub enum Sig {
    /// NLL minus the model's own predictive entropy.
    S1,
    /// NLL minus the leave-one-out trigram reference NLL.
    S2,
    /// NLL minus a trigram reference built online from the samples seen so far (no look-ahead).
    S2Online,
}

impl Sig {
    fn tag(&self) -> &'static str {
        match self {
            Sig::S1 => "S1",
            Sig::S2 => "S2",
            Sig::S2Online => "S2online",
        }
    }
}

/// Round 2 arms.
#[derive(Clone)]
pub enum Arm {
    /// Every sample, weight 1/B (identical to round-1 uniform).
    Uniform,
    /// Only samples with S above its running mean (normalised by the count).
    Sel(Sig),
    /// Same per-step counts as Sel, random samples.
    SelRandom(Sig, Vec<u16>),
    /// Uniform step on all samples, then one extra step on samples with S above its running mean.
    Add(Sig),
    /// Uniform step, then one extra step on the same number of random samples.
    AddRandom(Sig, Vec<u16>),
    /// Uniform; learning rate x m(t) driven by the z-score of the batch loss against a slow EMA.
    Alarm,
    /// Uniform; the alarm arm's multiplier sequence circularly shifted by a random offset.
    AlarmReplay(Vec<f32>),
    /// One step on all samples; gated samples get weight w (others 1), normalised by the weight sum.
    Weight(Sig, f32),
    /// Same, with the same number of up-weighted samples chosen at random.
    WeightRandom(Sig, f32, Vec<u16>),
}

impl Arm {
    /// Short label.
    pub fn label(&self) -> String {
        match self {
            Arm::Uniform => "a_uniform".into(),
            Arm::Sel(s) => format!("{}_select", s.tag()),
            Arm::SelRandom(s, _) => format!("{}_select_random_paired", s.tag()),
            Arm::Add(s) => format!("{}_add", s.tag()),
            Arm::AddRandom(s, _) => format!("{}_add_random_paired", s.tag()),
            Arm::Alarm => "S3_alarm".into(),
            Arm::AlarmReplay(_) => "S3_alarm_replay_random_times".into(),
            Arm::Weight(s, w) => format!("{}_weight{}", s.tag(), w),
            Arm::WeightRandom(s, w, _) => format!("{}_weight{}_random_paired", s.tag(), w),
        }
    }
}

/// Configuration.
#[derive(Clone)]
pub struct Cfg {
    pub seed: u64,
    pub steps: usize,
    pub batch: usize,
    pub lr: f32,
    pub eval_every: usize,
    pub eval_n: usize,
    pub shift_at: Option<usize>,
    pub ema: f64,
    /// Steps at which to run the calibration test (Uniform arm only).
    pub calib_at: Vec<usize>,
}

/// Curve point.
#[derive(Clone, Debug)]
pub struct Point {
    pub step: usize,
    pub contrib: u64,
    pub bpb: f64,
    pub bpb_shift: f64,
    pub mult: f64,
}

/// Calibration result: correlation of a signal with the learnability of the sample.
#[derive(Clone, Debug)]
pub struct Calib {
    pub step: usize,
    pub signal: &'static str,
    pub target: &'static str,
    pub pearson: f64,
    pub spearman: f64,
}

/// Run output.
pub struct RunOut {
    pub points: Vec<Point>,
    pub counts: Vec<u16>,
    pub mults: Vec<f32>,
    pub alarm_steps: usize,
    pub alarm_onsets: usize,
    pub alarm_steps_pre_shift: usize,
    pub calib: Vec<Calib>,
    pub final_bpb: f64,
    pub final_bpb_shift: f64,
    pub contrib: u64,
}

fn entropy(p: &[f32]) -> f32 {
    let mut h = 0f32;
    for &q in p {
        if q > 1e-30 {
            h -= q * q.ln();
        }
    }
    h
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for i in 0..x.len() {
        sxy += (x[i] - mx) * (y[i] - my);
        sxx += (x[i] - mx) * (x[i] - mx);
        syy += (y[i] - my) * (y[i] - my);
    }
    sxy / (sxx * syy).sqrt().max(1e-300)
}

fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap());
    let mut r = vec![0f64; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        for k in i..=j {
            r[idx[k]] = 0.5 * (i + j) as f64;
        }
        i = j + 1;
    }
    r
}

fn spearman(x: &[f64], y: &[f64]) -> f64 {
    pearson(&ranks(x), &ranks(y))
}

fn sgd_apply(dst: &mut Model, src: &Model, g: &Grad, eta: f32) {
    let pairs: [(&mut Vec<f32>, &Vec<f32>, &Vec<f32>); 5] =
        [(&mut dst.e, &src.e, &g.e), (&mut dst.w1, &src.w1, &g.w1), (&mut dst.b1, &src.b1, &g.b1), (&mut dst.w2, &src.w2, &g.w2), (&mut dst.b2, &src.b2, &g.b2)];
    for (d, s, gr) in pairs {
        for k in 0..d.len() {
            d[k] = s[k] - eta * gr[k];
        }
    }
}

/// Calibration: on 128 held training positions, correlate NLL, S1 and S2 with (a) the drop of the sample's own loss
/// after one plain SGD step (eta 0.1) on that sample alone and (b) the drop of the mean loss on 256 validation positions.
fn calibrate(model: &Model, text: &[u8], val: &[u8], refm: &RefModel, step: usize, seed: u64) -> Vec<Calib> {
    let mut rng = Rng::new(seed.wrapping_mul(97_531).wrapping_add(step as u64));
    let mut a = Act::new();
    let mut g = Grad::new();
    let mut scratch = model.clone();
    let nval = 256usize;
    let vstride = (val.len() - CTX) / nval;
    let vpos: Vec<usize> = (0..nval).map(|k| CTX + k * vstride).collect();
    let vloss = |m: &Model, a: &mut Act| -> f64 { vpos.iter().map(|&p| forward(m, &val[p - CTX..p], val[p], a) as f64).sum::<f64>() / nval as f64 };
    let v0 = vloss(model, &mut a);
    let (mut nll, mut s1, mut s2, mut dself, mut dval) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..128 {
        let p = CTX + rng.below(text.len() - CTX);
        let ctx = &text[p - CTX..p];
        let l = forward(model, ctx, text[p], &mut a);
        let h = entropy(&a.p);
        nll.push(l as f64);
        s1.push((l - h) as f64);
        s2.push(l as f64 - refm.nll_loo(text[p - 2], text[p - 1], text[p]));
        g.zero();
        backward(model, ctx, text[p], &a, 1.0, &mut g);
        sgd_apply(&mut scratch, model, &g, 0.1);
        let l2 = forward(&scratch, ctx, text[p], &mut a);
        dself.push((l - l2) as f64);
        dval.push(v0 - vloss(&scratch, &mut a));
    }
    let mut out = Vec::new();
    for (sn, sv) in [("NLL", &nll), ("S1", &s1), ("S2", &s2)] {
        for (tn, tv) in [("self_drop", &dself), ("val_drop", &dval)] {
            out.push(Calib { step, signal: sn, target: tn, pearson: pearson(sv, tv), spearman: spearman(sv, tv) });
        }
    }
    out
}

/// Train one round-2 arm.
pub fn run(cfg: &Cfg, c: &Corpus, refm: &RefModel, arm: &Arm) -> RunOut {
    let mut irng = Rng::new(cfg.seed.wrapping_mul(9_999_991).wrapping_add(3));
    let mut model = Model::new(&mut irng);
    let mut drng = Rng::new(cfg.seed.wrapping_mul(123_457).wrapping_add(17));
    let mut srng = Rng::new(cfg.seed.wrapping_mul(55_555).wrapping_add(29));
    let mut onref: Option<OnlineRef> = None;
    let mut opt = Adam::new(&model);
    let mut g = Grad::new();
    let bsz = cfg.batch;
    let mut acts: Vec<Act> = (0..bsz).map(|_| Act::new()).collect();
    let mut pos = vec![0usize; bsz];
    let mut sig = vec![0f64; bsz];
    let mut losses = vec![0f32; bsz];
    let mut sel = vec![false; bsz];
    let mut idx: Vec<usize> = (0..bsz).collect();
    let mut ea = Act::new();
    let shift_eval = cfg.shift_at.is_some();
    let ev = |m: &Model, ea: &mut Act, n: usize| -> (f64, f64) {
        (eval_bpb(m, &c.val, n, ea), if shift_eval { eval_bpb(m, &c.val_up, n, ea) } else { f64::NAN })
    };
    let (b0, s0) = ev(&model, &mut ea, cfg.eval_n);
    let mut points = vec![Point { step: 0, contrib: 0, bpb: b0, bpb_shift: s0, mult: 1.0 }];
    let mut counts = Vec::with_capacity(cfg.steps);
    let mut mults = Vec::with_capacity(cfg.steps);
    let mut calib = Vec::new();
    let mut gate = f64::NAN;
    let mut contrib = 0u64;
    let (mut mu, mut var, mut zs) = (f64::NAN, 0f64, 0f64);
    let (mut alarm_steps, mut alarm_onsets, mut alarm_pre, mut prev_m) = (0usize, 0usize, 0usize, 1f32);
    let sig_of = |a: &Arm| -> Option<Sig> {
        match a {
            Arm::Sel(s) | Arm::SelRandom(s, _) | Arm::Add(s) | Arm::AddRandom(s, _) | Arm::Weight(s, _) | Arm::WeightRandom(s, _, _) => Some(*s),
            _ => None,
        }
    };
    let which = sig_of(arm);
    if which == Some(Sig::S2Online) {
        onref = Some(OnlineRef::new());
    }
    for t in 1..=cfg.steps {
        let text: &[u8] = match cfg.shift_at {
            Some(s) if t > s => &c.train_up,
            _ => &c.train,
        };
        if matches!(arm, Arm::Uniform) && cfg.calib_at.contains(&(t - 1)) && t > 1 {
            calib.extend(calibrate(&model, text, &c.val, refm, t - 1, cfg.seed));
        }
        for b in 0..bsz {
            pos[b] = CTX + drng.below(text.len() - CTX);
        }
        let mut bmean_l = 0f64;
        let mut bmean_s = 0f64;
        for b in 0..bsz {
            let p = pos[b];
            losses[b] = forward(&model, &text[p - CTX..p], text[p], &mut acts[b]);
            bmean_l += losses[b] as f64;
            sig[b] = match which {
                Some(Sig::S1) => (losses[b] - entropy(&acts[b].p)) as f64,
                Some(Sig::S2) => losses[b] as f64 - refm.nll_loo(text[p - 2], text[p - 1], text[p]),
                Some(Sig::S2Online) => losses[b] as f64 - onref.as_ref().unwrap().nll(text[p - 2], text[p - 1], text[p]),
                None => 0.0,
            };
            bmean_s += sig[b];
        }
        bmean_l /= bsz as f64;
        bmean_s /= bsz as f64;
        if gate.is_nan() {
            gate = bmean_s;
        }
        // regime alarm statistics (computed for every arm, used by Alarm)
        if mu.is_nan() {
            mu = bmean_l;
        }
        let z = if var > 0.0 { (bmean_l - mu) / var.sqrt() } else { 0.0 };
        zs = 0.9 * zs + 0.1 * z;
        let a_s = 0.002;
        let d = bmean_l - mu;
        mu += a_s * d;
        var = (1.0 - a_s) * (var + a_s * d * d);
        let m_alarm: f32 = if t > 500 { (1.0 + 0.5 * (zs - 2.0)).clamp(1.0, 3.0) as f32 } else { 1.0 };

        // selection set
        sel.iter_mut().for_each(|s| *s = false);
        let mut n_sel = 0usize;
        let mut pick_random = |want: usize, sel: &mut [bool], srng: &mut Rng| {
            for (k, v) in idx.iter_mut().enumerate() {
                *v = k;
            }
            for k in 0..want {
                let r = k + srng.below(bsz - k);
                idx.swap(k, r);
            }
            for k in 0..want {
                sel[idx[k]] = true;
            }
        };
        match arm {
            Arm::Sel(_) | Arm::Add(_) | Arm::Weight(..) => {
                for b in 0..bsz {
                    if sig[b] > gate {
                        sel[b] = true;
                        n_sel += 1;
                    }
                }
            }
            Arm::SelRandom(_, cnt) | Arm::AddRandom(_, cnt) | Arm::WeightRandom(_, _, cnt) => {
                n_sel = cnt[t - 1] as usize;
                pick_random(n_sel, &mut sel, &mut srng);
            }
            _ => {}
        }
        gate = cfg.ema * bmean_s + (1.0 - cfg.ema) * gate;

        let mut lr_mult = 1f32;
        match arm {
            Arm::Alarm => lr_mult = m_alarm,
            Arm::AlarmReplay(ms) => lr_mult = ms[t - 1],
            _ => {}
        }
        if matches!(arm, Arm::Alarm) {
            mults.push(m_alarm);
            if m_alarm > 1.0 {
                alarm_steps += 1;
                if prev_m <= 1.0 {
                    alarm_onsets += 1;
                }
                if cfg.shift_at.map_or(true, |s| t <= s) {
                    alarm_pre += 1;
                }
            }
            prev_m = m_alarm;
        }

        // the online reference learns the samples of this step only after they were scored
        if let Some(r) = onref.as_mut() {
            for b in 0..bsz {
                let p = pos[b];
                r.add(text[p - 2], text[p - 1], text[p]);
            }
        }
        let full_step = !matches!(arm, Arm::Sel(_) | Arm::SelRandom(..));
        if full_step {
            g.zero();
            let w = 1.0 / bsz as f32;
            let wsel = match arm {
                Arm::Weight(_, x) | Arm::WeightRandom(_, x, _) => *x,
                _ => 1.0,
            };
            let wsum = (bsz - n_sel) as f32 + n_sel as f32 * wsel;
            let weighted = matches!(arm, Arm::Weight(..) | Arm::WeightRandom(..));
            for b in 0..bsz {
                let p = pos[b];
                let wb = if weighted { (if sel[b] { wsel } else { 1.0 }) / wsum } else { w };
                backward(&model, &text[p - CTX..p], text[p], &acts[b], wb, &mut g);
            }
            if weighted {
                counts.push(n_sel as u16);
            }
            opt.step(&mut model, &g, cfg.lr * lr_mult);
            contrib += bsz as u64;
        }
        let extra = matches!(arm, Arm::Sel(_) | Arm::SelRandom(..) | Arm::Add(_) | Arm::AddRandom(..));
        if extra {
            counts.push(n_sel as u16);
            if n_sel > 0 {
                g.zero();
                let w = 1.0 / n_sel as f32;
                for b in 0..bsz {
                    if sel[b] {
                        let p = pos[b];
                        if full_step {
                            // re-run forward with the updated weights for the extra step
                            forward(&model, &text[p - CTX..p], text[p], &mut acts[b]);
                        }
                        backward(&model, &text[p - CTX..p], text[p], &acts[b], w, &mut g);
                    }
                }
                opt.step(&mut model, &g, cfg.lr);
                contrib += n_sel as u64;
            }
        }
        if t % cfg.eval_every == 0 {
            let (b, s) = ev(&model, &mut ea, cfg.eval_n);
            points.push(Point { step: t, contrib, bpb: b, bpb_shift: s, mult: lr_mult as f64 });
        }
    }
    if matches!(arm, Arm::Uniform) && cfg.calib_at.contains(&cfg.steps) {
        let text: &[u8] = if cfg.shift_at.is_some() { &c.train_up } else { &c.train };
        calib.extend(calibrate(&model, text, &c.val, refm, cfg.steps, cfg.seed));
    }
    let final_bpb = eval_bpb(&model, &c.val, usize::MAX, &mut ea);
    let final_bpb_shift = if shift_eval { eval_bpb(&model, &c.val_up, usize::MAX, &mut ea) } else { f64::NAN };
    RunOut { points, counts, mults, alarm_steps, alarm_onsets, alarm_steps_pre_shift: alarm_pre, calib, final_bpb, final_bpb_shift, contrib }
}

/// Circularly shift a multiplier sequence by a random offset.
pub fn replay(ms: &[f32], seed: u64) -> Vec<f32> {
    let mut r = Rng::new(seed.wrapping_mul(271_828).wrapping_add(7));
    let n = ms.len();
    let off = r.below(n);
    (0..n).map(|i| ms[(i + off) % n]).collect()
}
