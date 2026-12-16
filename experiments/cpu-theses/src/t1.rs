//! T1: garimpo (RIC-threshold neuron freezing) in a teacher-student regression with planted truth.

use crate::rng::{axpy, dot, mean, median, variance, Rng};
use std::collections::VecDeque;

/// Input dimension.
pub const DIN: usize = 64;
/// Teacher hidden width (planted truth).
pub const KT: usize = 32;
/// Student hidden width.
pub const H: usize = 256;
/// Output dimension.
pub const DOUT: usize = 4;

/// Two-layer tanh MLP; w1 is [h][DIN] (incoming rows), w2 is [h][DOUT] (outgoing rows).
#[derive(Clone)]
pub struct Mlp {
    pub h: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl Mlp {
    fn zeros(h: usize) -> Self {
        Mlp { h, w1: vec![0.0; h * DIN], b1: vec![0.0; h], w2: vec![0.0; h * DOUT], b2: vec![0.0; DOUT] }
    }

    /// Forward one sample; `skip` removes neurons from the output sum (ablation).
    fn fwd(&self, x: &[f32], hbuf: &mut [f32], y: &mut [f32], skip: Option<&[bool]>) {
        y.copy_from_slice(&self.b2);
        for j in 0..self.h {
            let z = self.b1[j] + dot(&self.w1[j * DIN..(j + 1) * DIN], x);
            let a = z.tanh();
            hbuf[j] = a;
            if let Some(s) = skip {
                if s[j] {
                    continue;
                }
            }
            axpy(y, a, &self.w2[j * DOUT..(j + 1) * DOUT]);
        }
    }
}

/// Teacher weight std for the first layer.
const TW1: f32 = 0.1875;

fn make_teacher(rng: &mut Rng) -> Mlp {
    let mut t = Mlp::zeros(KT);
    for v in t.w1.iter_mut() {
        *v = rng.gauss(TW1);
    }
    for v in t.b1.iter_mut() {
        *v = rng.gauss(0.1);
    }
    let s2 = 1.0 / (KT as f32).sqrt();
    for v in t.w2.iter_mut() {
        *v = rng.gauss(s2);
    }
    t
}

fn make_student(rng: &mut Rng, teacher: &Mlp, planted: bool) -> Mlp {
    let mut s = Mlp::zeros(H);
    for j in 0..H {
        let plant = planted && j < KT;
        for i in 0..DIN {
            s.w1[j * DIN + i] = if plant { teacher.w1[j * DIN + i] + rng.gauss(0.05) } else { rng.gauss(TW1) };
        }
        s.b1[j] = if plant { teacher.b1[j] + rng.gauss(0.05) } else { 0.0 };
        for o in 0..DOUT {
            s.w2[j * DOUT + o] = if plant {
                teacher.w2[j * DOUT + o] + rng.gauss(0.05)
            } else if planted {
                rng.gauss(0.01)
            } else {
                rng.gauss(1.0 / (H as f32).sqrt())
            };
        }
    }
    s
}

/// Pruning arm.
#[derive(Clone)]
pub enum Arm {
    /// (a) no pruning.
    None,
    /// (b) literal: sigma2 = Var(layer grad norm after masking, window), Delta = EMA |g.w| with masked grads.
    Literal,
    /// (c) SUGGESTION: sigma2 = Var(minibatch loss, window), same Delta.
    LossSigma,
    /// (d)/(e)/(i) matched counts; kind 1 = lowest ||w_in||*||w_out|| first, 0 = random, 2 = lowest unmasked Delta first.
    Matched { kind: u8, counts: Vec<usize>, tag: &'static str },
    /// (f) oracle: freeze exactly the non-planted neurons.
    Oracle,
    /// (g) ADAPTED: same formula as literal, but sigma2 from the UNMASKED layer grad norm and Delta from
    /// UNMASKED gradients (frozen neurons keep being measured, so they can revive and sigma2 cannot collapse to 0).
    Adapted,
    /// (j) SUGGESTION: like (g) but sigma2 = Var(first differences of the unmasked grad norm)/2, which removes the
    /// training trend from the window so sigma2 measures step-to-step noise only.
    Detrended,
    /// (h) control: freeze every neuron at the first evaluation (= early stopping at that step).
    FreezeAll,
    /// Round 2 G1: per-neuron SNR form of RIC on signed c_j = g_j.w_j (unmasked) over the window:
    /// keep iff mean^2 > 2 (var/n) ln M. `m_layer` = true uses M = neurons in layer, else M = fan_in.
    G1 { m_layer: bool },
    /// Round 2 G2: ablation in loss units on K fresh minibatches: Delta_j = loss(j zeroed) - loss;
    /// keep iff mean > 0 and mean^2 > 2 (var/K) ln M.
    G2 { m_layer: bool, val: bool },
    /// Round 3 G3: rank units (rank 0 = magnitude, 1 = held-out ablation), keep the top k* where
    /// k* = argmin SSE_heldout(k) + pen * k; crit 0 = RIC 2 s2_est ln H, 1 = RIC with true s2, 2 = AIC 2 s2_est, 3 = no penalty.
    Count { rank: u8, crit: u8 },
    /// Round 3 G4: greedy forward selection of units by held-out SSE reduction (trained coefficients fixed),
    /// stop when the best reduction is below the per-unit penalty (same crit codes as Count).
    Greedy { crit: u8 },
    /// Round 3 G5: stop (freeze the whole layer) when the held-out improvement over the last window is not
    /// distinguishable from noise after W tests: stop iff I <= 0 or I^2 <= 2 var(I) ln(max(W,2)).
    StopRic,
    /// Round 3 control: patience early stop (no new best held-out loss for 10 checks = 500 steps).
    StopPatience,
}

impl Arm {
    /// Short label.
    pub fn label(&self) -> String {
        match self {
            Arm::None => "a_none".into(),
            Arm::Literal => "b_literal".into(),
            Arm::LossSigma => "c_loss_sigma_SUGGESTION".into(),
            Arm::Matched { kind: 1, tag, .. } => format!("d_magnitude_matched_to_{tag}"),
            Arm::Matched { kind: 0, tag, .. } => format!("e_random_matched_to_{tag}"),
            Arm::Matched { tag, .. } => format!("i_delta_rank_matched_to_{tag}"),
            Arm::Oracle => "f_oracle".into(),
            Arm::Adapted => "g_literal_unmasked_ADAPTED".into(),
            Arm::Detrended => "j_detrended_sigma_SUGGESTION".into(),
            Arm::FreezeAll => "h_freeze_all_early_stop_control".into(),
            Arm::G1 { m_layer } => format!("G1_snr_M{}", if *m_layer { "256_layer" } else { "64_fanin" }),
            Arm::Count { rank, crit } => format!("G3_{}_{}", if *rank == 0 { "magnitude" } else { "heldout_ablation" }, crit_name(*crit)),
            Arm::Greedy { crit } => format!("G4_greedy_{}", crit_name(*crit)),
            Arm::StopRic => "G5_ric_stop".into(),
            Arm::StopPatience => "patience_stop_control".into(),
            Arm::G2 { m_layer, val } => format!("G2_ablation_M{}{}", if *m_layer { "256_layer" } else { "64_fanin" }, if *val { "_heldout_SUGGESTION" } else { "" }),
        }
    }
}

fn crit_name(c: u8) -> &'static str {
    match c {
        0 => "RIC",
        1 => "RIC_true_sigma2",
        2 => "AIC",
        _ => "no_penalty",
    }
}

/// Configuration of one T1 run.
#[derive(Clone)]
pub struct Cfg {
    pub noise: f32,
    pub seed: u64,
    pub planted: bool,
    pub steps: usize,
    pub warm: usize,
    pub period: usize,
    pub window: usize,
    pub batch: usize,
    pub lr: f32,
    pub ntrain: usize,
    pub ntest: usize,
    pub alpha: f64,
    pub hyst: f64,
    /// Check interval (steps) of the stopping rules; the first test needs 20 checks.
    pub stop_every: usize,
}

impl Cfg {
    /// Defaults from the garimpo document where it gives them.
    pub fn new(noise: f32, seed: u64, planted: bool) -> Self {
        Cfg {
            noise,
            seed,
            planted,
            steps: 6000,
            warm: 1000,
            period: 500,
            window: 100,
            batch: 32,
            lr: 1e-3,
            ntrain: 2000,
            ntest: 4000,
            alpha: 0.01,
            hyst: 1.5,
            stop_every: 50,
        }
    }
}

/// One logged row (every `log_every` steps and at each prune evaluation).
#[derive(Clone, Debug, Default)]
pub struct Row {
    pub step: usize,
    pub frozen: usize,
    pub prec: f64,
    pub rec: f64,
    pub flips: usize,
    pub sig_gn: f64,
    pub sig_loss: f64,
    pub cost_lit: f64,
    pub cost_loss: f64,
    pub cost_adapt: f64,
    pub sig_gn_un: f64,
    pub cost_lit_un: f64,
    pub cost_detr: f64,
    pub med_dlit: f64,
    pub med_dun: f64,
    pub med_dun_planted: f64,
    pub med_dun_free: f64,
    pub auc_delta: f64,
    pub auc_mag: f64,
    pub test: f64,
    pub test_abl: f64,
    pub mean_loss_win: f64,
}

/// Output of one run.
pub struct RunOut {
    pub stop_step: usize,
    pub rows: Vec<Row>,
    pub counts: Vec<usize>,
    pub final_test: f64,
    pub final_abl: f64,
    pub final_frozen: usize,
    pub flips: usize,
    pub prec: f64,
    pub rec: f64,
}

/// Shared data of one (seed, noise) cell.
pub struct Data {
    teacher: Mlp,
    xtr: Vec<f32>,
    ytr: Vec<f32>,
    xte: Vec<f32>,
    yte: Vec<f32>,
    xva: Vec<f32>,
    yva: Vec<f32>,
}

/// Build teacher and datasets deterministically from the seed and noise.
pub fn make_data(cfg: &Cfg) -> Data {
    let mut tr = Rng::new(cfg.seed.wrapping_mul(1_000_003).wrapping_add(11));
    let teacher = make_teacher(&mut tr);
    let mut dr = Rng::new(cfg.seed.wrapping_mul(1_000_003).wrapping_add(22));
    let mut h = vec![0f32; KT];
    let mut y = vec![0f32; DOUT];
    let make = |n: usize, noise: f32, dr: &mut Rng, h: &mut [f32], y: &mut [f32]| {
        let mut xs = vec![0f32; n * DIN];
        let mut ys = vec![0f32; n * DOUT];
        for s in 0..n {
            for i in 0..DIN {
                xs[s * DIN + i] = dr.gauss(1.0);
            }
            teacher.fwd(&xs[s * DIN..(s + 1) * DIN], h, y, None);
            for o in 0..DOUT {
                ys[s * DOUT + o] = y[o] + if noise > 0.0 { dr.gauss(noise) } else { 0.0 };
            }
        }
        (xs, ys)
    };
    let (xtr, ytr) = make(cfg.ntrain, cfg.noise, &mut dr, &mut h, &mut y);
    let (xte, yte) = make(cfg.ntest, 0.0, &mut dr, &mut h, &mut y);
    // generated after the test set so train and test are identical to round 1
    let (xva, yva) = make(512, cfg.noise, &mut dr, &mut h, &mut y);
    Data { teacher, xtr, ytr, xte, yte, xva, yva }
}

fn test_loss(m: &Mlp, d: &Data, n: usize, skip: Option<&[bool]>) -> f64 {
    let mut h = vec![0f32; m.h];
    let mut y = vec![0f32; DOUT];
    let mut acc = 0f64;
    for s in 0..n {
        m.fwd(&d.xte[s * DIN..(s + 1) * DIN], &mut h, &mut y, skip);
        for o in 0..DOUT {
            let e = (y[o] - d.yte[s * DOUT + o]) as f64;
            acc += e * e;
        }
    }
    acc / (n * DOUT) as f64
}

/// Mean squared error per output element on the 512 extra noisy held-out samples.
fn heldout_mse(m: &Mlp, d: &Data, skip: Option<&[bool]>) -> f64 {
    let mut h = vec![0f32; m.h];
    let mut y = vec![0f32; DOUT];
    let n = d.xva.len() / DIN;
    let mut acc = 0f64;
    for s in 0..n {
        m.fwd(&d.xva[s * DIN..(s + 1) * DIN], &mut h, &mut y, skip);
        for o in 0..DOUT {
            let e = (y[o] - d.yva[s * DOUT + o]) as f64;
            acc += e * e;
        }
    }
    acc / (n * DOUT) as f64
}

/// Held-out activations (n x H), residual of the bias-only prediction (n x DOUT), full-model residual and SSE.
fn heldout_parts(m: &Mlp, d: &Data) -> (Vec<f32>, Vec<f64>, Vec<f64>, f64) {
    let n = d.xva.len() / DIN;
    let mut hs = vec![0f32; n * H];
    let mut r0 = vec![0f64; n * DOUT];
    let mut rf = vec![0f64; n * DOUT];
    let mut y = vec![0f32; DOUT];
    let mut sse_full = 0f64;
    for s in 0..n {
        m.fwd(&d.xva[s * DIN..(s + 1) * DIN], &mut hs[s * H..(s + 1) * H], &mut y, None);
        for o in 0..DOUT {
            let t = d.yva[s * DOUT + o] as f64;
            r0[s * DOUT + o] = t - m.b2[o] as f64;
            rf[s * DOUT + o] = t - y[o] as f64;
            sse_full += (y[o] as f64 - t).powi(2);
        }
    }
    (hs, r0, rf, sse_full)
}

/// Per-unit penalty in SSE units (SSE summed over samples and outputs; sigma2 per output element).
fn penalty(crit: u8, s2_est: f64, noise: f32) -> f64 {
    let lh = (H as f64).ln();
    match crit {
        0 => 2.0 * s2_est * lh,
        1 => 2.0 * (noise as f64).powi(2) * lh,
        2 => 2.0 * s2_est,
        _ => 0.0,
    }
}

/// G3: keep the top-k* units of a ranking, k* minimising held-out SSE(k) + pen * k.
fn select_count(m: &Mlp, d: &Data, rank: u8, crit: u8, noise: f32) -> Vec<bool> {
    let n = d.xva.len() / DIN;
    let (hs, r0, rf, sse_full) = heldout_parts(m, d);
    let s2 = sse_full / (n * DOUT) as f64;
    let score: Vec<f64> = (0..H)
        .map(|j| {
            if rank == 0 {
                let a: f32 = m.w1[j * DIN..(j + 1) * DIN].iter().map(|v| v * v).sum();
                let b: f32 = m.w2[j * DOUT..(j + 1) * DOUT].iter().map(|v| v * v).sum();
                (a.sqrt() * b.sqrt()) as f64
            } else {
                // SSE increase on the held-out samples when unit j alone is removed from the full model
                let mut inc = 0f64;
                for s in 0..n {
                    let a = hs[s * H + j];
                    for o in 0..DOUT {
                        let full = rf[s * DOUT + o];
                        let c = (a * m.w2[j * DOUT + o]) as f64;
                        inc += (full + c).powi(2) - full * full;
                    }
                }
                inc
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..H).collect();
    order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
    let pen = penalty(crit, s2, noise);
    let mut r = r0;
    let mut sse: f64 = r.iter().map(|v| v * v).sum();
    let mut best_v = sse;
    let mut best_k = 0usize;
    for (k, &j) in order.iter().enumerate() {
        for s in 0..n {
            let a = hs[s * H + j];
            for o in 0..DOUT {
                let idx = s * DOUT + o;
                let old = r[idx];
                let new = old - (a * m.w2[j * DOUT + o]) as f64;
                sse += new * new - old * old;
                r[idx] = new;
            }
        }
        let v = sse + pen * (k + 1) as f64;
        if v < best_v {
            best_v = v;
            best_k = k + 1;
        }
    }
    let mut keep = vec![false; H];
    for &j in order.iter().take(best_k) {
        keep[j] = true;
    }
    keep
}

/// G4: greedy forward selection by held-out SSE reduction with trained coefficients; stop below the penalty.
fn select_greedy(m: &Mlp, d: &Data, crit: u8, noise: f32) -> Vec<bool> {
    let n = d.xva.len() / DIN;
    let (hs, mut r, _rf, sse_full) = heldout_parts(m, d);
    let s2 = sse_full / (n * DOUT) as f64;
    let pen = penalty(crit, s2, noise);
    let mut keep = vec![false; H];
    loop {
        let mut best = (f64::MIN, usize::MAX);
        for j in 0..H {
            if keep[j] {
                continue;
            }
            let w = &m.w2[j * DOUT..(j + 1) * DOUT];
            let mut red = 0f64;
            for s in 0..n {
                let a = hs[s * H + j] as f64;
                for o in 0..DOUT {
                    let c = a * w[o] as f64;
                    red += 2.0 * r[s * DOUT + o] * c - c * c;
                }
            }
            if red > best.0 {
                best = (red, j);
            }
        }
        if best.1 == usize::MAX || best.0 <= pen {
            break;
        }
        let j = best.1;
        keep[j] = true;
        for s in 0..n {
            let a = hs[s * H + j];
            for o in 0..DOUT {
                r[s * DOUT + o] -= (a * m.w2[j * DOUT + o]) as f64;
            }
        }
    }
    keep
}

/// AUC that a low score identifies a free-rider: P(score_free < score_planted), ties 0.5.
fn auc_low_is_free(score: &[f64], free: &[bool]) -> f64 {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap());
    // rank-sum with average ranks for ties
    let n = idx.len();
    let mut ranks = vec![0f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && score[idx[j + 1]] == score[idx[i]] {
            j += 1;
        }
        let r = 0.5 * ((i + 1) + (j + 1)) as f64;
        for k in i..=j {
            ranks[idx[k]] = r;
        }
        i = j + 1;
    }
    let np = free.iter().filter(|&&f| !f).count() as f64;
    let nf = free.iter().filter(|&&f| f).count() as f64;
    if np == 0.0 || nf == 0.0 {
        return f64::NAN;
    }
    // AUC that planted have higher score = P(score_planted > score_free)
    let rsum_planted: f64 = (0..n).filter(|&k| !free[k]).map(|k| ranks[k]).sum();
    (rsum_planted - np * (np + 1.0) / 2.0) / (np * nf)
}

/// Train one arm. Returns logs and the per-evaluation frozen counts.
pub fn run(cfg: &Cfg, data: &Data, arm: &Arm, log_every: usize) -> RunOut {
    let mut irng = Rng::new(cfg.seed.wrapping_mul(7_777_777).wrapping_add(if cfg.planted { 1 } else { 2 }));
    let mut m = make_student(&mut irng, &data.teacher, cfg.planted);
    let mut brng = Rng::new(cfg.seed.wrapping_mul(31_337).wrapping_add(5));
    let mut frng = Rng::new(cfg.seed.wrapping_mul(4_242_421).wrapping_add(9));
    let mut arng = Rng::new(cfg.seed.wrapping_mul(6_100_003).wrapping_add(13));
    let mut c_hist = vec![0f64; H * cfg.window];
    let mut stop_step = 0usize;
    let mut vhist: Vec<f64> = Vec::new();
    let mut ntests = 0usize;
    let mut best_v = f64::MAX;
    let mut since_best = 0usize;
    let free: Vec<bool> = (0..H).map(|j| cfg.planted && j >= KT).collect();

    let np = H * DIN + H + H * DOUT + DOUT;
    let _ = np;
    let (mut gw1, mut gb1, mut gw2, mut gb2) = (vec![0f32; H * DIN], vec![0f32; H], vec![0f32; H * DOUT], vec![0f32; DOUT]);
    let (mut mw1, mut vw1) = (vec![0f32; H * DIN], vec![0f32; H * DIN]);
    let (mut mb1, mut vb1) = (vec![0f32; H], vec![0f32; H]);
    let (mut mw2, mut vw2) = (vec![0f32; H * DOUT], vec![0f32; H * DOUT]);
    let (mut mb2, mut vb2) = (vec![0f32; DOUT], vec![0f32; DOUT]);
    let mut frozen = vec![false; H];
    let mut d_lit = vec![0f64; H];
    let mut d_un = vec![0f64; H];
    let mut gn_hist: VecDeque<f64> = VecDeque::with_capacity(cfg.window + 1);
    let mut gnu_hist: VecDeque<f64> = VecDeque::with_capacity(cfg.window + 1);
    let mut loss_hist: VecDeque<f64> = VecDeque::with_capacity(cfg.window + 1);
    let mut hbuf = vec![0f32; H];
    let mut y = vec![0f32; DOUT];
    let mut dy = vec![0f32; DOUT];
    let mut rows = Vec::new();
    let mut counts = Vec::new();
    let mut flips = 0usize;
    let mut eval_idx = 0usize;
    let ln_m = (DIN as f64).ln();
    let n_eff = cfg.batch as f64 / cfg.alpha; // samples behind one EMA value
    let (b1a, b2a, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let inv = 1.0 / (cfg.batch * DOUT) as f32;

    let stats = |frozen: &[bool]| -> (usize, f64, f64) {
        let nf = frozen.iter().filter(|&&f| f).count();
        if !cfg.planted {
            return (nf, f64::NAN, f64::NAN);
        }
        let tp = (0..H).filter(|&j| frozen[j] && free[j]).count() as f64;
        let prec = if nf > 0 { tp / nf as f64 } else { f64::NAN };
        let rec = tp / free.iter().filter(|&&f| f).count() as f64;
        (nf, prec, rec)
    };

    for t in 1..=cfg.steps {
        gw1.iter_mut().for_each(|v| *v = 0.0);
        gb1.iter_mut().for_each(|v| *v = 0.0);
        gw2.iter_mut().for_each(|v| *v = 0.0);
        gb2.iter_mut().for_each(|v| *v = 0.0);
        let mut loss = 0f64;
        for _ in 0..cfg.batch {
            let s = brng.below(cfg.ntrain);
            let x = &data.xtr[s * DIN..(s + 1) * DIN];
            m.fwd(x, &mut hbuf, &mut y, None);
            for o in 0..DOUT {
                let e = y[o] - data.ytr[s * DOUT + o];
                loss += (e * e) as f64;
                dy[o] = 2.0 * e * inv;
            }
            axpy(&mut gb2, 1.0, &dy);
            for j in 0..H {
                let a = hbuf[j];
                axpy(&mut gw2[j * DOUT..(j + 1) * DOUT], a, &dy);
                let dh = dot(&m.w2[j * DOUT..(j + 1) * DOUT], &dy);
                let dz = dh * (1.0 - a * a);
                gb1[j] += dz;
                axpy(&mut gw1[j * DIN..(j + 1) * DIN], dz, x);
            }
        }
        loss /= (cfg.batch * DOUT) as f64;

        // contribution EMAs (before the update, with current weights)
        let mut gn2 = 0f64;
        let mut gnu2 = 0f64;
        for j in 0..H {
            let gw = &gw1[j * DIN..(j + 1) * DIN];
            let c_signed = dot(gw, &m.w1[j * DIN..(j + 1) * DIN]) as f64;
            c_hist[j * cfg.window + (t - 1) % cfg.window] = c_signed;
            let c = c_signed.abs();
            d_un[j] = cfg.alpha * c + (1.0 - cfg.alpha) * d_un[j];
            let c_masked = if frozen[j] { 0.0 } else { c };
            d_lit[j] = cfg.alpha * c_masked + (1.0 - cfg.alpha) * d_lit[j];
            let gj = gw.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>() + (gb1[j] as f64).powi(2);
            gnu2 += gj;
            if !frozen[j] {
                gn2 += gj;
            }
        }
        // layer gradient norm after masking (pseudocode pushes ||grad_l|| after zeroing)
        gn_hist.push_back(gn2.sqrt());
        gnu_hist.push_back(gnu2.sqrt());
        loss_hist.push_back(loss);
        if gn_hist.len() > cfg.window {
            gn_hist.pop_front();
            gnu_hist.pop_front();
            loss_hist.pop_front();
        }

        // masked Adam step
        let tt = t as i32;
        let bc1 = 1.0 - b1a.powi(tt);
        let bc2 = 1.0 - b2a.powi(tt);
        let lr = cfg.lr;
        let adam = |w: &mut [f32], g: &[f32], mm: &mut [f32], vv: &mut [f32]| {
            for k in 0..w.len() {
                mm[k] = b1a * mm[k] + (1.0 - b1a) * g[k];
                vv[k] = b2a * vv[k] + (1.0 - b2a) * g[k] * g[k];
                w[k] -= lr * (mm[k] / bc1) / ((vv[k] / bc2).sqrt() + eps);
            }
        };
        for j in 0..H {
            if frozen[j] {
                continue;
            }
            adam(&mut m.w1[j * DIN..(j + 1) * DIN], &gw1[j * DIN..(j + 1) * DIN], &mut mw1[j * DIN..(j + 1) * DIN], &mut vw1[j * DIN..(j + 1) * DIN]);
            adam(&mut m.b1[j..j + 1], &gb1[j..j + 1], &mut mb1[j..j + 1], &mut vb1[j..j + 1]);
            adam(&mut m.w2[j * DOUT..(j + 1) * DOUT], &gw2[j * DOUT..(j + 1) * DOUT], &mut mw2[j * DOUT..(j + 1) * DOUT], &mut vw2[j * DOUT..(j + 1) * DOUT]);
        }
        adam(&mut m.b2, &gb2, &mut mb2, &mut vb2);

        let gvec: Vec<f64> = gn_hist.iter().copied().collect();
        let lvec: Vec<f64> = loss_hist.iter().copied().collect();
        let sig_gn = variance(&gvec);
        let sig_loss = variance(&lvec);
        let mean_loss = mean(&lvec);
        let cost_lit = 2.0 * sig_gn * ln_m;
        let cost_loss = 2.0 * sig_loss * ln_m;
        let cost_adapt = 2.0 * mean_loss * ln_m / n_eff;
        let guvec: Vec<f64> = gnu_hist.iter().copied().collect();
        let sig_gn_un = variance(&guvec);
        let cost_lit_un = 2.0 * sig_gn_un * ln_m;
        let dif: Vec<f64> = guvec.windows(2).map(|w| w[1] - w[0]).collect();
        let cost_detr = 2.0 * (variance(&dif) / 2.0) * ln_m;
        if matches!(arm, Arm::StopRic | Arm::StopPatience) && stop_step == 0 && t % cfg.stop_every == 0 {
            let lv = heldout_mse(&m, data, None);
            vhist.push(lv);
            let mut stop = false;
            if t >= 20 * cfg.stop_every {
                if matches!(arm, Arm::StopRic) {
                    let k = vhist.len();
                    let prev = &vhist[k - 20..k - 10];
                    let curr = &vhist[k - 10..];
                    let imp = mean(prev) - mean(curr);
                    let d: Vec<f64> = vhist[k - 20..].windows(2).map(|w| w[1] - w[0]).collect();
                    let s2m = variance(&d) / 2.0;
                    let var_i = 2.0 * s2m / 10.0;
                    ntests += 1;
                    let lw = (ntests.max(2) as f64).ln();
                    stop = imp <= 0.0 || imp * imp <= 2.0 * var_i * lw;
                } else {
                    if lv < best_v {
                        best_v = lv;
                        since_best = 0;
                    } else {
                        since_best += 1;
                    }
                    stop = since_best >= 10;
                }
            } else if lv < best_v {
                best_v = lv;
            }
            if stop {
                stop_step = t;
                for j in 0..H {
                    if !frozen[j] {
                        frozen[j] = true;
                        flips += 1;
                    }
                }
                for b in [&mut mw1, &mut vw1, &mut mb1, &mut vb1, &mut mw2, &mut vw2] {
                    b.iter_mut().for_each(|v| *v = 0.0);
                }
            }
        }

        let is_eval = t > cfg.warm && t % cfg.period == 0;
        if is_eval {
            let before = frozen.clone();
            match arm {
                Arm::None => {}
                Arm::Literal | Arm::LossSigma | Arm::Adapted | Arm::Detrended => {
                    let (cost, d) = match arm {
                        Arm::Literal => (cost_lit, &d_lit),
                        Arm::LossSigma => (cost_loss, &d_lit),
                        Arm::Detrended => (cost_detr, &d_un),
                        _ => (cost_lit_un, &d_un),
                    };
                    for j in 0..H {
                        if !frozen[j] && d[j] <= cost {
                            frozen[j] = true;
                        } else if frozen[j] && d[j] > cfg.hyst * cost {
                            frozen[j] = false;
                        }
                    }
                }
                Arm::G1 { m_layer } => {
                    let lm = if *m_layer { (H as f64).ln() } else { ln_m };
                    let n = cfg.window.min(t) as f64;
                    for j in 0..H {
                        let w = &c_hist[j * cfg.window..j * cfg.window + cfg.window.min(t)];
                        let mu = mean(w);
                        let var = variance(w);
                        let thr = 2.0 * (var / n) * lm;
                        let s = mu * mu;
                        if !frozen[j] && s <= thr {
                            frozen[j] = true;
                        } else if frozen[j] && s > cfg.hyst * thr {
                            frozen[j] = false;
                        }
                    }
                }
                Arm::StopRic | Arm::StopPatience => {}
                Arm::Count { rank, crit } => {
                    let keep = select_count(&m, data, *rank, *crit, cfg.noise);
                    for j in 0..H {
                        frozen[j] = !keep[j];
                    }
                }
                Arm::Greedy { crit } => {
                    let keep = select_greedy(&m, data, *crit, cfg.noise);
                    for j in 0..H {
                        frozen[j] = !keep[j];
                    }
                }
                Arm::G2 { m_layer, val } => {
                    let (xs, ys, ns) = if *val { (&data.xva, &data.yva, 512usize) } else { (&data.xtr, &data.ytr, cfg.ntrain) };
                    let lm = if *m_layer { (H as f64).ln() } else { ln_m };
                    let (kb, bs) = (8usize, 64usize);
                    let mut dl = vec![0f64; H * kb];
                    let mut hh = vec![0f32; H];
                    let mut yy = vec![0f32; DOUT];
                    for k in 0..kb {
                        let mut base = 0f64;
                        let mut acc = vec![0f64; H];
                        for _ in 0..bs {
                            let s = arng.below(ns);
                            m.fwd(&xs[s * DIN..(s + 1) * DIN], &mut hh, &mut yy, None);
                            let tt = &ys[s * DOUT..(s + 1) * DOUT];
                            let mut e0 = [0f32; DOUT];
                            for o in 0..DOUT {
                                e0[o] = yy[o] - tt[o];
                                base += (e0[o] * e0[o]) as f64;
                            }
                            for j in 0..H {
                                let mut l = 0f32;
                                for o in 0..DOUT {
                                    let e = e0[o] - hh[j] * m.w2[j * DOUT + o];
                                    l += e * e;
                                }
                                acc[j] += l as f64;
                            }
                        }
                        let norm = (bs * DOUT) as f64;
                        for j in 0..H {
                            dl[j * kb + k] = (acc[j] - base) / norm;
                        }
                    }
                    for j in 0..H {
                        let w = &dl[j * kb..(j + 1) * kb];
                        let mu = mean(w);
                        let var = variance(w);
                        let thr = 2.0 * (var / kb as f64) * lm;
                        let keep = mu > 0.0 && mu * mu > thr;
                        let strong = mu > 0.0 && mu * mu > cfg.hyst * thr;
                        if !frozen[j] && !keep {
                            frozen[j] = true;
                        } else if frozen[j] && strong {
                            frozen[j] = false;
                        }
                    }
                }
                Arm::FreezeAll => {
                    frozen.iter_mut().for_each(|f| *f = true);
                }
                Arm::Matched { kind, counts: target, .. } => {
                    let want = target.get(eval_idx).copied().unwrap_or(0);
                    if *kind == 2 || *kind == 1 {
                        let score: Vec<f64> = if *kind == 2 { d_un.clone() } else { (0..H)
                            .map(|j| {
                                let a: f32 = m.w1[j * DIN..(j + 1) * DIN].iter().map(|v| v * v).sum();
                                let b: f32 = m.w2[j * DOUT..(j + 1) * DOUT].iter().map(|v| v * v).sum();
                                (a.sqrt() * b.sqrt()) as f64
                            })
                            .collect() };
                        let mut idx: Vec<usize> = (0..H).collect();
                        idx.sort_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap().then(a.cmp(&b)));
                        frozen.iter_mut().for_each(|f| *f = false);
                        for &j in idx.iter().take(want) {
                            frozen[j] = true;
                        }
                    } else {
                        let mut nf = frozen.iter().filter(|&&f| f).count();
                        while nf < want {
                            let j = frng.below(H);
                            if !frozen[j] {
                                frozen[j] = true;
                                nf += 1;
                            }
                        }
                        while nf > want {
                            let j = frng.below(H);
                            if frozen[j] {
                                frozen[j] = false;
                                nf -= 1;
                            }
                        }
                    }
                }
                Arm::Oracle => {
                    for j in 0..H {
                        frozen[j] = free[j];
                    }
                }
            }
            for j in 0..H {
                if frozen[j] != before[j] {
                    flips += 1;
                    if frozen[j] {
                        // reset Adam state of a newly frozen neuron
                        for k in j * DIN..(j + 1) * DIN {
                            mw1[k] = 0.0;
                            vw1[k] = 0.0;
                        }
                        mb1[j] = 0.0;
                        vb1[j] = 0.0;
                        for k in j * DOUT..(j + 1) * DOUT {
                            mw2[k] = 0.0;
                            vw2[k] = 0.0;
                        }
                    }
                }
            }
            counts.push(frozen.iter().filter(|&&f| f).count());
            eval_idx += 1;
        }

        if is_eval || t % log_every == 0 || t == cfg.steps {
            let (nf, prec, rec) = stats(&frozen);
            let mag: Vec<f64> = (0..H)
                .map(|j| {
                    let a: f32 = m.w1[j * DIN..(j + 1) * DIN].iter().map(|v| v * v).sum();
                    let b: f32 = m.w2[j * DOUT..(j + 1) * DOUT].iter().map(|v| v * v).sum();
                    (a.sqrt() * b.sqrt()) as f64
                })
                .collect();
            let (mdp, mdf) = if cfg.planted {
                let p: Vec<f64> = (0..H).filter(|&j| !free[j]).map(|j| d_un[j]).collect();
                let f: Vec<f64> = (0..H).filter(|&j| free[j]).map(|j| d_un[j]).collect();
                (median(&p), median(&f))
            } else {
                (f64::NAN, f64::NAN)
            };
            rows.push(Row {
                step: t,
                frozen: nf,
                prec,
                rec,
                flips,
                sig_gn,
                sig_loss,
                cost_lit,
                cost_loss,
                cost_adapt,
                sig_gn_un,
                cost_lit_un,
                cost_detr,
                med_dlit: median(&d_lit),
                med_dun: median(&d_un),
                med_dun_planted: mdp,
                med_dun_free: mdf,
                auc_delta: if cfg.planted { auc_low_is_free(&d_un, &free) } else { f64::NAN },
                auc_mag: if cfg.planted { auc_low_is_free(&mag, &free) } else { f64::NAN },
                test: test_loss(&m, data, if t == cfg.steps { cfg.ntest } else { 1000 }, None),
                test_abl: test_loss(&m, data, if t == cfg.steps { cfg.ntest } else { 1000 }, Some(&frozen)),
                mean_loss_win: mean_loss,
            });
        }
    }
    let last = rows.last().unwrap().clone();
    RunOut {
        stop_step,
        final_test: last.test,
        final_abl: last.test_abl,
        final_frozen: last.frozen,
        flips,
        prec: last.prec,
        rec: last.rec,
        rows,
        counts,
    }
}
