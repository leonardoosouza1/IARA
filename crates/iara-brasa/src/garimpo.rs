//! Garimpo-Guided Training: principled during-training pruning.
//!
//! Follows `docs/research/07-garimpo-guided-training.md` section 3:
//!
//! - every step, on the GPU, per output neuron (row) `j` of each tracked
//!   weight matrix: `ema_j = a*|g_j . w_j| + (1-a)*ema_j` (a = 0.01), and the
//!   layer gradient L2 norm is appended to a device ring of `window` entries;
//! - every `P` steps after warm-up, once the window is full:
//!   `sigma2_l = Var(||grad_l||)` over the window,
//!   `threshold_l = 2*sigma2_l*ln(fan_in)`, freeze if `ema_j <= threshold_l`,
//!   revive a frozen row if `ema_j > hysteresis*threshold_l`.
//! - frozen rows do not move at all: the AdamW kernel skips them (no
//!   gradient, no momentum, no weight decay) and their Adam moments are
//!   zeroed at freeze time (doc 07 §3.4 `zero_momentum(j)`).
//!
//! The EMA sees the gradient after the 1/batch scaling, BEFORE any freeze
//! mask (otherwise a frozen row would read 0 forever and could never be
//! revived) and with the weights BEFORE this step's AdamW update. Global-norm
//! clipping (`max_grad_norm` > 0) runs after this tracking.
//!
//! Controls (`magnitude`, `random`) freeze per layer, at each evaluation,
//! exactly the number of rows a previous `ric` run froze (replayed from its
//! `--garimpo-log`).

use std::ffi::c_void;
use std::io::Write;

use iara_hip::dispatch::{GpuContext, GpuPtr};

use crate::model::SimpleRng;

// ── Host ring buffer ────────────────────────────────────────────────────

/// Fixed-capacity ring buffer of f32 values.
pub struct RingBuffer {
    data: Vec<f32>,
    pos: usize,
    pushes: u64,
}

impl RingBuffer {
    /// New ring with `capacity` slots.
    pub fn new(capacity: usize) -> Self {
        Self { data: vec![0.0; capacity], pos: 0, pushes: 0 }
    }

    /// Append a value (overwrites the oldest when full).
    pub fn push(&mut self, val: f32) {
        self.data[self.pos] = val;
        self.pos = (self.pos + 1) % self.data.len();
        self.pushes += 1;
    }

    /// True once `capacity` values have been pushed.
    pub fn is_full(&self) -> bool {
        self.pushes >= self.data.len() as u64
    }

    /// Unbiased variance over the full window; `None` until the window is full.
    pub fn variance_full(&self) -> Option<f32> {
        if !self.is_full() {
            return None;
        }
        Some(variance(&self.data))
    }
}

/// Unbiased sample variance (n-1 denominator), computed in f64. Returns 0 for n < 2.
pub fn variance(xs: &[f32]) -> f32 {
    let n = xs.len();
    if n < 2 {
        return 0.0;
    }
    let mean = xs.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
    let ss = xs.iter().map(|&x| { let d = x as f64 - mean; d * d }).sum::<f64>();
    (ss / (n - 1) as f64) as f32
}

// ── Configuration ───────────────────────────────────────────────────────

/// Source of the noise variance sigma^2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigmaSource {
    /// Per-layer variance of the layer gradient L2 norm (doc 07 §3.1/3.3, main arm).
    Grad,
    /// Variance of the step loss over the window, shared by all layers
    /// (doc 07 §3.1 "global" variant; suggestion arm).
    Loss,
}

/// Which rows get frozen at an evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GarimpoMode {
    /// RIC threshold `2*sigma2*ln(fan_in)` with hysteresis (the method).
    Ric,
    /// Control: freeze the same per-layer count as a ric run, lowest row weight norm.
    Magnitude,
    /// Control: freeze the same per-layer count as a ric run, seeded random rows.
    Random,
}

/// Configuration for Garimpo-Guided Training.
#[derive(Clone, Debug)]
pub struct GarimpoConfig {
    /// No evaluation at or before this step.
    pub warmup_steps: u64,
    /// Evaluate when `step % prune_interval == 0` (step counted from 1).
    pub prune_interval: u64,
    /// EMA coefficient for the contribution (doc: 0.01).
    pub ema_alpha: f32,
    /// Revival needs `ema > hysteresis * threshold` (doc: 1.5).
    pub hysteresis: f32,
    /// Window for sigma^2 (doc: 100 steps).
    pub window_size: usize,
    /// sigma^2 source.
    pub sigma: SigmaSource,
    /// Freeze rule.
    pub mode: GarimpoMode,
    /// Seed for the random control.
    pub seed: u64,
}

impl Default for GarimpoConfig {
    fn default() -> Self {
        Self {
            warmup_steps: 200,
            prune_interval: 100,
            ema_alpha: 0.01,
            hysteresis: 1.5,
            window_size: 100,
            sigma: SigmaSource::Grad,
            mode: GarimpoMode::Ric,
            seed: 42,
        }
    }
}

// ── Pure decision logic (unit tested) ───────────────────────────────────

/// RIC threshold `2*sigma2*ln(fan_in)`.
pub fn ric_threshold(sigma2: f32, fan_in: usize) -> f32 {
    2.0 * sigma2 * (fan_in.max(2) as f32).ln()
}

/// Apply the RIC rule to one layer. Returns `(newly_frozen, revived)`.
pub fn decide_ric(ema: &[f32], frozen: &mut [bool], threshold: f32, hysteresis: f32) -> (usize, usize) {
    let mut nf = 0;
    let mut rv = 0;
    for (j, f) in frozen.iter_mut().enumerate() {
        if !*f && ema[j] <= threshold {
            *f = true;
            nf += 1;
        } else if *f && ema[j] > hysteresis * threshold {
            *f = false;
            rv += 1;
        }
    }
    (nf, rv)
}

/// Freeze exactly the `k` rows with the lowest `score` (ties by index).
/// `order` is scratch of length `score.len()`. Returns `(newly_frozen, revived)`.
pub fn decide_lowest_k(score: &[f32], frozen: &mut [bool], k: usize, order: &mut [usize]) -> (usize, usize) {
    let n = score.len();
    for (i, o) in order.iter_mut().enumerate().take(n) {
        *o = i;
    }
    order[..n].sort_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let mut nf = 0;
    let mut rv = 0;
    for (rank, &j) in order[..n].iter().enumerate() {
        let want = rank < k;
        if want && !frozen[j] { nf += 1; }
        if !want && frozen[j] { rv += 1; }
        frozen[j] = want;
    }
    (nf, rv)
}

/// Bring the number of frozen rows to exactly `k` by freezing random active
/// rows or reviving random frozen rows; untouched rows keep their state.
/// `idx` is scratch of length `frozen.len()`. Returns `(newly_frozen, revived)`.
pub fn decide_random_k(frozen: &mut [bool], k: usize, rng: &mut SimpleRng, idx: &mut [usize]) -> (usize, usize) {
    let cur = frozen.iter().filter(|&&f| f).count();
    if cur == k {
        return (0, 0);
    }
    let grow = k > cur;
    // Candidates: active rows when growing, frozen rows when shrinking.
    let mut m = 0;
    for (j, &f) in frozen.iter().enumerate() {
        if f != grow {
            idx[m] = j;
            m += 1;
        }
    }
    let need = if grow { k - cur } else { cur - k };
    // Partial Fisher-Yates.
    for t in 0..need {
        let r = t + (rng.next_u64() % (m - t) as u64) as usize;
        idx.swap(t, r);
        frozen[idx[t]] = grow;
    }
    if grow { (need, 0) } else { (0, need) }
}

/// Median of `xs` using `scratch` (same length). Returns 0 for empty input.
pub fn median(xs: &[f32], scratch: &mut [f32]) -> f32 {
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    scratch[..n].copy_from_slice(xs);
    scratch[..n].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if n % 2 == 1 { scratch[n / 2] } else { 0.5 * (scratch[n / 2 - 1] + scratch[n / 2]) }
}

/// Per-evaluation frozen counts read from a ric run's `--garimpo-log`.
#[derive(Debug, Clone)]
pub struct GarimpoReplay {
    /// `(step, frozen count per layer)` in file order.
    pub entries: Vec<(u64, Vec<usize>)>,
}

impl GarimpoReplay {
    /// Parse lines `eval <step> <c0> <c1> ...`; other lines are ignored.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut entries = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let mut it = line.split_whitespace();
            if it.next() != Some("eval") {
                continue;
            }
            let step: u64 = it.next().ok_or(format!("line {}: missing step", ln + 1))?
                .parse().map_err(|e| format!("line {}: bad step: {e}", ln + 1))?;
            let counts: Result<Vec<usize>, _> = it.map(|s| s.parse::<usize>()).collect();
            let counts = counts.map_err(|e| format!("line {}: bad count: {e}", ln + 1))?;
            entries.push((step, counts));
        }
        if entries.is_empty() {
            return Err("garimpo replay file has no 'eval' lines".into());
        }
        Ok(Self { entries })
    }
}

// ── Statistics ──────────────────────────────────────────────────────────

/// Statistics from one evaluation.
#[derive(Debug, Default, Clone)]
pub struct GarimpoStats {
    /// Step at which the evaluation ran.
    pub step: u64,
    /// False when the sigma^2 window was not full (no decision taken).
    pub decided: bool,
    /// Total tracked rows.
    pub total_neurons: usize,
    /// Rows not frozen after the evaluation.
    pub active_neurons: usize,
    /// Rows frozen by this evaluation.
    pub newly_frozen: usize,
    /// Rows revived by this evaluation.
    pub newly_revived: usize,
    /// Mean over layers of sigma^2.
    pub mean_sigma2: f32,
    /// Mean over layers of the RIC threshold.
    pub mean_threshold: f32,
    /// Median over all tracked rows of the contribution EMA.
    pub median_ema: f32,
    /// Max over all tracked rows of the contribution EMA.
    pub max_ema: f32,
}

impl GarimpoStats {
    /// Fraction of rows still active.
    pub fn active_ratio(&self) -> f32 {
        if self.total_neurons == 0 { 1.0 } else { self.active_neurons as f32 / self.total_neurons as f32 }
    }

    /// One log line.
    pub fn log_line(&self) -> String {
        if !self.decided {
            return format!("garimpo step {} | window not full, no decision", self.step);
        }
        format!(
            "garimpo step {} | active {}/{} ({:.1}%) | newly_frozen {} | revived {} | sigma2_mean {:.4e} | thr_mean {:.4e} | ema_median {:.4e} | ema_max {:.4e}",
            self.step, self.active_neurons, self.total_neurons, self.active_ratio() * 100.0,
            self.newly_frozen, self.newly_revived, self.mean_sigma2, self.mean_threshold,
            self.median_ema, self.max_ema,
        )
    }
}

// ── Scheduler with device state ─────────────────────────────────────────

/// One tracked weight matrix `[n_out, fan_in]`.
struct Layer {
    n_out: usize,
    fan_in: usize,
    w: GpuPtr,
    g: GpuPtr,
    m: GpuPtr,
    v: GpuPtr,
    frozen: Vec<bool>,
    ema_dev: GpuPtr,
    rowsq_dev: GpuPtr,
    ring_dev: GpuPtr,
    ticket_dev: GpuPtr,
    mask_dev: GpuPtr,
    mask_host: Vec<f32>,
    ema_host: Vec<f32>,
}

/// Garimpo-Guided Training scheduler (device tracking + host decisions).
pub struct GarimpoScheduler {
    config: GarimpoConfig,
    layers: Vec<Layer>,
    /// Number of tracking steps done (ring pushes per layer).
    pushes: u64,
    loss_ring: RingBuffer,
    ring_host: Vec<f32>,
    order_scratch: Vec<usize>,
    median_scratch: Vec<f32>,
    all_ema_scratch: Vec<f32>,
    masks: Vec<(GpuPtr, GpuPtr, usize)>,
    rng: SimpleRng,
    replay: Option<GarimpoReplay>,
    eval_index: usize,
    log: Option<std::io::BufWriter<std::fs::File>>,
}

impl GarimpoScheduler {
    /// Create an empty scheduler.
    pub fn new(config: GarimpoConfig) -> Self {
        Self {
            loss_ring: RingBuffer::new(config.window_size),
            ring_host: vec![0.0; config.window_size],
            rng: SimpleRng::new(config.seed ^ 0x6a09_e667_f3bc_c908),
            config,
            layers: Vec::new(),
            pushes: 0,
            order_scratch: Vec::new(),
            median_scratch: Vec::new(),
            all_ema_scratch: Vec::new(),
            masks: Vec::new(),
            replay: None,
            eval_index: 0,
            log: None,
        }
    }

    /// Attach a replay (required for magnitude/random modes).
    pub fn set_replay(&mut self, replay: GarimpoReplay) {
        self.replay = Some(replay);
    }

    /// Write per-evaluation per-layer frozen counts to this file.
    pub fn set_log(&mut self, file: std::fs::File) {
        self.log = Some(std::io::BufWriter::new(file));
    }

    /// Register a weight matrix `[n_out, fan_in]` (allocates device state once).
    #[allow(clippy::too_many_arguments)]
    pub fn add_layer(
        &mut self, n_out: usize, fan_in: usize,
        w: GpuPtr, g: GpuPtr, m: GpuPtr, v: GpuPtr,
        gpu: &mut GpuContext,
    ) {
        let alloc0 = |gpu: &mut GpuContext, n: usize, val: f32| -> GpuPtr {
            let p = gpu.alloc_f32(n).expect("garimpo alloc");
            unsafe { gpu.fill_f32(p, val, n).expect("garimpo fill"); }
            p
        };
        let ema_dev = alloc0(gpu, n_out, 0.0);
        let rowsq_dev = alloc0(gpu, n_out, 0.0);
        let ring_dev = alloc0(gpu, self.config.window_size, 0.0);
        let ticket_dev = alloc0(gpu, 1, 0.0); // bit pattern 0 == u32 0
        let mask_dev = alloc0(gpu, n_out, 1.0);
        self.masks.push((w, mask_dev, fan_in));
        let total = self.total_count() + n_out;
        self.all_ema_scratch.resize(total, 0.0);
        self.median_scratch.resize(total.max(n_out), 0.0);
        if self.order_scratch.len() < n_out {
            self.order_scratch.resize(n_out, 0);
        }
        self.layers.push(Layer {
            n_out, fan_in, w, g, m, v,
            frozen: vec![false; n_out],
            ema_dev, rowsq_dev, ring_dev, ticket_dev, mask_dev,
            mask_host: vec![1.0; n_out],
            ema_host: vec![0.0; n_out],
        });
    }

    /// Masks for [`BrasaModel::adam_step_masked`](crate::model::BrasaModel::adam_step_masked).
    pub fn masks(&self) -> &[(GpuPtr, GpuPtr, usize)] {
        &self.masks
    }

    /// Record the step loss (used by `SigmaSource::Loss`).
    pub fn record_loss(&mut self, loss: f32) {
        self.loss_ring.push(loss);
    }

    /// Per-step device tracking: one kernel per layer, no D2H.
    /// Call after the gradient is final for the step and before AdamW.
    pub fn track(&mut self, gpu: &mut GpuContext) {
        let slot = (self.pushes % self.config.window_size as u64) as usize;
        for l in &self.layers {
            unsafe {
                gpu.garimpo_track(
                    l.w, l.g, l.ema_dev, l.rowsq_dev, l.ring_dev, l.ticket_dev,
                    l.n_out, l.fan_in, self.config.ema_alpha, slot,
                ).expect("garimpo_track");
            }
        }
        self.pushes += 1;
    }

    /// True if `step` (1-based, the step just computed) is an evaluation step.
    pub fn should_evaluate(&self, step: u64) -> bool {
        step > self.config.warmup_steps && step % self.config.prune_interval == 0
    }

    fn window_full(&self) -> bool {
        match self.config.sigma {
            SigmaSource::Grad => self.pushes >= self.config.window_size as u64,
            SigmaSource::Loss => self.loss_ring.is_full(),
        }
    }

    /// Run one evaluation at `step` (D2H of EMA/ring happens only here).
    pub fn evaluate(&mut self, step: u64, gpu: &mut GpuContext) -> Result<GarimpoStats, String> {
        let mut st = GarimpoStats { step, total_neurons: self.total_count(), ..Default::default() };
        if !self.window_full() {
            st.active_neurons = self.active_count();
            return Ok(st);
        }
        st.decided = true;

        let targets: Option<Vec<usize>> = match self.config.mode {
            GarimpoMode::Ric => None,
            _ => {
                let rp = self.replay.as_ref().ok_or("garimpo control mode needs --garimpo-replay")?;
                let (rstep, counts) = rp.entries.get(self.eval_index)
                    .ok_or(format!("garimpo replay has no entry #{} (step {step})", self.eval_index))?;
                if *rstep != step {
                    return Err(format!("garimpo replay entry #{} is for step {rstep}, now at step {step}", self.eval_index));
                }
                if counts.len() != self.layers.len() {
                    return Err(format!("garimpo replay has {} layers, model has {}", counts.len(), self.layers.len()));
                }
                Some(counts.clone())
            }
        };
        self.eval_index += 1;

        let loss_sigma2 = self.loss_ring.variance_full();
        let mut sum_s2 = 0.0f64;
        let mut sum_thr = 0.0f64;
        let mut off = 0usize;
        let mut detail = String::new();
        for li in 0..self.layers.len() {
            let ws = self.config.window_size;
            let (n_out, fan_in) = (self.layers[li].n_out, self.layers[li].fan_in);
            let sigma2 = match self.config.sigma {
                SigmaSource::Grad => {
                    unsafe {
                        gpu.copy_d2h(self.layers[li].ring_dev, &mut self.ring_host[..ws])
                            .map_err(|e| format!("D2H garimpo ring: {e}"))?;
                    }
                    variance(&self.ring_host[..ws])
                }
                SigmaSource::Loss => loss_sigma2.unwrap_or(0.0),
            };
            let thr = ric_threshold(sigma2, fan_in);
            sum_s2 += sigma2 as f64;
            sum_thr += thr as f64;

            let layer = &mut self.layers[li];
            unsafe {
                gpu.copy_d2h(layer.ema_dev, &mut layer.ema_host)
                    .map_err(|e| format!("D2H garimpo ema: {e}"))?;
            }
            self.all_ema_scratch[off..off + n_out].copy_from_slice(&layer.ema_host);
            off += n_out;

            let (nf, rv) = match (self.config.mode, &targets) {
                (GarimpoMode::Ric, _) => decide_ric(&layer.ema_host, &mut layer.frozen, thr, self.config.hysteresis),
                (GarimpoMode::Magnitude, Some(t)) => {
                    unsafe {
                        gpu.garimpo_row_sqnorm(layer.w, layer.rowsq_dev, n_out, fan_in)
                            .map_err(|e| format!("row_sqnorm: {e}"))?;
                        // Reuse mask_host as the score buffer, then rewrite it below.
                        gpu.copy_d2h(layer.rowsq_dev, &mut layer.mask_host)
                            .map_err(|e| format!("D2H row norms: {e}"))?;
                    }
                    decide_lowest_k(&layer.mask_host, &mut layer.frozen, t[li].min(n_out), &mut self.order_scratch)
                }
                (GarimpoMode::Random, Some(t)) => {
                    decide_random_k(&mut layer.frozen, t[li].min(n_out), &mut self.rng, &mut self.order_scratch)
                }
                _ => unreachable!(),
            };
            st.newly_frozen += nf;
            st.newly_revived += rv;

            for (mh, &f) in layer.mask_host.iter_mut().zip(layer.frozen.iter()) {
                *mh = if f { 0.0 } else { 1.0 };
            }
            let n_frozen = layer.frozen.iter().filter(|&&f| f).count();
            unsafe {
                gpu.copy_h2d(&layer.mask_host, layer.mask_dev)
                    .map_err(|e| format!("H2D garimpo mask: {e}"))?;
                // doc 07 §3.4: zero_momentum(j) for frozen rows (idempotent).
                gpu.garimpo_zero_frozen_moments(layer.m, layer.v, layer.mask_dev, n_out * fan_in, fan_in)
                    .map_err(|e| format!("zero frozen moments: {e}"))?;
            }
            let med = median(&layer.ema_host, &mut self.median_scratch);
            let mx = layer.ema_host.iter().cloned().fold(0.0f32, f32::max);
            detail.push_str(&format!(
                "# layer {li} n_out {n_out} fan_in {fan_in} sigma2 {sigma2:.6e} thr {thr:.6e} ema_median {med:.6e} ema_max {mx:.6e} frozen {n_frozen} newly_frozen {nf} revived {rv}\n"
            ));
        }
        let nl = self.layers.len().max(1) as f64;
        st.mean_sigma2 = (sum_s2 / nl) as f32;
        st.mean_threshold = (sum_thr / nl) as f32;
        st.median_ema = median(&self.all_ema_scratch, &mut self.median_scratch);
        st.max_ema = self.all_ema_scratch.iter().cloned().fold(0.0f32, f32::max);
        st.active_neurons = self.active_count();

        if let Some(w) = self.log.as_mut() {
            let mut line = format!("eval {step}");
            for l in &self.layers {
                line.push_str(&format!(" {}", l.frozen.iter().filter(|&&f| f).count()));
            }
            writeln!(w, "{line}").map_err(|e| format!("garimpo log: {e}"))?;
            w.write_all(detail.as_bytes()).map_err(|e| format!("garimpo log: {e}"))?;
            w.flush().map_err(|e| format!("garimpo log: {e}"))?;
        }
        Ok(st)
    }

    /// Host copy of the frozen flags of a layer.
    pub fn frozen_mask(&self, layer_idx: usize) -> Option<&[bool]> {
        self.layers.get(layer_idx).map(|l| l.frozen.as_slice())
    }

    /// Weight pointer and shape `(w, n_out, fan_in)` of a layer.
    pub fn layer_weight(&self, layer_idx: usize) -> Option<(GpuPtr, usize, usize)> {
        self.layers.get(layer_idx).map(|l| (l.w, l.n_out, l.fan_in))
    }

    /// Number of active rows.
    pub fn active_count(&self) -> usize {
        self.layers.iter().flat_map(|l| &l.frozen).filter(|&&f| !f).count()
    }

    /// Number of tracked rows.
    pub fn total_count(&self) -> usize {
        self.layers.iter().map(|l| l.n_out).sum()
    }

    /// Number of tracked matrices.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Active parameter count of the tracked matrices: sum of active rows * fan_in.
    pub fn active_tracked_params(&self) -> usize {
        self.layers.iter().map(|l| l.frozen.iter().filter(|&&f| !f).count() * l.fan_in).sum()
    }

    /// Total parameter count of the tracked matrices.
    pub fn total_tracked_params(&self) -> usize {
        self.layers.iter().map(|l| l.n_out * l.fan_in).sum()
    }
}

impl Drop for GarimpoScheduler {
    fn drop(&mut self) {
        for l in &self.layers {
            for p in [l.ema_dev, l.rowsq_dev, l.ring_dev, l.ticket_dev, l.mask_dev] {
                if !p.is_null() {
                    unsafe { iara_hip::ffi::hipFree(p.0 as *mut c_void); }
                }
            }
        }
    }
}

// ── G5: RIC "still learning?" stop test ─────────────────────────────────

/// One decision of the G5 stop test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RicStopDecision {
    /// Training step of the held-out evaluation.
    pub step: u64,
    /// Number of tests so far, this one included (W).
    pub w: u64,
    /// I = mean of the previous 10 checks minus mean of the last 10.
    pub improvement: f64,
    /// Noise variance per check: Var(first differences over the last 20) / 2.
    pub s2: f64,
    /// Var(I) = 2 * s2 / 10.
    pub var_i: f64,
    /// 2 * Var(I) * ln(max(W, 2)).
    pub threshold: f64,
    /// Stop iff I <= 0 or I^2 <= threshold.
    pub stop: bool,
}

impl RicStopDecision {
    /// Log line.
    pub fn log_line(&self, first_stop: Option<u64>) -> String {
        format!(
            "garimpo-stop step {} | W {} | I {:.6e} | I^2 {:.6e} | s2 {:.6e} | var_I {:.6e} | threshold {:.6e} | decision {} | first_stop {}",
            self.step, self.w, self.improvement, self.improvement * self.improvement,
            self.s2, self.var_i, self.threshold,
            if self.stop { "STOP" } else { "continue" },
            first_stop.map_or("none".to_string(), |s| s.to_string()),
        )
    }
}

/// G5 (CPU screening round 3): RIC as a test of whether the held-out loss is
/// still improving more than its noise explains. Fed one held-out loss per
/// check; tests start once 20 checks exist.
#[derive(Clone, Debug, Default)]
pub struct RicStop {
    hist: Vec<f64>,
    n_tests: u64,
    first_stop: Option<u64>,
}

impl RicStop {
    /// Empty history.
    pub fn new() -> Self {
        Self { hist: Vec::with_capacity(1024), n_tests: 0, first_stop: None }
    }

    /// First step at which the test said stop.
    pub fn first_stop(&self) -> Option<u64> {
        self.first_stop
    }

    /// Number of held-out checks observed.
    pub fn checks(&self) -> usize {
        self.hist.len()
    }

    /// Append one held-out loss; returns the decision once >= 20 checks exist.
    pub fn observe(&mut self, step: u64, val_loss: f64) -> Option<RicStopDecision> {
        self.hist.push(val_loss);
        let k = self.hist.len();
        if k < 20 {
            return None;
        }
        let last20 = &self.hist[k - 20..];
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let improvement = mean(&last20[..10]) - mean(&last20[10..]);
        // Population variance of the 19 first differences (as the screening's `variance`).
        let nd = 19.0;
        let dmean = (last20[19] - last20[0]) / nd;
        let mut var_d = 0.0;
        for i in 0..19 {
            let e = (last20[i + 1] - last20[i]) - dmean;
            var_d += e * e;
        }
        var_d /= nd;
        let s2 = var_d / 2.0;
        let var_i = 2.0 * s2 / 10.0;
        self.n_tests += 1;
        let threshold = 2.0 * var_i * (self.n_tests.max(2) as f64).ln();
        let stop = improvement <= 0.0 || improvement * improvement <= threshold;
        if stop && self.first_stop.is_none() {
            self.first_stop = Some(step);
        }
        Some(RicStopDecision { step, w: self.n_tests, improvement, s2, var_i, threshold, stop })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ric_stop_waits_for_20_checks() {
        let mut r = RicStop::new();
        for i in 0..19 {
            assert!(r.observe(i, 10.0 - i as f64).is_none());
        }
        // Linear descent: I = 5.5 - (-4.5) = 10, differences constant -> var 0 -> continue.
        let d = r.observe(19, -9.0).unwrap();
        assert_eq!(d.w, 1);
        assert!((d.improvement - 10.0).abs() < 1e-12);
        assert!(d.var_i.abs() < 1e-24);
        assert!(!d.stop);
        assert_eq!(r.first_stop(), None);
    }

    #[test]
    fn ric_stop_flat_series_stops() {
        let mut r = RicStop::new();
        let mut last = None;
        for i in 0..20 {
            last = r.observe(i * 10, 3.0);
        }
        let d = last.unwrap();
        assert_eq!(d.improvement, 0.0);
        assert!(d.stop);
        assert_eq!(r.first_stop(), Some(190));
    }

    #[test]
    fn ric_stop_hand_computed_noisy_series() {
        // x_i = (i odd ? 1 : 0) - c*i, i = 0..19.
        // I = 10c. Differences: 10 of (1-c), 9 of (-1-c); population variance
        // = (10*(18/19)^2 + 9*(20/19)^2)/19 = 6840/6859. s2 = 3420/6859,
        // Var(I) = 684/6859 = 0.0997230, W = 1 -> threshold = 2*Var(I)*ln 2 = 0.1382447.
        let run = |c: f64| {
            let mut r = RicStop::new();
            let mut last = None;
            for i in 0..20 {
                let x = (i % 2) as f64 - c * i as f64;
                last = r.observe(i, x);
            }
            last.unwrap()
        };
        let d = run(0.03); // I^2 = 0.09 <= 0.138 -> stop
        assert!((d.improvement - 0.3).abs() < 1e-12);
        assert!((d.var_i - 684.0 / 6859.0).abs() < 1e-12, "{}", d.var_i);
        assert!((d.threshold - 2.0 * 684.0 / 6859.0 * 2f64.ln()).abs() < 1e-12);
        assert!(d.stop);
        let d = run(0.05); // I^2 = 0.25 > 0.138 -> continue
        assert!(!d.stop);
    }

    #[test]
    fn ric_stop_threshold_grows_with_number_of_tests() {
        // Same alternating series continued to 23 checks: 4 tests, the last
        // window starts at i = 3, so the parity pattern flips (10 of (-1-c),
        // 9 of (1-c)): same variance, Var(I) = 684/6859, W = 4.
        let c = 0.05;
        let mut r = RicStop::new();
        let mut last = None;
        for i in 0..23u64 {
            last = r.observe(i, (i % 2) as f64 - c * i as f64);
        }
        let d = last.unwrap();
        assert_eq!((d.w, d.step), (4, 22));
        assert!((d.improvement - 0.5).abs() < 1e-12);
        let thr = 2.0 * 684.0 / 6859.0 * 4f64.ln(); // 0.2764895
        assert!((d.threshold - thr).abs() < 1e-12);
        // I^2 = 0.25 is above the W = 1 and 2 threshold (0.138), below this one.
        assert!(d.stop);
        // W = 3: 2 * 0.0997230 * ln 3 = 0.2191 < 0.25 -> the first stop is check 23 (step 22).
        assert_eq!(r.first_stop(), Some(22));
    }

    #[test]
    fn ring_no_variance_until_full() {
        let mut r = RingBuffer::new(4);
        assert_eq!(r.variance_full(), None);
        r.push(1.0);
        assert_eq!(r.variance_full(), None);
        r.push(2.0);
        r.push(3.0);
        assert_eq!(r.variance_full(), None, "3 of 4 pushed: still no decision");
        r.push(4.0);
        let v = r.variance_full().unwrap();
        assert!((v - 1.6666666).abs() < 1e-5, "var(1,2,3,4)={v}");
        r.push(5.0); // window is now 2,3,4,5
        assert!((r.variance_full().unwrap() - 1.6666666).abs() < 1e-5);
    }

    #[test]
    fn threshold_formula() {
        let t = ric_threshold(0.5, 256);
        assert!((t - 2.0 * 0.5 * 256f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn planted_zero_rows_get_frozen() {
        let ema = [0.0, 5.0, 0.0, 5.0, 1e-9];
        let mut frozen = [false; 5];
        let (nf, rv) = decide_ric(&ema, &mut frozen, 0.1, 1.5);
        assert_eq!(frozen, [true, false, true, false, true]);
        assert_eq!((nf, rv), (3, 0));
    }

    #[test]
    fn hysteresis() {
        let thr = 1.0;
        // row0 frozen, between thr and 1.5thr -> stays frozen
        // row1 frozen, above 1.5thr -> revived
        // row2 active, between -> stays active
        // row3 active, exactly thr -> frozen (<=)
        let ema = [1.2, 1.6, 1.2, 1.0];
        let mut frozen = [true, true, false, false];
        let (nf, rv) = decide_ric(&ema, &mut frozen, thr, 1.5);
        assert_eq!(frozen, [true, false, false, true]);
        assert_eq!((nf, rv), (1, 1));
    }

    #[test]
    fn lowest_k_exact_count() {
        let score = [3.0, 1.0, 2.0, 0.5, 9.0];
        let mut frozen = [false, false, false, false, true];
        let mut order = [0usize; 5];
        let (nf, rv) = decide_lowest_k(&score, &mut frozen, 2, &mut order);
        assert_eq!(frozen, [false, true, false, true, false]);
        assert_eq!((nf, rv), (2, 1));
    }

    #[test]
    fn random_k_exact_and_stable() {
        let mut rng = SimpleRng::new(7);
        let mut frozen = [false; 50];
        let mut idx = [0usize; 50];
        let (nf, _) = decide_random_k(&mut frozen, 20, &mut rng, &mut idx);
        assert_eq!(nf, 20);
        assert_eq!(frozen.iter().filter(|&&f| f).count(), 20);
        let before = frozen;
        let (nf2, rv2) = decide_random_k(&mut frozen, 25, &mut rng, &mut idx);
        assert_eq!((nf2, rv2), (5, 0));
        // Previously frozen rows stay frozen when growing.
        for j in 0..50 { if before[j] { assert!(frozen[j]); } }
        let (_, rv3) = decide_random_k(&mut frozen, 10, &mut rng, &mut idx);
        assert_eq!(rv3, 15);
        assert_eq!(frozen.iter().filter(|&&f| f).count(), 10);
    }

    #[test]
    fn replay_parse() {
        let r = GarimpoReplay::parse("eval 300 1 2 3\n# layer 0 ...\neval 400 4 5 6\n").unwrap();
        assert_eq!(r.entries.len(), 2);
        assert_eq!(r.entries[1], (400, vec![4, 5, 6]));
        assert!(GarimpoReplay::parse("# nothing\n").is_err());
    }

    #[test]
    fn median_works() {
        let mut s = [0.0f32; 4];
        assert_eq!(median(&[3.0, 1.0, 2.0], &mut s), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0], &mut s), 2.5);
    }

    #[test]
    fn evaluate_step_rule() {
        let s = GarimpoScheduler::new(GarimpoConfig { warmup_steps: 200, prune_interval: 100, ..Default::default() });
        assert!(!s.should_evaluate(100));
        assert!(!s.should_evaluate(200), "doc: t > W");
        assert!(!s.should_evaluate(250));
        assert!(s.should_evaluate(300));
    }
}
