//! Stress-guided training arms (E1).
//!
//! - `Scale`: each sample's own gradient is multiplied by
//!   `clamp(loss_s / threshold, min_scale, max_scale)` (literal E1 arm).
//! - `Select`: gate form — a sample trains only if its loss is above
//!   `gate_factor * EMA(per-sample loss)`; all samples train during warm-up.
//! - `Random`: paired control — trains, at every step, the same NUMBER of
//!   samples as a `Select` run did (replayed from its `--stress-log`),
//!   chosen with a seeded PRNG.
//! - `S2Weight` / `S2Select`: the signal is the REDUCIBLE surprise
//!   S2 = (model mean NLL on the window) - (NLL of an online byte-trigram
//!   reference, `TrigramRef`, on the same bytes). A sample is gated when S2
//!   is above the EMA of the per-step mean S2 (`stress_s2_weight_f32`).
//!   Weight arm: gated samples weight `w_hi`, others 1, normalised by the
//!   sum of weights. Select arm: gated 1, others 0, normalised by the count.
//! - `S2WeightRandom` / `S2SelectRandom`: paired controls replaying the
//!   per-step gated count of the S2 run.
//!
//! The per-sample weight is computed on the device from the loss already
//! on the device and multiplies the backward seed (`d_logits`), so each
//! weight affects only its own sample. No per-sample D2H.

use crate::model::SimpleRng;

/// Stress arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StressMode {
    /// Baseline (no stress weighting).
    Off,
    /// Per-sample gradient scaling.
    Scale,
    /// Calibrated gate (learn only when stress is above threshold).
    Select,
    /// Same per-step count as a Select run, random samples.
    Random,
    /// S2 weight: every sample trains; samples whose reducible surprise
    /// (loss - trigram reference NLL) is above the gate get weight `w_hi`,
    /// the others 1. Gradient normalised by the sum of weights.
    S2Weight,
    /// S2 select: only samples above the gate train (weights 1 / 0).
    /// Gradient normalised by the number of trained samples.
    S2Select,
    /// Paired control of `S2Weight`: the same per-step number of up-weighted
    /// samples (replayed from its log), chosen at random.
    S2WeightRandom,
    /// Paired control of `S2Select`: the same per-step number of trained
    /// samples (replayed from its log), chosen at random.
    S2SelectRandom,
}

/// How the accumulated (weighted) gradient of a step is normalised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalisation {
    /// Divide by the batch size (baseline, scale).
    BatchSize,
    /// Divide by the number of samples with weight > 0 (select, random, S2 select arms).
    Count,
    /// Divide by the sum of the per-sample weights (S2 weight arms).
    WeightSum,
}

impl StressMode {
    /// Parse `off|scale|select|random|s2-weight|s2-select|s2-weight-random|s2-select-random`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "off" => Some(Self::Off),
            "scale" => Some(Self::Scale),
            "select" => Some(Self::Select),
            "random" => Some(Self::Random),
            "s2-weight" => Some(Self::S2Weight),
            "s2-select" => Some(Self::S2Select),
            "s2-weight-random" => Some(Self::S2WeightRandom),
            "s2-select-random" => Some(Self::S2SelectRandom),
            _ => None,
        }
    }

    /// Kernel mode code of `stress_sample_weight_f32` (0 scale, 1 select,
    /// 2 random) or of `stress_s2_weight_f32` (0 gate, 1 random) for S2 arms.
    pub fn kernel_code(self) -> i32 {
        match self {
            Self::Scale => 0,
            Self::Select => 1,
            Self::Random => 2,
            Self::S2Weight | Self::S2Select => 0,
            Self::S2WeightRandom | Self::S2SelectRandom => 1,
            Self::Off => -1,
        }
    }

    /// Whether the accumulated gradient is normalised by the selected count
    /// (Select and Random) instead of by the batch size.
    pub fn normalise_by_count(self) -> bool {
        self.normalisation() == Normalisation::Count
    }

    /// Gradient normalisation used by this arm.
    pub fn normalisation(self) -> Normalisation {
        match self {
            Self::Select | Self::Random | Self::S2Select | Self::S2SelectRandom => Normalisation::Count,
            Self::S2Weight | Self::S2WeightRandom => Normalisation::WeightSum,
            Self::Off | Self::Scale => Normalisation::BatchSize,
        }
    }

    /// Whether this is one of the four S2 arms (uses the trigram reference
    /// and `stress_s2_weight_f32`).
    pub fn is_s2(self) -> bool {
        matches!(self, Self::S2Weight | Self::S2Select | Self::S2WeightRandom | Self::S2SelectRandom)
    }

    /// Whether this arm replays per-step counts from a `--stress-replay` file.
    pub fn needs_replay(self) -> bool {
        matches!(self, Self::Random | Self::S2WeightRandom | Self::S2SelectRandom)
    }

    /// S2 arms: `(w_lo, w_hi)` given the `--stress-s2-weight` value.
    pub fn s2_weights(self, s2_weight: f32) -> (f32, f32) {
        match self {
            Self::S2Weight | Self::S2WeightRandom => (1.0, s2_weight),
            _ => (0.0, 1.0),
        }
    }

    /// S2 arms: whether the replayed / logged per-step count is the number
    /// of gated (up-weighted) samples (weight arms) rather than the number
    /// of samples that trained (select arms).
    pub fn s2_count_is_gated(self) -> bool {
        matches!(self, Self::S2Weight | Self::S2WeightRandom)
    }
}

/// CPU reference of `stress_s2_weight_f32` for one sample.
///
/// `state` uses the device layout (at least 11 floats). Returns the weight.
/// Same f32 arithmetic order as the kernel.
#[allow(clippy::too_many_arguments)]
pub fn s2_weight_reference(
    state: &mut [f32], loss_sum: f32, ref_nll: f32, mask: f32,
    sample_idx: usize, n_samples: usize, mode: i32, inv_n: f32,
    w_lo: f32, w_hi: f32, ema_alpha: f32, gate_factor: f32, warmup: bool,
) -> f32 {
    if sample_idx == 0 {
        state[6] = 0.0;
        state[9] = 0.0;
        state[10] = 0.0;
    }
    let s = loss_sum * inv_n - ref_nll;
    let (gated, w) = if mode == 0 {
        if warmup || state[8] == 0.0 {
            (false, 1.0)
        } else {
            let ema = state[7];
            let thr = ema + (gate_factor - 1.0) * ema.abs();
            let g = s > thr;
            (g, if g { w_hi } else { w_lo })
        }
    } else {
        let g = mask > 0.0;
        (g, if g { w_hi } else { w_lo })
    };
    state[2] = w;
    if w > 0.0 { state[1] += 1.0; }
    if gated { state[9] += 1.0; }
    state[10] += w;
    state[6] += s;
    if sample_idx == n_samples - 1 {
        let m = state[6] / n_samples as f32;
        if state[8] == 0.0 || warmup {
            state[7] = m;
            state[8] = 1.0;
        } else {
            state[7] = ema_alpha * m + (1.0 - ema_alpha) * state[7];
        }
    }
    w
}

/// Byte trigram reference model built online from the training stream.
///
/// Interpolated (Dirichlet-prior) back-off, identical to the CPU screening's
/// `OnlineRef` (round 2, `t2b.rs`), with `k = 4`:
///
/// - `p1(x)     = (c1[x] + 1) / (n + 256)`                (add-one unigram)
/// - `p2(x|b)   = (c2[b,x] + k p1(x)) / (c2t[b] + k)`
/// - `p3(x|a,b) = (c3[a,b,x] + k p2(x|b)) / (c3t[a,b] + k)`
///
/// A window's reference NLL is the mean over its targets of `-ln p3` (the
/// first target of a window has only one context byte inside the window and
/// uses `-ln p2`). No look-ahead: a step's windows are all scored with the
/// counts of the previous steps, then added (`add_window`).
pub struct TrigramRef {
    c1: Vec<u32>,
    n: u64,
    c2: Vec<u32>,
    c2t: Vec<u32>,
    c3: Vec<u32>,
    c3t: Vec<u32>,
    k: f64,
}

impl Default for TrigramRef {
    fn default() -> Self {
        Self::new()
    }
}

impl TrigramRef {
    /// Empty counts (64 MB for the trigram table).
    pub fn new() -> Self {
        Self {
            c1: vec![0; 256],
            n: 0,
            c2: vec![0; 256 * 256],
            c2t: vec![0; 256],
            c3: vec![0; 256 * 256 * 256],
            c3t: vec![0; 256 * 256],
            k: 4.0,
        }
    }

    /// Number of target bytes counted so far.
    pub fn n(&self) -> u64 {
        self.n
    }

    /// `p2(x|b)` under the current counts.
    fn p2(&self, b: usize, x: usize) -> f64 {
        let p1 = (self.c1[x] as f64 + 1.0) / (self.n as f64 + 256.0);
        (self.c2[b * 256 + x] as f64 + self.k * p1) / (self.c2t[b] as f64 + self.k)
    }

    /// NLL in nats of `x` after `(a, b)`.
    pub fn nll3(&self, a: u8, b: u8, x: u8) -> f64 {
        let (a, b, x) = (a as usize, b as usize, x as usize);
        let p2 = self.p2(b, x);
        let ab = a * 256 + b;
        let p3 = (self.c3[ab * 256 + x] as f64 + self.k * p2) / (self.c3t[ab] as f64 + self.k);
        -p3.ln()
    }

    /// NLL in nats of `x` after `b` (bigram level).
    pub fn nll2(&self, b: u8, x: u8) -> f64 {
        -self.p2(b as usize, x as usize).ln()
    }

    /// Mean NLL (nats) of the targets of one window. `input[j]` predicts
    /// `target[j]`; `target[j] = input[j + 1]` for a contiguous window.
    pub fn window_nll(&self, input: &[u8], target: &[u8]) -> f64 {
        let n = target.len().min(input.len());
        if n == 0 { return 0.0; }
        let mut s = self.nll2(input[0], target[0]);
        for j in 1..n {
            s += self.nll3(input[j - 1], input[j], target[j]);
        }
        s / n as f64
    }

    /// Add the targets of one window to the counts.
    pub fn add_window(&mut self, input: &[u8], target: &[u8]) {
        let n = target.len().min(input.len());
        for j in 0..n {
            let (b, x) = (input[j] as usize, target[j] as usize);
            self.c1[x] += 1;
            self.n += 1;
            self.c2[b * 256 + x] += 1;
            self.c2t[b] += 1;
            if j >= 1 {
                let ab = input[j - 1] as usize * 256 + b;
                self.c3[ab * 256 + x] += 1;
                self.c3t[ab] += 1;
            }
        }
    }

    /// Score every window of a batch with the current counts into `out`,
    /// then add all of them (no look-ahead within the step).
    pub fn score_then_add(&mut self, input: &[u8], target: &[u8], batch: usize, seq_len: usize, out: &mut [f32]) {
        for s in 0..batch {
            let r = s * seq_len..(s + 1) * seq_len;
            out[s] = self.window_nll(&input[r.clone()], &target[r]) as f32;
        }
        for s in 0..batch {
            let r = s * seq_len..(s + 1) * seq_len;
            self.add_window(&input[r.clone()], &target[r]);
        }
    }
}

/// Parse a stress log / replay file: lines `<step> <count> [extra columns]`;
/// `#` lines ignored; columns after the second are ignored (S2 logs).
/// Returns the counts in file order and checks that steps are 1, 2, 3, ...
pub fn parse_stress_replay(text: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let step: u64 = it.next().ok_or(format!("line {}: empty", ln + 1))?
            .parse().map_err(|e| format!("line {}: bad step: {e}", ln + 1))?;
        let count: u32 = it.next().ok_or(format!("line {}: missing count", ln + 1))?
            .parse().map_err(|e| format!("line {}: bad count: {e}", ln + 1))?;
        if step != out.len() as u64 + 1 {
            return Err(format!("line {}: expected step {}, got {step}", ln + 1, out.len() + 1));
        }
        out.push(count);
    }
    if out.is_empty() {
        return Err("stress replay file has no entries".into());
    }
    Ok(out)
}

/// Fill `mask[..b]` with exactly `k` ones at random positions (seeded),
/// zeros elsewhere. `idx` is scratch of length >= `b`. No allocation.
pub fn random_mask(mask: &mut [f32], b: usize, k: usize, rng: &mut SimpleRng, idx: &mut [usize]) {
    let k = k.min(b);
    for (i, slot) in idx.iter_mut().enumerate().take(b) {
        *slot = i;
    }
    for m in mask.iter_mut().take(b) {
        *m = 0.0;
    }
    for t in 0..k {
        let r = t + (rng.next_u64() % (b - t) as u64) as usize;
        idx.swap(t, r);
        mask[idx[t]] = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_modes() {
        assert_eq!(StressMode::parse("select"), Some(StressMode::Select));
        assert_eq!(StressMode::parse("bogus"), None);
        assert!(StressMode::Random.normalise_by_count());
        assert!(!StressMode::Scale.normalise_by_count());
    }

    #[test]
    fn replay_roundtrip() {
        let v = parse_stress_replay("# header\n1 8\n2 3\n3 0\n").unwrap();
        assert_eq!(v, vec![8, 3, 0]);
        assert!(parse_stress_replay("1 8\n3 2\n").is_err());
    }

    #[test]
    fn parse_s2_modes() {
        assert_eq!(StressMode::parse("s2-weight"), Some(StressMode::S2Weight));
        assert_eq!(StressMode::parse("s2-select-random"), Some(StressMode::S2SelectRandom));
        assert_eq!(StressMode::S2Weight.normalisation(), Normalisation::WeightSum);
        assert_eq!(StressMode::S2SelectRandom.normalisation(), Normalisation::Count);
        assert_eq!(StressMode::Scale.normalisation(), Normalisation::BatchSize);
        assert_eq!(StressMode::S2Weight.s2_weights(2.0), (1.0, 2.0));
        assert_eq!(StressMode::S2Select.s2_weights(2.0), (0.0, 1.0));
        assert!(StressMode::S2WeightRandom.needs_replay() && !StressMode::S2Weight.needs_replay());
    }

    #[test]
    fn replay_accepts_s2_columns() {
        let v = parse_stress_replay("# step count gated trained mean_s2 ema_s2\n1 0 0 8 0.1 0.1\n2 3 3 8 -0.2 0.05\n").unwrap();
        assert_eq!(v, vec![0, 3]);
        assert!(parse_stress_replay("1 x\n").is_err());
        assert!(parse_stress_replay("# only header\n").is_err());
    }

    #[test]
    fn trigram_hand_example() {
        // Window "abc": input "ab", targets "bc".
        let mut r = TrigramRef::new();
        let (inp, tgt) = (b"ab", b"bc");
        // Empty counts: p1 = 1/256, p2 = (0 + 4/256)/4 = 1/256, p3 = 1/256 -> ln 256.
        let e0 = r.window_nll(inp, tgt);
        assert!((e0 - 5.545_177_444_5).abs() < 1e-9, "{e0}");
        r.add_window(inp, tgt);
        // Counts: n=2, c1[b]=c1[c]=1, c2[a,b]=c2[b,c]=1, c2t[a]=c2t[b]=1, c3[a,b,c]=1, c3t[a,b]=1.
        // target b | a:   p1 = 2/258, p2 = (1 + 4*2/258)/(1+4) = 0.2062015504
        // target c | a,b: p2 = 0.2062015504, p3 = (1 + 4*p2)/(1+4) = 0.3649612403
        // mean NLL = (-ln 0.2062015504 - ln 0.3649612403)/2 = 1.2934326553
        let e1 = r.window_nll(inp, tgt);
        assert!((e1 - 1.293_432_655_3).abs() < 1e-9, "{e1}");
        assert_eq!(r.n(), 2);
    }

    #[test]
    fn trigram_no_look_ahead() {
        // Two identical windows in one step: both scored with the counts of
        // previous steps only (so equal to a fresh model), then both added.
        let w: Vec<u8> = b"the cat sat on the mat. ".iter().cycle().take(65).copied().collect();
        let (inp, tgt) = (&w[..64], &w[1..65]);
        let mut both_in = inp.to_vec();
        both_in.extend_from_slice(inp);
        let mut both_tgt = tgt.to_vec();
        both_tgt.extend_from_slice(tgt);
        let mut r = TrigramRef::new();
        let fresh = TrigramRef::new().window_nll(inp, tgt) as f32;
        let mut out = [0.0f32; 2];
        r.score_then_add(&both_in, &both_tgt, 2, 64, &mut out);
        assert_eq!(out[0], fresh);
        assert_eq!(out[1], fresh);
        assert_eq!(r.n(), 128);
        // Next step: the same text is now predictable.
        r.score_then_add(&both_in, &both_tgt, 2, 64, &mut out);
        assert!(out[0] < fresh * 0.5, "{} vs {}", out[0], fresh);
    }

    #[test]
    fn trigram_score_ignores_current_and_future_bytes() {
        // The score of window 0 in step 2 must not change when the other
        // window of step 2 or any byte of step 3 changes.
        let mut rng = SimpleRng::new(9);
        let mut bytes = |n: usize| -> Vec<u8> { (0..n).map(|_| b'a' + (rng.next_u64() % 4) as u8).collect() };
        let (b, t) = (2usize, 32usize);
        let steps: Vec<(Vec<u8>, Vec<u8>)> = (0..3).map(|_| (bytes(b * t), bytes(b * t))).collect();
        let run = |steps: &[(Vec<u8>, Vec<u8>)]| {
            let mut r = TrigramRef::new();
            let mut all = Vec::new();
            for (i, o) in steps {
                let mut out = [0.0f32; 2];
                r.score_then_add(i, o, b, t, &mut out);
                all.push(out);
            }
            all
        };
        let base = run(&steps);
        let mut changed = steps.clone();
        changed[1].0[t..].fill(b'z');
        changed[1].1[t..].fill(b'z');
        let alt = run(&changed);
        assert_eq!(alt[0], base[0]);
        assert_eq!(alt[1][0], base[1][0], "window 0 saw window 1 of its own step");
        assert_ne!(alt[1][1], base[1][1]);
        assert_ne!(alt[2], base[2], "step 3 must see the counts of step 2");
        // Changing a window's own targets changes its score only through the
        // scored bytes: prior counts are those of step 1.
        let mut prior = TrigramRef::new();
        for s in 0..b {
            prior.add_window(&steps[0].0[s * t..(s + 1) * t], &steps[0].1[s * t..(s + 1) * t]);
        }
        assert_eq!(base[1][0], prior.window_nll(&steps[1].0[..t], &steps[1].1[..t]) as f32);
    }

    #[test]
    fn s2_reference_gate() {
        let mut st = [0.0f32; 11];
        // Step 1 (EMA not initialised): weight 1, nobody gated; EMA = mean signal.
        let w0 = s2_weight_reference(&mut st, 10.0, 1.0, 0.0, 0, 2, 0, 0.5, 1.0, 2.0, 0.5, 1.0, false);
        let w1 = s2_weight_reference(&mut st, 6.0, 1.0, 0.0, 1, 2, 0, 0.5, 1.0, 2.0, 0.5, 1.0, false);
        assert_eq!((w0, w1), (1.0, 1.0));
        assert_eq!(st[9], 0.0);
        assert_eq!(st[7], 3.0); // signals 4 and 2
        // Step 2: signal 4 > 3 gated (w_hi), 2 not (w_lo); EMA = 0.5*3 + 0.5*3.
        st[1] = 0.0; // the host zeroes [0..2) at every step
        let w0 = s2_weight_reference(&mut st, 10.0, 1.0, 0.0, 0, 2, 0, 0.5, 1.0, 2.0, 0.5, 1.0, false);
        let w1 = s2_weight_reference(&mut st, 6.0, 1.0, 0.0, 1, 2, 0, 0.5, 1.0, 2.0, 0.5, 1.0, false);
        assert_eq!((w0, w1), (2.0, 1.0));
        assert_eq!((st[9], st[10], st[1]), (1.0, 3.0, 2.0));
        // Negative EMA with gate factor 2: threshold = ema + |ema| = 0.
        st[7] = -1.0;
        let w = s2_weight_reference(&mut st, 1.0, 1.0, 0.0, 0, 2, 0, 1.0, 0.0, 1.0, 0.1, 2.0, false);
        assert_eq!(w, 0.0); // signal 0 is not > 0
        // Random mode follows the mask.
        let w = s2_weight_reference(&mut st, 1.0, 1.0, 1.0, 1, 2, 1, 1.0, 1.0, 2.0, 0.1, 1.0, false);
        assert_eq!(w, 2.0);
        // Warm-up step: weight 1, nobody gated, EMA set to the step mean (not blended).
        st[7] = 100.0;
        let w0 = s2_weight_reference(&mut st, 5.0, 1.0, 0.0, 0, 2, 0, 1.0, 1.0, 2.0, 0.01, 1.0, true);
        let w1 = s2_weight_reference(&mut st, 3.0, 1.0, 0.0, 1, 2, 0, 1.0, 1.0, 2.0, 0.01, 1.0, true);
        assert_eq!((w0, w1, st[9]), (1.0, 1.0, 0.0));
        assert_eq!(st[7], 3.0); // signals 4 and 2
    }

    #[test]
    fn random_mask_exact_k() {
        let mut rng = SimpleRng::new(1);
        let mut mask = [0.0f32; 8];
        let mut idx = [0usize; 8];
        for k in 0..=8 {
            random_mask(&mut mask, 8, k, &mut rng, &mut idx);
            assert_eq!(mask.iter().filter(|&&m| m == 1.0).count(), k);
        }
    }
}
