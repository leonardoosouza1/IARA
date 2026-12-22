//! A sampler chain with the semantics of llama.cpp (`src/llama-sampler.cpp`,
//! `common/sampling.cpp`, studied at commit c351b7e30).
//!
//! The chain runs on the host over the logits the engine already returns: it adds
//! no device work and no device-to-host copy. Every stage is a port of the
//! llama.cpp stage of the same name, in the same default order:
//!
//! `logit bias -> penalties -> DRY -> top-n-sigma -> top-k -> typical -> top-p -> min-p -> XTC -> temperature -> pick`
//!
//! The pick is `dist` (draw from the softmax of what is left), or Mirostat 1 or 2,
//! which replace the whole chain after logit bias and temperature as in llama.cpp.
//!
//! **Random numbers.** Every random stage owns an MT19937 seeded with the request
//! seed (its low 32 bits), and draws uniform numbers the way libstdc++ does
//! (`std::generate_canonical`, two 32-bit words for a double). With the same logits,
//! seed and settings the chain picks the same tokens as llama.cpp built with GCC,
//! except where two logits are exactly equal: llama.cpp sorts with an unstable
//! `std::partial_sort`, this chain breaks ties by the lower token id.
//!
//! What is not here: grammars (GBNF), `adaptive-p` and `infill`.

use std::collections::{HashMap, VecDeque};

// ── MT19937 and libstdc++ uniform numbers ───────────────────────────────────

/// The 32-bit Mersenne Twister of `std::mt19937`.
#[derive(Clone)]
pub struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    /// Seeded as `std::mt19937(seed)`.
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32.wrapping_mul(prev ^ (prev >> 30)).wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
            let mut v = self.state[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                v ^= 0x9908_b0df;
            }
            self.state[i] = v;
        }
        self.index = 0;
    }

    /// Next 32-bit output.
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `std::uniform_real_distribution<double>(0, 1)` of libstdc++: two words.
    pub fn uniform_f64(&mut self) -> f64 {
        let mut sum = self.next_u32() as f64;
        sum += self.next_u32() as f64 * 4_294_967_296.0;
        let r = sum / 18_446_744_073_709_551_616.0;
        if r >= 1.0 { 1.0 - f64::EPSILON / 2.0 } else { r }
    }

    /// `std::uniform_real_distribution<float>(0, 1)` of libstdc++: one word.
    pub fn uniform_f32(&mut self) -> f32 {
        let r = self.next_u32() as f32 / 4_294_967_296.0f32;
        if r >= 1.0 { 1.0 - f32::EPSILON / 2.0 } else { r }
    }
}

// ── Candidates ──────────────────────────────────────────────────────────────

/// One token with its logit and, after a softmax, its probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// Token id.
    pub id: u32,
    /// Logit, changed by the stages.
    pub logit: f32,
    /// Probability, set by the stages that compute a softmax.
    pub p: f32,
}

/// `llama_token_data_array`: the candidates still in play.
#[derive(Default)]
pub struct Candidates {
    /// Candidates in their current order.
    pub data: Vec<Candidate>,
    /// Ordered by descending logit.
    pub sorted: bool,
}

/// Descending logit, then ascending id (deterministic ties).
fn by_logit(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id))
}

impl Candidates {
    fn fill(&mut self, logits: &[f32]) {
        self.data.clear();
        self.data.extend(logits.iter().enumerate().map(|(i, &l)| Candidate { id: i as u32, logit: l, p: 0.0 }));
        self.sorted = false;
    }

    /// `llama_token_data_array_partial_sort_inplace`: keep the `k` largest, sorted.
    fn partial_sort(&mut self, k: usize) {
        let k = k.min(self.data.len());
        if k == 0 {
            self.data.clear();
        } else {
            if k < self.data.len() {
                self.data.select_nth_unstable_by(k - 1, by_logit);
                self.data.truncate(k);
            }
            self.data.sort_unstable_by(by_logit);
        }
        self.sorted = true;
    }

    /// `llama_sampler_softmax_impl`.
    fn softmax(&mut self, do_sort: bool) {
        if do_sort && !self.sorted {
            self.partial_sort(self.data.len());
        }
        if self.data.is_empty() {
            return;
        }
        let max = if self.sorted { self.data[0].logit } else { self.data.iter().fold(self.data[0].logit, |m, c| m.max(c.logit)) };
        let mut sum = 0.0f32;
        for c in &mut self.data {
            c.p = (c.logit - max).exp();
            sum += c.p;
        }
        for c in &mut self.data {
            c.p /= sum;
        }
    }

    /// `llama_sampler_temp_impl`.
    fn temperature(&mut self, temp: f32) {
        if temp <= 0.0 {
            // Keep the first largest logit, mask the rest.
            let mut best = 0;
            for i in 1..self.data.len() {
                if self.data[i].logit > self.data[best].logit {
                    self.data[best].logit = f32::NEG_INFINITY;
                    best = i;
                } else {
                    self.data[i].logit = f32::NEG_INFINITY;
                }
            }
            return;
        }
        for c in &mut self.data {
            c.logit /= temp;
        }
    }

    /// `llama_sample_dist`: `std::discrete_distribution` over the `p` fields.
    fn discrete(&self, rng: &mut Mt19937) -> usize {
        let sum: f64 = self.data.iter().map(|c| c.p as f64).sum();
        let u = rng.uniform_f64();
        let mut cum = 0.0f64;
        let last = self.data.len() - 1;
        for (i, c) in self.data.iter().enumerate() {
            cum += c.p as f64 / sum;
            // libstdc++ forces the last cumulative probability to one.
            if i == last || cum >= u {
                return i;
            }
        }
        last
    }
}

// ── Settings ────────────────────────────────────────────────────────────────

/// A stage that can be placed in the chain (`samplers` of llama.cpp).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageKind {
    /// Repetition, frequency and presence penalties.
    Penalties,
    /// "Don't Repeat Yourself" penalty on continuations of earlier text.
    Dry,
    /// Logits more than n standard deviations below the top are dropped.
    TopNSigma,
    /// The k most likely.
    TopK,
    /// Locally typical sampling.
    Typical,
    /// Nucleus sampling.
    TopP,
    /// Tokens at least p times as likely as the top one.
    MinP,
    /// Exclude top choices.
    Xtc,
    /// Temperature, dynamic when `dynatemp_range > 0`.
    Temperature,
}

impl StageKind {
    /// Name as llama.cpp spells it in `samplers` (`top_k`, `min_p`, ...).
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "penalties" => Self::Penalties,
            "dry" => Self::Dry,
            "top_n_sigma" => Self::TopNSigma,
            "top_k" => Self::TopK,
            "typ_p" | "typical_p" | "typical" => Self::Typical,
            "top_p" => Self::TopP,
            "min_p" => Self::MinP,
            "xtc" => Self::Xtc,
            "temperature" | "temp" => Self::Temperature,
            _ => return None,
        })
    }
}

/// The default order of llama.cpp (`common_params_sampling::samplers`).
pub const DEFAULT_ORDER: [StageKind; 9] = [
    StageKind::Penalties,
    StageKind::Dry,
    StageKind::TopNSigma,
    StageKind::TopK,
    StageKind::Typical,
    StageKind::TopP,
    StageKind::MinP,
    StageKind::Xtc,
    StageKind::Temperature,
];

/// A fresh sampling seed for a request that names none (or a negative one, as
/// llama.cpp's `-1`). Mixes the per-process random keys of the standard
/// library's hasher, the clock and a counter, so two requests (and two server
/// runs) get different seeds. Only the low 32 bits seed the MT19937; they are
/// never all ones, the value llama.cpp reserves for "random".
pub fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    h.write_u128(now);
    let seed = h.finish() & 0xFFFF_FFFF;
    if seed == 0xFFFF_FFFF { 0 } else { seed }
}

/// Settings of one request. `Default` gives the defaults of llama.cpp.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    /// Seed of every random stage (its low 32 bits seed an MT19937).
    pub seed: u64,
    /// Temperature; zero or below picks the most likely token.
    pub temperature: f32,
    /// Dynamic temperature: `temperature ± range`, by normalised entropy.
    pub dynatemp_range: f32,
    /// Exponent of the dynamic temperature.
    pub dynatemp_exponent: f32,
    /// Top-k; zero or below keeps all.
    pub top_k: i32,
    /// Top-p; 1 keeps all.
    pub top_p: f32,
    /// Min-p; 0 keeps all.
    pub min_p: f32,
    /// Typical-p; 1 keeps all.
    pub typical_p: f32,
    /// Top-n-sigma; zero or below keeps all.
    pub top_n_sigma: f32,
    /// XTC: chance of excluding top choices (0 disables).
    pub xtc_probability: f32,
    /// XTC: probability above which a choice counts as top (above 0.5 disables).
    pub xtc_threshold: f32,
    /// Fewest candidates that top-p, min-p, typical and XTC keep.
    pub min_keep: usize,
    /// Tokens the penalties look back at (0 disables, -1 the whole context).
    pub repeat_last_n: i32,
    /// Repetition penalty (1 disables).
    pub repeat_penalty: f32,
    /// Subtracted once per earlier occurrence.
    pub frequency_penalty: f32,
    /// Subtracted once if the token occurred.
    pub presence_penalty: f32,
    /// DRY multiplier (0 disables).
    pub dry_multiplier: f32,
    /// DRY base of the exponential penalty.
    pub dry_base: f32,
    /// Repeats up to this length go unpunished.
    pub dry_allowed_length: i32,
    /// Tokens DRY looks back at (0 disables, -1 the whole context).
    pub dry_penalty_last_n: i32,
    /// Token sequences that end a repeat for DRY (first token, then the rest).
    pub dry_breakers: Vec<Vec<u32>>,
    /// 0 off, 1 Mirostat, 2 Mirostat 2.0.
    pub mirostat: u8,
    /// Mirostat target surprise.
    pub mirostat_tau: f32,
    /// Mirostat learning rate.
    pub mirostat_eta: f32,
    /// Added to the logit of a token (`-inf` bans it).
    pub logit_bias: Vec<(u32, f32)>,
    /// Order of the stages.
    pub order: Vec<StageKind>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            seed: 0,
            temperature: 0.8,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            typical_p: 1.0,
            top_n_sigma: -1.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            min_keep: 0,
            repeat_last_n: 64,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
            dry_breakers: Vec::new(),
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            logit_bias: Vec::new(),
            order: DEFAULT_ORDER.to_vec(),
        }
    }
}

/// Most logit-bias entries and DRY breakers a request may carry.
pub const MAX_LIST: usize = 1024;
/// Longest DRY breaker (llama.cpp truncates at 40 characters).
pub const MAX_BREAKER: usize = 40;

/// DRY breakers of a byte-level model: the bytes of each string.
pub fn byte_breakers<S: AsRef<str>>(breakers: &[S]) -> Vec<Vec<u32>> {
    breakers.iter().map(|s| s.as_ref().bytes().take(MAX_BREAKER).map(u32::from).collect::<Vec<_>>()).filter(|b| !b.is_empty()).collect()
}

/// The DRY breakers of llama.cpp: line break, colon, quote and asterisk.
pub const DEFAULT_DRY_BREAKERS: [&str; 4] = ["\n", ":", "\"", "*"];

impl SamplingParams {
    /// Error if a setting is out of range for a vocabulary of `n_vocab` tokens.
    pub fn validate(&self, n_vocab: usize) -> Result<(), String> {
        let finite = [
            ("temperature", self.temperature), ("dynatemp_range", self.dynatemp_range), ("dynatemp_exponent", self.dynatemp_exponent),
            ("top_p", self.top_p), ("min_p", self.min_p), ("typical_p", self.typical_p), ("top_n_sigma", self.top_n_sigma),
            ("xtc_probability", self.xtc_probability), ("xtc_threshold", self.xtc_threshold), ("repeat_penalty", self.repeat_penalty),
            ("frequency_penalty", self.frequency_penalty), ("presence_penalty", self.presence_penalty), ("dry_multiplier", self.dry_multiplier),
            ("dry_base", self.dry_base), ("mirostat_tau", self.mirostat_tau), ("mirostat_eta", self.mirostat_eta),
        ];
        if let Some((name, v)) = finite.iter().find(|(_, v)| !v.is_finite()) {
            return Err(format!("{name} must be a finite number, got {v}"));
        }
        if self.repeat_penalty <= 0.0 {
            return Err("repeat_penalty must be positive".into());
        }
        if self.mirostat > 2 {
            return Err(format!("mirostat must be 0, 1 or 2, got {}", self.mirostat));
        }
        if self.repeat_last_n < -1 || self.dry_penalty_last_n < -1 || self.dry_allowed_length < 0 {
            return Err("repeat_last_n and dry_penalty_last_n must be -1 or more, dry_allowed_length 0 or more".into());
        }
        if self.logit_bias.len() > MAX_LIST || self.dry_breakers.len() > MAX_LIST {
            return Err(format!("at most {MAX_LIST} logit_bias entries and DRY breakers"));
        }
        if let Some((id, b)) = self.logit_bias.iter().find(|(id, b)| *id as usize >= n_vocab || b.is_nan() || *b == f32::INFINITY) {
            return Err(format!("logit_bias entry ({id}, {b}): ids below {n_vocab}, biases finite or -inf"));
        }
        if self.dry_breakers.iter().any(|b| b.is_empty() || b.len() > MAX_BREAKER || b.iter().any(|&t| t as usize >= n_vocab)) {
            return Err(format!("DRY breakers must hold 1 to {MAX_BREAKER} known tokens"));
        }
        if self.order.len() > 16 {
            return Err("at most 16 stages in samplers".into());
        }
        Ok(())
    }
}

// ── Stages ──────────────────────────────────────────────────────────────────

/// Penalty state: the last tokens and how often each occurs among them.
struct Penalties {
    last_n: usize,
    repeat: f32,
    freq: f32,
    present: f32,
    prev: VecDeque<u32>,
    count: HashMap<u32, i32>,
}

impl Penalties {
    fn accept(&mut self, token: u32) {
        if self.last_n == 0 {
            return;
        }
        *self.count.entry(token).or_insert(0) += 1;
        if self.prev.len() >= self.last_n {
            let old = self.prev.pop_front().expect("full ring");
            let c = self.count.get_mut(&old).expect("counted");
            *c -= 1;
            if *c == 0 {
                self.count.remove(&old);
            }
        }
        self.prev.push_back(token);
    }

    fn apply(&self, cur: &mut Candidates) {
        if self.last_n == 0 || (self.repeat == 1.0 && self.freq == 0.0 && self.present == 0.0) {
            return;
        }
        for c in &mut cur.data {
            let Some(&count) = self.count.get(&c.id) else { continue };
            if c.logit <= 0.0 {
                c.logit *= self.repeat;
            } else {
                c.logit /= self.repeat;
            }
            c.logit -= count as f32 * self.freq + (count > 0) as i32 as f32 * self.present;
        }
        cur.sorted = false;
    }
}

/// DRY state (port of the KoboldCpp sampler as merged in llama.cpp).
struct Dry {
    multiplier: f32,
    base: f32,
    allowed: i32,
    penalty_last_n: i32,
    context: i32,
    /// Breaker head -> tails (without the head).
    breakers: Vec<(u32, Vec<u32>)>,
    /// Newest last; capacity `effective last n`.
    last: VecDeque<u32>,
    capacity: usize,
    repeat_count: Vec<i32>,
    max_repeat: HashMap<u32, i32>,
}

impl Dry {
    fn enabled(&self) -> bool {
        !(self.multiplier == 0.0 || self.base < 1.0 || self.penalty_last_n == 0)
    }

    fn accept(&mut self, token: u32) {
        if !self.enabled() || self.capacity == 0 {
            return;
        }
        if self.last.len() == self.capacity {
            self.last.pop_front();
        }
        self.last.push_back(token);
    }

    /// Token `i` places from the newest (`rat` of llama.cpp's ring buffer).
    fn rat(&self, i: usize) -> u32 {
        self.last[self.last.len() - 1 - i]
    }

    fn apply(&mut self, cur: &mut Candidates) {
        if !self.enabled() {
            return;
        }
        let effective = if self.penalty_last_n == -1 { self.context } else { self.penalty_last_n.max(0) };
        let last_n = (self.last.len() as i32).min(effective).min(self.context);
        if last_n <= self.allowed {
            return;
        }
        let n = last_n as usize;
        self.repeat_count.clear();
        self.repeat_count.resize(n, 0);
        self.max_repeat.clear();

        // 1. The nearest breaker limits how far back a repeat may reach.
        let mut rep_limit = last_n;
        'find: for i in 0..n {
            let token = self.rat(i);
            let mut longest: i32 = -1;
            for (head, tail) in &self.breakers {
                if *head != token {
                    continue;
                }
                let len = tail.len() as i32;
                if len > longest && len <= i as i32 && (0..tail.len()).all(|o| tail[o] == self.rat(i - o - 1)) {
                    longest = len;
                }
            }
            if longest >= 0 {
                rep_limit = i as i32 - longest;
                break 'find;
            }
        }
        if rep_limit < self.allowed {
            return;
        }

        // 2. Reverse Z-algorithm: for each position, how long a suffix of the context ends there.
        let last = n - 1;
        let (mut lt, mut rt) = (0usize, 0usize);
        for k in 1..n {
            if k > rt {
                let mut m = 0;
                while m + k < n && self.rat(m) == self.rat(m + k) {
                    m += 1;
                }
                self.repeat_count[last - k] = (m as i32).min(rep_limit);
                if m > 0 {
                    lt = k;
                    rt = k + m - 1;
                }
            } else {
                let p = k - lt;
                let right = (rt - k + 1) as i32;
                if self.repeat_count[last - p] < right {
                    self.repeat_count[last - k] = self.repeat_count[last - p].min(rep_limit);
                } else {
                    let mut i = rt + 1;
                    while i < n && self.rat(i) == self.rat(i - k) {
                        i += 1;
                    }
                    self.repeat_count[last - k] = ((i - k) as i32).min(rep_limit);
                    lt = k;
                    rt = i - 1;
                }
            }
        }

        // 3. The token after each repeat would extend it.
        for i in 0..n - 1 {
            let len = self.repeat_count[i];
            if len >= self.allowed {
                let token = self.rat(n - 2 - i);
                let e = self.max_repeat.entry(token).or_insert(len);
                if *e < len {
                    *e = len;
                }
            }
        }

        // 4. Exponential penalty, clamped against float overflow.
        const FLOAT_MAX_LOG: f32 = 88.722_84;
        let max_exponent = if self.base > 1.000_001 { (FLOAT_MAX_LOG / self.base.ln()) as i32 } else { 0 };
        for c in &mut cur.data {
            let Some(&len) = self.max_repeat.get(&c.id) else { continue };
            if self.breakers.iter().any(|(h, t)| *h == c.id && t.is_empty()) {
                continue;
            }
            let mut exp = len - self.allowed;
            if max_exponent > 0 && exp > max_exponent {
                exp = max_exponent;
            }
            c.logit -= self.multiplier * self.base.powi(exp);
        }
        cur.sorted = false;
    }
}

fn logit_bias(bias: &[(u32, f32)], cur: &mut Candidates) {
    for &(id, b) in bias {
        let i = id as usize;
        if i < cur.data.len() && cur.data[i].id == id {
            cur.data[i].logit += b;
        } else if let Some(c) = cur.data.iter_mut().find(|c| c.id == id) {
            c.logit += b;
        }
    }
}

fn top_n_sigma(n: f32, cur: &mut Candidates) {
    if n <= 0.0 || cur.data.len() <= 1 {
        return;
    }
    let mut max = cur.data[0].logit;
    let (mut sum, mut valid) = (0.0f32, 0usize);
    for c in &cur.data {
        if c.logit != f32::NEG_INFINITY {
            max = max.max(c.logit);
            sum += c.logit;
            valid += 1;
        }
    }
    let mean = if valid > 0 { sum / valid as f32 } else { 0.0 };
    let mut acc = 0.0f32;
    for c in &cur.data {
        if c.logit != f32::NEG_INFINITY {
            acc += ((c.logit - mean) as f64).powi(2) as f32;
        }
    }
    let std = if valid > 0 { (acc / valid as f32).sqrt() } else { 0.0 };
    for c in &mut cur.data {
        if c.logit < max - n * std {
            c.logit = f32::NEG_INFINITY;
        }
    }
    cur.softmax(true);
}

fn top_k(k: i32, cur: &mut Candidates) {
    if k <= 0 {
        return;
    }
    let k = (k as usize).min(cur.data.len());
    if cur.sorted {
        cur.data.truncate(k);
    } else {
        cur.partial_sort(k);
    }
}

fn typical(p: f32, min_keep: usize, cur: &mut Candidates) {
    if p >= 1.0 {
        return;
    }
    cur.softmax(true);
    let entropy: f32 = cur.data.iter().map(|c| -c.p * c.p.ln()).sum();
    let mut order: Vec<(f32, usize)> = cur.data.iter().enumerate().map(|(i, c)| ((-c.p.ln() - entropy).abs(), i)).collect();
    // std::sort by shifted score; equal scores keep the lower index first.
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut cum = 0.0f32;
    let mut last = order.len();
    for (i, &(_, idx)) in order.iter().enumerate() {
        cum += cur.data[idx].p;
        if cum > p && (min_keep == 0 || i + 1 >= min_keep) {
            last = i + 1;
            break;
        }
    }
    let kept: Vec<Candidate> = order[..last].iter().map(|&(_, i)| cur.data[i]).collect();
    cur.data.clear();
    cur.data.extend_from_slice(&kept);
    cur.sorted = false;
}

fn top_p(p: f32, min_keep: usize, cur: &mut Candidates) {
    if p >= 1.0 {
        return;
    }
    cur.softmax(false);
    // llama.cpp sorts a top 256 first and widens on demand; the kept set is the same.
    if !cur.sorted {
        cur.data.sort_unstable_by(by_logit);
        cur.sorted = true;
    }
    let mut cum = 0.0f32;
    let mut last = cur.data.len();
    for (i, c) in cur.data.iter().enumerate() {
        cum += c.p;
        if cum >= p && i + 1 >= min_keep {
            last = i + 1;
            break;
        }
    }
    cur.data.truncate(last);
}

fn min_p(p: f32, min_keep: usize, cur: &mut Candidates) {
    if p <= 0.0 || cur.data.is_empty() {
        return;
    }
    if !cur.sorted {
        let max = cur.data.iter().fold(-f32::MAX, |m, c| m.max(c.logit));
        let min_logit = max + p.ln();
        let kept = cur.data.iter().filter(|c| c.logit >= min_logit).count();
        if kept > 0 && kept >= min_keep {
            cur.data.retain(|c| c.logit >= min_logit);
            return;
        }
        cur.partial_sort(cur.data.len());
    }
    let min_logit = cur.data[0].logit + p.ln();
    let mut i = 1;
    while i < cur.data.len() {
        if cur.data[i].logit < min_logit && i >= min_keep {
            break;
        }
        i += 1;
    }
    cur.data.truncate(i);
}

fn xtc(probability: f32, threshold: f32, min_keep: usize, rng: &mut Mt19937, cur: &mut Candidates) {
    if probability <= 0.0 || threshold > 0.5 || cur.data.len() < 2 {
        return;
    }
    if rng.uniform_f32() > probability {
        return;
    }
    cur.softmax(true);
    let mut pos_last = 0;
    for (i, c) in cur.data.iter().enumerate() {
        if c.p >= threshold {
            pos_last = i;
        } else {
            break;
        }
    }
    if cur.data.len() - pos_last >= min_keep && pos_last > 0 {
        cur.data.drain(..pos_last);
    }
}

fn temperature_ext(temp: f32, delta: f32, exponent: f32, cur: &mut Candidates) {
    if delta <= 0.0 {
        cur.temperature(temp);
        return;
    }
    let (min_temp, max_temp) = ((temp - delta).max(0.0), temp + delta);
    if cur.data.len() <= 1 {
        return;
    }
    let max_entropy = -(1.0f32 / cur.data.len() as f32).ln();
    cur.softmax(true);
    let entropy: f32 = cur.data.iter().filter(|c| c.p > 0.0).map(|c| -c.p * c.p.ln()).sum();
    let dyn_temp = min_temp + (max_temp - min_temp) * (entropy / max_entropy).powf(exponent);
    cur.temperature(dyn_temp);
    let max = cur.data[0].logit as f64;
    let mut sum = 0.0f64;
    for c in &mut cur.data {
        let p = (c.logit as f64 - max).exp();
        c.p = p as f32;
        sum += p;
    }
    for c in &mut cur.data {
        c.p = (c.p as f64 / sum) as f32;
    }
}

// ── Chain ───────────────────────────────────────────────────────────────────

enum Pick {
    Dist,
    Mirostat { n_vocab: usize, m: usize, tau: f32, eta: f32, mu: f32 },
    MirostatV2 { tau: f32, eta: f32, mu: f32 },
}

/// A sampler chain for one sequence: settings plus the state that penalties,
/// DRY and Mirostat keep between tokens.
pub struct SamplerChain {
    params: SamplingParams,
    penalties: Penalties,
    dry: Dry,
    pick: Pick,
    /// Random stream of `dist` and Mirostat.
    rng: Mt19937,
    /// Random stream of XTC.
    xtc_rng: Mt19937,
    cur: Candidates,
    n_vocab: usize,
}

impl SamplerChain {
    /// A chain for `params` over `n_vocab` tokens; `context` is what `-1` means for
    /// the look-back lengths.
    pub fn new(params: &SamplingParams, n_vocab: usize, context: usize) -> Result<Self, String> {
        params.validate(n_vocab)?;
        let p = params;
        let last_n = if p.repeat_last_n == -1 { context } else { p.repeat_last_n as usize };
        let dry_cap = if p.dry_penalty_last_n == -1 { context } else { p.dry_penalty_last_n.max(0) as usize };
        let seed = p.seed as u32;
        let pick = match p.mirostat {
            1 => Pick::Mirostat { n_vocab, m: 100, tau: p.mirostat_tau, eta: p.mirostat_eta, mu: 2.0 * p.mirostat_tau },
            2 => Pick::MirostatV2 { tau: p.mirostat_tau, eta: p.mirostat_eta, mu: 2.0 * p.mirostat_tau },
            _ => Pick::Dist,
        };
        Ok(Self {
            penalties: Penalties {
                last_n, repeat: p.repeat_penalty, freq: p.frequency_penalty, present: p.presence_penalty,
                prev: VecDeque::with_capacity(last_n.min(1 << 16)), count: HashMap::new(),
            },
            dry: Dry {
                multiplier: p.dry_multiplier, base: p.dry_base, allowed: p.dry_allowed_length, penalty_last_n: p.dry_penalty_last_n,
                context: context.min(i32::MAX as usize) as i32,
                breakers: p.dry_breakers.iter().map(|b| (b[0], b[1..].to_vec())).collect(),
                last: VecDeque::with_capacity(dry_cap.min(1 << 16)), capacity: dry_cap,
                repeat_count: Vec::new(), max_repeat: HashMap::new(),
            },
            pick,
            rng: Mt19937::new(seed),
            xtc_rng: Mt19937::new(seed),
            cur: Candidates { data: Vec::with_capacity(n_vocab), sorted: false },
            n_vocab,
            params: p.clone(),
        })
    }

    /// Settings of this chain.
    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// True when the pick is the most likely token of the raw logits: no stage can
    /// change which token that is (top-k, top-p, min-p and top-n-sigma always keep it;
    /// penalties, DRY, logit bias, typical and XTC may not). The caller may then use an argmax on the device.
    pub fn is_plain_greedy(&self) -> bool {
        let p = &self.params;
        p.temperature <= 0.0
            && p.mirostat == 0
            && p.logit_bias.is_empty()
            && !(p.order.contains(&StageKind::Penalties) && self.penalties.last_n != 0
                && (p.repeat_penalty != 1.0 || p.frequency_penalty != 0.0 || p.presence_penalty != 0.0))
            && !(p.order.contains(&StageKind::Dry) && self.dry.enabled())
            // Typical and XTC can drop the most likely token before the temperature stage.
            && !(p.order.contains(&StageKind::Typical) && p.typical_p < 1.0)
            && !(p.order.contains(&StageKind::Xtc) && p.xtc_probability > 0.0 && p.xtc_threshold <= 0.5)
            && p.order.contains(&StageKind::Temperature)
            && p.dynatemp_range <= 0.0
    }

    /// Natural log probabilities of the last draw: that of `picked` and the `n` most likely
    /// `(id, logprob)` (ties: lower id first), over the candidates the chain drew from after its
    /// stages (llama.cpp `post_sampling_probs`). The plain greedy path draws only the most likely
    /// token, with probability 1.
    pub fn drawn_probs(&self, picked: u32, n: usize) -> (f32, Vec<(u32, f32)>) {
        if self.is_plain_greedy() {
            return (0.0, if n > 0 { vec![(picked, 0.0)] } else { Vec::new() });
        }
        let mut c: Vec<(u32, f32)> = self.cur.data.iter().filter(|c| c.p > 0.0).map(|c| (c.id, c.p)).collect();
        c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let lp = c.iter().find(|x| x.0 == picked).map_or(f32::NEG_INFINITY, |x| x.1.ln());
        c.truncate(n);
        (lp, c.into_iter().map(|(i, p)| (i, p.ln())).collect())
    }

    /// Record a token of the context (prompt or generated): penalties and DRY see it.
    pub fn accept(&mut self, token: u32) {
        self.penalties.accept(token);
        self.dry.accept(token);
    }

    /// Pick the next token from `logits` (one per vocabulary entry).
    ///
    /// Errors: a NaN or `+inf` logit, a wrong length, or no token left with a
    /// finite logit.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, String> {
        if logits.len() != self.n_vocab {
            return Err(format!("{} logits for a vocabulary of {}", logits.len(), self.n_vocab));
        }
        if let Some(i) = logits.iter().position(|x| x.is_nan() || *x == f32::INFINITY) {
            return Err(format!("the model returned {} as the logit of token {i}", logits[i]));
        }
        if logits.iter().all(|&x| x == f32::NEG_INFINITY) {
            return Err("the model gave no token a finite logit".into());
        }
        if self.is_plain_greedy() {
            return Ok(argmax_first(logits) as u32);
        }
        let mut cur = std::mem::take(&mut self.cur);
        cur.fill(logits);
        let picked = self.run(&mut cur);
        self.cur = cur;
        picked
    }

    fn run(&mut self, cur: &mut Candidates) -> Result<u32, String> {
        let p = &self.params;
        logit_bias(&p.logit_bias, cur);
        if !matches!(self.pick, Pick::Dist) {
            cur.temperature(p.temperature);
        } else {
            for kind in &p.order {
                match kind {
                    StageKind::Penalties => self.penalties.apply(cur),
                    StageKind::Dry => self.dry.apply(cur),
                    StageKind::TopNSigma => top_n_sigma(p.top_n_sigma, cur),
                    StageKind::TopK => top_k(p.top_k, cur),
                    StageKind::Typical => typical(p.typical_p, p.min_keep, cur),
                    StageKind::TopP => top_p(p.top_p, p.min_keep, cur),
                    StageKind::MinP => min_p(p.min_p, p.min_keep, cur),
                    StageKind::Xtc => xtc(p.xtc_probability, p.xtc_threshold, p.min_keep, &mut self.xtc_rng, cur),
                    StageKind::Temperature => temperature_ext(p.temperature, p.dynatemp_range, p.dynatemp_exponent, cur),
                }
            }
        }
        if cur.data.is_empty() {
            return Err("no token left after the sampler stages".into());
        }
        let idx = match &mut self.pick {
            Pick::Dist => dist(cur, &mut self.rng),
            Pick::Mirostat { n_vocab, m, tau, eta, mu } => {
                cur.softmax(true);
                let (mut sum_ti_bi, mut sum_ti_sq) = (0.0f32, 0.0f32);
                let mut i = 0;
                while i + 1 < *m && i + 1 < cur.data.len() {
                    let t_i = ((i + 2) as f32 / (i + 1) as f32).ln();
                    let b_i = (cur.data[i].p / cur.data[i + 1].p).ln();
                    sum_ti_bi += t_i * b_i;
                    sum_ti_sq += t_i * t_i;
                    i += 1;
                }
                let s_hat = sum_ti_bi / sum_ti_sq;
                let eps = s_hat - 1.0;
                let k = ((eps * 2f32.powf(*mu)) / (1.0 - (*n_vocab as f32).powf(-eps))).powf(1.0 / s_hat);
                top_k((k as i32).max(1), cur);
                cur.softmax(true);
                let idx = cur.discrete(&mut self.rng);
                *mu -= *eta * (-cur.data[idx].p.log2() - *tau);
                idx
            }
            Pick::MirostatV2 { tau, eta, mu } => {
                cur.softmax(true);
                let keep = cur.data.iter().position(|c| -c.p.log2() > *mu).unwrap_or(cur.data.len()).max(1);
                cur.data.truncate(keep);
                cur.softmax(true);
                let idx = cur.discrete(&mut self.rng);
                *mu -= *eta * (-cur.data[idx].p.log2() - *tau);
                idx
            }
        };
        Ok(cur.data[idx].id)
    }
}

/// `llama_sampler_dist_apply`: softmax with a double sum and one uniform draw.
fn dist(cur: &mut Candidates, rng: &mut Mt19937) -> usize {
    if cur.data.len() == 1 {
        cur.data[0].p = 1.0;
        return 0;
    }
    let max = if cur.sorted { cur.data[0].logit } else { cur.data.iter().fold(cur.data[0].logit, |m, c| m.max(c.logit)) };
    let mut sum = 0.0f64;
    for c in &mut cur.data {
        c.p = (c.logit - max).exp();
        sum += c.p as f64;
    }
    let target = sum * rng.uniform_f64();
    let mut run = 0.0f64;
    let mut selected = None;
    for (i, c) in cur.data.iter_mut().enumerate() {
        if selected.is_none() {
            run += c.p as f64;
            if run >= target {
                selected = Some(i);
            }
        }
        c.p = (c.p as f64 / sum) as f32;
    }
    selected.unwrap_or(cur.data.len() - 1)
}

/// Index of the first largest value (ties go to the lowest index).
pub fn argmax_first(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests;
