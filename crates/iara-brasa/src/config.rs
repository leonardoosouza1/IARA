//! BRASA model configuration.

/// Copier: proposes the bytes that followed earlier repeats of the last bytes read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Copier {
    /// No copier.
    #[default]
    Off,
    /// Candidates from repeats inside the window.
    On,
    /// Control: same match lengths, bytes from random earlier positions.
    Shuffled,
    /// Residual of the byte bank (`bank_mix::set_bank`): `logits + alpha * ln P_bank`, where `P_bank` is the
    /// Witten-Bell smoothed next-byte distribution after the longest suffix of the window that occurs in the
    /// bank. The network is trained (and evaluated) on the sum, so it learns what the bank does not pay.
    Bank,
    /// Control: position `j` gets the bank record of position `j - min(T/2, 256)` of its window, so the
    /// bank speaks about another (earlier) place of the text; causal, same record statistics.
    BankShifted,
    /// SUGGESTION arm: probability mix `(1 - g) p_model + g p_bank` with the copier's trained gate
    /// (the naive mixing that failed in the literature; kept as a comparison).
    BankMix,
}

impl Copier {
    /// Whether the candidates come from the byte bank.
    pub fn is_bank(self) -> bool { matches!(self, Copier::Bank | Copier::BankShifted | Copier::BankMix) }

    /// Whether the bank enters as a residual on the logits (not as a probability mix).
    pub fn is_residual(self) -> bool { matches!(self, Copier::Bank | Copier::BankShifted) }
}

/// Where a word block closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Cut {
    /// At spaces, punctuation and line breaks.
    #[default]
    Fixed,
    /// Where the predicted surprise rises (`surprise.rs`).
    Adaptive,
    /// Control: at random places, as many as the others.
    Random,
}

/// Memory of block states and what followed them (`hippo.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Hippo {
    /// No memory.
    #[default]
    Off,
    /// Writes the passages that surprised the model.
    Stress,
    /// Control: writes as many passages, picked at random.
    Random,
}

/// Architecture pieces on top of F0. All off by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ArchConfig {
    /// Copy candidates mixed into the output distribution.
    pub copier: Copier,
    /// Blocks with a liquid layer NEXT TO the attention (bit `i` = block `i`).
    pub liquid_parallel: u64,
    /// Levels above the bytes: 0 = bytes only, 1 = words, 2 = words and phrases.
    pub coarse: usize,
    /// Byte blocks before the words.
    pub in_blocks: usize,
    /// Byte blocks after the words.
    pub out_blocks: usize,
    /// Phrase blocks, in the middle of the word blocks (`coarse = 2`).
    pub phrase_blocks: usize,
    /// Positions a byte block attends to (with `coarse > 0`; 0 = all, else a multiple of 64).
    pub byte_window: usize,
    /// No table of absolute positions: rotary positions only.
    pub no_positions: bool,
    /// Rule of the word boundaries.
    pub cut: Cut,
    /// Hippocampus: how it chooses what to write.
    pub hippo: Hippo,
    /// Entries it holds (88 bytes each, allocated once).
    pub hippo_entries: usize,
    /// Surprise that gets a passage written: this many thousandths of a standard
    /// deviation above the mean of its batch.
    pub hippo_stress: i32,
    /// Weight of `ln P_bank` added to the logits by a residual bank copier, in thousandths (config key
    /// `bank_alpha`, default 1.0).
    pub bank_alpha_milli: u32,
    /// Lag in bytes of the `bank_shifted` control (config key `bank_lag`, default
    /// [`crate::bank_mix::SHIFT_LAG`] = 256): position `j` reads the bank record of
    /// `j - bank_lag`. A fixed value saved with the model, so generation (windows that
    /// grow byte by byte) reads the records training read. 0 only without that copier.
    pub bank_lag: usize,
}

impl ArchConfig {
    /// Whether any piece is on.
    pub fn enabled(&self) -> bool { *self != Self::default() }

    /// Level of block `i` of `n` (0 bytes, 1 words, 2 phrases).
    pub fn level_of(&self, i: usize, n: usize) -> usize {
        if self.coarse == 0 || i < self.in_blocks || i >= n - self.out_blocks { return 0; }
        if self.coarse == 1 { return 1; }
        let words = n - self.in_blocks - self.out_blocks - self.phrase_blocks;
        let first = self.in_blocks + words / 2;
        if (first..first + self.phrase_blocks).contains(&i) { 2 } else { 1 }
    }

    /// Error if the pieces do not fit a model of `n` blocks and windows of `t` bytes.
    pub fn check(&self, n: usize, t: usize) -> Result<(), String> {
        if n < 64 && self.liquid_parallel >> n != 0 { return Err(format!("liquid_parallel names a block past {n}")); }
        if self.hippo != Hippo::Off && (self.hippo_entries == 0 || self.hippo_entries > 1 << 30) {
            return Err(format!("{} hippocampus entries: expected 1 to 2^30", self.hippo_entries));
        }
        if (self.copier == Copier::BankShifted) != (self.bank_lag > 0) {
            return Err(format!("bank_lag {} with copier {:?}: the bank_shifted control needs a lag of at least 1, other copiers none", self.bank_lag, self.copier));
        }
        if self.copier.is_bank() && self.hippo != Hippo::Off {
            return Err("a bank copier cannot be combined with the hippocampus (its kernel reads the old candidate records)".into());
        }
        if self.coarse == 0 {
            return if self.byte_window == 0 { Ok(()) } else { Err("byte_window needs scales >= 2".into()) };
        }
        if self.byte_window % 64 != 0 { return Err(format!("byte_window {} is not a multiple of 64", self.byte_window)); }
        if self.coarse > 2 { return Err("scales must be 1, 2 or 3".into()); }
        let words = n.saturating_sub(self.in_blocks + self.out_blocks + if self.coarse == 2 { self.phrase_blocks } else { 0 });
        if self.in_blocks == 0 || self.out_blocks == 0 || words < self.coarse || (self.coarse == 2) != (self.phrase_blocks > 0) {
            return Err(format!("{n} blocks cannot hold {self:?}"));
        }
        if t >= u16::MAX as usize { return Err(format!("windows of {t} bytes are too long for block tables")); }
        Ok(())
    }
}

/// Configuration for a BRASA F0 model.
///
/// All byte-level: vocab is always 256, no tokenizer needed.
/// The transformer blocks reuse iara-nn's standard layers.
#[derive(Clone, Debug, PartialEq)]
pub struct BrasaConfig {
    /// Model hidden dimension. The byte embedding + bit features
    /// are projected to this size before entering the transformer.
    pub d_model: usize,
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Number of query attention heads.
    pub n_heads: usize,
    /// Number of key-value heads (for GQA). Set equal to `n_heads` for MHA.
    pub n_kv_heads: usize,
    /// Feed-forward intermediate dimension (SwiGLU MLP).
    pub d_ff: usize,
    /// Maximum sequence length in bytes.
    pub max_seq_len: usize,
    /// Convolutional kernel sizes for the n-gram front-end.
    /// Default: [3, 5, 7] for tri/penta/hepta-gram capture.
    pub conv_kernels: Vec<usize>,
    /// RMSNorm epsilon.
    pub norm_eps: f32,
    /// Dimension of the byte embedding lookup table (before bit features).
    /// Default: 64. Combined with 8 bit features gives 72 -> projected to d_model.
    pub byte_embed_dim: usize,
    /// Blocks whose attention is replaced by a liquid layer (bit `i` = block `i`).
    pub liquid_layers: u64,
    /// Keep the liquid gates at their initial per-channel constants (control arm).
    pub liquid_frozen: bool,
    /// Start the liquid gates with random input weights (logit standard deviation
    /// about 1) instead of zero: they depend on the input from the first step.
    pub liquid_gate_random: bool,
    /// Channels of the liquid layers (0 = the parameter count of the attention).
    pub liquid_channels: usize,
    /// Shortest and longest time constant of the liquid layers in bytes
    /// (0 = 1 and `max_seq_len`).
    pub liquid_tau: (usize, usize),
    /// File of the surprise table (`examples/surprise_table.rs`); boundaries that are not fixed need it.
    pub surprise_table: String,
    /// Architecture pieces (all off = F0).
    pub arch: ArchConfig,
}

impl BrasaConfig {
    /// Byte vocabulary size (always 256 — the whole point of BRASA).
    pub const VOCAB_SIZE: usize = 256;
    /// Number of bit features extracted per byte.
    pub const BIT_FEATURES: usize = 8;

    /// A tiny config for testing and debugging.
    pub fn tiny() -> Self {
        Self {
            d_model: 128,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 512,
            max_seq_len: 512,
            conv_kernels: vec![3, 5, 7],
            norm_eps: 1e-6,
            byte_embed_dim: 64,
            liquid_layers: 0,
            liquid_frozen: false,
            liquid_gate_random: false,
            liquid_channels: 0,
            liquid_tau: (0, 0),
            surprise_table: String::new(),
            arch: ArchConfig::default(),
        }
    }

    /// A medium config for research on a single GPU (~9.4M params).
    pub fn medium() -> Self {
        Self {
            d_model: 256,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 4,
            d_ff: 1024,
            max_seq_len: 1024,
            conv_kernels: vec![3, 5, 7],
            norm_eps: 1e-6,
            byte_embed_dim: 64,
            liquid_layers: 0,
            liquid_frozen: false,
            liquid_gate_random: false,
            liquid_channels: 0,
            liquid_tau: (0, 0),
            surprise_table: String::new(),
            arch: ArchConfig::default(),
        }
    }

    /// A small config for real experiments on a single GPU.
    pub fn small() -> Self {
        Self {
            d_model: 512,
            n_layers: 12,
            n_heads: 8,
            n_kv_heads: 4,
            d_ff: 2048,
            max_seq_len: 2048,
            conv_kernels: vec![3, 5, 7],
            norm_eps: 1e-6,
            byte_embed_dim: 64,
            liquid_layers: 0,
            liquid_frozen: false,
            liquid_gate_random: false,
            liquid_channels: 0,
            liquid_tau: (0, 0),
            surprise_table: String::new(),
            arch: ArchConfig::default(),
        }
    }

    /// Read a JSON object of the fields above; missing ones keep the values of
    /// [`tiny`](Self::tiny). Unknown names are errors: a typo must not silently
    /// turn an arm of an experiment into its control.
    pub fn from_json(json: &str) -> Result<Self, String> {
        fn get_val<'a>(json: &'a str, key: &str) -> Option<&'a str> {
            let needle = format!("\"{key}\"");
            let pos = json.find(&needle)?;
            let after = &json[pos + needle.len()..];
            let colon = after.find(':')?;
            let value = after[colon + 1..].trim_start();
            // A quoted value ends at its closing quote: a path may hold ',' or '}'.
            if let Some(q) = value.strip_prefix('"') {
                return Some(&q[..q.find('"').unwrap_or(q.len())]);
            }
            let end = value.find(|c: char| c == ',' || c == '}' || c == ']')
                .unwrap_or(value.len());
            Some(value[..end].trim())
        }
        fn get_usize(json: &str, key: &str) -> Result<Option<usize>, String> {
            match get_val(json, key) {
                Some(v) => v.parse().map(Some).map_err(|_| format!("'{key}': expected integer, got '{v}'")),
                None => Ok(None),
            }
        }
        fn get_f32(json: &str, key: &str) -> Result<Option<f32>, String> {
            match get_val(json, key) {
                Some(v) => v.parse().map(Some).map_err(|_| format!("'{key}': expected number, got '{v}'")),
                None => Ok(None),
            }
        }

        const KNOWN: [&str; 26] = ["d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len", "norm_eps", "byte_embed_dim",
            "copier", "bank_alpha", "bank_lag", "liquid_parallel", "liquid_channels", "tau_min", "tau_max", "scales", "in_blocks", "out_blocks", "phrase_blocks", "byte_window", "positions", "boundaries", "surprise_table",
            "hippocampus", "hippocampus_entries", "hippocampus_stress"];
        let parts: Vec<&str> = json.split('"').collect();
        let mut seen = Vec::new();
        for (k, part) in parts.iter().enumerate() {
            let is_key = k % 2 == 1 && parts.get(k + 1).is_some_and(|a| a.trim_start().starts_with(':'));
            if is_key && !KNOWN.contains(part) { return Err(format!("unknown field '{part}'")); }
            // Contract: each field once. Only the first would be read, so a
            // second one would be silently ignored.
            if is_key && seen.contains(part) { return Err(format!("field '{part}' given twice")); }
            if is_key { seen.push(*part); }
        }
        let mut c = BrasaConfig::tiny();
        if let Some(v) = get_usize(json, "d_model")? { c.d_model = v; }
        if let Some(v) = get_usize(json, "n_layers")? { c.n_layers = v; }
        if let Some(v) = get_usize(json, "n_heads")? { c.n_heads = v; }
        if let Some(v) = get_usize(json, "n_kv_heads")? { c.n_kv_heads = v; }
        if let Some(v) = get_usize(json, "d_ff")? { c.d_ff = v; }
        if let Some(v) = get_usize(json, "max_seq_len")? { c.max_seq_len = v; }
        if let Some(v) = get_f32(json, "norm_eps")? { c.norm_eps = v; }
        if !(c.norm_eps.is_finite() && c.norm_eps > 0.0) { return Err(format!("'norm_eps' must be a positive number, got {}", c.norm_eps)); }
        if let Some(v) = get_usize(json, "byte_embed_dim")? { c.byte_embed_dim = v; }

        for (name, v) in [("d_model", c.d_model), ("n_layers", c.n_layers), ("n_heads", c.n_heads), ("n_kv_heads", c.n_kv_heads),
            ("d_ff", c.d_ff), ("max_seq_len", c.max_seq_len), ("byte_embed_dim", c.byte_embed_dim)] {
            if v == 0 { return Err(format!("'{name}' must be at least 1")); }
        }

        let a = &mut c.arch;
        match get_val(json, "copier") {
            None | Some("off") => {}
            Some("on") => a.copier = Copier::On,
            Some("shuffled") => a.copier = Copier::Shuffled,
            Some("bank") => a.copier = Copier::Bank,
            Some("bank_shifted") => a.copier = Copier::BankShifted,
            Some("bank_mix") => a.copier = Copier::BankMix,
            Some(v) => return Err(format!("'copier': expected off, on, shuffled, bank, bank_shifted or bank_mix, got '{v}'")),
        }
        if !a.copier.is_residual() && get_val(json, "bank_alpha").is_some() {
            return Err("'bank_alpha' is read only with copier bank or bank_shifted".into());
        }
        if a.copier.is_residual() {
            let alpha: f64 = match get_val(json, "bank_alpha") { None => 1.0, Some(v) => v.parse().map_err(|_| format!("'bank_alpha': expected a number, got '{v}'"))? };
            if !(0.0..=10.0).contains(&alpha) { return Err(format!("'bank_alpha': expected 0 to 10, got {alpha}")); }
            a.bank_alpha_milli = (alpha * 1000.0).round() as u32;
        }
        if a.copier != Copier::BankShifted && get_val(json, "bank_lag").is_some() {
            return Err("'bank_lag' is read only with copier bank_shifted".into());
        }
        if a.copier == Copier::BankShifted {
            a.bank_lag = get_usize(json, "bank_lag")?.unwrap_or(crate::bank_mix::SHIFT_LAG);
            if !(1..=1 << 20).contains(&a.bank_lag) { return Err(format!("'bank_lag': expected 1 to 2^20, got {}", a.bank_lag)); }
        }
        match get_val(json, "liquid_parallel") {
            None | Some("none") => {}
            Some("all") => a.liquid_parallel = if c.n_layers < 64 { (1u64 << c.n_layers) - 1 } else { return Err("'liquid_parallel': all takes at most 63 blocks".into()) },
            Some(v) => a.liquid_parallel = v.parse().map_err(|_| format!("'liquid_parallel': expected all, none or a bit mask, got '{v}'"))?,
        }
        if a.liquid_parallel != 0 { c.liquid_tau = (8, 2048); }
        if let Some(v) = get_usize(json, "liquid_channels")? { c.liquid_channels = v; }
        if let Some(v) = get_usize(json, "tau_min")? { c.liquid_tau.0 = v; }
        if let Some(v) = get_usize(json, "tau_max")? { c.liquid_tau.1 = v; }
        if c.liquid_tau.1 != 0 && c.liquid_tau.0 > c.liquid_tau.1 {
            return Err(format!("'tau_min' {} is above 'tau_max' {}", c.liquid_tau.0, c.liquid_tau.1));
        }
        if let Some(v) = get_usize(json, "scales")? { a.coarse = v.checked_sub(1).ok_or("'scales' starts at 1")?; }
        if a.coarse > 0 { (a.in_blocks, a.out_blocks, a.byte_window, a.no_positions) = (2, 2, 256, true); }
        if a.coarse > 1 { a.phrase_blocks = 2; }
        if let Some(v) = get_usize(json, "in_blocks")? { a.in_blocks = v; }
        if let Some(v) = get_usize(json, "out_blocks")? { a.out_blocks = v; }
        if let Some(v) = get_usize(json, "phrase_blocks")? { a.phrase_blocks = v; }
        if let Some(v) = get_usize(json, "byte_window")? { a.byte_window = v; }
        a.cut = match get_val(json, "boundaries") {
            None | Some("fixed") => Cut::Fixed,
            Some("adaptive") => Cut::Adaptive,
            Some("random") => Cut::Random,
            Some(v) => return Err(format!("'boundaries': expected fixed, adaptive or random, got '{v}'")),
        };
        if let Some(v) = get_val(json, "surprise_table") { c.surprise_table = v.to_string(); }
        if a.cut != Cut::Fixed && c.surprise_table.is_empty() { return Err("these boundaries need 'surprise_table'".into()); }
        a.hippo = match get_val(json, "hippocampus") {
            None | Some("off") => Hippo::Off,
            Some("stress") => Hippo::Stress,
            Some("random") => Hippo::Random,
            Some(v) => return Err(format!("'hippocampus': expected off, stress or random, got '{v}'")),
        };
        if a.hippo != Hippo::Off { (a.hippo_entries, a.hippo_stress) = (1 << 19, 1000); }
        if let Some(v) = get_usize(json, "hippocampus_entries")? { a.hippo_entries = v; }
        if let Some(v) = get_val(json, "hippocampus_stress") {
            let v: f64 = v.parse().map_err(|_| format!("'hippocampus_stress': expected number, got '{v}'"))?;
            if !v.is_finite() || (v * 1000.0).abs() > i32::MAX as f64 { return Err(format!("'hippocampus_stress' {v} out of range")); }
            a.hippo_stress = (v * 1000.0).round() as i32;
        }
        match get_val(json, "positions") {
            None => {}
            Some("table") => a.no_positions = false,
            Some("rotary") => a.no_positions = true,
            Some(v) => return Err(format!("'positions': expected table or rotary, got '{v}'")),
        }
        a.check(c.n_layers, c.max_seq_len)?;
        if c.d_model % c.n_heads != 0 {
            return Err(format!("d_model ({}) not divisible by n_heads ({})", c.d_model, c.n_heads));
        }
        if c.n_heads % c.n_kv_heads != 0 {
            return Err(format!("n_heads ({}) not divisible by n_kv_heads ({})", c.n_heads, c.n_kv_heads));
        }
        Ok(c)
    }

    /// JSON accepted by [`from_json`](Self::from_json) that gives back this
    /// configuration. Contract: `from_json(&c.to_json()) == Ok(c)` for every
    /// configuration `from_json` returns (fields that JSON cannot name, such as
    /// `liquid_layers` or `conv_kernels`, must keep their `tiny` values).
    pub fn to_json(&self) -> String {
        let a = &self.arch;
        let mut s = format!(
            "{{\"d_model\":{},\"n_layers\":{},\"n_heads\":{},\"n_kv_heads\":{},\"d_ff\":{},\"max_seq_len\":{},\"norm_eps\":{:?},\"byte_embed_dim\":{}",
            self.d_model, self.n_layers, self.n_heads, self.n_kv_heads, self.d_ff, self.max_seq_len, self.norm_eps, self.byte_embed_dim);
        let copier = match a.copier {
            Copier::Off => "off", Copier::On => "on", Copier::Shuffled => "shuffled",
            Copier::Bank => "bank", Copier::BankShifted => "bank_shifted", Copier::BankMix => "bank_mix",
        };
        let cut = match a.cut { Cut::Fixed => "fixed", Cut::Adaptive => "adaptive", Cut::Random => "random" };
        let hippo = match a.hippo { Hippo::Off => "off", Hippo::Stress => "stress", Hippo::Random => "random" };
        s += &format!(",\"copier\":\"{copier}\",\"liquid_parallel\":{},\"liquid_channels\":{},\"tau_min\":{},\"tau_max\":{}",
            a.liquid_parallel, self.liquid_channels, self.liquid_tau.0, self.liquid_tau.1);
        if a.copier.is_residual() { s += &format!(",\"bank_alpha\":{}", a.bank_alpha_milli as f64 / 1000.0); }
        if a.copier == Copier::BankShifted { s += &format!(",\"bank_lag\":{}", a.bank_lag); }
        s += &format!(",\"scales\":{},\"in_blocks\":{},\"out_blocks\":{},\"phrase_blocks\":{},\"byte_window\":{}",
            a.coarse + 1, a.in_blocks, a.out_blocks, a.phrase_blocks, a.byte_window);
        s += &format!(",\"positions\":\"{}\",\"boundaries\":\"{cut}\",\"surprise_table\":\"{}\"",
            if a.no_positions { "rotary" } else { "table" }, self.surprise_table);
        s += &format!(",\"hippocampus\":\"{hippo}\",\"hippocampus_entries\":{},\"hippocampus_stress\":{}}}",
            a.hippo_entries, a.hippo_stress as f64 / 1000.0);
        s
    }

    /// Whether block `i` is a liquid layer.
    pub fn is_liquid(&self, i: usize) -> bool {
        i < 64 && self.liquid_layers >> i & 1 == 1
    }

    /// Number of channels S of a liquid layer.
    ///
    /// A liquid layer has four weight matrices and no other parameter: value
    /// `z`, output gate `g` and time gate `a`, `[S, d_model]` each, and output
    /// `[d_model, S]`. S is chosen so that the `4 * S * d_model` weights are
    /// exactly the `d_model * (2 * d_model + 2 * kv_dim)` of the attention it
    /// replaces (medium: S = 192, 196,608 weights). The gate bias `b` takes no
    /// extra parameter: the three input projections read a constant 1 in place of
    /// input channel 0, so column 0 of `a` is `b`.
    pub fn liquid_dim(&self) -> usize {
        if self.liquid_channels > 0 { return self.liquid_channels; }
        (self.d_model + self.n_kv_heads * (self.d_model / self.n_heads)) / 2
    }

    /// Initial gate logit of liquid channel `s`: time constants from 1 to
    /// `max_seq_len` steps, log-uniform over the channels, `a = 1 - exp(-1 / tau)`.
    pub fn liquid_bias(&self, s: usize) -> f32 {
        self.liquid_bias_at(s, self.liquid_dim(), 1)
    }

    /// Channels of a liquid layer that runs next to an attention (default `d_model / 2`).
    pub fn parallel_dim(&self) -> usize {
        if self.liquid_channels > 0 { self.liquid_channels } else { self.d_model / 2 }
    }

    /// Same for channel `s` of `n` where one step covers `bytes` bytes (word and phrase blocks).
    pub fn liquid_bias_at(&self, s: usize, n: usize, bytes: usize) -> f32 {
        let last = (n - 1).max(1) as f64;
        let lo = (self.liquid_tau.0.max(1) as f64 / bytes as f64).max(1.0);
        let hi = match self.liquid_tau.1 { 0 => self.max_seq_len, h => h } as f64 / bytes as f64;
        let tau = lo * (hi / lo).max(1.0).powf(s as f64 / last);
        // logit(1 - e^-x) = ln(e^x - 1)
        (1.0 / tau).exp_m1().ln() as f32
    }

    /// Total input dimension after byte embedding + bit features.
    /// This is projected to `d_model` by the embedding layer.
    pub fn raw_embed_dim(&self) -> usize {
        self.byte_embed_dim + Self::BIT_FEATURES
    }

    /// Approximate total parameter count.
    pub fn approx_params(&self) -> usize {
        let d = self.d_model;
        let v = Self::VOCAB_SIZE;
        let d_head = d / self.n_heads;
        let kv_dim = self.n_kv_heads * d_head;

        // Byte embedding: 256 * byte_embed_dim + projection (raw_embed_dim -> d_model)
        let embed = v * self.byte_embed_dim + self.raw_embed_dim() * d;

        // Positional embedding
        let pos = if self.arch.no_positions { 0 } else { self.max_seq_len * d };

        // Conv n-gram: each kernel k has weights [d_model, d_model, k] + bias
        let conv: usize = self.conv_kernels.iter()
            .map(|&k| d * d * k + d)
            .sum();
        // Conv gate projection: n_kernels * d_model -> d_model
        let conv_gate = self.conv_kernels.len() * d * d + d;

        // Per transformer layer (SwiGLU + GQA)
        let per_layer = {
            let attn = d * d + kv_dim * d + kv_dim * d + d * d; // Q + K + V + Out
            let mlp = d * self.d_ff * 3; // gate + up + down (SwiGLU)
            let norm = 2 * d; // 2x RMSNorm weights
            attn + mlp + norm
        };

        // Output head: RMSNorm + linear(d_model, 256)
        let head = d + d * v;

        embed + pos + conv + conv_gate + self.n_layers * per_layer + head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lag of the `bank_shifted` control is a saved value: 256 when the file
    /// does not name it, kept through a JSON round trip, refused with other copiers
    /// and refused as 0 (it would be the bank itself, not a control).
    #[test]
    fn bank_lag_is_a_saved_value_of_the_shifted_control() {
        let base = r#"{"d_model": 64, "n_layers": 2, "n_heads": 2, "n_kv_heads": 1"#;
        let c = BrasaConfig::from_json(&format!(r#"{base}, "copier": "bank_shifted"}}"#)).unwrap();
        assert_eq!(c.arch.bank_lag, crate::bank_mix::SHIFT_LAG);
        let c = BrasaConfig::from_json(&format!(r#"{base}, "copier": "bank_shifted", "bank_lag": 64}}"#)).unwrap();
        assert_eq!(c.arch.bank_lag, 64);
        assert_eq!(BrasaConfig::from_json(&c.to_json()).unwrap(), c);
        assert!(c.to_json().contains("\"bank_lag\":64"));
        assert!(BrasaConfig::from_json(&format!(r#"{base}, "copier": "bank", "bank_lag": 64}}"#)).is_err());
        assert!(BrasaConfig::from_json(&format!(r#"{base}, "bank_lag": 64}}"#)).is_err());
        assert!(BrasaConfig::from_json(&format!(r#"{base}, "copier": "bank_shifted", "bank_lag": 0}}"#)).is_err());
        let plain = BrasaConfig::from_json(&format!(r#"{base}, "copier": "bank"}}"#)).unwrap();
        assert_eq!(plain.arch.bank_lag, 0);
        assert!(!plain.to_json().contains("bank_lag"));
        // Built in code: the shifted copier without a lag is refused by `check`.
        let a = ArchConfig { copier: Copier::BankShifted, ..ArchConfig::default() };
        assert!(a.check(2, 128).is_err());
        assert!(ArchConfig { bank_lag: 256, ..a }.check(2, 128).is_ok());
    }

    #[test]
    fn tiny_config_valid() {
        let c = BrasaConfig::tiny();
        assert_eq!(c.d_model % c.n_heads, 0);
        assert_eq!(c.n_heads % c.n_kv_heads, 0);
        assert!(c.approx_params() > 0);
    }

    #[test]
    fn shapes_that_cannot_exist_are_errors() {
        for bad in [r#"{"n_heads": 0}"#, r#"{"n_kv_heads": 0}"#, r#"{"n_layers": 0}"#, r#"{"max_seq_len": 0}"#,
            r#"{"n_layers": 64, "liquid_parallel": "all"}"#, r#"{"n_layers": 4294967360, "liquid_parallel": "all"}"#] {
            assert!(BrasaConfig::from_json(bad).is_err(), "{bad}");
        }
        assert_eq!(BrasaConfig::from_json(r#"{"n_layers": 63, "liquid_parallel": "all"}"#).unwrap().arch.liquid_parallel, u64::MAX >> 1);
    }

    #[test]
    fn small_config_params() {
        let c = BrasaConfig::small();
        let p = c.approx_params();
        // Small model should be in the tens of millions
        assert!(p > 10_000_000, "expected >10M params, got {p}");
        assert!(p < 200_000_000, "expected <200M params, got {p}");
    }

    /// The F0 gate constants must not move: log-uniform from 1 to `max_seq_len`.
    #[test]
    fn time_constants() {
        let c = BrasaConfig::medium();
        let tau = |b: f32| -1.0 / (-(b as f64).exp().ln_1p()).min(-1e-300);
        assert!((tau(c.liquid_bias(0)) - 1.0).abs() < 1e-3);
        assert!((tau(c.liquid_bias(c.liquid_dim() - 1)) - 1024.0).abs() < 0.5);
        let c = BrasaConfig { liquid_tau: (8, 2048), ..c };
        assert!((tau(c.liquid_bias_at(0, 128, 1)) - 8.0).abs() < 1e-2);
        assert!((tau(c.liquid_bias_at(127, 128, 4)) - 512.0).abs() < 0.5);
    }

    #[test]
    fn json_pieces() {
        let c = BrasaConfig::from_json(r#"{"d_model":256,"n_layers":8,"n_heads":4,"n_kv_heads":4,"d_ff":940,"max_seq_len":4096,"copier":"on","liquid_parallel":"all","scales":2}"#).unwrap();
        assert_eq!((c.arch.copier, c.arch.liquid_parallel, c.arch.coarse, c.arch.byte_window, c.arch.no_positions), (Copier::On, 255, 1, 256, true));
        assert_eq!((0..8).map(|i| c.arch.level_of(i, 8)).collect::<Vec<_>>(), [0, 0, 1, 1, 1, 1, 0, 0]);
        for bad in [r#"{"copyer":"on"}"#, r#"{"copier":"yes"}"#, r#"{"scales":4}"#, r#"{"scales":2,"byte_window":100}"#, r#"{"n_layers":4,"liquid_parallel":"16"}"#] {
            assert!(BrasaConfig::from_json(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn vocab_is_256() {
        assert_eq!(BrasaConfig::VOCAB_SIZE, 256);
    }

    #[test]
    fn raw_embed_dim_correct() {
        let c = BrasaConfig::tiny();
        assert_eq!(c.raw_embed_dim(), 64 + 8);
    }
}
