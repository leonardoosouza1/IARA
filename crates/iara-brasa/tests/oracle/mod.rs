//! Whole-model CPU oracle of BRASA in f64, written from the model's equations
//! (and the training step as documented, not from the kernels). It calls no engine code
//! (no kernel, no host helper; nothing of `iara_brasa`), but a few DEFINITIONS were
//! transcribed from the engine because no independent source states them: the
//! config defaults (config.rs), the frozen-gate tau spread (config.rs), the
//! block-aligned window start (flash_train.hip), the word / phrase boundary rule
//! (side.rs), the clip epsilon (brasa_batch.hip) and the schedule (trainer.rs).
//! docs/BRASA-ORACLE.md lists them with the independent anchors that exist; the
//! hand-computed case `anchor_*` in oracle_cpu.rs checks the composition against
//! numbers worked out by hand. Test-only code, included with `mod oracle;`.
//!
//! Covered: byte embedding with bit features and optional position table, the
//! causal 3/5/7 convolution front, blocks (RMSNorm, GQA attention with RoPE and an
//! optional local window, SwiGLU), the liquid layer in place of the attention
//! (open or frozen gate) and next to it (with gains), two and three scales with
//! the fixed word / phrase boundaries, final norm, head, cross-entropy, its
//! gradient by a hand-written reverse pass, and one AdamW step with the cosine
//! schedule. Not covered (the parser refuses them): copier and bank copiers,
//! hippocampus, adaptive / random boundaries, byte-addressed memories.
//!
//! Weights come from a safetensors file (read lazily, tensor by tensor, so a
//! large model is never held twice) or from memory. Every value is f64; the
//! weights themselves are the f32 values of the file.
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek, SeekFrom};

/// RoPE frequency base (fixed by the engine's callers; not a config field).
pub const ROPE_BASE: f64 = 10000.0;
/// A word closes after this many bytes at the latest.
pub const WORD_MAX: usize = 16;
/// A phrase closes after this many words at the latest.
pub const PHRASE_MAX: usize = 32;
/// Bytes per row of level 0, 1 and 2.
pub const RATIO: [usize; 3] = [1, 4, 32];
/// Unit roundoff of f32 and fp16.
pub const U32: f64 = 1.0 / 16_777_216.0; // 2^-24
pub const U16: f64 = 1.0 / 2048.0; // 2^-11

// ════════════════════════════════════════════════════════════════════════════
// Configuration
// ════════════════════════════════════════════════════════════════════════════

/// Model configuration as the oracle reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Cfg {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv: usize,
    pub ff: usize,
    pub t_max: usize,
    pub eps: f64,
    pub e: usize,
    /// Absolute position table added to the embedding.
    pub pos_table: bool,
    /// Blocks with a liquid layer next to the attention.
    pub par: u64,
    /// Blocks whose attention is replaced by a liquid layer (not a JSON key).
    pub inplace: u64,
    /// Frozen gates of the in-place liquid layers (not a JSON key).
    pub frozen: bool,
    /// `liquid_channels` (0 = default of each form).
    pub channels: usize,
    /// Shortest and longest time constant (0 = 1 and `t_max`).
    pub tau: (usize, usize),
    /// Levels above the bytes.
    pub coarse: usize,
    pub in_blocks: usize,
    pub out_blocks: usize,
    pub phrase_blocks: usize,
    /// Reach of the byte attention when `coarse > 0` (0 = all).
    pub window: usize,
}

impl Cfg {
    /// The defaults of a JSON without keys (the engine's `tiny` preset).
    pub fn defaults() -> Self {
        Self {
            d: 128, layers: 4, heads: 4, kv: 2, ff: 512, t_max: 512, eps: 1e-6f32 as f64, e: 64, pos_table: true,
            par: 0, inplace: 0, frozen: false, channels: 0, tau: (0, 0),
            coarse: 0, in_blocks: 0, out_blocks: 0, phrase_blocks: 0, window: 0,
        }
    }

    /// Read a cfg.json. Keys of pieces the oracle does not model are an error.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let obj = match Json::parse(text)? { Json::Obj(o) => o, _ => return Err("cfg: not an object".into()) };
        let mut c = Self::defaults();
        let num = |k: &str| -> Result<Option<f64>, String> {
            match obj.get(k) { None => Ok(None), Some(Json::Num(v)) => Ok(Some(*v)), Some(Json::Str(s)) => s.parse().map(Some).map_err(|_| format!("{k}: {s}")), Some(_) => Err(format!("{k}: not a number")) }
        };
        let st = |k: &str| -> Option<String> {
            match obj.get(k) { Some(Json::Str(s)) => Some(s.clone()), Some(Json::Num(v)) => Some(format!("{v}")), _ => None }
        };
        for k in obj.keys() {
            let known = ["d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len", "norm_eps", "byte_embed_dim",
                "liquid_parallel", "liquid_channels", "tau_min", "tau_max", "scales", "in_blocks", "out_blocks",
                "phrase_blocks", "byte_window", "positions", "copier", "boundaries", "hippocampus"];
            if !known.contains(&k.as_str()) { return Err(format!("key '{k}' is not covered by the oracle")); }
        }
        let u = |v: f64| v as usize;
        if let Some(v) = num("d_model")? { c.d = u(v); }
        if let Some(v) = num("n_layers")? { c.layers = u(v); }
        if let Some(v) = num("n_heads")? { c.heads = u(v); }
        if let Some(v) = num("n_kv_heads")? { c.kv = u(v); }
        if let Some(v) = num("d_ff")? { c.ff = u(v); }
        if let Some(v) = num("max_seq_len")? { c.t_max = u(v); }
        // The engine stores eps as f32: the oracle uses that value.
        if let Some(v) = num("norm_eps")? { c.eps = v as f32 as f64; }
        if let Some(v) = num("byte_embed_dim")? { c.e = u(v); }
        for (k, off) in [("copier", "off"), ("boundaries", "fixed"), ("hippocampus", "off")] {
            if let Some(v) = st(k) { if v != off { return Err(format!("{k} = {v} is not covered by the oracle")); } }
        }
        match st("liquid_parallel").as_deref() {
            None | Some("none") => {}
            Some("all") => c.par = (1u64 << c.layers) - 1,
            Some(v) => c.par = v.parse::<f64>().map_err(|_| format!("liquid_parallel {v}"))? as u64,
        }
        if c.par != 0 { c.tau = (8, 2048); }
        if let Some(v) = num("liquid_channels")? { c.channels = u(v); }
        if let Some(v) = num("tau_min")? { c.tau.0 = u(v); }
        if let Some(v) = num("tau_max")? { c.tau.1 = u(v); }
        if let Some(v) = num("scales")? { c.coarse = u(v) - 1; }
        if c.coarse > 0 { c.in_blocks = 2; c.out_blocks = 2; c.window = 256; c.pos_table = false; }
        if c.coarse > 1 { c.phrase_blocks = 2; }
        if let Some(v) = num("in_blocks")? { c.in_blocks = u(v); }
        if let Some(v) = num("out_blocks")? { c.out_blocks = u(v); }
        if let Some(v) = num("phrase_blocks")? { c.phrase_blocks = u(v); }
        if let Some(v) = num("byte_window")? { c.window = u(v); }
        match st("positions").as_deref() {
            None => {}
            Some("table") => c.pos_table = true,
            Some("rotary") => c.pos_table = false,
            Some(v) => return Err(format!("positions {v}")),
        }
        Ok(c)
    }

    /// JSON of the keys this configuration sets (the in-place liquid fields are not JSON keys).
    pub fn to_json(&self) -> String {
        let mut s = format!("{{\"d_model\":{},\"n_layers\":{},\"n_heads\":{},\"n_kv_heads\":{},\"d_ff\":{},\"max_seq_len\":{},\"norm_eps\":{},\"byte_embed_dim\":{}",
            self.d, self.layers, self.heads, self.kv, self.ff, self.t_max, self.eps, self.e);
        s += &format!(",\"liquid_parallel\":{},\"liquid_channels\":{},\"tau_min\":{},\"tau_max\":{}", self.par, self.channels, self.tau.0, self.tau.1);
        s += &format!(",\"scales\":{}", self.coarse + 1);
        if self.coarse > 0 {
            s += &format!(",\"in_blocks\":{},\"out_blocks\":{},\"phrase_blocks\":{},\"byte_window\":{}", self.in_blocks, self.out_blocks, self.phrase_blocks, self.window);
        }
        s += &format!(",\"positions\":\"{}\"}}", if self.pos_table { "table" } else { "rotary" });
        s
    }

    pub fn dh(&self) -> usize { self.d / self.heads }
    pub fn is_par(&self, i: usize) -> bool { self.par >> i & 1 == 1 }
    pub fn is_inplace(&self, i: usize) -> bool { self.inplace >> i & 1 == 1 }
    /// Channels of a liquid layer next to the attention.
    pub fn par_s(&self) -> usize { if self.channels > 0 { self.channels } else { self.d / 2 } }
    /// Channels of a liquid layer in place of the attention: as many weights as the attention.
    pub fn inplace_s(&self) -> usize { if self.channels > 0 { self.channels } else { (self.d + self.kv * self.dh()) / 2 } }

    /// Frozen gate logit of in-place channel `s`: time constants log-uniform from
    /// `tau_min` (at least 1) to `tau_max` (or `t_max`), `a = 1 - exp(-1 / tau)`.
    pub fn frozen_logit(&self, s: usize) -> f64 {
        let n = self.inplace_s();
        let last = (n.max(2) - 1) as f64;
        let lo = (self.tau.0.max(1) as f64).max(1.0);
        let hi = if self.tau.1 == 0 { self.t_max } else { self.tau.1 } as f64;
        let tau = lo * (hi / lo).max(1.0).powf(s as f64 / last);
        let a = 1.0 - (-1.0 / tau).exp();
        // logit(a) = ln(a / (1 - a)); the engine passes this value as f32.
        (a / (1.0 - a)).ln() as f32 as f64
    }

    /// Level of block `i`: bytes 0, words 1, phrases 2 (phrase blocks in the middle of the word blocks).
    pub fn level(&self, i: usize) -> usize {
        let n = self.layers;
        if self.coarse == 0 || i < self.in_blocks || i >= n - self.out_blocks { return 0; }
        if self.coarse == 1 { return 1; }
        let words = n - self.in_blocks - self.out_blocks - self.phrase_blocks;
        let first = self.in_blocks + words / 2;
        if i >= first && i < first + self.phrase_blocks { 2 } else { 1 }
    }

    /// Change of level before block `i`.
    pub fn enter(&self, i: usize) -> Enter {
        let a = if i == 0 { 0 } else { self.level(i - 1) };
        let b = self.level(i);
        if a == b { Enter::Same } else if a < b { Enter::Up(a) } else { Enter::Down(b) }
    }

    /// Every parameter (file name, file shape) of this configuration.
    pub fn params(&self) -> Vec<(String, Vec<usize>)> {
        let (d, dh) = (self.d, self.dh());
        let mut p: Vec<(String, Vec<usize>)> = vec![("brasa.byte_embed".into(), vec![256, self.e])];
        if self.pos_table { p.push(("brasa.pos_embed".into(), vec![self.t_max, d])); }
        // Stored as [inputs, d]: the rows are inputs (unlike every other projection).
        p.push(("brasa.embed_proj.weight".into(), vec![self.e + 8, d]));
        for k in [3, 5, 7] {
            p.push((format!("brasa.conv{k}.weight"), vec![d, d, k]));
            p.push((format!("brasa.conv{k}.bias"), vec![1, d]));
        }
        p.push(("brasa.conv_gate.weight".into(), vec![d, 3 * d]));
        p.push(("brasa.conv_gate.bias".into(), vec![1, d]));
        for i in 0..self.layers {
            let l = |s: &str| format!("brasa.layer.{i}.{s}");
            p.push((l("ln1.weight"), vec![1, d]));
            if self.is_inplace(i) {
                let s = self.inplace_s();
                for n in ["z_proj", "g_proj", "a_proj"] { p.push((l(&format!("liquid.{n}.weight")), vec![s, d])); }
                p.push((l("liquid.out_proj.weight"), vec![d, s]));
            } else {
                p.push((l("attn.q_proj.weight"), vec![self.heads * dh, d]));
                p.push((l("attn.k_proj.weight"), vec![self.kv * dh, d]));
                p.push((l("attn.v_proj.weight"), vec![self.kv * dh, d]));
                p.push((l("attn.out_proj.weight"), vec![d, self.heads * dh]));
            }
            p.push((l("ln2.weight"), vec![1, d]));
            p.push((l("mlp.gate_proj.weight"), vec![self.ff, d]));
            p.push((l("mlp.up_proj.weight"), vec![self.ff, d]));
            p.push((l("mlp.down_proj.weight"), vec![d, self.ff]));
        }
        p.push(("brasa.final_norm.weight".into(), vec![1, d]));
        p.push(("brasa.head.weight".into(), vec![256, d]));
        for l in 0..self.coarse {
            p.push((format!("brasa.scale.{l}.up"), vec![d, d]));
            p.push((format!("brasa.scale.{l}.up_norm"), vec![d]));
            p.push((format!("brasa.scale.{l}.down"), vec![d, d]));
            p.push((format!("brasa.scale.{l}.down_norm"), vec![d]));
        }
        let s = self.par_s();
        for i in (0..self.layers).filter(|&i| self.is_par(i)) {
            let l = |x: &str| format!("brasa.layer.{i}.parallel.{x}");
            p.push((l("in"), vec![3 * s, d]));
            p.push((l("bias"), vec![s]));
            p.push((l("out"), vec![d, s]));
            p.push((l("gain_attn"), vec![d]));
            p.push((l("gain_liquid"), vec![d]));
        }
        p
    }
}

/// Change of level before a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Enter { Same, Up(usize), Down(usize) }

/// Rows of level `l` for windows of `t` bytes.
pub fn rows(t: usize, l: usize) -> usize { (t / RATIO[l]).max(1) }

// ════════════════════════════════════════════════════════════════════════════
// Fixed word and phrase boundaries
// ════════════════════════════════════════════════════════════════════════════

/// Rust's `is_ascii_whitespace`: space, tab, line feed, form feed, carriage return.
pub fn closes_word(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0C | b'\r') || (b.is_ascii_graphic() && !b.is_ascii_alphanumeric())
}
pub fn closes_phrase(b: u8) -> bool { matches!(b, b'.' | b'!' | b'?' | b'\n') }

/// Boundaries between level `l` and `l + 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    /// `closed[r]`: blocks of level `l + 1` closed at or before row `r` of level `l`.
    pub closed: Vec<usize>,
    /// `end[m]`: row of level `l` that closes block `m` (`None` = never closes in the window).
    pub end: Vec<Option<usize>>,
}

impl Link {
    fn valid(&self, m: usize) -> bool { m < self.end.len() && self.end[m].is_some() }
    fn first(&self, m: usize) -> usize { if m == 0 { 0 } else { self.end[m - 1].unwrap() + 1 } }
}

/// Word (and phrase) boundaries of one window: a word closes at whitespace or
/// ASCII punctuation, or once it holds `WORD_MAX` bytes; a close that would make
/// more than one word per 4 bytes read so far waits. A phrase closes with the word
/// whose closing byte is `. ! ?` or a line break, or after `PHRASE_MAX` words,
/// with the same budget of one per 32 bytes.
pub fn boundaries(x: &[u8], coarse: usize) -> Vec<Link> {
    let t = x.len();
    let (r1, r2) = (rows(t, 1), rows(t, 2));
    let mut words = Link { closed: vec![0; t], end: vec![None; r1] };
    let mut phrases = Link { closed: vec![0; r1], end: vec![None; r2] };
    let (mut nw, mut np, mut open, mut in_phrase) = (0usize, 0usize, 0usize, 0usize);
    for (i, &b) in x.iter().enumerate() {
        open += 1;
        if (closes_word(b) || open >= WORD_MAX) && nw < (i + 1) / RATIO[1] {
            words.end[nw] = Some(i);
            nw += 1;
            open = 0;
            in_phrase += 1;
            if coarse >= 2 && (closes_phrase(b) || in_phrase >= PHRASE_MAX) && np < (i + 1) / RATIO[2] {
                phrases.end[np] = Some(nw - 1);
                np += 1;
                in_phrase = 0;
            }
            phrases.closed[nw - 1] = np;
        }
        words.closed[i] = nw;
    }
    for m in nw..r1 { phrases.closed[m] = np; }
    let mut v = vec![words];
    if coarse >= 2 { v.push(phrases); }
    v.truncate(coarse);
    v
}

// ════════════════════════════════════════════════════════════════════════════
// Weights
// ════════════════════════════════════════════════════════════════════════════

/// Where the weights come from.
#[derive(Clone)]
pub enum Source {
    Mem(BTreeMap<String, (Vec<usize>, Vec<f64>)>),
    /// A safetensors file, read tensor by tensor.
    File { path: std::path::PathBuf, data_start: u64, index: HashMap<String, (Vec<usize>, u64, u64)> },
    /// Another source with some tensors replaced (same shapes): planted mistakes.
    Over(Box<Source>, BTreeMap<String, Vec<f64>>),
}

impl Source {
    /// Open a safetensors file (F32 tensors only).
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut n = [0u8; 8];
        f.read_exact(&mut n).map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(n);
        if n > 100 << 20 { return Err("safetensors header too long".into()); }
        let mut h = vec![0u8; n as usize];
        f.read_exact(&mut h).map_err(|e| e.to_string())?;
        let h = String::from_utf8(h).map_err(|_| "header not UTF-8")?;
        let Json::Obj(o) = Json::parse(&h)? else { return Err("header not an object".into()) };
        let mut index = HashMap::new();
        for (name, v) in o {
            if name == "__metadata__" { continue; }
            let Json::Obj(t) = v else { return Err(format!("{name}: not an object")) };
            if !matches!(t.get("dtype"), Some(Json::Str(s)) if s == "F32") { return Err(format!("{name}: not F32")); }
            let arr = |k: &str| -> Result<Vec<u64>, String> {
                match t.get(k) { Some(Json::Arr(a)) => a.iter().map(|x| match x { Json::Num(v) => Ok(*v as u64), _ => Err(format!("{name}.{k}")) }).collect(), _ => Err(format!("{name}: no {k}")) }
            };
            let shape: Vec<usize> = arr("shape")?.into_iter().map(|x| x as usize).collect();
            let off = arr("data_offsets")?;
            if off.len() != 2 || off[1] - off[0] != 4 * shape.iter().product::<usize>() as u64 { return Err(format!("{name}: offsets")); }
            index.insert(name, (shape, off[0], off[1]));
        }
        Ok(Source::File { path: path.to_path_buf(), data_start: 8 + n, index })
    }

    /// Shape of tensor `name`.
    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        match self {
            Source::Mem(m) => m.get(name).map(|x| x.0.clone()),
            Source::File { index, .. } => index.get(name).map(|x| x.0.clone()),
            Source::Over(b, _) => b.shape(name),
        }
    }

    /// Values of tensor `name` (a fresh copy).
    pub fn get(&self, name: &str) -> Vec<f64> {
        match self {
            Source::Mem(m) => m.get(name).unwrap_or_else(|| panic!("oracle: no tensor {name}")).1.clone(),
            Source::Over(b, o) => o.get(name).cloned().unwrap_or_else(|| b.get(name)),
            Source::File { path, data_start, index } => {
                let (_, a, b) = index.get(name).unwrap_or_else(|| panic!("oracle: no tensor {name}"));
                let mut f = std::fs::File::open(path).expect("open weights");
                f.seek(SeekFrom::Start(data_start + a)).expect("seek");
                let mut raw = vec![0u8; (b - a) as usize];
                f.read_exact(&mut raw).expect("read tensor");
                raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
            }
        }
    }

    /// Names of the tensors present.
    pub fn names(&self) -> Vec<String> {
        let mut v: Vec<String> = match self {
            Source::Mem(m) => m.keys().cloned().collect(),
            Source::File { index, .. } => index.keys().cloned().collect(),
            Source::Over(b, _) => b.names(),
        };
        v.sort();
        v
    }
}

/// Model = configuration + weights.
pub struct Model { pub cfg: Cfg, pub w: Source }

impl Model {
    /// Load a cfg.json and a safetensors file; check every parameter's presence and shape.
    pub fn open(cfg_json: &str, weights: &std::path::Path) -> Result<Self, String> {
        let cfg = Cfg::from_json(cfg_json)?;
        let w = Source::open(weights)?;
        let m = Self { cfg, w };
        m.check()?;
        Ok(m)
    }

    /// Every parameter present with its shape, and nothing else.
    pub fn check(&self) -> Result<(), String> {
        let want = self.cfg.params();
        for (n, s) in &want {
            let got = self.w.shape(n).ok_or(format!("missing {n}"))?;
            let ok = got == *s || (n == "brasa.embed_proj.weight" && got.iter().rev().eq(s.iter()));
            if !ok { return Err(format!("{n}: shape {got:?}, expected {s:?}")); }
        }
        for n in self.w.names() {
            if !want.iter().any(|x| x.0 == n) { return Err(format!("tensor {n} is not a parameter of this configuration")); }
        }
        Ok(())
    }

    /// Random weights (f32-representable) for tests: matrices uniform by fan-in,
    /// gains near 1, gate biases spread over time constants.
    pub fn random(cfg: Cfg, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let mut map = BTreeMap::new();
        for (name, shape) in cfg.params() {
            let n: usize = shape.iter().product();
            let v: Vec<f64> = if name.ends_with("norm.weight") || name.ends_with("ln1.weight") || name.ends_with("ln2.weight")
                || name.ends_with("_norm") || name.contains("gain_") {
                (0..n).map(|_| 1.0 + r.uniform(-0.3, 0.3)).collect()
            } else if name.ends_with("parallel.bias") {
                (0..n).map(|_| r.uniform(-4.0, 1.0)).collect()
            } else if name == "brasa.byte_embed" {
                (0..n).map(|_| r.uniform(-1.0, 1.0)).collect()
            } else {
                let fan = if shape.len() == 3 { shape[1] * shape[2] } else if name == "brasa.embed_proj.weight" { shape[0] } else { *shape.last().unwrap() };
                let b = (3.0 / fan as f64).sqrt();
                (0..n).map(|_| r.uniform(-b, b)).collect()
            };
            let v = v.into_iter().map(|x| x as f32 as f64).collect();
            map.insert(name, (shape, v));
        }
        Self { cfg, w: Source::Mem(map) }
    }

    fn g(&self, name: &str) -> Vec<f64> { self.w.get(name) }
}

// ════════════════════════════════════════════════════════════════════════════
// Small dense algebra (row-major)
// ════════════════════════════════════════════════════════════════════════════

/// y[n, m] = x[n, k] W[m, k]^T.
pub fn lin(x: &[f64], n: usize, k: usize, w: &[f64], m: usize) -> Vec<f64> {
    assert_eq!(x.len(), n * k);
    assert_eq!(w.len(), m * k);
    let mut y = vec![0.0; n * m];
    for i in 0..n {
        let xi = &x[i * k..(i + 1) * k];
        for j in 0..m {
            let wj = &w[j * k..(j + 1) * k];
            let mut s = 0.0;
            for q in 0..k { s += xi[q] * wj[q]; }
            y[i * m + j] = s;
        }
    }
    y
}

/// Backward of [`lin`]: (dx [n, k], dW [m, k]).
pub fn lin_bwd(dy: &[f64], x: &[f64], n: usize, k: usize, w: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut dx = vec![0.0; n * k];
    let mut dw = vec![0.0; m * k];
    for i in 0..n {
        for j in 0..m {
            let g = dy[i * m + j];
            if g == 0.0 { continue; }
            for q in 0..k {
                dx[i * k + q] += g * w[j * k + q];
                dw[j * k + q] += g * x[i * k + q];
            }
        }
    }
    (dx, dw)
}

/// RMSNorm of every row: (y, rstd).
pub fn rms(x: &[f64], d: usize, g: &[f64], eps: f64) -> (Vec<f64>, Vec<f64>) {
    let n = x.len() / d;
    let mut y = vec![0.0; x.len()];
    let mut rs = vec![0.0; n];
    for i in 0..n {
        let r = &x[i * d..(i + 1) * d];
        let ms = r.iter().map(|v| v * v).sum::<f64>() / d as f64;
        let s = 1.0 / (ms + eps).sqrt();
        rs[i] = s;
        for c in 0..d { y[i * d + c] = r[c] * s * g[c]; }
    }
    (y, rs)
}

/// Backward of [`rms`]: (dx, dg).
pub fn rms_bwd(dy: &[f64], x: &[f64], d: usize, g: &[f64], rs: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len() / d;
    let mut dx = vec![0.0; x.len()];
    let mut dg = vec![0.0; d];
    for i in 0..n {
        let s = rs[i];
        let mut dot = 0.0;
        for c in 0..d {
            let xh = x[i * d + c] * s;
            dg[c] += dy[i * d + c] * xh;
            dot += dy[i * d + c] * g[c] * xh;
        }
        dot /= d as f64;
        for c in 0..d {
            let xh = x[i * d + c] * s;
            dx[i * d + c] = s * (dy[i * d + c] * g[c] - xh * dot);
        }
    }
    (dx, dg)
}

pub fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }
pub fn silu(x: f64) -> f64 { x * sigmoid(x) }
pub fn silu_d(x: f64) -> f64 { let s = sigmoid(x); s * (1.0 + x * (1.0 - s)) }

fn add(a: &mut [f64], b: &[f64]) { for (x, y) in a.iter_mut().zip(b) { *x += y; } }

// ── RoPE ("halves" pairing: (u_i, u_{i + dh/2}), angle t * base^(-2i/dh)) ──
fn rope_rows(x: &mut [f64], r: usize, heads: usize, dh: usize, inverse: bool) {
    let w = heads * dh;
    let half = dh / 2;
    for t in 0..r {
        for h in 0..heads {
            for i in 0..half {
                let th = t as f64 * ROPE_BASE.powf(-2.0 * i as f64 / dh as f64);
                let (s, c) = th.sin_cos();
                let s = if inverse { -s } else { s };
                let a = t * w + h * dh + i;
                let (u, v) = (x[a], x[a + half]);
                x[a] = u * c - v * s;
                x[a + half] = u * s + v * c;
            }
        }
    }
}

// ── Causal attention with GQA and an optional local window ──
fn first_row(t: usize, win: usize) -> usize {
    if win == 0 { 0 } else { ((t & !63) + 64).saturating_sub(win) }
}

fn attention(q: &[f64], k: &[f64], v: &[f64], r: usize, c: &Cfg, win: usize) -> Vec<f64> {
    let (h, kv, dh) = (c.heads, c.kv, c.dh());
    let scale = 1.0 / (dh as f64).sqrt();
    let mut o = vec![0.0; r * h * dh];
    let mut p = vec![0.0; r];
    for hh in 0..h {
        let g = hh / (h / kv);
        for t in 0..r {
            let j0 = first_row(t, win);
            let qt = &q[t * h * dh + hh * dh..][..dh];
            let mut mx = f64::NEG_INFINITY;
            for j in j0..=t {
                let kj = &k[j * kv * dh + g * dh..][..dh];
                p[j] = scale * qt.iter().zip(kj).map(|(a, b)| a * b).sum::<f64>();
                mx = mx.max(p[j]);
            }
            let mut s = 0.0;
            for j in j0..=t { p[j] = (p[j] - mx).exp(); s += p[j]; }
            for j in j0..=t {
                let w = p[j] / s;
                let vj = &v[j * kv * dh + g * dh..][..dh];
                for e in 0..dh { o[t * h * dh + hh * dh + e] += w * vj[e]; }
            }
        }
    }
    o
}

fn attention_bwd(q: &[f64], k: &[f64], v: &[f64], d_o: &[f64], r: usize, c: &Cfg, win: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (h, kv, dh) = (c.heads, c.kv, c.dh());
    let scale = 1.0 / (dh as f64).sqrt();
    let (mut dq, mut dk, mut dv) = (vec![0.0; q.len()], vec![0.0; k.len()], vec![0.0; v.len()]);
    let mut p = vec![0.0; r];
    let mut dp = vec![0.0; r];
    for hh in 0..h {
        let g = hh / (h / kv);
        for t in 0..r {
            let j0 = first_row(t, win);
            let qo = t * h * dh + hh * dh;
            let mut mx = f64::NEG_INFINITY;
            for j in j0..=t {
                let ko = j * kv * dh + g * dh;
                p[j] = scale * (0..dh).map(|e| q[qo + e] * k[ko + e]).sum::<f64>();
                mx = mx.max(p[j]);
            }
            let mut s = 0.0;
            for j in j0..=t { p[j] = (p[j] - mx).exp(); s += p[j]; }
            let mut dot = 0.0;
            for j in j0..=t {
                p[j] /= s;
                let vo = j * kv * dh + g * dh;
                dp[j] = (0..dh).map(|e| d_o[qo + e] * v[vo + e]).sum::<f64>();
                dot += p[j] * dp[j];
                for e in 0..dh { dv[vo + e] += p[j] * d_o[qo + e]; }
            }
            for j in j0..=t {
                let ds = p[j] * (dp[j] - dot) * scale;
                let ko = j * kv * dh + g * dh;
                for e in 0..dh {
                    dq[qo + e] += ds * k[ko + e];
                    dk[ko + e] += ds * q[qo + e];
                }
            }
        }
    }
    (dq, dk, dv)
}

// ── Liquid scan: a = sigmoid(l + bias) (or a frozen constant), h = (1 - a) h + a z, y = h silu(g) ──
struct Scan { a: Vec<f64>, h: Vec<f64>, y: Vec<f64> }

fn scan(zgl: &[f64], r: usize, s: usize, bias: Option<&[f64]>, frozen: Option<&[f64]>) -> Scan {
    let mut a = vec![0.0; r * s];
    let mut h = vec![0.0; r * s];
    let mut y = vec![0.0; r * s];
    for c in 0..s {
        let mut hp = 0.0;
        for t in 0..r {
            let row = &zgl[t * 3 * s..];
            let (z, g, l) = (row[c], row[s + c], row[2 * s + c]);
            let at = match frozen { Some(f) => sigmoid(f[c]), None => sigmoid(l + bias.map_or(0.0, |b| b[c])) };
            hp = (1.0 - at) * hp + at * z;
            a[t * s + c] = at;
            h[t * s + c] = hp;
            y[t * s + c] = hp * silu(g);
        }
    }
    Scan { a, h, y }
}

/// Backward of [`scan`]: (d[z | g | l] [r, 3s], d bias [s]).
fn scan_bwd(zgl: &[f64], sc: &Scan, dy: &[f64], r: usize, s: usize, frozen: bool) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0; r * 3 * s];
    let mut db = vec![0.0; s];
    for c in 0..s {
        let mut carry = 0.0;
        for t in (0..r).rev() {
            let row = &zgl[t * 3 * s..];
            let (z, g) = (row[c], row[s + c]);
            let (a, h) = (sc.a[t * s + c], sc.h[t * s + c]);
            let hp = if t > 0 { sc.h[(t - 1) * s + c] } else { 0.0 };
            let dyt = dy[t * s + c];
            let vt = dyt * silu(g) + carry;
            d[t * 3 * s + c] = a * vt;
            d[t * 3 * s + s + c] = dyt * h * silu_d(g);
            let dl = if frozen { 0.0 } else { vt * (z - hp) * a * (1.0 - a) };
            d[t * 3 * s + 2 * s + c] = dl;
            db[c] += dl;
            carry = (1.0 - a) * vt;
        }
    }
    (d, db)
}

// ════════════════════════════════════════════════════════════════════════════
// Forward
// ════════════════════════════════════════════════════════════════════════════

struct FrontCache { raw: Vec<f64>, x: Vec<f64>, cat: Vec<f64> }

#[derive(Default)]
struct BlockCache {
    x: Vec<f64>, n1: Vec<f64>, rs1: Vec<f64>,
    q: Vec<f64>, k: Vec<f64>, v: Vec<f64>, o: Vec<f64>, a_proj: Vec<f64>,
    zgl: Vec<f64>, sc: Option<Scan>, l_proj: Vec<f64>, n1c: Vec<f64>,
    r: Vec<f64>, n2: Vec<f64>, rs2: Vec<f64>, gate: Vec<f64>, up: Vec<f64>, hid: Vec<f64>,
    rows: usize,
}

#[derive(Default)]
struct LinkCache { xs: Vec<f64>, n: Vec<f64>, rs: Vec<f64>, last: Vec<f64>, y: Vec<f64>, ny: Vec<f64>, rsy: Vec<f64> }

/// What the reverse pass needs.
pub struct Tape {
    bytes: Vec<u8>,
    front: FrontCache,
    blocks: Vec<BlockCache>,
    links: Vec<LinkCache>,
    bounds: Vec<Link>,
    x_final: Vec<f64>, n_final: Vec<f64>, rs_final: Vec<f64>,
}

impl Model {
    fn front(&self, x: &[u8]) -> FrontCache {
        let (c, t) = (&self.cfg, x.len());
        let (d, e) = (c.d, c.e);
        let emb = self.g("brasa.byte_embed");
        let we = self.g("brasa.embed_proj.weight"); // [e + 8, d]
        let mut raw = vec![0.0; t * (e + 8)];
        for (i, &b) in x.iter().enumerate() {
            raw[i * (e + 8)..i * (e + 8) + e].copy_from_slice(&emb[b as usize * e..(b as usize + 1) * e]);
            for j in 0..8 { raw[i * (e + 8) + e + j] = ((b >> j) & 1) as f64; }
        }
        let mut xe = vec![0.0; t * d];
        for i in 0..t {
            for k in 0..e + 8 {
                let v = raw[i * (e + 8) + k];
                if v == 0.0 { continue; }
                for ch in 0..d { xe[i * d + ch] += v * we[k * d + ch]; }
            }
        }
        if c.pos_table {
            let p = self.g("brasa.pos_embed");
            for i in 0..t * d { xe[i] += p[i]; }
        }
        let mut cat = vec![0.0; t * 3 * d];
        for (q, k) in [3usize, 5, 7].into_iter().enumerate() {
            let w = self.g(&format!("brasa.conv{k}.weight")); // [d, d, k]; tap j reads x[t - j]
            let b = self.g(&format!("brasa.conv{k}.bias"));
            for i in 0..t {
                for o in 0..d {
                    let mut s = b[o];
                    for j in 0..k.min(i + 1) {
                        let xr = &xe[(i - j) * d..(i - j + 1) * d];
                        for ci in 0..d { s += w[(o * d + ci) * k + j] * xr[ci]; }
                    }
                    cat[i * 3 * d + q * d + o] = s;
                }
            }
        }
        FrontCache { raw, x: xe, cat }
    }

    fn block(&self, i: usize, x: &[f64], r: usize) -> (Vec<f64>, BlockCache) {
        let c = &self.cfg;
        let (d, dh) = (c.d, c.dh());
        let l = |s: &str| format!("brasa.layer.{i}.{s}");
        let win = if c.level(i) == 0 && c.coarse > 0 { c.window } else { 0 };
        let mut bc = BlockCache { x: x.to_vec(), rows: r, ..Default::default() };
        let (n1, rs1) = rms(x, d, &self.g(&l("ln1.weight")), c.eps);
        let out;
        if c.is_inplace(i) {
            let s = c.inplace_s();
            let mut n1c = n1.clone();
            for t in 0..r { n1c[t * d] = 1.0; }
            let mut zgl = vec![0.0; r * 3 * s];
            for (q, nm) in ["z_proj", "g_proj", "a_proj"].iter().enumerate() {
                let p = lin(&n1c, r, d, &self.g(&l(&format!("liquid.{nm}.weight"))), s);
                for t in 0..r { zgl[t * 3 * s + q * s..t * 3 * s + (q + 1) * s].copy_from_slice(&p[t * s..(t + 1) * s]); }
            }
            let fz: Vec<f64> = (0..s).map(|k| c.frozen_logit(k)).collect();
            let sc = scan(&zgl, r, s, None, c.frozen.then_some(&fz[..]));
            out = lin(&sc.y, r, s, &self.g(&l("liquid.out_proj.weight")), d);
            bc.zgl = zgl;
            bc.sc = Some(sc);
            bc.n1c = n1c;
        } else {
            let (h, kv) = (c.heads, c.kv);
            let mut q = lin(&n1, r, d, &self.g(&l("attn.q_proj.weight")), h * dh);
            let mut k = lin(&n1, r, d, &self.g(&l("attn.k_proj.weight")), kv * dh);
            let v = lin(&n1, r, d, &self.g(&l("attn.v_proj.weight")), kv * dh);
            rope_rows(&mut q, r, h, dh, false);
            rope_rows(&mut k, r, kv, dh, false);
            let o = attention(&q, &k, &v, r, c, win);
            let a = lin(&o, r, h * dh, &self.g(&l("attn.out_proj.weight")), d);
            if c.is_par(i) {
                let s = c.par_s();
                let p = |x: &str| format!("brasa.layer.{i}.parallel.{x}");
                let zgl = lin(&n1, r, d, &self.g(&p("in")), 3 * s);
                let sc = scan(&zgl, r, s, Some(&self.g(&p("bias"))), None);
                let lq = lin(&sc.y, r, s, &self.g(&p("out")), d);
                let (ga, gl) = (self.g(&p("gain_attn")), self.g(&p("gain_liquid")));
                let mut o2 = vec![0.0; r * d];
                for t in 0..r { for ch in 0..d { o2[t * d + ch] = ga[ch] * a[t * d + ch] + gl[ch] * lq[t * d + ch]; } }
                out = o2;
                bc.zgl = zgl;
                bc.sc = Some(sc);
                bc.l_proj = lq;
            } else {
                out = a.clone();
            }
            bc.q = q; bc.k = k; bc.v = v; bc.o = o; bc.a_proj = a;
        }
        let mut rr = x.to_vec();
        add(&mut rr, &out);
        let (n2, rs2) = rms(&rr, d, &self.g(&l("ln2.weight")), c.eps);
        let gate = lin(&n2, r, d, &self.g(&l("mlp.gate_proj.weight")), c.ff);
        let up = lin(&n2, r, d, &self.g(&l("mlp.up_proj.weight")), c.ff);
        let hid: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        let dn = lin(&hid, r, c.ff, &self.g(&l("mlp.down_proj.weight")), d);
        let mut y = rr.clone();
        add(&mut y, &dn);
        bc.n1 = n1; bc.rs1 = rs1; bc.r = rr; bc.n2 = n2; bc.rs2 = rs2; bc.gate = gate; bc.up = up; bc.hid = hid;
        (y, bc)
    }

    /// Logits `[T, 256]` of every position of `x`, and the tape when `keep`.
    pub fn forward(&self, x: &[u8], keep: bool) -> (Vec<f64>, Option<Tape>) {
        let c = &self.cfg;
        let (t, d) = (x.len(), c.d);
        assert!(t >= 1 && t <= c.t_max, "window of {t} bytes");
        let front = self.front(x);
        let (wg, bg) = (self.g("brasa.conv_gate.weight"), self.g("brasa.conv_gate.bias"));
        let mut stream = lin(&front.cat, t, 3 * d, &wg, d);
        for i in 0..t { for ch in 0..d { stream[i * d + ch] += bg[ch]; } }
        let bounds = if c.coarse > 0 { boundaries(x, c.coarse) } else { Vec::new() };
        let mut links: Vec<LinkCache> = (0..c.coarse).map(|_| LinkCache::default()).collect();
        let mut blocks = Vec::new();
        for i in 0..c.layers {
            match c.enter(i) {
                Enter::Same => {}
                Enter::Up(l) => {
                    let (r0, r1) = (rows(t, l), rows(t, l + 1));
                    let lk = &bounds[l];
                    let (n, rs) = rms(&stream, d, &self.g(&format!("brasa.scale.{l}.up_norm")), c.eps);
                    let mut last = vec![0.0; r1 * d];
                    let mut mean = vec![0.0; r1 * d];
                    for m in 0..r1 {
                        if !lk.valid(m) { continue; }
                        let (a, b) = (lk.first(m), lk.end[m].unwrap());
                        assert!(b < r0);
                        last[m * d..(m + 1) * d].copy_from_slice(&n[b * d..(b + 1) * d]);
                        for q in a..=b { for ch in 0..d { mean[m * d + ch] += n[q * d + ch]; } }
                        for ch in 0..d { mean[m * d + ch] /= (b - a + 1) as f64; }
                    }
                    let mut w = lin(&last, r1, d, &self.g(&format!("brasa.scale.{l}.up")), d);
                    add(&mut w, &mean);
                    links[l] = LinkCache { xs: stream, n, rs, last, ..Default::default() };
                    stream = w;
                }
                Enter::Down(l) => {
                    let r0 = rows(t, l);
                    let (ny, rsy) = rms(&stream, d, &self.g(&format!("brasa.scale.{l}.down_norm")), c.eps);
                    let z = lin(&ny, rows(t, l + 1), d, &self.g(&format!("brasa.scale.{l}.down")), d);
                    let mut out = links[l].xs.clone();
                    for r in 0..r0 {
                        let m = bounds[l].closed[r];
                        if m > 0 { for ch in 0..d { out[r * d + ch] += z[(m - 1) * d + ch]; } }
                    }
                    links[l].y = stream;
                    links[l].ny = ny;
                    links[l].rsy = rsy;
                    stream = out;
                }
            }
            let r = rows(t, c.level(i));
            let (y, bc) = self.block(i, &stream, r);
            stream = y;
            if keep { blocks.push(bc); }
        }
        let (nf, rsf) = rms(&stream, d, &self.g("brasa.final_norm.weight"), c.eps);
        let logits = lin(&nf, t, d, &self.g("brasa.head.weight"), 256);
        let tape = keep.then(|| Tape { bytes: x.to_vec(), front, blocks, links, bounds, x_final: stream, n_final: nf, rs_final: rsf });
        (logits, tape)
    }

    /// Mean cross-entropy (nats) of predicting `target[t]` at every position of `x`.
    pub fn loss(&self, x: &[u8], target: &[u8]) -> f64 {
        let (lg, _) = self.forward(x, false);
        ce(&lg, target).0
    }
}

/// Mean cross-entropy over the rows and its gradient (`(p - onehot) / T`).
pub fn ce(logits: &[f64], target: &[u8]) -> (f64, Vec<f64>) {
    let t = target.len();
    let mut d = vec![0.0; logits.len()];
    let mut loss = 0.0;
    for i in 0..t {
        let row = &logits[i * 256..(i + 1) * 256];
        let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = row.iter().map(|v| (v - mx).exp()).sum();
        let lse = mx + s.ln();
        loss += lse - row[target[i] as usize];
        for v in 0..256 { d[i * 256 + v] = ((row[v] - lse).exp() - if v == target[i] as usize { 1.0 } else { 0.0 }) / t as f64; }
    }
    (loss / t as f64, d)
}

// ════════════════════════════════════════════════════════════════════════════
// Reverse pass
// ════════════════════════════════════════════════════════════════════════════

/// Gradients by parameter name (file layout).
pub type Grads = BTreeMap<String, Vec<f64>>;

fn acc(g: &mut Grads, name: &str, v: Vec<f64>) {
    match g.get_mut(name) { Some(x) => add(x, &v), None => { g.insert(name.to_string(), v); } }
}

impl Model {
    /// Loss and gradient of the mean cross-entropy of one window.
    pub fn grads(&self, x: &[u8], target: &[u8]) -> (f64, Grads) {
        let (lg, tape) = self.forward(x, true);
        let (loss, dl) = ce(&lg, target);
        let mut g = Grads::new();
        self.backward(&tape.unwrap(), &dl, &mut g);
        (loss, g)
    }

    fn backward(&self, tp: &Tape, dlogits: &[f64], g: &mut Grads) {
        let c = &self.cfg;
        let (t, d) = (tp.bytes.len(), c.d);
        let head = self.g("brasa.head.weight");
        let (dn, dw) = lin_bwd(dlogits, &tp.n_final, t, d, &head, 256);
        acc(g, "brasa.head.weight", dw);
        let (mut ds, dgf) = rms_bwd(&dn, &tp.x_final, d, &self.g("brasa.final_norm.weight"), &tp.rs_final);
        acc(g, "brasa.final_norm.weight", dgf);
        let mut pending: Vec<Vec<f64>> = vec![Vec::new(); c.coarse];
        for i in (0..c.layers).rev() {
            ds = self.block_bwd(i, &tp.blocks[i], &ds, g);
            match c.enter(i) {
                Enter::Same => {}
                Enter::Down(l) => {
                    let (r0, r1) = (rows(t, l), rows(t, l + 1));
                    let lc = &tp.links[l];
                    let mut dz = vec![0.0; r1 * d];
                    for r in 0..r0 {
                        let m = tp.bounds[l].closed[r];
                        if m > 0 { for ch in 0..d { dz[(m - 1) * d + ch] += ds[r * d + ch]; } }
                    }
                    pending[l] = ds.clone();
                    let wd = self.g(&format!("brasa.scale.{l}.down"));
                    let (dny, dwd) = lin_bwd(&dz, &lc.ny, r1, d, &wd, d);
                    acc(g, &format!("brasa.scale.{l}.down"), dwd);
                    let (dy, dgn) = rms_bwd(&dny, &lc.y, d, &self.g(&format!("brasa.scale.{l}.down_norm")), &lc.rsy);
                    acc(g, &format!("brasa.scale.{l}.down_norm"), dgn);
                    ds = dy;
                }
                Enter::Up(l) => {
                    let (r0, r1) = (rows(t, l), rows(t, l + 1));
                    let lc = &tp.links[l];
                    let lk = &tp.bounds[l];
                    let wu = self.g(&format!("brasa.scale.{l}.up"));
                    let (dlast, dwu) = lin_bwd(&ds, &lc.last, r1, d, &wu, d);
                    acc(g, &format!("brasa.scale.{l}.up"), dwu);
                    let mut dn = vec![0.0; r0 * d];
                    for m in 0..r1 {
                        if !lk.valid(m) { continue; }
                        let (a, b) = (lk.first(m), lk.end[m].unwrap());
                        let k = (b - a + 1) as f64;
                        for q in a..=b { for ch in 0..d { dn[q * d + ch] += ds[m * d + ch] / k; } }
                        for ch in 0..d { dn[b * d + ch] += dlast[m * d + ch]; }
                    }
                    let (mut dx, dgn) = rms_bwd(&dn, &lc.xs, d, &self.g(&format!("brasa.scale.{l}.up_norm")), &lc.rs);
                    acc(g, &format!("brasa.scale.{l}.up_norm"), dgn);
                    add(&mut dx, &pending[l]);
                    ds = dx;
                }
            }
        }
        self.front_bwd(tp, &ds, g);
    }

    fn block_bwd(&self, i: usize, bc: &BlockCache, dout: &[f64], g: &mut Grads) -> Vec<f64> {
        let c = &self.cfg;
        let (d, dh, r) = (c.d, c.dh(), bc.rows);
        let l = |s: &str| format!("brasa.layer.{i}.{s}");
        let win = if c.level(i) == 0 && c.coarse > 0 { c.window } else { 0 };
        // MLP
        let wd = self.g(&l("mlp.down_proj.weight"));
        let (dhid, dwd) = lin_bwd(dout, &bc.hid, r, c.ff, &wd, d);
        acc(g, &l("mlp.down_proj.weight"), dwd);
        let dgate: Vec<f64> = (0..dhid.len()).map(|k| dhid[k] * bc.up[k] * silu_d(bc.gate[k])).collect();
        let dup: Vec<f64> = (0..dhid.len()).map(|k| dhid[k] * silu(bc.gate[k])).collect();
        let (mut dn2, dwg) = lin_bwd(&dgate, &bc.n2, r, d, &self.g(&l("mlp.gate_proj.weight")), c.ff);
        let (dn2b, dwu) = lin_bwd(&dup, &bc.n2, r, d, &self.g(&l("mlp.up_proj.weight")), c.ff);
        add(&mut dn2, &dn2b);
        acc(g, &l("mlp.gate_proj.weight"), dwg);
        acc(g, &l("mlp.up_proj.weight"), dwu);
        let (drn, dg2) = rms_bwd(&dn2, &bc.r, d, &self.g(&l("ln2.weight")), &bc.rs2);
        acc(g, &l("ln2.weight"), dg2);
        let mut dr = dout.to_vec();
        add(&mut dr, &drn);
        // Mixer
        let mut dn1 = vec![0.0; r * d];
        if c.is_inplace(i) {
            let s = c.inplace_s();
            let sc = bc.sc.as_ref().unwrap();
            let (dy, dwo) = lin_bwd(&dr, &sc.y, r, s, &self.g(&l("liquid.out_proj.weight")), d);
            acc(g, &l("liquid.out_proj.weight"), dwo);
            let (dzgl, _) = scan_bwd(&bc.zgl, sc, &dy, r, s, c.frozen);
            for (q, nm) in ["z_proj", "g_proj", "a_proj"].iter().enumerate() {
                let mut part = vec![0.0; r * s];
                for t in 0..r { part[t * s..(t + 1) * s].copy_from_slice(&dzgl[t * 3 * s + q * s..t * 3 * s + (q + 1) * s]); }
                let name = l(&format!("liquid.{nm}.weight"));
                let (dx, dw) = lin_bwd(&part, &bc.n1c, r, d, &self.g(&name), s);
                acc(g, &name, dw);
                add(&mut dn1, &dx);
            }
            for t in 0..r { dn1[t * d] = 0.0; }
        } else {
            let (h, kv) = (c.heads, c.kv);
            let mut da = dr.clone();
            if c.is_par(i) {
                let s = c.par_s();
                let p = |x: &str| format!("brasa.layer.{i}.parallel.{x}");
                let (ga, gl) = (self.g(&p("gain_attn")), self.g(&p("gain_liquid")));
                let mut dga = vec![0.0; d];
                let mut dgl = vec![0.0; d];
                let mut dlq = vec![0.0; r * d];
                for t in 0..r {
                    for ch in 0..d {
                        let k = t * d + ch;
                        dga[ch] += dr[k] * bc.a_proj[k];
                        dgl[ch] += dr[k] * bc.l_proj[k];
                        da[k] = dr[k] * ga[ch];
                        dlq[k] = dr[k] * gl[ch];
                    }
                }
                acc(g, &p("gain_attn"), dga);
                acc(g, &p("gain_liquid"), dgl);
                let sc = bc.sc.as_ref().unwrap();
                let (dy, dwo) = lin_bwd(&dlq, &sc.y, r, s, &self.g(&p("out")), d);
                acc(g, &p("out"), dwo);
                let (dzgl, db) = scan_bwd(&bc.zgl, sc, &dy, r, s, false);
                acc(g, &p("bias"), db);
                let (dx, dwi) = lin_bwd(&dzgl, &bc.n1, r, d, &self.g(&p("in")), 3 * s);
                acc(g, &p("in"), dwi);
                add(&mut dn1, &dx);
            }
            let (d_o, dwo) = lin_bwd(&da, &bc.o, r, h * dh, &self.g(&l("attn.out_proj.weight")), d);
            acc(g, &l("attn.out_proj.weight"), dwo);
            let (mut dq, mut dk, dv) = attention_bwd(&bc.q, &bc.k, &bc.v, &d_o, r, c, win);
            rope_rows(&mut dq, r, h, dh, true);
            rope_rows(&mut dk, r, kv, dh, true);
            for (nm, dd, m) in [("attn.q_proj.weight", &dq, h * dh), ("attn.k_proj.weight", &dk, kv * dh), ("attn.v_proj.weight", &dv, kv * dh)] {
                let (dx, dw) = lin_bwd(dd, &bc.n1, r, d, &self.g(&l(nm)), m);
                acc(g, &l(nm), dw);
                add(&mut dn1, &dx);
            }
        }
        let (dxn, dg1) = rms_bwd(&dn1, &bc.x, d, &self.g(&l("ln1.weight")), &bc.rs1);
        acc(g, &l("ln1.weight"), dg1);
        add(&mut dr, &dxn);
        dr
    }

    fn front_bwd(&self, tp: &Tape, dh0: &[f64], g: &mut Grads) {
        let c = &self.cfg;
        let (t, d, e) = (tp.bytes.len(), c.d, c.e);
        let fc = &tp.front;
        let (dcat, dwg) = lin_bwd(dh0, &fc.cat, t, 3 * d, &self.g("brasa.conv_gate.weight"), d);
        acc(g, "brasa.conv_gate.weight", dwg);
        let mut dbg = vec![0.0; d];
        for i in 0..t { for ch in 0..d { dbg[ch] += dh0[i * d + ch]; } }
        acc(g, "brasa.conv_gate.bias", dbg);
        let mut dx = vec![0.0; t * d];
        for (q, k) in [3usize, 5, 7].into_iter().enumerate() {
            let w = self.g(&format!("brasa.conv{k}.weight"));
            let mut dw = vec![0.0; d * d * k];
            let mut db = vec![0.0; d];
            for i in 0..t {
                for o in 0..d {
                    let dc = dcat[i * 3 * d + q * d + o];
                    db[o] += dc;
                    for j in 0..k.min(i + 1) {
                        for ci in 0..d {
                            dw[(o * d + ci) * k + j] += dc * fc.x[(i - j) * d + ci];
                            dx[(i - j) * d + ci] += dc * w[(o * d + ci) * k + j];
                        }
                    }
                }
            }
            acc(g, &format!("brasa.conv{k}.weight"), dw);
            acc(g, &format!("brasa.conv{k}.bias"), db);
        }
        if c.pos_table {
            let mut dp = vec![0.0; c.t_max * d];
            dp[..t * d].copy_from_slice(&dx);
            acc(g, "brasa.pos_embed", dp);
        }
        let we = self.g("brasa.embed_proj.weight");
        let mut dwe = vec![0.0; (e + 8) * d];
        let mut demb = vec![0.0; 256 * e];
        for i in 0..t {
            let b = tp.bytes[i] as usize;
            for k in 0..e + 8 {
                let rv = fc.raw[i * (e + 8) + k];
                let mut s = 0.0;
                for ch in 0..d {
                    dwe[k * d + ch] += rv * dx[i * d + ch];
                    s += we[k * d + ch] * dx[i * d + ch];
                }
                if k < e { demb[b * e + k] += s; }
            }
        }
        acc(g, "brasa.embed_proj.weight", dwe);
        acc(g, "brasa.byte_embed", demb);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Training step: AdamW with the cosine schedule (as the trainer does it)
// ════════════════════════════════════════════════════════════════════════════

/// Learning rate of step `s` (from 0): linear warm-up from `lr_min`, then a cosine down to `lr_min`.
pub fn lr_cosine(lr: f64, lr_min: f64, warmup: u64, total: u64, s: u64) -> f64 {
    if s < warmup { return lr_min + (s as f64 / warmup as f64) * (lr - lr_min); }
    let span = if total > warmup { (total - warmup) as f64 } else { warmup as f64 * 100.0 };
    let x = ((s - warmup) as f64 / span).min(1.0);
    lr_min + 0.5 * (1.0 + (std::f64::consts::PI * x).cos()) * (lr - lr_min)
}

/// AdamW moments and step counter.
#[derive(Default)]
pub struct Adam { pub m: Grads, pub v: Grads, pub t: u32 }

/// What one step did.
pub struct StepReport { pub loss: f64, pub norm: f64, pub clip_scale: f64, pub grads: Grads }

impl Model {
    /// One training step over `batch` windows `(input, target)`: gradient of the
    /// mean over the batch, global-norm clip, AdamW (beta 0.9 / 0.999, eps 1e-8,
    /// decoupled decay `1 - lr * wd` on every parameter).
    pub fn step(&mut self, batch: &[(Vec<u8>, Vec<u8>)], lr: f64, clip: f64, wd: f64, adam: &mut Adam) -> StepReport {
        // The engine holds these as f32: the oracle uses the same values.
        let (b1, b2, eps): (f64, f64, f64) = (0.9f32 as f64, 0.999f32 as f64, 1e-8f32 as f64);
        let mut sum = Grads::new();
        let mut loss = 0.0;
        for (x, y) in batch {
            let (l, g) = self.grads(x, y);
            loss += l;
            for (k, v) in g { acc(&mut sum, &k, v); }
        }
        let f = 1.0 / batch.len() as f64;
        let norm = sum.values().flatten().map(|x| (x * f).powi(2)).sum::<f64>().sqrt();
        let cs = if clip > 0.0 && norm > clip { clip / (norm + 1e-6) } else { 1.0 };
        adam.t += 1;
        let t = adam.t as i32;
        let eta = lr / (1.0 - b1.powi(t));
        let sb2 = (1.0 - b2.powi(t)).sqrt();
        let decay = 1.0 - lr * wd;
        let Source::Mem(map) = &mut self.w else { panic!("training needs weights in memory") };
        for (name, (_, w)) in map.iter_mut() {
            let gz = vec![0.0; w.len()];
            let gr = sum.get(name).unwrap_or(&gz);
            let m = adam.m.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
            let v = adam.v.entry(name.clone()).or_insert_with(|| vec![0.0; w.len()]);
            for k in 0..w.len() {
                let gi = gr[k] * f * cs;
                m[k] = b1 * m[k] + (1.0 - b1) * gi;
                v[k] = b2 * v[k] + (1.0 - b2) * gi * gi;
                w[k] = w[k] * decay - eta * m[k] / (v[k].sqrt() / sb2 + eps);
            }
        }
        StepReport { loss: loss * f, norm, clip_scale: cs, grads: sum }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Tolerances: accumulated operations x unit roundoff (derivation in docs/BRASA-ORACLE.md)
// ════════════════════════════════════════════════════════════════════════════

/// Longest chain of accumulated operations from the input bytes to one logit,
/// for windows of `t` bytes: each dot product of length K counts K, each
/// recurrence step counts 2, each softmax over J entries counts 2J, each
/// RoPE angle at row R counts 2R (f32 table of t * base^(-2i/dh)).
pub fn chain_fwd(c: &Cfg, t: usize) -> usize {
    let d = c.d;
    let mut n = (c.e + 8) + 1 + 7 * d + 1 + 3 * d + 1;
    for i in 0..c.layers {
        let lv = c.level(i);
        let r = rows(t, lv);
        let win = if lv == 0 && c.coarse > 0 && c.window > 0 { c.window.min(r) } else { r };
        match c.enter(i) {
            Enter::Same => {}
            Enter::Up(_) => n += d + d + WORD_MAX.max(PHRASE_MAX) + 1,
            Enter::Down(_) => n += d + d + 1,
        }
        let mixer = if c.is_inplace(i) {
            d + 2 * r + c.inplace_s()
        } else {
            let attn = d + 2 * r + c.dh() + 2 * win + c.heads * c.dh();
            if c.is_par(i) { attn.max(d + 2 * r + c.par_s()) + 2 } else { attn }
        };
        n += d + mixer + 1 + d + d + 1 + c.ff + 1;
    }
    n + d + d
}

/// Matrix-product stages on that chain (each rounds its operands and output to 16 bits in fp16 mode).
pub fn product_stages(c: &Cfg) -> usize {
    let mut p = 2; // front, head
    for i in 0..c.layers {
        p += match c.enter(i) { Enter::Same => 0, _ => 1 };
        p += if c.is_inplace(i) { 2 } else { 2 + if c.is_par(i) { 2 } else { 0 } } + 2;
    }
    p
}

/// Unit roundoff of bf16 (8 significant bits).
pub const UBF16: f64 = 1.0 / 256.0;

/// Relative tolerance of the logits (max |difference| over a row / max |logit| of the row).
pub fn tol_logits(c: &Cfg, t: usize, fp16: bool) -> f64 { tol_logits_u(c, t, if fp16 { U16 } else { 0.0 }) }

/// [`tol_logits`] with the unit roundoff `u_half` of the 16-bit products (0 = f32).
pub fn tol_logits_u(c: &Cfg, t: usize, u_half: f64) -> f64 {
    chain_fwd(c, t) as f64 * U32 + 3.0 * product_stages(c) as f64 * u_half
}

/// Relative L2 tolerance of a gradient tensor after one backward over `b` windows of `t` bytes:
/// the forward chain twice (forward and reverse) plus the `b * t` rows summed into a weight gradient.
pub fn tol_grads(c: &Cfg, b: usize, t: usize, fp16: bool) -> f64 { tol_grads_u(c, b, t, if fp16 { U16 } else { 0.0 }) }

/// [`tol_grads`] with the unit roundoff `u_half` of the 16-bit products (0 = f32).
pub fn tol_grads_u(c: &Cfg, b: usize, t: usize, u_half: f64) -> f64 {
    (2 * chain_fwd(c, t) + b * t) as f64 * U32 + 6.0 * product_stages(c) as f64 * u_half
}

// ════════════════════════════════════════════════════════════════════════════
// Helpers: RNG, minimal JSON, metrics, text
// ════════════════════════════════════════════════════════════════════════════

/// SplitMix64.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed ^ 0x5DEE_CE66_D1CE_4E5B) }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) }
    pub fn below(&mut self, n: usize) -> usize { (self.next_u64() % n as u64) as usize }
}

/// Minimal JSON value (enough for cfg.json and safetensors headers).
#[derive(Clone, Debug)]
pub enum Json { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<Json>), Obj(BTreeMap<String, Json>) }

impl Json {
    pub fn parse(s: &str) -> Result<Json, String> {
        let b = s.as_bytes();
        let mut i = 0;
        let v = Self::value(b, &mut i)?;
        Self::ws(b, &mut i);
        if i != b.len() { return Err(format!("json: trailing text at {i}")); }
        Ok(v)
    }
    fn ws(b: &[u8], i: &mut usize) { while *i < b.len() && b[*i].is_ascii_whitespace() { *i += 1; } }
    fn value(b: &[u8], i: &mut usize) -> Result<Json, String> {
        Self::ws(b, i);
        match b.get(*i) {
            Some(b'{') => {
                *i += 1;
                let mut o = BTreeMap::new();
                Self::ws(b, i);
                if b.get(*i) == Some(&b'}') { *i += 1; return Ok(Json::Obj(o)); }
                loop {
                    Self::ws(b, i);
                    let Json::Str(k) = Self::value(b, i)? else { return Err("json: key".into()) };
                    Self::ws(b, i);
                    if b.get(*i) != Some(&b':') { return Err("json: ':'".into()); }
                    *i += 1;
                    let v = Self::value(b, i)?;
                    if o.insert(k.clone(), v).is_some() { return Err(format!("json: key '{k}' twice")); }
                    Self::ws(b, i);
                    match b.get(*i) { Some(b',') => *i += 1, Some(b'}') => { *i += 1; return Ok(Json::Obj(o)); } _ => return Err("json: object".into()) }
                }
            }
            Some(b'[') => {
                *i += 1;
                let mut a = Vec::new();
                Self::ws(b, i);
                if b.get(*i) == Some(&b']') { *i += 1; return Ok(Json::Arr(a)); }
                loop {
                    a.push(Self::value(b, i)?);
                    Self::ws(b, i);
                    match b.get(*i) { Some(b',') => *i += 1, Some(b']') => { *i += 1; return Ok(Json::Arr(a)); } _ => return Err("json: array".into()) }
                }
            }
            Some(b'"') => {
                *i += 1;
                let mut s = String::new();
                while *i < b.len() && b[*i] != b'"' {
                    if b[*i] == b'\\' { *i += 1; }
                    s.push(b[*i] as char);
                    *i += 1;
                }
                *i += 1;
                Ok(Json::Str(s))
            }
            Some(b't') if b[*i..].starts_with(b"true") => { *i += 4; Ok(Json::Bool(true)) }
            Some(b'f') if b[*i..].starts_with(b"false") => { *i += 5; Ok(Json::Bool(false)) }
            Some(b'n') if b[*i..].starts_with(b"null") => { *i += 4; Ok(Json::Null) }
            Some(_) => {
                let j = *i;
                while *i < b.len() && (b[*i].is_ascii_digit() || matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E')) { *i += 1; }
                std::str::from_utf8(&b[j..*i]).unwrap().parse().map(Json::Num).map_err(|_| format!("json: number at {j}"))
            }
            None => Err("json: end".into()),
        }
    }
}

/// Max |a - b| over a row divided by max |b| of the row.
pub fn row_gap(got: &[f64], want: &[f64]) -> f64 {
    let s = want.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / s.max(1e-300)
}

/// Index of the largest value.
pub fn argmax(x: &[f64]) -> usize { (0..x.len()).fold(0, |b, i| if x[i] > x[b] { i } else { b }) }

/// ||a - b||_2 and ||b||_2.
pub fn l2_diff(a: &[f64], b: &[f64]) -> (f64, f64) {
    let d = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
    (d, b.iter().map(|y| y * y).sum::<f64>().sqrt())
}

/// Fixed Portuguese prompt of the real-model comparison (first 256 bytes are used).
pub const PROMPT: &str = "O rio S\u{e3}o Francisco nasce na Serra da Canastra, em Minas Gerais, e atravessa cinco estados antes de chegar ao oceano Atl\u{e2}ntico. Durante s\u{e9}culos, suas \u{e1}guas levaram barcos, hist\u{f3}rias e mercadorias entre o sert\u{e3}o e o litoral. Hoje, as cidades ribeirinhas ainda dependem dele para beber, plantar e pescar.";

/// The 256 bytes of [`PROMPT`] the real-model comparison reads.
pub fn prompt256() -> Vec<u8> {
    let b = PROMPT.as_bytes();
    assert!(b.len() >= 256);
    b[..256].to_vec()
}

/// Portuguese text with words and phrases of irregular length.
pub fn text(n: usize, seed: u64) -> Vec<u8> {
    let words = ["casa ", "gato, ", "o ", "menina ", "foi. ", "correr\n", "paralelepipedoscopio ", "1, 2, ", "a\u{e7}\u{e3}o ",
        "Era uma vez ", "um rio! ", "por qu\u{ea}? ", "e ", "de ", "muito "];
    let mut r = Rng::new(seed);
    let mut out = Vec::new();
    while out.len() < n { out.extend_from_slice(words[r.below(words.len())].as_bytes()); }
    out.truncate(n);
    out
}

// ════════════════════════════════════════════════════════════════════════════
// 16-bit modes emulated: the engine's rounding points, applied to the f64 oracle
// ════════════════════════════════════════════════════════════════════════════

/// A 16-bit storage format of the engine's matrix products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half { F16, Bf16 }

impl Half {
    /// Unit roundoff (half the spacing relative to the value, at most).
    pub fn u(self) -> f64 { match self { Half::F16 => U16, Half::Bf16 => UBF16 } }
    pub fn name(self) -> &'static str { match self { Half::F16 => "fp16", Half::Bf16 => "bf16" } }
}

/// Round to the nearest value of the format, ties to even (the engine's
/// `StoreF16` / `StoreBf16`, kernels/half.h:16-45). Subnormals of fp16 kept,
/// beyond the largest finite value: infinity.
pub fn rnd(x: f64, f: Half) -> f64 {
    if x == 0.0 || !x.is_finite() { return x; }
    let (mbits, emin, maxv) = match f { Half::F16 => (10, -14, 65504.0), Half::Bf16 => (7, -126, 3.3895313892515355e38) };
    let e = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let step = 2f64.powi(e.max(emin) - mbits);
    let r = (x / step).round_ties_even() * step;
    if r.abs() > maxv { f64::INFINITY.copysign(x) } else { r }
}

fn rv(v: Vec<f64>, f: Half) -> Vec<f64> { v.into_iter().map(|x| rnd(x, f)).collect() }

impl Model {
    /// Logits `[T, 256]` with the engine's 16-bit rounding points of the batched
    /// forward applied, everything else in f64. Each rounding below names the
    /// line of the engine that stores the value in 16 bits (crates/iara-brasa/src
    /// and kernels/, tip a32365e):
    /// - every weight matrix once per step: `bb_narrow` of the arena (batched.rs:895-898);
    ///   the folded conv front `Wg @ Wall` (computed in F32, batched.rs:892-893, then narrowed);
    ///   the attention and liquid output matrices of a parallel block times their gains
    ///   (`ar_fold_gains`, arch.rs:567-575, kernels/brasa_arch.hip:486-493);
    /// - the unfolded embedding (`bb_embed_unfold`, brasa_batch.hip:121-146);
    /// - the output of every matrix product (`gemm_plan::fwd`, gemm_plan.rs:192-197: 16-bit
    ///   inputs and output, F32 sums): front, Q|K|V, attention output, liquid input and
    ///   output, gate|up, down, head (so the logits themselves);
    /// - the normalised rows `n1`, `n2`, final (`bb_add_rmsnorm`, brasa_batch.hip:209-236;
    ///   the residual sum stays F32);
    /// - the SwiGLU product (`bb_swiglu`, brasa_batch.hip:239-247);
    /// - the attention output before its product (`bb_narrow`, batched.rs:1151-1153;
    ///   rotation and attention read the widened Q|K|V in F32, brasa_batch.hip:167-189);
    /// - the liquid output `y` (`liquid_par_fwd`, liquid.hip:184-187) and the sum of the
    ///   attention and liquid branches (`ar_add`, arch.rs:605, brasa_arch.hip:480-482).
    ///
    /// Not emulated (refused): scales above the bytes and in-place liquid layers, and
    /// the fp16 attention scores (`half_scores`, off by default, model.rs:646).
    pub fn forward16(&self, x: &[u8], f: Half) -> Vec<f64> {
        let c = &self.cfg;
        assert!(c.coarse == 0 && c.inplace == 0, "16-bit emulation covers plain and parallel-liquid blocks only");
        let (t, d) = (x.len(), c.d);
        let r_ = |v: Vec<f64>| rv(v, f);
        // Front: U[i, j, :] = x_e[i - j] (16-bit), folded = Wg @ Wall (16-bit), out = U @ folded^T (16-bit) + beff.
        let xe = self.front_embedding(x);
        const L: usize = 7;
        let mut u = vec![0.0; t * L * d];
        for i in 0..t { for j in 0..L.min(i + 1) { for ch in 0..d { u[(i * L + j) * d + ch] = rnd(xe[(i - j) * d + ch], f); } } }
        let wg = self.g("brasa.conv_gate.weight"); // [d, 3d]
        let mut folded = vec![0.0; d * L * d];
        let mut beff = self.g("brasa.conv_gate.bias");
        for (q, k) in [3usize, 5, 7].into_iter().enumerate() {
            let w = self.g(&format!("brasa.conv{k}.weight"));
            let b = self.g(&format!("brasa.conv{k}.bias"));
            for o in 0..d {
                for co in 0..d {
                    let g = wg[o * 3 * d + q * d + co];
                    beff[o] += g * b[co];
                    for j in 0..k { for ci in 0..d { folded[o * L * d + j * d + ci] += g * w[(co * d + ci) * k + j]; } }
                }
            }
        }
        let folded = r_(folded);
        let mut stream = r_(lin(&u, t, L * d, &folded, d));
        for i in 0..t { for ch in 0..d { stream[i * d + ch] += beff[ch]; } }
        for i in 0..c.layers {
            let l = |s: &str| format!("brasa.layer.{i}.{s}");
            let rw = |s: &str| r_(self.g(&l(s)));
            let (n1, _) = rms(&stream, d, &self.g(&l("ln1.weight")), c.eps);
            let n1 = r_(n1);
            let (h, kv, dh) = (c.heads, c.kv, c.dh());
            let mut q = r_(lin(&n1, t, d, &rw("attn.q_proj.weight"), h * dh));
            let mut k = r_(lin(&n1, t, d, &rw("attn.k_proj.weight"), kv * dh));
            let v = r_(lin(&n1, t, d, &rw("attn.v_proj.weight"), kv * dh));
            rope_rows(&mut q, t, h, dh, false);
            rope_rows(&mut k, t, kv, dh, false);
            let o = r_(attention(&q, &k, &v, t, c, 0));
            let wo = self.g(&l("attn.out_proj.weight"));
            let out = if c.is_par(i) {
                let s = c.par_s();
                let p = |x: &str| format!("brasa.layer.{i}.parallel.{x}");
                let (ga, gl) = (self.g(&p("gain_attn")), self.g(&p("gain_liquid")));
                let ka = h * dh;
                let ma = r_((0..d * ka).map(|e| wo[e] * ga[e / ka]).collect());
                let a = r_(lin(&o, t, ka, &ma, d));
                let zgl = r_(lin(&n1, t, d, &r_(self.g(&p("in"))), 3 * s));
                let y = r_(scan(&zgl, t, s, Some(&self.g(&p("bias"))), None).y);
                let wl = self.g(&p("out"));
                let ml = r_((0..d * s).map(|e| wl[e] * gl[e / s]).collect());
                let lq = r_(lin(&y, t, s, &ml, d));
                r_(a.iter().zip(&lq).map(|(x, y)| x + y).collect())
            } else {
                r_(lin(&o, t, h * dh, &r_(wo), d))
            };
            let mut rr = stream;
            add(&mut rr, &out);
            let (n2, _) = rms(&rr, d, &self.g(&l("ln2.weight")), c.eps);
            let n2 = r_(n2);
            let gate = r_(lin(&n2, t, d, &rw("mlp.gate_proj.weight"), c.ff));
            let up = r_(lin(&n2, t, d, &rw("mlp.up_proj.weight"), c.ff));
            let hid = r_(gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect());
            let dn = r_(lin(&hid, t, c.ff, &rw("mlp.down_proj.weight"), d));
            add(&mut rr, &dn);
            stream = rr;
        }
        let (nf, _) = rms(&stream, d, &self.g("brasa.final_norm.weight"), c.eps);
        r_(lin(&r_(nf), t, d, &r_(self.g("brasa.head.weight")), 256))
    }

    /// Embedding of every byte after the input projection (+ the position table): `[T, d]`.
    fn front_embedding(&self, x: &[u8]) -> Vec<f64> {
        self.front(x).x
    }
}

/// Number of 16-bit branch outputs added into the F32 residual stream along the
/// chain to one logit: the front, then the mixer and the MLP of every block.
pub fn residual_adds(c: &Cfg) -> usize { 1 + 2 * c.layers }

/// First bound of a 16-bit engine run against [`Model::forward16`], registered
/// first and withdrawn before any GPU run: `2 * 2u (sqrt(residual_adds) + 1)`. On the
/// 177 M it is 1.2e-2 (fp16), 40x the whole effect of the 16-bit rounding on the
/// oracle (2.8e-4), so it could not see anything the unrounded comparison misses.
pub fn tol_emu16_first(c: &Cfg, f: Half) -> f64 { 2.0 * 2.0 * f.u() * ((residual_adds(c) as f64).sqrt() + 1.0) }

/// Tolerance of a 16-bit engine run against [`Model::forward16`] (derivation in
/// docs/BRASA-ORACLE.md section 3.6). `round_effect`: the same metric between the
/// emulated and the unrounded oracle (the whole effect of rounding, computed, not
/// measured on the engine); `f32_term`: the f32 bound of the chain. Engine and
/// emulation round the same weights the same way; a stored activation differs only
/// where an f32-level difference crosses a rounding boundary, and then by one
/// spacing `s`, while a rounding error is uniform in `+-s/2` (RMS `s / sqrt 12`).
/// So even if every activation flipped, the propagated difference would be at most
/// `sqrt 12` times the propagated rounding error; a factor 2 for the sample.
pub fn tol_emu16(round_effect: f64, f32_term: f64) -> f64 { 2.0 * 12f64.sqrt() * round_effect + f32_term }

/// Probabilistic f32 tolerance of the logits (max |difference| over a row / max
/// |logit| of the row), Higham and Mary 2019, Theorem 2.4
/// (docs/BRASA-ORACLE.md section 3.5): with each rounding error an independent mean-zero variable, the
/// product of the `C = chain_fwd` factors (1 + delta) satisfies
/// `|theta| <= exp(lambda sqrt(C) u + C u^2 / (1 - u)) - 1` with probability at least
/// `1 - 2 exp(-lambda^2 (1 - u)^2 / 2)`. lambda is fixed so that the union over the
/// `n_values` compared logits fails with probability at most 1e-3. The model is
/// known to break for non-negative sums only from about 10^6 terms in f32
/// (same source); the longest non-negative sums here are norms of d <= 1024
/// terms and softmax denominators of at most T terms.
pub fn tol_logits_prob(c: &Cfg, t: usize, n_values: usize) -> f64 {
    let lam = (2.0 * (2.0 * n_values as f64 / 1e-3).ln()).sqrt() / (1.0 - U32);
    let n = chain_fwd(c, t) as f64;
    (lam * n.sqrt() * U32 + n * U32 * U32 / (1.0 - U32)).exp_m1()
}

/// ||a - b||_F / ||b||_F.
pub fn frob_rel(a: &[f64], b: &[f64]) -> f64 { let (d, n) = l2_diff(a, b); d / n.max(1e-300) }

/// Largest [`row_gap`] over the rows of 256 logits.
pub fn max_row_gap(a: &[f64], b: &[f64]) -> f64 {
    a.chunks(256).zip(b.chunks(256)).map(|(x, y)| row_gap(x, y)).fold(0.0, f64::max)
}

// ════════════════════════════════════════════════════════════════════════════
// Planted mistakes (negative controls on the real model, both sides alike)
// ════════════════════════════════════════════════════════════════════════════

/// A deliberate mistake: tensors to change (computed from their current values),
/// or a different norm epsilon.
#[derive(Clone, Debug)]
pub enum Mistake {
    /// Rows 0 and 1 of the K projection of block `b` exchanged.
    SwapK(usize),
    /// Head 0 of block `b` contributes nothing (its columns of the output projection are 0).
    MaskHead(usize),
    /// The MLP of block `b` contributes nothing (down projection 0).
    SkipMlp(usize),
    /// The liquid branch of block `b` contributes nothing (its gain is 0).
    DropLiquid(usize),
    /// Queries of block `b` rotated one position ahead (q at t+1, keys at t).
    QPlusOne(usize),
    /// Every RMSNorm epsilon replaced.
    Eps(f64),
}

impl Mistake {
    /// The battery for a configuration: first / middle / last blocks.
    pub fn battery(c: &Cfg) -> Vec<Mistake> {
        let (mid, last) = (c.layers / 2, c.layers - 1);
        let mut v = vec![Mistake::SwapK(1.min(last)), Mistake::MaskHead(0), Mistake::MaskHead(mid), Mistake::MaskHead(last), Mistake::SkipMlp(mid)];
        if c.is_par(mid) { v.push(Mistake::DropLiquid(mid)); }
        v.push(Mistake::QPlusOne(0));
        v.push(Mistake::Eps(1e-5));
        v
    }

    pub fn name(&self) -> String {
        match self {
            Mistake::SwapK(b) => format!("K rows 0/1 swapped, block {b}"),
            Mistake::MaskHead(b) => format!("head 0 masked, block {b}"),
            Mistake::SkipMlp(b) => format!("MLP skipped, block {b}"),
            Mistake::DropLiquid(b) => format!("liquid branch dropped, block {b}"),
            Mistake::QPlusOne(b) => format!("position +1 on q only, block {b}"),
            Mistake::Eps(e) => format!("norm eps 1e-6 -> {e:e}"),
        }
    }

    /// Names of the tensors this mistake changes.
    pub fn tensors(&self) -> Vec<String> {
        let l = |b: &usize, s: &str| format!("brasa.layer.{b}.{s}");
        match self {
            Mistake::SwapK(b) => vec![l(b, "attn.k_proj.weight")],
            Mistake::MaskHead(b) => vec![l(b, "attn.out_proj.weight")],
            Mistake::SkipMlp(b) => vec![l(b, "mlp.down_proj.weight")],
            Mistake::DropLiquid(b) => vec![l(b, "parallel.gain_liquid")],
            Mistake::QPlusOne(b) => vec![l(b, "attn.q_proj.weight")],
            Mistake::Eps(_) => vec![],
        }
    }

    /// The changed values of tensor `name` (one of [`tensors`](Self::tensors)) from its current values.
    pub fn apply(&self, c: &Cfg, w: &[f64]) -> Vec<f64> {
        let (d, dh) = (c.d, c.dh());
        let mut v = w.to_vec();
        match self {
            Mistake::SwapK(_) => { let (a, b) = v.split_at_mut(d); a.swap_with_slice(&mut b[..d]); }
            Mistake::MaskHead(_) => { let k = c.heads * dh; for r in 0..d { for j in 0..dh { v[r * k + j] = 0.0; } } }
            Mistake::SkipMlp(_) | Mistake::DropLiquid(_) => v.iter_mut().for_each(|x| *x = 0.0),
            Mistake::QPlusOne(_) => {
                let half = dh / 2;
                for h in 0..c.heads {
                    for i in 0..half {
                        let th = ROPE_BASE.powf(-2.0 * i as f64 / dh as f64);
                        let (s, co) = th.sin_cos();
                        let (a, b) = (h * dh + i, h * dh + i + half);
                        for k in 0..d {
                            let (u, x) = (w[a * d + k], w[b * d + k]);
                            v[a * d + k] = u * co - x * s;
                            v[b * d + k] = u * s + x * co;
                        }
                    }
                }
            }
            Mistake::Eps(_) => {}
        }
        // The engine stores f32: both sides use the same f32 values.
        v.iter().map(|x| *x as f32 as f64).collect()
    }

    /// The oracle model with this mistake planted.
    pub fn plant(&self, m: &Model) -> Model {
        let mut cfg = m.cfg.clone();
        if let Mistake::Eps(e) = self { cfg.eps = *e; }
        let over = self.tensors().into_iter().map(|n| { let v = self.apply(&m.cfg, &m.w.get(&n)); (n, v) }).collect();
        Model { cfg, w: Source::Over(Box::new(m.w.clone()), over) }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Hand-computed anchor (docs/BRASA-ORACLE.md section 2.5: every number worked out by hand)
// ════════════════════════════════════════════════════════════════════════════

/// Input of the anchor: "ab".
pub const ANCHOR_BYTES: &[u8] = b"ab";

/// Logits of the anchor that are not 0: (position, byte, value), from the hand
/// computation in docs/BRASA-ORACLE.md section 2.5 (independent of both implementations).
pub const ANCHOR_LOGITS: [(usize, usize, f64); 3] = [(0, 97, 2.828427037414605), (1, 97, 0.031443161666100825), (1, 98, 2.828252255759119)];

/// The anchor model: d 8, one block, one head of 8, no position table. Byte
/// table 0; bit 0 of the byte -> channel 1, bit 1 -> channel 5 ('a' = e1, 'b' = e5);
/// conv3 tap 0 = identity, other convs and all biases 0; gate = [I | 0 | 0];
/// Q = K = V = out = gate = up = down = I; norms 1; head row 97 = e1, row 98 = e5.
pub fn anchor_model() -> Model {
    let cfg = Cfg { d: 8, layers: 1, heads: 1, kv: 1, ff: 8, t_max: 64, e: 8, pos_table: false, ..Cfg::defaults() };
    let d = 8;
    let mut map = BTreeMap::new();
    for (name, shape) in cfg.params() {
        let n: usize = shape.iter().product();
        let mut v = vec![0.0; n];
        let eye = |v: &mut Vec<f64>, cols: usize| for i in 0..d { v[i * cols + i] = 1.0; };
        match name.as_str() {
            "brasa.embed_proj.weight" => { v[(8 + 0) * d + 1] = 1.0; v[(8 + 1) * d + 5] = 1.0; }
            "brasa.conv3.weight" => for o in 0..d { v[(o * d + o) * 3] = 1.0; },
            "brasa.conv_gate.weight" => eye(&mut v, 3 * d),
            "brasa.head.weight" => { v[97 * d + 1] = 1.0; v[98 * d + 5] = 1.0; }
            n if n.ends_with("ln1.weight") || n.ends_with("ln2.weight") || n.ends_with("norm.weight") => v.iter_mut().for_each(|x| *x = 1.0),
            n if n.contains("attn.") || n.contains("mlp.") => eye(&mut v, d),
            _ => {}
        }
        map.insert(name, (shape, v));
    }
    Model { cfg, w: Source::Mem(map) }
}
