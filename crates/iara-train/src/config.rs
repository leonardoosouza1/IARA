//! Training configuration with hand-written TOML serialization.
//!
//! [`TrainConfig`] captures everything needed to reproduce a training run:
//! model shape, optimizer hyper-parameters, LR schedule, data paths,
//! training knobs, and hardware hints.

use iara_nn::Layout;
use iara_optim::AdamConfig;

use std::fmt;
use std::path::{Path, PathBuf};

// ── Error type ────────────────────────────────────────────────────────────

/// Errors from TOML parsing.
#[derive(Debug)]
pub enum ConfigError {
    /// I/O error reading the file.
    Io(std::io::Error),
    /// A required key was missing.
    MissingKey(String),
    /// A value could not be parsed.
    ParseValue(String),
    /// TOML structure is malformed.
    Malformed(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Io(e) => write!(f, "io error: {e}"),
            ConfigError::MissingKey(k) => write!(f, "missing key: {k}"),
            ConfigError::ParseValue(msg) => write!(f, "parse error: {msg}"),
            ConfigError::Malformed(msg) => write!(f, "malformed TOML: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ConfigError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ConfigError {
    fn from(e: std::io::Error) -> Self {
        ConfigError::Io(e)
    }
}

// ── LR schedule config ───────────────────────────────────────────────────

/// Learning rate schedule parameters (warmup + cosine annealing).
#[derive(Clone, Debug)]
pub struct LrScheduleConfig {
    /// Number of warmup steps (linear ramp from `lr_min` to `lr_max`).
    pub warmup_steps: u64,
    /// Total training steps (warmup + decay).
    pub total_steps: u64,
    /// Peak learning rate (after warmup).
    pub lr_max: f32,
    /// Minimum learning rate (after cosine decay).
    pub lr_min: f32,
}

impl Default for LrScheduleConfig {
    fn default() -> Self {
        Self {
            warmup_steps: 100,
            total_steps: 10_000,
            lr_max: 3e-4,
            lr_min: 1e-5,
        }
    }
}

// ── Data config ──────────────────────────────────────────────────────────

/// On-disk encoding of a token file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenFormat {
    /// Little-endian u32 token ids.
    U32,
    /// Little-endian u16 token ids.
    U16,
    /// Raw bytes: every byte is one token (vocabulary 256).
    Bytes,
}

impl TokenFormat {
    /// Parse `"u32"`, `"u16"` or `"bytes"`.
    pub fn parse(s: &str) -> Result<Self, ConfigError> {
        match s {
            "u32" => Ok(TokenFormat::U32),
            "u16" => Ok(TokenFormat::U16),
            "bytes" => Ok(TokenFormat::Bytes),
            other => Err(ConfigError::ParseValue(format!(
                "format: expected \"u32\", \"u16\" or \"bytes\", got \"{other}\""
            ))),
        }
    }

    /// The TOML spelling of this format.
    pub fn as_str(self) -> &'static str {
        match self {
            TokenFormat::U32 => "u32",
            TokenFormat::U16 => "u16",
            TokenFormat::Bytes => "bytes",
        }
    }
}

/// Data pipeline parameters.
#[derive(Clone, Debug)]
pub struct DataConfig {
    /// Path to the training token file.
    pub dataset_path: PathBuf,
    /// Number of sequences per batch.
    pub batch_size: usize,
    /// Sequence length (tokens per sample).
    pub seq_len: usize,
    /// Encoding of the token files (optional key `format`, default `"u32"`).
    pub format: TokenFormat,
    /// Held-out token file (optional key `val_path`). When absent and
    /// `val_fraction > 0`, the tail of `dataset_path` is held out instead.
    pub val_path: Option<PathBuf>,
    /// Fraction of `dataset_path` held out at its end when `val_path` is not
    /// set (optional key `val_fraction`, default 0 = no held-out set).
    pub val_fraction: f32,
}

// ── Training knobs ───────────────────────────────────────────────────────

/// Training loop parameters.
#[derive(Clone, Debug)]
pub struct TrainingConfig {
    /// Number of full passes over the dataset.
    pub epochs: usize,
    /// Number of micro-batches to accumulate before an optimizer step.
    pub grad_accum_steps: u32,
    /// Maximum gradient L2 norm for clipping.
    pub grad_clip_norm: f32,
    /// Save a checkpoint every N optimizer steps.
    pub checkpoint_every_steps: u64,
    /// Log metrics every N optimizer steps.
    pub log_every_steps: u64,
    /// Seed for weight init and batch sampling (optional key `seed`, default 42).
    pub seed: u64,
    /// Stop after this many optimizer steps; 0 = derive from `epochs`
    /// (optional key `max_steps`, default 0).
    pub max_steps: u64,
    /// Evaluate the held-out loss every N optimizer steps; 0 = only at the
    /// start and the end (optional key `val_every`, default 0).
    pub val_every: u64,
    /// Checkpoint directory (optional key `out_dir`; default
    /// `<dataset dir>/checkpoints`).
    pub out_dir: Option<PathBuf>,
    /// RoPE base frequency (optional key `rope_base`, default 10000).
    pub rope_base: f32,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 1,
            grad_accum_steps: 1,
            grad_clip_norm: 1.0,
            checkpoint_every_steps: 1000,
            log_every_steps: 10,
            seed: 42,
            max_steps: 0,
            val_every: 0,
            out_dir: None,
            rope_base: 10000.0,
        }
    }
}

// ── Hardware config ──────────────────────────────────────────────────────

/// Hardware hints.
#[derive(Clone, Debug)]
pub struct HardwareConfig {
    /// GPU architecture string (e.g. `"gfx1030"`).
    pub gpu_arch: String,
    /// Whether to use bf16 mixed precision (compute in bf16, master in f32).
    pub mixed_precision: bool,
}

impl Default for HardwareConfig {
    fn default() -> Self {
        Self {
            gpu_arch: String::from("gfx1030"),
            mixed_precision: false,
        }
    }
}

// ── Top-level config ─────────────────────────────────────────────────────

/// Complete training configuration.
///
/// Serializable to/from TOML without any external crates.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// Model architecture.
    pub model: Layout,
    /// AdamW optimizer hyper-parameters.
    pub optimizer: AdamConfig,
    /// Learning rate schedule.
    pub lr_schedule: LrScheduleConfig,
    /// Data pipeline.
    pub data: DataConfig,
    /// Training loop knobs.
    pub training: TrainingConfig,
    /// Hardware hints.
    pub hardware: HardwareConfig,
}

// ── TOML serialization ──────────────────────────────────────────────────

impl TrainConfig {
    /// Serialize to a TOML string.
    pub fn to_toml(&self) -> String {
        let mut s = String::with_capacity(1024);

        s.push_str("[model]\n");
        s.push_str(&format!("n_layers = {}\n", self.model.n_layers));
        s.push_str(&format!("d_model = {}\n", self.model.d_model));
        s.push_str(&format!("n_heads = {}\n", self.model.n_heads));
        s.push_str(&format!("n_kv_heads = {}\n", self.model.n_kv_heads));
        s.push_str(&format!("d_ff = {}\n", self.model.d_ff));
        s.push_str(&format!("vocab_size = {}\n", self.model.vocab_size));
        s.push_str(&format!("max_seq_len = {}\n", self.model.max_seq_len));
        s.push('\n');

        s.push_str("[optimizer]\n");
        s.push_str(&format!("lr = {}\n", self.optimizer.lr));
        s.push_str(&format!("beta1 = {}\n", self.optimizer.beta1));
        s.push_str(&format!("beta2 = {}\n", self.optimizer.beta2));
        s.push_str(&format!("eps = {}\n", self.optimizer.eps));
        s.push_str(&format!("weight_decay = {}\n", self.optimizer.weight_decay));
        s.push('\n');

        s.push_str("[lr_schedule]\n");
        s.push_str(&format!("warmup_steps = {}\n", self.lr_schedule.warmup_steps));
        s.push_str(&format!("total_steps = {}\n", self.lr_schedule.total_steps));
        s.push_str(&format!("lr_max = {}\n", self.lr_schedule.lr_max));
        s.push_str(&format!("lr_min = {}\n", self.lr_schedule.lr_min));
        s.push('\n');

        s.push_str("[data]\n");
        s.push_str(&format!(
            "dataset_path = \"{}\"\n",
            self.data.dataset_path.display()
        ));
        s.push_str(&format!("batch_size = {}\n", self.data.batch_size));
        s.push_str(&format!("seq_len = {}\n", self.data.seq_len));
        s.push_str(&format!("format = \"{}\"\n", self.data.format.as_str()));
        if let Some(p) = &self.data.val_path {
            s.push_str(&format!("val_path = \"{}\"\n", p.display()));
        }
        s.push_str(&format!("val_fraction = {:?}\n", self.data.val_fraction));
        s.push('\n');

        s.push_str("[training]\n");
        s.push_str(&format!("epochs = {}\n", self.training.epochs));
        s.push_str(&format!("grad_accum_steps = {}\n", self.training.grad_accum_steps));
        s.push_str(&format!("grad_clip_norm = {}\n", self.training.grad_clip_norm));
        s.push_str(&format!(
            "checkpoint_every_steps = {}\n",
            self.training.checkpoint_every_steps
        ));
        s.push_str(&format!(
            "log_every_steps = {}\n",
            self.training.log_every_steps
        ));
        s.push_str(&format!("seed = {}\n", self.training.seed));
        s.push_str(&format!("max_steps = {}\n", self.training.max_steps));
        s.push_str(&format!("val_every = {}\n", self.training.val_every));
        if let Some(p) = &self.training.out_dir {
            s.push_str(&format!("out_dir = \"{}\"\n", p.display()));
        }
        s.push_str(&format!("rope_base = {:?}\n", self.training.rope_base));
        s.push('\n');

        s.push_str("[hardware]\n");
        s.push_str(&format!("gpu_arch = \"{}\"\n", self.hardware.gpu_arch));
        s.push_str(&format!("mixed_precision = {}\n", self.hardware.mixed_precision));

        s
    }

    /// Parse from a TOML string.
    pub fn from_toml(input: &str) -> Result<Self, ConfigError> {
        let table = parse_toml(input)?;

        let model_t = get_table(&table, "model")?;
        let n_heads = get_usize(model_t, "n_heads")?;
        let model = Layout {
            n_layers: get_usize(model_t, "n_layers")?,
            d_model: get_usize(model_t, "d_model")?,
            n_heads,
            n_kv_heads: match get_usize(model_t, "n_kv_heads") {
                Ok(v) => v,
                Err(_) => n_heads, // default: MHA
            },
            d_ff: get_usize(model_t, "d_ff")?,
            vocab_size: get_usize(model_t, "vocab_size")?,
            max_seq_len: get_usize(model_t, "max_seq_len")?,
        };

        let opt_t = get_table(&table, "optimizer")?;
        let optimizer = AdamConfig {
            lr: get_f32(opt_t, "lr")?,
            beta1: get_f32(opt_t, "beta1")?,
            beta2: get_f32(opt_t, "beta2")?,
            eps: get_f32(opt_t, "eps")?,
            weight_decay: get_f32(opt_t, "weight_decay")?,
        };

        let lr_t = get_table(&table, "lr_schedule")?;
        let lr_schedule = LrScheduleConfig {
            warmup_steps: get_u64(lr_t, "warmup_steps")?,
            total_steps: get_u64(lr_t, "total_steps")?,
            lr_max: get_f32(lr_t, "lr_max")?,
            lr_min: get_f32(lr_t, "lr_min")?,
        };

        let data_t = get_table(&table, "data")?;
        let data = DataConfig {
            dataset_path: PathBuf::from(get_str(data_t, "dataset_path")?),
            batch_size: get_usize(data_t, "batch_size")?,
            seq_len: get_usize(data_t, "seq_len")?,
            format: if has_key(data_t, "format") {
                TokenFormat::parse(get_str(data_t, "format")?)?
            } else {
                TokenFormat::U32
            },
            val_path: if has_key(data_t, "val_path") {
                Some(PathBuf::from(get_str(data_t, "val_path")?))
            } else {
                None
            },
            val_fraction: if has_key(data_t, "val_fraction") { get_f32(data_t, "val_fraction")? } else { 0.0 },
        };
        if !(0.0..1.0).contains(&data.val_fraction) {
            return Err(ConfigError::ParseValue(format!(
                "val_fraction: expected a value in [0, 1), got {}", data.val_fraction
            )));
        }

        let tr_t = get_table(&table, "training")?;
        let defaults = TrainingConfig::default();
        let training = TrainingConfig {
            epochs: get_usize(tr_t, "epochs")?,
            grad_accum_steps: get_u64(tr_t, "grad_accum_steps")? as u32,
            grad_clip_norm: get_f32(tr_t, "grad_clip_norm")?,
            checkpoint_every_steps: get_u64(tr_t, "checkpoint_every_steps")?,
            log_every_steps: get_u64(tr_t, "log_every_steps")?,
            seed: if has_key(tr_t, "seed") { get_u64(tr_t, "seed")? } else { defaults.seed },
            max_steps: if has_key(tr_t, "max_steps") { get_u64(tr_t, "max_steps")? } else { defaults.max_steps },
            val_every: if has_key(tr_t, "val_every") { get_u64(tr_t, "val_every")? } else { defaults.val_every },
            out_dir: if has_key(tr_t, "out_dir") {
                Some(PathBuf::from(get_str(tr_t, "out_dir")?))
            } else {
                None
            },
            rope_base: if has_key(tr_t, "rope_base") { get_f32(tr_t, "rope_base")? } else { defaults.rope_base },
        };

        let hw_t = get_table(&table, "hardware")?;
        let hardware = HardwareConfig {
            gpu_arch: get_str(hw_t, "gpu_arch")?.to_string(),
            mixed_precision: get_bool(hw_t, "mixed_precision")?,
        };

        Ok(Self {
            model,
            optimizer,
            lr_schedule,
            data,
            training,
            hardware,
        })
    }

    /// Load from a TOML file.
    pub fn from_file(path: &Path) -> Result<Self, ConfigError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_toml(&content)
    }

    /// Save to a TOML file.
    pub fn to_file(&self, path: &Path) -> Result<(), ConfigError> {
        std::fs::write(path, self.to_toml())?;
        Ok(())
    }
}

// ── Minimal TOML parser ─────────────────────────────────────────────────
//
// Supports flat tables `[section]` with key = value pairs.
// Values: strings ("..."), integers, floats, booleans (true/false).
// No nested tables, arrays, or inline tables — not needed here.

/// A parsed TOML value.
#[derive(Debug, Clone)]
enum TomlValue {
    String(String),
    Integer(i64),
    Float(f64),
    Bool(bool),
    Table(Vec<(String, TomlValue)>),
}

/// Parse a TOML string into a top-level table (list of sections).
fn parse_toml(input: &str) -> Result<Vec<(String, TomlValue)>, ConfigError> {
    let mut top: Vec<(String, TomlValue)> = Vec::new();
    let mut current_section: Option<String> = None;
    let mut current_kvs: Vec<(String, TomlValue)> = Vec::new();

    for (line_no, raw_line) in input.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }

        // Section header: [name]
        if line.starts_with('[') && line.ends_with(']') {
            // Flush previous section.
            if let Some(name) = current_section.take() {
                top.push((name, TomlValue::Table(std::mem::take(&mut current_kvs))));
            }
            let name = line[1..line.len() - 1].trim().to_string();
            if name.is_empty() {
                return Err(ConfigError::Malformed(format!(
                    "line {}: empty section name",
                    line_no + 1
                )));
            }
            current_section = Some(name);
            continue;
        }

        // Key = value pair.
        let eq_pos = line.find('=').ok_or_else(|| {
            ConfigError::Malformed(format!(
                "line {}: expected key = value, got: {line}",
                line_no + 1
            ))
        })?;
        let key = line[..eq_pos].trim().to_string();
        let val_str = line[eq_pos + 1..].trim();

        let value = parse_value(val_str).map_err(|msg| {
            ConfigError::ParseValue(format!("line {}: key '{key}': {msg}", line_no + 1))
        })?;

        current_kvs.push((key, value));
    }

    // Flush final section.
    if let Some(name) = current_section {
        top.push((name, TomlValue::Table(current_kvs)));
    } else if !current_kvs.is_empty() {
        // Keys outside any section go into a virtual root table.
        for kv in current_kvs {
            top.push(kv);
        }
    }

    Ok(top)
}

/// Parse a single TOML value from a string.
fn parse_value(s: &str) -> Result<TomlValue, String> {
    // Boolean.
    if s == "true" {
        return Ok(TomlValue::Bool(true));
    }
    if s == "false" {
        return Ok(TomlValue::Bool(false));
    }

    // Quoted string.
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        let inner = &s[1..s.len() - 1];
        // Simple unescaping: only \", \\, \n, \t.
        let mut result = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('"') => result.push('"'),
                    Some('\\') => result.push('\\'),
                    Some('n') => result.push('\n'),
                    Some('t') => result.push('\t'),
                    Some(other) => {
                        result.push('\\');
                        result.push(other);
                    }
                    None => result.push('\\'),
                }
            } else {
                result.push(c);
            }
        }
        return Ok(TomlValue::String(result));
    }

    // Try integer (must not contain a dot or 'e'/'E' unless it's a float).
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        if let Ok(v) = s.parse::<i64>() {
            return Ok(TomlValue::Integer(v));
        }
    }

    // Try float.
    if let Ok(v) = s.parse::<f64>() {
        return Ok(TomlValue::Float(v));
    }

    Err(format!("cannot parse value: {s}"))
}

// ── Accessor helpers ────────────────────────────────────────────────────

fn get_table<'a>(
    top: &'a [(String, TomlValue)],
    name: &str,
) -> Result<&'a [(String, TomlValue)], ConfigError> {
    for (k, v) in top {
        if k == name {
            if let TomlValue::Table(entries) = v {
                return Ok(entries);
            }
        }
    }
    Err(ConfigError::MissingKey(format!("[{name}]")))
}

fn find_value<'a>(table: &'a [(String, TomlValue)], key: &str) -> Result<&'a TomlValue, ConfigError> {
    for (k, v) in table {
        if k == key {
            return Ok(v);
        }
    }
    Err(ConfigError::MissingKey(key.to_string()))
}

fn has_key(table: &[(String, TomlValue)], key: &str) -> bool {
    table.iter().any(|(k, _)| k == key)
}

fn get_usize(table: &[(String, TomlValue)], key: &str) -> Result<usize, ConfigError> {
    match find_value(table, key)? {
        TomlValue::Integer(v) => {
            if *v < 0 {
                Err(ConfigError::ParseValue(format!(
                    "{key}: expected non-negative integer, got {v}"
                )))
            } else {
                Ok(*v as usize)
            }
        }
        other => Err(ConfigError::ParseValue(format!(
            "{key}: expected integer, got {other:?}"
        ))),
    }
}

fn get_u64(table: &[(String, TomlValue)], key: &str) -> Result<u64, ConfigError> {
    match find_value(table, key)? {
        TomlValue::Integer(v) => {
            if *v < 0 {
                Err(ConfigError::ParseValue(format!(
                    "{key}: expected non-negative integer, got {v}"
                )))
            } else {
                Ok(*v as u64)
            }
        }
        other => Err(ConfigError::ParseValue(format!(
            "{key}: expected integer, got {other:?}"
        ))),
    }
}

fn get_f32(table: &[(String, TomlValue)], key: &str) -> Result<f32, ConfigError> {
    match find_value(table, key)? {
        TomlValue::Float(v) => Ok(*v as f32),
        TomlValue::Integer(v) => Ok(*v as f32),
        other => Err(ConfigError::ParseValue(format!(
            "{key}: expected float, got {other:?}"
        ))),
    }
}

fn get_str<'a>(table: &'a [(String, TomlValue)], key: &str) -> Result<&'a str, ConfigError> {
    match find_value(table, key)? {
        TomlValue::String(s) => Ok(s.as_str()),
        other => Err(ConfigError::ParseValue(format!(
            "{key}: expected string, got {other:?}"
        ))),
    }
}

fn get_bool(table: &[(String, TomlValue)], key: &str) -> Result<bool, ConfigError> {
    match find_value(table, key)? {
        TomlValue::Bool(v) => Ok(*v),
        other => Err(ConfigError::ParseValue(format!(
            "{key}: expected bool, got {other:?}"
        ))),
    }
}

// ── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> TrainConfig {
        TrainConfig {
            model: Layout {
                n_layers: 6,
                d_model: 384,
                n_heads: 6,
                n_kv_heads: 6,
                d_ff: 1536,
                vocab_size: 256,
                max_seq_len: 512,
            },
            optimizer: AdamConfig {
                lr: 3e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
            },
            lr_schedule: LrScheduleConfig {
                warmup_steps: 100,
                total_steps: 10_000,
                lr_max: 3e-4,
                lr_min: 1e-5,
            },
            data: DataConfig {
                dataset_path: PathBuf::from("data/train.bin"),
                batch_size: 16,
                seq_len: 512,
                format: TokenFormat::Bytes,
                val_path: Some(PathBuf::from("data/val.bin")),
                val_fraction: 0.0,
            },
            training: TrainingConfig {
                epochs: 3,
                grad_accum_steps: 4,
                grad_clip_norm: 1.0,
                checkpoint_every_steps: 500,
                log_every_steps: 10,
                seed: 7,
                max_steps: 300,
                val_every: 25,
                out_dir: Some(PathBuf::from("runs/x")),
                rope_base: 1000000.0,
            },
            hardware: HardwareConfig {
                gpu_arch: String::from("gfx1030"),
                mixed_precision: true,
            },
        }
    }

    #[test]
    fn the_example_file_is_valid() {
        let c = TrainConfig::from_toml(include_str!("../../../examples/train_byte_model.toml")).unwrap();
        assert_eq!((c.model.vocab_size, c.data.format), (256, TokenFormat::Bytes));
    }

    #[test]
    fn toml_roundtrip() {
        let cfg = sample_config();
        let toml = cfg.to_toml();
        let parsed = TrainConfig::from_toml(&toml).unwrap();

        assert_eq!(parsed.model.n_layers, 6);
        assert_eq!(parsed.model.d_model, 384);
        assert_eq!(parsed.model.n_heads, 6);
        assert_eq!(parsed.model.d_ff, 1536);
        assert_eq!(parsed.model.vocab_size, 256);
        assert_eq!(parsed.model.max_seq_len, 512);

        assert!((parsed.optimizer.lr - 3e-4).abs() < 1e-7);
        assert!((parsed.optimizer.beta1 - 0.9).abs() < 1e-7);
        assert!((parsed.optimizer.beta2 - 0.999).abs() < 1e-7);
        assert!((parsed.optimizer.weight_decay - 0.01).abs() < 1e-7);

        assert_eq!(parsed.lr_schedule.warmup_steps, 100);
        assert_eq!(parsed.lr_schedule.total_steps, 10_000);

        assert_eq!(parsed.data.batch_size, 16);
        assert_eq!(parsed.data.seq_len, 512);
        assert_eq!(
            parsed.data.dataset_path,
            PathBuf::from("data/train.bin")
        );

        assert_eq!(parsed.training.epochs, 3);
        assert_eq!(parsed.training.grad_accum_steps, 4);
        assert_eq!(parsed.training.checkpoint_every_steps, 500);

        assert_eq!(parsed.hardware.gpu_arch, "gfx1030");
        assert!(parsed.hardware.mixed_precision);
        assert_eq!(parsed.data.format, TokenFormat::Bytes);
        assert_eq!(parsed.data.val_path, Some(PathBuf::from("data/val.bin")));
        assert_eq!(parsed.training.seed, 7);
        assert_eq!(parsed.training.max_steps, 300);
        assert_eq!(parsed.training.val_every, 25);
        assert_eq!(parsed.training.out_dir, Some(PathBuf::from("runs/x")));
        assert_eq!(parsed.training.rope_base, 1000000.0);
    }

    #[test]
    fn toml_file_roundtrip() {
        let dir = crate::test_scratch().join("iara_train_config_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test_config.toml");

        let cfg = sample_config();
        cfg.to_file(&path).unwrap();
        let loaded = TrainConfig::from_file(&path).unwrap();

        assert_eq!(loaded.model.n_layers, cfg.model.n_layers);
        assert_eq!(loaded.training.epochs, cfg.training.epochs);

        std::fs::remove_file(&path).ok();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn toml_comments_and_blank_lines() {
        let toml = r#"
# A training config with comments

[model]
n_layers = 2  # small model
d_model = 128
n_heads = 2
d_ff = 512
vocab_size = 256
max_seq_len = 128

[optimizer]
lr = 0.001
beta1 = 0.9
beta2 = 0.999
eps = 0.00000001
weight_decay = 0.01

[lr_schedule]
warmup_steps = 10
total_steps = 100
lr_max = 0.001
lr_min = 0.0001

[data]
dataset_path = "data/test.bin"
batch_size = 4
seq_len = 64

[training]
epochs = 1
grad_accum_steps = 1
grad_clip_norm = 1.0
checkpoint_every_steps = 50
log_every_steps = 5

[hardware]
gpu_arch = "gfx1030"
mixed_precision = false
"#;
        let cfg = TrainConfig::from_toml(toml).unwrap();
        assert_eq!(cfg.model.n_layers, 2);
        assert_eq!(cfg.model.d_model, 128);
        assert!(!cfg.hardware.mixed_precision);
        // Optional keys absent: defaults.
        assert_eq!(cfg.data.format, TokenFormat::U32);
        assert_eq!(cfg.data.val_path, None);
        assert_eq!(cfg.data.val_fraction, 0.0);
        assert_eq!(cfg.training.seed, 42);
        assert_eq!(cfg.training.max_steps, 0);
        assert_eq!(cfg.training.out_dir, None);
        assert_eq!(cfg.training.rope_base, 10000.0);
    }

    #[test]
    fn toml_missing_section_errors() {
        let toml = "[model]\nn_layers = 2\n";
        let result = TrainConfig::from_toml(toml);
        assert!(result.is_err());
    }

    #[test]
    fn toml_parse_value_types() {
        assert!(matches!(parse_value("42"), Ok(TomlValue::Integer(42))));
        assert!(matches!(parse_value("-7"), Ok(TomlValue::Integer(-7))));
        assert!(matches!(parse_value("3.14"), Ok(TomlValue::Float(_))));
        assert!(matches!(parse_value("1e-3"), Ok(TomlValue::Float(_))));
        assert!(matches!(parse_value("true"), Ok(TomlValue::Bool(true))));
        assert!(matches!(parse_value("false"), Ok(TomlValue::Bool(false))));
        assert!(matches!(
            parse_value("\"hello\""),
            Ok(TomlValue::String(_))
        ));
    }

    #[test]
    fn toml_string_escapes() {
        let val = parse_value(r#""path\\to\\file""#).unwrap();
        if let TomlValue::String(s) = val {
            assert_eq!(s, "path\\to\\file");
        } else {
            panic!("expected string");
        }
    }
}
