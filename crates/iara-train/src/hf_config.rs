//! HuggingFace `config.json` parser.
//!
//! Reads the architecture metadata that every HuggingFace model ships
//! (hidden_size, num_layers, vocab_size, ...) and exposes it as
//! [`HfModelConfig`]. No external JSON crate — the parser is a small
//! recursive-descent automaton modeled after `iara-ckpt`'s safetensors
//! header parser.

use crate::trainer::TrainError;

// ── Public config struct ──────────────────────────────────────────────────

/// Architecture parameters extracted from a HuggingFace `config.json`.
///
/// Covers the Qwen2 / Llama / Mistral family. Fields that are absent
/// in the JSON fall back to sensible defaults (e.g. `rope_theta` = 10 000).
#[derive(Clone, Debug)]
pub struct HfModelConfig {
    /// Model family identifier (e.g. `"qwen2"`, `"llama"`, `"mistral"`).
    pub model_type: String,
    /// Hidden / embedding dimension (`d_model`).
    pub hidden_size: usize,
    /// MLP intermediate dimension (`d_ff`).
    pub intermediate_size: usize,
    /// Number of transformer layers.
    pub num_hidden_layers: usize,
    /// Number of attention heads (query heads).
    pub num_attention_heads: usize,
    /// Number of key-value heads (for GQA; equals `num_attention_heads`
    /// when the model uses standard MHA).
    pub num_key_value_heads: usize,
    /// Maximum sequence length the model was trained with.
    pub max_position_embeddings: usize,
    /// Epsilon for RMSNorm.
    pub rms_norm_eps: f64,
    /// Base frequency for RoPE position encoding.
    pub rope_theta: f64,
    /// Size of the token vocabulary.
    pub vocab_size: usize,
    /// Whether embed_tokens and lm_head share the same weight tensor.
    pub tie_word_embeddings: bool,
}

impl HfModelConfig {
    /// Parse a `config.json` file from disk.
    pub fn from_file(path: &str) -> Result<Self, TrainError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| TrainError::Config(format!("cannot read {path}: {e}")))?;
        Self::from_str(&text)
    }

    /// Parse a `config.json` from an in-memory string.
    pub fn from_str(json: &str) -> Result<Self, TrainError> {
        let fields = parse_json_object(json)?;

        let model_type = get_str(&fields, "model_type")
            .unwrap_or_else(|| "unknown".to_string());
        let hidden_size = require_usize(&fields, "hidden_size")?;
        let intermediate_size = require_usize(&fields, "intermediate_size")?;
        let num_hidden_layers = require_usize(&fields, "num_hidden_layers")?;
        let num_attention_heads = require_usize(&fields, "num_attention_heads")?;
        let num_key_value_heads = get_usize(&fields, "num_key_value_heads")
            .unwrap_or(num_attention_heads);
        let max_position_embeddings = get_usize(&fields, "max_position_embeddings")
            .unwrap_or(2048);
        let rms_norm_eps = get_f64(&fields, "rms_norm_eps").unwrap_or(1e-6);
        let rope_theta = get_f64(&fields, "rope_theta").unwrap_or(10_000.0);
        let vocab_size = require_usize(&fields, "vocab_size")?;
        let tie_word_embeddings = get_bool(&fields, "tie_word_embeddings")
            .unwrap_or(false);

        Ok(Self {
            model_type,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            vocab_size,
            tie_word_embeddings,
        })
    }

    /// Per-head dimension: `hidden_size / num_attention_heads`.
    pub fn d_head(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Approximate total parameter count (embedding + layers + head).
    ///
    /// Assumes SwiGLU MLP (gate + up + down projections) and GQA attention.
    /// Does not count bias terms (Qwen2/Llama style has none).
    pub fn approx_params(&self) -> usize {
        let d = self.hidden_size;
        let d_ff = self.intermediate_size;
        let d_kv = self.d_head() * self.num_key_value_heads;
        let v = self.vocab_size;

        // Embedding.
        let embed = v * d;

        // Per-layer: Q + K + V + O + gate + up + down + 2 norms.
        let per_layer = d * d          // Q
            + d * d_kv                 // K
            + d * d_kv                 // V
            + d * d                    // O
            + d * d_ff                 // gate
            + d * d_ff                 // up
            + d_ff * d                 // down
            + d                        // norm1
            + d;                       // norm2

        // Head.
        let head = d                   // final norm
            + if self.tie_word_embeddings { 0 } else { v * d }; // lm_head

        embed + self.num_hidden_layers * per_layer + head
    }
}

// ── Minimal JSON parser ───────────────────────────────────────────────────
//
// Recursive-descent, same style as iara-ckpt's safetensors header parser.
// Handles: objects, arrays, strings, numbers (int + float + scientific),
// booleans, null. No external crate.

#[derive(Debug)]
enum JVal {
    #[allow(dead_code)]
    Obj(Vec<(String, JVal)>),
    #[allow(dead_code)]
    Arr(Vec<JVal>),
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    #[allow(dead_code)]
    Null,
}

struct JParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn eat(&mut self, expected: u8) -> Result<(), TrainError> {
        self.skip_ws();
        match self.peek() {
            Some(c) if c == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(c) => Err(TrainError::Config(format!(
                "json: expected '{}', got '{}' at byte {}",
                expected as char, c as char, self.pos
            ))),
            None => Err(TrainError::Config(format!(
                "json: expected '{}', got EOF at byte {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String, TrainError> {
        self.skip_ws();
        self.eat(b'"')?;
        let mut s = String::new();
        loop {
            if self.pos >= self.src.len() {
                return Err(TrainError::Config("json: unterminated string".into()));
            }
            let c = self.src[self.pos];
            self.pos += 1;
            match c {
                b'"' => return Ok(s),
                b'\\' => {
                    if self.pos >= self.src.len() {
                        return Err(TrainError::Config("json: unterminated escape".into()));
                    }
                    let esc = self.src[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'b' => s.push('\u{08}'),
                        b'f' => s.push('\u{0c}'),
                        b'u' => {
                            if self.pos + 4 > self.src.len() {
                                return Err(TrainError::Config(
                                    "json: incomplete \\u escape".into(),
                                ));
                            }
                            let hex =
                                std::str::from_utf8(&self.src[self.pos..self.pos + 4])
                                    .map_err(|_| {
                                        TrainError::Config("json: invalid \\u hex".into())
                                    })?;
                            let cp = u32::from_str_radix(hex, 16).map_err(|_| {
                                TrainError::Config("json: invalid \\u hex digits".into())
                            })?;
                            if let Some(ch) = char::from_u32(cp) {
                                s.push(ch);
                            }
                            self.pos += 4;
                        }
                        _ => {
                            s.push('\\');
                            s.push(esc as char);
                        }
                    }
                }
                _ => s.push(c as char),
            }
        }
    }

    /// Parse a JSON number. Returns `Int` for pure integers,
    /// `Float` for anything with a decimal point or exponent.
    fn parse_number(&mut self) -> Result<JVal, TrainError> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let mut is_float = false;
        // Fractional part.
        if self.pos < self.src.len() && self.src[self.pos] == b'.' {
            is_float = true;
            self.pos += 1;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        // Exponent.
        if self.pos < self.src.len()
            && (self.src[self.pos] == b'e' || self.src[self.pos] == b'E')
        {
            is_float = true;
            self.pos += 1;
            if self.pos < self.src.len()
                && (self.src[self.pos] == b'+' || self.src[self.pos] == b'-')
            {
                self.pos += 1;
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| TrainError::Config("json: invalid number bytes".into()))?;
        if is_float {
            let f: f64 = s
                .parse()
                .map_err(|_| TrainError::Config(format!("json: invalid float: {s}")))?;
            Ok(JVal::Float(f))
        } else {
            let n: i64 = s
                .parse()
                .map_err(|_| TrainError::Config(format!("json: invalid integer: {s}")))?;
            Ok(JVal::Int(n))
        }
    }

    fn parse_value(&mut self) -> Result<JVal, TrainError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object().map(JVal::Obj),
            Some(b'[') => self.parse_array().map(JVal::Arr),
            Some(b'"') => self.parse_string().map(JVal::Str),
            Some(b't') => {
                if self.src[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JVal::Bool(true))
                } else {
                    Err(TrainError::Config(format!(
                        "json: unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(b'f') => {
                if self.src[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JVal::Bool(false))
                } else {
                    Err(TrainError::Config(format!(
                        "json: unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(b'n') => {
                if self.src[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JVal::Null)
                } else {
                    Err(TrainError::Config(format!(
                        "json: unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_number(),
            Some(c) => Err(TrainError::Config(format!(
                "json: unexpected '{}' at byte {}",
                c as char, self.pos
            ))),
            None => Err(TrainError::Config("json: unexpected EOF".into())),
        }
    }

    fn parse_object(&mut self) -> Result<Vec<(String, JVal)>, TrainError> {
        self.eat(b'{')?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(entries);
        }
        loop {
            let key = self.parse_string()?;
            self.skip_ws();
            self.eat(b':')?;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Ok(entries);
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(entries);
                }
                _ => {
                    return Err(TrainError::Config(format!(
                        "json: expected ',' or '}}' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<Vec<JVal>, TrainError> {
        self.eat(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Ok(items);
                    }
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => {
                    return Err(TrainError::Config(format!(
                        "json: expected ',' or ']' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────

/// Parse the top-level JSON object from a `config.json` string.
fn parse_json_object(json: &str) -> Result<Vec<(String, JVal)>, TrainError> {
    let mut parser = JParser::new(json);
    parser.parse_object()
}

/// Look up a string field.
fn get_str(fields: &[(String, JVal)], key: &str) -> Option<String> {
    for (k, v) in fields {
        if k == key {
            if let JVal::Str(s) = v {
                return Some(s.clone());
            }
        }
    }
    None
}

/// Look up an unsigned integer field.
fn get_usize(fields: &[(String, JVal)], key: &str) -> Option<usize> {
    for (k, v) in fields {
        if k == key {
            match v {
                JVal::Int(n) if *n >= 0 => return Some(*n as usize),
                JVal::Float(f) if *f >= 0.0 => return Some(*f as usize),
                _ => {}
            }
        }
    }
    None
}

/// Look up a required unsigned integer field.
fn require_usize(fields: &[(String, JVal)], key: &str) -> Result<usize, TrainError> {
    get_usize(fields, key)
        .ok_or_else(|| TrainError::Config(format!("config.json: missing or invalid '{key}'")))
}

/// Look up a float field.
fn get_f64(fields: &[(String, JVal)], key: &str) -> Option<f64> {
    for (k, v) in fields {
        if k == key {
            match v {
                JVal::Float(f) => return Some(*f),
                JVal::Int(n) => return Some(*n as f64),
                _ => {}
            }
        }
    }
    None
}

/// Look up a boolean field.
fn get_bool(fields: &[(String, JVal)], key: &str) -> Option<bool> {
    for (k, v) in fields {
        if k == key {
            if let JVal::Bool(b) = v {
                return Some(*b);
            }
        }
    }
    None
}

// ── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN_CONFIG: &str = r#"{
        "hidden_size": 2048,
        "intermediate_size": 5504,
        "max_position_embeddings": 32768,
        "num_attention_heads": 16,
        "num_hidden_layers": 24,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "torch_dtype": "bfloat16",
        "vocab_size": 151936,
        "model_type": "qwen2",
        "tie_word_embeddings": false
    }"#;

    #[test]
    fn parse_qwen_config_all_fields() {
        let cfg = HfModelConfig::from_str(QWEN_CONFIG).unwrap();
        assert_eq!(cfg.model_type, "qwen2");
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.intermediate_size, 5504);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 4);
        assert_eq!(cfg.max_position_embeddings, 32768);
        assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert!((cfg.rope_theta - 1_000_000.0).abs() < 1.0);
        assert_eq!(cfg.vocab_size, 151936);
        assert!(!cfg.tie_word_embeddings);
    }

    #[test]
    fn d_head_calculation() {
        let cfg = HfModelConfig::from_str(QWEN_CONFIG).unwrap();
        // 2048 / 16 = 128
        assert_eq!(cfg.d_head(), 128);
    }

    #[test]
    fn model_type_detection_llama() {
        let json = r#"{
            "model_type": "llama",
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "vocab_size": 32000
        }"#;
        let cfg = HfModelConfig::from_str(json).unwrap();
        assert_eq!(cfg.model_type, "llama");
        assert_eq!(cfg.hidden_size, 4096);
        // num_key_value_heads defaults to num_attention_heads (MHA).
        assert_eq!(cfg.num_key_value_heads, 32);
    }

    #[test]
    fn model_type_detection_mistral() {
        let json = r#"{
            "model_type": "mistral",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 32000
        }"#;
        let cfg = HfModelConfig::from_str(json).unwrap();
        assert_eq!(cfg.model_type, "mistral");
        assert_eq!(cfg.num_key_value_heads, 8);
    }

    #[test]
    fn defaults_for_optional_fields() {
        let json = r#"{
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "vocab_size": 256
        }"#;
        let cfg = HfModelConfig::from_str(json).unwrap();
        assert_eq!(cfg.model_type, "unknown");
        assert_eq!(cfg.num_key_value_heads, 8); // defaults to n_heads
        assert_eq!(cfg.max_position_embeddings, 2048);
        assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert!((cfg.rope_theta - 10_000.0).abs() < 1.0);
        assert!(!cfg.tie_word_embeddings);
    }

    #[test]
    fn missing_required_field_errors() {
        // Missing hidden_size.
        let json = r#"{
            "intermediate_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "vocab_size": 256
        }"#;
        let result = HfModelConfig::from_str(json);
        assert!(result.is_err());
        let msg = format!("{}", result.unwrap_err());
        assert!(msg.contains("hidden_size"), "error should mention the field: {msg}");
    }

    #[test]
    fn summary_contains_key_info() {
        let cfg = HfModelConfig::from_str(QWEN_CONFIG).unwrap();
        let params = cfg.approx_params();
        // Qwen2.5-1.5B: should be in the right ballpark.
        assert!(params > 1_000_000_000, "expected >1B params, got {params}");
        assert!(params < 3_000_000_000, "expected <3B params, got {params}");
    }

    #[test]
    fn tie_word_embeddings_true() {
        let json = r#"{
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "vocab_size": 256,
            "tie_word_embeddings": true
        }"#;
        let cfg = HfModelConfig::from_str(json).unwrap();
        assert!(cfg.tie_word_embeddings);
    }

    #[test]
    fn from_file_nonexistent() {
        let result = HfModelConfig::from_file("/nonexistent/path/config.json");
        assert!(result.is_err());
    }

    #[test]
    fn scientific_notation_parsing() {
        let json = r#"{
            "hidden_size": 2048,
            "intermediate_size": 5504,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-06,
            "rope_theta": 1.0E+06
        }"#;
        let cfg = HfModelConfig::from_str(json).unwrap();
        assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert!((cfg.rope_theta - 1e6).abs() < 1.0);
    }
}
