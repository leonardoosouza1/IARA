//! Tokenizer trait and implementations.
//!
//! Two tokenizers are provided:
//!
//! - [`ByteTokenizer`] — Identity byte tokenizer (token ID == byte value, vocab 256).
//!   Foundation of the IARA byte substrate thesis: every text is UTF-8 bytes, no BPE needed.
//!
//! - [`BpeTokenizer`] — BPE (Byte-Pair Encoding) tokenizer that loads HuggingFace
//!   `tokenizer.json` files. Supports byte-level BPE (GPT-2 / Qwen style) and
//!   character-level BPE with configurable merge rules.

use std::collections::HashMap;
use std::fmt;

/// A tokenizer converts between text and sequences of token IDs.
pub trait Tokenizer {
    /// Encode `text` into a sequence of token IDs.
    fn encode(&self, text: &str) -> Vec<u32>;

    /// Decode a sequence of token IDs back to a string.
    ///
    /// Invalid or unmappable IDs may be replaced with the Unicode
    /// replacement character or skipped, at the implementor's discretion.
    fn decode(&self, ids: &[u32]) -> String;

    /// Vocabulary size (number of distinct token IDs).
    fn vocab_size(&self) -> usize;
}

/// Identity byte tokenizer: token ID == byte value, vocab size == 256.
///
/// Encode produces one token per byte of the UTF-8 representation.
/// Decode interprets each ID (mod 256) as a byte and uses lossy UTF-8
/// conversion, replacing invalid sequences with U+FFFD.
///
/// For subword tokenization with larger vocabularies, see [`BpeTokenizer`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub fn new() -> Self {
        Self
    }
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.as_bytes().iter().map(|&b| b as u32).collect()
    }

    fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().map(|&id| (id & 0xFF) as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn vocab_size(&self) -> usize {
        256
    }
}

// ── Error type ────────────────────────────────────────────────────────────────

/// Error type for data pipeline operations (tokenizer loading, JSON parsing).
#[derive(Debug)]
pub enum DataError {
    /// Underlying I/O error.
    Io(std::io::Error),
    /// JSON parse error in tokenizer file.
    JsonParse(String),
    /// Invalid or unsupported tokenizer configuration.
    InvalidTokenizer(String),
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataError::Io(e) => write!(f, "io error: {e}"),
            DataError::JsonParse(msg) => write!(f, "json parse error: {msg}"),
            DataError::InvalidTokenizer(msg) => write!(f, "invalid tokenizer: {msg}"),
        }
    }
}

impl std::error::Error for DataError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DataError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for DataError {
    fn from(e: std::io::Error) -> Self {
        DataError::Io(e)
    }
}

// ── JSON value (private) ──────────────────────────────────────────────────────
//
// Hand-written recursive-descent parser for HuggingFace tokenizer.json.
// Adapted from the safetensors header parser in iara-ckpt.
// Supports: objects, arrays, strings, integers, booleans, null.

#[derive(Debug)]
enum JVal {
    Obj(Vec<(String, JVal)>),
    Arr(Vec<JVal>),
    Str(String),
    Num(i64),
    Bool(bool),
    #[allow(dead_code)]
    Null,
}

/// Look up a key in a parsed JSON object.
fn jobj_get<'a>(fields: &'a [(String, JVal)], key: &str) -> Option<&'a JVal> {
    fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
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

    fn eat(&mut self, expected: u8) -> Result<(), DataError> {
        self.skip_ws();
        match self.peek() {
            Some(c) if c == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(c) => Err(DataError::JsonParse(format!(
                "expected '{}', got '{}' at byte {}",
                expected as char, c as char, self.pos
            ))),
            None => Err(DataError::JsonParse(format!(
                "expected '{}', got EOF at byte {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String, DataError> {
        self.skip_ws();
        self.eat(b'"')?;
        let mut s = String::new();
        loop {
            if self.pos >= self.src.len() {
                return Err(DataError::JsonParse("unterminated string".into()));
            }
            let c = self.src[self.pos];
            self.pos += 1;
            match c {
                b'"' => return Ok(s),
                b'\\' => {
                    if self.pos >= self.src.len() {
                        return Err(DataError::JsonParse("unterminated escape".into()));
                    }
                    let esc = self.src[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'b' => s.push('\u{08}'),
                        b'f' => s.push('\u{0c}'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.src.len() {
                                return Err(DataError::JsonParse(
                                    "incomplete \\u escape".into(),
                                ));
                            }
                            let hex =
                                std::str::from_utf8(&self.src[self.pos..self.pos + 4])
                                    .map_err(|_| {
                                        DataError::JsonParse("invalid \\u hex".into())
                                    })?;
                            let cp = u32::from_str_radix(hex, 16).map_err(|_| {
                                DataError::JsonParse("invalid \\u hex digits".into())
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
                _ => {
                    // Handle both ASCII and multi-byte UTF-8 sequences.
                    // The src originated from a &str (valid UTF-8), so leading
                    // bytes are always followed by the correct continuation bytes.
                    if c < 0x80 {
                        s.push(c as char);
                    } else {
                        // Determine UTF-8 sequence length from the leading byte.
                        let n_cont = if c >= 0xF0 {
                            3
                        } else if c >= 0xE0 {
                            2
                        } else {
                            1
                        };
                        let start = self.pos - 1; // position of the leading byte
                        let end = start + 1 + n_cont;
                        if end > self.src.len() {
                            return Err(DataError::JsonParse(format!(
                                "truncated UTF-8 sequence at byte {start}"
                            )));
                        }
                        match std::str::from_utf8(&self.src[start..end]) {
                            Ok(ch) => s.push_str(ch),
                            Err(_) => {
                                return Err(DataError::JsonParse(format!(
                                    "invalid UTF-8 at byte {start}"
                                )));
                            }
                        }
                        self.pos = end;
                    }
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<i64, DataError> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        // Skip fractional part (tokenizer.json should not have floats in
        // vocab/merge entries, but handle gracefully).
        let has_frac = self.pos < self.src.len() && self.src[self.pos] == b'.';
        if has_frac {
            self.pos += 1;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        // Skip exponent.
        if self.pos < self.src.len()
            && (self.src[self.pos] == b'e' || self.src[self.pos] == b'E')
        {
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
            .map_err(|_| DataError::JsonParse("invalid number bytes".into()))?;
        if has_frac || s.contains('e') || s.contains('E') {
            let f: f64 = s
                .parse()
                .map_err(|_| DataError::JsonParse(format!("invalid float: {s}")))?;
            Ok(f as i64)
        } else {
            s.parse::<i64>()
                .map_err(|_| DataError::JsonParse(format!("invalid integer: {s}")))
        }
    }

    fn parse_value(&mut self) -> Result<JVal, DataError> {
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
                    Err(DataError::JsonParse(format!(
                        "unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(b'f') => {
                if self.src[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JVal::Bool(false))
                } else {
                    Err(DataError::JsonParse(format!(
                        "unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(b'n') => {
                if self.src[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JVal::Null)
                } else {
                    Err(DataError::JsonParse(format!(
                        "unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_number().map(JVal::Num),
            Some(c) => Err(DataError::JsonParse(format!(
                "unexpected '{}' at byte {}",
                c as char, self.pos
            ))),
            None => Err(DataError::JsonParse("unexpected EOF".into())),
        }
    }

    fn parse_object(&mut self) -> Result<Vec<(String, JVal)>, DataError> {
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
                    // Tolerate trailing comma.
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
                    return Err(DataError::JsonParse(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<Vec<JVal>, DataError> {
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
                    // Tolerate trailing comma.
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
                    return Err(DataError::JsonParse(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

// ── GPT-2 byte-level encoding ─────────────────────────────────────────────────

/// Build the GPT-2 byte-to-unicode character mapping.
///
/// Printable ASCII (0x21..=0x7E) and Latin-1 printable (0xA1..=0xAC, 0xAE..=0xFF)
/// bytes map to themselves as unicode characters. All other bytes (control chars,
/// space, DEL, etc.) map to code points starting at U+0100, preserving a 1:1
/// bijection between all 256 byte values and unique unicode characters.
fn gpt2_bytes_to_unicode() -> [char; 256] {    let mut table = ['\0'; 256];
    let mut offset = 0u32;
    for b in 0u32..256 {
        let is_direct = (0x21..=0x7E).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        if is_direct {
            // SAFETY: these ranges are valid unicode scalar values.
            table[b as usize] = char::from_u32(b).unwrap();
        } else {
            table[b as usize] = char::from_u32(256 + offset).unwrap();
            offset += 1;
        }
    }
    table
}

/// Dependent vowel signs and similar marks: `char::is_alphabetic` accepts them,
/// `\p{L}` does not. Covers Hebrew, Arabic, Devanagari, Bengali, Thai, Lao,
/// Burmese, Khmer and the circled letters, not every script of Unicode.
fn is_alphabetic_mark(c: char) -> bool {
    matches!(c as u32,
        0x345 | 0x5B0..=0x5C7 | 0x610..=0x61A | 0x64B..=0x657 | 0x659..=0x65F | 0x670 | 0x6D6..=0x6DC | 0x6E1..=0x6E4
        | 0x6E7..=0x6E8 | 0x6ED | 0x900..=0x903 | 0x93A..=0x93B | 0x93E..=0x94C | 0x94E..=0x94F | 0x955..=0x957
        | 0x962..=0x963 | 0x981..=0x983 | 0x9BE..=0x9CC | 0x9D7 | 0xE31 | 0xE34..=0xE3A | 0xE4D | 0xEB1
        | 0xEB4..=0xEBB | 0xECD | 0x102B..=0x1038 | 0x103B..=0x103E | 0x17B6..=0x17C8 | 0x24B6..=0x24E9)
}

// ── BPE Tokenizer ─────────────────────────────────────────────────────────────

/// BPE (Byte-Pair Encoding) tokenizer that loads HuggingFace `tokenizer.json` files.
///
/// Supports byte-level BPE (GPT-2 / Qwen style) where each byte is mapped to a
/// unique unicode character before merging, and character-level BPE where each
/// UTF-8 character is an initial token.
///
/// # Loading
///
/// ```ignore
/// let tok = BpeTokenizer::from_file("path/to/tokenizer.json")?;
/// let ids = tok.encode("Hello, world!");
/// let text = tok.decode(&ids);
/// ```
///
/// # Format
///
/// Expects HuggingFace tokenizer.json with:
/// - `model.vocab`: map of token string to token ID
/// - `model.merges`: list of "token1 token2" merge rules (priority order)
/// - `added_tokens`: special tokens (BOS, EOS, PAD, UNK) with IDs and flags
/// - `pre_tokenizer.type`: "ByteLevel" triggers byte-level encoding
#[derive(Debug)]
pub struct BpeTokenizer {
    /// Token strings indexed by ID (for decoding: id -> token string).
    vocab: Vec<String>,
    /// Reverse lookup (for encoding: token string -> id).
    token_to_id: HashMap<String, u32>,
    /// BPE merge rules with priority rank (lower = higher priority = merged first).
    merge_ranks: HashMap<(String, String), usize>,
    /// Beginning-of-sequence token ID.
    bos_id: Option<u32>,
    /// End-of-sequence token ID.
    eos_id: Option<u32>,
    /// Padding token ID.
    pad_id: Option<u32>,
    /// Unknown token ID (fallback for tokens not in vocab).
    unk_id: Option<u32>,
    /// GPT-2 byte-to-unicode char mapping (used for byte-level BPE).
    byte_to_char: [char; 256],
    /// Reverse mapping: GPT-2 unicode char -> byte (used for decoding).
    char_to_byte: HashMap<char, u8>,
    /// Special token strings sorted by descending length (for encode-time splitting).
    special_tokens: Vec<(String, u32)>,
    /// Control tokens (sorted ids): `special: true` added tokens of `tokenizer.json`, ggml
    /// token type 3 in GGUF. User-defined added tokens (`<tool_call>`, `<think>`) are not.
    control: Vec<u32>,
    /// Whether this tokenizer uses byte-level encoding (detected from pre_tokenizer).
    byte_level: bool,
    /// Digits per token of the GPT-4 style pre-tokeniser: 1 for Qwen2, 3 for Llama 3,
    /// 0 when the generic splitter is used (see [`Self::pre_tokenize_gpt4`]).
    digit_group: usize,
    /// Look a whole word up in the vocabulary before applying merges (Llama 3).
    whole_words: bool,
    /// Sequences start with the BOS token.
    add_bos: bool,
}

impl BpeTokenizer {
    /// Load a BPE tokenizer from a HuggingFace `tokenizer.json` file.
    ///
    /// Reads the file, parses the JSON, extracts vocabulary, merge rules,
    /// and special tokens. Detects byte-level encoding from the pre_tokenizer
    /// configuration.
    pub fn from_file(path: &str) -> Result<Self, DataError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_json(&content)
    }

    /// Parse a BPE tokenizer from a JSON string in HuggingFace format.
    ///
    /// This is the workhorse behind [`from_file`](Self::from_file); exposed
    /// internally for testing without file I/O.
    fn from_json(json: &str) -> Result<Self, DataError> {
        let mut parser = JParser::new(json);
        let root = parser.parse_object()?;

        // ── Extract model object ──────────────────────────────────────────
        let model = match jobj_get(&root, "model") {
            Some(JVal::Obj(m)) => m,
            _ => return Err(DataError::InvalidTokenizer("missing 'model' object".into())),
        };

        // ── Extract vocab: string -> id ───────────────────────────────────
        let vocab_obj = match jobj_get(model, "vocab") {
            Some(JVal::Obj(v)) => v,
            _ => return Err(DataError::InvalidTokenizer("missing 'model.vocab'".into())),
        };

        let mut token_to_id = HashMap::with_capacity(vocab_obj.len());
        let mut max_id: u32 = 0;
        for (token_str, val) in vocab_obj {
            let id = match val {
                JVal::Num(n) => *n as u32,
                _ => {
                    return Err(DataError::InvalidTokenizer(format!(
                        "vocab entry '{}' has non-numeric id",
                        token_str
                    )))
                }
            };
            token_to_id.insert(token_str.clone(), id);
            if id > max_id {
                max_id = id;
            }
        }

        // Build id -> token string vector.
        let mut vocab = vec![String::new(); (max_id + 1) as usize];
        for (token_str, &id) in &token_to_id {
            vocab[id as usize] = token_str.clone();
        }

        // ── Extract merges ────────────────────────────────────────────────
        let merges_arr = match jobj_get(model, "merges") {
            Some(JVal::Arr(m)) => m,
            _ => return Err(DataError::InvalidTokenizer("missing 'model.merges'".into())),
        };

        let mut merge_ranks = HashMap::with_capacity(merges_arr.len());
        for (rank, val) in merges_arr.iter().enumerate() {
            let merge_str = match val {
                JVal::Str(s) => s,
                _ => {
                    return Err(DataError::InvalidTokenizer(format!(
                        "merge rule at index {rank} is not a string"
                    )))
                }
            };
            // Split on the first space: "token1 token2".
            // The first token cannot contain spaces in standard BPE vocabularies.
            let (first, second) = merge_str.split_once(' ').ok_or_else(|| {
                DataError::InvalidTokenizer(format!(
                    "merge rule '{}' missing space delimiter",
                    merge_str
                ))
            })?;
            merge_ranks.insert((first.to_string(), second.to_string()), rank);
        }

        // ── Detect byte-level pre-tokenizer ───────────────────────────────
        let byte_level = match jobj_get(&root, "pre_tokenizer") {
            Some(JVal::Obj(pt)) => {
                match jobj_get(pt, "type") {
                    Some(JVal::Str(s)) if s == "ByteLevel" => true,
                    Some(JVal::Str(s)) if s == "Sequence" => {
                        // Qwen-style: Sequence wrapping [Split, ByteLevel]
                        if let Some(JVal::Arr(subs)) = jobj_get(pt, "pretokenizers") {
                            subs.iter().any(|sub| {
                                if let JVal::Obj(o) = sub {
                                    matches!(jobj_get(o, "type"), Some(JVal::Str(t)) if t == "ByteLevel")
                                } else {
                                    false
                                }
                            })
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            }
            _ => false,
        };

        // Qwen2/Qwen3 and Llama 3 ship the same Split regex up to the digit rule.
        let mut digit_group = 0;
        if let Some(JVal::Obj(pt)) = jobj_get(&root, "pre_tokenizer") {
            if let Some(JVal::Arr(subs)) = jobj_get(pt, "pretokenizers") {
                for sub in subs {
                    let JVal::Obj(o) = sub else { continue };
                    let Some(JVal::Obj(p)) = jobj_get(o, "pattern") else { continue };
                    if let Some(JVal::Str(r)) = jobj_get(p, "Regex") {
                        if r.contains(r"|\p{N}|") {
                            digit_group = 1;
                        } else if r.contains(r"|\p{N}{1,3}|") {
                            digit_group = 3;
                        }
                    }
                }
            }
        }

        // ── Extract special tokens from added_tokens ──────────────────────
        let mut bos_id = None;
        let mut eos_id = None;
        let mut pad_id = None;
        let mut unk_id = None;

        let mut special_tokens = Vec::new();
        if let Some(JVal::Arr(added)) = jobj_get(&root, "added_tokens") {
            for item in added {
                if let JVal::Obj(fields) = item {
                    let content = match jobj_get(fields, "content") {
                        Some(JVal::Str(s)) => s.as_str(),
                        _ => continue,
                    };
                    let id = match jobj_get(fields, "id") {
                        Some(JVal::Num(n)) => *n as u32,
                        _ => continue,
                    };
                    let is_special = matches!(jobj_get(fields, "special"), Some(JVal::Bool(true)));

                    if is_special {
                        special_tokens.push((content.to_string(), id));
                        match content {
                            "<s>" | "<|begin_of_text|>" | "<|startoftext|>" | "<bos>" => {
                                bos_id = Some(id);
                            }
                            "</s>" | "<|end_of_text|>" | "<|endoftext|>" | "<eos>" => {
                                eos_id = Some(id);
                            }
                            "<pad>" | "<|pad|>" | "<|padding|>" => {
                                pad_id = Some(id);
                            }
                            "<unk>" | "<|unk|>" => {
                                unk_id = Some(id);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        // Sort by descending length so longer tokens match first.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut control: Vec<u32> = special_tokens.iter().map(|(_, id)| *id).collect();
        control.sort_unstable();
        control.dedup();

        // ── Build GPT-2 byte mapping ──────────────────────────────────────
        let byte_to_char = gpt2_bytes_to_unicode();
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &ch) in byte_to_char.iter().enumerate() {
            char_to_byte.insert(ch, b as u8);
        }

        Ok(Self {
            vocab,
            token_to_id,
            merge_ranks,
            bos_id,
            eos_id,
            pad_id,
            unk_id,
            special_tokens,
            control,
            byte_to_char,
            char_to_byte,
            byte_level,
            digit_group,
            whole_words: digit_group == 3,
            add_bos: false,
        })
    }

    /// Build a byte-level BPE tokenizer from the arrays stored in a GGUF file.
    ///
    /// `pre` is `tokenizer.ggml.pre`; `token_types` follows ggml (3 = control,
    /// 4 = user defined; both are matched verbatim in the input text).
    pub fn from_gguf_parts(
        tokens: Vec<String>,
        merges: &[&str],
        token_types: &[i32],
        pre: &str,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
        add_bos: Option<bool>,
    ) -> Result<Self, DataError> {
        let llama3 = matches!(pre, "llama-bpe" | "llama3" | "llama-v3");
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| {
                DataError::InvalidTokenizer(format!("merge rule '{m}' missing space delimiter"))
            })?;
            merge_ranks.insert((a.to_string(), b.to_string()), rank);
        }
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }
        let mut special_tokens: Vec<(String, u32)> = token_types
            .iter()
            .enumerate()
            .filter(|(i, t)| matches!(**t, 3 | 4) && *i < tokens.len())
            .map(|(i, _)| (tokens[i].clone(), i as u32))
            .collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let control: Vec<u32> = token_types
            .iter()
            .enumerate()
            .filter(|(i, t)| **t == 3 && *i < tokens.len())
            .map(|(i, _)| i as u32)
            .collect();
        let byte_to_char = gpt2_bytes_to_unicode();
        let char_to_byte = byte_to_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Self {
            vocab: tokens,
            token_to_id,
            merge_ranks,
            bos_id,
            eos_id,
            pad_id: None,
            unk_id: None,
            special_tokens,
            control,
            byte_to_char,
            char_to_byte,
            byte_level: true,
            digit_group: if llama3 { 3 } else if pre == "qwen2" { 1 } else { 0 },
            whole_words: llama3,
            add_bos: add_bos.unwrap_or(llama3) && bos_id.is_some(),
        })
    }

    /// Beginning-of-sequence token ID, if configured.
    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    /// End-of-sequence token ID, if configured.
    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    /// Padding token ID, if configured.
    pub fn pad_id(&self) -> Option<u32> {
        self.pad_id
    }

    /// Unknown token ID, if configured.
    pub fn unk_id(&self) -> Option<u32> {
        self.unk_id
    }

    /// Vocabulary size (number of distinct token strings with assigned IDs).
    pub fn vocab_size(&self) -> usize {
        self.token_to_id.len()
    }

    /// Whether this tokenizer uses byte-level encoding (GPT-2 convention).
    pub fn is_byte_level(&self) -> bool {
        self.byte_level
    }

    /// BOS token to put in front of a prompt, for models that expect one.
    pub fn leading_bos(&self) -> Option<u32> {
        self.bos_id.filter(|_| self.add_bos)
    }

    /// Look up a special token's ID by its string content.
    pub fn special_token_id(&self, content: &str) -> Option<u32> {
        self.special_tokens.iter()
            .find(|(s, _)| s == content)
            .map(|(_, id)| *id)
    }

    /// Encode text into a sequence of token IDs.
    ///
    /// Pre-tokenizes the text into word chunks, converts each chunk to initial
    /// tokens (byte-level or character-level), applies BPE merges, and maps
    /// the final tokens to IDs via the vocabulary.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }

        // Split text at special token boundaries, encoding special tokens
        // as single IDs and regular text segments via BPE.
        let segments = self.split_special_tokens(text);
        let mut ids = Vec::new();

        for (segment, special_id) in &segments {
            if let Some(id) = special_id {
                ids.push(*id);
            } else {
                self.encode_segment(segment, &mut ids);
            }
        }

        ids
    }

    /// Encode plain text: special-token strings inside `text` are ordinary
    /// characters, so that data can never inject a control token.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        self.encode_segment(text, &mut ids);
        ids
    }

    /// Split text into segments at special token boundaries.
    /// Returns `(text_segment, Option<special_token_id>)` pairs.
    fn split_special_tokens<'a>(&self, text: &'a str) -> Vec<(&'a str, Option<u32>)> {
        if self.special_tokens.is_empty() {
            return vec![(text, None)];
        }

        // Next occurrence of every special text at or after `cursor` (None: no more). Each text
        // is searched again only when the cursor passed its recorded occurrence, so every
        // search moves forward: O(specials x text) in total instead of per match (a megabyte
        // of `<|im_end|>` took minutes when every text was searched again after each match).
        let mut next: Vec<Option<usize>> =
            self.special_tokens.iter().map(|(t, _)| if t.is_empty() { None } else { text.find(t.as_str()) }).collect();
        let mut result = Vec::new();
        let mut cursor = 0;
        while cursor < text.len() {
            let mut earliest: Option<(usize, usize, u32)> = None; // (pos, len, id)
            for (k, (tok_str, tok_id)) in self.special_tokens.iter().enumerate() {
                if next[k].is_some_and(|p| p < cursor) {
                    next[k] = text[cursor..].find(tok_str.as_str()).map(|p| p + cursor);
                }
                if let Some(pos) = next[k] {
                    // Earliest position; at the same position the longest text.
                    if earliest.is_none_or(|(p, l, _)| pos < p || (pos == p && tok_str.len() > l)) {
                        earliest = Some((pos, tok_str.len(), *tok_id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > cursor {
                        result.push((&text[cursor..pos], None));
                    }
                    result.push((&text[pos..pos + len], Some(id)));
                    cursor = pos + len;
                }
                None => {
                    result.push((&text[cursor..], None));
                    break;
                }
            }
        }

        result
    }

    /// Encode a text segment (no special tokens) into token IDs.
    fn encode_segment(&self, text: &str, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let chunks = match self.digit_group {
            0 => Self::pre_tokenize(text),
            n => Self::pre_tokenize_gpt4(text, n),
        };

        // Words repeat: the ids of each distinct word are computed once and then
        // copied from the place in `ids` where they were first written.
        let mut seen: HashMap<&str, (usize, usize)> = HashMap::new();
        let mut word_start = ids.len();
        for (k, chunk) in chunks.iter().enumerate() {
            if k > 0 {
                // Range of the previous word, whichever way it was encoded.
                seen.entry(chunks[k - 1].as_str()).or_insert((word_start, ids.len()));
            }
            word_start = ids.len();
            if let Some(&(a, b)) = seen.get(chunk.as_str()) {
                ids.extend_from_within(a..b);
                continue;
            }
            let initial = self.initial_tokens(chunk);
            if self.whole_words {
                if let Some(id) = self.token_to_id.get(&initial.concat()) {
                    ids.push(*id);
                    continue;
                }
            }
            let merged = self.apply_merges(initial);

            for token in &merged {
                if let Some(id) = self.token_to_id.get(token.as_str()) {
                    ids.push(*id);
                } else if let Some(unk) = self.unk_id {
                    ids.push(unk);
                } else if !self.byte_level {
                    for b in token.as_bytes() {
                        let byte_tok = format!("<0x{:02X}>", b);
                        if let Some(&id) = self.token_to_id.get(&byte_tok) {
                            ids.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Raw bytes a token stands for (empty for ids outside the vocabulary). For
    /// byte-level vocabularies the GPT-2 characters are mapped back to bytes, so a
    /// token can be part of a multi-byte UTF-8 character; special tokens give their text.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(piece) = self.vocab.get(id as usize) else { return Vec::new() };
        if !self.byte_level || self.special_tokens.iter().any(|(_, s)| *s == id) {
            return piece.as_bytes().to_vec();
        }
        piece.chars().map(|ch| self.char_to_byte.get(&ch).copied().unwrap_or(b'?')).collect()
    }

    /// [`token_bytes`](Self::token_bytes) of every id, in id order.
    pub fn vocab_bytes(&self) -> Vec<Vec<u8>> {
        (0..self.vocab.len() as u32).map(|i| self.token_bytes(i)).collect()
    }

    /// Whether `id` is a special (added, control) token.
    pub fn is_special(&self, id: u32) -> bool {
        self.special_tokens.iter().any(|(_, s)| *s == id)
    }

    /// True if `id` is a control token (chat-turn markers, end of text): never shown as text,
    /// and never produced from text a user wrote (see [`Self::special_texts`]).
    pub fn is_control(&self, id: u32) -> bool {
        self.control.binary_search(&id).is_ok()
    }

    /// Text of every token that [`Self::encode`] matches verbatim in its input, longest first.
    pub fn special_texts(&self) -> impl Iterator<Item = (&str, u32)> {
        self.special_tokens.iter().map(|(t, id)| (t.as_str(), *id))
    }

    /// Decode a sequence of token IDs back to a string.
    ///
    /// Looks up each ID in the vocabulary and concatenates the token strings.
    /// For byte-level BPE, the GPT-2 unicode characters are mapped back to
    /// their original bytes.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut pieces = Vec::with_capacity(ids.len());
        for &id in ids {
            let idx = id as usize;
            if idx < self.vocab.len() && !self.vocab[idx].is_empty() {
                pieces.push(self.vocab[idx].as_str());
            }
        }

        if self.byte_level {
            // Byte-level decode: convert GPT-2 unicode chars back to raw bytes.
            let joined: String = pieces.join("");
            let bytes: Vec<u8> = joined
                .chars()
                .map(|ch| self.char_to_byte.get(&ch).copied().unwrap_or(b'?'))
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        } else {
            pieces.join("")
        }
    }

    /// Pre-tokenize text into word chunks.
    ///
    /// Splits on character-class boundaries (letters, digits, punctuation,
    /// whitespace). A single leading space is attached to the following
    /// non-whitespace chunk (GPT-2 convention: " world" is one chunk).
    /// Consecutive whitespace that does not precede a non-whitespace char
    /// becomes its own chunk.
    fn pre_tokenize(text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }

        let mut chunks: Vec<String> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut i = 0;

        while i < n {
            let mut chunk = String::new();

            // Attach a single leading space to the following word.
            if chars[i] == ' ' && i + 1 < n && !chars[i + 1].is_whitespace() {
                chunk.push(' ');
                i += 1;
            }

            if i >= n {
                if !chunk.is_empty() {
                    chunks.push(chunk);
                }
                break;
            }

            let ch = chars[i];

            if ch.is_alphabetic() {
                // Consume consecutive letters.
                while i < n && chars[i].is_alphabetic() {
                    chunk.push(chars[i]);
                    i += 1;
                }
            } else if ch.is_ascii_digit() {
                // Consume consecutive digits.
                while i < n && chars[i].is_ascii_digit() {
                    chunk.push(chars[i]);
                    i += 1;
                }
            } else if ch.is_whitespace() {
                // Consume whitespace run.
                while i < n && chars[i].is_whitespace() {
                    chunk.push(chars[i]);
                    i += 1;
                }
            } else {
                // Punctuation / symbols: consume consecutive non-alpha/non-digit/non-ws.
                while i < n
                    && !chars[i].is_alphabetic()
                    && !chars[i].is_ascii_digit()
                    && !chars[i].is_whitespace()
                {
                    chunk.push(chars[i]);
                    i += 1;
                }
            }

            if !chunk.is_empty() {
                chunks.push(chunk);
            }
        }

        chunks
    }

    /// Pre-tokenize with the rules shared by Qwen2 (`digits` = 1) and Llama 3 (3),
    /// hand-written from the regex
    ///
    /// ```text
    /// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,digits}
    /// | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    /// ```
    fn pre_tokenize_gpt4(text: &str, digits: usize) -> Vec<String> {
        let c: Vec<char> = text.chars().collect();
        let n = c.len();
        let letter = |i: usize| i < n && c[i].is_alphabetic() && !c[i].is_numeric() && !is_alphabetic_mark(c[i]);
        let number = |i: usize| i < n && c[i].is_numeric();
        let space = |i: usize| i < n && c[i].is_whitespace();
        let newline = |i: usize| i < n && matches!(c[i], '\r' | '\n');
        let symbol = |i: usize| i < n && !letter(i) && !number(i) && !space(i);
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            let mut j = i;
            let contraction = if c[i] == '\'' {
                let rest: String = c[i + 1..n.min(i + 3)].iter().collect::<String>().to_lowercase();
                if rest.starts_with("re") || rest.starts_with("ve") || rest.starts_with("ll") {
                    3
                } else if rest.starts_with(['s', 't', 'm', 'd']) {
                    2
                } else {
                    0
                }
            } else {
                0
            };
            if contraction > 0 {
                j = i + contraction;
            } else if letter(i) || (!newline(i) && !number(i) && letter(i + 1)) {
                j += 1;
                while letter(j) {
                    j += 1;
                }
            } else if number(i) {
                while number(j) && j - i < digits {
                    j += 1;
                }
            } else if symbol(i) || (c[i] == ' ' && symbol(i + 1)) {
                j += 1;
                while symbol(j) {
                    j += 1;
                }
                while newline(j) {
                    j += 1;
                }
            } else {
                // Whitespace run [i, end).
                let mut end = i;
                while space(end) {
                    end += 1;
                }
                if let Some(last) = (i..end).rev().find(|&k| newline(k)) {
                    j = last + 1;
                } else if end < n && end - i > 1 {
                    j = end - 1; // leave one space for the next word
                } else {
                    j = end;
                }
            }
            out.push(c[i..j].iter().collect());
            i = j;
        }
        out
    }

    /// Convert a word chunk into initial BPE tokens (before merging).
    ///
    /// For byte-level BPE, each byte of the UTF-8 representation is mapped
    /// to its GPT-2 unicode character. For character-level BPE, each UTF-8
    /// character becomes an initial token.
    fn initial_tokens(&self, word: &str) -> Vec<String> {
        if self.byte_level {
            word.as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect()
        } else {
            word.chars().map(|c| c.to_string()).collect()
        }
    }

    /// Apply BPE merges to a sequence of tokens.
    ///
    /// Repeatedly finds the adjacent pair with the highest priority (lowest
    /// rank index) and merges all occurrences, until no applicable merge
    /// remains or only one token is left.
    /// Byte-pair merges of one word, lowest rank first and leftmost first among equal ranks
    /// (llama.cpp `llm_tokenizer_bpe_session`: a priority queue of adjacent pairs over a linked
    /// list of symbols). O(n log n) in the word length; the per-round rescan it replaces was
    /// O(n x rounds), so one long word of a request held a core for seconds to minutes.
    fn apply_merges(&self, tokens: Vec<String>) -> Vec<String> {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let n = tokens.len();
        if n < 2 {
            return tokens;
        }
        let mut sym: Vec<String> = tokens;
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut alive = vec![true; n];
        // Version of each symbol: bumped when it grows, so queued pairs that saw the old text are skipped.
        let mut ver = vec![0u32; n];
        let mut key = (String::new(), String::new());
        let rank_of = |a: &str, b: &str, key: &mut (String, String)| -> Option<usize> {
            key.0.clear();
            key.0.push_str(a);
            key.1.clear();
            key.1.push_str(b);
            self.merge_ranks.get(&*key).copied()
        };
        // (rank, left, right, version of left, version of right)
        let mut heap: BinaryHeap<Reverse<(usize, usize, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(r) = rank_of(&sym[i], &sym[i + 1], &mut key) {
                heap.push(Reverse((r, i, i + 1, 0, 0)));
            }
        }
        while let Some(Reverse((_, l, r, vl, vr))) = heap.pop() {
            if !alive[l] || !alive[r] || next[l] != r || ver[l] != vl || ver[r] != vr {
                continue;
            }
            let right = std::mem::take(&mut sym[r]);
            sym[l].push_str(&right);
            alive[r] = false;
            ver[l] += 1;
            next[l] = next[r];
            if next[l] < n {
                prev[next[l]] = l;
            }
            let p = prev[l];
            if p < n {
                if let Some(rk) = rank_of(&sym[p], &sym[l], &mut key) {
                    heap.push(Reverse((rk, p, l, ver[p], ver[l])));
                }
            }
            let q = next[l];
            if q < n {
                if let Some(rk) = rank_of(&sym[l], &sym[q], &mut key) {
                    heap.push(Reverse((rk, l, q, ver[l], ver[q])));
                }
            }
        }
        sym.into_iter().zip(alive).filter_map(|(s, a)| a.then_some(s)).collect()
    }

    /// The previous merge loop (rescan every pair per round, merge every occurrence of the
    /// best pair): kept as the oracle of [`apply_merges`](Self::apply_merges).
    #[cfg(test)]
    fn apply_merges_rescan(&self, mut tokens: Vec<String>) -> Vec<String> {
        loop {
            if tokens.len() < 2 {
                break;
            }

            // Find the adjacent pair with the lowest rank (highest priority).
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;

            for i in 0..tokens.len() - 1 {
                let pair = (tokens[i].clone(), tokens[i + 1].clone());
                if let Some(&rank) = self.merge_ranks.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(pair);
                    }
                }
            }

            let Some((first, second)) = best_pair else {
                break;
            };

            // Merge all adjacent occurrences of (first, second) in one pass.
            let merged = format!("{first}{second}");
            let mut new_tokens = Vec::with_capacity(tokens.len());
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() && tokens[i] == first && tokens[i + 1] == second {
                    new_tokens.push(merged.clone());
                    i += 2;
                } else {
                    // Move instead of clone to reduce allocations.
                    new_tokens.push(std::mem::take(&mut tokens[i]));
                    i += 1;
                }
            }
            tokens = new_tokens;
        }
        tokens
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        BpeTokenizer::encode(self, text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        BpeTokenizer::decode(self, ids)
    }

    fn vocab_size(&self) -> usize {
        BpeTokenizer::vocab_size(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_ascii() {
        let tok = ByteTokenizer::new();
        let text = "Hello, world!";
        let ids = tok.encode(text);
        assert_eq!(ids.len(), text.len());
        assert_eq!(ids[0], b'H' as u32);
        assert_eq!(ids[1], b'e' as u32);
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn byte_tokenizer_utf8() {
        let tok = ByteTokenizer::new();
        let text = "cafe\u{0301}"; // "cafe" + combining accent
        let ids = tok.encode(text);
        assert_eq!(ids.len(), text.as_bytes().len());
        let round = tok.decode(&ids);
        assert_eq!(round, text);
    }

    #[test]
    fn byte_tokenizer_all_bytes() {
        let tok = ByteTokenizer::new();
        // Encode all 256 byte values individually.
        for b in 0u32..256 {
            let ids = &[b];
            let decoded = tok.decode(ids);
            // ASCII bytes decode to 1 byte; non-ASCII single bytes are
            // invalid UTF-8 and become the 3-byte replacement char U+FFFD.
            assert!(
                !decoded.is_empty(),
                "byte {b} should decode to at least one char"
            );
        }
        // Verify ASCII range round-trips exactly.
        for b in 0u32..128 {
            let ids = &[b];
            let decoded = tok.decode(ids);
            assert_eq!(decoded.as_bytes(), &[b as u8]);
        }
    }

    #[test]
    fn byte_tokenizer_vocab_size() {
        assert_eq!(ByteTokenizer::new().vocab_size(), 256);
    }

    #[test]
    fn byte_tokenizer_empty() {
        let tok = ByteTokenizer::new();
        assert!(tok.encode("").is_empty());
        assert_eq!(tok.decode(&[]), "");
    }

    // ── BPE tokenizer tests ──────────────────────────────────────────────

    /// Build a minimal character-level tokenizer.json string for testing.
    ///
    /// Vocab: single chars a-z (0-25), space (26), plus any multi-char
    /// tokens formed by the given merges (assigned IDs starting at 27).
    /// Merges are applied in order and their merged tokens get sequential IDs.
    fn make_char_tokenizer_json(merges: &[(&str, &str)], special: &[(&str, u32, &str)]) -> String {
        let mut vocab_entries = Vec::new();
        let mut next_id = 0u32;

        // Single-char tokens: a-z and space.
        for b in b'a'..=b'z' {
            let ch = b as char;
            vocab_entries.push(format!("\"{}\":{}", ch, next_id));
            next_id += 1;
        }
        // Space.
        vocab_entries.push(format!("\" \":{}", next_id));
        let _space_id = next_id;
        next_id += 1;

        // Merged tokens (from merge rules).
        let mut merge_strs = Vec::new();
        for (a, b) in merges {
            let merged = format!("{a}{b}");
            vocab_entries.push(format!("\"{}\":{}", merged, next_id));
            next_id += 1;
            merge_strs.push(format!("\"{} {}\"", a, b));
        }

        // Special tokens.
        let mut added_tokens = Vec::new();
        for (content, id, role) in special {
            vocab_entries.push(format!("\"{}\":{}", content, id));
            added_tokens.push(format!(
                "{{\"id\":{},\"content\":\"{}\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}",
                id, content
            ));
            // Map role to adjust the right field.
            let _ = role; // role is used to verify detection, not in the JSON
        }

        format!(
            r#"{{
  "model": {{
    "type": "BPE",
    "vocab": {{{}}},
    "merges": [{}]
  }},
  "added_tokens": [{}]
}}"#,
            vocab_entries.join(","),
            merge_strs.join(","),
            added_tokens.join(","),
        )
    }

    /// Deterministic xorshift for the merge tests.
    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// A well-formed table over the letters a..p: every pair of letters (shuffled ranks),
    /// then 4000 random pairs of those pairs. Every merge uses tokens made by earlier ranks.
    fn layered_merges(seed: u64) -> Vec<(String, String)> {
        let mut s = seed;
        let letters: Vec<String> = (b'a'..=b'p').map(|b| (b as char).to_string()).collect();
        let mut first: Vec<(String, String)> = Vec::new();
        for a in &letters {
            for b in &letters {
                first.push((a.clone(), b.clone()));
            }
        }
        for i in (1..first.len()).rev() {
            let j = (xorshift(&mut s) % (i as u64 + 1)) as usize;
            first.swap(i, j);
        }
        let pairs: Vec<String> = first.iter().map(|(a, b)| format!("{a}{b}")).collect();
        let mut seen = std::collections::HashSet::new();
        let mut out = first.clone();
        while out.len() < first.len() + 4000 {
            let a = &pairs[(xorshift(&mut s) % pairs.len() as u64) as usize];
            let b = &pairs[(xorshift(&mut s) % pairs.len() as u64) as usize];
            if seen.insert(format!("{a} {b}")) {
                out.push((a.clone(), b.clone()));
            }
        }
        out
    }

    fn layered_tokenizer(seed: u64) -> BpeTokenizer {
        let merges = layered_merges(seed);
        let refs: Vec<(&str, &str)> = merges.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        BpeTokenizer::from_json(&make_char_tokenizer_json(&refs, &[])).unwrap()
    }

    fn random_word(s: &mut u64, len: usize, alphabet: u64) -> Vec<String> {
        (0..len).map(|_| ((b'a' + (xorshift(s) % alphabet) as u8) as char).to_string()).collect()
    }

    // The priority-queue merge gives the same symbols as the old rescan loop on well-formed
    // tables: random words, words of one or two letters (overlapping pairs), every length 0..64.
    #[test]
    fn bpe_queue_merges_equal_the_rescan_loop() {
        for seed in [1u64, 7, 99] {
            let tok = layered_tokenizer(seed);
            let mut s = seed * 7919 + 1;
            for case in 0..600 {
                let len = if case < 65 { case } else { (xorshift(&mut s) % 400) as usize };
                let alphabet = [16u64, 2, 1][case % 3];
                let w = random_word(&mut s, len, alphabet);
                assert_eq!(tok.apply_merges(w.clone()), tok.apply_merges_rescan(w.clone()), "seed {seed} case {case} {w:?}");
            }
        }
    }

    // Hostile input: one long word (no space or punctuation splits it). The rescan loop took
    // O(length x rounds) with two string clones per pair and round: 4.2 s for this word in
    // release (12-21; longer words grow quadratically), the queue takes milliseconds.
    #[test]
    fn bpe_long_word_is_fast() {
        let tok = layered_tokenizer(3);
        let mut s = 12345u64;
        let word: String = random_word(&mut s, 100_000, 16).concat();
        let t = std::time::Instant::now();
        let ids = tok.encode(&word);
        let took = t.elapsed();
        assert!(!ids.is_empty() && ids.len() < word.len());
        assert!(took.as_secs_f64() < 1.0, "100k-letter word took {took:?}");
    }

    // Hostile input: text made of special-token texts. Splitting searched every special text
    // again after each match (quadratic: 531 s for this 1 MB text on 12-21, release); now each
    // search moves forward only. Same segments as
    // the old way on mixed text.
    #[test]
    fn special_split_is_linear_and_unchanged() {
        let specials: Vec<(String, u32)> = (0..20).map(|i| (format!("<|sp{i}|>"), 100 + i)).collect();
        let sp: Vec<(&str, u32, &str)> = specials.iter().map(|(t, id)| (t.as_str(), *id, "")).collect();
        let mut tok = BpeTokenizer::from_json(&make_char_tokenizer_json(&[], &sp)).unwrap();
        // A text that is a prefix of a longer one: the longest wins at the same position.
        tok.special_tokens.push(("<|sp1".into(), 200));
        tok.special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let old = |text: &str| -> Vec<(String, Option<u32>)> {
            let mut out = Vec::new();
            let mut remaining = text;
            while !remaining.is_empty() {
                let mut e: Option<(usize, usize, u32)> = None;
                for (t, id) in &tok.special_tokens {
                    if let Some(pos) = remaining.find(t.as_str()) {
                        if e.is_none_or(|(p, l, _)| pos < p || (pos == p && t.len() > l)) {
                            e = Some((pos, t.len(), *id));
                        }
                    }
                }
                match e {
                    Some((pos, len, id)) => {
                        if pos > 0 {
                            out.push((remaining[..pos].to_string(), None));
                        }
                        out.push((remaining[pos..pos + len].to_string(), Some(id)));
                        remaining = &remaining[pos + len..];
                    }
                    None => {
                        out.push((remaining.to_string(), None));
                        break;
                    }
                }
            }
            out
        };
        let new = |text: &str| -> Vec<(String, Option<u32>)> {
            tok.split_special_tokens(text).into_iter().map(|(s, id)| (s.to_string(), id)).collect()
        };
        let mut s = 5u64;
        for _ in 0..300 {
            let mut text = String::new();
            for _ in 0..(xorshift(&mut s) % 30) {
                match xorshift(&mut s) % 4 {
                    0 => text.push_str(&specials[(xorshift(&mut s) % 20) as usize].0),
                    1 => text.push_str("<|sp1"),
                    2 => text.push('é'),
                    _ => text.push_str("ab <|"),
                }
            }
            assert_eq!(new(&text), old(&text), "{text:?}");
        }
        let bomb = "<|sp7|>".repeat(150_000); // ~1 MB, the server's body limit
        let t = std::time::Instant::now();
        let ids = tok.encode(&bomb);
        assert_eq!(ids.len(), 150_000);
        assert!(t.elapsed().as_secs_f64() < 1.0, "{:?}", t.elapsed());
    }

    #[test]
    fn bpe_encode_simple_merges() {
        // Vocab: a=0, b=1, ..., z=25, " "=26, "ab"=27, "abc"=28
        // Merges: a+b (rank 0), ab+c (rank 1)
        let json = make_char_tokenizer_json(&[("a", "b"), ("ab", "c")], &[]);
        let tok = BpeTokenizer::from_json(&json).unwrap();

        // "abc" -> initial ["a","b","c"] -> merge a+b -> ["ab","c"] -> merge ab+c -> ["abc"]
        let ids = tok.encode("abc");
        assert_eq!(ids, vec![28]); // "abc" = 28

        // "ab" -> initial ["a","b"] -> merge a+b -> ["ab"]
        let ids = tok.encode("ab");
        assert_eq!(ids, vec![27]); // "ab" = 27

        // "a" stays as ["a"]
        let ids = tok.encode("a");
        assert_eq!(ids, vec![0]); // "a" = 0
    }

    #[test]
    fn bpe_encode_no_applicable_merges() {
        let json = make_char_tokenizer_json(&[("a", "b")], &[]);
        let tok = BpeTokenizer::from_json(&json).unwrap();

        // "cd" has no applicable merge.
        let ids = tok.encode("cd");
        assert_eq!(ids, vec![2, 3]); // c=2, d=3
    }

    #[test]
    fn bpe_decode_simple() {
        let json = make_char_tokenizer_json(&[("a", "b"), ("ab", "c")], &[]);
        let tok = BpeTokenizer::from_json(&json).unwrap();

        assert_eq!(tok.decode(&[0, 1, 2]), "abc");
        assert_eq!(tok.decode(&[27]), "ab");
        assert_eq!(tok.decode(&[28]), "abc");
    }

    #[test]
    fn bpe_roundtrip_ascii() {
        // Build a tokenizer with enough merges for simple text.
        let json = make_char_tokenizer_json(
            &[("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o")],
            &[],
        );
        let tok = BpeTokenizer::from_json(&json).unwrap();

        let text = "hello";
        let ids = tok.encode(text);
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, text);
    }

    #[test]
    fn bpe_encode_empty_string() {
        let json = make_char_tokenizer_json(&[], &[]);
        let tok = BpeTokenizer::from_json(&json).unwrap();

        assert!(tok.encode("").is_empty());
        assert_eq!(tok.decode(&[]), "");
    }

    #[test]
    fn bpe_vocab_size() {
        // 26 letters + 1 space + 2 merged tokens = 29
        let json = make_char_tokenizer_json(&[("a", "b"), ("ab", "c")], &[]);
        let tok = BpeTokenizer::from_json(&json).unwrap();

        assert_eq!(tok.vocab_size(), 29);
    }

    #[test]
    fn bpe_special_tokens_detected() {
        let json = make_char_tokenizer_json(
            &[],
            &[
                ("<s>", 100, "bos"),
                ("</s>", 101, "eos"),
                ("<pad>", 102, "pad"),
                ("<unk>", 103, "unk"),
            ],
        );
        let tok = BpeTokenizer::from_json(&json).unwrap();

        assert_eq!(tok.bos_id(), Some(100));
        assert_eq!(tok.eos_id(), Some(101));
        assert_eq!(tok.pad_id(), Some(102));
        assert_eq!(tok.unk_id(), Some(103));
    }

    #[test]
    fn bpe_special_tokens_qwen_style() {
        let json = make_char_tokenizer_json(
            &[],
            &[
                ("<|endoftext|>", 200, "eos"),
            ],
        );
        let tok = BpeTokenizer::from_json(&json).unwrap();

        assert_eq!(tok.eos_id(), Some(200));
        assert_eq!(tok.bos_id(), None);
    }

    #[test]
    fn bpe_unknown_tokens_use_unk_id() {
        // Build a tokenizer with unk_id but without all chars.
        // We use from_json with a custom JSON that lacks some chars.
        let json = r#"{
  "model": {
    "type": "BPE",
    "vocab": {"a": 0, "b": 1},
    "merges": []
  },
  "added_tokens": [
    {"id": 99, "content": "<unk>", "special": true}
  ]
}"#;
        let tok = BpeTokenizer::from_json(json).unwrap();

        // "abc" -> "a" is known (0), "b" is known (1), "c" is unknown -> unk (99)
        let ids = tok.encode("abc");
        assert_eq!(ids, vec![0, 1, 99]);
    }

    #[test]
    fn bpe_pre_tokenize_splits_correctly() {
        // "Hello world" -> ["Hello", " world"]
        let chunks = BpeTokenizer::pre_tokenize("Hello world");
        assert_eq!(chunks, vec!["Hello", " world"]);

        // Leading space without following content.
        let chunks = BpeTokenizer::pre_tokenize("  ");
        assert_eq!(chunks, vec!["  "]);

        // Punctuation splits.
        let chunks = BpeTokenizer::pre_tokenize("a,b");
        assert_eq!(chunks, vec!["a", ",", "b"]);

        // Mixed.
        let chunks = BpeTokenizer::pre_tokenize("test123");
        assert_eq!(chunks, vec!["test", "123"]);
    }

    #[test]
    fn bpe_merge_all_occurrences() {
        // Merges should apply to ALL occurrences of the best pair per iteration.
        // Vocab: a=0, b=1, ..., space=26, "ab"=27
        // Merge: a+b
        // "abab" -> ["a","b","a","b"] -> merge a+b everywhere -> ["ab","ab"]
        let json = make_char_tokenizer_json(&[("a", "b")], &[]);
        let tok = BpeTokenizer::from_json(&json).unwrap();

        let ids = tok.encode("abab");
        assert_eq!(ids, vec![27, 27]); // two "ab" tokens
    }

    #[test]
    fn bpe_merge_priority_order() {
        // Two merges: "b"+"c" (rank 0, higher priority) and "a"+"b" (rank 1).
        // "abc" -> ["a","b","c"]
        // Best pair: b+c (rank 0) -> ["a","bc"]
        // No more merges for "a"+"bc" -> result: [a, bc]
        let json = make_char_tokenizer_json(&[("b", "c"), ("a", "b")], &[]);
        let tok = BpeTokenizer::from_json(&json).unwrap();

        // bc=27 (first merge), ab=28 (second merge).
        // "abc" should use b+c first: [a=0, bc=27]
        let ids = tok.encode("abc");
        assert_eq!(ids, vec![0, 27]); // a=0, bc=27
    }

    #[test]
    fn bpe_from_file_roundtrip() {
        let dir = crate::test_scratch().join("iara_bpe_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");

        let json = make_char_tokenizer_json(&[("a", "b"), ("ab", "c")], &[]);
        std::fs::write(&path, &json).unwrap();

        let tok = BpeTokenizer::from_file(path.to_str().unwrap()).unwrap();
        assert_eq!(tok.vocab_size(), 29);
        assert_eq!(tok.encode("abc"), vec![28]);
        assert_eq!(tok.decode(&[28]), "abc");

        std::fs::remove_file(&path).ok();
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn bpe_from_file_missing_returns_error() {
        let result = BpeTokenizer::from_file("/nonexistent/path/tokenizer.json");
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, DataError::Io(_)));
    }

    #[test]
    fn bpe_qwen_byte_level_decode() {
        let Some(dir) = std::env::var_os("IARA_QWEN_DIR") else {
            println!("IARA_QWEN_DIR unset: skipped");
            return;
        };
        let tok = BpeTokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json").to_str().unwrap()).unwrap();
        assert!(tok.byte_level, "Qwen tokenizer must detect as byte_level");

        let text = "The capital of France is Paris";
        let ids = tok.encode(text);
        let decoded = tok.decode(&ids);
        assert!(!decoded.contains('Ġ'), "decoded text must not contain raw Ġ: {decoded}");
        assert_eq!(decoded, text, "roundtrip must match");
    }

    #[test]
    fn bpe_byte_level_encode_decode() {
        // Build a byte-level tokenizer with GPT-2-style byte tokens.
        // The GPT-2 mapping: space (0x20) -> U+0120 (char 'Ġ'), etc.
        let byte_table = gpt2_bytes_to_unicode();

        // Build vocab with individual byte chars and a merged token.
        let h_char = byte_table[b'h' as usize]; // 'h' (direct)
        let i_char = byte_table[b'i' as usize]; // 'i' (direct)
        let space_char = byte_table[b' ' as usize]; // U+0120 = 'Ġ'

        let hi_merged = format!("{}{}", h_char, i_char);

        let json = format!(
            r#"{{
  "model": {{
    "type": "BPE",
    "vocab": {{"{h}": 0, "{i}": 1, "{sp}": 2, "{hi}": 3}},
    "merges": ["{h} {i}"]
  }},
  "added_tokens": [],
  "pre_tokenizer": {{"type": "ByteLevel"}}
}}"#,
            h = h_char,
            i = i_char,
            sp = space_char,
            hi = hi_merged,
        );

        let tok = BpeTokenizer::from_json(&json).unwrap();
        assert!(tok.byte_level);

        // "hi" -> bytes [0x68, 0x69] -> GPT-2 chars ['h', 'i'] -> merge -> ["hi"]
        let ids = tok.encode("hi");
        assert_eq!(ids, vec![3]); // merged "hi" = 3

        // Decode back.
        let text = tok.decode(&[3]);
        assert_eq!(text, "hi");
    }

    #[test]
    fn bpe_trait_impl_matches_methods() {
        let json = make_char_tokenizer_json(&[("a", "b")], &[]);
        let tok = BpeTokenizer::from_json(&json).unwrap();

        // The Tokenizer trait impl should produce the same results.
        let trait_obj: &dyn Tokenizer = &tok;
        assert_eq!(trait_obj.encode("ab"), tok.encode("ab"));
        assert_eq!(trait_obj.decode(&[27]), tok.decode(&[27]));
        assert_eq!(trait_obj.vocab_size(), tok.vocab_size());
    }

    #[test]
    fn qwen_pre_tokenizer_rules() {
        let split = |s: &str| BpeTokenizer::pre_tokenize_gpt4(s, 1);
        assert_eq!(split("It's 2026"), ["It", "'s", " ", "2", "0", "2", "6"]);
        assert_eq!(BpeTokenizer::pre_tokenize_gpt4("in 12345", 3), ["in", " ", "123", "45"]);
        assert_eq!(split("a  b"), ["a", " ", " b"]);
        assert_eq!(split("x!!\n\ny"), ["x", "!!\n\n", "y"]);
        assert_eq!(split("a \n  b"), ["a", " \n", " ", " b"]);
        assert_eq!(split("(foo) .bar  "), ["(foo", ")", " .", "bar", "  "]);
    }

    #[test]
    fn bpe_unicode_portuguese() {
        // Test with Portuguese text containing accented characters.
        // With a character-level tokenizer, each char is an individual token.
        // We need the accented chars in the vocab for this to work.
        let json = r#"{
  "model": {
    "type": "BPE",
    "vocab": {
      "O": 0, "l": 1, "á": 2, " ": 3, "m": 4,
      "u": 5, "n": 6, "d": 7, "o": 8, ",": 9,
      "a": 10, "ç": 11, "ã": 12, "!": 13
    },
    "merges": []
  },
  "added_tokens": []
}"#;
        let tok = BpeTokenizer::from_json(json).unwrap();

        // Encode and decode round-trip for Portuguese text.
        // Note: pre-tokenization will split this into chunks.
        let text = "Ol\u{00e1}";
        let ids = tok.encode(text);
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, text);
    }

    #[test]
    fn bpe_data_error_display() {
        let err = DataError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "file not found",
        ));
        assert!(format!("{err}").contains("io error"));

        let err = DataError::JsonParse("bad json".into());
        assert!(format!("{err}").contains("json parse error"));

        let err = DataError::InvalidTokenizer("bad config".into());
        assert!(format!("{err}").contains("invalid tokenizer"));
    }

    #[test]
    fn bpe_gpt2_byte_mapping_bijective() {
        // Verify the GPT-2 byte mapping is a bijection: 256 unique chars.
        let table = gpt2_bytes_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for &ch in &table {
            assert!(seen.insert(ch), "duplicate char in byte mapping: {ch}");
        }
        assert_eq!(seen.len(), 256);
    }
}
