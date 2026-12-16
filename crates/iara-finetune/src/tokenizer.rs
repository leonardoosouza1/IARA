//! Loading the tokenizer of a model directory for training.
//!
//! The tokenizer itself is [`iara_data::BpeTokenizer`]. Training data must be
//! cut exactly as it was for pretraining, so a `tokenizer.json` whose
//! pre-tokenisation rule is not Qwen2's is refused instead of approximated.

use std::path::Path;

use iara_data::tokenizer::BpeTokenizer;

use crate::json::Json;

/// `pre_tokenizer.Split.pattern` of Qwen2 and Qwen2.5.
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Load `tokenizer.json` from a model directory.
pub fn load(model_dir: &Path) -> Result<BpeTokenizer, String> {
    let path = model_dir.join("tokenizer.json");
    let at = |e: String| format!("{}: {e}", path.display());
    let root = Json::parse(&std::fs::read_to_string(&path).map_err(|e| at(e.to_string()))?).map_err(at)?;
    let pattern = root.get("pre_tokenizer").and_then(|p| p.get("pretokenizers")).and_then(|p| p.as_arr())
        .and_then(|v| v.iter().find_map(|s| s.get("pattern")?.get("Regex")?.as_str()));
    if pattern != Some(QWEN2_PATTERN) {
        return Err(at(format!("the pre-tokeniser is not Qwen2's (found {pattern:?})")));
    }
    BpeTokenizer::from_file(&path.to_string_lossy()).map_err(|e| at(e.to_string()))
}

/// Whether `text` has combining diacritical marks. The tokenizer expects
/// composed (NFC) text and does not normalise.
pub fn has_combining_marks(text: &str) -> bool {
    text.chars().any(|c| ('\u{300}'..='\u{36f}').contains(&c))
}
