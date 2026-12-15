//! Tokenizer trait and byte-level identity tokenizer.
//!
//! The byte tokenizer maps each byte (0..=255) to its own token ID, giving
//! a vocabulary of exactly 256. This is the foundation of the IARA byte
//! substrate thesis: every text is UTF-8 bytes, no BPE needed.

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
}
