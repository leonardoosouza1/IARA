//! A strict JSON reader for request bodies, and string escaping for answers.

/// A JSON value.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    /// `null`
    Null,
    /// `true` or `false`
    Bool(bool),
    /// Integers that fit, without rounding.
    Int(i64),
    /// Any other number.
    Num(f64),
    /// A string.
    Str(String),
    /// An array.
    List(Vec<Json>),
    /// An object; a repeated key keeps its last value.
    Object(Vec<(String, Json)>),
}

/// Deepest nesting accepted: the reader is recursive.
const MAX_DEPTH: usize = 32;

impl Json {
    /// Read a whole document.
    pub fn parse(text: &str) -> Result<Json, String> {
        let mut r = Reader { b: text.as_bytes(), text, at: 0 };
        let v = r.value(0)?;
        r.space();
        if r.at < r.b.len() { Err(r.fail("text after the end")) } else { Ok(v) }
    }

    /// Member of an object; `null` counts as missing.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(m) => m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v).filter(|v| **v != Json::Null),
            _ => None,
        }
    }

    /// A string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    /// A number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Int(i) => Some(*i as f64),
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }

    /// An integer.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(i) => Some(*i),
            Json::Num(n) if n.fract() == 0.0 && n.abs() < 9e15 => Some(*n as i64),
            _ => None,
        }
    }

    /// `true` or `false`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// An array.
    pub fn as_list(&self) -> Option<&[Json]> {
        match self {
            Json::List(l) => Some(l),
            _ => None,
        }
    }
}

/// `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?` (RFC 8259).
fn json_number(s: &[u8]) -> bool {
    let digits = |s: &[u8], at: &mut usize| { let from = *at; while s.get(*at).is_some_and(u8::is_ascii_digit) { *at += 1; } *at - from };
    let mut at = usize::from(s.first() == Some(&b'-'));
    match s.get(at) {
        Some(b'0') => at += 1,
        Some(b'1'..=b'9') => { digits(s, &mut at); }
        _ => return false,
    }
    if s.get(at) == Some(&b'.') {
        at += 1;
        if digits(s, &mut at) == 0 { return false; }
    }
    if matches!(s.get(at), Some(b'e' | b'E')) {
        at += 1;
        if matches!(s.get(at), Some(b'+' | b'-')) { at += 1; }
        if digits(s, &mut at) == 0 { return false; }
    }
    at == s.len()
}

struct Reader<'a> {
    b: &'a [u8],
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn fail(&self, what: &str) -> String {
        format!("invalid JSON at byte {}: {what}", self.at)
    }

    fn space(&mut self) {
        while matches!(self.b.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn eat(&mut self, c: u8) -> bool {
        self.space();
        let hit = self.b.get(self.at) == Some(&c);
        self.at += hit as usize;
        hit
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err(self.fail("nested too deeply"));
        }
        self.space();
        match self.b.get(self.at) {
            Some(b'{') => {
                self.at += 1;
                let mut m = Vec::new();
                if self.eat(b'}') {
                    return Ok(Json::Object(m));
                }
                loop {
                    self.space();
                    if self.b.get(self.at) != Some(&b'"') {
                        return Err(self.fail("a key is expected"));
                    }
                    let k = self.string()?;
                    if !self.eat(b':') {
                        return Err(self.fail("':' is expected"));
                    }
                    m.push((k, self.value(depth + 1)?));
                    if self.eat(b'}') {
                        return Ok(Json::Object(m));
                    }
                    if !self.eat(b',') {
                        return Err(self.fail("',' or '}' is expected"));
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                let mut l = Vec::new();
                if self.eat(b']') {
                    return Ok(Json::List(l));
                }
                loop {
                    l.push(self.value(depth + 1)?);
                    if self.eat(b']') {
                        return Ok(Json::List(l));
                    }
                    if !self.eat(b',') {
                        return Err(self.fail("',' or ']' is expected"));
                    }
                }
            }
            Some(b'"') => self.string().map(Json::Str),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => {
                for (word, v) in [("true", Json::Bool(true)), ("false", Json::Bool(false)), ("null", Json::Null)] {
                    if self.b[self.at.min(self.b.len())..].starts_with(word.as_bytes()) {
                        self.at += word.len();
                        return Ok(v);
                    }
                }
                Err(self.fail("a value is expected"))
            }
        }
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.at;
        while matches!(self.b.get(self.at), Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')) {
            self.at += 1;
        }
        let s = &self.text[start..self.at];
        if !json_number(s.as_bytes()) {
            return Err(self.fail("not a JSON number"));
        }
        if let Ok(i) = s.parse::<i64>() {
            return Ok(Json::Int(i));
        }
        s.parse::<f64>().ok().filter(|n| n.is_finite()).map(Json::Num).ok_or_else(|| self.fail("not a number"))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let s = self.b.get(self.at..self.at + 4).filter(|s| s.iter().all(u8::is_ascii_hexdigit));
        let s = s.and_then(|s| std::str::from_utf8(s).ok()).ok_or_else(|| self.fail("four hex digits are expected"))?;
        self.at += 4;
        u32::from_str_radix(s, 16).map_err(|e| e.to_string())
    }

    fn string(&mut self) -> Result<String, String> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let start = self.at;
            while self.b.get(self.at).is_some_and(|c| *c != b'"' && *c != b'\\' && *c >= 0x20) {
                self.at += 1;
            }
            out.push_str(&self.text[start..self.at]);
            match self.b.get(self.at) {
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 2;
                    match self.b.get(self.at - 1) {
                        Some(b'n') => out.push('\n'),
                        Some(b't') => out.push('\t'),
                        Some(b'r') => out.push('\r'),
                        Some(b'b') => out.push('\u{8}'),
                        Some(b'f') => out.push('\u{C}'),
                        Some(c @ (b'"' | b'\\' | b'/')) => out.push(*c as char),
                        Some(b'u') => {
                            let mut c = self.hex4()?;
                            if (0xD800..0xDC00).contains(&c) && self.b.get(self.at..self.at + 2) == Some(b"\\u") {
                                let back = self.at;
                                self.at += 2;
                                let low = self.hex4()?;
                                if (0xDC00..0xE000).contains(&low) {
                                    c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
                                } else {
                                    self.at = back;
                                }
                            }
                            // A surrogate without its partner is no character.
                            out.push(char::from_u32(c).unwrap_or('\u{FFFD}'));
                        }
                        _ => return Err(self.fail("unknown escape")),
                    }
                }
                _ => return Err(self.fail("unfinished string")),
            }
        }
    }
}

/// Append `s` as a JSON string with quotes. The result is also safe inside HTML and SSE.
pub fn quote(s: &str, out: &mut String) {
    use std::fmt::Write;
    out.push('"');
    let mut start = 0;
    for (i, c) in s.char_indices() {
        let short = match c {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            '\0'..='\x1F' | '\x7F' | '<' | '\u{2028}' | '\u{2029}' => "",
            _ => continue,
        };
        out.push_str(&s[start..i]);
        out.push_str(short);
        if short.is_empty() {
            let _ = write!(out, "\\u{:04x}", c as u32);
        }
        start = i + c.len_utf8();
    }
    out.push_str(&s[start..]);
    out.push('"');
}

/// `s` as a JSON string with quotes.
pub fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    quote(s, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_clients_send() {
        let j = Json::parse(r#" {"a": [1, -2.5e1, true, null], "s": "x\"\u00e7\ud83d\ude80\n", "a": {"b": ""}, "big": 18446744073709551615} "#).unwrap();
        assert_eq!(j.get("s").unwrap().as_str(), Some("x\"ç🚀\n"));
        assert_eq!(j.get("a").unwrap().get("b").unwrap().as_str(), Some(""));
        assert_eq!(Json::parse("[1, 2.0, 2.5]").unwrap().as_list().unwrap().iter().map(Json::as_i64).collect::<Vec<_>>(), [Some(1), Some(2), None]);
        assert!(j.get("big").unwrap().as_f64().unwrap() > 1e19 && j.get("none").is_none());
    }

    #[test]
    fn refuses_the_rest() {
        let deep = "[".repeat(100_000);
        for bad in ["", "{", "{\"a\" 1}", "[1,]", "{\"a\":1,}", "01", "1e999", "-", "\"a", "\"\\x\"", "\"\\u12\"", "\"\n\"", "nul", "1 2", "{a:1}", "\"\\", &deep] {
            assert!(Json::parse(bad).is_err(), "{}", &bad[..bad.len().min(20)]);
        }
        // Every truncation of a valid document is an error, never a panic.
        let full = r#"{"k":[1,"aç\u00e7",{"x":false}],"y":-1.5}"#;
        for n in (0..full.len()).filter(|n| full.is_char_boundary(*n)) {
            assert!(Json::parse(&full[..n]).is_err());
        }
    }

    #[test]
    fn quoting_survives_a_round_trip() {
        let s = "a\"\\\n\r\t\u{1}\u{7f}</script>\u{2028}é🚀";
        assert_eq!(Json::parse(&quoted(s)).unwrap(), Json::Str(s.into()));
        assert!(!quoted(s).contains('<') && !quoted(s).contains('\n'));
    }
}
