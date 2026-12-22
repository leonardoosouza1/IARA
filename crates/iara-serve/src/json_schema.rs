//! JSON schema → GBNF grammar, a port of llama.cpp's `common/json-schema-to-grammar.cpp`.
//! Derived from llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors); licence text in
//! `tests/fixtures/grammar/LICENSE-llama.cpp`.
//!
//! Supported: `type` (object, array, string, number, integer, boolean, null, and lists of
//! types), `properties` + `required` (properties keep their declared order; optional ones may be
//! skipped), `additionalProperties` (false / true / schema), `items` / `prefixItems`,
//! `minItems` / `maxItems`, `enum`, `const`, `oneOf` / `anyOf`, `allOf` (object merge and enum
//! intersection, as llama.cpp), local `$ref` to `#/definitions/...`, `#/$defs/...` or any local
//! JSON pointer, string `minLength` / `maxLength`, `pattern` (the regex subset llama.cpp
//! translates), `format` date / time / date-time / uuid, and integer `minimum` / `maximum` /
//! `exclusiveMinimum` / `exclusiveMaximum`. Remote `$ref` is refused.
//!
//! Rule names and the output text match llama.cpp, so its expected grammars compare equal.
//! Every produced grammar is checked with [`crate::grammar::Grammar::parse`] before it is
//! returned, so the result always loads.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::grammar::{Grammar, GrammarError};
use crate::json::Json;

/// Deepest schema recursion accepted (nested schemas plus `$ref` chains).
const MAX_VISIT_DEPTH: usize = 256;

/// Most JSON values (objects, lists, scalars) a schema may hold.
pub const MAX_SCHEMA_NODES: usize = 20_000;

/// Most members of one object or items of one list in a schema (`properties`, `enum`, `allOf`, `type`, ...).
pub const MAX_SCHEMA_FAN_OUT: usize = 1_000;

/// Work budget of one conversion: values copied (one unit per value plus one per string byte)
/// and grammar text produced. A schema that needs more is refused, never half converted.
pub const MAX_CONVERSION_WORK: usize = 16 << 20;

/// Longest `pattern` accepted, in bytes (llama.cpp-sized schemas stay far below it).
pub const MAX_PATTERN: usize = 4096;

/// Most bytes of grammar text one conversion may produce.
pub const MAX_GRAMMAR_OUTPUT: usize = 1 << 20;

const SPACE_RULE: &str = r#"| " " | "\n"{1,2} [ \t]{0,20}"#;

/// Grammar for any JSON value (whitespace allowed between tokens, none before the value).
pub fn json_grammar() -> &'static str {
    concat!(
        "array ::= \"[\" space ( value (\",\" space value)* )? \"]\" space\n",
        "boolean ::= (\"true\" | \"false\") space\n",
        "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})\n",
        "decimal-part ::= [0-9]{1,16}\n",
        "integral-part ::= [0] | [1-9] [0-9]{0,15}\n",
        "null ::= \"null\" space\n",
        "number ::= (\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)? space\n",
        "object ::= \"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? \"}\" space\n",
        "root ::= value\n",
        "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n",
        "string ::= \"\\\"\" char* \"\\\"\" space\n",
        "value ::= object | array | string | number | boolean | null\n",
    )
}

/// Grammar for any JSON object: what OpenAI `response_format: {"type": "json_object"}` means
/// (and what llama.cpp's server generates for it, the schema `{}`).
pub fn json_object_grammar() -> &'static str {
    concat!(
        "array ::= \"[\" space ( value (\",\" space value)* )? \"]\" space\n",
        "boolean ::= (\"true\" | \"false\") space\n",
        "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})\n",
        "decimal-part ::= [0-9]{1,16}\n",
        "integral-part ::= [0] | [1-9] [0-9]{0,15}\n",
        "null ::= \"null\" space\n",
        "number ::= (\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)? space\n",
        "object ::= \"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? \"}\" space\n",
        "root ::= object\n",
        "space ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n",
        "string ::= \"\\\"\" char* \"\\\"\" space\n",
        "value ::= object | array | string | number | boolean | null\n",
    )
}

/// Converts a JSON schema to GBNF text with start rule `root`. Errors on unsupported or invalid
/// schemas (unknown types, remote `$ref`, unsupported regex syntax, limits of the grammar parser).
pub fn json_schema_to_grammar(schema: &Json) -> Result<String, GrammarError> {
    check_schema_size(schema)?;
    let mut c = Converter { budget: MAX_CONVERSION_WORK, ..Converter::default() };
    c.rules.insert("space".into(), SPACE_RULE.into());
    c.resolve_refs(schema);
    c.visit(schema, "");
    if !c.errors.is_empty() {
        let mut m = c.errors.join("; ");
        if m.len() > 300 {
            let mut cut = 300;
            while !m.is_char_boundary(cut) {
                cut -= 1;
            }
            m.truncate(cut);
            m.push_str("...");
        }
        return Err(err(format!("JSON schema conversion failed: {m}")));
    }
    let mut out = String::new();
    for (k, v) in &c.rules {
        out.push_str(k);
        out.push_str(" ::= ");
        out.push_str(v);
        out.push('\n');
    }
    if let Err(e) = Grammar::parse(&out) {
        return Err(err(format!("schema produced an unusable grammar: {}", e.message)));
    }
    Ok(out)
}

/// Parses `schema_text` as JSON, then [`json_schema_to_grammar`].
pub fn json_schema_str_to_grammar(schema_text: &str) -> Result<String, GrammarError> {
    let schema = Json::parse(schema_text).map_err(|e| err(format!("invalid JSON schema: {e}")))?;
    json_schema_to_grammar(&schema)
}

fn err(message: String) -> GrammarError {
    GrammarError { message }
}

/// Refuses schemas beyond [`MAX_SCHEMA_NODES`] values or with an object or list wider than
/// [`MAX_SCHEMA_FAN_OUT`], before any conversion work (an iterative walk: no recursion).
fn check_schema_size(schema: &Json) -> Result<(), GrammarError> {
    let mut todo = vec![schema];
    let mut nodes = 0usize;
    while let Some(j) = todo.pop() {
        nodes += 1;
        if nodes > MAX_SCHEMA_NODES {
            return Err(err(format!("JSON schema too large (more than {MAX_SCHEMA_NODES} values)")));
        }
        match j {
            Json::List(l) => {
                if l.len() > MAX_SCHEMA_FAN_OUT {
                    return Err(err(format!("JSON schema list with more than {MAX_SCHEMA_FAN_OUT} items")));
                }
                todo.extend(l.iter());
            }
            Json::Object(m) => {
                if m.len() > MAX_SCHEMA_FAN_OUT {
                    return Err(err(format!("JSON schema object with more than {MAX_SCHEMA_FAN_OUT} members")));
                }
                todo.extend(m.iter().map(|(_, v)| v));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Cost of copying `j` (values plus string bytes), counted up to `cap` (iterative).
fn copy_cost(j: &Json, cap: usize) -> usize {
    let mut todo = vec![j];
    let mut cost = 0usize;
    while let Some(j) = todo.pop() {
        cost += 1;
        match j {
            Json::Str(s) => cost += s.len(),
            Json::List(l) => todo.extend(l.iter()),
            Json::Object(m) => {
                for (k, v) in m {
                    cost += k.len();
                    todo.push(v);
                }
            }
            _ => {}
        }
        if cost > cap {
            break;
        }
    }
    cost
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

/// Member of an object, `null` included (unlike `Json::get`).
fn field<'a>(j: &'a Json, key: &str) -> Option<&'a Json> {
    match j {
        Json::Object(m) => m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn has(j: &Json, key: &str) -> bool {
    field(j, key).is_some()
}

/// Object entries in order, a repeated key counted once with its last value (linear time).
fn entries(j: &Json) -> Vec<(&str, &Json)> {
    let mut out: Vec<(&str, &Json)> = Vec::new();
    if let Json::Object(m) = j {
        let mut at: HashMap<&str, usize> = HashMap::with_capacity(m.len());
        for (k, v) in m {
            match at.get(k.as_str()) {
                Some(&i) => out[i].1 = v,
                None => {
                    at.insert(k, out.len());
                    out.push((k, v));
                }
            }
        }
    }
    out
}

fn is_str(j: Option<&Json>, s: &str) -> bool {
    matches!(j, Some(Json::Str(v)) if v == s)
}

/// Compact serialisation identical to nlohmann::json `dump()` (non-ASCII kept as is).
fn dump(j: &Json) -> String {
    let mut out = String::new();
    dump_into(j, &mut out);
    out
}

fn dump_into(j: &Json, out: &mut String) {
    match j {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(i) => out.push_str(&i.to_string()),
        Json::Num(n) => out.push_str(&dump_f64(*n)),
        Json::Str(s) => dump_str(s, out),
        Json::List(l) => {
            out.push('[');
            for (i, v) in l.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                dump_into(v, out);
            }
            out.push(']');
        }
        Json::Object(_) => {
            out.push('{');
            for (i, (k, v)) in entries(j).into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                dump_str(k, out);
                out.push(':');
                dump_into(v, out);
            }
            out.push('}');
        }
    }
}

fn dump_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// nlohmann's shortest round-trip float format (`dtoa_impl::format_buffer`).
fn dump_f64(v: f64) -> String {
    if !v.is_finite() {
        return "null".into();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let sci = format!("{:e}", v.abs()); // e.g. "1.2345e-5"
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let digits: String = mant.chars().filter(char::is_ascii_digit).collect();
    let exp: i32 = exp.parse().unwrap_or(0);
    let k = digits.len() as i32;
    let n = exp + 1; // position of the decimal point
    let mut s = String::new();
    if v < 0.0 {
        s.push('-');
    }
    if k <= n && n <= 15 {
        s.push_str(&digits);
        s.push_str(&"0".repeat((n - k) as usize));
        s.push_str(".0");
    } else if 0 < n && n <= 15 {
        s.push_str(&digits[..n as usize]);
        s.push('.');
        s.push_str(&digits[n as usize..]);
    } else if -4 < n && n <= 0 {
        s.push_str("0.");
        s.push_str(&"0".repeat((-n) as usize));
        s.push_str(&digits);
    } else {
        s.push_str(&digits[..1]);
        if k > 1 {
            s.push('.');
            s.push_str(&digits[1..]);
        }
        let e = n - 1;
        s.push('e');
        s.push(if e < 0 { '-' } else { '+' });
        let a = e.unsigned_abs();
        if a < 10 {
            s.push('0');
        }
        s.push_str(&a.to_string());
    }
    s
}

/// GBNF string literal: escapes `\r`, `\n`, `"` and `\`.
fn format_literal(literal: &str) -> String {
    let mut out = String::with_capacity(literal.len() + 2);
    out.push('"');
    for ch in literal.chars() {
        match ch {
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Replaces every run of characters outside `[a-zA-Z0-9-]` with one `-`.
fn sanitize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut in_run = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            out.push(ch);
            in_run = false;
        } else if !in_run {
            out.push('-');
            in_run = true;
        }
    }
    out
}

/// A character inside a GBNF class `[...]`, escaped when it has a meaning there.
fn class_char(c: char, out: &mut String) {
    match c {
        '\\' | ']' | '-' | '^' | '[' => out.push_str(&format!("\\x{:02X}", c as u32)),
        c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02X}", c as u32)),
        c => out.push(c),
    }
}

// ---------------------------------------------------------------------------
// Built-in rules
// ---------------------------------------------------------------------------

struct Builtin {
    content: &'static str,
    deps: &'static [&'static str],
}

fn primitive_rule(name: &str) -> Option<Builtin> {
    let b = |content, deps| Some(Builtin { content, deps });
    match name {
        "boolean" => b(r#"("true" | "false") space"#, &[]),
        "decimal-part" => b(r#"[0-9]{1,16}"#, &[]),
        "integral-part" => b(r#"[0] | [1-9] [0-9]{0,15}"#, &[]),
        "number" => b(
            r#"("-"? integral-part) ("." decimal-part)? ([eE] [-+]? integral-part)? space"#,
            &["integral-part", "decimal-part"],
        ),
        "integer" => b(r#"("-"? integral-part) space"#, &["integral-part"]),
        "value" => b(
            r#"object | array | string | number | boolean | null"#,
            &["object", "array", "string", "number", "boolean", "null"],
        ),
        "object" => b(
            r#""{" space ( string ":" space value ("," space string ":" space value)* )? "}" space"#,
            &["string", "value"],
        ),
        "array" => b(r#""[" space ( value ("," space value)* )? "]" space"#, &["value"]),
        "uuid" => b(
            r#""\"" [0-9a-fA-F]{8} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{12} "\"" space"#,
            &[],
        ),
        "char" => b(r#"[^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})"#, &[]),
        "string" => b(r#""\"" char* "\"" space"#, &["char"]),
        "null" => b(r#""null" space"#, &[]),
        _ => None,
    }
}

fn format_rule(name: &str) -> Option<Builtin> {
    let b = |content, deps| Some(Builtin { content, deps });
    match name {
        "date" => b(r#"[0-9]{4} "-" ( "0" [1-9] | "1" [0-2] ) "-" ( "0" [1-9] | [1-2] [0-9] | "3" [0-1] )"#, &[]),
        "time" => b(
            r#"([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9] ":" [0-5] [0-9] ( "." [0-9]{3} )? ( "Z" | ( "+" | "-" ) ( [01] [0-9] | "2" [0-3] ) ":" [0-5] [0-9] )"#,
            &[],
        ),
        "date-time" => b(r#"date "T" time"#, &["date", "time"]),
        "date-string" => b(r#""\"" date "\"" space"#, &["date"]),
        "time-string" => b(r#""\"" time "\"" space"#, &["time"]),
        "date-time-string" => b(r#""\"" date-time "\"" space"#, &["date-time"]),
        _ => None,
    }
}

fn is_reserved_name(name: &str) -> bool {
    name == "root" || primitive_rule(name).is_some() || format_rule(name).is_some()
}

// ---------------------------------------------------------------------------
// Repetition and integer ranges
// ---------------------------------------------------------------------------

/// `build_repetition`; `max_items` `None` = unbounded.
fn build_repetition(item_rule: &str, min_items: u64, max_items: Option<u64>, separator_rule: &str) -> String {
    if max_items == Some(0) {
        return String::new();
    }
    if min_items == 0 && max_items == Some(1) {
        return format!("{item_rule}?");
    }
    if separator_rule.is_empty() {
        if min_items == 1 && max_items.is_none() {
            return format!("{item_rule}+");
        }
        if min_items == 0 && max_items.is_none() {
            return format!("{item_rule}*");
        }
        return format!("{item_rule}{{{min_items},{}}}", max_items.map(|m| m.to_string()).unwrap_or_default());
    }
    let inner = build_repetition(
        &format!("({separator_rule} {item_rule})"),
        min_items.saturating_sub(1),
        max_items.map(|m| m - 1),
        "",
    );
    let result = format!("{item_rule} {inner}");
    if min_items == 0 { format!("({result})?") } else { result }
}

fn digit_range(out: &mut String, from: u8, to: u8) {
    out.push('[');
    out.push(from as char);
    if from != to {
        out.push('-');
        out.push(to as char);
    }
    out.push(']');
}

fn more_digits(out: &mut String, min_digits: i64, max_digits: i64) {
    out.push_str("[0-9]");
    if min_digits == max_digits && min_digits == 1 {
        return;
    }
    out.push('{');
    out.push_str(&min_digits.to_string());
    if max_digits != min_digits {
        out.push(',');
        out.push_str(&max_digits.to_string());
    }
    out.push('}');
}

fn uniform_range(out: &mut String, from: &[u8], to: &[u8]) {
    let mut i = 0;
    while i < from.len() && i < to.len() && from[i] == to[i] {
        i += 1;
    }
    if i > 0 {
        out.push('"');
        out.push_str(&String::from_utf8_lossy(&from[..i]));
        out.push('"');
    }
    if i < from.len() && i < to.len() {
        if i > 0 {
            out.push(' ');
        }
        let sub_len = from.len() - i - 1;
        if sub_len > 0 {
            let from_sub = &from[i + 1..];
            let to_sub = &to[i + 1..];
            let zeros = vec![b'0'; sub_len];
            let nines = vec![b'9'; sub_len];
            let mut to_reached = false;
            out.push('(');
            if from_sub == zeros.as_slice() {
                digit_range(out, from[i], to[i] - 1);
                out.push(' ');
                more_digits(out, sub_len as i64, sub_len as i64);
            } else {
                out.push('[');
                out.push(from[i] as char);
                out.push_str("] (");
                uniform_range(out, from_sub, &nines);
                out.push(')');
                if from[i] < to[i] - 1 {
                    out.push_str(" | ");
                    if to_sub == nines.as_slice() {
                        digit_range(out, from[i] + 1, to[i]);
                        to_reached = true;
                    } else {
                        digit_range(out, from[i] + 1, to[i] - 1);
                    }
                    out.push(' ');
                    more_digits(out, sub_len as i64, sub_len as i64);
                }
            }
            if !to_reached {
                out.push_str(" | ");
                digit_range(out, to[i], to[i]);
                out.push(' ');
                uniform_range(out, &zeros, to_sub);
            }
            out.push(')');
        } else {
            out.push('[');
            out.push(from[i] as char);
            out.push('-');
            out.push(to[i] as char);
            out.push(']');
        }
    }
}

/// `build_min_max_int`: GBNF for the decimal integers in `[min, max]` (`None` = unbounded).
fn build_min_max_int(
    min: Option<i64>,
    max: Option<i64>,
    out: &mut String,
    decimals_left: i64,
    top_level: bool,
) -> Result<(), String> {
    let neg = |v: i64| v.checked_neg().ok_or_else(|| "integer bound out of range".to_string());
    if let (Some(mut min_value), Some(max_value)) = (min, max) {
        if min_value < 0 && max_value < 0 {
            out.push_str("\"-\" (");
            build_min_max_int(Some(neg(max_value)?), Some(neg(min_value)?), out, decimals_left, true)?;
            out.push(')');
            return Ok(());
        }
        if min_value < 0 {
            out.push_str("\"-\" (");
            build_min_max_int(Some(0), Some(neg(min_value)?), out, decimals_left, true)?;
            out.push_str(") | ");
            min_value = 0;
        }
        let mut min_s = min_value.to_string().into_bytes();
        let max_s = max_value.to_string().into_bytes();
        for digits in min_s.len()..max_s.len() {
            uniform_range(out, &min_s, &vec![b'9'; digits]);
            min_s = std::iter::once(b'1').chain(std::iter::repeat_n(b'0', digits)).collect();
            out.push_str(" | ");
        }
        uniform_range(out, &min_s, &max_s);
        return Ok(());
    }
    let less_decimals = (decimals_left - 1).max(1);
    if let Some(min_value) = min {
        if min_value < 0 {
            out.push_str("\"-\" (");
            build_min_max_int(None, Some(neg(min_value)?), out, decimals_left, false)?;
            out.push_str(") | [0] | [1-9] ");
            more_digits(out, 0, decimals_left - 1);
        } else if min_value == 0 {
            if top_level {
                out.push_str("[0] | [1-9] ");
                more_digits(out, 0, less_decimals);
            } else {
                more_digits(out, 1, decimals_left);
            }
        } else if min_value <= 9 {
            let c = b'0' + min_value as u8;
            let range_start = if top_level { b'1' } else { b'0' };
            if c > range_start {
                digit_range(out, range_start, c - 1);
                out.push(' ');
                more_digits(out, 1, less_decimals);
                out.push_str(" | ");
            }
            digit_range(out, c, b'9');
            out.push(' ');
            more_digits(out, 0, less_decimals);
        } else {
            let min_s = min_value.to_string().into_bytes();
            let len = min_s.len() as i64;
            let c = min_s[0];
            if c > b'1' {
                digit_range(out, if top_level { b'1' } else { b'0' }, c - 1);
                out.push(' ');
                more_digits(out, len, less_decimals);
                out.push_str(" | ");
            }
            digit_range(out, c, c);
            out.push_str(" (");
            let rest: i64 = String::from_utf8_lossy(&min_s[1..]).parse().unwrap_or(0);
            build_min_max_int(Some(rest), None, out, less_decimals, false)?;
            out.push(')');
            if c < b'9' {
                out.push_str(" | ");
                digit_range(out, c + 1, b'9');
                out.push(' ');
                more_digits(out, len - 1, less_decimals);
            }
        }
        return Ok(());
    }
    if let Some(max_value) = max {
        if max_value >= 0 {
            if top_level {
                out.push_str("\"-\" [1-9] ");
                more_digits(out, 0, less_decimals);
                out.push_str(" | ");
            }
            build_min_max_int(Some(0), Some(max_value), out, decimals_left, true)?;
        } else {
            out.push_str("\"-\" (");
            build_min_max_int(Some(neg(max_value)?), None, out, decimals_left, false)?;
            out.push(')');
        }
        return Ok(());
    }
    Err("at least one of minimum or maximum must be set".into())
}

// ---------------------------------------------------------------------------
// Converter
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Converter {
    rules: BTreeMap<String, String>,
    refs: HashMap<String, Json>,
    refs_being_resolved: HashSet<String>,
    errors: Vec<String>,
    depth: usize,
    /// Work units left (see [`MAX_CONVERSION_WORK`]).
    budget: usize,
    /// Bytes of grammar text produced so far.
    output: usize,
}

/// Regex characters that are not literals.
fn non_literal(c: char) -> bool {
    matches!(c, '|' | '.' | '(' | ')' | '[' | ']' | '{' | '}' | '*' | '+' | '?')
}

fn escaped_in_regex_not_in_literal(c: char) -> bool {
    matches!(c, '^' | '$' | '.' | '[' | ']' | '(' | ')' | '|' | '{' | '}' | '*' | '+' | '?')
}

fn to_rule(item: &(String, bool)) -> String {
    if item.1 { format!("\"{}\"", item.0) } else { item.0.clone() }
}

/// Merges consecutive literals of a regex sequence and joins it with spaces.
fn join_seq(seq: Vec<(String, bool)>) -> (String, bool) {
    let mut ret: Vec<(String, bool)> = Vec::new();
    let mut literal = String::new();
    for item in seq {
        if item.1 {
            literal.push_str(&item.0);
        } else {
            if !literal.is_empty() {
                ret.push((std::mem::take(&mut literal), true));
            }
            ret.push(item);
        }
    }
    if !literal.is_empty() {
        ret.push((literal, true));
    }
    (ret.iter().map(to_rule).collect::<Vec<_>>().join(" "), false)
}

/// Parses the leading integer of `s` like C++ `std::stoi` (leading spaces, optional sign).
fn stoi(s: &str) -> Option<i64> {
    let t = s.trim_start();
    let (neg, digits) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let end = digits.find(|c: char| !c.is_ascii_digit()).unwrap_or(digits.len());
    if end == 0 {
        return None;
    }
    let v: i64 = digits[..end].parse().ok()?;
    Some(if neg { -v } else { v })
}

struct Pattern {
    chars: Vec<char>,
    i: usize,
    name: String,
    sub_rule_ids: HashMap<String, String>,
    sub_rule_count: usize,
}

impl Converter {
    /// Spends `units` of the work budget; false (and one error) once it is exhausted.
    fn charge(&mut self, units: usize) -> bool {
        if units > self.budget {
            if self.budget > 0 || self.errors.is_empty() {
                self.errors.push(format!("JSON schema needs too much work to convert (budget {MAX_CONVERSION_WORK})"));
            }
            self.budget = 0;
            return false;
        }
        self.budget -= units;
        true
    }

    /// Charges the copy of `j`; false when the budget is exhausted.
    fn charge_copy(&mut self, j: &Json) -> bool {
        let cost = copy_cost(j, self.budget.saturating_add(1));
        self.charge(cost)
    }

    fn add_rule(&mut self, name: &str, rule: &str) -> String {
        self.output = self.output.saturating_add(name.len() + rule.len() + 6);
        if self.output > MAX_GRAMMAR_OUTPUT {
            if self.errors.is_empty() {
                self.errors.push(format!("JSON schema produces more than {MAX_GRAMMAR_OUTPUT} bytes of grammar"));
            }
            return String::new();
        }
        if !self.charge(name.len() + rule.len()) {
            return String::new();
        }
        let esc = sanitize_name(name);
        match self.rules.get(&esc) {
            None => {
                self.rules.insert(esc.clone(), rule.to_string());
                return esc;
            }
            Some(r) if r == rule => return esc,
            _ => {}
        }
        let mut i = 0;
        while let Some(r) = self.rules.get(&format!("{esc}{i}")) {
            if r == rule {
                break;
            }
            i += 1;
        }
        let key = format!("{esc}{i}");
        self.rules.insert(key.clone(), rule.to_string());
        key
    }

    fn add_primitive(&mut self, name: &str, rule: &Builtin) -> String {
        let n = self.add_rule(name, rule.content);
        for dep in rule.deps {
            let Some(dep_rule) = primitive_rule(dep).or_else(|| format_rule(dep)) else {
                self.errors.push(format!("rule {dep} not known"));
                continue;
            };
            if !self.rules.contains_key(*dep) {
                self.add_primitive(dep, &dep_rule);
            }
        }
        n
    }

    /// Collects the targets of local `$ref`s (llama.cpp `resolve_refs` without fetching).
    fn resolve_refs(&mut self, root: &Json) {
        let mut todo = vec![root];
        while let Some(n) = todo.pop() {
            match n {
                Json::List(l) => todo.extend(l.iter()),
                Json::Object(_) => {
                    if let Some(r) = field(n, "$ref") {
                        let Json::Str(r) = r else {
                            self.errors.push("$ref must be a string".into());
                            continue;
                        };
                        if self.refs.contains_key(r) {
                            continue;
                        }
                        if !r.starts_with("#/") {
                            self.errors.push(format!("unsupported $ref (only local '#/...' references): {r}"));
                            continue;
                        }
                        let mut target = root;
                        let mut ok = true;
                        for sel in r[1..].split('/').skip(1) {
                            match target {
                                Json::Object(_) if has(target, sel) => target = field(target, sel).unwrap_or(&Json::Null),
                                Json::List(l) => match sel.parse::<usize>().ok().and_then(|i| l.get(i)) {
                                    Some(t) => target = t,
                                    None => {
                                        ok = false;
                                        break;
                                    }
                                },
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            if !self.charge_copy(target) {
                                return;
                            }
                            self.refs.insert(r.clone(), target.clone());
                        } else {
                            self.errors.push(format!("error resolving ref {r}"));
                        }
                    } else {
                        for (_, v) in entries(n) {
                            todo.push(v);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn resolve_ref(&mut self, r: &str) -> String {
        let fragment = match r.find('#') {
            Some(p) => &r[p + 1..],
            None => r,
        };
        let mut ref_name = format!("ref{}", sanitize_name(fragment));
        if !self.rules.contains_key(&ref_name) && !self.refs_being_resolved.contains(r) {
            if let Some(t) = self.refs.get(r) {
                let cost = copy_cost(t, self.budget.saturating_add(1));
                if !self.charge(cost) {
                    return ref_name;
                }
            }
            let Some(resolved) = self.refs.get(r).cloned() else {
                self.errors.push(format!("unresolved $ref {r}"));
                return ref_name;
            };
            self.refs_being_resolved.insert(r.to_string());
            ref_name = self.visit(&resolved, &ref_name);
            self.refs_being_resolved.remove(r);
        }
        ref_name
    }

    fn generate_union_rule(&mut self, name: &str, alts: &[Json]) -> String {
        let mut rules = Vec::with_capacity(alts.len());
        for (i, alt) in alts.iter().enumerate() {
            let sub = format!("{name}{}{i}", if name.is_empty() { "alternative-" } else { "-" });
            rules.push(self.visit(alt, &sub));
        }
        rules.join(" | ")
    }

    /// llama.cpp `_not_strings`: a JSON string that is none of `strings`.
    fn not_strings(&mut self, strings: &[String]) -> String {
        #[derive(Default)]
        struct Node {
            children: BTreeMap<char, Node>,
            end: bool,
        }
        let mut trie = Node::default();
        for s in strings {
            let mut node = &mut trie;
            for ch in s.chars() {
                node = node.children.entry(ch).or_default();
            }
            node.end = true;
        }
        let char_rule = self.add_primitive("char", &primitive_rule("char").expect("builtin"));
        fn visit(node: &Node, char_rule: &str, out: &mut String) {
            let mut rejects = String::new();
            let mut first = true;
            for (ch, child) in &node.children {
                class_char(*ch, &mut rejects);
                if first {
                    first = false;
                } else {
                    out.push_str(" | ");
                }
                out.push('[');
                class_char(*ch, out);
                out.push(']');
                if !child.children.is_empty() {
                    out.push_str(" (");
                    visit(child, char_rule, out);
                    out.push(')');
                } else if child.end {
                    out.push(' ');
                    out.push_str(char_rule);
                    out.push('+');
                }
            }
            if !node.children.is_empty() {
                if !first {
                    out.push_str(" | ");
                }
                out.push_str("[^\"");
                out.push_str(&rejects);
                out.push_str("] ");
                out.push_str(char_rule);
                out.push('*');
            }
        }
        let mut out = String::from("[\"] ( ");
        visit(&trie, &char_rule, &mut out);
        out.push_str(" )");
        if !trie.end {
            out.push('?');
        }
        out.push_str(" [\"] space");
        out
    }

    fn build_object_rule(
        &mut self,
        properties: &[(String, Json)],
        required: &HashSet<String>,
        name: &str,
        additional: Option<&Json>,
    ) -> String {
        let sep = if name.is_empty() { "" } else { "-" };
        let mut required_props = Vec::new();
        let mut optional_props = Vec::new();
        let mut kv_names: HashMap<String, String> = HashMap::new();
        let mut prop_names = Vec::new();
        for (prop_name, prop_schema) in properties {
            let prop_rule = self.visit(prop_schema, &format!("{name}{sep}{prop_name}"));
            let kv = self.add_rule(
                &format!("{name}{sep}{prop_name}-kv"),
                &format!("{} space \":\" space {prop_rule}", format_literal(&dump(&Json::Str(prop_name.clone())))),
            );
            kv_names.insert(prop_name.clone(), kv);
            if required.contains(prop_name) {
                required_props.push(prop_name.clone());
            } else {
                optional_props.push(prop_name.clone());
            }
            prop_names.push(prop_name.clone());
        }
        let additional_on = matches!(additional, Some(Json::Bool(true)) | Some(Json::Object(_)));
        if additional_on {
            let sub_name = format!("{name}{sep}additional");
            let value_rule = match additional {
                Some(ap @ Json::Object(_)) => self.visit(ap, &format!("{sub_name}-value")),
                _ => self.add_primitive("value", &primitive_rule("value").expect("builtin")),
            };
            let key_rule = if prop_names.is_empty() {
                self.add_primitive("string", &primitive_rule("string").expect("builtin"))
            } else {
                let ns = self.not_strings(&prop_names);
                self.add_rule(&format!("{sub_name}-k"), &ns)
            };
            let kv = self.add_rule(&format!("{sub_name}-kv"), &format!("{key_rule} \":\" space {value_rule}"));
            kv_names.insert("*".into(), kv);
            optional_props.push("*".into());
        }

        let mut rule = String::from("\"{\" space ");
        for (i, p) in required_props.iter().enumerate() {
            if i > 0 {
                rule.push_str(" \",\" space ");
            }
            rule.push_str(&kv_names[p]);
        }
        if !optional_props.is_empty() {
            rule.push_str(" (");
            if !required_props.is_empty() {
                rule.push_str(" \",\" space ( ");
            }
            // llama.cpp builds `_build_object_rule`'s `get_recursive_refs` recursively, once per
            // suffix; the rule of each suffix is the same for every start, so it is made once,
            // from the last property back (the order llama.cpp adds them, so names match).
            let n = optional_props.len();
            let sep2 = if name.is_empty() { "" } else { "-" };
            let mut rest: Vec<Option<String>> = vec![None; n];
            for j in (1..n).rev() {
                let mut s = Self::optional_ref(&optional_props[j], true, &kv_names);
                if let Some(r) = &rest[j] {
                    s.push(' ');
                    s.push_str(r);
                }
                let k = &optional_props[j - 1];
                rest[j - 1] = Some(self.add_rule(&format!("{name}{sep2}{k}-rest"), &s));
                if !self.errors.is_empty() {
                    return String::new();
                }
            }
            for i in 0..n {
                if i > 0 {
                    rule.push_str(" | ");
                }
                rule.push_str(&Self::optional_ref(&optional_props[i], false, &kv_names));
                if let Some(r) = &rest[i] {
                    rule.push(' ');
                    rule.push_str(r);
                }
            }
            if !required_props.is_empty() {
                rule.push_str(" )");
            }
            rule.push_str(" )?");
        }
        rule.push_str(" \"}\" space");
        rule
    }

    /// The reference to one optional property `k` (llama.cpp `get_recursive_refs` without the rest).
    fn optional_ref(k: &str, first_is_optional: bool, kv_names: &HashMap<String, String>) -> String {
        let kv = kv_names.get(k).map(String::as_str).unwrap_or("");
        let comma_ref = format!("( \",\" space {kv} )");
        if first_is_optional {
            format!("{comma_ref}{}", if k == "*" { "*" } else { "?" })
        } else if k == "*" {
            format!("{kv} {comma_ref}*")
        } else {
            kv.to_string()
        }
    }

    fn visit(&mut self, schema: &Json, name: &str) -> String {
        // The first error ends the conversion (the result is refused anyway).
        if !self.errors.is_empty() || !self.charge(1 + name.len()) {
            return String::new();
        }
        self.depth += 1;
        let r = if self.depth > MAX_VISIT_DEPTH {
            self.errors.push("schema nested too deeply".into());
            String::new()
        } else {
            self.visit_inner(schema, name)
        };
        self.depth -= 1;
        r
    }

    fn visit_inner(&mut self, schema: &Json, name: &str) -> String {
        let schema_type = field(schema, "type").filter(|t| **t != Json::Null);
        let schema_format = match field(schema, "format") {
            None => String::new(),
            Some(Json::Str(s)) => s.clone(),
            Some(_) => {
                self.errors.push("format must be a string".into());
                return String::new();
            }
        };
        let rule_name = if is_reserved_name(name) {
            format!("{name}-")
        } else if name.is_empty() {
            "root".to_string()
        } else {
            name.to_string()
        };
        let type_is = |t: &str| is_str(schema_type, t);
        let untyped = schema_type.is_none();

        if let Some(r) = field(schema, "$ref") {
            let Json::Str(r) = r else {
                self.errors.push("$ref must be a string".into());
                return String::new();
            };
            let target = self.resolve_ref(r);
            return self.add_rule(&rule_name, &target);
        }
        if let Some(alts) = field(schema, "oneOf").or_else(|| field(schema, "anyOf")) {
            let Json::List(alts) = alts else {
                self.errors.push("oneOf/anyOf must be an array".into());
                return String::new();
            };
            let u = self.generate_union_rule(name, alts);
            return self.add_rule(&rule_name, &u);
        }
        if let Some(Json::List(types)) = schema_type {
            let mut alts = Vec::with_capacity(types.len());
            for t in types {
                if !self.charge_copy(schema) {
                    return String::new();
                }
                let Json::Object(m) = schema else { unreachable!("a schema with a type is an object") };
                let copy: Vec<(String, Json)> =
                    m.iter().map(|(k, v)| (k.clone(), if k == "type" { t.clone() } else { v.clone() })).collect();
                alts.push(Json::Object(copy));
            }
            let u = self.generate_union_rule(name, &alts);
            return self.add_rule(&rule_name, &u);
        }
        if let Some(c) = field(schema, "const") {
            return self.add_rule(&rule_name, &format!("{} space", format_literal(&dump(c))));
        }
        if let Some(e) = field(schema, "enum") {
            let Json::List(values) = e else {
                self.errors.push("enum must be an array".into());
                return String::new();
            };
            let vals: Vec<String> = values.iter().map(|v| format_literal(&dump(v))).collect();
            return self.add_rule(&rule_name, &format!("({}) space", vals.join(" | ")));
        }
        let additional = field(schema, "additionalProperties");
        if (untyped || type_is("object"))
            && (has(schema, "properties") || additional.is_some_and(|a| *a != Json::Bool(true)))
        {
            let mut required = HashSet::new();
            if let Some(Json::List(req)) = field(schema, "required") {
                for item in req {
                    if let Json::Str(s) = item {
                        required.insert(s.clone());
                    }
                }
            }
            if let Some(p) = field(schema, "properties")
                && !self.charge_copy(p)
            {
                return String::new();
            }
            let properties: Vec<(String, Json)> = field(schema, "properties")
                .map(|p| entries(p).into_iter().map(|(k, v)| (k.to_string(), v.clone())).collect())
                .unwrap_or_default();
            let r = self.build_object_rule(&properties, &required, name, additional);
            return self.add_rule(&rule_name, &r);
        }
        if (untyped || type_is("object") || type_is("string")) && has(schema, "allOf") {
            let Some(Json::List(all_of)) = field(schema, "allOf") else {
                self.errors.push("allOf must be an array".into());
                return String::new();
            };
            let mut required = HashSet::new();
            let mut properties: Vec<(String, Json)> = Vec::new();
            let mut enum_values: BTreeMap<String, usize> = BTreeMap::new();
            for t in all_of {
                if let Some(Json::List(any)) = field(t, "anyOf") {
                    for tt in any {
                        self.add_component(tt, false, &mut required, &mut properties, &mut enum_values, 0);
                    }
                } else {
                    self.add_component(t, true, &mut required, &mut properties, &mut enum_values, 0);
                }
            }
            if !enum_values.is_empty() {
                let inter: Vec<&str> =
                    enum_values.iter().filter(|(_, n)| **n == all_of.len()).map(|(k, _)| k.as_str()).collect();
                if !inter.is_empty() {
                    let rule = format!("({}) space", inter.join(" | "));
                    return self.add_rule(&rule_name, &rule);
                }
            }
            let r = self.build_object_rule(&properties, &required, name, None);
            return self.add_rule(&rule_name, &r);
        }
        if (untyped || type_is("array")) && (has(schema, "items") || has(schema, "prefixItems")) {
            let items = field(schema, "items").or_else(|| field(schema, "prefixItems")).unwrap_or(&Json::Null);
            let sep = if name.is_empty() { "" } else { "-" };
            if let Json::List(tuple) = items {
                let mut rule = String::from("\"[\" space ");
                for (i, it) in tuple.iter().enumerate() {
                    if i > 0 {
                        rule.push_str(" \",\" space ");
                    }
                    let r = self.visit(it, &format!("{name}{sep}tuple-{i}"));
                    rule.push_str(&r);
                }
                rule.push_str(" \"]\" space");
                return self.add_rule(&rule_name, &rule);
            }
            let item_rule = self.visit(items, &format!("{name}{sep}item"));
            let min_items = match field(schema, "minItems") {
                None => 0,
                Some(v) => match v.as_i64() {
                    Some(n) if n >= 0 => n as u64,
                    _ => {
                        self.errors.push("minItems must be a non-negative integer".into());
                        return String::new();
                    }
                },
            };
            let max_items = match field(schema, "maxItems") {
                Some(Json::Int(n)) if *n >= 0 => Some(*n as u64),
                Some(Json::Int(_)) => {
                    self.errors.push("maxItems must be non-negative".into());
                    return String::new();
                }
                _ => None,
            };
            let rep = build_repetition(&item_rule, min_items, max_items, "\",\" space");
            return self.add_rule(&rule_name, &format!("\"[\" space {rep} \"]\" space"));
        }
        if (untyped || type_is("string")) && has(schema, "pattern") {
            let Some(Json::Str(p)) = field(schema, "pattern") else {
                self.errors.push("pattern must be a string".into());
                return String::new();
            };
            let p = p.clone();
            return self.visit_pattern(&p, &rule_name);
        }
        let is_uuid = schema_format == "uuid"
            || (schema_format.len() == 5
                && schema_format.starts_with("uuid")
                && matches!(schema_format.as_bytes()[4], b'1'..=b'5'));
        if (untyped || type_is("string")) && is_uuid {
            let n = if rule_name == "root" { "root".to_string() } else { schema_format.clone() };
            return self.add_primitive(&n, &primitive_rule("uuid").expect("builtin"));
        }
        let prim_name = format!("{schema_format}-string");
        if (untyped || type_is("string"))
            && let Some(fr) = format_rule(&prim_name)
        {
            let p = self.add_primitive(&prim_name, &fr);
            return self.add_rule(&rule_name, &p);
        }
        if type_is("string") && (has(schema, "minLength") || has(schema, "maxLength")) {
            let char_rule = self.add_primitive("char", &primitive_rule("char").expect("builtin"));
            let len = |v: Option<&Json>| v.and_then(Json::as_i64).filter(|n| *n >= 0).map(|n| n as u64);
            let min_len = if has(schema, "minLength") { len(field(schema, "minLength")) } else { Some(0) };
            let max_len = if has(schema, "maxLength") { len(field(schema, "maxLength")).map(Some) } else { Some(None) };
            let (Some(min_len), Some(max_len)) = (min_len, max_len) else {
                self.errors.push("minLength/maxLength must be non-negative integers".into());
                return String::new();
            };
            let rep = build_repetition(&char_rule, min_len, max_len, "");
            return self.add_rule(&rule_name, &format!("\"\\\"\" {rep} \"\\\"\" space"));
        }
        if type_is("integer")
            && ["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"].iter().any(|k| has(schema, k))
        {
            let num = |k: &str| field(schema, k).and_then(Json::as_f64).map(|v| v as i64);
            let mut min = None;
            let mut max = None;
            if has(schema, "minimum") {
                min = num("minimum");
            } else if has(schema, "exclusiveMinimum") {
                min = num("exclusiveMinimum").map(|v| v.saturating_add(1));
            }
            if has(schema, "maximum") {
                max = num("maximum");
            } else if has(schema, "exclusiveMaximum") {
                max = num("exclusiveMaximum").map(|v| v.saturating_sub(1));
            }
            let min = min.filter(|v| *v != i64::MIN);
            let max = max.filter(|v| *v != i64::MAX);
            let mut out = String::from("(");
            if let Err(e) = build_min_max_int(min, max, &mut out, 16, true) {
                self.errors.push(e);
                return String::new();
            }
            out.push_str(") space");
            return self.add_rule(&rule_name, &out);
        }
        if matches!(schema, Json::Object(m) if m.is_empty()) || type_is("object") {
            let p = self.add_primitive("object", &primitive_rule("object").expect("builtin"));
            return self.add_rule(&rule_name, &p);
        }
        if untyped && matches!(schema, Json::Object(_)) {
            let p = self.add_primitive("value", &primitive_rule("value").expect("builtin"));
            return self.add_rule(&rule_name, &p);
        }
        let Some(Json::Str(t)) = schema_type else {
            self.errors.push(format!("unrecognized schema: {}", dump(schema)));
            return String::new();
        };
        let Some(prim) = primitive_rule(t) else {
            self.errors.push(format!("unrecognized schema: {}", dump(schema)));
            return String::new();
        };
        let n = if rule_name == "root" { "root".to_string() } else { t.clone() };
        self.add_primitive(&n, &prim)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_component(
        &mut self,
        comp: &Json,
        is_required: bool,
        required: &mut HashSet<String>,
        properties: &mut Vec<(String, Json)>,
        enum_values: &mut BTreeMap<String, usize>,
        depth: usize,
    ) {
        if depth > MAX_VISIT_DEPTH {
            self.errors.push("allOf $ref chain too deep".into());
            return;
        }
        if !self.errors.is_empty() {
            return;
        }
        if let Some(r) = field(comp, "$ref") {
            if let Json::Str(s) = r
                && let Some(t) = self.refs.get(s)
            {
                let cost = copy_cost(t, self.budget.saturating_add(1));
                if !self.charge(cost) {
                    return;
                }
            }
            let target = match r {
                Json::Str(s) => self.refs.get(s).cloned(),
                _ => None,
            };
            if let Some(t) = target {
                self.add_component(&t, is_required, required, properties, enum_values, depth + 1);
            }
        } else if let Some(p) = field(comp, "properties") {
            if !self.charge_copy(p) {
                return;
            }
            for (k, v) in entries(p) {
                properties.push((k.to_string(), v.clone()));
                if is_required {
                    required.insert(k.to_string());
                }
            }
        } else if let Some(Json::List(values)) = field(comp, "enum") {
            for v in values {
                *enum_values.entry(format_literal(&dump(v))).or_insert(0) += 1;
            }
        }
    }

    fn visit_pattern(&mut self, pattern: &str, name: &str) -> String {
        if pattern.len() > MAX_PATTERN {
            self.errors.push(format!("pattern longer than {MAX_PATTERN} bytes"));
            return String::new();
        }
        if pattern.len() < 2 || !pattern.starts_with('^') || !pattern.ends_with('$') {
            self.errors.push("pattern must start with '^' and end with '$'".into());
            return String::new();
        }
        let mut p = Pattern {
            chars: pattern[1..pattern.len() - 1].chars().collect(),
            i: 0,
            name: name.to_string(),
            sub_rule_ids: HashMap::new(),
            sub_rule_count: 0,
        };
        let t = self.transform(&mut p, 0);
        self.add_rule(name, &format!("\"\\\"\" ({}) \"\\\"\" space", to_rule(&t)))
    }

    fn transform(&mut self, p: &mut Pattern, depth: usize) -> (String, bool) {
        if depth > MAX_VISIT_DEPTH {
            self.errors.push("pattern nested too deeply".into());
            p.i = p.chars.len();
            return (String::new(), false);
        }
        let start = p.i;
        let length = p.chars.len();
        let mut seq: Vec<(String, bool)> = Vec::new();
        while p.i < length {
            let c = p.chars[p.i];
            match c {
                '.' => {
                    let dot = self.add_rule("dot", r"[^\x0A\x0D]");
                    seq.push((dot, false));
                    p.i += 1;
                }
                '(' => {
                    p.i += 1;
                    if p.i < length && p.chars[p.i] == '?' {
                        if p.i + 1 < length && p.chars[p.i + 1] == ':' {
                            p.i += 2;
                        } else {
                            self.errors.push("unsupported pattern syntax (lookaround)".into());
                            p.i = length;
                            return (String::new(), false);
                        }
                    }
                    let t = self.transform(p, depth + 1);
                    seq.push((format!("({})", to_rule(&t)), false));
                }
                ')' => {
                    p.i += 1;
                    let ch = &p.chars;
                    if start > 0 && ch[start - 1] != '(' && (start < 2 || ch[start - 2] != '?' || ch[start - 1] != ':') {
                        self.errors.push("unbalanced parentheses in pattern".into());
                    }
                    return join_seq(seq);
                }
                '[' => {
                    let mut sq = String::from("[");
                    p.i += 1;
                    while p.i < length && p.chars[p.i] != ']' {
                        if p.chars[p.i] == '\\' {
                            sq.push('\\');
                            if p.i + 1 < length {
                                sq.push(p.chars[p.i + 1]);
                            }
                            p.i += 2;
                        } else {
                            sq.push(p.chars[p.i]);
                            p.i += 1;
                        }
                    }
                    if p.i >= length {
                        self.errors.push("unbalanced square brackets in pattern".into());
                    }
                    sq.push(']');
                    p.i += 1;
                    seq.push((sq, false));
                }
                '|' => {
                    seq.push(("|".into(), false));
                    p.i += 1;
                }
                '*' | '+' | '?' => {
                    let Some(last) = seq.last_mut() else {
                        self.errors.push(format!("pattern quantifier '{c}' without a preceding item"));
                        p.i = length;
                        return (String::new(), false);
                    };
                    // Each quantifier copies the item: charged, so stacked quantifiers cannot go quadratic.
                    let cost = last.0.len() + 3;
                    if !self.charge(cost) {
                        p.i = length;
                        return (String::new(), false);
                    }
                    let Some(last) = seq.last_mut() else { unreachable!("checked above") };
                    *last = (format!("{}{c}", to_rule(last)), false);
                    p.i += 1;
                }
                '{' => {
                    let mut curly = String::from("{");
                    p.i += 1;
                    while p.i < length && p.chars[p.i] != '}' {
                        curly.push(p.chars[p.i]);
                        p.i += 1;
                    }
                    if p.i >= length {
                        self.errors.push("unbalanced curly brackets in pattern".into());
                    }
                    curly.push('}');
                    p.i += 1;
                    let inner = &curly[1..curly.len() - 1];
                    let nums: Vec<&str> = inner.split(',').collect();
                    let mut min_times: i64 = 0;
                    let mut max_times: Option<i64> = None;
                    if nums.len() == 1 {
                        let Some(v) = stoi(nums[0]) else {
                            self.errors.push("invalid number in curly brackets".into());
                            return (String::new(), false);
                        };
                        min_times = v;
                        max_times = Some(v);
                    } else if nums.len() != 2 {
                        self.errors.push("wrong number of values in curly brackets".into());
                    } else {
                        if !nums[0].is_empty() {
                            let Some(v) = stoi(nums[0]) else {
                                self.errors.push("invalid number in curly brackets".into());
                                return (String::new(), false);
                            };
                            min_times = v;
                        }
                        if !nums[1].is_empty() {
                            let Some(v) = stoi(nums[1]) else {
                                self.errors.push("invalid number in curly brackets".into());
                                return (String::new(), false);
                            };
                            max_times = Some(v);
                        }
                    }
                    if min_times < 0 || max_times.is_some_and(|m| m < 0) {
                        self.errors.push("negative repetition in pattern".into());
                        return (String::new(), false);
                    }
                    let Some(last) = seq.last().cloned() else {
                        self.errors.push("pattern repetition without a preceding item".into());
                        p.i = length;
                        return (String::new(), false);
                    };
                    let (mut sub, is_literal) = last;
                    if !is_literal {
                        let id = match p.sub_rule_ids.get(&sub) {
                            Some(id) => id.clone(),
                            None => {
                                p.sub_rule_count += 1;
                                let id = self.add_rule(&format!("{}-{}", p.name, p.sub_rule_count), &sub);
                                p.sub_rule_ids.insert(sub.clone(), id.clone());
                                id
                            }
                        };
                        sub = id;
                    }
                    let item = if is_literal { format!("\"{sub}\"") } else { sub };
                    let rep = build_repetition(&item, min_times as u64, max_times.map(|m| m as u64), "");
                    if let Some(l) = seq.last_mut() {
                        *l = (rep, false);
                    }
                }
                _ => {
                    let before = p.i;
                    let mut literal = String::new();
                    while p.i < length {
                        let ch = p.chars[p.i];
                        if ch == '\\' && p.i < length - 1 {
                            let next = p.chars[p.i + 1];
                            if escaped_in_regex_not_in_literal(next) {
                                literal.push(next);
                            } else {
                                literal.push('\\');
                                literal.push(next);
                            }
                            p.i += 2;
                        } else if ch == '"' {
                            literal.push_str("\\\"");
                            p.i += 1;
                        } else if !non_literal(ch)
                            && (p.i == length - 1
                                || literal.is_empty()
                                || p.chars[p.i + 1] == '.'
                                || !non_literal(p.chars[p.i + 1]))
                        {
                            literal.push(ch);
                            p.i += 1;
                        } else {
                            break;
                        }
                    }
                    if !literal.is_empty() {
                        seq.push((literal, true));
                    }
                    if p.i == before {
                        self.errors.push(format!("unsupported pattern syntax at '{c}'"));
                        p.i = length;
                        return (String::new(), false);
                    }
                }
            }
        }
        join_seq(seq)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::GrammarState;
    use std::sync::Arc;

    /// llama.cpp test `trim`: strip the text and the indentation of every line.
    fn trim(s: &str) -> String {
        s.trim().lines().map(str::trim_start).collect::<Vec<_>>().join("\n")
    }

    struct Case {
        name: String,
        success: bool,
        schema: String,
        grammar: String,
    }

    fn cases() -> Vec<Case> {
        let text = include_str!("../tests/fixtures/grammar/json_schema_cases.txt");
        let mut out = Vec::new();
        let mut cur: Option<Case> = None;
        let mut section = "";
        for line in text.lines() {
            if let Some(n) = line.strip_prefix("### CASE ") {
                cur = Some(Case { name: n.into(), success: true, schema: String::new(), grammar: String::new() });
            } else if let Some(s) = line.strip_prefix("### STATUS ") {
                cur.as_mut().unwrap().success = s == "SUCCESS";
            } else if line == "### SCHEMA" {
                section = "schema";
            } else if line == "### GRAMMAR" {
                section = "grammar";
            } else if line == "### END" {
                out.push(cur.take().unwrap());
                section = "";
            } else if let Some(c) = cur.as_mut() {
                let target = if section == "schema" { &mut c.schema } else { &mut c.grammar };
                target.push_str(line);
                target.push('\n');
            }
        }
        out
    }

    #[test]
    fn json_schema_llama_expected_grammars() {
        let cases = cases();
        assert_eq!(cases.len(), 75);
        let mut failures = Vec::new();
        for c in &cases {
            let got = json_schema_str_to_grammar(&c.schema);
            match (&got, c.success) {
                (Ok(g), true) => {
                    if trim(g) != trim(&c.grammar) {
                        failures.push(format!("# {}\n# EXPECTED:\n{}\n# ACTUAL:\n{}", c.name, trim(&c.grammar), trim(g)));
                    }
                }
                (Err(_), false) => {}
                (Ok(g), false) => failures.push(format!("# {}: expected failure, got\n{g}", c.name)),
                (Err(e), true) => failures.push(format!("# {}: unexpected error {e}", c.name)),
            }
            if c.success {
                assert!(Grammar::parse(&c.grammar).is_ok(), "expected grammar of '{}' must parse", c.name);
            }
        }
        assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), cases.len(), failures.join("\n\n"));
    }

    fn accepts(grammar: &str, doc: &str) -> bool {
        let g = Arc::new(Grammar::parse(grammar).unwrap());
        let mut st = GrammarState::new(g);
        // feed in uneven chunks, including splits inside multi-byte characters
        let bytes = doc.as_bytes();
        let mut i = 0;
        let mut step = 1;
        while i < bytes.len() {
            let end = (i + step).min(bytes.len());
            if !st.accept_bytes(&bytes[i..end]) {
                return false;
            }
            i = end;
            step = step % 4 + 1;
        }
        st.is_complete()
    }

    #[test]
    fn json_schema_documents_accept_reject() {
        let schema = r##"{
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1, "maxLength": 8},
                "age": {"type": "integer", "minimum": 0, "maximum": 150},
                "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2},
                "kind": {"$ref": "#/$defs/kind"},
                "when": {"type": "string", "format": "date"},
                "id": {"type": "string", "format": "uuid"},
                "nick": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "code": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]+$"}
            },
            "required": ["name", "age"],
            "additionalProperties": false,
            "$defs": {"kind": {"const": "person"}}
        }"##;
        let g = json_schema_str_to_grammar(schema).unwrap();
        for ok in [
            r#"{"name": "José", "age": 42}"#,
            r#"{"name":"x","age":0,"tags":["a","b"]}"#,
            r#"{"name": "x", "age": 150, "kind": "person", "when": "2024-02-29"}"#,
            r#"{"name": "x", "age": 1, "id": "12345678-1234-1234-1234-1234567890ab", "nick": null, "code": "AB-12"}"#,
            "{\n  \"name\": \"€€\",\n  \"age\": 7\n}",
        ] {
            assert!(accepts(&g, ok), "should accept {ok}\n{g}");
        }
        for bad in [
            r#"{"age": 42, "name": "x"}"#,
            r#"{"name": "", "age": 1}"#,
            r#"{"name": "123456789", "age": 1}"#,
            r#"{"name": "x", "age": 151}"#,
            r#"{"name": "x", "age": -1}"#,
            r#"{"name": "x", "age": 1, "tags": ["a", "b", "a"]}"#,
            r#"{"name": "x", "age": 1, "tags": ["c"]}"#,
            r#"{"name": "x", "age": 1, "kind": "dog"}"#,
            r#"{"name": "x", "age": 1, "extra": 1}"#,
            r#"{"name": "x", "age": 1, "code": "ab-1"}"#,
            r#"{"name": "x", "age": 1, "when": "2024-13-01"}"#,
            r#"{"name": "x"}"#,
        ] {
            assert!(!accepts(&g, bad), "should reject {bad}");
        }
    }

    #[test]
    fn json_schema_any_value_and_object_grammars() {
        let any = json_grammar();
        for ok in ["1", "-2.5e+3", "\"s\\u00e9\"", "true", "null", "[1, [2, {}]]", "{\"a\": {\"b\": []}}"] {
            assert!(accepts(any, ok), "{ok}");
        }
        for bad in ["01", "[1,]", "{a: 1}", "\"\u{1}\"", "tru", " 1"] {
            assert!(!accepts(any, bad), "{bad}");
        }
        let obj = json_object_grammar();
        assert!(accepts(obj, "{\"k\": [1, 2]}"));
        assert!(!accepts(obj, "[1]"));
        // json_object_grammar is what schema {} produces
        assert_eq!(json_schema_str_to_grammar("{}").unwrap(), json_object_grammar());
        assert_eq!(
            json_schema_str_to_grammar(r#"{"description": "anything"}"#).unwrap(),
            json_grammar()
        );
    }

    #[test]
    fn json_schema_refusals() {
        for bad in [
            r#"{"$ref": "https://example.com/schema.json#/defs/x"}"#,
            r#"{"$ref": "other.json"}"#,
            r##"{"$ref": "#/definitions/missing"}"##,
            r#"{"type": "string", "pattern": "^\\d+$"}"#,
            r#"{"type": "string", "pattern": "abc"}"#,
            r#"{"type": "string", "pattern": "^(?=a)b$"}"#,
            r#"{"type": "string", "pattern": "^*$"}"#,
            r#"{"type": "string", "maxLength": 100000000}"#,
            r#"{"type": "kaboom"}"#,
            r#"{"enum": 3}"#,
            r#"{"type": "array", "items": {"type": "string"}, "minItems": -1}"#,
            "not json",
        ] {
            assert!(json_schema_str_to_grammar(bad).is_err(), "should refuse {bad}");
        }
        // recursive local refs work (a tree)
        let tree = r##"{"$ref": "#/definitions/node", "definitions": {"node": {"type": "object",
            "properties": {"v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/definitions/node"}}},
            "required": ["v"], "additionalProperties": false}}}"##;
        let g = json_schema_str_to_grammar(tree).unwrap();
        assert!(accepts(&g, r#"{"v": 1, "kids": [{"v": 2}, {"v": 3, "kids": []}]}"#));
        assert!(!accepts(&g, r#"{"v": 1, "kids": [{"w": 2}]}"#));
    }

    #[test]
    fn json_schema_dump_matches_nlohmann() {
        assert_eq!(dump(&Json::parse(r#"{"a": [1, 2.5, "x\"\n", null, true, 1e100, 0.0001, 1e-5, 123456789012345678]}"#).unwrap()),
            r#"{"a":[1,2.5,"x\"\n",null,true,1e+100,0.0001,1e-05,123456789012345678]}"#);
        assert_eq!(dump_f64(1.0), "1.0");
        assert_eq!(dump_f64(-12.5), "-12.5");
        assert_eq!(dump_f64(1e14), "100000000000000.0");
        assert_eq!(dump_f64(1e15), "1e+15");
        assert_eq!(dump_f64(1e16), "1e+16");
        assert_eq!(dump_f64(1.5e-7), "1.5e-07");
    }

    #[test]
    fn json_schema_property_names_needing_escapes() {
        // names with class-special characters must still produce a loadable grammar
        let schema = r#"{"properties": {"a-b": {"type": "integer"}, "^]x": {"type": "integer"}}, "additionalProperties": true}"#;
        let g = json_schema_str_to_grammar(schema).unwrap();
        assert!(accepts(&g, r#"{"a-b": 1, "^]x": 2, "zz": "q"}"#));
        assert!(!accepts(&g, r#"{"a-b": "1"}"#));
    }

    // 20 000 optional properties used to recurse once per property (stack overflow,
    // process abort) after an O(n^2) key scan. Now refused up front, fast, without recursion.
    #[test]
    fn json_schema_many_optional_properties_is_refused_not_overflowed() {
        let mut schema = String::from(r#"{"type":"object","properties":{"#);
        for i in 0..20_000 {
            if i > 0 {
                schema.push(',');
            }
            schema.push_str(&format!(r#""a{i}":{{}}"#));
        }
        schema.push_str("}}");
        let t = std::time::Instant::now();
        let e = json_schema_str_to_grammar(&schema).unwrap_err();
        assert!(e.message.contains("more than"), "{}", e.message);
        assert!(t.elapsed().as_secs_f64() < 1.0);
        // The largest accepted width converts without recursion, in linear time, and loads.
        let mut schema = String::from(r#"{"type":"object","properties":{"#);
        for i in 0..MAX_SCHEMA_FAN_OUT {
            if i > 0 {
                schema.push(',');
            }
            schema.push_str(&format!(r#""a{i}":{{"type":"integer"}}"#));
        }
        schema.push_str("}}");
        let t = std::time::Instant::now();
        let g = json_schema_str_to_grammar(&schema).unwrap();
        assert!(t.elapsed().as_secs_f64() < 2.0);
        assert!(accepts(&g, r#"{"a5": 1, "a999": 2}"#));
        assert!(!accepts(&g, r#"{"a999": 2, "a5": 1}"#));
    }

    // Every `allOf` `$ref`, every listed `type` and every aliased `$ref` path used to copy
    // the whole target: 1 MB of request became many GB. Copies are charged against a budget.
    #[test]
    fn json_schema_clone_budget() {
        let big = "x".repeat(500_000);
        let refs = vec![r##"{"$ref":"#/$defs/a"}"##; 1000].join(",");
        let all_of = format!(r#"{{"$defs":{{"a":{{"properties":{{"p":{{"enum":["{big}"]}}}}}}}},"allOf":[{refs}]}}"#);
        let types = vec![r#""null""#; 1000].join(",");
        let type_list = format!(r#"{{"description":"{big}","type":[{types}]}}"#);
        let aliases: Vec<String> = (1..1000).map(|i| format!(r##"{{"$ref":"#/l/{}"}}"##, "0".repeat(i))).collect();
        let alias = format!(r#"{{"l":[{{"enum":["{big}"]}}],"anyOf":[{}]}}"#, aliases.join(","));
        for (what, schema) in [("allOf", all_of), ("type list", type_list), ("aliased refs", alias)] {
            let t = std::time::Instant::now();
            let e = json_schema_str_to_grammar(&schema).unwrap_err();
            assert!(e.message.contains("too much work") || e.message.contains("bytes of grammar"), "{what}: {}", e.message);
            assert!(t.elapsed().as_secs_f64() < 2.0, "{what}");
        }
    }

    // A megabyte of stacked quantifiers copied the growing item each time
    // (quadratic, uncharged). Patterns are capped and every quantifier is charged.
    #[test]
    fn json_schema_hostile_pattern_is_refused_fast() {
        let schema = format!(r#"{{"type":"string","pattern":"^a{}$"}}"#, "*".repeat(1_000_000));
        let t = std::time::Instant::now();
        let e = json_schema_str_to_grammar(&schema).unwrap_err();
        assert!(e.message.contains("pattern longer"), "{}", e.message);
        assert!(t.elapsed().as_secs_f64() < 1.0);
        // Under the length cap, stacked quantifiers stay bounded by the work budget.
        let schema = format!(r#"{{"type":"string","pattern":"^a{}$"}}"#, "*".repeat(MAX_PATTERN - 8));
        let t = std::time::Instant::now();
        let _ = json_schema_str_to_grammar(&schema);
        assert!(t.elapsed().as_secs_f64() < 1.0, "{:?}", t.elapsed());
    }
}
