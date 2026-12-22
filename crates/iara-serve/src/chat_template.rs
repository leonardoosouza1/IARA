//! Chat templates for the OpenAI-style chat endpoint.
//!
//! A small, safe interpreter for the Jinja2 subset used by Hugging Face chat templates of the
//! ChatML / Qwen family, rendered with the options transformers uses (`trim_blocks` and
//! `lstrip_blocks` on, no autoescape). Also: a built-in ChatML fallback, family detection from
//! template fragments, and parsers for Qwen `<tool_call>` blocks and `<think>` reasoning.
//!
//! The interpreter has no access to files, the environment or the clock. Template size, output
//! size, loop iterations, nesting depth and total work are bounded; every violation is an `Err`.
//!
//! Semantics follow Jinja2 / Python: `{{ none }}` prints `None`, `tojson` matches
//! `json.dumps(x, ensure_ascii=False)` (separators `", "` and `": "`), attribute or item lookups
//! that miss give an undefined value that prints as nothing.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::rc::Rc;

use crate::json::Json;

/// Largest template source accepted, in bytes.
pub const MAX_TEMPLATE_BYTES: usize = 64 * 1024;
/// Largest rendered output, and largest single string value, in bytes.
pub const MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
/// Most loop iterations in one render, all loops together.
pub const MAX_LOOP_ITERATIONS: usize = 1_000_000;
/// Deepest nesting of blocks, of expressions and of values.
pub const MAX_DEPTH: usize = 64;
/// Most elements in one list value.
const MAX_LIST: usize = 1_000_000;
/// Budget of work units (bytes or elements touched by string and list operations) per render.
const MAX_WORK: usize = 512 * 1024 * 1024;

type R<T> = Result<T, String>;

// ── Public API ──────────────────────────────────────────────────────────────

/// Template family, detected from fragments of the template text (like llama.cpp's
/// `llm_chat_detect_template`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateKind {
    /// Qwen3: ChatML with `<tool_call>` and `<think>` reasoning.
    Qwen3,
    /// Qwen2 / Qwen2.5: ChatML with `<tool_call>`.
    Qwen2,
    /// Plain ChatML: `<|im_start|>role\ncontent<|im_end|>\n`.
    ChatMl,
    /// Anything else.
    Unknown,
}

/// Detect the family of a template text.
pub fn detect(src: &str) -> TemplateKind {
    if !src.contains("<|im_start|>") || src.contains("<|im_sep|>") || src.contains("<end_of_utterance>") {
        return TemplateKind::Unknown;
    }
    if !src.contains("<tool_call>") {
        TemplateKind::ChatMl
    } else if src.contains("<think>") || src.contains("enable_thinking") {
        TemplateKind::Qwen3
    } else {
        TemplateKind::Qwen2
    }
}

/// A parsed chat template, ready to render. It holds no shared state: one instance can serve
/// many threads.
#[derive(Debug)]
pub struct ChatTemplate {
    nodes: Vec<Node>,
    kind: TemplateKind,
}

impl ChatTemplate {
    /// Parse a Jinja2 chat template. Unsupported tags, filters and tests are rejected here,
    /// so a caller can fall back to [`chatml`] before any request arrives.
    pub fn parse(src: &str) -> Result<Self, String> {
        if src.len() > MAX_TEMPLATE_BYTES {
            return Err(format!("template is larger than {MAX_TEMPLATE_BYTES} bytes"));
        }
        let items = lex(src)?;
        let mut blocks = Blocks { items, at: 0, depth: 0, loops: 0 };
        let (nodes, _) = blocks.body(&[])?;
        Ok(ChatTemplate { nodes, kind: detect(src) })
    }

    /// The family detected from the template text.
    pub fn kind(&self) -> TemplateKind {
        self.kind
    }

    /// Render a conversation. `messages` is the OpenAI-style list of messages; `tools` the list
    /// of tool definitions (absent = `none`, as in transformers); `extra` adds or overrides
    /// variables, e.g. `("enable_thinking", Json::Bool(false))`, `bos_token`, `eos_token`.
    /// A `null` message content stays `none`: templates that concatenate it fail, so callers
    /// should send `""` for an empty content.
    pub fn render(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        add_generation_prompt: bool,
        extra: &[(&str, Json)],
    ) -> Result<String, String> {
        let mut globals: Vec<(Rc<str>, Value)> = vec![
            ("messages".into(), from_json(messages)?),
            ("tools".into(), match tools {
                Some(t) => from_json(t)?,
                None => Value::None,
            }),
            ("add_generation_prompt".into(), Value::Bool(add_generation_prompt)),
        ];
        for (k, v) in extra {
            let v = from_json(v)?;
            match globals.iter_mut().find(|(n, _)| &**n == *k) {
                Some(slot) => slot.1 = v,
                None => globals.push(((*k).into(), v)),
            }
        }
        let mut rt = Rt::new(globals);
        rt.exec(&self.nodes)?;
        Ok(rt.out)
    }
}

/// Built-in ChatML rendering, the fallback when a model has no usable template:
/// `<|im_start|>{role}\n{content}<|im_end|>\n` per message, then `<|im_start|>assistant\n` when
/// `add_generation_prompt`. A content given as a list of parts contributes its `text` parts.
pub fn chatml(messages: &Json, add_generation_prompt: bool) -> String {
    let mut out = String::new();
    for m in messages.as_list().unwrap_or(&[]) {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        match m.get("content") {
            Some(Json::Str(s)) => out.push_str(s),
            Some(Json::List(parts)) => {
                for p in parts {
                    if let Some(t) = p.get("text").and_then(Json::as_str) {
                        out.push_str(t);
                    }
                }
            }
            _ => {}
        }
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

/// Split Qwen tool calls out of generated text. Each well-formed block
/// `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` becomes `(name, arguments)`,
/// the arguments as compact JSON text (a string argument is passed through as is; missing
/// arguments give `{}`). Malformed or unclosed blocks stay in the content. When at least one
/// call is found, the remaining content is trimmed.
pub fn parse_qwen_tool_calls(text: &str) -> (String, Vec<(String, String)>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        let after = &rest[start + OPEN.len()..];
        let Some(end) = after.find(CLOSE) else { break };
        let block_end = start + OPEN.len() + end + CLOSE.len();
        match tool_call_of(after[..end].trim()) {
            Some(call) => {
                content.push_str(&rest[..start]);
                calls.push(call);
            }
            None => content.push_str(&rest[..block_end]),
        }
        rest = &rest[block_end..];
    }
    content.push_str(rest);
    if !calls.is_empty() {
        content = content.trim().to_string();
    }
    (content, calls)
}

fn tool_call_of(body: &str) -> Option<(String, String)> {
    let j = Json::parse(body).ok()?;
    let name = j.get("name")?.as_str()?.to_string();
    let args = match j.get("arguments").or_else(|| j.get("parameters")) {
        None => "{}".to_string(),
        Some(Json::Str(s)) => s.clone(),
        Some(v) => {
            let mut out = String::new();
            write_json(&from_json(v).ok()?, &JsonStyle { item: ",", key: ":", indent: None }, 0, &mut out).ok()?;
            out
        }
    };
    Some((name, args))
}

/// Split Qwen3 reasoning from generated text: `<think>R</think>A` gives `(Some(R), A)` with `R`
/// trimmed and `A` left-trimmed. A text with only `</think>` (the prompt opened the block) is
/// split the same way; an unclosed `<think>` gives the rest as reasoning and an empty answer.
/// An empty reasoning is `None`.
pub fn split_reasoning(text: &str) -> (Option<String>, String) {
    let some = |r: &str| Some(r.trim().to_string()).filter(|r| !r.is_empty());
    if let Some(end) = text.find("</think>") {
        let before = &text[..end];
        let after = text[end + "</think>".len()..].trim_start();
        match before.find("<think>") {
            Some(s) => {
                let prefix = &before[..s];
                (some(&before[s + "<think>".len()..]), format!("{}{after}", prefix).trim_start().to_string())
            }
            None => (some(before), after.to_string()),
        }
    } else if let Some(rest) = text.trim_start().strip_prefix("<think>") {
        (some(rest), String::new())
    } else {
        (None, text.to_string())
    }
}

// ── Lexer ───────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Name(String),
    Str(String),
    Int(i64),
    Float(f64),
    Op(&'static str),
}

/// Raw template pieces: text, `{{ ... }}` and `{% ... %}` (with the byte offset of the tag).
enum Item {
    Text(String),
    Expr(Vec<Tok>, usize),
    Stmt(Vec<Tok>, usize),
}

/// What to remove from the start of the next text.
#[derive(Clone, Copy, PartialEq)]
enum Strip {
    Keep,
    Newline,
    All,
}

fn is_ws(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | b'\x0b' | b'\x0c')
}

fn find_tag(b: &[u8], from: usize) -> Option<(usize, u8)> {
    (from..b.len().saturating_sub(1)).find(|&i| b[i] == b'{' && matches!(b[i + 1], b'{' | b'%' | b'#')).map(|i| (i, b[i + 1]))
}

fn lex(src: &str) -> R<Vec<Item>> {
    let b = src.as_bytes();
    let mut items = Vec::new();
    let (mut pos, mut strip) = (0usize, Strip::Keep);
    loop {
        let next = find_tag(b, pos);
        let end = next.map_or(b.len(), |(i, _)| i);
        let mut start = pos;
        match strip {
            Strip::All => {
                while start < end && is_ws(b[start]) {
                    start += 1;
                }
            }
            Strip::Newline => {
                if b[start..end].starts_with(b"\r\n") {
                    start += 2;
                } else if b[start..end].starts_with(b"\n") {
                    start += 1;
                }
            }
            Strip::Keep => {}
        }
        let mut stop = end;
        if let Some((i, kind)) = next {
            match b.get(i + 2) {
                Some(b'-') => {
                    while stop > start && is_ws(b[stop - 1]) {
                        stop -= 1;
                    }
                }
                Some(b'+') => {}
                _ if kind != b'{' => {
                    // lstrip_blocks: spaces between the start of a line and a block tag go.
                    let line = src[start..stop].rfind('\n').map(|p| start + p + 1);
                    let line_start = start == 0 || b[start - 1] == b'\n';
                    if line.is_some() || line_start {
                        let from = line.unwrap_or(start);
                        if b[from..stop].iter().all(|c| matches!(c, b' ' | b'\t')) {
                            stop = from;
                        }
                    }
                }
                _ => {}
            }
        }
        if stop > start {
            items.push(Item::Text(src[start..stop].to_string()));
        }
        let Some((i, kind)) = next else { return Ok(items) };
        let mut p = i + 2;
        if matches!(b.get(p), Some(b'-' | b'+')) {
            p += 1;
        }
        if kind == b'#' {
            let close = src[p..].find("#}").map(|c| p + c).ok_or_else(|| format!("unclosed comment at byte {i}"))?;
            strip = match b[close - 1] {
                b'-' if close > p => Strip::All,
                b'+' if close > p => Strip::Keep,
                _ => Strip::Newline,
            };
            pos = close + 2;
        } else {
            let (toks, after, s) = lex_tag(src, p, kind == b'%', i)?;
            items.push(if kind == b'%' { Item::Stmt(toks, i) } else { Item::Expr(toks, i) });
            pos = after;
            strip = s;
        }
    }
}

const OPS: [&str; 25] = [
    "//", "**", "==", "!=", "<=", ">=", "(", ")", "[", "]", "{", "}", ".", ",", ":", "|", "~", "+", "-", "*", "/", "%", "<", ">", "=",
];

fn lex_tag(src: &str, mut p: usize, stmt: bool, tag: usize) -> R<(Vec<Tok>, usize, Strip)> {
    let b = src.as_bytes();
    let mut toks = Vec::new();
    let mut depth = 0usize;
    loop {
        while p < b.len() && is_ws(b[p]) {
            p += 1;
        }
        let rest = &b[p..];
        if rest.is_empty() {
            return Err(format!("unclosed tag at byte {tag}"));
        }
        if depth == 0 {
            let closes: [(&[u8], Strip); 3] = if stmt {
                [(b"-%}", Strip::All), (b"+%}", Strip::Keep), (b"%}", Strip::Newline)]
            } else {
                [(b"-}}", Strip::All), (b"}}", Strip::Keep), (b"}}", Strip::Keep)]
            };
            if let Some((c, s)) = closes.iter().find(|(c, _)| rest.starts_with(c)) {
                return Ok((toks, p + c.len(), *s));
            }
        }
        let c = rest[0];
        if c.is_ascii_alphabetic() || c == b'_' {
            let n = rest.iter().take_while(|c| c.is_ascii_alphanumeric() || **c == b'_').count();
            toks.push(Tok::Name(src[p..p + n].to_string()));
            p += n;
        } else if c.is_ascii_digit() {
            let digits = |from: usize| rest.get(from..).map_or(0, |r| r.iter().take_while(|c| c.is_ascii_digit()).count());
            let mut n = digits(0);
            let mut float = false;
            if rest.get(n) == Some(&b'.') && rest.get(n + 1).is_some_and(u8::is_ascii_digit) {
                float = true;
                n += 1 + digits(n + 1);
            }
            if matches!(rest.get(n), Some(b'e' | b'E')) {
                let mut m = n + 1;
                if matches!(rest.get(m), Some(b'+' | b'-')) {
                    m += 1;
                }
                let d = digits(m);
                if d > 0 {
                    float = true;
                    n = m + d;
                }
            }
            let text = &src[p..p + n];
            toks.push(if float {
                Tok::Float(text.parse().map_err(|_| format!("bad number at byte {p}"))?)
            } else {
                Tok::Int(text.parse().map_err(|_| format!("integer literal too large at byte {p}"))?)
            });
            p += n;
        } else if c == b'\'' || c == b'"' {
            let (s, n) = lex_string(&src[p..]).map_err(|e| format!("{e} at byte {p}"))?;
            toks.push(Tok::Str(s));
            p += n;
        } else {
            let op = OPS.iter().find(|o| rest.starts_with(o.as_bytes())).ok_or_else(|| format!("unexpected character at byte {p}"))?;
            match *op {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth = depth.saturating_sub(1),
                _ => {}
            }
            toks.push(Tok::Op(op));
            p += op.len();
        }
    }
}

/// A Python string literal at the start of `s`: the value and the bytes it takes.
fn lex_string(s: &str) -> R<(String, usize)> {
    let quote = s.as_bytes()[0] as char;
    let mut out = String::new();
    let mut it = s.char_indices().skip(1);
    while let Some((i, c)) = it.next() {
        if c == quote {
            return Ok((out, i + 1));
        }
        if c != '\\' {
            out.push(c);
            continue;
        }
        let Some((_, e)) = it.next() else { break };
        let hex = |it: &mut std::iter::Skip<std::str::CharIndices>, n: usize| -> R<char> {
            let mut v = 0u32;
            for _ in 0..n {
                let d = it.next().and_then(|(_, c)| c.to_digit(16)).ok_or("bad escape in string")?;
                v = v * 16 + d;
            }
            char::from_u32(v).ok_or_else(|| "bad escape in string".to_string())
        };
        match e {
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            '0' => out.push('\0'),
            'a' => out.push('\x07'),
            'b' => out.push('\x08'),
            'f' => out.push('\x0c'),
            'v' => out.push('\x0b'),
            '\\' | '\'' | '"' => out.push(e),
            '\n' => {}
            'x' => out.push(hex(&mut it, 2)?),
            'u' => out.push(hex(&mut it, 4)?),
            'U' => out.push(hex(&mut it, 8)?),
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    Err("unclosed string".into())
}

// ── Syntax tree ─────────────────────────────────────────────────────────────

#[derive(Debug)]
enum Node {
    Text(String),
    Out(Expr),
    If(Vec<(Expr, Vec<Node>)>, Vec<Node>),
    For { vars: Vec<String>, iter: Expr, cond: Option<Expr>, body: Vec<Node>, empty: Vec<Node> },
    Set { name: String, attr: Option<String>, value: Expr },
    SetBlock { name: String, body: Vec<Node> },
    Break,
    Continue,
}

#[derive(Debug, Clone)]
enum Lit {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Concat,
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    In,
    NotIn,
}

type Args = (Vec<Expr>, Vec<(String, Expr)>);

#[derive(Debug)]
enum K {
    Lit(Lit),
    Var(String),
    Attr(Expr, String),
    Index(Expr, Expr),
    Slice(Expr, Option<Expr>, Option<Expr>, Option<Expr>),
    Call(Expr, Args),
    Filter(Expr, String, Args),
    Test(Expr, String, Vec<Expr>, bool),
    Neg(Expr),
    Not(Expr),
    And(Expr, Expr),
    Or(Expr, Expr),
    Bin(BinOp, Expr, Expr),
    Cmp(Expr, Vec<(CmpOp, Expr)>),
    Cond(Expr, Expr, Option<Expr>),
    List(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
}

/// An expression node with the depth of its subtree (bounded by `MAX_DEPTH`).
#[derive(Debug)]
struct Expr {
    k: Box<K>,
    d: usize,
}

fn mk(k: K) -> R<Expr> {
    fn m<'a>(it: impl IntoIterator<Item = &'a Expr>) -> usize {
        it.into_iter().map(|e| e.d).max().unwrap_or(0)
    }
    let args = |(a, kw): &Args| m(a).max(m(kw.iter().map(|(_, e)| e)));
    let kids = match &k {
        K::Lit(_) | K::Var(_) => 0,
        K::Attr(e, _) | K::Neg(e) | K::Not(e) => e.d,
        K::Index(a, b) | K::And(a, b) | K::Or(a, b) | K::Bin(_, a, b) => a.d.max(b.d),
        K::Slice(e, a, b, c) => e.d.max(m(a.iter().chain(b).chain(c))),
        K::Call(e, a) | K::Filter(e, _, a) => e.d.max(args(a)),
        K::Test(e, _, a, _) => e.d.max(m(a)),
        K::Cmp(e, rest) => e.d.max(m(rest.iter().map(|(_, e)| e))),
        K::Cond(a, b, c) => a.d.max(b.d).max(m(c)),
        K::List(v) => m(v),
        K::Dict(v) => m(v.iter().flat_map(|(a, b)| [a, b])),
    };
    if kids + 1 > MAX_DEPTH {
        return Err(format!("expression nested deeper than {MAX_DEPTH}"));
    }
    Ok(Expr { k: Box::new(k), d: kids + 1 })
}

const FILTERS: &[&str] = &[
    "tojson", "safe", "string", "trim", "length", "count", "first", "last", "join", "upper", "lower", "capitalize", "title",
    "default", "d", "items", "list", "reverse", "int", "float", "abs", "replace", "map", "select", "reject", "selectattr",
    "rejectattr", "escape", "e",
];
const TESTS: &[&str] = &[
    "defined", "undefined", "none", "string", "mapping", "sequence", "iterable", "number", "integer", "float", "boolean",
    "true", "false", "callable", "odd", "even", "divisibleby", "eq", "equalto", "ne", "lt", "lessthan", "gt",
    "greaterthan", "le", "ge", "in", "sameas", "lower", "upper",
];
const TESTS_WITH_ARG: &[&str] =
    &["divisibleby", "eq", "equalto", "ne", "lt", "lessthan", "gt", "greaterthan", "le", "ge", "in", "sameas"];
const KEYWORDS: &[&str] = &["and", "or", "not", "in", "is", "if", "else"];

// ── Parser ──────────────────────────────────────────────────────────────────

struct Blocks {
    items: Vec<Item>,
    at: usize,
    depth: usize,
    loops: usize,
}

type End = Option<(String, Vec<Tok>)>;

impl Blocks {
    /// Nodes up to one of the `ends` tags (returned with its arguments), or to the end of the
    /// template when `ends` is empty.
    fn body(&mut self, ends: &[&str]) -> R<(Vec<Node>, End)> {
        let mut nodes = Vec::new();
        while self.at < self.items.len() {
            let item = std::mem::replace(&mut self.items[self.at], Item::Text(String::new()));
            self.at += 1;
            match item {
                Item::Text(t) => nodes.push(Node::Text(t)),
                Item::Expr(t, at) => nodes.push(Node::Out(ExprParser::new(&t, at).whole()?)),
                Item::Stmt(t, at) => {
                    let Some(Tok::Name(kw)) = t.first() else { return Err(format!("bad tag at byte {at}")) };
                    if ends.contains(&kw.as_str()) {
                        return Ok((nodes, Some((kw.clone(), t[1..].to_vec()))));
                    }
                    let kw = kw.clone();
                    self.statement(&kw, &t[1..], at, &mut nodes)?;
                }
            }
        }
        match ends.last() {
            None => Ok((nodes, None)),
            Some(e) => Err(format!("missing {{% {e} %}}")),
        }
    }

    fn statement(&mut self, kw: &str, rest: &[Tok], at: usize, nodes: &mut Vec<Node>) -> R<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!("blocks nested deeper than {MAX_DEPTH}"));
        }
        match kw {
            "if" => {
                let mut branches = vec![(ExprParser::new(rest, at).whole()?, Vec::new())];
                let mut otherwise = Vec::new();
                loop {
                    let (body, end) = self.body(&["elif", "else", "endif"])?;
                    branches.last_mut().expect("one branch").1 = body;
                    let (e, toks) = end.expect("an end tag");
                    match e.as_str() {
                        "elif" => branches.push((ExprParser::new(&toks, at).whole()?, Vec::new())),
                        "else" => {
                            otherwise = self.body(&["endif"])?.0;
                            break;
                        }
                        _ => break,
                    }
                }
                nodes.push(Node::If(branches, otherwise));
            }
            "for" => {
                let mut p = ExprParser::new(rest, at);
                let mut vars = vec![p.name()?];
                while p.eat_op(",") {
                    vars.push(p.name()?);
                }
                if !p.eat_name("in") {
                    return Err(p.err("'in' expected"));
                }
                p.enter()?;
                let iter = p.or()?;
                let cond = if p.eat_name("if") { Some(p.expr()?) } else { None };
                p.done()?;
                self.loops += 1;
                let (body, end) = self.body(&["else", "endfor"])?;
                self.loops -= 1;
                let empty = if end.is_some_and(|(e, _)| e == "else") { self.body(&["endfor"])?.0 } else { Vec::new() };
                nodes.push(Node::For { vars, iter, cond, body, empty });
            }
            "set" => {
                let mut p = ExprParser::new(rest, at);
                let name = p.name()?;
                let attr = if p.eat_op(".") { Some(p.name()?) } else { None };
                if p.eat_op("=") {
                    let value = p.expr()?;
                    p.done()?;
                    nodes.push(Node::Set { name, attr, value });
                } else {
                    p.done()?;
                    if attr.is_some() {
                        return Err(p.err("'=' expected"));
                    }
                    let body = self.body(&["endset"])?.0;
                    nodes.push(Node::SetBlock { name, body });
                }
            }
            "break" | "continue" => {
                if self.loops == 0 || !rest.is_empty() {
                    return Err(format!("'{kw}' outside a loop at byte {at}"));
                }
                nodes.push(if kw == "break" { Node::Break } else { Node::Continue });
            }
            "generation" => nodes.extend(self.body(&["endgeneration"])?.0),
            _ => return Err(format!("unsupported or unexpected tag '{kw}' at byte {at}")),
        }
        self.depth -= 1;
        Ok(())
    }
}

struct ExprParser<'a> {
    t: &'a [Tok],
    i: usize,
    depth: usize,
    at: usize,
}

impl<'a> ExprParser<'a> {
    fn new(t: &'a [Tok], at: usize) -> Self {
        ExprParser { t, i: 0, depth: 0, at }
    }
    fn err(&self, msg: &str) -> String {
        format!("{msg} in tag at byte {}", self.at)
    }
    fn peek(&self) -> Option<&'a Tok> {
        self.t.get(self.i)
    }
    fn is_op(&self, op: &str) -> bool {
        matches!(self.peek(), Some(Tok::Op(o)) if *o == op)
    }
    fn eat_op(&mut self, op: &str) -> bool {
        let hit = self.is_op(op);
        self.i += hit as usize;
        hit
    }
    fn is_name(&self, n: &str) -> bool {
        matches!(self.peek(), Some(Tok::Name(x)) if x == n)
    }
    fn eat_name(&mut self, n: &str) -> bool {
        let hit = self.is_name(n);
        self.i += hit as usize;
        hit
    }
    fn expect_op(&mut self, op: &str) -> R<()> {
        if self.eat_op(op) { Ok(()) } else { Err(self.err(&format!("'{op}' expected"))) }
    }
    fn name(&mut self) -> R<String> {
        match self.peek() {
            Some(Tok::Name(n)) => {
                self.i += 1;
                Ok(n.clone())
            }
            _ => Err(self.err("a name expected")),
        }
    }
    fn done(&self) -> R<()> {
        if self.i < self.t.len() { Err(self.err("unexpected token")) } else { Ok(()) }
    }
    fn enter(&mut self) -> R<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH { Err(self.err("expression nested too deeply")) } else { Ok(()) }
    }
    fn whole(mut self) -> R<Expr> {
        let e = self.expr()?;
        self.done()?;
        Ok(e)
    }

    fn expr(&mut self) -> R<Expr> {
        self.enter()?;
        let a = self.or()?;
        let r = if self.eat_name("if") {
            let c = self.or()?;
            let e = if self.eat_name("else") { Some(self.expr()?) } else { None };
            mk(K::Cond(a, c, e))?
        } else {
            a
        };
        self.depth -= 1;
        Ok(r)
    }

    fn or(&mut self) -> R<Expr> {
        let mut l = self.and()?;
        while self.eat_name("or") {
            let r = self.and()?;
            l = mk(K::Or(l, r))?;
        }
        Ok(l)
    }

    fn and(&mut self) -> R<Expr> {
        let mut l = self.not()?;
        while self.eat_name("and") {
            let r = self.not()?;
            l = mk(K::And(l, r))?;
        }
        Ok(l)
    }

    fn not(&mut self) -> R<Expr> {
        if self.eat_name("not") {
            self.enter()?;
            let e = self.not()?;
            self.depth -= 1;
            mk(K::Not(e))
        } else {
            self.compare()
        }
    }

    fn compare(&mut self) -> R<Expr> {
        let first = self.math1()?;
        let mut rest = Vec::new();
        loop {
            let op = match self.peek() {
                Some(Tok::Op("==")) => CmpOp::Eq,
                Some(Tok::Op("!=")) => CmpOp::Ne,
                Some(Tok::Op("<")) => CmpOp::Lt,
                Some(Tok::Op(">")) => CmpOp::Gt,
                Some(Tok::Op("<=")) => CmpOp::Le,
                Some(Tok::Op(">=")) => CmpOp::Ge,
                Some(Tok::Name(n)) if n == "in" => CmpOp::In,
                Some(Tok::Name(n)) if n == "not" && matches!(self.t.get(self.i + 1), Some(Tok::Name(m)) if m == "in") => {
                    self.i += 1;
                    CmpOp::NotIn
                }
                _ => break,
            };
            self.i += 1;
            rest.push((op, self.math1()?));
        }
        if rest.is_empty() { Ok(first) } else { mk(K::Cmp(first, rest)) }
    }

    fn math1(&mut self) -> R<Expr> {
        let mut l = self.concat()?;
        loop {
            let op = if self.eat_op("+") {
                BinOp::Add
            } else if self.eat_op("-") {
                BinOp::Sub
            } else {
                return Ok(l);
            };
            let r = self.concat()?;
            l = mk(K::Bin(op, l, r))?;
        }
    }

    fn concat(&mut self) -> R<Expr> {
        let mut l = self.math2()?;
        while self.eat_op("~") {
            let r = self.math2()?;
            l = mk(K::Bin(BinOp::Concat, l, r))?;
        }
        Ok(l)
    }

    fn math2(&mut self) -> R<Expr> {
        let mut l = self.pow()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op("*")) => BinOp::Mul,
                Some(Tok::Op("/")) => BinOp::Div,
                Some(Tok::Op("//")) => BinOp::FloorDiv,
                Some(Tok::Op("%")) => BinOp::Mod,
                _ => return Ok(l),
            };
            self.i += 1;
            let r = self.pow()?;
            l = mk(K::Bin(op, l, r))?;
        }
    }

    fn pow(&mut self) -> R<Expr> {
        let mut l = self.unary(true)?;
        while self.eat_op("**") {
            let r = self.unary(true)?;
            l = mk(K::Bin(BinOp::Pow, l, r))?;
        }
        Ok(l)
    }

    fn unary(&mut self, filters: bool) -> R<Expr> {
        self.enter()?;
        let e = if self.eat_op("-") {
            let x = self.unary(false)?;
            mk(K::Neg(x))?
        } else if self.eat_op("+") {
            self.unary(false)?
        } else {
            let p = self.primary()?;
            self.postfix(p)?
        };
        let e = if filters { self.filters(e)? } else { e };
        self.depth -= 1;
        Ok(e)
    }

    fn primary(&mut self) -> R<Expr> {
        let lit = |l| mk(K::Lit(l));
        let tok = self.peek().ok_or_else(|| self.err("a value expected"))?;
        self.i += 1;
        match tok {
            Tok::Name(n) => match n.as_str() {
                "true" | "True" => lit(Lit::Bool(true)),
                "false" | "False" => lit(Lit::Bool(false)),
                "none" | "None" => lit(Lit::None),
                _ => mk(K::Var(n.clone())),
            },
            Tok::Str(s) => {
                let mut s = s.clone();
                while let Some(Tok::Str(x)) = self.peek() {
                    s.push_str(x);
                    self.i += 1;
                }
                lit(Lit::Str(s))
            }
            Tok::Int(v) => lit(Lit::Int(*v)),
            Tok::Float(v) => lit(Lit::Float(*v)),
            Tok::Op("(") => {
                if self.eat_op(")") {
                    return mk(K::List(Vec::new()));
                }
                let e = self.expr()?;
                if !self.is_op(",") {
                    self.expect_op(")")?;
                    return Ok(e);
                }
                let mut items = vec![e];
                while self.eat_op(",") {
                    if self.is_op(")") {
                        break;
                    }
                    items.push(self.expr()?);
                }
                self.expect_op(")")?;
                mk(K::List(items))
            }
            Tok::Op("[") => {
                let mut items = Vec::new();
                while !self.eat_op("]") {
                    items.push(self.expr()?);
                    if !self.eat_op(",") {
                        self.expect_op("]")?;
                        break;
                    }
                }
                mk(K::List(items))
            }
            Tok::Op("{") => {
                let mut items = Vec::new();
                while !self.eat_op("}") {
                    let k = self.expr()?;
                    self.expect_op(":")?;
                    items.push((k, self.expr()?));
                    if !self.eat_op(",") {
                        self.expect_op("}")?;
                        break;
                    }
                }
                mk(K::Dict(items))
            }
            _ => Err(self.err("a value expected")),
        }
    }

    fn postfix(&mut self, mut e: Expr) -> R<Expr> {
        loop {
            if self.eat_op(".") {
                e = match self.peek() {
                    Some(Tok::Name(n)) => mk(K::Attr(e, n.clone()))?,
                    Some(Tok::Int(i)) => mk(K::Index(e, mk(K::Lit(Lit::Int(*i)))?))?,
                    _ => return Err(self.err("attribute name expected")),
                };
                self.i += 1;
            } else if self.eat_op("[") {
                let start = if self.is_op(":") { None } else { Some(self.expr()?) };
                if self.eat_op(":") {
                    let stop = if self.is_op(":") || self.is_op("]") { None } else { Some(self.expr()?) };
                    let step = if self.eat_op(":") && !self.is_op("]") { Some(self.expr()?) } else { None };
                    self.expect_op("]")?;
                    e = mk(K::Slice(e, start, stop, step))?;
                } else {
                    self.expect_op("]")?;
                    e = mk(K::Index(e, start.ok_or_else(|| self.err("index expected"))?))?;
                }
            } else if self.eat_op("(") {
                let a = self.args()?;
                e = mk(K::Call(e, a))?;
            } else {
                return Ok(e);
            }
        }
    }

    /// Call arguments after `(`, up to and including `)`.
    fn args(&mut self) -> R<Args> {
        let (mut a, mut kw) = (Vec::new(), Vec::new());
        if self.eat_op(")") {
            return Ok((a, kw));
        }
        loop {
            if let (Some(Tok::Name(n)), Some(Tok::Op("="))) = (self.t.get(self.i), self.t.get(self.i + 1)) {
                self.i += 2;
                kw.push((n.clone(), self.expr()?));
            } else if kw.is_empty() {
                a.push(self.expr()?);
            } else {
                return Err(self.err("positional argument after keyword argument"));
            }
            if self.eat_op(")") {
                return Ok((a, kw));
            }
            self.expect_op(",")?;
            if self.eat_op(")") {
                return Ok((a, kw));
            }
        }
    }

    fn starts_value(&self) -> bool {
        match self.peek() {
            Some(Tok::Name(n)) => !KEYWORDS.contains(&n.as_str()),
            Some(Tok::Str(_) | Tok::Int(_) | Tok::Float(_)) => true,
            Some(Tok::Op(o)) => matches!(*o, "[" | "{"),
            None => false,
        }
    }

    fn filters(&mut self, mut e: Expr) -> R<Expr> {
        loop {
            if self.eat_op("|") {
                let name = self.name()?;
                if !FILTERS.contains(&name.as_str()) {
                    return Err(self.err(&format!("unsupported filter '{name}'")));
                }
                let a = if self.eat_op("(") { self.args()? } else { (Vec::new(), Vec::new()) };
                e = mk(K::Filter(e, name, a))?;
            } else if self.eat_name("is") {
                let neg = self.eat_name("not");
                let name = self.name()?;
                if !TESTS.contains(&name.as_str()) {
                    return Err(self.err(&format!("unsupported test '{name}'")));
                }
                let args = if self.eat_op("(") {
                    self.args()?.0
                } else if TESTS_WITH_ARG.contains(&name.as_str()) && self.starts_value() {
                    self.enter()?;
                    let p = self.primary()?;
                    let p = self.postfix(p)?;
                    self.depth -= 1;
                    vec![p]
                } else {
                    Vec::new()
                };
                e = mk(K::Test(e, name, args, neg))?;
            } else {
                return Ok(e);
            }
        }
    }
}

// ── Values ──────────────────────────────────────────────────────────────────

/// Runtime value. Lists and dicts carry their nesting depth; a namespace counts as deeper than
/// any allowed value, so it can never be nested (no cycles, bounded recursion everywhere).
#[derive(Clone, Debug)]
enum Value {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    List(Rc<Seq>),
    Dict(Rc<Map>),
    Ns(Rc<RefCell<Vec<(Rc<str>, Value)>>>),
}

#[derive(Debug)]
struct Seq {
    depth: usize,
    items: Vec<Value>,
}

#[derive(Debug)]
struct Map {
    depth: usize,
    items: Vec<(Rc<str>, Value)>,
}

fn vdepth(v: &Value) -> usize {
    match v {
        Value::List(s) => s.depth,
        Value::Dict(m) => m.depth,
        Value::Ns(_) => MAX_DEPTH + 1,
        _ => 0,
    }
}

fn new_list(items: Vec<Value>) -> R<Value> {
    if items.len() > MAX_LIST {
        return Err(format!("list longer than {MAX_LIST}"));
    }
    let depth = 1 + items.iter().map(vdepth).max().unwrap_or(0);
    if depth > MAX_DEPTH {
        return Err(format!("value nested deeper than {MAX_DEPTH}"));
    }
    Ok(Value::List(Rc::new(Seq { depth, items })))
}

/// A dict; a repeated key keeps its first position and its last value (like Python).
fn new_dict(pairs: Vec<(Rc<str>, Value)>) -> R<Value> {
    if pairs.len() > MAX_LIST {
        return Err(format!("dict larger than {MAX_LIST}"));
    }
    let mut seen: HashMap<Rc<str>, usize> = HashMap::new();
    let mut items: Vec<(Rc<str>, Value)> = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        match seen.get(&k) {
            Some(&i) => items[i].1 = v,
            None => {
                seen.insert(k.clone(), items.len());
                items.push((k, v));
            }
        }
    }
    let depth = 1 + items.iter().map(|(_, v)| vdepth(v)).max().unwrap_or(0);
    if depth > MAX_DEPTH {
        return Err(format!("value nested deeper than {MAX_DEPTH}"));
    }
    Ok(Value::Dict(Rc::new(Map { depth, items })))
}

fn from_json(j: &Json) -> R<Value> {
    Ok(match j {
        Json::Null => Value::None,
        Json::Bool(b) => Value::Bool(*b),
        Json::Int(i) => Value::Int(*i),
        Json::Num(f) => Value::Float(*f),
        Json::Str(s) => Value::Str(s.as_str().into()),
        Json::List(l) => new_list(l.iter().map(from_json).collect::<R<_>>()?)?,
        Json::Object(m) => new_dict(m.iter().map(|(k, v)| Ok((k.as_str().into(), from_json(v)?))).collect::<R<_>>()?)?,
    })
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Undefined | Value::None => false,
        Value::Bool(b) => *b,
        Value::Int(i) => *i != 0,
        Value::Float(f) => *f != 0.0,
        Value::Str(s) => !s.is_empty(),
        Value::List(l) => !l.items.is_empty(),
        Value::Dict(m) => !m.items.is_empty(),
        Value::Ns(_) => true,
    }
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Undefined => "undefined",
        Value::None => "none",
        Value::Bool(_) => "bool",
        Value::Int(_) => "int",
        Value::Float(_) => "float",
        Value::Str(_) => "string",
        Value::List(_) => "list",
        Value::Dict(_) => "dict",
        Value::Ns(_) => "namespace",
    }
}

#[derive(Clone, Copy)]
enum Num {
    I(i64),
    F(f64),
}

fn num(v: &Value) -> Option<Num> {
    match v {
        Value::Int(i) => Some(Num::I(*i)),
        Value::Bool(b) => Some(Num::I(*b as i64)),
        Value::Float(f) => Some(Num::F(*f)),
        _ => None,
    }
}

fn as_f64(n: Num) -> f64 {
    match n {
        Num::I(i) => i as f64,
        Num::F(f) => f,
    }
}

fn as_int(v: &Value) -> Option<i64> {
    match v {
        Value::Int(i) => Some(*i),
        Value::Bool(b) => Some(*b as i64),
        _ => None,
    }
}

/// Python `repr(float)`.
fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let e = format!("{f:e}");
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if (-4..16).contains(&exp) {
        let s = format!("{f}");
        if s.contains('.') { s } else { s + ".0" }
    } else {
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// Python `repr(str)`.
fn py_repr_str(s: &str, out: &mut String) {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c == '\x7f' => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(q);
}

/// Python `str(v)` (top level) or `repr(v)` (inside containers).
fn write_py(v: &Value, top: bool, out: &mut String) -> R<()> {
    match v {
        Value::Undefined => {}
        Value::None => out.push_str("None"),
        Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Float(f) => out.push_str(&py_float(*f)),
        Value::Str(s) if top => out.push_str(s),
        Value::Str(s) => py_repr_str(s, out),
        Value::List(l) => {
            out.push('[');
            for (i, x) in l.items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py(x, false, out)?;
            }
            out.push(']');
        }
        Value::Dict(m) => {
            out.push('{');
            for (i, (k, x)) in m.items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_repr_str(k, out);
                out.push_str(": ");
                write_py(x, false, out)?;
            }
            out.push('}');
        }
        Value::Ns(_) => out.push_str("<Namespace>"),
    }
    if out.len() > MAX_OUTPUT_BYTES { Err("string longer than the output limit".into()) } else { Ok(()) }
}

struct JsonStyle<'a> {
    item: &'a str,
    key: &'a str,
    indent: Option<usize>,
}

fn py_json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python `json.dumps(v, ensure_ascii=False)` with the given separators and indent.
fn write_json(v: &Value, st: &JsonStyle, level: usize, out: &mut String) -> R<()> {
    let newline = |out: &mut String, level: usize| -> R<()> {
        if let Some(n) = st.indent {
            if out.len() + 1 + n * level > MAX_OUTPUT_BYTES {
                return Err("string longer than the output limit".into());
            }
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * level));
        }
        Ok(())
    };
    match v {
        Value::Undefined | Value::None => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Float(f) if f.is_nan() => out.push_str("NaN"),
        Value::Float(f) if f.is_infinite() => out.push_str(if *f > 0.0 { "Infinity" } else { "-Infinity" }),
        Value::Float(f) => out.push_str(&py_float(*f)),
        Value::Str(s) => py_json_str(s, out),
        Value::List(l) if l.items.is_empty() => out.push_str("[]"),
        Value::List(l) => {
            out.push('[');
            for (i, x) in l.items.iter().enumerate() {
                if i > 0 {
                    out.push_str(st.item);
                }
                newline(out, level + 1)?;
                write_json(x, st, level + 1, out)?;
            }
            newline(out, level)?;
            out.push(']');
        }
        Value::Dict(m) if m.items.is_empty() => out.push_str("{}"),
        Value::Dict(m) => {
            out.push('{');
            for (i, (k, x)) in m.items.iter().enumerate() {
                if i > 0 {
                    out.push_str(st.item);
                }
                newline(out, level + 1)?;
                py_json_str(k, out);
                out.push_str(st.key);
                write_json(x, st, level + 1, out)?;
            }
            newline(out, level)?;
            out.push('}');
        }
        Value::Ns(_) => return Err("a namespace is not JSON serializable".into()),
    }
    if out.len() > MAX_OUTPUT_BYTES { Err("string longer than the output limit".into()) } else { Ok(()) }
}

fn arg<'v>(a: &'v [Value], kw: &'v [(String, Value)], pos: usize, name: &str) -> Option<&'v Value> {
    a.get(pos).or_else(|| kw.iter().find(|(k, _)| k == name).map(|(_, v)| v))
}

fn str_arg<'v>(a: &'v [Value], kw: &'v [(String, Value)], pos: usize, name: &str) -> R<Option<&'v str>> {
    match arg(a, kw, pos, name) {
        None | Some(Value::None | Value::Undefined) => Ok(None),
        Some(Value::Str(s)) => Ok(Some(s)),
        Some(v) => Err(format!("argument '{name}' must be a string, not {}", type_name(v))),
    }
}

fn int_arg(a: &[Value], kw: &[(String, Value)], pos: usize, name: &str) -> R<Option<i64>> {
    match arg(a, kw, pos, name) {
        None | Some(Value::None | Value::Undefined) => Ok(None),
        Some(v) => as_int(v).map(Some).ok_or_else(|| format!("argument '{name}' must be an integer")),
    }
}

/// Python slice indices.
fn slice_indices(len: usize, start: Option<i64>, stop: Option<i64>, step: i64) -> R<Vec<usize>> {
    if step == 0 {
        return Err("slice step cannot be zero".into());
    }
    let len = len as i64;
    let mut out = Vec::new();
    if step > 0 {
        let fix = |x: i64| if x < 0 { (x + len).max(0) } else { x.min(len) };
        let (mut i, stop) = (start.map_or(0, fix), stop.map_or(len, fix));
        while i < stop {
            out.push(i as usize);
            i += step;
        }
    } else {
        let fix = |x: i64| if x < 0 { (x + len).max(-1) } else { x.min(len - 1) };
        let (mut i, stop) = (start.map_or(len - 1, fix), stop.map_or(-1, fix));
        while i > stop {
            out.push(i as usize);
            i += step;
        }
    }
    Ok(out)
}

fn py_strip<'s>(s: &'s str, chars: Option<&str>, left: bool, right: bool) -> &'s str {
    let pred = |c: char| chars.map_or(c.is_whitespace(), |set| set.contains(c));
    let s = if left { s.trim_start_matches(pred) } else { s };
    if right { s.trim_end_matches(pred) } else { s }
}

fn py_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cased = false;
    for c in s.chars() {
        if prev_cased { out.extend(c.to_lowercase()) } else { out.extend(c.to_uppercase()) }
        prev_cased = c.is_alphabetic();
    }
    out
}

fn py_capitalize(s: &str) -> String {
    let mut it = s.chars();
    match it.next() {
        Some(c) => c.to_uppercase().chain(it.as_str().to_lowercase().chars()).collect(),
        None => String::new(),
    }
}

// ── Interpreter ─────────────────────────────────────────────────────────────

#[derive(PartialEq)]
enum Flow {
    Normal,
    Break,
    Continue,
}

struct Rt {
    scopes: Vec<Vec<(Rc<str>, Value)>>,
    out: String,
    iters: usize,
    work: usize,
    loop_keys: [Rc<str>; 8],
}

impl Rt {
    fn new(globals: Vec<(Rc<str>, Value)>) -> Self {
        let loop_keys = ["loop", "index", "index0", "revindex", "revindex0", "first", "last", "length"].map(Rc::from);
        Rt { scopes: vec![globals, Vec::new()], out: String::new(), iters: 0, work: 0, loop_keys }
    }

    fn charge(&mut self, n: usize) -> R<()> {
        self.work = self.work.saturating_add(n);
        if self.work > MAX_WORK { Err("template exceeded its work budget".into()) } else { Ok(()) }
    }

    fn tick(&mut self) -> R<()> {
        self.iters += 1;
        if self.iters > MAX_LOOP_ITERATIONS {
            Err(format!("more than {MAX_LOOP_ITERATIONS} loop iterations"))
        } else {
            Ok(())
        }
    }

    fn emit(&mut self, s: &str) -> R<()> {
        if self.out.len() + s.len() > MAX_OUTPUT_BYTES {
            return Err(format!("output longer than {MAX_OUTPUT_BYTES} bytes"));
        }
        self.out.push_str(s);
        Ok(())
    }

    fn lookup(&self, name: &str) -> Option<&Value> {
        self.scopes.iter().rev().find_map(|f| f.iter().find(|(k, _)| &**k == name).map(|(_, v)| v))
    }

    fn assign(&mut self, name: Rc<str>, v: Value) {
        let frame = self.scopes.last_mut().expect("a frame");
        match frame.iter_mut().find(|(k, _)| *k == name) {
            Some(slot) => slot.1 = v,
            None => frame.push((name, v)),
        }
    }

    fn str_value(&mut self, s: String) -> R<Value> {
        if s.len() > MAX_OUTPUT_BYTES {
            return Err("string longer than the output limit".into());
        }
        self.charge(s.len())?;
        Ok(Value::Str(s.into()))
    }

    fn to_str(&mut self, v: &Value) -> R<Rc<str>> {
        if let Value::Str(s) = v {
            return Ok(s.clone());
        }
        let mut out = String::new();
        write_py(v, true, &mut out)?;
        self.charge(out.len())?;
        Ok(out.into())
    }

    fn exec(&mut self, nodes: &[Node]) -> R<Flow> {
        for n in nodes {
            match n {
                Node::Text(t) => self.emit(t)?,
                Node::Out(e) => {
                    let v = self.eval(e)?;
                    let s = self.to_str(&v)?;
                    self.emit(&s)?;
                }
                Node::If(branches, otherwise) => {
                    let mut taken = otherwise;
                    for (c, body) in branches {
                        if truthy(&self.eval(c)?) {
                            taken = body;
                            break;
                        }
                    }
                    let f = self.exec(taken)?;
                    if f != Flow::Normal {
                        return Ok(f);
                    }
                }
                Node::For { vars, iter, cond, body, empty } => self.run_for(vars, iter, cond.as_ref(), body, empty)?,
                Node::Set { name, attr: None, value } => {
                    let v = self.eval(value)?;
                    self.assign(name.as_str().into(), v);
                }
                Node::Set { name, attr: Some(attr), value } => {
                    let v = self.eval(value)?;
                    let Some(Value::Ns(ns)) = self.lookup(name) else {
                        return Err(format!("cannot set attribute '{attr}': '{name}' is not a namespace"));
                    };
                    if vdepth(&v) > MAX_DEPTH {
                        return Err("a namespace cannot hold a namespace or a value nested that deeply".into());
                    }
                    let mut ns = ns.borrow_mut();
                    match ns.iter_mut().find(|(k, _)| &**k == attr.as_str()) {
                        Some(slot) => slot.1 = v,
                        None => ns.push((attr.as_str().into(), v)),
                    }
                }
                Node::SetBlock { name, body } => {
                    let saved = std::mem::take(&mut self.out);
                    let r = self.exec(body);
                    let captured = std::mem::replace(&mut self.out, saved);
                    let f = r?;
                    self.charge(captured.len())?;
                    self.assign(name.as_str().into(), Value::Str(captured.into()));
                    if f != Flow::Normal {
                        return Ok(f);
                    }
                }
                Node::Break => return Ok(Flow::Break),
                Node::Continue => return Ok(Flow::Continue),
            }
        }
        Ok(Flow::Normal)
    }

    fn bind(&mut self, vars: &[String], x: Value) -> R<()> {
        if let [one] = vars {
            self.assign(one.as_str().into(), x);
            return Ok(());
        }
        match &x {
            Value::List(l) if l.items.len() == vars.len() => {
                for (n, v) in vars.iter().zip(l.items.iter()) {
                    self.assign(n.as_str().into(), v.clone());
                }
                Ok(())
            }
            _ => Err(format!("cannot unpack a {} into {} names", type_name(&x), vars.len())),
        }
    }

    fn iterate(&mut self, v: &Value) -> R<Vec<Value>> {
        Ok(match v {
            Value::List(l) => {
                self.charge(l.items.len())?;
                l.items.clone()
            }
            Value::Dict(m) => {
                self.charge(m.items.len())?;
                m.items.iter().map(|(k, _)| Value::Str(k.clone())).collect()
            }
            Value::Str(s) => {
                self.charge(s.len())?;
                s.chars().map(|c| Value::Str(c.to_string().into())).collect()
            }
            Value::Undefined => Vec::new(),
            other => return Err(format!("a {} is not iterable", type_name(other))),
        })
    }

    fn run_for(&mut self, vars: &[String], iter: &Expr, cond: Option<&Expr>, body: &[Node], empty: &[Node]) -> R<()> {
        let it = self.eval(iter)?;
        let mut items = self.iterate(&it)?;
        if let Some(c) = cond {
            let mut kept = Vec::new();
            for x in items {
                self.tick()?;
                self.scopes.push(Vec::new());
                self.bind(vars, x.clone())?;
                let ok = truthy(&self.eval(c)?);
                self.scopes.pop();
                if ok {
                    kept.push(x);
                }
            }
            items = kept;
        }
        if items.is_empty() {
            self.exec(empty)?;
            return Ok(());
        }
        let n = items.len();
        for (i, x) in items.into_iter().enumerate() {
            self.tick()?;
            self.scopes.push(Vec::new());
            self.bind(vars, x)?;
            let k = &self.loop_keys;
            let lp = Value::Dict(Rc::new(Map {
                depth: 1,
                items: vec![
                    (k[1].clone(), Value::Int(i as i64 + 1)),
                    (k[2].clone(), Value::Int(i as i64)),
                    (k[3].clone(), Value::Int((n - i) as i64)),
                    (k[4].clone(), Value::Int((n - i - 1) as i64)),
                    (k[5].clone(), Value::Bool(i == 0)),
                    (k[6].clone(), Value::Bool(i + 1 == n)),
                    (k[7].clone(), Value::Int(n as i64)),
                ],
            }));
            let name = k[0].clone();
            self.assign(name, lp);
            let f = self.exec(body)?;
            self.scopes.pop();
            if f == Flow::Break {
                break;
            }
        }
        Ok(())
    }

    fn eval(&mut self, e: &Expr) -> R<Value> {
        Ok(match &*e.k {
            K::Lit(l) => match l {
                Lit::None => Value::None,
                Lit::Bool(b) => Value::Bool(*b),
                Lit::Int(i) => Value::Int(*i),
                Lit::Float(f) => Value::Float(*f),
                Lit::Str(s) => Value::Str(s.as_str().into()),
            },
            K::Var(n) => self.lookup(n).cloned().unwrap_or(Value::Undefined),
            K::Attr(o, n) => {
                let o = self.eval(o)?;
                self.attr(&o, n)?
            }
            K::Index(o, i) => {
                let o = self.eval(o)?;
                let i = self.eval(i)?;
                self.item(&o, &i)?
            }
            K::Slice(o, a, b, c) => {
                let o = self.eval(o)?;
                let mut idx = [None, None, None];
                for (slot, x) in idx.iter_mut().zip([a, b, c]) {
                    if let Some(x) = x {
                        match self.eval(x)? {
                            Value::None | Value::Undefined => {}
                            v => *slot = Some(as_int(&v).ok_or("slice indices must be integers")?),
                        }
                    }
                }
                self.slice(&o, idx[0], idx[1], idx[2].unwrap_or(1))?
            }
            K::Call(f, a) => self.call(f, a)?,
            K::Filter(x, name, a) => {
                let v = self.eval(x)?;
                let (a, kw) = self.eval_args(a)?;
                self.filter(v, name, &a, &kw)?
            }
            K::Test(x, name, a, neg) => {
                let v = self.eval(x)?;
                let a = a.iter().map(|x| self.eval(x)).collect::<R<Vec<_>>>()?;
                Value::Bool(self.test(&v, name, &a)? != *neg)
            }
            K::Neg(x) => match self.eval(x)? {
                Value::Int(i) => Value::Int(i.checked_neg().ok_or("integer overflow")?),
                Value::Bool(b) => Value::Int(-(b as i64)),
                Value::Float(f) => Value::Float(-f),
                v => return Err(format!("bad operand type for unary -: {}", type_name(&v))),
            },
            K::Not(x) => Value::Bool(!truthy(&self.eval(x)?)),
            K::And(a, b) => {
                let l = self.eval(a)?;
                if truthy(&l) { self.eval(b)? } else { l }
            }
            K::Or(a, b) => {
                let l = self.eval(a)?;
                if truthy(&l) { l } else { self.eval(b)? }
            }
            K::Bin(op, a, b) => {
                let l = self.eval(a)?;
                let r = self.eval(b)?;
                self.binary(*op, l, r)?
            }
            K::Cmp(first, rest) => {
                let mut l = self.eval(first)?;
                for (op, x) in rest {
                    let r = self.eval(x)?;
                    if !self.compare(*op, &l, &r)? {
                        return Ok(Value::Bool(false));
                    }
                    l = r;
                }
                Value::Bool(true)
            }
            K::Cond(a, c, b) => {
                if truthy(&self.eval(c)?) {
                    self.eval(a)?
                } else if let Some(b) = b {
                    self.eval(b)?
                } else {
                    Value::Undefined
                }
            }
            K::List(v) => {
                let items = v.iter().map(|x| self.eval(x)).collect::<R<Vec<_>>>()?;
                new_list(items)?
            }
            K::Dict(v) => {
                let mut pairs = Vec::with_capacity(v.len());
                for (k, x) in v {
                    let k = self.eval(k)?;
                    let k = self.to_str(&k)?;
                    pairs.push((k, self.eval(x)?));
                }
                new_dict(pairs)?
            }
        })
    }

    fn eval_args(&mut self, (a, kw): &Args) -> R<(Vec<Value>, Vec<(String, Value)>)> {
        let a = a.iter().map(|x| self.eval(x)).collect::<R<Vec<_>>>()?;
        let kw = kw.iter().map(|(k, x)| Ok((k.clone(), self.eval(x)?))).collect::<R<Vec<_>>>()?;
        Ok((a, kw))
    }

    fn attr(&mut self, o: &Value, name: &str) -> R<Value> {
        Ok(match o {
            Value::Dict(m) => {
                self.charge(m.items.len())?;
                m.items.iter().find(|(k, _)| &**k == name).map_or(Value::Undefined, |(_, v)| v.clone())
            }
            Value::Ns(ns) => ns.borrow().iter().find(|(k, _)| &**k == name).map_or(Value::Undefined, |(_, v)| v.clone()),
            _ => Value::Undefined,
        })
    }

    fn item(&mut self, o: &Value, i: &Value) -> R<Value> {
        let norm = |i: i64, len: usize| {
            let j = if i < 0 { i + len as i64 } else { i };
            (0..len as i64).contains(&j).then_some(j as usize)
        };
        Ok(match (o, i) {
            (Value::Dict(_) | Value::Ns(_), Value::Str(k)) => self.attr(o, k)?,
            (Value::List(l), i) if as_int(i).is_some() => {
                norm(as_int(i).unwrap_or(0), l.items.len()).map_or(Value::Undefined, |j| l.items[j].clone())
            }
            (Value::Str(s), i) if as_int(i).is_some() => {
                self.charge(s.len())?;
                let n = s.chars().count();
                norm(as_int(i).unwrap_or(0), n)
                    .and_then(|j| s.chars().nth(j))
                    .map_or(Value::Undefined, |c| Value::Str(c.to_string().into()))
            }
            _ => Value::Undefined,
        })
    }

    fn slice(&mut self, o: &Value, start: Option<i64>, stop: Option<i64>, step: i64) -> R<Value> {
        match o {
            Value::List(l) => {
                self.charge(l.items.len())?;
                let idx = slice_indices(l.items.len(), start, stop, step)?;
                new_list(idx.into_iter().map(|i| l.items[i].clone()).collect())
            }
            Value::Str(s) => {
                self.charge(s.len())?;
                let chars: Vec<char> = s.chars().collect();
                let idx = slice_indices(chars.len(), start, stop, step)?;
                Ok(Value::Str(idx.into_iter().map(|i| chars[i]).collect::<String>().into()))
            }
            Value::Undefined => Ok(Value::Undefined),
            v => Err(format!("a {} cannot be sliced", type_name(v))),
        }
    }

    fn call(&mut self, f: &Expr, a: &Args) -> R<Value> {
        match &*f.k {
            K::Attr(o, m) => {
                let o = self.eval(o)?;
                let (a, kw) = self.eval_args(a)?;
                self.method(&o, m, &a, &kw)
            }
            K::Var(n) if self.lookup(n).is_none() => {
                let (a, kw) = self.eval_args(a)?;
                self.builtin(n, &a, &kw)
            }
            _ => Err("value is not callable".into()),
        }
    }

    fn builtin(&mut self, name: &str, a: &[Value], kw: &[(String, Value)]) -> R<Value> {
        match name {
            "range" => {
                let ints = a.iter().map(|v| as_int(v).ok_or("range() takes integers")).collect::<Result<Vec<_>, _>>()?;
                let (start, stop, step) = match ints[..] {
                    [stop] => (0, stop, 1),
                    [start, stop] => (start, stop, 1),
                    [start, stop, step] => (start, stop, step),
                    _ => return Err("range() takes 1 to 3 arguments".into()),
                };
                if step == 0 {
                    return Err("range() step cannot be zero".into());
                }
                let (start, stop, step) = (start as i128, stop as i128, step as i128);
                let len = if step > 0 && start < stop {
                    (stop - start - 1) / step + 1
                } else if step < 0 && start > stop {
                    (start - stop - 1) / -step + 1
                } else {
                    0
                };
                if len > MAX_LIST as i128 {
                    return Err(format!("range longer than {MAX_LIST}"));
                }
                self.charge(len as usize)?;
                new_list((0..len).map(|i| Value::Int((start + i * step) as i64)).collect())
            }
            "namespace" | "dict" => {
                let mut pairs: Vec<(Rc<str>, Value)> = Vec::new();
                match a {
                    [] => {}
                    [Value::Dict(m)] => pairs.extend(m.items.iter().cloned()),
                    _ => return Err(format!("{name}() takes keyword arguments or one dict")),
                }
                pairs.extend(kw.iter().map(|(k, v)| (k.as_str().into(), v.clone())));
                if name == "dict" {
                    return new_dict(pairs);
                }
                if pairs.iter().any(|(_, v)| vdepth(v) > MAX_DEPTH) {
                    return Err("a namespace cannot hold a namespace or a value nested that deeply".into());
                }
                let Value::Dict(m) = new_dict(pairs)? else { unreachable!("new_dict makes a dict") };
                Ok(Value::Ns(Rc::new(RefCell::new(m.items.clone()))))
            }
            "raise_exception" => {
                let msg = match a.first() {
                    Some(v) => self.to_str(v)?.to_string(),
                    None => String::new(),
                };
                Err(format!("template error: {msg}"))
            }
            _ => Err(format!("unknown function '{name}'")),
        }
    }

    fn method(&mut self, o: &Value, m: &str, a: &[Value], kw: &[(String, Value)]) -> R<Value> {
        match o {
            Value::Str(s) => self.str_method(s, m, a, kw),
            Value::Dict(d) => match m {
                "items" => {
                    self.charge(d.items.len())?;
                    let pairs = d.items.iter().map(|(k, v)| new_list(vec![Value::Str(k.clone()), v.clone()])).collect::<R<Vec<_>>>()?;
                    new_list(pairs)
                }
                "keys" => {
                    self.charge(d.items.len())?;
                    new_list(d.items.iter().map(|(k, _)| Value::Str(k.clone())).collect())
                }
                "values" => {
                    self.charge(d.items.len())?;
                    new_list(d.items.iter().map(|(_, v)| v.clone()).collect())
                }
                "get" => {
                    let k = arg(a, kw, 0, "key").ok_or("get() needs a key")?;
                    let v = self.item(o, k)?;
                    Ok(match v {
                        Value::Undefined => arg(a, kw, 1, "default").cloned().unwrap_or(Value::None),
                        v => v,
                    })
                }
                _ => Err(format!("unknown dict method '{m}'")),
            },
            _ => Err(format!("unknown method '{m}' on a {}", type_name(o))),
        }
    }

    fn str_method(&mut self, s: &str, m: &str, a: &[Value], kw: &[(String, Value)]) -> R<Value> {
        self.charge(s.len())?;
        match m {
            "startswith" | "endswith" => {
                let x = arg(a, kw, 0, "prefix").ok_or_else(|| format!("{m}() needs an argument"))?;
                let one = |p: &Value| -> R<bool> {
                    let Value::Str(p) = p else { return Err(format!("{m}() takes strings")) };
                    Ok(if m == "startswith" { s.starts_with(&**p) } else { s.ends_with(&**p) })
                };
                let hit = match x {
                    Value::List(l) => {
                        let mut hit = false;
                        for p in &l.items {
                            hit |= one(p)?;
                        }
                        hit
                    }
                    p => one(p)?,
                };
                Ok(Value::Bool(hit))
            }
            "strip" | "lstrip" | "rstrip" => {
                let chars = str_arg(a, kw, 0, "chars")?;
                let r = py_strip(s, chars, m != "rstrip", m != "lstrip");
                Ok(Value::Str(r.into()))
            }
            "split" => {
                let sep = str_arg(a, kw, 0, "sep")?;
                let max = int_arg(a, kw, 1, "maxsplit")?.unwrap_or(-1);
                let parts: Vec<String> = match sep {
                    Some("") => return Err("empty separator".into()),
                    Some(sep) if max >= 0 => s.splitn(max as usize + 1, sep).map(str::to_string).collect(),
                    Some(sep) => s.split(sep).map(str::to_string).collect(),
                    None => {
                        let mut out = Vec::new();
                        let mut rest = s.trim_start();
                        while !rest.is_empty() {
                            if max >= 0 && out.len() as i64 == max {
                                out.push(rest.to_string());
                                break;
                            }
                            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                            out.push(rest[..end].to_string());
                            rest = rest[end..].trim_start();
                        }
                        out
                    }
                };
                new_list(parts.into_iter().map(|p| Value::Str(p.into())).collect())
            }
            "replace" => {
                let old = str_arg(a, kw, 0, "old")?.ok_or("replace() needs two strings")?;
                let new = str_arg(a, kw, 1, "new")?.ok_or("replace() needs two strings")?;
                let count = int_arg(a, kw, 2, "count")?.unwrap_or(-1);
                let hits = if old.is_empty() { s.chars().count() + 1 } else { s.matches(old).count() };
                let hits = if count >= 0 { hits.min(count as usize) } else { hits };
                let size = (s.len() as u128) + (hits as u128) * (new.len() as u128);
                if size > MAX_OUTPUT_BYTES as u128 {
                    return Err("string longer than the output limit".into());
                }
                let r = if count >= 0 { s.replacen(old, new, count as usize) } else { s.replace(old, new) };
                self.str_value(r)
            }
            "upper" => self.str_value(s.to_uppercase()),
            "lower" => self.str_value(s.to_lowercase()),
            "title" => self.str_value(py_title(s)),
            "capitalize" => self.str_value(py_capitalize(s)),
            "find" => {
                let sub = str_arg(a, kw, 0, "sub")?.ok_or("find() needs a string")?;
                Ok(Value::Int(s.find(sub).map_or(-1, |b| s[..b].chars().count() as i64)))
            }
            "count" => {
                let sub = str_arg(a, kw, 0, "sub")?.ok_or("count() needs a string")?;
                Ok(Value::Int(if sub.is_empty() { s.chars().count() + 1 } else { s.matches(sub).count() } as i64))
            }
            "join" => {
                let items = arg(a, kw, 0, "iterable").cloned().unwrap_or(Value::Undefined);
                self.join(&items, s)
            }
            _ => Err(format!("unknown string method '{m}'")),
        }
    }

    fn join(&mut self, items: &Value, sep: &str) -> R<Value> {
        let items = self.iterate(items)?;
        let mut out = String::new();
        for (i, x) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(sep);
            }
            let s = self.to_str(x)?;
            out.push_str(&s);
            if out.len() > MAX_OUTPUT_BYTES {
                return Err("string longer than the output limit".into());
            }
        }
        self.str_value(out)
    }

    fn length(&mut self, v: &Value) -> R<usize> {
        Ok(match v {
            Value::Str(s) => {
                self.charge(s.len())?;
                s.chars().count()
            }
            Value::List(l) => l.items.len(),
            Value::Dict(m) => m.items.len(),
            Value::Undefined => 0,
            v => return Err(format!("a {} has no length", type_name(v))),
        })
    }

    fn filter(&mut self, v: Value, name: &str, a: &[Value], kw: &[(String, Value)]) -> R<Value> {
        match name {
            "tojson" => {
                let indent = int_arg(a, kw, 0, "indent")?;
                if indent.is_some_and(|n| !(0..=32).contains(&n)) {
                    return Err("tojson indent must be between 0 and 32".into());
                }
                let indent = indent.map(|n| n as usize);
                let st = JsonStyle { item: if indent.is_some() { "," } else { ", " }, key: ": ", indent };
                let mut out = String::new();
                write_json(&v, &st, 0, &mut out)?;
                self.str_value(out)
            }
            "safe" => Ok(v),
            "string" => Ok(Value::Str(self.to_str(&v)?)),
            "trim" => {
                let s = self.to_str(&v)?;
                let chars = str_arg(a, kw, 0, "chars")?;
                Ok(Value::Str(py_strip(&s, chars, true, true).into()))
            }
            "length" | "count" => Ok(Value::Int(self.length(&v)? as i64)),
            "first" | "last" => Ok(match &v {
                Value::List(l) => (if name == "first" { l.items.first() } else { l.items.last() }).cloned().unwrap_or(Value::Undefined),
                Value::Str(s) => {
                    let c = if name == "first" { s.chars().next() } else { s.chars().next_back() };
                    c.map_or(Value::Undefined, |c| Value::Str(c.to_string().into()))
                }
                Value::Undefined => Value::Undefined,
                v => return Err(format!("{name} of a {}", type_name(v))),
            }),
            "join" => {
                let sep = str_arg(a, kw, 0, "d")?.unwrap_or("").to_string();
                let v = match str_arg(&[], kw, 0, "attribute")? {
                    Some(at) => self.map_attr(&v, at)?,
                    None => v,
                };
                self.join(&v, &sep)
            }
            "upper" | "lower" | "capitalize" | "title" => {
                let s = self.to_str(&v)?;
                self.str_method(&s, name, &[], &[])
            }
            "replace" => {
                let s = self.to_str(&v)?;
                self.str_method(&s, "replace", a, kw)
            }
            "default" | "d" => {
                let dv = arg(a, kw, 0, "default_value").cloned().unwrap_or(Value::Str("".into()));
                let boolean = arg(a, kw, 1, "boolean").is_some_and(truthy);
                let missing = matches!(v, Value::Undefined) || (boolean && !truthy(&v));
                Ok(if missing { dv } else { v })
            }
            "items" => match &v {
                Value::Undefined => new_list(Vec::new()),
                Value::Dict(_) => self.method(&v, "items", &[], &[]),
                v => Err(format!("items of a {}", type_name(v))),
            },
            "list" => {
                let items = self.iterate(&v)?;
                new_list(items)
            }
            "reverse" => match &v {
                Value::Str(s) => self.str_value(s.chars().rev().collect()),
                v => {
                    let mut items = self.iterate(v)?;
                    items.reverse();
                    new_list(items)
                }
            },
            "int" => Ok(Value::Int(match &v {
                Value::Int(i) => *i,
                Value::Bool(b) => *b as i64,
                Value::Float(f) if f.is_finite() && f.abs() < 9.2e18 => f.trunc() as i64,
                Value::Str(s) => match s.trim().parse::<i64>() {
                    Ok(i) => i,
                    Err(_) => int_arg(a, kw, 0, "default")?.unwrap_or(0),
                },
                _ => int_arg(a, kw, 0, "default")?.unwrap_or(0),
            })),
            "float" => Ok(Value::Float(match &v {
                Value::Str(s) => s.trim().parse::<f64>().unwrap_or(0.0),
                v => num(v).map_or(0.0, as_f64),
            })),
            "abs" => match v {
                Value::Int(i) => Ok(Value::Int(i.checked_abs().ok_or("integer overflow")?)),
                Value::Float(f) => Ok(Value::Float(f.abs())),
                Value::Bool(b) => Ok(Value::Int(b as i64)),
                v => Err(format!("abs of a {}", type_name(&v))),
            },
            "map" => {
                if let Some(at) = str_arg(&[], kw, 0, "attribute")? {
                    return self.map_attr(&v, at);
                }
                let f = str_arg(a, kw, 0, "filter")?.ok_or("map() needs a filter name or attribute=")?;
                if !FILTERS.contains(&f) || matches!(f, "map" | "select" | "reject" | "selectattr" | "rejectattr") {
                    return Err(format!("map() cannot apply '{f}'"));
                }
                let items = self.iterate(&v)?;
                let mut out = Vec::with_capacity(items.len());
                for x in items {
                    out.push(self.filter(x, f, &a[1..], kw)?);
                }
                new_list(out)
            }
            "select" | "reject" | "selectattr" | "rejectattr" => {
                let by_attr = name.ends_with("attr");
                let (attr, rest) = if by_attr {
                    let Some(Value::Str(at)) = a.first() else { return Err(format!("{name}() needs an attribute name")) };
                    (Some(at.clone()), &a[1..])
                } else {
                    (None, a)
                };
                let test = match rest.first() {
                    Some(Value::Str(t)) if TESTS.contains(&&**t) => Some(t.clone()),
                    Some(_) => return Err(format!("{name}() needs a known test name")),
                    None => None,
                };
                let targs = rest.get(1..).unwrap_or(&[]);
                let keep_on = name.starts_with("select");
                let mut out = Vec::new();
                for x in self.iterate(&v)? {
                    let subject = match &attr {
                        Some(at) => self.attr(&x, at)?,
                        None => x.clone(),
                    };
                    let hit = match &test {
                        Some(t) => self.test(&subject, t, targs)?,
                        None => truthy(&subject),
                    };
                    if hit == keep_on {
                        out.push(x);
                    }
                }
                new_list(out)
            }
            "escape" | "e" => {
                let s = self.to_str(&v)?;
                let mut out = String::with_capacity(s.len());
                for c in s.chars() {
                    match c {
                        '&' => out.push_str("&amp;"),
                        '<' => out.push_str("&lt;"),
                        '>' => out.push_str("&gt;"),
                        '"' => out.push_str("&#34;"),
                        '\'' => out.push_str("&#39;"),
                        c => out.push(c),
                    }
                }
                self.str_value(out)
            }
            _ => Err(format!("unsupported filter '{name}'")),
        }
    }

    fn map_attr(&mut self, v: &Value, at: &str) -> R<Value> {
        let items = self.iterate(v)?;
        let mut out = Vec::with_capacity(items.len());
        for x in &items {
            out.push(self.attr(x, at)?);
        }
        new_list(out)
    }

    fn test(&mut self, v: &Value, name: &str, a: &[Value]) -> R<bool> {
        let other = || a.first().ok_or_else(|| format!("test '{name}' needs an argument"));
        Ok(match name {
            "defined" => !matches!(v, Value::Undefined),
            "undefined" => matches!(v, Value::Undefined),
            "none" => matches!(v, Value::None),
            "string" => matches!(v, Value::Str(_)),
            "mapping" => matches!(v, Value::Dict(_)),
            "sequence" | "iterable" => matches!(v, Value::Str(_) | Value::List(_) | Value::Dict(_)),
            "number" => matches!(v, Value::Int(_) | Value::Float(_) | Value::Bool(_)),
            "integer" => matches!(v, Value::Int(_)),
            "float" => matches!(v, Value::Float(_)),
            "boolean" => matches!(v, Value::Bool(_)),
            "true" => matches!(v, Value::Bool(true)),
            "false" => matches!(v, Value::Bool(false)),
            "callable" => false,
            "odd" | "even" => {
                let i = as_int(v).ok_or_else(|| format!("test '{name}' needs an integer"))?;
                (i.rem_euclid(2) == 1) == (name == "odd")
            }
            "divisibleby" => {
                let (Some(x), Some(d)) = (as_int(v), as_int(other()?)) else { return Err("divisibleby needs integers".into()) };
                d != 0 && x % d == 0
            }
            "eq" | "equalto" => self.compare(CmpOp::Eq, v, other()?)?,
            "ne" => self.compare(CmpOp::Ne, v, other()?)?,
            "lt" | "lessthan" => self.compare(CmpOp::Lt, v, other()?)?,
            "gt" | "greaterthan" => self.compare(CmpOp::Gt, v, other()?)?,
            "le" => self.compare(CmpOp::Le, v, other()?)?,
            "ge" => self.compare(CmpOp::Ge, v, other()?)?,
            "in" => self.compare(CmpOp::In, v, other()?)?,
            "sameas" => match (v, other()?) {
                (Value::List(x), Value::List(y)) => Rc::ptr_eq(x, y),
                (Value::Dict(x), Value::Dict(y)) => Rc::ptr_eq(x, y),
                (Value::Ns(x), Value::Ns(y)) => Rc::ptr_eq(x, y),
                (Value::Bool(x), Value::Bool(y)) => x == y,
                (Value::None, Value::None) | (Value::Undefined, Value::Undefined) => true,
                (x @ (Value::Int(_) | Value::Float(_) | Value::Str(_)), y) => self.eq(x, y)?,
                _ => false,
            },
            "lower" | "upper" => match v {
                Value::Str(s) => {
                    if name == "lower" { s.to_lowercase() == **s } else { s.to_uppercase() == **s }
                }
                _ => false,
            },
            _ => return Err(format!("unsupported test '{name}'")),
        })
    }

    fn eq(&mut self, a: &Value, b: &Value) -> R<bool> {
        Ok(match (a, b) {
            (Value::Str(x), Value::Str(y)) => {
                self.charge(x.len().min(y.len()))?;
                x == y
            }
            (Value::List(x), Value::List(y)) => {
                if x.items.len() != y.items.len() {
                    return Ok(false);
                }
                self.charge(x.items.len())?;
                for (p, q) in x.items.iter().zip(&y.items) {
                    if !self.eq(p, q)? {
                        return Ok(false);
                    }
                }
                true
            }
            (Value::Dict(x), Value::Dict(y)) => {
                if x.items.len() != y.items.len() {
                    return Ok(false);
                }
                self.charge(x.items.len().saturating_mul(y.items.len()))?;
                for (k, p) in &x.items {
                    let Some((_, q)) = y.items.iter().find(|(j, _)| j == k) else { return Ok(false) };
                    if !self.eq(p, q)? {
                        return Ok(false);
                    }
                }
                true
            }
            (Value::Undefined, Value::Undefined) | (Value::None, Value::None) => true,
            (Value::Ns(x), Value::Ns(y)) => Rc::ptr_eq(x, y),
            _ => match (num(a), num(b)) {
                (Some(Num::I(x)), Some(Num::I(y))) => x == y,
                (Some(x), Some(y)) => as_f64(x) == as_f64(y),
                _ => false,
            },
        })
    }

    fn order(&mut self, a: &Value, b: &Value) -> R<Option<Ordering>> {
        match (a, b) {
            (Value::Str(x), Value::Str(y)) => {
                self.charge(x.len().min(y.len()))?;
                Ok(Some(x.cmp(y)))
            }
            _ => match (num(a), num(b)) {
                (Some(Num::I(x)), Some(Num::I(y))) => Ok(Some(x.cmp(&y))),
                (Some(x), Some(y)) => Ok(as_f64(x).partial_cmp(&as_f64(y))),
                _ => Err(format!("cannot order a {} and a {}", type_name(a), type_name(b))),
            },
        }
    }

    fn contains(&mut self, container: &Value, x: &Value) -> R<bool> {
        match container {
            Value::Str(s) => {
                let Value::Str(x) = x else { return Err(format!("'in <string>' needs a string, not a {}", type_name(x))) };
                self.charge(s.len())?;
                Ok(s.contains(&**x))
            }
            Value::List(l) => {
                for y in &l.items {
                    if self.eq(x, y)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Value::Dict(m) => {
                self.charge(m.items.len())?;
                Ok(matches!(x, Value::Str(k) if m.items.iter().any(|(j, _)| j == k)))
            }
            Value::Undefined | Value::None => Ok(false),
            v => Err(format!("a {} is not a container", type_name(v))),
        }
    }

    fn compare(&mut self, op: CmpOp, l: &Value, r: &Value) -> R<bool> {
        Ok(match op {
            CmpOp::Eq => self.eq(l, r)?,
            CmpOp::Ne => !self.eq(l, r)?,
            CmpOp::In => self.contains(r, l)?,
            CmpOp::NotIn => !self.contains(r, l)?,
            CmpOp::Lt => self.order(l, r)? == Some(Ordering::Less),
            CmpOp::Gt => self.order(l, r)? == Some(Ordering::Greater),
            CmpOp::Le => matches!(self.order(l, r)?, Some(Ordering::Less | Ordering::Equal)),
            CmpOp::Ge => matches!(self.order(l, r)?, Some(Ordering::Greater | Ordering::Equal)),
        })
    }

    fn binary(&mut self, op: BinOp, l: Value, r: Value) -> R<Value> {
        match (op, &l, &r) {
            (BinOp::Concat, _, _) => {
                let a = self.to_str(&l)?;
                let b = self.to_str(&r)?;
                self.concat_str(&a, &b)
            }
            (BinOp::Add, Value::Str(a), Value::Str(b)) => self.concat_str(a, b),
            (BinOp::Add, Value::List(a), Value::List(b)) => {
                self.charge(a.items.len() + b.items.len())?;
                new_list(a.items.iter().chain(&b.items).cloned().collect())
            }
            (BinOp::Mul, Value::Str(s), n) | (BinOp::Mul, n, Value::Str(s)) if as_int(n).is_some() => {
                let k = as_int(n).unwrap_or(0).max(0) as u128;
                if k * s.len() as u128 > MAX_OUTPUT_BYTES as u128 {
                    return Err("string longer than the output limit".into());
                }
                self.str_value(s.repeat(k as usize))
            }
            (BinOp::Mul, Value::List(l), n) | (BinOp::Mul, n, Value::List(l)) if as_int(n).is_some() => {
                let k = as_int(n).unwrap_or(0).max(0) as u128;
                if k * l.items.len() as u128 > MAX_LIST as u128 {
                    return Err(format!("list longer than {MAX_LIST}"));
                }
                self.charge(k as usize * l.items.len())?;
                new_list((0..k).flat_map(|_| l.items.iter().cloned()).collect())
            }
            _ => arith(op, &l, &r),
        }
    }

    fn concat_str(&mut self, a: &str, b: &str) -> R<Value> {
        if a.len() + b.len() > MAX_OUTPUT_BYTES {
            return Err("string longer than the output limit".into());
        }
        self.str_value([a, b].concat())
    }
}

fn arith(op: BinOp, l: &Value, r: &Value) -> R<Value> {
    let (Some(a), Some(b)) = (num(l), num(r)) else {
        return Err(format!("unsupported operand types for {op:?}: {} and {}", type_name(l), type_name(r)));
    };
    let overflow = || "integer overflow".to_string();
    Ok(match (a, b) {
        (Num::I(x), Num::I(y)) => match op {
            BinOp::Add => Value::Int(x.checked_add(y).ok_or_else(overflow)?),
            BinOp::Sub => Value::Int(x.checked_sub(y).ok_or_else(overflow)?),
            BinOp::Mul => Value::Int(x.checked_mul(y).ok_or_else(overflow)?),
            BinOp::Div if y == 0 => return Err("division by zero".into()),
            BinOp::Div => Value::Float(x as f64 / y as f64),
            BinOp::FloorDiv | BinOp::Mod if y == 0 => return Err("division by zero".into()),
            BinOp::FloorDiv => {
                let q = x.checked_div(y).ok_or_else(overflow)?;
                Value::Int(if x % y != 0 && ((x < 0) != (y < 0)) { q - 1 } else { q })
            }
            BinOp::Mod => {
                let m = x.checked_rem(y).ok_or_else(overflow)?;
                Value::Int(if m != 0 && ((m < 0) != (y < 0)) { m + y } else { m })
            }
            BinOp::Pow if y >= 0 => Value::Int(u32::try_from(y).ok().and_then(|y| x.checked_pow(y)).ok_or_else(overflow)?),
            BinOp::Pow => Value::Float((x as f64).powf(y as f64)),
            BinOp::Concat => unreachable!("handled by the caller"),
        },
        (a, b) => {
            let (x, y) = (as_f64(a), as_f64(b));
            match op {
                BinOp::Add => Value::Float(x + y),
                BinOp::Sub => Value::Float(x - y),
                BinOp::Mul => Value::Float(x * y),
                BinOp::Div | BinOp::FloorDiv | BinOp::Mod if y == 0.0 => return Err("division by zero".into()),
                BinOp::Div => Value::Float(x / y),
                BinOp::FloorDiv => Value::Float((x / y).floor()),
                BinOp::Mod => Value::Float(x - y * (x / y).floor()),
                BinOp::Pow => Value::Float(x.powf(y)),
                BinOp::Concat => unreachable!("handled by the caller"),
            }
        }
    })
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN25: &str = include_str!("../tests/fixtures/chat-template-qwen2.5-instruct.jinja");
    const QWEN3: &str = include_str!("../tests/fixtures/chat-template-qwen3.jinja");
    const QWEN_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    const TOOLS_TAIL: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
    const TOOL_JSON: &str = r#"{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#;

    fn j(s: &str) -> Json {
        Json::parse(s).unwrap()
    }

    fn tools() -> Json {
        j(r#"[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#)
    }

    fn tool_conversation() -> Json {
        j(r#"[{"role":"user","content":"Weather in Paris?"},
              {"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},
              {"role":"tool","content":"{\"temp\": 20}"}]"#)
    }

    /// Render a template with no messages and the given variables.
    fn r(src: &str) -> String {
        rv(src, &[]).unwrap_or_else(|e| panic!("{src}: {e}"))
    }

    fn rv(src: &str, vars: &[(&str, Json)]) -> R<String> {
        ChatTemplate::parse(src)?.render(&Json::List(vec![]), None, false, vars)
    }

    // (a)
    #[test]
    fn qwen25_user_only_injects_the_default_system_prompt() {
        let t = ChatTemplate::parse(QWEN25).unwrap();
        let got = t.render(&j(r#"[{"role":"user","content":"Hello"}]"#), None, true, &[]).unwrap();
        let want = format!("<|im_start|>system\n{QWEN_SYSTEM}<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(got, want);
        let no_prompt = t.render(&j(r#"[{"role":"user","content":"Hello"}]"#), None, false, &[]).unwrap();
        assert_eq!(no_prompt, format!("<|im_start|>system\n{QWEN_SYSTEM}<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n"));
        assert_eq!(t.kind(), TemplateKind::Qwen2);
    }

    // (b)
    #[test]
    fn qwen25_multi_turn_with_system() {
        let t = ChatTemplate::parse(QWEN25).unwrap();
        let msgs = j(r#"[{"role":"system","content":"You are terse."},{"role":"user","content":"Hi"},
                         {"role":"assistant","content":"Hello!"},{"role":"user","content":"How are you?"}]"#);
        let got = t.render(&msgs, None, true, &[]).unwrap();
        let want = "<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(got, want);
        // The built-in fallback agrees when a system message is given.
        assert_eq!(chatml(&msgs, true), want);
    }

    // (c)
    #[test]
    fn qwen25_tools_call_and_response() {
        let t = ChatTemplate::parse(QWEN25).unwrap();
        let got = t.render(&tool_conversation(), Some(&tools()), true, &[]).unwrap();
        let want = format!(
            "<|im_start|>system\n{QWEN_SYSTEM}\n\n{TOOLS_HEAD}\n{TOOL_JSON}{TOOLS_TAIL}\
             <|im_start|>user\nWeather in Paris?<|im_end|>\n\
             <|im_start|>assistant\n<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Paris\"}}}}\n</tool_call><|im_end|>\n\
             <|im_start|>user\n<tool_response>\n{{\"temp\": 20}}\n</tool_response><|im_end|>\n\
             <|im_start|>assistant\n"
        );
        assert_eq!(got, want);
    }

    #[test]
    fn qwen25_consecutive_tool_responses_share_one_user_turn() {
        let t = ChatTemplate::parse(QWEN25).unwrap();
        let msgs = j(r#"[{"role":"system","content":"S"},{"role":"tool","content":"a"},{"role":"tool","content":"b"},{"role":"user","content":"u"}]"#);
        let got = t.render(&msgs, None, false, &[]).unwrap();
        assert_eq!(
            got,
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n<tool_response>\na\n</tool_response>\n<tool_response>\nb\n</tool_response><|im_end|>\n<|im_start|>user\nu<|im_end|>\n"
        );
    }

    // (d)
    #[test]
    fn qwen3_user_only_without_thinking() {
        let t = ChatTemplate::parse(QWEN3).unwrap();
        assert_eq!(t.kind(), TemplateKind::Qwen3);
        let msgs = j(r#"[{"role":"user","content":"Hello"}]"#);
        let got = t.render(&msgs, None, true, &[("enable_thinking", Json::Bool(false))]).unwrap();
        assert_eq!(got, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let thinking = t.render(&msgs, None, true, &[("enable_thinking", Json::Bool(true))]).unwrap();
        assert_eq!(thinking, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(t.render(&msgs, None, true, &[]).unwrap(), thinking);
    }

    // (e)
    #[test]
    fn qwen3_strips_reasoning_from_earlier_turns() {
        let t = ChatTemplate::parse(QWEN3).unwrap();
        let msgs = j(r#"[{"role":"system","content":"S"},{"role":"user","content":"Q1"},
                         {"role":"assistant","content":"<think>\nreasoning one\n</think>\n\nA1"},{"role":"user","content":"Q2"}]"#);
        let got = t.render(&msgs, None, true, &[]).unwrap();
        assert_eq!(
            got,
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n"
        );
        // After the last user query, the reasoning is kept (re-formatted).
        let msgs = j(r#"[{"role":"user","content":"Q"},{"role":"assistant","content":"<think>\nR\n</think>\n\nA"}]"#);
        let got = t.render(&msgs, None, false, &[]).unwrap();
        assert_eq!(got, "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\nR\n</think>\n\nA<|im_end|>\n");
        // reasoning_content given explicitly wins over the content.
        let msgs = j(r#"[{"role":"user","content":"Q"},{"role":"assistant","content":"A","reasoning_content":"R2"}]"#);
        let got = t.render(&msgs, None, false, &[]).unwrap();
        assert_eq!(got, "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\nR2\n</think>\n\nA<|im_end|>\n");
    }

    // (f)
    #[test]
    fn qwen3_tools() {
        let t = ChatTemplate::parse(QWEN3).unwrap();
        let got = t.render(&tool_conversation(), Some(&tools()), true, &[]).unwrap();
        let want = format!(
            "<|im_start|>system\n{TOOLS_HEAD}\n{TOOL_JSON}{TOOLS_TAIL}\
             <|im_start|>user\nWeather in Paris?<|im_end|>\n\
             <|im_start|>assistant\n<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Paris\"}}}}\n</tool_call><|im_end|>\n\
             <|im_start|>user\n<tool_response>\n{{\"temp\": 20}}\n</tool_response><|im_end|>\n\
             <|im_start|>assistant\n"
        );
        assert_eq!(got, want);
        // A system message goes before the tools; string arguments pass through untouched;
        // content before the call is followed by a newline.
        let msgs = j(r#"[{"role":"system","content":"S"},{"role":"user","content":"u"},
            {"role":"assistant","content":"ok","tool_calls":[{"function":{"name":"f","arguments":"{\"x\":1}"}},{"name":"g","arguments":{}}]}]"#);
        let got = t.render(&msgs, Some(&tools()), false, &[]).unwrap();
        let want = format!(
            "<|im_start|>system\nS\n\n{TOOLS_HEAD}\n{TOOL_JSON}{TOOLS_TAIL}<|im_start|>user\nu<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\nok\n<tool_call>\n{{\"name\": \"f\", \"arguments\": {{\"x\":1}}}}\n</tool_call>\n\
             <tool_call>\n{{\"name\": \"g\", \"arguments\": {{}}}}\n</tool_call><|im_end|>\n"
        );
        assert_eq!(got, want);
    }

    #[test]
    fn detects_families() {
        assert_eq!(detect(QWEN25), TemplateKind::Qwen2);
        assert_eq!(detect(QWEN3), TemplateKind::Qwen3);
        assert_eq!(detect("{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}"), TemplateKind::ChatMl);
        assert_eq!(detect("<|im_start|><|im_sep|>"), TemplateKind::Unknown);
        assert_eq!(detect("[INST]"), TemplateKind::Unknown);
    }

    #[test]
    fn chatml_fallback() {
        let msgs = j(r#"[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image"},{"type":"text","text":"b"}]},{"role":"assistant","content":null}]"#);
        assert_eq!(chatml(&msgs, false), "<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n<|im_end|>\n");
        assert_eq!(chatml(&Json::Null, true), "<|im_start|>assistant\n");
    }

    #[test]
    fn whitespace_control() {
        assert_eq!(r("{% if true %}\n  x\n{% endif %}\n"), "  x\n");
        assert_eq!(r("  {% if true %}a{% endif %}"), "a");
        assert_eq!(r("x  {% if true %}a{% endif %}"), "x  a");
        assert_eq!(r("{{ 'a' }}  {% if true %}b{% endif %}"), "a  b");
        assert_eq!(r("a  \n  {%- if true -%}  \n b {%- endif %}"), "ab");
        assert_eq!(r("{{ 'a' }}\n{{ 'b' }}"), "a\nb");
        assert_eq!(r("{{- 'a' -}}  \n  {{ 'b' }}"), "ab");
        assert_eq!(r("a {# note #}\nb"), "a b");
        assert_eq!(r("a\n  {# note #}\nb"), "a\nb");
        assert_eq!(r("{%+ if true %}x{% endif +%}\n"), "x\n");
        assert_eq!(r("  {%+ if true %}x{% endif %}"), "  x");
        assert_eq!(r("{% if true %}\r\nx{% endif %}"), "x");
    }

    #[test]
    fn literals_and_output() {
        assert_eq!(r(r#"{{ 'a\n\t\'"' }}|{{ "\u00e7\x41" }}|{{ 'x' 'y' }}"#), "a\n\t'\"|çA|xy");
        assert_eq!(r("{{ 1 }} {{ -2 }} {{ 1.5 }} {{ 2.0 }} {{ 1e20 }} {{ 1.5e-7 }}"), "1 -2 1.5 2.0 1e+20 1.5e-07");
        assert_eq!(r("{{ true }} {{ False }} {{ none }} {{ None }} {{ undefined_name }}|"), "True False None None |");
        assert_eq!(r("{{ [1, 'a', none, [true]] }}"), "[1, 'a', None, [True]]");
        assert_eq!(r(r#"{{ {'a': 1, "b": 'it\'s'} }}"#), r#"{'a': 1, 'b': "it's"}"#);
        assert_eq!(r("{{ (1, 2) }} {{ () }} {{ [1, 2,] }}"), "[1, 2] [] [1, 2]");
    }

    #[test]
    fn operators() {
        assert_eq!(r("{{ 1 + 2 * 3 }} {{ (1 + 2) * 3 }} {{ 7 // 2 }} {{ -7 // 2 }} {{ -7 % 3 }} {{ 7 / 2 }} {{ 2 ** 10 }}"), "7 9 3 -4 2 3.5 1024");
        assert_eq!(r("{{ 'a' + 'b' }} {{ 'a' ~ 1 ~ none }} {{ [1] + [2] }} {{ 'ab' * 2 }} {{ 1 + 0.5 }}"), "ab a1None [1, 2] abab 1.5");
        assert_eq!(r("{{ 1 < 2 < 3 }} {{ 1 < 3 < 2 }} {{ 1 == 1.0 }} {{ 'a' != 'b' }} {{ 'b' >= 'a' }} {{ true == 1 }}"), "True False True True True True");
        assert_eq!(r("{{ 'a' in 'cat' }} {{ 2 in [1, 2] }} {{ 'k' in {'k': 1} }} {{ 3 not in [1] }} {{ 'x' in undefined_name }}"), "True True True True False");
        assert_eq!(r("{{ not true }} {{ not ('a' in 'b') }} {{ 0 or 'x' }} {{ 1 and 'y' }} {{ '' and 'z' }}|"), "False True x y |");
        assert_eq!(r("{{ 'y' if 1 > 0 else 'n' }} {{ 'y' if false }}|{{ 'a' if false else 'b' if true else 'c' }}"), "y |b");
        assert!(rv("{{ 1 / 0 }}", &[]).is_err());
        assert!(rv("{{ 'a' + 1 }}", &[]).is_err());
        assert!(rv("{{ 9223372036854775807 + 1 }}", &[]).is_err());
        assert!(rv("{{ 1 < 'a' }}", &[]).is_err());
    }

    #[test]
    fn access_and_slices() {
        let vars = [("m", j(r#"{"role":"user","list":[1,2,3,4],"s":"héllo","n":null}"#))];
        let g = |src: &str| rv(src, &vars).unwrap();
        assert_eq!(g("{{ m.role }} {{ m['role'] }} {{ m.list[0] }} {{ m.list[-1] }} {{ m.list.1 }} {{ m.missing }}|{{ m.list[9] }}|"), "user user 1 4 2 ||");
        assert_eq!(g("{{ m.list[::-1] }} {{ m.list[1:] }} {{ m.list[:2] }} {{ m.list[1:3] }} {{ m.list[::2] }} {{ m.list[-2:] }}"), "[4, 3, 2, 1] [2, 3, 4] [1, 2] [2, 3] [1, 3] [3, 4]");
        assert_eq!(g("{{ m.s[1] }} {{ m.s[::-1] }} {{ m.s[1:3] }} {{ m.n }} {{ m.n is none }} {{ m.missing.deeper }}|"), "é olléh él None True |");
        assert!(rv("{{ m.list[::0] }}", &vars).is_err());
    }

    #[test]
    fn tests_is() {
        let vars = [("x", j(r#"{"a":1}"#)), ("f", Json::Bool(false))];
        let g = |src: &str| rv(src, &vars).unwrap();
        assert_eq!(g("{{ x is defined }} {{ y is defined }} {{ y is undefined }} {{ x is mapping }} {{ x is not none }}"), "True False True True True");
        assert_eq!(g("{{ 'a' is string }} {{ [1] is sequence }} {{ 'a' is sequence }} {{ 1 is string }} {{ 1 is number }} {{ 1 is integer }} {{ 1.0 is float }}"), "True True True False True True True");
        assert_eq!(g("{{ f is false }} {{ 0 is false }} {{ true is true }} {{ 3 is odd }} {{ 4 is even }} {{ 9 is divisibleby 3 }} {{ 9 is divisibleby(4) }}"), "True False True True True True False");
        assert_eq!(g("{{ 1 is eq 1 }} {{ 2 is gt(1) }} {{ 'a' is in 'cat' }} {{ none is none }} {{ 'abc' is lower }} {{ 'ABC' is upper }} {{ true is boolean }}"), "True True True True True True True");
    }

    #[test]
    fn filters() {
        let vars = [("d", j(r#"{"b":[1,"é\n"],"a":{"x":null,"f":1.5}}"#)), ("l", j(r#"[{"n":"x","on":true},{"n":"y","on":false}]"#))];
        let g = |src: &str| rv(src, &vars).unwrap();
        assert_eq!(g("{{ d | tojson }}"), r#"{"b": [1, "é\n"], "a": {"x": null, "f": 1.5}}"#);
        assert_eq!(g("{{ d.b | tojson(indent=2) }}"), "[\n  1,\n  \"é\\n\"\n]");
        assert_eq!(g("{{ '  x \n' | trim }}|{{ 5 | string ~ 'a' }}|{{ d | length }}|{{ 'héllo' | length }}|{{ d.b | count }}"), "x|5a|2|5|2");
        assert_eq!(g("{{ d.b | first }} {{ [1, 2] | last }} {{ 'ab' | first }} {{ [] | first }}|"), "1 2 a |");
        assert_eq!(g("{{ ['a', 'b'] | join(', ') }} {{ [1, 2] | join }} {{ l | join('-', attribute='n') }}"), "a, b 12 x-y");
        assert_eq!(g("{{ 'aB' | upper }} {{ 'aB' | lower }} {{ 'hello world' | title }} {{ 'hELLO' | capitalize }}"), "AB ab Hello World Hello");
        assert_eq!(g("{{ y | default('z') }} {{ none | default('z') }} {{ '' | default('z', true) }} {{ 'v' | d('z') }}"), "z None z v");
        assert_eq!(g("{% for k, v in d | items %}{{ k }}={{ v | tojson }};{% endfor %}"), r#"b=[1, "é\n"];a={"x": null, "f": 1.5};"#);
        assert_eq!(g("{{ 'abc' | list }} {{ [1, 2] | reverse | list }} {{ 'abc' | reverse }} {{ '42' | int + 1 }} {{ '1.5' | float }} {{ -3 | abs }}"), "['a', 'b', 'c'] [2, 1] cba 43 1.5 3");
        assert_eq!(g("{{ l | map(attribute='n') | list }} {{ ['a', 'b'] | map('upper') | join }} {{ l | selectattr('on') | map(attribute='n') | join }}"), "['x', 'y'] AB x");
        assert_eq!(g("{{ l | rejectattr('n', 'equalto', 'x') | map(attribute='n') | join }} {{ [1, 2, 3, 4] | select('odd') | list }} {{ 'a<b' | e }} {{ 'xax' | replace('x', 'y') }}"), "y [1, 3] a&lt;b yay");
        assert!(ChatTemplate::parse("{{ x | nosuchfilter }}").is_err());
        assert!(ChatTemplate::parse("{{ x is nosuchtest }}").is_err());
    }

    #[test]
    fn tojson_matches_python_json_dumps() {
        let vars = [("v", j(r#"{"s":"a\"b\\c\u0001\u007f\u2028<\/>","n":[0.1,-0.0,100,1e16,1.0e-5,true,null],"e":{},"l":[]}"#))];
        assert_eq!(
            rv("{{ v | tojson }}", &vars).unwrap(),
            "{\"s\": \"a\\\"b\\\\c\\u0001\u{7f}\u{2028}</>\", \"n\": [0.1, -0.0, 100, 1e+16, 1e-05, true, null], \"e\": {}, \"l\": []}"
        );
    }

    #[test]
    fn string_methods() {
        let g = |s: &str| r(s);
        assert_eq!(g("{{ 'abc'.startswith('ab') }} {{ 'abc'.endswith('bc') }} {{ 'abc'.startswith(['x', 'a']) }}"), "True True True");
        assert_eq!(g("{{ '  a  '.strip() }}|{{ '\na\n'.lstrip('\n') }}|{{ '\na\n'.rstrip('\n') }}|{{ 'xxaxx'.strip('x') }}"), "a|a\n|\na|a");
        assert_eq!(g("{{ 'a,b,,c'.split(',') }} {{ ' a  b '.split() }} {{ 'a b c'.split(' ', 1) }} {{ 'x</think>y'.split('</think>')[-1] }}"), "['a', 'b', '', 'c'] ['a', 'b'] ['a', 'b c'] y");
        assert_eq!(g("{{ 'aaa'.replace('a', 'b', 2) }} {{ 'ab'.upper() }} {{ 'AB'.lower() }} {{ 'abc'.find('c') }} {{ '-'.join(['a', 'b']) }}"), "bba AB ab 2 a-b");
        assert_eq!(g("{{ {'a': 1}.get('a') }} {{ {'a': 1}.get('b', 2) }} {{ {'a': 1}.keys() }} {{ {'a': 1}.values() }} {{ {'a': 1}.items() }}"), "1 2 ['a'] [1] [['a', 1]]");
        assert!(rv("{{ 'a'.split('') }}", &[]).is_err());
        assert!(rv("{{ 'a'.nosuch() }}", &[]).is_err());
    }

    #[test]
    fn statements() {
        assert_eq!(r("{% for x in [1, 2, 3] %}{{ loop.index0 }}{{ loop.index }}{{ loop.first }}{{ loop.last }}{{ loop.length }};{% endfor %}"), "01TrueFalse3;12FalseFalse3;23FalseTrue3;");
        assert_eq!(r("{% for x in [1, 2, 3] | reverse %}{{ x }}{% endfor %}{% for x in [] %}a{% else %}empty{% endfor %}"), "321empty");
        assert_eq!(r("{% for x in range(5) if x is odd %}{{ x }}{{ loop.length }}{% endfor %}"), "1232");
        assert_eq!(r("{% for i in range(3, -1, -1) %}{{ i }}{% endfor %} {{ range(2) }} {{ range(1, 7, 2) }}"), "3210 [0, 1] [1, 3, 5]");
        assert_eq!(r("{% for x in range(9) %}{% if x == 2 %}{% continue %}{% endif %}{% if x == 4 %}{% break %}{% endif %}{{ x }}{% endfor %}"), "013");
        assert_eq!(r("{% for a in [1, 2] %}{% for b in 'xy' %}{{ a }}{{ b }}{{ loop.index }}{% endfor %}{{ loop.index }}|{% endfor %}"), "1x11y21|2x12y22|");
        assert_eq!(r("{% set x = 1 %}{% if x == 1 %}one{% elif x == 2 %}two{% else %}other{% endif %}{% set x = 2 %}{% if x == 1 %}one{% elif x == 2 %}two{% endif %}"), "onetwo");
        // A set inside a loop does not leak; a namespace carries state out.
        assert_eq!(r("{% set x = 0 %}{% set ns = namespace(t=0) %}{% for i in range(4) %}{% set x = i %}{% set ns.t = ns.t + i %}{% endfor %}{{ x }} {{ ns.t }}"), "0 6");
        assert_eq!(r("{% set c %}a{{ 1 + 1 }}{% endset %}[{{ c }}]"), "[a2]");
        assert_eq!(r("{% generation %}g{% endgeneration %}"), "g");
        assert!(rv("{{ raise_exception('boom') }}", &[]).unwrap_err().contains("boom"));
        assert!(rv("{% set x = 1 %}{% set x.a = 2 %}", &[]).is_err());
        assert!(rv("{% for a, b in [1] %}{% endfor %}", &[]).is_err());
        assert!(rv("{% for x in none %}{% endfor %}", &[]).is_err());
    }

    #[test]
    fn syntax_errors_are_errors() {
        for bad in [
            "{{ 1 ", "{% if true %}", "{% endif %}", "{% for x in y %}{% endif %}", "{{ 'abc }}", "{{ ) }}", "{{ 1 2 }}",
            "{% macro m() %}{% endmacro %}", "{% include 'x' %}", "{% break %}", "{# open", "{{ a | }}", "{{ f(a=1, 2) }}",
            "{% else %}", "{{ 99999999999999999999 }}", "{{ '\\u12' }}", "{{ @ }}",
        ] {
            assert!(ChatTemplate::parse(bad).is_err(), "{bad}");
        }
        // Every prefix of a real template parses or fails cleanly, never panics.
        for n in (0..QWEN3.len()).filter(|n| QWEN3.is_char_boundary(*n)) {
            let _ = ChatTemplate::parse(&QWEN3[..n]);
        }
    }

    #[test]
    fn limits_are_errors_not_panics() {
        // Template size.
        assert!(ChatTemplate::parse(&"a".repeat(MAX_TEMPLATE_BYTES + 1)).is_err());
        assert!(ChatTemplate::parse(&"a".repeat(MAX_TEMPLATE_BYTES)).is_ok());
        // Output size.
        let e = rv("{% for i in range(5000) %}{{ 'x' * 1000 }}{% endfor %}", &[]).unwrap_err();
        assert!(e.contains("output"), "{e}");
        assert!(rv("{{ 'x' * 10000000000 }}", &[]).is_err());
        assert!(rv("{{ [1] * 10000000000 }}", &[]).is_err());
        assert!(rv("{{ 'ab'.replace('', 'x' * 3000000) }}", &[]).is_err());
        // Loop iterations, all loops together.
        let e = rv("{% for i in range(1000) %}{% for j in range(1000) %}{% endfor %}{% endfor %}", &[]).unwrap_err();
        assert!(e.contains("iterations"), "{e}");
        assert!(rv("{{ range(10000000) }}", &[]).is_err());
        // Nesting: expressions, unary chains, blocks, values.
        let deep = format!("{{{{ {}1{} }}}}", "(".repeat(100), ")".repeat(100));
        assert!(ChatTemplate::parse(&deep).is_err());
        assert!(ChatTemplate::parse(&format!("{{{{ {}1 }}}}", "not ".repeat(100))).is_err());
        assert!(ChatTemplate::parse(&format!("{{{{ {}1 }}}}", "- ".repeat(100))).is_err());
        assert!(ChatTemplate::parse(&format!("{{{{ a{} }}}}", ".b".repeat(100))).is_err());
        assert!(ChatTemplate::parse(&format!("{{{{ 1{} }}}}", " + 1".repeat(100))).is_err());
        assert!(ChatTemplate::parse(&format!("{}{}", "{% if true %}".repeat(100), "{% endif %}".repeat(100))).is_err());
        assert!(ChatTemplate::parse(&format!("{}x{}", "{% if true %}".repeat(30), "{% endif %}".repeat(30))).is_ok());
        let e = rv("{% set ns = namespace(a=[]) %}{% for i in range(100) %}{% set ns.a = [ns.a] %}{% endfor %}", &[]).unwrap_err();
        assert!(e.contains("nested"), "{e}");
        assert!(rv("{% set ns = namespace(a=1) %}{% set ns.a = ns %}", &[]).is_err());
        assert!(rv("{% set ns = namespace(a=1) %}{% set ns2 = namespace(b=ns) %}", &[]).is_err());
        // Quadratic growth runs out of work budget quickly.
        let e = rv("{% set ns = namespace(s='') %}{% for i in range(100000) %}{% set ns.s = ns.s ~ 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx' %}{% endfor %}", &[]).unwrap_err();
        assert!(e.contains("work") || e.contains("output") || e.contains("longer"), "{e}");
        // Input data too deep for the value model.
        let mut deep = Json::Int(1);
        for _ in 0..100 {
            deep = Json::List(vec![deep]);
        }
        assert!(ChatTemplate::parse("x").unwrap().render(&deep, None, false, &[]).is_err());
    }

    #[test]
    fn template_is_shareable_across_threads() {
        fn needs<T: Send + Sync>() {}
        needs::<ChatTemplate>();
    }

    #[test]
    fn qwen_tool_calls_are_parsed() {
        let text = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"n\": [1, 2.5]}}\n</tool_call>";
        let (content, calls) = parse_qwen_tool_calls(text);
        assert_eq!(content, "Let me check.");
        assert_eq!(calls, vec![("get_weather".to_string(), r#"{"city":"Paris","n":[1,2.5]}"#.to_string())]);

        let two = "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": \"{\\\"x\\\":1}\"}\n</tool_call>";
        let (content, calls) = parse_qwen_tool_calls(two);
        assert_eq!(content, "");
        assert_eq!(calls, vec![("a".into(), "{}".into()), ("b".into(), r#"{"x":1}"#.into())]);

        let no_args = "<tool_call>{\"name\": \"c\"}</tool_call>";
        assert_eq!(parse_qwen_tool_calls(no_args).1, vec![("c".into(), "{}".into())]);
    }

    #[test]
    fn malformed_tool_calls_stay_in_the_content() {
        for text in [
            "plain answer",
            "<tool_call>\n{\"name\": \"a\", \"arguments\": {\n</tool_call>",
            "<tool_call>\n{\"arguments\": {}}\n</tool_call>",
            "<tool_call>\n[1, 2]\n</tool_call>",
            "unclosed <tool_call>\n{\"name\": \"a\"}",
            "</tool_call> stray",
        ] {
            assert_eq!(parse_qwen_tool_calls(text), (text.to_string(), vec![]), "{text}");
        }
        // A bad block next to a good one: the good one is taken, the bad one kept.
        let mixed = "<tool_call>oops</tool_call> <tool_call>{\"name\": \"ok\", \"arguments\": {}}</tool_call>";
        assert_eq!(parse_qwen_tool_calls(mixed), ("<tool_call>oops</tool_call>".to_string(), vec![("ok".into(), "{}".into())]));
    }

    #[test]
    fn reasoning_is_split() {
        assert_eq!(split_reasoning("<think>\nR\n</think>\n\nA"), (Some("R".into()), "A".into()));
        assert_eq!(split_reasoning("R only\n</think>\n\nA"), (Some("R only".into()), "A".into()));
        assert_eq!(split_reasoning("<think>\n\n</think>\n\nA"), (None, "A".into()));
        assert_eq!(split_reasoning("<think>\npartial"), (Some("partial".into()), String::new()));
        assert_eq!(split_reasoning("no reasoning"), (None, "no reasoning".into()));
        assert_eq!(split_reasoning(""), (None, String::new()));
    }
}
