//! GBNF grammars with llama.cpp semantics, for constrained sampling.
//!
//! The parser accepts the GBNF dialect of llama.cpp (`src/llama-grammar.cpp`):
//! rules `name ::= ...`, alternatives `|`, groups `( )`, string literals with
//! escapes, character classes `[...]` / `[^...]` with ranges, `.` for any
//! character, repetition `* + ?` and `{m}`, `{m,}`, `{m,n}` (rewritten into
//! helper rules exactly as llama.cpp does), `#` comments, multi-line rules and
//! special-token references `<[id]>` / `!<[id]>`.
//!
//! The runtime keeps llama.cpp's set of pushdown stacks of element positions and
//! its partial UTF-8 state, so tokens may end (or start) in the middle of a
//! multi-byte character. [`GrammarState::apply`] masks a whole vocabulary with
//! the candidate-sharing rejection walk of `llama_grammar_reject_candidates`:
//! all candidates are matched against one stack together, so the cost is about
//! the number of code points of the vocabulary, not tokens times stacks.
//!
//! Hostile input is bounded: grammar text, rule count, group nesting, repetition
//! counts, element count and the number of live stacks all have limits, and
//! every failure is an `Err` or a rejected token, never a panic.

use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Largest grammar text accepted, in bytes.
pub const MAX_GRAMMAR_BYTES: usize = 256 * 1024;
/// Largest number of rules (named plus generated helper rules).
pub const MAX_RULES: usize = 10_000;
/// Deepest nesting of parenthesised groups.
pub const MAX_NESTING: usize = 128;
/// Largest repetition count in `{m,n}`, and the cap on rules produced by nested repetitions
/// (llama.cpp's `MAX_REPETITION_THRESHOLD`).
pub const MAX_REPETITION: u64 = 2000;
/// Largest total number of grammar elements after repetition expansion (8 bytes each).
pub const MAX_ELEMENTS: usize = 1_000_000;
/// Longest rule name, in bytes (every generated helper rule copies its base name).
pub const MAX_RULE_NAME: usize = 256;
/// Most alternatives in one rule or group.
pub const MAX_ALTERNATIVES: usize = 1024;
/// Work units one [`GrammarState::apply`] or one accepted token may spend (stack visits,
/// stack elements copied, candidates walked). Beyond it the step fails instead of hanging.
pub const MAX_STEP_WORK: usize = 30_000_000;
/// Work units a request earns per sampled token (see `GrammarConstraint` in the token server):
/// its unspent units are capped at [`MAX_STEP_WORK`], so over a long answer a grammar spends at
/// most this much per token on average, not [`MAX_STEP_WORK`] on every token.
pub const REQUEST_WORK_PER_TOKEN: usize = 8_000_000;
/// Most elements in one character class (a range `a-z` counts as two). llama.cpp has no limit;
/// every candidate character walks its whole class, so the class width multiplies a step's cost.
pub const MAX_CLASS_ELEMENTS: usize = 1024;
/// Longest wall-clock time one grammar step (a mask, a token check, an accepted token) may take
/// in the servers, whatever the work accounting says: past it the step fails like an over-budget one.
pub const MAX_STEP_TIME: Duration = Duration::from_millis(100);
/// Most stack elements (summed over all stacks) one state may hold.
pub const MAX_STATE_ELEMENTS: usize = 200_000;
/// Longest token piece the grammar walks, in bytes; longer pieces are never allowed.
pub const MAX_PIECE_BYTES: usize = 512;
/// Largest number of live pushdown stacks; a token that would exceed it is rejected.
pub const MAX_STACKS: usize = 10_000;

/// Cap on stacks explored in one expansion of a stack (protects against blow-up).
const MAX_ADVANCE_STEPS: usize = 100_000;

/// Error from parsing or validating a grammar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarError {
    /// Human-readable description of the problem.
    pub message: String,
}

impl GrammarError {
    fn new(message: impl Into<String>) -> GrammarError {
        GrammarError { message: message.into() }
    }
}

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "grammar error: {}", self.message)
    }
}

impl std::error::Error for GrammarError {}

type Res<T> = Result<T, GrammarError>;

/// Element kinds, same meaning and order as llama.cpp's `llama_gretype`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    End,
    Alt,
    RuleRef,
    Char,
    CharNot,
    CharRngUpper,
    CharAlt,
    CharAny,
    Token,
    TokenNot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Elem {
    kind: Kind,
    value: u32,
}

const fn el(kind: Kind, value: u32) -> Elem {
    Elem { kind, value }
}

fn is_end_of_sequence(e: Elem) -> bool {
    matches!(e.kind, Kind::End | Kind::Alt)
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

fn is_word_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'-'
}

/// Shows a short excerpt of the source at `pos` for error messages.
fn excerpt(src: &[u8], pos: usize) -> String {
    let end = (pos + 32).min(src.len());
    let start = pos.min(src.len());
    String::from_utf8_lossy(&src[start..end]).into_owned()
}

struct Parser<'a> {
    src: &'a [u8],
    symbol_ids: BTreeMap<String, u32>,
    next_id: u32,
    rules: Vec<Vec<Elem>>,
    n_elements: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn at(&self, i: usize) -> u8 {
        self.src.get(i).copied().unwrap_or(0)
    }

    fn err_at(&self, what: &str, pos: usize) -> GrammarError {
        GrammarError::new(format!("{what} at '{}'", excerpt(self.src, pos)))
    }

    fn new_id(&mut self) -> Res<u32> {
        if self.next_id as usize >= MAX_RULES {
            return Err(GrammarError::new(format!("too many rules (limit {MAX_RULES})")));
        }
        let id = self.next_id;
        self.next_id += 1;
        Ok(id)
    }

    fn get_symbol_id(&mut self, name: &str) -> Res<u32> {
        if let Some(&id) = self.symbol_ids.get(name) {
            return Ok(id);
        }
        let id = self.new_id()?;
        self.symbol_ids.insert(name.to_string(), id);
        Ok(id)
    }

    fn generate_symbol_id(&mut self, base: &str) -> Res<u32> {
        let id = self.new_id()?;
        self.symbol_ids.insert(format!("{base}_{id}"), id);
        Ok(id)
    }

    fn add_rule(&mut self, id: u32, rule: Vec<Elem>) -> Res<()> {
        self.n_elements += rule.len();
        if self.n_elements > MAX_ELEMENTS {
            return Err(GrammarError::new(format!("grammar too large (more than {MAX_ELEMENTS} elements)")));
        }
        let id = id as usize;
        if self.rules.len() <= id {
            self.rules.resize(id + 1, Vec::new());
        }
        self.rules[id] = rule;
        Ok(())
    }

    fn parse_space(&self, mut pos: usize, newline_ok: bool) -> usize {
        loop {
            let c = self.at(pos);
            if c == b' ' || c == b'\t' || (newline_ok && (c == b'\r' || c == b'\n')) {
                pos += 1;
            } else if c == b'#' {
                while pos < self.src.len() && self.src[pos] != b'\r' && self.src[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                return pos;
            }
        }
    }

    fn parse_name(&self, pos: usize) -> Res<usize> {
        let mut end = pos;
        while is_word_char(self.at(end)) {
            end += 1;
            if end - pos > MAX_RULE_NAME {
                return Err(GrammarError::new(format!("rule name longer than {MAX_RULE_NAME} bytes")));
            }
        }
        if end == pos {
            return Err(self.err_at("expecting name", pos));
        }
        Ok(end)
    }

    fn parse_int(&self, pos: usize) -> Res<(u64, usize)> {
        let mut end = pos;
        let mut value: u64 = 0;
        while is_digit(self.at(end)) {
            value = value.saturating_mul(10).saturating_add(u64::from(self.at(end) - b'0'));
            end += 1;
        }
        if end == pos {
            return Err(self.err_at("expecting integer", pos));
        }
        Ok((value, end))
    }

    fn parse_hex(&self, pos: usize, size: usize) -> Res<(u32, usize)> {
        let mut value: u32 = 0;
        for i in 0..size {
            let c = self.at(pos + i);
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => return Err(self.err_at(&format!("expecting {size} hex chars"), pos)),
            };
            value = (value << 4) | u32::from(d);
        }
        Ok((value, pos + size))
    }

    /// One character of a literal or class: an escape or one UTF-8 character.
    fn parse_char(&self, pos: usize) -> Res<(u32, usize)> {
        let c = self.at(pos);
        if c == b'\\' {
            return match self.at(pos + 1) {
                b'x' => self.parse_hex(pos + 2, 2),
                b'u' => self.parse_hex(pos + 2, 4),
                b'U' => self.parse_hex(pos + 2, 8),
                b't' => Ok((u32::from(b'\t'), pos + 2)),
                b'r' => Ok((u32::from(b'\r'), pos + 2)),
                b'n' => Ok((u32::from(b'\n'), pos + 2)),
                e @ (b'\\' | b'"' | b'[' | b']') => Ok((u32::from(e), pos + 2)),
                _ => Err(self.err_at("unknown escape", pos)),
            };
        }
        if pos >= self.src.len() {
            return Err(GrammarError::new("unexpected end of input"));
        }
        // The source is valid UTF-8 and `pos` is on a character boundary.
        let window = &self.src[pos..(pos + 4).min(self.src.len())];
        let text = match std::str::from_utf8(window) {
            Ok(s) => s,
            Err(e) => std::str::from_utf8(&window[..e.valid_up_to()]).unwrap_or(""),
        };
        match text.chars().next() {
            Some(ch) => Ok((ch as u32, pos + ch.len_utf8())),
            None => Err(self.err_at("invalid UTF-8", pos)),
        }
    }

    /// `<[id]>` special-token reference (textual `<name>` needs a tokenizer: unsupported).
    fn parse_token(&self, pos: usize) -> Res<(u32, usize)> {
        if self.at(pos) != b'<' {
            return Err(self.err_at("expecting '<'", pos));
        }
        let mut p = pos + 1;
        if self.at(p) != b'[' {
            return Err(self.err_at("token by name needs a vocabulary; use <[id]>", pos));
        }
        p += 1;
        let (id, end) = self.parse_int(p)?;
        if id > u64::from(u32::MAX) {
            return Err(self.err_at("token id too large", p));
        }
        p = end;
        if self.at(p) != b']' {
            return Err(self.err_at("expecting ']'", p));
        }
        p += 1;
        if self.at(p) != b'>' {
            return Err(self.err_at("expecting '>'", p));
        }
        Ok((id as u32, p + 1))
    }

    fn parse_alternates(&mut self, pos: usize, rule_name: &str, rule_id: u32, is_nested: bool) -> Res<usize> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err(GrammarError::new(format!("groups nested deeper than {MAX_NESTING}")));
        }
        let mut rule = Vec::new();
        let mut pos = self.parse_sequence(pos, rule_name, &mut rule, is_nested)?;
        let mut n_alts = 1usize;
        while self.at(pos) == b'|' {
            n_alts += 1;
            if n_alts > MAX_ALTERNATIVES {
                return Err(GrammarError::new(format!("more than {MAX_ALTERNATIVES} alternatives in one rule or group")));
            }
            rule.push(el(Kind::Alt, 0));
            pos = self.parse_space(pos + 1, true);
            pos = self.parse_sequence(pos, rule_name, &mut rule, is_nested)?;
        }
        rule.push(el(Kind::End, 0));
        self.add_rule(rule_id, rule)?;
        self.depth -= 1;
        Ok(pos)
    }

    /// Rewrites the last symbol of `rule` as llama.cpp does:
    /// `S{m,n}` → `S`×m then `S'(n-m)` with `S'(x) ::= S S'(x-1) |`, and `S{m,}` → `S`×m `S'` with `S' ::= S S' |`.
    #[allow(clippy::too_many_arguments)]
    fn handle_repetitions(
        &mut self,
        rule: &mut Vec<Elem>,
        last_sym_start: usize,
        n_prev_rules: &mut u64,
        rule_name: &str,
        min_times: u64,
        max_times: Option<u64>,
        pos: usize,
    ) -> Res<()> {
        if last_sym_start == rule.len() {
            return Err(self.err_at("expecting preceding item to */+/?/{", pos));
        }
        let prev_rule: Vec<Elem> = rule[last_sym_start..].to_vec();
        let total_rules = match max_times {
            Some(m) if m > 0 => m,
            _ if min_times > 0 => min_times,
            _ => 1,
        };
        if n_prev_rules.saturating_mul(total_rules) >= MAX_REPETITION {
            return Err(GrammarError::new(
                "number of rules that are going to be repeated multiplied by the new repetition exceeds the limit",
            ));
        }
        let n_opt = match max_times {
            None => 1,
            Some(m) => m.saturating_sub(min_times),
        };
        let plen = prev_rule.len() as u64;
        let growth = plen
            .saturating_mul(min_times.saturating_sub(1))
            .saturating_add(n_opt.saturating_mul(plen + 3));
        if (self.n_elements as u64).saturating_add(rule.len() as u64).saturating_add(growth) > MAX_ELEMENTS as u64 {
            return Err(GrammarError::new(format!("grammar too large (more than {MAX_ELEMENTS} elements)")));
        }
        if min_times == 0 {
            rule.truncate(last_sym_start);
        } else {
            for _ in 1..min_times {
                rule.extend_from_slice(&prev_rule);
            }
        }
        let no_max = max_times.is_none();
        let mut last_rec_rule_id = 0u32;
        for i in 0..n_opt {
            let mut rec_rule = prev_rule.clone();
            let rec_rule_id = self.generate_symbol_id(rule_name)?;
            if i > 0 || no_max {
                rec_rule.push(el(Kind::RuleRef, if no_max { rec_rule_id } else { last_rec_rule_id }));
            }
            rec_rule.push(el(Kind::Alt, 0));
            rec_rule.push(el(Kind::End, 0));
            self.add_rule(rec_rule_id, rec_rule)?;
            last_rec_rule_id = rec_rule_id;
        }
        if n_opt > 0 {
            rule.push(el(Kind::RuleRef, last_rec_rule_id));
        }
        *n_prev_rules = n_prev_rules.saturating_mul(total_rules).max(1);
        Ok(())
    }

    fn parse_sequence(&mut self, src: usize, rule_name: &str, rule: &mut Vec<Elem>, is_nested: bool) -> Res<usize> {
        let mut last_sym_start = rule.len();
        let mut pos = src;
        let mut n_prev_rules: u64 = 1;
        while pos < self.src.len() {
            if rule.len() + self.n_elements > MAX_ELEMENTS {
                return Err(GrammarError::new(format!("grammar too large (more than {MAX_ELEMENTS} elements)")));
            }
            let c = self.at(pos);
            if c == b'"' {
                pos += 1;
                last_sym_start = rule.len();
                n_prev_rules = 1;
                while self.at(pos) != b'"' {
                    if pos >= self.src.len() {
                        return Err(GrammarError::new("unexpected end of input (unterminated literal)"));
                    }
                    let (ch, next) = self.parse_char(pos)?;
                    pos = next;
                    rule.push(el(Kind::Char, ch));
                }
                pos = self.parse_space(pos + 1, is_nested);
            } else if c == b'[' {
                pos += 1;
                let mut start_kind = Kind::Char;
                if self.at(pos) == b'^' {
                    pos += 1;
                    start_kind = Kind::CharNot;
                }
                last_sym_start = rule.len();
                n_prev_rules = 1;
                while self.at(pos) != b']' {
                    if pos >= self.src.len() {
                        return Err(GrammarError::new("unexpected end of input (unterminated class)"));
                    }
                    let (ch, next) = self.parse_char(pos)?;
                    pos = next;
                    let kind = if last_sym_start < rule.len() { Kind::CharAlt } else { start_kind };
                    rule.push(el(kind, ch));
                    if self.at(pos) == b'-' && self.at(pos + 1) != b']' {
                        if pos + 1 >= self.src.len() {
                            return Err(GrammarError::new("unexpected end of input (unterminated class)"));
                        }
                        let (end_ch, next) = self.parse_char(pos + 1)?;
                        pos = next;
                        rule.push(el(Kind::CharRngUpper, end_ch));
                    }
                    if rule.len() - last_sym_start > MAX_CLASS_ELEMENTS {
                        return Err(self.err_at(&format!("character class longer than {MAX_CLASS_ELEMENTS} elements"), pos));
                    }
                }
                if last_sym_start == rule.len() {
                    return Err(self.err_at("empty character class", pos));
                }
                pos = self.parse_space(pos + 1, is_nested);
            } else if c == b'<' || c == b'!' {
                let mut kind = Kind::Token;
                if c == b'!' {
                    kind = Kind::TokenNot;
                    pos += 1;
                }
                let (id, end) = self.parse_token(pos)?;
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(el(kind, id));
                pos = self.parse_space(end, is_nested);
            } else if is_word_char(c) {
                let name_end = self.parse_name(pos)?;
                let name = String::from_utf8_lossy(&self.src[pos..name_end]).into_owned();
                let ref_id = self.get_symbol_id(&name)?;
                pos = self.parse_space(name_end, is_nested);
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(el(Kind::RuleRef, ref_id));
            } else if c == b'(' {
                pos = self.parse_space(pos + 1, true);
                let n_rules_before = self.next_id;
                let sub_rule_id = self.generate_symbol_id(rule_name)?;
                pos = self.parse_alternates(pos, rule_name, sub_rule_id, true)?;
                n_prev_rules = u64::from(self.next_id - n_rules_before).max(1);
                last_sym_start = rule.len();
                rule.push(el(Kind::RuleRef, sub_rule_id));
                if self.at(pos) != b')' {
                    return Err(self.err_at("expecting ')'", pos));
                }
                pos = self.parse_space(pos + 1, is_nested);
            } else if c == b'.' {
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(el(Kind::CharAny, 0));
                pos = self.parse_space(pos + 1, is_nested);
            } else if c == b'*' || c == b'+' || c == b'?' {
                pos = self.parse_space(pos + 1, is_nested);
                let (min, max) = match c {
                    b'*' => (0, None),
                    b'+' => (1, None),
                    _ => (0, Some(1)),
                };
                self.handle_repetitions(rule, last_sym_start, &mut n_prev_rules, rule_name, min, max, pos)?;
            } else if c == b'{' {
                pos = self.parse_space(pos + 1, is_nested);
                if !is_digit(self.at(pos)) {
                    return Err(self.err_at("expecting an int", pos));
                }
                let (min_times, int_end) = self.parse_int(pos)?;
                pos = self.parse_space(int_end, is_nested);
                let max_times;
                if self.at(pos) == b'}' {
                    max_times = Some(min_times);
                    pos = self.parse_space(pos + 1, is_nested);
                } else if self.at(pos) == b',' {
                    pos = self.parse_space(pos + 1, is_nested);
                    let mut m = None;
                    if is_digit(self.at(pos)) {
                        let (v, int_end) = self.parse_int(pos)?;
                        m = Some(v);
                        pos = self.parse_space(int_end, is_nested);
                    }
                    if self.at(pos) != b'}' {
                        return Err(self.err_at("expecting '}'", pos));
                    }
                    max_times = m;
                    pos = self.parse_space(pos + 1, is_nested);
                } else {
                    return Err(self.err_at("expecting ','", pos));
                }
                if min_times > MAX_REPETITION || max_times.is_some_and(|m| m > MAX_REPETITION) {
                    return Err(GrammarError::new(format!("repetition count exceeds the limit of {MAX_REPETITION}")));
                }
                if max_times.is_some_and(|m| m < min_times) {
                    return Err(self.err_at("repetition maximum is below its minimum", pos));
                }
                self.handle_repetitions(rule, last_sym_start, &mut n_prev_rules, rule_name, min_times, max_times, pos)?;
            } else {
                break;
            }
        }
        Ok(pos)
    }

    fn parse_rule(&mut self, src: usize) -> Res<usize> {
        let name_end = self.parse_name(src)?;
        let mut pos = self.parse_space(name_end, false);
        let name = String::from_utf8_lossy(&self.src[src..name_end]).into_owned();
        let rule_id = self.get_symbol_id(&name)?;
        if !(self.at(pos) == b':' && self.at(pos + 1) == b':' && self.at(pos + 2) == b'=') {
            return Err(self.err_at("expecting ::=", pos));
        }
        pos = self.parse_space(pos + 3, true);
        self.depth = 0;
        pos = self.parse_alternates(pos, &name, rule_id, false)?;
        match self.at(pos) {
            b'\r' => pos += if self.at(pos + 1) == b'\n' { 2 } else { 1 },
            b'\n' => pos += 1,
            _ if pos >= self.src.len() => {}
            _ => return Err(self.err_at("expecting newline or end", pos)),
        }
        Ok(self.parse_space(pos, true))
    }

    fn parse(&mut self) -> Res<()> {
        let mut pos = self.parse_space(0, true);
        while pos < self.src.len() {
            pos = self.parse_rule(pos)?;
        }
        let name_of = |id: u32| -> String {
            self.symbol_ids
                .iter()
                .find(|(_, v)| **v == id)
                .map(|(k, _)| k.clone())
                .unwrap_or_else(|| format!("#{id}"))
        };
        if self.rules.len() < self.next_id as usize {
            return Err(GrammarError::new(format!("undefined rule identifier '{}'", name_of(self.rules.len() as u32))));
        }
        for (i, rule) in self.rules.iter().enumerate() {
            if rule.is_empty() {
                return Err(GrammarError::new(format!("undefined rule identifier '{}'", name_of(i as u32))));
            }
            for e in rule {
                if e.kind == Kind::RuleRef
                    && (e.value as usize >= self.rules.len() || self.rules[e.value as usize].is_empty())
                {
                    return Err(GrammarError::new(format!("undefined rule identifier '{}'", name_of(e.value))));
                }
            }
        }
        Ok(())
    }
}

/// llama.cpp's left-recursion check (`llama_grammar_detect_left_recursion`), iterative.
/// Returns the index of a rule involved in left recursion.
fn detect_left_recursion(rules: &[Vec<Elem>]) -> Option<usize> {
    let n = rules.len();
    let mut visited = vec![false; n];
    let mut in_progress = vec![false; n];
    let mut may_be_empty = vec![false; n];

    let enter = |r: usize, in_progress: &mut Vec<bool>, may_be_empty: &mut Vec<bool>| {
        in_progress[r] = true;
        let mut at_rule_start = true;
        for &e in &rules[r] {
            if is_end_of_sequence(e) {
                if at_rule_start {
                    may_be_empty[r] = true;
                    break;
                }
                at_rule_start = true;
            } else {
                at_rule_start = false;
            }
        }
    };

    for start in 0..n {
        if visited[start] {
            continue;
        }
        // Frame: (rule, element index, recurse_into_nonterminal).
        let mut stack: Vec<(usize, usize, bool)> = Vec::new();
        enter(start, &mut in_progress, &mut may_be_empty);
        stack.push((start, 0, true));
        while let Some(&mut (r, ref mut i, ref mut rec)) = stack.last_mut() {
            if *i >= rules[r].len() {
                in_progress[r] = false;
                visited[r] = true;
                stack.pop();
                if let Some((_, pi, prec)) = stack.last_mut() {
                    if !may_be_empty[r] {
                        *prec = false;
                    }
                    *pi += 1;
                }
                continue;
            }
            let e = rules[r][*i];
            if e.kind == Kind::RuleRef && *rec {
                let child = e.value as usize;
                if in_progress[child] {
                    return Some(r);
                }
                if visited[child] {
                    if !may_be_empty[child] {
                        *rec = false;
                    }
                    *i += 1;
                } else {
                    enter(child, &mut in_progress, &mut may_be_empty);
                    stack.push((child, 0, true));
                }
            } else if is_end_of_sequence(e) {
                *rec = true;
                *i += 1;
            } else {
                *rec = false;
                *i += 1;
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Grammar
// ---------------------------------------------------------------------------

/// A parsed, validated GBNF grammar. Immutable; share it with `Arc` across requests.
#[derive(Debug)]
pub struct Grammar {
    /// All rules, flattened; each rule ends with an `End` element.
    elems: Vec<Elem>,
    /// Offset of each rule in `elems`.
    rule_start: Vec<u32>,
    /// Pushdown stacks at the start of generation.
    initial_stacks: Vec<Vec<u32>>,
    /// Rule names, as in llama.cpp's `symbol_ids` (includes generated helper rules).
    symbol_ids: BTreeMap<String, u32>,
    /// Rules before flattening (kept for inspection in tests).
    #[cfg_attr(not(test), allow(dead_code))]
    rules: Vec<Vec<Elem>>,
}

impl Grammar {
    /// Parses a grammar whose start rule is `root`.
    pub fn parse(text: &str) -> Result<Grammar, GrammarError> {
        Grammar::parse_with_root(text, "root")
    }

    /// Parses a grammar with the given start rule name.
    pub fn parse_with_root(text: &str, root: &str) -> Result<Grammar, GrammarError> {
        if text.len() > MAX_GRAMMAR_BYTES {
            return Err(GrammarError::new(format!("grammar text larger than {MAX_GRAMMAR_BYTES} bytes")));
        }
        if text.as_bytes().contains(&0) {
            return Err(GrammarError::new("grammar text contains a NUL byte"));
        }
        let mut p = Parser {
            src: text.as_bytes(),
            symbol_ids: BTreeMap::new(),
            next_id: 0,
            rules: Vec::new(),
            n_elements: 0,
            depth: 0,
        };
        p.parse()?;
        if p.rules.is_empty() {
            return Err(GrammarError::new("grammar has no rules"));
        }
        let Some(&root_id) = p.symbol_ids.get(root) else {
            return Err(GrammarError::new(format!("grammar does not contain a '{root}' rule")));
        };
        if let Some(i) = detect_left_recursion(&p.rules) {
            let name = p.symbol_ids.iter().find(|(_, v)| **v as usize == i).map(|(k, _)| k.as_str()).unwrap_or("?");
            return Err(GrammarError::new(format!("left recursion detected for rule '{name}'")));
        }
        let mut elems = Vec::with_capacity(p.n_elements);
        let mut rule_start = Vec::with_capacity(p.rules.len());
        for rule in &p.rules {
            rule_start.push(elems.len() as u32);
            elems.extend_from_slice(rule);
        }
        let mut g = Grammar { elems, rule_start, initial_stacks: Vec::new(), symbol_ids: p.symbol_ids, rules: p.rules };
        let mut stacks = StackSet::default();
        let mut pos = g.rule_start[root_id as usize] as usize;
        // The start state obeys the same caps as every later state (`advance_with`). Its expansion
        // gets work for a few times the element cap (a visit is charged its stack length, so this
        // also bounds the memory it touches) and the step time: a client's grammar is parsed on
        // the client's thread, but its memory is the server's.
        let work = Work::with(4 * MAX_STATE_ELEMENTS, Some(Instant::now() + MAX_STEP_TIME));
        let too_big = || GrammarError::new(format!("grammar start state too large (caps: {MAX_STACKS} stacks, {MAX_STATE_ELEMENTS} elements)"));
        loop {
            let mut stack = Vec::new();
            if !is_end_of_sequence(g.elems[pos]) {
                stack.push(pos as u32);
            }
            if g.advance_stack(stack, &mut stacks, &work).is_err() {
                return Err(too_big());
            }
            if stacks.list.len() > MAX_STACKS || stacks.list.iter().map(Vec::len).sum::<usize>() > MAX_STATE_ELEMENTS {
                return Err(too_big());
            }
            while !is_end_of_sequence(g.elems[pos]) {
                pos += 1;
            }
            if g.elems[pos].kind == Kind::Alt {
                pos += 1;
            } else {
                break;
            }
        }
        g.initial_stacks = stacks.list;
        Ok(g)
    }

    /// Number of rules, including the helper rules generated for groups and repetitions.
    pub fn rule_count(&self) -> usize {
        self.rule_start.len()
    }

    /// True when the given rule name exists (named or generated).
    pub fn has_rule(&self, name: &str) -> bool {
        self.symbol_ids.contains_key(name)
    }

    /// `llama_grammar_match_char`: does `chr` satisfy the char element at `pos`; returns the position after it.
    fn match_char(&self, mut pos: usize, chr: u32) -> (bool, usize) {
        let e = &self.elems;
        let positive = matches!(e[pos].kind, Kind::Char | Kind::CharAny);
        let mut found = false;
        loop {
            if e[pos + 1].kind == Kind::CharRngUpper {
                found = found || (e[pos].value <= chr && chr <= e[pos + 1].value);
                pos += 2;
            } else if e[pos].kind == Kind::CharAny {
                found = true;
                pos += 1;
            } else {
                found = found || e[pos].value == chr;
                pos += 1;
            }
            if e[pos].kind != Kind::CharAlt {
                break;
            }
        }
        (found == positive, pos)
    }

    /// `llama_grammar_match_partial_char`: could some completion of `partial` satisfy the element at `pos`.
    fn match_partial_char(&self, mut pos: usize, partial: PartialUtf8) -> bool {
        let e = &self.elems;
        let positive = matches!(e[pos].kind, Kind::Char | Kind::CharAny);
        let value = partial.value;
        let n_remain = partial.n_remain;
        if n_remain < 0 || (n_remain == 1 && value < 2) {
            return false;
        }
        let shift = (n_remain as u32) * 6;
        let mut low = value << shift;
        let high = low | ((1u32 << shift) - 1);
        if low == 0 {
            if n_remain == 2 {
                low = 1 << 11;
            } else if n_remain == 3 {
                low = 1 << 16;
            }
        }
        loop {
            if e[pos + 1].kind == Kind::CharRngUpper {
                if e[pos].value <= high && low <= e[pos + 1].value {
                    return positive;
                }
                pos += 2;
            } else if e[pos].kind == Kind::CharAny {
                return true;
            } else {
                if low <= e[pos].value && e[pos].value <= high {
                    return positive;
                }
                pos += 1;
            }
            if e[pos].kind != Kind::CharAlt {
                break;
            }
        }
        !positive
    }

    /// `llama_grammar_advance_stack`: expands rule references until every stack ends at a terminal
    /// (or is empty). Errors when the expansion explodes.
    fn advance_stack(&self, stack: Vec<u32>, out: &mut StackSet, work: &Work) -> Result<(), ()> {
        let e = &self.elems;
        let mut todo = vec![stack];
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        while let Some(cur) = todo.pop() {
            // A visit hashes and copies a whole stack: weighted well above one candidate step.
            work.spend(16 + cur.len())?;
            if seen.contains(&cur) {
                continue;
            }
            if seen.len() >= MAX_ADVANCE_STEPS || out.list.len() >= MAX_STACKS {
                return Err(());
            }
            seen.insert(cur.clone());
            let Some(&top) = cur.last() else {
                out.insert(cur);
                continue;
            };
            let pos = top as usize;
            match e[pos].kind {
                Kind::RuleRef => {
                    let mut sub = self.rule_start[e[pos].value as usize] as usize;
                    loop {
                        // Charged before the copy: an expansion of up to 1024 alternatives copies
                        // the whole stack once per alternative.
                        work.spend(cur.len())?;
                        let mut next = cur[..cur.len() - 1].to_vec();
                        if !is_end_of_sequence(e[pos + 1]) {
                            next.push((pos + 1) as u32);
                        }
                        if !is_end_of_sequence(e[sub]) {
                            next.push(sub as u32);
                        }
                        todo.push(next);
                        while !is_end_of_sequence(e[sub]) {
                            sub += 1;
                        }
                        if e[sub].kind == Kind::Alt {
                            sub += 1;
                        } else {
                            break;
                        }
                    }
                }
                Kind::Char | Kind::CharNot | Kind::CharAny | Kind::Token | Kind::TokenNot => out.insert(cur),
                // A stack never rests on End/Alt or inside a class; ignore defensively.
                _ => {}
            }
        }
        Ok(())
    }

    /// Stack after consuming the terminal at its top whose following element is `after`.
    fn pop_and_push(&self, stack: &[u32], after: usize) -> Vec<u32> {
        let mut s = stack[..stack.len() - 1].to_vec();
        if !is_end_of_sequence(self.elems[after]) {
            s.push(after as u32);
        }
        s
    }

    /// `llama_grammar_accept_chr` for one stack.
    fn accept_chr(&self, stack: &[u32], chr: u32, out: &mut StackSet, work: &Work) -> Result<(), ()> {
        let Some(&top) = stack.last() else { return Ok(()) };
        let pos = top as usize;
        if matches!(self.elems[pos].kind, Kind::Token | Kind::TokenNot) {
            return Ok(());
        }
        let (ok, after) = self.match_char(pos, chr);
        // The class was walked element by element (see `reject_for_stack`).
        work.spend((after - pos) / 4)?;
        if ok {
            let next = self.pop_and_push(stack, after);
            self.advance_stack(next, out, work)?;
        }
        Ok(())
    }

    fn match_token(&self, pos: usize, id: u32) -> bool {
        match self.elems[pos].kind {
            Kind::Token => self.elems[pos].value == id,
            Kind::TokenNot => self.elems[pos].value != id,
            _ => false,
        }
    }
}

/// Work counter of one grammar step (see [`MAX_STEP_WORK`]), with an optional wall-clock
/// deadline that ends the step whatever the counter says (see [`MAX_STEP_TIME`]).
struct Work {
    left: Cell<usize>,
    deadline: Option<Instant>,
    calls: Cell<u32>,
    late: Cell<bool>,
}

impl Work {
    fn with(budget: usize, deadline: Option<Instant>) -> Work {
        Work { left: Cell::new(budget), deadline, calls: Cell::new(0), late: Cell::new(false) }
    }

    /// Spends `n` units; `Err` once the budget or the time is gone.
    fn spend(&self, n: usize) -> Result<(), ()> {
        let left = self.left.get();
        if n > left {
            self.left.set(0);
            return Err(());
        }
        self.left.set(left - n);
        self.clock()
    }

    /// Reads the clock on every 64th call; past the deadline the budget is gone too.
    fn clock(&self) -> Result<(), ()> {
        let Some(deadline) = self.deadline else { return Ok(()) };
        let c = self.calls.get().wrapping_add(1);
        self.calls.set(c);
        if c % 64 == 0 && Instant::now() >= deadline {
            self.left.set(0);
            self.late.set(true);
            return Err(());
        }
        Ok(())
    }

    fn left(&self) -> usize {
        self.left.get()
    }
}

/// A de-duplicated list of stacks.
#[derive(Default)]
struct StackSet {
    list: Vec<Vec<u32>>,
    set: HashSet<Vec<u32>>,
}

impl StackSet {
    fn insert(&mut self, s: Vec<u32>) {
        if self.list.len() < 8 {
            if !self.list.contains(&s) {
                self.list.push(s);
            }
            return;
        }
        if self.set.is_empty() {
            self.set.extend(self.list.iter().cloned());
        }
        if self.set.insert(s.clone()) {
            self.list.push(s);
        }
    }
}

// ---------------------------------------------------------------------------
// UTF-8 decoding with partial state
// ---------------------------------------------------------------------------

/// Partially decoded UTF-8 character (llama.cpp's `llama_partial_utf8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PartialUtf8 {
    /// Bits decoded so far (unshifted).
    value: u32,
    /// Continuation bytes still expected; 0 = at a character boundary.
    n_remain: i32,
}

/// Decodes `bytes` continuing `partial`; pushes complete code points to `out`.
/// Returns the new partial state, or `None` for an invalid sequence (the token is rejected).
fn decode_utf8(bytes: &[u8], partial: PartialUtf8, out: &mut Vec<u32>) -> Option<PartialUtf8> {
    const LOOKUP: [i32; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4];
    if partial.n_remain < 0 {
        return None;
    }
    let mut i = 0;
    let mut value = partial.value;
    let mut n_remain = partial.n_remain;
    while i < bytes.len() && n_remain > 0 {
        let b = bytes[i];
        if b >> 6 != 2 {
            return None;
        }
        value = (value << 6) | u32::from(b & 0x3F);
        i += 1;
        n_remain -= 1;
    }
    if partial.n_remain > 0 && n_remain == 0 {
        out.push(value);
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0xF8 {
            return None;
        }
        n_remain = LOOKUP[(b >> 4) as usize] - 1;
        if n_remain < 0 {
            return None;
        }
        let mask = (1u32 << (7 - n_remain)) - 1;
        value = u32::from(b) & mask;
        i += 1;
        while i < bytes.len() && n_remain > 0 {
            let cb = bytes[i];
            if cb >> 6 != 2 {
                return None;
            }
            value = (value << 6) | u32::from(cb & 0x3F);
            i += 1;
            n_remain -= 1;
        }
        if n_remain == 0 {
            out.push(value);
        }
    }
    if n_remain == 0 {
        value = 0;
    }
    Some(PartialUtf8 { value, n_remain })
}

// ---------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------

/// The position of one generation inside a grammar: llama.cpp's pushdown stacks plus the
/// partial UTF-8 character left by the last accepted token. Clone it to fork a generation.
#[derive(Clone, Debug)]
pub struct GrammarState {
    grammar: Arc<Grammar>,
    stacks: Vec<Vec<u32>>,
    partial: PartialUtf8,
    /// Wall-clock limit of one step (mask, check or accepted token); `None` = no limit.
    time_limit: Option<Duration>,
    /// A fixed deadline for the next steps, set by the caller (the servers give one per token,
    /// across check, mask and accept); when set it replaces `time_limit`.
    deadline: std::cell::Cell<Option<Instant>>,
}

/// One vocabulary entry during [`GrammarState::apply`].
#[derive(Clone, Copy)]
struct Cand {
    id: u32,
    start: u32,
    cur: u32,
    end: u32,
    partial: PartialUtf8,
}

struct ApplyCtx<'a> {
    g: &'a Grammar,
    cps: &'a [u32],
    work: Work,
    /// The state is in the middle of a character, so a special-token element cannot match.
    pending_partial: bool,
}

impl GrammarState {
    /// Fresh state at the start of the grammar.
    pub fn new(grammar: Arc<Grammar>) -> GrammarState {
        let stacks = grammar.initial_stacks.clone();
        GrammarState { grammar, stacks, partial: PartialUtf8::default(), time_limit: None, deadline: std::cell::Cell::new(None) }
    }

    /// Wall-clock limit of every later step (mask, check, accepted token): a step that runs past
    /// it fails like one over its work budget. The servers set [`MAX_STEP_TIME`]; `None` (the
    /// default) = no limit, the work budget alone bounds a step.
    pub fn set_time_limit(&mut self, limit: Option<Duration>) {
        self.time_limit = limit;
    }

    /// A fixed deadline for the next steps (until changed); `None` = each step gets its own
    /// `time_limit` from when it starts.
    pub fn set_deadline(&self, deadline: Option<Instant>) {
        self.deadline.set(deadline);
    }

    fn work(&self, budget: usize) -> Work {
        Work::with(budget, self.deadline.get().or_else(|| self.time_limit.map(|d| Instant::now() + d)))
    }

    /// The grammar this state walks.
    pub fn grammar(&self) -> &Arc<Grammar> {
        &self.grammar
    }

    /// Back to the start of the grammar.
    pub fn reset(&mut self) {
        self.stacks = self.grammar.initial_stacks.clone();
        self.partial = PartialUtf8::default();
    }

    /// True when the text accepted so far is a complete sentence of the grammar (some stack is
    /// empty and no character is half-decoded): end-of-generation is allowed.
    pub fn is_complete(&self) -> bool {
        self.partial.n_remain == 0 && self.stacks.iter().any(Vec::is_empty)
    }

    /// Number of live pushdown stacks (diagnostics).
    pub fn stack_count(&self) -> usize {
        self.stacks.len()
    }

    /// Computes the state after a token; `None` if the grammar rejects it.
    fn advance(&self, id: Option<u32>, bytes: &[u8]) -> Option<(Vec<Vec<u32>>, PartialUtf8)> {
        self.advance_with(id, bytes, &self.work(MAX_STEP_WORK))
    }

    /// [`advance`](Self::advance) spending from `work` (out of budget = rejected).
    fn advance_with(&self, id: Option<u32>, bytes: &[u8], work: &Work) -> Option<(Vec<Vec<u32>>, PartialUtf8)> {
        if bytes.is_empty() || bytes.len() > MAX_PIECE_BYTES {
            return None;
        }
        let g = &*self.grammar;
        let mut cps = Vec::with_capacity(bytes.len());
        let partial = decode_utf8(bytes, self.partial, &mut cps)?;
        let mut new = StackSet::default();
        let mut cur = StackSet::default();
        for stack in &self.stacks {
            let Some(&top) = stack.last() else { continue };
            let pos = top as usize;
            if matches!(g.elems[pos].kind, Kind::Token | Kind::TokenNot) {
                if let Some(id) = id
                    && self.partial.n_remain == 0
                    && g.match_token(pos, id)
                {
                    let next = g.pop_and_push(stack, pos + 1);
                    g.advance_stack(next, &mut new, work).ok()?;
                }
            } else {
                cur.insert(stack.clone());
            }
        }
        for &c in &cps {
            if cur.list.is_empty() {
                break;
            }
            let mut next = StackSet::default();
            for s in &cur.list {
                g.accept_chr(s, c, &mut next, work).ok()?;
            }
            cur = next;
        }
        for s in cur.list {
            new.insert(s);
        }
        if new.list.is_empty() || new.list.len() > MAX_STACKS {
            return None;
        }
        if new.list.iter().map(Vec::len).sum::<usize>() > MAX_STATE_ELEMENTS {
            return None;
        }
        if partial.n_remain > 0 {
            let fits = new.list.iter().any(|s| {
                s.last().is_some_and(|&top| {
                    let pos = top as usize;
                    matches!(g.elems[pos].kind, Kind::Char | Kind::CharNot | Kind::CharAny)
                        && g.match_partial_char(pos, partial)
                })
            });
            if !fits {
                return None;
            }
        }
        Some((new.list, partial))
    }

    /// Advances over the raw bytes of a token (text only: special-token elements `<[id]>` do not
    /// match). The bytes may start inside the character left open by the previous token and may
    /// end inside a character. Returns false and leaves the state unchanged when rejected; empty
    /// input is rejected, as llama.cpp rejects empty pieces.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        match self.advance(None, bytes) {
            Some((stacks, partial)) => {
                self.stacks = stacks;
                self.partial = partial;
                true
            }
            None => false,
        }
    }

    /// Advances over token `id` whose text is `bytes` (llama.cpp `llama_grammar_accept_token`):
    /// a special-token element `<[id]>` / `!<[id]>` at the top of a stack matches by id, other
    /// stacks consume the bytes as text. Returns false and leaves the state unchanged when rejected.
    pub fn accept_token(&mut self, id: u32, bytes: &[u8]) -> bool {
        match self.advance(Some(id), bytes) {
            Some((stacks, partial)) => {
                self.stacks = stacks;
                self.partial = partial;
                true
            }
            None => false,
        }
    }

    /// Advances over one Unicode code point (encoded as UTF-8). False if rejected or invalid.
    pub fn accept_char(&mut self, codepoint: u32) -> bool {
        let Some(c) = char::from_u32(codepoint) else { return false };
        let mut buf = [0u8; 4];
        self.accept_bytes(c.encode_utf8(&mut buf).as_bytes())
    }

    /// [`accept_bytes`](Self::accept_bytes) with a work budget of `budget` units: (accepted, units
    /// spent). Running out of budget rejects the bytes.
    pub fn accept_bytes_spending(&mut self, bytes: &[u8], budget: usize) -> (bool, usize) {
        let work = self.work(budget);
        let r = self.advance_with(None, bytes, &work);
        let spent = budget - work.left();
        match r {
            Some((stacks, partial)) => {
                self.stacks = stacks;
                self.partial = partial;
                (true, spent)
            }
            None => (false, spent),
        }
    }

    /// [`allows`](Self::allows) with a work budget of `budget` units: (allowed, units spent).
    /// Running out of budget answers false.
    pub fn allows_spending(&self, bytes: &[u8], budget: usize) -> (bool, usize) {
        let work = self.work(budget);
        let ok = self.advance_with(None, bytes, &work).is_some();
        (ok, budget - work.left())
    }

    /// Would [`accept_bytes`](Self::accept_bytes) accept these bytes (no mutation).
    pub fn allows(&self, bytes: &[u8]) -> bool {
        self.advance(None, bytes).is_some()
    }

    /// Would [`accept_token`](Self::accept_token) accept this token (no mutation).
    pub fn allows_token(&self, id: u32, bytes: &[u8]) -> bool {
        self.advance(Some(id), bytes).is_some()
    }

    /// Masks `logits` (indexed by token id): every token the grammar cannot accept next becomes
    /// `f32::NEG_INFINITY`. `vocab[id]` is the token's raw bytes; ids past the end of `vocab`,
    /// empty pieces and pieces starting with a NUL byte are rejected (give control tokens an
    /// empty piece). Ids in `eog` (end of generation) are allowed only when
    /// [`is_complete`](Self::is_complete). Tokens already at `-inf` are skipped. Special-token
    /// elements `<[id]>` match by id. Pieces longer than [`MAX_PIECE_BYTES`] are rejected.
    ///
    /// Errors (leaving `logits` partly masked) when the step needs more than [`MAX_STEP_WORK`]
    /// units of work: the caller ends that generation instead of stalling every other one.
    pub fn apply(&self, vocab: &[Vec<u8>], eog: &[u32], logits: &mut [f32]) -> Result<(), GrammarError> {
        self.apply_budgeted(vocab, eog, logits, MAX_STEP_WORK).map(|_| ())
    }

    /// [`apply`](Self::apply) with a work budget of `budget` units; returns the units spent.
    pub fn apply_budgeted(&self, vocab: &[Vec<u8>], eog: &[u32], logits: &mut [f32], budget: usize) -> Result<usize, GrammarError> {
        let complete = self.is_complete();
        let total: usize = vocab.iter().take(logits.len()).map(Vec::len).sum();
        // The pass below decodes every piece: charged before it runs (one unit per token and per
        // byte), so a step whose budget is gone costs nothing.
        let pass = logits.len() + total;
        if pass > budget {
            return Err(GrammarError::new(format!("grammar step needs more than {budget} units of work")));
        }
        let budget = budget - pass;
        let mut cps: Vec<u32> = Vec::with_capacity(total);
        let mut cands: Vec<Cand> = Vec::with_capacity(logits.len().min(vocab.len()));
        for (i, logit) in logits.iter_mut().enumerate() {
            if *logit == f32::NEG_INFINITY {
                continue;
            }
            let id = i as u32;
            if eog.contains(&id) {
                if !complete {
                    *logit = f32::NEG_INFINITY;
                }
                continue;
            }
            let piece = match vocab.get(i) {
                Some(p) if !p.is_empty() && p[0] != 0 && p.len() <= MAX_PIECE_BYTES => p,
                _ => {
                    *logit = f32::NEG_INFINITY;
                    continue;
                }
            };
            let start = cps.len();
            match decode_utf8(piece, self.partial, &mut cps) {
                Some(partial) => cands.push(Cand {
                    id,
                    start: start as u32,
                    cur: start as u32,
                    end: cps.len() as u32,
                    partial,
                }),
                None => {
                    cps.truncate(start);
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
        let ctx = ApplyCtx { g: &self.grammar, cps: &cps, work: self.work(budget), pending_partial: self.partial.n_remain != 0 };
        let rejects = reject_candidates(&ctx, &self.stacks, cands).map_err(|()| match self.time_limit {
            Some(d) if ctx.work.late.get() => GrammarError::new(format!("grammar step took longer than {} ms", d.as_millis())),
            _ => GrammarError::new(format!("grammar step needs more than {budget} units of work")),
        })?;
        for r in rejects {
            logits[r.id as usize] = f32::NEG_INFINITY;
        }
        Ok(pass + budget - ctx.work.left())
    }
}

/// `llama_grammar_reject_candidates`: a candidate is rejected when every stack rejects it.
fn reject_candidates(ctx: &ApplyCtx<'_>, stacks: &[Vec<u32>], cands: Vec<Cand>) -> Result<Vec<Cand>, ()> {
    if cands.is_empty() {
        return Ok(cands);
    }
    let Some((first, rest)) = stacks.split_first() else { return Ok(cands) };
    let mut rejects = reject_for_stack(ctx, first, cands)?;
    for s in rest {
        if rejects.is_empty() {
            break;
        }
        rejects = reject_for_stack(ctx, s, rejects)?;
    }
    Ok(rejects)
}

/// `llama_grammar_reject_candidates_for_stack`: walks all candidates through one stack together.
fn reject_for_stack(ctx: &ApplyCtx<'_>, stack: &[u32], cands: Vec<Cand>) -> Result<Vec<Cand>, ()> {
    let g = ctx.g;
    ctx.work.spend(1 + cands.len())?;
    let Some(&top) = stack.last() else {
        // Grammar complete on this stack: only an exhausted token without a partial character fits.
        let mut cands = cands;
        cands.retain(|c| c.cur != c.end || c.partial.n_remain != 0);
        return Ok(cands);
    };
    let pos = top as usize;
    if matches!(g.elems[pos].kind, Kind::Token | Kind::TokenNot) {
        let mut cands = cands;
        cands.retain(|c| {
            if c.cur == c.end {
                c.partial.n_remain != 0
            } else {
                // A special-token element consumes a whole token, so it must be at its start.
                !(c.cur == c.start && !ctx.pending_partial && g.match_token(pos, c.id))
            }
        });
        return Ok(cands);
    }
    // Every candidate walks the class at `pos` element by element (`match_char` has no early
    // exit): charged by its width up front, one unit per four elements (a unit of the other
    // work costs about four comparisons), so a wide class cannot do uncharged work.
    let after = g.match_char(pos, 0).1;
    ctx.work.spend(cands.len().saturating_mul((after - pos) / 4))?;
    let mut rejects = Vec::new();
    let mut next = Vec::with_capacity(cands.len());
    for (i, c) in cands.into_iter().enumerate() {
        if i % 64 == 63 {
            ctx.work.clock()?;
        }
        if c.cur == c.end {
            if c.partial.n_remain != 0 && !g.match_partial_char(pos, c.partial) {
                rejects.push(c);
            }
        } else if g.match_char(pos, ctx.cps[c.cur as usize]).0 {
            next.push(Cand { cur: c.cur + 1, ..c });
        } else {
            rejects.push(c);
        }
    }
    if next.is_empty() {
        return Ok(rejects);
    }
    let stack_after = g.pop_and_push(stack, after);
    let mut next_stacks = StackSet::default();
    let next_rejects = match g.advance_stack(stack_after, &mut next_stacks, &ctx.work) {
        Ok(()) => reject_candidates(ctx, &next_stacks.list, next)?,
        // Out of work: the whole step fails (not a silent rejection of these candidates).
        Err(()) if ctx.work.left() == 0 => return Err(()),
        Err(()) => next,
    };
    rejects.extend(next_rejects.into_iter().map(|c| Cand { cur: c.cur - 1, ..c }));
    Ok(rejects)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::json::Json;

    fn g(text: &str) -> Arc<Grammar> {
        match Grammar::parse(text) {
            Ok(g) => Arc::new(g),
            Err(e) => panic!("{e}\n{text}"),
        }
    }

    fn matches(gr: &Arc<Grammar>, s: &str) -> bool {
        let mut st = GrammarState::new(gr.clone());
        for ch in s.chars() {
            if !st.accept_char(ch as u32) {
                return false;
            }
        }
        st.is_complete()
    }

    // ---- parser structure (test-grammar-parser.cpp) ----

    fn sym(gr: &Grammar) -> Vec<(String, u32)> {
        gr.symbol_ids.iter().map(|(k, v)| (k.clone(), *v)).collect()
    }

    fn flat(gr: &Grammar) -> Vec<Elem> {
        gr.rules.iter().flatten().copied().collect()
    }

    fn c(ch: char) -> u32 {
        ch as u32
    }

    #[test]
    fn grammar_parser_structure_simple() {
        let gr = Grammar::parse(r#"root  ::= "a""#).unwrap();
        assert_eq!(sym(&gr), vec![("root".into(), 0)]);
        assert_eq!(flat(&gr), vec![el(Kind::Char, c('a')), el(Kind::End, 0)]);

        let gr = Grammar::parse(r#"root  ::= "a" | [bdx-z] | [^1-3]"#).unwrap();
        assert_eq!(
            flat(&gr),
            vec![
                el(Kind::Char, c('a')),
                el(Kind::Alt, 0),
                el(Kind::Char, c('b')),
                el(Kind::CharAlt, c('d')),
                el(Kind::CharAlt, c('x')),
                el(Kind::CharRngUpper, c('z')),
                el(Kind::Alt, 0),
                el(Kind::CharNot, c('1')),
                el(Kind::CharRngUpper, c('3')),
                el(Kind::End, 0),
            ]
        );
    }

    #[test]
    fn grammar_parser_structure_repetitions() {
        let gr = Grammar::parse("root  ::= a+\na     ::= \"a\"\n").unwrap();
        assert_eq!(sym(&gr), vec![("a".into(), 1), ("root".into(), 0), ("root_2".into(), 2)]);
        assert_eq!(
            flat(&gr),
            vec![
                el(Kind::RuleRef, 1),
                el(Kind::RuleRef, 2),
                el(Kind::End, 0),
                el(Kind::Char, c('a')),
                el(Kind::End, 0),
                el(Kind::RuleRef, 1),
                el(Kind::RuleRef, 2),
                el(Kind::Alt, 0),
                el(Kind::End, 0),
            ]
        );

        // "a"{2,4}: a a root_2 ; root_2 ::= a root_1 | ; root_1 ::= a |  (from test-grammar-parser.cpp)
        let gr = Grammar::parse(r#"root ::= "a"{2,4}"#).unwrap();
        assert_eq!(sym(&gr), vec![("root".into(), 0), ("root_1".into(), 1), ("root_2".into(), 2)]);
        assert_eq!(
            flat(&gr),
            vec![
                el(Kind::Char, c('a')),
                el(Kind::Char, c('a')),
                el(Kind::RuleRef, 2),
                el(Kind::End, 0),
                el(Kind::Char, c('a')),
                el(Kind::Alt, 0),
                el(Kind::End, 0),
                el(Kind::Char, c('a')),
                el(Kind::RuleRef, 1),
                el(Kind::Alt, 0),
                el(Kind::End, 0),
            ]
        );

        // "a"? -> root_1 ::= "a" |
        let gr = Grammar::parse(r#"root ::= "a"?"#).unwrap();
        assert_eq!(
            flat(&gr),
            vec![el(Kind::RuleRef, 1), el(Kind::End, 0), el(Kind::Char, c('a')), el(Kind::Alt, 0), el(Kind::End, 0)]
        );

        // group: root ::= ("a" | "b")* -> root_1 group, root_2 star
        let gr = Grammar::parse(r#"root ::= ("a" | "b")*"#).unwrap();
        assert_eq!(sym(&gr), vec![("root".into(), 0), ("root_1".into(), 1), ("root_2".into(), 2)]);
    }

    #[test]
    fn grammar_parser_failures_from_llama() {
        for bad in [
            "root ::= \"a\"{,}\"",
            "root ::= (((((([^x]*){0,99}){0,99}){0,99}){0,99}){0,99}){0,99}",
            "root ::= \"a\"{,10}\"",
        ] {
            assert!(Grammar::parse(bad).is_err(), "should fail: {bad}");
        }
    }

    // ---- example grammars of llama.cpp ----

    #[test]
    fn grammar_parses_llama_example_files() {
        let files: [(&str, &str); 8] = [
            ("arithmetic", include_str!("../tests/fixtures/grammar/arithmetic.gbnf")),
            ("c", include_str!("../tests/fixtures/grammar/c.gbnf")),
            ("chess", include_str!("../tests/fixtures/grammar/chess.gbnf")),
            ("english", include_str!("../tests/fixtures/grammar/english.gbnf")),
            ("japanese", include_str!("../tests/fixtures/grammar/japanese.gbnf")),
            ("json_arr", include_str!("../tests/fixtures/grammar/json_arr.gbnf")),
            ("json", include_str!("../tests/fixtures/grammar/json.gbnf")),
            ("list", include_str!("../tests/fixtures/grammar/list.gbnf")),
        ];
        for (name, text) in files {
            let gr = Grammar::parse(text).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(gr.rule_count() > 0, "{name}");
        }
        let json = g(include_str!("../tests/fixtures/grammar/json.gbnf"));
        assert!(matches(&json, "{\"a\": [1, 2.5, true, null, \"x\\n\"]}"));
        assert!(!matches(&json, "{\"a\": [1, 2.5,]}"));
        let arith = g(include_str!("../tests/fixtures/grammar/arithmetic.gbnf"));
        assert!(matches(&arith, "(1+2)*3=9\n"));
        assert!(!matches(&arith, "(1+2)*3\n="));
        let list = g(include_str!("../tests/fixtures/grammar/list.gbnf"));
        assert!(matches(&list, "- one\n- two\n"));
        let chess = g(include_str!("../tests/fixtures/grammar/chess.gbnf"));
        assert!(matches(&chess, "1. e4 e5\n2. Nf3 Nc6\n"));
        let japanese = g(include_str!("../tests/fixtures/grammar/japanese.gbnf"));
        assert!(matches(&japanese, "こんにちは"));
    }

    // ---- accept/reject cases of test-grammar-integration.cpp ----

    struct Case {
        kind: String,
        name: String,
        source: String,
        pass: Vec<Vec<Json>>,
        fail: Vec<Vec<Json>>,
    }

    fn integration_cases() -> Vec<Case> {
        let text = include_str!("../tests/fixtures/grammar/integration_cases.txt");
        let mut cases = Vec::new();
        let mut cur: Option<Case> = None;
        let mut section = "";
        for line in text.lines() {
            if let Some(k) = line.strip_prefix("### KIND ") {
                cur = Some(Case { kind: k.into(), name: String::new(), source: String::new(), pass: vec![], fail: vec![] });
            } else if let Some(n) = line.strip_prefix("### NAME ") {
                cur.as_mut().unwrap().name = n.into();
            } else if line == "### NAME" {
                cur.as_mut().unwrap().name = String::new();
            } else if line == "### SOURCE" {
                section = "source";
            } else if line == "### PASS" {
                section = "pass";
            } else if line == "### FAIL" {
                section = "fail";
            } else if line == "### END" {
                cases.push(cur.take().unwrap());
                section = "";
            } else if let Some(c) = cur.as_mut() {
                match section {
                    "source" => {
                        c.source.push_str(line);
                        c.source.push('\n');
                    }
                    "pass" | "fail" => {
                        let Json::List(parts) = Json::parse(line).unwrap() else { panic!("bad line {line}") };
                        if section == "pass" { c.pass.push(parts) } else { c.fail.push(parts) }
                    }
                    _ => {}
                }
            }
        }
        cases
    }

    /// llama.cpp's `match_string`: text is fed one code point at a time as token 0, special
    /// tokens as their id with the piece `<[id]>`.
    fn match_parts(gr: &Arc<Grammar>, parts: &[Json]) -> bool {
        let mut st = GrammarState::new(gr.clone());
        for p in parts {
            match p {
                Json::Str(s) => {
                    for ch in s.chars() {
                        let mut buf = [0u8; 4];
                        if !st.accept_token(0, ch.encode_utf8(&mut buf).as_bytes()) {
                            return false;
                        }
                    }
                }
                Json::Int(id) => {
                    if !st.accept_token(*id as u32, format!("<[{id}]>").as_bytes()) {
                        return false;
                    }
                }
                _ => panic!("bad part"),
            }
        }
        st.is_complete()
    }

    #[test]
    fn grammar_integration_cases_from_llama() {
        let cases = integration_cases();
        assert_eq!(cases.len(), 47);
        let mut checked = 0;
        for case in &cases {
            let text = if case.kind == "schema" {
                let schema = Json::parse(&case.source).unwrap();
                crate::json_schema::json_schema_to_grammar(&schema)
                    .unwrap_or_else(|e| panic!("{}: {e}", case.name))
            } else {
                case.source.clone()
            };
            let gr = g(&text);
            for p in &case.pass {
                assert!(match_parts(&gr, p), "case '{}' should accept {:?}\n{text}", case.name, p);
                checked += 1;
            }
            for p in &case.fail {
                assert!(!match_parts(&gr, p), "case '{}' should reject {:?}\n{text}", case.name, p);
                checked += 1;
            }
        }
        assert!(checked > 300, "{checked}");
    }

    #[test]
    fn grammar_failures_from_llama() {
        // missing root
        let e = Grammar::parse("rot ::= expr\nexpr ::= term (\"+\" term)*\nterm ::= number\nnumber ::= [0-9]+").unwrap_err();
        assert!(e.message.contains("root"), "{e}");
        // missing reference
        let e = Grammar::parse("root ::= expr\nexpr ::= term (\"+\" term)*\nterm ::= numero\nnumber ::= [0-9]+")
            .unwrap_err();
        assert!(e.message.contains("numero"), "{e}");
        // left recursion
        for text in [
            r#"root ::= "a" | root "a""#,
            "root ::= asdf\nasdf ::= \"a\" | asdf \"a\"\n",
            "root ::= asdf\nasdf ::= \"a\" | foo \"b\"\nfoo ::= \"c\" | asdf \"d\" | \"e\"",
            "root ::= asdf\nasdf ::= \"a\" | foo \"b\"\nfoo ::= \"c\" | empty asdf \"d\" | \"e\"\nempty ::= \"blah\" | ",
        ] {
            let e = Grammar::parse(text).unwrap_err();
            assert!(e.message.contains("left recursion"), "{e}");
        }
        // custom root
        assert!(Grammar::parse_with_root("root ::= \"foobar\"", "nonexistent").is_err());
        assert!(Grammar::parse_with_root("foobar ::= \"foobar\"", "root").is_err());
        assert!(Grammar::parse_with_root("foobar ::= \"foobar\"", "foobar").is_ok());
    }

    // ---- escapes, classes, comments ----

    #[test]
    fn grammar_escapes_and_classes() {
        let gr = g(r#"root ::= "\x41\u00e9\U0001F600\t\n\r\\\"" [\]\[] [^a-z]"#);
        assert!(matches(&gr, "Aé😀\t\n\r\\\"]Z"));
        assert!(matches(&gr, "Aé😀\t\n\r\\\"[-"));
        assert!(!matches(&gr, "Aé😀\t\n\r\\\"]a"));
        // multi-line rule with comments and nested groups
        let gr = g("# comment\nroot ::= ( \"a\" # inside\n  | \"b\" ) ws # trailing\nws ::= [ ]*\n");
        assert!(matches(&gr, "a  "));
        assert!(matches(&gr, "b"));
        assert!(!matches(&gr, "c"));
        // any char consumes one code point
        let gr = g("root ::= . \"x\"");
        assert!(matches(&gr, "€x"));
        assert!(!matches(&gr, "ab"));
    }

    #[test]
    fn grammar_hostile_inputs_are_errors() {
        let deep = format!("root ::= {}\"a\"{}", "(".repeat(200), ")".repeat(200));
        assert!(Grammar::parse(&deep).unwrap_err().message.contains("nested"));
        assert!(Grammar::parse("root ::= \"a\"{100000}").is_err());
        assert!(Grammar::parse("root ::= \"a\"{2,99999999999999999999999}").is_err());
        assert!(Grammar::parse("root ::= \"abc").is_err());
        assert!(Grammar::parse("root ::= [abc").is_err());
        assert!(Grammar::parse("root ::= (\"a\"").is_err());
        assert!(Grammar::parse("root ::= \"\\q\"").is_err());
        assert!(Grammar::parse("root ::= \"\\x4\"").is_err());
        assert!(Grammar::parse("root := \"a\"").is_err());
        assert!(Grammar::parse("").is_err());
        assert!(Grammar::parse("root ::= *").is_err());
        assert!(Grammar::parse("root ::= \"a\"{3,2}").is_err());
        assert!(Grammar::parse("root ::= <name>").is_err());
        assert!(Grammar::parse("root ::= []").is_err());
        let big = format!("root ::= \"{}\"", "a".repeat(MAX_GRAMMAR_BYTES));
        assert!(Grammar::parse(&big).is_err());
        // many rules
        let mut many = String::from("root ::= r0\n");
        for i in 0..MAX_RULES + 5 {
            many.push_str(&format!("r{i} ::= \"x\"\n"));
        }
        assert!(Grammar::parse(&many).is_err());
        // element blow-up: a long literal repeated many times
        let wide = format!("root ::= \"{}\"{{0,9000}}", "abcdefgh".repeat(100));
        assert!(Grammar::parse(&wide).is_err());
        // The group form too, as llama.cpp (MAX_REPETITION_THRESHOLD = 2000).
        let wide = format!("root ::= (\"{}\"){{0,9000}}", "abcdefgh".repeat(100));
        assert!(Grammar::parse(&wide).is_err());
        assert!(Grammar::parse("root ::= \"a\"{0,5000}").is_err());
        assert!(Grammar::parse("root ::= \"a\"{0,1999}").is_ok());
        // garbage never panics
        for s in ["::=", "root ::= |||", "root ::= ( | )", "root ::= \"a\" junk ::=", "root ::= \"\u{0}\""] {
            let _ = Grammar::parse(s);
        }
    }

    // ---- multi-byte characters split across tokens ----

    #[test]
    fn grammar_multibyte_split_tokens() {
        // "€" is E2 82 AC.
        let gr = g(r#"root ::= "a€b""#);
        let mut st = GrammarState::new(gr.clone());
        assert!(st.accept_bytes(b"a\xE2"));
        assert!(!st.is_complete());
        assert!(st.accept_bytes(b"\x82\xACb"));
        assert!(st.is_complete());

        // split across three tokens
        let mut st = GrammarState::new(gr.clone());
        assert!(st.accept_bytes(b"a"));
        assert!(st.accept_bytes(b"\xE2"));
        assert!(st.accept_bytes(b"\x82"));
        assert!(st.accept_bytes(b"\xAC"));
        assert!(st.accept_bytes(b"b"));
        assert!(st.is_complete());

        // a token that completes one character and starts another: "€€" as E2 | 82 AC E2 | 82 AC
        let gr2 = g(r#"root ::= "€€""#);
        let mut st = GrammarState::new(gr2.clone());
        assert!(st.accept_bytes(b"\xE2"));
        assert!(st.accept_bytes(b"\x82\xAC\xE2"));
        assert!(!st.is_complete());
        assert!(st.accept_bytes(b"\x82\xAC"));
        assert!(st.is_complete());

        // a partial that cannot complete to an allowed char is rejected, state unchanged
        let mut st = GrammarState::new(gr.clone());
        assert!(st.accept_bytes(b"a"));
        assert!(!st.allows(b"\xC3")); // 2-byte chars are U+0080..U+07FF, '€' is U+20AC
        assert!(!st.accept_bytes(b"\xF0"));
        assert!(st.allows(b"\xE2"));
        assert!(st.allows(b"\xE2\x82"));
        assert!(!st.allows(b"\xE2\x83")); // E2 83 xx is U+20C0..U+20FF
        // invalid continuation and stray continuation bytes are rejected
        assert!(!st.allows(b"\x82"));
        assert!(st.accept_bytes(b"\xE2"));
        assert!(!st.allows(b"A"));
        assert!(!st.allows(&[]));
        // continuation after the partial
        assert!(st.allows(b"\x82\xAC"));
        assert!(!st.allows(b"\x82\xAD"));
    }

    // ---- apply() over a small vocabulary ----

    fn allowed(st: &GrammarState, vocab: &[Vec<u8>], eog: &[u32]) -> Vec<usize> {
        let mut logits = vec![0.0f32; vocab.len()];
        st.apply(vocab, eog, &mut logits).unwrap();
        (0..vocab.len()).filter(|&i| logits[i] != f32::NEG_INFINITY).collect()
    }

    #[test]
    fn grammar_apply_small_vocab() {
        let gr = g(r#"root ::= "yes" | "no" | "maybe" [0-9]+"#);
        let vocab: Vec<Vec<u8>> = [
            &b"y"[..], b"yes", b"no", b"n", b"o", b"es", b"maybe", b"may", b"be", b"1", b"12", b"x", b"", b"<eos>",
            b"\xE2",
        ]
        .iter()
        .map(|s| s.to_vec())
        .collect();
        let eog = [13u32];
        let mut st = GrammarState::new(gr.clone());
        assert_eq!(allowed(&st, &vocab, &eog), vec![0, 1, 2, 3, 6, 7]);
        assert!(st.accept_bytes(b"may"));
        assert_eq!(allowed(&st, &vocab, &eog), vec![8]);
        assert!(st.accept_bytes(b"be"));
        assert_eq!(allowed(&st, &vocab, &eog), vec![9, 10]);
        assert!(st.accept_bytes(b"1"));
        // complete: digits or end of generation
        assert_eq!(allowed(&st, &vocab, &eog), vec![9, 10, 13]);
        assert!(st.accept_bytes(b"12"));
        assert_eq!(allowed(&st, &vocab, &eog), vec![9, 10, 13]);

        let mut st = GrammarState::new(gr.clone());
        assert!(st.accept_bytes(b"n"));
        assert_eq!(allowed(&st, &vocab, &eog), vec![4]);
        assert!(st.accept_bytes(b"o"));
        assert!(st.is_complete());
        assert_eq!(allowed(&st, &vocab, &eog), vec![13]);

        // apply agrees with allows() on every token, in several states
        let mut st = GrammarState::new(gr.clone());
        for step in [&b"ma"[..], b"y", b"be", b"7"] {
            let mut logits = vec![0.0f32; vocab.len()];
            st.apply(&vocab, &eog, &mut logits).unwrap();
            for (i, piece) in vocab.iter().enumerate() {
                if eog.contains(&(i as u32)) {
                    continue;
                }
                assert_eq!(logits[i] != f32::NEG_INFINITY, st.allows(piece), "token {i} after {step:?}");
            }
            assert!(st.accept_bytes(step));
        }
    }

    #[test]
    fn grammar_apply_byte_vocab_and_partials() {
        // BRASA: token i = byte i. Grammar allows ASCII digits or "é" (C3 A9) or "€" (E2 82 AC).
        let gr = g(r#"root ::= ([0-9] | "é" | "€")+"#);
        let vocab: Vec<Vec<u8>> = (0u16..256).map(|b| vec![b as u8]).collect();
        let eog = [0u32]; // byte 0 stands in for end-of-generation here
        let mut st = GrammarState::new(gr.clone());
        let a = allowed(&st, &vocab, &eog);
        let mut expect: Vec<usize> = (b'0'..=b'9').map(usize::from).collect();
        expect.extend([0xC3, 0xE2]);
        assert_eq!(a, expect);
        assert!(st.accept_bytes(&[0xC3]));
        assert_eq!(allowed(&st, &vocab, &eog), vec![0xA9]);
        assert!(st.accept_bytes(&[0xA9]));
        let mut expect2 = vec![0usize];
        expect2.extend(expect.iter().copied());
        assert_eq!(allowed(&st, &vocab, &eog), expect2);
        assert!(st.accept_bytes(&[0xE2]));
        assert_eq!(allowed(&st, &vocab, &eog), vec![0x82]);
        assert!(st.accept_bytes(&[0x82]));
        assert_eq!(allowed(&st, &vocab, &eog), vec![0xAC]);

        // BPE-like vocabulary with fragments of multi-byte characters
        let vocab: Vec<Vec<u8>> =
            [&b"\xE2\x82"[..], b"\xAC", b"\xAC1", b"\xAC\xE2", b"\xC3", b"\xA9", b"1\xC3", b"\xE2\x82\xAC", b"x\xE2"]
                .iter()
                .map(|s| s.to_vec())
                .collect();
        let st = GrammarState::new(gr.clone());
        assert_eq!(allowed(&st, &vocab, &[]), vec![0, 4, 6, 7]);
        let mut st2 = st.clone();
        assert!(st2.accept_bytes(b"\xE2\x82"));
        assert_eq!(allowed(&st2, &vocab, &[]), vec![1, 2, 3]);
    }

    #[test]
    fn grammar_eog_only_when_complete() {
        let gr = g(r#"root ::= "ab""#);
        let vocab: Vec<Vec<u8>> = vec![b"a".to_vec(), b"b".to_vec(), b"</s>".to_vec()];
        let mut st = GrammarState::new(gr);
        assert_eq!(allowed(&st, &vocab, &[2]), vec![0]);
        assert!(st.accept_bytes(b"a"));
        assert_eq!(allowed(&st, &vocab, &[2]), vec![1]);
        assert!(st.accept_bytes(b"b"));
        assert_eq!(allowed(&st, &vocab, &[2]), vec![2]);
        // nothing more can be accepted; rejected accept leaves state unchanged
        assert!(!st.accept_bytes(b"a"));
        assert!(st.is_complete());
    }

    #[test]
    fn grammar_apply_special_tokens() {
        let gr = g("root ::= <[10]> content <[11]>\ncontent ::= (!<[11]>)*");
        let vocab: Vec<Vec<u8>> = (0..12).map(|i| format!("t{i}").into_bytes()).collect();
        let mut st = GrammarState::new(gr);
        assert_eq!(allowed(&st, &vocab, &[]), vec![10]);
        assert!(st.accept_token(10, b"t10"));
        assert_eq!(allowed(&st, &vocab, &[]), (0..12).collect::<Vec<_>>());
        assert!(st.accept_token(3, b"t3"));
        assert!(st.accept_token(11, b"t11"));
        assert!(st.is_complete());
        // text-only accept cannot satisfy a special-token element
        let mut st = GrammarState::new(g("root ::= <[10]>"));
        assert!(!st.accept_bytes(b"t10"));
    }

    // ---- speed on a synthetic 152k vocabulary ----

    /// A vocabulary shaped like a real BPE one (letters, punctuation, CJK, emoji), deterministic.
    pub(crate) fn synthetic_vocab(n: usize) -> Vec<Vec<u8>> {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let letters = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        let punct = b"{}[]\":,.-_ \n\t\\/!?()<>=+*'";
        let cjk = ["的", "是", "不", "了", "人", "我", "在", "有", "é", "ç", "ã", "€", "😀"];
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let r = rnd();
            let mut t = Vec::new();
            match r % 10 {
                0..=5 => {
                    if r & 0x100 != 0 {
                        t.push(b' ');
                    }
                    let len = 1 + (rnd() % 9) as usize;
                    for _ in 0..len {
                        t.push(letters[(rnd() % letters.len() as u64) as usize]);
                    }
                }
                6 => {
                    let len = 1 + (rnd() % 4) as usize;
                    for _ in 0..len {
                        t.push(punct[(rnd() % punct.len() as u64) as usize]);
                    }
                }
                7 => {
                    let len = 1 + (rnd() % 3) as usize;
                    for _ in 0..len {
                        t.extend_from_slice(cjk[(rnd() % cjk.len() as u64) as usize].as_bytes());
                    }
                }
                8 => {
                    // fragment of a multi-byte character
                    let s = cjk[(rnd() % cjk.len() as u64) as usize].as_bytes();
                    let cut = 1 + (rnd() % (s.len() as u64 - 1).max(1)) as usize;
                    if r & 0x200 != 0 { t.extend_from_slice(&s[..cut]) } else { t.extend_from_slice(&s[cut.min(s.len() - 1)..]) }
                }
                _ => {
                    let len = 1 + (rnd() % 16) as usize;
                    t.extend(std::iter::repeat_n(b' ', len));
                }
            }
            if t.is_empty() {
                t.push(b'a' + (i % 26) as u8);
            }
            v.push(t);
        }
        v
    }

    #[test]
    fn grammar_apply_152k_timing() {
        let vocab = synthetic_vocab(152_064);
        let gr = g(crate::json_schema::json_grammar());
        let eog = [151_643u32, 151_645];
        let prefixes: [&[u8]; 4] = [b"", b"{\"name\": \"Jo", b"{\"n\": [1, 2.5", b"{\"a\": {\"b\": [tr"];
        for prefix in prefixes {
            let mut st = GrammarState::new(gr.clone());
            assert!(prefix.is_empty() || st.accept_bytes(prefix));
            let mut logits = vec![0.0f32; vocab.len()];
            // warm-up then timed runs
            st.apply(&vocab, &eog, &mut logits).unwrap();
            let runs = 3;
            let t0 = std::time::Instant::now();
            let mut n_allowed = 0;
            for _ in 0..runs {
                logits.iter_mut().for_each(|l| *l = 0.0);
                st.apply(&vocab, &eog, &mut logits).unwrap();
                n_allowed = logits.iter().filter(|l| **l != f32::NEG_INFINITY).count();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / runs as f64;
            let spent = st.apply_budgeted(&vocab, &eog, &mut logits, usize::MAX).unwrap();
            println!(
                "apply 152k tokens after {:?}: {:.2} ms per call, {} allowed, {} work units (debug={})",
                String::from_utf8_lossy(prefix),
                ms,
                n_allowed,
                spent,
                cfg!(debug_assertions)
            );
            // Ordinary JSON generation stays far below the budget.
            assert!(spent * 4 < MAX_STEP_WORK, "{spent}");
            // cross-check a sample against allows()
            for i in (0..vocab.len()).step_by(997) {
                if eog.contains(&(i as u32)) {
                    continue;
                }
                assert_eq!(logits[i] != f32::NEG_INFINITY, st.allows(&vocab[i]), "token {i} {:?}", vocab[i]);
            }
            assert!(n_allowed > 0);
        }
    }

    // llama.cpp ends a top-level rule at a newline, so a sequence continued on the next
    // line is read as a new rule without `::=` (llama-grammar.cpp parse_space / parse_rule).
    #[test]
    fn grammar_rule_split_across_lines_is_an_error() {
        let old = "# comment\nroot ::= ( \"a\" # inside\n  | \"b\" )\n  ws # trailing\nws ::= [ ]*\n";
        assert!(Grammar::parse(old).is_err());
    }

    // A 60 000-byte rule name was copied into each of 9 999 helper names (~600 MB).
    #[test]
    fn grammar_long_rule_name_is_refused() {
        let text = format!("{} ::= \"x\"{{0,1999}}", "a".repeat(60_000));
        let t = std::time::Instant::now();
        let e = Grammar::parse(&text).unwrap_err();
        assert!(e.message.contains("rule name"), "{}", e.message);
        assert!(t.elapsed().as_secs_f64() < 0.5);
        let ok = format!("{} ::= \"x\"\nroot ::= {}", "b".repeat(MAX_RULE_NAME), "b".repeat(MAX_RULE_NAME));
        assert!(Grammar::parse(&ok).is_ok());
    }

    // A 3000-way alternation is refused when the request arrives, and a 1000-way one
    // (allowed) makes `apply` over 152k tokens stop at its work budget with an error, quickly,
    // instead of ~1e11 steps on the engine thread.
    #[test]
    fn grammar_apply_has_a_work_budget() {
        let alts = |n: usize| vec!["\" \""; n].join(" | ");
        let e = Grammar::parse(&format!("root ::= ({})* \"x\"", alts(3000))).unwrap_err();
        assert!(e.message.contains("alternatives"), "{}", e.message);
        let gr = g(&format!("root ::= ({})* \"x\"", alts(1000)));
        let vocab = synthetic_vocab(152_064);
        let st = GrammarState::new(gr);
        let mut logits = vec![0.0f32; vocab.len()];
        let t = std::time::Instant::now();
        let r = st.apply(&vocab, &[], &mut logits);
        println!("apply over budget: {:?}", t.elapsed());
        assert!(r.is_err(), "the budget did not stop the walk");
        assert!(t.elapsed().as_secs_f64() < 10.0, "{:?}", t.elapsed());
        // Accepting a token is bounded the same way: rejected, not hung.
        let mut st2 = st.clone();
        let t = std::time::Instant::now();
        let _ = st2.accept_bytes(&[b' '; 64]);
        println!("accept over budget: {:?}", t.elapsed());
        assert!(t.elapsed().as_secs_f64() < 10.0, "{:?}", t.elapsed());
    }

    // A grammar whose stacks grow with the text is cut by the state size cap.
    #[test]
    fn grammar_state_size_is_bounded() {
        // 1000 stacks per nesting level: the cap is reached after ~200 "(".
        let gr = g(&format!("root ::= \"(\" root \")\" | {}", vec!["\"b\""; 999].join(" | ")));
        let mut st = GrammarState::new(gr);
        let mut refused = false;
        for _ in 0..10_000 {
            if !st.accept_bytes(b"(") {
                refused = true;
                break;
            }
        }
        assert!(refused);
        assert!(st.stacks.iter().map(Vec::len).sum::<usize>() <= MAX_STATE_ELEMENTS);
    }

    // A piece longer than MAX_PIECE_BYTES is never allowed (bounds the walk's recursion).
    #[test]
    fn grammar_long_piece_is_never_allowed() {
        let gr = g("root ::= [a]*");
        let st = GrammarState::new(gr);
        let vocab = vec![b"a".to_vec(), vec![b'a'; MAX_PIECE_BYTES + 1], vec![b'a'; 1 << 20]];
        let mut logits = vec![0.0f32; 3];
        st.apply(&vocab, &[], &mut logits).unwrap();
        assert_eq!(logits, vec![0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert!(!st.allows(&vocab[2]));
    }

    /// A class of `n` distinct code points none of which occurs in [`synthetic_vocab`].
    pub(crate) fn foreign_class(n: usize) -> String {
        (0..n).map(|i| char::from_u32(0x0400 + i as u32).unwrap()).collect()
    }

    // A character class was scanned for every candidate but never charged,
    // and its length had no limit. Two 64 KB classes took 9.4 s and 49 s per mask
    // on the Qwen2.5 vocabulary while charged about 1.3 M units. Now they are refused when
    // parsed, and even past the parser the charge would stop them: under 0.5 s either way.
    #[test]
    fn grammar_huge_class_is_bounded() {
        let vocab = synthetic_vocab(152_064);
        for text in [format!("root ::= [{}]+", "!".repeat(65_508)), format!("root ::= [^{}]+", "~".repeat(65_509))] {
            let t = std::time::Instant::now();
            match Grammar::parse(&text) {
                Err(e) => assert!(e.message.contains("class"), "{}", e.message),
                Ok(gr) => {
                    let st = GrammarState::new(Arc::new(gr));
                    let mut logits = vec![0.0f32; vocab.len()];
                    let _ = st.apply(&vocab, &[], &mut logits);
                }
            }
            println!("{} bytes of class: {:?}", text.len(), t.elapsed());
            assert!(t.elapsed().as_secs_f64() < 0.5, "{:?}", t.elapsed());
        }
    }

    // The widest class the parser allows, positive and negated, in a repetition:
    // the units charged must follow the time spent (at least one unit per 100 ns; the charged
    // walk runs at about 4.5 ns per unit), so the budget means what it says.
    #[test]
    fn grammar_class_scans_are_charged() {
        let vocab = synthetic_vocab(152_064);
        let class = foreign_class(MAX_CLASS_ELEMENTS);
        for text in [format!("root ::= [{class}]+"), format!("root ::= [^{class}]+")] {
            let st = GrammarState::new(g(&text));
            let mut logits = vec![0.0f32; vocab.len()];
            let t = std::time::Instant::now();
            let spent = st.apply_budgeted(&vocab, &[], &mut logits, usize::MAX).unwrap();
            let ns = t.elapsed().as_nanos() as f64;
            println!("class of {} elements, negated={}: {:.1} ms, {spent} units, {:.1} ns per unit", MAX_CLASS_ELEMENTS, text.contains("[^"), ns / 1e6, ns / spent as f64);
            assert!(ns <= spent as f64 * 100.0 + 5e6, "{:.1} ms for {spent} units", ns / 1e6);
        }
    }

    // A wall-clock bound per step holds whatever the accounting says (here the budget
    // is unlimited), for the mask and for a token check.
    #[test]
    fn grammar_step_time_limit_holds() {
        let vocab = synthetic_vocab(152_064);
        let class = foreign_class(MAX_CLASS_ELEMENTS);
        let mut st = GrammarState::new(g(&format!("root ::= [^{class}]+")));
        st.set_time_limit(Some(std::time::Duration::from_millis(20)));
        let mut logits = vec![0.0f32; vocab.len()];
        let t = std::time::Instant::now();
        let e = st.apply_budgeted(&vocab, &[], &mut logits, usize::MAX).unwrap_err();
        println!("mask stopped after {:?}: {}", t.elapsed(), e.message);
        assert!(e.message.contains("longer than"), "{}", e.message);
        assert!(t.elapsed().as_secs_f64() < 0.15, "{:?}", t.elapsed());
        // Without the limit the same mask runs to the end.
        st.set_time_limit(None);
        assert!(st.apply_budgeted(&vocab, &[], &mut logits, usize::MAX).is_ok());
    }

    // Classes past the cap are refused with a clear message; at the cap they parse.
    #[test]
    fn grammar_class_size_is_capped() {
        let at = foreign_class(MAX_CLASS_ELEMENTS);
        assert!(Grammar::parse(&format!("root ::= [{at}]")).is_ok());
        let over = foreign_class(MAX_CLASS_ELEMENTS + 1);
        let e = Grammar::parse(&format!("root ::= [^{over}]")).unwrap_err();
        assert!(e.message.contains("class"), "{}", e.message);
        // A range counts as two elements.
        let ranges: String = (0..MAX_CLASS_ELEMENTS / 2 + 1).map(|i| { let c = char::from_u32(0x0400 + 2 * i as u32).unwrap(); format!("{c}-{c}") }).collect();
        assert!(Grammar::parse(&format!("root ::= [{ranges}]")).is_err());
    }

    // The start state was built with no check of the state cap. This 58 KB
    // grammar (a chain of 1200 rules ending in 10 rules of 1000 alternatives) gave a start state
    // of 10 000 stacks and 12 020 000 elements (+175 MB per request) after 135-172 ms of parsing.
    #[test]
    fn rv_initial_state_respects_the_state_cap() {
        let mut t = String::from("root ::= r0+\n");
        for i in 0..1200 {
            t += &format!("r{i}::=r{} \"z\"\n", i + 1);
        }
        t += &format!("r1200 ::= {}\n", (0..10).map(|j| format!("f{j}")).collect::<Vec<_>>().join(" | "));
        for j in 0..10 {
            t += &format!("f{j}::={}\n", vec!["\"a\""; 1000].join("|"));
        }
        assert!(t.len() < 64 * 1024, "{}", t.len());
        let started = std::time::Instant::now();
        let r = Grammar::parse(&t);
        let took = started.elapsed();
        if let Ok(gr) = &r {
            let n: usize = gr.initial_stacks.iter().map(Vec::len).sum();
            assert!(n <= MAX_STATE_ELEMENTS && gr.initial_stacks.len() <= MAX_STACKS, "start state holds {n} elements, cap {MAX_STATE_ELEMENTS}");
        }
        assert!(took < std::time::Duration::from_millis(60), "parse took {took:?}");
        // A plain chain of the same depth with one alternative per rule still parses.
        let mut ok = String::from("root ::= r0+\n");
        for i in 0..300 {
            ok += &format!("r{i} ::= r{} \"z\"\n", i + 1);
        }
        ok += "r300 ::= \"a\"\n";
        assert!(Grammar::parse(&ok).is_ok());
    }

    // A pop of a rule reference copies the stack once per
    // alternative (up to 1024 copies of the whole stack) before any of them is charged; only the
    // later visits were. That is where a +28/+45 MB transient came from. Every copy is charged now.
    #[test]
    fn rv_stack_copies_of_an_expansion_are_charged() {
        let alts = 1000usize;
        let g = Grammar::parse(&format!("root ::= f\nf ::= {}\n", vec!["\"a\""; alts].join("|"))).unwrap();
        let rule_ref = g.rule_start[g.symbol_ids["root"] as usize] as usize;
        assert_eq!(g.elems[rule_ref].kind, Kind::RuleRef);
        let terminal = g.rule_start[g.symbol_ids["f"] as usize];
        let deep = 500usize;
        let mut stack = vec![terminal; deep];
        stack.push(rule_ref as u32);
        let budget = usize::MAX / 2;
        let work = Work::with(budget, None);
        let mut out = StackSet::default();
        g.advance_stack(stack, &mut out, &work).unwrap();
        let spent = budget - work.left.get();
        // Each alternative's stack is copied when it is pushed and hashed when it is visited.
        assert!(spent >= 2 * alts * deep, "charged {spent} units for {alts} copies and visits of {deep}-element stacks");
    }
}
