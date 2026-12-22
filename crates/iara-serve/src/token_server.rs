//! OpenAI-style HTTP server over the token scheduler: parallel slots with
//! continuous batching for Qwen-family models on [`QuantModel`](crate::QuantModel).
//!
//! Endpoints (llama.cpp `tools/server/server.cpp` names):
//!
//! | Route | What |
//! |---|---|
//! | `GET /health` | liveness |
//! | `GET /v1/models` | the one model |
//! | `GET /metrics` | Prometheus totals |
//! | `GET /slots` | slot states (counts only: no prompt text is exposed) |
//! | `POST /tokenize` | `{"content", "add_special", "with_pieces"}` → `{"tokens"}` |
//! | `POST /detokenize` | `{"tokens"}` → `{"content"}` |
//! | `POST /apply-template` | chat body → `{"prompt", "tokens"}`: the rendered text and the exact ids the model would get |
//! | `POST /v1/completions` | `prompt` text or token ids |
//! | `POST /v1/chat/completions` | `messages` through the model's chat template; `tools` |
//!
//! Request fields beyond OpenAI's, as llama.cpp: every sampler setting of the chain,
//! `grammar` (GBNF), `json_schema`, `response_format` (`json_object` /
//! `json_schema`), `n_probs`, `logprobs` / `top_logprobs`, `n_keep`, `cache_prompt`,
//! `context_shift`. Streaming is server-sent events; a client that goes away cancels
//! its request (streamed: on the next write; not streamed: checked every 100 ms).
//!
//! Security defaults (the IARA handbook): listens on 127.0.0.1; beyond loopback an
//! API key is required (compared in constant time); without a key only requests
//! addressed to localhost are served (DNS rebinding); pages of other web origins are
//! refused; head, body, token and time limits; no request names a file; prompts and
//! keys are never logged.

use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use iara_data::BpeTokenizer;

use crate::brasa_server::{int, read_request, sampling_settings_for, stop_strings, Limits, Request};
use crate::bytes_sched::FinishReason;
use crate::json::{quoted, Json};
use crate::sampler::SamplingParams;
use crate::token_sched::{offer, Constraint, MakeConstraint, SlotInfo, TokenEngine, TokenEvent, TokenFinish, TokenJob, TokenMetrics, TokenProbs, TokenScheduler};

/// Server-wide settings.
#[derive(Clone, Debug)]
pub struct TokenServeConfig {
    /// Address to listen on.
    pub host: String,
    /// Port.
    pub port: u16,
    /// Name the API reports for the model.
    pub model_name: String,
    /// Required `Authorization: Bearer` key, if any.
    pub api_key: Option<String>,
    /// Tokens a request may ask for at most.
    pub max_tokens_cap: usize,
    /// Tokens when the request does not say.
    pub max_tokens_default: usize,
    /// Seconds an answer may take.
    pub request_seconds: u64,
    /// Requests waiting for a slot.
    pub queue: usize,
    /// Open connections.
    pub max_connections: usize,
    /// Request limits.
    pub limits: Limits,
    /// Most tokens `/tokenize`, `/detokenize` and a prompt may hold.
    pub max_prompt_tokens: usize,
    /// Let a request reuse the prompt prefix a slot holds (`cache_prompt`). Off by default:
    /// which slot is picked and how many tokens were cached tell one client how much of
    /// another client's prompt it guessed.
    pub prompt_reuse: bool,
    /// Grammar work units a request starts with and may hold at most (one step's budget).
    pub grammar_step_units: usize,
    /// Grammar work units a request earns per sampled token.
    pub grammar_units_per_token: usize,
    /// Server-wide limits (answers in progress, grammar time per window) of the API key, or of
    /// the local machine when the server has no key.
    pub key_limits: crate::key_limits::KeyLimits,
    /// The same limits per client address (see [`crate::key_limits`]).
    pub peer_limits: crate::key_limits::KeyLimits,
    /// Answer `/slots` and `/metrics`. They show the length and timing of other clients' live
    /// requests, so `None` (the default) answers them only on a server listening on this machine;
    /// `Some(true)` / `Some(false)` decides for every server.
    pub stats_endpoints: Option<bool>,
}

impl Default for TokenServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            model_name: "iara".into(),
            api_key: None,
            max_tokens_cap: 8192,
            max_tokens_default: 512,
            request_seconds: 600,
            queue: 32,
            max_connections: 64,
            limits: Limits::default(),
            max_prompt_tokens: 1 << 17,
            prompt_reuse: false,
            grammar_step_units: crate::grammar::MAX_STEP_WORK,
            grammar_units_per_token: crate::grammar::REQUEST_WORK_PER_TOKEN,
            key_limits: crate::key_limits::KeyLimits::server(),
            peer_limits: crate::key_limits::KeyLimits::peer(),
            stats_endpoints: None,
        }
    }
}

/// What the HTTP threads need to know about the model.
pub struct ModelText {
    /// Tokenizer.
    pub tokenizer: BpeTokenizer,
    /// Bytes of every token.
    pub vocab: Arc<Vec<Vec<u8>>>,
    /// Bytes of every token as a grammar sees them: control tokens are empty (never matched).
    pub grammar_vocab: Arc<Vec<Vec<u8>>>,
    /// Text of the control tokens, which text written by a client must never produce.
    pub controls: Vec<String>,
    /// Control tokens (not shown in text).
    pub hidden: Arc<Vec<bool>>,
    /// End-of-generation tokens.
    pub eog: Vec<u32>,
    /// The model's chat template (Jinja text), when it has one this server can run.
    /// Kept as text: the parsed form is not shared between threads.
    pub template: Option<String>,
    /// Context size.
    pub n_ctx: usize,
}

impl ModelText {
    /// Tables of `tokenizer`; `eog` adds to the tokenizer's end token; `template`
    /// is the Jinja text from the model files, if any (refused templates fall back to ChatML).
    pub fn new(tokenizer: BpeTokenizer, eog: &[u32], template: Option<&str>, n_ctx: usize) -> Self {
        let vocab = tokenizer.vocab_bytes();
        let hidden: Vec<bool> = (0..vocab.len() as u32).map(|i| tokenizer.is_control(i)).collect();
        let grammar_vocab: Vec<Vec<u8>> =
            vocab.iter().zip(&hidden).map(|(v, &h)| if h { Vec::new() } else { v.clone() }).collect();
        let controls: Vec<String> = tokenizer
            .special_texts()
            .filter(|&(t, id)| tokenizer.is_control(id) && !t.is_empty())
            .map(|(t, _)| t.to_string())
            .collect();
        let mut e: Vec<u32> = eog.to_vec();
        e.extend(tokenizer.eos_id());
        for name in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"] {
            e.extend(tokenizer.special_token_id(name));
        }
        e.sort_unstable();
        e.dedup();
        let template = template.and_then(|t| match crate::chat_template::ChatTemplate::parse(t) {
            Ok(_) => Some(t.to_string()),
            Err(err) => {
                eprintln!("[iara-serve] the model's chat template is not supported ({err}); using ChatML");
                None
            }
        });
        Self { vocab: Arc::new(vocab), grammar_vocab: Arc::new(grammar_vocab), controls, hidden: Arc::new(hidden), eog: e, template, n_ctx, tokenizer }
    }
}

/// A request turned into scheduler input.
pub struct Parsed {
    /// Prompt tokens.
    pub prompt: Vec<u32>,
    /// Sampler settings.
    pub sampling: SamplingParams,
    /// Grammar text (GBNF), from `grammar`, `json_schema` or `response_format`.
    pub grammar: Option<String>,
    /// Stop strings.
    pub stops: Vec<String>,
    /// Tokens to sample at most.
    pub max_tokens: usize,
    /// Probabilities of this many alternatives per token.
    pub n_probs: usize,
    /// OpenAI `logprobs` shape requested (chat: true/false; completions: a count).
    pub logprobs: bool,
    /// llama.cpp `post_sampling_probs`: probabilities after the sampler chain and grammar.
    pub post_sampling_probs: bool,
    /// Tokens kept on a context shift.
    pub n_keep: usize,
    /// Shift the context when full.
    pub context_shift: bool,
    /// Reuse a slot's cached prefix.
    pub cache_prompt: bool,
    /// Answer as server-sent events.
    pub stream: bool,
    /// Send a usage chunk at the end of a stream.
    pub include_usage: bool,
    /// Tools were given (chat): parse tool calls out of the answer.
    pub tools: bool,
    /// Do not end at end-of-generation tokens (llama.cpp `ignore_eos`).
    pub ignore_eos: bool,
}

/// Refuse settings that would change the answer and are not supported.
fn refuse_unsupported(j: &Json) -> Result<(), String> {
    for refused in ["suffix", "echo", "best_of"] {
        if j.get(refused).is_some_and(|v| *v != Json::Bool(false) && *v != Json::Null) {
            return Err(format!("{refused} is not supported"));
        }
    }
    if int(j, "n")?.is_some_and(|n| n != 1) {
        return Err("n must be 1".into());
    }
    Ok(())
}

/// Most tool definitions and their total JSON size.
const MAX_TOOLS: usize = 64;
/// Most alternatives per token (`top_logprobs`, `n_probs`).
const MAX_PROBS: usize = 20;
/// Largest grammar or schema text.
const MAX_GRAMMAR: usize = 64 * 1024;

/// The grammar a request asks for, as GBNF text.
pub(crate) fn grammar_of(j: &Json) -> Result<Option<String>, String> {
    let mut out = None;
    if let Some(g) = j.get("grammar") {
        let g = g.as_str().ok_or("grammar must be a string")?;
        if !g.is_empty() {
            out = Some(g.to_string());
        }
    }
    let schema = match (j.get("json_schema"), j.get("response_format")) {
        (Some(s), _) => Some(s.clone()),
        (None, Some(rf)) => match rf.get("type").and_then(Json::as_str) {
            Some("text") | None => None,
            Some("json_object") => match rf.get("schema") {
                Some(s) => Some(s.clone()),
                None => { if out.is_some() { return Err("give grammar or response_format, not both".into()); } return Ok(Some(crate::json_schema::json_object_grammar().to_string())); }
            },
            Some("json_schema") => Some(rf.get("json_schema").and_then(|s| s.get("schema")).cloned().ok_or("response_format.json_schema.schema is missing")?),
            Some(other) => return Err(format!("response_format type '{other}' is not supported")),
        },
        _ => None,
    };
    if let Some(s) = schema {
        if out.is_some() {
            return Err("give grammar or a JSON schema, not both".into());
        }
        out = Some(crate::json_schema::json_schema_to_grammar(&s).map_err(|e| e.to_string())?);
    }
    if out.as_ref().is_some_and(|g| g.len() > MAX_GRAMMAR) {
        return Err(format!("the grammar is longer than {MAX_GRAMMAR} bytes"));
    }
    Ok(out)
}

/// Prompt of `/v1/completions`: a string, a list of token ids, or a list with one string.
fn completion_prompt(j: &Json, m: &ModelText) -> Result<Vec<u32>, String> {
    match j.get("prompt") {
        None => Err("prompt is required".into()),
        Some(Json::Str(s)) => Ok(m.tokenizer.encode(s)),
        Some(Json::List(l)) if l.len() == 1 && l[0].as_str().is_some() => Ok(m.tokenizer.encode(l[0].as_str().unwrap())),
        Some(Json::List(l)) => l.iter().map(|t| {
            t.as_i64().filter(|&t| t >= 0 && (t as usize) < m.vocab.len()).map(|t| t as u32).ok_or_else(|| "prompt token ids must be in the vocabulary".to_string())
        }).collect(),
        Some(_) => Err("prompt must be a string or a list of token ids".into()),
    }
}

/// Marks where client text would spell a control token. Written after the first character of
/// every control-token text found in a client string; the rendered prompt is cut there before
/// tokenising, so no control token can come from client text. A noncharacter: clients cannot
/// send it (it is removed from their strings first).
const BREAK: char = '\u{FDD0}';

/// `s` with [`BREAK`] removed, then put inside each control-token text.
fn guard_text(s: &str, controls: &[String]) -> String {
    let mut t: String = s.chars().filter(|&c| c != BREAK).collect();
    for c in controls {
        if t.contains(c.as_str()) {
            let first = c.chars().next().map_or(0, char::len_utf8);
            t = t.replace(c.as_str(), &format!("{}{BREAK}{}", &c[..first], &c[first..]));
        }
    }
    t
}

/// `j` with every string guarded (object keys included): [`BREAK`] removed, then put inside each control-token text.
fn guard_strings(j: &Json, controls: &[String]) -> Json {
    match j {
        Json::Str(s) => Json::Str(guard_text(s, controls)),
        Json::List(l) => Json::List(l.iter().map(|v| guard_strings(v, controls)).collect()),
        // Keys too: templates print whole objects (`tool | tojson`, `arguments | tojson`).
        Json::Object(m) => Json::Object(m.iter().map(|(k, v)| (guard_text(k, controls), guard_strings(v, controls))).collect()),
        other => other.clone(),
    }
}

/// Tokenises a rendered chat prompt: control tokens come only from the template's own text,
/// the pieces around [`BREAK`] are tokenised apart.
fn encode_rendered(tokenizer: &BpeTokenizer, text: &str) -> Vec<u32> {
    let mut ids = Vec::new();
    for part in text.split(BREAK) {
        ids.extend(tokenizer.encode(part));
    }
    ids
}

/// Settings of a completion (`chat` false) or chat request. Errors are safe to show.
pub fn parse_request(body: &[u8], chat: bool, cfg: &TokenServeConfig, m: &ModelText) -> Result<Parsed, String> {
    let text = std::str::from_utf8(body).map_err(|_| "the body is not UTF-8".to_string())?;
    let j = Json::parse(text)?;
    if !matches!(j, Json::Object(_)) {
        return Err("the body must be a JSON object".into());
    }
    refuse_unsupported(&j)?;
    let mut tools = false;
    let prompt = if chat {
        let messages = j.get("messages").ok_or("messages must be a list")?;
        let list = messages.as_list().ok_or("messages must be a list")?;
        if list.is_empty() || list.len() > 256 {
            return Err("messages must hold 1 to 256 entries".into());
        }
        let guarded_messages = guard_strings(messages, &m.controls);
        let messages = &guarded_messages;
        let guarded_tools = j.get("tools").filter(|t| **t != Json::Null).map(|t| guard_strings(t, &m.controls));
        let tool_defs = guarded_tools.as_ref();
        if let Some(t) = tool_defs {
            let l = t.as_list().ok_or("tools must be a list")?;
            if l.len() > MAX_TOOLS {
                return Err(format!("at most {MAX_TOOLS} tools"));
            }
            tools = !l.is_empty();
        }
        let mut extra: Vec<(&str, Json)> = Vec::new();
        if let Some(b) = j.get("enable_thinking").or_else(|| j.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking"))) {
            extra.push(("enable_thinking", Json::Bool(b.as_bool().ok_or("enable_thinking must be true or false")?)));
        }
        let text = match &m.template {
            Some(t) => crate::chat_template::ChatTemplate::parse(t)?.render(messages, tool_defs.filter(|_| tools), true, &extra)?,
            None => {
                if tools {
                    return Err("this model has no chat template that formats tools".into());
                }
                crate::chat_template::chatml(messages, true)
            }
        };
        encode_rendered(&m.tokenizer, &text)
    } else {
        completion_prompt(&j, m)?
    };
    if prompt.len() > cfg.max_prompt_tokens {
        return Err(format!("the prompt has more than {} tokens", cfg.max_prompt_tokens));
    }
    let max = ["max_tokens", "max_completion_tokens", "n_predict"].iter().map(|k| int(&j, k)).collect::<Result<Vec<_>, _>>()?
        .into_iter().flatten().next();
    let max_tokens = match max {
        None => cfg.max_tokens_default,
        Some(n) if n < 0 => cfg.max_tokens_cap,
        Some(n) => (n as usize).min(cfg.max_tokens_cap),
    };
    let stops = stop_strings(&j)?;
    let mut s = SamplingParams::default();
    let tok = &m.tokenizer;
    sampling_settings_for(&j, &mut s, m.vocab.len(), &|t: &str| tok.encode(t))?;
    let flag = |k: &str, d: bool| -> Result<bool, String> {
        j.get(k).map(|v| v.as_bool().ok_or(format!("{k} must be true or false"))).transpose().map(|v| v.unwrap_or(d))
    };
    // logprobs: chat = bool + top_logprobs; completions = a count (OpenAI legacy).
    let (logprobs, mut n_probs) = match j.get("logprobs") {
        None | Some(Json::Null) | Some(Json::Bool(false)) => (false, 0),
        Some(Json::Bool(true)) => (true, int(&j, "top_logprobs")?.unwrap_or(0).max(0) as usize),
        Some(v) => (true, v.as_i64().filter(|&n| n >= 0).ok_or("logprobs must be true/false or a count")? as usize),
    };
    if logprobs {
        n_probs = n_probs.max(1);
    }
    if let Some(n) = int(&j, "n_probs")? {
        n_probs = n_probs.max(n.max(0) as usize);
    }
    if n_probs > MAX_PROBS {
        return Err(format!("at most {MAX_PROBS} alternatives per token"));
    }
    let n_keep = match int(&j, "n_keep")? {
        None => 0,
        Some(-1) => prompt.len(),
        Some(n) if n >= 0 => n as usize,
        Some(_) => return Err("n_keep must be -1 or more".into()),
    };
    Ok(Parsed {
        prompt,
        sampling: s,
        grammar: grammar_of(&j)?,
        stops,
        max_tokens,
        n_probs,
        logprobs,
        post_sampling_probs: flag("post_sampling_probs", false)?,
        n_keep,
        context_shift: flag("context_shift", true)?,
        cache_prompt: cfg.prompt_reuse && flag("cache_prompt", true)?,
        stream: flag("stream", false)?,
        include_usage: j.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Json::as_bool).unwrap_or(false),
        tools,
        ignore_eos: flag("ignore_eos", false)?,
    })
}

/// What one request's grammar may spend.
#[derive(Clone)]
pub struct GrammarBudget {
    /// Units the request starts with and may hold at most (the per-step stop).
    pub step_units: usize,
    /// Units earned per sampled token.
    pub units_per_token: usize,
    /// Wall-clock limit of the grammar work of one token (check, mask and accept together),
    /// whatever the accounting says.
    pub step_time: Option<Duration>,
    /// The identities' ledgers (server-wide, per address): the wall time of every grammar call is
    /// charged to each, and a call starts only while each has time left in its window.
    pub ledgers: Vec<(Arc<crate::key_limits::KeyLedger>, String)>,
    /// Clock of the ledger charges (the system clock outside tests).
    pub clock: crate::key_limits::Clock,
}

impl Default for GrammarBudget {
    fn default() -> Self {
        Self {
            step_units: crate::grammar::MAX_STEP_WORK,
            units_per_token: crate::grammar::REQUEST_WORK_PER_TOKEN,
            step_time: Some(crate::grammar::MAX_STEP_TIME),
            ledgers: Vec::new(),
            clock: crate::key_limits::system_clock(),
        }
    }
}

/// A grammar over this model's vocabulary, as a scheduler constraint.
///
/// Per request: the grammar starts with `step_units` (default
/// [`MAX_STEP_WORK`](crate::grammar::MAX_STEP_WORK)) work units, earns `units_per_token` (default
/// [`REQUEST_WORK_PER_TOKEN`](crate::grammar::REQUEST_WORK_PER_TOKEN)) per sampled token and never
/// holds more than `step_units`; checks, masks and accepted tokens spend from it. The grammar work
/// of one token (check, mask and accept together) also stops after
/// [`MAX_STEP_TIME`](crate::grammar::MAX_STEP_TIME). Going over either ends the request with a
/// [`GRAMMAR_LIMIT`](crate::key_limits::GRAMMAR_LIMIT) error (HTTP 422).
///
/// Per identity (see [`crate::key_limits`]): the measured wall time of every grammar call is
/// charged to each ledger; once one has no time left in its window the request ends with a
/// [`KEY_LIMIT`](crate::key_limits::KEY_LIMIT) error (HTTP 429), at most one call late.
struct GrammarConstraint {
    state: crate::grammar::GrammarState,
    vocab: Arc<Vec<Vec<u8>>>,
    eog: Vec<u32>,
    credit: std::cell::Cell<usize>,
    budget: GrammarBudget,
    failure: Option<String>,
    /// When the grammar work of the current token began (its first call after the last accept).
    token_start: std::cell::Cell<Option<Instant>>,
}

impl GrammarConstraint {
    /// The token's piece when the grammar may ever take it (as `GrammarState::apply` decides).
    fn piece(&self, token: u32) -> Option<&[u8]> {
        self.vocab.get(token as usize).map(Vec::as_slice).filter(|p| !p.is_empty() && p[0] != 0)
    }

    /// `Err` (a key-limit message) when an identity has no grammar time left.
    fn ledgers_open(&self) -> Result<(), String> {
        match self.budget.ledgers.iter().find(|(l, who)| l.grammar_left(who).is_zero()) {
            Some((l, _)) => Err(l.over()),
            None => Ok(()),
        }
    }

    /// Deadline of the current token's grammar work, also handed to the state.
    fn deadline(&self) -> Option<Instant> {
        let limit = self.budget.step_time?;
        let start = *self.token_start.get().get_or_insert_with(Instant::now);
        self.token_start.set(Some(start));
        Some(start + limit)
    }

    /// Before a call: the identities have time left, the token has time left; sets the deadline.
    fn begin(&self) -> Result<(), String> {
        self.ledgers_open()?;
        let deadline = self.deadline();
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(self.time_error());
        }
        self.state.set_deadline(deadline);
        Ok(())
    }

    fn late(&self) -> bool {
        self.budget.step_time.is_some() && self.token_start.get().is_some_and(|s| s.elapsed() >= self.budget.step_time.unwrap_or_default())
    }

    /// Charge `time` (measured with the budget's clock) to every identity.
    fn charge_time(&self, time: Duration) {
        for (l, who) in &self.budget.ledgers {
            l.spend(who, time);
        }
    }

    fn spend_units(&self, units: usize) {
        self.credit.set(self.credit.get().saturating_sub(units));
    }

    fn time_error(&self) -> String {
        format!("{}the grammar work of one token took longer than {} ms", crate::key_limits::GRAMMAR_LIMIT, self.budget.step_time.unwrap_or_default().as_millis())
    }

    fn budget_error(&self, what: &str) -> String {
        format!("{}{what} (this request's grammar budget)", crate::key_limits::GRAMMAR_LIMIT)
    }
}

impl Constraint for GrammarConstraint {
    fn apply(&self, logits: &mut [f32]) -> Result<(), String> {
        self.begin()?;
        let budget = self.credit.get();
        let t0 = (self.budget.clock)();
        let r = self.state.apply_budgeted(&self.vocab, &self.eog, logits, budget);
        self.charge_time((self.budget.clock)().saturating_duration_since(t0));
        match r {
            Ok(spent) => {
                self.spend_units(spent);
                Ok(())
            }
            Err(e) => {
                self.credit.set(0);
                Err(if self.late() { self.time_error() } else { self.budget_error(&e.to_string()) })
            }
        }
    }
    fn allows(&self, token: u32) -> Result<bool, String> {
        if self.eog.contains(&token) {
            return Ok(self.state.is_complete());
        }
        let Some(piece) = self.piece(token) else { return Ok(false) };
        self.begin()?;
        let budget = self.credit.get();
        let t0 = (self.budget.clock)();
        let (ok, spent) = self.state.allows_spending(piece, budget);
        self.charge_time((self.budget.clock)().saturating_duration_since(t0));
        self.spend_units(spent);
        if !ok && self.late() {
            return Err(self.time_error());
        }
        if !ok && spent >= budget {
            return Err(self.budget_error("checking the sampled token ran out of work"));
        }
        Ok(ok)
    }
    fn accept(&mut self, token: u32) -> bool {
        let credit = (self.credit.get() + self.budget.units_per_token).min(self.budget.step_units);
        self.credit.set(credit);
        let ok = if self.eog.contains(&token) {
            self.state.is_complete()
        } else if let Some(piece) = Arc::clone(&self.vocab).get(token as usize) {
            match self.begin() {
                Err(e) => {
                    self.failure = Some(e);
                    false
                }
                Ok(()) => {
                    let t0 = (self.budget.clock)();
                    let (ok, spent) = self.state.accept_bytes_spending(piece, credit);
                    self.charge_time((self.budget.clock)().saturating_duration_since(t0));
                    self.spend_units(spent);
                    if !ok && self.late() {
                        self.failure = Some(self.time_error());
                    } else if !ok && spent >= credit {
                        self.failure = Some(self.budget_error("accepting the token ran out of work"));
                    }
                    ok
                }
            }
        } else {
            false
        };
        // The next token's grammar work starts with its own time.
        self.token_start.set(None);
        self.state.set_deadline(None);
        ok
    }
    fn complete(&self) -> bool {
        self.state.is_complete()
    }
    fn failure(&self) -> Option<String> {
        self.failure.clone()
    }
}

/// Check `gbnf` now (so a bad grammar is a 400) and return the factory the engine
/// thread runs, with what the request may spend.
pub fn grammar_constraint(gbnf: &str, vocab: Arc<Vec<Vec<u8>>>, eog: Vec<u32>, budget: GrammarBudget) -> Result<MakeConstraint, String> {
    let g = Arc::new(crate::grammar::Grammar::parse(gbnf).map_err(|e| e.to_string())?);
    Ok(Box::new(move || {
        let mut state = crate::grammar::GrammarState::new(g);
        state.set_time_limit(budget.step_time);
        let credit = std::cell::Cell::new(budget.step_units);
        Ok(Box::new(GrammarConstraint { state, vocab, eog, credit, budget, failure: None, token_start: std::cell::Cell::new(None) }) as Box<dyn Constraint>)
    }))
}

// ── Answers ─────────────────────────────────────────────────────────────────

fn reason(code: u16) -> &'static str {
    match code {
        200 => "OK", 400 => "Bad Request", 401 => "Unauthorized", 403 => "Forbidden", 404 => "Not Found",
        405 => "Method Not Allowed", 408 => "Request Timeout", 413 => "Payload Too Large", 422 => "Unprocessable Content", 429 => "Too Many Requests",
        431 => "Request Header Fields Too Large", 500 => "Internal Server Error", 501 => "Not Implemented", _ => "Service Unavailable",
    }
}

fn respond(s: &mut impl Write, code: u16, kind: &str, body: &str) {
    let head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n{}\r\n",
        reason(code), body.len(), if code == 429 { "Retry-After: 2\r\n" } else { "" },
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body.as_bytes());
    let _ = s.flush();
}

/// The answer to a request a limit ended (see [`crate::key_limits::limit_status`]): a 4xx with
/// the error type and the text generated before it ended.
fn limit_error(s: &mut impl Write, code: u16, kind: &str, message: &str, partial: &str) {
    respond(s, code, "application/json", &format!(r#"{{"error":{{"message":{},"type":"{kind}","code":{code},"partial_text":{}}}}}"#, quoted(message), quoted(partial)));
}

fn error(s: &mut impl Write, code: u16, message: &str) {
    let kind = if code >= 500 { "server_error" } else { crate::key_limits::limit_status(message).map_or("invalid_request_error", |(_, k)| k) };
    respond(s, code, "application/json", &format!(r#"{{"error":{{"message":{},"type":"{kind}","code":{code}}}}}"#, quoted(message)));
}

fn usage(f: &TokenFinish) -> String {
    format!(
        r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
        f.prompt_tokens, f.completion_tokens, f.prompt_tokens + f.completion_tokens, f.cached_tokens
    )
}

/// Bytes as a JSON list of numbers.
fn byte_list(b: &[u8]) -> String {
    let mut s = String::from("[");
    for (i, x) in b.iter().enumerate() {
        if i > 0 { s.push(','); }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
}

/// Logprobs of tokens in the OpenAI chat shape (`content` entries).
pub fn chat_logprobs(probs: &[TokenProbs], vocab: &[Vec<u8>]) -> String {
    let mut out = String::from("[");
    for (i, p) in probs.iter().enumerate() {
        if i > 0 { out.push(','); }
        let b = vocab.get(p.id as usize).map_or(&[][..], Vec::as_slice);
        out.push_str(&format!(r#"{{"token":{},"logprob":{},"bytes":{},"top_logprobs":["#, quoted(&String::from_utf8_lossy(b)), num(p.logprob), byte_list(b)));
        for (k, (id, lp)) in p.top.iter().enumerate() {
            if k > 0 { out.push(','); }
            let b = vocab.get(*id as usize).map_or(&[][..], Vec::as_slice);
            out.push_str(&format!(r#"{{"token":{},"logprob":{},"bytes":{}}}"#, quoted(&String::from_utf8_lossy(b)), num(*lp), byte_list(b)));
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

/// A float as JSON (`-inf` becomes a very small number: JSON has no infinity).
fn num(x: f32) -> String {
    if x.is_finite() { format!("{x}") } else { "-9999.0".into() }
}

/// Logprobs in the legacy completions shape.
pub fn completion_logprobs(probs: &[TokenProbs], vocab: &[Vec<u8>]) -> String {
    let text = |id: u32| quoted(&String::from_utf8_lossy(vocab.get(id as usize).map_or(&[][..], Vec::as_slice)));
    let tokens: Vec<String> = probs.iter().map(|p| text(p.id)).collect();
    let lps: Vec<String> = probs.iter().map(|p| num(p.logprob)).collect();
    let tops: Vec<String> = probs.iter().map(|p| {
        let e: Vec<String> = p.top.iter().map(|(id, lp)| format!("{}:{}", text(*id), num(*lp))).collect();
        format!("{{{}}}", e.join(","))
    }).collect();
    format!(r#"{{"tokens":[{}],"token_logprobs":[{}],"top_logprobs":[{}]}}"#, tokens.join(","), lps.join(","), tops.join(","))
}

/// The assistant message of a finished chat answer: content, reasoning, tool calls.
/// Returns `(message JSON, finish_reason override)`.
pub fn chat_message(text: &str, tools: bool) -> (String, Option<&'static str>) {
    let (reasoning, rest) = crate::chat_template::split_reasoning(text);
    let mut msg = String::from(r#"{"role":"assistant""#);
    let mut fin = None;
    let content = if tools {
        let (content, calls) = crate::chat_template::parse_qwen_tool_calls(&rest);
        if !calls.is_empty() {
            let list: Vec<String> = calls.iter().enumerate().map(|(i, (name, args))| {
                format!(r#"{{"id":"call_{i}","type":"function","function":{{"name":{},"arguments":{}}}}}"#, quoted(name), quoted(args))
            }).collect();
            msg.push_str(&format!(r#","tool_calls":[{}]"#, list.join(",")));
            fin = Some("tool_calls");
        }
        content
    } else {
        rest
    };
    let content = content.trim_matches('\n');
    if fin.is_some() && content.is_empty() {
        msg.push_str(r#","content":null"#);
    } else {
        msg.push_str(&format!(r#","content":{}"#, quoted(content)));
    }
    if let Some(r) = reasoning {
        msg.push_str(&format!(r#","reasoning_content":{}"#, quoted(r.trim())));
    }
    msg.push('}');
    (msg, fin)
}

/// `/slots` body.
pub fn slots_json(slots: &[SlotInfo]) -> String {
    let l: Vec<String> = slots.iter().map(|s| format!(
        r#"{{"id":{},"is_processing":{},"n_cached":{},"n_prompt_tokens":{},"n_decoded":{}}}"#,
        s.id, s.busy, s.n_cached, s.n_prompt, s.n_decoded)).collect();
    format!("[{}]", l.join(","))
}

/// Prometheus text of the totals.
pub fn metrics_text(m: &TokenMetrics, slots: &[SlotInfo]) -> String {
    let mut o = String::new();
    let mut put = |name: &str, kind: &str, v: f64| o.push_str(&format!("# TYPE iara_{name} {kind}\niara_{name} {v}\n"));
    put("requests_total", "counter", m.requests as f64);
    put("request_errors_total", "counter", m.errors as f64);
    put("requests_cancelled_total", "counter", m.cancelled as f64);
    put("prompt_tokens_total", "counter", m.prompt_tokens as f64);
    put("prompt_tokens_cached_total", "counter", m.cached_tokens as f64);
    put("tokens_predicted_total", "counter", m.predicted_tokens as f64);
    put("prompt_seconds_total", "counter", m.prompt_seconds);
    put("tokens_predicted_seconds_total", "counter", m.generation_seconds);
    put("n_decode_total", "counter", m.steps as f64);
    put("context_shifts_total", "counter", m.shifts as f64);
    // Engine-thread phases (wall clock): where a step's time goes with many clients.
    put("admit_seconds_total", "counter", m.admit_seconds);
    put("sample_seconds_total", "counter", m.sample_seconds);
    put("step_seconds_total", "counter", m.step_seconds);
    put("tick_seconds_total", "counter", m.tick_seconds);
    for &(name, v) in &m.engine_phases {
        put(&format!("engine_{name}_total"), "counter", v);
    }
    put("grammar_deferrals_total", "counter", m.grammar_deferrals as f64);
    put("engine_fault", "gauge", if m.engine_fault { 1.0 } else { 0.0 });
    put("n_busy_slots_per_decode", "gauge", if m.steps > 0 { m.busy_slot_steps as f64 / m.steps as f64 } else { 0.0 });
    put("requests_processing", "gauge", slots.iter().filter(|s| s.busy).count() as f64);
    put("slots", "gauge", slots.len() as f64);
    o
}

// ── Server ──────────────────────────────────────────────────────────────────

struct Shared {
    keys: Arc<crate::key_limits::KeyLedger>,
    peers: Arc<crate::key_limits::KeyLedger>,
    /// `/slots` and `/metrics` are answered.
    stats_endpoints: bool,
    cfg: TokenServeConfig,
    text: ModelText,
    jobs: SyncSender<TokenJob>,
    stats: Arc<Mutex<(TokenMetrics, Vec<SlotInfo>)>>,
    connections: AtomicUsize,
}

fn admit_client(req: &Request, cfg: &TokenServeConfig) -> Result<(), (u16, &'static str)> {
    match &cfg.api_key {
        Some(key) => {
            let got = req.header("authorization").and_then(|v| v.strip_prefix("Bearer ")).unwrap_or("");
            if !crate::brasa_server::same_key(got.as_bytes(), key.as_bytes()) {
                return Err((401, "a valid API key is required"));
            }
        }
        None => {
            if !req.header("host").is_some_and(crate::brasa_server::local_host) {
                return Err((403, "this server answers requests for localhost only"));
            }
        }
    }
    if req.header("origin").is_some() || req.header("sec-fetch-site").is_some_and(|s| s != "same-origin" && s != "none") {
        return Err((403, "requests from web pages are not accepted"));
    }
    Ok(())
}

/// `/tokenize` body → answer body.
pub fn tokenize(body: &[u8], m: &ModelText, cfg: &TokenServeConfig) -> Result<String, String> {
    let j = Json::parse(std::str::from_utf8(body).map_err(|_| "the body is not UTF-8")?)?;
    let content = j.get("content").and_then(Json::as_str).ok_or("content must be a string")?;
    let add_special = j.get("add_special").and_then(Json::as_bool).unwrap_or(false);
    let pieces = j.get("with_pieces").and_then(Json::as_bool).unwrap_or(false);
    let mut ids = Vec::new();
    if add_special {
        ids.extend(m.tokenizer.leading_bos());
    }
    ids.extend(m.tokenizer.encode(content));
    if ids.len() > cfg.max_prompt_tokens {
        return Err("too many tokens".into());
    }
    let list: Vec<String> = ids.iter().map(|&id| {
        if pieces {
            let b = &m.vocab[id as usize];
            match std::str::from_utf8(b) {
                Ok(s) => format!(r#"{{"id":{id},"piece":{}}}"#, quoted(s)),
                Err(_) => format!(r#"{{"id":{id},"piece":{}}}"#, byte_list(b)),
            }
        } else {
            id.to_string()
        }
    }).collect();
    Ok(format!(r#"{{"tokens":[{}]}}"#, list.join(",")))
}

/// `/detokenize` body → answer body.
pub fn detokenize(body: &[u8], m: &ModelText, cfg: &TokenServeConfig) -> Result<String, String> {
    let j = Json::parse(std::str::from_utf8(body).map_err(|_| "the body is not UTF-8")?)?;
    let l = j.get("tokens").and_then(Json::as_list).ok_or("tokens must be a list")?;
    if l.len() > cfg.max_prompt_tokens {
        return Err("too many tokens".into());
    }
    let mut bytes = Vec::new();
    for t in l {
        let id = t.as_i64().filter(|&t| t >= 0 && (t as usize) < m.vocab.len()).ok_or("token ids must be in the vocabulary")?;
        bytes.extend_from_slice(&m.vocab[id as usize]);
    }
    Ok(format!(r#"{{"content":{}}}"#, quoted(&String::from_utf8_lossy(&bytes))))
}

/// `/apply-template` body (a chat request) → `{"prompt", "tokens"}`: the text the chat
/// template rendered (guard marks removed) and the token ids the model would be given.
pub fn apply_template(body: &[u8], m: &ModelText, cfg: &TokenServeConfig) -> Result<String, String> {
    let p = parse_request(body, true, cfg, m)?;
    let ids: Vec<String> = p.prompt.iter().map(u32::to_string).collect();
    Ok(format!(r#"{{"prompt":{},"tokens":[{}]}}"#, quoted(&m.tokenizer.decode(&p.prompt)), ids.join(",")))
}

/// True when the peer has closed the connection (a read would return end of file).
fn peer_closed(tcp: &TcpStream) -> bool {
    let mut b = [0u8; 1];
    let _ = tcp.set_nonblocking(true);
    let closed = matches!(tcp.peek(&mut b), Ok(0));
    let _ = tcp.set_nonblocking(false);
    closed
}

/// The ledgers a request is counted in: server-wide (by how it was admitted) and per address.
fn request_ledgers(sh: &Shared, tcp: &TcpStream) -> Vec<(Arc<crate::key_limits::KeyLedger>, String)> {
    let mut l = vec![(sh.keys.clone(), crate::key_limits::identity(sh.cfg.api_key.is_some()).to_string())];
    if let Some(who) = tcp.peer_addr().ok().and_then(|p| crate::key_limits::remote_identity(p.ip())) {
        l.push((sh.peers.clone(), who));
    }
    l
}

fn client(mut tcp: TcpStream, sh: &Shared) {
    let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = tcp.set_write_timeout(Some(Duration::from_secs(30)));
    let deadline = Instant::now() + sh.cfg.limits.read_time;
    let req = match read_request(&mut tcp, &sh.cfg.limits, deadline) {
        Ok(r) => r,
        Err((code, m)) => return error(&mut tcp, code, m),
    };
    if let Err((code, m)) = admit_client(&req, &sh.cfg) {
        return error(&mut tcp, code, m);
    }
    // Identity from how the request was admitted and where it came from, never from its body.
    let ledgers = request_ledgers(sh, &tcp);
    // Held until the request ends: for a generation, until the engine ends the job (it moves into
    // the job), not when this thread returns.
    let mut in_progress = if req.method == "POST" {
        match crate::key_limits::enter_all(&ledgers) {
            Ok(g) => g,
            Err(m) => return error(&mut tcp, 429, &m),
        }
    } else {
        Vec::new()
    };
    let json = "application/json";
    let fault = sh.stats.lock().map(|g| g.0.engine_fault).unwrap_or(true);
    let chat = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") if fault => return error(&mut tcp, 503, crate::token_sched::ENGINE_FAULT),
        ("GET", "/health") => return respond(&mut tcp, 200, json, r#"{"status":"ok"}"#),
        ("GET", "/metrics" | "/slots") if !sh.stats_endpoints => return error(&mut tcp, 404, "not found"),
        ("GET", "/v1/models") => {
            let body = format!(r#"{{"object":"list","data":[{{"id":{},"object":"model","owned_by":"iara","meta":{{"n_ctx":{},"n_vocab":{}}}}}]}}"#,
                quoted(&sh.cfg.model_name), sh.text.n_ctx, sh.text.vocab.len());
            return respond(&mut tcp, 200, json, &body);
        }
        ("GET", "/metrics") => {
            let (m, s) = sh.stats.lock().map(|g| g.clone()).unwrap_or_default();
            return respond(&mut tcp, 200, "text/plain; version=0.0.4", &metrics_text(&m, &s));
        }
        ("GET", "/slots") => {
            let (_, s) = sh.stats.lock().map(|g| g.clone()).unwrap_or_default();
            return respond(&mut tcp, 200, json, &slots_json(&s));
        }
        ("POST", "/tokenize") => return match tokenize(&req.body, &sh.text, &sh.cfg) {
            Ok(b) => respond(&mut tcp, 200, json, &b),
            Err(e) => error(&mut tcp, 400, &e),
        },
        ("POST", "/detokenize") => return match detokenize(&req.body, &sh.text, &sh.cfg) {
            Ok(b) => respond(&mut tcp, 200, json, &b),
            Err(e) => error(&mut tcp, 400, &e),
        },
        ("POST", "/apply-template") => return match apply_template(&req.body, &sh.text, &sh.cfg) {
            Ok(b) => respond(&mut tcp, 200, json, &b),
            Err(e) => error(&mut tcp, 400, &e),
        },
        ("POST", "/v1/completions" | "/completion") => false,
        ("POST", "/v1/chat/completions" | "/chat/completions") => true,
        (_, "/health" | "/v1/models" | "/metrics" | "/slots" | "/tokenize" | "/detokenize" | "/apply-template" | "/v1/completions" | "/v1/chat/completions") => {
            return error(&mut tcp, 405, "method not allowed")
        }
        _ => return error(&mut tcp, 404, "not found"),
    };
    if fault {
        return error(&mut tcp, 503, crate::token_sched::ENGINE_FAULT);
    }
    let p = match parse_request(&req.body, chat, &sh.cfg, &sh.text) {
        Ok(p) => p,
        Err(m) => return error(&mut tcp, 400, &m),
    };
    if p.prompt.len() >= sh.text.n_ctx {
        return error(&mut tcp, 400, &format!("the prompt has {} tokens, the context holds {}", p.prompt.len(), sh.text.n_ctx));
    }
    let constraint = match &p.grammar {
        None => None,
        Some(g) => match grammar_constraint(g, sh.text.grammar_vocab.clone(), sh.text.eog.clone(), GrammarBudget {
            step_units: sh.cfg.grammar_step_units,
            units_per_token: sh.cfg.grammar_units_per_token,
            ledgers: ledgers.clone(),
            ..GrammarBudget::default()
        }) {
            Ok(c) => Some(c),
            Err(e) => return error(&mut tcp, 400, &format!("grammar: {e}")),
        },
    };
    let (tx, rx) = channel();
    let job = TokenJob {
        prompt: p.prompt, sampling: p.sampling, constraint, stops: p.stops, eog: if p.ignore_eos { Vec::new() } else { sh.text.eog.clone() }, max_tokens: p.max_tokens,
        n_probs: p.n_probs, post_sampling_probs: p.post_sampling_probs, n_keep: p.n_keep, context_shift: p.context_shift, cache_prompt: p.cache_prompt,
        deadline: Instant::now() + Duration::from_secs(sh.cfg.request_seconds), events: tx,
        guards: std::mem::take(&mut in_progress),
    };
    if let Err(m) = offer(&sh.jobs, job) {
        let code = if m.starts_with("busy") { 429 } else { 503 };
        return error(&mut tcp, code, m);
    }
    let (id, object) = if chat { ("chatcmpl-iara", "chat.completion") } else { ("cmpl-iara", "text_completion") };
    let model = quoted(&sh.cfg.model_name);
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let vocab = &sh.text.vocab;
    if p.stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n";
        if tcp.write_all(head.as_bytes()).is_err() {
            return;
        }
        let mut first = true;
        // As for answers sent whole: a client that left is noticed within ~100 ms even when no
        // token is written (prefill, empty pieces, a slow step), not only at a failed write.
        let mut checked = Instant::now();
        loop {
            if checked.elapsed() >= Duration::from_millis(100) {
                checked = Instant::now();
                if peer_closed(&tcp) {
                    return; // drops rx: the scheduler cancels the request
                }
            }
            let ev = match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(ev) => ev,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            };
            let out = match ev {
                TokenEvent::Text(t, probs) => {
                    if t.is_empty() && probs.is_empty() { continue; }
                    let lp = if p.n_probs > 0 {
                        if chat { format!(r#","logprobs":{{"content":{}}}"#, chat_logprobs(&probs, vocab)) } else { format!(r#","logprobs":{}"#, completion_logprobs(&probs, vocab)) }
                    } else if chat { String::new() } else { r#","logprobs":null"#.into() };
                    let c = if chat {
                        let role = if first { r#""role":"assistant","# } else { "" };
                        format!(r#"data: {{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":{model},"choices":[{{"index":0,"delta":{{{role}"content":{}}}{lp},"finish_reason":null}}]}}"#, quoted(&t))
                    } else {
                        format!(r#"data: {{"id":"{id}","object":"text_completion","created":{created},"model":{model},"choices":[{{"index":0,"text":{}{lp},"finish_reason":null}}]}}"#, quoted(&t))
                    };
                    first = false;
                    c + "\n\n"
                }
                TokenEvent::Done(f) => {
                    if let FinishReason::Error(m) = &f.reason {
                        let (code, kind) = crate::key_limits::limit_status(m).unwrap_or((500, "server_error"));
                        let e = format!("data: {{\"error\":{{\"message\":{},\"type\":\"{kind}\",\"code\":{code}}}}}\n\n", quoted(m));
                        let _ = tcp.write_all(e.as_bytes());
                        let _ = tcp.write_all(b"data: [DONE]\n\n");
                        return;
                    }
                    let fin = quoted(f.reason.api_name());
                    let mut out = if chat {
                        format!(r#"data: {{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":{model},"choices":[{{"index":0,"delta":{{}},"finish_reason":{fin}}}]}}"#)
                    } else {
                        format!(r#"data: {{"id":"{id}","object":"text_completion","created":{created},"model":{model},"choices":[{{"index":0,"text":"","finish_reason":{fin}}}]}}"#)
                    } + "\n\n";
                    if p.include_usage {
                        out += &format!("data: {{\"id\":\"{id}\",\"object\":\"{object}\",\"created\":{created},\"model\":{model},\"choices\":[],\"usage\":{}}}\n\n", usage(&f));
                    }
                    out + "data: [DONE]\n\n"
                }
            };
            // A client that stopped reading is dropped: the scheduler sees the closed channel.
            if tcp.write_all(out.as_bytes()).and_then(|_| tcp.flush()).is_err() {
                return;
            }
        }
        return;
    }
    let mut text = String::new();
    let mut probs: Vec<TokenProbs> = Vec::new();
    // The peer is checked every 100 ms even while tokens keep arriving.
    let mut checked = Instant::now();
    loop {
        if checked.elapsed() >= Duration::from_millis(100) {
            checked = Instant::now();
            if peer_closed(&tcp) {
                return; // drops rx: the scheduler cancels the request
            }
        }
        let ev = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(ev) => ev,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return error(&mut tcp, 503, "the model stopped"),
        };
        match ev {
            TokenEvent::Text(t, p) => { text.push_str(&t); probs.extend(p); }
            TokenEvent::Done(f) => {
                if let FinishReason::Error(m) = &f.reason {
                    // A limit the client went over is its error (4xx), with the text so far.
                    return match crate::key_limits::limit_status(m) {
                        Some((code, kind)) => limit_error(&mut tcp, code, kind, m, &text),
                        None => error(&mut tcp, 500, m),
                    };
                }
                let choice = if chat {
                    let (msg, fin) = chat_message(&text, p.tools);
                    let lp = if p.n_probs > 0 { format!(r#"{{"content":{}}}"#, chat_logprobs(&probs, vocab)) } else { "null".into() };
                    format!(r#"{{"index":0,"message":{msg},"logprobs":{lp},"finish_reason":"{}"}}"#, fin.unwrap_or(f.reason.api_name()))
                } else {
                    let lp = if p.n_probs > 0 { completion_logprobs(&probs, vocab) } else { "null".into() };
                    format!(r#"{{"index":0,"text":{},"logprobs":{lp},"finish_reason":"{}"}}"#, quoted(&text), f.reason.api_name())
                };
                let body = format!(r#"{{"id":"{id}","object":"{object}","created":{created},"model":{model},"choices":[{choice}],"usage":{}}}"#, usage(&f));
                return respond(&mut tcp, 200, json, &body);
            }
        }
    }
}

/// Serve the engine built by `make_engine` on its own thread until the process ends.
pub fn serve_tokens<E, F>(cfg: TokenServeConfig, text: ModelText, make_engine: F) -> Result<(), String>
where
    E: TokenEngine + 'static,
    F: FnOnce() -> Result<E, String> + Send + 'static,
{
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port)).map_err(|e| format!("cannot listen on {}:{}: {e}", cfg.host, cfg.port))?;
    serve_token_listener(listener, cfg, text, make_engine)
}

/// [`serve_tokens`] on a socket that is already listening.
pub fn serve_token_listener<E, F>(listener: TcpListener, cfg: TokenServeConfig, text: ModelText, make_engine: F) -> Result<(), String>
where
    E: TokenEngine + 'static,
    F: FnOnce() -> Result<E, String> + Send + 'static,
{
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    if !addr.ip().is_loopback() && cfg.api_key.is_none() {
        return Err("listening beyond this machine needs an API key".into());
    }
    let (jobs_tx, jobs_rx) = sync_channel::<TokenJob>(cfg.queue);
    let (ready_tx, ready_rx) = channel::<Result<usize, String>>();
    let stats = Arc::new(Mutex::new((TokenMetrics::default(), Vec::new())));
    let st = stats.clone();
    let (vocab, hidden) = (text.vocab.clone(), text.hidden.clone());
    std::thread::Builder::new().name("iara-engine".into()).spawn(move || {
        let engine = match make_engine() {
            Ok(e) => e,
            Err(e) => { let _ = ready_tx.send(Err(e)); return; }
        };
        if vocab.len() > engine.n_vocab() {
            let _ = ready_tx.send(Err(format!("the tokenizer has {} tokens, the model only {} rows", vocab.len(), engine.n_vocab())));
            return;
        }
        let _ = ready_tx.send(Ok(engine.slots()));
        let mut sched = TokenScheduler::new(engine, vocab, hidden);
        let mut last = Instant::now();
        sched.run(&jobs_rx, |m, slots| {
            if last.elapsed() > Duration::from_millis(100) || slots.iter().all(|s| !s.busy) {
                if let Ok(mut g) = st.lock() { *g = (m.clone(), slots.to_vec()); }
                last = Instant::now();
            }
        });
    }).map_err(|e| e.to_string())?;
    let slots = ready_rx.recv().map_err(|_| "the engine thread ended".to_string())??;
    eprintln!("[iara-serve] {slots} slots, listening on {addr}");
    let sh = Arc::new(Shared {
        keys: crate::key_limits::KeyLedger::new(cfg.key_limits.clone()),
        peers: crate::key_limits::KeyLedger::for_peers(cfg.peer_limits.clone()),
        stats_endpoints: cfg.stats_endpoints.unwrap_or(addr.ip().is_loopback()),
        cfg, text, jobs: jobs_tx, stats, connections: AtomicUsize::new(0),
    });
    for conn in listener.incoming() {
        let Ok(tcp) = conn else { continue };
        if sh.connections.fetch_add(1, Ordering::SeqCst) >= sh.cfg.max_connections {
            sh.connections.fetch_sub(1, Ordering::SeqCst);
            let mut tcp = tcp;
            error(&mut tcp, 503, "too many connections");
            continue;
        }
        let sh2 = sh.clone();
        let spawned = std::thread::Builder::new().name("iara-client".into()).spawn(move || {
            client(tcp, &sh2);
            sh2.connections.fetch_sub(1, Ordering::SeqCst);
        });
        if spawned.is_err() {
            sh.connections.fetch_sub(1, Ordering::SeqCst);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
