//! HTTP server for a BRASA byte model: OpenAI-style completions and chat, many
//! clients at once through [`bytes_sched`](crate::bytes_sched) slots.
//!
//! ```text
//! client threads (one per connection, at most `max_connections`)
//!     │ request checked and parsed      ▲ text events (SSE or one JSON)
//!     ▼                                 │
//! bounded queue (`queue`) ──► engine thread: Scheduler over CachedGenerator slots ── GPU
//! ```
//!
//! The engine thread owns the GPU context and the model. Client threads never
//! touch the device and the engine never waits for a client.
//!
//! **Protection** (each was checked by a test in this file or `http_reader`):
//! the server listens on 127.0.0.1 unless told otherwise, and any other address
//! needs an API key; without a key only requests addressed to `localhost`,
//! `127.0.0.1` or `[::1]` are answered (DNS rebinding) and requests sent by web
//! pages of other origins are refused (no CORS wildcard); request head 16 KiB and
//! 64 lines, body 1 MiB by default, 20 s to send it; at most 64 connections and a
//! bounded queue (then 429/503); `max_tokens` is capped; every answer has a
//! deadline; settings out of range are refused with 400 rather than ignored; the
//! model name in a request is never used to open anything; error messages carry
//! no paths; prompts and answers are never logged.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::bytes_sched::{offer, ByteEngine, Event, Finish, Job, Metrics, Scheduler};
use crate::json::{quoted, Json};
use crate::sampler::{random_seed, SamplingParams, StageKind, DEFAULT_DRY_BREAKERS, MAX_BREAKER};

// ── Request reading with limits ─────────────────────────────────────────────

/// Limits on what a client may send.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Request line and headers together.
    pub head_bytes: usize,
    /// Header lines.
    pub head_lines: usize,
    /// Body.
    pub body_bytes: usize,
    /// Time to send the whole request.
    pub read_time: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self { head_bytes: 16 * 1024, head_lines: 64, body_bytes: 1 << 20, read_time: Duration::from_secs(20) }
    }
}

/// A request as read off the wire.
#[derive(Debug)]
pub struct Request {
    /// `GET`, `POST`, ...
    pub method: String,
    /// Path without the query.
    pub path: String,
    /// Header names in lower case, with their values.
    pub headers: Vec<(String, String)>,
    /// Body bytes.
    pub body: Vec<u8>,
}

impl Request {
    /// First header named `name` (lower case).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

/// Read one request from `r`, refusing anything beyond `limits`. `Err((status, message))`.
pub fn read_request(r: &mut impl Read, limits: &Limits, deadline: Instant) -> Result<Request, (u16, &'static str)> {
    let mut head = Vec::with_capacity(1024);
    let mut buf = [0u8; 4096];
    let end = loop {
        if let Some(i) = head.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        if head.len() > limits.head_bytes {
            return Err((431, "request head too large"));
        }
        let n = r.read(&mut buf).map_err(|_| (408, "request took too long"))?;
        if n == 0 {
            return Err((400, "connection closed"));
        }
        head.extend_from_slice(&buf[..n]);
        if Instant::now() >= deadline && !head.windows(4).any(|w| w == b"\r\n\r\n") {
            return Err((408, "request took too long"));
        }
    };
    if end > limits.head_bytes {
        return Err((431, "request head too large"));
    }
    let mut body: Vec<u8> = head[end + 4..].to_vec();
    let text = std::str::from_utf8(&head[..end]).map_err(|_| (400, "request head is not text"))?;
    let mut lines = text.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split(' ');
    let (method, target, version) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if method.is_empty() || !target.starts_with('/') || !version.starts_with("HTTP/1.") || parts.next().is_some() {
        return Err((400, "bad request line"));
    }
    let mut headers = Vec::new();
    for line in lines {
        if headers.len() >= limits.head_lines {
            return Err((431, "too many header lines"));
        }
        let (k, v) = line.split_once(':').ok_or((400, "bad header line"))?;
        // RFC 9112: no space before the colon, no folded lines; a name is a token.
        if k.is_empty() || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)) {
            return Err((400, "bad header line"));
        }
        headers.push((k.to_ascii_lowercase(), v.trim().to_string()));
    }
    let req = Request { method: method.to_string(), path: target.split('?').next().unwrap_or("/").to_string(), headers, body: Vec::new() };
    if req.header("transfer-encoding").is_some() {
        return Err((501, "only Content-Length bodies are accepted"));
    }
    // One Host and one Content-Length: a proxy in front may read the other copy.
    for once in ["host", "content-length", "authorization"] {
        if req.headers.iter().filter(|(k, _)| k == once).count() > 1 {
            return Err((400, "a header is repeated"));
        }
    }
    let len: usize = match req.header("content-length") {
        None => 0,
        Some(v) if !v.is_empty() && v.len() <= 19 && v.bytes().all(|b| b.is_ascii_digit()) => v.parse().map_err(|_| (400, "bad Content-Length"))?,
        Some(_) => return Err((400, "bad Content-Length")),
    };
    if len > limits.body_bytes {
        return Err((413, "request body too large"));
    }
    while body.len() < len {
        let n = r.read(&mut buf).map_err(|_| (408, "request took too long"))?;
        if n == 0 {
            return Err((400, "connection closed"));
        }
        body.extend_from_slice(&buf[..n]);
        if body.len() < len && Instant::now() >= deadline {
            return Err((408, "request took too long"));
        }
    }
    body.truncate(len);
    Ok(Request { body, ..req })
}

// ── Settings from a request ─────────────────────────────────────────────────

/// Server-wide settings.
#[derive(Clone, Debug)]
pub struct BrasaServeConfig {
    /// Address to listen on.
    pub host: String,
    /// Port.
    pub port: u16,
    /// Name the API reports for the model.
    pub model_name: String,
    /// Required `Authorization: Bearer` key, if any.
    pub api_key: Option<String>,
    /// Bytes a request may ask for at most.
    pub max_bytes_cap: usize,
    /// Bytes when the request does not say.
    pub max_bytes_default: usize,
    /// Seconds an answer may take.
    pub request_seconds: u64,
    /// Requests waiting for a slot.
    pub queue: usize,
    /// Open connections.
    pub max_connections: usize,
    /// Request limits.
    pub limits: Limits,
    /// Template turns: (before a user message, before an assistant message).
    pub chat_turns: (String, String),
    /// Stop strings added to every chat request.
    pub chat_stops: Vec<String>,
    /// Limits per client identity (answers in progress, grammar work per window).
    pub key_limits: crate::key_limits::KeyLimits,
    /// The same limits per client address (see [`crate::key_limits`]).
    pub peer_limits: crate::key_limits::KeyLimits,
}

impl Default for BrasaServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            model_name: "brasa".into(),
            api_key: None,
            max_bytes_cap: 4096,
            max_bytes_default: 512,
            request_seconds: 300,
            queue: 32,
            max_connections: 64,
            limits: Limits::default(),
            chat_turns: ("Pergunta: ".into(), "Resposta:".into()),
            chat_stops: vec!["\n\n".into(), "\nPergunta:".into()],
            key_limits: crate::key_limits::KeyLimits::server(),
            peer_limits: crate::key_limits::KeyLimits::peer(),
        }
    }
}

/// A request turned into scheduler input.
#[derive(Debug, PartialEq)]
pub struct Parsed {
    /// Bytes to continue.
    pub prompt: Vec<u8>,
    /// Sampler settings.
    pub sampling: SamplingParams,
    /// Stop strings.
    pub stops: Vec<String>,
    /// Bytes to write at most.
    pub max_bytes: usize,
    /// Answer as server-sent events.
    pub stream: bool,
    /// Send a usage chunk at the end of a stream.
    pub include_usage: bool,
    /// Grammar (GBNF text) over bytes, from `grammar`, `json_schema` or `response_format`.
    pub grammar: Option<String>,
}

/// Most stop strings and their longest length.
const MAX_STOPS: usize = 16;
const MAX_STOP_BYTES: usize = 128;
/// Most chat messages.
const MAX_MESSAGES: usize = 256;

pub(crate) fn num(j: &Json, key: &str) -> Result<Option<f64>, String> {
    match j.get(key) {
        None => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| format!("{key} must be a number")),
    }
}

pub(crate) fn int(j: &Json, key: &str) -> Result<Option<i64>, String> {
    match j.get(key) {
        None => Ok(None),
        Some(v) => v.as_i64().map(Some).ok_or_else(|| format!("{key} must be an integer")),
    }
}

/// Refuse settings that would change the answer and are not supported, rather
/// than ignore them.
pub fn refuse_unsupported(j: &Json) -> Result<(), String> {
    for refused in ["logprobs", "top_logprobs", "tools", "grammar", "json_schema", "response_format", "suffix", "echo", "best_of"] {
        if j.get(refused).is_some_and(|v| *v != Json::Bool(false)) {
            return Err(format!("{refused} is not supported"));
        }
    }
    if int(j, "n")?.is_some_and(|n| n != 1) {
        return Err("n must be 1".into());
    }
    Ok(())
}

/// `stop`: a string or a list of strings, at most 16 of 128 bytes.
pub fn stop_strings(j: &Json) -> Result<Vec<String>, String> {
    let stops: Vec<String> = match j.get("stop") {
        None => Vec::new(),
        Some(Json::Str(s)) => vec![s.clone()],
        Some(Json::List(l)) => l.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must hold strings")).collect::<Result<_, _>>()?,
        Some(_) => return Err("stop must be a string or a list of strings".into()),
    };
    if stops.len() > MAX_STOPS || stops.iter().any(|s| s.len() > MAX_STOP_BYTES) {
        return Err(format!("at most {MAX_STOPS} stop strings of {MAX_STOP_BYTES} bytes"));
    }
    Ok(stops)
}

/// The chat prompt of `messages`: system text as is, then the turns, ending with
/// the assistant's turn opened.
pub fn chat_prompt(messages: &[Json], turns: &(String, String)) -> Result<String, String> {
    if messages.is_empty() || messages.len() > MAX_MESSAGES {
        return Err(format!("messages must hold 1 to {MAX_MESSAGES} entries"));
    }
    let mut p = String::new();
    for m in messages {
        let role = m.get("role").and_then(Json::as_str).ok_or("every message needs a role")?;
        let content = m.get("content").and_then(Json::as_str).ok_or("message content must be a string")?;
        match role {
            "system" | "developer" => { p.push_str(content); p.push('\n'); }
            "user" => { p.push_str(&turns.0); p.push_str(content); p.push('\n'); }
            "assistant" => { p.push_str(&turns.1); p.push(' '); p.push_str(content); p.push('\n'); }
            _ => return Err("roles are system, user and assistant".into()),
        }
    }
    p.push_str(&turns.1);
    Ok(p)
}

/// Settings of a completion (`chat` false) or chat request. Errors are safe to show.
pub fn parse_request(body: &[u8], chat: bool, cfg: &BrasaServeConfig) -> Result<Parsed, String> {
    let text = std::str::from_utf8(body).map_err(|_| "the body is not UTF-8".to_string())?;
    let j = Json::parse(text)?;
    if !matches!(j, Json::Object(_)) {
        return Err("the body must be a JSON object".into());
    }
    // Grammars are supported here (over bytes); everything else refused as before.
    let mut rest = j.clone();
    if let Json::Object(m) = &mut rest {
        m.retain(|(k, _)| !matches!(k.as_str(), "grammar" | "json_schema" | "response_format"));
    }
    refuse_unsupported(&rest)?;
    let grammar = crate::token_server::grammar_of(&j)?;
    let prompt = if chat {
        let m = j.get("messages").and_then(Json::as_list).ok_or("messages must be a list")?;
        chat_prompt(m, &cfg.chat_turns)?
    } else {
        j.get("prompt").map(|p| p.as_str().map(str::to_string).ok_or("prompt must be a string")).transpose()?.unwrap_or_default()
    };
    let max = ["max_tokens", "max_completion_tokens", "n_predict"].iter().map(|k| int(&j, k)).collect::<Result<Vec<_>, _>>()?
        .into_iter().flatten().next();
    let max_bytes = match max {
        None => cfg.max_bytes_default,
        Some(n) if n < 0 => cfg.max_bytes_cap,
        Some(n) => (n as usize).min(cfg.max_bytes_cap),
    };
    let mut stops = stop_strings(&j)?;
    if chat {
        stops.extend(cfg.chat_stops.iter().cloned());
    }
    if stops.len() > MAX_STOPS {
        return Err(format!("at most {MAX_STOPS} stop strings"));
    }

    // Defaults of the existing IARA server for the three common settings, llama.cpp's for the rest.
    // The seed is random unless the request names one (see `sampling_settings_for`).
    let mut s = SamplingParams { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.0, seed: random_seed(), ..Default::default() };
    sampling_settings(&j, &mut s)?;
    let stream = j.get("stream").map(|v| v.as_bool().ok_or("stream must be true or false")).transpose()?.unwrap_or(false);
    let include_usage = j.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Json::as_bool).unwrap_or(false);
    Ok(Parsed { prompt: prompt.into_bytes(), sampling: s, stops, max_bytes, stream, include_usage, grammar })
}

/// Read the llama.cpp sampler settings of a request body into `s` (keys missing
/// keep their value) and check them for a byte vocabulary. Names as in the
/// llama.cpp server: `temperature`, `top_k`, `top_p`, `min_p`, `typical_p`,
/// `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `repeat_penalty`,
/// `repeat_last_n`, `frequency_penalty`, `presence_penalty`, `dry_multiplier`,
/// `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`,
/// `mirostat`, `mirostat_tau`, `mirostat_eta`, `dynatemp_range`, `dynatemp_exponent`,
/// `min_keep`, `seed`, `logit_bias`, `samplers`. A missing `seed` keeps the
/// caller's (servers start from [`random_seed`], `brasa generate` from `--seed`);
/// a negative one (llama.cpp's -1) draws a fresh random seed.
pub fn sampling_settings(j: &Json, s: &mut SamplingParams) -> Result<(), String> {
    sampling_settings_for(j, s, 256, &|t: &str| t.bytes().map(u32::from).collect())
}

/// [`sampling_settings`] for a vocabulary of `n_vocab` tokens; `tokens` turns a DRY
/// breaker string into tokens.
pub fn sampling_settings_for(j: &Json, s: &mut SamplingParams, n_vocab: usize, tokens: &dyn Fn(&str) -> Vec<u32>) -> Result<(), String> {
    let f = |k: &str, v: &mut f32| -> Result<(), String> { if let Some(x) = num(j, k)? { *v = x as f32; } Ok(()) };
    let i = |k: &str, v: &mut i32| -> Result<(), String> {
        if let Some(x) = int(j, k)? { *v = i32::try_from(x).map_err(|_| format!("{k} is out of range"))?; } Ok(())
    };
    f("temperature", &mut s.temperature)?;
    f("top_p", &mut s.top_p)?;
    f("min_p", &mut s.min_p)?;
    f("typical_p", &mut s.typical_p)?;
    f("top_n_sigma", &mut s.top_n_sigma)?;
    f("xtc_probability", &mut s.xtc_probability)?;
    f("xtc_threshold", &mut s.xtc_threshold)?;
    f("repeat_penalty", &mut s.repeat_penalty)?;
    f("frequency_penalty", &mut s.frequency_penalty)?;
    f("presence_penalty", &mut s.presence_penalty)?;
    f("dry_multiplier", &mut s.dry_multiplier)?;
    f("dry_base", &mut s.dry_base)?;
    f("mirostat_tau", &mut s.mirostat_tau)?;
    f("mirostat_eta", &mut s.mirostat_eta)?;
    f("dynatemp_range", &mut s.dynatemp_range)?;
    f("dynatemp_exponent", &mut s.dynatemp_exponent)?;
    i("top_k", &mut s.top_k)?;
    i("repeat_last_n", &mut s.repeat_last_n)?;
    i("dry_allowed_length", &mut s.dry_allowed_length)?;
    i("dry_penalty_last_n", &mut s.dry_penalty_last_n)?;
    if let Some(m) = int(j, "mirostat")? {
        s.mirostat = u8::try_from(m).map_err(|_| "mirostat must be 0, 1 or 2".to_string())?;
    }
    if let Some(k) = int(j, "min_keep")? {
        s.min_keep = usize::try_from(k).ok().filter(|&k| k <= 256).ok_or("min_keep must be 0 to 256")?;
    }
    // A named seed always wins; a negative one (llama.cpp's -1) draws a fresh
    // random seed; no seed keeps the caller's value (an explicit `--seed` of
    // `brasa generate`, or the random seed the servers start from).
    if let Some(seed) = j.get("seed") {
        s.seed = match seed.as_i64().ok_or("seed must be an integer")? {
            x if x < 0 => random_seed(),
            x => x as u64,
        };
    }
    let breakers: Vec<&str> = match j.get("dry_sequence_breakers") {
        None => DEFAULT_DRY_BREAKERS.to_vec(),
        Some(Json::List(l)) => l.iter().map(|x| x.as_str().ok_or("dry_sequence_breakers must hold strings")).collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("dry_sequence_breakers must be a list of strings".into()),
    };
    s.dry_breakers = breakers.iter().map(|b| { let mut t = tokens(b); t.truncate(MAX_BREAKER); t }).filter(|t| !t.is_empty()).collect();
    if let Some(order) = j.get("samplers") {
        let l = order.as_list().ok_or("samplers must be a list")?;
        s.order = l.iter().map(|x| x.as_str().and_then(StageKind::parse).ok_or("unknown sampler in samplers")).collect::<Result<_, _>>()?;
    }
    match j.get("logit_bias") {
        None => {}
        Some(Json::Object(m)) => {
            for (i, (k, v)) in m.iter().enumerate() {
                // A repeated key keeps its last value, as everywhere in the reader.
                if m[i + 1..].iter().any(|(later, _)| later == k) {
                    continue;
                }
                let id: u32 = k.parse().map_err(|_| "logit_bias keys are token ids")?;
                let b = match v { Json::Bool(false) => f32::NEG_INFINITY, v => v.as_f64().ok_or("logit_bias values are numbers")? as f32 };
                // OpenAI: -100 bans, as -inf does in llama.cpp.
                s.logit_bias.push((id, if b <= -100.0 { f32::NEG_INFINITY } else { b }));
            }
        }
        Some(_) => return Err("logit_bias must be an object".into()),
    }
    s.validate(n_vocab)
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

fn error(s: &mut impl Write, code: u16, message: &str) {
    let kind = if code >= 500 { "server_error" } else { crate::key_limits::limit_status(message).map_or("invalid_request_error", |(_, k)| k) };
    respond(s, code, "application/json", &format!(r#"{{"error":{{"message":{},"type":"{kind}"}}}}"#, quoted(message)));
}

fn usage(f: &Finish) -> String {
    format!(
        r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
        f.prompt_bytes, f.generated_bytes, f.prompt_bytes + f.generated_bytes, f.reused_bytes
    )
}

/// Prometheus text of the running totals.
pub fn metrics_text(m: &Metrics, busy: usize, slots: usize) -> String {
    let mut o = String::new();
    let mut put = |name: &str, kind: &str, v: f64| o.push_str(&format!("# TYPE iara_{name} {kind}\niara_{name} {v}\n"));
    put("requests_total", "counter", m.requests as f64);
    put("request_errors_total", "counter", m.errors as f64);
    put("prompt_tokens_total", "counter", m.prompt_bytes as f64);
    put("prompt_tokens_reused_total", "counter", m.reused_bytes as f64);
    put("prompt_window_passes_total", "counter", m.window_passes as f64);
    put("tokens_predicted_total", "counter", m.generated_bytes as f64);
    put("prompt_seconds_total", "counter", m.prompt_seconds);
    put("tokens_predicted_seconds_total", "counter", m.generation_seconds);
    put("n_decode_total", "counter", m.steps as f64);
    put("n_busy_slots_per_decode", "gauge", if m.steps > 0 { m.busy_slot_steps as f64 / m.steps as f64 } else { 0.0 });
    put("requests_processing", "gauge", busy as f64);
    put("slots", "gauge", slots as f64);
    o
}

// ── Server ──────────────────────────────────────────────────────────────────

struct Shared {
    keys: Arc<crate::key_limits::KeyLedger>,
    peers: Arc<crate::key_limits::KeyLedger>,
    cfg: BrasaServeConfig,
    jobs: SyncSender<Job>,
    stats: Arc<Mutex<(Metrics, usize)>>,
    slots: usize,
    connections: AtomicUsize,
}

/// True for `localhost`, `127.0.0.1` and `[::1]`, with or without a port.
pub fn local_host(host: &str) -> bool {
    // `name`, `name:port`, `[v6]` or `[v6]:port`, the port in digits.
    let (h, port) = match host.strip_prefix('[') {
        Some(rest) => match rest.split_once(']') {
            Some((h, "")) => (h, None),
            Some((h, after)) => match after.strip_prefix(':') { Some(p) => (h, Some(p)), None => return false },
            None => return false,
        },
        None => match host.split_once(':') { Some((h, p)) => (h, Some(p)), None => (host, None) },
    };
    if port.is_some_and(|p| p.is_empty() || p.len() > 5 || !p.bytes().all(|b| b.is_ascii_digit())) {
        return false;
    }
    matches!(h.to_ascii_lowercase().as_str(), "localhost" | "127.0.0.1" | "::1")
}

/// Equal keys, compared in a time that does not depend on where they differ.
pub fn same_key(a: &[u8], b: &[u8]) -> bool {
    // Length and content in time that does not depend on where they differ.
    let mut d = (a.len() ^ b.len()) as u8 | (a.len() != b.len()) as u8;
    for i in 0..a.len().max(b.len()) {
        d |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0xff);
    }
    d == 0
}

/// Check who may ask. `Err((status, message))`.
fn admit_client(req: &Request, cfg: &BrasaServeConfig) -> Result<(), (u16, &'static str)> {
    match &cfg.api_key {
        Some(key) => {
            let got = req.header("authorization").and_then(|v| v.strip_prefix("Bearer ")).unwrap_or("");
            if !same_key(got.as_bytes(), key.as_bytes()) {
                return Err((401, "a valid API key is required"));
            }
        }
        None => {
            if !req.header("host").is_some_and(local_host) {
                return Err((403, "this server answers requests for localhost only"));
            }
        }
    }
    // Browsers name the page that sent a request; pages are not let in.
    if req.header("origin").is_some() || req.header("sec-fetch-site").is_some_and(|s| s != "same-origin" && s != "none") {
        return Err((403, "requests from web pages are not accepted"));
    }
    Ok(())
}

/// The byte vocabulary: token `i` is byte `i`.
pub fn byte_vocab() -> Arc<Vec<Vec<u8>>> {
    static V: std::sync::OnceLock<Arc<Vec<Vec<u8>>>> = std::sync::OnceLock::new();
    V.get_or_init(|| Arc::new((0..=255u8).map(|b| vec![b]).collect())).clone()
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
    let mut ledgers = vec![(sh.keys.clone(), crate::key_limits::identity(sh.cfg.api_key.is_some()).to_string())];
    if let Some(who) = tcp.peer_addr().ok().and_then(|p| crate::key_limits::remote_identity(p.ip())) {
        ledgers.push((sh.peers.clone(), who));
    }
    // Held until the engine drops the job (it moves into the job).
    let mut in_progress = if req.method == "POST" {
        match crate::key_limits::enter_all(&ledgers) {
            Ok(g) => g,
            Err(m) => return error(&mut tcp, 429, &m),
        }
    } else {
        Vec::new()
    };
    let fault = sh.stats.lock().map(|g| g.0.engine_fault).unwrap_or(true);
    let chat = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") if fault => return error(&mut tcp, 503, crate::token_sched::ENGINE_FAULT),
        ("GET", "/health") => return respond(&mut tcp, 200, "application/json", r#"{"status":"ok"}"#),
        ("GET", "/v1/models") => {
            let body = format!(r#"{{"object":"list","data":[{{"id":{},"object":"model","owned_by":"iara"}}]}}"#, quoted(&sh.cfg.model_name));
            return respond(&mut tcp, 200, "application/json", &body);
        }
        ("GET", "/metrics") => {
            let (m, busy) = sh.stats.lock().map(|g| g.clone()).unwrap_or_default();
            return respond(&mut tcp, 200, "text/plain; version=0.0.4", &metrics_text(&m, busy, sh.slots));
        }
        ("POST", "/v1/completions") => false,
        ("POST", "/v1/chat/completions") => true,
        (_, "/health" | "/v1/models" | "/metrics" | "/v1/completions" | "/v1/chat/completions") => return error(&mut tcp, 405, "method not allowed"),
        _ => return error(&mut tcp, 404, "not found"),
    };
    if fault {
        return error(&mut tcp, 503, crate::token_sched::ENGINE_FAULT);
    }
    let p = match parse_request(&req.body, chat, &sh.cfg) {
        Ok(p) => p,
        Err(m) => return error(&mut tcp, 400, &m),
    };
    let constraint = match &p.grammar {
        None => None,
        Some(g) => match crate::token_server::grammar_constraint(g, byte_vocab(), Vec::new(), crate::token_server::GrammarBudget {
            ledgers,
            ..Default::default()
        })
        .and_then(|make| make()) {
            Ok(c) => Some(c),
            Err(e) => return error(&mut tcp, 400, &format!("grammar: {e}")),
        },
    };
    let (tx, rx) = channel();
    let job = Job {
        prompt: p.prompt, sampling: p.sampling, stops: p.stops, max_bytes: p.max_bytes,
        deadline: Instant::now() + Duration::from_secs(sh.cfg.request_seconds), events: tx, constraint,
        guards: std::mem::take(&mut in_progress),
    };
    if let Err(m) = offer(&sh.jobs, job) {
        let code = if m.starts_with("busy") { 429 } else { 503 };
        return error(&mut tcp, code, m);
    }
    let (id, object) = if chat { ("chatcmpl-iara", "chat.completion") } else { ("cmpl-iara", "text_completion") };
    let model = quoted(&sh.cfg.model_name);
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    // Chat answers drop the space the template's "Resposta:" leaves before the text.
    let mut leading = chat;
    let mut trim = |t: String| -> String {
        if leading && !t.is_empty() {
            leading = false;
            return t.strip_prefix(' ').map(str::to_string).unwrap_or(t);
        }
        t
    };
    if p.stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n";
        if tcp.write_all(head.as_bytes()).is_err() {
            return;
        }
        let chunk = |text: Option<&str>, finish: Option<&str>| {
            let fin = finish.map_or("null".to_string(), quoted);
            if chat {
                let delta = text.map_or("{}".to_string(), |t| format!(r#"{{"role":"assistant","content":{}}}"#, quoted(t)));
                format!(r#"data: {{"id":"{id}","object":"chat.completion.chunk","created":{created},"model":{model},"choices":[{{"index":0,"delta":{delta},"finish_reason":{fin}}}]}}"#)
            } else {
                format!(r#"data: {{"id":"{id}","object":"text_completion","created":{created},"model":{model},"choices":[{{"index":0,"text":{},"logprobs":null,"finish_reason":{fin}}}]}}"#, quoted(text.unwrap_or("")))
            }
        };
        for ev in rx {
            let out = match ev {
                Event::Text(t) => {
                    let t = trim(t);
                    if t.is_empty() { continue; }
                    chunk(Some(&t), None) + "\n\n"
                }
                Event::Done(f) => {
                    // An error (a limit, an engine fault) is an error event with its type and code,
                    // as in the token server (before: only finish_reason "error").
                    if let crate::bytes_sched::FinishReason::Error(m) = &f.reason {
                        let (code, kind) = crate::key_limits::limit_status(m).unwrap_or((500, "server_error"));
                        let e = format!("data: {{\"error\":{{\"message\":{},\"type\":\"{kind}\",\"code\":{code}}}}}\n\ndata: [DONE]\n\n", quoted(m));
                        let _ = tcp.write_all(e.as_bytes()).and_then(|_| tcp.flush());
                        return;
                    }
                    let mut out = chunk(None, Some(f.reason.api_name())) + "\n\n";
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
    for ev in rx {
        match ev {
            Event::Text(t) => text.push_str(&trim(t)),
            Event::Done(f) => {
                if let crate::bytes_sched::FinishReason::Error(m) = &f.reason {
                    // A limit the client went over is its error (4xx), with the text so far.
                    if let Some((code, kind)) = crate::key_limits::limit_status(m) {
                        let body = format!(r#"{{"error":{{"message":{},"type":"{kind}","code":{code},"partial_text":{}}}}}"#, quoted(m), quoted(&text));
                        return respond(&mut tcp, code, "application/json", &body);
                    }
                    return error(&mut tcp, 500, m);
                }
                let choice = if chat {
                    format!(r#"{{"index":0,"message":{{"role":"assistant","content":{}}},"finish_reason":"{}"}}"#, quoted(&text), f.reason.api_name())
                } else {
                    format!(r#"{{"index":0,"text":{},"logprobs":null,"finish_reason":"{}"}}"#, quoted(&text), f.reason.api_name())
                };
                let body = format!(r#"{{"id":"{id}","object":"{object}","created":{created},"model":{model},"choices":[{choice}],"usage":{}}}"#, usage(&f));
                return respond(&mut tcp, 200, "application/json", &body);
            }
        }
    }
    error(&mut tcp, 503, "the model stopped");
}

/// Serve `engine` (built on the engine thread by `make_engine`) until the process ends.
///
/// `reuse_max`: prompt bytes read one per step on top of a slot's earlier text.
pub fn serve_bytes<E, F>(cfg: BrasaServeConfig, make_engine: F, reuse_max: usize) -> Result<(), String>
where
    E: ByteEngine + 'static,
    F: FnOnce() -> Result<E, String> + Send + 'static,
{
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port)).map_err(|e| format!("cannot listen on {}:{}: {e}", cfg.host, cfg.port))?;
    serve_listener(listener, cfg, make_engine, reuse_max)
}

/// [`serve_bytes`] on a socket that is already listening.
pub fn serve_listener<E, F>(listener: TcpListener, cfg: BrasaServeConfig, make_engine: F, reuse_max: usize) -> Result<(), String>
where
    E: ByteEngine + 'static,
    F: FnOnce() -> Result<E, String> + Send + 'static,
{
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    if !addr.ip().is_loopback() && cfg.api_key.is_none() {
        return Err("listening beyond this machine needs an API key".into());
    }
    let (jobs_tx, jobs_rx) = sync_channel::<Job>(cfg.queue);
    let (ready_tx, ready_rx) = channel::<Result<usize, String>>();
    let stats = Arc::new(Mutex::new((Metrics::default(), 0usize)));
    let st = stats.clone();
    std::thread::Builder::new().name("brasa-engine".into()).spawn(move || {
        let engine = match make_engine() {
            Ok(e) => e,
            Err(e) => { let _ = ready_tx.send(Err(e)); return; }
        };
        let _ = ready_tx.send(Ok(engine.slots()));
        let mut sched = Scheduler::new(engine, reuse_max);
        let mut last = Instant::now();
        sched.run(&jobs_rx, |m, busy| {
            if busy == 0 || last.elapsed() > Duration::from_millis(250) {
                if let Ok(mut g) = st.lock() { *g = (m.clone(), busy); }
                last = Instant::now();
            }
        });
    }).map_err(|e| e.to_string())?;
    let slots = ready_rx.recv().map_err(|_| "the engine thread ended".to_string())??;
    eprintln!("[iara-brasa-serve] {slots} slots, listening on {addr}");
    let shared = Arc::new(Shared {
        keys: crate::key_limits::KeyLedger::new(cfg.key_limits.clone()),
        peers: crate::key_limits::KeyLedger::for_peers(cfg.peer_limits.clone()),
        cfg, jobs: jobs_tx, stats, slots, connections: AtomicUsize::new(0) });
    accept_loop(listener, shared);
    Ok(())
}

fn accept_loop(listener: TcpListener, sh: Arc<Shared>) {
    for conn in listener.incoming() {
        let Ok(tcp) = conn else { continue };
        if sh.connections.fetch_add(1, Ordering::SeqCst) >= sh.cfg.max_connections {
            sh.connections.fetch_sub(1, Ordering::SeqCst);
            let mut tcp = tcp;
            error(&mut tcp, 503, "too many connections");
            continue;
        }
        let sh2 = sh.clone();
        let spawned = std::thread::Builder::new().name("brasa-client".into()).spawn(move || {
            client(tcp, &sh2);
            sh2.connections.fetch_sub(1, Ordering::SeqCst);
        });
        if spawned.is_err() {
            sh.connections.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

#[cfg(test)]
mod tests;
