// ============================================================================
// server.rs — Minimal HTTP/1.1 server (pure Rust, no external crates)
// ============================================================================
// Hand-parsed HTTP requests, hand-built JSON responses.
// Routes:
//   GET  /health              -> {"status":"ok","version":"0.1.0"}
//   POST /v1/completions      -> OpenAI-compatible completion
//   POST /v1/chat/completions -> OpenAI-compatible chat completion
// ============================================================================

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

use crate::generate::GenerateConfig;
use crate::sampler::SamplingParams;
use crate::model_server::ModelServer;

/// HTTP method.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
    Options,
    Unknown(String),
}

impl Method {
    fn parse(s: &str) -> Self {
        match s {
            "GET" => Method::Get,
            "POST" => Method::Post,
            "OPTIONS" => Method::Options,
            other => Method::Unknown(other.to_string()),
        }
    }
}

/// Parsed HTTP request.
#[derive(Debug)]
pub struct HttpRequest {
    /// HTTP method (GET, POST, etc.)
    pub method: Method,
    /// Request path (e.g. "/v1/completions").
    pub path: String,
    /// HTTP version string (e.g. "HTTP/1.1").
    pub version: String,
    /// Headers as lowercase key -> value.
    pub headers: HashMap<String, String>,
    /// Request body (if any).
    pub body: Vec<u8>,
}

/// HTTP response to send back.
pub struct HttpResponse {
    /// Status code (e.g. 200, 404).
    pub status: u16,
    /// Reason phrase (e.g. "OK", "Not Found").
    pub reason: &'static str,
    /// Response headers.
    pub headers: Vec<(&'static str, String)>,
    /// Response body.
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Create a JSON response.
    pub fn json(status: u16, reason: &'static str, body: &str) -> Self {
        let body_bytes = body.as_bytes().to_vec();
        Self {
            status,
            reason,
            headers: vec![
                ("Content-Type", "application/json".to_string()),
                ("Content-Length", body_bytes.len().to_string()),
                ("Access-Control-Allow-Origin", "*".to_string()),
            ],
            body: body_bytes,
        }
    }

    /// Create a plain text response.
    pub fn text(status: u16, reason: &'static str, body: &str) -> Self {
        let body_bytes = body.as_bytes().to_vec();
        Self {
            status,
            reason,
            headers: vec![
                ("Content-Type", "text/plain".to_string()),
                ("Content-Length", body_bytes.len().to_string()),
            ],
            body: body_bytes,
        }
    }

    /// Serialise into a raw HTTP response byte string.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(256 + self.body.len());
        // Status line.
        buf.extend_from_slice(
            format!("HTTP/1.1 {} {}\r\n", self.status, self.reason).as_bytes(),
        );
        // Headers.
        for (key, val) in &self.headers {
            buf.extend_from_slice(format!("{key}: {val}\r\n").as_bytes());
        }
        buf.extend_from_slice(b"\r\n");
        // Body.
        buf.extend_from_slice(&self.body);
        buf
    }
}

// ── Request parsing ─────────────────────────────────────────────────────────

/// Parse an HTTP/1.1 request from a TCP stream.
///
/// Reads the request line, headers, and body (via Content-Length).
/// Returns `None` if the connection was closed or the request is malformed.
pub fn parse_request(stream: &mut TcpStream) -> Option<HttpRequest> {
    // CR-7: Set read timeout to prevent slowloris DoS.
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .ok()?;
    let mut reader = BufReader::new(stream.try_clone().ok()?);

    // 1. Request line: "METHOD /path HTTP/1.1\r\n"
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).ok()? == 0 {
        return None; // connection closed
    }
    let request_line = request_line.trim_end();
    let parts: Vec<&str> = request_line.splitn(3, ' ').collect();
    if parts.len() < 3 {
        return None;
    }
    let method = Method::parse(parts[0]);
    let path = parts[1].to_string();
    let version = parts[2].to_string();

    // 2. Headers.
    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(|c| c == '\r' || c == '\n');
        if trimmed.is_empty() {
            break; // end of headers
        }
        if let Some((key, val)) = trimmed.split_once(':') {
            headers.insert(key.trim().to_lowercase(), val.trim().to_string());
        }
    }

    // 3. Body (from Content-Length).
    const MAX_BODY_SIZE: usize = 16 * 1024 * 1024; // CR-6: 16 MB cap against OOM DoS.
    let content_length: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    if content_length > MAX_BODY_SIZE {
        // CR-6: Reject oversized payloads before allocating. Send 413 and close.
        let resp = HttpResponse::json(
            413,
            "Payload Too Large",
            r#"{"error":{"message":"request body exceeds 16 MB limit","type":"invalid_request_error"}}"#,
        );
        let _ = stream.write_all(&resp.to_bytes());
        return None;
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).ok()?;
    }

    Some(HttpRequest {
        method,
        path,
        version,
        headers,
        body,
    })
}

// ── JSON helpers (hand-written, no serde) ───────────────────────────────────

/// Escape a string for JSON output.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < '\x20' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Extract a string value from a JSON object by key.
/// Minimal parser — handles `"key": "value"` and `"key": number`.
/// HI-11: Handles escaped quotes (`\"`) and escaped backslashes (`\\`) in values.
pub fn json_get_string(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let idx = json.find(&needle)?;
    let after_key = &json[idx + needle.len()..];
    // Skip whitespace and colon.
    let after_colon = after_key.trim_start().strip_prefix(':')?;
    let after_colon = after_colon.trim_start();

    if after_colon.starts_with('"') {
        // HI-11: Walk the string respecting escape sequences.
        let content = &after_colon[1..];
        let mut result = String::new();
        let mut chars = content.chars();
        while let Some(ch) = chars.next() {
            match ch {
                '"' => return Some(result),
                '\\' => {
                    // Consume the escaped character.
                    match chars.next()? {
                        '"' => result.push('"'),
                        '\\' => result.push('\\'),
                        'n' => result.push('\n'),
                        'r' => result.push('\r'),
                        't' => result.push('\t'),
                        '/' => result.push('/'),
                        other => {
                            result.push('\\');
                            result.push(other);
                        }
                    }
                }
                _ => result.push(ch),
            }
        }
        None // Unterminated string.
    } else {
        // Number or literal: read until comma, brace, or bracket.
        let end = after_colon
            .find(|c: char| c == ',' || c == '}' || c == ']')
            .unwrap_or(after_colon.len());
        Some(after_colon[..end].trim().to_string())
    }
}

/// Extract a number value from a JSON object by key.
pub fn json_get_f32(json: &str, key: &str) -> Option<f32> {
    json_get_string(json, key)?.parse().ok()
}

/// Extract an integer value from a JSON object by key.
pub fn json_get_usize(json: &str, key: &str) -> Option<usize> {
    json_get_string(json, key)?.parse().ok()
}

/// Extract a boolean value from a JSON object by key.
pub fn json_get_bool(json: &str, key: &str) -> Option<bool> {
    let val = json_get_string(json, key)?;
    match val.as_str() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

/// Extract a u64 value from a JSON object by key.
pub fn json_get_u64(json: &str, key: &str) -> Option<u64> {
    json_get_string(json, key)?.parse().ok()
}

/// Extract a JSON array of objects at the given key.
/// Returns the raw string of the array content (between [ ]).
pub fn json_get_array(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let idx = json.find(&needle)?;
    let after_key = &json[idx + needle.len()..];
    let after_colon = after_key.trim_start().strip_prefix(':')?.trim_start();

    if !after_colon.starts_with('[') {
        return None;
    }

    // Find matching bracket (handle nesting, skip brackets inside strings).
    let bytes = after_colon.as_bytes();
    let mut depth = 0i32;
    let mut end = 0;
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if in_string {
            match b {
                b'\\' => escape = true,
                b'"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    end = i + 1;
                    break;
                }
            }
            _ => {}
        }
    }
    if end == 0 {
        return None;
    }
    Some(after_colon[..end].to_string())
}

/// Extract individual JSON objects from an array string.
/// E.g. `[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]`
/// Returns `vec![r#"{"role":"user","content":"hi"}"#, ...]`.
pub fn json_split_array_objects(array_str: &str) -> Vec<String> {
    let trimmed = array_str.trim();
    let inner = if trimmed.starts_with('[') && trimmed.ends_with(']') {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };

    let mut objects = Vec::new();
    let mut depth = 0i32;
    let mut start = None;
    let bytes = inner.as_bytes();
    let mut in_string = false;
    let mut escape = false;

    for (i, &b) in bytes.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if in_string {
            match b {
                b'\\' => escape = true,
                b'"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start {
                        objects.push(inner[s..=i].to_string());
                    }
                    start = None;
                }
            }
            _ => {}
        }
    }
    objects
}

// ── SSE helpers ────────────────────────────────────────────────────────────

/// Write raw SSE headers to the stream.
fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"HTTP/1.1 200 OK\r\n")?;
    stream.write_all(b"Content-Type: text/event-stream\r\n")?;
    stream.write_all(b"Cache-Control: no-cache\r\n")?;
    stream.write_all(b"Connection: keep-alive\r\n")?;
    stream.write_all(b"Access-Control-Allow-Origin: *\r\n")?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

/// Write a single SSE data event.
fn write_sse_event(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

// ── Chat template ──────────────────────────────────────────────────────────

/// Supported chat template formats.
pub enum ChatTemplate {
    ChatMl,
    /// ChatML without an implicit system message; reasoning can be switched off.
    Qwen3 { thinking: bool },
    Llama,
    /// Llama 3 header format.
    Llama3,
    Generic,
}

impl ChatTemplate {
    /// Detect template from model type string.
    pub fn from_model_type(model_type: &str) -> Self {
        match model_type {
            "qwen3" => ChatTemplate::Qwen3 { thinking: true },
            "qwen2" | "qwen" | "yi" | "internlm2" => ChatTemplate::ChatMl,
            "llama" | "mistral" | "mixtral" => ChatTemplate::Llama,
            _ => ChatTemplate::ChatMl,
        }
    }

    /// Template for a loaded model; Llama 3 is recognised by its header token.
    pub fn for_model(model: &ModelServer, body: &str) -> Self {
        if model.special_token_id("<|start_header_id|>").is_some() {
            return Self::Llama3;
        }
        Self::for_request(model.model_type(), body)
    }

    /// Template for a chat request: `"enable_thinking": false` in the body turns
    /// Qwen3 reasoning off, as in the reference chat template.
    pub fn for_request(model_type: &str, body: &str) -> Self {
        match Self::from_model_type(model_type) {
            Self::Qwen3 { .. } => Self::Qwen3 { thinking: json_get_bool(body, "enable_thinking").unwrap_or(true) },
            other => other,
        }
    }

    /// Apply template to messages, return prompt string.
    pub fn apply(&self, messages: &[(String, String)]) -> String {
        match self {
            ChatTemplate::Qwen3 { thinking } => {
                let mut prompt = String::new();
                for (role, content) in messages {
                    prompt.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                }
                prompt.push_str("<|im_start|>assistant\n");
                if !thinking {
                    prompt.push_str("<think>\n\n</think>\n\n");
                }
                prompt
            }
            ChatTemplate::ChatMl => {
                let mut prompt = String::new();
                let mut has_system = false;
                for (role, content) in messages {
                    if role == "system" { has_system = true; }
                    prompt.push_str("<|im_start|>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    prompt.push_str(content);
                    prompt.push_str("<|im_end|>\n");
                }
                if !has_system {
                    prompt.insert_str(0, "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
                }
                prompt.push_str("<|im_start|>assistant\n");
                prompt
            }
            ChatTemplate::Llama3 => {
                let mut prompt = String::from("<|begin_of_text|>");
                for (role, content) in messages {
                    prompt.push_str(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>", content.trim()));
                }
                prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                prompt
            }
            ChatTemplate::Llama => {
                let mut prompt = String::new();
                let mut system_msg = String::new();
                for (role, content) in messages {
                    match role.as_str() {
                        "system" => system_msg = content.clone(),
                        "user" => {
                            prompt.push_str("[INST] ");
                            if !system_msg.is_empty() {
                                prompt.push_str("<<SYS>>\n");
                                prompt.push_str(&system_msg);
                                prompt.push_str("\n<</SYS>>\n\n");
                                system_msg.clear();
                            }
                            prompt.push_str(content);
                            prompt.push_str(" [/INST]");
                        }
                        "assistant" => {
                            prompt.push(' ');
                            prompt.push_str(content);
                            prompt.push_str(" </s>");
                        }
                        _ => {}
                    }
                }
                prompt
            }
            ChatTemplate::Generic => {
                let mut prompt = String::new();
                for (role, content) in messages {
                    prompt.push_str(role);
                    prompt.push_str(": ");
                    prompt.push_str(content);
                    prompt.push_str("\n\n");
                }
                prompt.push_str("assistant: ");
                prompt
            }
        }
    }
}

// ── Request settings ───────────────────────────────────────────────────────

/// M23: Maximum allowed `max_tokens` value (absolute cap).
const MAX_TOKENS_HARD_LIMIT: usize = 8192;
/// M23: Default `max_tokens` when not specified by the client.
const MAX_TOKENS_DEFAULT: usize = 4096;
/// Most chat messages per request.
const MAX_MESSAGES: usize = 256;

/// What a completion or chat request asks for.
struct Settings {
    prompt: String,
    config: GenerateConfig,
    include_usage: bool,
    model_name: String,
    /// Self-speculative decoding: (drafted tokens, draft layers).
    speculative: Option<(usize, Option<usize>)>,
}

/// The `(role, content)` pairs of a chat request; `developer` counts as `system`.
fn chat_messages(j: &crate::json::Json) -> Result<Vec<(String, String)>, String> {
    use crate::json::Json;
    let list = j.get("messages").and_then(Json::as_list).ok_or("messages must be a list")?;
    if list.is_empty() || list.len() > MAX_MESSAGES {
        return Err(format!("messages must hold 1 to {MAX_MESSAGES} entries"));
    }
    list.iter().map(|m| {
        let role = m.get("role").and_then(Json::as_str).ok_or("every message needs a role")?;
        if !matches!(role, "system" | "user" | "assistant" | "developer") {
            return Err("roles are system, user and assistant".to_string());
        }
        let content = m.get("content").and_then(Json::as_str).ok_or("message content must be a string")?;
        Ok((role.replace("developer", "system"), content.to_string()))
    }).collect()
}

/// Read a request body (strict JSON) into settings. Errors are safe to show.
fn settings(body: &str, model: &ModelServer, chat: bool) -> Result<Settings, String> {
    use crate::brasa_server::{int, refuse_unsupported, sampling_settings_for, stop_strings};
    use crate::json::Json;
    let j = Json::parse(body)?;
    if !matches!(j, Json::Object(_)) {
        return Err("the body must be a JSON object".into());
    }
    refuse_unsupported(&j)?;
    let prompt = if chat {
        let messages = chat_messages(&j)?;
        ChatTemplate::for_model(model, body).apply(&messages)
    } else {
        j.get("prompt").map(|p| p.as_str().map(str::to_string).ok_or("prompt must be a string")).transpose()?.unwrap_or_default()
    };
    let max = ["max_tokens", "max_completion_tokens", "n_predict"].iter().map(|k| int(&j, k)).collect::<Result<Vec<_>, _>>()?
        .into_iter().flatten().next();
    let max_tokens = match max {
        None => MAX_TOKENS_DEFAULT,
        Some(n) if n < 0 => MAX_TOKENS_HARD_LIMIT,
        Some(n) => (n as usize).min(MAX_TOKENS_HARD_LIMIT),
    };
    // The defaults this server always had (temperature 0.7, top-p 0.9, top-k 40). The
    // seed is random unless the request names one (it was 42: equal prompts gave
    // equal samples to every client).
    let mut s = SamplingParams { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.0, seed: crate::sampler::random_seed(), ..Default::default() };
    let tokenizer = model.tokenizer();
    sampling_settings_for(&j, &mut s, model.vocab_size(), &|t: &str| tokenizer.encode(t))?;
    let lookup = j.get("lookup").map(|v| v.as_bool().ok_or("lookup must be true or false")).transpose()?.unwrap_or(true);
    let config = GenerateConfig {
        max_tokens,
        temperature: s.temperature,
        top_k: s.top_k.max(0) as usize,
        top_p: s.top_p,
        seed: s.seed,
        stop_token: if chat { model.chat_stop_token() } else { None },
        lookup,
        stops: stop_strings(&j)?,
        sampling: Some(s),
    };
    let speculative = match int(&j, "n_draft")? {
        None => None,
        Some(n) => Some((usize::try_from(n).ok().filter(|&n| n <= 16).ok_or("n_draft must be 0 to 16")?,
            int(&j, "draft_layers")?.map(|l| usize::try_from(l).map_err(|_| "draft_layers must be positive".to_string())).transpose()?)),
    };
    Ok(Settings {
        prompt,
        config,
        include_usage: j.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Json::as_bool).unwrap_or(false),
        model_name: j.get("model").and_then(Json::as_str).unwrap_or("iara-0.1").chars().take(128).collect(),
        speculative,
    })
}

fn error_response(status: u16, reason: &'static str, message: &str) -> HttpResponse {
    let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
    HttpResponse::json(status, reason, &format!(r#"{{"error":{{"message":"{}","type":"{kind}"}}}}"#, json_escape(message)))
}

fn usage_json(prompt: usize, completion: usize, cached: usize) -> String {
    format!(r#"{{"prompt_tokens":{prompt},"completion_tokens":{completion},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{cached}}}}}"#, prompt + completion)
}

// ── Streaming handlers ─────────────────────────────────────────────────────

/// Handle POST /v1/completions or /v1/chat/completions with stream=true (SSE).
fn handle_stream(set: Settings, chat: bool, model: &mut ModelServer, stream: &mut TcpStream) -> std::io::Result<()> {
    write_sse_headers(stream)?;
    let name = json_escape(&set.model_name);
    let (id, object) = if chat { ("chatcmpl-iara-001", "chat.completion.chunk") } else { ("cmpl-iara-001", "text_completion") };
    let chunk = |text: Option<&str>, finish: Option<&str>| {
        let fin = finish.map_or("null".to_string(), |f| format!("\"{f}\""));
        if chat {
            let delta = text.map_or("{}".to_string(), |t| format!(r#"{{"content":"{}"}}"#, json_escape(t)));
            format!(r#"{{"id":"{id}","object":"{object}","created":0,"model":"{name}","choices":[{{"index":0,"delta":{delta},"finish_reason":{fin}}}]}}"#)
        } else {
            format!(r#"{{"id":"{id}","object":"{object}","created":0,"model":"{name}","choices":[{{"text":"{}","index":0,"logprobs":null,"finish_reason":{fin}}}]}}"#, json_escape(text.unwrap_or("")))
        }
    };
    let mut tcp = stream.try_clone()?;
    let result = model.complete_streaming(&set.prompt, &set.config, |piece| write_sse_event(&mut tcp, &chunk(Some(piece), None)).is_ok());
    let finish = if result.stopped { "stop" } else { "length" };
    write_sse_event(stream, &chunk(None, Some(finish)))?;
    if set.include_usage {
        let u = usage_json(result.prompt_tokens, result.completion_tokens, result.cached_tokens);
        write_sse_event(stream, &format!(r#"{{"id":"{id}","object":"{object}","created":0,"model":"{name}","choices":[],"usage":{u}}}"#))?;
    }
    write_sse_event(stream, "[DONE]")?;
    Ok(())
}

// ── Route handlers ──────────────────────────────────────────────────────────

/// Handle GET /health.
fn handle_health() -> HttpResponse {
    HttpResponse::json(200, "OK", r#"{"status":"ok","version":"0.1.0"}"#)
}

/// After a request panicked inside the engine: the device may be unusable, so `/health` and
/// generations answer 503 until the server is restarted (the same rule as the slots servers).
fn engine_fault() -> HttpResponse {
    error_response(503, "Service Unavailable", crate::token_sched::ENGINE_FAULT)
}

fn no_model() -> HttpResponse {
    HttpResponse::json(503, "Service Unavailable", r#"{"error":{"message":"no model loaded","type":"server_error"}}"#)
}

/// Handle POST /v1/completions (OpenAI-compatible), not streamed.
fn handle_completions(body: &str, model: Option<&mut ModelServer>) -> HttpResponse {
    let Some(model) = model else { return no_model() };
    if model.faulted() {
        return engine_fault();
    }
    let set = match settings(body, model, false) {
        Ok(s) => s,
        Err(e) => return error_response(400, "Bad Request", &e),
    };
    let name = json_escape(&set.model_name);
    if let Some((nd, draft_layers)) = set.speculative {
        let result = model.complete_speculative(&set.prompt, &set.config, nd, draft_layers);
        let finish = if result.stopped { "stop" } else { "length" };
        let accept_rate = if result.total_drafted > 0 { result.total_accepted as f64 / result.total_drafted as f64 } else { 0.0 };
        let response = format!(
            concat!(
                r#"{{"id":"cmpl-iara-001","object":"text_completion","created":0,"model":"{model}","#,
                r#""choices":[{{"text":"{text}","index":0,"logprobs":null,"finish_reason":"{finish}"}}],"#,
                r#""usage":{usage},"#,
                r#""speculative":{{"drafted":{drafted},"accepted":{accepted},"accept_rate":{rate:.2}}}}}"#,
            ),
            model = name, text = json_escape(&result.text), finish = finish,
            usage = usage_json(result.prompt_tokens, result.completion_tokens, 0),
            drafted = result.total_drafted, accepted = result.total_accepted, rate = accept_rate,
        );
        return HttpResponse::json(200, "OK", &response);
    }
    let result = model.complete(&set.prompt, &set.config);
    let finish = if result.stopped { "stop" } else { "length" };
    let response = format!(
        r#"{{"id":"cmpl-iara-001","object":"text_completion","created":0,"model":"{name}","choices":[{{"text":"{}","index":0,"logprobs":null,"finish_reason":"{finish}"}}],"usage":{}}}"#,
        json_escape(&result.text), usage_json(result.prompt_tokens, result.completion_tokens, result.cached_tokens),
    );
    HttpResponse::json(200, "OK", &response)
}

/// Handle POST /v1/chat/completions (OpenAI-compatible), not streamed.
fn handle_chat_completions(body: &str, model: Option<&mut ModelServer>) -> HttpResponse {
    let Some(model) = model else { return no_model() };
    if model.faulted() {
        return engine_fault();
    }
    let set = match settings(body, model, true) {
        Ok(s) => s,
        Err(e) => return error_response(400, "Bad Request", &e),
    };
    let result = model.complete(&set.prompt, &set.config);
    let finish = if result.stopped { "stop" } else { "length" };
    let response = format!(
        r#"{{"id":"chatcmpl-iara-001","object":"chat.completion","created":0,"model":"{}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"{finish}"}}],"usage":{}}}"#,
        json_escape(&set.model_name), json_escape(&result.text), usage_json(result.prompt_tokens, result.completion_tokens, result.cached_tokens),
    );
    HttpResponse::json(200, "OK", &response)
}

/// Handle CORS preflight (OPTIONS).
fn handle_options() -> HttpResponse {
    HttpResponse {
        status: 204,
        reason: "No Content",
        headers: vec![
            ("Access-Control-Allow-Origin", "*".to_string()),
            ("Access-Control-Allow-Methods", "GET, POST, OPTIONS".to_string()),
            (
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization".to_string(),
            ),
            ("Access-Control-Max-Age", "86400".to_string()),
            ("Content-Length", "0".to_string()),
        ],
        body: Vec::new(),
    }
}

// ── Router ──────────────────────────────────────────────────────────────────

/// Route a request to the appropriate handler and return the response.
pub fn route(req: &HttpRequest, model: Option<&mut ModelServer>) -> HttpResponse {
    // CORS preflight.
    if req.method == Method::Options {
        return handle_options();
    }

    match (&req.method, req.path.as_str()) {
        (Method::Get, "/health") if model.as_ref().is_some_and(|m| m.faulted()) => engine_fault(),
        (Method::Get, "/health") => handle_health(),

        (Method::Post, "/v1/completions") => {
            let body_str = String::from_utf8_lossy(&req.body);
            handle_completions(&body_str, model)
        }

        (Method::Post, "/v1/chat/completions") => {
            let body_str = String::from_utf8_lossy(&req.body);
            handle_chat_completions(&body_str, model)
        }

        _ => HttpResponse::json(
            404,
            "Not Found",
            r#"{"error":{"message":"not found","type":"invalid_request_error"}}"#,
        ),
    }
}

// ── Server ──────────────────────────────────────────────────────────────────

/// Server configuration.
pub struct ServerConfig {
    /// Address to bind to (default `127.0.0.1`: this machine only).
    pub host: String,
    /// Port to listen on.
    pub port: u16,
    /// Key clients must send as `Authorization: Bearer`, if any.
    pub api_key: Option<String>,
    /// The one web origin whose pages may call the server (none by default).
    pub allow_origin: Option<String>,
    /// Limits on requests.
    pub limits: crate::brasa_server::Limits,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            api_key: None,
            allow_origin: None,
            limits: Default::default(),
        }
    }
}

/// Who may ask: the key when one is set; on a loopback address without a key,
/// only requests addressed to localhost (DNS rebinding); pages of other web
/// origins never. `Err((status, message))`.
fn check_client(req: &crate::brasa_server::Request, config: &ServerConfig, loopback: bool) -> Result<(), (u16, &'static str)> {
    if let Some(key) = &config.api_key {
        let got = req.header("authorization").and_then(|v| v.strip_prefix("Bearer ")).unwrap_or("");
        if !crate::brasa_server::same_key(got.as_bytes(), key.as_bytes()) {
            return Err((401, "a valid API key is required"));
        }
    } else if loopback && !req.header("host").is_some_and(crate::brasa_server::local_host) {
        return Err((403, "this server answers requests for localhost only"));
    }
    if let Some(origin) = req.header("origin") {
        if config.allow_origin.as_deref() != Some(origin) {
            return Err((403, "requests from this web origin are not accepted"));
        }
    }
    Ok(())
}

/// Handle a single request that was read and checked.
fn handle_client(mut stream: TcpStream, req: HttpRequest, model: Option<&mut ModelServer>) {
    eprintln!("[iara-serve] {:?} {}", req.method, req.path);
    let body_str = String::from_utf8_lossy(&req.body).to_string();
    let chat = req.path == "/v1/chat/completions";
    let wants_stream = req.method == Method::Post && (chat || req.path == "/v1/completions")
        && crate::json::Json::parse(&body_str).ok().and_then(|j| j.get("stream").and_then(crate::json::Json::as_bool)).unwrap_or(false);
    if wants_stream {
        let Some(m) = model else {
            let _ = stream.write_all(&no_model().to_bytes());
            return;
        };
        if m.faulted() {
            let _ = stream.write_all(&engine_fault().to_bytes());
            return;
        }
        match settings(&body_str, m, chat) {
            Err(e) => { let _ = stream.write_all(&error_response(400, "Bad Request", &e).to_bytes()); }
            Ok(set) => {
                if let Err(e) = handle_stream(set, chat, m, &mut stream) {
                    eprintln!("[iara-serve] stream error: {e}");
                }
            }
        }
        return;
    }
    let resp = route(&req, model);
    if let Err(e) = stream.write_all(&resp.to_bytes()) {
        eprintln!("[iara-serve] write error: {e}");
    }
}

/// Connections being read at once; more are refused.
const MAX_READERS: usize = 64;

/// Start the HTTP server. Blocks the calling thread.
///
/// Requests are read on their own threads (a slow client delays nobody) and
/// answered one at a time by the calling thread, which owns the model.
pub fn serve(config: &ServerConfig, mut model: Option<&mut ModelServer>) -> std::io::Result<()> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let listener = TcpListener::bind((config.host.as_str(), config.port))?;
    let addr = listener.local_addr()?;
    eprintln!("[iara-serve] listening on {addr}");
    let loopback = addr.ip().is_loopback();
    if !loopback && config.api_key.is_none() {
        eprintln!("[iara-serve] warning: no API key and an address other machines can reach");
    }

    if model.is_some() {
        eprintln!("[iara-serve] model loaded, ready for inference");
    } else {
        eprintln!("[iara-serve] no model loaded, /v1/ endpoints will return 503");
    }

    let (tx, rx) = std::sync::mpsc::sync_channel::<(TcpStream, HttpRequest)>(64);
    let readers = Arc::new(AtomicUsize::new(0));
    let (limits, key, origin) = (config.limits.clone(), config.api_key.clone(), config.allow_origin.clone());
    std::thread::spawn(move || {
        let check = ServerConfig { host: String::new(), port: 0, api_key: key, allow_origin: origin, limits: limits.clone() };
        let check = Arc::new(check);
        for conn in listener.incoming() {
            let Ok(mut tcp) = conn else { continue };
            if readers.fetch_add(1, Ordering::SeqCst) >= MAX_READERS {
                readers.fetch_sub(1, Ordering::SeqCst);
                let _ = tcp.write_all(&error_response(503, "Service Unavailable", "too many connections").to_bytes());
                continue;
            }
            let (tx, readers, check) = (tx.clone(), readers.clone(), check.clone());
            std::thread::spawn(move || {
                let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = tcp.set_write_timeout(Some(Duration::from_secs(30)));
                let deadline = std::time::Instant::now() + check.limits.read_time;
                let outcome = crate::brasa_server::read_request(&mut tcp, &check.limits, deadline)
                    .and_then(|r| check_client(&r, &check, loopback).map(|_| r));
                readers.fetch_sub(1, Ordering::SeqCst);
                match outcome {
                    Err((code, m)) => {
                        let reason = match code { 400 => "Bad Request", 401 => "Unauthorized", 403 => "Forbidden", 408 => "Request Timeout",
                            413 => "Payload Too Large", 431 => "Request Header Fields Too Large", _ => "Not Implemented" };
                        let _ = tcp.write_all(&error_response(code, reason, m).to_bytes());
                    }
                    Ok(r) => {
                        let req = HttpRequest {
                            method: Method::parse(&r.method), path: r.path, version: "HTTP/1.1".into(),
                            headers: r.headers.into_iter().collect(), body: r.body,
                        };
                        if let Err(std::sync::mpsc::TrySendError::Full((mut tcp, _))) = tx.try_send((tcp, req)) {
                            let _ = tcp.write_all(&error_response(429, "Too Many Requests", "busy: too many requests are waiting").to_bytes());
                        }
                    }
                }
            });
        }
    });

    for (tcp, req) in rx {
        answer(tcp, req, model.as_deref_mut());
    }
    Ok(())
}

/// One request of the [`serve`] loop. Returns whether it panicked.
pub fn answer(tcp: TcpStream, req: HttpRequest, model: Option<&mut ModelServer>) -> bool {
    answer_with(tcp, req, model, handle_client)
}

/// [`answer`] with another handler (tests inject a panic). A panic gives that client a 500;
/// then the engine is reset and checked, and only when that fails does the server answer
/// `/health` and generations with 503 until a restart.
pub fn answer_with(
    tcp: TcpStream,
    req: HttpRequest,
    mut model: Option<&mut ModelServer>,
    handler: impl FnOnce(TcpStream, HttpRequest, Option<&mut ModelServer>),
) -> bool {
    let failed = answer_guarded(tcp, |tcp| handler(tcp, req, model.as_deref_mut()));
    if failed {
        if let Some(m) = model.as_deref_mut() {
            if m.forget_after_failure() {
                eprintln!("[iara-serve] the engine reset after the failed request; serving goes on");
            } else {
                eprintln!("[iara-serve] /health and generations answer 503 until a restart");
            }
        }
    }
    failed
}

/// Run one request; a panic in it (an engine `assert!`, a HIP error) is caught
/// and the client gets a 500 instead of the whole server ending. A streamed
/// answer that already began ends without `[DONE]` and with that error after it.
/// Returns whether the request panicked.
fn answer_guarded(tcp: TcpStream, f: impl FnOnce(TcpStream)) -> bool {
    let reply = tcp.try_clone().ok();
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(tcp))).is_ok() {
        return false;
    }
    eprintln!("[iara-serve] a request panicked; that client got a 500");
    if let Some(mut s) = reply {
        let _ = s.write_all(&error_response(500, "Internal Server Error", "the model failed on this request").to_bytes());
    }
    true
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// The server has no login: other machines only with an explicit address.
    #[test]
    fn listens_on_this_machine_by_default() {
        let c = ServerConfig::default();
        assert!(c.host.parse::<std::net::IpAddr>().unwrap().is_loopback());
    }

    /// A panic while answering (before: it unwound out of `serve` and ended the
    /// process, so every client got nothing) gives that client a 500, and the
    /// next request is still answered.
    #[test]
    fn a_panic_in_a_request_answers_500_and_the_server_goes_on() {
        use std::io::Read;
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        for (boom, want) in [(true, "HTTP/1.1 500"), (false, "HTTP/1.1 200")] {
            let mut client = TcpStream::connect(addr).unwrap();
            let (server_side, _) = listener.accept().unwrap();
            let failed = answer_guarded(server_side, |mut tcp| {
                assert!(!boom, "context of 2048 tokens is full");
                let _ = tcp.write_all(&handle_health().to_bytes());
            });
            assert_eq!(failed, boom);
            let mut got = String::new();
            client.read_to_string(&mut got).unwrap();
            assert!(got.starts_with(want), "{got}");
        }
    }

    #[test]
    fn json_escape_basic() {
        assert_eq!(json_escape("hello"), "hello");
        assert_eq!(json_escape(r#"say "hi""#), r#"say \"hi\""#);
        assert_eq!(json_escape("line\nnew"), "line\\nnew");
        assert_eq!(json_escape("tab\there"), "tab\\there");
    }

    #[test]
    fn json_get_string_basic() {
        let json = r#"{"model": "gpt-4", "prompt": "hello", "temperature": 0.7}"#;
        assert_eq!(json_get_string(json, "model"), Some("gpt-4".to_string()));
        assert_eq!(json_get_string(json, "prompt"), Some("hello".to_string()));
        assert_eq!(json_get_string(json, "temperature"), Some("0.7".to_string()));
        assert_eq!(json_get_string(json, "missing"), None);
    }

    #[test]
    fn json_get_string_with_escaped_quotes() {
        // HI-11: Escaped quotes in string values.
        let json = r#"{"prompt": "say \"hello\" to them", "note": "back\\slash"}"#;
        assert_eq!(
            json_get_string(json, "prompt"),
            Some("say \"hello\" to them".to_string())
        );
        assert_eq!(
            json_get_string(json, "note"),
            Some("back\\slash".to_string())
        );
    }

    #[test]
    fn json_get_string_with_escape_sequences() {
        let json = r#"{"text": "line1\nline2\ttab"}"#;
        assert_eq!(
            json_get_string(json, "text"),
            Some("line1\nline2\ttab".to_string())
        );
    }

    #[test]
    fn json_get_number() {
        let json = r#"{"max_tokens": 128, "temperature": 0.5, "seed": 42}"#;
        assert_eq!(json_get_usize(json, "max_tokens"), Some(128));
        assert_eq!(json_get_f32(json, "temperature"), Some(0.5));
        assert_eq!(json_get_u64(json, "seed"), Some(42));
    }

    #[test]
    fn json_get_array_basic() {
        let json = r#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        let arr = json_get_array(json, "messages").unwrap();
        assert!(arr.starts_with('['));
        assert!(arr.ends_with(']'));
        assert!(arr.contains("user"));
    }

    #[test]
    fn json_split_array_objects_basic() {
        let arr = r#"[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]"#;
        let objs = json_split_array_objects(arr);
        assert_eq!(objs.len(), 2);
        assert!(objs[0].contains("user"));
        assert!(objs[1].contains("assistant"));
    }

    #[test]
    fn json_split_array_nested() {
        // Nested objects should not confuse the splitter.
        let arr = r#"[{"a":{"b":1}},{"c":2}]"#;
        let objs = json_split_array_objects(arr);
        assert_eq!(objs.len(), 2);
    }

    #[test]
    fn route_health() {
        let req = HttpRequest {
            method: Method::Get,
            path: "/health".to_string(),
            version: "HTTP/1.1".to_string(),
            headers: HashMap::new(),
            body: Vec::new(),
        };
        let resp = route(&req, None);
        assert_eq!(resp.status, 200);
        let body = String::from_utf8_lossy(&resp.body);
        assert!(body.contains("\"status\":\"ok\""));
        assert!(body.contains("\"version\":\"0.1.0\""));
    }

    #[test]
    fn route_completions_no_model() {
        let body = r#"{"model":"iara-0.1","prompt":"Hello","max_tokens":10}"#;
        let req = HttpRequest {
            method: Method::Post,
            path: "/v1/completions".to_string(),
            version: "HTTP/1.1".to_string(),
            headers: HashMap::new(),
            body: body.as_bytes().to_vec(),
        };
        let resp = route(&req, None);
        assert_eq!(resp.status, 503);
        let body = String::from_utf8_lossy(&resp.body);
        assert!(body.contains("no model loaded"));
    }

    #[test]
    fn route_chat_completions_no_model() {
        let body = r#"{"model":"iara-0.1","messages":[{"role":"user","content":"Hi"}]}"#;
        let req = HttpRequest {
            method: Method::Post,
            path: "/v1/chat/completions".to_string(),
            version: "HTTP/1.1".to_string(),
            headers: HashMap::new(),
            body: body.as_bytes().to_vec(),
        };
        let resp = route(&req, None);
        assert_eq!(resp.status, 503);
        let body_str = String::from_utf8_lossy(&resp.body);
        assert!(body_str.contains("no model loaded"));
    }

    #[test]
    fn route_not_found() {
        let req = HttpRequest {
            method: Method::Get,
            path: "/nonexistent".to_string(),
            version: "HTTP/1.1".to_string(),
            headers: HashMap::new(),
            body: Vec::new(),
        };
        let resp = route(&req, None);
        assert_eq!(resp.status, 404);
    }

    #[test]
    fn route_options_cors() {
        let req = HttpRequest {
            method: Method::Options,
            path: "/v1/completions".to_string(),
            version: "HTTP/1.1".to_string(),
            headers: HashMap::new(),
            body: Vec::new(),
        };
        let resp = route(&req, None);
        assert_eq!(resp.status, 204);
        let has_cors = resp.headers.iter().any(|(k, v)| {
            *k == "Access-Control-Allow-Origin" && v == "*"
        });
        assert!(has_cors);
    }

    #[test]
    fn http_response_serialise() {
        let resp = HttpResponse::json(200, "OK", r#"{"ok":true}"#);
        let bytes = resp.to_bytes();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(text.contains("Content-Type: application/json"));
        assert!(text.contains(r#"{"ok":true}"#));
    }

    #[test]
    fn json_get_bool_basic() {
        let json = r#"{"stream": true, "verbose": false}"#;
        assert_eq!(json_get_bool(json, "stream"), Some(true));
        assert_eq!(json_get_bool(json, "verbose"), Some(false));
        assert_eq!(json_get_bool(json, "missing"), None);
    }

    #[test]
    fn chat_template_chatml() {
        let msgs = vec![
            ("user".to_string(), "Hello!".to_string()),
        ];
        let template = ChatTemplate::ChatMl;
        let prompt = template.apply(&msgs);
        assert!(prompt.contains("<|im_start|>system\nYou are a helpful assistant.<|im_end|>"));
        assert!(prompt.contains("<|im_start|>user\nHello!<|im_end|>"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn chat_template_chatml_with_system() {
        let msgs = vec![
            ("system".to_string(), "Be concise.".to_string()),
            ("user".to_string(), "Hi".to_string()),
        ];
        let template = ChatTemplate::ChatMl;
        let prompt = template.apply(&msgs);
        assert!(prompt.contains("<|im_start|>system\nBe concise.<|im_end|>"));
        assert!(!prompt.contains("You are a helpful assistant"));
    }

    #[test]
    fn chat_template_qwen3() {
        let msgs = vec![("user".to_string(), "Oi".to_string())];
        let on = ChatTemplate::for_request("qwen3", "{}").apply(&msgs);
        assert_eq!(on, "<|im_start|>user\nOi<|im_end|>\n<|im_start|>assistant\n");
        let off = ChatTemplate::for_request("qwen3", r#"{"enable_thinking": false}"#).apply(&msgs);
        assert_eq!(off, format!("{on}<think>\n\n</think>\n\n"));
    }

    #[test]
    fn chat_template_llama() {
        let msgs = vec![
            ("system".to_string(), "You are helpful.".to_string()),
            ("user".to_string(), "Hi".to_string()),
        ];
        let template = ChatTemplate::Llama;
        let prompt = template.apply(&msgs);
        assert!(prompt.contains("[INST]"));
        assert!(prompt.contains("<<SYS>>"));
        assert!(prompt.contains("You are helpful."));
        assert!(prompt.contains("[/INST]"));
    }

    #[test]
    fn chat_template_detect_model_type() {
        assert!(matches!(ChatTemplate::from_model_type("qwen2"), ChatTemplate::ChatMl));
        assert!(matches!(ChatTemplate::from_model_type("llama"), ChatTemplate::Llama));
        assert!(matches!(ChatTemplate::from_model_type("unknown"), ChatTemplate::ChatMl));
    }

    #[test]
    fn json_parse_speculative_params() {
        // n_draft present
        let body = r#"{"model":"qwen","prompt":"hi","n_draft":4,"draft_layers":6}"#;
        assert_eq!(json_get_usize(body, "n_draft"), Some(4));
        assert_eq!(json_get_usize(body, "draft_layers"), Some(6));

        // n_draft absent -> normal generation
        let body2 = r#"{"model":"qwen","prompt":"hi","max_tokens":50}"#;
        assert_eq!(json_get_usize(body2, "n_draft"), None);
        assert_eq!(json_get_usize(body2, "draft_layers"), None);
    }

    #[test]
    fn parse_messages_basic() {
        let body = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"yo"}]}"#;
        let msgs = chat_messages(&crate::json::Json::parse(body).unwrap()).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].0, "user");
        assert_eq!(msgs[0].1, "hi");
        assert_eq!(msgs[1].0, "assistant");
        assert_eq!(msgs[1].1, "yo");
        // Escapes are decoded (the old reader kept \u00e9 as text).
        let m = chat_messages(&crate::json::Json::parse(r#"{"messages":[{"role":"user","content":"caf\u00e9"}]}"#).unwrap()).unwrap();
        assert_eq!(m[0].1, "café");
        for bad in [r#"{"messages":[]}"#, r#"{"messages":[{"role":"tool","content":"x"}]}"#, r#"{"messages":[{"role":"user","content":3}]}"#] {
            assert!(chat_messages(&crate::json::Json::parse(bad).unwrap()).is_err(), "{bad}");
        }
    }

    #[test]
    fn json_get_array_with_braces_in_strings() {
        // Braces inside string values must not confuse bracket matching.
        let json = r#"{"messages":[{"role":"user","content":"print {x} and [y]"}]}"#;
        let arr = json_get_array(json, "messages").unwrap();
        let objs = json_split_array_objects(&arr);
        assert_eq!(objs.len(), 1);
        let content = json_get_string(&objs[0], "content").unwrap();
        assert_eq!(content, "print {x} and [y]");
    }

    #[test]
    fn json_split_array_with_braces_in_strings() {
        // Escaped quotes and braces inside strings.
        let arr = r#"[{"a":"val with {braces}"},{"b":"and [brackets]"}]"#;
        let objs = json_split_array_objects(arr);
        assert_eq!(objs.len(), 2);
        assert_eq!(json_get_string(&objs[0], "a").unwrap(), "val with {braces}");
        assert_eq!(json_get_string(&objs[1], "b").unwrap(), "and [brackets]");
    }

    #[test]
    fn json_split_array_with_escaped_quotes() {
        // Escaped quotes should not prematurely end string tracking.
        let arr = r#"[{"a":"say \"hello\" {world}"},{"b":2}]"#;
        let objs = json_split_array_objects(arr);
        assert_eq!(objs.len(), 2);
        assert_eq!(json_get_string(&objs[0], "a").unwrap(), "say \"hello\" {world}");
    }

    fn checked(headers: &[(&str, &str)]) -> crate::brasa_server::Request {
        crate::brasa_server::Request {
            method: "POST".into(),
            path: "/v1/completions".into(),
            headers: headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            body: Vec::new(),
        }
    }

    /// Without a key only requests for localhost on a loopback address; with a key,
    /// only the key; web pages of other origins never.
    #[test]
    fn who_may_ask() {
        let open = ServerConfig::default();
        assert!(check_client(&checked(&[("host", "127.0.0.1:8080")]), &open, true).is_ok());
        assert_eq!(check_client(&checked(&[("host", "evil.example:8080")]), &open, true).unwrap_err().0, 403);
        assert_eq!(check_client(&checked(&[("host", "localhost"), ("origin", "http://evil.example")]), &open, true).unwrap_err().0, 403);
        let locked = ServerConfig { api_key: Some("0123456789abcdef".into()), ..Default::default() };
        assert_eq!(check_client(&checked(&[("host", "localhost")]), &locked, false).unwrap_err().0, 401);
        assert_eq!(check_client(&checked(&[("authorization", "Bearer 0123456789abcdeX")]), &locked, false).unwrap_err().0, 401);
        assert!(check_client(&checked(&[("authorization", "Bearer 0123456789abcdef")]), &locked, false).is_ok());
    }
}
