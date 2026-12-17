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

/// Parse messages from JSON array into (role, content) pairs.
fn parse_messages(body: &str) -> Vec<(String, String)> {
    let messages_raw = json_get_array(body, "messages").unwrap_or_else(|| "[]".to_string());
    let message_objects = json_split_array_objects(&messages_raw);
    message_objects
        .iter()
        .map(|obj| {
            let role = json_get_string(obj, "role").unwrap_or_else(|| "user".to_string());
            let content = json_get_string(obj, "content").unwrap_or_default();
            (role, content)
        })
        .collect()
}

// ── Streaming handlers ─────────────────────────────────────────────────────

/// M23: Maximum allowed `max_tokens` value (absolute cap).
const MAX_TOKENS_HARD_LIMIT: usize = 8192;
/// M23: Default `max_tokens` when not specified by the client.
const MAX_TOKENS_DEFAULT: usize = 4096;

/// Handle POST /v1/completions with stream=true (SSE).
fn handle_completions_stream(
    body: &str,
    model: &mut ModelServer,
    stream: &mut TcpStream,
) -> std::io::Result<()> {
    let model_name = json_get_string(body, "model").unwrap_or_else(|| "iara-0.1".to_string());
    let max_tokens = json_get_usize(body, "max_tokens")
        .unwrap_or(MAX_TOKENS_DEFAULT)
        .min(MAX_TOKENS_HARD_LIMIT);
    let temperature = json_get_f32(body, "temperature").unwrap_or(0.7);
    let top_p_val = json_get_f32(body, "top_p").unwrap_or(0.9);
    let top_k_val = json_get_usize(body, "top_k").unwrap_or(40);
    let seed = json_get_u64(body, "seed").unwrap_or(42);
    let prompt = json_get_string(body, "prompt").unwrap_or_default();

    let config = GenerateConfig {
        max_tokens,
        temperature,
        top_k: top_k_val,
        top_p: top_p_val,
        seed,
        stop_token: None,
        lookup: json_get_bool(body, "lookup").unwrap_or(true),
    };

    write_sse_headers(stream)?;

    let model_name_escaped = json_escape(&model_name);
    let mut tcp = stream.try_clone()?;

    model.complete_streaming(&prompt, &config, |piece| {
        let escaped = json_escape(piece);
        let event = format!(
            r#"{{"id":"cmpl-iara-001","object":"text_completion","created":0,"model":"{model}","choices":[{{"text":"{text}","index":0,"logprobs":null,"finish_reason":null}}]}}"#,
            model = model_name_escaped,
            text = escaped,
        );
        write_sse_event(&mut tcp, &event).is_ok()
    });

    write_sse_event(stream, "[DONE]")?;
    Ok(())
}

/// Handle POST /v1/chat/completions with stream=true (SSE).
fn handle_chat_completions_stream(
    body: &str,
    model: &mut ModelServer,
    stream: &mut TcpStream,
) -> std::io::Result<()> {
    let model_name = json_get_string(body, "model").unwrap_or_else(|| "iara-0.1".to_string());
    let max_tokens = json_get_usize(body, "max_tokens")
        .unwrap_or(MAX_TOKENS_DEFAULT)
        .min(MAX_TOKENS_HARD_LIMIT);
    let temperature = json_get_f32(body, "temperature").unwrap_or(0.7);
    let top_p_val = json_get_f32(body, "top_p").unwrap_or(0.9);
    let top_k_val = json_get_usize(body, "top_k").unwrap_or(40);
    let seed = json_get_u64(body, "seed").unwrap_or(42);

    let messages = parse_messages(body);
    let template = ChatTemplate::for_model(model, body);
    let prompt = template.apply(&messages);

    let stop_token = model.chat_stop_token();

    let config = GenerateConfig {
        max_tokens,
        temperature,
        top_k: top_k_val,
        top_p: top_p_val,
        seed,
        stop_token,
        lookup: json_get_bool(body, "lookup").unwrap_or(true),
    };

    write_sse_headers(stream)?;

    let model_name_escaped = json_escape(&model_name);
    let mut tcp = stream.try_clone()?;

    model.complete_streaming(&prompt, &config, |piece| {
        let escaped = json_escape(piece);
        let event = format!(
            r#"{{"id":"chatcmpl-iara-001","object":"chat.completion.chunk","created":0,"model":"{model}","choices":[{{"index":0,"delta":{{"content":"{content}"}},"finish_reason":null}}]}}"#,
            model = model_name_escaped,
            content = escaped,
        );
        write_sse_event(&mut tcp, &event).is_ok()
    });

    write_sse_event(stream, "[DONE]")?;
    Ok(())
}

// ── Route handlers ──────────────────────────────────────────────────────────

/// Handle GET /health.
fn handle_health() -> HttpResponse {
    HttpResponse::json(200, "OK", r#"{"status":"ok","version":"0.1.0"}"#)
}

/// Handle POST /v1/completions (OpenAI-compatible).
///
/// Expected body:
/// ```json
/// {
///   "model": "iara-0.1",
///   "prompt": "Hello, world!",
///   "max_tokens": 128,
///   "temperature": 0.7,
///   "top_p": 0.9,
///   "seed": 42
/// }
/// ```
fn handle_completions(body: &str, model: Option<&mut ModelServer>) -> HttpResponse {
    let prompt = json_get_string(body, "prompt").unwrap_or_default();
    let model_name = json_get_string(body, "model").unwrap_or_else(|| "iara-0.1".to_string());
    let max_tokens = json_get_usize(body, "max_tokens")
        .unwrap_or(MAX_TOKENS_DEFAULT)
        .min(MAX_TOKENS_HARD_LIMIT);
    let temperature = json_get_f32(body, "temperature").unwrap_or(0.7);
    let top_p_val = json_get_f32(body, "top_p").unwrap_or(0.9);
    let top_k_val = json_get_usize(body, "top_k").unwrap_or(40);
    let seed = json_get_u64(body, "seed").unwrap_or(42);
    let n_draft = json_get_usize(body, "n_draft");

    let model = match model {
        Some(m) => m,
        None => {
            return HttpResponse::json(
                503,
                "Service Unavailable",
                r#"{"error":{"message":"no model loaded","type":"server_error"}}"#,
            );
        }
    };

    let config = GenerateConfig {
        max_tokens,
        temperature,
        top_k: top_k_val,
        top_p: top_p_val,
        seed,
        stop_token: None,
        lookup: json_get_bool(body, "lookup").unwrap_or(true),
    };

    if let Some(nd) = n_draft {
        let draft_layers = json_get_usize(body, "draft_layers");
        let result = model.complete_speculative(&prompt, &config, nd, draft_layers);
        let text_escaped = json_escape(&result.text);
        let finish = if result.completion_tokens >= max_tokens { "length" } else { "stop" };
        let total = result.prompt_tokens + result.completion_tokens;
        let accept_rate = if result.total_drafted > 0 {
            result.total_accepted as f64 / result.total_drafted as f64
        } else { 0.0 };

        let response = format!(
            concat!(
                r#"{{"id":"cmpl-iara-001","object":"text_completion","created":0,"model":"{model}","#,
                r#""choices":[{{"text":"{text}","index":0,"logprobs":null,"finish_reason":"{finish}"}}],"#,
                r#""usage":{{"prompt_tokens":{pt},"completion_tokens":{ct},"total_tokens":{tt}}},"#,
                r#""speculative":{{"drafted":{drafted},"accepted":{accepted},"accept_rate":{rate:.2}}}}}"#,
            ),
            model = json_escape(&model_name),
            text = text_escaped,
            finish = finish,
            pt = result.prompt_tokens,
            ct = result.completion_tokens,
            tt = total,
            drafted = result.total_drafted,
            accepted = result.total_accepted,
            rate = accept_rate,
        );
        HttpResponse::json(200, "OK", &response)
    } else {
        let result = model.complete(&prompt, &config);
        let text_escaped = json_escape(&result.text);
        let finish = if result.completion_tokens >= max_tokens { "length" } else { "stop" };
        let total = result.prompt_tokens + result.completion_tokens;

        let response = format!(
            concat!(
                r#"{{"id":"cmpl-iara-001","object":"text_completion","created":0,"model":"{model}","#,
                r#""choices":[{{"text":"{text}","index":0,"logprobs":null,"finish_reason":"{finish}"}}],"#,
                r#""usage":{{"prompt_tokens":{pt},"completion_tokens":{ct},"total_tokens":{tt}}}}}"#,
            ),
            model = json_escape(&model_name),
            text = text_escaped,
            finish = finish,
            pt = result.prompt_tokens,
            ct = result.completion_tokens,
            tt = total,
        );
        HttpResponse::json(200, "OK", &response)
    }
}

/// Handle POST /v1/chat/completions (OpenAI-compatible).
///
/// Expected body:
/// ```json
/// {
///   "model": "iara-0.1",
///   "messages": [
///     {"role": "user", "content": "Hello!"}
///   ],
///   "max_tokens": 128,
///   "temperature": 0.7
/// }
/// ```
fn handle_chat_completions(body: &str, model: Option<&mut ModelServer>) -> HttpResponse {
    let model_name = json_get_string(body, "model").unwrap_or_else(|| "iara-0.1".to_string());
    let max_tokens = json_get_usize(body, "max_tokens")
        .unwrap_or(MAX_TOKENS_DEFAULT)
        .min(MAX_TOKENS_HARD_LIMIT);
    let temperature = json_get_f32(body, "temperature").unwrap_or(0.7);
    let top_p_val = json_get_f32(body, "top_p").unwrap_or(0.9);
    let top_k_val = json_get_usize(body, "top_k").unwrap_or(40);
    let seed = json_get_u64(body, "seed").unwrap_or(42);

    let model = match model {
        Some(m) => m,
        None => {
            return HttpResponse::json(
                503,
                "Service Unavailable",
                r#"{"error":{"message":"no model loaded","type":"server_error"}}"#,
            );
        }
    };

    // Use the same ChatTemplate dispatch as the streaming path.
    let messages = parse_messages(body);
    let template = ChatTemplate::for_model(model, body);
    let prompt = template.apply(&messages);

    let stop_token = model.chat_stop_token();

    let config = GenerateConfig {
        max_tokens,
        temperature,
        top_k: top_k_val,
        top_p: top_p_val,
        seed,
        stop_token,
        lookup: json_get_bool(body, "lookup").unwrap_or(true),
    };

    let result = model.complete(&prompt, &config);
    let content_escaped = json_escape(&result.text);
    let stopped = stop_token.is_some() && result.completion_tokens < max_tokens;
    let finish = if stopped { "stop" } else { "length" };
    let total = result.prompt_tokens + result.completion_tokens;

    let response = format!(
        concat!(
            r#"{{"id":"chatcmpl-iara-001","object":"chat.completion","created":0,"model":"{model}","#,
            r#""choices":[{{"index":0,"message":{{"role":"assistant","content":"{content}"}},"finish_reason":"{finish}"}}],"#,
            r#""usage":{{"prompt_tokens":{pt},"completion_tokens":{ct},"total_tokens":{tt}}}}}"#,
        ),
        model = json_escape(&model_name),
        content = content_escaped,
        finish = finish,
        pt = result.prompt_tokens,
        ct = result.completion_tokens,
        tt = total,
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
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
        }
    }
}

/// Handle a single client connection.
fn handle_client(mut stream: TcpStream, model: Option<&mut ModelServer>) {
    let peer = stream
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "unknown".to_string());

    match parse_request(&mut stream) {
        Some(req) => {
            eprintln!("[iara-serve] {} {} {} (from {})",
                      format!("{:?}", req.method), req.path, req.version, peer);

            let body_str = String::from_utf8_lossy(&req.body).to_string();
            let wants_stream = json_get_bool(&body_str, "stream").unwrap_or(false);

            if wants_stream && req.method == Method::Post {
                match (req.path.as_str(), model) {
                    ("/v1/completions", Some(m)) => {
                        if let Err(e) = handle_completions_stream(&body_str, m, &mut stream) {
                            eprintln!("[iara-serve] stream error: {e}");
                        }
                    }
                    ("/v1/chat/completions", Some(m)) => {
                        if let Err(e) = handle_chat_completions_stream(&body_str, m, &mut stream) {
                            eprintln!("[iara-serve] stream error: {e}");
                        }
                    }
                    (_, None) => {
                        let resp = HttpResponse::json(
                            503,
                            "Service Unavailable",
                            r#"{"error":{"message":"no model loaded","type":"server_error"}}"#,
                        );
                        let _ = stream.write_all(&resp.to_bytes());
                    }
                    _ => {
                        let resp = HttpResponse::json(
                            404,
                            "Not Found",
                            r#"{"error":{"message":"not found","type":"invalid_request_error"}}"#,
                        );
                        let _ = stream.write_all(&resp.to_bytes());
                    }
                }
            } else {
                let resp = route(&req, model);
                if let Err(e) = stream.write_all(&resp.to_bytes()) {
                    eprintln!("[iara-serve] write error: {e}");
                }
            }
        }
        None => {
            eprintln!("[iara-serve] malformed request from {peer}");
        }
    }
}

/// Start the HTTP server. Blocks the calling thread.
///
/// Accepts connections sequentially (one at a time). For production use,
/// spawn threads or use an async runtime.
pub fn serve(config: &ServerConfig, mut model: Option<&mut ModelServer>) -> std::io::Result<()> {
    let listener = TcpListener::bind((config.host.as_str(), config.port))?;
    let addr = listener.local_addr()?;
    eprintln!("[iara-serve] listening on {addr}");

    if model.is_some() {
        eprintln!("[iara-serve] model loaded, ready for inference");
    } else {
        eprintln!("[iara-serve] no model loaded, /v1/ endpoints will return 503");
    }

    // CR-8: Reborrow directly — no raw pointer needed for single-threaded loop.
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                handle_client(s, model.as_deref_mut());
            }
            Err(e) => {
                eprintln!("[iara-serve] accept error: {e}");
            }
        }
    }

    Ok(())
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
        let msgs = parse_messages(body);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].0, "user");
        assert_eq!(msgs[0].1, "hi");
        assert_eq!(msgs[1].0, "assistant");
        assert_eq!(msgs[1].1, "yo");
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
}
