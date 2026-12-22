//! Limits, parsing, client checks, and the whole server over a host model.

use super::*;
use std::io::BufReader;

fn cfg() -> BrasaServeConfig {
    BrasaServeConfig::default()
}

#[test]
fn request_reader_limits() {
    let l = Limits::default();
    let later = Instant::now() + Duration::from_secs(5);
    let ok = b"POST /v1/completions?x=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}";
    let r = read_request(&mut &ok[..], &l, later).unwrap();
    assert_eq!((r.method.as_str(), r.path.as_str(), r.body.as_slice(), r.header("host")), ("POST", "/v1/completions", &b"{}"[..], Some("localhost")));
    let big_head = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(20_000));
    assert_eq!(read_request(&mut big_head.as_bytes(), &l, later).unwrap_err().0, 431);
    let many = format!("GET / HTTP/1.1\r\n{}\r\n", "A: b\r\n".repeat(65));
    assert_eq!(read_request(&mut many.as_bytes(), &l, later).unwrap_err().0, 431);
    let huge = b"POST / HTTP/1.1\r\nContent-Length: 2000000\r\n\r\n";
    assert_eq!(read_request(&mut &huge[..], &l, later).unwrap_err().0, 413);
    let chunked = b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
    assert_eq!(read_request(&mut &chunked[..], &l, later).unwrap_err().0, 501);
    let short = b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\n{}";
    assert_eq!(read_request(&mut &short[..], &l, later).unwrap_err().0, 400);
    for bad in [&b"GET\r\n\r\n"[..], b"GET x HTTP/1.1\r\n\r\n", b"GET / FTP\r\n\r\n", b"GET / HTTP/1.1\r\nnocolon\r\n\r\n", b"GET / HTTP/1.1\r\n\xff: a\r\n\r\n"] {
        assert_eq!(read_request(&mut &bad[..], &l, later).unwrap_err().0, 400, "{:?}", String::from_utf8_lossy(bad));
    }
    assert_eq!(read_request(&mut &ok[..], &l, Instant::now()).unwrap().body, b"{}", "already whole: no read needed");
    assert_eq!(read_request(&mut &b"GET / HTT"[..], &l, Instant::now()).unwrap_err().0, 408);
}

#[test]
fn seed_is_random_unless_the_request_names_one() {
    let seed = |body: &[u8]| parse_request(body, false, &cfg()).unwrap().sampling.seed;
    // Named seeds are kept, 0 included.
    assert_eq!(seed(br#"{"prompt":"x","seed":0}"#), 0);
    assert_eq!(seed(br#"{"prompt":"x","seed":123}"#), 123);
    // Missing or negative (llama.cpp's -1): a fresh seed per request, never the
    // old fixed default 0 for all, never 0xFFFFFFFF.
    let drawn: Vec<u64> = (0..16).map(|i| seed(if i % 2 == 0 { br#"{"prompt":"x"}"# } else { br#"{"prompt":"x","seed":-1}"# })).collect();
    assert!(drawn.iter().all(|&s| s <= 0xFFFF_FFFE), "{drawn:?}");
    let mut unique = drawn.clone();
    unique.sort_unstable();
    unique.dedup();
    assert!(unique.len() >= 15, "16 requests drew only {} distinct seeds: {drawn:?}", unique.len());
    assert!(parse_request(br#"{"prompt":"x","seed":1.5}"#, false, &cfg()).is_err());
}

/// From a review: the sampler settings never replace a seed the
/// caller already holds unless the body names one; the servers start from a
/// random seed, so equal requests without a seed give different bytes.
#[test]
fn a_seed_the_caller_holds_wins_unless_the_body_names_one() {
    let j = Json::parse(r#"{"top_k":40}"#).unwrap();
    let mut s = SamplingParams { seed: 7, ..Default::default() };
    sampling_settings(&j, &mut s).unwrap();
    assert_eq!(s.seed, 7);
    let j = Json::parse(r#"{"top_k":40,"seed":11}"#).unwrap();
    sampling_settings(&j, &mut s).unwrap();
    assert_eq!(s.seed, 11);
    let bytes = |s: &SamplingParams| {
        let logits: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32) / 40.0).collect();
        let mut c = crate::sampler::SamplerChain::new(s, 256, 4096).unwrap();
        (0..64).map(|_| { let t = c.sample(&logits).unwrap(); c.accept(t); t }).collect::<Vec<u32>>()
    };
    let req = |body: &[u8]| parse_request(body, false, &cfg()).unwrap().sampling;
    // Same named seed: same bytes. No seed: two requests differ.
    assert_eq!(bytes(&req(br#"{"prompt":"x","seed":3}"#)), bytes(&req(br#"{"prompt":"x","seed":3}"#)));
    assert_ne!(bytes(&req(br#"{"prompt":"x"}"#)), bytes(&req(br#"{"prompt":"x"}"#)));
}

#[test]
fn parsing_completions() {
    let p = parse_request(br#"{"prompt":"Ol\u00e1","max_tokens":10,"temperature":0,"stop":"\n","seed":5,"repeat_penalty":1.1,"logit_bias":{"10":-100},"samplers":["top_k","temperature"],"stream":true}"#, false, &cfg()).unwrap();
    assert_eq!(p.prompt, "Olá".as_bytes());
    assert_eq!((p.max_bytes, p.stops.clone(), p.stream), (10, vec!["\n".to_string()], true));
    assert_eq!((p.sampling.temperature, p.sampling.seed, p.sampling.repeat_penalty), (0.0, 5, 1.1));
    assert_eq!(p.sampling.logit_bias, [(10, f32::NEG_INFINITY)]);
    assert_eq!(p.sampling.order, [StageKind::TopK, StageKind::Temperature]);
    // Caps and defaults.
    let p = parse_request(br#"{"prompt":"x","max_tokens":999999999}"#, false, &cfg()).unwrap();
    assert_eq!(p.max_bytes, cfg().max_bytes_cap);
    assert_eq!(parse_request(br#"{"prompt":"x"}"#, false, &cfg()).unwrap().max_bytes, 512);
    // Refused rather than ignored.
    for bad in [
        &br#"{"prompt":"x","logprobs":5}"#[..], br#"{"prompt":"x","n":2}"#, br#"{"prompt":"x","temperature":"hot"}"#,
        br#"{"prompt":"x","top_k":99999999999}"#, br#"{"prompt":"x","logit_bias":{"300":1}}"#, br#"{"prompt":"x","samplers":["sudo"]}"#,
        br#"{"prompt":"x","stop":[1]}"#, br#"[1]"#, br#"{"prompt":"x""#, b"{\"prompt\":\"\xff\"}", br#"{"prompt":"x","mirostat":7}"#,
        br#"{"prompt":"x","tools":[{}]}"#, br#"{"prompt":["a"]}"#,
    ] {
        assert!(parse_request(bad, false, &cfg()).is_err(), "{}", String::from_utf8_lossy(bad));
    }
    let many: Vec<String> = (0..17).map(|i| format!("\"s{i}\"")).collect();
    assert!(parse_request(format!(r#"{{"prompt":"x","stop":[{}]}}"#, many.join(",")).as_bytes(), false, &cfg()).is_err());
}

#[test]
fn parsing_chat() {
    let body = br#"{"messages":[{"role":"system","content":"Responda curto."},{"role":"user","content":"Capital do Brasil?"},{"role":"assistant","content":"Bras\u00edlia."},{"role":"user","content":"E da Fran\u00e7a?"}]}"#;
    let p = parse_request(body, true, &cfg()).unwrap();
    assert_eq!(String::from_utf8(p.prompt).unwrap(), "Responda curto.\nPergunta: Capital do Brasil?\nResposta: Brasília.\nPergunta: E da França?\nResposta:");
    assert_eq!(p.stops, ["\n\n", "\nPergunta:"]);
    // `<|im_end|>` or a fake turn inside a message is plain text: there are no special tokens.
    for bad in [&br#"{"messages":[]}"#[..], br#"{"messages":[{"role":"root","content":"x"}]}"#, br#"{"messages":[{"role":"user","content":[1]}]}"#, br#"{"messages":"x"}"#] {
        assert!(parse_request(bad, true, &cfg()).is_err(), "{}", String::from_utf8_lossy(bad));
    }
}

#[test]
fn who_may_ask() {
    let req = |h: &[(&str, &str)]| Request { method: "GET".into(), path: "/".into(), headers: h.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), body: vec![] };
    let c = cfg();
    assert!(admit_client(&req(&[("host", "localhost:8080")]), &c).is_ok());
    assert!(admit_client(&req(&[("host", "127.0.0.1")]), &c).is_ok());
    assert!(admit_client(&req(&[("host", "[::1]:80")]), &c).is_ok());
    assert_eq!(admit_client(&req(&[("host", "evil.example:8080")]), &c).unwrap_err().0, 403, "DNS rebinding");
    assert_eq!(admit_client(&req(&[]), &c).unwrap_err().0, 403);
    assert_eq!(admit_client(&req(&[("host", "localhost"), ("origin", "http://evil.example")]), &c).unwrap_err().0, 403);
    assert_eq!(admit_client(&req(&[("host", "localhost"), ("sec-fetch-site", "cross-site")]), &c).unwrap_err().0, 403);
    let keyed = BrasaServeConfig { api_key: Some("s3cret".into()), ..cfg() };
    assert!(admit_client(&req(&[("host", "any"), ("authorization", "Bearer s3cret")]), &keyed).is_ok());
    for bad in ["Bearer s3cre", "Bearer s3cret!", "s3cret", "Bearer "] {
        assert_eq!(admit_client(&req(&[("host", "localhost"), ("authorization", bad)]), &keyed).unwrap_err().0, 401, "{bad}");
    }
    assert!(!local_host("localhost.evil.example") && !local_host("127.0.0.2") && local_host("LOCALHOST"));
}

#[test]
fn errors_do_not_leak_paths() {
    let mut out = Vec::new();
    error(&mut out, 400, "temperature must be a finite number, got NaN");
    let s = String::from_utf8(out).unwrap();
    assert!(s.starts_with("HTTP/1.1 400 Bad Request\r\n") && s.contains("Connection: close") && !s.contains("Access-Control-Allow-Origin"));
    assert!(s.ends_with(r#"{"error":{"message":"temperature must be a finite number, got NaN","type":"invalid_request_error"}}"#));
}

// ── The whole server ────────────────────────────────────────────────────────

/// Host model: the next byte cycles through "ola mund\n".
struct Cycle {
    ctx: Vec<Vec<u8>>,
    logits: Vec<Vec<f32>>,
}

const SONG: &[u8] = b"ola mund\n";

impl Cycle {
    fn refresh(&mut self, s: usize) {
        let last = *self.ctx[s].last().unwrap();
        let next = SONG.iter().position(|&b| b == last).map_or(SONG[0], |i| SONG[(i + 1) % SONG.len()]);
        self.logits[s].iter_mut().for_each(|x| *x = 0.0);
        self.logits[s][next as usize] = 10.0;
    }
}

impl ByteEngine for Cycle {
    fn slots(&self) -> usize { self.ctx.len() }
    fn window(&self) -> usize { 4096 }
    fn start(&mut self, slot: usize, text: &[u8]) -> Result<(), String> { self.ctx[slot] = text.to_vec(); self.refresh(slot); Ok(()) }
    fn step(&mut self, bytes: &[Option<u8>]) -> Result<(), String> {
        for (s, b) in bytes.iter().enumerate() { if let Some(b) = b { self.ctx[s].push(*b); self.refresh(s); } }
        Ok(())
    }
    fn logits(&self, slot: usize) -> &[f32] { &self.logits[slot] }
    fn context(&self, slot: usize) -> &[u8] { &self.ctx[slot] }
}

fn server() -> std::net::SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    std::thread::spawn(move || {
        serve_listener(l, cfg(), || Ok(Cycle { ctx: vec![Vec::new(); 2], logits: vec![vec![0.0; 256]; 2] }), 64).unwrap();
    });
    addr
}

fn call(addr: std::net::SocketAddr, raw: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(raw.as_bytes()).unwrap();
    let mut out = String::new();
    BufReader::new(s).read_to_string(&mut out).unwrap();
    out
}

fn post(path: &str, body: &str) -> String {
    format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
}

#[test]
fn end_to_end() {
    let addr = server();
    // Completion, greedy: "o" is followed by "la mund\n..." and stops at the line break.
    let r = call(addr, &post("/v1/completions", r#"{"prompt":"o","max_tokens":50,"temperature":0,"stop":["\n"]}"#));
    assert!(r.starts_with("HTTP/1.1 200 OK"), "{r}");
    assert!(r.contains(r#""text":"la mund","logprobs":null,"finish_reason":"stop""#), "{r}");
    assert!(r.contains(r#""completion_tokens":8"#), "{r}");
    // Chat: the template ends with "Resposta:", the model continues with ' ' and 'm' ...; the space is dropped.
    let r = call(addr, &post("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"oi"}],"max_tokens":6,"temperature":0}"#));
    assert!(r.contains(r#""content":"ola mu""#), "{r}");
    assert!(r.contains(r#""finish_reason":"length""#), "{r}");
    // Streaming: pieces, a final chunk with the reason, usage, [DONE].
    let r = call(addr, &post("/v1/completions", r#"{"prompt":"o","max_tokens":4,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}"#));
    let datas: Vec<&str> = r.lines().filter(|l| l.starts_with("data: ")).collect();
    let text: String = datas.iter().filter_map(|d| d.split(r#""text":""#).nth(1)).map(|t| t.split('"').next().unwrap()).collect();
    assert_eq!(text, "la m", "{r}");
    assert!(datas.iter().any(|d| d.contains(r#""finish_reason":"length""#)) && datas.iter().any(|d| d.contains(r#""usage""#)), "{r}");
    assert_eq!(*datas.last().unwrap(), "data: [DONE]");
    // The next prompt extends what slot 0 or 1 read: it is reused.
    let r = call(addr, &post("/v1/completions", r#"{"prompt":"ola m","max_tokens":3,"temperature":0}"#));
    assert!(r.contains(r#""text":"und""#), "{r}");
    // Refusals.
    assert!(call(addr, &post("/v1/completions", r#"{"prompt":"o","n":3}"#)).starts_with("HTTP/1.1 400"));
    assert!(call(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n").contains(r#""id":"brasa""#));
    assert!(call(addr, "GET /nope HTTP/1.1\r\nHost: localhost\r\n\r\n").starts_with("HTTP/1.1 404"));
    assert!(call(addr, "GET /v1/completions HTTP/1.1\r\nHost: localhost\r\n\r\n").starts_with("HTTP/1.1 405"));
    assert!(call(addr, "GET /health HTTP/1.1\r\nHost: attacker.example\r\n\r\n").starts_with("HTTP/1.1 403"));
    let m = call(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(m.contains("iara_requests_total") && m.contains("iara_slots 2"), "{m}");
}

#[test]
fn listening_beyond_this_machine_needs_a_key() {
    let l = TcpListener::bind("0.0.0.0:0").unwrap();
    let e = serve_listener(l, cfg(), || Ok(Cycle { ctx: vec![Vec::new(); 1], logits: vec![vec![0.0; 256]] }), 0).unwrap_err();
    assert!(e.contains("API key"), "{e}");
}

// ── Review cases ─────────────────────────────────────────────


/// A client that sends one byte at a time is cut at the deadline, not after a
/// read timeout per byte.
#[test]
fn review_slow_client_is_cut_at_the_deadline() {
    struct Slow(usize);
    impl Read for Slow {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            std::thread::sleep(Duration::from_millis(20));
            let all = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100000\r\n\r\n";
            buf[0] = if self.0 < all.len() { all[self.0] } else { b'x' };
            self.0 += 1;
            Ok(1)
        }
    }
    let t0 = Instant::now();
    let e = read_request(&mut Slow(0), &Limits::default(), Instant::now() + Duration::from_millis(300)).unwrap_err();
    assert_eq!(e.0, 408);
    assert!(t0.elapsed() < Duration::from_secs(2));
}

/// More than 64 open connections: the next one is refused at once, and the
/// server answers again when they close.
#[test]
fn review_connection_cap() {
    let addr = server();
    let idle: Vec<TcpStream> = (0..64).map(|_| TcpStream::connect(addr).unwrap()).collect();
    std::thread::sleep(Duration::from_millis(200));
    // Refused before anything is read: the answer comes without a request.
    let mut r = String::new();
    BufReader::new(TcpStream::connect(addr).unwrap()).read_to_string(&mut r).unwrap();
    assert!(r.starts_with("HTTP/1.1 503"), "{r}");
    drop(idle);
    std::thread::sleep(Duration::from_millis(300));
    let r = call(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
}

fn head(extra: &str) -> String {
    format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n{extra}\r\n{{}}")
}

/// Request shapes that proxies and this reader could read differently.
#[test]
fn review_smuggling_shapes_are_refused() {
    let l = Limits::default();
    let later = Instant::now() + Duration::from_secs(5);
    for bad in [
        head("Content-Length: 2\r\nContent-Length: 0\r\n"),
        head("Content-Length: +2\r\n"),
        head("Content-Length : 2\r\n"),
        head("Content-Length: 2, 2\r\n"),
        head("Content-Length: 99999999999999999999999\r\n"),
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nHost: evil.example\r\nContent-Length: 2\r\n\r\n{}".to_string(),
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n Content-Length: 2\r\n\r\n{}".to_string(),
    ] {
        let got = read_request(&mut bad.as_bytes(), &l, later);
        assert!(got.as_ref().is_err_and(|e| e.0 == 400 || e.0 == 413), "{bad:?} -> {:?}", got.map(|r| r.body));
    }
    // The plain shape still works.
    assert_eq!(read_request(&mut head("Content-Length: 2\r\n").as_bytes(), &l, later).unwrap().body, b"{}");
}

#[test]
fn review_host_names() {
    for ok in ["localhost", "LOCALHOST:8080", "127.0.0.1:1", "[::1]", "[::1]:8080"] {
        assert!(local_host(ok), "{ok}");
    }
    for bad in ["", "localhost.evil.com", "127.0.0.1.nip.io", "evil.com:localhost", "localhost:80@evil.com", "localhost:x", "[::1].evil", "::1", "0.0.0.0", "[::ffff:7f00:1]"] {
        assert!(!local_host(bad), "{bad}");
    }
}

/// JSON numbers follow the JSON grammar, not Rust's float syntax.
#[test]
fn review_strict_numbers() {
    for bad in ["1.", "-.5", "1.e5", ".5", "1e", "+1", "--1", "1-2", "0x10", "1.5.2", "-", "-01"] {
        assert!(crate::json::Json::parse(bad).is_err(), "{bad}");
    }
    for ok in ["0", "-0", "1.5", "-1.5e-3", "1E+2", "0.5", "12345678901234567890"] {
        assert!(crate::json::Json::parse(ok).is_ok(), "{ok}");
    }
}

/// A repeated logit_bias key counts once, the last one, as every other repeated key.
#[test]
fn review_repeated_logit_bias_key() {
    let p = parse_request(br#"{"prompt":"x","logit_bias":{"65":50,"65":1}}"#, false, &cfg()).unwrap();
    assert_eq!(p.sampling.logit_bias, vec![(65, 1.0)]);
}

// A streamed BRASA answer that a limit ended sent only finish_reason
// "error", while the docs promise an error event with type and code in both servers. Here the
// identity's grammar time (1 ns) runs out after the first byte: a 429 error event, then [DONE].
#[test]
fn streamed_limit_end_is_an_error_event() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let limits = crate::key_limits::KeyLimits { grammar_time: Duration::from_nanos(1), ..crate::key_limits::KeyLimits::server() };
    let c = BrasaServeConfig { key_limits: limits, ..cfg() };
    std::thread::spawn(move || {
        serve_listener(l, c, || Ok(Cycle { ctx: vec![Vec::new(); 2], logits: vec![vec![0.0; 256]; 2] }), 64).unwrap();
    });
    let r = call(addr, &post("/v1/completions", r#"{"prompt":"o","max_tokens":20,"temperature":0,"stream":true,"grammar":"root ::= [a-z ]+"}"#));
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert!(r.contains(r#""type":"rate_limit_exceeded","code":429"#), "{r}");
    assert!(!r.contains(r#""finish_reason":"error""#), "{r}");
    assert!(r.trim_end().ends_with("data: [DONE]"), "{r}");
    // Not streamed: the 429 with the text so far.
    let r = call(addr, &post("/v1/completions", r#"{"prompt":"o","max_tokens":20,"temperature":0,"grammar":"root ::= [a-z ]+"}"#));
    assert!(r.starts_with("HTTP/1.1 429") && r.contains("partial_text"), "{r}");
}
