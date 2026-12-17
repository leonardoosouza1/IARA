//! Training data: token windows of plain text, or prompt/response examples.
//!
//! Both end up as one token array, an optional loss mask (one byte per token)
//! and a list of window starts. A window of `T + 1` tokens gives `T` inputs and
//! `T` targets. The whole set lives in VRAM during training; an epoch visits
//! every window once, in an order drawn from the seed.

use std::io::Read;
use std::path::{Path, PathBuf};

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::memory::DeviceBuffer;
use iara_train::Rng;

use crate::json::Json;
use crate::tokenizer::has_combining_marks;
use iara_data::tokenizer::BpeTokenizer;

/// Changes when the tokenisation or the cache format changes.
const CACHE_VERSION: u64 = 1;

/// Tokens, mask and windows of a data set.
pub struct TokenSet {
    /// Token ids.
    pub ids: Vec<i32>,
    /// 1 where a token is a training target (`None`: everywhere).
    pub mask: Option<Vec<u8>>,
    /// First token of every window.
    pub windows: Vec<i32>,
    /// Inputs really used by each window (`None`: all of them).
    pub lens: Option<Vec<usize>>,
    /// What was read, for the log.
    pub note: String,
}

fn hash(parts: &[&[u8]]) -> u64 {
    let mut all = CACHE_VERSION.to_le_bytes().to_vec();
    for p in parts { all.extend_from_slice(&(p.len() as u64).to_le_bytes()); all.extend_from_slice(p); }
    iara_ckpt::hash::fnv1a_64(&all)
}

/// Read at most `max_bytes` of a text file. A character cut at either end is
/// dropped; invalid bytes inside become U+FFFD (the count is returned).
fn read_text(path: &Path, max_bytes: Option<u64>) -> std::io::Result<(String, usize)> {
    let mut raw = Vec::new();
    std::fs::File::open(path)?.take(max_bytes.unwrap_or(u64::MAX)).read_to_end(&mut raw)?;
    let head = raw.iter().take(3).take_while(|&&b| b & 0xC0 == 0x80).count();
    let mut body = &raw[head..];
    if let Err(e) = std::str::from_utf8(body) {
        if e.error_len().is_none() { body = &body[..e.valid_up_to()]; }
    }
    match std::str::from_utf8(body) {
        Ok(s) => Ok((s.to_string(), 0)),
        Err(_) => { let s = String::from_utf8_lossy(body).into_owned(); let n = s.matches('\u{FFFD}').count(); Ok((s, n)) }
    }
}

impl TokenSet {
    /// Tokenise a text file (once: the ids are cached in `cache`) and cut it into
    /// windows of `seq + 1` tokens that overlap by one, so that every token but
    /// the first is a target exactly once. The last partial window is dropped.
    pub fn from_text(path: &Path, max_bytes: Option<u64>, seq: usize, tok: &BpeTokenizer, tok_file: &Path, cache: &Path) -> Result<Self, String> {
        let err = |e: std::io::Error| format!("{}: {e}", path.display());
        let meta = std::fs::metadata(path).map_err(err)?;
        let tok_bytes = std::fs::read(tok_file).map_err(|e| format!("{}: {e}", tok_file.display()))?;
        let full = std::fs::canonicalize(path).map_err(err)?;
        let modified = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64);
        let key = hash(&[full.to_string_lossy().as_bytes(), &meta.len().to_le_bytes(), &modified.to_le_bytes(),
            &max_bytes.unwrap_or(0).to_le_bytes(), &tok_bytes]);
        let file = cache.join(format!("{key:016x}.u32"));
        let (ids, how) = if let Ok(raw) = std::fs::read(&file) {
            (raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>(), "cached ids")
        } else {
            let (text, bad) = read_text(path, max_bytes).map_err(err)?;
            if bad > 0 { eprintln!("warning: {}: {bad} invalid UTF-8 sequences replaced", path.display()); }
            if has_combining_marks(&text) { eprintln!("warning: {}: text has combining marks; NFC normalisation is not applied", path.display()); }
            let ids: Vec<i32> = tok.encode_ordinary(&text).into_iter().map(|i| i as i32).collect();
            let raw: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
            let tmp = file.with_extension(format!("tmp{}", std::process::id()));
            std::fs::create_dir_all(cache).and_then(|_| std::fs::write(&tmp, raw)).and_then(|_| std::fs::rename(&tmp, &file))
                .map_err(|e| format!("{}: {e}", file.display()))?;
            (ids, "tokenised")
        };
        let windows: Vec<i32> = (0..ids.len().saturating_sub(1) / seq).map(|k| (k * seq) as i32).collect();
        if windows.is_empty() { return Err(format!("{}: {} tokens, fewer than one window of {}", path.display(), ids.len(), seq + 1)); }
        let note = format!("{}: {} tokens ({how}), {} windows", path.display(), ids.len(), windows.len());
        Ok(Self { ids, mask: None, windows, lens: None, note })
    }

    /// One example per window: `{"prompt": .., "response": ..}` per line, plus an
    /// optional `"system"`. Only the response and its end marker are targets.
    /// Examples longer than the window are cut at the end.
    pub fn from_jsonl(path: &Path, seq: usize, tok: &BpeTokenizer, chat: &ChatTemplate) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let w = seq + 1;
        let (mut ids, mut mask, mut windows, mut lens) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut cut, mut dropped, mut targets) = (0, 0, 0usize);
        for (ln, line) in text.lines().enumerate().filter(|l| !l.1.trim().is_empty()) {
            let at = |m: String| format!("{}:{}: {m}", path.display(), ln + 1);
            let j = Json::parse(line).map_err(at)?;
            let field = |k: &str| j.get(k).and_then(|v| v.as_str());
            let (Some(prompt), Some(response)) = (field("prompt"), field("response")) else {
                return Err(at("needs string fields \"prompt\" and \"response\"".into()));
            };
            let (mut e, from) = chat.example(tok, field("system"), prompt, response);
            if from >= w { dropped += 1; continue; }
            if e.len() > w { cut += 1; e.truncate(w); }
            windows.push(ids.len() as i32);
            mask.extend((0..w).map(|i| (i >= from && i < e.len()) as u8));
            targets += e.len() - from;
            lens.push(e.len() - 1);
            e.resize(w, chat.pad);
            ids.extend(e.into_iter().map(|i| i as i32));
        }
        if windows.is_empty() { return Err(format!("{}: no usable example", path.display())); }
        let note = format!("{}: {} examples, {targets} target tokens, {cut} cut to {w} tokens, {dropped} dropped (prompt alone too long)",
            path.display(), windows.len());
        Ok(Self { ids, mask: Some(mask), windows, lens: Some(lens), note })
    }

    /// Positions needed for the samples starting at `starts`: examples shorter
    /// than the window leave padding at the end that a batch does not compute.
    pub fn used_len(&self, starts: &[i32], seq: usize) -> usize {
        let Some(l) = &self.lens else { return seq };
        let longest = starts.iter().map(|&s| l[s as usize / (seq + 1)]).max().unwrap_or(seq);
        longest.next_multiple_of(32).min(seq)
    }

    /// Keep the first `n` windows.
    pub fn limit(&mut self, n: usize) { self.windows.truncate(n); }

    /// Window starts of `count` samples: one seeded permutation per epoch, one
    /// epoch after another.
    pub fn schedule(&self, count: usize, seed: u64) -> Vec<i32> {
        let mut out = Vec::with_capacity(count);
        let mut epoch = 0u64;
        while out.len() < count {
            let mut w = self.windows.clone();
            let mut rng = Rng::new(seed ^ epoch.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for i in (1..w.len()).rev() { w.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize); }
            w.truncate(count - out.len());
            out.extend(w);
            epoch += 1;
        }
        out
    }
}

/// Tokens, mask and sample schedule in VRAM.
pub struct DeviceSet {
    tok: DeviceBuffer<u8>,
    mask: Option<DeviceBuffer<u8>>,
    starts: DeviceBuffer<u8>,
    /// Scheduled samples.
    pub samples: usize,
}

impl DeviceSet {
    /// Upload `set` with the sample order `starts`.
    pub fn new(set: &TokenSet, starts: &[i32], gpu: &mut GpuContext) -> Result<Self, String> {
        let buf = |n: usize| DeviceBuffer::<u8>::alloc(n).map_err(|e| e.to_string());
        let dev = |b: &DeviceBuffer<u8>| GpuPtr(b.as_ptr() as *mut std::ffi::c_void);
        let s = Self {
            tok: buf(4 * set.ids.len())?, starts: buf(4 * starts.len())?,
            mask: match &set.mask { Some(m) => Some(buf(m.len())?), None => None }, samples: starts.len(),
        };
        unsafe {
            gpu.copy_h2d_i32(&set.ids, dev(&s.tok)).map_err(|e| e.to_string())?;
            gpu.copy_h2d_i32(starts, dev(&s.starts)).map_err(|e| e.to_string())?;
            if let (Some(m), Some(b)) = (&set.mask, &s.mask) { gpu.copy_h2d_bytes(m, dev(b)).map_err(|e| e.to_string())?; }
        }
        Ok(s)
    }

    /// Samples `first .. first + b` of the schedule.
    pub fn batch(&self, first: usize, b: usize, t: usize) -> crate::model::Batch {
        assert!(first + b <= self.samples);
        let dev = |b: &DeviceBuffer<u8>, o: usize| GpuPtr((b.as_ptr() as usize + o) as *mut std::ffi::c_void);
        crate::model::Batch {
            tok: dev(&self.tok, 0), mask: self.mask.as_ref().map_or(GpuPtr::null(), |m| dev(m, 0)),
            starts: dev(&self.starts, 4 * first), b, t,
        }
    }
}

/// The ChatML prompt format of Qwen2.5, with the default system message read
/// from the model's own `tokenizer_config.json`.
pub struct ChatTemplate {
    system: String,
    im_start: u32,
    im_end: u32,
    /// Padding id (`<|endoftext|>`).
    pub pad: u32,
}

impl ChatTemplate {
    /// Read and check the template of a model directory.
    pub fn from_dir(dir: &Path, tok: &BpeTokenizer) -> Result<Self, String> {
        let path = dir.join("tokenizer_config.json");
        let j = Json::parse(&std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?)?;
        let t = j.get("chat_template").and_then(|t| t.as_str()).ok_or_else(|| format!("{}: no chat_template", path.display()))?;
        let turn = r"{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}";
        let open = r"{{- '<|im_start|>system\n";
        let system = t.match_indices(open).find_map(|(i, _)| {
            let rest = &t[i + open.len()..];
            rest[..rest.find('\'')?].strip_suffix(r"<|im_end|>\n").map(str::to_string)
        });
        let id = |s: &str| tok.special_token_id(s).ok_or_else(|| format!("tokenizer has no {s}"));
        match system {
            Some(system) if t.contains(turn) => Ok(Self { system, im_start: id("<|im_start|>")?, im_end: id("<|im_end|>")?, pad: id("<|endoftext|>")? }),
            _ => Err(format!("{}: the chat template is not the Qwen2.5 ChatML template", path.display())),
        }
    }

    /// Tokens up to and including the assistant header.
    pub fn prompt(&self, tok: &BpeTokenizer, system: Option<&str>, prompt: &str) -> Vec<u32> {
        let mut v = Vec::new();
        for (role, content) in [("system", system.unwrap_or(&self.system)), ("user", prompt)] {
            v.push(self.im_start);
            v.extend(tok.encode_ordinary(&format!("{role}\n{content}")));
            v.push(self.im_end);
            v.extend(tok.encode_ordinary("\n"));
        }
        v.push(self.im_start);
        v.extend(tok.encode_ordinary("assistant\n"));
        v
    }

    /// A whole example and the index of its first target token.
    fn example(&self, tok: &BpeTokenizer, system: Option<&str>, prompt: &str, response: &str) -> (Vec<u32>, usize) {
        let mut v = self.prompt(tok, system, prompt);
        let from = v.len();
        v.extend(tok.encode_ordinary(response));
        v.push(self.im_end);
        (v, from)
    }
}

/// Where tokenised text is cached: `$XDG_CACHE_HOME/iara`, else `~/.cache/iara`.
pub fn default_cache_dir() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir).join("iara")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_visits_every_window_once_per_epoch() {
        let s = TokenSet { ids: vec![], mask: None, windows: (0..50).collect(), lens: None, note: String::new() };
        let a = s.schedule(120, 7);
        assert_eq!(a, s.schedule(120, 7));
        assert_ne!(a, s.schedule(120, 8));
        for e in 0..2 {
            let mut w = a[e * 50..(e + 1) * 50].to_vec();
            assert_ne!(w, s.windows);
            w.sort();
            assert_eq!(w, s.windows);
        }
        assert_ne!(a[..50], a[50..100]);
    }
}
