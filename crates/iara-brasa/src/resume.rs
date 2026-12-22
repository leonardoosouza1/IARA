//! Checkpoints from which a run continues bit for bit, and the way back.
//!
//! A checkpoint of step N is two files:
//!
//! - `brasa-step-N.state`: text header (position, schedule, product plan,
//!   checksums), then the Adam step counter, the loss-scale and stress blocks and
//!   both Adam moments, raw;
//! - `brasa-step-N.safetensors`: the weights, readable by every other tool.
//!
//! The device is copied once into page-locked host memory; a thread then writes
//! both files under temporary names, syncs and renames them, the weights last.
//! A step without both files is not a checkpoint, and a file that does not match
//! its checksum is refused (the next older checkpoint is used).
//!
//! Baseline and liquid runs draw no random numbers after the initialisation, so
//! the state holds the seed and no generator.

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::PinnedBuffer;

use crate::model::BrasaModel;

const MAGIC: &[u8; 8] = b"IARAST01";
/// Scalars of the device state: Adam step, 8 of the loss scale, 16 of the stress block.
pub(crate) const SCALARS: usize = 1 + 8 + 16;

/// Name and shape of a parameter in a weights file. The embedding projection is
/// applied as `raw [N, in] @ W [in, d]`: its rows are inputs, unlike every other
/// projection, and the parameter's own shape says the opposite. Files written
/// before this function carry the swapped label; the bytes are the same.
pub fn stored_shape(name: &str, shape: &[usize]) -> Vec<usize> {
    let mut s = shape.to_vec();
    if name == "brasa.embed_proj.weight" { s.reverse(); }
    s
}

/// 64-bit checksum over the bit patterns (any changed word changes it).
fn checksum(x: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let pairs = x.chunks_exact(2);
    for &r in pairs.remainder() { h = (h ^ r.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15); }
    for p in pairs {
        h = (h ^ (p[0].to_bits() as u64 | (p[1].to_bits() as u64) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 29;
    }
    h
}

fn as_bytes(x: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and every byte pattern is a valid u8.
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) }
}

fn as_bytes_mut(x: &mut [f32]) -> &mut [u8] {
    // SAFETY: as above; every bit pattern is a valid f32.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, std::mem::size_of_val(x)) }
}

/// Host copy of a training state: weights, Adam m, Adam v.
struct Snapshot {
    weights: PinnedBuffer<f32>,
    m: PinnedBuffer<f32>,
    v: PinnedBuffer<f32>,
    scalars: Vec<f32>,
}

/// Text header of a state file: `key=value` lines.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Header(pub Vec<(String, String)>);

impl Header {
    /// Append a value (line breaks become `;`).
    ///
    /// Contract: `key` is not empty and holds no `=`, `\n` or `\r`, so that
    /// the header reads back as written.
    pub fn set(&mut self, key: &str, value: impl std::fmt::Display) {
        iara_contract::contract!(!key.is_empty() && !key.contains(['=', '\n', '\r']), "state header key {key:?}");
        self.0.push((key.to_string(), value.to_string().replace(['\n', '\r'], ";")));
    }

    /// Append a float by its bits.
    pub fn set_f64(&mut self, key: &str, value: f64) { self.set(key, format!("{:016x}", value.to_bits())); }

    /// Text of a key.
    pub fn get(&self, key: &str) -> Result<&str, String> {
        self.0.iter().find(|k| k.0 == key).map(|k| k.1.as_str()).ok_or_else(|| format!("the state has no '{key}'"))
    }

    /// Parsed value of a key.
    pub fn num<T: std::str::FromStr>(&self, key: &str) -> Result<T, String> {
        self.get(key)?.parse().map_err(|_| format!("bad '{key}' in the state"))
    }

    /// Float stored by [`set_f64`](Self::set_f64).
    pub fn f64(&self, key: &str) -> Result<f64, String> {
        u64::from_str_radix(self.get(key)?, 16).map(f64::from_bits).map_err(|_| format!("bad '{key}' in the state"))
    }

    pub(crate) fn text(&self) -> String { self.0.iter().map(|(k, v)| format!("{k}={v}\n")).collect() }

    pub(crate) fn parse(text: &str) -> Self {
        Self(text.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect())
    }
}

/// Elements a parameter of `shape` stores in a weights file: the product of its
/// dims, 0 for a zero-element parameter (its device tensor still holds 1 float,
/// `Tensor::len` is at least 1, but that float is padding and is not stored).
pub fn stored_len(shape: &[usize]) -> usize { shape.iter().product() }

/// Where each parameter sits in the contiguous buffers (`len` = [`stored_len`]).
struct Entry { name: String, shape: Vec<usize>, at: usize, len: usize }

fn layout(model: &BrasaModel) -> Vec<Entry> {
    let base = model.arena.buffers()[0].0 as usize;
    let v: Vec<Entry> = model.params().iter().map(|p| Entry {
        name: p.name().to_string(), shape: stored_shape(p.name(), p.shape()),
        at: (p.weight().ptr() as usize - base) / 4, len: stored_len(p.shape()),
    }).collect();
    // Contract: the entries are disjoint slots inside the arena, one per name,
    // so the weights file holds each float of a parameter once.
    let slots: Vec<crate::contracts::Slot> = v.iter().map(|e| crate::contracts::Slot { name: e.name.clone(), at: [e.at; 4], len: e.len }).collect();
    iara_contract::contract_full!(crate::contracts::check_slots(&slots, model.arena.len).is_ok(), "checkpoint layout: {:?}", crate::contracts::check_slots(&slots, model.arena.len));
    v
}

/// Writes checkpoints of one run in the background.
pub struct CheckpointWriter {
    dir: PathBuf,
    /// Newest checkpoints to keep besides the first of every clock hour (0 = keep all).
    keep_last: usize,
    idle: Option<Snapshot>,
    busy: Option<JoinHandle<(Snapshot, Result<String, String>)>>,
}

impl CheckpointWriter {
    /// Writer into `dir`; host memory is allocated at the first checkpoint.
    pub fn new(dir: &Path, keep_last: usize) -> Self {
        Self { dir: dir.to_path_buf(), keep_last, idle: None, busy: None }
    }

    /// Copy the state of `model` and start writing it. Waits for the previous
    /// checkpoint if that one is still being written. A failed write is
    /// reported and does not stop the run.
    pub fn save(&mut self, step: u64, mut header: Header, model: &BrasaModel, gpu: &mut GpuContext) -> Result<(), String> {
        self.wait();
        let t = std::time::Instant::now();
        let n = model.arena.len;
        let mut s = match self.idle.take() {
            Some(s) => s,
            None => {
                let new = || PinnedBuffer::alloc(n).map_err(|e| format!("checkpoint host memory: {e}"));
                Snapshot { weights: new()?, m: new()?, v: new()?, scalars: vec![0.0; SCALARS] }
            }
        };
        let [w, _, m, v] = model.arena.buffers();
        unsafe {
            for (dev, host) in [(w, &mut s.weights), (m, &mut s.m), (v, &mut s.v)] {
                gpu.copy_d2h(dev, host.as_mut_slice()).map_err(|e| format!("D2H checkpoint: {e}"))?;
            }
        }
        model.read_scalars(&mut s.scalars, gpu);
        let entries = layout(model);
        let (dir, keep) = (self.dir.clone(), self.keep_last);
        header.set("step", step);
        header.set("floats", n);
        println!("checkpoint step {step} | copied in {:.0} ms, writing in the background", t.elapsed().as_secs_f64() * 1e3);
        self.busy = Some(std::thread::spawn(move || {
            let r = write(&dir, step, header, &entries, &s).and_then(|text| prune(&dir, keep).map(|()| text));
            (s, r)
        }));
        Ok(())
    }

    /// Wait for the checkpoint being written, if any, and report it.
    pub fn wait(&mut self) {
        if let Err(e) = self.finish() { println!("{e}; the run goes on"); }
        std::io::stdout().flush().ok();
    }

    /// Wait for the checkpoint being written, if any: an error if it was not written.
    pub fn finish(&mut self) -> Result<(), String> {
        let Some(h) = self.busy.take() else { return Ok(()) };
        let (s, r) = h.join().map_err(|_| "CHECKPOINT FAILED: the writer panicked".to_string())?;
        self.idle = Some(s);
        println!("{}", r.map_err(|e| format!("CHECKPOINT FAILED: {e}"))?);
        Ok(())
    }
}

impl Drop for CheckpointWriter {
    fn drop(&mut self) { self.wait(); }
}

/// Create `dir` if needed and check that files can be written there: better
/// before the training than at its first checkpoint.
pub fn check_writable(dir: &Path) -> Result<(), String> {
    let probe = dir.join(format!(".iara-write-test-{}", std::process::id()));
    std::fs::create_dir_all(dir).and_then(|()| File::create(&probe)).and_then(|_| std::fs::remove_file(&probe))
        .map_err(|e| format!("cannot write checkpoints to {}: {e}", dir.display()))
}

fn file(dir: &Path, step: u64, ext: &str) -> PathBuf { dir.join(format!("brasa-step-{step}.{ext}")) }

/// Write `parts` to `path` under a temporary name, sync, rename.
fn write_atomic(path: &Path, parts: &[&[u8]]) -> Result<u64, String> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = File::create(&tmp).map_err(err)?;
    for p in parts { f.write_all(p).map_err(err)?; }
    f.sync_all().map_err(err)?;
    std::fs::rename(&tmp, path).map_err(err)?;
    Ok(parts.iter().map(|p| p.len() as u64).sum())
}

fn write(dir: &Path, step: u64, mut header: Header, entries: &[Entry], s: &Snapshot) -> Result<String, String> {
    let t = std::time::Instant::now();
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let (w, m, v) = (s.weights.as_slice(), s.m.as_slice(), s.v.as_slice());
    for (k, x) in [("sum_weights", w), ("sum_m", m), ("sum_v", v), ("sum_scalars", &s.scalars[..])] {
        header.set(k, format!("{:016x}", checksum(x)));
    }
    let mut bytes = write_state(&file(dir, step, "state"), &header, &s.scalars, m, v)?;

    let json = weights_header(step, entries);
    let parts_w: Vec<&[u8]> = entries.iter().map(|e| as_bytes(&w[e.at..e.at + e.len])).collect();
    let mut parts = parts_w;
    let size = (json.len() as u64).to_le_bytes();
    let head: [&[u8]; 2] = [&size, json.as_bytes()];
    parts.splice(0..0, head);
    let path = file(dir, step, "safetensors");
    bytes += write_atomic(&path, &parts)?;
    File::open(dir).and_then(|d| d.sync_all()).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(format!("checkpoint step {step} | {} and .state | {:.2} GB in {:.1} s", path.display(), bytes as f64 / 1e9, t.elapsed().as_secs_f64()))
}

/// Safetensors header of a weights file: every entry F32 with `len` floats,
/// data in entry order (a zero-element entry takes 0 bytes), padded to 8.
fn weights_header(step: u64, entries: &[Entry]) -> String {
    let mut json = format!("{{\"__metadata__\":{{\"step\":\"{step}\"}}");
    let mut at = 0usize;
    for e in entries {
        json += &format!(",\"{}\":{{\"dtype\":\"F32\",\"shape\":{:?},\"data_offsets\":[{at},{}]}}", e.name, e.shape, at + e.len * 4);
        at += e.len * 4;
    }
    json.push('}');
    while json.len() % 8 != 0 { json.push(' '); }
    json
}

/// Write a state file: magic, header length, header text, then `scalars`
/// ([`SCALARS`] floats), `m` and `v` raw. Returns the bytes written.
pub(crate) fn write_state(path: &Path, header: &Header, scalars: &[f32], m: &[f32], v: &[f32]) -> Result<u64, String> {
    iara_contract::contract!(scalars.len() == SCALARS && m.len() == v.len(), "state of {} scalars, {} m, {} v", scalars.len(), m.len(), v.len());
    let text = header.text();
    let size = (text.len() as u64).to_le_bytes();
    write_atomic(path, &[MAGIC, &size, text.as_bytes(), as_bytes(scalars), as_bytes(m), as_bytes(v)])
}

/// A state file read back: header, scalars, m, v (`n` floats each).
pub(crate) type State = (Header, Vec<f32>, Vec<f32>, Vec<f32>);

/// Read a state file written by [`write_state`] for buffers of `n` floats.
///
/// Contract: an error, never a panic, for any file that is not exactly what
/// `write_state` wrote for `n` floats (wrong magic, a header length past the
/// file, a header that is not text or holds another `floats`, missing or
/// extra bytes). Nothing is allocated before the length is checked against
/// the file.
pub(crate) fn read_state(path: &Path, n: usize) -> Result<State, String> {
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
    let mut word = [0u8; 8];
    let mut take = |buf: &mut [u8]| f.read_exact(buf).map_err(|e| format!("{}: {e}", path.display()));
    take(&mut word)?;
    if &word != MAGIC { return Err("not a state file".into()); }
    take(&mut word)?;
    let len = u64::from_le_bytes(word);
    let body = (SCALARS as u64 + 2 * n as u64) * 4;
    // Exactly the bytes write_state writes: nothing missing, nothing after.
    if len > 1 << 24 || 16 + len + body != file_len {
        return Err(format!("state file of {file_len} bytes does not hold a header of {len} bytes and {n} floats per buffer"));
    }
    let mut text = vec![0u8; len as usize];
    take(&mut text)?;
    let header = Header::parse(&String::from_utf8(text).map_err(|_| "header is not text")?);
    if header.num::<usize>("floats")? != n {
        return Err(format!("the state holds {} floats per buffer, this model {n}", header.get("floats")?));
    }
    let (mut scalars, mut m, mut v) = (vec![0.0f32; SCALARS], vec![0.0f32; n], vec![0.0f32; n]);
    for x in [&mut scalars, &mut m, &mut v] { take(as_bytes_mut(x))?; }
    Ok((header, scalars, m, v))
}

/// Steps with at least one file of a checkpoint, ascending.
fn steps_in(dir: &Path) -> Vec<u64> {
    let mut v: Vec<u64> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter_map(|e| {
            let n = e.file_name().into_string().ok()?;
            let n = n.strip_prefix("brasa-step-")?;
            n.strip_suffix(".state").or_else(|| n.strip_suffix(".safetensors"))?.parse().ok()
        }).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Delete checkpoints that are neither among the `keep` newest nor the first of
/// their clock hour. Only steps with a state file are touched.
fn prune(dir: &Path, keep: usize) -> Result<(), String> {
    if keep == 0 { return Ok(()); }
    let hour = |s: u64| file(dir, s, "safetensors").metadata().and_then(|m| m.modified()).ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs() / 3600);
    let steps: Vec<u64> = steps_in(dir).into_iter().filter(|s| file(dir, *s, "state").exists()).collect();
    let mut last_hour = None;
    for &s in &steps[..steps.len().saturating_sub(keep)] {
        let h = hour(s);
        if h.is_some() && h != last_hour { last_hour = h; continue; }
        for ext in ["safetensors", "state"] {
            match std::fs::remove_file(file(dir, s, ext)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(format!("cannot delete old step {s}: {e}")),
                _ => {}
            }
        }
    }
    Ok(())
}

/// A checkpoint read back into host memory, verified.
pub struct Loaded {
    /// Optimizer steps done.
    pub step: u64,
    /// Header of the state file.
    pub header: Header,
    /// Newer checkpoints refused before this one was taken: "file: reason"
    /// (empty unless `allow_older` was given).
    pub refused: Vec<String>,
    weights: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    scalars: Vec<f32>,
}

/// Choice of the checkpoint to resume: `steps` newest first, `complete(s)` whether
/// both files of step `s` exist (else the missing one), `read(s)` the full check.
/// The newest step is taken; when it (or a newer incomplete one) is refused, the
/// fallback to an older step happens only with `allow_older`, and the refused
/// files and reasons are returned with it. Without `allow_older` the refusal is an
/// error naming the file, the reason and the usable older step.
pub(crate) fn pick_newest<T>(dir: &Path, steps: &[u64], complete: impl Fn(u64) -> Result<(), String>,
                             mut read: impl FnMut(u64) -> Result<T, String>, allow_older: bool) -> Result<(T, Vec<String>), String> {
    let mut refused: Vec<String> = Vec::new();
    for &s in steps {
        let r = complete(s).and_then(|()| read(s));
        match r {
            Ok(l) if refused.is_empty() => return Ok((l, refused)),
            Ok(l) => {
                if !allow_older {
                    return Err(format!("--resume: newer checkpoint(s) refused: {}; the newest usable one is step {s}. \
                        Fix or remove the refused files, or pass --resume-allow-older to continue from step {s}", refused.join("; ")));
                }
                for r in &refused { println!("  WARNING: resume: checkpoint REFUSED: {r}"); }
                println!("  WARNING: resume: continuing from the OLDER step {s} (--resume-allow-older)");
                return Ok((l, refused));
            }
            Err(e) => refused.push(format!("{}: {e}", file(dir, s, "state").with_extension("").display())),
        }
    }
    let why = if refused.is_empty() { String::new() } else { format!(" (refused: {})", refused.join("; ")) };
    Err(format!("no usable checkpoint (brasa-step-N.state with its .safetensors) in {}{why}", dir.display()))
}

impl Loaded {
    /// Newest intact checkpoint in `dir` for a model of this shape (see
    /// [`pick_newest`]: an older one only with `allow_older`, loudly).
    pub fn newest(dir: &Path, model: &BrasaModel, allow_older: bool) -> Result<Self, String> {
        let mut steps = steps_in(dir);
        steps.reverse();
        let complete = |s: u64| -> Result<(), String> {
            for ext in ["state", "safetensors"] {
                if !file(dir, s, ext).exists() { return Err(format!("no .{ext} file (incomplete checkpoint)")); }
            }
            Ok(())
        };
        let (mut l, refused) = pick_newest(dir, &steps, complete, |s| Self::read(dir, s, model), allow_older)?;
        l.refused = refused;
        Ok(l)
    }

    fn read(dir: &Path, step: u64, model: &BrasaModel) -> Result<Self, String> {
        let n = model.arena.len;
        let (header, scalars, m, v) = read_state(&file(dir, step, "state"), n)?;
        let mut weights = vec![0.0f32; n];
        let ck = iara_ckpt::SafetensorsFile::open(&file(dir, step, "safetensors")).map_err(|e| e.to_string())?;
        for e in layout(model) {
            let raw = ck.tensor_data(&e.name).map_err(|x| format!("{}: {x}", e.name))?;
            if raw.len() != e.len * 4 { return Err(format!("{}: wrong size", e.name)); }
            as_bytes_mut(&mut weights[e.at..e.at + e.len]).copy_from_slice(raw);
        }
        for (k, x) in [("sum_weights", &weights), ("sum_m", &m), ("sum_v", &v), ("sum_scalars", &scalars)] {
            if header.get(k)? != format!("{:016x}", checksum(x)) { return Err(format!("{k} does not match: damaged file")); }
        }
        Ok(Self { step, header, refused: Vec::new(), weights, m, v, scalars })
    }

    /// Put weights and moments on the device (before the batch buffers exist).
    pub fn upload_buffers(&self, model: &BrasaModel, gpu: &mut GpuContext) -> Result<(), String> {
        let [w, _, m, v] = model.arena.buffers();
        // A weight write (see `BrasaModel::weights_changed`), counted before it starts.
        model.weights_changed();
        unsafe {
            for (dev, host) in [(w, &self.weights), (m, &self.m), (v, &self.v)] {
                gpu.copy_h2d(host, dev).map_err(|e| format!("H2D checkpoint: {e}"))?;
            }
        }
        Ok(())
    }

    /// Put the Adam counter, loss scale and stress block on the device (after `ensure_batch`).
    pub fn upload_scalars(&self, model: &mut BrasaModel, gpu: &mut GpuContext) { model.write_scalars(&self.scalars, gpu); }
}

/// When a run should end before its last step.
#[derive(Clone, Debug, Default)]
pub struct StopRule {
    /// Unix time.
    pub at: Option<u64>,
    /// The run ends when this file appears; it is then renamed to `*.done`.
    pub file: Option<PathBuf>,
}

impl StopRule {
    /// `HH:MM` local time of this machine, the next time the clock shows it.
    pub fn parse_clock(s: &str) -> Option<u64> {
        let (h, m) = s.split_once(':')?;
        let (h, m): (i32, i32) = (h.parse().ok()?, m.parse().ok()?);
        if !(0..24).contains(&h) || !(0..60).contains(&m) { return None; }
        // SAFETY: plain libc calls on local values.
        unsafe {
            let now = libc::time(std::ptr::null_mut());
            let mut tm: libc::tm = std::mem::zeroed();
            libc::localtime_r(&now, &mut tm);
            (tm.tm_hour, tm.tm_min, tm.tm_sec) = (h, m, 0);
            tm.tm_isdst = -1;
            let mut t = libc::mktime(&mut tm);
            if t <= now {
                tm.tm_mday += 1;
                tm.tm_isdst = -1;
                t = libc::mktime(&mut tm);
            }
            u64::try_from(t).ok()
        }
    }

    /// Reason to stop now, if any.
    pub fn check(&self) -> Option<String> {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        if self.at.is_some_and(|t| now >= t) { return Some("the --stop-at time was reached".into()); }
        let f = self.file.as_ref().filter(|f| f.exists())?;
        std::fs::rename(f, format!("{}.done", f.display())).ok();
        Some(format!("stop file {}", f.display()))
    }
}

impl BrasaModel {
    fn read_scalars(&self, out: &mut [f32], gpu: &mut GpuContext) {
        let (step, ls, state) = self.scalar_blocks();
        unsafe {
            gpu.copy_d2h(step, &mut out[..1]).expect("D2H Adam step");
            gpu.copy_d2h(ls, &mut out[1..9]).expect("D2H loss scale");
            gpu.copy_d2h(state, &mut out[9..25]).expect("D2H stress block");
        }
    }

    fn write_scalars(&mut self, x: &[f32], gpu: &mut GpuContext) {
        let (step, ls, state) = self.scalar_blocks();
        unsafe {
            gpu.copy_h2d(&x[..1], step).expect("H2D Adam step");
            gpu.copy_h2d(&x[1..9], ls).expect("H2D loss scale");
            gpu.copy_h2d(&x[9..25], state).expect("H2D stress block");
        }
    }
}

/// Texts continued during training, to watch the model learn to write.
pub const PROMPTS: [&str; 3] = ["O Brasil é um país ", "Era uma vez uma menina que ", "Para fazer um bolo de cenoura, "];

/// Continue [`PROMPTS`] by `bytes` bytes each at temperature 0.8. Depends on the
/// weights, `seed` and `step` only, and changes nothing the training reads:
/// never more than `max_batch` texts at once, because a larger batch than the
/// training one would reallocate the buffers and cut the products differently.
pub fn continue_prompts(model: &mut BrasaModel, max_batch: usize, seed: u64, step: u64, bytes: usize, gpu: &mut GpuContext) -> Result<Vec<String>, String> {
    let mut rng = crate::model::SimpleRng::new(seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut out = Vec::new();
    for group in PROMPTS.chunks(max_batch.max(1)) { out.extend(continue_group(model, group, bytes, &mut rng, gpu)?); }
    Ok(out)
}

fn continue_group(model: &mut BrasaModel, prompts: &[&str], bytes: usize, rng: &mut crate::model::SimpleRng, gpu: &mut GpuContext) -> Result<Vec<String>, String> {
    let max_seq = model.config.max_seq_len;
    let stride = max_seq + 1;
    let b = prompts.len();
    let mut len: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let end: Vec<usize> = len.iter().map(|l| (l + bytes).min(max_seq)).collect();
    let mut text = vec![b' '; b * stride];
    for (k, p) in prompts.iter().enumerate() { text[k * stride..k * stride + p.len()].copy_from_slice(p.as_bytes()); }
    let dev = gpu.alloc_bytes(text.len()).map_err(|e| format!("alloc samples: {e}"))?;
    let target = GpuPtr((dev.0 as usize + 1) as *mut c_void);
    let mut row = vec![0.0f32; 256];
    while (0..b).any(|k| len[k] < end[k]) {
        let seq_len = len.iter().max().unwrap().next_multiple_of(128).min(max_seq);
        model.upload_windows(&text, dev, stride, b, seq_len, gpu)?;
        model.forward_eval(&crate::batched::BatchInput { input: dev, target, stride, batch: b, seq_len }, gpu);
        for k in 0..b {
            if len[k] >= end[k] { continue; }
            model.logits_row(k * seq_len + len[k] - 1, &mut row, gpu);
            text[k * stride + len[k]] = crate::probe::draw(&row, rng);
            len[k] += 1;
        }
    }
    model.forget_windows(dev, gpu);
    unsafe { gpu.free(dev).map_err(|e| e.to_string())?; }
    Ok((0..b).map(|k| String::from_utf8_lossy(&text[k * stride..k * stride + len[k]]).into_owned()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_is_the_next_occurrence() {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        for s in ["00:00", "12:34", "23:59"] {
            let t = StopRule::parse_clock(s).unwrap();
            assert!(t > now && t <= now + 90_000, "{s}: {t} {now}");
        }
        for s in ["24:00", "1260", "12:60", "x:1"] { assert_eq!(StopRule::parse_clock(s), None, "{s}"); }
    }

    #[test]
    fn header_round_trip() {
        let mut h = Header::default();
        h.set("plan", "a b\nc d\n");
        h.set_f64("loss", 0.1);
        let g = Header::parse(&h.text());
        assert_eq!(g, h);
        assert_eq!((g.get("plan").unwrap(), g.f64("loss").unwrap()), ("a b;c d;", 0.1));
    }

    #[test]
    fn keeps_the_newest_and_one_per_hour() {
        let dir = crate::test_scratch().join(format!("iara_prune_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t0 = std::time::UNIX_EPOCH + std::time::Duration::from_secs(3600 * 1000);
        for s in 1..=12u64 {
            for ext in ["state", "safetensors"] {
                let f = File::create(file(&dir, s, ext)).unwrap();
                f.set_modified(t0 + std::time::Duration::from_secs((s - 1) * 900)).unwrap();
            }
        }
        File::create(file(&dir, 2, "x").with_extension("safetensors").with_file_name("brasa-step-99.safetensors")).unwrap();
        prune(&dir, 3).unwrap();
        // Hours: 1-4, 5-8, 9-12; newest three: 10-12. Step 99 has no state file and is left alone.
        assert_eq!(steps_in(&dir), [1, 5, 9, 10, 11, 12, 99]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn checksum_sees_every_word() {
        let x: Vec<f32> = (0..101).map(|i| i as f32).collect();
        for i in 0..x.len() {
            let mut y = x.clone();
            y[i] = f32::from_bits(y[i].to_bits() ^ 1);
            assert_ne!(checksum(&x), checksum(&y), "{i}");
        }
    }

    /// Contract: a header reads back as written, for keys without `=` or line
    /// breaks and values of any text (line breaks become `;`).
    #[test]
    fn header_round_trip_property() {
        let mut r = iara_contract::TestRng::new(21);
        const CHARS: [&str; 12] = ["a", "Z", "0", "=", " ", ";", "\n", "\r", "\r\n", "ç", "\t", "."];
        for k in 0..5000 {
            let mut h = Header::default();
            let mut want = Vec::new();
            for i in 0..r.range(0, 6) {
                let key = format!("k{i}_{}", r.below(1000));
                let val: String = (0..r.range(0, 12)).map(|_| CHARS[r.below(CHARS.len())]).collect();
                h.set(&key, &val);
                want.push((key, val.replace(['\n', '\r'], ";")));
            }
            assert_eq!(Header::parse(&h.text()).0, want, "case {k}");
        }
    }

    /// Contract: bytes written == bytes read back for state files, and every
    /// damaged state file is refused without a panic.
    #[test]
    fn state_file_round_trip_and_hostile() {
        let dir = crate::test_scratch().join(format!("iara_state_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.state");
        let mut r = iara_contract::TestRng::new(22);
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let (mut refused, mut cases) = (0, 0);
        for k in 0..3000 {
            let n = r.range(0, 40);
            let f = |r: &mut iara_contract::TestRng, n: usize| (0..n).map(|_| f32::from_bits(r.next_u64() as u32)).collect::<Vec<f32>>();
            let (sc, m, v) = (f(&mut r, SCALARS), f(&mut r, n), f(&mut r, n));
            let mut h = Header::default();
            h.set("step", k);
            h.set("floats", n);
            write_state(&path, &h, &sc, &m, &v).unwrap();
            let (h2, sc2, m2, v2) = read_state(&path, n).unwrap();
            assert!(h2 == h && bits(&sc2) == bits(&sc) && bits(&m2) == bits(&m) && bits(&v2) == bits(&v), "case {k}");
            // Another model size is refused.
            assert!(read_state(&path, n + 1).is_err());
            let mut img = std::fs::read(&path).unwrap();
            let before = img.clone();
            r.damage(&mut img);
            std::fs::write(&path, &img).unwrap();
            let res = std::panic::catch_unwind(|| read_state(&path, n));
            let res = res.unwrap_or_else(|_| panic!("case {k}: read_state panicked on {} bytes", img.len()));
            // A damage that changes the length or the head must be refused;
            // a flipped bit in the floats is the checksum's job (Loaded::read).
            if img.len() != before.len() || img[..16] != before[..16] {
                cases += 1;
                if res.is_err() { refused += 1; } else { panic!("case {k}: damaged state accepted"); }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
        assert!(cases > 500 && refused == cases, "{refused}/{cases}");
    }

    /// Contract: the newest checkpoint is taken; a refused newer one stops the
    /// resume with an error naming it, unless the older one is accepted
    /// explicitly, and then the refusals are returned.
    #[test]
    fn an_older_checkpoint_needs_the_flag() {
        let dir = Path::new("ck");
        let all = |_: u64| Ok(());
        // Newest fine: taken, nothing refused, with or without the flag.
        for allow in [false, true] {
            assert_eq!(pick_newest(dir, &[30, 20], all, Ok, allow), Ok((30, vec![])));
        }
        // Newest damaged: error without the flag, naming the file, the reason and the usable step.
        let read = |s: u64| if s == 30 { Err("sum_m does not match".to_string()) } else { Ok(s) };
        let e = pick_newest(dir, &[30, 20], all, read, false).unwrap_err();
        assert!(e.contains("brasa-step-30") && e.contains("sum_m does not match") && e.contains("step 20") && e.contains("--resume-allow-older"), "{e}");
        let (s, refused) = pick_newest(dir, &[30, 20], all, read, true).unwrap();
        assert_eq!(s, 20);
        assert_eq!(refused.len(), 1);
        assert!(refused[0].contains("brasa-step-30") && refused[0].contains("sum_m"));
        // Newest incomplete (crash between the two files): the same rule.
        let half = |s: u64| if s == 30 { Err("no .safetensors file (incomplete checkpoint)".to_string()) } else { Ok(()) };
        assert!(pick_newest(dir, &[30, 20], half, Ok, false).unwrap_err().contains("incomplete"));
        assert_eq!(pick_newest(dir, &[30, 20], half, Ok, true).unwrap().0, 20);
        // Nothing usable: error listing the refusals.
        let e = pick_newest(dir, &[30], all, read, true).unwrap_err();
        assert!(e.contains("no usable checkpoint") && e.contains("sum_m"), "{e}");
        assert!(pick_newest::<u64>(dir, &[], all, Ok, false).is_err());
    }

    /// Contract: a zero-element parameter round-trips through the weights file
    /// (shape [0], 0 bytes) and its neighbours keep their bytes.
    #[test]
    fn a_zero_element_parameter_round_trips() {
        assert_eq!(stored_len(&[0]), 0);
        assert_eq!(stored_len(&[3, 0, 2]), 0);
        assert_eq!(stored_len(&[3, 2]), 6);
        let entries = [
            Entry { name: "a".into(), shape: vec![2], at: 0, len: stored_len(&[2]) },
            Entry { name: "z".into(), shape: vec![0], at: 4, len: stored_len(&[0]) },
            Entry { name: "b".into(), shape: vec![3], at: 8, len: stored_len(&[3]) },
        ];
        let w: Vec<f32> = (0..12).map(|i| i as f32 + 0.5).collect();
        let json = weights_header(7, &entries);
        let size = (json.len() as u64).to_le_bytes();
        let mut parts: Vec<&[u8]> = vec![&size, json.as_bytes()];
        parts.extend(entries.iter().map(|e| as_bytes(&w[e.at..e.at + e.len])));
        let dir = crate::test_scratch().join(format!("iara-brasa-zero-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.safetensors");
        write_atomic(&path, &parts).unwrap();
        let sf = iara_ckpt::SafetensorsFile::open(&path).unwrap();
        let z = sf.tensor_info("z").unwrap();
        assert_eq!((z.shape.clone(), sf.tensor_data("z").unwrap().len()), (vec![0], 0));
        assert_eq!(sf.tensor_data("a").unwrap(), as_bytes(&w[0..2]));
        assert_eq!(sf.tensor_data("b").unwrap(), as_bytes(&w[8..11]));
        std::fs::remove_dir_all(&dir).ok();
    }
}
