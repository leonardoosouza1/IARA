//! Several sequences on one [`QuantModel`], llama.cpp style.
//!
//! llama.cpp keeps every sequence in one ring of KV cells and tags each cell with the
//! sequences it belongs to (`src/llama-kv-cells.h`). Here each sequence owns its own
//! KV buffer and step records, sized for the full context, and the model's "active"
//! buffers are swapped in when a sequence is selected. What this gives:
//!
//! - `seq_rm` (drop a tail), `seq_cp` (copy a prefix into another sequence),
//!   `seq_len`, `select`;
//! - [`QuantModel::decode_batch`]: one forward pass for the next token of up to
//!   [`MAX_MULTI`] sequences, each at its own position. The matrix products read every
//!   weight once for the whole batch; RoPE, the KV append and attention run per row
//!   against that row's own cache;
//! - session files: the KV state of a sequence and its tokens, with a contract check
//!   (architecture, model fingerprint, checksum) before anything is uploaded;
//! - context shift by recomputation ([`shift_plan`]), exact rather than llama.cpp's
//!   re-rotation of cached keys.
//!
//! Removing positions from the middle of a sequence in place (llama.cpp `seq_rm` with
//! `p1 < len` plus `seq_add`) needs a key re-rotation kernel; it is refused here and
//! the context shift recomputes instead.

use std::io::{Read, Write};
use std::path::Path;

use iara_hip::dispatch::GpuPtr;
use iara_hip::kernel::Args;

use super::{
    VERIFY_TOKENS, nap, typical,
    ATTN_COUNTERS, ATTN_HEADS_PER_JOB, ATTN_POS_PER_JOB, QuantConfig, QuantModel, STEP_BYTES, STEP_GROUPS, TOKEN_TILE,
    offset, part_bytes, round4k, token_record,
};

/// Most sequences one [`QuantModel::decode_batch`] call takes (one token tile).
pub const MAX_MULTI: usize = TOKEN_TILE;

/// Wall-clock seconds spent in the phases of `decode_batch`, summed over steps (enable with
/// `QuantModel::multi_phases = Some(Default::default())`). No profiler: `Instant` around
/// each phase, and one stream sync before the logits copy so the GPU time and the copy are
/// apart.
#[derive(Clone, Copy, Debug, Default)]
pub struct MultiPhases {
    /// Steps timed.
    pub steps: u64,
    /// Rows (sequences) over those steps.
    pub rows: u64,
    /// Host checks and the token upload.
    pub upload_s: f64,
    /// Host time issuing the kernels (they run asynchronously).
    pub queue_s: f64,
    /// Waiting for the GPU to finish the step after the last launch.
    pub gpu_s: f64,
    /// Copying every row's logits to the host.
    pub copy_s: f64,
    /// Steps that ran as one fused launch (`multi_fused`); they are not in the fields above.
    pub fused_steps: u64,
    /// Rows of those steps.
    pub fused_rows: u64,
    /// Wall-clock seconds of those steps, launches and logits copy included.
    pub fused_s: f64,
}

/// Cache buffers of one sequence while it is not the active one.
#[derive(Clone, Copy, Debug)]
pub(super) struct SeqSlot {
    pub(super) kv: GpuPtr,
    pub(super) steps: GpuPtr,
    pub(super) len: usize,
    pub(super) dirty: usize,
}

/// Device buffers of [`QuantModel::decode_batch`].
#[derive(Clone, Copy, Debug)]
pub(super) struct MultiBuffers {
    /// Step records of the batch rows, `[MAX_MULTI]`.
    pub(super) steps: GpuPtr,
    /// Logits, `[MAX_MULTI][vocab]`.
    pub(super) logits: GpuPtr,
}

/// Bytes of one row of the `qd_attn_rows` table (`QdRow` in `qinfer.hip`): KV address,
/// position, padding.
pub const ROW_BYTES: usize = 16;

// The row table sits after the token records in `MultiBuffers::steps` (one 4 KB page).
const _: () = assert!(MAX_MULTI * (STEP_BYTES + ROW_BYTES) <= 4096);

/// Device buffers of the rows option of `decode_batch` ([`QuantModel::multi_attn_rows`]),
/// allocated on its first use: partial attention results and column sums per row.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowBuffers {
    /// `[MAX_MULTI][part_bytes]`, the counters of each row zeroed.
    pub(super) part: GpuPtr,
    /// Column sums of the attention output, `[MAX_MULTI][q / 16]` (written, not read).
    pub(super) att16: GpuPtr,
}

/// Mirror of `attn_parts` in `qinfer.h`: ranges that `n` positions are cut into, given
/// `sets` (kv head, head group) pairs and `g` workgroups.
pub fn attn_parts(n: usize, sets: usize, g: usize) -> usize {
    if n <= 128 {
        return 1;
    }
    let need = n.div_ceil(ATTN_POS_PER_JOB);
    let want = n.div_ceil(128);
    want.min(g / sets).max(need)
}

/// Floats of partial results the decode attention of one token at position `pos` (cache
/// holding `pos` tokens) writes with `g` workgroups: counters, then one record per job.
pub fn attn_part_floats(c: &QuantConfig, pos: usize, g: usize) -> usize {
    let sets = c.n_kv_heads * (c.n_heads / c.n_kv_heads).div_ceil(ATTN_HEADS_PER_JOB);
    ATTN_COUNTERS + sets * attn_parts(pos + 1, sets, g) * ATTN_HEADS_PER_JOB * (c.d_head + 2)
}

/// Checks of a `decode_batch` call, before anything runs: 1 to [`MAX_MULTI`] items, existing
/// and distinct sequences, tokens inside the vocabulary, room for one more token in each
/// (`len_of(s)` = cached tokens of sequence `s`).
pub fn check_batch(items: &[(usize, u32)], n_seqs: usize, vocab: usize, max_seq: usize, len_of: impl Fn(usize) -> usize) -> Result<(), String> {
    if items.is_empty() || items.len() > MAX_MULTI {
        return Err(format!("decode_batch takes 1 to {MAX_MULTI} sequences, got {}", items.len()));
    }
    for (i, &(s, t)) in items.iter().enumerate() {
        if s >= n_seqs {
            return Err(format!("sequence {s} does not exist ({n_seqs} sequences)"));
        }
        if items[..i].iter().any(|&(o, _)| o == s) {
            return Err(format!("sequence {s} appears twice in one batch"));
        }
        if t as usize >= vocab {
            return Err(format!("token {t} outside the vocabulary"));
        }
        if len_of(s) >= max_seq {
            return Err(format!("sequence {s} is full ({max_seq} tokens)"));
        }
    }
    Ok(())
}

/// Write the token records and then the `qd_attn_rows` table for `rows` = `(token, KV
/// address, cache length)` into `out`, laid out as `MultiBuffers::steps` holds them:
/// `MAX_MULTI` records, then one [`ROW_BYTES`] row each. Returns the bytes to upload.
pub fn multi_records(rows: &[(u32, u64, usize)], max_seq: usize, out: &mut [u8; MAX_MULTI * (STEP_BYTES + ROW_BYTES)]) -> Result<usize, String> {
    if rows.is_empty() || rows.len() > MAX_MULTI {
        return Err(format!("1 to {MAX_MULTI} rows, got {}", rows.len()));
    }
    let table = MAX_MULTI * STEP_BYTES;
    for (i, &(t, kv, len)) in rows.iter().enumerate() {
        if len >= max_seq {
            return Err(format!("row {i} at position {len} of a {max_seq}-token cache"));
        }
        out[i * STEP_BYTES..(i + 1) * STEP_BYTES].copy_from_slice(&token_record(t));
        let r = &mut out[table + i * ROW_BYTES..table + (i + 1) * ROW_BYTES];
        r[..8].copy_from_slice(&kv.to_le_bytes());
        r[8..12].copy_from_slice(&(len as i32).to_le_bytes());
        r[12..].fill(0);
    }
    Ok(out.len())
}

/// What a context shift keeps: llama.cpp's server rule (`server-context.cpp`,
/// `update_slots`): keep the first `n_keep` tokens, drop the next `n_discard`, slide
/// the rest back. `n_discard = 0` means half of what follows `n_keep`, as llama.cpp.
/// Returns `(n_keep, n_discard)`: `n_keep` clamped to `len - 4` (llama.cpp clamps to
/// `n_ctx - 4`), at least one token dropped.
pub fn shift_plan(len: usize, n_keep: usize, n_discard: usize) -> Result<(usize, usize), String> {
    if len < 2 {
        return Err(format!("nothing to shift in a context of {len} tokens"));
    }
    let keep = n_keep.min(len.saturating_sub(4));
    let rest = len - keep;
    let discard = if n_discard == 0 { (rest / 2).max(1) } else { n_discard.min(rest) };
    Ok((keep, discard))
}

/// Tokens after a context shift of `tokens` with [`shift_plan`]'s result.
pub fn shifted_tokens(tokens: &[u32], keep: usize, discard: usize) -> Vec<u32> {
    let mut out = tokens[..keep.min(tokens.len())].to_vec();
    out.extend_from_slice(&tokens[(keep + discard).min(tokens.len())..]);
    out
}

// ── Session files ────────────────────────────────────────────────────────────

/// First bytes of a session file.
pub const SESSION_MAGIC: &[u8; 8] = b"IARAKV\0\x01";
/// Format version written by [`QuantModel::save_session`].
pub const SESSION_VERSION: u32 = 1;
/// Bytes of the fixed header (magic, version, 6 dims, fingerprint, tokens, reserved).
pub const SESSION_HEADER: usize = 8 + 4 + 6 * 4 + 8 + 4 + 4;

/// Header of a session file: what the KV state was computed with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionHeader {
    /// `[n_layers, d_model, n_heads, n_kv_heads, d_head, vocab]`.
    pub dims: [u32; 6],
    /// Fingerprint of the weights (see [`model_fingerprint`]).
    pub fingerprint: u64,
    /// Cached tokens.
    pub n_tokens: u32,
}

impl SessionHeader {
    /// Header for `cfg`.
    pub fn new(cfg: &QuantConfig, fingerprint: u64, n_tokens: usize) -> Self {
        Self { dims: dims_of(cfg), fingerprint, n_tokens: n_tokens as u32 }
    }

    /// Serialise to [`SESSION_HEADER`] bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(SESSION_HEADER);
        b.extend_from_slice(SESSION_MAGIC);
        b.extend(SESSION_VERSION.to_le_bytes());
        for d in self.dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(self.fingerprint.to_le_bytes());
        b.extend(self.n_tokens.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b
    }

    /// Parse and check the fixed header.
    pub fn decode(b: &[u8]) -> Result<Self, String> {
        if b.len() < SESSION_HEADER {
            return Err("session file is shorter than its header".into());
        }
        if &b[..8] != SESSION_MAGIC {
            return Err("not an IARA session file".into());
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let version = u32_at(8);
        if version != SESSION_VERSION {
            return Err(format!("session file version {version}, this build reads {SESSION_VERSION}"));
        }
        let mut dims = [0u32; 6];
        for (i, d) in dims.iter_mut().enumerate() {
            *d = u32_at(12 + 4 * i);
        }
        let fingerprint = u64::from_le_bytes(b[36..44].try_into().unwrap());
        Ok(Self { dims, fingerprint, n_tokens: u32_at(44) })
    }

    /// Bytes of K and V of one layer for `n` tokens; `None` on overflow (hostile header).
    pub fn layer_bytes(&self, n: usize) -> Option<usize> {
        4usize.checked_mul(self.dims[3] as usize)?.checked_mul(self.dims[4] as usize)?.checked_mul(n)
    }

    /// Exact file size for this header; `None` on overflow (hostile header).
    pub fn file_bytes(&self) -> Option<usize> {
        let n = self.n_tokens as usize;
        let kv = (self.dims[0] as usize).checked_mul(self.layer_bytes(n)?)?;
        SESSION_HEADER.checked_add(n.checked_mul(4)?)?.checked_add(kv)?.checked_add(8)
    }

    /// Check that a model with `cfg`, `fingerprint` and a context of `max_seq` can take
    /// this state.
    pub fn check(&self, cfg: &QuantConfig, fingerprint: u64, max_seq: usize) -> Result<(), String> {
        if self.dims != dims_of(cfg) {
            return Err(format!("session was saved by a model with dims {:?}, this one has {:?}", self.dims, dims_of(cfg)));
        }
        if self.fingerprint != fingerprint {
            return Err(format!("session fingerprint {:#x} does not match the loaded weights ({fingerprint:#x})", self.fingerprint));
        }
        if self.n_tokens as usize > max_seq {
            return Err(format!("session holds {} tokens, the context is {max_seq}", self.n_tokens));
        }
        Ok(())
    }
}

fn dims_of(c: &QuantConfig) -> [u32; 6] {
    [c.n_layers, c.d_model, c.n_heads, c.n_kv_heads, c.d_head, c.vocab].map(|v| v as u32)
}

/// FNV-1a over `parts`, in order.
pub fn fnv1a(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for &b in *p {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Fingerprint of a model: FNV-1a of its architecture and of sampled weight bytes
/// (`samples` = a few slices of the weight file, e.g. the first bytes of some
/// tensors). Two different weight files give different fingerprints with high
/// probability; it is a guard against loading a session into the wrong model, not a
/// security check.
pub fn model_fingerprint(cfg: &QuantConfig, samples: &[&[u8]]) -> u64 {
    let dims: Vec<u8> = dims_of(cfg).iter().flat_map(|d| d.to_le_bytes()).collect();
    let mut parts: Vec<&[u8]> = vec![&dims];
    parts.extend_from_slice(samples);
    fnv1a(&parts)
}

/// Parse a whole session file already in memory for a model with `cfg`, `fingerprint` and a
/// context of `max_seq`: the header is checked against the model first (so no size computed
/// from it can overflow), then the size, the checksum and the token range.
/// Returns `(header, tokens, kv)`; `kv` is `[layer][K then V][kv head][n][d_head]` f16.
pub fn parse_session<'a>(
    bytes: &'a [u8],
    cfg: &QuantConfig,
    fingerprint: u64,
    max_seq: usize,
) -> Result<(SessionHeader, Vec<u32>, &'a [u8]), String> {
    let h = SessionHeader::decode(bytes)?;
    h.check(cfg, fingerprint, max_seq)?;
    let vocab = cfg.vocab;
    let size = h.file_bytes().ok_or("session header sizes overflow")?;
    if bytes.len() != size {
        return Err(format!("session file has {} bytes, its header says {size}", bytes.len()));
    }
    let body = &bytes[..bytes.len() - 8];
    let sum = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
    if fnv1a(&[body]) != sum {
        return Err("session file checksum mismatch".into());
    }
    let n = h.n_tokens as usize;
    let tokens: Vec<u32> = bytes[SESSION_HEADER..SESSION_HEADER + 4 * n]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
        return Err(format!("session token {t} is outside the vocabulary of {vocab}"));
    }
    Ok((h, tokens, &body[SESSION_HEADER + 4 * n..]))
}

impl QuantModel {
    /// Device bytes of one sequence's buffers (KV cache and step records).
    fn seq_bytes(&self) -> (usize, usize) {
        let k = self.cfg.n_kv_heads * self.cfg.d_head;
        (round4k(self.cfg.n_layers * 2 * k * self.max_seq * 2), round4k((self.max_seq + 1) * STEP_BYTES))
    }

    /// Make room for `n` sequences in total (ids `0..n`; sequence 0 is the one the
    /// single-sequence API has always used). Allocates the extra caches once; refuses
    /// when the card would pass 80 % of its memory.
    pub fn set_sequences(&mut self, n: usize) -> Result<(), String> {
        if n == 0 || n > 64 {
            return Err(format!("sequences must be 1 to 64, got {n}"));
        }
        if self.seqs.is_empty() {
            self.seqs.push(SeqSlot { kv: self.kv, steps: self.steps, len: self.len, dirty: self.dirty });
        }
        let (kv_b, st_b) = self.seq_bytes();
        let extra = n.saturating_sub(self.seqs.len()) * (kv_b + st_b)
            + if self.multi.is_none() { round4k(MAX_MULTI * STEP_BYTES) + round4k(MAX_MULTI * self.cfg.vocab * 4) } else { 0 };
        if extra > 0 {
            let (free, total) = iara_hip::device::mem_info().map_err(|e| e.to_string())?;
            if (total - free) + extra > total / 10 * 8 {
                return Err(format!("{n} sequences need {:.2} GB more, which would pass 80 % of the card", extra as f64 / 1e9));
            }
        }
        let err = |e: iara_hip::HipError| e.to_string();
        if self.multi.is_none() {
            let steps = self.gpu.alloc_bytes(round4k(MAX_MULTI * STEP_BYTES)).map_err(err)?;
            self.allocs.push(steps);
            let logits = self.gpu.alloc_bytes(round4k(MAX_MULTI * self.cfg.vocab * 4)).map_err(err)?;
            self.allocs.push(logits);
            self.multi = Some(MultiBuffers { steps, logits });
        }
        while self.seqs.len() < n {
            let kv = self.gpu.alloc_bytes(kv_b).map_err(err)?;
            self.allocs.push(kv);
            let steps = self.gpu.alloc_bytes(st_b).map_err(err)?;
            self.allocs.push(steps);
            let zeros = vec![0u8; (self.max_seq + 1) * STEP_BYTES];
            // SAFETY: `steps` was just allocated with at least this size.
            unsafe { self.gpu.copy_h2d_bytes(&zeros, steps).map_err(err)? };
            self.seqs.push(SeqSlot { kv, steps, len: 0, dirty: 0 });
        }
        Ok(())
    }

    /// Number of sequences (1 until [`set_sequences`](Self::set_sequences)).
    pub fn n_sequences(&self) -> usize {
        self.seqs.len().max(1)
    }

    /// Sequence the single-sequence API (`feed`, `rewind`, `read_logits`, ...) works on.
    pub fn active_sequence(&self) -> usize {
        self.active
    }

    /// Cached tokens of sequence `s`.
    pub fn seq_len(&self, s: usize) -> usize {
        if s == self.active { self.len } else { self.seqs[s].len }
    }

    fn slot(&self, s: usize) -> SeqSlot {
        if s == self.active {
            SeqSlot { kv: self.kv, steps: self.steps, len: self.len, dirty: self.dirty }
        } else {
            self.seqs[s]
        }
    }

    fn check_seq(&self, s: usize) -> Result<(), String> {
        if s >= self.n_sequences() { Err(format!("sequence {s} does not exist ({} sequences)", self.n_sequences())) } else { Ok(()) }
    }

    /// Make sequence `s` the active one.
    pub fn select(&mut self, s: usize) -> Result<(), String> {
        self.check_seq(s)?;
        if s == self.active {
            return Ok(());
        }
        self.gpu.synchronize().map_err(|e| e.to_string())?;
        self.seqs[self.active] = SeqSlot { kv: self.kv, steps: self.steps, len: self.len, dirty: self.dirty };
        let n = self.seqs[s];
        (self.kv, self.steps, self.len, self.dirty, self.active) = (n.kv, n.steps, n.len, n.dirty, s);
        // The single-launch steps read the cache and records through the descriptors.
        self.upload_descriptor()
    }

    /// Keep the first `p0` tokens of sequence `s` (llama.cpp `seq_rm(s, p0, -1)`).
    pub fn seq_rm(&mut self, s: usize, p0: usize) -> Result<(), String> {
        self.check_seq(s)?;
        let back = self.active;
        self.select(s)?;
        let r = self.rewind(p0.min(self.len));
        self.select(back)?;
        r
    }

    /// Copy the first `n` cached tokens of `src` into `dst`, replacing what `dst` held
    /// (llama.cpp `seq_cp` of positions `0..n`; here a device copy, not shared cells).
    pub fn seq_cp(&mut self, src: usize, dst: usize, n: usize) -> Result<(), String> {
        self.check_seq(src)?;
        self.check_seq(dst)?;
        if src == dst {
            return Ok(());
        }
        let a = self.slot(src);
        if n > a.len {
            return Err(format!("sequence {src} holds {} tokens, cannot copy {n}", a.len));
        }
        self.gpu.synchronize().map_err(|e| e.to_string())?;
        let b = self.slot(dst);
        let c = &self.cfg;
        let (kh, dh) = (c.n_kv_heads, c.d_head);
        let half = kh * self.max_seq * dh * 2;
        for l in 0..c.n_layers {
            for kv in 0..2 {
                for h in 0..kh {
                    let o = l * 2 * half + kv * half + h * self.max_seq * dh * 2;
                    // SAFETY: both caches have the same layout and n <= max_seq rows.
                    unsafe { self.gpu.copy_d2d(offset(a.kv, o), offset(b.kv, o), n * dh * 2).map_err(|e| e.to_string())? };
                }
            }
        }
        // Records 0..n carry the tokens; everything from n on must be zero.
        // SAFETY: both record buffers hold max_seq + 1 records.
        unsafe { self.gpu.copy_d2d(a.steps, b.steps, n * STEP_BYTES).map_err(|e| e.to_string())? };
        let back = self.active;
        self.select(dst)?;
        // Records from n on still hold dst's old content: rewind zeroes them.
        self.dirty = b.dirty.max(n + 1);
        let r = self.rewind(n);
        self.select(back)?;
        r
    }

    /// Append one token to each listed sequence in one forward pass and write the
    /// logits after each into `logits` (`[items.len()][vocab]`). Sequences must be
    /// distinct; at most [`MAX_MULTI`] of them.
    pub fn decode_batch(&mut self, items: &[(usize, u32)], logits: &mut [f32]) -> Result<(), String> {
        let n = items.len();
        let vocab = self.cfg.vocab;
        if n == 0 || n > MAX_MULTI {
            return Err(format!("decode_batch takes 1 to {MAX_MULTI} sequences, got {n}"));
        }
        if logits.len() != n * vocab {
            return Err(format!("logits buffer holds {}, need {}", logits.len(), n * vocab));
        }
        let Some(mb) = self.multi else { return Err("call set_sequences first".into()) };
        // Every item is checked before anything runs: a bad batch changes no sequence.
        check_batch(items, self.n_sequences(), vocab, self.max_seq, |s| self.slot(s).len)?;
        let mut slots = [SeqSlot { kv: GpuPtr::null(), steps: GpuPtr::null(), len: 0, dirty: 0 }; MAX_MULTI];
        for (i, &(s, _)) in items.iter().enumerate() {
            slots[i] = self.slot(s);
        }
        if n < self.multi_single_below {
            // Each row on the single path; the active sequence is restored afterwards. Past
            // the check above only a device error can stop this midway (then the rows before
            // it have advanced), as on the batched path.
            let back = self.active;
            for (i, &(s, t)) in items.iter().enumerate() {
                self.select(s)?;
                self.feed(&[t]);
                self.read_logits_into(&mut logits[i * vocab..(i + 1) * vocab])?;
            }
            return self.select(back);
        }
        let tf = self.multi_phases.is_some().then(std::time::Instant::now);
        if self.fused_rows(items, &slots[..n], mb, logits)? {
            if let (Some(p), Some(tf)) = (self.multi_phases.as_mut(), tf) {
                p.fused_steps += 1;
                p.fused_rows += n as u64;
                p.fused_s += tf.elapsed().as_secs_f64();
            }
            self.advance(items);
            return Ok(());
        }
        let timed = self.multi_phases.is_some();
        let t0 = timed.then(std::time::Instant::now);
        let rows = if self.multi_attn_rows {
            let rb = self.row_buffers()?;
            let mut table = [0u8; MAX_MULTI * (STEP_BYTES + ROW_BYTES)];
            let mut r = [(0u32, 0u64, 0usize); MAX_MULTI];
            for (i, &(_, t)) in items.iter().enumerate() {
                r[i] = (t, slots[i].kv.0 as u64, slots[i].len);
            }
            let bytes = multi_records(&r[..n], self.max_seq, &mut table)?;
            // SAFETY: `mb.steps` is one 4 KB page, which holds the records and the table
            // (checked at compile time next to ROW_BYTES).
            unsafe { self.gpu.copy_h2d_bytes(&table[..bytes], mb.steps).map_err(|e| e.to_string())? };
            Some(rb)
        } else {
            // On the stack: no heap allocation per step (n <= MAX_MULTI, checked above).
            let mut records = [0u8; MAX_MULTI * STEP_BYTES];
            for (r, &(_, t)) in records.chunks_exact_mut(STEP_BYTES).zip(items) {
                r.copy_from_slice(&token_record(t));
            }
            // SAFETY: `mb.steps` holds MAX_MULTI records.
            unsafe { self.gpu.copy_h2d_bytes(&records[..n * STEP_BYTES], mb.steps).map_err(|e| e.to_string())? };
            None
        };
        let t1 = timed.then(std::time::Instant::now);
        self.queue_multi(&slots[..n], mb, rows);
        let t2 = timed.then(std::time::Instant::now);
        if timed {
            self.gpu.synchronize().map_err(|e| e.to_string())?;
        }
        let t3 = timed.then(std::time::Instant::now);
        // SAFETY: `mb.logits` holds MAX_MULTI rows of `vocab` floats.
        unsafe { self.gpu.copy_d2h(mb.logits, logits).map_err(|e| e.to_string())? };
        if let (Some(p), Some(t0), Some(t1), Some(t2), Some(t3)) = (self.multi_phases.as_mut(), t0, t1, t2, t3) {
            p.steps += 1;
            p.rows += n as u64;
            p.upload_s += (t1 - t0).as_secs_f64();
            p.queue_s += (t2 - t1).as_secs_f64();
            p.gpu_s += (t3 - t2).as_secs_f64();
            p.copy_s += t3.elapsed().as_secs_f64();
        }
        self.advance(items);
        Ok(())
    }

    /// One more cached token in each sequence of `items`.
    fn advance(&mut self, items: &[(usize, u32)]) {
        for &(s, _) in items {
            if s == self.active {
                self.len += 1;
                self.dirty = self.dirty.max(self.len + 1);
            } else {
                let q = &mut self.seqs[s];
                q.len += 1;
                q.dirty = q.dirty.max(q.len + 1);
            }
        }
    }

    /// The `multi_fused` path of `decode_batch`: all rows in ONE single-launch step
    /// (`qv_rows_step_*` on the buffers of `verify_greedy`), when the option is on, the batch
    /// has at most [`VERIFY_TOKENS`] rows and the single-launch step is in use. Returns false
    /// when it did not run (then the caller runs the batched kernels; a step that stayed
    /// cancelled after `step_retries` relaunches counts in `fallback_steps`). Nothing is
    /// written to the caches by a cancelled launch.
    fn fused_rows(&mut self, items: &[(usize, u32)], slots: &[SeqSlot], mb: MultiBuffers, logits: &mut [f32]) -> Result<bool, String> {
        let n = items.len();
        let top = slots.iter().map(|s| s.len).max().unwrap_or(0);
        let groups = self.step_groups_at(top);
        if !self.multi_fused || n > VERIFY_TOKENS || groups == 0 || self.profile.is_some() {
            return Ok(false);
        }
        let err = |e: iara_hip::HipError| e.to_string();
        let long = self.long_at(top);
        let mut table = [0u8; MAX_MULTI * (STEP_BYTES + ROW_BYTES)];
        let mut r = [(0u32, 0u64, 0usize); MAX_MULTI];
        for (i, &(_, t)) in items.iter().enumerate() {
            r[i] = (t, slots[i].kv.0 as u64, slots[i].len);
        }
        let bytes = multi_records(&r[..n], self.max_seq, &mut table)?;
        // SAFETY: `mb.steps` is one 4 KB page holding the records and the row table.
        unsafe { self.gpu.copy_h2d_bytes(&table[..bytes], mb.steps).map_err(err)? };
        let rows = offset(mb.steps, MAX_MULTI * STEP_BYTES);
        // Token records (padding rows read token 0 and are never stored), then the argmax
        // records; counter and state words zero.
        let mut rec = [0u8; 2 * VERIFY_TOKENS * STEP_BYTES];
        for k in 0..VERIFY_TOKENS {
            let t = items.get(k).map_or(0, |x| x.1);
            rec[k * STEP_BYTES..(k + 1) * STEP_BYTES].copy_from_slice(&token_record(t));
        }
        let kernel = self.rows_kernel[long as usize];
        for _ in 0..=self.step_retries {
            // Test hook (`force_cancels`): state word of record 0 = ST_CANCEL (2), so every
            // workgroup returns at the handshake; otherwise 0.
            let force = self.force_cancels > 0;
            self.force_cancels -= force as u32;
            rec[12..16].copy_from_slice(&(if force { 2u32 } else { 0 }).to_le_bytes());
            // SAFETY: `verify.steps` holds 2 * VERIFY_TOKENS records.
            unsafe { self.gpu.copy_h2d_bytes(&rec, self.verify.steps).map_err(err)? };
            let t0 = std::time::Instant::now();
            self.launch(kernel, "rows_step", groups, 256, Args::new()
                .ptr(self.verify.desc.0 as *const u8).ptr(rows.0 as *const u8).dim(n));
            nap(self.rows_seconds);
            let mut st = [0i32; 4];
            // SAFETY: record 0 of `verify.steps`.
            unsafe { self.gpu.copy_d2h_i32(self.verify.steps, &mut st).map_err(err)? };
            if st[3] == 1 {
                self.rows_seconds = typical(self.rows_seconds, t0.elapsed().as_secs_f64());
                let (vocab, pad) = (self.cfg.vocab, self.cfg.vocab.next_multiple_of(self.wave));
                if pad == vocab {
                    // SAFETY: `verify.logits` holds VERIFY_TOKENS rows of `pad` floats.
                    unsafe { self.gpu.copy_d2h(self.verify.logits, &mut logits[..n * vocab]).map_err(err)? };
                } else {
                    for k in 0..n {
                        // SAFETY: as above, row k starts at k * pad floats.
                        unsafe { self.gpu.copy_d2h(offset(self.verify.logits, k * pad * 4), &mut logits[k * vocab..(k + 1) * vocab]).map_err(err)? };
                    }
                }
                return Ok(true);
            }
            self.cancelled_steps += 1;
        }
        self.fallback_steps += 1;
        Ok(false)
    }

    /// Buffers of the rows option, allocated (and the attention counters zeroed) on first
    /// use; refused when the card would pass 80 % of its memory.
    fn row_buffers(&mut self) -> Result<RowBuffers, String> {
        if let Some(r) = self.multi_rows {
            return Ok(r);
        }
        let err = |e: iara_hip::HipError| e.to_string();
        let pb = part_bytes(&self.cfg, self.max_seq);
        let q = self.cfg.n_heads * self.cfg.d_head;
        let (part_b, att16_b) = (round4k(MAX_MULTI * pb), round4k(MAX_MULTI * q.div_ceil(16) * 4));
        let (free, total) = iara_hip::device::mem_info().map_err(err)?;
        if (total - free) + part_b + att16_b > total / 10 * 8 {
            return Err(format!("the rows option needs {:.1} MB more, which would pass 80 % of the card", (part_b + att16_b) as f64 / 1e6));
        }
        let part = self.gpu.alloc_bytes(part_b).map_err(err)?;
        self.allocs.push(part);
        let att16 = self.gpu.alloc_bytes(att16_b).map_err(err)?;
        self.allocs.push(att16);
        let zeros = vec![0u8; ATTN_COUNTERS * 4];
        for r in 0..MAX_MULTI {
            // SAFETY: row r's part buffer starts at r * pb and holds at least the counters.
            unsafe { self.gpu.copy_h2d_bytes(&zeros, offset(part, r * pb)).map_err(err)? };
        }
        let rb = RowBuffers { part, att16 };
        self.multi_rows = Some(rb);
        Ok(rb)
    }

    /// The batched kernels of `queue_batch` with one row per sequence: shared matrix
    /// products, per-row RoPE/KV append/attention, and the output layer for every row.
    fn queue_multi(&mut self, slots: &[SeqSlot], mb: MultiBuffers, rows: Option<RowBuffers>) {
        let t = slots.len();
        // Scalars only: cloning the config would allocate (its `arch` string) on every step.
        let (n_heads, n_kv_heads, d_head, eps, vocab) = (self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.d_head, self.cfg.eps, self.cfg.vocab);
        let (d, q, k, ff, w) = (self.cfg.d_model, n_heads * d_head, n_kv_heads * d_head, self.cfg.d_ff, self.wave);
        let f = |p: GpuPtr| p.0 as *const f32;
        let m = |p: GpuPtr| p.0 as *mut f32;
        let b = self.batch;
        let tp = t.next_multiple_of(TOKEN_TILE);
        let dims = n_heads | n_kv_heads << 8 | d_head << 16;
        let null = GpuPtr::null();
        self.launch("qb_embed", "m_embed", (t * d).div_ceil(256).min(1280), 256, Args::new()
            .ptr(f(mb.steps)).dim(0).dim(t).i32(self.embed.q as i32).ptr(f(self.embed.ptr)).dim(d).ptr_mut(m(b.x)));
        let kv_layer = 2 * k * self.max_seq * 2;
        let ld = q + 2 * k;
        let part_words = part_bytes(&self.cfg, self.max_seq) / 4;
        for l in 0..self.layers.len() {
            let y = self.layers[l];
            // f16 input (`qb_input`): every product below is told so (`int8 = false`), whatever
            // form a prompt pass with `int8_prompt` wrote before.
            let input = |me: &mut Self, a: GpuPtr, wn: GpuPtr, cols: usize, mode: i32| {
                me.launch("qb_input", "m_input", tp, 256, Args::new()
                    .ptr(f(a)).ptr(f(wn)).f32(eps).dim(cols).dim(t).i32(mode).ptr_mut(m(b.xb)).ptr_mut(m(b.xs)));
            };
            let col = |p: GpuPtr, n: usize| if p.is_null() { p } else { offset(p, n * 4) };
            input(self, b.x, y.norm_in, d, 0);
            self.batch_mul("m_qkv", false, y.q, d, t, q, y.bias, b.qkv, ld, false);
            self.batch_mul("m_qkv", false, y.k, d, t, k, col(y.bias, q), offset(b.qkv, q * 4), ld, false);
            self.batch_mul("m_qkv", false, y.v, d, t, k, col(y.bias, q + k), offset(b.qkv, (q + k) * 4), ld, false);
            if let Some(rb) = rows {
                // All rows in one launch: STEP_GROUPS workgroups per row, as qi_attn.
                let table = offset(mb.steps, MAX_MULTI * STEP_BYTES);
                self.launch("qd_attn_rows", "m_attn_rows", t * STEP_GROUPS, 256, Args::new()
                    .ptr(f(b.qkv)).dim(ld).dim(dims).ptr(f(y.q_norm)).ptr(f(y.k_norm)).f32(eps).ptr(f(self.rope))
                    .ptr(f(table)).dim(l).dim(kv_layer).dim(self.max_seq).dim(STEP_GROUPS)
                    .ptr_mut(m(rb.part)).dim(part_words)
                    .ptr_mut(m(b.att)).dim(q).ptr_mut(m(rb.att16)).dim(q / 16));
            }
            for (i, s) in slots.iter().enumerate().filter(|_| rows.is_none()) {
                let kc = offset(s.kv, l * kv_layer);
                let vc = offset(kc, kv_layer / 2);
                // Row i alone: T = 1 at the sequence's own position. The query comes out
                // as [H][1][dh] f16 at row i of `b.q`, attention writes row i of `b.att`.
                let qo = offset(b.q, i * q * 2);
                self.launch("qb_rope", "m_rope", n_heads + n_kv_heads, 128.max(d_head), Args::new()
                    .ptr(f(offset(b.qkv, i * ld * 4))).dim(dims).ptr(f(y.q_norm)).ptr(f(y.k_norm)).f32(eps)
                    .ptr(f(self.rope)).ptr_mut(m(kc)).ptr_mut(m(vc)).dim(self.max_seq).dim(s.len).dim(1).ptr_mut(m(qo)));
                self.launch("qb_attn", "m_attn", n_heads, w, Args::new()
                    .ptr(f(qo)).ptr(f(kc)).ptr(f(vc)).dim(dims).dim(self.max_seq).dim(s.len).dim(1)
                    .ptr_mut(m(offset(b.att, i * q * 4))));
            }
            input(self, b.att, null, q, 2);
            self.batch_mul("m_out", false, y.o, q, t, d, null, b.x, d, true);
            input(self, b.x, y.norm_ffn, d, 0);
            self.batch_mul("m_gate_up", false, y.gate, d, t, ff, null, b.gu, 2 * ff, false);
            self.batch_mul("m_gate_up", false, y.up, d, t, ff, null, offset(b.gu, ff * 4), 2 * ff, false);
            input(self, b.gu, null, ff, 1);
            self.batch_mul("m_down", false, y.down, ff, t, d, null, b.x, d, true);
        }
        input_final(self, b.x, t, tp);
        let head = self.head;
        self.batch_mul("m_head", false, head, d, t, vocab, null, mb.logits, vocab, false);

        fn input_final(me: &mut QuantModel, x: GpuPtr, t: usize, tp: usize) {
            let b = me.batch;
            let (d, eps, norm) = (me.cfg.d_model, me.cfg.eps, me.norm_out);
            me.launch("qb_input", "m_input", tp, 256, Args::new()
                .ptr(x.0 as *const f32).ptr(norm.0 as *const f32).f32(eps).dim(d).dim(t).i32(0)
                .ptr_mut(b.xb.0 as *mut f32).ptr_mut(b.xs.0 as *mut f32));
        }
    }

    /// Write the KV state of the active sequence and its `tokens` (which must be the
    /// cached ones, `tokens.len() == cache_len()`) to `path`, with `fingerprint` (see
    /// [`model_fingerprint`]). The file is created with mode 0600.
    pub fn save_session(&mut self, path: &Path, tokens: &[u32], fingerprint: u64) -> Result<usize, String> {
        if tokens.len() != self.len {
            return Err(format!("{} tokens given, the cache holds {}", tokens.len(), self.len));
        }
        self.gpu.synchronize().map_err(|e| e.to_string())?;
        let h = SessionHeader::new(&self.cfg, fingerprint, tokens.len());
        let size = h.file_bytes().ok_or("session size overflows")?;
        let mut body = h.encode();
        body.reserve(size - body.len());
        for t in tokens {
            body.extend(t.to_le_bytes());
        }
        let (kh, dh, n) = (self.cfg.n_kv_heads, self.cfg.d_head, self.len);
        let half = kh * self.max_seq * dh * 2;
        let mut row = vec![0u8; n * dh * 2];
        for l in 0..self.cfg.n_layers {
            for kv in 0..2 {
                for hh in 0..kh {
                    let o = l * 2 * half + kv * half + hh * self.max_seq * dh * 2;
                    // SAFETY: n <= max_seq rows of this head exist.
                    unsafe { self.gpu.copy_d2h_bytes(offset(self.kv, o), &mut row).map_err(|e| e.to_string())? };
                    body.extend_from_slice(&row);
                }
            }
        }
        let sum = fnv1a(&[&body]);
        body.extend(sum.to_le_bytes());
        debug_assert_eq!(body.len(), size);
        write_private(path, &body)?;
        Ok(body.len())
    }

    /// Read a session file written by [`save_session`](Self::save_session) into the
    /// active sequence and return its tokens. Every check (size, checksum, dims,
    /// fingerprint, context, token range) passes before the cache is touched.
    pub fn load_session(&mut self, path: &Path, fingerprint: u64) -> Result<Vec<u32>, String> {
        let c = &self.cfg;
        let most = SessionHeader::new(c, fingerprint, self.max_seq).file_bytes().ok_or("context too large")?;
        let bytes = read_private(path, most)?;
        let (_, tokens, kv) = parse_session(&bytes, c, fingerprint, self.max_seq)?;
        let (kh, dh, n) = (c.n_kv_heads, c.d_head, tokens.len());
        let half = kh * self.max_seq * dh * 2;
        self.gpu.synchronize().map_err(|e| e.to_string())?;
        let mut at = 0;
        for l in 0..c.n_layers {
            for v in 0..2 {
                for hh in 0..kh {
                    let o = l * 2 * half + v * half + hh * self.max_seq * dh * 2;
                    // SAFETY: n <= max_seq rows (checked) of this head exist.
                    unsafe { self.gpu.copy_h2d_bytes(&kv[at..at + n * dh * 2], offset(self.kv, o)).map_err(|e| e.to_string())? };
                    at += n * dh * 2;
                }
            }
        }
        let records: Vec<u8> = tokens.iter().flat_map(|t| token_record(*t)).collect();
        // SAFETY: records 0..n exist.
        unsafe { self.gpu.copy_h2d_bytes(&records, self.steps).map_err(|e| e.to_string())? };
        self.dirty = self.dirty.max(self.len + 1).max(n + 1);
        self.rewind(n)?;
        Ok(tokens)
    }

    /// Logits after the last token of the active sequence, recomputed: drop the last
    /// cached token and feed it again (used after [`load_session`](Self::load_session),
    /// whose file holds no logits, as llama.cpp evaluates at least one token).
    pub fn refeed_last(&mut self, last: u32) -> u32 {
        assert!(self.len > 0, "empty cache");
        self.rewind(self.len - 1).expect("rewind");
        self.feed(&[last])
    }
}

/// Write `bytes` to `path` with mode 0600 (owner only), replacing it atomically. The
/// temporary file is created new (never an existing file, never through a symbolic link), so
/// a planted link or a looser leftover file cannot redirect or loosen the write.
fn write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = path.with_extension("partial");
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| format!("session file {}: {e}", tmp.display()))?;
    let r = f.write_all(bytes).and_then(|_| f.sync_all()).and_then(|_| std::fs::rename(&tmp, path));
    if let Err(e) = r {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("session file: {e}"));
    }
    Ok(())
}

/// Read a session file: a regular file (not followed through a link), not writable by group
/// or others, at most `most` bytes (checked on the open descriptor, and enforced while reading).
fn read_private(path: &Path, most: usize) -> Result<Vec<u8>, String> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let f = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|e| format!("session file: {e}"))?;
    let meta = f.metadata().map_err(|e| format!("session file: {e}"))?;
    if !meta.is_file() {
        return Err("session file is not a regular file".into());
    }
    if meta.permissions().mode() & 0o022 != 0 {
        return Err("session file is writable by group or others".into());
    }
    if meta.len() > most as u64 {
        return Err(format!("session file has {} bytes, more than a full context ({most})", meta.len()));
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    f.take(most as u64 + 1).read_to_end(&mut bytes).map_err(|e| format!("session file: {e}"))?;
    if bytes.len() > most {
        return Err(format!("session file grew past a full context ({most} bytes)"));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> QuantConfig {
        QuantConfig {
            arch: "qwen2".into(), n_layers: 2, d_model: 64, n_heads: 4, n_kv_heads: 2, d_head: 16, d_ff: 128,
            vocab: 100, eps: 1e-6, rope_base: 10000.0, max_context: 4096,
        }
    }

    fn session(n: usize, fp: u64) -> Vec<u8> {
        let c = cfg();
        let h = SessionHeader::new(&c, fp, n);
        let mut b = h.encode();
        for t in 0..n as u32 {
            b.extend((t * 7 % 100).to_le_bytes());
        }
        b.extend((0..c.n_layers * h.layer_bytes(n).unwrap()).map(|i| (i * 31 % 251) as u8));
        let s = fnv1a(&[&b]);
        b.extend(s.to_le_bytes());
        b
    }

    fn qwen(n_layers: usize, d_model: usize, n_heads: usize, n_kv_heads: usize, d_head: usize) -> QuantConfig {
        QuantConfig { n_layers, d_model, n_heads, n_kv_heads, d_head, d_ff: 4 * d_model, vocab: 151_936, ..cfg() }
    }

    #[test]
    fn rows_option_part_buffer_holds_every_position_of_every_row() {
        // Qwen2.5-0.5B, 1.5B and Qwen3-4B head layouts, short and long contexts.
        for c in [qwen(24, 896, 14, 2, 64), qwen(28, 1536, 12, 2, 128), qwen(36, 2560, 32, 8, 128)] {
            for max_seq in [1024, 4096, 8192, 32768] {
                let words = part_bytes(&c, max_seq) / 4;
                for pos in (0..max_seq).step_by(97).chain([max_seq - 1]) {
                    let need = attn_part_floats(&c, pos, STEP_GROUPS);
                    assert!(need <= words, "{} heads, pos {pos}/{max_seq}: {need} > {words}", c.n_heads);
                }
            }
        }
    }

    #[test]
    fn attn_parts_mirror_matches_the_kernel_rule() {
        // Short contexts: one part. Then at least ceil(n / 512), at most what fits the grid.
        assert_eq!(attn_parts(128, 4, 88), 1);
        assert_eq!(attn_parts(129, 4, 88), 2);
        assert_eq!(attn_parts(4000, 4, 88), 22);
        assert_eq!(attn_parts(32768, 4, 88), 64);
        assert_eq!(attn_parts(4000, 8, 88), 11);
    }

    #[test]
    fn check_batch_refuses_before_anything_runs() {
        let lens = [5usize, 4095, 0];
        let len = |s: usize| lens[s];
        assert!(check_batch(&[(0, 1), (2, 7)], 3, 100, 4096, len).is_ok());
        // Each bad item is refused even when it comes last, after good ones.
        assert!(check_batch(&[(0, 1), (3, 7)], 3, 100, 4096, len).unwrap_err().contains("does not exist"));
        assert!(check_batch(&[(0, 1), (2, 7), (0, 2)], 3, 100, 4096, len).unwrap_err().contains("twice"));
        assert!(check_batch(&[(0, 1), (2, 100)], 3, 100, 4096, len).unwrap_err().contains("vocabulary"));
        assert!(check_batch(&[(0, 1), (1, 7)], 3, 100, 4095, len).unwrap_err().contains("full"));
        assert!(check_batch(&[], 3, 100, 4096, len).is_err());
        assert!(check_batch(&[(0, 1); MAX_MULTI + 1], 3, 100, 4096, len).is_err());
    }

    #[test]
    fn multi_records_lay_out_tokens_then_rows() {
        let mut out = [0xAAu8; MAX_MULTI * (STEP_BYTES + ROW_BYTES)];
        let rows = [(7u32, 0x1000_0000u64, 5usize), (9, 0x2000_0000, 0), (151_935, 0xFFFF_FFFF_0000, 4095)];
        assert_eq!(multi_records(&rows, 4096, &mut out).unwrap(), out.len());
        let table = MAX_MULTI * STEP_BYTES;
        for (i, &(t, kv, len)) in rows.iter().enumerate() {
            assert_eq!(out[i * STEP_BYTES..(i + 1) * STEP_BYTES], token_record(t));
            let r = &out[table + i * ROW_BYTES..table + (i + 1) * ROW_BYTES];
            assert_eq!(u64::from_le_bytes(r[..8].try_into().unwrap()), kv);
            assert_eq!(i32::from_le_bytes(r[8..12].try_into().unwrap()), len as i32);
            assert_eq!(&r[12..], &[0; 4]);
        }
        // A full row (len == max_seq) and an empty or oversized batch are refused.
        assert!(multi_records(&[(1, 0, 4096)], 4096, &mut out).is_err());
        assert!(multi_records(&[], 4096, &mut out).is_err());
        assert!(multi_records(&[(1, 0, 0); MAX_MULTI + 1], 4096, &mut out).is_err());
    }

    #[test]
    fn rows_option_offsets_stay_inside_the_batch_buffers() {
        // Row r of qd_attn_rows reads qkv + r * ld and writes att + r * q (floats): the
        // last row of a full batch must end inside the UBATCH-token batch buffers.
        for c in [qwen(24, 896, 14, 2, 64), qwen(28, 1536, 12, 2, 128), qwen(36, 2560, 32, 8, 128)] {
            let sizes = super::super::BatchBuffers::sizes(&c);
            let (q, k) = (c.n_heads * c.d_head, c.n_kv_heads * c.d_head);
            assert!(MAX_MULTI * (q + 2 * k) * 4 <= sizes[1]);
            assert!(MAX_MULTI * q * 4 <= sizes[3]);
            assert_eq!(q % 16, 0, "o16 rows of q / 16 floats");
        }
    }

    #[test]
    fn shift_plan_matches_llama_server() {
        // n_ctx full at 4096, n_keep 0: discard half of the rest, as update_slots does.
        assert_eq!(shift_plan(4096, 0, 0).unwrap(), (0, 2048));
        assert_eq!(shift_plan(4096, 100, 0).unwrap(), (100, 1998));
        assert_eq!(shift_plan(10, 4, 3).unwrap(), (4, 3));
        assert_eq!(shift_plan(10, 4, 50).unwrap(), (4, 6));
        assert_eq!(shift_plan(10, 50, 0).unwrap(), (6, 2));
        assert_eq!(shift_plan(3, 2, 0).unwrap(), (0, 1));
        assert!(shift_plan(1, 0, 0).is_err());
        let t: Vec<u32> = (0..10).collect();
        assert_eq!(shifted_tokens(&t, 2, 3), vec![0, 1, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn session_roundtrip_and_contract() {
        let c = cfg();
        let b = session(5, 42);
        let (h, tokens, kv) = parse_session(&b, &c, 42, 8).unwrap();
        assert_eq!(h.n_tokens, 5);
        assert_eq!(tokens, vec![0, 7, 14, 21, 28]);
        assert_eq!(kv.len(), c.n_layers * h.layer_bytes(5).unwrap());
        assert!(parse_session(&b, &c, 43, 8).unwrap_err().contains("fingerprint"));
        assert!(h.check(&c, 42, 8).is_ok());
        assert!(h.check(&c, 43, 8).unwrap_err().contains("fingerprint"));
        assert!(h.check(&c, 42, 4).unwrap_err().contains("context"));
        let mut other = c.clone();
        other.n_kv_heads = 4;
        assert!(h.check(&other, 42, 8).unwrap_err().contains("dims"));
    }

    #[test]
    fn session_rejects_damage() {
        let c = cfg();
        let b = session(3, 1);
        let mut flipped = b.clone();
        flipped[SESSION_HEADER + 20] ^= 1;
        assert!(parse_session(&flipped, &c, 1, 8).unwrap_err().contains("checksum"));
        assert!(parse_session(&b[..b.len() - 1], &c, 1, 8).unwrap_err().contains("bytes"));
        let mut magic = b.clone();
        magic[0] = b'X';
        assert!(parse_session(&magic, &c, 1, 8).is_err());
        let mut version = b.clone();
        version[8] = 9;
        assert!(parse_session(&version, &c, 1, 8).unwrap_err().contains("version"));
        // A token outside the vocabulary, with a valid checksum.
        let mut bad = b[..b.len() - 8].to_vec();
        bad[SESSION_HEADER..SESSION_HEADER + 4].copy_from_slice(&500u32.to_le_bytes());
        let s = fnv1a(&[&bad]);
        bad.extend(s.to_le_bytes());
        assert!(parse_session(&bad, &c, 1, 8).unwrap_err().contains("vocabulary"));
        assert!(parse_session(&b[..10], &c, 1, 8).is_err());
    }

    #[test]
    fn fingerprint_depends_on_weights_and_dims() {
        let c = cfg();
        let a = model_fingerprint(&c, &[b"abc"]);
        assert_ne!(a, model_fingerprint(&c, &[b"abd"]));
        let mut c2 = c.clone();
        c2.vocab = 101;
        assert_ne!(a, model_fingerprint(&c2, &[b"abc"]));
        assert_eq!(a, model_fingerprint(&c, &[b"abc"]));
    }

    #[test]
    fn private_write_is_0600() {
        use std::os::unix::fs::PermissionsExt;
        // Next to the test binary (inside the build folder), never the system temp folder.
        let dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let p = dir.join(format!("s-{}.kv", std::process::id()));
        write_private(&p, b"hello").unwrap();
        let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let _ = std::fs::remove_file(&p);
    }

    // A 56-byte file whose header multiplies to a wrapped size used to pass the size
    // check and panic on the token slice. The header is checked against the model first and every
    // size is computed with checked arithmetic.
    #[test]
    fn session_header_overflow_is_refused() {
        let c = cfg();
        let h = SessionHeader { dims: [1, 64, 4, 1, u32::MAX, 100], fingerprint: 1, n_tokens: 1 << 30 };
        assert!(h.file_bytes().is_none() || h.file_bytes().unwrap() > 56);
        let mut b = h.encode();
        let s = fnv1a(&[&b]);
        b.extend(s.to_le_bytes());
        let e = parse_session(&b, &c, 1, 1 << 31).unwrap_err();
        assert!(e.contains("dims"), "{e}");
        // Even a header matching the model cannot overflow: n_tokens is bounded by the context.
        let h = SessionHeader { n_tokens: u32::MAX, ..SessionHeader::new(&c, 1, 0) };
        let mut b = h.encode();
        let s = fnv1a(&[&b]);
        b.extend(s.to_le_bytes());
        assert!(parse_session(&b, &c, 1, 8).unwrap_err().contains("context"));
    }

    /// A fresh folder next to the test binary (inside the build folder), never the system temp folder.
    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::current_exe().unwrap().parent().unwrap().join(format!("seqs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    // A planted link at the temporary name is never followed (its target keeps its
    // bytes); a leftover file there is never reused with its looser mode.
    #[test]
    fn session_temp_file_is_not_followed() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("link");
        let victim = dir.join("victim");
        std::fs::write(&victim, b"keep me").unwrap();
        let p = dir.join("s.kv");
        std::os::unix::fs::symlink(&victim, dir.join("s.partial")).unwrap();
        assert!(write_private(&p, b"hello").is_err());
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep me");
        assert!(!p.exists());
        std::fs::remove_file(dir.join("s.partial")).unwrap();
        std::fs::write(dir.join("s.partial"), b"old").unwrap();
        std::fs::set_permissions(dir.join("s.partial"), std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(write_private(&p, b"hello").is_err(), "a leftover temporary file is not reused");
        std::fs::remove_file(dir.join("s.partial")).unwrap();
        write_private(&p, b"hello").unwrap();
        assert_eq!(std::fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Load refuses links, group-writable files, non-regular files and oversize files.
    #[test]
    fn session_read_checks_the_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("read");
        let p = dir.join("s.kv");
        write_private(&p, b"0123456789").unwrap();
        assert_eq!(read_private(&p, 10).unwrap(), b"0123456789");
        assert!(read_private(&p, 9).unwrap_err().contains("more than"));
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o620)).unwrap();
        assert!(read_private(&p, 10).unwrap_err().contains("writable"));
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&p, dir.join("link.kv")).unwrap();
        assert!(read_private(&dir.join("link.kv"), 10).is_err());
        assert!(read_private(&dir, 10).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
