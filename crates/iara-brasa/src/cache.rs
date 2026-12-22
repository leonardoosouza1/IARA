//! Incremental generation: a new byte costs one row of work per block.
//!
//! What earlier bytes left behind stays on the device, one slot per sequence:
//!
//! - attention: rotated keys and values of every row, per block;
//! - liquid layers: the state h after the last row, per block;
//! - scales: the running sum of the rows of the open word and of the open phrase,
//!   and the projection of the last closed one. A word (phrase) block runs only
//!   with the byte that closes a word (phrase);
//! - conv front: a function of the last 7 bytes. The folded front is linear in
//!   the embedding, so it is read from tables (`byte value x lag`, and one row per
//!   position for the position table) instead of multiplied.
//!
//! The match finder of the copier and the word boundaries advance on the host.
//!
//! A text starts with one whole-window pass ([`start`](CachedGenerator::start)),
//! which fills the slot. **Full window**: the rows of a window do not slide
//! (absolute positions, word budget and byte windows are all counted from its
//! first byte), so when byte `max_seq_len + 1` arrives the context becomes the
//! last `max_seq_len / 2` bytes and one such pass rebuilds the slot. The logits
//! always equal the full forward over [`context`](CachedGenerator::context);
//! `generate::Generator` instead slides its window by one byte at a time, so the
//! two see different contexts from that byte on.
//!
//! The weights must not change within a text: call `start` again after a training step.
//!
//! Configurations without this path are refused by [`unsupported`] with the reason;
//! they keep `generate::Generator`.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::time::Instant;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_hip::RecordedStep;
use iara_nn::transformer::{MlpBlock, NormLayer};
use iara_tensor::Tensor;

use crate::arch::{launch, Enter};
use crate::batched::{batched_supported, grid, tp, wp, zeros, BatchInput, BLOCK};
use crate::config::{BrasaConfig, Copier, Cut, Hippo};
use crate::model::BrasaModel;
use crate::precision::Precision;
use crate::side::{closes_word, level_rows, Finder, Reading, CANDIDATES, RATIO};

const DECODE: &str = "brasa_decode";
/// Sequences per step at most.
pub const MAX_SLOTS: usize = 8;
/// Whole-window passes round their length up to this (see `generate.rs`).
const LENGTH_STEP: usize = 128;
/// Words of one slot in the step record and their places (`BD_*`).
const SEQ: usize = 32;
const ROW: usize = 0;
const ON: usize = 3;
const OPEN: usize = 6;
const FIRST: usize = 8;
const CAND: usize = 12;
const BYTES: usize = 16;
/// Lags of the conv front that fit the record.
const MAX_LAGS: usize = SEQ - BYTES;
/// Positions whose scores fit the group memory of a workgroup.
const MAX_ROWS: usize = 4096;
const LEVELS: usize = RATIO.len();
/// Cached rows per workgroup of the split attention (`BD_PART`).
const PART: usize = 64;

/// How the kernels of one step are launched (see `bd_fused` in brasa_decode.hip).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Fused {
    /// About ten kernels per block (the original step).
    #[default]
    Off,
    /// One launch per block (front with the first, head with the last), its stages
    /// separated by barriers in device memory.
    Block,
    /// One launch for the whole step.
    Step,
}

/// Choices of the cached step. The default is the original step, bit for bit: every
/// option is off. On the RX 6750 XT (177 M, 2026-12-19) split attention and the recorded
/// step measured slower (363 and 377 bytes/s against 386); they stay for other cards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Matrices of the step read as fp16 copies (sums stay F32): half the weight
    /// traffic a byte costs. Changes rounding (logits move by about 5e-4 relative
    /// on the best 177 M model), so a sampled text can take another byte where the greedy one
    /// does not. The copies are made by `set_options` and again before the next
    /// step or window pass after any weight write (`BrasaModel::weights_version`).
    pub half_weights: bool,
    /// Attention of the new row split into chunks of 64 cached rows, so a step has
    /// more workgroups. Changes only the order of the sums. Off by default.
    pub split_attention: bool,
    /// Record the kernels of a step once and replay them with one call (same
    /// results bit for bit; off while `IARA_KPROF` times every kernel). Off by default.
    pub record: bool,
    /// Fewer launches per step: one per block or one in all (same logits bit for bit).
    /// One sequence, one level, no copier ([`fused_unsupported`]). Off by default.
    pub fused: Fused,
    /// [`CachedGenerator::generate`] picks the bytes on the device and feeds them to the
    /// next step itself: no copy and no wait per byte. Same conditions as `fused`.
    pub device_pick: bool,
    /// Wall time per stage of the step (embedding, norms, attention, liquid, MLP,
    /// scales, head, copies), with a device synchronization at every stage boundary,
    /// which slows the step down. Read it with [`CachedGenerator::stages`]. Off by default.
    pub diagnose: bool,
    /// Workgroups of a fused launch, 0 = one per compute unit.
    pub groups: u16,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self { half_weights: false, split_attention: false, record: false, fused: Fused::Off, device_pick: false, diagnose: false, groups: 0 }
    }
}

/// Stages timed by `DecodeOptions::diagnose`.
pub const STAGES: [&str; 12] =
    ["H2D record", "embedding", "norms", "attention", "liquid", "MLP", "second scale", "head", "D2H logits", "fused launches", "device pick", "host pick"];
const ST_RECORD: usize = 0;
const ST_FRONT: usize = 1;
const ST_NORM: usize = 2;
const ST_ATTN: usize = 3;
const ST_LIQUID: usize = 4;
const ST_MLP: usize = 5;
const ST_SCALES: usize = 6;
const ST_HEAD: usize = 7;
const ST_LOGITS: usize = 8;
const ST_FUSED: usize = 9;
const ST_PICK: usize = 10;
const ST_HOST_PICK: usize = 11;

/// Accumulated stage times of the diagnostic mode.
struct Diag {
    last: Instant,
    seconds: [f64; STAGES.len()],
    steps: u64,
}

/// How [`CachedGenerator::generate`] chooses each byte.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    /// Bytes drawn from (1 = greedy). At most 256.
    pub top_k: usize,
    /// Temperature over the `top_k` best (ignored when greedy).
    pub temperature: f32,
    /// Seed of the uniform numbers (`generate::uniform24(seed, index)`).
    pub seed: u64,
}

impl Sampler {
    /// The byte with the largest logit.
    pub const GREEDY: Sampler = Sampler { top_k: 1, temperature: 1.0, seed: 0 };
}

/// u32 words of the sync block of the fused step (`BD_SYNC_*` of brasa_decode.hip).
const SYNC_WORDS: usize = 9;
const SYNC_FAIL: usize = 4;
const SYNC_BAD: usize = 5;
const SYNC_HUNG: usize = 7;
const SYNC_INJECT: usize = 8;
/// Attempts after a cancelled fused launch before giving up.
const FUSED_RETRIES: usize = 5;
/// u64 words of `BdStepDesc` and of one `BdBlockDesc`.
const DESC_WORDS: usize = 24;
const BLOCK_WORDS: usize = 14;
/// Bytes of LDS a workgroup may use (RDNA2 and CDNA: 64 KB) and the static part of `bd_fused`.
const LDS_LIMIT: usize = 65536;
const FUSED_STATIC_LDS: usize = 5120;

/// Why the fused step or the device pick cannot run for `model` with `used` sequences.
pub fn fused_unsupported(model: &BrasaModel, used: usize) -> Option<String> {
    if let Some(why) = unsupported(model) { return Some(why); }
    if used != 1 { return Some(format!("{used} sequences (the fused step is for one)")); }
    if model.arch.as_ref().is_some_and(|a| a.copy.is_some()) { return Some("copier".into()); }
    fused_config_unsupported(&model.config)
}

/// The shape conditions of the fused step and the device pick, from the configuration alone.
/// The window must be a multiple of 4: `bd_fused` keeps the normalised input right after
/// the scores of the window in its LDS and reads it as float4.
pub fn fused_config_unsupported(c: &BrasaConfig) -> Option<String> {
    if c.arch.coarse != 0 { return Some("second and third scales".into()); }
    if c.arch.copier != Copier::Off { return Some("copier".into()); }
    if !c.max_seq_len.is_multiple_of(4) { return Some(format!("window of {} bytes (the fused step needs a multiple of 4)", c.max_seq_len)); }
    let dh = c.d_model / c.n_heads;
    if ![8, 16, 32, 64].contains(&dh) { return Some(format!("heads of {dh}")); }
    if (c.max_seq_len + c.d_model) * 4 + FUSED_STATIC_LDS > LDS_LIMIT { return Some("window + width too large for the LDS".into()); }
    None
}

/// fp16 copies of the matrices of the step, one allocation.
struct HalfWeights {
    /// F32 source, fp16 copy, elements.
    map: Vec<(GpuPtr, GpuPtr, usize)>,
    /// Owns the copies.
    _memory: Tensor,
}

impl HalfWeights {
    fn of(&self, w: GpuPtr) -> Option<GpuPtr> { self.map.iter().find(|m| m.0 == w).map(|m| m.1) }
}

/// Every matrix that a step multiplies by, with the elements the product reads: `m x k`
/// of the call in [`CachedGenerator::kernels`], not the length of the parameter. The joint
/// products read past their first parameter into the next ones of the arena (Q | K | V,
/// gate | up), so the copy must cover the whole `m x k` block.
fn step_matrices(model: &BrasaModel) -> Vec<(GpuPtr, usize)> {
    let c = &model.config;
    let (d, dh) = (c.d_model, c.d_model / c.n_heads);
    let mut out = Vec::new();
    let mut add = |p: GpuPtr, n: usize| if !out.iter().any(|m: &(GpuPtr, usize)| m.0 == p) { out.push((p, n)) };
    for (i, blk) in model.blocks.iter().enumerate() {
        let at = &blk.attention;
        if c.is_liquid(i) {
            let s = c.liquid_dim();
            add(wp(&at.q_proj.weight), 3 * s * d);
            add(wp(&at.out_proj.weight), d * s);
        } else {
            add(wp(&at.q_proj.weight), (c.n_heads + 2 * c.n_kv_heads) * dh * d);
            add(model.attention_out(Precision::F32, i), d * d);
            if let Some(q) = model.arch.as_ref().and_then(|a| a.liquid[i].as_ref()) {
                let s = c.parallel_dim();
                add(wp(&q.input), 3 * s * d);
                add(tp(&q.folded_liquid), d * s);
            }
        }
        if let MlpBlock::Swiglu(mlp) = &blk.mlp {
            add(wp(&mlp.gate_proj.weight), 2 * c.d_ff * d);
            add(wp(&mlp.down_proj.weight), d * c.d_ff);
        }
    }
    for k in model.arch.iter().flat_map(|a| &a.links) {
        add(wp(&k.up), d * d);
        add(wp(&k.down), d * d);
    }
    add(wp(&model.head.weight), BrasaConfig::VOCAB_SIZE * d);
    out
}

/// Why `model` cannot generate from cached state, `None` if it can.
pub fn unsupported(model: &BrasaModel) -> Option<String> {
    let c = &model.config;
    let no = |s: &str| Some(s.to_string());
    if !batched_supported(c) { return no("no whole-batch forward for this configuration"); }
    if model.precision != Precision::F32 { return Some(format!("{} products (the cached step is F32)", model.precision.name())); }
    if model.recompute_blocks { return no("activations are not stored (recompute mode)"); }
    if model.memory.is_some() { return no("byte-addressed memories"); }
    if c.arch.hippo != Hippo::Off { return no("hippocampus"); }
    if c.arch.copier.is_bank() { return no("copier over the byte bank"); }
    if c.arch.cut != Cut::Fixed { return no("boundaries that are not fixed"); }
    if c.max_seq_len > MAX_ROWS || c.max_seq_len < 2 { return Some(format!("windows of {} bytes (2 to {MAX_ROWS})", c.max_seq_len)); }
    if c.conv_kernels.iter().any(|&k| k > MAX_LAGS) { return Some(format!("convolutions wider than {MAX_LAGS}")); }
    let odd = |on: bool, s: usize| on && s % 4 != 0;
    if odd(c.arch.liquid_parallel != 0, c.parallel_dim()) || odd(c.liquid_layers != 0, c.liquid_dim()) {
        return no("liquid channels that are not a multiple of 4");
    }
    None
}

/// Host side of one sequence.
#[derive(Clone)]
struct Sequence {
    /// The context: what the slot has read since its last whole-window pass began.
    context: Vec<u8>,
    blocks: Reading,
    finder: Option<Finder>,
    candidates: [u16; CANDIDATES],
    /// Bytes of the text read so far (the context may be shorter).
    read: usize,
}

/// A saved reading state of a one-sequence [`CachedGenerator`] (see [`CachedGenerator::snapshot`]).
pub struct Snapshot {
    memory: Tensor,
    sequence: Sequence,
    logits: Vec<f32>,
    generation: u64,
}

impl Snapshot {
    /// Device bytes held.
    pub fn bytes(&self) -> usize { self.memory.len() * 4 }
}

/// What the last byte of a sequence closed.
struct Closed { word: bool, phrase: bool, open: [usize; 2] }

impl Sequence {
    fn push(&mut self, byte: u8, c: &BrasaConfig) -> Closed {
        self.context.push(byte);
        let t = self.context.len() - 1;
        self.candidates = [0; CANDIDATES];
        if let Some(f) = &mut self.finder { f.advance(&self.context, t + 1, c.arch.copier == Copier::Shuffled, &mut self.candidates); }
        let open = [self.blocks.open + 1, self.blocks.in_phrase + 1];
        let (word, phrase) = if c.arch.coarse == 0 { (false, false) } else {
            self.blocks.read(t, byte, closes_word(byte), Cut::Fixed, c.arch.coarse > 1)
        };
        Closed { word, phrase, open }
    }

    fn restart(&mut self) {
        self.context.clear();
        self.blocks = Reading::default();
        if let Some(f) = &mut self.finder { f.restart(); }
    }
}

/// State of one block.
enum Kept {
    /// Keys, then values: `[slots, KV, rows, d_head]` each.
    Attention { keys: GpuPtr, values: GpuPtr, parallel: Option<GpuPtr> },
    /// State h `[slots, S]`.
    Liquid(GpuPtr),
}

/// Next-byte logits for up to [`MAX_SLOTS`] growing texts of any lengths.
///
/// All device memory is allocated by [`new`](Self::new). A step allocates
/// nothing on either side and copies one logits block `[slots, 256]` to the host.
pub struct CachedGenerator {
    /// Sequences of the caller and rows of every buffer (1, 4 or 8).
    used: usize,
    slots: usize,
    /// `d_model`.
    width: usize,
    /// Owns every device buffer below.
    memory: Tensor,
    kept: Vec<Kept>,
    /// Front tables: byte value at every lag, position row (null without a position table).
    by_byte: GpuPtr,
    by_row: GpuPtr,
    /// Per level: residual stream; running sum of the open block; projection of the last closed one.
    x: [GpuPtr; LEVELS],
    sum: [GpuPtr; LEVELS],
    down: [GpuPtr; LEVELS],
    /// Transients shared by all blocks.
    n: GpuPtr,
    tmp: GpuPtr,
    joint: GpuPtr,
    mixed: GpuPtr,
    hidden: GpuPtr,
    out: GpuPtr,
    losses: GpuPtr,
    ctl: GpuPtr,
    /// Softmax pieces of the split attention `[slots, heads, chunks, d_head + 4]`,
    /// allocated when that option is first turned on.
    parts: Option<Tensor>,
    /// Device copy of the window of a whole-window pass, and its padded host copy.
    input: GpuPtr,
    window: Vec<u8>,
    record: [i32; MAX_SLOTS * SEQ],
    on: [bool; LEVELS],
    sequences: Vec<Sequence>,
    logits: Vec<f32>,
    /// Batch buffers that the folded matrices belong to.
    generation: u64,
    rebuilds: u64,
    options: DecodeOptions,
    half: Option<HalfWeights>,
    /// Products of the last step that found no fp16 copy and read F32 weights.
    f32_products: Cell<usize>,
    /// `BrasaModel::weights_version` when the fp16 copies were last made, and when
    /// they were last made after a window pass (which recomputes the folded matrices).
    half_version: u64,
    pass_version: u64,
    /// `BrasaModel::batch_generation` when the copy map was made: the folded matrices of
    /// parallel liquid blocks live in the batch buffers, so a new generation moves them.
    half_generation: u64,
    /// Recorded steps, one per pattern of levels with a new row.
    recorded: [Option<RecordedStep>; 1 << LEVELS],
    /// `f32_products` of each recorded step (a replay does not count).
    recorded_f32: [usize; 1 << LEVELS],
    /// A step ran eagerly since the recordings were last dropped.
    warm: bool,
    /// Second joint and mixed rows of the fused step (the parallel liquid layer).
    joint2: GpuPtr,
    mixed2: GpuPtr,
    /// Sync words of the fused step, right after the logits of `out`.
    sync: GpuPtr,
    /// Bytes picked on the device, one i32 per byte of a run of [`generate`](Self::generate).
    picked: GpuPtr,
    /// Device description of the fused step (`BdStepDesc` and the blocks), rebuilt when dirty.
    desc: Option<Tensor>,
    desc_host: Vec<u64>,
    desc_dirty: bool,
    /// Serial number of the next fused launch.
    serial: u32,
    /// Workgroups of a fused launch.
    groups: u32,
    /// Fused launches that were cancelled and repeated.
    retries: u64,
    /// Steps finished by the separate kernels after FUSED_RETRIES cancelled launches.
    fallbacks: u64,
    /// Test hook (`inject_cancels`): fused launches to run normally before the device count
    /// of launches to cancel (sync word SYNC_INJECT) is set to `inject_count`; `inject_armed`
    /// then passes the hook flag to every fused launch.
    inject_skip: u32,
    inject_count: u32,
    inject_armed: bool,
    /// Fused mode the breaker turned off (`fused_tripped`).
    tripped: Option<Fused>,
    /// Stage waits that timed out (`fused_hangs`).
    hangs: u64,
    /// Test hook (`inject_hang`).
    inject_hung: bool,
    diag: RefCell<Diag>,
    /// Bytes of the picked-byte buffer read back after a run.
    picked_host: Vec<i32>,
}

#[path = "cache_fused.rs"]
mod fused;

fn at(p: GpuPtr, floats: usize) -> GpuPtr { GpuPtr((p.0 as usize + floats * 4) as *mut c_void) }

fn rms(n: &NormLayer) -> GpuPtr { wp(&BrasaModel::rms(n).weight) }

impl CachedGenerator {
    /// Buffers for `used` sequences. Release them with [`free`](Self::free).
    /// `Err`: this model keeps the whole-window path, and why.
    pub fn new(model: &mut BrasaModel, used: usize, gpu: &mut GpuContext) -> Result<Self, String> {
        if let Some(why) = unsupported(model) { return Err(why); }
        let slots = match used {
            1 => 1,
            2..=4 => 4,
            5..=MAX_SLOTS => MAX_SLOTS,
            _ => return Err(format!("{used} sequences: expected 1 to {MAX_SLOTS}")),
        };
        let c = model.config.clone();
        let (t, d) = (c.max_seq_len, c.d_model);
        model.ensure_batch(1, t, 1, gpu);
        let dh = d / c.n_heads;
        let lags = *c.conv_kernels.iter().max().expect("conv kernels");
        let s = if c.liquid_layers != 0 { c.liquid_dim() } else { 0 }.max(if c.arch.liquid_parallel != 0 { c.parallel_dim() } else { 0 });

        // One allocation, cut into pieces of 64 floats.
        let mut sizes: Vec<usize> = Vec::new();
        let mut piece = |floats: usize| { sizes.push(floats.next_multiple_of(64)); sizes.len() - 1 };
        let kv: Vec<_> = (0..c.n_layers).map(|i| if c.is_liquid(i) { (None, Some(piece(slots * s))) } else {
            (Some(piece(2 * slots * c.n_kv_heads * dh * level_rows(t, model.level(i)))),
             (c.arch.liquid_parallel >> i & 1 == 1).then(|| piece(slots * s)))
        }).collect();
        let by_byte = piece(lags * 256 * d);
        let by_row = if c.arch.no_positions { None } else { Some(piece(t * d)) };
        let levels: [[usize; 3]; LEVELS] = std::array::from_fn(|_| std::array::from_fn(|_| piece(slots * d)));
        let joint_floats = slots * ((c.n_heads + 2 * c.n_kv_heads) * dh).max(3 * s);
        let shared = [slots * d, slots * d, joint_floats, slots * d.max(s),
            slots * c.d_ff, slots * BrasaConfig::VOCAB_SIZE + SYNC_WORDS, slots, slots * SEQ, t.div_ceil(4),
            joint_floats, slots * d.max(s), t].map(&mut piece);
        let memory = zeros(sizes.iter().sum());
        let mut used_floats = 0;
        let place: Vec<GpuPtr> = sizes.iter().map(|&n| { used_floats += n; at(tp(&memory), used_floats - n) }).collect();
        let kept = kv.iter().enumerate().map(|(i, &(kv, h))| match (kv, h) {
            (Some(k), h) => Kept::Attention {
                keys: place[k], values: at(place[k], slots * c.n_kv_heads * dh * level_rows(t, model.level(i))), parallel: h.map(|h| place[h]),
            },
            (None, Some(h)) => Kept::Liquid(place[h]),
            (None, None) => unreachable!("every block keeps something"),
        }).collect();
        let [n, tmp, joint, mixed, hidden, out, losses, ctl, input, joint2, mixed2, picked] = shared.map(|k| place[k]);
        Ok(Self {
            used, slots, width: d, kept,
            by_byte: place[by_byte], by_row: by_row.map_or(GpuPtr::null(), |k| place[k]),
            x: levels.map(|l| place[l[0]]), sum: levels.map(|l| place[l[1]]), down: levels.map(|l| place[l[2]]),
            n, tmp, joint, mixed, hidden, out, losses, ctl, input, parts: None, memory,
            window: vec![b' '; t],
            record: [0; MAX_SLOTS * SEQ],
            on: [false; LEVELS],
            sequences: (0..used).map(|_| Sequence {
                context: Vec::with_capacity(t), blocks: Reading::default(),
                finder: (c.arch.copier != Copier::Off).then(|| Finder::new(t)), candidates: [0; CANDIDATES], read: 0,
            }).collect(),
            logits: vec![0.0; slots * BrasaConfig::VOCAB_SIZE + SYNC_WORDS],
            generation: 0,
            rebuilds: 0,
            options: DecodeOptions::default(),
            half: None,
            f32_products: Cell::new(0),
            half_version: 0,
            pass_version: 0,
            half_generation: 0,
            recorded: std::array::from_fn(|_| None),
            recorded_f32: [0; 1 << LEVELS],
            warm: false,
            joint2, mixed2, picked,
            sync: at(out, slots * BrasaConfig::VOCAB_SIZE),
            desc: None,
            desc_host: Vec::new(),
            desc_dirty: true,
            serial: 0,
            groups: 0,
            retries: 0,
            fallbacks: 0,
            inject_skip: 0,
            inject_count: 0,
            inject_armed: false,
            tripped: None,
            hangs: 0,
            inject_hung: false,
            diag: RefCell::new(Diag { last: Instant::now(), seconds: [0.0; STAGES.len()], steps: 0 }),
            picked_host: vec![0; t],
        })
    }

    /// Save everything a one-sequence generator has read: a device copy of its caches,
    /// the host side of the sequence and its logits. Restoring it with
    /// [`restore`](Self::restore) puts the generator back exactly where it was.
    pub fn snapshot(&self, gpu: &mut GpuContext) -> Snapshot {
        assert_eq!(self.used, 1, "snapshots are of one-sequence generators");
        let memory = zeros(self.memory.len());
        // SAFETY: both buffers hold `memory.len()` floats.
        unsafe { gpu.copy_d2d(tp(&self.memory), tp(&memory), self.memory.len() * 4).expect("snapshot"); }
        Snapshot { memory, sequence: self.sequences[0].clone(), logits: self.logits.clone(), generation: self.generation }
    }

    /// Go back to a state saved by [`snapshot`](Self::snapshot) of this generator.
    pub fn restore(&mut self, s: &Snapshot, gpu: &mut GpuContext) {
        assert_eq!(s.memory.len(), self.memory.len(), "snapshot of another generator");
        // SAFETY: both buffers hold `memory.len()` floats.
        unsafe { gpu.copy_d2d(tp(&s.memory), tp(&self.memory), self.memory.len() * 4).expect("restore"); }
        self.sequences[0] = s.sequence.clone();
        self.logits.copy_from_slice(&s.logits);
        self.generation = s.generation;
    }

    /// The options of the step.
    pub fn options(&self) -> DecodeOptions { self.options }

    /// Change the options of the step. Turning `half_weights` on allocates the
    /// fp16 copies (once) and fills them from the current weights; they are made
    /// again whenever `model.weights_version()` changes (optimizer step, load).
    /// Turning `split_attention` on allocates its buffer (once).
    pub fn set_options(&mut self, model: &BrasaModel, options: DecodeOptions, gpu: &mut GpuContext) {
        if options.split_attention && self.parts.is_none() {
            let c = &model.config;
            let (t, dh) = (c.max_seq_len, c.d_model / c.n_heads);
            self.parts = Some(zeros(self.slots * c.n_heads * t.div_ceil(PART) * (dh + 4)));
        }
        if options.fused != Fused::Off || options.device_pick {
            if let Some(why) = fused_unsupported(model, self.used) { panic!("fused step or device pick: {why}"); }
        }
        if options.half_weights && self.half.is_none() { self.map_half(model); }
        self.options = options;
        self.tripped = None;
        if options.half_weights { self.refresh_half(model, false, gpu); }
        self.recorded = std::array::from_fn(|_| None);
        self.warm = false;
        self.desc_dirty = true;
        self.groups = match options.groups {
            // One per compute unit: max_grid_blocks is 8 x the resident 256-thread blocks,
            // which are 4 per compute unit.
            0 => (iara_hip::kernel::max_grid_blocks() / 32).max(1),
            g => g as u32,
        };
    }

    /// Seconds per stage of [`STAGES`] and the steps they cover (`DecodeOptions::diagnose`).
    pub fn stages(&self) -> ([f64; STAGES.len()], u64) {
        let d = self.diag.borrow();
        (d.seconds, d.steps)
    }

    /// Zero the stage times.
    pub fn reset_stages(&self) {
        let mut d = self.diag.borrow_mut();
        d.seconds = [0.0; STAGES.len()];
        d.steps = 0;
    }

    /// Fused launches cancelled (some workgroup not resident in time) and repeated.
    pub fn fused_retries(&self) -> u64 { self.retries }

    /// Steps that the separate kernels finished after repeated cancelled fused launches.
    pub fn fused_fallbacks(&self) -> u64 { self.fallbacks }

    /// Test hook: the next `skip` fused launches run normally; from then on the next `count`
    /// launches that reach their handshake are cancelled by it (as when a workgroup is not
    /// resident in time). Launches that skip their work because an earlier launch of the same
    /// run failed do not count, so all `count` cancels happen (natural ones come on top).
    pub fn inject_cancels(&mut self, skip: u32, count: u32) {
        (self.inject_skip, self.inject_count, self.inject_armed) = (skip, count, false);
    }

    /// Diagnostic mode: wait for the device and charge the time since the last mark to `stage`
    /// (`None`: only restart the clock).
    fn mark(&self, stage: Option<usize>, gpu: &GpuContext) {
        if !self.options.diagnose { return; }
        gpu.synchronize().expect("synchronize (diagnose)");
        let mut d = self.diag.borrow_mut();
        let now = Instant::now();
        if let Some(s) = stage { d.seconds[s] += (now - d.last).as_secs_f64(); }
        d.last = now;
    }

    /// Bytes of the fp16 weight copies (0 without them).
    pub fn half_bytes(&self) -> usize { self.half.as_ref().map_or(0, |h| h.map.iter().map(|m| m.2.next_multiple_of(8) * 2).sum()) }

    /// Products of the last step that read F32 weights while `half_weights` is on
    /// (inner size not a multiple of 8, or a matrix without a copy).
    pub fn f32_products(&self) -> usize { self.f32_products.get() }

    /// Allocate the fp16 copies of the matrices the step multiplies by now.
    fn map_half(&mut self, model: &BrasaModel) {
        let matrices = step_matrices(model);
        // 8 halves (16 bytes) per piece boundary: rows of a multiple of 8 stay aligned.
        let halves: usize = matrices.iter().map(|m| m.1.next_multiple_of(8)).sum();
        let memory = zeros(halves.div_ceil(2));
        let mut o = 0usize;
        let map = matrices.iter().map(|&(w, n)| {
            let h = GpuPtr((tp(&memory).0 as usize + o * 2) as *mut c_void);
            o += n.next_multiple_of(8);
            (w, h, n)
        }).collect();
        self.half = Some(HalfWeights { map, _memory: memory });
        self.half_generation = model.batch_generation();
    }

    /// Whether the copies must be made again before a step (`pass`: before the step of
    /// a window pass, which has just recomputed the folded matrices).
    fn half_stale(&self, model: &BrasaModel, pass: bool) -> bool {
        self.options.half_weights && self.half.is_some()
            && (if pass { self.pass_version } else { self.half_version } != model.weights_version()
                || self.half_generation != model.batch_generation())
    }

    /// fp16 copies from the current weights. `pass`: the folded matrices were just
    /// recomputed from them (a window pass). After a new batch generation the folded
    /// matrices have moved: the sources are looked up again (same sizes, same copies),
    /// or the copies are laid out again if the list changed.
    fn refresh_half(&mut self, model: &BrasaModel, pass: bool, gpu: &mut GpuContext) {
        if self.half.is_some() && self.half_generation != model.batch_generation() {
            let now = step_matrices(model);
            let h = self.half.as_mut().expect("checked");
            if now.len() == h.map.len() && now.iter().zip(&h.map).all(|(a, b)| a.1 == b.2) {
                for (m, a) in h.map.iter_mut().zip(&now) { m.0 = a.0; }
                self.half_generation = model.batch_generation();
            } else {
                // New copy buffers: recordings that read the old ones are dropped.
                self.map_half(model);
                (self.recorded, self.warm) = (std::array::from_fn(|_| None), false);
            }
            self.desc_dirty = true;
        }
        let Some(h) = &self.half else { return };
        for &(w, c, n) in &h.map {
            let mut a = Args::new().ptr(w.0).ptr(c.0).dim(n);
            run("bd_to_half", grid(n, 1), 0, &mut a, gpu);
        }
        self.half_version = model.weights_version();
        if pass { self.pass_version = self.half_version; }
    }

    /// Device bytes of the split-attention buffer (0 until that option is turned on).
    pub fn split_bytes(&self) -> usize { self.parts.as_ref().map_or(0, |p| p.len() * 4) }

    /// Device bytes of the caches.
    pub fn bytes(&self) -> usize { self.memory.len() * 4 }

    /// Bytes that the logits of `slot` are conditioned on.
    pub fn context(&self, slot: usize) -> &[u8] { &self.sequences[slot].context }

    /// Windows rebuilt because they were full.
    pub fn rebuilds(&self) -> u64 { self.rebuilds }

    /// Logits of the byte after the last one that `slot` has read.
    pub fn logits(&self, slot: usize) -> &[f32] {
        assert!(slot < self.used, "slot {slot} of {}", self.used);
        &self.logits[slot * BrasaConfig::VOCAB_SIZE..(slot + 1) * BrasaConfig::VOCAB_SIZE]
    }

    /// Begin a new text in `slot` (its last `max_seq_len` bytes are the context),
    /// in one whole-window pass. `text` must not be empty.
    pub fn start(&mut self, model: &mut BrasaModel, slot: usize, text: &[u8], gpu: &mut GpuContext) -> &[f32] {
        assert!(slot < self.used, "slot {slot} of {}", self.used);
        assert!(!text.is_empty(), "generation needs at least one byte of context");
        let context = &text[text.len().saturating_sub(self.window.len())..];
        self.window[..context.len()].copy_from_slice(context);
        self.window_pass(model, slot, context.len(), true, gpu);
        self.sequences[slot].read = text.len();
        self.logits(slot)
    }

    /// Fill `slot` by the forward over the first `len` bytes of `window`. The bytes
    /// after them are old ones; no row before them sees them.
    fn window_pass(&mut self, model: &mut BrasaModel, slot: usize, len: usize, tables: bool, gpu: &mut GpuContext) {
        let t = self.window.len();
        let seq_len = len.next_multiple_of(LENGTH_STEP).min(t);
        model.upload_windows(&self.window, self.input, t, 1, seq_len, gpu).expect("generation window");
        model.forward_eval(&BatchInput { input: self.input, target: self.input, stride: t, batch: 1, seq_len }, gpu);
        let v = BrasaConfig::VOCAB_SIZE;
        model.logits_row(len - 1, &mut self.logits[slot * v..(slot + 1) * v], gpu);
        // A slot that sits out the next steps keeps its logits.
        unsafe { gpu.copy_d2d(at(model.logits_dev(), (len - 1) * v), at(self.out, slot * v), v * 4).expect("keep logits"); }
        if tables || self.generation != model.batch_generation() {
            model.front_tables(self.by_byte, self.by_row, self.input, t, gpu);
            if self.generation != model.batch_generation() {
                (self.recorded, self.warm) = (std::array::from_fn(|_| None), false);
                self.desc_dirty = true;
            }
            self.generation = model.batch_generation();
        }
        // The weights changed since the copies were made after a pass: forward_eval above
        // has also recomputed the folded matrices from them, so copy everything again.
        if self.half_stale(model, true) { self.refresh_half(model, true, gpu); }

        let c = &model.config;
        let seq = &mut self.sequences[slot];
        seq.restart();
        for &b in &self.window[..len] { seq.push(b, c); }
        let at_end = seq.blocks;
        let rows = [len, at_end.words, at_end.phrases];
        let (kvh, dh) = (c.n_kv_heads, c.d_model / c.n_heads);
        for (i, kept) in self.kept.iter().enumerate() {
            let l = model.level(i);
            let (joint, states) = model.block_rows(i);
            // State after the last row of the level; zero before the first one.
            let state = |from: GpuPtr, to: GpuPtr, s: usize, gpu: &mut GpuContext| unsafe {
                let to = at(to, slot * s);
                match rows[l] {
                    0 => gpu.fill_f32(to, 0.0, s),
                    n => gpu.copy_d2d(at(from, (n - 1) * s), to, s * 4),
                }.expect("keep liquid state");
            };
            match *kept {
                Kept::Liquid(h) => state(states, h, c.liquid_dim(), gpu),
                Kept::Attention { keys, values, parallel } => {
                    if rows[l] > 0 {
                        let mut a = Args::new().ptr(joint.0).ptr(keys.0).ptr(values.0).dim(slot).dim(rows[l]).dim(level_rows(t, l))
                            .dim(c.n_heads).dim(kvh).dim(dh);
                        run("bd_keep_kv", grid(rows[l] * 2 * kvh * dh, 4), 0, &mut a, gpu);
                    }
                    if let Some(h) = parallel { state(model.parallel_states(i), h, c.parallel_dim(), gpu); }
                }
            }
        }
        let d = c.d_model;
        for (l, k) in model.arch.iter().flat_map(|a| &a.links).enumerate() {
            let open = [at_end.open, at_end.in_phrase][l];
            let mut a = Args::new().ptr(tp(&k.x).0).ptr(tp(&k.rstd_x).0).ptr(wp(&k.up_norm).0).ptr(at(self.sum[l], slot * d).0)
                .dim(rows[l] - open).dim(rows[l]).dim(d);
            run("bd_keep_sum", grid(d, 1), 0, &mut a, gpu);
            let last = at(self.down[l], slot * d);
            // SAFETY: rows of `d` floats inside the buffers of this model and of `self`.
            unsafe {
                match rows[l + 1] {
                    0 => gpu.fill_f32(last, 0.0, d),
                    m => gpu.gemm_f32(at(tp(&k.n_y), (m - 1) * d), wp(&k.down), last, 1, d, d, 1.0, 0.0, false, true),
                }.expect("keep the last block");
            }
        }
    }

    /// Read one byte per sequence (`None`: the slot sits out and keeps its logits).
    /// Every slot that reads must have been started.
    pub fn step(&mut self, model: &mut BrasaModel, bytes: &[Option<u8>], gpu: &mut GpuContext) {
        assert_eq!(bytes.len(), self.used, "one entry per sequence");
        assert_eq!(self.generation, model.batch_generation(), "the batch buffers were reallocated: start the texts again");
        let t = self.window.len();
        self.on = [false; LEVELS];
        for (b, (byte, seq)) in bytes.iter().zip(&mut self.sequences).enumerate() {
            let r = &mut self.record[b * SEQ..(b + 1) * SEQ];
            r.fill(0);
            let Some(byte) = *byte else { continue };
            assert!(!seq.context.is_empty(), "slot {b} was not started");
            if seq.context.len() == t { continue; }
            let closed = seq.push(byte, &model.config);
            let n = seq.context.len();
            r[ROW] = n as i32 - 1;
            r[ROW + 1] = seq.blocks.words as i32 - 1;
            r[ROW + 2] = seq.blocks.phrases as i32 - 1;
            for (l, on) in [true, closed.word, closed.phrase].into_iter().enumerate() {
                r[ON + l] = on as i32;
                self.on[l] |= on;
            }
            (r[OPEN], r[OPEN + 1]) = (closed.open[0] as i32, closed.open[1] as i32);
            let a = &model.config.arch;
            let win = if a.coarse > 0 { a.byte_window } else { 0 };
            // As `ft_first` of flash_train.hip.
            r[FIRST] = if win == 0 { 0 } else { (((n - 1) & !63) + 64).saturating_sub(win) as i32 };
            for (k, p) in seq.candidates.chunks_exact(2).enumerate() { r[CAND + k] = (p[0] as u32 | (p[1] as u32) << 16) as i32; }
            for j in 0..MAX_LAGS { r[BYTES + j] = if j < n { seq.context[n - 1 - j] as i32 } else { -1 }; }
        }
        if self.on[0] {
            if self.options.fused != Fused::Off { self.settle_serial(); }
            let first = self.serial;
            self.row(model, gpu);
            if self.options.fused == Fused::Off {
                let v = self.slots * BrasaConfig::VOCAB_SIZE;
                unsafe { gpu.copy_d2h(self.out, &mut self.logits[..v]).expect("D2H logits"); }
            } else {
                self.read_fused(model, first, gpu);
            }
            self.mark(Some(ST_LOGITS), gpu);
            self.diag.borrow_mut().steps += 1;
        }
        for (b, byte) in bytes.iter().enumerate() {
            let (Some(byte), false) = (*byte, self.record[b * SEQ + ON] != 0) else { continue };
            // Full window: go on from its last half, the new byte included.
            let half = t / 2;
            self.window[..half - 1].copy_from_slice(&self.sequences[b].context[t + 1 - half..]);
            self.window[half - 1] = byte;
            self.window_pass(model, b, half, false, gpu);
            self.rebuilds += 1;
        }
        for (seq, _) in self.sequences.iter_mut().zip(bytes).filter(|(_, b)| b.is_some()) { seq.read += 1; }
    }

    /// One text, in slot 0: logits of the byte that follows `text`. Costs one row if
    /// `text` is that of the last call plus one byte, else a [`start`](Self::start).
    pub fn next_logits(&mut self, model: &mut BrasaModel, text: &[u8], gpu: &mut GpuContext) -> &[f32] {
        assert_eq!(self.used, 1, "several sequences: use start and step");
        let seq = &self.sequences[0];
        let grown = seq.read > 0 && text.len() == seq.read + 1 && text[..seq.read].ends_with(&seq.context)
            && self.generation == model.batch_generation();
        if !grown { return self.start(model, 0, text, gpu); }
        self.step(model, &[text.last().copied()], gpu);
        self.logits(0)
    }

    /// The new row of every slot through the model: `ctl` to `out`.
    fn row(&mut self, model: &BrasaModel, gpu: &mut GpuContext) {
        self.mark(None, gpu);
        // SAFETY: `ctl` holds one record per slot.
        unsafe { gpu.copy_h2d_i32(&self.record[..self.slots * SEQ], self.ctl).expect("H2D step record"); }
        // Weights written since the copies were made (a step without a new text).
        if self.half_stale(model, false) { self.refresh_half(model, false, gpu); }
        self.mark(Some(ST_RECORD), gpu);
        if self.options.fused != Fused::Off {
            self.fused_launches(model, 0, gpu);
            return self.mark(Some(ST_FUSED), gpu);
        }
        if !self.options.record || iara_hip::kprof::enabled() || self.options.diagnose { return self.kernels(model, gpu); }
        let key = self.on.iter().enumerate().fold(0, |k, (l, &on)| k | (on as usize) << l);
        if self.recorded[key].is_none() && !self.warm {
            // The first step runs eagerly: kernels are looked up and loaded outside a recording.
            self.warm = true;
            return self.kernels(model, gpu);
        }
        if self.recorded[key].is_none() {
            // Every pattern of levels this model can see at once, so that later steps
            // neither record nor allocate. The kernels read which slots run from `ctl`.
            let levels = 1 + model.config.arch.coarse.min(LEVELS - 1);
            let now = self.on;
            for upper in 0..1usize << (levels - 1) {
                let k = 1 | upper << 1;
                self.on = std::array::from_fn(|l| k >> l & 1 == 1);
                // SAFETY: every pointer of the step belongs to `self` or to the model's
                // weights and batch buffers; a new batch generation drops the recordings.
                let (step, ()) = unsafe { gpu.record_step(|g| { self.kernels(model, g); Ok(()) }) }.expect("record the cached step");
                self.recorded[k] = Some(step);
                self.recorded_f32[k] = self.f32_products.get();
            }
            self.on = now;
        }
        self.f32_products.set(self.recorded_f32[key]);
        // SAFETY: as above.
        unsafe { self.recorded[key].as_ref().expect("recorded").replay() }.expect("replay the cached step");
    }

    /// The kernels of one step, `ctl` already on the device.
    fn kernels(&self, model: &BrasaModel, gpu: &mut GpuContext) { self.kernels_from(model, 0, gpu) }

    /// The kernels of one step from block `from` on. `from > 0` finishes a step whose
    /// blocks before `from` ran as fused launches (one level only): x already holds every
    /// residual addition of those blocks, so nothing is added before block `from`.
    pub(super) fn kernels_from(&self, model: &BrasaModel, from: usize, gpu: &mut GpuContext) {
        self.f32_products.set(0);
        let c = &model.config;
        let (nb, d, dh) = (self.slots, c.d_model, c.d_model / c.n_heads);
        let (n, tmp) = (self.n, self.tmp);
        let lags = *c.conv_kernels.iter().max().expect("conv kernels");
        assert!(from == 0 || c.arch.coarse == 0, "resuming a step inside needs one level");
        if from == 0 {
            let mut a = Args::new().ptr(self.ctl.0).ptr(model.front_bias().0).ptr(self.by_byte.0).ptr(self.by_row.0).ptr(self.x[0].0)
                .dim(nb).dim(d).dim(lags);
            run("bd_front", grid(nb * d, 4), 0, &mut a, gpu);
            self.mark(Some(ST_FRONT), gpu);
        }

        // What the next norm adds to the residual stream.
        let mut add = GpuPtr::null();
        let blocks = model.blocks.len();
        for (i, (blk, kept)) in model.blocks.iter().zip(&self.kept).enumerate().skip(from) {
            let link = |l: usize| &model.arch.as_ref().expect("scales").links[l];
            match c.arch.enter(i, blocks) {
                Enter::Up(l) if self.on[l] => {
                    self.norm(l, add, wp(&link(l).up_norm), c.norm_eps, false, true, gpu);
                    self.gemv(l + 1, n, wp(&link(l).up), tmp, d, d, false, gpu);
                    add = tmp;
                    self.mark(Some(ST_SCALES), gpu);
                }
                Enter::Down(l) if self.on[l] => {
                    if self.on[l + 1] {
                        self.norm(l + 1, add, wp(&link(l).down_norm), c.norm_eps, false, false, gpu);
                        self.gemv(l + 1, n, wp(&link(l).down), self.down[l], d, d, false, gpu);
                    }
                    add = self.down[l];
                    self.mark(Some(ST_SCALES), gpu);
                }
                _ => {}
            }
            let l = model.level(i);
            if !self.on[l] { continue; }
            let at = &blk.attention;
            self.norm(l, add, rms(&blk.norm1), c.norm_eps, c.is_liquid(i), false, gpu);
            self.mark(Some(ST_NORM), gpu);
            match *kept {
                Kept::Liquid(h) => {
                    let s = c.liquid_dim();
                    self.gemv(l, n, wp(&at.q_proj.weight), self.joint, 3 * s, d, false, gpu);
                    self.liquid(l, model.liquid_const_dev, false, h, s, gpu);
                    self.gemv(l, self.mixed, wp(&at.out_proj.weight), tmp, d, s, false, gpu);
                    self.mark(Some(ST_LIQUID), gpu);
                }
                Kept::Attention { keys, values, parallel } => {
                    let (h, kv) = (c.n_heads, c.n_kv_heads);
                    let rows = level_rows(c.max_seq_len, l);
                    self.gemv(l, n, wp(&at.q_proj.weight), self.joint, (h + 2 * kv) * dh, d, false, gpu);
                    let scale = 1.0 / (dh as f32).sqrt();
                    if let (true, Some(parts)) = (self.options.split_attention, self.parts.as_ref().map(tp)) {
                        let chunks = rows.div_ceil(PART);
                        let mut a = Args::new().ptr(self.ctl.0).dim(l).ptr(self.joint.0).ptr(keys.0).ptr(values.0).ptr(parts.0)
                            .ptr(model.rope_cos_dev.0).ptr(model.rope_sin_dev.0)
                            .dim(nb).dim(h).dim(kv).dim(dh).dim(rows).dim(chunks).f32(scale);
                        run_threads("bd_attn_part", (nb * h * chunks) as u32, PART, 0, &mut a, gpu);
                        let mut a = Args::new().ptr(self.ctl.0).dim(l).ptr(parts.0).ptr(self.mixed.0).dim(nb).dim(h).dim(dh).dim(chunks);
                        run("bd_attn_join", grid(nb * h * dh, 1), 0, &mut a, gpu);
                    } else {
                        let mut a = Args::new().ptr(self.ctl.0).dim(l).ptr(self.joint.0).ptr(keys.0).ptr(values.0).ptr(self.mixed.0)
                            .ptr(model.rope_cos_dev.0).ptr(model.rope_sin_dev.0)
                            .dim(nb).dim(h).dim(kv).dim(dh).dim(rows).f32(scale);
                        run("bd_attn", (nb * h) as u32, rows * 4, &mut a, gpu);
                    }
                    self.gemv(l, self.mixed, model.attention_out(Precision::F32, i), tmp, d, d, false, gpu);
                    self.mark(Some(ST_ATTN), gpu);
                    if let Some(state) = parallel {
                        let q = model.arch.as_ref().and_then(|a| a.liquid[i].as_ref()).expect("parallel liquid");
                        let s = c.parallel_dim();
                        self.gemv(l, n, wp(&q.input), self.joint, 3 * s, d, false, gpu);
                        self.liquid(l, wp(&q.bias), true, state, s, gpu);
                        self.gemv(l, self.mixed, tp(&q.folded_liquid), tmp, d, s, true, gpu);
                        self.mark(Some(ST_LIQUID), gpu);
                    }
                }
            }
            self.norm(l, tmp, rms(&blk.norm2), c.norm_eps, false, false, gpu);
            self.mark(Some(ST_NORM), gpu);
            let MlpBlock::Swiglu(mlp) = &blk.mlp else { panic!("cached step needs SwiGLU") };
            self.product(true, l, n, wp(&mlp.gate_proj.weight), self.hidden, c.d_ff, d, false, gpu);
            self.gemv(l, self.hidden, wp(&mlp.down_proj.weight), tmp, d, c.d_ff, false, gpu);
            add = tmp;
            self.mark(Some(ST_MLP), gpu);
        }
        self.norm(0, add, wp(&model.final_norm.weight), model.final_norm.eps, false, false, gpu);
        self.gemv(0, n, wp(&model.head.weight), self.out, BrasaConfig::VOCAB_SIZE, d, false, gpu);
        if let Some(gate) = model.arch.as_ref().and_then(|a| a.copy.as_ref()) {
            // Windows of one row: the record of a slot starts at its candidates. The
            // target only enters the loss, which nobody reads.
            let null = std::ptr::null_mut::<c_void>();
            let mut a = Args::new().ptr(self.out.0).ptr(self.input.0).ptr(null).ptr(at(self.ctl, CAND).0).ptr(wp(gate).0)
                .ptr(self.losses.0).ptr(null).ptr(null).ptr(null).dim(nb).dim(1).dim(1).dim(2 * SEQ).f32(1.0);
            launch("cp_mix_f32", nb.div_ceil(BLOCK / gpu.wave_size() as usize) as u32, BLOCK, &mut a, gpu);
        }
        self.mark(Some(ST_HEAD), gpu);
    }

    /// `x[l] += add`, `n = RMSNorm(x[l])`; with `sum` also the sum of the open block
    /// and, where it closes, the mean row of level `l + 1`.
    #[allow(clippy::too_many_arguments)]
    fn norm(&self, l: usize, add: GpuPtr, gain: GpuPtr, eps: f32, one_first: bool, sum: bool, gpu: &mut GpuContext) {
        let (sums, above) = if sum { (self.sum[l], self.x[l + 1]) } else { (GpuPtr::null(), GpuPtr::null()) };
        let mut a = Args::new().ptr(self.ctl.0).dim(l).ptr(add.0).ptr(self.x[l].0).ptr(self.n.0).ptr(gain.0).i32(one_first as i32)
            .ptr(sums.0).ptr(above.0).dim(self.slots).dim(self.width).f32(eps);
        run("bd_norm", self.slots as u32, 0, &mut a, gpu);
    }

    /// `y = W x` (`add`: `y += W x`) for every slot with a new row on level `l`, `W [m, k]`.
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, l: usize, x: GpuPtr, w: GpuPtr, y: GpuPtr, m: usize, k: usize, add: bool, gpu: &mut GpuContext) {
        self.product(false, l, x, w, y, m, k, add, gpu);
    }

    /// Product (`glu`: SwiGLU of the two halves of `w`) for the number of slots,
    /// from the fp16 copy of `w` when there is one.
    #[allow(clippy::too_many_arguments)]
    fn product(&self, glu: bool, l: usize, x: GpuPtr, w: GpuPtr, y: GpuPtr, m: usize, k: usize, add: bool, gpu: &mut GpuContext) {
        let s = match self.slots { 1 => 0, 4 => 1, _ => 2 };
        let half = match &self.half {
            Some(h) if self.options.half_weights => {
                let c = if k.is_multiple_of(8) { h.of(w) } else { None };
                if c.is_none() { self.f32_products.set(self.f32_products.get() + 1); }
                c
            }
            _ => None,
        };
        let (name, w) = match (half, glu) {
            (Some(c), false) => (HGEMV[s], c),
            (Some(c), true) => (HGLU[s], c),
            (None, false) => (GEMV[s], w),
            (None, true) => (GLU[s], w),
        };
        let mut a = Args::new().ptr(self.ctl.0).dim(l).ptr(x.0).ptr(w.0).ptr(y.0).dim(m).dim(k).i32(add as i32);
        run(name, m.div_ceil(BLOCK / gpu.wave_size() as usize) as u32, 0, &mut a, gpu);
    }

    /// `joint = [z | g | l]` and the state to `mixed`.
    #[allow(clippy::too_many_arguments)]
    fn liquid(&self, l: usize, bias: GpuPtr, parallel: bool, h: GpuPtr, s: usize, gpu: &mut GpuContext) {
        let mut a = Args::new().ptr(self.ctl.0).dim(l).ptr(self.joint.0).ptr(bias.0).i32(parallel as i32).ptr(h.0).ptr(self.mixed.0)
            .dim(self.slots).dim(s);
        run("bd_liquid", grid(self.slots * s, 1), 0, &mut a, gpu);
    }

    /// Release the window's side tables; the buffers go with `self`.
    pub fn free(self, model: &mut BrasaModel, gpu: &mut GpuContext) {
        model.forget_windows(self.input, gpu);
    }
}

const GEMV: [&str; 3] = ["bd_gemv_1", "bd_gemv_4", "bd_gemv_8"];
const GLU: [&str; 3] = ["bd_glu_1", "bd_glu_4", "bd_glu_8"];
const HGEMV: [&str; 3] = ["bd_hgemv_1", "bd_hgemv_4", "bd_hgemv_8"];
const HGLU: [&str; 3] = ["bd_hglu_1", "bd_hglu_4", "bd_hglu_8"];

/// Launch a kernel of `brasa_decode.hip`: blocks of 256 threads, `lds` bytes of dynamic LDS.
fn run(name: &'static str, blocks: u32, lds: usize, a: &mut Args, gpu: &mut GpuContext) {
    run_threads(name, blocks, BLOCK, lds, a, gpu);
}

/// Launch a kernel of `brasa_decode.hip` with workgroups of `threads`.
fn run_threads(name: &'static str, blocks: u32, threads: usize, lds: usize, a: &mut Args, gpu: &mut GpuContext) {
    // SAFETY: the callers pass the kernel's signature (checked by the loader against
    // the compiled one) and buffers sized in `CachedGenerator::new`.
    unsafe { gpu.launch_module_kernel(DECODE, name, blocks, threads as u32, lds as u32, a) }.unwrap_or_else(|e| panic!("{name}: {e}"));
}
