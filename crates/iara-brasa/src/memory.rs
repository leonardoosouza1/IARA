//! Memories addressed by bytes, trained together with the BRASA model.
//!
//! - **Address tables** ([`AddressTables`]): every position gets three addresses built
//!   from the bytes up to the current input byte. Each address selects a row
//!   of a trained table; the rows are concatenated, projected to `d_model`
//!   and added to the output of the conv front through a learned gate. With
//!   [`KeyKind::Pins`] the address is made of pins (space, newline,
//!   punctuation), of the letters typed since the last pin and of the previous
//!   words. [`KeyKind::Ngram`] uses the last 2, 4 and 8 raw bytes (control).
//! - **Count memory** ([`CountMemory`]): next-byte counts for contexts of
//!   order 3, 4 and 6, updated after each batch was scored. Its
//!   log-probabilities enter the logits with a learned coefficient per position.
//!
//! The small dense parameters (projection, gate, coefficient) live in the
//! parameter arena, after every parameter of the base model, so the base model
//! gets the same initial weights with or without a memory. The address tables
//! are stored apart: their gradient is sparse and their optimizer step leaves
//! untouched rows bit-identical.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_nn::param::Param;
use iara_tensor::{DType, Tensor};

use crate::batched::BatchInput;
use crate::config::BrasaConfig;
use crate::precision::Precision;

const MEM: &str = "brasa_memory";
const BLOCK: usize = 256;
/// Addresses (and tables) per position.
pub const KEYS: usize = 3;
/// Row ranges of the gate gradient that run in parallel: one wave per range and
/// channel, enough to fill a large card (it sets the order of the sums, hence fixed per target).
const GATE_PARTS: usize = if iara_kernels::WAVE_SIZE == 64 && iara_kernels::GPU_ARCH.as_bytes()[3] == b'9' { 32 } else { 1 };
/// Width of one table row.
pub const ROW_DIM: usize = 32;
/// log2 of the rows per table.
pub const LOG2_ROWS: usize = 15;
/// Memory features seen by the count coefficient.
pub const FEATS: usize = 4;
/// Context orders of the count memory.
pub const ORDERS: usize = 3;
/// log2 of the context rows of orders 3, 4 and 6 (u16 cells, 256 per row: 0.94 GB).
pub const LOG2_CONTEXTS: [usize; ORDERS] = [18, 19, 20];
/// Name of the row owners in a checkpoint (u32 tags).
pub const OWNER_NAME: &str = "brasa.mem.owner";
/// Name of the address tables in a checkpoint.
pub const TABLE_NAME: &str = "brasa.mem.table";

/// What the table addresses are made of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeyKind {
    /// No address tables.
    #[default]
    Off,
    /// Pins, letters since the last pin, previous words.
    Pins,
    /// Last 2, 4 and 8 raw bytes.
    Ngram,
    /// Letters since the last pin with the last pin, the previous word, the previous two words.
    Words,
    /// Letters with the last two pins, the previous word, the previous two words.
    Board,
    /// Last 2 bytes, last 4 bytes, letters with the previous two words.
    Mix24,
    /// Last 4 bytes, letters with the previous word, with the previous two words.
    Mix4,
}

/// How far a looked-up row is trusted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Trust {
    /// Fully.
    #[default]
    Full,
    /// Scaled by `n / (n + k)`, `n` = earlier uses of the address.
    Evidence,
    /// Used only if the mean benefit of the address, measured before each
    /// update, passes the Garimpo bar `2 ln(M) * variance / n`, `M` = rows of a table.
    Garimpo,
    /// The same law with one record per row instead of one per address.
    GarimpoRows,
}

/// Memory part of a model.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemoryConfig {
    /// Address tables.
    pub keys: KeyKind,
    /// Take the table addresses from sample `(b + 1) % B` (wrong-address control).
    pub keys_wrong: bool,
    /// Rows have an owner: an address that does not own its row reads zeros.
    pub keys_checked: bool,
    /// An address never met in an earlier batch reads zeros (rows stay shared).
    pub keys_seen: bool,
    /// Trust in each looked-up row.
    pub trust: Trust,
    /// `k` of [`Trust::Evidence`].
    pub trust_k: f32,
    /// log2 of the evidence slots per table (`None` = 25, garimpo 24).
    pub slots_log2: Option<usize>,
    /// Weight decay of touched rows.
    pub row_decay: f32,
    /// Training: fraction of samples that read nothing from the tables.
    pub drop: f32,
    /// Learning rate of the tables relative to the rest of the model.
    pub table_lr_mult: f32,
    /// Initial value of the per-channel gate.
    pub gate_init: f32,
    /// Count memory.
    pub counts: bool,
    /// Contexts of the counts: `Off` = raw bytes of order 3, 4, 6; otherwise these addresses.
    pub count_keys: KeyKind,
    /// Query the counts with the contexts of sample `(b + 1) % B` (control).
    pub counts_wrong: bool,
    /// Skip count contexts never met in an earlier batch.
    pub count_met: bool,
    /// The coefficient also sees the evidence of each order and how well the
    /// memory predicted the last 32 bytes.
    pub count_features: bool,
    /// Initial bias of the count coefficient.
    pub alpha_init: f32,
}

impl KeyKind {
    /// Code of `bm_keys`.
    fn code(self) -> i32 {
        match self {
            KeyKind::Off => unreachable!("no addresses"),
            KeyKind::Pins => 0,
            KeyKind::Ngram => 1,
            KeyKind::Words => 2,
            KeyKind::Board => 3,
            KeyKind::Mix24 => 4,
            KeyKind::Mix4 => 5,
        }
    }
}

impl Trust {
    fn garimpo(self) -> bool {
        matches!(self, Trust::Garimpo | Trust::GarimpoRows)
    }

    /// log2 of the evidence slots per table; 0 = one slot per row.
    fn log2_slots(self) -> usize {
        match self {
            Trust::Evidence => 25,
            Trust::Garimpo => 24,
            _ => 0,
        }
    }
}

impl MemoryConfig {
    /// log2 of the evidence slots per table; 0 = one slot per row.
    fn log2_slots(&self) -> usize {
        match self.trust {
            Trust::Full | Trust::GarimpoRows => self.trust.log2_slots(),
            t => self.slots_log2.unwrap_or(t.log2_slots()),
        }
    }

    /// Whether looked-up rows carry a confidence.
    fn weighs_rows(&self) -> bool {
        self.keys_checked || self.keys_seen || self.trust != Trust::Full || self.drop > 0.0
    }

    /// Whether any memory is on.
    pub fn enabled(&self) -> bool {
        self.keys != KeyKind::Off || self.counts
    }
}

fn tp(t: &Tensor) -> GpuPtr {
    GpuPtr(t.ptr() as *mut c_void)
}

fn zeros(n: usize) -> Tensor {
    Tensor::zeros(&[n.max(1)], DType::F32).unwrap_or_else(|e| panic!("memory: alloc {n} floats: {e}"))
}

fn grid(n: usize) -> u32 {
    n.div_ceil(BLOCK * 4).max(1) as u32
}

/// Parameters of every kernel in `brasa_memory.hip`.
const N_ARGS: [(&str, usize); 24] = [
    ("bm_keys", 10), ("bm_lookup", 6), ("bm_add_gated", 5), ("bm_gate_bwd", 5), ("bm_col_dot", 7), ("bm_col_sum", 5), ("bm_scatter", 8), ("bm_gated_residual", 6),
    ("bm_table_adam", 14), ("bm_contexts", 8), ("bm_count_query", 11), ("bm_count_add", 10), ("bm_count_halve", 12),
    ("bm_alpha_mix", 11), ("bm_alpha_bwd", 7), ("bm_alpha_grad", 7), ("bm_owner_tally", 7), ("bm_owner_update", 9), ("bm_seen_add", 5),
    ("bm_conf", 16), ("bm_evidence_add", 11), ("bm_count_met", 4), ("bm_recent", 7), ("bm_feat_grad", 5),
];

fn launch(gpu: &mut GpuContext, name: &'static str, blocks: u32, lds: usize, a: &mut Args) {
    // rustc 1.93.1 built a 13-entry list from a 12-entry chain that started inside a closure: check the length.
    let want = N_ARGS.iter().find(|k| k.0 == name.trim_end_matches("_f16").trim_end_matches("_bf16")).expect("unknown memory kernel").1;
    assert_eq!(a.len(), want, "{name}: wrong number of kernel arguments");
    // Safety: every caller below passes the signature of `brasa_memory.hip`
    // with buffers sized by `ensure`.
    unsafe { gpu.launch_module_kernel(MEM, name, blocks, BLOCK as u32, lds as u32, a) }.unwrap_or_else(|e| panic!("{name}: {e}"));
}

/// Trained tables behind the three addresses.
pub struct AddressTables {
    /// Projection `[d_model, KEYS * ROW_DIM]` (arena parameter).
    pub proj: Param,
    /// Per-channel gate `[d_model]` (arena parameter).
    pub gate: Param,
    /// Rows of the three tables, `[KEYS << LOG2_ROWS, ROW_DIM]`. Start at zero:
    /// an address never seen in training adds nothing.
    pub table: Tensor,
    /// Partial gate gradients `[GATE_PARTS, d_model]`.
    gate_part: Tensor,
    m: Tensor,
    v: Tensor,
    /// Fixed-point gradient (i64 per element).
    grad: Tensor,
    /// Tag of the address that owns each row (u32, 0 = free) and its votes (i32).
    pub owner: Tensor,
    /// One bit per address met so far (`keys_seen`).
    seen: Tensor,
    votes: Tensor,
    delta: Tensor,
    rival: Tensor,
    /// Per-row Adam step count and touched mark (i32).
    steps: Tensor,
    touched: Tensor,
    /// Evidence per slot: uses (u32), benefit and benefit^2 (i64 fixed point).
    uses: Tensor,
    gain: Tensor,
    gain2: Tensor,
    // Batch buffers.
    rows: Tensor,
    tags: Tensor,
    conf: Tensor,
    h: Tensor,
    y: Tensor,
    dy: Tensor,
    dh: Tensor,
    /// 16-bit modes: front bias + gated table output, F32 `[N, d]`.
    res: Tensor,
}

impl AddressTables {
    /// Input `[N, KEYS * ROW_DIM]` and output `[N, d]` of the projection, in the format of the products.
    pub(crate) fn operands(&self) -> (GpuPtr, GpuPtr) { (tp(&self.h), tp(&self.y)) }

    /// Their gradients: output, input.
    pub(crate) fn gradients(&self) -> (GpuPtr, GpuPtr) { (tp(&self.dy), tp(&self.dh)) }
}

/// Online next-byte counts.
pub struct CountMemory {
    /// Coefficient weights `[d_model]` and bias `[1]` (arena parameters).
    pub alpha_w: Param,
    /// Bias of the coefficient.
    pub alpha_b: Param,
    /// Weights of the coefficient on the memory features `[4]`, if configured.
    pub alpha_u: Option<Param>,
    /// One bit per context met so far (`count_met`).
    seen: Tensor,
    counts: [Tensor; ORDERS],
    claim: Tensor,
    epoch: Tensor,
    // Batch buffers.
    ids: Tensor,
    tags: Tensor,
    feat: Tensor,
    logp: Tensor,
    /// Coefficient of each position of the last batch.
    pub alpha: Tensor,
    dalpha: Tensor,
}

/// The memories of one model.
pub struct Memory {
    /// Configuration.
    pub cfg: MemoryConfig,
    /// Address tables, if configured.
    pub tables: Option<AddressTables>,
    /// Count memory, if configured.
    pub counts: Option<CountMemory>,
    /// Use the count memory alone as the model output (evaluation only).
    pub alone: bool,
    /// Keep the counts as they are (no updates from training batches).
    pub frozen: bool,
    /// Held-out scoring only: add each scored batch to the counts.
    pub online: bool,
    d: usize,
    cap: usize,
    /// Format of the projection's operands.
    prec: Precision,
}

fn log2s() -> i32 {
    (LOG2_CONTEXTS[0] | LOG2_CONTEXTS[1] << 8 | LOG2_CONTEXTS[2] << 16) as i32
}

impl Memory {
    /// Allocate the memories of `cfg`; `None` when everything is off.
    pub fn new(model: &BrasaConfig, cfg: MemoryConfig) -> Option<Self> {
        if !cfg.enabled() { return None; }
        let d = model.d_model;
        let n_rows = KEYS << LOG2_ROWS;
        let slots = match cfg.trust {
            Trust::Full => 1,
            Trust::GarimpoRows => n_rows,
            _ => KEYS << cfg.log2_slots(),
        };
        let gains = if cfg.trust.garimpo() { 2 * slots } else { 1 };
        let tables = (cfg.keys != KeyKind::Off).then(|| AddressTables {
            proj: Param::new("brasa.mem.proj", &[d, KEYS * ROW_DIM], DType::F32),
            gate: Param::new("brasa.mem.gate", &[d], DType::F32),
            table: zeros(n_rows * ROW_DIM),
            gate_part: zeros(GATE_PARTS * d),
            m: zeros(n_rows * ROW_DIM),
            v: zeros(n_rows * ROW_DIM),
            grad: zeros(2 * n_rows * ROW_DIM),
            steps: zeros(n_rows),
            touched: zeros(n_rows),
            seen: zeros(if cfg.keys_seen { KEYS << (29 - 5) } else { 1 }),
            owner: zeros(n_rows), votes: zeros(n_rows), delta: zeros(n_rows), rival: zeros(n_rows),
            uses: zeros(slots), gain: zeros(gains), gain2: zeros(gains),
            rows: zeros(1), tags: zeros(1), conf: zeros(1), h: zeros(1), y: zeros(1), dy: zeros(1), dh: zeros(1), res: zeros(1),
        });
        let counts = cfg.counts.then(|| CountMemory {
            alpha_w: Param::new("brasa.mem.alpha_w", &[d], DType::F32),
            alpha_b: Param::new("brasa.mem.alpha_b", &[1], DType::F32),
            alpha_u: cfg.count_features.then(|| Param::new("brasa.mem.alpha_u", &[FEATS], DType::F32)),
            seen: zeros(if cfg.count_met { ORDERS << (29 - 5) } else { 1 }),
            // Two u16 cells per 4-byte element.
            counts: LOG2_CONTEXTS.map(|l| zeros(128 << l)),
            claim: zeros(LOG2_CONTEXTS.iter().map(|l| 1usize << l).sum()),
            epoch: zeros(1),
            ids: zeros(1), tags: zeros(1), feat: zeros(1), logp: zeros(1), alpha: zeros(1), dalpha: zeros(1),
        });
        Some(Self { cfg, tables, counts, alone: false, frozen: false, online: false, d, cap: 0, prec: Precision::F32 })
    }

    /// Dense parameters, in arena order.
    pub fn params(&self) -> Vec<&Param> {
        let mut p = Vec::new();
        if let Some(t) = &self.tables { p.extend([&t.proj, &t.gate]); }
        if let Some(c) = &self.counts { p.extend([&c.alpha_w, &c.alpha_b]); p.extend(&c.alpha_u); }
        p
    }

    /// Mutable form of [`params`](Self::params).
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut p = Vec::new();
        if let Some(t) = &mut self.tables { p.extend([&mut t.proj, &mut t.gate]); }
        if let Some(c) = &mut self.counts { p.extend([&mut c.alpha_w, &mut c.alpha_b]); p.extend(&mut c.alpha_u); }
        p
    }

    /// Constant initial value of a dense memory parameter, if it has one.
    pub fn constant_init(cfg: &MemoryConfig, name: &str) -> Option<f32> {
        match name {
            "brasa.mem.gate" => Some(cfg.gate_init),
            "brasa.mem.alpha_w" | "brasa.mem.alpha_u" => Some(0.0),
            "brasa.mem.alpha_b" => Some(cfg.alpha_init),
            _ => None,
        }
    }

    /// Trainable scalars of the memory (counts are not trained).
    pub fn n_params(&self) -> usize {
        self.params().iter().map(|p| p.len()).sum::<usize>() + self.tables.as_ref().map_or(0, |t| t.table.len())
    }

    /// Device bytes of the batch buffers for `n` rows.
    pub fn batch_bytes(&self, n: usize, prec: Precision) -> usize {
        let t = self.tables.as_ref().map_or(0, |_| {
            let res = if prec == Precision::F32 { 0 } else { 4 * self.d };
            12 * KEYS + res + prec.bytes() * 2 * (KEYS * ROW_DIM + self.d)
        });
        let c = self.counts.as_ref().map_or(0, |_| 4 * (2 * ORDERS + FEATS + BrasaConfig::VOCAB_SIZE + 2));
        n * (t + c)
    }

    /// Grow the batch buffers to `n` rows (called outside the step loop).
    pub fn ensure(&mut self, n: usize) { self.ensure_format(n, self.prec); }

    /// Same, with the format of the projection's operands.
    pub(crate) fn ensure_format(&mut self, n: usize, prec: Precision) {
        if n <= self.cap && prec == self.prec { return; }
        let half = prec != Precision::F32;
        assert!(!half || !self.cfg.trust.garimpo(), "the garimpo trust needs --precision f32");
        let n = n.max(self.cap);
        self.cap = n;
        self.prec = prec;
        let zp = |len: usize| zeros((len * prec.bytes()).div_ceil(4));
        if let Some(t) = &mut self.tables {
            t.rows = zeros(n * KEYS);
            t.tags = zeros(n * KEYS);
            t.conf = zeros(n * KEYS);
            t.h = zp(n * KEYS * ROW_DIM);
            t.y = zp(n * self.d);
            t.dy = zp(n * self.d);
            t.dh = zp(n * KEYS * ROW_DIM);
            t.res = zeros(if half { n * self.d } else { 1 });
        }
        if let Some(c) = &mut self.counts {
            c.ids = zeros(n * ORDERS);
            c.tags = zeros(n * ORDERS);
            c.feat = zeros(n * FEATS);
            c.logp = zeros(n * BrasaConfig::VOCAB_SIZE);
            c.alpha = zeros(n);
            c.dalpha = zeros(n);
        }
    }

    /// Row owners for the kernels; null when rows are shared by all their addresses.
    fn owner(&self, t: &AddressTables) -> GpuPtr {
        if self.cfg.keys_checked { tp(&t.owner) } else { GpuPtr::null() }
    }

    fn conf(&self, t: &AddressTables) -> GpuPtr {
        if self.cfg.weighs_rows() { tp(&t.conf) } else { GpuPtr::null() }
    }

    /// Compute the table addresses of a batch.
    pub(crate) fn keys(&self, io: &BatchInput, ctl: GpuPtr, gpu: &mut GpuContext) {
        let Some(t) = &self.tables else { return };
        let mut a = Args::new().ptr(io.input.0).ptr(ctl.0).ptr(tp(&t.rows).0).ptr(tp(&t.tags).0)
            .dim(io.batch).dim(io.seq_len).dim(io.stride)
            .i32(self.cfg.keys.code()).i32(self.cfg.keys_wrong as i32)
            .dim(LOG2_ROWS | LOG2_ROWS << 8 | LOG2_ROWS << 16);
        launch(gpu, "bm_keys", io.batch as u32, io.seq_len.next_multiple_of(4), &mut a);
    }

    /// Kernel of the format of the products.
    fn by_format(&self, names: [&'static str; 3]) -> &'static str {
        names[match self.prec { Precision::F32 => 0, Precision::Fp16 => 1, Precision::Bf16 => 2 }]
    }

    /// 16-bit modes: what block 0 adds to the front output (bias and tables, F32).
    pub(crate) fn front_residual(&self) -> Option<GpuPtr> {
        self.tables.as_ref().filter(|_| self.prec != Precision::F32).map(|t| tp(&t.res))
    }

    /// Read the rows of every position into the input of the projection.
    pub(crate) fn look_up(&self, io: &BatchInput, ctl: GpuPtr, step: GpuPtr, gpu: &mut GpuContext) {
        let Some(t) = &self.tables else { return };
        let n = io.batch * io.seq_len;
        self.keys(io, ctl, gpu);
        if self.cfg.weighs_rows() {
            let null = GpuPtr::null();
            let uses = if self.cfg.trust == Trust::Full { null } else { tp(&t.uses) };
            let (gain, gain2) = if self.cfg.trust.garimpo() { (tp(&t.gain), tp(&t.gain2)) } else { (null, null) };
            let bar = 2.0 * ((1usize << LOG2_ROWS) as f32).ln();
            let mut a = Args::new().ptr(tp(&t.rows).0).ptr(tp(&t.tags).0).ptr(self.owner(t).0).ptr(self.seen(t).0)
                .ptr(uses.0).ptr(gain.0).ptr(gain2.0).ptr(step.0).ptr(tp(&t.conf).0)
                .dim(n).dim(io.seq_len).dim(LOG2_ROWS).dim(self.cfg.log2_slots())
                .f32(self.cfg.trust_k).f32(bar).f32(self.cfg.drop);
            launch(gpu, "bm_conf", grid(n * KEYS), 0, &mut a);
        }
        let mut a = Args::new().ptr(tp(&t.table).0).ptr(tp(&t.rows).0).ptr(tp(&t.h).0)
            .ptr(self.conf(t).0).dim(n).dim(LOG2_ROWS);
        launch(gpu, self.by_format(["bm_lookup", "bm_lookup_f16", "bm_lookup_bf16"]), grid(n * KEYS * ROW_DIM / 4), 0, &mut a);
    }

    /// Add the gated projection to the conv front output `x` `[N, d]`. 16-bit
    /// modes leave `x` alone and write `bias + gate * y` in F32 for block 0.
    pub(crate) fn add_to_front(&self, n: usize, x: GpuPtr, bias: GpuPtr, gpu: &mut GpuContext) {
        let Some(t) = &self.tables else { return };
        if self.prec == Precision::F32 {
            let mut a = Args::new().ptr(x.0).ptr(tp(&t.y).0).ptr(tp(t.gate.weight()).0).dim(n).dim(self.d);
            launch(gpu, "bm_add_gated", grid(n * self.d), 0, &mut a);
        } else {
            let mut a = Args::new().ptr(tp(&t.res).0).ptr(bias.0).ptr(tp(&t.y).0).ptr(tp(t.gate.weight()).0).dim(n).dim(self.d);
            launch(gpu, self.by_format(["", "bm_gated_residual_f16", "bm_gated_residual_bf16"]), grid(n * self.d), 0, &mut a);
        }
    }

    /// Gradient of the gate, and of the projection's output, from `dx`, the
    /// gradient of the front output (F32).
    pub(crate) fn gate_backward(&self, n: usize, dx: GpuPtr, accumulate: bool, gpu: &mut GpuContext) {
        let Some(t) = &self.tables else { return };
        let (grad, acc) = (tp(t.gate.grad()), accumulate as i32);
        let (out, first) = if GATE_PARTS == 1 { (grad, acc) } else { (tp(&t.gate_part), 0) };
        let mut a = Args::new().ptr(dx.0).ptr(tp(&t.y).0).ptr(out.0).dim(n).dim(self.d).dim(GATE_PARTS).i32(first);
        launch(gpu, self.by_format(["bm_col_dot", "bm_col_dot_f16", "bm_col_dot_bf16"]), (GATE_PARTS * self.d).div_ceil(4) as u32, 0, &mut a);
        if GATE_PARTS > 1 {
            let mut a = Args::new().ptr(out.0).ptr(grad.0).dim(GATE_PARTS).dim(self.d).i32(acc);
            launch(gpu, "bm_col_sum", self.d.div_ceil(BLOCK) as u32, 0, &mut a);
        }
        let mut a = Args::new().ptr(dx.0).ptr(tp(t.gate.weight()).0).ptr(tp(&t.dy).0).dim(n).dim(self.d);
        launch(gpu, self.by_format(["bm_gate_bwd", "bm_gate_bwd_f16", "bm_gate_bwd_bf16"]), grid(n * self.d), 0, &mut a);
    }

    /// Scatter the gradient of the looked-up rows into the tables and count
    /// their use. `ls` (16-bit modes): loss-scale block; the tables keep the
    /// gradient without the scale, so their fixed-point range does not shrink.
    pub(crate) fn table_backward(&self, n: usize, seq_len: usize, ls: GpuPtr, gpu: &mut GpuContext) {
        let Some(t) = &self.tables else { return };
        let k = KEYS * ROW_DIM;
        // Under Garimpo every row keeps learning, trusted or not: otherwise a
        // row refused once could never earn trust. Dropped samples teach nothing
        // in the other modes.
        let train_conf = if self.cfg.trust.garimpo() { GpuPtr::null() } else { self.conf(t) };
        let mut a = Args::new().ptr(tp(&t.dh).0).ptr(tp(&t.rows).0).ptr(tp(&t.grad).0).ptr(tp(&t.touched).0)
            .ptr(train_conf.0).ptr(ls.0).dim(n).dim(LOG2_ROWS);
        launch(gpu, self.by_format(["bm_scatter", "bm_scatter_f16", "bm_scatter_bf16"]), grid(n * k), 0, &mut a);
        if self.cfg.trust != Trust::Full {
            // Measured on rows that have not learnt this batch yet.
            let (gain, gain2) = if self.cfg.trust.garimpo() { (tp(&t.gain), tp(&t.gain2)) } else { (GpuPtr::null(), GpuPtr::null()) };
            let mut a = Args::new().ptr(tp(&t.dh).0).ptr(tp(&t.table).0).ptr(tp(&t.rows).0).ptr(tp(&t.tags).0)
                .ptr(tp(&t.uses).0).ptr(gain.0).ptr(gain2.0)
                .dim(n).dim(LOG2_ROWS).dim(self.cfg.log2_slots()).f32(seq_len as f32);
            launch(gpu, "bm_evidence_add", grid(n * KEYS), 0, &mut a);
        }
    }

    fn seen(&self, t: &AddressTables) -> GpuPtr {
        if self.cfg.keys_seen { tp(&t.seen) } else { GpuPtr::null() }
    }

    /// Mark the addresses of the last batch as met.
    pub(crate) fn add_seen(&self, n: usize, gpu: &mut GpuContext) {
        let Some(t) = self.tables.as_ref().filter(|_| self.cfg.keys_seen) else { return };
        let mut a = Args::new().ptr(tp(&t.rows).0).ptr(tp(&t.tags).0).ptr(tp(&t.seen).0).dim(n).dim(LOG2_ROWS);
        launch(gpu, "bm_seen_add", grid(n * KEYS), 0, &mut a);
    }

    /// Mark the addresses of a batch as met without running the model (to
    /// evaluate a checkpoint: the marks are a function of the training file).
    pub fn replay_seen(&mut self, io: &BatchInput, gpu: &mut GpuContext) {
        self.ensure(io.batch * io.seq_len);
        self.keys(io, GpuPtr::null(), gpu);
        self.add_seen(io.batch * io.seq_len, gpu);
        if let (Trust::Evidence, Some(t)) = (self.cfg.trust, &self.tables) {
            let (n, null) = (io.batch * io.seq_len, GpuPtr::null());
            let mut a = Args::new().ptr(null.0).ptr(null.0).ptr(tp(&t.rows).0).ptr(tp(&t.tags).0).ptr(tp(&t.uses).0).ptr(null.0).ptr(null.0)
                .dim(n).dim(LOG2_ROWS).dim(self.cfg.log2_slots()).f32(1.0);
            launch(gpu, "bm_evidence_add", grid(n * KEYS), 0, &mut a);
        }
    }

    /// Count the votes of the last batch and hand over the rows that were lost.
    /// Runs after the optimizer step, so a batch is scored and learnt with the
    /// owners it was read with.
    pub(crate) fn update_owners(&self, n: usize, gpu: &mut GpuContext) {
        let Some(t) = self.tables.as_ref().filter(|_| self.cfg.keys_checked) else { return };
        let n_rows = KEYS << LOG2_ROWS;
        let mut a = Args::new().ptr(tp(&t.rows).0).ptr(tp(&t.tags).0).ptr(tp(&t.owner).0).ptr(tp(&t.delta).0).ptr(tp(&t.rival).0)
            .dim(n).dim(LOG2_ROWS);
        launch(gpu, "bm_owner_tally", grid(n * KEYS), 0, &mut a);
        let mut a = Args::new().ptr(tp(&t.owner).0).ptr(tp(&t.votes).0).ptr(tp(&t.delta).0).ptr(tp(&t.rival).0)
            .ptr(tp(&t.table).0).ptr(tp(&t.m).0).ptr(tp(&t.v).0).ptr(tp(&t.steps).0).dim(n_rows);
        launch(gpu, "bm_owner_update", grid(n_rows * 8), 0, &mut a);
    }

    /// Adam on the table rows touched by the last backward.
    pub(crate) fn optimizer_step(&self, opt: GpuPtr, ctl: GpuPtr, b1: f32, b2: f32, eps: f32, gpu: &mut GpuContext) {
        let Some(t) = &self.tables else { return };
        let n_rows = KEYS << LOG2_ROWS;
        let mut a = Args::new().ptr(tp(&t.table).0).ptr(tp(&t.grad).0).ptr(tp(&t.m).0).ptr(tp(&t.v).0)
            .ptr(tp(&t.steps).0).ptr(tp(&t.touched).0).ptr(opt.0).ptr(ctl.0)
            .dim(n_rows).f32(self.cfg.table_lr_mult).f32(b1).f32(b2).f32(eps).f32(self.cfg.row_decay);
        launch(gpu, "bm_table_adam", grid(n_rows * 8), 0, &mut a);
    }

    /// Add the count memory to the logits; `h` `[N, d]` is the normalised
    /// final hidden state.
    pub(crate) fn add_to_logits(&self, io: &BatchInput, ctl: GpuPtr, h: GpuPtr, logits: GpuPtr, gpu: &mut GpuContext) {
        let Some(c) = &self.counts else { return };
        let n = io.batch * io.seq_len;
        self.contexts(c, io, ctl, gpu);
        let null = GpuPtr::null();
        let met = if self.cfg.count_met { tp(&c.seen) } else { null };
        let (feat, u) = c.alpha_u.as_ref().map_or((null, null), |u| (tp(&c.feat), tp(u.weight())));
        let mut a = Args::new().ptr(tp(&c.counts[0]).0).ptr(tp(&c.counts[1]).0).ptr(tp(&c.counts[2]).0)
            .ptr(tp(&c.ids).0).ptr(tp(&c.tags).0).ptr(met.0).ptr(feat.0).ptr(tp(&c.logp).0)
            .dim(io.batch).dim(io.seq_len).i32(self.cfg.counts_wrong as i32);
        launch(gpu, "bm_count_query", n.div_ceil(4) as u32, 0, &mut a);
        if c.alpha_u.is_some() {
            let mut a = Args::new().ptr(tp(&c.logp).0).ptr(io.input.0).ptr(ctl.0).ptr(feat.0)
                .dim(io.batch).dim(io.seq_len).dim(io.stride);
            launch(gpu, "bm_recent", grid(n), 0, &mut a);
        }
        let mut a = Args::new().ptr(logits.0).ptr(tp(&c.logp).0).ptr(h.0)
            .ptr(tp(c.alpha_w.weight()).0).ptr(tp(c.alpha_b.weight()).0).ptr(tp(&c.alpha).0)
            .ptr(feat.0).ptr(u.0).dim(n).dim(self.d).i32(self.alone as i32);
        launch(gpu, self.by_format(["bm_alpha_mix", "bm_alpha_mix_f16", "bm_alpha_mix_bf16"]), n.div_ceil(4) as u32, 0, &mut a);
    }

    fn contexts(&self, c: &CountMemory, io: &BatchInput, ctl: GpuPtr, gpu: &mut GpuContext) {
        if self.cfg.count_keys != KeyKind::Off {
            let mut a = Args::new().ptr(io.input.0).ptr(ctl.0).ptr(tp(&c.ids).0).ptr(tp(&c.tags).0)
                .dim(io.batch).dim(io.seq_len).dim(io.stride).i32(self.cfg.count_keys.code()).i32(0).i32(log2s());
            return launch(gpu, "bm_keys", io.batch as u32, io.seq_len.next_multiple_of(4), &mut a);
        }
        let mut a = Args::new().ptr(io.input.0).ptr(ctl.0).ptr(tp(&c.ids).0).ptr(tp(&c.tags).0)
            .dim(io.batch).dim(io.seq_len).dim(io.stride).i32(log2s());
        launch(gpu, "bm_contexts", grid(io.batch * io.seq_len), 0, &mut a);
    }

    /// Add the (context, next byte) pairs of a batch to the counts. Call it
    /// only after the batch was scored.
    ///
    /// Two 16-bit cells share one atomic word, so at most 2^15 rows may be added
    /// between two halvings: a larger batch goes in groups of whole windows, each
    /// added and halved before the next (as if they were batches of their own).
    pub(crate) fn add_counts(&self, io: &BatchInput, ctl: GpuPtr, gpu: &mut GpuContext) {
        let Some(c) = &self.counts else { return };
        let n = io.batch * io.seq_len;
        assert!(io.seq_len <= 1 << 15, "count memory: at most 2^15 bytes per window, got {}", io.seq_len);
        let group = ((1 << 15) / io.seq_len).min(io.batch);
        let [c0, c1, c2, ids, epoch, claim] = [&c.counts[0], &c.counts[1], &c.counts[2], &c.ids, &c.epoch, &c.claim].map(tp);
        let at = |p: GpuPtr, bytes: usize| GpuPtr((p.0 as usize + bytes) as *mut c_void);
        for first in (0..io.batch).step_by(group) {
            let b = group.min(io.batch - first);
            let (ids, tgt) = (at(ids, first * io.seq_len * ORDERS * 4), at(io.target, first * io.stride));
            let mut a = Args::new().ptr(c0.0).ptr(c1.0).ptr(c2.0).ptr(ids.0).ptr(tgt.0).ptr(ctl.0).ptr(epoch.0)
                .dim(b).dim(io.seq_len).dim(io.stride);
            launch(gpu, "bm_count_add", grid(b * io.seq_len * ORDERS), 0, &mut a);
            let mut a = Args::new().ptr(c0.0).ptr(c1.0).ptr(c2.0).ptr(ids.0).ptr(tgt.0).ptr(ctl.0).ptr(epoch.0).ptr(claim.0)
                .dim(b).dim(io.seq_len).dim(io.stride).i32(log2s());
            launch(gpu, "bm_count_halve", grid(b * io.seq_len * ORDERS), 0, &mut a);
        }
        if self.cfg.count_met {
            let mut a = Args::new().ptr(ids.0).ptr(tp(&c.tags).0).ptr(tp(&c.seen).0).dim(n);
            launch(gpu, "bm_count_met", grid(n * ORDERS), 0, &mut a);
        }
    }

    /// Rebuild the counts of a finished run: feed its batches in order, no model.
    pub fn replay_counts(&mut self, io: &BatchInput, gpu: &mut GpuContext) {
        self.ensure(io.batch * io.seq_len);
        let c = self.counts.as_ref().expect("replay_counts needs the count memory");
        self.contexts(c, io, GpuPtr::null(), gpu);
        self.add_counts(io, GpuPtr::null(), gpu);
    }

    /// Gradients of the coefficient; `dh` (may be null) is `d loss / d h`,
    /// which receives the path through the coefficient.
    pub(crate) fn logits_backward(&self, n: usize, d_logits: GpuPtr, h: GpuPtr, dh: GpuPtr, accumulate: bool, gpu: &mut GpuContext) {
        let Some(c) = &self.counts else { return };
        let mut a = Args::new().ptr(d_logits.0).ptr(tp(&c.logp).0).ptr(tp(c.alpha_w.weight()).0).ptr(dh.0)
            .ptr(tp(&c.dalpha).0).dim(n).dim(self.d);
        launch(gpu, self.by_format(["bm_alpha_bwd", "bm_alpha_bwd_f16", "bm_alpha_bwd_bf16"]), n.div_ceil(4) as u32, 0, &mut a);
        let mut a = Args::new().ptr(tp(&c.dalpha).0).ptr(h.0).ptr(tp(c.alpha_w.grad()).0).ptr(tp(c.alpha_b.grad()).0)
            .dim(n).dim(self.d).i32(accumulate as i32);
        launch(gpu, self.by_format(["bm_alpha_grad", "bm_alpha_grad_f16", "bm_alpha_grad_bf16"]), (self.d + 1).div_ceil(4) as u32, 0, &mut a);
        if let Some(u) = &c.alpha_u {
            let mut a = Args::new().ptr(tp(&c.dalpha).0).ptr(tp(&c.feat).0).ptr(tp(u.grad()).0).dim(n).i32(accumulate as i32);
            launch(gpu, "bm_feat_grad", 1, 0, &mut a);
        }
    }

    // ── Diagnostics and tests (device-to-host copies) ───────────────

    /// Table addresses of the last batch, `[n, KEYS]`.
    pub fn debug_rows(&self, io: &BatchInput, gpu: &mut GpuContext) -> Vec<i32> {
        self.keys(io, GpuPtr::null(), gpu);
        let mut out = vec![0; io.batch * io.seq_len * KEYS];
        unsafe { gpu.copy_d2h_i32(tp(&self.tables.as_ref().expect("tables").rows), &mut out).expect("D2H rows"); }
        out
    }

    /// Table gradient accumulated since the last optimizer step.
    pub fn debug_table_grad(&self) -> Vec<f32> {
        let raw = self.tables.as_ref().expect("tables").grad.to_host_raw().expect("D2H table gradient");
        raw.chunks_exact(8).map(|b| (i64::from_le_bytes(b.try_into().unwrap()) as f64 / (1u64 << 44) as f64) as f32).collect()
    }

    /// Confidence of the last batch `[n, KEYS]` and the evidence tables: uses,
    /// sum of benefits, sum of squared benefits (nats).
    pub fn debug_trust(&self, n: usize) -> (Vec<f32>, Vec<u32>, Vec<f64>, Vec<f64>) {
        let t = self.tables.as_ref().expect("tables");
        let raw = |x: &Tensor| x.to_host_raw().expect("D2H evidence");
        let fix = |x: &Tensor| raw(x).chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f64 / (1u64 << 40) as f64).collect();
        (t.conf.to_host_f32().expect("D2H confidence")[..n * KEYS].to_vec(),
         raw(&t.uses).chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect(), fix(&t.gain), fix(&t.gain2))
    }

    /// Tags of the last batch, `[n, KEYS]`.
    pub fn debug_tags(&self, n: usize, gpu: &mut GpuContext) -> Vec<u32> {
        let mut out = vec![0i32; n * KEYS];
        unsafe { gpu.copy_d2h_i32(tp(&self.tables.as_ref().expect("tables").tags), &mut out).expect("D2H tags"); }
        out.into_iter().map(|x| x as u32).collect()
    }

    /// Tags of the last batch `[n, KEYS]`, owners and votes of every row.
    pub fn debug_owners(&self, n: usize) -> (Vec<u32>, Vec<u32>, Vec<i32>) {
        let t = self.tables.as_ref().expect("tables");
        let u = |x: &Tensor| -> Vec<u32> {
            x.to_host_raw().expect("D2H owners").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        (u(&t.tags)[..n * KEYS].to_vec(), u(&t.owner), u(&t.votes).into_iter().map(|x| x as i32).collect())
    }

    /// Counts of order index `k` (u16 cells, 256 per context row).
    pub fn debug_counts(&self, k: usize) -> Vec<u16> {
        let raw = self.counts.as_ref().expect("counts").counts[k].to_host_raw().expect("D2H counts");
        raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
    }

    /// Context rows of the last scored batch, `[n, ORDERS]`.
    pub fn debug_contexts(&self, n: usize, gpu: &mut GpuContext) -> Vec<i32> {
        let mut out = vec![0; n * ORDERS];
        unsafe { gpu.copy_d2h_i32(tp(&self.counts.as_ref().expect("counts").ids), &mut out).expect("D2H contexts"); }
        out
    }

    /// Context tags `[n, ORDERS]` and coefficient features `[n, FEATS]` of the last batch.
    pub fn debug_count_features(&self, n: usize) -> (Vec<u32>, Vec<f32>) {
        let c = self.counts.as_ref().expect("counts");
        let tags = c.tags.to_host_raw().expect("D2H context tags");
        (tags.chunks_exact(4).take(n * ORDERS).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect(),
         c.feat.to_host_f32().expect("D2H features")[..n * FEATS].to_vec())
    }

    /// Memory log-probabilities of the last scored batch, `[n, 256]`.
    pub fn debug_logp(&self, n: usize, gpu: &mut GpuContext) -> Vec<f32> {
        let mut out = vec![0.0; n * BrasaConfig::VOCAB_SIZE];
        unsafe { gpu.copy_d2h(tp(&self.counts.as_ref().expect("counts").logp), &mut out).expect("D2H logp"); }
        out
    }
}
