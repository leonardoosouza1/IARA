//! Checks added when the engine work was merged into `main`:
//! the split attention column backward writes the same bits as the joint kernel,
//! `--attention-half` gradients stay as close to F32 as the fp16 default, and a
//! checkpoint loaded by the trainer counts as a weight write (fp16 copies of a
//! generator are refreshed).
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_merged -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::ffi::c_void;
use std::path::Path;

use iara_brasa::batched::{BatchInput, StepCtl, StressArgs};
use iara_brasa::config::ArchConfig;
use iara_brasa::model::SimpleRng;
use iara_brasa::precision::Precision;
use iara_brasa::side::{fill, Finder};
use iara_brasa::{BrasaConfig, BrasaModel, BrasaTrainConfig, BrasaTrainer};
use iara_hip::dispatch::{GpuContext, GpuPtr};

const T: usize = 256;
const B: usize = 2;

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }

/// Words of irregular length with many repeats.
fn text(n: usize, seed: u64) -> Vec<u8> {
    let words = ["casa ", "gato, ", "o ", "menina ", "foi. ", "correr\n", "paralelepipedoscopio ", "1, 2, ", "a\u{e7}\u{e3}o "];
    let mut rng = SimpleRng::new(seed);
    let mut out = Vec::new();
    while out.len() < n { out.extend_from_slice(words[(rng.next_u64() >> 33) as usize % words.len()].as_bytes()); }
    out.truncate(n);
    out
}

/// Head width 64 with two query heads per KV head (the shape the split applies to),
/// one-scale and two-scale (local byte window) variants.
fn cases() -> Vec<(&'static str, BrasaConfig)> {
    let base = BrasaConfig {
        d_model: 256, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 256, max_seq_len: T, byte_embed_dim: 16,
        ..BrasaConfig::tiny()
    };
    let two = ArchConfig { coarse: 1, in_blocks: 1, out_blocks: 1, byte_window: 64, no_positions: true, ..ArchConfig::default() };
    vec![
        ("one scale, rotary", BrasaConfig { arch: ArchConfig { no_positions: true, ..ArchConfig::default() }, ..base.clone() }),
        ("two scales, local window 64", BrasaConfig { n_layers: 4, arch: two, ..base.clone() }),
        ("one query head per KV head", BrasaConfig { n_kv_heads: 4, ..base }),
    ]
}

fn model(cfg: &BrasaConfig, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = BrasaModel::new(cfg.clone());
    m.init_weights(5, gpu);
    m.init_rope_cache(10000.0, gpu);
    m.init_adam(gpu);
    m
}

fn corpus(gpu: &mut GpuContext) -> GpuPtr {
    let data = text(B * (T + 1), 21);
    let dev = gpu.alloc_bytes(data.len()).unwrap();
    unsafe { gpu.copy_h2d_bytes(&data, dev).unwrap(); }
    dev
}

fn io(dev: GpuPtr) -> BatchInput {
    BatchInput { input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: T + 1, batch: B, seq_len: T }
}

/// The block and copy tables a training step of a multi-scale model reads (the
/// trainer uploads them for every step; without them the step reads whatever the
/// device buffer holds).
fn upload_side(m: &mut BrasaModel, gpu: &mut GpuContext) {
    if m.side_len(T) == 0 { return; }
    let bytes = text(B * (T + 1), 21);
    let mut out = vec![0u16; B * m.side_len(T)];
    let mut f = Finder::with_table(T, m.arch.as_ref().and_then(|a| a.surprise.clone()));
    f.held_out = m.arch.as_ref().and_then(|a| a.held_out.clone());
    fill(&m.config.arch, &bytes, T + 1, B, T, &mut f, &mut out);
    m.upload_side(0, &out, gpu).unwrap();
}

fn step(m: &mut BrasaModel, dev: GpuPtr, lr: f32, update: bool, gpu: &mut GpuContext) {
    m.begin_window(&[StepCtl { lr, clip: 1.0, warmup: false, sample0: 0 }], None, None, gpu);
    upload_side(m, gpu);
    m.forward_batch(&io(dev), &StressArgs::OFF, gpu);
    m.backward_batch(false, gpu);
    if update { m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.01, gpu); }
    gpu.synchronize().unwrap();
}

/// Weights, moments and gradients of every parameter.
fn state(m: &BrasaModel) -> Vec<Vec<f32>> {
    m.params().iter().flat_map(|p| [p.weight(), p.m(), p.v(), p.grad()].map(|t| t.to_host_f32().unwrap())).collect()
}

fn grads(m: &BrasaModel, scale: f32) -> Vec<f32> {
    m.params().iter().flat_map(|p| p.grad().to_host_f32().unwrap().into_iter().map(move |g| g / scale)).collect()
}

/// Relative L2 error of `a` against `b`.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) { d += (*x as f64 - *y as f64).powi(2); n += (*y as f64).powi(2); }
    (d / n).sqrt()
}

/// Three training steps with the split column backward (dV then dK) end with the
/// same weights, moments and gradients, bit for bit, as with the joint kernel, in
/// F32 and fp16, with and without a local window. Where the split does not apply
/// (64-lane waves, one query head per KV head) both runs use the joint kernel.
#[test]
fn col_split_equals_the_joint_column_kernel() {
    let mut gpu = ctx();
    let dev = corpus(&mut gpu);
    let wave = gpu.wave_size() as usize;
    for (name, cfg) in cases() {
        let applies = wave == 32 && cfg.n_heads / cfg.n_kv_heads >= 2;
        for p in [Precision::F32, Precision::Fp16] {
            let mut runs = Vec::new();
            for split in [false, true] {
                let mut m = model(&cfg, &mut gpu);
                m.precision = p;
                m.col_split = split;
                m.ensure_batch(B, T, 1, &mut gpu);
                for _ in 0..3 { step(&mut m, dev, 3e-3, true, &mut gpu); }
                runs.push(state(&m));
                drop(m);
            }
            let same = runs[0].iter().zip(&runs[1]).all(|(a, b)| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            let moved = runs[0].iter().flatten().any(|x| *x != 0.0);
            println!("{name}, {}: split applies {applies}, split == joint bit for bit: {same}", p.name());
            assert!(same && moved, "{name} {}", p.name());
        }
    }
}

/// `half_scores` (fp16 Q, K, V, dO in the attention dot products) gives gradients
/// as close to the F32 run as the default fp16 run does (within 2x + 1e-3).
#[test]
fn half_scores_gradients_stay_close_to_f32() {
    let mut gpu = ctx();
    let dev = corpus(&mut gpu);
    for (name, cfg) in cases() {
        let mut m = model(&cfg, &mut gpu);
        m.precision = Precision::F32;
        m.ensure_batch(B, T, 1, &mut gpu);
        step(&mut m, dev, 0.0, false, &mut gpu);
        let reference = grads(&m, 1.0);
        let mut e = [0.0f64; 2];
        for half in [false, true] {
            m.precision = Precision::Fp16;
            m.half_scores = half;
            m.ensure_batch(B, T, 1, &mut gpu);
            let s = m.loss_scale_state()[0];
            step(&mut m, dev, 0.0, false, &mut gpu);
            let g = grads(&m, s);
            assert!(g.iter().all(|x| x.is_finite()), "{name}: non-finite gradient with half_scores {half}");
            e[half as usize] = rel(&g, &reference);
        }
        println!("{name}: gradient rel L2 error against F32: fp16 {:.2e}, fp16 + half scores {:.2e}", e[0], e[1]);
        assert!(e[1] < 2.0 * e[0] + 1e-3, "{name}: {:.2e} against {:.2e}", e[1], e[0]);
        drop(m);
    }
}

/// `BrasaTrainer::load_checkpoint` writes the weights, so it must count as a
/// weight write: a generator's fp16 copies made before it would otherwise be stale.
#[test]
fn trainer_load_checkpoint_counts_as_a_weight_write() {
    let mut gpu = ctx();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("iara-merged-load");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("text"), include_bytes!("../../../docs/ARCHITECTURE.md")).unwrap();
    let mut c = BrasaTrainConfig::tiny_test(dir.join("text"));
    c.ckpt_dir = dir.join("out");
    c.save_final = true;
    c.max_steps = Some(2);
    BrasaTrainer::new(c.clone()).train(&mut gpu).unwrap();
    let ckpt = c.ckpt_dir.join("brasa-step-2.safetensors");
    let mut t = BrasaTrainer::new(c.clone());
    t.load_checkpoint(&ckpt, &mut gpu).unwrap();
    let v = t.model().weights_version();
    t.load_checkpoint(&ckpt, &mut gpu).unwrap();
    assert!(t.model().weights_version() > v, "a second load did not count as a weight write");
    std::fs::remove_dir_all(&dir).unwrap();
}

// ── Kernel level: the faster RDNA2 attention kernels ──────────────────────

use iara_hip::kernel::Args;

const DH: usize = 64;

fn random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = SimpleRng::new(seed);
    (0..n).map(|_| (r.next_f64() as f32 * 2.0 - 1.0) * scale).collect()
}

fn up(v: &[f32], gpu: &GpuContext) -> GpuPtr {
    let p = gpu.alloc_f32(v.len().max(1)).unwrap();
    unsafe { gpu.copy_h2d(v, p).unwrap() };
    p
}

fn down(p: GpuPtr, n: usize, gpu: &GpuContext) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    unsafe { gpu.copy_d2h(p, &mut v).unwrap() };
    v
}

fn launch(gpu: &mut GpuContext, name: &str, blocks: usize, a: &mut Args) {
    let wave = gpu.wave_size();
    let module = if name.starts_with("bb_") { "brasa_batch" } else { "flash_train" };
    // The launcher caches kernels by `&'static str`; a few hundred test names are leaked.
    let name: &'static str = Box::leak(name.to_string().into_boxed_str());
    unsafe { gpu.launch_module_kernel(module, name, blocks as u32, if module == "brasa_batch" { 256 } else { wave }, 0, a) }
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    gpu.synchronize().unwrap();
}

/// fp16 copy of `n` floats (round to nearest even, `bb_narrow_f16`).
fn narrow(src: GpuPtr, n: usize, gpu: &mut GpuContext) -> GpuPtr {
    let h = gpu.alloc_f32(n.div_ceil(2)).unwrap();
    let mut a = Args::new().ptr(src.0).ptr(h.0).dim(n);
    launch(gpu, "bb_narrow_f16", n.div_ceil(1024), &mut a);
    h
}

/// One attention problem: rotated Q|K|V rows `x` ([B*T, (H+2KV)*DH]), output
/// gradient `dout` ([B*T, H*DH]), RoPE tables.
struct Attn { b: usize, t: usize, h: usize, kv: usize, win: usize, x: Vec<f32>, dout: Vec<f32>, cos: Vec<f32>, sin: Vec<f32> }

impl Attn {
    fn new(b: usize, t: usize, h: usize, kv: usize, win: usize, seed: u64) -> Self {
        let ld = (h + 2 * kv) * DH;
        let ang: Vec<f32> = (0..t * DH / 2).map(|i| (i / (DH / 2)) as f32 * 10000f32.powf(-((i % (DH / 2)) as f32) / (DH / 2) as f32)).collect();
        Attn { b, t, h, kv, win, x: random(b * t * ld, seed, 1.0), dout: random(b * t * h * DH, seed + 1, 1.0),
            cos: ang.iter().map(|a| a.cos()).collect(), sin: ang.iter().map(|a| a.sin()).collect() }
    }
    fn ld(&self) -> usize { (self.h + 2 * self.kv) * DH }
    fn scale(&self) -> f32 { 1.0 / (DH as f32).sqrt() }
    fn tiles(&self, gpu: &GpuContext) -> usize { self.t.div_ceil(gpu.wave_size() as usize) }
    fn suffix(&self) -> &'static str { if self.win > 0 { "_local" } else { "" } }
    fn dims(&self, a: Args) -> Args { a.dim(self.b).dim(self.t).dim(self.h).dim(self.kv).f32(self.scale()) }
}

/// Output of one forward + backward: (O, lse, rdot, dX).
type Grads = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// F32 kernels (`flash_train_*_dh64`); the column backward joint or split (`_dv` then `_dk`).
fn f32_attention(p: &Attn, col: &str, gpu: &mut GpuContext) -> Grads {
    let (n, ld) = (p.b * p.t, p.ld());
    let (x, dout, cos, sin) = (up(&p.x, gpu), up(&p.dout, gpu), up(&p.cos, gpu), up(&p.sin, gpu));
    let (o, lse, rdot, dx) = (up(&vec![0.0; n * p.h * DH], gpu), up(&vec![0.0; p.b * p.h * p.t], gpu), up(&vec![0.0; p.b * p.h * p.t], gpu), up(&vec![0.0; n * ld], gpu));
    let tiles = p.tiles(gpu);
    let win = |a: Args| if p.win > 0 { a.dim(p.win) } else { a };
    let mut a = win(p.dims(Args::new().ptr(x.0).ptr(o.0).ptr(lse.0)));
    launch(gpu, &format!("flash_train_fwd_dh64{}", p.suffix()), p.b * p.h * tiles, &mut a);
    let mut a = win(p.dims(Args::new().ptr(x.0).ptr(o.0).ptr(dout.0).ptr(lse.0).ptr(rdot.0).ptr(dx.0).ptr(cos.0).ptr(sin.0)));
    launch(gpu, &format!("flash_train_bwd_row_dh64{}", p.suffix()), p.b * p.h * tiles, &mut a);
    let names: Vec<String> = if col == "joint" { vec![format!("flash_train_bwd_col_dh64{}", p.suffix())] }
        else { ["dv", "dk"].iter().map(|h| format!("flash_train_bwd_col_dh64{}_{h}", p.suffix())).collect() };
    for name in names {
        let mut a = p.dims(Args::new().ptr(x.0).ptr(dout.0).ptr(lse.0).ptr(rdot.0).ptr(dx.0).ptr(cos.0).ptr(sin.0));
        // The split halves always take the reach last.
        if p.win > 0 || col != "joint" { a = a.dim(p.win); }
        launch(gpu, &name, p.b * p.kv * tiles, &mut a);
    }
    (down(o, n * p.h * DH, gpu), down(lse, p.b * p.h * p.t, gpu), down(rdot, p.b * p.h * p.t, gpu), down(dx, n * ld, gpu))
}

/// fp16-score kernels (`flash_half_*_dh64`): Q|K|V and dO also as fp16 copies.
fn half_attention(p: &Attn, gpu: &mut GpuContext) -> Grads {
    let (n, ld) = (p.b * p.t, p.ld());
    let (x, dout, cos, sin) = (up(&p.x, gpu), up(&p.dout, gpu), up(&p.cos, gpu), up(&p.sin, gpu));
    let (xh, douth) = (narrow(x, n * ld, gpu), narrow(dout, n * p.h * DH, gpu));
    let (o, lse, rdot, dx) = (up(&vec![0.0; n * p.h * DH], gpu), up(&vec![0.0; p.b * p.h * p.t], gpu), up(&vec![0.0; p.b * p.h * p.t], gpu), up(&vec![0.0; n * ld], gpu));
    let tiles = p.tiles(gpu);
    let mut a = p.dims(Args::new().ptr(x.0).ptr(xh.0).ptr(o.0).ptr(lse.0)).dim(p.win);
    launch(gpu, &format!("flash_half_fwd_dh64{}", p.suffix()), p.b * p.h * tiles, &mut a);
    let mut a = p.dims(Args::new().ptr(x.0).ptr(xh.0).ptr(o.0).ptr(dout.0).ptr(douth.0).ptr(lse.0).ptr(rdot.0).ptr(dx.0).ptr(cos.0).ptr(sin.0)).dim(p.win);
    launch(gpu, &format!("flash_half_bwd_row_dh64{}", p.suffix()), p.b * p.h * tiles, &mut a);
    let mut a = p.dims(Args::new().ptr(x.0).ptr(xh.0).ptr(dout.0).ptr(douth.0).ptr(lse.0).ptr(rdot.0).ptr(dx.0).ptr(cos.0).ptr(sin.0)).dim(p.win);
    launch(gpu, &format!("flash_half_bwd_col_dh64{}", p.suffix()), p.b * p.kv * tiles, &mut a);
    (down(o, n * p.h * DH, gpu), down(lse, p.b * p.h * p.t, gpu), down(rdot, p.b * p.h * p.t, gpu), down(dx, n * ld, gpu))
}

fn bits(a: &[f32], b: &[f32]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) }

/// Shapes: T a multiple of the wave or not, global and local reach (multiple of 64),
/// one, two and four query heads per KV head.
fn shapes() -> Vec<Attn> {
    let mut v = Vec::new();
    for (t, win) in [(300, 0), (300, 128), (4096, 0), (4096, 512)] {
        for (h, kv) in [(2, 1), (4, 1), (2, 2)] {
            let b = if t > 1000 { 1 } else { 2 };
            v.push(Attn::new(b, t, h, kv, win, (t * 10 + win + h * 3 + kv) as u64));
        }
    }
    v
}

/// The split column backward (`_dv` then `_dk`) writes d(Q|K|V) bit for bit as the
/// joint kernel, at every shape (the host uses it only for wave 32 and >= 2 query
/// heads per KV head; the kernels themselves are checked everywhere).
#[test]
fn col_split_kernels_equal_the_joint_kernel_bit_for_bit() {
    let mut gpu = ctx();
    for p in shapes() {
        let joint = f32_attention(&p, "joint", &mut gpu);
        let split = f32_attention(&p, "split", &mut gpu);
        let same = bits(&joint.3, &split.3);
        let nonzero = joint.3.iter().filter(|x| **x != 0.0).count();
        println!("T {} win {} heads {}/{}: split d(Q|K|V) == joint bit for bit: {same} ({nonzero} nonzero)", p.t, p.win, p.h, p.kv);
        assert!(same && nonzero > joint.3.len() / 2, "T {} win {} heads {}/{}", p.t, p.win, p.h, p.kv);
    }
}

/// `--attention-half` kernels against the F32 kernels: output, log-sum-exp and the
/// whole gradient within fp16 rounding of Q and K (relative L2 < 1e-2; every value
/// finite). The F32 kernels are the ones the finite-difference checks of
/// gpu_gradcheck cover.
#[test]
fn half_score_kernels_track_the_f32_kernels() {
    let mut gpu = ctx();
    for p in shapes() {
        let f = f32_attention(&p, "joint", &mut gpu);
        let h = half_attention(&p, &mut gpu);
        let names = ["O", "lse", "rdot", "d(Q|K|V)"];
        let errs: Vec<f64> = [(&h.0, &f.0), (&h.1, &f.1), (&h.2, &f.2), (&h.3, &f.3)].iter().map(|(a, b)| rel(a, b)).collect();
        println!("T {} win {} heads {}/{}: half vs F32 rel L2 {}", p.t, p.win, p.h, p.kv,
            names.iter().zip(&errs).map(|(n, e)| format!("{n} {e:.1e}")).collect::<Vec<_>>().join(", "));
        for (n, (e, v)) in names.iter().zip(errs.iter().zip([&h.0, &h.1, &h.2, &h.3])) {
            assert!(v.iter().all(|x| x.is_finite()), "{n}: not finite");
            assert!(*e < 1e-2, "T {} win {} heads {}/{}: {n} {e:.2e}", p.t, p.win, p.h, p.kv);
        }
    }
}

/// No look-ahead, F32 and fp16 kernels: changing Q|K|V rows from position `cut` on
/// leaves the output and log-sum-exp of every earlier row bit-identical, and with
/// zero output gradient from `cut` on, d(Q|K|V) of rows from `cut` on is exactly 0.
#[test]
fn attention_kernels_do_not_look_ahead() {
    let mut gpu = ctx();
    for p in shapes().into_iter().filter(|p| p.t == 300) {
        let cut = 157;
        let ld = p.ld();
        let mut q = Attn::new(p.b, p.t, p.h, p.kv, p.win, 999);
        q.x = p.x.clone();
        q.dout = p.dout.clone();
        for b in 0..p.b {
            for r in cut..p.t {
                for c in 0..ld { q.x[(b * p.t + r) * ld + c] += 0.5; }
                for c in 0..p.h * DH { q.dout[(b * p.t + r) * p.h * DH + c] = 0.0; }
            }
        }
        for kind in ["f32", "half"] {
            let run = |a: &Attn, gpu: &mut GpuContext| if kind == "f32" { f32_attention(a, "joint", gpu) } else { half_attention(a, gpu) };
            let (base, moved) = (run(&p, &mut gpu), run(&q, &mut gpu));
            for b in 0..p.b {
                let rows = b * p.t..b * p.t + cut;
                let o = |g: &Grads| g.0[rows.start * p.h * DH..rows.end * p.h * DH].to_vec();
                assert!(bits(&o(&base), &o(&moved)), "{kind} T {} win {}: an earlier output row moved", p.t, p.win);
                for hh in 0..p.h {
                    let l = |g: &Grads| g.1[(b * p.h + hh) * p.t..(b * p.h + hh) * p.t + cut].to_vec();
                    assert!(bits(&l(&base), &l(&moved)), "{kind}: an earlier lse moved");
                }
                let late = &moved.3[(b * p.t + cut) * ld..(b * p.t + p.t) * ld];
                assert!(late.iter().all(|x| *x == 0.0), "{kind} T {} win {}: gradient reached rows after the cut", p.t, p.win);
            }
            println!("{kind} T {} win {} heads {}/{}: no look-ahead", p.t, p.win, p.h, p.kv);
        }
    }
}
