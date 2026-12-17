//! The 16-bit modes of the batched step against its F32 mode: conversions,
//! gradients at initialisation and after training, loss scaling, overflow.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_precision -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::ffi::c_void;

use iara_brasa::batched::{BatchInput, StepCtl, StressArgs};
use iara_brasa::gemm_plan::GemmPlan;
use iara_brasa::precision::Precision;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;

/// The test corpus: any UTF-8 text of 5 MB or more, named by `IARA_TEST_TEXT`.
fn corpus_path() -> String { std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more") }
const T: usize = 1024;

fn ctx() -> GpuContext {
    GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu")
}

fn corpus(windows: usize, gpu: &mut GpuContext) -> GpuPtr {
    let data = std::fs::read(corpus_path()).expect("corpus");
    let dev = gpu.alloc_bytes(windows * (T + 1)).unwrap();
    unsafe { gpu.copy_h2d_bytes(&data[..windows * (T + 1)], dev).unwrap(); }
    dev
}

fn io(dev: GpuPtr, b: usize) -> BatchInput {
    BatchInput { input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: T + 1, batch: b, seq_len: T }
}

fn model(seed: u64, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = BrasaModel::new(BrasaConfig::medium());
    m.init_weights(seed, gpu);
    m.init_rope_cache(10000.0, gpu);
    m.init_adam(gpu);
    m
}

/// The same part counts for every product, so that bf16 stays usable on RDNA2.
fn plan(m: &BrasaModel, p: Precision, n: usize) -> GemmPlan {
    let key = if p == Precision::F32 { iara_kernels::GPU_ARCH.to_string() } else { format!("{}/{}", iara_kernels::GPU_ARCH, p.name()) };
    let text: String = m.gemm_shapes().iter().map(|s| format!("{key} {n} {} {} 2 4 16\n", s.0, s.1)).collect();
    GemmPlan::parse(&text).unwrap()
}

fn step(m: &mut BrasaModel, dev: GpuPtr, b: usize, sample0: usize, lr: f32, update: bool, gpu: &mut GpuContext) {
    m.begin_window(&[StepCtl { lr, clip: 1.0, warmup: false, sample0 }], None, None, gpu);
    m.forward_batch(&io(dev, b), &StressArgs::OFF, gpu);
    m.backward_batch(false, gpu);
    if update { m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.01, gpu); }
}

fn grads(m: &BrasaModel, scale: f32) -> Vec<(String, Vec<f32>)> {
    m.params().iter().map(|p| {
        (p.name().to_string(), p.grad().to_host_f32().unwrap().iter().map(|g| g / scale).collect())
    }).collect()
}

fn state(m: &BrasaModel) -> Vec<Vec<f32>> {
    m.params().iter().flat_map(|p| [p.weight(), p.m(), p.v()].map(|t| t.to_host_f32().unwrap())).collect()
}

/// (relative L2 error, cosine)
fn agree<'a>(a: impl Iterator<Item = &'a f32>, b: impl Iterator<Item = &'a f32>) -> (f64, f64) {
    let (mut d, mut aa, mut bb, mut ab) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        d += (x - y).powi(2);
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    ((d / bb).sqrt(), ab / (aa * bb).sqrt())
}

/// Gradients of `m` in mode `p` against its F32 gradients. Returns the error over all parameters.
#[allow(clippy::too_many_arguments)]
fn compare(tag: &str, m: &mut BrasaModel, reference: &[(String, Vec<f32>)], p: Precision, dev: GpuPtr, b: usize,
           planned: bool, scale: Option<f32>, gpu: &mut GpuContext) -> f64 {
    m.precision = p;
    m.gemm_plan = if planned { plan(m, p, b * T) } else { GemmPlan::default() };
    m.ensure_batch(b, T, 1, gpu);
    if let Some(s) = scale { m.set_loss_scale(s); }
    let s = m.loss_scale_state()[0];
    step(m, dev, b, 0, 0.0, false, gpu);
    let g = grads(m, s);
    let (e, cos) = agree(g.iter().flat_map(|x| &x.1), reference.iter().flat_map(|x| &x.1));
    let mut each: Vec<(f64, &str)> = g.iter().zip(reference).map(|(x, y)| (agree(x.1.iter(), y.1.iter()).0, x.0.as_str())).collect();
    each.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("{tag} {:<4} B={b} planned={planned} scale=2^{:<3}: gradient rel L2 error {e:.2e}, 1-cos {:.1e} | median parameter {:.1e} | worst {}",
        p.name(), s.log2(), 1.0 - cos, each[each.len() / 2].0,
        each[..3].iter().map(|w| format!("{} {:.1e}", w.1, w.0)).collect::<Vec<_>>().join(", "));
    e
}

fn f32_grads(m: &mut BrasaModel, dev: GpuPtr, b: usize, gpu: &mut GpuContext) -> Vec<(String, Vec<f32>)> {
    m.precision = Precision::F32;
    m.gemm_plan = plan(m, Precision::F32, b * T);
    m.ensure_batch(b, T, 1, gpu);
    step(m, dev, b, 0, 0.0, false, gpu);
    grads(m, 1.0)
}

/// Every 16-bit pattern survives widen -> narrow; rounding is to nearest even.
#[test]
fn conversions_are_exact_and_round_to_even() {
    let mut gpu = ctx();
    let (a, f, b) = (gpu.alloc_bytes(1 << 17).unwrap(), gpu.alloc_f32(1 << 16).unwrap(), gpu.alloc_bytes(1 << 17).unwrap());
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let cases: [(&'static str, &'static str, u16, f32, u16); 2] = [
        ("bb_widen_f16", "bb_narrow_f16", 0x7C00, 1.0 + 1.5 / 1024.0, 0x3C02),
        ("bb_widen_bf16", "bb_narrow_bf16", 0x7F80, 1.0 + 1.5 / 128.0, 0x3F82),
    ];
    for (widen, narrow, inf, tie, even) in cases {
        let mut run = |k: &'static str, x: GpuPtr, y: GpuPtr| {
            let mut a = Args::new().ptr(x.0).ptr(y.0).dim(1usize << 16);
            unsafe { gpu.launch_module_kernel("brasa_batch", k, 64, 256, 0, &mut a).unwrap(); }
        };
        let bytes = |v: &[u16]| v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>();
        let gpu2 = ctx();
        unsafe { gpu2.copy_h2d_bytes(&bytes(&all), a).unwrap(); }
        run(widen, a, f);
        run(narrow, f, b);
        let mut out = vec![0f32; 1 << 15];
        unsafe { gpu2.copy_d2h(b, &mut out).unwrap(); }
        let got: Vec<u16> = out.iter().flat_map(|x| [x.to_bits() as u16, (x.to_bits() >> 16) as u16]).collect();
        for (w, g) in all.iter().zip(&got) {
            let nan = |h: u16| h & 0x7FFF > inf;
            assert!(w == g || (nan(*w) && nan(*g)), "{narrow}: {w:#06x} became {g:#06x}");
        }
        unsafe { gpu2.copy_h2d(&[tie, -tie, 1e30, f32::NAN], f).unwrap(); }
        run(narrow, f, b);
        unsafe { gpu2.copy_d2h(b, &mut out[..2]).unwrap(); }
        let w: Vec<u16> = out[..2].iter().flat_map(|x| [x.to_bits() as u16, (x.to_bits() >> 16) as u16]).collect();
        assert_eq!((w[0], w[1]), (even, even | 0x8000), "{narrow} ties");
        assert!(w[3] & 0x7FFF > inf, "{narrow}: NaN became {:#06x}", w[3]);
        if inf == 0x7C00 { assert_eq!(w[2], inf, "fp16 overflow must give infinity"); }
    }
}

#[test]
fn gradients_agree_with_f32_at_initialisation_and_after_training() {
    let mut gpu = ctx();
    let b = 8;
    let steps: usize = std::env::var("BRASA_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    let dev = corpus((steps + 1) * b, &mut gpu);
    let mut m = model(1, &mut gpu);
    for (tag, train) in [("init   ", 0), ("trained", steps)] {
        m.precision = Precision::F32;
        m.gemm_plan = GemmPlan::built_in();
        m.ensure_batch(b, T, 1, &mut gpu);
        for k in 0..train {
            step(&mut m, dev, b, k * b + b, 3e-4 * ((k + 1) as f32 / 30.0).min(1.0), true, &mut gpu);
        }
        let r = f32_grads(&mut m, dev, b, &mut gpu);
        for (p, planned, scale, tol) in [
            (Precision::Fp16, true, None, 2e-2), (Precision::Fp16, false, None, 2e-2),
            (Precision::Fp16, true, Some(1.0), 1.0), (Precision::Fp16, true, Some(256.0), 1.0),
            (Precision::Fp16, true, Some(4096.0), 2e-2), (Precision::Fp16, true, Some(1048576.0), 1.0),
            (Precision::Bf16, true, None, 6e-2),
        ] {
            let e = compare(tag, &mut m, &r, p, dev, b, planned, scale, &mut gpu);
            assert!(e < tol || scale.is_some_and(|s| s > 65536.0), "{tag} {}: {e:.2e}", p.name());
        }
        // Odd batch, outside and inside a plan; recomputed blocks.
        let r = f32_grads(&mut m, dev, 3, &mut gpu);
        for (p, planned, recompute) in [(Precision::Fp16, false, false), (Precision::Fp16, true, true), (Precision::Bf16, true, true)] {
            m.set_recompute_blocks(recompute);
            let e = compare(tag, &mut m, &r, p, dev, 3, planned, None, &mut gpu);
            m.set_recompute_blocks(false);
            assert!(e < 6e-2, "{tag} {} B=3: {e:.2e}", p.name());
        }
    }
}

/// bf16 attention on the matrix cores (CDNA3 builds) is as close to the F32 gradients
/// as the F32 attention between bf16 products, for both head widths, stored and recomputed.
#[test]
fn matrix_core_attention_is_as_accurate_as_f32_attention() {
    let mut gpu = ctx();
    let b = 4;
    let dev = corpus(b, &mut gpu);
    for (heads, kv) in [(8, 4), (4, 2), (8, 8)] {
        let mut m = BrasaModel::new(BrasaConfig { n_heads: heads, n_kv_heads: kv, ..BrasaConfig::medium() });
        m.init_weights(3, &mut gpu);
        m.init_rope_cache(10000.0, &mut gpu);
        m.init_adam(&mut gpu);
        let r = f32_grads(&mut m, dev, b, &mut gpu);
        for recompute in [false, true] {
            m.set_recompute_blocks(recompute);
            let mut e = [0.0; 2];
            for cores in [false, true] {
                m.matrix_cores = cores;
                e[cores as usize] = compare(if cores { "mfma" } else { "f32 " }, &mut m, &r, Precision::Bf16, dev, b, true, None, &mut gpu);
            }
            assert!(e[1] < 1.5 * e[0] + 1e-3, "heads {heads}/{kv}: {:.2e} against {:.2e}", e[1], e[0]);
        }
        m.set_recompute_blocks(false);
    }
}

/// An overflowing step must leave weights, moments and the Adam counter alone
/// and halve the scale: skipped step + good step == good step, bit for bit.
#[test]
fn overflow_skips_the_step_and_halves_the_scale() {
    let mut gpu = ctx();
    let (b, dev) = (4, corpus(8, &mut gpu));
    let run = |overflow_first: bool, gpu: &mut GpuContext| {
        let mut m = model(3, gpu);
        m.precision = Precision::Fp16;
        m.gemm_plan = plan(&m, Precision::Fp16, b * T);
        m.ensure_batch(b, T, 1, gpu);
        let before = state(&m);
        if overflow_first {
            let huge = (2.0f32).powi(40);
            m.set_loss_scale(huge);
            step(&mut m, dev, b, 4, 1e-3, true, gpu);
            assert!(state(&m) == before, "a skipped step changed the model");
            let ls = m.loss_scale_state();
            assert_eq!(ls, [huge / 2.0, 2.0 / huge, 0.0, 1.0]);
            let mut rec = [0f32; 16];
            m.read_window(&mut rec, gpu);
            assert!(rec[0].is_finite() && !rec[12].is_finite() && rec[13] == huge && rec[14] == 1.0, "{rec:?}");
        }
        m.set_loss_scale(65536.0);
        step(&mut m, dev, b, 0, 1e-3, true, gpu);
        step(&mut m, dev, b, 4, 1e-3, true, gpu);
        assert_eq!(m.loss_scale_state(), [65536.0, 1.0 / 65536.0, 2.0, 0.0]);
        let after = state(&m);
        assert!(after != before);
        after
    };
    assert!(run(false, &mut gpu) == run(true, &mut gpu), "a skipped step left a trace");
}

// ── Liquid blocks and byte-addressed tables ─────────────────────────

fn combined(seed: u64, trust: iara_brasa::memory::Trust, gpu: &mut GpuContext) -> BrasaModel {
    use iara_brasa::{KeyKind, MemoryConfig};
    let cfg = BrasaConfig { liquid_layers: 0b1010_1010, ..BrasaConfig::medium() };
    let mem = MemoryConfig { keys: KeyKind::Words, trust, trust_k: 8.0, slots_log2: Some(20), table_lr_mult: 7.5, gate_init: 1.0, ..Default::default() };
    let mut m = BrasaModel::with_memory(cfg, mem);
    m.init_weights(seed, gpu);
    m.init_rope_cache(10000.0, gpu);
    m.init_adam(gpu);
    m
}

/// Gradients of every parameter and of the tables with 16-bit products against
/// F32, at initialisation and after training; the loss scale must not reach the tables.
#[test]
fn liquid_and_table_gradients_agree_with_f32() {
    let mut gpu = ctx();
    let (b, steps) = (2usize, 60usize);
    let dev = corpus((steps + 1) * b, &mut gpu);
    // Full trust: evidence counts grow with every pass, so two passes would differ by design.
    let mut m = combined(1, iara_brasa::memory::Trust::Full, &mut gpu);
    let tables = |m: &BrasaModel| m.memory.as_ref().unwrap().debug_table_grad();
    // A learning rate of 0 clears the table gradient and moves no weight.
    let clear = |m: &mut BrasaModel, gpu: &mut GpuContext| m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.0, gpu);
    for (tag, train) in [("init   ", 0), ("trained", steps)] {
        m.precision = Precision::F32;
        m.gemm_plan = GemmPlan::default();
        m.ensure_batch(b, T, 1, &mut gpu);
        for k in 0..train {
            step(&mut m, dev, b, k * b + b, 3e-4 * ((k + 1) as f32 / 30.0).min(1.0), true, &mut gpu);
        }
        let r = f32_grads(&mut m, dev, b, &mut gpu);
        let t = tables(&m);
        clear(&mut m, &mut gpu);
        for (p, planned, recompute, tol) in [(Precision::Fp16, true, false, 2e-2), (Precision::Fp16, false, true, 2e-2), (Precision::Bf16, true, false, 6e-2)] {
            m.set_recompute_blocks(recompute);
            let e = compare(tag, &mut m, &r, p, dev, b, planned, None, &mut gpu);
            let et = agree(tables(&m).iter(), t.iter()).0;
            clear(&mut m, &mut gpu);
            m.set_recompute_blocks(false);
            println!("{tag} {:<4} tables: gradient rel L2 error {et:.2e}", p.name());
            assert!(e < tol && et < tol, "{tag} {}: {e:.2e}, tables {et:.2e}", p.name());
        }
    }
}

/// A step whose products overflow changes neither the tables nor the weights.
#[test]
fn overflow_leaves_the_tables_alone() {
    let mut gpu = ctx();
    let b = 2;
    let dev = corpus(3 * b, &mut gpu);
    let mut m = combined(3, iara_brasa::memory::Trust::Evidence, &mut gpu);
    m.precision = Precision::Fp16;
    m.gemm_plan = plan(&m, Precision::Fp16, b * T);
    m.ensure_batch(b, T, 1, &mut gpu);
    step(&mut m, dev, b, 0, 1e-3, true, &mut gpu);
    step(&mut m, dev, b, b, 1e-3, true, &mut gpu);
    let table = |m: &BrasaModel| m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.to_host_f32().unwrap();
    let (w, t) = (state(&m), table(&m));
    assert!(t.iter().any(|x| *x != 0.0), "the tables did not train");
    m.set_loss_scale((2.0f32).powi(40));
    step(&mut m, dev, b, 0, 1e-3, true, &mut gpu);
    assert!(state(&m) == w && table(&m) == t, "a skipped step changed the model");
    assert!(m.memory.as_ref().unwrap().debug_table_grad().iter().all(|g| *g == 0.0), "a skipped step left a table gradient");
}
