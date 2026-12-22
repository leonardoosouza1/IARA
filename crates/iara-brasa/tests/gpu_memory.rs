//! Byte-addressed memories: addresses never look ahead, gradients match
//! finite differences, untouched table rows stay bit-identical, counts and
//! their probabilities match a host computation.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_memory -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::collections::HashMap;
use std::ffi::c_void;

use iara_brasa::batched::{BatchInput, StepCtl, StressArgs};
use iara_brasa::memory::{KEYS, LOG2_ROWS, ORDERS, ROW_DIM};
use iara_brasa::model::SimpleRng;
use iara_brasa::{BrasaConfig, BrasaModel, KeyKind, MemoryConfig};
use iara_hip::dispatch::{GpuContext, GpuPtr};

/// The test corpus: any UTF-8 text of 5 MB or more, named by `IARA_TEST_TEXT`.
fn corpus_path() -> String { std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more") }

fn ctx() -> GpuContext {
    GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu")
}

fn cfg(t: usize) -> BrasaConfig {
    BrasaConfig {
        d_model: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64, max_seq_len: t,
        conv_kernels: vec![3, 5, 7], norm_eps: 1e-6, byte_embed_dim: 8,
        liquid_layers: 0, liquid_frozen: false, liquid_gate_random: false, ..BrasaConfig::tiny()
    }
}

fn mem(keys: KeyKind, counts: bool) -> MemoryConfig {
    MemoryConfig { keys, counts, table_lr_mult: 10.0, gate_init: 0.7, alpha_init: 0.3, ..Default::default() }
}

fn model(t: usize, m: MemoryConfig, gpu: &mut GpuContext) -> BrasaModel {
    model_on(cfg(t), m, gpu)
}

fn model_on(c: BrasaConfig, m: MemoryConfig, gpu: &mut GpuContext) -> BrasaModel {
    let mut x = BrasaModel::with_memory(c, m);
    x.init_weights(7, gpu);
    x.init_rope_cache(10000.0, gpu);
    x.init_adam(gpu);
    x
}

fn upload(bytes: &[u8], gpu: &mut GpuContext) -> GpuPtr {
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    unsafe { gpu.copy_h2d_bytes(bytes, dev).unwrap(); }
    dev
}

/// Windows of `t + 1` bytes back to back.
fn io(dev: GpuPtr, b: usize, t: usize) -> BatchInput {
    BatchInput { input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: t + 1, batch: b, seq_len: t }
}

fn rows(m: &mut BrasaModel, bytes: &[u8], b: usize, t: usize, gpu: &mut GpuContext) -> Vec<i32> {
    let dev = upload(bytes, gpu);
    m.ensure_batch(b, t, 1, gpu);
    m.memory.as_ref().unwrap().debug_rows(&io(dev, b, t), gpu)
}

#[test]
fn addresses_never_look_ahead() {
    let mut gpu = ctx();
    let (b, t) = (2, 256);
    let data = std::fs::read(corpus_path()).unwrap()[..b * (t + 1)].to_vec();
    for kind in [KeyKind::Pins, KeyKind::Ngram, KeyKind::Words, KeyKind::Board, KeyKind::Mix24, KeyKind::Mix4] {
        let mut m = model(t, mem(kind, false), &mut gpu);
        let base = rows(&mut m, &data, b, t, &mut gpu);
        let mut moved = 0;
        for cut in [0usize, 1, 7, 100, 200, 254] {
            // Change every byte after position `cut` of both windows.
            let mut d = data.clone();
            for w in 0..b { for x in &mut d[w * (t + 1) + cut + 1..(w + 1) * (t + 1)] { *x = x.wrapping_add(13); } }
            let r = rows(&mut m, &d, b, t, &mut gpu);
            for w in 0..b {
                let o = w * t * KEYS;
                assert_eq!(r[o..o + (cut + 1) * KEYS], base[o..o + (cut + 1) * KEYS], "{kind:?}: an address depends on a later byte (cut {cut})");
                moved += (o + (cut + 1) * KEYS..o + t * KEYS).filter(|&i| r[i] != base[i]).count();
            }
        }
        assert!(moved > 1000, "{kind:?}: the test changed nothing ({moved})");
        assert!(base.iter().all(|&r| r >= 0 && r < 1 << LOG2_ROWS));
    }
}

#[test]
fn pin_addresses_mean_what_they_say() {
    let mut gpu = ctx();
    let at = |text: &str, gpu: &mut GpuContext| {
        let t = text.len();
        let mut m = model(t, mem(KeyKind::Pins, false), gpu);
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(b'?');
        rows(&mut m, &bytes, 1, t, gpu)[(t - 1) * KEYS..].to_vec()
    };
    let a = at("um dois foo bar. ca", &mut gpu);
    let b = at("um dois foo quxes. ca", &mut gpu); // other previous word, same pins and letters
    let c = at("um dois foo bar, ca", &mut gpu);   // other pin
    let d = at("um dois foo bar. co", &mut gpu);   // other letters
    let e = at("um; dois foo bar. ca", &mut gpu);  // a pin further back, same previous word
    assert_eq!(a[0], b[0], "the text between the pins must collapse");
    assert!(a[1] != b[1] && a[2] != b[2]);
    assert!((0..3).all(|k| a[k] != c[k]) && (0..3).all(|k| a[k] != d[k]));
    assert!(a[0] == e[0] && a[1] == e[1] && a[2] != e[2], "only the widest key sees eight pins");
}

#[test]
fn wrong_address_control_is_the_next_window() {
    let mut gpu = ctx();
    let (b, t) = (3, 64);
    let data = std::fs::read(corpus_path()).unwrap()[..b * (t + 1)].to_vec();
    let mut m = model(t, mem(KeyKind::Pins, false), &mut gpu);
    let right = rows(&mut m, &data, b, t, &mut gpu);
    let mut m = model(t, MemoryConfig { keys_wrong: true, ..mem(KeyKind::Pins, false) }, &mut gpu);
    let wrong = rows(&mut m, &data, b, t, &mut gpu);
    let n = t * KEYS;
    for w in 0..b { assert_eq!(wrong[w * n..(w + 1) * n], right[(w + 1) % b * n..((w + 1) % b + 1) * n]); }
}

fn poke(p: *mut u8, i: usize, v: f32, gpu: &mut GpuContext) {
    unsafe { gpu.copy_h2d(&[v], GpuPtr((p as usize + i * 4) as *mut c_void)).unwrap(); }
}

#[test]
fn gradcheck_memory_parameters() {
    gradcheck_memory(0);
}

/// The same check with liquid blocks under the tables (both features on).
#[test]
fn gradcheck_memory_with_liquid_blocks() {
    gradcheck_memory(0b10);
    gradcheck_memory(0b11);
    let mut gpu = ctx();
    let (b, t) = (3, 24);
    let data = std::fs::read(corpus_path()).unwrap();
    let dev = upload(&data[..b * (t + 1)], &mut gpu);
    let c = BrasaConfig { liquid_layers: 0b10, ..cfg(t) };
    let mut m = model_on(c, MemoryConfig { keys_seen: true, ..mem(KeyKind::Words, false) }, &mut gpu);
    // Two steps: addresses of the first batch are met in the second, which then trains the tables.
    m.ensure_batch(b, t, 2, &mut gpu);
    m.begin_window(&[StepCtl { lr: 1e-3, ..Default::default() }; 2], None, None, &mut gpu);
    for _ in 0..2 {
        m.forward_batch(&io(dev, b, t), &StressArgs::OFF, &mut gpu);
        m.backward_batch(false, &mut gpu);
        m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.0, &mut gpu);
    }
    let moved = m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.to_host_f32().unwrap().iter().filter(|x| **x != 0.0).count();
    assert!(moved > 0, "met addresses do not train under liquid blocks");
}

fn gradcheck_memory(liquid_layers: u64) {
    let (b, t) = (3, 24);
    let mut gpu = ctx();
    let data = std::fs::read(corpus_path()).unwrap();
    let dev = upload(&data[..b * (t + 1)], &mut gpu);
    let io = io(dev, b, t);
    for (kind, counts, wrong, recompute) in [(KeyKind::Pins, false, false, false), (KeyKind::Pins, true, false, true),
                                             (KeyKind::Ngram, false, false, false),
                                             (KeyKind::Ngram, true, true, false)] {
        let cfg = BrasaConfig { liquid_layers, ..cfg(t) };
        let mut m = model_on(cfg, MemoryConfig { keys_wrong: wrong, counts_wrong: wrong, count_met: wrong, count_features: counts, ..mem(kind, counts) }, &mut gpu);
        m.set_recompute_blocks(recompute);
        let mut rng = SimpleRng::new(99);
        let mut unit = || (rng.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        // Tables start at zero in training; random values exercise every path.
        let n_tab = (KEYS << LOG2_ROWS) * ROW_DIM;
        let w_tab: Vec<f32> = (0..n_tab).map(|_| 0.5 * unit()).collect();
        let tab_ptr = m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.ptr();
        unsafe { gpu.copy_h2d(&w_tab, GpuPtr(tab_ptr as *mut c_void)).unwrap(); }
        if counts {
            let w: Vec<f32> = (0..32).map(|_| 0.1 * unit()).collect();
            let p = m.memory.as_ref().unwrap().counts.as_ref().unwrap().alpha_w.weight().ptr();
            unsafe { gpu.copy_h2d(&w, GpuPtr(p as *mut c_void)).unwrap(); }
            let train = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("iara_gpu_memory_counts.bin");
            std::fs::write(&train, &data[..200 * (t + 1)]).unwrap();
            m.build_counts(&train, b, &mut gpu).unwrap();
            std::fs::remove_file(&train).unwrap();
        }
        m.ensure_batch(b, t, 1, &mut gpu);
        m.begin_window(&[StepCtl::default()], None, None, &mut gpu);
        m.forward_batch(&io, &StressArgs::OFF, &mut gpu);
        m.backward_batch(false, &mut gpu);
        let g_tab = m.memory.as_ref().unwrap().debug_table_grad();
        let mut groups: Vec<(String, *mut u8, Vec<f32>, Vec<f32>)> = m.params().iter()
            .map(|p| (p.name().to_string(), p.weight().ptr(), p.weight().to_host_f32().unwrap(), p.grad().to_host_f32().unwrap())).collect();
        groups.push(("table".into(), tab_ptr, w_tab.clone(), g_tab));
        println!("{kind:?} counts={counts} wrong={wrong} recompute={recompute}");
        let mut bad = Vec::new();
        for (name, ptr, w, g) in &groups {
            // The loss is an f32: the error of the small attention gradients grows as 1 / eps (rounding), so the step is
            // large. The coefficient multiplies log-probabilities down to -20: there curvature needs a small step.
            let eps = if name.contains("alpha") { 5e-3f32 } else { 1e-1 };
            let n = w.len();
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&x, &y| g[y].abs().partial_cmp(&g[x].abs()).unwrap());
            let mut coords: Vec<usize> = idx.iter().take(16.min(n)).copied().collect();
            let mut rng = SimpleRng::new(5);
            coords.extend((0..16.min(n)).map(|_| (rng.next_u64() % n as u64) as usize));
            coords.sort_unstable();
            coords.dedup();
            let (mut num, mut sf, mut sa) = (0.0f64, 0.0f64, 0.0f64);
            for &i in &coords {
                let mut at = |v: f32, gpu: &mut GpuContext| {
                    poke(*ptr, i, v, gpu);
                    m.eval_batches(io.input, io.target, t + 1, t, b, b, gpu) as f64
                };
                let fd = (at(w[i] + eps, &mut gpu) - at(w[i] - eps, &mut gpu)) / (2.0 * eps as f64);
                poke(*ptr, i, w[i], &mut gpu);
                num += (fd - g[i] as f64).powi(2);
                sf += fd * fd;
                sa += (g[i] as f64).powi(2);
            }
            let r = num.sqrt() / sf.max(sa).sqrt().max(1e-12);
            if name.contains("mem") || name == "table" || r > 1e-2 {
                println!("  {name:<22} {:>3} |analytic| {:.4e} |fd| {:.4e} relL2 {r:.2e}", coords.len(), sa.sqrt(), sf.sqrt());
            }
            if sf.sqrt() >= 1e-7 && (sa == 0.0 || r > 3e-2) { bad.push(format!("{name} {r:.2e}")); }
            if (name.contains("mem") || name == "table") && sa == 0.0 { bad.push(format!("{name}: no gradient")); }
        }
        assert!(bad.is_empty(), "gradient check failed: {bad:?}");
    }
}

#[test]
fn only_touched_rows_move() {
    let (b, t) = (2, 24);
    let mut gpu = ctx();
    let data = std::fs::read(corpus_path()).unwrap();
    let mut m = model(t, mem(KeyKind::Pins, false), &mut gpu);
    m.ensure_batch(b, t, 1, &mut gpu);
    let n_rows = KEYS << LOG2_ROWS;
    let w0: Vec<f32> = (0..n_rows * ROW_DIM).map(|i| (i % 97) as f32 * 0.01 - 0.4).collect();
    let p = m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.ptr();
    unsafe { gpu.copy_h2d(&w0, GpuPtr(p as *mut c_void)).unwrap(); }
    let mut before = w0;
    for step in 0..3 {
        let dev = upload(&data[step * 2000..step * 2000 + b * (t + 1)], &mut gpu);
        let io = io(dev, b, t);
        let r = m.memory.as_ref().unwrap().debug_rows(&io, &mut gpu);
        let hit: std::collections::HashSet<usize> = r.iter().enumerate().map(|(i, &x)| ((i % KEYS) << LOG2_ROWS) + x as usize).collect();
        m.begin_window(&[StepCtl { lr: 1e-3, clip: 1.0, ..Default::default() }], None, None, &mut gpu);
        m.forward_batch(&io, &StressArgs::OFF, &mut gpu);
        m.backward_batch(false, &mut gpu);
        m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.1, &mut gpu);
        let after = m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.to_host_f32().unwrap();
        let mut largest = 0.0f32;
        for row in 0..n_rows {
            let (x, y) = (&before[row * ROW_DIM..(row + 1) * ROW_DIM], &after[row * ROW_DIM..(row + 1) * ROW_DIM]);
            let same = x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits());
            assert_eq!(same, !hit.contains(&row), "step {step} row {row}");
            for (a, b) in x.iter().zip(y) { largest = largest.max((a - b).abs()); }
        }
        // Per-row bias correction: the first Adam step of a row is one learning rate (1e-3 * 10).
        assert!((0.009..0.0321).contains(&largest), "step {step}: largest move {largest}");
        assert!(m.memory.as_ref().unwrap().debug_table_grad().iter().all(|g| *g == 0.0));
        println!("step {step}: {} rows touched, largest move {largest:.5}", hit.len());
        before = after;
    }
}

#[test]
fn counts_match_the_host() {
    counts_against_host(false);
    counts_against_host(true);
}

fn counts_against_host(met: bool) {
    let (b, t) = (4, 256);
    let mut gpu = ctx();
    let mut data = std::fs::read(corpus_path()).unwrap()[..12 * b * (t + 1)].to_vec();
    // Long runs of one byte push a cell over 2^15 and force halvings.
    let runs = vec![b'a'; 60 * b * (t + 1)];
    data.extend_from_slice(&runs);
    let mut m = model(t, MemoryConfig { count_met: met, count_features: met, ..mem(KeyKind::Off, true) }, &mut gpu);
    m.ensure_batch(b, t, 1, &mut gpu);
    let mut host: Vec<HashMap<i32, Vec<u32>>> = vec![HashMap::new(); ORDERS];
    let mut known = vec![std::collections::HashSet::new(); ORDERS];
    let (n, mut halvings, mut checked) = (b * t, 0, 0);
    for (step, win) in data.chunks_exact(b * (t + 1)).enumerate() {
        let dev = upload(win, &mut gpu);
        m.begin_window(&[StepCtl::default()], None, None, &mut gpu);
        m.forward_batch(&io(dev, b, t), &StressArgs::OFF, &mut gpu);
        let mm = m.memory.as_ref().unwrap();
        let (ids, logp) = (mm.debug_contexts(n, &mut gpu), mm.debug_logp(n, &mut gpu));
        let (tags, feat) = mm.debug_count_features(n);
        // Recency feature: mean log-probability given to the last 32 input bytes, / 8.
        for i in (0..n).step_by(37).filter(|_| met) {
            let (w, at) = (&win[(i / t) * (t + 1)..], i % t);
            let want: f64 = (0..32).filter(|j| at >= j + 1).map(|j| logp[(i - j - 1) * 256 + w[at - j] as usize] as f64).sum::<f64>() / 256.0;
            assert!((feat[i * 4] as f64 - want).abs() < 1e-4, "recency at {i}: {} vs {want}", feat[i * 4]);
        }
        for i in 0..n {
            // Probabilities use the counts from before this batch: no look-ahead.
            if i % 61 == 0 || step == 0 {
                let mut p = vec![1.0f64 / 256.0; 256];
                for k in 0..ORDERS {
                    let Some(row) = host[k].get(&ids[i * ORDERS + k]) else { continue };
                    if met && !known[k].contains(&(ids[i * ORDERS + k], tags[i * ORDERS + k])) { continue; }
                    let (tot, dis) = (row.iter().sum::<u32>() as f64, row.iter().filter(|c| **c > 0).count() as f64);
                    for c in 0..256 { p[c] = (row[c] as f64 + dis * p[c]) / (tot + dis); }
                }
                for c in 0..256 {
                    let (got, want) = (logp[i * 256 + c] as f64, p[c].ln());
                    assert!((got - want).abs() < 1e-4, "step {step} position {i} byte {c}: {got} vs {want}; host rows {:?}; device rows {:?}",
                        (0..ORDERS).map(|k| host[k].get(&ids[i * ORDERS + k]).map(|r| r[97])).collect::<Vec<_>>(),
                        (0..ORDERS).map(|k| mm.debug_counts(k)[ids[i * ORDERS + k] as usize * 256 + 97]).collect::<Vec<_>>());
                }
                let s: f64 = logp[i * 256..(i + 1) * 256].iter().map(|x| (*x as f64).exp()).sum();
                assert!((s - 1.0).abs() < 1e-5);
                checked += 1;
            }
        }
        for i in 0..n {
            let target = win[(i / t) * (t + 1) + i % t + 1] as usize;
            for k in 0..ORDERS {
                let id = ids[i * ORDERS + k];
                assert_eq!(id < 0, i % t + 1 < [3, 4, 6][k]);
                if id >= 0 { known[k].insert((id, tags[i * ORDERS + k])); }
                if id >= 0 { host[k].entry(id).or_insert_with(|| vec![0; 256])[target] += 1; }
            }
        }
        for h in &mut host { for row in h.values_mut() {
            if row.iter().any(|&c| c >= 32768) { halvings += 1; row.iter_mut().for_each(|c| *c /= 2); }
        } }
    }
    for k in 0..ORDERS {
        let dev = m.memory.as_ref().unwrap().debug_counts(k);
        let mut nonzero = 0;
        for (id, row) in &host[k] {
            for c in 0..256 { assert_eq!(dev[*id as usize * 256 + c] as u32, row[c], "order {k} row {id} byte {c}"); nonzero += (row[c] > 0) as usize; }
        }
        assert_eq!(dev.iter().filter(|c| **c > 0).count(), nonzero, "order {k}: counts outside the host table");
    }
    assert!(halvings >= ORDERS, "no halving exercised");
    println!("{checked} distributions checked, {halvings} halvings");
}

/// A batch of more than 2^15 rows adds its counts in groups of whole windows:
/// the same counts as the same groups sent as batches of their own. One byte
/// repeated over 20 windows of 4,096 would carry past 2^16 in a single add.
#[test]
fn large_batches_add_counts_in_groups() {
    let (b, t) = (20, 4096);
    let mut gpu = ctx();
    let data = vec![b'a'; b * (t + 1)];
    let dev = upload(&data, &mut gpu);
    let counts = |m: &BrasaModel| (0..ORDERS).map(|k| m.memory.as_ref().unwrap().debug_counts(k)).collect::<Vec<_>>();
    let mut one = model(t, mem(KeyKind::Off, true), &mut gpu);
    one.ensure_batch(b, t, 1, &mut gpu);
    one.begin_window(&[StepCtl::default()], None, None, &mut gpu);
    one.forward_batch(&io(dev, b, t), &StressArgs::OFF, &mut gpu);
    let mut apart = model(t, mem(KeyKind::Off, true), &mut gpu);
    apart.ensure_batch(8, t, 3, &mut gpu);
    apart.begin_window(&[StepCtl::default(); 3], None, None, &mut gpu);
    for (first, n) in [(0, 8), (8, 8), (16, 4)] {
        let at = GpuPtr((dev.0 as usize + first * (t + 1)) as *mut c_void);
        apart.forward_batch(&io(at, n, t), &StressArgs::OFF, &mut gpu);
    }
    let (x, y) = (counts(&one), counts(&apart));
    // 8 x 4,094 = 32,752 per group: no halving, then 65,504 halved to 32,752, then 49,128 halved to 24,564.
    let top = x[0].iter().copied().max().unwrap();
    println!("largest order-3 cell {top}");
    assert_eq!(top, 24_564);
    for k in 0..ORDERS { assert!(x[k] == y[k], "order {k}: counts differ"); }
}

/// Checked rows: an address that does not own its row reads zeros and leaves
/// it alone; owners and votes follow the host simulation of the vote.
#[test]
fn checked_rows_answer_only_to_their_owner() {
    let (b, t) = (8, 512);
    let mut gpu = ctx();
    let data = std::fs::read(corpus_path()).unwrap();
    let mut m = model(t, MemoryConfig { keys_checked: true, ..mem(KeyKind::Pins, false) }, &mut gpu);
    m.ensure_batch(b, t, 1, &mut gpu);
    let n_rows = KEYS << LOG2_ROWS;
    let (mut owner, mut votes) = (vec![0u32; n_rows], vec![0i32; n_rows]);
    let (mut handed_over, mut refused) = (0, 0);
    let mut before = vec![0.0f32; n_rows * ROW_DIM];
    for step in 0..60 {
        let dev = upload(&data[step * b * (t + 1)..(step + 1) * b * (t + 1)], &mut gpu);
        let io = io(dev, b, t);
        let r = m.memory.as_ref().unwrap().debug_rows(&io, &mut gpu);
        m.begin_window(&[StepCtl { lr: 1e-3, clip: 1.0, ..Default::default() }], None, None, &mut gpu);
        m.forward_batch(&io, &StressArgs::OFF, &mut gpu);
        m.backward_batch(false, &mut gpu);
        m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.0, &mut gpu);
        let (tags, dev_owner, dev_votes) = m.memory.as_ref().unwrap().debug_owners(b * t);
        let (mut delta, mut rival, mut used) = (vec![0i32; n_rows], vec![0u32; n_rows], vec![false; n_rows]);
        for (i, &x) in r.iter().enumerate() {
            let row = ((i % KEYS) << LOG2_ROWS) + x as usize;
            assert!(tags[i] != 0);
            if owner[row] == tags[i] { delta[row] += 1; used[row] = true; } else { delta[row] -= 1; rival[row] = rival[row].max(tags[i]); refused += 1; }
        }
        let after = m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.to_host_f32().unwrap();
        for row in 0..n_rows {
            let c = votes[row] + delta[row];
            let lost = rival[row] != 0 && (c < 0 || owner[row] == 0);
            handed_over += (lost && owner[row] != 0) as usize;
            let (x, y) = (&before[row * ROW_DIM..(row + 1) * ROW_DIM], &after[row * ROW_DIM..(row + 1) * ROW_DIM]);
            if lost { assert!(y.iter().all(|v| *v == 0.0), "a new owner starts from zero"); }
            else { assert_eq!(x != y, used[row], "step {step} row {row}: only the owner's uses may change it"); }
            if lost { owner[row] = rival[row]; votes[row] = 1; } else { votes[row] = c; }
        }
        assert!(owner == dev_owner && votes == dev_votes, "step {step}: owners differ from the host vote");
        before = after;
    }
    assert!(handed_over > 100 && refused > 1000);
    println!("{handed_over} rows changed owner, {refused} lookups refused, {} rows owned", owner.iter().filter(|o| **o != 0).count());
}

/// `keys_seen`: the first batch reads nothing from the tables; afterwards only
/// addresses of earlier batches read and train their rows.
#[test]
fn unseen_addresses_read_nothing() {
    let (b, t) = (2, 64);
    let mut gpu = ctx();
    let data = std::fs::read(corpus_path()).unwrap();
    let mut m = model(t, MemoryConfig { keys_seen: true, ..mem(KeyKind::Pins, false) }, &mut gpu);
    let mut plain = model(t, MemoryConfig::default(), &mut gpu);
    m.ensure_batch(b, t, 1, &mut gpu);
    let n_tab = (KEYS << LOG2_ROWS) * ROW_DIM;
    let fill = vec![0.5f32; n_tab];
    let ptr = m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.ptr();
    unsafe { gpu.copy_h2d(&fill, GpuPtr(ptr as *mut c_void)).unwrap(); }
    let win = |k: usize| data[k * 5000..k * 5000 + b * (t + 1)].to_vec();
    let loss = |m: &mut BrasaModel, d: GpuPtr, gpu: &mut GpuContext| { let i = io(d, b, t); m.eval_batches(i.input, i.target, t + 1, t, b, b, gpu) };
    let (first, second) = (upload(&win(0), &mut gpu), upload(&win(1), &mut gpu));
    // Nothing met yet: the same loss as the model without tables (same initial weights).
    assert_eq!(loss(&mut m, first, &mut gpu).to_bits(), loss(&mut plain, first, &mut gpu).to_bits());
    let r1: std::collections::HashSet<(usize, u32, i32)> = addresses(&mut m, &io(first, b, t), &mut gpu).into_iter().collect();
    // One step with lr 0: the addresses of `first` are now met, no weight moved.
    m.begin_window(&[StepCtl { lr: 0.0, clip: 1.0, ..Default::default() }], None, None, &mut gpu);
    m.forward_batch(&io(first, b, t), &StressArgs::OFF, &mut gpu);
    m.backward_batch(false, &mut gpu);
    assert!(m.memory.as_ref().unwrap().debug_table_grad().iter().all(|g| *g == 0.0), "unmet addresses must not train rows");
    m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.0, &mut gpu);
    assert_ne!(loss(&mut m, first, &mut gpu).to_bits(), loss(&mut plain, first, &mut gpu).to_bits(), "met addresses answer");
    // The second batch trains exactly the rows of its addresses met in the first.
    let a2 = addresses(&mut m, &io(second, b, t), &mut gpu);
    let want: std::collections::HashSet<usize> = a2.iter().filter(|a| r1.contains(a)).map(|a| (a.0 << LOG2_ROWS) + a.2 as usize).collect();
    m.begin_window(&[StepCtl::default()], None, None, &mut gpu);
    m.forward_batch(&io(second, b, t), &StressArgs::OFF, &mut gpu);
    m.backward_batch(false, &mut gpu);
    let g = m.memory.as_ref().unwrap().debug_table_grad();
    let got: std::collections::HashSet<usize> = g.chunks_exact(ROW_DIM).enumerate().filter(|(_, r)| r.iter().any(|x| *x != 0.0)).map(|x| x.0).collect();
    assert_eq!(got, want);
    assert!(!want.is_empty() && want.len() < a2.len());
    println!("{} of {} addresses were met before", want.len(), a2.len());
}

fn addresses(m: &mut BrasaModel, io: &BatchInput, gpu: &mut GpuContext) -> Vec<(usize, u32, i32)> {
    let mm = m.memory.as_ref().unwrap();
    let rows = mm.debug_rows(io, gpu);
    let tags = mm.debug_tags(rows.len() / KEYS, gpu);
    rows.iter().zip(tags).enumerate().map(|(i, (r, t))| (i % KEYS, t, *r)).collect()
}

fn fill_tables(m: &BrasaModel, v: &[f32], gpu: &mut GpuContext) {
    let p = m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.ptr();
    unsafe { gpu.copy_h2d(v, GpuPtr(p as *mut c_void)).unwrap(); }
}

fn backward_only(m: &mut BrasaModel, io: &BatchInput, gpu: &mut GpuContext) {
    m.begin_window(&[StepCtl::default()], None, None, gpu);
    m.forward_batch(io, &StressArgs::OFF, gpu);
    m.backward_batch(false, gpu);
}

/// The recorded benefit is the first-order loss change of switching the rows
/// on, and a row is used exactly when it passes the Garimpo bar.
#[test]
fn garimpo_benefit_and_bar() {
    use iara_brasa::memory::Trust;
    let (b, t) = (3, 64);
    let mut gpu = ctx();
    let data = std::fs::read(corpus_path()).unwrap();
    let n_rows = KEYS << LOG2_ROWS;
    let mut rng = SimpleRng::new(3);
    let w: Vec<f32> = (0..n_rows * ROW_DIM).map(|_| (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect();
    let mut m = model(t, MemoryConfig { trust: Trust::GarimpoRows, ..mem(KeyKind::Pins, false) }, &mut gpu);
    let mut open = model(t, mem(KeyKind::Pins, false), &mut gpu);
    fill_tables(&m, &w, &mut gpu);
    let dev = upload(&data[..b * (t + 1)], &mut gpu);
    let one = io(dev, b, t);
    m.ensure_batch(b, t, 1, &mut gpu);
    backward_only(&mut m, &one, &mut gpu);
    let (conf, uses, gain, gain2) = m.memory.as_ref().unwrap().debug_trust(b * t);
    assert!(conf.iter().all(|c| *c == 0.0), "no evidence yet: nothing is used");
    assert_eq!(uses.iter().sum::<u32>() as usize, b * t * KEYS);
    assert!(gain2.iter().zip(&uses).all(|(q, n)| *q >= 0.0 && (*n > 0 || *q == 0.0)));
    // d loss / d (scale of the tables) at scale 0, by finite differences.
    let eps = 2e-2f32;
    let mut at = |s: f32, gpu: &mut GpuContext| {
        fill_tables(&open, &w.iter().map(|x| x * s).collect::<Vec<_>>(), gpu);
        open.eval_batches(one.input, one.target, t + 1, t, b, b, gpu) as f64
    };
    let fd = (at(eps, &mut gpu) - at(-eps, &mut gpu)) / (2.0 * eps as f64);
    let total: f64 = gain.iter().sum();
    println!("benefit {total:.5} nats, finite difference {:.5}", -fd * t as f64);
    assert!((total + fd * t as f64).abs() < 2e-2 * total.abs().max(0.1));
    // Repeat the batch without any update: the evidence grows, its mean does not move.
    for _ in 0..40 { backward_only(&mut m, &one, &mut gpu); }
    let r = m.memory.as_ref().unwrap().debug_rows(&one, &mut gpu);
    let before = m.memory.as_ref().unwrap().debug_trust(b * t);
    backward_only(&mut m, &one, &mut gpu);
    let conf = m.memory.as_ref().unwrap().debug_trust(b * t).0;
    let bar = 2.0 * ((1usize << LOG2_ROWS) as f64).ln();
    let (mut used, mut near) = (0, 0);
    for (i, &x) in r.iter().enumerate() {
        let s = ((i % KEYS) << LOG2_ROWS) + x as usize;
        let n = before.1[s] as f64;
        let (mean, sq) = (before.2[s] / n, before.3[s] / n);
        let (lhs, rhs) = (mean * mean * n, bar * (sq - mean * mean));
        if (lhs - rhs).abs() < 1e-6 * (lhs + rhs.abs()) + 1e-12 { near += 1; continue; }
        let pass = n >= 2.0 && mean > 0.0 && lhs > rhs;
        assert_eq!(conf[i], pass as u32 as f32, "position {i}: n {n} mean {mean:.3e} {lhs:.3e} vs {rhs:.3e}");
        used += pass as usize;
    }
    println!("{used} of {} lookups pass the bar, {near} too close to call", r.len());
    assert!(used > 0 && used < r.len());
    let _ = gain2;
}

/// Evidence scaling uses the number of earlier uses of the address; dropped
/// samples behave as if there were no tables; row decay shrinks touched rows.
#[test]
fn evidence_and_branch_dropout() {
    use iara_brasa::memory::Trust;
    let (b, t) = (2, 64);
    let mut gpu = ctx();
    let data = std::fs::read(corpus_path()).unwrap();
    let dev = upload(&data[..b * (t + 1)], &mut gpu);
    let one = io(dev, b, t);
    let w = vec![0.3f32; (KEYS << LOG2_ROWS) * ROW_DIM];
    let mut m = model(t, MemoryConfig { trust: Trust::Evidence, trust_k: 8.0, ..mem(KeyKind::Ngram, false) }, &mut gpu);
    m.ensure_batch(b, t, 1, &mut gpu);
    fill_tables(&m, &w, &mut gpu);
    let a = addresses(&mut m, &one, &mut gpu);
    let mut per: HashMap<(usize, u32, i32), usize> = HashMap::new();
    for x in &a { *per.entry(*x).or_default() += 1; }
    for rep in 0..3 {
        backward_only(&mut m, &one, &mut gpu);
        let conf = m.memory.as_ref().unwrap().debug_trust(b * t).0;
        for (x, c) in a.iter().zip(&conf) {
            let n = (per[x] * rep) as f32;
            assert!((c - n / (n + 8.0)).abs() < 1e-6, "{x:?}: {c} after {n} uses");
        }
    }
    let mut plain = model(t, MemoryConfig::default(), &mut gpu);
    let mut dropped = model(t, MemoryConfig { drop: 1.0, ..mem(KeyKind::Ngram, false) }, &mut gpu);
    for x in [&mut plain, &mut dropped] { x.ensure_batch(b, t, 1, &mut gpu); }
    fill_tables(&dropped, &w, &mut gpu);
    for x in [&mut plain, &mut dropped] { backward_only(x, &one, &mut gpu); }
    assert_eq!(plain.sample_losses(b), dropped.sample_losses(b), "a dropped sample reads nothing");
    assert!(dropped.memory.as_ref().unwrap().debug_table_grad().iter().all(|g| *g == 0.0));
    let l = |m: &mut BrasaModel, gpu: &mut GpuContext| m.eval_batches(one.input, one.target, t + 1, t, b, b, gpu);
    assert_ne!(l(&mut plain, &mut gpu), l(&mut dropped, &mut gpu), "no dropout outside training");
}

/// How full the evidence slots get: `cargo test ... evidence_slots_in_use -- --ignored --nocapture`.
/// Prints the share of used slots per table and the distinct addresses it implies.
#[test]
#[ignore = "reads the whole test corpus; meant for 50 MB"]
fn evidence_slots_in_use() {
    use iara_brasa::memory::Trust;
    let mut gpu = ctx();
    let t = 1024;
    let data = std::fs::read(corpus_path()).unwrap();
    let log2 = 25usize;
    let mut m = model(t, MemoryConfig { trust: Trust::Evidence, trust_k: 8.0, slots_log2: Some(log2), ..mem(KeyKind::Words, false) }, &mut gpu);
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("iara_evidence_part.bin");
    let part = data.len() / 8 / (t + 1) * (t + 1);
    for k in 0..8 {
        std::fs::write(&dir, &data[k * part..(k + 1) * part]).unwrap();
        m.build_seen(&dir, 8, &mut gpu).unwrap();
        if ![0, 1, 3, 7].contains(&k) { continue; }
        let uses = m.memory.as_ref().unwrap().debug_trust(1).1;
        let text: Vec<String> = uses.chunks_exact(1 << log2).map(|u| {
            let used = u.iter().filter(|n| **n > 0).count() as f64 / u.len() as f64;
            format!("{:.1} % ({:.1} M distinct)", used * 100.0, -(1.0 - used).ln() * u.len() as f64 / 1e6)
        }).collect();
        println!("{:.1} MB read | slots used: {}", (k + 1) as f64 * part as f64 / 1e6, text.join(" | "));
    }
    std::fs::remove_file(&dir).unwrap();
}
