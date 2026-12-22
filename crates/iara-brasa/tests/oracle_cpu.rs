//! CPU tests of the whole-model oracle (`tests/oracle/mod.rs`) and of the engine's
//! host-side pieces against it: the oracle's reverse pass against central finite
//! differences, its training step, and the engine's config parser, boundary tables
//! and learning-rate schedule against the oracle's own definitions.
//!
//! Run: `HIP_VISIBLE_DEVICES= cargo test -p iara-brasa --release --test oracle_cpu -- --test-threads 3`
//! The real-model oracle (`real_model_oracle_logits`, ignored by default) reads
//! `IARA_ORACLE_CKPT` (safetensors), `IARA_ORACLE_CFG` (cfg.json) and writes to `IARA_ORACLE_OUT`.

mod oracle;

use oracle::*;

/// Small configurations of every kind the oracle covers (CPU sizes).
fn cases() -> Vec<(&'static str, Cfg)> {
    let base = Cfg { d: 16, layers: 3, heads: 4, kv: 2, ff: 24, t_max: 96, e: 4, ..Cfg::defaults() };
    let two = Cfg { coarse: 1, in_blocks: 1, out_blocks: 1, window: 64, pos_table: false, layers: 4, ..base.clone() };
    let three = Cfg { coarse: 2, phrase_blocks: 1, layers: 5, ..two.clone() };
    vec![
        ("base, position table", base.clone()),
        ("base, rotary only", Cfg { pos_table: false, ..base.clone() }),
        ("liquid in place", Cfg { inplace: 0b010, ..base.clone() }),
        ("liquid in place, frozen", Cfg { inplace: 0b101, frozen: true, tau: (2, 64), ..base.clone() }),
        ("liquid parallel", Cfg { par: 0b111, pos_table: false, ..base.clone() }),
        ("two scales", two.clone()),
        ("two scales, table, wide bytes", Cfg { window: 0, pos_table: true, layers: 3, ..two.clone() }),
        ("three scales", three.clone()),
        ("two scales, liquid parallel", Cfg { par: 0b1111, ..two.clone() }),
        ("three scales, liquid parallel", Cfg { par: 0b11111, ..three }),
    ]
}

/// Central differences of the f64 loss against the reverse pass, for a sample of
/// entries of every parameter tensor. Tolerance (fixed before the run): the
/// rounding error of a central difference is about u64 * |L| / h = 1.1e-16 * 6 / 1e-5
/// ~ 7e-11 and its truncation h^2 |L'''| / 6 ~ 2e-11 for O(1) third derivatives, so
/// |fd - g| <= 1e-8 + 1e-5 |g| leaves two orders of magnitude.
#[test]
fn reverse_pass_matches_finite_differences() {
    let h = 1e-5;
    for (name, cfg) in cases() {
        let t = cfg.t_max;
        let bytes = text(t + 1, 3);
        let (x, y) = (&bytes[..t], &bytes[1..]);
        let mut m = Model::random(cfg.clone(), 7);
        let (loss, g) = m.grads(x, y);
        assert!(loss.is_finite());
        let mut r = Rng::new(11);
        let (mut worst, mut checked, mut tensors) = (0.0f64, 0usize, 0usize);
        for (pname, _) in cfg.params() {
            let gv = g.get(&pname).unwrap_or_else(|| panic!("{name}: no gradient for {pname}"));
            let n = gv.len();
            let top = argmax(&gv.iter().map(|v| v.abs()).collect::<Vec<_>>());
            let mut idx: Vec<usize> = (0..4).map(|_| r.below(n)).collect();
            idx.push(top);
            tensors += 1;
            for k in idx {
                let Source::Mem(map) = &mut m.w else { unreachable!() };
                let w0 = map.get(&pname).unwrap().1[k];
                map.get_mut(&pname).unwrap().1[k] = w0 + h;
                let lp = m.loss(x, y);
                let Source::Mem(map) = &mut m.w else { unreachable!() };
                map.get_mut(&pname).unwrap().1[k] = w0 - h;
                let lm = m.loss(x, y);
                let Source::Mem(map) = &mut m.w else { unreachable!() };
                map.get_mut(&pname).unwrap().1[k] = w0;
                let fd = (lp - lm) / (2.0 * h);
                let err = (fd - gv[k]).abs();
                assert!(err <= 1e-8 + 1e-5 * gv[k].abs(), "{name}: {pname}[{k}] reverse {:.10e} differences {:.10e}", gv[k], fd);
                worst = worst.max(err / (1e-8 + 1e-5 * gv[k].abs()));
                checked += 1;
            }
        }
        // Frozen gates: the time-gate weights get exactly no gradient.
        if cfg.frozen {
            for i in (0..cfg.layers).filter(|&i| cfg.is_inplace(i)) {
                assert!(g[&format!("brasa.layer.{i}.liquid.a_proj.weight")].iter().all(|v| *v == 0.0));
            }
        }
        println!("{name}: loss {loss:.6}, {tensors} tensors, {checked} entries, worst error / tolerance {worst:.2e}");
    }
}

/// The oracle never reads ahead: the logits of positions 0..k do not change when
/// bytes after k change (and do change somewhere after k, so the check checks).
#[test]
fn oracle_does_not_look_ahead() {
    for (name, cfg) in cases() {
        let t = cfg.t_max;
        let m = Model::random(cfg.clone(), 5);
        let a = text(t, 9);
        let (la, _) = m.forward(&a, false);
        for k in [0usize, 5, 31, 63, 64, 80] {
            if k + 1 >= t { continue; }
            let mut b = a.clone();
            for v in &mut b[k + 1..] { *v = b'x'; }
            let (lb, _) = m.forward(&b, false);
            assert_eq!(&la[..(k + 1) * 256], &lb[..(k + 1) * 256], "{name}: position <= {k} saw the future");
            assert!(la[(k + 1) * 256..] != lb[(k + 1) * 256..], "{name}: changing bytes after {k} changed nothing");
        }
    }
}

/// The oracle's step: the first AdamW step moves every weight with a gradient by
/// about lr (Adam's first update is the sign), and a few steps on one batch lower its loss.
#[test]
fn training_step_moves_by_the_sign_and_lowers_the_loss() {
    let cfg = cases().remove(8).1;
    let t = cfg.t_max;
    let bytes = text(2 * (t + 1), 4);
    let batch: Vec<(Vec<u8>, Vec<u8>)> = (0..2).map(|b| (bytes[b * (t + 1)..b * (t + 1) + t].to_vec(), bytes[b * (t + 1) + 1..(b + 1) * (t + 1)].to_vec())).collect();
    let mut m = Model::random(cfg, 3);
    let before: Vec<(String, Vec<f64>)> = m.cfg.params().into_iter().map(|(n, _)| (n.clone(), m.w.get(&n))).collect();
    let mut adam = Adam::default();
    let lr = 1e-3;
    let r = m.step(&batch, lr, 0.0, 0.0, &mut adam);
    for (n, w0) in &before {
        let w1 = m.w.get(n);
        let g = r.grads.get(n).unwrap();
        for k in 0..w0.len() {
            let mv = w1[k] - w0[k];
            if g[k].abs() > 1e-4 { assert!((mv + lr * g[k].signum()).abs() < 1e-3 * lr + 1e-12, "{n}[{k}] moved {mv:e}"); }
        }
    }
    let first = r.loss;
    let mut last = first;
    for _ in 0..5 { last = m.step(&batch, lr, 1.0, 0.01, &mut adam).loss; }
    println!("loss {first:.5} -> {last:.5} after 6 steps");
    assert!(last < first);
}

/// The engine's schedule (`trainer::lr_value`, f32 arithmetic of about 8 rounded
/// operations) against the oracle's f64 definition: |difference| <= 16 u32 lr.
#[test]
fn engine_schedule_matches_the_definition() {
    use iara_brasa::trainer::lr_value;
    use iara_brasa::LrSchedule;
    let mut n = 0;
    for (lr, warm, total) in [(1e-3f32, 10u64, 1000u64), (1.8e-3, 300, 16000), (2.4e-3, 1000, 253_864), (5e-4, 2, 3), (1e-3, 50, 40)] {
        let lr_min = lr * 0.01;
        for s in [0u64, 1, warm / 2, warm.saturating_sub(1), warm, warm + 1, (warm + total) / 2, total.saturating_sub(1), total, total + 7] {
            let e = lr_value(LrSchedule::Cosine, lr, lr_min, warm, total, s) as f64;
            let o = lr_cosine(lr as f64, lr_min as f64, warm, total, s);
            assert!((e - o).abs() <= 16.0 * U32 * lr as f64, "lr {lr} warm {warm} total {total} step {s}: engine {e:e} oracle {o:e}");
            n += 1;
        }
    }
    println!("{n} schedule points agree");
}

/// The engine reads the same configuration out of each JSON as the oracle.
#[test]
fn engine_config_parser_matches_the_oracle() {
    let mut jsons: Vec<String> = cases().into_iter().filter(|(_, c)| c.inplace == 0).map(|(_, c)| c.to_json()).collect();
    jsons.push("{\"d_model\":1024,\"n_layers\":12,\"n_heads\":16,\"n_kv_heads\":8,\"norm_eps\":1e-6,\"byte_embed_dim\":64,\"d_ff\":2560,\"max_seq_len\":4096,\"positions\":\"rotary\",\"liquid_parallel\":\"all\"}".into());
    jsons.push("{\"d_model\":256,\"n_layers\":8,\"n_heads\":4,\"n_kv_heads\":4,\"d_ff\":940,\"max_seq_len\":4096,\"scales\":3}".into());
    jsons.push("{\"n_layers\":6,\"scales\":2,\"liquid_parallel\":\"5\",\"tau_min\":3}".into());
    if let Ok(p) = std::env::var("IARA_ORACLE_CFG") { jsons.push(std::fs::read_to_string(p).unwrap()); }
    for j in &jsons {
        let o = Cfg::from_json(j).unwrap();
        let e = iara_brasa::BrasaConfig::from_json(j).unwrap();
        let a = &e.arch;
        let got = (e.d_model, e.n_layers, e.n_heads, e.n_kv_heads, e.d_ff, e.max_seq_len, e.norm_eps as f64, e.byte_embed_dim, !a.no_positions);
        let want = (o.d, o.layers, o.heads, o.kv, o.ff, o.t_max, o.eps, o.e, o.pos_table);
        assert_eq!(got, want, "{j}");
        let got = (a.liquid_parallel, e.liquid_channels, e.liquid_tau, a.coarse, a.in_blocks, a.out_blocks, a.phrase_blocks, a.byte_window);
        let want = (o.par, o.channels, o.tau, o.coarse, o.in_blocks, o.out_blocks, o.phrase_blocks, o.window);
        assert_eq!(got, want, "{j}");
        assert_eq!(e.parallel_dim(), o.par_s());
        for i in 0..o.layers { assert_eq!(a.level_of(i, e.n_layers), o.level(i), "{j}: level of block {i}"); }
    }
    println!("{} configurations read alike", jsons.len());
}

/// The engine's block tables (`side::fill`, the host tables every multi-scale
/// forward reads) against the oracle's boundaries, on varied text and the real prompt.
#[test]
fn engine_block_tables_match_the_oracle() {
    use iara_brasa::config::ArchConfig;
    use iara_brasa::side::{fill, Finder, Layout, NO_BLOCK};
    let mut texts: Vec<Vec<u8>> = (0..6).map(|s| text(256, s)).collect();
    texts.push(prompt256());
    texts.push(b"semespacosnenhumaquiparaverocortepelotamanhomaximodapalavra".repeat(5)[..256].to_vec());
    texts.push(b"a.b.c.d.e.f.g.h.i.j.k.l.m.n.o.p.q.r.s.t.u.v.w.x.y.z.".repeat(6)[..256].to_vec());
    let mut n = 0;
    for coarse in [1usize, 2] {
        let arch = ArchConfig { coarse, in_blocks: 1, out_blocks: 1, phrase_blocks: coarse - 1, byte_window: 64, no_positions: true, ..ArchConfig::default() };
        for t in [64usize, 100, 256] {
            for x in &texts {
                let x = &x[..t];
                let lay = Layout::new(&arch, t);
                let mut rec = vec![0u16; lay.len()];
                let mut f = Finder::new(t);
                fill(&arch, x, t, 1, t, &mut f, &mut rec);
                let want = boundaries(x, coarse);
                for (l, lk) in want.iter().enumerate() {
                    let (c0, e0) = lay.level(l);
                    let closed: Vec<usize> = rec[c0..c0 + rows(t, l)].iter().map(|v| *v as usize).collect();
                    let end: Vec<Option<usize>> = rec[e0..e0 + rows(t, l + 1)].iter().map(|v| (*v != NO_BLOCK).then_some(*v as usize)).collect();
                    assert_eq!(closed, lk.closed, "level {l}, t {t}: closed");
                    assert_eq!(end, lk.end, "level {l}, t {t}: end");
                    n += 1;
                }
            }
        }
    }
    println!("{n} tables equal");
}

/// The real model's file opens under its cfg.json: every parameter present, shapes right.
/// Ignored by default; when run, missing `IARA_ORACLE_CKPT` / `IARA_ORACLE_CFG` is a failure.
#[test]
#[ignore]
fn real_model_file_matches_its_config() {
    let ck = std::env::var("IARA_ORACLE_CKPT").expect("IARA_ORACLE_CKPT is not set: this test cannot run");
    let cf = std::env::var("IARA_ORACLE_CFG").expect("IARA_ORACLE_CFG is not set: this test cannot run");
    let m = Model::open(&std::fs::read_to_string(cf).unwrap(), std::path::Path::new(&ck)).unwrap();
    let n: usize = m.cfg.params().iter().map(|p| p.1.iter().product::<usize>()).sum();
    println!("{} tensors, {n} parameters", m.cfg.params().len());
}

/// Oracle logits of the real model on the fixed 256-byte prompt, streamed tensor by
/// tensor, written as `oracle-logits.f64` (256 x 256 little-endian f64) to `IARA_ORACLE_OUT`.
#[test]
#[ignore]
fn real_model_oracle_logits() {
    let ck = std::env::var("IARA_ORACLE_CKPT").expect("IARA_ORACLE_CKPT");
    let cf = std::env::var("IARA_ORACLE_CFG").expect("IARA_ORACLE_CFG");
    let out = std::path::PathBuf::from(std::env::var("IARA_ORACLE_OUT").expect("IARA_ORACLE_OUT"));
    let m = Model::open(&std::fs::read_to_string(cf).unwrap(), std::path::Path::new(&ck)).unwrap();
    let x = prompt256();
    let t0 = std::time::Instant::now();
    let (lg, _) = m.forward(&x, false);
    let bytes: Vec<u8> = lg.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out.join("oracle-logits.f64"), bytes).unwrap();
    std::fs::write(out.join("prompt.bin"), &x).unwrap();
    let (loss, _) = ce(&lg[..255 * 256], &x[1..]);
    println!("oracle forward of {} bytes in {:.1} s, loss on the prompt {:.4} nats/byte ({:.4} bits), tolerance f32 {:.2e} fp16 {:.2e}",
        x.len(), t0.elapsed().as_secs_f64(), loss, loss / std::f64::consts::LN_2, tol_logits(&m.cfg, 256, false), tol_logits(&m.cfg, 256, true));
}

/// Control of the tolerances: composition mistakes of the kinds that escaped before
/// (wrong window edge, wrong KV head, frozen gate ignored, a position row
/// shifted) move the logits by far more than the f32 tolerance, so the GPU tests
/// would catch them; a wrong norm epsilon does not (documented blind spot).
#[test]
fn composition_mistakes_exceed_the_tolerance() {
    let t = 128;
    let x = text(t, 12);
    let base = Cfg { d: 32, layers: 3, heads: 4, kv: 2, ff: 48, t_max: t, e: 8, ..Cfg::defaults() };
    let two = Cfg { coarse: 1, in_blocks: 1, out_blocks: 1, window: 64, pos_table: false, layers: 4, ..base.clone() };
    let frozen = Cfg { inplace: 0b101, frozen: true, tau: (2, 64), ..base.clone() };
    let gap = |a: &Model, b: &Model| -> f64 {
        let (la, _) = a.forward(&x, false);
        let (lb, _) = b.forward(&x, false);
        (0..t).map(|i| row_gap(&lb[i * 256..(i + 1) * 256], &la[i * 256..(i + 1) * 256])).fold(0.0, f64::max)
    };
    let mutate = |m: &mut Model, name: &str, f: &dyn Fn(&mut Vec<f64>)| {
        let Source::Mem(map) = &mut m.w else { unreachable!() };
        f(&mut map.get_mut(name).unwrap().1);
    };
    let mut rows = Vec::new();
    // Window edge one row off.
    let a = Model::random(two.clone(), 3);
    let b = Model::random(Cfg { window: 65, ..two.clone() }, 3);
    rows.push(("byte window 64 -> 65", gap(&a, &b), tol_logits(&two, t, false)));
    // Query heads 0 and 1 read KV heads swapped (rows of k_proj per head exchanged).
    let a = Model::random(base.clone(), 4);
    let mut b = Model::random(base.clone(), 4);
    mutate(&mut b, "brasa.layer.1.attn.k_proj.weight", &|w| { let n = 8 * 32; let (h0, h1) = w.split_at_mut(n); h0.swap_with_slice(&mut h1[..n]); });
    rows.push(("KV heads swapped in one block", gap(&a, &b), tol_logits(&base, t, false)));
    // Frozen gate read as an open gate.
    let a = Model::random(frozen.clone(), 5);
    let b = Model::random(Cfg { frozen: false, ..frozen.clone() }, 5);
    rows.push(("frozen gate ignored", gap(&a, &b), tol_logits(&frozen, t, false)));
    // Norm epsilon 1e-6 -> 1e-5.
    let a = Model::random(base.clone(), 6);
    let mut b = Model::random(base.clone(), 6);
    b.cfg.eps = 1e-5f32 as f64;
    rows.push(("norm eps 1e-6 -> 1e-5", gap(&a, &b), tol_logits(&base, t, false)));
    // Position table read one row late.
    let a = Model::random(base.clone(), 7);
    let mut b = Model::random(base.clone(), 7);
    mutate(&mut b, "brasa.pos_embed", &|w| w.rotate_right(32));
    rows.push(("position row shifted by one", gap(&a, &b), tol_logits(&base, t, false)));
    for (what, g, tol) in &rows { println!("{what:<32} max row gap {g:.2e} tolerance {tol:.2e} ratio {:.0}", g / tol); }
    // Blind spot of a worst-case bound: a tenfold epsilon moves the logits by about
    // 2e-5, below the derived 1.5e-4 (the engine measured about 1e-6 on the GPU, so
    // only a check sized on the measured gap would see it). Kept as a known limit.
    for (what, g, tol) in rows {
        if what.starts_with("norm eps") { assert!(g < tol, "{what}: the blind spot closed ({g:.2e} >= {tol:.2e})"); continue; }
        assert!(g > 10.0 * tol, "{what}: {g:.2e} is not far above {tol:.2e}");
    }
}

/// The oracle refuses every piece it does not model, by configuration key or by
/// an extra tensor in the weights: copier and bank copiers, hippocampus, adaptive
/// and random cuts, surprise tables, byte-addressed memories.
#[test]
fn oracle_refuses_what_it_does_not_model() {
    let refused_json = [
        "{\"copier\":\"on\"}", "{\"copier\":\"shuffled\"}", "{\"copier\":\"bank\"}", "{\"copier\":\"bank_shifted\"}", "{\"copier\":\"bank_mix\"}",
        "{\"copier\":\"bank_mix\",\"bank_alpha\":0.5}", "{\"copier\":\"bank_shifted\",\"bank_lag\":2}",
        "{\"scales\":2,\"n_layers\":6,\"boundaries\":\"adaptive\"}", "{\"scales\":2,\"n_layers\":6,\"boundaries\":\"random\"}",
        "{\"scales\":2,\"n_layers\":6,\"surprise_table\":\"t.bin\"}",
        "{\"scales\":2,\"n_layers\":6,\"hippocampus\":\"stress\"}", "{\"scales\":2,\"n_layers\":6,\"hippocampus\":\"random\"}",
        "{\"hippocampus_entries\":4096}", "{\"hippocampus_stress\":1.5}", "{\"some_new_piece\":1}",
    ];
    for j in refused_json {
        // The engine accepts (or rejects for its own reasons) the same JSON; the oracle must say "not covered".
        let e = Cfg::from_json(j).expect_err(j);
        assert!(e.contains("not covered") || e.contains("not modelled"), "{j}: {e}");
    }
    for j in ["{\"copier\":\"off\"}", "{\"boundaries\":\"fixed\"}", "{\"hippocampus\":\"off\"}"] { Cfg::from_json(j).expect(j); }
    // Byte-addressed memories, copier and hippocampus gates have no JSON key the oracle could see:
    // the weights check refuses their tensors.
    let cfg = Cfg { d: 16, layers: 2, heads: 4, kv: 2, ff: 24, t_max: 32, e: 4, ..Cfg::defaults() };
    for extra in ["brasa.mem.table", "brasa.mem.owner", "brasa.mem.proj", "brasa.mem.gate", "brasa.mem.alpha_w", "brasa.mem.alpha_b", "brasa.mem.alpha_u", "brasa.copy.gate", "brasa.hippo.gate"] {
        let mut m = Model::random(cfg.clone(), 1);
        m.check().unwrap();
        let Source::Mem(map) = &mut m.w else { unreachable!() };
        map.insert(extra.to_string(), (vec![4], vec![0.0; 4]));
        let e = m.check().expect_err(extra);
        assert!(e.contains("not a parameter"), "{extra}: {e}");
    }
    println!("{} configurations and 9 extra tensors refused", refused_json.len());
}

/// The oracle against the hand-computed anchor (docs/BRASA-ORACLE.md section 2.5):
/// every logit of "ab" equal to the hand numbers (f64, 1e-12), all others exactly 0.
#[test]
fn anchor_oracle_matches_the_hand_computation() {
    let m = anchor_model();
    m.check().unwrap();
    let (lg, _) = m.forward(ANCHOR_BYTES, false);
    for p in 0..2 {
        for b in 0..256 {
            let want = ANCHOR_LOGITS.iter().find(|x| x.0 == p && x.1 == b).map_or(0.0, |x| x.2);
            let got = lg[p * 256 + b];
            assert!((got - want).abs() <= 1e-12, "position {p}, byte {b}: oracle {got:.17}, by hand {want:.17}");
        }
    }
}

/// The 16-bit rounding of the emulation: ties to even, spacing by binade,
/// fp16 subnormals and overflow, bf16 range.
#[test]
fn emulated_rounding_matches_the_formats() {
    let f = Half::F16;
    assert_eq!(rnd(1.0 + 2f64.powi(-11), f), 1.0); // tie, to even
    assert_eq!(rnd(1.0 + 3.0 * 2f64.powi(-11), f), 1.0 + 2f64.powi(-9)); // tie, to even (up)
    assert_eq!(rnd(1.0 + 1.1 * 2f64.powi(-11), f), 1.0 + 2f64.powi(-10));
    assert_eq!(rnd(65504.0, f), 65504.0);
    assert_eq!(rnd(70000.0, f), f64::INFINITY);
    assert_eq!(rnd(3.0 * 2f64.powi(-26), f), 2f64.powi(-24)); // subnormal spacing 2^-24
    assert_eq!(rnd(-0.333251953125, f), -0.333251953125);
    let b = Half::Bf16;
    assert_eq!(rnd(1.0 + 2f64.powi(-8), b), 1.0);
    assert_eq!(rnd(1.0 + 3.0 * 2f64.powi(-8), b), 1.0 + 2f64.powi(-6));
    assert_eq!(rnd(-1.0, b), -1.0);
    assert_eq!(rnd(1e30, b), f32::from_bits(((1e30f32.to_bits() + 0x7FFF + ((1e30f32.to_bits() >> 16) & 1)) >> 16) << 16) as f64);
}

/// The emulated 16-bit forward stays within the worst-case 16-bit bound of the
/// f64 forward (sanity of the emulation; the GPU tests compare the engine with it).
#[test]
fn emulated_forward_is_within_the_half_bound() {
    for (name, cfg) in [("base", Cfg { d: 16, layers: 3, heads: 2, kv: 1, ff: 24, t_max: 64, e: 4, ..Cfg::defaults() }),
                        ("liquid parallel", Cfg { d: 16, layers: 3, heads: 2, kv: 1, ff: 24, t_max: 64, e: 4, pos_table: false, par: 0b111, tau: (8, 2048), ..Cfg::defaults() })] {
        let m = Model::random(cfg.clone(), 3);
        let x = text(64, 4);
        let (exact, _) = m.forward(&x, false);
        for f in [Half::F16, Half::Bf16] {
            let e = m.forward16(&x, f);
            let gap = max_row_gap(&e, &exact);
            let tol = tol_logits_u(&cfg, 64, f.u());
            println!("{name:<16} {} emulated vs f64: max row gap {gap:.2e} (worst-case bound {tol:.2e}), Frobenius {:.2e}", f.name(), frob_rel(&e, &exact));
            assert!(gap <= tol && gap > 0.0, "{name} {}: {gap:.2e}", f.name());
        }
    }
}

/// Reference files of the real-model GPU tests, written to `IARA_ORACLE_OUT`:
/// the emulated fp16 and bf16 logits (`oracle-logits-fp16emu.f64`, `-bf16emu.f64`)
/// and the effect of every planted mistake on the f64 logits (`mistakes.tsv`:
/// largest row gap, Frobenius, top-1 changes), from which the GPU test decides
/// which mistakes a check must see. Streams the weights (no copy held).
#[test]
#[ignore]
fn real_model_reference_files() {
    let ck = std::env::var("IARA_ORACLE_CKPT").expect("IARA_ORACLE_CKPT is not set: this test cannot run");
    let cf = std::env::var("IARA_ORACLE_CFG").expect("IARA_ORACLE_CFG is not set: this test cannot run");
    let out = std::path::PathBuf::from(std::env::var("IARA_ORACLE_OUT").expect("IARA_ORACLE_OUT is not set: this test cannot run"));
    let m = Model::open(&std::fs::read_to_string(cf).unwrap(), std::path::Path::new(&ck)).unwrap();
    let x = prompt256();
    assert_eq!(std::fs::read(out.join("prompt.bin")).unwrap(), x);
    let raw = std::fs::read(out.join("oracle-logits.f64")).expect("run real_model_oracle_logits first");
    let clean: Vec<f64> = raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let save = |name: &str, v: &[f64]| std::fs::write(out.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    for f in [Half::F16, Half::Bf16] {
        let t0 = std::time::Instant::now();
        let e = m.forward16(&x, f);
        save(&format!("oracle-logits-{}emu.f64", f.name()), &e);
        println!("emulated {} in {:.1} s: against f64 max row gap {:.2e}, Frobenius {:.2e}; tolerance against the engine {:.2e} (Frobenius)",
            f.name(), t0.elapsed().as_secs_f64(), max_row_gap(&e, &clean), frob_rel(&e, &clean), tol_emu16(frob_rel(&e, &clean), tol_logits_prob(&m.cfg, 256, 65536)));
    }
    let mut tsv = String::from("mistake\tmax_row_gap\tfrobenius\ttop1_changed\n");
    for k in Mistake::battery(&m.cfg) {
        let t0 = std::time::Instant::now();
        let (lg, _) = k.plant(&m).forward(&x, false);
        let flips = (0..x.len()).filter(|&p| argmax(&lg[p * 256..][..256]) != argmax(&clean[p * 256..][..256])).count();
        let (g, fr) = (max_row_gap(&lg, &clean), frob_rel(&lg, &clean));
        println!("{:<36} max row gap {g:.3e} Frobenius {fr:.3e} top-1 changed at {flips}/256 ({:.0} s)", k.name(), t0.elapsed().as_secs_f64());
        tsv += &format!("{}\t{g:.6e}\t{fr:.6e}\t{flips}\n", k.name());
    }
    std::fs::write(out.join("mistakes.tsv"), tsv).unwrap();
}
