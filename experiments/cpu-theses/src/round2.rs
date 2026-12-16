//! Round 2 battery: adapted garimpo (G1, G2) and adapted stress (S1, S2, S3), report in round2/.

use crate::plot::{line_chart, Series, PALETTE};
use crate::{t1, t2, t2b, DATA};
use std::fmt::Write as _;
use std::sync::Mutex;
use std::time::Instant;

/// Output directory of round 2.
pub const OUT: &str = "/media/llm-data/universe-runs/brasa-cpu-teses-1215/round2";
const NOISES: [f32; 3] = [0.1, 0.5, 1.0];
const T1_SEEDS: u64 = 5;
const T2_SEEDS: u64 = 5;
const T3_SEEDS: u64 = 5;

struct T1Res {
    planted: bool,
    noise: f32,
    seed: u64,
    arm: String,
    out: t1::RunOut,
}

struct SRes {
    exp: &'static str,
    seed: u64,
    arm: String,
    out: t2b::RunOut,
}

#[derive(Clone, Copy)]
enum Job {
    T1 { planted: bool, ni: usize, seed: u64 },
    T2 { seed: u64 },
    T3 { seed: u64 },
    Repeat,
}

fn t2_cfg(seed: u64) -> t2b::Cfg {
    t2b::Cfg { seed, steps: 15000, batch: 32, lr: 2e-3, eval_every: 500, eval_n: 8192, shift_at: None, ema: 0.01, calib_at: vec![1000, 5000, 15000] }
}

fn t3_cfg(seed: u64) -> t2b::Cfg {
    t2b::Cfg { seed, steps: 12000, batch: 32, lr: 2e-3, eval_every: 200, eval_n: 4096, shift_at: Some(6000), ema: 0.01, calib_at: vec![] }
}

fn logln(log: &Mutex<std::fs::File>, s: &str) {
    use std::io::Write;
    let mut f = log.lock().unwrap();
    let _ = writeln!(f, "{}", s);
    let _ = f.flush();
}

/// Rule arms of round 2 (label, arm).
fn rules() -> Vec<t1::Arm> {
    vec![t1::Arm::G1 { m_layer: false }, t1::Arm::G1 { m_layer: true }, t1::Arm::G2 { m_layer: false, val: false }, t1::Arm::G2 { m_layer: true, val: false }, t1::Arm::G2 { m_layer: false, val: true }]
}

fn t1_cell(planted: bool, noise: f32, seed: u64, log: &Mutex<std::fs::File>) -> Vec<T1Res> {
    let cfg = t1::Cfg::new(noise, seed, planted);
    let d = t1::make_data(&cfg);
    let mut res = Vec::new();
    let mut base = vec![t1::Arm::None, t1::Arm::FreezeAll];
    if planted {
        base.push(t1::Arm::Oracle);
    }
    for arm in base {
        let o = t1::run(&cfg, &d, &arm, 250);
        res.push(T1Res { planted, noise, seed, arm: arm.label(), out: o });
    }
    for rule in rules() {
        let o = t1::run(&cfg, &d, &rule, 250);
        let counts = o.counts.clone();
        let tag: &'static str = match rule {
            t1::Arm::G1 { m_layer: false } => "G1_M64",
            t1::Arm::G1 { m_layer: true } => "G1_M256",
            t1::Arm::G2 { m_layer: false, val: false } => "G2_M64",
            t1::Arm::G2 { m_layer: true, val: false } => "G2_M256",
            _ => "G2_M64_heldout",
        };
        res.push(T1Res { planted, noise, seed, arm: rule.label(), out: o });
        for kind in [1u8, 0] {
            let arm = t1::Arm::Matched { kind, counts: counts.clone(), tag };
            let o = t1::run(&cfg, &d, &arm, 250);
            res.push(T1Res { planted, noise, seed, arm: arm.label(), out: o });
        }
    }
    for r in &res {
        logln(
            log,
            &format!(
                "T1 planted={} noise={} seed={} arm={} test={:.5} removed={:.5} frozen={} prec={:.3} rec={:.3} flips={}",
                planted, noise, seed, r.arm, r.out.final_test, r.out.final_abl, r.out.final_frozen, r.out.prec, r.out.rec, r.out.flips
            ),
        );
    }
    res
}

fn stress_seed(c: &t2::Corpus, refm: &t2b::RefModel, cfg: &t2b::Cfg, exp: &'static str, log: &Mutex<std::fs::File>) -> Vec<SRes> {
    let mut res = Vec::new();
    let push = |arm: &t2b::Arm, o: t2b::RunOut, res: &mut Vec<SRes>| {
        logln(
            log,
            &format!(
                "{} seed={} arm={} final_bpb={:.5} final_bpb_upper={:.5} contrib={} alarm_steps={} onsets={} alarm_pre_shift={}",
                exp,
                cfg.seed,
                arm.label(),
                o.final_bpb,
                o.final_bpb_shift,
                o.contrib,
                o.alarm_steps,
                o.alarm_onsets,
                o.alarm_steps_pre_shift
            ),
        );
        res.push(SRes { exp, seed: cfg.seed, arm: arm.label(), out: o });
    };
    let u = t2b::run(cfg, c, refm, &t2b::Arm::Uniform);
    push(&t2b::Arm::Uniform, u, &mut res);
    let al = t2b::run(cfg, c, refm, &t2b::Arm::Alarm);
    let ms = al.mults.clone();
    push(&t2b::Arm::Alarm, al, &mut res);
    if exp == "T3" {
        let arm = t2b::Arm::AlarmReplay(t2b::replay(&ms, cfg.seed));
        let o = t2b::run(cfg, c, refm, &arm);
        push(&arm, o, &mut res);
    }
    for s in [t2b::Sig::S1, t2b::Sig::S2] {
        if exp == "T2" {
            let a = t2b::Arm::Sel(s);
            let o = t2b::run(cfg, c, refm, &a);
            let cnt = o.counts.clone();
            push(&a, o, &mut res);
            let a = t2b::Arm::SelRandom(s, cnt);
            let o = t2b::run(cfg, c, refm, &a);
            push(&a, o, &mut res);
        }
        let a = t2b::Arm::Add(s);
        let o = t2b::run(cfg, c, refm, &a);
        let cnt = o.counts.clone();
        push(&a, o, &mut res);
        let a = t2b::Arm::AddRandom(s, cnt);
        let o = t2b::run(cfg, c, refm, &a);
        push(&a, o, &mut res);
    }
    res
}

/// Run round 2.
pub fn run_round2() {
    let t0 = Instant::now();
    std::fs::create_dir_all(OUT).unwrap();
    let log = Mutex::new(std::fs::File::create(format!("{OUT}/run.log")).unwrap());
    let corpus = t2::load(DATA);
    let ref2 = t2b::RefModel::build(&[&corpus.train]);
    let ref3 = t2b::RefModel::build(&[&corpus.train, &corpus.train_up]);
    logln(&log, &format!("reference models built in {:.1}s", t0.elapsed().as_secs_f64()));
    let mut jobs = Vec::new();
    for s in 0..T2_SEEDS {
        jobs.push(Job::T2 { seed: s });
    }
    for s in 0..T3_SEEDS {
        jobs.push(Job::T3 { seed: s });
    }
    jobs.push(Job::Repeat);
    for planted in [true, false] {
        for ni in 0..NOISES.len() {
            for s in 0..T1_SEEDS {
                jobs.push(Job::T1 { planted, ni, seed: s });
            }
        }
    }
    let njobs = jobs.len();
    let queue = Mutex::new(jobs.into_iter().rev().collect::<Vec<_>>());
    let t1r: Mutex<Vec<T1Res>> = Mutex::new(Vec::new());
    let sr: Mutex<Vec<SRes>> = Mutex::new(Vec::new());
    let rep: Mutex<Option<(f64, f64, usize)>> = Mutex::new(None);
    let done = Mutex::new(0usize);
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| loop {
                let job = { queue.lock().unwrap().pop() };
                let Some(job) = job else { break };
                match job {
                    Job::T1 { planted, ni, seed } => {
                        let r = t1_cell(planted, NOISES[ni], seed, &log);
                        t1r.lock().unwrap().extend(r);
                    }
                    Job::T2 { seed } => {
                        let r = stress_seed(&corpus, &ref2, &t2_cfg(seed), "T2", &log);
                        sr.lock().unwrap().extend(r);
                    }
                    Job::T3 { seed } => {
                        let r = stress_seed(&corpus, &ref3, &t3_cfg(seed), "T3", &log);
                        sr.lock().unwrap().extend(r);
                    }
                    Job::Repeat => {
                        let cfg = t2::Cfg { seed: 0, steps: 15000, batch: 32, lr: 2e-3, eval_every: 500, eval_n: 8192, shift_at: None, ema: 0.01 };
                        let o = t2::run(&cfg, &corpus, &t2::Arm::Uniform);
                        let c1 = t1::Cfg::new(0.5, 0, true);
                        let d = t1::make_data(&c1);
                        let o1 = t1::run(&c1, &d, &t1::Arm::Literal, 250);
                        *rep.lock().unwrap() = Some((o.final_bpb, o1.final_test, o1.flips));
                    }
                }
                let mut dn = done.lock().unwrap();
                *dn += 1;
                logln(&log, &format!("progress {}/{} jobs, {:.0}s", *dn, njobs, t0.elapsed().as_secs_f64()));
            });
        }
    });
    let wall = t0.elapsed().as_secs_f64();
    let t1r = t1r.into_inner().unwrap();
    let sr = sr.into_inner().unwrap();
    let rep = rep.into_inner().unwrap().unwrap();
    write_csv(&t1r, &sr);
    write_report(&t1r, &sr, rep, wall);
    logln(&log, &format!("done wall {:.1}s", wall));
}

fn write_csv(t1r: &[T1Res], sr: &[SRes]) {
    let mut s = String::from("experiment,variant,noise,seed,arm,step,metric,value\n");
    for r in t1r {
        let v = if r.planted { "planted" } else { "random_init" };
        for row in &r.out.rows {
            for (m, val) in [
                ("frozen_frac", row.frozen as f64 / t1::H as f64),
                ("precision", row.prec),
                ("recall", row.rec),
                ("flips_cum", row.flips as f64),
                ("test_mse_frozen_kept", row.test),
                ("test_mse_frozen_removed", row.test_abl),
            ] {
                let _ = writeln!(s, "T1,{},{},{},{},{},{},{}", v, r.noise, r.seed, r.arm, row.step, m, val);
            }
        }
    }
    for r in sr {
        for p in &r.out.points {
            let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_subset,{}", r.exp, r.seed, r.arm, p.step, p.bpb);
            let _ = writeln!(s, "{},bytes,0,{},{},{},sample_backward_passes_cum,{}", r.exp, r.seed, r.arm, p.step, p.contrib);
            let _ = writeln!(s, "{},bytes,0,{},{},{},lr_multiplier,{}", r.exp, r.seed, r.arm, p.step, p.mult);
            if p.bpb_shift.is_finite() {
                let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_upper_subset,{}", r.exp, r.seed, r.arm, p.step, p.bpb_shift);
            }
        }
        let last = r.out.points.last().unwrap().step;
        let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_full_final,{}", r.exp, r.seed, r.arm, last, r.out.final_bpb);
        if r.out.final_bpb_shift.is_finite() {
            let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_upper_full_final,{}", r.exp, r.seed, r.arm, last, r.out.final_bpb_shift);
        }
        let _ = writeln!(s, "{},bytes,0,{},{},{},alarm_steps,{}", r.exp, r.seed, r.arm, last, r.out.alarm_steps);
        let _ = writeln!(s, "{},bytes,0,{},{},{},alarm_onsets,{}", r.exp, r.seed, r.arm, last, r.out.alarm_onsets);
        for c in &r.out.calib {
            let _ = writeln!(s, "{},bytes,0,{},{},{},calib_pearson_{}_vs_{},{}", r.exp, r.seed, r.arm, c.step, c.signal, c.target, c.pearson);
            let _ = writeln!(s, "{},bytes,0,{},{},{},calib_spearman_{}_vs_{},{}", r.exp, r.seed, r.arm, c.step, c.signal, c.target, c.spearman);
        }
    }
    std::fs::write(format!("{OUT}/results.csv"), s).unwrap();
}

fn mean(v: &[f64]) -> f64 {
    let f: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
    if f.is_empty() { f64::NAN } else { f.iter().sum::<f64>() / f.len() as f64 }
}

fn ss(v: &[f64], p: usize) -> String {
    v.iter().map(|x| if x.is_finite() { format!("{:.*}", p, x) } else { "-".into() }).collect::<Vec<_>>().join(" / ")
}

fn interp(curve: &[(f64, f64)], x: f64) -> f64 {
    if curve.is_empty() {
        return f64::NAN;
    }
    if x <= curve[0].0 {
        return curve[0].1;
    }
    for w in curve.windows(2) {
        if x <= w[1].0 {
            let t = (x - w[0].0) / (w[1].0 - w[0].0).max(1e-12);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    f64::NAN // beyond the end of the uniform curve: not comparable
}

fn sel1<'a>(r: &'a [T1Res], planted: bool, noise: f32, arm: &str) -> Vec<&'a T1Res> {
    let mut v: Vec<&T1Res> = r.iter().filter(|x| x.planted == planted && x.noise == noise && x.arm == arm).collect();
    v.sort_by_key(|x| x.seed);
    v
}

fn sel2<'a>(r: &'a [SRes], exp: &str, arm: &str) -> Vec<&'a SRes> {
    let mut v: Vec<&SRes> = r.iter().filter(|x| x.exp == exp && x.arm == arm).collect();
    v.sort_by_key(|x| x.seed);
    v
}

fn curve1(rs: &[&T1Res], f: &dyn Fn(&t1::Row) -> f64) -> Vec<(f64, f64)> {
    if rs.is_empty() {
        return vec![];
    }
    (0..rs[0].out.rows.len()).map(|i| (rs[0].out.rows[i].step as f64, mean(&rs.iter().map(|r| f(&r.out.rows[i])).collect::<Vec<_>>()))).collect()
}

fn curve2(rs: &[&SRes], xf: &dyn Fn(&t2b::Point) -> f64, yf: &dyn Fn(&t2b::Point) -> f64) -> Vec<(f64, f64)> {
    if rs.is_empty() {
        return vec![];
    }
    (0..rs[0].out.points.len())
        .map(|i| (mean(&rs.iter().map(|r| xf(&r.out.points[i])).collect::<Vec<_>>()), mean(&rs.iter().map(|r| yf(&r.out.points[i])).collect::<Vec<_>>())))
        .collect()
}

const T1_ARMS: [&str; 18] = [
    "a_none",
    "h_freeze_all_early_stop_control",
    "f_oracle",
    "G1_snr_M64_fanin",
    "d_magnitude_matched_to_G1_M64",
    "e_random_matched_to_G1_M64",
    "G1_snr_M256_layer",
    "d_magnitude_matched_to_G1_M256",
    "e_random_matched_to_G1_M256",
    "G2_ablation_M64_fanin",
    "d_magnitude_matched_to_G2_M64",
    "e_random_matched_to_G2_M64",
    "G2_ablation_M256_layer",
    "d_magnitude_matched_to_G2_M256",
    "e_random_matched_to_G2_M256",
    "G2_ablation_M64_fanin_heldout_SUGGESTION",
    "d_magnitude_matched_to_G2_M64_heldout",
    "e_random_matched_to_G2_M64_heldout",
];
const RULES: [&str; 5] = ["G1_snr_M64_fanin", "G1_snr_M256_layer", "G2_ablation_M64_fanin", "G2_ablation_M256_layer", "G2_ablation_M64_fanin_heldout_SUGGESTION"];
const T2_ARMS: [&str; 10] = [
    "a_uniform",
    "S1_select",
    "S1_select_random_paired",
    "S1_add",
    "S1_add_random_paired",
    "S2_select",
    "S2_select_random_paired",
    "S2_add",
    "S2_add_random_paired",
    "S3_alarm",
];
const T3_ARMS: [&str; 7] = ["a_uniform", "S3_alarm", "S3_alarm_replay_random_times", "S1_add", "S1_add_random_paired", "S2_add", "S2_add_random_paired"];

fn write_report(t1r: &[T1Res], sr: &[SRes], rep: (f64, f64, usize), wall: f64) {
    let mut h = String::new();
    h += "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>BRASA CPU screening round 2</title><style>\
body{background:#0e0f12;color:#eaeaea;font-family:system-ui,sans-serif;max-width:1300px;margin:24px auto;padding:0 16px;line-height:1.45}\
h1,h2,h3{color:#fff}table{border-collapse:collapse;margin:10px 0;font-size:13px}td,th{border:1px solid #444;padding:4px 8px;text-align:right}\
th{background:#1d2027;color:#fff}td:first-child,th:first-child{text-align:left}.cap{color:#cfd3da;font-size:14px;max-width:1000px}\
.box{background:#171a20;border-left:4px solid #ffd54f;padding:8px 14px;margin:12px 0}.ok{color:#81c784}.bad{color:#ff6b6b}</style></head><body>";
    h += "<h1>BRASA CPU screening, round 2: adapted garimpo (G1, G2) and adapted stress (S1, S2, S3)</h1>";
    let _ = write!(
        h,
        "<p class='cap'>Toy CPU screening, 5 seeds everywhere. Wall time {:.0} s on 4 threads. Round-1 reproducibility re-run inside this battery: T2 uniform seed 0 final bpb {:.6} (round 1: 3.173892); T1 literal planted/0.5/seed 0 test MSE {:.6} with {} flips (round 1: 0.173118, 1274).</p>",
        wall, rep.0, rep.1, rep.2
    );
    h += "<!--FINDINGS-->";

    // ---------- T1 ----------
    h += "<h2>T1 garimpo, round 2</h2><p class='cap'>Same teacher, data, student, optimizer and schedule as round 1 (evaluation every 500 steps after a 1000-step warm-up). G1: signed c_j = g_j.w_j on unmasked gradients over the last 100 steps; keep iff mean^2 &gt; 2 (var/100) ln M. G2: at each evaluation, 8 fresh training minibatches of 64; Delta_j = loss with unit j removed minus loss; keep iff mean &gt; 0 and mean^2 &gt; 2 (var/8) ln M. Hysteresis 1.5 for revival. M = 64 (fan-in, as in the document) or 256 (units in the layer). 'removed' = test MSE with frozen units deleted from the forward pass; 'compute saved' = share of hidden units deleted (the hidden layer's matmuls scale with it).</p>";
    let mut verdict = String::from("<table><tr><th>rule</th><th>planted noise 0.1: precision / recall / frozen</th><th>noise 0.5</th><th>noise 1.0</th><th>discriminates at all three (precision &ge; 0.95 and recall &ge; 0.8)?</th></tr>");
    for rule in RULES {
        let mut cells = Vec::new();
        let mut pass = true;
        for &n in NOISES.iter() {
            let rs = sel1(t1r, true, n, rule);
            let p = mean(&rs.iter().map(|r| r.out.prec).collect::<Vec<_>>());
            let rc = mean(&rs.iter().map(|r| r.out.rec).collect::<Vec<_>>());
            let fr = mean(&rs.iter().map(|r| r.out.final_frozen as f64).collect::<Vec<_>>());
            if !(p >= 0.95 && rc >= 0.8) {
                pass = false;
            }
            cells.push(format!("{:.3} / {:.3} / {:.0}", p, rc, fr));
        }
        let _ = write!(
            verdict,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td class='{}'>{}</td></tr>",
            rule,
            cells[0],
            cells[1],
            cells[2],
            if pass { "ok" } else { "bad" },
            if pass { "PASS" } else { "FAIL" }
        );
    }
    verdict += "</table>";
    h += &verdict;
    for planted in [true, false] {
        for &noise in NOISES.iter() {
            let _ = write!(
                h,
                "<h3>{} student, noise {}</h3><table><tr><th>arm</th><th>test MSE, frozen kept (mean)</th><th>per seed</th><th>test MSE, frozen removed (mean)</th><th>per seed</th><th>compute saved</th><th>frozen per seed</th><th>precision</th><th>recall</th><th>flips</th></tr>",
                if planted { "Planted" } else { "Random-init" },
                noise
            );
            for arm in T1_ARMS {
                let rs = sel1(t1r, planted, noise, arm);
                if rs.is_empty() {
                    continue;
                }
                let te: Vec<f64> = rs.iter().map(|r| r.out.final_test).collect();
                let ab: Vec<f64> = rs.iter().map(|r| r.out.final_abl).collect();
                let fr: Vec<f64> = rs.iter().map(|r| r.out.final_frozen as f64).collect();
                let _ = write!(
                    h,
                    "<tr><td>{}</td><td>{:.4}</td><td>{}</td><td>{:.4}</td><td>{}</td><td>{:.1}%</td><td>{}</td><td>{:.3}</td><td>{:.3}</td><td>{:.1}</td></tr>",
                    arm,
                    mean(&te),
                    ss(&te, 4),
                    mean(&ab),
                    ss(&ab, 4),
                    100.0 * mean(&fr) / t1::H as f64,
                    ss(&fr, 0),
                    mean(&rs.iter().map(|r| r.out.prec).collect::<Vec<_>>()),
                    mean(&rs.iter().map(|r| r.out.rec).collect::<Vec<_>>()),
                    mean(&rs.iter().map(|r| r.out.flips as f64).collect::<Vec<_>>())
                );
            }
            h += "</table>";
        }
    }
    for &noise in NOISES.iter() {
        let ser: Vec<Series> = RULES
            .iter()
            .enumerate()
            .map(|(i, a)| Series { name: a.to_string(), color: PALETTE[(i + 1) % 16].into(), pts: curve1(&sel1(t1r, true, noise, a), &|r| r.frozen as f64 / t1::H as f64), dashed: false })
            .collect();
        h += &line_chart(&format!("T1 planted, noise {noise}: fraction frozen over training (truth 0.875)"), "training step", "fraction frozen", &ser, false);
        let mut ser = Vec::new();
        for (i, a) in RULES.iter().enumerate() {
            let rs = sel1(t1r, true, noise, a);
            ser.push(Series { name: format!("{a} precision"), color: PALETTE[(i + 1) % 16].into(), pts: curve1(&rs, &|r| r.prec), dashed: false });
            ser.push(Series { name: format!("{a} recall"), color: PALETTE[(i + 1) % 16].into(), pts: curve1(&rs, &|r| r.rec), dashed: true });
        }
        h += &line_chart(&format!("T1 planted, noise {noise}: precision (solid) and recall (dashed)"), "training step", "precision / recall", &ser, false);
    }
    {
        let mut ser = Vec::new();
        for (i, arm) in T1_ARMS.iter().enumerate() {
            let pts: Vec<(f64, f64)> = NOISES.iter().map(|&n| (n as f64, mean(&sel1(t1r, true, n, arm).iter().map(|r| r.out.final_abl).collect::<Vec<_>>()))).collect();
            ser.push(Series { name: arm.to_string(), color: PALETTE[i % 16].into(), pts, dashed: arm.starts_with('d') || arm.starts_with('e') });
        }
        h += &line_chart("T1 planted: test MSE with frozen units REMOVED vs label noise (mean of 5 seeds)", "label noise sigma", "test MSE (removed)", &ser, true);
    }

    // ---------- T2 ----------
    h += "<h2>T2 stress on bytes, round 2</h2><p class='cap'>Same model, data, batches and optimizer as round 1. S1 = NLL minus the model's own predictive entropy at that position (confidently wrong). S2 = NLL minus the leave-one-out trigram count model built on the training slice (what is easy is subtracted). Gate: S above its running mean (EMA 0.01). 'select' trains only on gated samples; 'add' does the uniform step on all 32 and then one extra step on the gated samples (nothing dropped). Random-paired arms use the same per-step counts. 'Uniform at equal backward passes' reads the uniform validation curve at this arm's number of sample-backward passes (constant learning rate, so a shorter uniform run is a prefix); '-' = beyond the uniform run, not comparable.</p>";
    let unif: Vec<Vec<(f64, f64)>> = sel2(sr, "T2", "a_uniform").iter().map(|r| r.out.points.iter().map(|p| (p.contrib as f64, p.bpb)).collect()).collect();
    h += "<table><tr><th>arm</th><th>final bpb mean (equal steps)</th><th>per seed</th><th>sample-backward passes</th><th>uniform at equal passes (per seed, 8192-position curve)</th><th>arm minus uniform at equal passes</th></tr>";
    for arm in T2_ARMS {
        let rs = sel2(sr, "T2", arm);
        let fb: Vec<f64> = rs.iter().map(|r| r.out.final_bpb).collect();
        let co: Vec<f64> = rs.iter().map(|r| r.out.contrib as f64).collect();
        let ueq: Vec<f64> = rs.iter().enumerate().map(|(i, r)| interp(&unif[i], r.out.contrib as f64)).collect();
        let sub: Vec<f64> = rs.iter().map(|r| r.out.points.last().unwrap().bpb).collect();
        let diff: Vec<f64> = sub.iter().zip(&ueq).map(|(a, b)| a - b).collect();
        let _ = write!(h, "<tr><td>{}</td><td>{:.4}</td><td>{}</td><td>{:.0}</td><td>{}</td><td>{:+.4}</td></tr>", arm, mean(&fb), ss(&fb, 4), mean(&co), ss(&ueq, 4), mean(&diff));
    }
    h += "</table><h3>Paired comparisons (final bpb on the full validation slice, lower is better)</h3><table><tr><th>comparison</th><th>difference per seed (first minus second)</th><th>mean</th><th>seeds where the first is better</th></tr>";
    for (a, b) in [
        ("S1_select", "S1_select_random_paired"),
        ("S2_select", "S2_select_random_paired"),
        ("S1_add", "S1_add_random_paired"),
        ("S2_add", "S2_add_random_paired"),
        ("S1_add", "a_uniform"),
        ("S2_add", "a_uniform"),
        ("S3_alarm", "a_uniform"),
    ] {
        let ra = sel2(sr, "T2", a);
        let rb = sel2(sr, "T2", b);
        let d: Vec<f64> = ra.iter().zip(&rb).map(|(x, y)| x.out.final_bpb - y.out.final_bpb).collect();
        let wins = d.iter().filter(|x| **x < 0.0).count();
        let _ = write!(h, "<tr><td>{a} vs {b}</td><td>{}</td><td>{:+.4}</td><td>{}/{}</td></tr>", ss(&d, 4), mean(&d), wins, d.len());
    }
    h += "</table>";
    let mut s1 = Vec::new();
    let mut s2 = Vec::new();
    for (i, arm) in T2_ARMS.iter().enumerate() {
        let rs = sel2(sr, "T2", arm);
        let dashed = arm.contains("random");
        s1.push(Series { name: arm.to_string(), color: PALETTE[i % 16].into(), pts: curve2(&rs, &|p| p.step as f64, &|p| p.bpb).into_iter().filter(|p| p.0 > 0.0).collect(), dashed });
        s2.push(Series { name: arm.to_string(), color: PALETTE[i % 16].into(), pts: curve2(&rs, &|p| p.contrib as f64, &|p| p.bpb).into_iter().filter(|p| p.0 > 0.0).collect(), dashed });
    }
    h += &line_chart("T2 round 2: validation bits/byte vs training step (mean of 5 seeds)", "training step", "bits per byte", &s1, false);
    h += &line_chart("T2 round 2: validation bits/byte vs sample-backward passes (equal backward work)", "sample-backward passes", "bits per byte", &s2, false);

    // calibration
    h += "<h3>Is the alarm calibrated? Correlation of each signal with learnability</h3><p class='cap'>Uniform arm, 128 held training positions at steps 1000, 5000 and 15000. For each position: one plain SGD step (eta 0.1) on that position alone from the current weights; 'self_drop' = drop of that position's own loss, 'val_drop' = drop of the mean loss on 256 validation positions (does learning this sample help other text?). Spearman rank correlation, mean over 5 seeds, per seed in brackets.</p><table><tr><th>signal</th><th>target</th><th>step 1000</th><th>step 5000</th><th>step 15000</th></tr>";
    let ur = sel2(sr, "T2", "a_uniform");
    for sig in ["NLL", "S1", "S2"] {
        for tg in ["self_drop", "val_drop"] {
            let mut cells = Vec::new();
            for st in [1000usize, 5000, 15000] {
                let v: Vec<f64> = ur.iter().filter_map(|r| r.out.calib.iter().find(|c| c.step == st && c.signal == sig && c.target == tg).map(|c| c.spearman)).collect();
                cells.push(format!("{:+.3} [{}]", mean(&v), ss(&v, 2)));
            }
            let _ = write!(h, "<tr><td>{sig}</td><td>{tg}</td><td>{}</td><td>{}</td><td>{}</td></tr>", cells[0], cells[1], cells[2]);
        }
    }
    h += "</table>";
    {
        let rs = sel2(sr, "T2", "S3_alarm");
        let st: Vec<f64> = rs.iter().map(|r| r.out.alarm_steps as f64).collect();
        let on: Vec<f64> = rs.iter().map(|r| r.out.alarm_onsets as f64).collect();
        let _ = write!(h, "<p class='cap'><b>False alarms without a shift (T2, S3 alarm arm):</b> steps with boosted learning rate per seed {} (of 15,000), alarm onsets per seed {}.</p>", ss(&st, 0), ss(&on, 0));
    }

    // ---------- T3 ----------
    h += "<h2>T3 shift (upper-cased stream from step 6001), round 2</h2><p class='cap'>S3: z = (batch loss - slow EMA mean) / slow EMA std (alpha 0.002), smoothed z_s = EMA 0.1 of z; learning-rate multiplier m = clamp(1 + 0.5 (z_s - 2), 1, 3) after step 500. Replay control: the alarm run's own multiplier sequence circularly shifted by a random offset (same boost total, wrong times). S2 reference here is built on the original and the upper-cased training slices. Recovery = first evaluation (every 200 steps) where bpb on the upper-cased validation slice is at or below the COMMON bar = uniform's pre-shift bpb on the original slice, same seed.</p>";
    h += "<table><tr><th>arm</th><th>steps to recover per seed</th><th>bpb upper val at +200 / +1000 / +3000 (mean)</th><th>final bpb upper (full) mean</th><th>per seed</th><th>alarm steps before / after the shift</th></tr>";
    let bars: Vec<f64> = sel2(sr, "T3", "a_uniform").iter().map(|r| r.out.points.iter().find(|p| p.step == 6000).unwrap().bpb).collect();
    for arm in T3_ARMS {
        let rs = sel2(sr, "T3", arm);
        let rec: Vec<String> = rs
            .iter()
            .enumerate()
            .map(|(i, r)| r.out.points.iter().filter(|p| p.step > 6000).find(|p| p.bpb_shift <= bars[i]).map(|p| format!("{}", p.step - 6000)).unwrap_or("never".into()))
            .collect();
        let at = |dt: usize| mean(&rs.iter().map(|r| r.out.points.iter().find(|p| p.step == 6000 + dt).unwrap().bpb_shift).collect::<Vec<_>>());
        let fin: Vec<f64> = rs.iter().map(|r| r.out.final_bpb_shift).collect();
        let pre: Vec<f64> = rs.iter().map(|r| r.out.alarm_steps_pre_shift as f64).collect();
        let post: Vec<f64> = rs.iter().map(|r| (r.out.alarm_steps - r.out.alarm_steps_pre_shift) as f64).collect();
        let _ = write!(
            h,
            "<tr><td>{}</td><td>{}</td><td>{:.3} / {:.3} / {:.3}</td><td>{:.4}</td><td>{}</td><td>{}</td></tr>",
            arm,
            rec.join(" / "),
            at(200),
            at(1000),
            at(3000),
            mean(&fin),
            ss(&fin, 4),
            if arm == "S3_alarm" { format!("{} | {}", ss(&pre, 0), ss(&post, 0)) } else { "-".into() }
        );
    }
    h += "</table>";
    let mut ser = Vec::new();
    for (i, arm) in T3_ARMS.iter().enumerate() {
        let rs = sel2(sr, "T3", arm);
        ser.push(Series { name: arm.to_string(), color: PALETTE[i % 16].into(), pts: curve2(&rs, &|p| p.step as f64, &|p| p.bpb_shift).into_iter().filter(|p| p.0 >= 5000.0).collect(), dashed: arm.contains("random") });
    }
    h += &line_chart("T3 round 2: bits/byte on the upper-cased validation slice around the shift (mean of 5 seeds)", "training step", "bits per byte (upper val)", &ser, false);
    let mut ser = Vec::new();
    for (i, arm) in ["S3_alarm", "S3_alarm_replay_random_times"].iter().enumerate() {
        for r in sel2(sr, "T3", arm).iter().take(3) {
            ser.push(Series { name: format!("{arm} seed {}", r.seed), color: PALETTE[1 + i * 3 + r.seed as usize].into(), pts: r.out.points.iter().map(|p| (p.step as f64, p.mult)).collect(), dashed: i == 1 });
        }
    }
    h += &line_chart("T3: learning-rate multiplier at each evaluation point (alarm vs its random-time replay, seeds 0-2)", "training step", "lr multiplier", &ser, false);
    h += "</body></html>";
    std::fs::write(format!("{OUT}/report.html"), h).unwrap();
}
