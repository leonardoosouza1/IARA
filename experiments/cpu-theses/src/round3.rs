//! Round 3 battery: RIC in its native role (G3 count, G4 greedy selection, G5 stopping) and S2 follow-ups.

use crate::plot::{line_chart, Series, PALETTE};
use crate::{t1, t2, t2b, DATA};
use std::fmt::Write as _;
use std::sync::Mutex;
use std::time::Instant;

/// Output directory of round 3.
pub const OUT: &str = "/media/llm-data/universe-runs/brasa-cpu-teses-1215/round3";
const NOISES: [f32; 3] = [0.1, 0.5, 1.0];
/// Forward cost as a fraction of one forward+backward sample-step (backward assumed 2x forward).
const FWD: f64 = 1.0 / 3.0;
const BWD: f64 = 2.0 / 3.0;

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
    T2 { seed: u64, full: bool },
    T3 { seed: u64 },
}

fn logln(log: &Mutex<std::fs::File>, s: &str) {
    use std::io::Write;
    let mut f = log.lock().unwrap();
    let _ = writeln!(f, "{}", s);
    let _ = f.flush();
}

fn t1_arms(planted: bool) -> Vec<t1::Arm> {
    let mut v = vec![t1::Arm::None, t1::Arm::FreezeAll];
    if planted {
        v.push(t1::Arm::Oracle);
    }
    for rank in [0u8, 1] {
        for crit in [0u8, 1, 2, 3] {
            v.push(t1::Arm::Count { rank, crit });
        }
    }
    for crit in [0u8, 1, 2, 3] {
        v.push(t1::Arm::Greedy { crit });
    }
    v.push(t1::Arm::StopRic);
    v.push(t1::Arm::StopPatience);
    v
}

fn t1_cell(planted: bool, noise: f32, seed: u64, log: &Mutex<std::fs::File>) -> Vec<T1Res> {
    let cfg = t1::Cfg::new(noise, seed, planted);
    let d = t1::make_data(&cfg);
    let mut res = Vec::new();
    for arm in t1_arms(planted) {
        let o = t1::run(&cfg, &d, &arm, 250);
        logln(
            log,
            &format!(
                "T1 planted={} noise={} seed={} arm={} kept={:.5} removed={:.5} k={} prec={:.3} rec={:.3} stop={}",
                planted,
                noise,
                seed,
                arm.label(),
                o.final_test,
                o.final_abl,
                t1::H - o.final_frozen,
                o.prec,
                o.rec,
                o.stop_step
            ),
        );
        res.push(T1Res { planted, noise, seed, arm: arm.label(), out: o });
    }
    res
}

fn scfg(seed: u64, shift: bool) -> t2b::Cfg {
    if shift {
        t2b::Cfg { seed, steps: 12000, batch: 32, lr: 2e-3, eval_every: 200, eval_n: 4096, shift_at: Some(6000), ema: 0.01, calib_at: vec![] }
    } else {
        t2b::Cfg { seed, steps: 15000, batch: 32, lr: 2e-3, eval_every: 500, eval_n: 8192, shift_at: None, ema: 0.01, calib_at: vec![] }
    }
}

fn stress_job(c: &t2::Corpus, refm: &t2b::RefModel, exp: &'static str, seed: u64, full: bool, log: &Mutex<std::fs::File>) -> Vec<SRes> {
    use t2b::{Arm, Sig};
    let cfg = scfg(seed, exp == "T3");
    let mut res = Vec::new();
    let mut go = |arm: Arm, res: &mut Vec<SRes>| -> Vec<u16> {
        let o = t2b::run(&cfg, c, refm, &arm);
        logln(log, &format!("{} seed={} arm={} final_bpb={:.5} final_bpb_upper={:.5} passes={}", exp, seed, arm.label(), o.final_bpb, o.final_bpb_shift, o.contrib));
        let cnt = o.counts.clone();
        res.push(SRes { exp, seed, arm: arm.label(), out: o });
        cnt
    };
    go(Arm::Uniform, &mut res);
    if exp == "T2" {
        let cnt = go(Arm::Sel(Sig::S2), &mut res);
        go(Arm::SelRandom(Sig::S2, cnt), &mut res);
        if full {
            let cnt = go(Arm::Sel(Sig::S2Online), &mut res);
            go(Arm::SelRandom(Sig::S2Online, cnt), &mut res);
            for w in [2.0f32, 3.0] {
                let cnt = go(Arm::Weight(Sig::S2, w), &mut res);
                go(Arm::WeightRandom(Sig::S2, w, cnt), &mut res);
            }
        }
    } else {
        let cnt = go(Arm::Sel(Sig::S2Online), &mut res);
        go(Arm::SelRandom(Sig::S2Online, cnt), &mut res);
        let cnt = go(Arm::Weight(Sig::S2Online, 2.0), &mut res);
        go(Arm::WeightRandom(Sig::S2Online, 2.0, cnt), &mut res);
        let cnt = go(Arm::Add(Sig::S2Online), &mut res);
        go(Arm::AddRandom(Sig::S2Online, cnt), &mut res);
    }
    res
}

/// Run round 3.
pub fn run_round3() {
    let t0 = Instant::now();
    std::fs::create_dir_all(OUT).unwrap();
    let log = Mutex::new(std::fs::File::create(format!("{OUT}/run.log")).unwrap());
    let corpus = t2::load(DATA);
    let ref2 = t2b::RefModel::build(&[&corpus.train]);
    let mut jobs = Vec::new();
    for s in 0..5 {
        jobs.push(Job::T2 { seed: s, full: true });
    }
    for s in 0..5 {
        jobs.push(Job::T3 { seed: s });
    }
    for s in 5..8 {
        jobs.push(Job::T2 { seed: s, full: false });
    }
    for planted in [true, false] {
        for ni in 0..3 {
            for s in 0..5 {
                jobs.push(Job::T1 { planted, ni, seed: s });
            }
        }
    }
    let njobs = jobs.len();
    let queue = Mutex::new(jobs.into_iter().rev().collect::<Vec<_>>());
    let t1r: Mutex<Vec<T1Res>> = Mutex::new(Vec::new());
    let sr: Mutex<Vec<SRes>> = Mutex::new(Vec::new());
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
                    Job::T2 { seed, full } => {
                        let r = stress_job(&corpus, &ref2, "T2", seed, full, &log);
                        sr.lock().unwrap().extend(r);
                    }
                    Job::T3 { seed } => {
                        let r = stress_job(&corpus, &ref2, "T3", seed, true, &log);
                        sr.lock().unwrap().extend(r);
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
    write_csv(&t1r, &sr);
    write_report(&t1r, &sr, wall);
    logln(&log, &format!("done wall {:.1}s", wall));
}

fn write_csv(t1r: &[T1Res], sr: &[SRes]) {
    let mut s = String::from("experiment,variant,noise,seed,arm,step,metric,value\n");
    for r in t1r {
        let v = if r.planted { "planted" } else { "random_init" };
        for row in &r.out.rows {
            for (m, val) in [
                ("units_kept", (t1::H - row.frozen) as f64),
                ("precision", row.prec),
                ("recall", row.rec),
                ("test_mse_frozen_kept", row.test),
                ("test_mse_frozen_removed", row.test_abl),
            ] {
                let _ = writeln!(s, "T1,{},{},{},{},{},{},{}", v, r.noise, r.seed, r.arm, row.step, m, val);
            }
        }
        let _ = writeln!(s, "T1,{},{},{},{},{},stop_step,{}", v, r.noise, r.seed, r.arm, 6000, r.out.stop_step);
    }
    for r in sr {
        for p in &r.out.points {
            let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_subset,{}", r.exp, r.seed, r.arm, p.step, p.bpb);
            let _ = writeln!(s, "{},bytes,0,{},{},{},sample_backward_passes_cum,{}", r.exp, r.seed, r.arm, p.step, p.contrib);
            let _ = writeln!(s, "{},bytes,0,{},{},{},compute_sample_steps,{}", r.exp, r.seed, r.arm, p.step, compute_of(&r.arm, p));
            if p.bpb_shift.is_finite() {
                let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_upper_subset,{}", r.exp, r.seed, r.arm, p.step, p.bpb_shift);
            }
        }
        let last = r.out.points.last().unwrap().step;
        let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_full_final,{}", r.exp, r.seed, r.arm, last, r.out.final_bpb);
        if r.out.final_bpb_shift.is_finite() {
            let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_upper_full_final,{}", r.exp, r.seed, r.arm, last, r.out.final_bpb_shift);
        }
    }
    std::fs::write(format!("{OUT}/results.csv"), s).unwrap();
}

/// Compute in sample-steps (forward 1/3, backward 2/3). Select arms forward all 32 samples to score them and
/// backward only the selected; random controls with real skipping need neither scores nor forwards of the rest.
fn compute_of(arm: &str, p: &t2b::Point) -> f64 {
    if arm.ends_with("_select") {
        p.step as f64 * 32.0 * FWD + p.contrib as f64 * BWD
    } else {
        p.contrib as f64 * (FWD + BWD)
    }
}

fn mean(v: &[f64]) -> f64 {
    let f: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
    if f.is_empty() { f64::NAN } else { f.iter().sum::<f64>() / f.len() as f64 }
}

fn ss(v: &[f64], p: usize) -> String {
    v.iter().map(|x| if x.is_finite() { format!("{:.*}", p, x) } else { "-".into() }).collect::<Vec<_>>().join(" / ")
}

fn interp(curve: &[(f64, f64)], x: f64) -> f64 {
    if curve.is_empty() || x < curve[0].0 {
        return f64::NAN;
    }
    for w in curve.windows(2) {
        if x <= w[1].0 {
            let t = (x - w[0].0) / (w[1].0 - w[0].0).max(1e-12);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    f64::NAN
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

fn curve2(rs: &[&SRes], xf: &dyn Fn(&SRes, &t2b::Point) -> f64, yf: &dyn Fn(&t2b::Point) -> f64) -> Vec<(f64, f64)> {
    if rs.is_empty() {
        return vec![];
    }
    (0..rs[0].out.points.len())
        .map(|i| (mean(&rs.iter().map(|r| xf(r, &r.out.points[i])).collect::<Vec<_>>()), mean(&rs.iter().map(|r| yf(&r.out.points[i])).collect::<Vec<_>>())))
        .collect()
}

const SEL_ARMS: [&str; 13] = [
    "f_oracle",
    "G3_magnitude_RIC",
    "G3_magnitude_RIC_true_sigma2",
    "G3_magnitude_AIC",
    "G3_magnitude_no_penalty",
    "G3_heldout_ablation_RIC",
    "G3_heldout_ablation_RIC_true_sigma2",
    "G3_heldout_ablation_AIC",
    "G3_heldout_ablation_no_penalty",
    "G4_greedy_RIC",
    "G4_greedy_RIC_true_sigma2",
    "G4_greedy_AIC",
    "G4_greedy_no_penalty",
];
const STOP_ARMS: [&str; 4] = ["a_none", "h_freeze_all_early_stop_control", "G5_ric_stop", "patience_stop_control"];

fn write_report(t1r: &[T1Res], sr: &[SRes], wall: f64) {
    let mut h = String::new();
    h += "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>BRASA CPU screening round 3</title><style>\
body{background:#0e0f12;color:#eaeaea;font-family:system-ui,sans-serif;max-width:1300px;margin:24px auto;padding:0 16px;line-height:1.45}\
h1,h2,h3{color:#fff}table{border-collapse:collapse;margin:10px 0;font-size:13px}td,th{border:1px solid #444;padding:4px 8px;text-align:right}\
th{background:#1d2027;color:#fff}td:first-child,th:first-child{text-align:left}.cap{color:#cfd3da;font-size:14px;max-width:1000px}\
.box{background:#171a20;border-left:4px solid #ffd54f;padding:8px 14px;margin:12px 0}.ok{color:#81c784}.bad{color:#ff6b6b}</style></head><body>";
    h += "<h1>BRASA CPU screening, round 3: RIC in its native role, and S2 follow-ups</h1>";
    let _ = write!(h, "<p class='cap'>Toy CPU screening. 5 seeds for T1 and T3, 5-8 for T2. Wall time {:.0} s on 4 threads.</p>", wall);
    h += "<!--FINDINGS-->";

    // ---- T1 selection ----
    h += "<h2>T1: RIC chooses HOW MANY units (G3, G4)</h2><p class='cap'>At each evaluation (every 500 steps after step 1000) the units are ranked and k* is chosen on the 512 extra noisy held-out samples: k* = argmin SSE(k) + pen*k, SSE summed over samples and the 4 outputs. pen = 2 s2 ln(256) (RIC), 2 s2 (AIC) or 0. s2 = residual variance per output element of the full model on the held-out samples; 'true_sigma2' uses the planted noise variance. G3 ranks by magnitude ||w_in||*||w_out|| or by held-out ablation; G4 adds units greedily by held-out SSE reduction with the trained output weights fixed, stopping when the best reduction is below pen. Units outside the selection are frozen and are removed for the 'removed' column. Truth: 32 useful units (planted variant).</p>";
    h += "<table><tr><th>arm (planted)</th><th>k* noise 0.1, per seed</th><th>k* noise 0.5</th><th>k* noise 1.0</th><th>mean |k*-32| (0.1 / 0.5 / 1.0)</th><th>removed test MSE (0.1 / 0.5 / 1.0)</th><th>pass?</th></tr>";
    let oracle_rm: Vec<f64> = NOISES.iter().map(|&n| mean(&sel1(t1r, true, n, "f_oracle").iter().map(|r| r.out.final_abl).collect::<Vec<_>>())).collect();
    for arm in SEL_ARMS {
        let mut ks = Vec::new();
        let mut dev = Vec::new();
        let mut rm = Vec::new();
        let mut pass = arm != "f_oracle";
        for (ni, &n) in NOISES.iter().enumerate() {
            let rs = sel1(t1r, true, n, arm);
            let k: Vec<f64> = rs.iter().map(|r| (t1::H - r.out.final_frozen) as f64).collect();
            let dv = mean(&k.iter().map(|x| (x - 32.0).abs()).collect::<Vec<_>>());
            let r = mean(&rs.iter().map(|r| r.out.final_abl).collect::<Vec<_>>());
            if dv > 4.0 || r > 1.2 * oracle_rm[ni] {
                pass = false;
            }
            ks.push(ss(&k, 0));
            dev.push(format!("{dv:.1}"));
            rm.push(format!("{r:.4}"));
        }
        let _ = write!(
            h,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td class='{}'>{}</td></tr>",
            arm,
            ks[0],
            ks[1],
            ks[2],
            dev.join(" / "),
            rm.join(" / "),
            if pass { "ok" } else { "bad" },
            if arm == "f_oracle" { "reference" } else if pass { "PASS" } else { "FAIL" }
        );
    }
    h += "</table><p class='cap'>Pass bar used here: mean |k*-32| &le; 4 and removed test MSE within 20% of the oracle's, at all three noise levels.</p>";
    // random-init table
    h += "<h3>Random-init student (no planted truth): k* and removed test MSE</h3><table><tr><th>arm</th><th>k* (0.1 / 0.5 / 1.0, seed means)</th><th>removed MSE (0.1 / 0.5 / 1.0)</th><th>no-pruning test MSE (0.1 / 0.5 / 1.0)</th></tr>";
    let none_r: Vec<String> = NOISES.iter().map(|&n| format!("{:.4}", mean(&sel1(t1r, false, n, "a_none").iter().map(|r| r.out.final_test).collect::<Vec<_>>()))).collect();
    for arm in SEL_ARMS.iter().skip(1) {
        let k: Vec<String> = NOISES.iter().map(|&n| format!("{:.0}", mean(&sel1(t1r, false, n, arm).iter().map(|r| (t1::H - r.out.final_frozen) as f64).collect::<Vec<_>>()))).collect();
        let rm: Vec<String> = NOISES.iter().map(|&n| format!("{:.4}", mean(&sel1(t1r, false, n, arm).iter().map(|r| r.out.final_abl).collect::<Vec<_>>()))).collect();
        let _ = write!(h, "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>", arm, k.join(" / "), rm.join(" / "), none_r.join(" / "));
    }
    h += "</table>";
    for &n in NOISES.iter() {
        let ser: Vec<Series> = SEL_ARMS
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, a)| Series { name: a.to_string(), color: PALETTE[i % 16].into(), pts: curve1(&sel1(t1r, true, n, a), &|r| (t1::H - r.frozen) as f64).into_iter().filter(|p| p.0 > 1000.0).collect(), dashed: a.contains("no_penalty") || a.contains("AIC") })
            .collect();
        h += &line_chart(&format!("T1 planted, noise {n}: units kept k* at each evaluation (truth 32; mean of 5 seeds)"), "training step", "k* (units kept)", &ser, true);
    }
    {
        let ser: Vec<Series> = SEL_ARMS
            .iter()
            .enumerate()
            .map(|(i, a)| Series { name: a.to_string(), color: PALETTE[i % 16].into(), pts: NOISES.iter().map(|&n| (n as f64, mean(&sel1(t1r, true, n, a).iter().map(|r| r.out.final_abl).collect::<Vec<_>>()))).collect(), dashed: a.contains("no_penalty") || a.contains("AIC") })
            .collect();
        h += &line_chart("T1 planted: test MSE with unselected units REMOVED vs label noise", "label noise sigma", "test MSE (removed)", &ser, true);
    }

    // ---- T1 stopping ----
    h += "<h2>T1: G5, RIC as a 'still learning?' detector (when to stop the whole layer)</h2><p class='cap'>Held-out MSE on the 512 extra noisy samples every 50 steps. From step 1000, at every check: I = mean of the previous 10 checks minus mean of the last 10; noise variance per check s2 = Var(first differences over the last 20 checks)/2; Var(I) = 2 s2/10; W = number of tests so far. Stop (freeze the whole layer) iff I &le; 0 or I^2 &le; 2 Var(I) ln(max(W,2)). Patience control: stop when the held-out MSE has not set a new minimum for 10 checks (500 steps). Oracle: the step with the lowest test MSE in the no-pruning run (1000-sample test estimate every 250 steps). Compute saved = 1 - stop step / 6000 (training steps that would be skipped).</p>";
    for planted in [true, false] {
        let _ = write!(h, "<h3>{} student</h3><table><tr><th>noise</th><th>train to end: test MSE</th><th>oracle stop: step / test MSE (means)</th><th>freeze all at 1500 (round-1 control)</th><th>G5 stop step per seed</th><th>G5 test MSE (mean, per seed)</th><th>patience stop step per seed</th><th>patience test MSE</th><th>compute saved G5 / patience</th></tr>", if planted { "Planted" } else { "Random-init" });
        for &n in NOISES.iter() {
            let a = sel1(t1r, planted, n, "a_none");
            let or_step: Vec<f64> = a.iter().map(|r| r.out.rows.iter().min_by(|x, y| x.test.partial_cmp(&y.test).unwrap()).unwrap().step as f64).collect();
            let or_mse: Vec<f64> = a.iter().map(|r| r.out.rows.iter().map(|x| x.test).fold(f64::MAX, f64::min)).collect();
            let hh = sel1(t1r, planted, n, "h_freeze_all_early_stop_control");
            let g = sel1(t1r, planted, n, "G5_ric_stop");
            let p = sel1(t1r, planted, n, "patience_stop_control");
            let gs: Vec<f64> = g.iter().map(|r| r.out.stop_step as f64).collect();
            let ps: Vec<f64> = p.iter().map(|r| r.out.stop_step as f64).collect();
            let gm: Vec<f64> = g.iter().map(|r| r.out.final_test).collect();
            let pm: Vec<f64> = p.iter().map(|r| r.out.final_test).collect();
            let saved = |v: &[f64]| mean(&v.iter().map(|s| if *s > 0.0 { 1.0 - s / 6000.0 } else { 0.0 }).collect::<Vec<_>>());
            let _ = write!(
                h,
                "<tr><td>{}</td><td>{:.4}</td><td>{:.0} / {:.4}</td><td>{:.4}</td><td>{}</td><td>{:.4} ({})</td><td>{}</td><td>{:.4}</td><td>{:.0}% / {:.0}%</td></tr>",
                n,
                mean(&a.iter().map(|r| r.out.final_test).collect::<Vec<_>>()),
                mean(&or_step),
                mean(&or_mse),
                mean(&hh.iter().map(|r| r.out.final_test).collect::<Vec<_>>()),
                ss(&gs, 0),
                mean(&gm),
                ss(&gm, 4),
                ss(&ps, 0),
                mean(&pm),
                100.0 * saved(&gs),
                100.0 * saved(&ps)
            );
        }
        h += "</table>";
    }
    {
        let mut ser = Vec::new();
        for (i, a) in STOP_ARMS.iter().enumerate() {
            ser.push(Series { name: a.to_string(), color: PALETTE[i % 16].into(), pts: curve1(&sel1(t1r, true, 0.5, a), &|r| r.test), dashed: false });
        }
        h += &line_chart("T1 planted, noise 0.5: test MSE over training for the stopping rules (flat after the stop)", "training step", "test MSE", &ser, true);
    }

    // ---- T2 ----
    h += "<h2>T2: S2 follow-ups on bytes</h2><p class='cap'>Same model, data, batches and optimizer as rounds 1-2. S2 = NLL minus a trigram reference NLL; 'S2' uses the leave-one-out reference built up front on the training slice, 'S2online' a reference that only counts samples already seen in the stream (scored before being added). 'weightW': one step on all 32 samples, gated samples weighted W, others 1, normalised by the weight sum; its random control up-weights the same number of random samples. Final bpb on the full validation slice; lower is better.</p>";
    h += "<table><tr><th>arm</th><th>seeds</th><th>final bpb mean</th><th>per seed</th></tr>";
    let t2_arms = [
        "a_uniform",
        "S2_select",
        "S2_select_random_paired",
        "S2online_select",
        "S2online_select_random_paired",
        "S2_weight2",
        "S2_weight2_random_paired",
        "S2_weight3",
        "S2_weight3_random_paired",
    ];
    for a in t2_arms {
        let rs = sel2(sr, "T2", a);
        let v: Vec<f64> = rs.iter().map(|r| r.out.final_bpb).collect();
        let _ = write!(h, "<tr><td>{}</td><td>{}</td><td>{:.4}</td><td>{}</td></tr>", a, v.len(), mean(&v), ss(&v, 4));
    }
    h += "</table><h3>Paired comparisons (first minus second, final bpb, negative = first is better)</h3><table><tr><th>comparison</th><th>per seed</th><th>mean</th><th>seeds where the first wins</th></tr>";
    for (a, b) in [
        ("S2_select", "S2_select_random_paired"),
        ("S2online_select", "S2online_select_random_paired"),
        ("S2online_select", "S2_select"),
        ("S2_weight2", "S2_weight2_random_paired"),
        ("S2_weight3", "S2_weight3_random_paired"),
        ("S2_weight2", "a_uniform"),
        ("S2_weight3", "a_uniform"),
        ("S2_select", "a_uniform"),
    ] {
        let ra = sel2(sr, "T2", a);
        let rb = sel2(sr, "T2", b);
        let d: Vec<f64> = ra.iter().filter_map(|x| rb.iter().find(|y| y.seed == x.seed).map(|y| x.out.final_bpb - y.out.final_bpb)).collect();
        let wins = d.iter().filter(|x| **x < 0.0).count();
        let _ = write!(h, "<tr><td>{a} vs {b}</td><td>{}</td><td>{:+.4}</td><td>{}/{}</td></tr>", ss(&d, 4), mean(&d), wins, d.len());
    }
    h += "</table>";
    // equal compute
    h += "<h3>S2 select at equal COMPUTE (forward = 1/3, backward = 2/3 of a sample-step)</h3><p class='cap'>S2 select forwards all 32 samples to score them and back-propagates only the gated ones. The random control is costed with real skipping (only the chosen samples are run). Uniform costs 1 per sample. For each evaluation point of S2 select, uniform's bpb is read at the same compute on its own curve (same seed, 8192 validation positions). The table lists the mean difference (S2 select minus uniform) per point; negative = S2 select ahead.</p>";
    let s2s = sel2(sr, "T2", "S2_select");
    let uni = sel2(sr, "T2", "a_uniform");
    let mut rows_ahead = String::from("<table><tr><th>S2 select step</th><th>compute (sample-steps, mean)</th><th>S2 select minus uniform at equal compute, per seed</th><th>mean</th><th>seeds ahead</th></tr>");
    if let Some(first) = s2s.first() {
        for i in 1..first.out.points.len() {
            let mut d = Vec::new();
            let mut comp = Vec::new();
            for r in &s2s {
                let Some(u) = uni.iter().find(|u| u.seed == r.seed) else { continue };
                let ucur: Vec<(f64, f64)> = u.out.points.iter().map(|p| (compute_of("a_uniform", p), p.bpb)).collect();
                let p = &r.out.points[i];
                let c = compute_of("S2_select", p);
                comp.push(c);
                d.push(p.bpb - interp(&ucur, c));
            }
            let ahead = d.iter().filter(|x| **x < 0.0).count();
            if i % 3 == 0 || i == first.out.points.len() - 1 {
                let _ = write!(rows_ahead, "<tr><td>{}</td><td>{:.0}</td><td>{}</td><td>{:+.4}</td><td>{}/{}</td></tr>", first.out.points[i].step, mean(&comp), ss(&d, 3), mean(&d), ahead, d.len());
            }
        }
    }
    rows_ahead += "</table>";
    h += &rows_ahead;
    {
        let mut ser = Vec::new();
        for (i, a) in ["a_uniform", "S2_select", "S2_select_random_paired", "S2online_select"].iter().enumerate() {
            let rs = sel2(sr, "T2", a);
            ser.push(Series { name: a.to_string(), color: PALETTE[i % 16].into(), pts: curve2(&rs, &|r, p| compute_of(&r.arm, p), &|p| p.bpb).into_iter().filter(|p| p.0 > 0.0).collect(), dashed: a.contains("random") });
        }
        h += &line_chart("T2: validation bits/byte vs compute (sample-steps; forward 1/3, backward 2/3)", "compute (sample-steps)", "bits per byte", &ser, false);
        let mut ser = Vec::new();
        for (i, a) in t2_arms.iter().enumerate() {
            let rs = sel2(sr, "T2", a);
            ser.push(Series { name: a.to_string(), color: PALETTE[i % 16].into(), pts: curve2(&rs, &|_, p| p.step as f64, &|p| p.bpb).into_iter().filter(|p| p.0 > 0.0).collect(), dashed: a.contains("random") });
        }
        h += &line_chart("T2: validation bits/byte vs training step", "training step", "bits per byte", &ser, false);
    }

    // ---- T3 ----
    h += "<h2>T3: shift with an ONLINE reference (no look-ahead)</h2><p class='cap'>Upper-cased stream from step 6001. The S2online reference only counts samples already seen, so before the shift it knows no upper-case text. Recovery = first evaluation (every 200 steps) where bpb on the upper-cased validation slice is at or below the COMMON bar = uniform's pre-shift bpb on the original slice, same seed.</p>";
    let t3_arms = ["a_uniform", "S2online_select", "S2online_select_random_paired", "S2online_weight2", "S2online_weight2_random_paired", "S2online_add", "S2online_add_random_paired"];
    let bars: Vec<(u64, f64)> = sel2(sr, "T3", "a_uniform").iter().map(|r| (r.seed, r.out.points.iter().find(|p| p.step == 6000).unwrap().bpb)).collect();
    h += "<table><tr><th>arm</th><th>steps to recover per seed</th><th>bpb upper at +200 / +1000 / +3000</th><th>final bpb upper (full), mean</th><th>per seed</th></tr>";
    for a in t3_arms {
        let rs = sel2(sr, "T3", a);
        let rec: Vec<String> = rs
            .iter()
            .map(|r| {
                let bar = bars.iter().find(|b| b.0 == r.seed).unwrap().1;
                r.out.points.iter().filter(|p| p.step > 6000).find(|p| p.bpb_shift <= bar).map(|p| format!("{}", p.step - 6000)).unwrap_or("never".into())
            })
            .collect();
        let at = |dt: usize| mean(&rs.iter().map(|r| r.out.points.iter().find(|p| p.step == 6000 + dt).unwrap().bpb_shift).collect::<Vec<_>>());
        let fin: Vec<f64> = rs.iter().map(|r| r.out.final_bpb_shift).collect();
        let _ = write!(h, "<tr><td>{}</td><td>{}</td><td>{:.3} / {:.3} / {:.3}</td><td>{:.4}</td><td>{}</td></tr>", a, rec.join(" / "), at(200), at(1000), at(3000), mean(&fin), ss(&fin, 4));
    }
    h += "</table>";
    {
        let mut ser = Vec::new();
        for (i, a) in t3_arms.iter().enumerate() {
            let rs = sel2(sr, "T3", a);
            ser.push(Series { name: a.to_string(), color: PALETTE[i % 16].into(), pts: curve2(&rs, &|_, p| p.step as f64, &|p| p.bpb_shift).into_iter().filter(|p| p.0 >= 5000.0).collect(), dashed: a.contains("random") });
        }
        h += &line_chart("T3 round 3: bits/byte on the upper-cased validation slice around the shift (mean of 5 seeds)", "training step", "bits per byte (upper val)", &ser, false);
    }
    h += "</body></html>";
    std::fs::write(format!("{OUT}/report.html"), h).unwrap();
}

/// Round 3b: the stopping rules with checks every 10 steps (first test at step 200), appended to the round-3 report.
pub fn run_round3b() {
    let t0 = Instant::now();
    let jobs: Vec<(bool, usize, u64)> = [true, false].iter().flat_map(|&p| (0..3).flat_map(move |ni| (0..5).map(move |s| (p, ni, s)))).collect();
    let queue = Mutex::new(jobs);
    let res: Mutex<Vec<(bool, f32, u64, String, usize, f64, f64)>> = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| loop {
                let job = { queue.lock().unwrap().pop() };
                let Some((planted, ni, seed)) = job else { break };
                let mut cfg = t1::Cfg::new(NOISES[ni], seed, planted);
                cfg.stop_every = 10;
                let d = t1::make_data(&cfg);
                let none = t1::run(&cfg, &d, &t1::Arm::None, 250);
                let best = none.rows.iter().map(|x| x.test).fold(f64::MAX, f64::min);
                for arm in [t1::Arm::StopRic, t1::Arm::StopPatience] {
                    let o = t1::run(&cfg, &d, &arm, 250);
                    res.lock().unwrap().push((planted, NOISES[ni], seed, arm.label(), o.stop_step, o.final_test, best));
                }
            });
        }
    });
    let mut r = res.into_inner().unwrap();
    r.sort_by(|a, b| (a.0, (a.1 * 10.0) as i32, a.3.clone(), a.2).cmp(&(b.0, (b.1 * 10.0) as i32, b.3.clone(), b.2)));
    let mut csv = String::from("variant,noise,seed,arm,stop_step,final_test_mse,oracle_best_test_mse\n");
    for x in &r {
        let _ = writeln!(csv, "{},{},{},{},{},{},{}", if x.0 { "planted" } else { "random_init" }, x.1, x.2, x.3, x.4, x.5, x.6);
    }
    std::fs::write(format!("{OUT}/g5_fine.csv"), csv).unwrap();
    let mut h = format!("<h2>T1 G5 re-run with checks every 10 steps (first test at step 200; patience = 10 checks = 100 steps)</h2><p class='cap'>The main G5 table above checks every 50 steps and cannot test before step 1000, later than the oracle stop (250-850). This re-run removes that floor. Wall {:.0} s.</p><table><tr><th>variant</th><th>noise</th><th>rule</th><th>stop step per seed</th><th>test MSE mean</th><th>per seed</th><th>oracle best test MSE (mean)</th><th>compute saved</th></tr>", t0.elapsed().as_secs_f64());
    for planted in [true, false] {
        for &n in NOISES.iter() {
            for arm in ["G5_ric_stop", "patience_stop_control"] {
                let v: Vec<&(bool, f32, u64, String, usize, f64, f64)> = r.iter().filter(|x| x.0 == planted && x.1 == n && x.3 == arm).collect();
                let st: Vec<f64> = v.iter().map(|x| x.4 as f64).collect();
                let te: Vec<f64> = v.iter().map(|x| x.5).collect();
                let ob: Vec<f64> = v.iter().map(|x| x.6).collect();
                let saved = mean(&st.iter().map(|s| if *s > 0.0 { 1.0 - s / 6000.0 } else { 0.0 }).collect::<Vec<_>>());
                let _ = write!(
                    h,
                    "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.4}</td><td>{}</td><td>{:.4}</td><td>{:.0}%</td></tr>",
                    if planted { "planted" } else { "random-init" },
                    n,
                    arm,
                    ss(&st, 0),
                    mean(&te),
                    ss(&te, 4),
                    mean(&ob),
                    100.0 * saved
                );
            }
        }
    }
    h += "</table>";
    let rep = std::fs::read_to_string(format!("{OUT}/report.html")).unwrap();
    std::fs::write(format!("{OUT}/report.html"), rep.replace("</body>", &format!("{h}</body>"))).unwrap();
}
