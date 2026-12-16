//! Full battery: T1 grid, T2 and T3 in a 4-thread job queue, then CSV + HTML report.

use crate::plot::{line_chart, Series, PALETTE};
use crate::{t1, t2, DATA};
use std::fmt::Write as _;
use std::sync::Mutex;
use std::time::Instant;

/// Output directory.
pub const OUT: &str = "/media/llm-data/universe-runs/brasa-cpu-teses-1215";
/// Label-noise levels (std of Gaussian noise added to training targets; clean teacher output std is about 0.75).
pub const NOISES: [f32; 3] = [0.1, 0.5, 1.0];
/// T1 seeds.
pub const T1_SEEDS: u64 = 5;
/// T2 seeds.
pub const T2_SEEDS: u64 = 5;
/// T3 seeds.
pub const T3_SEEDS: u64 = 3;

struct T1Res {
    planted: bool,
    noise: f32,
    seed: u64,
    arm: String,
    out: t1::RunOut,
}

struct T2Res {
    exp: &'static str,
    seed: u64,
    arm: String,
    out: t2::RunOut,
}

#[derive(Clone, Copy)]
enum Job {
    T1 { planted: bool, ni: usize, seed: u64 },
    T2 { seed: u64 },
    T3 { seed: u64 },
    Repeat,
}

/// T2 configuration.
pub fn t2_cfg(seed: u64) -> t2::Cfg {
    t2::Cfg { seed, steps: 15000, batch: 32, lr: 2e-3, eval_every: 500, eval_n: 8192, shift_at: None, ema: 0.01 }
}

/// T3 configuration (shift at half).
pub fn t3_cfg(seed: u64) -> t2::Cfg {
    t2::Cfg { seed, steps: 12000, batch: 32, lr: 2e-3, eval_every: 200, eval_n: 4096, shift_at: Some(6000), ema: 0.01 }
}

fn t1_cell(planted: bool, noise: f32, seed: u64, log: &Mutex<std::fs::File>) -> Vec<T1Res> {
    let cfg = t1::Cfg::new(noise, seed, planted);
    let d = t1::make_data(&cfg);
    let mut res = Vec::new();
    let mut arms = vec![t1::Arm::None, t1::Arm::Literal, t1::Arm::LossSigma, t1::Arm::Adapted, t1::Arm::FreezeAll, t1::Arm::Detrended];
    if planted {
        arms.push(t1::Arm::Oracle);
    }
    let mut lit_counts = Vec::new();
    let mut ad_counts = Vec::new();
    for arm in arms {
        let o = t1::run(&cfg, &d, &arm, 250);
        if matches!(arm, t1::Arm::Literal) {
            lit_counts = o.counts.clone();
        }
        if matches!(arm, t1::Arm::Adapted) {
            ad_counts = o.counts.clone();
        }
        res.push(T1Res { planted, noise, seed, arm: arm.label(), out: o });
    }
    let _ = ad_counts;
    let detr_counts = res.iter().find(|r| r.arm == "j_detrended_sigma_SUGGESTION").unwrap().out.counts.clone();
    let n_evals = (cfg.steps - cfg.warm) / cfg.period;
    for (counts, tag, kinds) in [(lit_counts, "b_literal", vec![1u8, 0]), (vec![t1::H - t1::KT; n_evals], "count224", vec![2u8, 1, 0]), (detr_counts, "j_detrended", vec![2u8, 1, 0])] {
        for kind in kinds {
            let arm = t1::Arm::Matched { kind, counts: counts.clone(), tag };
            let o = t1::run(&cfg, &d, &arm, 250);
            res.push(T1Res { planted, noise, seed, arm: arm.label(), out: o });
        }
    }
    {
        let mut f = log.lock().unwrap();
        for r in &res {
            let _ = writeln_file(
                &mut f,
                &format!(
                    "T1 planted={} noise={} seed={} arm={} test={:.5} abl={:.5} frozen={} prec={:.3} rec={:.3} flips={}",
                    planted, noise, seed, r.arm, r.out.final_test, r.out.final_abl, r.out.final_frozen, r.out.prec, r.out.rec, r.out.flips
                ),
            );
        }
    }
    res
}

fn writeln_file(f: &mut std::fs::File, s: &str) -> std::io::Result<()> {
    use std::io::Write;
    writeln!(f, "{}", s)?;
    f.flush()
}

fn t2_seed(c: &t2::Corpus, cfg: &t2::Cfg, exp: &'static str, log: &Mutex<std::fs::File>) -> Vec<T2Res> {
    let mut res = Vec::new();
    let sel = t2::run(cfg, c, &t2::Arm::Select);
    let counts = sel.counts.clone();
    for arm in [t2::Arm::Uniform, t2::Arm::Scale, t2::Arm::RandomPaired(counts.clone()), t2::Arm::Inverse, t2::Arm::Importance(counts)] {
        let o = t2::run(cfg, c, &arm);
        res.push(T2Res { exp, seed: cfg.seed, arm: arm.label().into(), out: o });
    }
    res.insert(2, T2Res { exp, seed: cfg.seed, arm: "c_select".into(), out: sel });
    let mut f = log.lock().unwrap();
    for r in &res {
        let _ = writeln_file(
            &mut f,
            &format!(
                "{} seed={} arm={} untrained={:.4} final_bpb={:.5} final_bpb_shift={:.5} contrib={} sel_frac={:.3}",
                exp, cfg.seed, r.arm, r.out.untrained_bpb, r.out.final_bpb, r.out.final_bpb_shift, r.out.contrib, r.out.mean_selected_frac
            ),
        );
    }
    res
}

/// Run everything and write results.csv, report.html, run.log.
pub fn run_all() {
    let t_start = Instant::now();
    std::fs::create_dir_all(OUT).unwrap();
    let log = Mutex::new(std::fs::File::create(format!("{OUT}/run.log")).unwrap());
    let corpus = t2::load(DATA);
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
    let t1res: Mutex<Vec<T1Res>> = Mutex::new(Vec::new());
    let t2res: Mutex<Vec<T2Res>> = Mutex::new(Vec::new());
    let repeat: Mutex<Option<(f64, f64, f64, usize)>> = Mutex::new(None);
    let done = Mutex::new(0usize);
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| loop {
                let job = { queue.lock().unwrap().pop() };
                let Some(job) = job else { break };
                match job {
                    Job::T1 { planted, ni, seed } => {
                        let r = t1_cell(planted, NOISES[ni], seed, &log);
                        t1res.lock().unwrap().extend(r);
                    }
                    Job::T2 { seed } => {
                        let r = t2_seed(&corpus, &t2_cfg(seed), "T2", &log);
                        t2res.lock().unwrap().extend(r);
                    }
                    Job::T3 { seed } => {
                        let r = t2_seed(&corpus, &t3_cfg(seed), "T3", &log);
                        t2res.lock().unwrap().extend(r);
                    }
                    Job::Repeat => {
                        let o = t2::run(&t2_cfg(0), &corpus, &t2::Arm::Uniform);
                        let cfg = t1::Cfg::new(0.5, 0, true);
                        let d = t1::make_data(&cfg);
                        let o1 = t1::run(&cfg, &d, &t1::Arm::Literal, 250);
                        *repeat.lock().unwrap() = Some((o.final_bpb, o.untrained_bpb, o1.final_test, o1.flips));
                    }
                }
                let mut dn = done.lock().unwrap();
                *dn += 1;
                let mut f = log.lock().unwrap();
                let _ = writeln_file(&mut f, &format!("progress {}/{} jobs, {:.0}s", *dn, njobs, t_start.elapsed().as_secs_f64()));
            });
        }
    });
    let wall = t_start.elapsed().as_secs_f64();
    let t1r = t1res.into_inner().unwrap();
    let t2r = t2res.into_inner().unwrap();
    let rep = repeat.into_inner().unwrap().unwrap();
    write_csv(&t1r, &t2r);
    write_report(&t1r, &t2r, rep, wall);
    let mut f = log.lock().unwrap();
    let _ = writeln_file(&mut f, &format!("done wall {:.1}s", wall));
}

fn write_csv(t1r: &[T1Res], t2r: &[T2Res]) {
    let mut s = String::from("experiment,variant,noise,seed,arm,step,metric,value\n");
    for r in t1r {
        let v = if r.planted { "planted" } else { "random_init" };
        for row in &r.out.rows {
            let ms: [(&str, f64); 22] = [
                ("frozen", row.frozen as f64),
                ("frozen_frac", row.frozen as f64 / t1::H as f64),
                ("precision", row.prec),
                ("recall", row.rec),
                ("flips_cum", row.flips as f64),
                ("sigma2_gradnorm_masked", row.sig_gn),
                ("sigma2_gradnorm_unmasked", row.sig_gn_un),
                ("sigma2_loss", row.sig_loss),
                ("cost_literal", row.cost_lit),
                ("cost_literal_unmasked", row.cost_lit_un),
                ("cost_detrended", row.cost_detr),
                ("cost_loss_sigma", row.cost_loss),
                ("cost_ric_loss_units", row.cost_adapt),
                ("median_delta_masked", row.med_dlit),
                ("median_delta_unmasked", row.med_dun),
                ("median_delta_planted", row.med_dun_planted),
                ("median_delta_free", row.med_dun_free),
                ("auc_delta", row.auc_delta),
                ("auc_magnitude", row.auc_mag),
                ("test_mse", row.test),
                ("test_mse_frozen_ablated", row.test_abl),
                ("train_loss_window_mean", row.mean_loss_win),
            ];
            for (m, val) in ms {
                let _ = writeln!(s, "T1,{},{},{},{},{},{},{}", v, r.noise, r.seed, r.arm, row.step, m, val);
            }
        }
    }
    for r in t2r {
        for p in &r.out.points {
            let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_subset,{}", r.exp, r.seed, r.arm, p.step, p.bpb);
            let _ = writeln!(s, "{},bytes,0,{},{},{},contrib_cum,{}", r.exp, r.seed, r.arm, p.step, p.contrib);
            let _ = writeln!(s, "{},bytes,0,{},{},{},running_mean_loss_nats,{}", r.exp, r.seed, r.arm, p.step, p.thr);
            if p.bpb_shift.is_finite() {
                let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_upper_subset,{}", r.exp, r.seed, r.arm, p.step, p.bpb_shift);
            }
        }
        let last = r.out.points.last().unwrap().step;
        let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_full_final,{}", r.exp, r.seed, r.arm, last, r.out.final_bpb);
        let _ = writeln!(s, "{},bytes,0,{},{},0,bpb_untrained,{}", r.exp, r.seed, r.arm, r.out.untrained_bpb);
        let _ = writeln!(s, "{},bytes,0,{},{},{},mean_selected_frac,{}", r.exp, r.seed, r.arm, last, r.out.mean_selected_frac);
        if r.out.final_bpb_shift.is_finite() {
            let _ = writeln!(s, "{},bytes,0,{},{},{},bpb_val_upper_full_final,{}", r.exp, r.seed, r.arm, last, r.out.final_bpb_shift);
        }
    }
    std::fs::write(format!("{OUT}/results.csv"), s).unwrap();
}

fn mean(v: &[f64]) -> f64 {
    let f: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
    if f.is_empty() { f64::NAN } else { f.iter().sum::<f64>() / f.len() as f64 }
}

fn seeds_str(v: &[f64], prec: usize) -> String {
    v.iter().map(|x| format!("{:.*}", prec, x)).collect::<Vec<_>>().join(" / ")
}

fn sel_t1<'a>(t1r: &'a [T1Res], planted: bool, noise: f32, arm: &str) -> Vec<&'a T1Res> {
    let mut v: Vec<&T1Res> = t1r.iter().filter(|r| r.planted == planted && r.noise == noise && r.arm == arm).collect();
    v.sort_by_key(|r| r.seed);
    v
}

fn t1_curve(rs: &[&T1Res], f: &dyn Fn(&t1::Row) -> f64) -> Vec<(f64, f64)> {
    if rs.is_empty() {
        return vec![];
    }
    let n = rs[0].out.rows.len();
    (0..n)
        .map(|i| {
            let vals: Vec<f64> = rs.iter().map(|r| f(&r.out.rows[i])).collect();
            (rs[0].out.rows[i].step as f64, mean(&vals))
        })
        .collect()
}

fn sel_t2<'a>(t2r: &'a [T2Res], exp: &str, arm: &str) -> Vec<&'a T2Res> {
    let mut v: Vec<&T2Res> = t2r.iter().filter(|r| r.exp == exp && r.arm == arm).collect();
    v.sort_by_key(|r| r.seed);
    v
}

fn t2_curve(rs: &[&T2Res], xf: &dyn Fn(&t2::Point) -> f64, yf: &dyn Fn(&t2::Point) -> f64) -> Vec<(f64, f64)> {
    if rs.is_empty() {
        return vec![];
    }
    let n = rs[0].out.points.len();
    (0..n)
        .map(|i| {
            let xs: Vec<f64> = rs.iter().map(|r| xf(&r.out.points[i])).collect();
            let ys: Vec<f64> = rs.iter().map(|r| yf(&r.out.points[i])).collect();
            (mean(&xs), mean(&ys))
        })
        .collect()
}

/// Linear interpolation of y at x on a curve sorted by x.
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
    curve.last().unwrap().1
}

const T1_ARMS_PLANTED: [&str; 15] = [
    "a_none",
    "b_literal",
    "c_loss_sigma_SUGGESTION",
    "d_magnitude_matched_to_b_literal",
    "e_random_matched_to_b_literal",
    "f_oracle",
    "g_literal_unmasked_ADAPTED",
    "h_freeze_all_early_stop_control",
    "i_delta_rank_matched_to_count224",
    "d_magnitude_matched_to_count224",
    "e_random_matched_to_count224",
    "j_detrended_sigma_SUGGESTION",
    "i_delta_rank_matched_to_j_detrended",
    "d_magnitude_matched_to_j_detrended",
    "e_random_matched_to_j_detrended",
];

const T2_ARMS: [&str; 6] = ["a_uniform", "b_scale_literal", "c_select", "d_random_paired", "e_inverse", "f_importance_SUGGESTION"];

fn write_report(t1r: &[T1Res], t2r: &[T2Res], rep: (f64, f64, f64, usize), wall: f64) {
    let mut h = String::new();
    h += "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>BRASA CPU theses screening 2026-12-15</title><style>\
body{background:#0e0f12;color:#eaeaea;font-family:system-ui,sans-serif;max-width:1300px;margin:24px auto;padding:0 16px;line-height:1.45}\
h1,h2,h3{color:#fff}table{border-collapse:collapse;margin:10px 0;font-size:13px}td,th{border:1px solid #444;padding:4px 8px;text-align:right}\
th{background:#1d2027;color:#fff}td:first-child,th:first-child{text-align:left}.cap{color:#cfd3da;font-size:14px;max-width:1000px}\
.box{background:#171a20;border-left:4px solid #ffd54f;padding:8px 14px;margin:12px 0}code{color:#ffd54f}</style></head><body>";
    h += "<h1>BRASA CPU screening: garimpo (T1) and stress (T2/T3)</h1>";
    let _ = write!(
        h,
        "<p class='cap'>Toy CPU screening with planted truth, 5 seeds (T1, T2) and 3 seeds (T3). It ranks forms of each idea for GPU time; it is not a verdict on BRASA. Total wall time {:.0} s on 4 threads. Harness checks: untrained byte model {:.3} bits/byte (expected about 8); same-seed repeat of T2 uniform seed 0 final bpb {:.6} and T1 literal (planted, noise 0.5, seed 0) final test MSE {:.6} with {} flips (compared with the main run in the tables below).</p>",
        wall, rep.1, rep.0, rep.2, rep.3
    );
    h += "<!--FINDINGS-->";

    // ---------------- T1 ----------------
    h += "<h2>T1: garimpo with planted truth</h2><p class='cap'>Teacher: 64 inputs, 32 tanh hidden units, 4 outputs; training set of 2000 noisy examples; test MSE against the clean teacher (lower is better). Student: 256 hidden units, Adam lr 1e-3, batch 32, 6000 steps; warm-up 1000, evaluation every 500 steps, EMA alpha 0.01, window 100, hysteresis 1.5 (document defaults). 'Planted': units 0-31 start near the teacher, units 32-255 are free-riders with tiny output weights. Frozen = incoming, bias and outgoing weights of the unit stop moving and its Adam state is zeroed; the unit still takes part in the forward pass. 'ablated' = test MSE with frozen units removed from the output.</p>";
    for planted in [true, false] {
        for &noise in NOISES.iter() {
            let _ = write!(
                h,
                "<h3>{} student, label noise sigma {}</h3><table><tr><th>arm</th><th>final test MSE mean</th><th>per seed</th><th>ablated MSE mean</th><th>frozen units (of 256) per seed</th><th>precision</th><th>recall</th><th>flips mean</th></tr>",
                if planted { "Planted" } else { "Random-init" },
                noise
            );
            for arm in T1_ARMS_PLANTED {
                let rs = sel_t1(t1r, planted, noise, arm);
                if rs.is_empty() {
                    continue;
                }
                let te: Vec<f64> = rs.iter().map(|r| r.out.final_test).collect();
                let ab: Vec<f64> = rs.iter().map(|r| r.out.final_abl).collect();
                let fr: Vec<f64> = rs.iter().map(|r| r.out.final_frozen as f64).collect();
                let pr: Vec<f64> = rs.iter().map(|r| r.out.prec).collect();
                let rc: Vec<f64> = rs.iter().map(|r| r.out.rec).collect();
                let fl: Vec<f64> = rs.iter().map(|r| r.out.flips as f64).collect();
                let _ = write!(
                    h,
                    "<tr><td>{}</td><td>{:.4}</td><td>{}</td><td>{:.4}</td><td>{}</td><td>{:.3}</td><td>{:.3}</td><td>{:.1}</td></tr>",
                    arm,
                    mean(&te),
                    seeds_str(&te, 4),
                    mean(&ab),
                    seeds_str(&fr, 0),
                    mean(&pr),
                    mean(&rc),
                    mean(&fl)
                );
            }
            // best-along-trajectory for no pruning (early stopping oracle, 1000-sample test estimate)
            let rs = sel_t1(t1r, planted, noise, "a_none");
            let best: Vec<f64> = rs.iter().map(|r| r.out.rows.iter().map(|x| x.test).fold(f64::MAX, f64::min)).collect();
            let _ = write!(h, "<tr><td>a_none, best point along training (oracle early stop)</td><td>{:.4}</td><td>{}</td><td colspan='5'>reference only</td></tr></table>", mean(&best), seeds_str(&best, 4));
        }
    }
    // charts T1
    for &noise in NOISES.iter() {
        let mut ser = Vec::new();
        for (i, arm) in T1_ARMS_PLANTED.iter().enumerate() {
            if *arm == "a_none" {
                continue;
            }
            let rs = sel_t1(t1r, true, noise, arm);
            ser.push(Series { name: arm.to_string(), color: PALETTE[i].into(), pts: t1_curve(&rs, &|r| r.frozen as f64 / t1::H as f64), dashed: arm.starts_with('d') || arm.starts_with('e') });
        }
        h += &line_chart(&format!("T1 planted, noise {noise}: fraction of units frozen (mean of 5 seeds)"), "training step", "fraction frozen", &ser, false);
        h += "<p class='cap'>The truth is 224/256 = 0.875 free-riders. Dashed arms copy the frozen count of the arm they are matched to.</p>";
    }
    for &noise in NOISES.iter() {
        let mut ser = Vec::new();
        for (i, arm) in T1_ARMS_PLANTED.iter().enumerate() {
            if !["b_literal", "c_loss_sigma_SUGGESTION", "g_literal_unmasked_ADAPTED", "j_detrended_sigma_SUGGESTION", "i_delta_rank_matched_to_count224", "d_magnitude_matched_to_count224", "e_random_matched_to_count224"].contains(arm) {
                continue;
            }
            let rs = sel_t1(t1r, true, noise, arm);
            ser.push(Series { name: format!("{arm} precision"), color: PALETTE[i].into(), pts: t1_curve(&rs, &|r| r.prec), dashed: false });
            ser.push(Series { name: format!("{arm} recall"), color: PALETTE[i].into(), pts: t1_curve(&rs, &|r| r.rec), dashed: true });
        }
        h += &line_chart(&format!("T1 planted, noise {noise}: precision (solid) and recall (dashed) of the frozen set vs the planted free-riders"), "training step", "precision / recall", &ser, false);
    }
    h += "<p class='cap'>Precision = share of frozen units that are true free-riders (0.875 is what any random set gets). Recall = share of the 224 free-riders that are frozen. Points before the first evaluation are undefined (nothing frozen).</p>";
    for &noise in NOISES.iter() {
        let rs = sel_t1(t1r, true, noise, "a_none");
        let ser = vec![
            Series { name: "cost literal 2*Var(|grad|)*ln64".into(), color: PALETTE[1].into(), pts: t1_curve(&rs, &|r| r.cost_lit), dashed: false },
            Series { name: "cost with Var(loss) (c)".into(), color: PALETTE[2].into(), pts: t1_curve(&rs, &|r| r.cost_loss), dashed: false },
            Series { name: "cost detrended (j)".into(), color: PALETTE[6].into(), pts: t1_curve(&rs, &|r| r.cost_detr), dashed: false },
            Series { name: "cost RIC loss units 2*L*ln64/n".into(), color: PALETTE[3].into(), pts: t1_curve(&rs, &|r| r.cost_adapt), dashed: true },
            Series { name: "median Delta planted units".into(), color: PALETTE[4].into(), pts: t1_curve(&rs, &|r| r.med_dun_planted), dashed: false },
            Series { name: "median Delta free-riders".into(), color: PALETTE[5].into(), pts: t1_curve(&rs, &|r| r.med_dun_free), dashed: false },
        ];
        h += &line_chart(&format!("T1 planted, noise {noise}, no pruning: both sides of the inequality Delta <= cost"), "training step", "value", &ser, true);
    }
    h += "<p class='cap'>Measured in the no-pruning arm, so freezing does not distort it. A unit is frozen when its Delta line is below the cost line. If the cost line sits above both Delta lines the rule freezes everything; below both, nothing.</p>";
    h += "<h3>Is there one constant rescaling k (cost -> k*cost) that separates the medians at every evaluation?</h3><p class='cap'>For each evaluation step (no-pruning arm, planted) the rule with k*cost freezes the median free-rider and keeps the median planted unit iff median_free/cost &lt;= k &lt; median_planted/cost. A constant k works over the whole run only if these windows overlap: lower = max over steps of median_free/cost, upper = min over steps of median_planted/cost. Per seed: [lower, upper], 'OK' if lower &lt; upper.</p><table><tr><th>noise</th><th>cost form</th><th>per-seed windows</th><th>window at the first evaluation (step 1500), seed mean</th></tr>";
    for &noise in NOISES.iter() {
        let rs = sel_t1(t1r, true, noise, "a_none");
        let forms: [(&str, &dyn Fn(&t1::Row) -> f64); 4] =
            [("detrended (j)", &|r| r.cost_detr), ("literal 2*Var(|grad|)*ln64", &|r| r.cost_lit), ("Var(loss) (c)", &|r| r.cost_loss), ("RIC loss units 2*L*ln64/n", &|r| r.cost_adapt)];
        for (name, f) in forms {
            let mut cells = Vec::new();
            let mut first_lo = Vec::new();
            let mut first_hi = Vec::new();
            for r in &rs {
                let ev: Vec<&t1::Row> = r.out.rows.iter().filter(|x| x.step > 1000 && x.step % 500 == 0).collect();
                let lo = ev.iter().map(|x| x.med_dun_free / f(x)).fold(f64::MIN, f64::max);
                let hi = ev.iter().map(|x| x.med_dun_planted / f(x)).fold(f64::MAX, f64::min);
                first_lo.push(ev[0].med_dun_free / f(ev[0]));
                first_hi.push(ev[0].med_dun_planted / f(ev[0]));
                cells.push(format!("[{:.3}, {:.3}] {}", lo, hi, if lo < hi { "OK" } else { "none" }));
            }
            let _ = write!(h, "<tr><td>{}</td><td>{}</td><td>{}</td><td>[{:.3}, {:.3}]</td></tr>", noise, name, cells.join("; "), mean(&first_lo), mean(&first_hi));
        }
    }
    h += "</table>";
    {
        let mut ser = Vec::new();
        for (i, arm) in T1_ARMS_PLANTED.iter().enumerate() {
            let rs = sel_t1(t1r, true, 0.5, arm);
            ser.push(Series { name: arm.to_string(), color: PALETTE[i].into(), pts: t1_curve(&rs, &|r| r.test), dashed: arm.starts_with('d') || arm.starts_with('e') });
        }
        h += &line_chart("T1 planted, noise 0.5: test MSE during training (1000-sample estimate; last point 4000)", "training step", "test MSE vs clean teacher", &ser, true);
        let mut ser = Vec::new();
        for (i, arm) in T1_ARMS_PLANTED.iter().enumerate() {
            let pts: Vec<(f64, f64)> = NOISES
                .iter()
                .map(|&n| {
                    let rs = sel_t1(t1r, false, n, arm);
                    (n as f64, mean(&rs.iter().map(|r| r.out.final_test).collect::<Vec<_>>()))
                })
                .collect();
            if pts.iter().all(|p| !p.1.is_finite()) {
                continue;
            }
            ser.push(Series { name: arm.to_string(), color: PALETTE[i].into(), pts, dashed: arm.starts_with('d') || arm.starts_with('e') });
        }
        h += &line_chart("T1 random-init student: final test MSE vs label noise (mean of 5 seeds)", "label noise sigma", "final test MSE", &ser, true);
    }

    // ---------------- T2 ----------------
    h += "<h2>T2: stress on real bytes</h2><p class='cap'>Model: previous 8 bytes, 16-dim embedding each, one tanh layer of 256, softmax over 256 bytes (102,912 parameters). Adam lr 2e-3, batch 32 windows, 15,000 steps, train = first 1 MiB, validation = last 128 KiB (curves on 8192 evenly spaced positions, the table's final number on all 131,064). Running mean loss = EMA (alpha 0.01) of the minibatch mean. Every arm sees the same minibatches.</p>";
    let unif_curves: Vec<Vec<(f64, f64)>> = sel_t2(t2r, "T2", "a_uniform").iter().map(|r| r.out.points.iter().map(|p| (p.contrib as f64, p.bpb)).collect()).collect();
    h += "<table><tr><th>arm</th><th>final bpb mean (equal steps)</th><th>per seed</th><th>samples that contributed a gradient</th><th>share of batch used</th><th>uniform bpb at the same contributed samples (per seed)</th><th>arm minus uniform at equal contributions, mean</th></tr>";
    for arm in T2_ARMS {
        let rs = sel_t2(t2r, "T2", arm);
        let fb: Vec<f64> = rs.iter().map(|r| r.out.final_bpb).collect();
        let co: Vec<f64> = rs.iter().map(|r| r.out.contrib as f64).collect();
        let sf: Vec<f64> = rs.iter().map(|r| r.out.mean_selected_frac).collect();
        let ueq: Vec<f64> = rs.iter().enumerate().map(|(i, r)| interp(&unif_curves[i], r.out.contrib as f64)).collect();
        let sub_end: Vec<f64> = rs.iter().map(|r| r.out.points.last().unwrap().bpb).collect();
        let diff: Vec<f64> = sub_end.iter().zip(&ueq).map(|(a, b)| a - b).collect();
        let _ = write!(
            h,
            "<tr><td>{}</td><td>{:.4}</td><td>{}</td><td>{:.0}</td><td>{:.3}</td><td>{}</td><td>{:+.4}</td></tr>",
            arm,
            mean(&fb),
            seeds_str(&fb, 4),
            mean(&co),
            mean(&sf),
            seeds_str(&ueq, 4),
            mean(&diff)
        );
    }
    h += "</table><p class='cap'>Equal-contribution column: the uniform run's validation curve (same 8192 positions) is read at the number of samples this arm back-propagated. With a constant learning rate a shorter uniform run is exactly a prefix of the long one, so this is 'uniform given fewer steps'. Negative = the arm is better than uniform at equal gradient work.</p>";
    let mut ser = Vec::new();
    let mut ser2 = Vec::new();
    for (i, arm) in T2_ARMS.iter().enumerate() {
        let rs = sel_t2(t2r, "T2", arm);
        let c1: Vec<(f64, f64)> = t2_curve(&rs, &|p| p.step as f64, &|p| p.bpb).into_iter().filter(|p| p.0 > 0.0).collect();
        let c2: Vec<(f64, f64)> = t2_curve(&rs, &|p| p.contrib as f64, &|p| p.bpb).into_iter().filter(|p| p.0 > 0.0).collect();
        ser.push(Series { name: arm.to_string(), color: PALETTE[i].into(), pts: c1, dashed: false });
        ser2.push(Series { name: arm.to_string(), color: PALETTE[i].into(), pts: c2, dashed: false });
    }
    h += &line_chart("T2: validation bits/byte vs training step (equal steps, mean of 5 seeds)", "training step", "bits per byte", &ser, false);
    h += &line_chart("T2: validation bits/byte vs samples that contributed a gradient (equal backward work)", "contributing samples", "bits per byte", &ser2, false);

    // ---------------- T3 ----------------
    h += "<h2>T3: distribution shift at half (text upper-cased)</h2><p class='cap'>12,000 steps; from step 6001 the training stream is the same 1 MiB upper-cased (ASCII and Latin-1 accented letters). Recovery = first evaluation (every 200 steps, 4096 positions) where bpb on the upper-cased validation slice is at or below the arm's own bpb on the original validation slice at step 6000.</p>";
    h += "<table><tr><th>arm</th><th>bpb before shift (orig val)</th><th>bpb upper val at shift</th><th>steps to recover, per seed</th><th>final bpb upper val (full)</th><th>per seed</th></tr>";
    for arm in T2_ARMS {
        let rs = sel_t2(t2r, "T3", arm);
        let mut pre = Vec::new();
        let mut at = Vec::new();
        let mut rec = Vec::new();
        for r in &rs {
            let p0 = r.out.points.iter().find(|p| p.step == 6000).unwrap();
            pre.push(p0.bpb);
            at.push(p0.bpb_shift);
            let rr = r.out.points.iter().filter(|p| p.step > 6000).find(|p| p.bpb_shift <= p0.bpb).map(|p| (p.step - 6000) as f64).unwrap_or(f64::NAN);
            rec.push(rr);
        }
        let fin: Vec<f64> = rs.iter().map(|r| r.out.final_bpb_shift).collect();
        let recs: Vec<String> = rec.iter().map(|x| if x.is_finite() { format!("{x:.0}") } else { "not recovered".into() }).collect();
        let _ = write!(
            h,
            "<tr><td>{}</td><td>{:.4}</td><td>{:.4}</td><td>{}</td><td>{:.4}</td><td>{}</td></tr>",
            arm,
            mean(&pre),
            mean(&at),
            recs.join(" / "),
            mean(&fin),
            seeds_str(&fin, 4)
        );
    }
    h += "</table>";
    let mut ser = Vec::new();
    for (i, arm) in T2_ARMS.iter().enumerate() {
        let rs = sel_t2(t2r, "T3", arm);
        let c: Vec<(f64, f64)> = t2_curve(&rs, &|p| p.step as f64, &|p| p.bpb_shift).into_iter().filter(|p| p.0 >= 5000.0).collect();
        ser.push(Series { name: arm.to_string(), color: PALETTE[i].into(), pts: c, dashed: false });
    }
    h += &line_chart("T3: bits/byte on the upper-cased validation slice around the shift (step 6000)", "training step", "bits per byte (upper val)", &ser, false);
    h += "</body></html>";
    std::fs::write(format!("{OUT}/report.html"), h).unwrap();
}
