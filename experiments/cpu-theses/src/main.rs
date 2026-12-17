//! CPU screening of two BRASA research ideas: garimpo-guided training (T1) and stress-guided learning (T2/T3).

mod plot;
mod round2;
mod round3;
mod run_all;
mod rng;
mod t1;
mod t2;
mod t2b;

use std::time::Instant;

/// Byte dataset: a text file named by `THESES_TEXT`.
pub fn data() -> String { std::env::var("THESES_TEXT").expect("set THESES_TEXT to a text file") }

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match mode {
        "diag-t1" => {
            let noise: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.5);
            let cfg = t1::Cfg::new(noise, 0, true);
            let d = t1::make_data(&cfg);
            for arm in [t1::Arm::None, t1::Arm::Literal, t1::Arm::Adapted] {
                let t0 = Instant::now();
                let o = t1::run(&cfg, &d, &arm, 500);
                println!("arm {} time {:.1}s final {:.4} abl {:.4} frozen {}", arm.label(), t0.elapsed().as_secs_f64(), o.final_test, o.final_abl, o.final_frozen);
                for r in &o.rows {
                    println!(
                        "  t={:5} fr={:3} p={:.2} r={:.2} sig_gn={:.3e} cost_lit={:.3e} sig_loss={:.3e} cost_loss={:.3e} cost_ad={:.3e} med_dlit={:.3e} med_dun={:.3e} dP={:.3e} dF={:.3e} aucD={:.3} aucM={:.3} test={:.4} abl={:.4} L={:.4}",
                        r.step, r.frozen, r.prec, r.rec, r.sig_gn, r.cost_lit, r.sig_loss, r.cost_loss, r.cost_adapt, r.med_dlit, r.med_dun, r.med_dun_planted, r.med_dun_free, r.auc_delta, r.auc_mag, r.test, r.test_abl, r.mean_loss_win
                    );
                }
            }
        }
        "diag-t2" => {
            let c = t2::load(&data());
            let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
            let cfg = t2::Cfg { seed: 0, steps, batch: 32, lr: 2e-3, eval_every: 250, eval_n: 8192, shift_at: None, ema: 0.01 };
            let t0 = Instant::now();
            let o = t2::run(&cfg, &c, &t2::Arm::Uniform);
            println!("uniform {} steps: {:.1}s untrained {:.4} final {:.4} params {}", steps, t0.elapsed().as_secs_f64(), o.untrained_bpb, o.final_bpb, o.nparams);
            for p in &o.points {
                println!("  {:?}", p);
            }
        }
        "all" => run_all::run_all(),
        "round2" => round2::run_round2(),
        "round3" => round3::run_round3(),
        "round3b" => round3::run_round3b(),
        "smoke3" => {
            let noise: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.5);
            let cfg = t1::Cfg::new(noise, 0, true);
            let d = t1::make_data(&cfg);
            for arm in [
                t1::Arm::Count { rank: 0, crit: 0 },
                t1::Arm::Count { rank: 1, crit: 0 },
                t1::Arm::Count { rank: 0, crit: 3 },
                t1::Arm::Greedy { crit: 0 },
                t1::Arm::Greedy { crit: 1 },
                t1::Arm::StopRic,
                t1::Arm::StopPatience,
            ] {
                let t0 = Instant::now();
                let o = t1::run(&cfg, &d, &arm, 500);
                let tl: Vec<String> = o.rows.iter().map(|r| format!("{}:{}", r.step, t1::H - r.frozen)).collect();
                println!("{} {:.1}s kept {:.4} removed {:.4} k {} prec {:.3} rec {:.3} stop {} | {}", arm.label(), t0.elapsed().as_secs_f64(), o.final_test, o.final_abl, t1::H - o.final_frozen, o.prec, o.rec, o.stop_step, tl.join(" "));
            }
            let c = t2::load(&data());
            let refm = t2b::RefModel::build(&[&c.train]);
            let c2 = t2b::Cfg { seed: 0, steps: 1000, batch: 32, lr: 2e-3, eval_every: 500, eval_n: 8192, shift_at: None, ema: 0.01, calib_at: vec![] };
            for arm in [t2b::Arm::Uniform, t2b::Arm::Sel(t2b::Sig::S2Online), t2b::Arm::Weight(t2b::Sig::S2, 2.0)] {
                let t0 = Instant::now();
                let o = t2b::run(&c2, &c, &refm, &arm);
                println!("{} final {:.6} passes {} sel_mean {:.2} {:.1}s", arm.label(), o.final_bpb, o.contrib, o.counts.iter().map(|&x| x as f64).sum::<f64>() / o.counts.len().max(1) as f64, t0.elapsed().as_secs_f64());
            }
        }
        "smoke2" => {
            let noise: f32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.5);
            let cfg = t1::Cfg::new(noise, 0, true);
            let d = t1::make_data(&cfg);
            for arm in [t1::Arm::G1 { m_layer: false }, t1::Arm::G1 { m_layer: true }, t1::Arm::G2 { m_layer: false, val: false }, t1::Arm::G2 { m_layer: true, val: false }, t1::Arm::G2 { m_layer: false, val: true }] {
                let o = t1::run(&cfg, &d, &arm, 500);
                let tl: Vec<String> = o.rows.iter().map(|r| format!("{}:{}/{:.2}", r.step, r.frozen, r.prec)).collect();
                println!("{} test {:.4} removed {:.4} frozen {} prec {:.3} rec {:.3} | {}", arm.label(), o.final_test, o.final_abl, o.final_frozen, o.prec, o.rec, tl.join(" "));
            }
            let c = t2::load(&data());
            let refm = t2b::RefModel::build(&[&c.train]);
            let c1 = t2::Cfg { seed: 0, steps: 1000, batch: 32, lr: 2e-3, eval_every: 500, eval_n: 8192, shift_at: None, ema: 0.01 };
            let o1 = t2::run(&c1, &c, &t2::Arm::Uniform);
            let c2 = t2b::Cfg { seed: 0, steps: 1000, batch: 32, lr: 2e-3, eval_every: 500, eval_n: 8192, shift_at: None, ema: 0.01, calib_at: vec![500, 1000] };
            for arm in [t2b::Arm::Uniform, t2b::Arm::Add(t2b::Sig::S1), t2b::Arm::Sel(t2b::Sig::S2), t2b::Arm::Alarm] {
                let t0 = Instant::now();
                let o = t2b::run(&c2, &c, &refm, &arm);
                println!("{} final {:.6} (round-1 uniform {:.6}) contrib {} alarm {} {:.1}s calib {:?}", arm.label(), o.final_bpb, o1.final_bpb, o.contrib, o.alarm_steps, t0.elapsed().as_secs_f64(), o.calib.iter().map(|k| format!("{}:{}-{} {:.2}", k.step, k.signal, k.target, k.spearman)).collect::<Vec<_>>());
            }
        }
        _ => eprintln!("usage: cpu-theses diag-t1 [noise] | diag-t2 [steps] | all"),
    }
}
