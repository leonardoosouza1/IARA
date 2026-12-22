//! What the contract layer costs per training step: contracts evaluated and
//! kernels launched per step, and the step time, on the medium (9.4 M) model.
//!
//! Run: `cargo test -p iara-brasa --release --features gpu-tests,iara-contract/count --test gpu_contract_cost -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::path::Path;
use std::time::Instant;

use iara_brasa::{BrasaConfig, BrasaTrainConfig, BrasaTrainer};
use iara_hip::dispatch::GpuContext;

const TEXT: &[u8] = include_bytes!("../../../docs/ARCHITECTURE.md");

/// Contracts, launches and seconds of a run of `steps` steps.
fn run(steps: u64, recorded: bool, gpu: &mut GpuContext) -> (u64, u64, f64) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("iara-contract-cost");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let text: Vec<u8> = TEXT.iter().copied().cycle().take(64 * 8 * 1025).collect();
    std::fs::write(dir.join("text"), &text).unwrap();
    let mut c = BrasaTrainConfig::tiny_test(dir.join("text"));
    c.model = BrasaConfig::medium();
    (c.batch_size, c.max_steps, c.recorded_step, c.log_every) = (8, Some(steps), recorded, 1000);
    let (k0, l0, t0) = (iara_contract::checks_run(), iara_hip::launch_count(), Instant::now());
    BrasaTrainer::new(c).train(gpu).unwrap();
    let r = (iara_contract::checks_run() - k0, iara_hip::launch_count() - l0, t0.elapsed().as_secs_f64());
    std::fs::remove_dir_all(&dir).ok();
    r
}

#[test]
fn contracts_per_training_step() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    for recorded in [false, true] {
        let (k1, l1, t1) = run(2, recorded, &mut gpu);
        let (k2, l2, t2) = run(42, recorded, &mut gpu);
        let (k, l, t) = ((k2 - k1) as f64 / 40.0, (l2 - l1) as f64 / 40.0, (t2 - t1) / 40.0);
        println!("CONTRACT-COST recorded_step={recorded} contracts/step={k:.1} launches/step={l:.1} step={:.3} ms \
                  (2-step run: {k1} contracts, {t1:.2} s; 42-step run: {k2} contracts, {t2:.2} s)", t * 1e3);
    }
}
