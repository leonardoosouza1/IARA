//! The three ways to advance the model must give the same logits: batched prompt
//! kernels, the single-launch decode step, and the separate decode kernels.
//!
//! Depths cover both attention variants of the step (short and long context) and
//! the split of one head over several workgroups.
//!
//! `IARA_GGUF=<model> cargo test -p iara-serve --features gpu-tests --release
//! --test paths_agree -- --nocapture`. `IARA_HF=<dir>` adds bf16, q8_0 and q4_0
//! runs of a HuggingFace checkpoint.
#![cfg(feature = "gpu-tests")]

use iara_serve::ModelServer;
use std::path::Path;

/// Largest and mean |a - b|.
fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    let d = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    (d.clone().fold(0.0, f32::max), d.sum::<f32>() / a.len() as f32)
}

fn check(path: &str, format: Option<&str>) {
    let mut server = ModelServer::open(Path::new(path), format, 2048).unwrap();
    let text = "The river runs to the sea and the wind blows over the hills, line after line. ".repeat(140);
    let ids = server.tokenizer().encode(&text);
    let m = server.quant_mut().unwrap();
    let groups = m.step_groups;

    // A two-token prompt: both tokens must count.
    m.reset().unwrap();
    let pair = m.feed(&ids[..2]);
    m.reset().unwrap();
    m.feed(&ids[..1]);
    assert_eq!(pair, m.feed(&ids[1..2]), "two-token feed");

    for n in [40usize, 700, 1100, 1900] {
        let at = |m: &mut iara_serve::QuantModel, split: usize, groups: usize| {
            m.step_groups = groups;
            m.reset().unwrap();
            m.feed(&ids[..split]);
            let mut next = 0;
            for &t in &ids[split..n] {
                next = m.feed(&[t]);
            }
            let l = m.read_logits();
            if split < n {
                let best = l.iter().enumerate().fold(0, |b, (i, v)| if *v > l[b] { i } else { b });
                assert_eq!(next as usize, best, "device argmax");
            }
            l
        };
        let batched = at(m, n, groups);
        let before = m.cancelled_steps;
        let step = at(m, n - 3, groups);
        let cancelled = m.cancelled_steps - before;
        let separate = at(m, n - 3, 0);
        let (a, b) = (diff(&step, &separate), diff(&step, &batched));
        println!(
            "{format:?} depth {n:4}: step vs separate max {:.5} mean {:.5} | step vs batched max {:.5} mean {:.5} | cancelled {cancelled}",
            a.0, a.1, b.0, b.1
        );
        assert!(a.0 < 0.02, "single-launch step differs from the separate kernels");
        assert!(b.0 < 0.5 && b.1 < 0.1, "decode differs from the batched path");
    }
}

#[test]
fn batched_step_and_separate_kernels_agree() {
    if let Ok(p) = std::env::var("IARA_GGUF") {
        check(&p, None);
    }
    if let Ok(p) = std::env::var("IARA_HF") {
        for f in ["bf16", "q8_0", "q4_0"] {
            check(&p, Some(f));
        }
    }
}
