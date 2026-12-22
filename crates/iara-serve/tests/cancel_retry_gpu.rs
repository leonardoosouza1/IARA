//! A cancelled single-launch decode step must not change the bits when it is relaunched.
//!
//! The step starts with a handshake; when a workgroup is not scheduled in time the launch
//! is cancelled before it touched anything. With `step_retries = 0` the token then runs
//! on the separate kernels, which split the sums across other wave counts: the logits of
//! that step and of every later one (its K/V entry stays) may differ in the last bits.
//! With `step_retries > 0` the step is relaunched and the bits must be those of a run
//! without any cancellation. Cancellations are forced through `force_cancels`.
//!
//! `IARA_GGUF=<model>`, feature `gpu-tests`.
#![cfg(feature = "gpu-tests")]

use iara_serve::{ModelServer, QuantModel};
use std::path::Path;

const TEXT: &str = "The river runs to the sea and the wind blows over the hills, line after line. ";
const STEPS: usize = 40;

/// Logits after the prompt and after each forced token, and the decode rows that ran on
/// the separate kernels. Row `j > 0` comes from the decode step of `forced[j - 1]`.
fn rows(m: &mut QuantModel, prompt: &[u32], forced: &[u32], force: &[usize]) -> (Vec<Vec<f32>>, Vec<usize>) {
    m.reset().unwrap();
    m.feed(prompt);
    let (mut out, mut fell) = (vec![m.read_logits()], Vec::new());
    for (j, t) in forced.iter().enumerate() {
        let f = m.fallback_steps;
        m.force_cancels = force.contains(&(j + 1)) as u32;
        m.feed(&[*t]);
        if m.fallback_steps > f {
            fell.push(j + 1);
        }
        out.push(m.read_logits());
    }
    (out, fell)
}

fn first_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits()))
}

#[test]
fn a_relaunched_step_keeps_the_bits() {
    let Ok(path) = std::env::var("IARA_GGUF") else {
        eprintln!("IARA_GGUF not set: skipped");
        return;
    };
    let mut s = ModelServer::open(Path::new(&path), None, 1024).unwrap();
    let ids = s.tokenizer().encode(&TEXT.repeat(40));
    let (prompt, forced) = (&ids[..600], &ids[600..600 + STEPS]);
    let m = s.quant_mut().unwrap();
    assert!(m.step_groups > 0, "the single-launch step is off");
    m.step_retries = 3;

    // Reference without any fallback (a natural cancellation is retried too).
    let (reference, fell) = rows(m, prompt, forced, &[]);
    assert!(fell.is_empty(), "reference fell back at rows {fell:?}");

    // Forced cancellations, relaunched: the same bits.
    let c = m.cancelled_steps;
    let (retried, fell) = rows(m, prompt, forced, &[5, 20]);
    assert!(m.cancelled_steps >= c + 2, "the forced cancellations did not happen");
    assert!(fell.is_empty(), "retried run fell back at rows {fell:?}");
    assert_eq!(first_diff(&reference, &retried), None, "a relaunched step changed the bits");

    // Without retries the forced cancellation falls back; the rows before it are untouched.
    m.step_retries = 0;
    let (fallback, fell) = rows(m, prompt, forced, &[5]);
    assert_eq!(fell, vec![5], "the forced cancellation must fall back at row 5 only");
    let d = first_diff(&reference, &fallback);
    assert!(d.is_none_or(|r| r >= 5), "rows before the fallback differ: first at {d:?}");
    let worst = reference.iter().zip(&fallback).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
        .fold(0.0f32, f32::max);
    eprintln!("fallback at row 5 without retries: first bit-different row {d:?}, max |diff| {worst:e}");
}
