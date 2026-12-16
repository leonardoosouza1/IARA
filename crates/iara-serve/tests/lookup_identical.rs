//! Speculative decoding must not change the output of greedy decoding.
//!
//! 1. The multi-token step returns the same bits as feeding its tokens one by one.
//! 2. Generation with prompt lookup returns the tokens of plain generation.
//!
//! `IARA_GGUF=<model>` and/or `IARA_HF=<dir>` (bf16, q8_0, q4_0), feature `gpu-tests`.
//! `IARA_STEP_GROUPS=48` makes room for another job on the same GPU.
#![cfg(feature = "gpu-tests")]

use iara_serve::generate::{GenerateConfig, generate, generate_lookup};
use iara_serve::qmodel::VERIFY_TOKENS;
use iara_serve::{ModelServer, QuantModel};
use std::path::Path;

const CODE: &str = "struct Point { x: f32, y: f32 }\n\nimpl Point {\n    fn add(&self, o: &Point) -> Point { Point { x: self.x + o.x, y: self.y + o.y } }\n    fn sub(&self, o: &Point) -> Point {";
const TEXT: &str = "O rio nasce na serra e corre para o mar. O barco desce o rio devagar. Quando o rio chega ao mar, o barco";

fn open(path: &str, format: Option<&str>) -> ModelServer {
    ModelServer::open(Path::new(path), format, 2048).unwrap()
}

/// Logits and argmax after each of `tokens`, one step at a time. Repeats the run if a
/// step was cancelled, because the separate kernels may round differently.
fn one_by_one(m: &mut QuantModel, tokens: &[u32]) -> Vec<(u32, Vec<f32>)> {
    let start = m.cache_len();
    for _ in 0..20 {
        let before = m.cancelled_steps;
        let out = tokens.iter().map(|t| (m.feed(&[*t]), m.read_logits())).collect();
        if m.cancelled_steps == before {
            return out;
        }
        m.rewind(start).unwrap();
    }
    panic!("the single-launch step was cancelled 20 times in a row");
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn check(path: &str, format: Option<&str>) {
    let mut s = open(path, format);
    let ids = s.tokenizer().encode(&"The river runs to the sea and the wind blows over the hills, line after line. ".repeat(140));
    let m = s.quant_mut().unwrap();
    // Next to another GPU job the step may not find room for its usual workgroups.
    if let Ok(g) = std::env::var("IARA_STEP_GROUPS") {
        m.step_groups = g.parse().unwrap();
    }

    // Two-token prompt: both tokens must count.
    m.reset().unwrap();
    let pair = m.feed(&ids[..2]);
    m.reset().unwrap();
    m.feed(&ids[..1]);
    assert_eq!(pair, m.feed(&ids[1..2]), "two-token feed");

    for depth in [40usize, 700, 1022, 1100, 1900] {
        m.reset().unwrap();
        m.feed(&ids[..depth]);
        let k = VERIFY_TOKENS;
        let single = one_by_one(m, &ids[depth..depth + k + 1]);
        m.rewind(depth).unwrap();
        let mut tries = 0;
        let (before, next) = loop {
            let c = m.cancelled_steps;
            let next = m.verify_greedy(&ids[depth..depth + k]);
            if m.cancelled_steps == c || tries == 20 { break (c, next); }
            tries += 1;
            m.rewind(depth).unwrap();
        };
        assert_eq!(before, m.cancelled_steps, "verify step always cancelled");
        let want: Vec<u32> = single[..k].iter().map(|x| x.0).collect();
        assert_eq!(next, want, "{format:?} depth {depth}: argmax");
        // 1022 + 4 crosses the switch of attention variants: verified token by token.
        let one_step = depth != 1022;
        if one_step {
            for i in 0..k {
                let l = m.read_verify_logits(i);
                let worst = l.iter().zip(&single[i].1).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(bits_equal(&l, &single[i].1), "{format:?} depth {depth} token {i}: max |diff| {worst}");
            }
        }
        // The cache it leaves behind is the same too, after dropping two tokens.
        m.rewind(depth + 2).unwrap();
        let after = one_by_one(m, &ids[depth + 2..depth + 3]);
        assert!(bits_equal(&after[0].1, &single[2].1), "{format:?} depth {depth}: cache differs");
        println!("{format:?} depth {depth}: bit-identical (as one step: {one_step}, cancelled tries {tries})");
    }

    for (name, text) in [("code", CODE), ("portuguese", TEXT)] {
        let ids = s.tokenizer().encode(text);
        let m = s.quant_mut().unwrap();
        let mut config = GenerateConfig { max_tokens: 200, temperature: 0.0, lookup: false, ..Default::default() };
        let plain = generate(m, &ids, &config);
        config.lookup = true;
        m.reset().unwrap();
        let (got, stats) = generate_lookup(m, ids.clone(), &config, VERIFY_TOKENS, |_| true);
        let same = got.iter().zip(&plain).position(|(a, b)| a != b);
        println!("{format:?} {name}: {stats:?}, first difference {same:?}");
        assert_eq!(got, plain, "{format:?} {name}");
    }
}

#[test]
fn speculation_changes_nothing() {
    if let Ok(p) = std::env::var("IARA_GGUF") {
        check(&p, None);
    }
    if let Ok(p) = std::env::var("IARA_HF") {
        for f in ["bf16", "q8_0", "q4_0"] {
            check(&p, Some(f));
        }
    }
}
