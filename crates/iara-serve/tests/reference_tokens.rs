//! Whole-model check against tokens and top-10 logits recorded from llama.cpp.
//!
//! `IARA_GGUF=<model> IARA_REF=<file> IARA_PROMPTS=<file> cargo test -p iara-serve
//! --features gpu-tests --release --test reference_tokens -- --nocapture`
//!
//! Reference format: per prompt one `P id id ...` line, then one
//! `T step id:logit id:logit ...` line per generated token, best first.
#![cfg(feature = "gpu-tests")]

use iara_serve::ModelServer;

struct Run {
    prompt: Vec<u32>,
    steps: Vec<Vec<(u32, f32)>>,
}

fn parse(text: &str) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for line in text.lines() {
        let mut f = line.split(' ');
        match f.next() {
            Some("P") => runs.push(Run { prompt: f.map(|t| t.parse().unwrap()).collect(), steps: vec![] }),
            Some("T") => {
                let top = f.skip(1).map(|e| {
                    let (i, l) = e.split_once(':').unwrap();
                    (i.parse().unwrap(), l.parse().unwrap())
                });
                runs.last_mut().unwrap().steps.push(top.collect());
            }
            _ => {}
        }
    }
    runs
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().fold(0, |b, (i, v)| if *v > l[b] { i } else { b }) as u32
}

#[test]
fn greedy_and_logits_match_reference() {
    let (Ok(gguf), Ok(reference)) = (std::env::var("IARA_GGUF"), std::env::var("IARA_REF")) else {
        eprintln!("skipped: set IARA_GGUF and IARA_REF");
        return;
    };
    let runs = parse(&std::fs::read_to_string(reference).unwrap());
    let mut server = ModelServer::open(std::path::Path::new(&gguf), None, 2048).unwrap();
    if let Ok(p) = std::env::var("IARA_PROMPTS") {
        let text = std::fs::read_to_string(p).unwrap();
        for (line, r) in text.lines().filter(|l| !l.is_empty()).zip(&runs) {
            assert_eq!(server.tokenizer().encode(&line.replace("\\n", "\n")), r.prompt, "tokenisation of {line:?}");
        }
    }
    let mut agree_total = 0;
    let mut steps_total = 0;
    let mut mean_diff = 0.0;
    for (n, r) in runs.iter().enumerate() {
        // Teacher forcing: feed the reference tokens, compare logits at every step.
        let m = server.quant_mut().unwrap();
        m.reset().unwrap();
        let (mut agree, mut sum, mut count, mut worst) = (0, 0.0f64, 0, 0.0f32);
        let mut flips = Vec::new();
        for (s, top) in r.steps.iter().enumerate() {
            let next = if s == 0 { m.feed(&r.prompt) } else { m.feed(&[r.steps[s - 1][0].0]) };
            let logits = m.read_logits();
            assert_eq!(next, argmax(&logits), "device argmax differs from host argmax");
            for &(id, l) in top {
                let e = (logits[id as usize] - l).abs();
                sum += e as f64;
                count += 1;
                worst = worst.max(e);
            }
            if next == top[0].0 { agree += 1 } else {
                flips.push((s, top[0].1 - top[1].1, logits[next as usize] - logits[top[0].0 as usize]));
            }
        }
        // Free-running greedy.
        m.reset().unwrap();
        let mut tok = m.feed(&r.prompt);
        let mut ours = vec![tok];
        for _ in 1..r.steps.len() {
            tok = m.feed(&[tok]);
            ours.push(tok);
        }
        let first = ours.iter().zip(&r.steps).position(|(a, t)| *a != t[0].0);
        println!(
            "prompt {n} ({} tokens): forced top-1 {agree}/{}, top-10 logit |diff| mean {:.4} max {worst:.4}; free-running {}",
            r.prompt.len(), r.steps.len(), sum / count as f64,
            match first {
                None => "identical".to_string(),
                Some(s) => format!("diverges at token {s}, reference margin there {:.4}", r.steps[s][0].1 - r.steps[s][1].1),
            },
        );
        for (s, theirs, mine) in flips {
            println!("    top-1 flip at {s}: reference margin {theirs:.4}, our margin {mine:.4}");
            assert!(theirs < 0.5, "a confident reference token was not reproduced");
        }
        println!("    {:?}", server.tokenizer().decode(&ours));
        agree_total += agree;
        mean_diff += sum / count as f64 / runs.len() as f64;
        steps_total += r.steps.len();
    }
    println!("total forced top-1 agreement {agree_total}/{steps_total}, mean |logit diff| {mean_diff:.4}");
    // llama.cpp rounds activations to 8 bits, which alone moves logits by about 0.1. A wrong
    // model (say, RoPE factors ignored) shows up as 0.3 and more.
    assert!(mean_diff < 0.2, "logits are systematically off");
    assert!(agree_total * 100 >= steps_total * 95, "too many near-ties resolved differently");
}
