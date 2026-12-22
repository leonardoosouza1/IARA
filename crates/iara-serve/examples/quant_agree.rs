//! Quality and speed of weight encodings against a reference encoding, on a real model.
//!
//! ```text
//! quant_agree <model> [--formats bf16,q8_0,q5_k,q5_0,q4_0] [--tokens 64]
//! quant_agree <model[@format]> <model[@format]>... [--tokens 64]
//! ```
//!
//! `<model>` is a HuggingFace directory (every format is applied at load) or a GGUF
//! file (its own encoding only). The second form compares several models of the same
//! tokenizer, for example a HuggingFace directory at bf16 against GGUF files made from
//! it. The first entry is the reference: for each built-in
//! prompt it writes a greedy continuation and keeps its logits. Every other format
//! then reads the same tokens (teacher forcing) and reports how often its argmax equals
//! the reference's next token, the mean KL divergence of its next-token distribution
//! from the reference, the decode speed, the VRAM of the weights and the host memory
//! peak, and prints its own greedy continuation of the first prompt for reading.

use std::path::Path;
use std::time::Instant;

use iara_serve::ModelServer;
use iara_serve::qmodel::host_memory_mb;

const PROMPTS: [&str; 6] = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "O Brasil é o maior país da América do Sul e",
    "Water boils at 100 degrees Celsius because",
    "A receita de pão caseiro leva farinha, água,",
    "In 1969, the first humans to walk on the Moon were",
];

fn log_softmax(v: &[f32]) -> Vec<f64> {
    let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
    v.iter().map(|&x| x as f64 - z).collect()
}

/// KL(p || q) for log-probabilities.
fn kl(p: &[f64], q: &[f64]) -> f64 {
    p.iter().zip(q).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(model) = args.get(1) else {
        eprintln!("usage: quant_agree <hf dir | file.gguf> [--formats bf16,q8_0,...] [--tokens N]");
        std::process::exit(2);
    };
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let n_gen: usize = opt("--tokens").and_then(|v| v.parse().ok()).unwrap_or(64);
    // (path, format) pairs; format "file" = the file's own encoding.
    let specs: Vec<(String, String)> = if let Some(f) = opt("--formats") {
        f.split(',').map(|x| (model.clone(), x.to_string())).collect()
    } else {
        let mut v = Vec::new();
        let mut i = 1;
        while i < args.len() {
            if args[i].starts_with("--") {
                i += 2;
                continue;
            }
            let (p, f) = args[i].split_once('@').map_or((args[i].clone(), "file".to_string()), |(p, f)| (p.into(), f.into()));
            v.push((p, f));
            i += 1;
        }
        v
    };

    // Reference: tokens and log-probabilities at every generated position.
    let mut reference: Vec<(Vec<u32>, Vec<u32>, Vec<Vec<f64>>)> = Vec::new();
    for (fi, (path, fmt)) in specs.iter().enumerate() {
        let t0 = Instant::now();
        let f = (fmt != "file").then_some(fmt.as_str());
        let label = if path == model && fmt != "file" { fmt.clone() } else { format!("{}@{fmt}", Path::new(path).file_name().unwrap().to_string_lossy()) };
        let fmt = &label;
        let mut server = match ModelServer::open(Path::new(path), f, 1024) {
            Ok(s) => s,
            Err(e) => {
                println!("format {fmt:6}: cannot load: {e}");
                if fi == 0 {
                    std::process::exit(1);
                }
                continue;
            }
        };
        let load_s = t0.elapsed().as_secs_f64();
        let (peak, _, _) = host_memory_mb();
        let prompts: Vec<Vec<u32>> = PROMPTS.iter().map(|p| server.tokenizer().encode(p)).collect();
        let m = server.quant_mut().expect("quantised engine");
        let (weights, _) = m.vram_bytes();
        let (mut agree, mut total, mut kl_sum) = (0usize, 0usize, 0.0f64);
        let mut own_text = Vec::new();
        let mut decode_s = 0.0;
        for (pi, prompt) in prompts.iter().enumerate() {
            m.reset().unwrap();
            if fi == 0 {
                let mut toks = Vec::new();
                let mut lps = Vec::new();
                let mut next = m.feed(prompt);
                let t = Instant::now();
                for _ in 0..n_gen {
                    lps.push(log_softmax(&m.read_logits()));
                    toks.push(next);
                    next = m.feed(&[next]);
                }
                decode_s += t.elapsed().as_secs_f64();
                if pi == 0 {
                    own_text = toks.clone();
                }
                reference.push((prompt.clone(), toks, lps));
            } else {
                let (_, toks, lps) = &reference[pi];
                let mut next = m.feed(prompt);
                for (k, want) in toks.iter().enumerate() {
                    let lq = log_softmax(&m.read_logits());
                    kl_sum += kl(&lps[k], &lq);
                    agree += (next == *want) as usize;
                    total += 1;
                    next = m.feed(&[*want]);
                }
                if pi == 0 {
                    m.reset().unwrap();
                    let mut next = m.feed(prompt);
                    let t = Instant::now();
                    for _ in 0..n_gen {
                        own_text.push(next);
                        next = m.feed(&[next]);
                    }
                    decode_s += t.elapsed().as_secs_f64();
                }
            }
        }
        let gen_tokens = if fi == 0 { n_gen * prompts.len() } else { n_gen };
        let text = server.tokenizer().decode(&own_text).replace('\n', "\\n");
        if fi == 0 {
            println!(
                "format {fmt:6}: reference | weights {:.3} GB | load {load_s:.1} s | host peak {peak:.0} MB | decode {:.1} tok/s (read-back of logits included)",
                weights as f64 / 1e9,
                gen_tokens as f64 / decode_s
            );
        } else {
            println!(
                "format {fmt:6}: top-1 agreement {:.2} % ({agree}/{total}) | mean KL {:.5} nats | weights {:.3} GB | load {load_s:.1} s | host peak {peak:.0} MB | decode {:.1} tok/s",
                100.0 * agree as f64 / total.max(1) as f64,
                kl_sum / total.max(1) as f64,
                weights as f64 / 1e9,
                gen_tokens as f64 / decode_s
            );
        }
        println!("    text: {:?} -> {text}", PROMPTS[0]);
    }
}
