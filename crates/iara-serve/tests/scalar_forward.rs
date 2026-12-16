//! Independent scalar forward pass of a GGUF model, used to arbitrate logit
//! differences between IARA and llama.cpp.
//!
//! Plain f32 weights (dequantised tensor by tensor), f64 accumulation, no KV cache,
//! no approximation of the activations. Prints the mean |logit error| of both engines
//! on the reference file's top-10 entries. Same environment as `reference_tokens`,
//! plus `IARA_REF_STEPS` (default 16 generated positions per prompt).
#![cfg(feature = "gpu-tests")]

use iara_ckpt::{GgufFile, dequantize_to_f32};
use iara_serve::qmodel::QuantConfig;

const THREADS: usize = 8;

fn tensor(f: &GgufFile, name: &str) -> Vec<f32> {
    let i = &f.tensors[name];
    dequantize_to_f32(f.tensor_data(name).unwrap(), i.ggml_type, i.num_elements()).unwrap()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0.0f64; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for k in 0..8 {
            s[k] += x[k] as f64 * y[k] as f64;
        }
    }
    s.iter().sum()
}

/// `x[T][cols] * w[rows][cols]^T`.
fn mul(x: &[f32], w: &[f32], cols: usize) -> Vec<f32> {
    let rows = w.len() / cols;
    let t = x.len() / cols;
    let mut out = vec![0.0f32; rows * t]; // [rows][T] while computing
    let per = rows.div_ceil(THREADS);
    std::thread::scope(|s| {
        for (o, wc) in out.chunks_mut(per * t).zip(w.chunks(per * cols)) {
            s.spawn(move || {
                for (or, wr) in o.chunks_exact_mut(t).zip(wc.chunks_exact(cols)) {
                    for (ov, xr) in or.iter_mut().zip(x.chunks_exact(cols)) {
                        *ov = dot(xr, wr) as f32;
                    }
                }
            });
        }
    });
    let mut y = vec![0.0f32; rows * t];
    for r in 0..rows {
        for i in 0..t {
            y[i * rows + r] = out[r * t + i];
        }
    }
    y
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let mut o = x.to_vec();
    for row in o.chunks_exact_mut(d) {
        let ms = row.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / d as f64;
        let k = 1.0 / (ms + eps as f64).sqrt();
        for (v, w) in row.iter_mut().zip(w) {
            *v = (*v as f64 * k * *w as f64) as f32;
        }
    }
    o
}

fn rope(x: &mut [f32], per_token: usize, dh: usize, base: f64) {
    for (p, tok) in x.chunks_exact_mut(per_token).enumerate() {
        for head in tok.chunks_exact_mut(dh) {
            for i in 0..dh / 2 {
                let (s, c) = (p as f64 * base.powf(-(2.0 * i as f64) / dh as f64)).sin_cos();
                let (a, b) = (head[i] as f64, head[i + dh / 2] as f64);
                head[i] = (a * c - b * s) as f32;
                head[i + dh / 2] = (b * c + a * s) as f32;
            }
        }
    }
}

/// Logits `[T - from][vocab]` of the positions `from..T`.
fn forward(f: &GgufFile, c: &QuantConfig, ids: &[u32], from: usize) -> Vec<f32> {
    let (d, dh, t) = (c.d_model, c.d_head, ids.len());
    let (qd, kd) = (c.n_heads * dh, c.n_kv_heads * dh);
    let embed_info = &f.tensors["token_embd.weight"];
    let raw = f.tensor_data("token_embd.weight").unwrap();
    let row = d / embed_info.ggml_type.block_size() * embed_info.ggml_type.type_size();
    let mut x: Vec<f32> = ids
        .iter()
        .flat_map(|&i| dequantize_to_f32(&raw[i as usize * row..(i as usize + 1) * row], embed_info.ggml_type, d).unwrap())
        .collect();
    for l in 0..c.n_layers {
        let w = |n: &str| tensor(f, &format!("blk.{l}.{n}.weight"));
        let h = rms_norm(&x, &w("attn_norm"), c.eps);
        let (mut q, mut k, v) = (mul(&h, &w("attn_q"), d), mul(&h, &w("attn_k"), d), mul(&h, &w("attn_v"), d));
        if f.tensors.contains_key(&format!("blk.{l}.attn_q_norm.weight")) {
            q = rms_norm(&q, &w("attn_q_norm"), c.eps);
            k = rms_norm(&k, &w("attn_k_norm"), c.eps);
        }
        rope(&mut q, qd, dh, c.rope_base as f64);
        rope(&mut k, kd, dh, c.rope_base as f64);
        let mut a = vec![0.0f32; t * qd];
        for i in 0..t {
            for hd in 0..c.n_heads {
                let g = hd / (c.n_heads / c.n_kv_heads);
                let qr = &q[i * qd + hd * dh..][..dh];
                let sc: Vec<f64> = (0..=i).map(|j| dot(qr, &k[j * kd + g * dh..][..dh]) / (dh as f64).sqrt()).collect();
                let m = sc.iter().cloned().fold(f64::MIN, f64::max);
                let z: f64 = sc.iter().map(|s| (s - m).exp()).sum();
                for (j, s) in sc.iter().enumerate() {
                    let p = (s - m).exp() / z;
                    for e in 0..dh {
                        a[i * qd + hd * dh + e] += (p * v[j * kd + g * dh + e] as f64) as f32;
                    }
                }
            }
        }
        for (x, y) in x.iter_mut().zip(mul(&a, &w("attn_output"), qd)) {
            *x += y;
        }
        let h = rms_norm(&x, &w("ffn_norm"), c.eps);
        let (g, mut u) = (mul(&h, &w("ffn_gate"), d), mul(&h, &w("ffn_up"), d));
        for (u, g) in u.iter_mut().zip(&g) {
            *u *= g / (1.0 + (-g).exp());
        }
        for (x, y) in x.iter_mut().zip(mul(&u, &w("ffn_down"), c.d_ff)) {
            *x += y;
        }
    }
    let h = rms_norm(&x[from * d..], &tensor(f, "output_norm.weight"), c.eps);
    let head = if f.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
    // Row blocks keep the dequantised output layer from sitting in RAM at once.
    let (info, raw) = (&f.tensors[head], f.tensor_data(head).unwrap());
    let n = t - from;
    let mut out = vec![0.0f32; n * c.vocab];
    let rb = d / info.ggml_type.block_size() * info.ggml_type.type_size();
    for r0 in (0..c.vocab).step_by(16384) {
        let r = 16384.min(c.vocab - r0);
        let y = mul(&h, &dequantize_to_f32(&raw[r0 * rb..(r0 + r) * rb], info.ggml_type, r * d).unwrap(), d);
        for i in 0..n {
            out[i * c.vocab + r0..][..r].copy_from_slice(&y[i * r..][..r]);
        }
    }
    out
}

#[test]
fn logits_against_exact_forward() {
    let (Ok(gguf), Ok(reference)) = (std::env::var("IARA_GGUF"), std::env::var("IARA_REF")) else {
        eprintln!("skipped: set IARA_GGUF and IARA_REF");
        return;
    };
    let steps: usize = std::env::var("IARA_REF_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let f = GgufFile::open(std::path::Path::new(&gguf)).unwrap();
    let cfg = QuantConfig::from_gguf(&f).unwrap();
    let mut server = iara_serve::ModelServer::open(std::path::Path::new(&gguf), None, 1024).unwrap();
    let m = server.quant_mut().unwrap();
    let text = std::fs::read_to_string(reference).unwrap();
    let blocks: Vec<&str> = text.split("P ").skip(1).collect();
    let (mut ti, mut tb, mut tl, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let (mut oi, mut ol, mut total) = (0, 0, 0);
    for (b, block) in blocks.iter().enumerate() {
        let mut lines = block.lines();
        let prompt: Vec<u32> = lines.next().unwrap().split(' ').map(|t| t.parse().unwrap()).collect();
        let tops: Vec<Vec<(usize, f32)>> = lines
            .take(steps)
            .map(|l| l.split(' ').skip(2).map(|e| { let (i, v) = e.split_once(':').unwrap(); (i.parse().unwrap(), v.parse().unwrap()) }).collect())
            .collect();
        let mut ids = prompt.clone();
        ids.extend(tops[..tops.len() - 1].iter().map(|t| t[0].0 as u32));
        let exact = forward(&f, &cfg, &ids, prompt.len() - 1);
        let (mut ei, mut eb, mut el, mut k) = (0.0f64, 0.0f64, 0.0f64, 0);
        m.reset().unwrap();
        for (s, top) in tops.iter().enumerate() {
            m.feed(if s == 0 { &prompt } else { &ids[prompt.len() + s - 1..prompt.len() + s] });
            let ours = m.read_logits();
            let ex = &exact[s * cfg.vocab..(s + 1) * cfg.vocab];
            for &(i, l) in top {
                ei += (ours[i] - ex[i]).abs() as f64;
                el += (l - ex[i]).abs() as f64;
                k += 1;
            }
            let best = |v: &[f32]| v.iter().enumerate().fold(0, |b, (i, x)| if *x > v[b] { i } else { b });
            let e = best(ex);
            oi += (best(&ours) == e) as usize;
            ol += (top[0].0 == e) as usize;
            total += 1;
        }
        // The same last position reached purely through the batched path.
        m.reset().unwrap();
        m.feed(&ids);
        let ours = m.read_logits();
        let last = tops.len() - 1;
        for &(i, _) in &tops[last] {
            eb += (ours[i] - exact[last * cfg.vocab + i]).abs() as f64;
        }
        println!("prompt {b}: mean |logit error| vs exact: IARA {:.5}, IARA all-batched (last) {:.5}, llama.cpp {:.5}", ei / k as f64, eb / 10.0, el / k as f64);
        ti += ei; tl += el; tb += eb; n += k;
    }
    println!("overall: IARA {:.5}, batched {:.5}, llama.cpp {:.5}; argmax equal to exact: IARA {oi}/{total}, llama.cpp {ol}/{total}",
        ti / n as f64, tb / (10 * blocks.len()) as f64, tl / n as f64);
    assert!(ti / (n as f64) < 0.02, "IARA is far from the exact forward pass");
}
