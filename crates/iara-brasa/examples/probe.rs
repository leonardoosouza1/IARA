//! Looks inside a trained checkpoint: loss per byte of given sentences, a ladder of greedy completions, and how much far context helps.
//! Usage: probe CONFIG.json CHECKPOINT score|ladder FILE      probe CONFIG.json CHECKPOINT val|repeat|context TEXT
//! CONFIG.json: the model shape the checkpoint was trained with (`iara brasa train --config`).
//! score: one sentence per line, "context|scored part". ladder: "level|prompt|accepted;accepted".
use iara_brasa::batched::BatchInput;
use iara_brasa::{config::BrasaConfig, generate::Generator, model::BrasaModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};

/// Windows of one byte more than the model reads (the last byte is only a target).
struct Reader { dev: GpuPtr, bytes: Vec<u8>, rows: Vec<f32> }

/// Cost in bits of each byte of `text` after the first `from`, given everything before it.
fn bits(model: &mut BrasaModel, rd: &mut Reader, text: &[u8], from: usize, gpu: &mut GpuContext) -> Vec<f64> {
    let max = model.config.max_seq_len;
    let n = text.len() - 1;
    assert!(n <= max, "{n} bytes, the model reads {max}");
    let t = n.next_multiple_of(64).min(max);
    rd.bytes[..=n].copy_from_slice(text);
    rd.bytes[n + 1..].fill(b' ');           // after the text: no position of it reads them
    model.upload_windows(&rd.bytes, rd.dev, max + 1, 1, t, gpu).expect("window");
    let target = GpuPtr((rd.dev.0 as usize + 1) as *mut std::ffi::c_void);
    model.eval_rows(&BatchInput { input: rd.dev, target, stride: max + 1, batch: 1, seq_len: t }, &mut rd.rows, None, gpu);
    rd.rows[from - 1..n].iter().map(|&x| x as f64 / std::f64::consts::LN_2).collect()
}

fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len() as f64 }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 4, "usage: probe CONFIG.json CHECKPOINT score|ladder|val|repeat|context FILE");
    let c = BrasaConfig::from_json(&std::fs::read_to_string(&a[1]).expect("model shape")).expect("model shape");
    let max = c.max_seq_len;
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("GPU");
    let mut model = BrasaModel::new(c);
    model.init_weights(42, &mut gpu);
    model.init_rope_cache(10000.0, &mut gpu);
    let missing = model.load_weights(std::path::Path::new(&a[2]), &mut gpu).expect("checkpoint");
    assert!(missing.is_empty(), "missing {}", missing[0]);
    let data = std::fs::read(&a[4]).expect("input file");
    model.ensure_batch(1, max, 1, &mut gpu);
    let mut rd = Reader { dev: gpu.alloc_bytes(max + 1).expect("window"), bytes: vec![b' '; max + 1], rows: vec![0.0; max] };
    let mut generator = Generator::new(&mut model, &mut gpu);
    if a[3] == "val" {
        // Same windows as the trainer's validation.
        let n = data.len() / (max + 1);
        let v: Vec<f64> = (0..n).map(|k| mean(&bits(&mut model, &mut rd, &data[k * (max + 1)..(k + 1) * (max + 1)], 1, &mut gpu))).collect();
        println!("{n} windows | {:.4} bits per byte", mean(&v));
        return;
    }
    if a[3] == "repeat" {
        // A passage, then the same passage again: a model that can look back pays almost nothing the second time.
        // The last two cases put 2500 bytes of other text in between.
        for (len, gap) in [(32usize, 0usize), (128, 0), (480, 0), (128, 2500), (480, 2500)] {
            if 2 * len + gap + 2 > max { continue; }
            let (mut one, mut two, mut other) = (vec![], vec![], vec![]);
            for k in 0..30 {
                let at = k * (data.len() / 31);
                let p = &data[at..at + len];
                let q = &data[at + 5000..at + 5000 + len];
                let far = &data[(at + 10000) % (data.len() - gap)..][..gap];
                let b = bits(&mut model, &mut rd, &[&b"\n"[..], p, far, &b"\n"[..], p].concat(), 1, &mut gpu);
                one.push(mean(&b[..len])); two.push(mean(&b[len + gap + 1..]));
                other.push(mean(&bits(&mut model, &mut rd, &[&b"\n"[..], q, far, &b"\n"[..], p].concat(), len + gap + 2, &mut gpu)));
            }
            println!("passage of {len:3} bytes, {gap:4} between | first time {:.3} | second time {:.3} | after another passage {:.3}", mean(&one), mean(&two), mean(&other));
        }
        return;
    }
    if a[3] == "context" {
        // The same last 128 bytes of each window, with more or less of the text before them, or with far text of another place.
        let (w, n) = (1024, 100);
        let hop = (data.len() - w) / n;
        let (mut near, mut swapped) = (vec![Vec::new(); 5], Vec::new());
        for k in 0..n {
            let t = &data[k * hop..k * hop + w];
            for (j, ctx) in [16, 64, 256, 512, 896].into_iter().enumerate() {
                near[j].push(mean(&bits(&mut model, &mut rd, &t[896 - ctx..], ctx, &mut gpu)));
            }
            let o = ((k + n / 2) % n) * hop;
            let mut s = data[o..o + 640].to_vec();
            s.extend_from_slice(&t[640..]);
            swapped.push(mean(&bits(&mut model, &mut rd, &s, 896, &mut gpu)));
        }
        for (j, ctx) in [16, 64, 256, 512, 896].into_iter().enumerate() { println!("context {ctx:4} bytes | {:.3} bits per byte", mean(&near[j])); }
        println!("256 near bytes + 640 of another text | {:.3} bits per byte", mean(&swapped));
        return;
    }
    for line in String::from_utf8(data).expect("UTF-8").lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('|').collect();
        if a[3] == "score" {
            let text = format!("\n{}{}", f[0], f[1]);
            let b = bits(&mut model, &mut rd, text.as_bytes(), 1 + f[0].len(), &mut gpu);
            println!("{:.3} bits per byte, {:6.1} in all | {}[{}]", mean(&b), b.iter().sum::<f64>(), f[0], f[1]);
            let (mut i, mut out) = (0, String::new());
            for ch in f[1].chars() { let s: f64 = b[i..i + ch.len_utf8()].iter().sum(); i += ch.len_utf8(); out += &format!("{ch}={s:.1} "); }
            println!("    {out}");
        } else {
            let mut text = format!("\n{}", f[1]).into_bytes();
            let start = text.len();
            while text.len() < start + 40 {
                let row = generator.next_logits(&mut model, &text, &mut gpu);
                let best = (0..256).max_by(|&x, &y| row[x].total_cmp(&row[y])).unwrap() as u8;
                if best == b'\n' { break; }
                text.push(best);
            }
            let out = String::from_utf8_lossy(&text[start..]).into_owned();
            let ok = f[2].split(';').any(|w| out.trim_start().starts_with(w));
            println!("{} | {} | {} >>{}", f[0], if ok { "RIGHT" } else { "wrong" }, f[1], out);
        }
    }
}
