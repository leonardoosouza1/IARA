//! What the hippocampus of a trained model is worth, in bits per byte of held-out text.
//! Usage: hippo_eval CONFIG.json CHECKPOINT TRAINING_TEXT MEGABYTES ENTRIES BATCH PRECISION MARKS HELD_OUT...
//!
//! plain          a model without a hippocampus (only this row)
//! empty          no entries
//! filled         entries from the training text, chosen by surprise (the main number)
//! shuffled       the same memory, every entry answering with the bytes of another one
//! random         entries from the same text, as many per batch, picked at random
//! reading        starts empty; each window of the held-out text is written after it was scored
//! reading-empty  the same bytes with nothing written
//!
//! Columns: all bytes, bytes inside a passage that also occurs in the training text, and the
//! other bytes (MARKS is the directory written by the example shared_text). Only the last
//! column says what the memory is worth on new text. Windows of the training text that
//! share 64 bytes with a held-out text are never written.
use iara_brasa::config::Hippo;
use iara_brasa::hippo::{HeldOut, ENTRY};
use iara_brasa::precision::Precision;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 9, "usage: hippo_eval CONFIG.json CHECKPOINT TRAINING_TEXT MEGABYTES ENTRIES BATCH PRECISION MARKS HELD_OUT...");
    let mut c = BrasaConfig::from_json(&std::fs::read_to_string(&a[1]).expect("model shape")).expect("model shape");
    let (mb, batch): (u64, usize) = (a[4].parse().expect("megabytes"), a[6].parse().expect("batch"));
    let plain = c.arch.hippo == Hippo::Off;
    c.arch.hippo_entries = a[5].parse().expect("entries");
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("GPU");
    let mut m = BrasaModel::new(c.clone());
    m.init_weights(42, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    let missing = m.load_weights(std::path::Path::new(&a[2]), &mut gpu).expect("checkpoint");
    assert!(missing.is_empty(), "missing {}", missing[0]);
    m.precision = match a[7].as_str() { "f32" => Precision::F32, "fp16" => Precision::Fp16, "bf16" => Precision::Bf16, p => panic!("precision {p}") };
    let held: Vec<Vec<u8>> = a[9..].iter().map(|p| std::fs::read(p).expect("held-out text")).collect();
    let marks: Vec<Vec<u8>> = a[9..].iter().zip(&held).map(|(p, h)| {
        let m = std::fs::read(format!("{}/{}.shared", a[8], file(p))).expect("marks");
        assert!(m.len() == h.len(), "the marks belong to another text");
        m
    }).collect();
    // Row i of window k predicts byte k * (T + 1) + i + 1.
    let width = c.max_seq_len;
    let print = |name: &str, f: usize, l: &[f32]| {
        let (mut sum, mut n) = ([0f64; 2], [0usize; 2]);
        for (i, x) in l.iter().enumerate() {
            let m = marks[f][i / width * (width + 1) + i % width + 1] as usize;
            (sum[m], n[m]) = (sum[m] + *x as f64 / std::f64::consts::LN_2, n[m] + 1);
        }
        println!("{name:<13} {:<22} {:.5} bits per byte | shared {:.5} | not shared {:.5} | {:.2} % shared", file(&a[9 + f]),
            (sum[0] + sum[1]) / l.len() as f64, sum[1] / n[1] as f64, sum[0] / n[0] as f64, 100.0 * n[1] as f64 / l.len() as f64);
    };
    let show = |m: &mut BrasaModel, name: &str, gpu: &mut GpuContext| {
        for (f, h) in held.iter().enumerate() { print(name, f, &m.position_losses(h, batch, None, gpu).expect("losses")); }
    };
    if plain { show(&mut m, "plain", &mut gpu); return; }
    let keep_out = HeldOut::new(&held.iter().map(|h| &h[..]).collect::<Vec<_>>());
    let mut text = Vec::new();
    std::io::Read::read_to_end(&mut std::io::Read::take(std::fs::File::open(&a[3]).expect("training text"), mb << 20), &mut text).expect("training text");
    println!("memory of {} entries, {:.2} GB", c.arch.hippo_entries, (c.arch.hippo_entries * ENTRY) as f64 / 1e9);

    // Also for a model that was trained with random writes.
    m.hippo_mut().unwrap().set_mode(Hippo::Stress);
    show(&mut m, "empty", &mut gpu);
    let t = Instant::now();
    let (writes, skipped) = m.fill_memory(&text, &keep_out, batch, None, &mut gpu).expect("fill");
    println!("filled from {} bytes in {:.1} s, {skipped} windows kept out | {}", text.len(), t.elapsed().as_secs_f64(), m.hippo_stats(&mut gpu).unwrap());
    show(&mut m, "filled", &mut gpu);
    m.hippo_mut().unwrap().shuffled = true;
    show(&mut m, "shuffled", &mut gpu);
    m.hippo_mut().unwrap().shuffled = false;
    m.hippo_mut().unwrap().set_mode(Hippo::Random);
    let (w2, _) = m.fill_memory(&text, &keep_out, batch, Some(&writes), &mut gpu).expect("fill");
    let (one, two) = (writes.iter().sum::<i32>(), w2.iter().sum::<i32>());
    println!("random writes: {two}, by surprise: {one} | {}", m.hippo_stats(&mut gpu).unwrap());
    show(&mut m, "random", &mut gpu);
    m.hippo_mut().unwrap().set_mode(Hippo::Stress);
    for (f, h) in held.iter().enumerate() {
        // One window at a time: at most a megabyte of each text.
        let h = &h[..h.len().min(1 << 20)];
        print("reading", f, &m.read_and_write(h, &mut gpu).expect("losses"));
        print("reading-empty", f, &m.position_losses(h, batch, None, &mut gpu).expect("losses"));
    }
}

fn file(p: &str) -> &str { p.rsplit('/').next().unwrap_or(p) }
