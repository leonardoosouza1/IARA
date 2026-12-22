//! Generation from cached state against the whole-window path, with trained weights:
//! equality of the logits over real text, greedy text, and bytes per second.
//!
//! `cargo run --release -p iara-brasa --example cached_speed -- config.json weights.safetensors text.txt [offset [steps|options]]`
//! (`-` instead of a weights file: random values.)
//!
//! `options`: every variant of the step (see `DecodeOptions`) over the same real
//! texts (`TEXTS` slices, `TEXT_STRIDE` bytes apart from OFFSET), at short and long
//! context: bytes per second, bits per byte of the real next byte, and, teacher-forced,
//! how far the logits move from the F32 reference step and how often the top byte stays.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use iara_brasa::batched::BatchInput;
use iara_brasa::cache::{CachedGenerator, DecodeOptions};
use iara_brasa::generate::Generator;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;

const PROMPT: usize = 200;
/// Texts of the `options` comparison and their distance in the file.
const TEXTS: usize = 3;
const TEXT_STRIDE: u64 = 10_000_000;

fn top2(x: &[f32]) -> (usize, f32) {
    let best = (0..256).fold(0, |b, i| if x[i] > x[b] { i } else { b });
    let second = (0..256).filter(|&i| i != best).map(|i| x[i]).fold(f32::NEG_INFINITY, f32::max);
    (best, x[best] - second)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 3, "usage: cached_speed CONFIG.json WEIGHTS|- TEXT [OFFSET [steps]]");
    let cfg = BrasaConfig::from_json(&std::fs::read_to_string(&a[1]).expect("config")).expect("config");
    let t = cfg.max_seq_len;
    let mut real = vec![0u8; PROMPT + t * 3 / 2 + 8];
    let mut file = std::fs::File::open(&a[3]).expect("text");
    let offset: u64 = a.get(4).map_or(0, |x| x.parse().expect("offset"));
    file.seek(SeekFrom::Start(offset)).expect("seek");
    file.read_exact(&mut real).expect("text");
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut m = BrasaModel::new(cfg);
    m.init_weights(1, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    if a[2] != "-" {
        let missing = m.load_weights(Path::new(&a[2]), &mut gpu).expect("weights");
        assert!(missing.is_empty(), "not in the file: {missing:?}");
    }
    println!("{} parameters, window {t}", m.n_params());

    if a.get(5).is_some_and(|x| x == "options") {
        let texts: Vec<Vec<u8>> = (0..TEXTS as u64).map(|j| {
            let mut r = vec![0u8; real.len()];
            file.seek(SeekFrom::Start(offset + j * TEXT_STRIDE)).expect("seek");
            file.read_exact(&mut r).expect("text");
            r
        }).collect();
        return options(&mut m, &texts, &mut gpu);
    }
    if a.get(5).is_some_and(|x| x == "steps") {
        // Steps alone, e.g. for IARA_KPROF=1 or a profiler. Words after `steps` turn on
        // `half`, `split`, `record` (see DecodeOptions); `long`: context 3584..4095
        // instead of 200..1024.
        let on = |w: &str| a[6..].iter().any(|x| x == w);
        for w in &a[6..] { assert!(["half", "split", "record", "long"].contains(&w.as_str()), "unknown word {w}"); }
        let o = DecodeOptions { half_weights: on("half"), split_attention: on("split"), record: on("record") };
        let (first, end) = if on("long") { ((t - 512).max(PROMPT), t - 1) } else { (PROMPT, t.min(1024)) };
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).expect("cached path");
        g.set_options(&m, o, &mut gpu);
        g.start(&mut m, 0, &real[..first], &mut gpu);
        g.step(&mut m, &[Some(real[first])], &mut gpu);
        iara_hip::kprof::reset();
        let start = Instant::now();
        for &b in &real[first + 1..end] { g.step(&mut m, &[Some(b)], &mut gpu); }
        println!("{o:?}: {} steps at {first}..{end} bytes of context, {:.1} bytes/s", end - first - 1,
            (end - first - 1) as f64 / start.elapsed().as_secs_f64());
        return g.free(&mut m, &mut gpu);
    }

    // Real text, byte by byte, against the forward of every window.
    let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).expect("cached path");
    println!("caches: {:.0} MB", g.bytes() as f64 / 1e6);
    let dev = gpu.alloc_bytes(t).expect("window");
    let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
    let (mut before, mut worst, mut checked) = (Vec::new(), 0.0f64, 0);
    for n in PROMPT..=real.len() {
        let l = if n < real.len() { g.next_logits(&mut m, &real[..n], &mut gpu).to_vec() } else { Vec::new() };
        if n == real.len() || g.context(0).len() < before.len() {
            m.upload_windows(&before, dev, before.len(), 1, before.len(), &mut gpu).unwrap();
            m.forward_eval(&BatchInput { input: dev, target: dev, stride: before.len(), batch: 1, seq_len: before.len() }, &mut gpu);
            let mut want = vec![0.0f32; 256];
            for (k, got) in rows.drain(..) {
                m.logits_row(k - 1, &mut want, &mut gpu);
                let scale = want.iter().fold(0.0f32, |s, x| s.max(x.abs())) as f64;
                worst = worst.max(want.iter().zip(&got).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max) / scale);
                checked += 1;
            }
        }
        before = g.context(0).to_vec();
        rows.push((before.len(), l));
    }
    println!("real text: {checked} bytes, {} rebuilds, largest relative difference {worst:.1e}", g.rebuilds());

    // Greedy text until the window is full: both paths see the same context.
    let limit = t.min(1024);
    let mut texts = [real[..PROMPT].to_vec(), real[..PROMPT].to_vec()];
    let mut old = Generator::new(&mut m, &mut gpu);
    let mut gaps = Vec::new();
    g.next_logits(&mut m, &texts[1], &mut gpu);
    let mut l = g.logits(0).to_vec();
    let start = Instant::now();
    while texts[1].len() < limit {
        let (b, gap) = top2(&l);
        gaps.push(gap);
        texts[1].push(b as u8);
        l.copy_from_slice(g.next_logits(&mut m, &texts[1], &mut gpu));
    }
    let new_rate = (limit - PROMPT) as f64 / start.elapsed().as_secs_f64();
    let start = Instant::now();
    while texts[0].len() < limit && start.elapsed().as_secs() < 45 {
        let b = top2(old.next_logits(&mut m, &texts[0], &mut gpu)).0;
        texts[0].push(b as u8);
    }
    let n = texts[0].len();
    let old_rate = (n - PROMPT) as f64 / start.elapsed().as_secs_f64();
    match (PROMPT..n).find(|&i| texts[0][i] != texts[1][i]) {
        None => println!("greedy: {} bytes identical", n - PROMPT),
        Some(i) => println!("greedy: first difference at byte {} (gap of the two best logits {:.2e})", i - PROMPT, gaps[i - PROMPT]),
    }
    println!("bytes {PROMPT} to {n}: whole window {old_rate:.1} bytes/s, cached {new_rate:.1} bytes/s ({:.1}x)", new_rate / old_rate);
    // A full window, where the old path is slowest and the new one pays for rebuilds.
    let start = Instant::now();
    for k in 0..40 { old.next_logits(&mut m, &real[k..k + t], &mut gpu); }
    println!("whole window, {t} bytes of context: {:.1} bytes/s", 40.0 / start.elapsed().as_secs_f64());
    g.start(&mut m, 0, &real[..PROMPT], &mut gpu);
    let (n, start, before) = (t + t / 2, Instant::now(), g.rebuilds());
    for k in 0..n { let b = real[(PROMPT + k) % real.len()]; g.step(&mut m, &[Some(b)], &mut gpu); }
    println!("cached, {n} bytes with {} rebuilds: {:.1} bytes/s", g.rebuilds() - before, n as f64 / start.elapsed().as_secs_f64());
    let start = Instant::now();
    g.start(&mut m, 0, &real[..t - 1], &mut gpu);
    println!("start of a text of {} bytes: {:.1} ms", t - 1, start.elapsed().as_secs_f64() * 1e3);
    old.free(&mut m, &mut gpu);
    g.free(&mut m, &mut gpu);
    for used in [4usize, 8] {
        let mut g = CachedGenerator::new(&mut m, used, &mut gpu).expect("cached path");
        for s in 0..used { g.start(&mut m, s, &real[s..s + PROMPT], &mut gpu); }
        let (n, start) = ((t - PROMPT).min(400), Instant::now());
        for k in 0..n { let b = real[PROMPT + k]; g.step(&mut m, &[Some(b); 8][..used], &mut gpu); }
        println!("{used} sequences: {:.1} bytes/s together", (n * used) as f64 / start.elapsed().as_secs_f64());
        g.free(&mut m, &mut gpu);
    }
    println!("device memory of the process and the desktop: {:.2} GB", iara_hip::device::mem_info().map_or(0.0, |(f, all)| (all - f) as f64 / 1e9));
}

/// Bits of the real next byte under `logits`.
fn bits(logits: &[f32], next: u8) -> f64 {
    let top = logits.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x)) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - top).exp()).sum();
    ((top + sum.ln()) - logits[next as usize] as f64) / std::f64::consts::LN_2
}

/// Every option set over the same texts, at short and long context: speed, bits per
/// byte, and (teacher-forced: every step reads the real byte) distance to the reference.
fn options(m: &mut BrasaModel, texts: &[Vec<u8>], gpu: &mut GpuContext) {
    let t = m.config.max_seq_len;
    let reference = DecodeOptions { half_weights: false, split_attention: false, record: false };
    let sets = [
        ("reference (F32, one workgroup per head, eager)", reference),
        ("split attention", DecodeOptions { split_attention: true, ..reference }),
        ("split attention + recorded", DecodeOptions { split_attention: true, record: true, ..reference }),
        ("fp16 weights", DecodeOptions { half_weights: true, ..reference }),
        ("all three", DecodeOptions { half_weights: true, split_attention: true, record: true }),
    ];
    // Short: bytes PROMPT..1024. Long: the last 512 bytes before the window is full.
    let ranges = [PROMPT..t.min(1024), (t - 512).max(PROMPT)..t - 1];
    println!("{} texts, {TEXT_STRIDE} bytes apart; short context {}..{}, long context {}..{}",
        texts.len(), ranges[0].start, ranges[0].end, ranges[1].start, ranges[1].end);
    let mut want: [Vec<Vec<f32>>; 2] = Default::default();
    for (k, (name, o)) in sets.iter().enumerate() {
        let mut g = CachedGenerator::new(m, 1, gpu).expect("cached path");
        g.set_options(m, *o, gpu);
        let mut got: [Vec<Vec<f32>>; 2] = Default::default();
        let mut nll = [0.0f64; 2];
        let (mut bytes, mut secs) = ([0usize; 2], [0.0f64; 2]);
        for real in texts {
            for (r, range) in ranges.iter().enumerate() {
                let l = g.start(m, 0, &real[..range.start], gpu).to_vec();
                nll[r] += bits(&l, real[range.start]);
                got[r].push(l);
                let start = Instant::now();
                for i in range.clone() {
                    g.step(m, &[Some(real[i])], gpu);
                    if i + 1 < range.end { nll[r] += bits(g.logits(0), real[i + 1]); got[r].push(g.logits(0).to_vec()); }
                }
                secs[r] += start.elapsed().as_secs_f64();
                bytes[r] += range.len();
            }
        }
        if k == 0 { want = got.clone(); }
        let mut line = format!("{name}:");
        for r in 0..2 {
            let n = got[r].len();
            let (mut worst, mut same) = (0.0f64, 0usize);
            for (x, y) in got[r].iter().zip(&want[r]) {
                let scale = y.iter().fold(0.0f32, |s, v| s.max(v.abs())) as f64;
                worst = worst.max(x.iter().zip(y).map(|(p, q)| (p - q).abs() as f64).fold(0.0, f64::max) / scale);
                same += (top2(x).0 == top2(y).0) as usize;
            }
            line += &format!(" {} {}..{}: {:.1} bytes/s, {:.4} bits/byte, largest relative difference {worst:.2e}, same top byte {same}/{n};",
                ["short", "long"][r], ranges[r].start, ranges[r].end, bytes[r] as f64 / secs[r], nll[r] / n as f64);
        }
        println!("{line} F32 products {}; fp16 copies {:.0} MB", g.f32_products(), g.half_bytes() as f64 / 1e6);
        g.free(m, gpu);
    }
    println!("note: the comparison is teacher-forced (every step reads the real byte) and \"same top byte\" is greedy top-1 \
        agreement. Sampling with a temperature can still diverge: a logit moved by the largest relative difference above can \
        move a draw across the boundary between two bytes, and from that byte on the two texts differ completely.");
}
