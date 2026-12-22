//! Byte memory tool: build a container, search it with host and GPU engines, check they agree.
//!
//! `byte_memory build TEXT CONTAINER [THREADS]`
//! `byte_memory search CONTAINER QUESTIONS OUT_PREFIX [host|gpu|both]`
//!   QUESTIONS: one question per line, or a facts TSV (set, kind, key, question, accepted answers);
//!   with a TSV the share of questions whose accepted answer is inside the passage is reported.
//!   Writes OUT_PREFIX.windows (what was read per question) and prints timings and checks.
//!   Environment: HALF, CAP, BUDGET (search settings), THREADS (host), SINGLE (questions timed one
//!   by one, default 50), SECOND (a second question file, searched after the first with its pins),
//!   SAVE_PINS=1 (keep the pin board in the container).

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use iara_brasa::byte_memory::{build, recall_all, Engine, GpuEngine, HostEngine, Index, Pins, Recall, Settings};
use iara_hip::dispatch::GpuContext;

fn env(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// Lower case, letters and digits only, one space between words, a space at both ends.
fn plain(s: &str) -> String {
    let t: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    format!(" {} ", t.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Questions, and for a facts TSV their group and accepted answers.
fn questions(path: &str) -> (Vec<String>, Vec<(String, Vec<String>)>) {
    let text = std::fs::read_to_string(path).expect("questions");
    if path.ends_with(".tsv") {
        let rows: Vec<Vec<&str>> = text.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|c| c.len() >= 5 && c[1] != "statement").collect();
        (rows.iter().map(|c| c[3].to_string()).collect(), rows.iter().map(|c| (format!("{} {}", c[0], c[1]), c[4].split(';').map(String::from).collect())).collect())
    } else {
        (text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect(), Vec::new())
    }
}

fn describe(qs: &[String], r: &[Recall]) -> String {
    let mut o = String::new();
    for (i, (q, r)) in qs.iter().zip(r).enumerate() {
        let _ = writeln!(o, "=== {i}: {q}");
        let runs: Vec<String> = r.runs.iter().map(|x| format!("{:?} x{} w{}", String::from_utf8_lossy(&x.bytes), x.count, x.weight)).collect();
        let _ = writeln!(o, "runs: {}", runs.join(" | "));
        let _ = writeln!(o, "mentions read: {} | windows chosen: {}", r.mentions, r.chosen.len());
        for c in &r.chosen { let _ = writeln!(o, "  [{}..{}] score {} mask {:b}", c.a, c.b, c.score, c.mask); }
        let _ = writeln!(o, "PASSAGE ({} bytes): {}\n", r.passage.len(), r.passage);
    }
    o
}

fn same(a: &[Recall], b: &[Recall]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.passage == y.passage && x.chosen.iter().map(|c| (c.a, c.b, c.score, c.mask)).eq(y.chosen.iter().map(|c| (c.a, c.b, c.score, c.mask)))).count()
}

fn run(name: &str, e: &mut dyn Engine, total: u64, qs: &[Vec<u8>], s: &Settings, pins: Option<&mut Pins>) -> Vec<Recall> {
    let t0 = Instant::now();
    let (r, tm) = recall_all(e, total, qs, s, pins);
    let dt = t0.elapsed().as_secs_f64();
    println!("TIME {name}: {} questions in {:.3} s = {:.2} ms per question | probe {:.3} s ({} searched, {} from pins) | gather {:.3} s ({} runs, {} from pins) | score {:.3} s | select {:.3} s",
        qs.len(), dt, 1000.0 * dt / qs.len().max(1) as f64, tm.probe, tm.probes, tm.pinned_probes, tm.gather, tm.runs, tm.pinned_runs, tm.score, tm.select);
    r
}

fn single(name: &str, e: &mut dyn Engine, total: u64, qs: &[Vec<u8>], s: &Settings, n: usize) {
    let n = n.min(qs.len());
    if n == 0 { return }
    let mut ms: Vec<f64> = (0..n).map(|i| { let t0 = Instant::now(); recall_all(e, total, &qs[i..i + 1], s, None); 1000.0 * t0.elapsed().as_secs_f64() }).collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("LATENCY {name} one question at a time ({n}): median {:.2} ms, p90 {:.2} ms, max {:.2} ms", ms[n / 2], ms[n * 9 / 10], ms[n - 1]);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 2, "usage: byte_memory build TEXT CONTAINER [THREADS] | search CONTAINER QUESTIONS OUT_PREFIX [host|gpu|both]");
    let threads = env("THREADS", std::thread::available_parallelism().map_or(4, |n| n.get()));
    if a[1] == "build" {
        let threads = a.get(4).map_or(threads, |x| x.parse().expect("threads"));
        let t0 = Instant::now();
        let log = |m: &str| eprintln!("{:.1} s: {m}", t0.elapsed().as_secs_f64());
        let n = build(Path::new(&a[2]), Path::new(&a[3]), threads, &log).expect("build");
        let size = std::fs::metadata(&a[3]).map_or(0, |m| m.len());
        println!("BUILD {} entries, container {:.3} GB, {:.1} s with {threads} threads", n, size as f64 / 1e9, t0.elapsed().as_secs_f64());
        return;
    }
    if a[1] == "verify" {
        // Every entry is a word start, each once, and neighbours are in suffix order.
        let ix = Index::open(Path::new(&a[2])).expect("container");
        let t = ix.text();
        let starts = (0..t.len()).filter(|&i| iara_brasa::byte_memory::word_start(t, i)).count();
        let mut bad = 0usize;
        for i in 1..ix.count {
            let (p, q) = (ix.at(i - 1), ix.at(i));
            if iara_brasa::byte_memory::cmp_suffix(t, p, q).then(p.cmp(&q)).is_ge() || !iara_brasa::byte_memory::word_start(t, q) { bad += 1 }
        }
        println!("VERIFY {} entries, {} word starts in the text, {} neighbours out of order or not a start", ix.count, starts, bad);
        return;
    }
    let s = Settings { half: env("HALF", 300), cap: env("CAP", 200), budget: env("BUDGET", 1500), pool: 0 };
    let ix = Index::open(Path::new(&a[2])).expect("container");
    println!("INDEX {}", ix.info.replace('\n', " | "));
    let (qs, gold) = questions(&a[3]);
    let qb: Vec<Vec<u8>> = qs.iter().map(|q| q.as_bytes().to_vec()).collect();
    let which = a.get(5).map_or("both", String::as_str);
    let total = ix.count as u64;
    let mut host_r = None;
    if which != "gpu" {
        let mut h = HostEngine { ix: &ix, threads };
        host_r = Some(run("host", &mut h, total, &qb, &s, None));
        single("host", &mut h, total, &qb, &s, env("SINGLE", 50));
    }
    let mut out = None;
    if which != "host" {
        let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
        let (free0, all) = iara_hip::device::mem_info().expect("mem info");
        let mut g = GpuEngine::load(&ix, &mut gpu);
        let (free1, _) = iara_hip::device::mem_info().expect("mem info");
        println!("VRAM load: {:.3} GB in {:.2} s ({:.2} GB/s) | device free {:.1} -> {:.1} of {:.1} GB",
            g.vram_bytes as f64 / 1e9, g.load_seconds, g.vram_bytes as f64 / 1e9 / g.load_seconds, free0 as f64 / 1e9, free1 as f64 / 1e9, all as f64 / 1e9);
        let gr = run("gpu", &mut g, total, &qb, &s, None);
        let _ = run("gpu again", &mut g, total, &qb, &s, None);
        if let Some(h) = &host_r { println!("CHECK gpu == host: {} of {} questions identical (windows, scores, masks, passage)", same(&gr, h), qs.len()); }
        single("gpu", &mut g, total, &qb, &s, env("SINGLE", 50));
        // Pin board: cold pass fills it, warm pass reads it; answers must not change.
        let mut pins = ix.load_pins().expect("pins");
        println!("PINS in the container: {} searches, {} runs", pins.probes.len(), pins.runs.len());
        let cold = run("gpu pins cold", &mut g, total, &qb, &s, Some(&mut pins));
        let warm = run("gpu pins warm", &mut g, total, &qb, &s, Some(&mut pins));
        println!("CHECK pins: cold {} / warm {} of {} identical to the search without pins | board {} searches, {} runs, {:.1} MB of windows",
            same(&cold, &gr), same(&warm, &gr), qs.len(), pins.probes.len(), pins.runs.len(),
            pins.runs.values().map(|r| r.windows.len() * 24).sum::<usize>() as f64 / 1e6);
        if let Ok(second) = std::env::var("SECOND") {
            let (q2, _) = questions(&second);
            let q2b: Vec<Vec<u8>> = q2.iter().map(|q| q.as_bytes().to_vec()).collect();
            let plain2 = run("second set, no pins", &mut g, total, &q2b, &s, None);
            let pinned2 = run("second set, with the first set's pins", &mut g, total, &q2b, &s, Some(&mut pins));
            println!("CHECK pins second set: {} of {} identical", same(&pinned2, &plain2), q2.len());
            let mut h = HostEngine { ix: &ix, threads };
            let _ = run("host second set, no pins", &mut h, total, &q2b, &s, None);
        }
        if std::env::var("SAVE_PINS").is_ok() { drop(g); ix.save_pins(&pins).expect("save pins"); println!("PINS saved"); }
        out = Some(gr);
    }
    let r = out.or(host_r).expect("an engine ran");
    std::fs::write(format!("{}.windows", a[4]), describe(&qs, &r)).expect("windows file");
    if !gold.is_empty() {
        let mut by: std::collections::BTreeMap<String, [usize; 2]> = Default::default();
        for ((g, acc), r) in gold.iter().zip(&r) {
            let p = plain(&r.passage);
            let hit = acc.iter().any(|x| { let x = plain(x); x.len() > 2 && p.contains(&x) });
            let e = by.entry(g.clone()).or_default();
            e[0] += hit as usize; e[1] += 1;
        }
        for (g, [h, n]) in by { println!("HIT {g}: {h} of {n} = {:.1} %", 100.0 * h as f64 / n as f64); }
    }
    let empty = r.iter().filter(|x| x.passage.is_empty()).count();
    let mean = r.iter().map(|x| x.passage.len()).sum::<usize>() as f64 / r.len().max(1) as f64;
    println!("PASSAGES: {} empty of {}, mean {:.0} bytes", empty, r.len(), mean);
}
