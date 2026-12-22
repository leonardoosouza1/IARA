//! The byte bank and a model, measured byte by byte on plain text (see `bank_mix.rs`).
//!
//! `joint overlap CONTAINER TEXT OUT.tsv`
//!     per document of TEXT (blank-line separated): 60-byte pieces taken at word starts, how many occur in the bank
//! `joint bank CONTAINER TEXT OUT.bin SHIFT`
//!     per target byte `j` of TEXT: what the bank says after `TEXT[..j]` (SHIFT = 0), or after the context that ends
//!     SHIFT bytes later in the text (control: the bank speaks about another place). Records of [`REC`] bytes.
//! `joint score CFG WEIGHTS TEXT OUT.bin [CONTAINER]`
//!     per target byte: the model's probability of the byte and its entropy (bits), windows of the model's length
//!     every half window (each byte scored once, with at least half a window of context). CONTAINER: the bank of a
//!     model whose copier is in bank mode (its output is then the mixed distribution); MUTE=1 silences the bank.
//! `joint levels CONTAINER TEXT OUT.bin SHIFT`
//!     per target byte: up to 8 word-start suffixes of the context that occur in the bank (longest first) with their
//!     next-byte counts: the input of the RAM-memory form (a cascade over match lengths)
//! `joint fit TEXT MODEL.bin BANK.bin SHIFT.bin OVERLAP.tsv [FULL.bin LEVELS.bin LEVELS_SHIFT.bin]`
//!     bits per byte of the model alone, the bank alone, a fixed mix and a fitted mix (gate on match length,
//!     occurrences, distinct documents, bank and model entropy), fitted on the even documents and reported on the
//!     odd ones; the same pipeline on the shifted bank (control); breakdowns by match length, by word position and
//!     by overlap of the document with the bank; the oracle (better of model and bank per byte); with the optional
//!     files also the RAM-memory form (cascade over match lengths, gate with the model's view of each favourite byte).
//!
//! Environment: THREADS (CPU passes, default all cores), PER (windows per forward, default 2), WIN (window bytes,
//! default the model's length), PIECE (overlap piece bytes, default 60).

use std::path::Path;
use std::time::Instant;

use iara_brasa::answer_memory::range;
use iara_brasa::bank_mix::{self, Docs, Stats};
use iara_brasa::bank_voice::{Matcher, CAP};
use iara_brasa::batched::BatchInput;
use iara_brasa::byte_memory::{is_word, word_start, Index};
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;

/// Bytes per bank record: len u16, distinct u16, n u32, count of the target u32, count of the most frequent
/// next byte u32, distinct-document share f32, bank entropy f32, truncated probability of the target f32.
const REC: usize = 28;

fn env(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn threads() -> usize { env("THREADS", std::thread::available_parallelism().map_or(4, |n| n.get())) }

/// One target byte as the bank sees it.
#[derive(Clone, Copy, Default, Debug)]
struct Bank { len: u16, distinct: u16, n: u32, c: u32, top: u32, docfrac: f32, entropy: f32, ptrunc: f32 }

impl Bank {
    fn put(&self, o: &mut [u8]) {
        o[0..2].copy_from_slice(&self.len.to_le_bytes());
        o[2..4].copy_from_slice(&self.distinct.to_le_bytes());
        o[4..8].copy_from_slice(&self.n.to_le_bytes());
        o[8..12].copy_from_slice(&self.c.to_le_bytes());
        o[12..16].copy_from_slice(&self.top.to_le_bytes());
        o[16..20].copy_from_slice(&self.docfrac.to_le_bytes());
        o[20..24].copy_from_slice(&self.entropy.to_le_bytes());
        o[24..28].copy_from_slice(&self.ptrunc.to_le_bytes());
    }
    fn get(o: &[u8]) -> Self {
        let u16_ = |a: usize| u16::from_le_bytes([o[a], o[a + 1]]);
        let u32_ = |a: usize| u32::from_le_bytes(o[a..a + 4].try_into().unwrap());
        let f32_ = |a: usize| f32::from_le_bytes(o[a..a + 4].try_into().unwrap());
        Self { len: u16_(0), distinct: u16_(2), n: u32_(4), c: u32_(8), top: u32_(12), docfrac: f32_(16), entropy: f32_(20), ptrunc: f32_(24) }
    }
}

fn record(s: &Stats, y: u8, counts: &[u64; 256]) -> Bank {
    if s.n == 0 { return Bank::default() }
    Bank { len: s.len, distinct: s.distinct, n: s.n.min(u32::MAX as u64) as u32, c: counts[y as usize].min(u32::MAX as u64) as u32,
        top: s.top[0].1.min(u32::MAX as u64) as u32, docfrac: s.docfrac, entropy: s.entropy, ptrunc: bank_mix::truncated_p(s, y) as f32 }
}

// ── overlap ─────────────────────────────────────────────────────────

fn overlap(ix: &Index, text: &[u8], out: &str) {
    let piece = env("PIECE", 60);
    let docs = Docs::scan(text, 1);
    let nd = docs.len();
    let starts: Vec<usize> = docs.starts().iter().map(|&x| x as usize).collect();
    let t = threads();
    let per = nd.div_ceil(t).max(1);
    let rows: Vec<(usize, usize, usize, usize, usize)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..t).map(|k| {
            let starts = &starts;
            s.spawn(move || {
                let mut v = Vec::new();
                for d in k * per..((k + 1) * per).min(nd) {
                    let a = starts[d];
                    let b = if d + 1 < nd { starts[d + 1] } else { text.len() };
                    let (mut pieces, mut found, mut next) = (0, 0, a);
                    for i in a..b {
                        if i < next || i + piece > b || !word_start(text, i) { continue }
                        pieces += 1;
                        let (lo, hi) = range(ix, &text[i..i + piece]);
                        if lo < hi { found += 1 }
                        next = i + piece;
                    }
                    v.push((d, a, b - a, pieces, found));
                }
                v
            })
        }).collect();
        hs.into_iter().flat_map(|h| h.join().expect("overlap")).collect()
    });
    let mut o = String::from("doc\tstart\tbytes\tpieces\tfound\n");
    let (mut p, mut f) = (0, 0);
    for (d, a, n, pi, fo) in &rows { o += &format!("{d}\t{a}\t{n}\t{pi}\t{fo}\n"); p += pi; f += fo; }
    std::fs::write(out, o).expect("write overlap");
    println!("overlap: {nd} documents, {p} pieces of {piece} bytes, {f} found in the bank ({:.2} %)", 100.0 * f as f64 / p.max(1) as f64);
}

// ── bank pass ───────────────────────────────────────────────────────

fn bank_pass(ix: &Index, text: &[u8], out: &str, shift: usize) {
    let t0 = Instant::now();
    let docs = Docs::scan(ix.text(), threads());
    println!("bank: {} bytes, {} word starts, {} documents ({:.1} s)", ix.text().len(), ix.count, docs.len(), t0.elapsed().as_secs_f64());
    let n = text.len();
    let t = threads();
    let chunk = n.div_ceil(t).max(1);
    let t1 = Instant::now();
    let parts: Vec<Vec<(usize, Bank)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..t).map(|k| {
            let docs = &docs;
            s.spawn(move || {
                // Contexts text[..p] for p in [a, b); the target paired with context p is text[(p - shift) mod n].
                let (a, b) = ((k * chunk).max(1).min(n), ((k + 1) * chunk).min(n));
                let mut v = Vec::with_capacity(b.saturating_sub(a));
                if a >= b { return v }
                let mut m = Matcher::new(ix);
                m.feed(&text[a.saturating_sub(2 * CAP)..a]);
                for p in a..b {
                    let j = (p + n - shift % n) % n;
                    if j != 0 {
                        let (st, look) = bank_mix::stats(&m, Some(docs));
                        v.push((j, record(&st, text[j], &look.counts)));
                    }
                    m.push(text[p]);
                }
                v
            })
        }).collect();
        hs.into_iter().map(|h| h.join().expect("bank pass")).collect()
    });
    let mut buf = vec![0u8; n * REC];
    let mut matched = 0usize;
    for (j, r) in parts.into_iter().flatten() { if r.n > 0 { matched += 1 } r.put(&mut buf[j * REC..(j + 1) * REC]) }
    std::fs::write(out, &buf).expect("write bank records");
    let us = t1.elapsed().as_secs_f64() * 1e6 / n as f64 * t as f64;
    println!("bank pass: {n} bytes, shift {shift}, matched {:.2} %, {:.1} s ({us:.1} us per byte per thread)", 100.0 * matched as f64 / n as f64, t1.elapsed().as_secs_f64());
}

// ── model pass ──────────────────────────────────────────────────────

fn score(cfg_path: &str, weights: &str, text: &[u8], out: &str, bank: Option<&str>) {
    let cfg = BrasaConfig::from_json(&std::fs::read_to_string(cfg_path).expect("config")).expect("config");
    if cfg.arch.copier.is_bank() {
        let b = bank.expect("this model's copier reads the bank: give the CONTAINER");
        bank_mix::set_bank(Path::new(b), threads()).expect("bank");
        if env("MUTE", 0) == 1 { bank_mix::mute(true) }
    }
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut m = BrasaModel::new(cfg.clone());
    m.init_weights(1, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    let missing = m.load_weights(Path::new(weights), &mut gpu).expect("weights");
    // A model trained without a bank copier can be scored with one (the residual has no trained parameter).
    let missing: Vec<&String> = missing.iter().filter(|n| n.as_str() != "brasa.copy.gate").collect();
    assert!(missing.is_empty(), "not in the file: {missing:?}");
    let w = env("WIN", cfg.max_seq_len).min(cfg.max_seq_len);
    let half = w / 2;
    let per = env("PER", 2);
    let n = text.len();
    let starts: Vec<usize> = (0..).map(|k| k * half).take_while(|&s| s == 0 || s + half < n).collect();
    let dev = gpu.alloc_bytes(per * w).expect("alloc");
    let mut logits = vec![0f32; per * w * 256];
    let mut res = vec![(f32::NAN, f32::NAN); n];
    // FULL=path: every byte's distribution, round(-ln p * 16) clamped to 255 (one byte per value).
    let full_path = std::env::var("FULL").ok();
    let mut full = if full_path.is_some() { vec![255u8; n * 256] } else { Vec::new() };
    let t0 = Instant::now();
    for (gi, group) in starts.chunks(per).enumerate() {
        let mut buf = vec![b' '; group.len() * w];
        for (b, &s) in group.iter().enumerate() {
            let e = (s + w).min(n);
            buf[b * w..b * w + (e - s)].copy_from_slice(&text[s..e]);
        }
        m.upload_windows(&buf, dev, w, group.len(), w, &mut gpu).expect("upload");
        m.forward_eval(&BatchInput { input: dev, target: dev, stride: w, batch: group.len(), seq_len: w }, &mut gpu);
        m.logits_rows(0, group.len() * w, &mut logits, &mut gpu);
        for (b, &s) in group.iter().enumerate() {
            let lo = if s == 0 { 0 } else { half };
            for r in lo..w {
                let j = s + r + 1;
                if j >= n { break }
                let row = &logits[(b * w + r) * 256..(b * w + r + 1) * 256];
                let mx = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
                let mut z = 0.0;
                for &v in row { z += (v as f64 - mx).exp() }
                let mut h = 0.0;
                for &v in row { let p = (v as f64 - mx).exp() / z; if p > 0.0 { h -= p * p.log2() } }
                res[j] = (((row[text[j] as usize] as f64 - mx).exp() / z) as f32, h as f32);
                if !full.is_empty() {
                    let lz = z.ln();
                    for (c, &v) in row.iter().enumerate() { full[j * 256 + c] = ((-(v as f64 - mx - lz)) * 16.0).round().clamp(0.0, 255.0) as u8 }
                }
            }
        }
        if gi % 200 == 0 { eprintln!("score: window group {gi} of {} ({:.0} s)", starts.len().div_ceil(per), t0.elapsed().as_secs_f64()) }
    }
    // SAFETY: allocated above.
    unsafe { gpu.free(dev) }.ok();
    let mut o = Vec::with_capacity(n * 8);
    let (mut bits, mut cnt) = (0.0, 0usize);
    for &(p, h) in &res {
        o.extend_from_slice(&p.to_le_bytes());
        o.extend_from_slice(&h.to_le_bytes());
        if p.is_finite() { bits -= (p.max(1e-30) as f64).log2(); cnt += 1 }
    }
    std::fs::write(out, o).expect("write scores");
    if let Some(fp) = full_path { std::fs::write(fp, &full).expect("write distributions") }
    println!("score: {cnt} bytes, {:.4} bits per byte, window {w}, {:.1} s", bits / cnt as f64, t0.elapsed().as_secs_f64());
}

// ── levels pass (the RAM-memory form) ───────────────────────────────

/// Levels kept per byte: the longest matching word-start suffix and the next shorter ones.
const LV: usize = 8;
/// Bytes per level record: len u16, distinct u16, n u32, count of the target u32, count of the favourite u32,
/// favourite byte u8, 3 bytes of padding. A byte has `LV` records, longest first; n = 0 ends the list.
const LREC: usize = 20;

/// Next-byte counts over the suffix array range `[lo, hi)` of a suffix of `len` bytes.
fn range_counts(ix: &Index, lo: usize, hi: usize, len: usize) -> [u64; 256] {
    let t = ix.text();
    let mut counts = [0u64; 256];
    let mut i = lo;
    while i < hi {
        let c = iara_brasa::byte_memory::byte_at(t, ix.at(i) + len);
        let (mut a, mut b) = (i + 1, hi);
        while a < b { let m = (a + b) / 2; if iara_brasa::byte_memory::byte_at(t, ix.at(m) + len) <= c { a = m + 1 } else { b = m } }
        if c >= 0 { counts[c as usize] += (a - i) as u64 }
        i = a;
    }
    counts
}

fn levels_pass(ix: &Index, text: &[u8], out: &str, shift: usize) {
    let n = text.len();
    let t = threads();
    let chunk = n.div_ceil(t).max(1);
    let t1 = Instant::now();
    let parts: Vec<Vec<(usize, Vec<u8>)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..t).map(|k| {
            s.spawn(move || {
                let (a, b) = ((k * chunk).max(1).min(n), ((k + 1) * chunk).min(n));
                let mut v = Vec::with_capacity(b.saturating_sub(a));
                if a >= b { return v }
                let mut m = Matcher::new(ix);
                let w0 = a.saturating_sub(2 * CAP);
                m.feed(&text[w0..a]);
                for p in a..b {
                    // Context text[..p]; the target paired with it is text[j], j = (p - shift) mod n.
                    let j = (p + n - shift % n) % n;
                    let mut rec = vec![0u8; LV * LREC];
                    if let (Some((lo, hi)), true) = (m.range(), j != 0) {
                        let len0 = m.look().len;
                        let k0 = p - len0;
                        // Word starts after k0 inside the context, nearest first (longest suffixes first).
                        let mut ks = vec![k0];
                        for k in k0 + 1..p { if ks.len() == LV { break } if word_start(text, k) && k > w0 { ks.push(k) } }
                        for (l, &k) in ks.iter().enumerate() {
                            let len = p - k;
                            let (lo, hi) = if l == 0 { (lo, hi) } else { range(ix, &text[k..p]) };
                            if lo >= hi { break }
                            let c = range_counts(ix, lo, hi, len);
                            let nn: u64 = c.iter().sum();
                            if nn == 0 { break }
                            let (fav, top) = c.iter().enumerate().max_by(|x, y| x.1.cmp(y.1).then(y.0.cmp(&x.0))).map(|(b, &c)| (b as u8, c)).unwrap();
                            let o = &mut rec[l * LREC..(l + 1) * LREC];
                            o[0..2].copy_from_slice(&(len.min(65535) as u16).to_le_bytes());
                            o[2..4].copy_from_slice(&(c.iter().filter(|&&x| x > 0).count() as u16).to_le_bytes());
                            o[4..8].copy_from_slice(&(nn.min(u32::MAX as u64) as u32).to_le_bytes());
                            o[8..12].copy_from_slice(&(c[text[j] as usize].min(u32::MAX as u64) as u32).to_le_bytes());
                            o[12..16].copy_from_slice(&(top.min(u32::MAX as u64) as u32).to_le_bytes());
                            o[16] = fav;
                        }
                    }
                    v.push((j, rec));
                    m.push(text[p]);
                }
                v
            })
        }).collect();
        hs.into_iter().map(|h| h.join().expect("levels pass")).collect()
    });
    let mut buf = vec![0u8; n * LV * LREC];
    for (j, r) in parts.into_iter().flatten() { buf[j * LV * LREC..(j + 1) * LV * LREC].copy_from_slice(&r) }
    std::fs::write(out, &buf).expect("write levels");
    println!("levels pass: {n} bytes, {:.1} s ({:.1} us per byte per thread)", t1.elapsed().as_secs_f64(), t1.elapsed().as_secs_f64() * 1e6 / n as f64 * t as f64);
}

/// One level of one byte, as read back.
#[derive(Clone, Copy, Default)]
struct Level { len: u16, distinct: u16, n: u32, c: u32, top: u32, fav: u8 }

fn read_levels(buf: &[u8], j: usize) -> Vec<Level> {
    let mut v = Vec::new();
    for l in 0..LV {
        let o = &buf[(j * LV + l) * LREC..(j * LV + l + 1) * LREC];
        let n = u32::from_le_bytes(o[4..8].try_into().unwrap());
        if n == 0 { break }
        v.push(Level { len: u16::from_le_bytes([o[0], o[1]]), distinct: u16::from_le_bytes([o[2], o[3]]), n,
            c: u32::from_le_bytes(o[8..12].try_into().unwrap()), top: u32::from_le_bytes(o[12..16].try_into().unwrap()), fav: o[16] });
    }
    // Cascade order: shortest first.
    v.reverse();
    v
}

/// Features of the cascade gate at one level (as the RAM memory: evidence and the model's doubt).
const G: usize = 9;
fn psi(l: &Level, hm: f64, lnp_fav: f64, agree: bool, longest: bool) -> [f64; G] {
    [1.0, (l.n as f64).ln() / 20.0, (l.len.max(1) as f64).ln() / 5.0, l.top as f64 / l.n as f64, (l.distinct.max(1) as f64).ln() / 5.0,
        hm / 8.0, lnp_fav / 10.0, agree as u8 as f64, longest as u8 as f64]
}

/// One byte for the cascade: model probability and the levels with their features.
struct Casc { pm: f64, doc: usize, lv: Vec<(f64, [f64; G])> }

fn cascade_p(r: &Casc, th: &[f64; G]) -> f64 {
    let mut p = r.pm;
    for (q, f) in &r.lv {
        let a = sigmoid(f.iter().zip(th).map(|(x, w)| x * w).sum());
        p = (1.0 - a) * p + a * q;
    }
    p
}

fn fit_cascade(rows: &[&Casc]) -> [f64; G] {
    let mut th = [0.0f64; G];
    th[0] = -2.0;
    let (mut m1, mut m2) = ([0.0f64; G], [0.0f64; G]);
    let t = threads();
    let chunk = rows.len().div_ceil(t).max(1);
    for it in 1..=300 {
        let g: [f64; G] = std::thread::scope(|s| {
            let hs: Vec<_> = rows.chunks(chunk).map(|part| {
                let th = &th;
                s.spawn(move || {
                    let mut g = [0.0f64; G];
                    let mut st: Vec<(f64, f64, f64)> = Vec::new();
                    for r in part {
                        st.clear();
                        let mut p = r.pm;
                        for (q, f) in &r.lv {
                            let a = sigmoid(f.iter().zip(th.iter()).map(|(x, w)| x * w).sum());
                            st.push((a, *q, p));
                            p = (1.0 - a) * p + a * q;
                        }
                        let mut up = -1.0 / p.max(1e-300);
                        for (k, &(a, q, prev)) in st.iter().enumerate().rev() {
                            let d = up * (q - prev) * a * (1.0 - a);
                            for i in 0..G { g[i] += d * r.lv[k].1[i] }
                            up *= 1.0 - a;
                        }
                    }
                    g
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).fold([0.0; G], |mut a, b| { for k in 0..G { a[k] += b[k] } a })
        });
        for k in 0..G {
            let gk = g[k] / rows.len() as f64;
            m1[k] = 0.9 * m1[k] + 0.1 * gk;
            m2[k] = 0.999 * m2[k] + 0.001 * gk * gk;
            th[k] -= 0.05 * (m1[k] / (1.0 - 0.9f64.powi(it))) / ((m2[k] / (1.0 - 0.999f64.powi(it))).sqrt() + 1e-8);
        }
    }
    th
}

/// The RAM-memory form on the same rows: fitted on even documents, reported on odd ones, with the shifted control.
fn report_cascade(text: &[u8], model: &[u8], full: &[u8], lv: &[u8], lv_shift: &[u8], overlap_cls: &[u8]) {
    let n = text.len();
    let docs = Docs::scan(text, 1);
    let build = |buf: &[u8]| -> Vec<Casc> {
        let mut out = Vec::with_capacity(n);
        for j in 1..n {
            let pm = f32::from_le_bytes(model[j * 8..j * 8 + 4].try_into().unwrap()) as f64;
            let hm = f32::from_le_bytes(model[j * 8 + 4..j * 8 + 8].try_into().unwrap()) as f64;
            if !pm.is_finite() { continue }
            let ls = read_levels(buf, j);
            let longest_fav = ls.last().map(|l| l.fav);
            let k = ls.len();
            let lvv: Vec<(f64, [f64; G])> = ls.iter().enumerate().map(|(i, l)| {
                let lnp_fav = -(full[j * 256 + l.fav as usize] as f64) / 16.0;
                (l.c as f64 / l.n as f64, psi(l, hm, lnp_fav, Some(l.fav) == longest_fav, i + 1 == k))
            }).collect();
            out.push(Casc { pm: pm.max(1e-30), doc: docs.of(j), lv: lvv });
        }
        out
    };
    let bits = |v: &[&Casc], th: Option<&[f64; G]>| v.iter().map(|r| -(match th { Some(t) => cascade_p(r, t), None => r.pm }).max(1e-300).log2()).sum::<f64>() / v.len().max(1) as f64;
    println!("\n== RAM-memory form (cascade over up to {LV} word-start match lengths, shortest first; gate on evidence + model doubt) ==");
    for (name, buf) in [("real", lv), ("control (context half the text away)", lv_shift)] {
        let rows = build(buf);
        let a: Vec<&Casc> = rows.iter().filter(|r| r.doc % 2 == 0).collect();
        let b: Vec<&Casc> = rows.iter().filter(|r| r.doc % 2 == 1).collect();
        let th = fit_cascade(&a);
        let (base, mix) = (bits(&b, None), bits(&b, Some(&th)));
        println!("{name}: model alone {base:.4} | cascade {mix:.4} ({:+.4} bits/byte, {:+.2} %) | gate {}", mix - base, 100.0 * (mix / base - 1.0),
            th.iter().map(|x| format!("{x:+.2}")).collect::<Vec<_>>().join(" "));
        if name != "real" { continue }
        for (g, cname) in ["low <=5%", "middle", "high >=30%", "no piece"].iter().enumerate() {
            let v: Vec<&Casc> = b.iter().copied().filter(|r| overlap_cls.get(r.doc).copied() == Some(g as u8)).collect();
            if v.is_empty() { continue }
            println!("  overlap {cname:<11} {:>6.2} % of bytes | model {:.4} | cascade {:.4} | gain {:+.4}", 100.0 * v.len() as f64 / b.len() as f64,
                bits(&v, None), bits(&v, Some(&th)), bits(&v, Some(&th)) - bits(&v, None));
        }
    }
}

// ── fit and report ──────────────────────────────────────────────────

/// Features of the gate. Every one is known before the target byte is read.
const F: usize = 10;
const NAMES: [&str; F] = ["bias", "len/64", "ln len/5", "ln n/20", "doc share", "H bank/8", "top share", "H model/8", "in word", "ln distinct/5"];

/// One scored target byte.
#[derive(Clone, Copy)]
struct Row { pm: f64, hm: f64, b: Bank, doc: usize, kind: u8, cls: u8, phi: [f64; F] }

fn phi(b: &Bank, hm: f64, in_word: bool) -> [f64; F] {
    if b.n == 0 { return [0.0; F] }
    let len = b.len.max(1) as f64;
    [1.0, len.min(128.0) / 64.0, len.ln() / 5.0, (b.n as f64).ln() / 20.0, b.docfrac as f64, b.entropy as f64 / 8.0,
        b.top as f64 / b.n as f64, hm / 8.0, in_word as u8 as f64, (b.distinct.max(1) as f64).ln() / 5.0]
}

/// Which bank estimate feeds the mix.
#[derive(Clone, Copy, PartialEq)]
enum Q { Mle, WittenBell, Truncated }

fn q_of(b: &Bank, q: Q) -> f64 {
    if b.n == 0 { return 0.0 }
    let (c, n, d) = (b.c as f64, b.n as f64, b.distinct as f64);
    match q { Q::Mle => c / n, Q::WittenBell => (c + d / 256.0) / (n + d), Q::Truncated => b.ptrunc as f64 }
}

fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }

/// Gate weight of a row under `theta`, with features outside `mask` set to zero.
fn gate(r: &Row, theta: &[f64; F], mask: &[bool; F]) -> f64 {
    if r.b.n == 0 { return 0.0 }
    let mut s = 0.0;
    for k in 0..F { if mask[k] { s += theta[k] * r.phi[k] } }
    sigmoid(s)
}

fn mixed(r: &Row, w: f64, q: Q) -> f64 { (1.0 - w) * r.pm + w * q_of(&r.b, q) }

/// Fit the gate on `rows` by full-batch Adam on the mean bits.
fn fit(rows: &[Row], q: Q, mask: &[bool; F]) -> [f64; F] {
    let mut th = [0.0f64; F];
    th[0] = -2.0;
    let (mut m1, mut m2) = ([0.0f64; F], [0.0f64; F]);
    let (lr, b1, b2) = (0.05, 0.9, 0.999);
    let t = threads();
    let chunk = rows.len().div_ceil(t).max(1);
    for it in 1..=400 {
        let g: [f64; F] = std::thread::scope(|s| {
            let hs: Vec<_> = rows.chunks(chunk).map(|part| {
                let th = &th;
                s.spawn(move || {
                    let mut g = [0.0f64; F];
                    for r in part {
                        if r.b.n == 0 { continue }
                        let w = gate(r, th, mask);
                        let qq = q_of(&r.b, q);
                        let p = (1.0 - w) * r.pm + w * qq;
                        // d(-ln p)/ds = -(q - pm) w (1 - w) / p
                        let d = -(qq - r.pm) * w * (1.0 - w) / p.max(1e-300);
                        for k in 0..F { if mask[k] { g[k] += d * r.phi[k] } }
                    }
                    g
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).fold([0.0; F], |mut a, b| { for k in 0..F { a[k] += b[k] } a })
        });
        for k in 0..F {
            if !mask[k] { continue }
            let gk = g[k] / rows.len() as f64;
            m1[k] = b1 * m1[k] + (1.0 - b1) * gk;
            m2[k] = b2 * m2[k] + (1.0 - b2) * gk * gk;
            let (h1, h2) = (m1[k] / (1.0 - b1.powi(it)), m2[k] / (1.0 - b2.powi(it)));
            th[k] -= lr * h1 / (h2.sqrt() + 1e-8);
        }
    }
    th
}

fn bits(rows: &[Row], p: impl Fn(&Row) -> f64) -> f64 {
    rows.iter().map(|r| -p(r).max(1e-300).log2()).sum::<f64>() / rows.len().max(1) as f64
}

/// Mean over documents resampled with replacement (200 draws) of the per-byte gain: 2.5 and 97.5 percentiles.
fn ci(rows: &[Row], gain: impl Fn(&Row) -> f64) -> (f64, f64) {
    let mut per: std::collections::BTreeMap<usize, (f64, usize)> = Default::default();
    for r in rows { let e = per.entry(r.doc).or_default(); e.0 += gain(r); e.1 += 1 }
    let docs: Vec<(f64, usize)> = per.into_values().collect();
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    let mut draws = Vec::with_capacity(200);
    for _ in 0..200 {
        let (mut s, mut c) = (0.0, 0usize);
        for _ in 0..docs.len() {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let d = docs[(st % docs.len() as u64) as usize];
            s += d.0; c += d.1;
        }
        draws.push(s / c.max(1) as f64);
    }
    draws.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (draws[5], draws[194])
}

fn load_rows(text: &[u8], model: &[u8], bank: &[u8], overlap: &str) -> Vec<Row> {
    let n = text.len();
    assert_eq!(model.len(), n * 8, "model records");
    assert_eq!(bank.len(), n * REC, "bank records");
    let docs = Docs::scan(text, 1);
    // Overlap class per document: 0 low (<= 5 % of pieces found), 1 middle, 2 high (>= 30 %), 3 no piece.
    let mut cls = vec![3u8; docs.len()];
    for l in overlap.lines().skip(1) {
        let c: Vec<usize> = l.split('\t').map(|x| x.parse().unwrap()).collect();
        let (d, pieces, found) = (c[0], c[3], c[4]);
        if d < cls.len() && pieces > 0 {
            let s = found as f64 / pieces as f64;
            cls[d] = if s <= 0.05 { 0 } else if s >= 0.30 { 2 } else { 1 };
        }
    }
    let mut rows = Vec::with_capacity(n);
    for j in 1..n {
        let pm = f32::from_le_bytes(model[j * 8..j * 8 + 4].try_into().unwrap()) as f64;
        let hm = f32::from_le_bytes(model[j * 8 + 4..j * 8 + 8].try_into().unwrap()) as f64;
        if !pm.is_finite() { continue }
        let b = Bank::get(&bank[j * REC..(j + 1) * REC]);
        let kind = if word_start(text, j) { 0 } else if is_word(text[j]) { 1 } else { 2 };
        let d = docs.of(j);
        rows.push(Row { pm: pm.max(1e-30), hm, b, doc: d, kind, cls: cls[d], phi: phi(&b, hm, is_word(text[j - 1])) });
    }
    rows
}

fn report(text: &[u8], model: &[u8], bank: &[u8], shifted: &[u8], overlap: &str, cascade: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>) {
    let rows = load_rows(text, model, bank, overlap);
    let ctl = load_rows(text, model, shifted, overlap);
    let split = |v: &[Row]| -> (Vec<Row>, Vec<Row>) { v.iter().partition(|r| r.doc % 2 == 0) };
    let (a, b) = split(&rows);
    let (ca, cb) = split(&ctl);
    let all = [true; F];
    println!("rows: {} scored bytes, fit half (even documents) {} bytes, report half (odd documents) {} bytes", rows.len(), a.len(), b.len());
    let matched = b.iter().filter(|r| r.b.n > 0).count() as f64 / b.len() as f64;
    println!("bank match on the report half: {:.2} % of bytes", 100.0 * matched);
    let base = bits(&b, |r| r.pm);
    println!("\n== Report half (odd documents) ==");
    println!("model alone                        {base:.4} bits/byte");
    let wb = |r: &Row| if r.b.n == 0 { 1.0 / 256.0 } else { q_of(&r.b, Q::WittenBell) };
    let kt = |r: &Row| if r.b.n == 0 { 1.0 / 256.0 } else { (r.b.c as f64 + 0.5) / (r.b.n as f64 + 128.0) };
    println!("bank alone, Witten-Bell to uniform {:.4}", bits(&b, wb));
    println!("bank alone, add-1/2 (KT)           {:.4}", bits(&b, kt));
    // Fixed weight chosen on the fit half.
    let grid = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5];
    let best = |v: &[Row], q: Q| grid.iter().map(|&w| (bits(v, |r| mixed(r, if r.b.n > 0 { w } else { 0.0 }, q)), w)).fold((f64::MAX, 0.0), |x, y| if y.0 < x.0 { y } else { x });
    let (_, wf) = best(&a, Q::Mle);
    let fixed = bits(&b, |r| mixed(r, if r.b.n > 0 { wf } else { 0.0 }, Q::Mle));
    println!("fixed mix w={wf} (chosen on fit half) {fixed:.4}  ({:+.2} %)", 100.0 * (fixed / base - 1.0));
    let mut lines = Vec::new();
    for (name, q, mask) in [
        ("fitted gate, all features, MLE bank", Q::Mle, all),
        ("fitted gate, all features, Witten-Bell bank", Q::WittenBell, all),
        ("fitted gate, all features, top-4 + rest bank (training record)", Q::Truncated, all),
        ("fitted gate without distinct-document share", Q::Mle, { let mut m = all; m[4] = false; m }),
        ("fitted gate without model entropy (no stress)", Q::Mle, { let mut m = all; m[7] = false; m }),
        ("fitted gate on match length only", Q::Mle, { let mut m = [false; F]; m[0] = true; m[1] = true; m[2] = true; m }),
    ] {
        let th = fit(&a, q, &mask);
        let v = bits(&b, |r| mixed(r, gate(r, &th, &mask), q));
        lines.push((name, q, mask, th, v));
        println!("{name:<64} {v:.4}  ({:+.2} %)", 100.0 * (v / base - 1.0));
    }
    let (_, q, mask, th, full) = lines[0];
    println!("gate weights (all features, MLE): {}", NAMES.iter().zip(th).map(|(n, t)| format!("{n} {t:+.3}")).collect::<Vec<_>>().join(" | "));
    let (lo, hi) = ci(&b, |r| (-mixed(r, gate(r, &th, &mask), q).max(1e-300).log2()) - (-r.pm.log2()));
    println!("gain of the fitted mix, 95 % interval over documents (bootstrap): [{lo:+.4}, {hi:+.4}] bits/byte");
    let help = b.iter().filter(|r| mixed(r, gate(r, &th, &mask), q) > r.pm * (1.0 + 1e-9)).count() as f64 / b.len() as f64;
    let hurt = b.iter().filter(|r| mixed(r, gate(r, &th, &mask), q) < r.pm * (1.0 - 1e-9)).count() as f64 / b.len() as f64;
    println!("bytes where the bank helps {:.1} %, hurts {:.1} %, mean gate weight on matched bytes {:.3}", 100.0 * help, 100.0 * hurt,
        b.iter().filter(|r| r.b.n > 0).map(|r| gate(r, &th, &mask)).sum::<f64>() / b.iter().filter(|r| r.b.n > 0).count().max(1) as f64);

    // Control: same pipeline on the shifted bank.
    let cbase = bits(&cb, |r| r.pm);
    let (_, cwf) = best(&ca, Q::Mle);
    let cfixed = bits(&cb, |r| mixed(r, if r.b.n > 0 { cwf } else { 0.0 }, Q::Mle));
    let cth = fit(&ca, Q::Mle, &all);
    let cfull = bits(&cb, |r| mixed(r, gate(r, &cth, &all), Q::Mle));
    println!("\n== Control: bank keyed on the context half the text away ==");
    println!("model alone {cbase:.4} | bank alone WB {:.4} | fixed w={cwf} {cfixed:.4} ({:+.2} %) | fitted gate {cfull:.4} ({:+.2} %)",
        bits(&cb, wb), 100.0 * (cfixed / cbase - 1.0), 100.0 * (cfull / cbase - 1.0));

    let table = |title: &str, key: &dyn Fn(&Row) -> usize, names: &[&str]| {
        println!("\n== {title} (report half, fitted gate, all features) ==");
        println!("{:<14} {:>8} {:>8} {:>8} {:>8} {:>7} {:>7} {:>9}", "group", "bytes %", "model", "mixed", "gain", "help %", "hurt %", "ctl gain");
        for (g, name) in names.iter().enumerate() {
            let v: Vec<Row> = b.iter().filter(|r| key(r) == g).copied().collect();
            let cv: Vec<Row> = cb.iter().filter(|r| key(r) == g).copied().collect();
            if v.is_empty() { continue }
            let m0 = bits(&v, |r| r.pm);
            let m1 = bits(&v, |r| mixed(r, gate(r, &th, &mask), q));
            let c1 = bits(&cv, |r| mixed(r, gate(r, &cth, &all), Q::Mle)) - bits(&cv, |r| r.pm);
            let he = v.iter().filter(|r| mixed(r, gate(r, &th, &mask), q) > r.pm * (1.0 + 1e-9)).count() as f64 / v.len() as f64;
            let hu = v.iter().filter(|r| mixed(r, gate(r, &th, &mask), q) < r.pm * (1.0 - 1e-9)).count() as f64 / v.len() as f64;
            println!("{name:<14} {:>8.2} {m0:>8.4} {m1:>8.4} {:>+8.4} {:>7.1} {:>7.1} {c1:>+9.4}", 100.0 * v.len() as f64 / b.len() as f64, m1 - m0, 100.0 * he, 100.0 * hu);
        }
    };
    let lb = |r: &Row| match r.b.len { 0 => 0, 1..=4 => 1, 5..=8 => 2, 9..=16 => 3, 17..=32 => 4, 33..=64 => 5, _ => 6 } as usize;
    table("by match length (bytes)", &lb, &["none", "1-4", "5-8", "9-16", "17-32", "33-64", "65-128"]);
    table("by word position of the target", &|r: &Row| r.kind as usize, &["word start", "inside word", "not a word"]);
    table("by overlap of the document with the bank", &|r: &Row| r.cls as usize, &["low <=5%", "middle", "high >=30%", "no piece"]);
    let ent = |r: &Row| if r.hm < 0.5 { 0 } else if r.hm < 1.5 { 1 } else if r.hm < 3.0 { 2 } else { 3 };
    table("by model entropy (stress), bits", &ent, &["<0.5", "0.5-1.5", "1.5-3", ">=3"]);
    let _ = full;
    // Oracle (E0): per byte the better of the model and the bank alone (Witten-Bell), the ceiling of any per-byte choice.
    let oracle = bits(&b, |r| r.pm.max(wb(r)));
    println!("\noracle min(model, bank WB) per byte: {oracle:.4} ({:+.4} bits/byte)", oracle - base);
    let long16 = b.iter().filter(|r| r.b.len >= 16).count() as f64 / b.len() as f64;
    println!("match >= 16 bytes on {:.1} % of the report bytes", 100.0 * long16);
    if let Some((full, lv, lvs)) = cascade {
        let docs = Docs::scan(text, 1);
        let mut cls = vec![3u8; docs.len()];
        for r in &rows { cls[r.doc] = r.cls }
        report_cascade(text, model, &full, &lv, &lvs, &cls);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: joint overlap|bank|score|fit ... (see the file header)";
    assert!(a.len() > 2, "{usage}");
    match a[1].as_str() {
        "overlap" => {
            let ix = Index::open(Path::new(&a[2])).expect("container");
            overlap(&ix, &std::fs::read(&a[3]).expect("text"), &a[4]);
        }
        "bank" => {
            let ix = Index::open(Path::new(&a[2])).expect("container");
            bank_pass(&ix, &std::fs::read(&a[3]).expect("text"), &a[4], a[5].parse().expect("shift"));
        }
        "score" => score(&a[2], &a[3], &std::fs::read(&a[4]).expect("text"), &a[5], a.get(6).map(String::as_str)),
        "fit" => report(&std::fs::read(&a[2]).expect("text"), &std::fs::read(&a[3]).expect("model"), &std::fs::read(&a[4]).expect("bank"),
            &std::fs::read(&a[5]).expect("shifted bank"), &std::fs::read_to_string(&a[6]).expect("overlap"),
            (a.len() > 9).then(|| (std::fs::read(&a[7]).expect("distributions"), std::fs::read(&a[8]).expect("levels"), std::fs::read(&a[9]).expect("shifted levels")))),
        "levels" => {
            let ix = Index::open(Path::new(&a[2])).expect("container");
            levels_pass(&ix, &std::fs::read(&a[3]).expect("text"), &a[4], a[5].parse().expect("shift"));
        }
        _ => panic!("{usage}"),
    }
}
