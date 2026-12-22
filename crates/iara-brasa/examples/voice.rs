//! The byte bank as a second voice while BRASA writes (see `bank_voice.rs`). No passage in front.
//!
//! `voice CFG WEIGHTS check CONTAINER PAIRS.txt`            incremental matcher vs brute force; cached generation vs full forward
//! `voice CFG WEIGHTS tune CONTAINER PAIRS.txt OUT`         bits per byte of the reference answers with and without the
//!     bank voice; picks the garimpo/stress constants on the even pairs, reports them on the odd pairs
//! `voice CFG WEIGHTS chat CONTAINER QUESTIONS.txt RULE TRACE_OUT > NAME.talk`
//! `voice CFG WEIGHTS facts CONTAINER EXAM.tsv RULE EVERY TRACE_OUT > NAME.facts`
//! RULE: off | fixed:W | gar:WMAX,L0,K,HMAX,THETA (see `bank_voice::Rule`).
//! SHIFT=1: control, the bank lookups of question i are keyed on the prompt of question (i + n/2) % n,
//! followed by the same answer bytes, so the bank voice is unrelated to the question.
//! Greedy decoding. Chat stops at a blank line, at "\nPergunta:", at a repeated sentence or at 900 bytes;
//! facts stop at the end of the line or at 160 bytes (as `ask`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use iara_brasa::answer_memory::range;
use iara_brasa::bank_voice::{softmax, Local, Matcher, Rule, Voice, CAP};
use iara_brasa::byte_memory::{recall_all, HostEngine, Settings};
use iara_brasa::batched::BatchInput;
use iara_brasa::byte_memory::{word_start, Index};
use iara_brasa::cache::CachedGenerator;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;

const SLOTS: usize = 8;

fn env(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

fn plain(s: &str) -> String {
    let t: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    format!(" {} ", t.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn right(answer: &str, accepted: &[String]) -> bool {
    let a = plain(answer);
    accepted.iter().any(|x| { let x = plain(x); x.len() > 2 && a.contains(&x) && a.split_whitespace().count() <= x.split_whitespace().count() + 6 })
}

/// Where the answer just closed a sentence it already said, the length to cut it back to.
fn repeated(o: &[u8]) -> Option<usize> {
    if !matches!(o.last(), Some(b'.' | b'!' | b'?')) { return None }
    let body = &o[..o.len() - 1];
    let start = body.iter().rposition(|c| matches!(c, b'.' | b'!' | b'?')).map_or(0, |k| k + 1);
    let sentence = o[start..].trim_ascii();
    if sentence.len() < 12 { return None }
    o[..start].windows(sentence.len()).any(|w| w == sentence).then_some(start)
}

fn pairs(path: &str) -> Vec<(String, String)> {
    std::fs::read_to_string(path).expect("pairs").split("\n\n").filter_map(|b| {
        let mut l = b.trim().lines();
        Some((l.next()?.strip_prefix("Pergunta: ")?.to_string(), l.next()?.strip_prefix("Resposta: ")?.to_string()))
    }).collect()
}

fn prompt(q: &str) -> String { format!("Pergunta: {q}\nResposta:") }

/// Probability of the target byte and entropy (bits) at every predicted byte of `text[from..]`, full forward.
fn rows(m: &mut BrasaModel, items: &[(Vec<u8>, usize)], gpu: &mut GpuContext) -> Vec<Vec<(f64, f64)>> {
    let per = 8;
    let t = m.config.max_seq_len;
    let dev = gpu.alloc_bytes(per * t).expect("alloc");
    let (mut out, mut row) = (Vec::with_capacity(items.len()), vec![0f32; 256]);
    for part in items.chunks(per) {
        let longest = part.iter().map(|x| x.0.len()).max().unwrap_or(1);
        assert!(longest <= t, "text of {longest} bytes, window {t}");
        let seq_len = longest.next_multiple_of(128).min(t);
        let mut buf = vec![b' '; part.len() * seq_len];
        for (b, (x, _)) in part.iter().enumerate() { buf[b * seq_len..b * seq_len + x.len()].copy_from_slice(x); }
        m.upload_windows(&buf, dev, seq_len, part.len(), seq_len, gpu).expect("upload");
        m.forward_eval(&BatchInput { input: dev, target: dev, stride: seq_len, batch: part.len(), seq_len }, gpu);
        for (b, (x, from)) in part.iter().enumerate() {
            let mut v = Vec::new();
            for r in from - 1..x.len() - 1 {
                m.logits_row(b * seq_len + r, &mut row, gpu);
                let (p, h) = softmax(&row);
                v.push((p[x[r + 1] as usize], h));
            }
            out.push(v);
        }
    }
    // SAFETY: allocated above.
    unsafe { gpu.free(dev) }.ok();
    out
}

/// One predicted reference byte: BRASA's probability and entropy, the bank's match.
struct Byte { pb: f64, hb: f64, len: usize, n: u64, hk: f64, pk: f64, in_prompt: bool, in_question: bool }

/// Bank statistics at every predicted byte of `answer`, the matcher keyed on `key` (a prompt).
fn bank_bytes(mut mt: Box<dyn Voice + '_>, key: &str, own_prompt_len: usize, question_end: usize, answer: &[u8], brasa: &[(f64, f64)]) -> Vec<Byte> {
    mt.feed(key.as_bytes());
    let shift = key.len() as isize - own_prompt_len as isize;
    let mut out = Vec::with_capacity(answer.len());
    for (j, &c) in answer.iter().enumerate() {
        let l = mt.look();
        let start = l.start as isize - shift;
        out.push(Byte { pb: brasa[j].0, hb: brasa[j].1, len: l.len, n: l.n, hk: l.entropy, pk: l.p(c),
            in_prompt: l.n > 0 && start < own_prompt_len as isize, in_question: l.n > 0 && start < question_end as isize });
        mt.push(c);
    }
    out
}

fn bpb(v: &[&Vec<Byte>], rule: &Rule) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for a in v { for b in a.iter() {
        let w = rule.weight(b.hb, b.len, b.n, b.hk);
        s -= ((1.0 - w) * b.pb + w * b.pk).max(1e-300).log2();
        n += 1;
    } }
    s / n as f64
}

fn tune(ix: &Index, path: &str, out: &str, m: &mut BrasaModel, gpu: &mut GpuContext) {
    let pr = pairs(path);
    let n = pr.len();
    let items: Vec<(Vec<u8>, usize)> = pr.iter().map(|(q, a)| { let h = prompt(q); (format!("{h} {a}\n").into_bytes(), h.len()) }).collect();
    let t0 = Instant::now();
    let br = rows(m, &items, gpu);
    let t_rows = t0.elapsed().as_secs_f64();
    let locals = local_texts(ix, &pr.iter().map(|x| x.0.clone()).collect::<Vec<_>>());
    let t1 = Instant::now();
    let mut own = Vec::with_capacity(n);
    let mut ctl = Vec::with_capacity(n);
    for (i, (q, a)) in pr.iter().enumerate() {
        let p = prompt(q);
        let qend = p.len() - "\nResposta:".len();
        let ans = format!(" {a}\n").into_bytes();
        let j = (i + n / 2) % n;
        let (a1, a2): (Box<dyn Voice>, Box<dyn Voice>) = match &locals {
            Some(t) => (Box::new(Local::new(t[i].clone())), Box::new(Local::new(t[j].clone()))),
            None => (Box::new(Matcher::new(ix)), Box::new(Matcher::new(ix))),
        };
        own.push(bank_bytes(a1, &p, p.len(), qend, &ans, &br[i]));
        ctl.push(bank_bytes(a2, &prompt(&pr[j].0), p.len(), qend, &ans, &br[i]));
    }
    let bytes: usize = own.iter().map(Vec::len).sum();
    let t_bank = t1.elapsed().as_secs_f64();
    let even: Vec<&Vec<Byte>> = own.iter().step_by(2).collect();
    let odd: Vec<&Vec<Byte>> = own.iter().skip(1).step_by(2).collect();
    let odd_ctl: Vec<&Vec<Byte>> = ctl.iter().skip(1).step_by(2).collect();
    let all: Vec<&Vec<Byte>> = own.iter().collect();
    let all_ctl: Vec<&Vec<Byte>> = ctl.iter().collect();
    let mut r = String::new();
    let _ = writeln!(r, "voice: {}", if locals.is_some() { "LOCAL (bank windows around the question's runs)" } else { "whole bank" });
    let _ = writeln!(r, "held-out pairs {n} from {path}: {bytes} reference bytes (\" answer\\n\"); BRASA rows {t_rows:.1} s, bank {t_bank:.1} s = {:.1} us per byte", 1e6 * t_bank / (2 * bytes) as f64);
    let flat: Vec<&Byte> = own.iter().flatten().collect();
    let matched = flat.iter().filter(|b| b.n > 0).count();
    let mut lens: Vec<usize> = flat.iter().map(|b| b.len).collect();
    lens.sort();
    let _ = writeln!(r, "bank match at {:.1} % of bytes | match length median {} p90 {} | reaches into the prompt {:.2} %, into the question {:.2} % | mean p(reference byte): bank {:.3} (matched bytes), BRASA {:.3}",
        100.0 * matched as f64 / bytes as f64, lens[lens.len() / 2], lens[lens.len() * 9 / 10],
        100.0 * flat.iter().filter(|b| b.in_prompt).count() as f64 / bytes as f64, 100.0 * flat.iter().filter(|b| b.in_question).count() as f64 / bytes as f64,
        flat.iter().filter(|b| b.n > 0).map(|b| b.pk).sum::<f64>() / matched.max(1) as f64,
        flat.iter().map(|b| b.pb).sum::<f64>() / bytes as f64);
    for (name, rule) in [("off", Rule::Off), ("fixed 0.1", Rule::Fixed(0.1)), ("fixed 0.3", Rule::Fixed(0.3))] {
        let _ = writeln!(r, "bits per byte {name}: all {:.4} (control {:.4}) | even {:.4} | odd {:.4} (control {:.4})", bpb(&all, &rule), bpb(&all_ctl, &rule), bpb(&even, &rule), bpb(&odd, &rule), bpb(&odd_ctl, &rule));
    }
    let mut fx = (f64::MAX, 0.0);
    for w in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5] { let v = bpb(&even, &Rule::Fixed(w)); if v < fx.0 { fx = (v, w) } }
    let _ = writeln!(r, "best fixed w on even: {} ({:.4}) -> odd {:.4}", fx.1, fx.0, bpb(&odd, &Rule::Fixed(fx.1)));
    let mut best = (f64::MAX, Rule::Off);
    for wmax in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9] { for l0 in [4.0, 8.0, 16.0, 32.0, 64.0] { for k in [0.5, 2.0, 8.0, 32.0] {
        for hmax in [1.0, 2.0, 3.0, 4.0, 8.0] { for theta in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0] {
            let rule = Rule::Garimpo { wmax, l0, k, hmax, theta };
            let v = bpb(&even, &rule);
            if v < best.0 { best = (v, rule) }
        } }
    } } }
    let Rule::Garimpo { wmax, l0, k, hmax, theta } = best.1 else { unreachable!() };
    let _ = writeln!(r, "garimpo/stress chosen on even pairs: {:.4} bits per byte", best.0);
    let _ = writeln!(r, "bits per byte garimpo: all {:.4} (control {:.4}) | odd {:.4} (control {:.4})", bpb(&all, &best.1), bpb(&all_ctl, &best.1), bpb(&odd, &best.1), bpb(&odd_ctl, &best.1));
    let used = flat.iter().filter(|b| best.1.weight(b.hb, b.len, b.n, b.hk) > 0.0).count();
    let _ = writeln!(r, "garimpo consults the bank at {:.1} % of bytes", 100.0 * used as f64 / bytes as f64);
    let _ = writeln!(r, "CHOSEN gar:{wmax},{l0},{k},{hmax},{theta}");
    std::fs::write(out, &r).expect("tune report");
    print!("{r}");
}

/// Matcher vs brute force on the reference texts; cached generation vs full forward.
fn check(ix: &Index, path: &str, m: &mut BrasaModel, gpu: &mut GpuContext) {
    let pr = pairs(path);
    let texts: Vec<Vec<u8>> = pr.iter().take(env("N", 12)).map(|(q, a)| format!("{} {a}\n", prompt(q)).into_bytes()).collect();
    let (mut steps, mut bad_match, mut bad_count, mut counted) = (0, 0, 0, 0);
    for t in &texts {
        let mut mt = Matcher::new(ix);
        for i in 0..t.len() {
            mt.push(t[i]);
            let s = &t[..=i];
            let l = mt.look();
            // Brute force: longest suffix at a word start (within CAP) that occurs.
            let mut want = (s.len(), 0usize, 0usize);
            for k in 0..s.len() {
                if s.len() - k > CAP || !word_start(s, k) { continue }
                let (lo, hi) = range(ix, &s[k..]);
                if lo < hi { want = (k, lo, hi); break }
            }
            steps += 1;
            let got = (l.len > 0).then_some(l.start);
            let exp = (want.2 > want.1).then_some(want.0);
            if got != exp { bad_match += 1; continue }
            if want.2 > want.1 && want.2 - want.1 <= 5000 {
                let mut c = [0u64; 256];
                let len = s.len() - want.0;
                for e in want.1..want.2 { let p = ix.at(e) + len; if p < ix.text().len() { c[ix.text()[p] as usize] += 1 } }
                counted += 1;
                if c != l.counts { bad_count += 1 }
            }
        }
    }
    println!("CHECK matcher: {steps} bytes, start of the longest suffix differs {bad_match}, next-byte counts differ {bad_count} of {counted} enumerated");
    // Cached generation (slot 3 of 8, with a long passage before) vs the full forward.
    let head = String::from_utf8_lossy(&ix.text()[1_000_000..1_001_400]).into_owned();
    let items: Vec<(Vec<u8>, usize)> = pr.iter().take(8).map(|(q, a)| { let h = format!("Texto: {head}\n{}", prompt(q)); (format!("{h} {a}\n").into_bytes(), h.len()) }).collect();
    let full = rows(m, &items, gpu);
    let mut g = CachedGenerator::new(m, SLOTS, gpu).expect("cached path");
    let mut worst = 0f64;
    for (it, f) in items.iter().zip(&full) {
        let slot = 3;
        let mut l = g.start(m, slot, &it.0[..it.1], gpu).to_vec();
        for (j, r) in (it.1..it.0.len()).enumerate() {
            let (p, _) = softmax(&l);
            worst = worst.max((p[it.0[r] as usize].log2() - f[j].0.log2()).abs());
            let mut next = vec![None; SLOTS];
            next[slot] = Some(it.0[r]);
            g.step(m, &next, gpu);
            l = g.logits(slot).to_vec();
        }
    }
    g.free(m, gpu);
    println!("CHECK cache with a {}-byte passage in front: max |log2 p cached - log2 p full| = {worst:.5} bits over {} bytes", head.len(), items.iter().map(|x| x.0.len() - x.1).sum::<usize>());
}

struct Stats { bytes: usize, consulted: usize, changed: usize, in_question: usize, w_sum: f64, lookup_s: f64, total_s: f64 }

/// Greedy decoding with the bank voice. `keys[i]` is the prompt the bank lookups of item i are keyed on.
fn decode(ix: &Index, locals: &Option<Vec<Vec<u8>>>, lkeys: &[usize], m: &mut BrasaModel, prompts: &[String], keys: &[String], rule: Rule, chat: bool, trace: &mut String, gpu: &mut GpuContext) -> (Vec<(Vec<u8>, bool)>, Stats) {
    let limit = if chat { 900 } else { 160 };
    let mut st = Stats { bytes: 0, consulted: 0, changed: 0, in_question: 0, w_sum: 0.0, lookup_s: 0.0, total_s: 0.0 };
    let t0 = Instant::now();
    let mut g = CachedGenerator::new(m, SLOTS, gpu).expect("cached path");
    let mut out = Vec::with_capacity(prompts.len());
    for (part, base) in prompts.chunks(SLOTS).zip((0..).step_by(SLOTS)) {
        let mut mts: Vec<Box<dyn Voice>> = (0..part.len()).map(|s| {
            let mut x: Box<dyn Voice> = match locals { Some(t) => Box::new(Local::new(t[lkeys[base + s]].clone())), None => Box::new(Matcher::new(ix)) };
            x.feed(keys[base + s].as_bytes());
            x
        }).collect();
        let shift: Vec<isize> = (0..part.len()).map(|s| keys[base + s].len() as isize - prompts[base + s].len() as isize).collect();
        let qend: Vec<usize> = part.iter().map(|p| p.len() - "\nResposta:".len()).collect();
        let mut o: Vec<Vec<u8>> = vec![Vec::new(); part.len()];
        let mut ended = vec![false; part.len()];
        let mut notes: Vec<String> = vec![String::new(); part.len()];
        let mut next: Vec<Option<u8>> = vec![None; SLOTS];
        let choose = |s: usize, pos: usize, l: &[f32], mts: &mut Vec<Box<dyn Voice>>, st: &mut Stats, notes: &mut Vec<String>| -> u8 {
            let (p, h) = softmax(l);
            let tl = Instant::now();
            let look = mts[s].look();
            st.lookup_s += tl.elapsed().as_secs_f64();
            let w = rule.weight(h, look.len, look.n, look.entropy);
            let arg = |f: &dyn Fn(usize) -> f64| (0..256).fold(0, |b, i| if f(i) > f(b) { i } else { b });
            let bb = arg(&|i| p[i]);
            let chosen = if w > 0.0 { arg(&|i| (1.0 - w) * p[i] + w * look.p(i as u8)) } else { bb };
            st.bytes += 1;
            if w > 0.0 { st.consulted += 1; st.w_sum += w }
            if look.n > 0 && (look.start as isize - shift[s]) < qend[s] as isize { st.in_question += 1 }
            if chosen != bb {
                st.changed += 1;
                let kb = arg(&|i| look.p(i as u8));
                let _ = write!(notes[s], " @{} brasa {:?} {:.2} (H {:.2}) | bank {:?} {:.2} n {} len {} \"{}\" | w {:.2} -> {:?};",
                    pos, bb as u8 as char, p[bb], h, kb as u8 as char, look.p(kb as u8), look.n, look.len,
                    String::from_utf8_lossy(&mts[s].written()[look.start..]).escape_debug(), w, chosen as u8 as char);
            }
            chosen as u8
        };
        for s in 0..part.len() {
            let l = g.start(m, s, part[s].as_bytes(), gpu).to_vec();
            next[s] = Some(choose(s, 0, &l, &mut mts, &mut st, &mut notes));
        }
        loop {
            for s in 0..part.len() {
                let Some(b) = next[s] else { continue };
                if chat {
                    o[s].push(b);
                    for end in [&b"\n\n"[..], b"\nPergunta:"] { if o[s].ends_with(end) { let k = o[s].len() - end.len(); o[s].truncate(k); ended[s] = true; } }
                    if !ended[s] { if let Some(k) = repeated(&o[s]) { o[s].truncate(k); ended[s] = true; } }
                    if !ended[s] && o[s].len() >= limit { next[s] = None }
                } else if b == b'\n' { ended[s] = true } else { o[s].push(b); if o[s].len() == limit { next[s] = None } }
                if ended[s] { next[s] = None } else if next[s].is_some() { mts[s].push(b) }
            }
            if next.iter().all(Option::is_none) { break }
            g.step(m, &next, gpu);
            for s in 0..part.len() { if next[s].is_some() { let l = g.logits(s).to_vec(); next[s] = Some(choose(s, o[s].len(), &l, &mut mts, &mut st, &mut notes)); } }
        }
        for s in 0..part.len() {
            let _ = writeln!(trace, "=== {}: {}\nkey: {:?}\nanswer: {}\nchanges:{}\n", base + s, part[s].escape_debug(), keys[base + s], String::from_utf8_lossy(&o[s]), notes[s]);
            out.push((std::mem::take(&mut o[s]), ended[s] || !chat));
        }
    }
    g.free(m, gpu);
    st.total_s = t0.elapsed().as_secs_f64();
    (out, st)
}

fn report(st: &Stats, rule: &Rule) {
    eprintln!("VOICE {rule:?} local {} shift {}: {} bytes in {:.1} s = {:.2} ms per byte (bank lookups {:.3} ms per byte) | consulted {:.1} % (mean w {:.3}) | bank changed the byte {:.2} % | match reaches into the question {:.2} %",
        std::env::var("LOCAL").is_ok(), std::env::var("SHIFT").is_ok(), st.bytes, st.total_s, 1e3 * st.total_s / st.bytes as f64, 1e3 * st.lookup_s / st.bytes as f64,
        100.0 * st.consulted as f64 / st.bytes as f64, if st.consulted > 0 { st.w_sum / st.consulted as f64 } else { 0.0 },
        100.0 * st.changed as f64 / st.bytes as f64, 100.0 * st.in_question as f64 / st.bytes as f64);
}

fn keys_of(prompts: &[String]) -> (Vec<String>, Vec<usize>) {
    let n = prompts.len();
    let j: Vec<usize> = if std::env::var("SHIFT").is_ok() { (0..n).map(|i| (i + n / 2) % n).collect() } else { (0..n).collect() };
    (j.iter().map(|&k| prompts[k].clone()).collect(), j)
}

/// LOCAL=1 (SUGGESTION arm): per question, the bank windows around its runs (POOL best, default 48), joined by
/// blank lines; host search.
fn local_texts(ix: &Index, qs: &[String]) -> Option<Vec<Vec<u8>>> {
    std::env::var("LOCAL").ok()?;
    let s = Settings { half: env("HALF", 300), cap: env("CAP", 200), budget: env("BUDGET", 1500), pool: env("POOL", 48) };
    let t0 = Instant::now();
    let mut e = HostEngine { ix, threads: env("THREADS", 8) };
    let qb: Vec<Vec<u8>> = qs.iter().map(|q| q.as_bytes().to_vec()).collect();
    let (r, _) = recall_all(&mut e, ix.count as u64, &qb, &s, None);
    let t = ix.text();
    let out: Vec<Vec<u8>> = r.iter().map(|x| x.candidates.iter().map(|(c, _)| &t[c.a as usize..c.b as usize]).collect::<Vec<_>>().join(&b"\n\n"[..])).collect();
    eprintln!("LOCAL voice: {} questions searched in {:.1} s, mean local text {:.0} bytes, empty {}", qs.len(), t0.elapsed().as_secs_f64(),
        out.iter().map(Vec::len).sum::<usize>() as f64 / out.len().max(1) as f64, out.iter().filter(|x| x.is_empty()).count());
    Some(out)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 5, "usage: voice CFG WEIGHTS check|tune|chat|facts CONTAINER FILE ...");
    let cfg = BrasaConfig::from_json(&std::fs::read_to_string(&a[1]).expect("config")).expect("config");
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut m = BrasaModel::new(cfg);
    m.init_weights(1, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    let missing = m.load_weights(Path::new(&a[2]), &mut gpu).expect("weights");
    assert!(missing.is_empty(), "not in the file: {missing:?}");
    let ix = Index::open(Path::new(&a[4])).expect("container");
    match a[3].as_str() {
        "check" => check(&ix, &a[5], &mut m, &mut gpu),
        "tune" => tune(&ix, &a[5], &a[6], &mut m, &mut gpu),
        "chat" => {
            let rule = Rule::parse(&a[6]).expect("rule");
            let qs: Vec<String> = std::fs::read_to_string(&a[5]).expect("questions").lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
            let prompts: Vec<String> = qs.iter().map(|q| prompt(q)).collect();
            let locals = local_texts(&ix, &qs);
            let mut trace = String::new();
            let (keys, lk) = keys_of(&prompts);
            let (outs, st) = decode(&ix, &locals, &lk, &mut m, &prompts, &keys, rule, true, &mut trace, &mut gpu);
            for (q, (o, ended)) in qs.iter().zip(&outs) {
                println!("P: {q}\nR:{}{}\n", String::from_utf8_lossy(o), if *ended { "" } else { " [cut at 900 bytes]" });
            }
            std::fs::write(&a[7], trace).expect("trace");
            report(&st, &rule);
        }
        "facts" => {
            let rule = Rule::parse(&a[6]).expect("rule");
            let every: usize = a[7].parse().expect("every");
            let text = std::fs::read_to_string(&a[5]).expect("exam");
            let rows: Vec<Vec<&str>> = text.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|c| c.len() >= 5 && c[1] != "statement").step_by(every).collect();
            let prompts: Vec<String> = rows.iter().map(|c| prompt(c[3])).collect();
            let locals = local_texts(&ix, &rows.iter().map(|c| c[3].to_string()).collect::<Vec<_>>());
            let mut trace = String::new();
            let (keys, lk) = keys_of(&prompts);
            let (outs, st) = decode(&ix, &locals, &lk, &mut m, &prompts, &keys, rule, false, &mut trace, &mut gpu);
            let mut score: BTreeMap<String, [usize; 2]> = BTreeMap::new();
            for (c, (o, _)) in rows.iter().zip(&outs) {
                let r = String::from_utf8_lossy(o).trim().to_string();
                let acc: Vec<String> = c[4].split(';').map(String::from).collect();
                let ok = right(&r, &acc);
                let g = format!("{} {}", c[0], c[1]);
                let fam = if c[0] == "unseen-fact" { "never-taught (unseen-fact)".to_string() } else { "taught (unseen-phrasing)".to_string() };
                for k in [g, fam] { let s = score.entry(k).or_default(); s[0] += ok as usize; s[1] += 1; }
                println!("{}\t{} {}\t{}\t{}\t{}", if ok { "RIGHT" } else { "wrong" }, c[0], c[1], c[3], r, c[4]);
            }
            for (k, s) in &score { println!("TOTAL {k}: {} of {} right, {:.1} %", s[0], s[1], 100.0 * s[0] as f64 / s[1] as f64); }
            std::fs::write(&a[8], trace).expect("trace");
            report(&st, &rule);
        }
        x => panic!("unknown mode {x}"),
    }
}
