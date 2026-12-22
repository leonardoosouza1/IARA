//! The bank voice that navigates from the question (N1) and the learned gate (N2). See `nav_voice.rs`.
//!
//! `nav CFG WEIGHTS check CONTAINER PAIRS.txt`      generic matcher vs `bank_voice::Matcher` on the bank; corpus timings
//! `nav CFG WEIGHTS tune CONTAINER OUTDIR`          teacher-forced bits: tunes N1 (lmin + garimpo constants) on the even
//!     held-out pairs, trains the gate on the lessons train split + even held-out pairs, reports odd pairs and the
//!     accepted answers of the facts exam (every 3rd row), each with the shifted-question control.
//! `nav CFG WEIGHTS chat CONTAINER QUESTIONS.txt RULE LMIN TRACE > NAME.talk`
//! `nav CFG WEIGHTS facts CONTAINER EXAM.tsv RULE LMIN EVERY TRACE > NAME.facts`
//! RULE: off | fixed:W | gar:WMAX,L0,K,HMAX,THETA | gate:PATH. SHIFT=1: control, every key (anchor, local corpus,
//! prompt) of question i comes from question (i + n/2) % n; the answer bytes are the model's own.
//! Environment: THREADS (8), NTRAIN_F (8000), NTRAIN_E (1500), EPOCHS (6), HIDDEN (32).
//! Data files, required by the modes that read them (no defaults): HELDOUT, TRAIN_FACTS, TRAIN_EXPLAIN, EXAM,
//! CHAT_TEST, CHAT_TRAIN, UNCONF.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use iara_brasa::bank_voice::{softmax, Matcher};
use iara_brasa::batched::BatchInput;
use iara_brasa::byte_memory::Index;
use iara_brasa::cache::CachedGenerator;
use iara_brasa::nav_voice::{anchor_words, features, nav_question, smooth, word_features, word_list, Gate, Gate2, Gm, NavQuestion, NavRule, NavSettings, NavStat, NavVoice, WordList, NF, NW};
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;

const SLOTS: usize = 8;
const LMINS: [usize; 3] = [1, 4, 8];

fn env(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
/// A required path from the environment: exits with a clear error when the variable is not set.
fn need(k: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| { eprintln!("nav: environment variable {k} is required (path to a data file)"); std::process::exit(2) })
}
fn threads() -> usize { env("THREADS", 8) }
fn nav_settings() -> NavSettings { NavSettings { anchors: env("ANCHORS", 1), ..NavSettings::default() } }

fn plain(s: &str) -> String {
    let t: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    format!(" {} ", t.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn right(answer: &str, accepted: &[String]) -> bool {
    let a = plain(answer);
    accepted.iter().any(|x| { let x = plain(x); x.len() > 2 && a.contains(&x) && a.split_whitespace().count() <= x.split_whitespace().count() + 6 })
}

fn repeated(o: &[u8]) -> Option<usize> {
    if !matches!(o.last(), Some(b'.' | b'!' | b'?')) { return None }
    let body = &o[..o.len() - 1];
    let start = body.iter().rposition(|c| matches!(c, b'.' | b'!' | b'?')).map_or(0, |k| k + 1);
    let sentence = o[start..].trim_ascii();
    if sentence.len() < 12 { return None }
    o[..start].windows(sentence.len()).any(|w| w == sentence).then_some(start)
}

fn prompt(q: &str) -> String { format!("Pergunta: {q}\nResposta:") }

fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let out: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads().max(1) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= n { break }
                let v = f(k);
                *out[k].lock().unwrap() = Some(v);
            });
        }
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

/// "Pergunta: q" followed by "Resposta: a" (answer lines until a blank line or the next "Pergunta:", at most 600 bytes).
fn qa_pairs(path: &str) -> Vec<(String, String)> {
    let text = std::fs::read_to_string(path).expect("pairs file");
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < lines.len() {
        if let (Some(q), Some(a0)) = (lines[i].strip_prefix("Pergunta: "), lines[i + 1].strip_prefix("Resposta: ")) {
            let mut a = a0.to_string();
            let mut j = i + 2;
            while j < lines.len() && !lines[j].trim().is_empty() && !lines[j].starts_with("Pergunta: ") { a.push('\n'); a.push_str(lines[j]); j += 1 }
            if a.len() > 600 { let mut k = 600; while !a.is_char_boundary(k) { k -= 1 } a.truncate(k) }
            out.push((q.to_string(), a));
            i = j;
        } else { i += 1 }
    }
    out
}

/// One teacher-forced byte.
#[derive(Clone, Copy)]
struct Sub { pk: f32, st: NavStat, f: [f32; NF] }
#[derive(Clone)]
struct Rec { pb: f32, hb: f32, subs: [Sub; 3], pw: f32, fw: [f32; NW] }

/// Full-softmax BRASA rows of `text[from..]` predictions, per item (flattened 256 per byte).
fn rows_full(m: &mut BrasaModel, items: &[(Vec<u8>, usize)], gpu: &mut GpuContext) -> Vec<Vec<f32>> {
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
            let mut v = Vec::with_capacity((x.len() - from) * 256);
            for r in from - 1..x.len() - 1 {
                m.logits_row(b * seq_len + r, &mut row, gpu);
                let (p, _) = softmax(&row);
                v.extend(p.iter().map(|&x| x as f32));
            }
            out.push(v);
        }
    }
    // SAFETY: allocated above.
    unsafe { gpu.free(dev) }.ok();
    out
}

/// One teacher-forced item: question, answer bytes (" answer..."), and the index of the question whose keys are used.
struct Item { q: String, ans: Vec<u8> }

/// Records of `items` keyed on their own question (`shift` false) or on question (i + n/2) % n of the same list.
fn records(ix: &Index, items: &[Item], shift: bool, m: &mut BrasaModel, gpu: &mut GpuContext, ns: &NavSettings, log: &mut String) -> Vec<Vec<Rec>> {
    let n = items.len();
    let mut all = Vec::with_capacity(n);
    let t0 = Instant::now();
    let (mut t_gpu, mut t_corp, mut t_bank) = (0.0, 0.0, 0.0);
    for c0 in (0..n).step_by(256) {
        let c1 = (c0 + 256).min(n);
        let tg = Instant::now();
        let texts: Vec<(Vec<u8>, usize)> = (c0..c1).map(|i| { let p = prompt(&items[i].q); let mut x = p.clone().into_bytes(); x.extend(&items[i].ans); (x, p.len()) }).collect();
        let br = rows_full(m, &texts, gpu);
        t_gpu += tg.elapsed().as_secs_f64();
        let tc = Instant::now();
        let keyq: Vec<usize> = (c0..c1).map(|i| if shift { (i + n / 2) % n } else { i }).collect();
        let corp: Vec<NavQuestion> = par_map(keyq.len(), |k| nav_question(ix, &items[keyq[k]].q, ns));
        let words: Vec<WordList> = par_map(keyq.len(), |k| word_list(ix, &corp[k], &items[keyq[k]].q, env("WORDS_K", 40)));
        t_corp += tc.elapsed().as_secs_f64();
        let tb = Instant::now();
        let recs: Vec<Vec<Rec>> = par_map(c1 - c0, |k| {
            let i = c0 + k;
            let key_prompt = prompt(&items[keyq[k]].q);
            let mut v = NavVoice::new(ix, &corp[k], &key_prompt);
            let mut out = Vec::with_capacity(items[i].ans.len());
            for (j, &y) in items[i].ans.iter().enumerate() {
                let mut pb = [0f64; 256];
                for (d, s) in pb.iter_mut().zip(&br[k][j * 256..(j + 1) * 256]) { *d = *s as f64 }
                let hb = -pb.iter().filter(|&&x| x > 0.0).map(|&x| x * x.log2()).sum::<f64>();
                let looks = v.looks();
                let mut subs = [Sub { pk: 0.0, st: NavStat::default(), f: [0.0; NF] }; 3];
                for (s, &lmin) in subs.iter_mut().zip(&LMINS) {
                    let (pk, st) = smooth(&pb, &looks, &v, lmin);
                    *s = Sub { pk: pk[y as usize] as f32, st, f: features(&pb, hb, &pk, &st, j) };
                }
                let wl = words[k].look(&items[i].ans[..j]);
                out.push(Rec { pb: pb[y as usize] as f32, hb: hb as f32, subs, pw: wl.p[y as usize] as f32, fw: word_features(&pb, &wl) });
                v.push(y);
            }
            out
        });
        t_bank += tb.elapsed().as_secs_f64();
        all.extend(recs);
        eprintln!("records {c1}/{n} shift {shift}: {:.0} s", t0.elapsed().as_secs_f64());
    }
    let bytes: usize = all.iter().map(Vec::len).sum();
    let _ = writeln!(log, "  records of {n} items ({bytes} bytes, shift {shift}): BRASA {t_gpu:.1} s, corpora {t_corp:.1} s, bank {t_bank:.1} s ({:.1} us per byte)", 1e6 * t_bank / bytes.max(1) as f64);
    all
}

fn rule_w(rule: &NavRule, r: &Rec, li: usize) -> f64 { rule.weight(r.hb as f64, &r.subs[li].st, &r.subs[li].f) }

/// Probability of the reference byte under an arm.
fn pmix(rule: &NavRule, r: &Rec, li: usize) -> f64 {
    let (pb, pk) = (r.pb as f64, r.subs[li].pk as f64);
    if let NavRule::Gate2(g) = rule {
        let (w, v) = g.wv(&r.subs[li].f, &r.fw);
        let (w, v) = (w as f64, v as f64);
        return (1.0 - w) * pb + w * ((1.0 - v) * pk + v * r.pw as f64);
    }
    let w = rule_w(rule, r, li);
    (1.0 - w) * pb + w * pk
}

fn bits(v: &[&Vec<Rec>], rule: &NavRule, li: usize) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for a in v { for r in a.iter() {
        s -= pmix(rule, r, li).max(1e-300).log2();
        n += 1;
    } }
    s / n.max(1) as f64
}

fn grid(even: &[&Vec<Rec>], li: usize) -> (f64, NavRule) {
    let cands: Vec<NavRule> = {
        let mut v = Vec::new();
        for wmax in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9] { for l0 in [4.0, 8.0, 16.0, 32.0, 64.0] { for k in [0.5, 2.0, 8.0, 32.0] {
            for hmax in [1.0, 2.0, 3.0, 4.0, 8.0] { for theta in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0] {
                v.push(NavRule::Garimpo { wmax, l0, k, hmax, theta });
            } }
        } } }
        v
    };
    let scores = par_map(cands.len(), |c| bits(even, &cands[c], li));
    let b = (0..cands.len()).fold(0, |b, i| if scores[i] < scores[b] { i } else { b });
    (scores[b], cands[b].clone())
}

fn rule_str(r: &NavRule) -> String {
    match r { NavRule::Garimpo { wmax, l0, k, hmax, theta } => format!("gar:{wmax},{l0},{k},{hmax},{theta}"), NavRule::Off => "off".into(), NavRule::Fixed(w) => format!("fixed:{w}"), NavRule::Gate(_) => "gate".into(), NavRule::Gate2(_) => "gate2".into() }
}

/// Train a gate by Adam on minibatches of bytes; picks the epoch by the validation bytes.
fn train_gate(train: &[(&Rec, usize)], val: &[(&Rec, usize)], hidden: usize, epochs: usize, log: &mut String) -> Gate {
    let mut g = Gate::new(hidden, 17 + hidden as u64, 0.05);
    let np = g.params().len();
    let (mut mo, mut ve) = (vec![0f32; np], vec![0f32; np]);
    let (lr, b1, b2, eps) = (3e-3f32, 0.9f32, 0.999f32, 1e-8f32);
    let val_loss = |g: &Gate| -> f64 {
        let s: f64 = val.iter().map(|(r, li)| { let s = &r.subs[*li]; let w = g.w(&s.f) as f64; -((1.0 - w) * r.pb as f64 + w * s.pk as f64).max(1e-300).log2() }).sum();
        s / val.len().max(1) as f64
    };
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut best = (val_loss(&g), g.clone());
    let _ = writeln!(log, "  gate hidden {hidden}: start val {:.4} bits per byte ({} train bytes, {} val bytes)", best.0, train.len(), val.len());
    let mut step = 0i32;
    let mut rng = 12345u64 + hidden as u64;
    for ep in 0..epochs {
        for i in (1..order.len()).rev() { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); let j = (rng >> 33) as usize % (i + 1); order.swap(i, j) }
        for chunk in order.chunks(512) {
            let parts: Vec<Vec<f32>> = par_map(threads().max(1), |t| {
                let mut gg = vec![0f32; np];
                for &k in chunk.iter().skip(t).step_by(threads().max(1)) { let (r, li) = train[k]; let s = &r.subs[li]; g.grad(&s.f, r.pb, s.pk, &mut gg); }
                gg
            });
            let mut grad = vec![0f32; np];
            for p in &parts { for (a, b) in grad.iter_mut().zip(p) { *a += b / chunk.len() as f32 } }
            step += 1;
            let mut p = g.params();
            for i in 0..np {
                mo[i] = b1 * mo[i] + (1.0 - b1) * grad[i];
                ve[i] = b2 * ve[i] + (1.0 - b2) * grad[i] * grad[i];
                let mh = mo[i] / (1.0 - b1.powi(step));
                let vh = ve[i] / (1.0 - b2.powi(step));
                p[i] -= lr * mh / (vh.sqrt() + eps);
            }
            g.set(&p);
        }
        let v = val_loss(&g);
        let _ = writeln!(log, "  gate hidden {hidden} epoch {ep}: val {v:.4} bits per byte");
        if v < best.0 { best = (v, g.clone()) }
    }
    best.1
}

/// Train a two-voice gate (bank + word voice) as [`train_gate`].
fn train_gate2(train: &[(&Rec, usize)], val: &[(&Rec, usize)], hidden: usize, epochs: usize, log: &mut String) -> Gate2 {
    let mut g = Gate2::new(hidden, 29 + hidden as u64, 0.05);
    let np = g.p.len();
    let (mut mo, mut ve) = (vec![0f32; np], vec![0f32; np]);
    let (lr, b1, b2, eps) = (3e-3f32, 0.9f32, 0.999f32, 1e-8f32);
    let val_loss = |g: &Gate2| -> f64 { val.iter().map(|(r, li)| -pmix(&NavRule::Gate2(g.clone()), r, *li).max(1e-300).log2()).sum::<f64>() / val.len().max(1) as f64 };
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut best = (val_loss(&g), g.clone());
    let _ = writeln!(log, "  gate2 hidden {hidden}: start val {:.4} bits per byte ({} train bytes, {} val bytes)", best.0, train.len(), val.len());
    let mut step = 0i32;
    let mut rng = 54321u64 + hidden as u64;
    for ep in 0..epochs {
        for i in (1..order.len()).rev() { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); let j = (rng >> 33) as usize % (i + 1); order.swap(i, j) }
        for chunk in order.chunks(512) {
            let parts: Vec<Vec<f32>> = par_map(threads().max(1), |t| {
                let mut gg = vec![0f32; np];
                for &k in chunk.iter().skip(t).step_by(threads().max(1)) { let (r, li) = train[k]; let s = &r.subs[li]; g.grad(&s.f, &r.fw, r.pb, s.pk, r.pw, &mut gg); }
                gg
            });
            let mut grad = vec![0f32; np];
            for p in &parts { for (a, b) in grad.iter_mut().zip(p) { *a += b / chunk.len() as f32 } }
            step += 1;
            for i in 0..np {
                mo[i] = b1 * mo[i] + (1.0 - b1) * grad[i];
                ve[i] = b2 * ve[i] + (1.0 - b2) * grad[i] * grad[i];
                let mh = mo[i] / (1.0 - b1.powi(step));
                let vh = ve[i] / (1.0 - b2.powi(step));
                g.p[i] -= lr * mh / (vh.sqrt() + eps);
            }
        }
        let v = val_loss(&g);
        let _ = writeln!(log, "  gate2 hidden {hidden} epoch {ep}: val {v:.4} bits per byte");
        if v < best.0 { best = (v, g.clone()) }
    }
    best.1
}

fn tune(ix: &Index, out: &str, m: &mut BrasaModel, gpu: &mut GpuContext) {
    std::fs::create_dir_all(out).expect("outdir");
    let ns = nav_settings();
    let mut log = String::new();
    let flush = |log: &String| std::fs::write(format!("{out}/tune.txt"), log).expect("tune report");
    // Exam questions never enter training.
    let exam_path = need("EXAM");
    let exam_text = std::fs::read_to_string(&exam_path).expect("exam");
    let exam_rows: Vec<Vec<String>> = exam_text.lines().skip(1).map(|l| l.split('\t').map(String::from).collect::<Vec<_>>()).filter(|c| c.len() >= 5 && c[1] != "statement").collect();
    let mut banned: HashSet<String> = exam_text.lines().skip(1).filter_map(|l| l.split('\t').nth(3)).map(plain).collect();
    for l in std::fs::read_to_string(need("CHAT_TEST")).expect("chat test").lines() { banned.insert(plain(l)); }
    // Held-out pairs.
    let ho: Vec<Item> = qa_pairs(&need("HELDOUT")).into_iter().map(|(q, a)| Item { q, ans: format!(" {}\n", a.replace('\n', " ")).into_bytes() }).collect();
    let _ = writeln!(log, "NAV tune {}: held-out pairs {} ({} in the exam sets, must be 0)", chrono_now(), ho.len(), ho.iter().filter(|x| banned.contains(&plain(&x.q))).count());
    let ho_real = records(ix, &ho, false, m, gpu, &ns, &mut log);
    let ho_ctl = records(ix, &ho, true, m, gpu, &ns, &mut log);
    flush(&log);
    let even: Vec<&Vec<Rec>> = ho_real.iter().step_by(2).collect();
    let odd: Vec<&Vec<Rec>> = ho_real.iter().skip(1).step_by(2).collect();
    let odd_ctl: Vec<&Vec<Rec>> = ho_ctl.iter().skip(1).step_by(2).collect();
    // Diagnostics: how often each tier is the highest, and reaches the question.
    for (li, lmin) in LMINS.iter().enumerate() {
        let flat: Vec<&Rec> = ho_real.iter().flatten().collect();
        let nb = flat.len() as f64;
        let tier = |t: u8| 100.0 * flat.iter().filter(|r| r.subs[li].st.tier == t).count() as f64 / nb;
        let inq = 100.0 * flat.iter().filter(|r| r.subs[li].st.inq).count() as f64 / nb;
        let mut lens: Vec<usize> = flat.iter().map(|r| r.subs[li].st.len).collect();
        lens.sort();
        let _ = writeln!(log, "lmin {lmin}: highest tier anchor {:.1} % local {:.1} % plain {:.1} % none {:.1} % | key reaches into question/anchor {inq:.1} % | match length median {} p90 {} | mean p(ref) bank {:.3} BRASA {:.3}",
            tier(3), tier(2), tier(1), tier(0), lens[lens.len() / 2], lens[lens.len() * 9 / 10],
            flat.iter().map(|r| r.subs[li].pk as f64).sum::<f64>() / nb, flat.iter().map(|r| r.pb as f64).sum::<f64>() / nb);
    }
    let _ = writeln!(log, "bits per byte off: even {:.4} odd {:.4}", bits(&even, &NavRule::Off, 0), bits(&odd, &NavRule::Off, 0));
    for li in 0..LMINS.len() {
        for w in [0.1, 0.3, 0.5] {
            let _ = writeln!(log, "bits per byte lmin {} fixed {w}: odd {:.4} (control {:.4})", LMINS[li], bits(&odd, &NavRule::Fixed(w), li), bits(&odd_ctl, &NavRule::Fixed(w), li));
        }
    }
    let mut n1 = (f64::MAX, 0usize, NavRule::Off);
    for li in 0..LMINS.len() {
        let (s, r) = grid(&even, li);
        let _ = writeln!(log, "N1 garimpo lmin {}: even {s:.4} with {} -> odd {:.4} (control {:.4})", LMINS[li], rule_str(&r), bits(&odd, &r, li), bits(&odd_ctl, &r, li));
        if s < n1.0 { n1 = (s, li, r) }
    }
    let (li, n1r) = (n1.1, n1.2.clone());
    let _ = writeln!(log, "CHOSEN N1 {} LMIN {}", rule_str(&n1r), LMINS[li]);
    flush(&log);
    // Training set: lessons train split (facts + explain), no exam question.
    let mut tr: Vec<(String, String)> = Vec::new();
    let mut rng = 2027u64;
    let mut pick = |mut v: Vec<(String, String)>, k: usize| -> Vec<(String, String)> {
        v.retain(|x| !banned.contains(&plain(&x.0)));
        for i in (1..v.len()).rev() { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); let j = (rng >> 33) as usize % (i + 1); v.swap(i, j) }
        v.truncate(k);
        v
    };
    let f = pick(qa_pairs(&need("TRAIN_FACTS")), env("NTRAIN_F", 8000));
    let e = pick(qa_pairs(&need("TRAIN_EXPLAIN")), env("NTRAIN_E", 1500));
    let _ = writeln!(log, "train pairs: facts {} explain {} (exam questions removed)", f.len(), e.len());
    tr.extend(f);
    tr.extend(e);
    let tr_items: Vec<Item> = tr.into_iter().map(|(q, a)| Item { q, ans: format!(" {a}\n").into_bytes() }).collect();
    let tr_recs = records(ix, &tr_items, false, m, gpu, &ns, &mut log);
    flush(&log);
    // 5 % of train items for validation (epoch choice); the rest + even held-out pairs for training.
    let mut train: Vec<(&Rec, usize)> = Vec::new();
    let mut val: Vec<(&Rec, usize)> = Vec::new();
    for (i, v) in tr_recs.iter().enumerate() { for r in v { if i % 20 == 7 { val.push((r, li)) } else { train.push((r, li)) } } }
    for v in &even { for r in v.iter() { train.push((r, li)) } }
    let ep = env("EPOCHS", 6);
    let mut gates = Vec::new();
    for hidden in [0usize, env("HIDDEN", 32)] {
        let g = train_gate(&train, &val, hidden, ep, &mut log);
        let path = format!("{out}/gate-h{hidden}.txt");
        std::fs::write(&path, g.save()).expect("gate");
        let r = NavRule::Gate(g);
        let _ = writeln!(log, "N2 gate hidden {hidden} ({path}): odd {:.4} (control {:.4}) | even {:.4} | val {:.4} (off {:.4})", bits(&odd, &r, li), bits(&odd_ctl, &r, li), bits(&even, &r, li),
            val.iter().map(|(r0, _)| -pmix(&r, r0, li).max(1e-300).log2()).sum::<f64>() / val.len() as f64,
            val.iter().map(|(r0, _)| -(r0.pb as f64).log2()).sum::<f64>() / val.len() as f64);
        gates.push((hidden, r));
    }
    {
        let g = train_gate2(&train, &val, env("HIDDEN", 32), ep, &mut log);
        let path = format!("{out}/gate2-h{}.txt", env("HIDDEN", 32));
        std::fs::write(&path, g.save()).expect("gate2");
        let r = NavRule::Gate2(g);
        let _ = writeln!(log, "N3 gate2 ({path}): odd {:.4} (control {:.4}) | even {:.4}", bits(&odd, &r, li), bits(&odd_ctl, &r, li), bits(&even, &r, li));
        gates.push((200, r));
    }
    flush(&log);
    // SUGGESTION N2u: the same gate trained on facts BRASA was never taught (facts-unconfirmed.txt, kept out of the lessons),
    // minus any pair whose question or answer is in the exams; 10 % of its items for the epoch choice.
    let unconf = need("UNCONF");
    if !unconf.is_empty() && Path::new(&unconf).exists() {
        let exam_ans: HashSet<String> = exam_text.lines().skip(1).filter_map(|l| l.split('\t').nth(4)).flat_map(|a| a.split(';').map(plain).collect::<Vec<_>>()).collect();
        let all = qa_pairs(&unconf);
        let n0 = all.len();
        let mut seen = HashSet::new();
        let u: Vec<Item> = all.into_iter().filter(|(q, a)| !banned.contains(&plain(q)) && !exam_ans.contains(&plain(a.trim_end_matches('.'))) && seen.insert(plain(q)))
            .map(|(q, a)| Item { q, ans: format!(" {a}\n").into_bytes() }).collect();
        let _ = writeln!(log, "N2u train pairs from {unconf}: {} of {n0} (exam questions, exam answers and repeats removed)", u.len());
        let u_recs = records(ix, &u, false, m, gpu, &ns, &mut log);
        let mut train: Vec<(&Rec, usize)> = Vec::new();
        let mut val: Vec<(&Rec, usize)> = Vec::new();
        for (i, v) in u_recs.iter().enumerate() { for r in v { if i % 10 == 3 { val.push((r, li)) } else { train.push((r, li)) } } }
        for v in &even { for r in v.iter() { train.push((r, li)) } }
        for hidden in [0usize, env("HIDDEN", 32)] {
            let g = train_gate(&train, &val, hidden, ep, &mut log);
            let path = format!("{out}/gate-u-h{hidden}.txt");
            std::fs::write(&path, g.save()).expect("gate");
            let r = NavRule::Gate(g);
            let _ = writeln!(log, "N2u gate hidden {hidden} ({path}): odd {:.4} (control {:.4}) | even {:.4} | val {:.4} (off {:.4})", bits(&odd, &r, li), bits(&odd_ctl, &r, li), bits(&even, &r, li),
                val.iter().map(|(r0, _)| -pmix(&r, r0, li).max(1e-300).log2()).sum::<f64>() / val.len() as f64,
                val.iter().map(|(r0, _)| -(r0.pb as f64).log2()).sum::<f64>() / val.len() as f64);
            gates.push((100 + hidden, r));
        }
        let g = train_gate2(&train, &val, env("HIDDEN", 32), ep, &mut log);
        let path = format!("{out}/gate2-u-h{}.txt", env("HIDDEN", 32));
        std::fs::write(&path, g.save()).expect("gate2");
        let r = NavRule::Gate2(g);
        let _ = writeln!(log, "N3u gate2 ({path}): odd {:.4} (control {:.4}) | even {:.4} | val {:.4}", bits(&odd, &r, li), bits(&odd_ctl, &r, li), bits(&even, &r, li),
            val.iter().map(|(r0, _)| -pmix(&r, r0, li).max(1e-300).log2()).sum::<f64>() / val.len() as f64);
        gates.push((300, r));
        flush(&log);
    }
    // Facts exam, accepted answers teacher-forced (every 3rd non-statement row, as the exam decode).
    let every = env("EVERY", 3);
    let rows: Vec<&Vec<String>> = exam_rows.iter().step_by(every).collect();
    let fi: Vec<Item> = rows.iter().map(|c| Item { q: c[3].clone(), ans: format!(" {}", c[4].split(';').next().unwrap_or("").trim()).into_bytes() }).collect();
    {
        // Upper bound of the word voice: is the accepted answer's first word among its candidates (real vs control)?
        let nfi = fi.len();
        let corp: Vec<NavQuestion> = par_map(nfi, |k| nav_question(ix, &fi[k].q, &ns));
        let wl: Vec<WordList> = par_map(nfi, |k| word_list(ix, &corp[k], &fi[k].q, 200));
        for (gname, fam) in [("never-taught", true), ("taught", false)] {
            let idx: Vec<usize> = (0..nfi).filter(|&i| (rows[i][0] == "unseen-fact") == fam).collect();
            let mut line = format!("word voice recall of the accepted answer's first word, {gname} ({} rows):", idx.len());
            for kk in [1usize, 5, 10, 40, 200] {
                let hit = |shift: bool| idx.iter().filter(|&&i| {
                    let j = if shift { (i + nfi / 2) % nfi } else { i };
                    let ans = String::from_utf8_lossy(&fi[i].ans).trim().to_string();
                    let first = ans.split(|c: char| !c.is_alphanumeric()).find(|w| w.chars().count() >= 2).unwrap_or("").to_lowercase();
                    !first.is_empty() && wl[j].words.iter().take(kk).any(|(w, _)| String::from_utf8_lossy(w).to_lowercase() == first)
                }).count();
                let _ = write!(line, " top{kk} {:.1} % (control {:.1} %);", 100.0 * hit(false) as f64 / idx.len() as f64, 100.0 * hit(true) as f64 / idx.len() as f64);
            }
            let _ = writeln!(log, "{line}");
        }
        flush(&log);
    }
    let f_real = records(ix, &fi, false, m, gpu, &ns, &mut log);
    let f_ctl = records(ix, &fi, true, m, gpu, &ns, &mut log);
    let mut arms: Vec<(String, NavRule)> = vec![("off".into(), NavRule::Off), ("N1".into(), n1r.clone())];
    // Diagnostics only (never used to choose an arm): fixed weights, and the bank voice alone (w = 1, Witten-Bell over BRASA).
    arms.push(("diag-fixed0.5".into(), NavRule::Fixed(0.5)));
    arms.push(("diag-w1".into(), NavRule::Fixed(1.0)));
    for (h, r) in &gates { arms.push((match *h { 300 => "N3u".to_string(), 200 => "N3".to_string(), h if h >= 100 => format!("N2u-h{}", h - 100), h => format!("N2-h{h}") }, r.clone())) }
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, c) in rows.iter().enumerate() {
        groups.entry(format!("{} {}", c[0], c[1])).or_default().push(i);
        groups.entry(if c[0] == "unseen-fact" { "never-taught (all)".into() } else { "taught (all)".into() }).or_default().push(i);
    }
    let _ = writeln!(log, "facts exam accepted answers (\" <first accepted>\"), teacher-forced, {} rows (every {every}): mean bits per answer | bits per byte; real (control)", rows.len());
    let mut tsv = String::from("group\tarm\trows\tbits_per_answer\tbits_per_byte\tctl_bits_per_answer\tctl_bits_per_byte\thead3_bits\tctl_head3_bits\n");
    for (gname, idx) in &groups {
        let mut line = format!("  {gname} ({} rows):", idx.len());
        for (name, r) in &arms {
            let calc = |recs: &Vec<Vec<Rec>>| {
                let (mut s, mut nb) = (0.0, 0usize);
                for &i in idx { for x in &recs[i] { s -= pmix(r, x, li).max(1e-300).log2(); nb += 1 } }
                (s / idx.len() as f64, s / nb.max(1) as f64)
            };
            let (a, b) = calc(&f_real);
            let (c, d) = calc(&f_ctl);
            // Head: the first 3 bytes after the space (where the name is chosen).
            let head = |recs: &Vec<Vec<Rec>>| { let mut s = 0.0; for &i in idx { for x in recs[i].iter().skip(1).take(3) { s -= pmix(r, x, li).max(1e-300).log2() } } s / idx.len() as f64 };
            let (h1, h2) = (head(&f_real), head(&f_ctl));
            let _ = write!(line, " {name} {a:.2} | {b:.4} ({c:.2} | {d:.4}) head3 {h1:.2} ({h2:.2});");
            let _ = writeln!(tsv, "{gname}\t{name}\t{}\t{a:.4}\t{b:.5}\t{c:.4}\t{d:.5}\t{h1:.4}\t{h2:.4}", idx.len());
        }
        let _ = writeln!(log, "{line}");
    }
    std::fs::write(format!("{out}/facts-bits.tsv"), tsv).expect("tsv");
    let mut rt = String::from("row\tgroup\tquestion\tanswer");
    for (name, _) in &arms { let _ = write!(rt, "\t{name}\t{name}-ctl"); }
    rt.push('\n');
    for (i, c) in rows.iter().enumerate() {
        let _ = write!(rt, "{i}\t{} {}\t{}\t{}", c[0], c[1], c[3], String::from_utf8_lossy(&fi[i].ans));
        for (_, r) in &arms {
            for recs in [&f_real, &f_ctl] { let s: f64 = recs[i].iter().map(|x| -pmix(r, x, li).max(1e-300).log2()).sum(); let _ = write!(rt, "\t{s:.3}"); }
        }
        rt.push('\n');
    }
    std::fs::write(format!("{out}/facts-rows.tsv"), rt).expect("rows tsv");
    let _ = writeln!(log, "done {}", chrono_now());
    flush(&log);
    print!("{log}");
}

/// Teacher-forced byte-by-byte trace of "question\tanswer" lines (real keys and the shifted control).
fn trace_tf(ix: &Index, path: &str, lmin: usize, out: &str, m: &mut BrasaModel, gpu: &mut GpuContext) {
    let items: Vec<Item> = std::fs::read_to_string(path).expect("trace pairs").lines().filter_map(|l| { let (q, a) = l.split_once('\t')?; Some(Item { q: q.into(), ans: format!(" {a}").into_bytes() }) }).collect();
    let n = items.len();
    let texts: Vec<(Vec<u8>, usize)> = items.iter().map(|it| { let p = prompt(&it.q); let mut x = p.clone().into_bytes(); x.extend(&it.ans); (x, p.len()) }).collect();
    let br = rows_full(m, &texts, gpu);
    let ns = nav_settings();
    let corp: Vec<NavQuestion> = par_map(n, |k| nav_question(ix, &items[k].q, &ns));
    let wls: Vec<WordList> = par_map(n, |k| word_list(ix, &corp[k], &items[k].q, env("WORDS_K", 40)));
    let mut r = String::new();
    for (i, it) in items.iter().enumerate() {
        for shift in [false, true] {
            let kq = if shift { (i + n / 2) % n } else { i };
            let mut v = NavVoice::new(ix, &corp[kq], &prompt(&items[kq].q));
            let _ = writeln!(r, "=== {} | answer {:?} | keys from {:?} ({}) anchor {:?} ({} windows), local {} windows", it.q, String::from_utf8_lossy(&it.ans), items[kq].q, if shift { "CONTROL" } else { "real" }, corp[kq].anchors, corp[kq].a.windows, corp[kq].b.windows);
            let _ = writeln!(r, "  word voice: {}", wls[kq].words.iter().take(15).map(|(w, sc)| format!("{} {sc:.0}", String::from_utf8_lossy(w))).collect::<Vec<_>>().join(", "));
            let (mut sb, mut sk) = (0.0, 0.0);
            for (j, &y) in it.ans.iter().enumerate() {
                let mut pb = [0f64; 256];
                for (d, s) in pb.iter_mut().zip(&br[i][j * 256..(j + 1) * 256]) { *d = *s as f64 }
                let looks = v.looks();
                let (pk, st) = smooth(&pb, &looks, &v, lmin);
                let key = v.key(st.tier, &looks);
                let kt = String::from_utf8_lossy(&key[key.len().saturating_sub(48)..]).escape_debug().to_string();
                let mut top: Vec<usize> = (0..256).collect();
                top.sort_by(|&a, &b| pk[b].partial_cmp(&pk[a]).unwrap());
                let tops: Vec<String> = top.iter().take(3).map(|&b| format!("{:?} {:.2}", b as u8 as char, pk[b])).collect();
                let wl = wls[kq].look(&it.ans[..j]);
                sb -= pb[y as usize].log2();
                sk -= pk[y as usize].log2();
                let _ = writeln!(r, "  {:>3} {:?} brasa {:.3} | word {:.3}{} | bank {:.3} | tier {} len {} n {} (a {}/{} b {}/{} c {}/{}) key \"{}\" | bank top {}", j, y as char, pb[y as usize], wl.p[y as usize], if wl.active { "" } else { " (off)" }, pk[y as usize],
                    ["none", "plain", "local", "anchor"][st.tier as usize], st.len, st.n, st.lens[0], st.ns[0], st.lens[1], st.ns[1], st.lens[2], st.ns[2], kt, tops.join(", "));
                v.push(y);
            }
            let _ = writeln!(r, "  bits of the answer: BRASA {sb:.2}, bank (Witten-Bell over BRASA, w=1) {sk:.2}");
        }
    }
    std::fs::write(out, &r).expect("trace");
}

/// Sum of log2 p of `text[from..]` under BRASA, per item.
fn lp_rows(m: &mut BrasaModel, items: &[(Vec<u8>, usize)], gpu: &mut GpuContext) -> Vec<f64> {
    let mids: Vec<usize> = items.iter().map(|x| x.0.len()).collect();
    lp_rows_split(m, items, &mids, gpu).into_iter().map(|x| x.0).collect()
}

/// Sum of log2 p of `text[from..mid]` and of `text[from..]` under BRASA, per item (one forward per item).
fn lp_rows_split(m: &mut BrasaModel, items: &[(Vec<u8>, usize)], mids: &[usize], gpu: &mut GpuContext) -> Vec<(f64, f64)> {
    // Called on a separate scoring copy of the model: on the generating copy, whose buffers are sized [1, max_seq_len]
    // by the generator, a batch of 8 would grow them to [8, max_seq_len] (+26 GB of VRAM).
    let per = env("LP_BATCH", 8);
    let t = m.config.max_seq_len;
    let dev = gpu.alloc_bytes(per * t).expect("alloc");
    let (mut out, mut row) = (Vec::with_capacity(items.len()), vec![0f32; 256]);
    for part in items.chunks(per) {
        let longest = part.iter().map(|x| x.0.len()).max().unwrap_or(1);
        let seq_len = longest.next_multiple_of(128).min(t);
        let mut buf = vec![b' '; part.len() * seq_len];
        for (b, (x, _)) in part.iter().enumerate() { buf[b * seq_len..b * seq_len + x.len()].copy_from_slice(x); }
        m.upload_windows(&buf, dev, seq_len, part.len(), seq_len, gpu).expect("upload");
        m.forward_eval(&BatchInput { input: dev, target: dev, stride: seq_len, batch: part.len(), seq_len }, gpu);
        for (b, (x, from)) in part.iter().enumerate() {
            let mid = mids[out.len()];
            let (mut lp, mut at_mid) = (0.0, 0.0);
            for r in from - 1..x.len() - 1 {
                if r + 1 == mid { at_mid = lp }
                m.logits_row(b * seq_len + r, &mut row, gpu);
                let (p, _) = softmax(&row);
                lp += p[x[r + 1] as usize].max(1e-300).log2();
            }
            if mid >= x.len() { at_mid = lp }
            out.push((at_mid, lp));
        }
    }
    // SAFETY: allocated above.
    unsafe { gpu.free(dev) }.ok();
    out
}

const STOPS: &[&str] = &["a", "o", "as", "os", "um", "uma", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "e", "é", "ao", "à", "por", "para", "com", "que", "se"];

fn first_word(a: &[u8]) -> Vec<u8> {
    let mut i = 0;
    while i < a.len() && !iara_brasa::byte_memory::is_word(a[i]) { i += 1 }
    let mut e = i;
    while e < a.len() && iara_brasa::byte_memory::is_word(a[e]) { e += 1 }
    a[i..e].to_vec()
}

/// One question set for candidate navigation: greedy answers, candidate words with BRASA's log2 p and the bank shares.
struct Cands {
    greedy: Vec<Vec<u8>>, words: Vec<Vec<(Vec<u8>, f64, f64)>>, g_lp: Vec<f64>, g_share: Vec<Option<f64>>, ended: Vec<bool>, parts: Vec<Vec<(f64, f64)>>,
    // N6 (SUGGESTION): garimpo support of each option [log2(1+docs), ln(1+anchors), idf, words-1], of the greedy answer's
    // first content word, the best-supported bank candidate (text, support), and the recall lists of the key question.
    gar: Vec<Vec<[f64; 4]>>, g_gar: Vec<[f64; 4]>, top: Vec<Option<(Vec<u8>, f64, usize)>>, diag: Vec<Vec<Vec<Vec<u8>>>>,
    // N7: log2 p(".\\n" | answer = the option) of each option and of the greedy answer's first word.
    ends: Vec<Vec<f64>>, g_end: Vec<f64>,
    // N8: question kind and lead word flags of the question itself [who, attr|where, translate, define, number asked].
    qk: Vec<[f64; 5]>,
}

fn sub_cands(c: &Cands, idx: &[usize]) -> Cands {
    Cands { greedy: idx.iter().map(|&i| c.greedy[i].clone()).collect(), words: idx.iter().map(|&i| c.words[i].clone()).collect(),
            g_lp: idx.iter().map(|&i| c.g_lp[i]).collect(), g_share: idx.iter().map(|&i| c.g_share[i]).collect(), ended: Vec::new(),
            parts: idx.iter().map(|&i| c.parts[i].clone()).collect(), gar: idx.iter().map(|&i| c.gar[i].clone()).collect(),
            g_gar: idx.iter().map(|&i| c.g_gar[i]).collect(), top: idx.iter().map(|&i| c.top[i].clone()).collect(), diag: Vec::new(),
            ends: idx.iter().map(|&i| c.ends[i].clone()).collect(), g_end: idx.iter().map(|&i| c.g_end[i]).collect(), qk: idx.iter().map(|&i| c.qk[i]).collect() }
}

fn gstat(g: &iara_brasa::nav_recall::GCand) -> [f64; 4] { [(1.0 + g.docs).log2(), (1.0 + g.n_anchors as f64).ln(), g.idf, g.n_words as f64 - 1.0] }
fn lc_first(w: &[u8]) -> String { String::from_utf8_lossy(&first_word(w)).to_lowercase() }

fn candidates(ix: &Index, qs: &[String], keyq: &[usize], rule: &NavRule, lmin: usize, k: usize, m: &mut BrasaModel, scorer: &mut BrasaModel, chat: bool, gpu: &mut GpuContext) -> (Cands, Vec<NavQuestion>, Vec<WordList>) {
    let ns = nav_settings();
    let corp: Vec<NavQuestion> = par_map(qs.len(), |i| nav_question(ix, &qs[i], &ns));
    let wl: Vec<WordList> = par_map(qs.len(), |i| word_list(ix, &corp[i], &qs[i], k));
    // N6: garimpo candidates (both sides of more anchors), and the 200-word word voice for the recall report.
    let recall = std::env::var("RECALL").is_ok();
    let gk = env("GK", 40);
    let gl: Vec<Vec<iara_brasa::nav_recall::GCand>> = par_map(qs.len(), |i| iara_brasa::nav_recall::candidates(ix, &qs[i], env("GTAKE", 200), 200));
    let wl200: Vec<WordList> = par_map(qs.len(), |i| word_list(ix, &corp[i], &qs[i], 200));
    let mut trace = String::new();
    let (outs, _) = decode(ix, &corp, &wl, keyq, qs, &vec![Vec::new(); qs.len()], m, rule, lmin, chat, &mut trace, gpu);
    let ended: Vec<bool> = outs.iter().map(|x| x.1).collect();
    let greedy: Vec<Vec<u8>> = outs.into_iter().map(|x| x.0).collect();
    // Candidate starts: the word voice's words (share of the garimpo score) and, with ANCHOR_WORDS=n, the n words
    // found right after the anchors; share = mean of the two shares.
    let na = env("ANCHOR_WORDS", 0);
    // parts[j][w] = (word-voice share, anchor share) of each listed word, for the N5 gate.
    let mut parts_l: Vec<Vec<(f64, f64)>> = Vec::new();
    let lists: Vec<Vec<(Vec<u8>, f64)>> = (0..qs.len()).map(|j| {
        let ws = &wl[j].words;
        let z: f64 = ws.iter().map(|x| x.1).sum::<f64>().max(1e-9);
        let mut v: Vec<(Vec<u8>, f64)> = ws.iter().map(|x| (x.0.clone(), x.1 / z)).collect();
        let mut pt: Vec<(f64, f64)> = v.iter().map(|x| (x.1, 0.0)).collect();
        if na > 0 {
            for x in v.iter_mut() { x.1 *= 0.5 }
            for (w, sh) in anchor_words(&corp[j], na) {
                match v.iter().position(|x| x.0 == w) { Some(k) => { v[k].1 += 0.5 * sh; pt[k].1 = sh } None => { v.push((w, 0.5 * sh)); pt.push((0.0, sh)) } }
            }
        }
        if recall {
            for g in gl[j].iter().take(gk) {
                let gt = String::from_utf8_lossy(&g.text).to_lowercase();
                if !v.iter().any(|x| String::from_utf8_lossy(&x.0).to_lowercase() == gt) { v.push((g.text.clone(), 1e-4)); pt.push((0.0, 0.0)) }
            }
        }
        parts_l.push(pt);
        v
    }).collect();
    // Support of a listed text: the garimpo candidate with the same text, else the one-word candidate with its first word.
    let support = |j: usize, w: &[u8]| -> [f64; 4] {
        let t = String::from_utf8_lossy(w).to_lowercase();
        let f = lc_first(w);
        gl[j].iter().find(|g| String::from_utf8_lossy(&g.text).to_lowercase() == t)
            .or_else(|| gl[j].iter().find(|g| g.n_words == 1 && lc_first(&g.text) == f)).map(gstat).unwrap_or([0.0; 4])
    };
    let gar_l: Vec<Vec<[f64; 4]>> = (0..qs.len()).map(|j| lists[j].iter().map(|x| support(j, &x.0)).collect()).collect();
    let top_l: Vec<Option<(Vec<u8>, f64, usize)>> = (0..qs.len()).map(|j| gl[j].first().map(|g| (g.text.clone(), g.docs, g.n_anchors))).collect();
    let diag_l: Vec<Vec<Vec<Vec<u8>>>> = (0..qs.len()).map(|j| vec![
        wl[j].words.iter().map(|x| x.0.clone()).collect(),
        wl200[j].words.iter().map(|x| x.0.clone()).collect(),
        { let mut v: Vec<Vec<u8>> = wl[j].words.iter().map(|x| x.0.clone()).collect(); v.extend(anchor_words(&corp[j], 15).into_iter().map(|x| x.0)); v },
        gl[j].iter().take(40).map(|g| g.text.clone()).collect(),
        gl[j].iter().map(|g| g.text.clone()).collect(),
        lists[j].iter().map(|x| x.0.clone()).collect(),
        // nav2 arm 1: one ranked list, garimpo candidates first (by support across independent documents), then the
        // 200-word word voice (words already listed skipped), for recall@40 / recall@200.
        { let mut v: Vec<Vec<u8>> = gl[j].iter().map(|g| g.text.clone()).collect();
          for w in &wl200[j].words { if !v.iter().any(|x| lc_first(x) == lc_first(&w.0)) { v.push(w.0.clone()) } }
          v },
    ]).collect();
    let mut items = Vec::new();
    let mut owner = Vec::new();
    let mut mids = Vec::new();
    let end_f = std::env::var("END").is_ok();
    for i in 0..qs.len() {
        let p = prompt(&qs[i]);
        for (w, _) in &lists[keyq[i]] { let mut x = p.clone().into_bytes(); x.push(b' '); x.extend(w); mids.push(x.len()); if end_f { x.extend(b".\n") } items.push((x, p.len())); owner.push((i, false)); }
        let fw = first_word(&greedy[i]);
        let mut x = p.clone().into_bytes(); x.push(b' '); x.extend(&fw); mids.push(x.len()); if end_f { x.extend(b".\n") } items.push((x, p.len())); owner.push((i, true));
    }
    // N7 (env END=1): the same forward also scores ".\n" after the word: log2 p that the answer ends there.
    let lpe = lp_rows_split(scorer, &items, &mids, gpu);
    let lps: Vec<f64> = lpe.iter().map(|x| x.0).collect();
    let mut ends: Vec<Vec<f64>> = vec![Vec::new(); qs.len()];
    let mut g_end = vec![0.0; qs.len()];
    for (j, &(i, g)) in owner.iter().enumerate() { let e = if end_f { lpe[j].1 - lpe[j].0 } else { 0.0 }; if g { g_end[i] = e } else { ends[i].push(e) } }
    let mut words: Vec<Vec<(Vec<u8>, f64, f64)>> = vec![Vec::new(); qs.len()];
    let parts: Vec<Vec<(f64, f64)>> = (0..qs.len()).map(|i| parts_l[keyq[i]].clone()).collect();
    let mut g_lp = vec![0.0; qs.len()];
    let mut g_share = vec![None; qs.len()];
    for (j, &(i, g)) in owner.iter().enumerate() {
        let list = &lists[keyq[i]];
        let z = 1.0;
        if g {
            g_lp[i] = lps[j];
            // The bank's support of the greedy answer: the share of its first content words (case ignored), if listed.
            let text = String::from_utf8_lossy(&greedy[i]).to_lowercase();
            let content: Vec<&str> = text.split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 2 && !STOPS.contains(w)).take(3).collect();
            g_share[i] = content.iter().find_map(|c| list.iter().find(|x| String::from_utf8_lossy(&x.0).to_lowercase() == *c).map(|x| x.1 / z));
        } else {
            let w = &list[words[i].len()];
            words[i].push((w.0.clone(), lps[j], w.1 / z));
        }
    }
    let gar: Vec<Vec<[f64; 4]>> = (0..qs.len()).map(|i| gar_l[keyq[i]].clone()).collect();
    let top: Vec<Option<(Vec<u8>, f64, usize)>> = (0..qs.len()).map(|i| top_l[keyq[i]].clone()).collect();
    let diag: Vec<Vec<Vec<Vec<u8>>>> = (0..qs.len()).map(|i| diag_l[keyq[i]].clone()).collect();
    // The greedy answer's support: its first content words (up to 3) against the key question's garimpo candidates.
    let g_gar: Vec<[f64; 4]> = (0..qs.len()).map(|i| {
        let text = String::from_utf8_lossy(&greedy[i]).to_lowercase();
        let content: Vec<String> = text.split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 2 && !STOPS.contains(w)).take(3).map(String::from).collect();
        content.iter().find_map(|c| gl[keyq[i]].iter().find(|g| lc_first(&g.text) == *c).map(gstat)).unwrap_or([0.0; 4])
    }).collect();
    let qk: Vec<[f64; 5]> = qs.iter().map(|q| {
        let k = iara_brasa::answer_memory::question_plan(q).kind;
        let l = q.to_lowercase();
        let num = ["quantos", "quantas", "quanto", "em que ano", "quando", "número", "numero"].iter().any(|x| l.contains(x));
        [(k == "who") as u8 as f64, (k == "attr" || k == "where") as u8 as f64, (k == "translate" || l.contains("palavra") || l.contains("em inglês") || l.contains("em espanhol")) as u8 as f64, (k == "define") as u8 as f64, num as u8 as f64]
    }).collect();
    (Cands { greedy, words, g_lp, g_share, ended, parts, gar, g_gar, top, diag, ends, g_end, qk }, corp, wl)
}

/// The navigation choice: the greedy answer's first word or a bank word, by `log2 p_brasa(" w") + lambda log2 share(w)`.
fn pick(c: &Cands, i: usize, lambda: f64, eps: f64, tau: f64) -> Option<usize> {
    // Stress: BRASA consults the bank only when it doubts its own first word (log2 p below -tau).
    // (tau = inf: no stress gate.)
    if tau.is_finite() && c.g_lp[i] > -tau { return None }
    let gs = c.g_lp[i] + lambda * c.g_share[i].unwrap_or(eps).log2();
    let mut best: (f64, Option<usize>) = (gs, None);
    for (j, w) in c.words[i].iter().enumerate() {
        let s = w.1 + lambda * w.2.log2();
        if s > best.0 + 1e-12 { best = (s, Some(j)) }
    }
    best.1
}

/// N5 option features: the greedy answer's first word (index None) or bank word j. A softmax over a question's options
/// with score theta.phi generalises N4's `lp + lambda log2 share` (theta = [1, lambda, 0, ...]) and lets the gate learn
/// when BRASA should trust its own word (is_greedy interactions with the bank's concentration and BRASA's confidence).
const N5F: usize = 24;
fn n5_phi(c: &Cands, i: usize, j: Option<usize>, eps: f64) -> [f64; N5F] {
    let ws = &c.words[i];
    let maxs = ws.iter().map(|w| w.2).fold(1e-9, f64::max).log2();
    // N6 features 9-13 (env N6=1; zero otherwise, so the N5b fit is unchanged): garimpo support of the option
    // (log2(1+documents), ln(1+anchors), idf, extra words), and for the greedy option the best bank support (disagreement).
    let n6 = std::env::var("N6").is_ok();
    let topd = c.top[i].as_ref().map_or(0.0, |t| (1.0 + t.1).log2());
    let mut f = match j {
        None => { let sg = c.g_share[i]; [c.g_lp[i], sg.unwrap_or(eps).log2(), 1.0, sg.is_none() as u8 as f64, maxs, c.g_lp[i], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] }
        Some(j) => {
            let rank = ws.iter().filter(|w| w.2 > ws[j].2).count();
            // N5 features 7, 8: the two sources of the share apart (word voice, words right after the anchors).
            let (sw, sa) = c.parts[i].get(j).copied().unwrap_or((0.0, 0.0));
            [ws[j].1, ws[j].2.max(1e-9).log2(), 0.0, 0.0, 0.0, 0.0, (1.0 + rank as f64).log2(), (sw + 1e-4).log2(), (sa + 1e-4).log2(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }
    };
    if n6 {
        let g = match j { None => c.g_gar[i], Some(j) => c.gar[i][j] };
        f[9] = g[0]; f[10] = g[1]; f[11] = g[2]; f[12] = g[3];
        if j.is_none() { f[13] = topd - g[0] }
    }
    // N7 features 14, 15 (env END=1): BRASA's log2 p that the answer ends after the word, and the same for the greedy option.
    if std::env::var("END").is_ok() {
        match j { None => { f[14] = c.g_end[i].max(-20.0); f[15] = f[14] } Some(j) => f[14] = c.ends[i][j].max(-20.0) }
    }
    // N8 features 16-23 (env TYPE=1): the option's shape against the question's kind (capitalised x who / attr-where /
    // translate / define, digits x number asked, multi-word x who), and the greedy option x kind.
    if std::env::var("TYPE").is_ok() {
        let k = c.qk[i];
        match j {
            Some(j) => {
                let w = &ws[j].0;
                let cap = std::str::from_utf8(w).ok().and_then(|s| s.chars().next()).is_some_and(char::is_uppercase) as u8 as f64;
                let dig = w.first().is_some_and(u8::is_ascii_digit) as u8 as f64;
                let multi = w.contains(&b' ') as u8 as f64;
                f[16] = cap * k[0]; f[17] = cap * k[1]; f[18] = cap * k[2]; f[19] = cap * k[3]; f[20] = dig * k[4]; f[21] = multi * k[0];
            }
            None => { f[22] = k[2]; f[23] = k[3] }
        }
    }
    f
}

fn n5_pick(c: &Cands, i: usize, th: &[f64; N5F], eps: f64) -> Option<usize> {
    let sc = |j: Option<usize>| n5_phi(c, i, j, eps).iter().zip(th).map(|(a, b)| a * b).sum::<f64>();
    let mut best = (sc(None), None);
    for j in 0..c.words[i].len() { let s = sc(Some(j)); if s > best.0 + 1e-12 { best = (s, Some(j)) } }
    best.1
}

/// Fit theta by full-batch gradient descent on -log(sum of softmax over the correct options), L2 1e-3.
fn n5_fit(c: &Cands, ok: &dyn Fn(usize, Option<usize>) -> bool, n: usize, eps: f64, log: &mut String) -> [f64; N5F] {
    let mut th = [0.0; N5F];
    th[0] = 1.0;
    th[1] = 3.0;
    let rows: Vec<(Vec<[f64; N5F]>, Vec<bool>)> = (0..n).map(|i| {
        let opts: Vec<Option<usize>> = std::iter::once(None).chain((0..c.words[i].len()).map(Some)).collect();
        (opts.iter().map(|&j| n5_phi(c, i, j, eps)).collect(), opts.iter().map(|&j| ok(i, j)).collect())
    }).filter(|r: &(Vec<[f64; N5F]>, Vec<bool>)| r.1.iter().any(|&b| b)).collect();
    let (mut m, mut v) = ([0.0; N5F], [0.0; N5F]);
    for it in 0..3000 {
        let mut g = [0.0; N5F];
        let mut loss = 0.0;
        for (phi, okv) in &rows {
            let sc: Vec<f64> = phi.iter().map(|f| f.iter().zip(&th).map(|(a, b)| a * b).sum()).collect();
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            let zc: f64 = e.iter().zip(okv).filter(|x| *x.1).map(|x| x.0).sum();
            loss -= (zc / z).ln();
            for (k, f) in phi.iter().enumerate() {
                let pa = e[k] / z;
                let pc = if okv[k] { e[k] / zc } else { 0.0 };
                for d in 0..N5F { g[d] += (pa - pc) * f[d] }
            }
        }
        let nr = rows.len() as f64;
        for d in 0..N5F { g[d] = g[d] / nr + 1e-3 * th[d] }
        let t = (it + 1) as i32;
        for d in 0..N5F {
            m[d] = 0.9 * m[d] + 0.1 * g[d];
            v[d] = 0.999 * v[d] + 0.001 * g[d] * g[d];
            th[d] -= 0.01 * (m[d] / (1.0 - 0.9f64.powi(t))) / ((v[d] / (1.0 - 0.999f64.powi(t))).sqrt() + 1e-8);
        }
        if it % 1000 == 0 || it == 2999 { let _ = writeln!(log, "  N5 fit it {it}: loss {:.4} over {} dev questions with a right option", loss / nr, rows.len()); }
    }
    let _ = writeln!(log, "N5 theta [lp, log2 share, is_greedy, greedy unlisted, greedy*log2 max share, greedy*lp, log2(1+share rank), log2 word-voice share, log2 anchor share, N6: log2(1+docs), ln(1+anchors), idf, extra words, greedy: top docs - own docs, N7: log2 p(end), greedy*log2 p(end), N8: cap*who, cap*attr, cap*translate, cap*define, digit*number, multi*who, greedy*translate, greedy*define] = {:?}", th.map(|x| (x * 1000.0).round() / 1000.0));
    th
}

/// Recall of the accepted starts (`tg[i]`, any of them) in the candidate lists of `c.diag` for questions `idx`.
fn recall_report(c: &Cands, tg: &[Vec<String>], idx: &[usize], name: &str, log: &mut String) {
    const NAMES: [&str; 6] = ["word voice top 40", "word voice top 200", "N5b options (word voice 40 + anchor words 15)", "garimpo top 40", "garimpo top 200", "options used by this arm"];
    let n = idx.len().max(1) as f64;
    for (l, name_l) in NAMES.iter().enumerate() {
        let hit = idx.iter().filter(|&&i| c.diag[i][l].iter().any(|w| tg[i].contains(&lc_first(w)))).count();
        let size = idx.iter().map(|&i| c.diag[i][l].len()).sum::<usize>() as f64 / n;
        let _ = writeln!(log, "RECALL {name}: {name_l}: {hit} of {} = {:.1} % (mean list size {size:.0})", idx.len(), 100.0 * hit as f64 / n);
    }
    let both = idx.iter().filter(|&&i| c.diag[i][2].iter().chain(c.diag[i][3].iter()).any(|w| tg[i].contains(&lc_first(w)))).count();
    let _ = writeln!(log, "RECALL {name}: N5b options + garimpo top 40: {both} of {} = {:.1} %", idx.len(), 100.0 * both as f64 / n);
    for k in [40usize, 200] {
        let hit = idx.iter().filter(|&&i| c.diag[i].get(6).is_some_and(|l| l.iter().take(k).any(|w| tg[i].contains(&lc_first(w))))).count();
        let _ = writeln!(log, "RECALL {name}: merged ranking (garimpo support first, then word voice) @{k}: {hit} of {} = {:.1} %", idx.len(), 100.0 * hit as f64 / n);
    }
}

const FG_FIRST: &[&str] = &["por", "como", "o", "a", "qual", "quem", "que", "quais", "quanto", "quantos", "quantas", "onde", "quando", "você", "voce", "explique", "descreva", "cite", "de", "em", "se", "é", "pode", "existe", "vale", "eu", "me", "estou", "tenho"];
const FG_KINDS: &[&str] = &["define", "recipe", "serve", "where", "when", "translate", "who", "attr", "other"];
const FG_PRON: &[&str] = &["você", "voce", "vc", "eu", "meu", "minha", "me", "nós", "nos", "te", "seu", "sua", "comigo", "contigo", "gente"];

/// Question features for the fact vs chat gate (text and question plan only).
fn fact_feats(q: &str) -> Vec<f64> {
    let plan = iara_brasa::answer_memory::question_plan(q);
    let t: Vec<String> = q.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).filter(|w| !w.is_empty()).collect();
    let mut f = vec![1.0];
    for k in FG_KINDS { f.push((plan.kind == *k) as u8 as f64) }
    let nw = t.len() as f64;
    f.push((1.0 + nw).ln()); f.push((nw > 12.0) as u8 as f64); f.push((nw > 20.0) as u8 as f64);
    let first = t.first().map(String::as_str).unwrap_or("");
    for w in FG_FIRST { f.push((first == *w) as u8 as f64) }
    f.push(t.iter().filter(|w| FG_PRON.contains(&w.as_str())).count().min(3) as f64);
    f.push(q.matches(',').count().min(3) as f64);
    f.push(q.chars().any(|c| c.is_ascii_digit()) as u8 as f64);
    f.push(q.trim_end().ends_with('?') as u8 as f64);
    f.push(q.matches(['.', '!']).count().min(3) as f64);
    let caps = q.split_whitespace().skip(1).filter(|w| w.chars().next().is_some_and(char::is_uppercase)).count() as f64;
    f.push(caps / nw.max(1.0));
    f.push((!plan.subjects.is_empty()) as u8 as f64);
    f.push(plan.subjects.first().map_or(0.0, |s| s.split(' ').count() as f64).min(6.0) / 6.0);
    f.push(["por que", "como posso", "como faço", "o que você", "você acha", "devo", "dicas", "melhor forma", "maneira"].iter().filter(|x| q.to_lowercase().contains(*x)).count() as f64);
    // Hashed bag of words and word pairs (FG_HASH buckets).
    let base = f.len();
    f.resize(base + FG_HASH, 0.0);
    let h = |s: &str| (s.bytes().fold(0xcbf29ce484222325u64, |h, c| (h ^ c as u64).wrapping_mul(0x100000001b3)) % FG_HASH as u64) as usize;
    for (k, w) in t.iter().enumerate() {
        f[base + h(w)] = 1.0;
        if k + 1 < t.len() { f[base + h(&format!("{w} {}", t[k + 1]))] = 1.0 }
    }
    f
}
const FG_HASH: usize = 1024;

fn fact_prob(w: &[f64], q: &str) -> f64 {
    let z: f64 = fact_feats(q).iter().zip(w).map(|(a, b)| a * b).sum();
    1.0 / (1.0 + (-z).exp())
}

/// Fit the fact vs chat gate on training questions (never exam questions); 20 % of them held out for the report.
fn fact_gate_fit(banned: &HashSet<String>, log: &mut String) -> Vec<f64> {
    let qlines = |path: &str| -> Vec<String> { std::fs::read_to_string(path).map(|t| t.lines().filter_map(|l| l.strip_prefix("Pergunta: ")).map(String::from).collect()).unwrap_or_default() };
    let chat_test: HashSet<String> = std::fs::read_to_string(need("CHAT_TEST")).unwrap_or_default().lines().map(plain).collect();
    let shuffle = |mut v: Vec<String>, seed: u64, k: usize| -> Vec<String> {
        let mut seen = HashSet::new();
        v.retain(|q| !banned.contains(&plain(q)) && !chat_test.contains(&plain(q)) && seen.insert(plain(q)));
        let mut r = seed;
        for i in (1..v.len()).rev() { r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); let j = (r >> 33) as usize % (i + 1); v.swap(i, j) }
        v.truncate(k); v
    };
    let mut facts = shuffle(qlines(&need("TRAIN_FACTS")), 11, 2000);
    facts.extend(shuffle(qlines(&need("UNCONF")), 12, 1000));
    let mut chats = shuffle(qlines(&need("CHAT_TRAIN")), 13, 2000);
    chats.extend(shuffle(qlines(&need("TRAIN_EXPLAIN")), 14, 1000));
    let data: Vec<(Vec<f64>, f64)> = facts.iter().map(|q| (fact_feats(q), 1.0)).chain(chats.iter().map(|q| (fact_feats(q), 0.0))).collect();
    let (tr, te): (Vec<(usize, &(Vec<f64>, f64))>, Vec<(usize, &(Vec<f64>, f64))>) = data.iter().enumerate().partition(|(i, _)| i % 5 != 0);
    let d = data[0].0.len();
    let mut w = vec![0.0; d];
    let (mut m1, mut v1) = (vec![0.0; d], vec![0.0; d]);
    for it in 0..2000 {
        let mut g = vec![0.0; d];
        for (_, (x, y)) in &tr { let z: f64 = x.iter().zip(&w).map(|(a, b)| a * b).sum(); let p = 1.0 / (1.0 + (-z).exp()); for k in 0..d { g[k] += (p - y) * x[k] } }
        let t = (it + 1) as i32;
        for k in 0..d {
            let gk = g[k] / tr.len() as f64 + 1e-3 * w[k];
            m1[k] = 0.9 * m1[k] + 0.1 * gk; v1[k] = 0.999 * v1[k] + 0.001 * gk * gk;
            w[k] -= 0.05 * (m1[k] / (1.0 - 0.9f64.powi(t))) / ((v1[k] / (1.0 - 0.999f64.powi(t))).sqrt() + 1e-8);
        }
    }
    let acc = |s: &[(usize, &(Vec<f64>, f64))]| { let ok = s.iter().filter(|(_, (x, y))| { let z: f64 = x.iter().zip(&w).map(|(a, b)| a * b).sum(); (z > 0.0) == (*y > 0.5) }).count(); (ok, s.len()) };
    let (a, b) = acc(&tr);
    let (c, e) = acc(&te);
    // Threshold on the held-out fifth: the highest z0 at which at most 1 % of fact questions are called chat (the gate
    // must not cost facts); questions with z < z0 are called chat.
    let z = |x: &Vec<f64>| x.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>();
    let mut zf: Vec<f64> = te.iter().filter(|(_, (_, y))| *y > 0.5).map(|(_, (x, _))| z(x)).collect();
    zf.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let z0 = zf.get(zf.len() / 100).copied().unwrap_or(0.0).min(0.0);
    let fn_ = te.iter().filter(|(_, (x, y))| *y > 0.5 && z(x) < z0).count();
    let fp = te.iter().filter(|(_, (x, y))| *y < 0.5 && z(x) >= z0).count();
    let nf = te.iter().filter(|(_, (_, y))| *y > 0.5).count();
    let _ = writeln!(log, "FACTGATE: {} fact + {} chat training questions; train acc {a}/{b}; held-out acc at 0.5 {c}/{e}; threshold logit {z0:.3}: held-out facts called chat {fn_} of {nf}, chat called fact {fp} of {}", facts.len(), chats.len(), te.len() - nf);
    w[0] -= z0;
    let _ = writeln!(log, "FACTGATE weights {:?}", w.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    w
}

/// SUGGESTION N4, candidate navigation (facts): BRASA reads each bank word as the start of its answer and the bank
/// weighs it; the best start is forced and BRASA (with RULE) writes the rest. lambda, eps chosen on unconfirmed facts.
fn rerank(ix: &Index, exam: &str, every: usize, rule: &NavRule, lmin: usize, out: &str, m: &mut BrasaModel, scorer: &mut BrasaModel, gpu: &mut GpuContext) {
    let k = env("WORDS_K", 40);
    let mut log = String::new();
    // Dev: unconfirmed facts (exam questions and answers removed).
    let exam_text = std::fs::read_to_string(exam).expect("exam");
    let banned: HashSet<String> = exam_text.lines().skip(1).filter_map(|l| l.split('\t').nth(3)).map(plain).collect();
    let exam_ans: HashSet<String> = exam_text.lines().skip(1).filter_map(|l| l.split('\t').nth(4)).flat_map(|a| a.split(';').map(plain).collect::<Vec<_>>()).collect();
    let mut seen = HashSet::new();
    let dev: Vec<(String, String)> = qa_pairs(&need("UNCONF")).into_iter()
        .filter(|(q, a)| !banned.contains(&plain(q)) && !exam_ans.contains(&plain(a.trim_end_matches('.'))) && seen.insert(plain(q)))
        .take(env("DEV", 400)).collect();
    let mut dev = dev;
    {
        // Taught facts too (lessons train split, exam questions removed), so the choice also sees questions BRASA knows.
        let mut t: Vec<(String, String)> = qa_pairs(&need("TRAIN_FACTS")).into_iter().filter(|(q, _)| !banned.contains(&plain(q))).collect();
        let mut rng = 99u64;
        for i in (1..t.len()).rev() { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); let j = (rng >> 33) as usize % (i + 1); t.swap(i, j) }
        t.truncate(env("DEV_TAUGHT", 400));
        dev.extend(t);
    }
    let dq: Vec<String> = dev.iter().map(|x| x.0.clone()).collect();
    let fixed: Option<(f64, f64, f64)> = match (std::env::var("LAMBDA"), std::env::var("EPS")) {
        (Ok(l), Ok(e)) => Some((l.parse().expect("LAMBDA"), e.parse().expect("EPS"), std::env::var("TAU").ok().and_then(|t| t.parse().ok()).unwrap_or(f64::INFINITY))),
        _ => None,
    };
    let dq = if fixed.is_some() { Vec::new() } else { dq };
    let dk: Vec<usize> = (0..dq.len()).collect();
    let (dc, _, _) = candidates(ix, &dq, &dk, rule, lmin, k, m, scorer, false, gpu);
    let acc_dev = |lambda: f64, eps: f64, tau: f64| -> usize {
        (0..dq.len()).filter(|&i| {
            let want = first_word(dev[i].1.as_bytes()).to_ascii_lowercase();
            match pick(&dc, i, lambda, eps, tau) { None => right(&String::from_utf8_lossy(&dc.greedy[i]), &[dev[i].1.trim_end_matches('.').to_string()]), Some(j) => dc.words[i][j].0.to_ascii_lowercase() == want }
        }).count()
    };
    let oracle = (0..dq.len()).filter(|&i| { let want = first_word(dev[i].1.as_bytes()).to_ascii_lowercase(); dc.words[i].iter().any(|w| w.0.to_ascii_lowercase() == want) }).count();
    let _ = writeln!(log, "N4 dev: {} facts (unconfirmed + taught); greedy right {} ; accepted first word among the {k} bank words {oracle}", dq.len(), acc_dev(0.0, 1.0, f64::INFINITY));
    let mut best = (0usize, 0.0, 1e-3, f64::INFINITY);
    let taus: Vec<f64> = if std::env::var("STRESS").is_ok() { vec![f64::INFINITY, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0] } else { vec![f64::INFINITY] };
    for &tau in &taus { for lambda in [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0] { for eps in [1e-4, 1e-3, 1e-2, 0.05] {
        let a = acc_dev(lambda, eps, tau);
        let _ = writeln!(log, "  lambda {lambda} eps {eps} tau {tau}: dev right (proxy) {a}");
        if a > best.0 { best = (a, lambda, eps, tau) }
    } } }
    let (_, lambda, eps, tau) = best;
    let (lambda, eps, tau) = fixed.unwrap_or((lambda, eps, tau));
    // SUGGESTION N5: the learned word-level gate (env N5=1) replaces the lambda/eps/tau rule; trained on the same dev.
    let okw = |w: &[u8], ans: &str| -> bool {
        if w.contains(&b' ') { plain(ans).starts_with(&plain(&String::from_utf8_lossy(w))) } else { w.to_ascii_lowercase() == first_word(ans.as_bytes()).to_ascii_lowercase() }
    };
    let okf = |i: usize, j: Option<usize>| -> bool {
        match j { None => right(&String::from_utf8_lossy(&dc.greedy[i]), &[dev[i].1.trim_end_matches('.').to_string()]),
                  Some(j) => okw(&dc.words[i][j].0, &dev[i].1) } };
    let n5: Option<[f64; N5F]> = if std::env::var("N5").is_ok() && !dq.is_empty() {
        // Two-fold check (fit on one half, count dev right on the other), then the fit on all of dev.
        let idx_a: Vec<usize> = (0..dq.len()).filter(|i| i % 2 == 0).collect();
        let idx_b: Vec<usize> = (0..dq.len()).filter(|i| i % 2 == 1).collect();
        for (fit_on, test_on, name) in [(&idx_a, &idx_b, "even->odd"), (&idx_b, &idx_a, "odd->even")] {
            let sub = sub_cands(&dc, fit_on);
            let mut l2 = String::new();
            let th = n5_fit(&sub, &|k, j| okf(fit_on[k], j), fit_on.len(), eps, &mut l2);
            let r5 = test_on.iter().filter(|&&i| okf(i, n5_pick(&dc, i, &th, eps))).count();
            let r4 = test_on.iter().filter(|&&i| okf(i, pick(&dc, i, lambda, eps, tau))).count();
            let r0 = test_on.iter().filter(|&&i| okf(i, None)).count();
            let _ = writeln!(log, "N5 two-fold {name}: held-out dev right greedy {r0}, N4 rule {r4}, N5 gate {r5} of {}", test_on.len());
        }
        Some(n5_fit(&dc, &okf, dq.len(), eps, &mut log))
    } else { None };
    let _ = writeln!(log, "CHOSEN N4 lambda {lambda} eps {eps} tau {tau} (dev right {} of {})", best.0, dq.len());
    // The choice before the disagreement rule: an option index or the greedy answer (None).
    let base_choice = |c: &Cands, i: usize| match &n5 { Some(th) => n5_pick(c, i, th, eps), None => pick(c, i, lambda, eps, tau) };
    // SUGGESTION N6 arm 2, stress by disagreement (env DISAGREE=1): when the best-supported bank candidate (garimpo score)
    // has >= T independent documents over >= P anchors and the chosen start does not begin with it (nor do the greedy
    // answer's first content words), the bank is opened and that candidate is forced, even if BRASA is confident.
    // T, P chosen on dev (proxy: forced start = accepted answer's start; greedy kept = greedy right).
    // nav2: p >= 100 means p - 100 anchors AND the chosen start has no garimpo document of its own (the bank does not
    // support BRASA's word at all), so a confident but unsupported start can be contradicted.
    let disagree = |c: &Cands, i: usize, t: f64, p: usize| -> Option<Vec<u8>> {
        let ch = base_choice(c, i);
        let chosen: Vec<u8> = match ch { Some(j) => c.words[i][j].0.clone(), None => c.greedy[i].clone() };
        let (p, unsupported) = if p >= 100 { (p - 100, match ch { Some(j) => c.gar[i][j][0] == 0.0, None => c.g_gar[i][0] == 0.0 }) } else { (p, true) };
        if let Some((tw, docs, na)) = &c.top[i] {
            if *docs >= t && *na >= p && unsupported {
                let f = lc_first(tw);
                let gtext = String::from_utf8_lossy(&chosen).to_lowercase();
                let content: Vec<&str> = gtext.split(|ch: char| !ch.is_alphanumeric()).filter(|w| w.chars().count() >= 2 && !STOPS.contains(w)).take(3).collect();
                if !content.contains(&f.as_str()) {
                    // DISAGREE=2: the disagreement only OPENS the bank: the gate picks among the bank options, BRASA's own
                    // start is not an option ("o estresse decide quando consultar"); DISAGREE=1 forces the top candidate.
                    if std::env::var("DISAGREE").as_deref() == Ok("2") {
                        let th = n5.as_ref();
                        let best = th.and_then(|th| (0..c.words[i].len()).map(|j| (n5_phi(c, i, Some(j), eps).iter().zip(th).map(|(a, b)| a * b).sum::<f64>(), j)).max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()));
                        return best.map(|b| c.words[i][b.1].0.clone()).or_else(|| Some(tw.clone()));
                    }
                    return Some(tw.clone())
                }
            }
        }
        ch.map(|j| c.words[i][j].0.clone())
    };
    let ok_dev = |i: usize, s: &Option<Vec<u8>>| -> bool { match s { None => okf(i, None), Some(w) => okw(w, &dev[i].1) } };
    let dis: Option<(f64, usize)> = if std::env::var("DISAGREE").is_ok() && !dq.is_empty() {
        let mut best = (0usize, f64::INFINITY, 1usize);
        for t in [f64::INFINITY, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0] { for p in [1usize, 2, 3, 4, 6, 101, 102, 103, 104, 106] {
            let r = (0..dq.len()).filter(|&i| ok_dev(i, &disagree(&dc, i, t, p))).count();
            let _ = writeln!(log, "  DISAGREE T {t} P {p}: dev right (proxy) {r}");
            if r > best.0 { best = (r, t, p) }
        } }
        // Two-fold check of the threshold choice (gate fit on all dev; the threshold picked on one half, counted on the other).
        for (fit_on, test_on, name) in [(0usize, 1usize, "even->odd"), (1, 0, "odd->even")] {
            let mut b = (0usize, f64::INFINITY, 1usize);
            for t in [f64::INFINITY, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0] { for p in [1usize, 2, 3, 4, 6, 101, 102, 103, 104, 106] {
                let r = (0..dq.len()).filter(|i| i % 2 == fit_on).filter(|&i| ok_dev(i, &disagree(&dc, i, t, p))).count();
                if r > b.0 { b = (r, t, p) }
            } }
            let r = (0..dq.len()).filter(|i| i % 2 == test_on).filter(|&i| ok_dev(i, &disagree(&dc, i, b.1, b.2))).count();
            let r0 = (0..dq.len()).filter(|i| i % 2 == test_on).filter(|&i| ok_dev(i, &disagree(&dc, i, f64::INFINITY, 1))).count();
            let _ = writeln!(log, "DISAGREE two-fold {name}: T {} P {} -> held-out dev right {r} (gate alone {r0}) of {}", b.1, b.2, (0..dq.len()).filter(|i| i % 2 == test_on).count());
        }
        let _ = writeln!(log, "CHOSEN DISAGREE T {} P {} (dev right {} of {})", best.1, best.2, best.0, dq.len());
        Some((best.1, best.2))
    } else { None };
    // DEVDUMP=1: where the gate (fit on all dev) wins and loses on dev: kept / lost / gained / missed / misfire / no option.
    if std::env::var("DEVDUMP").is_ok() && !dq.is_empty() {
        let mut cnt = [0usize; 6];
        let mut ex = String::new();
        for i in 0..dq.len() {
            let g_ok = okf(i, None);
            let ch = base_choice(&dc, i);
            let c_ok = okf(i, ch);
            let any = (0..dc.words[i].len()).any(|j| okf(i, Some(j)));
            let cat = match (g_ok, ch.is_none(), c_ok, any) { (true, true, _, _) => 0, (true, false, false, _) => 1, (_, false, true, _) => 2, (false, true, _, true) => 3, (false, false, false, true) => 4, _ => 5 };
            cnt[cat] += 1;
            if (cat == 3 || cat == 4 || cat == 1) && ex.len() < 60000 {
                let sc = |j: Option<usize>| n5.as_ref().map_or(0.0, |th| n5_phi(&dc, i, j, eps).iter().zip(th).map(|(a, b)| a * b).sum::<f64>());
                let mut o: Vec<(f64, usize)> = (0..dc.words[i].len()).map(|j| (sc(Some(j)), j)).collect();
                o.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                let rk = o.iter().position(|x| okf(i, Some(x.1)));
                let _ = writeln!(ex, "[{}] {} | answer {:?} | greedy {:?} ({:.2}, lp {:.1}) | chosen {:?} | right option rank {:?} of {} | top: {}", ["kept", "lost", "gained", "missed", "misfire", "no option"][cat], dq[i], dev[i].1,
                    String::from_utf8_lossy(&dc.greedy[i]).chars().take(50).collect::<String>(), sc(None), dc.g_lp[i], ch.map(|j| String::from_utf8_lossy(&dc.words[i][j].0).into_owned()), rk, o.len(),
                    o.iter().take(5).map(|x| format!("{} {:.2} (lp {:.1}, sh {:.3}, gar {:?})", String::from_utf8_lossy(&dc.words[i][x.1].0), x.0, dc.words[i][x.1].1, dc.words[i][x.1].2, dc.gar[i][x.1].map(|v| (v * 10.0).round() / 10.0))).collect::<Vec<_>>().join(" | "));
            }
        }
        let _ = writeln!(log, "DEVDUMP (gate fit on all dev): kept {} lost {} gained {} missed {} misfire {} no-right-option {}", cnt[0], cnt[1], cnt[2], cnt[3], cnt[4], cnt[5]);
        std::fs::write(format!("{out}.devdump"), ex).expect("devdump");
    }
    // Recall of the accepted answer's start in each candidate list (dev).
    if !dq.is_empty() {
        let tg: Vec<Vec<String>> = dev.iter().map(|x| vec![lc_first(x.1.as_bytes())]).collect();
        recall_report(&dc, &tg, &(0..dq.len()).collect::<Vec<_>>(), "dev (800: 400 unconfirmed + 400 taught)", &mut log);
    }
    // SUGGESTION N6 arm 3, fact vs chat gate (env FACTGATE=1): logistic regression on question features, fit on training
    // questions only (facts-train + facts-unconfirmed vs chat train + explain-train, exam questions removed). Questions it
    // calls chat get no bank at all (no forced start, BRASA alone writes: rule off).
    let fg: Option<Vec<f64>> = if std::env::var("FACTGATE").is_ok() { Some(fact_gate_fit(&banned, &mut log)) } else { None };
    std::fs::write(format!("{out}.tune"), &log).expect("log");
    // Exam.
    // CHAT=<questions file>: answer plain questions (one per line) instead of the facts rows, and write <out>.talk.
    // nav2 (env RUNS, e.g. "facts:0,facts:1,chat:0,chat:1"): several exams after ONE dev fit; the outputs get "-chat" and
    // "-shift" suffixes and the facts rows go to <out>.facts. Without RUNS: one exam from CHAT and SHIFT (rows on stdout).
    let multi = std::env::var("RUNS").is_ok();
    let runs: Vec<(bool, bool)> = match std::env::var("RUNS") {
        Ok(r) => r.split(',').map(|x| { let (m, sh) = x.split_once(':').expect("RUNS item mode:shift"); (m == "chat", sh == "1") }).collect(),
        Err(_) => vec![(std::env::var("CHAT").is_ok(), std::env::var("SHIFT").is_ok())],
    };
    let base_out = out.to_string();
    for (is_chat, shift) in runs {
    let out = if multi { format!("{base_out}{}{}", if is_chat { "-chat" } else { "" }, if shift { "-shift" } else { "" }) } else { base_out.clone() };
    let mut rows_out = String::new();
    let chat: Option<Vec<String>> = if is_chat { std::env::var("CHAT").ok().map(|f| std::fs::read_to_string(f).expect("chat").lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()) } else { None };
    assert!(!is_chat || chat.is_some(), "a chat run needs CHAT=<questions file>");
    let rows: Vec<Vec<&str>> = if chat.is_some() { Vec::new() } else { exam_text.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|c| c.len() >= 5 && c[1] != "statement").step_by(every).collect() };
    let qs: Vec<String> = match &chat { Some(c) => c.clone(), None => rows.iter().map(|c| c[3].to_string()).collect() };
    let n = qs.len();
    let keyq: Vec<usize> = if shift { (0..n).map(|i| (i + n / 2) % n).collect() } else { (0..n).collect() };
    let (ec, corp, wl) = candidates(ix, &qs, &keyq, rule, lmin, k, m, scorer, chat.is_some(), gpu);
    let chatq: Vec<bool> = (0..n).map(|i| fg.as_ref().is_some_and(|w| fact_prob(w, &qs[i]) < 0.5)).collect();
    if chat.is_none() {
        let fam: Vec<bool> = rows.iter().map(|c| c[0] == "unseen-fact").collect();
        let tg: Vec<Vec<String>> = rows.iter().map(|c| c[4].split(';').map(|a| lc_first(a.as_bytes())).collect()).collect();
        let mut l = String::new();
        recall_report(&ec, &tg, &(0..n).filter(|&i| fam[i]).collect::<Vec<_>>(), "exam never-taught", &mut l);
        recall_report(&ec, &tg, &(0..n).filter(|&i| !fam[i]).collect::<Vec<_>>(), "exam taught", &mut l);
        eprint!("{l}");
        std::fs::write(format!("{out}.recall"), &l).expect("recall");
    }
    if fg.is_some() { eprintln!("FACTGATE: {} of {n} exam questions called chat (no bank)", chatq.iter().filter(|&&x| x).count()); }
    let choose = |i: usize| -> Option<Vec<u8>> {
        if chatq[i] { return None }
        match dis { Some((t, p)) => disagree(&ec, i, t, p), None => base_choice(&ec, i).map(|j| ec.words[i][j].0.clone()) }
    };
    let prefix: Vec<Vec<u8>> = (0..n).map(|i| match choose(i) { Some(w) => { let mut p = vec![b' ']; p.extend(&w); p } None => Vec::new() }).collect();
    let forced: Vec<usize> = (0..n).filter(|&i| !prefix[i].is_empty()).collect();
    let fq: Vec<String> = forced.iter().map(|&i| qs[i].clone()).collect();
    let fk: Vec<usize> = (0..forced.len()).collect();
    // Keys of the forced decode: the same (real or shifted) question's corpora.
    let fc: Vec<NavQuestion> = par_map(forced.len(), |j| nav_question(ix, &qs[keyq[forced[j]]], &nav_settings()));
    let fw: Vec<WordList> = par_map(forced.len(), |j| word_list(ix, &fc[j], &qs[keyq[forced[j]]], k));
    let fp: Vec<Vec<u8>> = forced.iter().map(|&i| prefix[i].clone()).collect();
    let mut trace = String::new();
    let (fo, _) = decode(ix, &fc, &fw, &fk, &fq, &fp, m, rule, lmin, chat.is_some(), &mut trace, gpu);
    let _ = (corp, wl);
    let mut answers: Vec<Vec<u8>> = ec.greedy.clone();
    let mut ended: Vec<bool> = ec.ended.clone();
    for (j, &i) in forced.iter().enumerate() { answers[i] = fo[j].0.clone(); ended[i] = fo[j].1 }
    // Questions the fact gate called chat: BRASA alone (rule off), no bank. nav2 (env KEEP_OFF=1): also every question
    // whose start the bank did not change (BRASA's own start kept), so the bank only speaks where it navigated.
    let keep_off = std::env::var("KEEP_OFF").is_ok();
    let gated: Vec<usize> = (0..n).filter(|&i| chatq[i] || (keep_off && prefix[i].is_empty())).collect();
    if !gated.is_empty() {
        let gq: Vec<String> = gated.iter().map(|&i| qs[i].clone()).collect();
        let gc: Vec<NavQuestion> = par_map(gated.len(), |j| nav_question(ix, &qs[gated[j]], &nav_settings()));
        let gw: Vec<WordList> = par_map(gated.len(), |j| word_list(ix, &gc[j], &qs[gated[j]], k));
        let gk: Vec<usize> = (0..gated.len()).collect();
        let mut t2 = String::new();
        let (go, _) = decode(ix, &gc, &gw, &gk, &gq, &vec![Vec::new(); gated.len()], m, &NavRule::Off, lmin, chat.is_some(), &mut t2, gpu);
        for (j, &i) in gated.iter().enumerate() { answers[i] = go[j].0.clone(); ended[i] = go[j].1 }
    }
    let mut score: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    let mut tr = String::new();
    if chat.is_some() {
        let mut talk = String::new();
        for i in 0..n {
            let r = String::from_utf8_lossy(&answers[i]).trim().to_string();
            // Same format as the chat mode (900-byte limit, cut marker), so the ruler compares like with like.
            let _ = write!(talk, "P: {}\nR:{}{}\n\n", qs[i], String::from_utf8_lossy(&answers[i]), if ended[i] { "" } else { " [cut at 900 bytes]" });
            let _ = writeln!(tr, "=== {i} {} | keys from {} | greedy {:?} | chosen {:?} | answer {:?}", qs[i], keyq[i], String::from_utf8_lossy(&ec.greedy[i]), String::from_utf8_lossy(&prefix[i]), r);
        }
        std::fs::write(format!("{out}.talk"), talk).expect("talk");
        std::fs::write(format!("{out}.trace"), tr).expect("trace");
        eprintln!("N4 chat {out} lambda {lambda} eps {eps} tau {tau}: forced a bank word in {} of {n} answers", forced.len());
        continue;
    }
    for (i, c) in rows.iter().enumerate() {
        let r = String::from_utf8_lossy(&answers[i]).trim().to_string();
        let acc: Vec<String> = c[4].split(';').map(String::from).collect();
        let ok = right(&r, &acc);
        let g = format!("{} {}", c[0], c[1]);
        let fam = if c[0] == "unseen-fact" { "never-taught (unseen-fact)".to_string() } else { "taught (unseen-phrasing)".to_string() };
        for kk in [g, fam] { let s = score.entry(kk).or_default(); s[0] += ok as usize; s[1] += 1; }
        let _ = writeln!(rows_out, "{}\t{} {}\t{}\t{}\t{}", if ok { "RIGHT" } else { "wrong" }, c[0], c[1], c[3], r, c[4]);
        let mut top: Vec<&(Vec<u8>, f64, f64)> = ec.words[i].iter().collect();
        top.sort_by(|a, b| (b.1 + lambda * b.2.log2()).partial_cmp(&(a.1 + lambda * a.2.log2())).unwrap());
        let _ = writeln!(tr, "=== {i} {} | keys from {} | greedy {:?} (lp {:.1}, share {:?}) | chosen {:?} | answer {:?} | {}\n  top: {}", qs[i], keyq[i], String::from_utf8_lossy(&ec.greedy[i]), ec.g_lp[i], ec.g_share[i],
            String::from_utf8_lossy(&prefix[i]), r, if ok { "RIGHT" } else { "wrong" },
            top.iter().take(6).map(|w| format!("{} lp {:.1} share {:.3}", String::from_utf8_lossy(&w.0), w.1, w.2)).collect::<Vec<_>>().join(" | "));
        let _ = writeln!(tr, "  garimpo top: {:?} | greedy support [log2(1+docs), ln(1+anchors), idf, extra words] {:?} | fact gate: {}\n  garimpo list: {}",
            ec.top[i].as_ref().map(|t| (String::from_utf8_lossy(&t.0).into_owned(), t.1, t.2)), ec.g_gar[i].map(|x| (x * 100.0).round() / 100.0),
            if chatq[i] { "chat (no bank)" } else { "fact" },
            ec.diag[i][4].iter().take(8).map(|w| String::from_utf8_lossy(w).into_owned()).collect::<Vec<_>>().join(" | "));
    }
    for (kk, s) in &score { let _ = writeln!(rows_out, "TOTAL {kk}: {} of {} right, {:.1} %", s[0], s[1], 100.0 * s[0] as f64 / s[1] as f64); }
    if multi { std::fs::write(format!("{out}.facts"), &rows_out).expect("facts") } else { print!("{rows_out}") }
    std::fs::write(format!("{out}.trace"), tr).expect("trace");
    eprintln!("N4 {out} lambda {lambda} eps {eps} tau {tau}: forced a bank word in {} of {n} answers", forced.len());
    }
}

fn chrono_now() -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("{:02}:{:02}:{:02}Z", (s / 3600) % 24, (s / 60) % 60, s % 60)
}

fn check(ix: &Index, path: &str) {
    let pr = qa_pairs(path);
    let (mut steps, mut bad) = (0, 0);
    for (q, a) in pr.iter().take(env("N", 12)) {
        let t = format!("{} {a}\n", prompt(q)).into_bytes();
        let (mut m1, mut m2) = (Matcher::new(ix), Gm::new(ix));
        for &c in &t {
            m1.push(c);
            m2.push(c);
            let (x, y) = (m1.look(), m2.look());
            steps += 1;
            if x.len != y.len || x.start != y.start || x.counts != y.counts { bad += 1 }
        }
    }
    println!("CHECK generic matcher vs bank_voice::Matcher: {steps} bytes, differ {bad}");
    let ns = nav_settings();
    let t0 = Instant::now();
    let lines: Vec<String> = if pr.is_empty() { std::fs::read_to_string(path).expect("questions").lines().map(String::from).collect() } else { pr.iter().map(|x| x.0.clone()).collect() };
    let qs: Vec<&String> = lines.iter().take(64).collect();
    let c: Vec<NavQuestion> = par_map(qs.len(), |k| nav_question(ix, qs[k], &ns));
    println!("CHECK corpora of {} questions in {:.1} s ({} threads): mean anchor windows {:.0}, local windows {:.0}, anchor bytes {:.0}, local bytes {:.0}, no anchor {}",
        qs.len(), t0.elapsed().as_secs_f64(), threads(), c.iter().map(|x| x.a.windows).sum::<usize>() as f64 / c.len() as f64,
        c.iter().map(|x| x.b.windows).sum::<usize>() as f64 / c.len() as f64, c.iter().map(|x| x.a.text.len()).sum::<usize>() as f64 / c.len() as f64,
        c.iter().map(|x| x.b.text.len()).sum::<usize>() as f64 / c.len() as f64, c.iter().filter(|x| x.anchor.is_empty()).count());
    for (q, x) in qs.iter().zip(&c).take(env("SHOW", 12)) { println!("  {q} -> anchors {:?} | strings {:?}", x.anchors, x.strings) }
}

struct Stats { bytes: usize, consulted: usize, changed: usize, w_sum: f64, tiers: [usize; 4], inq: usize, total_s: f64 }

/// Greedy decoding with the navigating voice; question i's keys come from `keyq[i]`.
fn decode(ix: &Index, corp: &[NavQuestion], words: &[WordList], keyq: &[usize], qs: &[String], prefix: &[Vec<u8>], m: &mut BrasaModel, rule: &NavRule, lmin: usize, chat: bool, trace: &mut String, gpu: &mut GpuContext) -> (Vec<(Vec<u8>, bool)>, Stats) {
    let limit = if chat { 900 } else { 160 };
    let mut st = Stats { bytes: 0, consulted: 0, changed: 0, w_sum: 0.0, tiers: [0; 4], inq: 0, total_s: 0.0 };
    let t0 = Instant::now();
    let mut g = CachedGenerator::new(m, SLOTS, gpu).expect("cached path");
    let mut out = Vec::with_capacity(qs.len());
    let prompts: Vec<String> = qs.iter().map(|q| prompt(q)).collect();
    for base in (0..qs.len()).step_by(SLOTS) {
        let k = (qs.len() - base).min(SLOTS);
        let kp: Vec<String> = (0..k).map(|s| prompts[keyq[base + s]].clone()).collect();
        let mut vs: Vec<NavVoice> = (0..k).map(|s| NavVoice::new(ix, &corp[keyq[base + s]], &kp[s])).collect();
        let wls: Vec<&WordList> = (0..k).map(|s| &words[keyq[base + s]]).collect();
        let mut o: Vec<Vec<u8>> = (0..k).map(|s| prefix[base + s].clone()).collect();
        for s in 0..k { for &c in &prefix[base + s] { vs[s].push(c) } }
        let mut ended = vec![false; k];
        let mut notes: Vec<String> = vec![String::new(); k];
        let mut next: Vec<Option<u8>> = vec![None; SLOTS];
        let choose = |s: usize, pos: usize, written: &[u8], l: &[f32], vs: &mut Vec<NavVoice>, st: &mut Stats, notes: &mut Vec<String>| -> u8 {
            let (p, h) = softmax(l);
            let looks = vs[s].looks();
            let (pk0, ns) = smooth(&p, &looks, &vs[s], lmin);
            let f = features(&p, h, &pk0, &ns, pos);
            let (w, pk) = if let NavRule::Gate2(g2) = rule {
                // The two voices joined: (1 - v) p_bank + v p_word, weighed against BRASA by w.
                let wl = wls[s].look(written);
                let (w, v) = g2.wv(&f, &word_features(&p, &wl));
                let mut q = pk0;
                for i in 0..256 { q[i] = (1.0 - v as f64) * pk0[i] + v as f64 * wl.p[i] }
                (w as f64, q)
            } else { (rule.weight(h, &ns, &f), pk0) };
            let arg = |f: &dyn Fn(usize) -> f64| (0..256).fold(0, |b, i| if f(i) > f(b) { i } else { b });
            let bb = arg(&|i| p[i]);
            let chosen = if w > 0.0 { arg(&|i| (1.0 - w) * p[i] + w * pk[i]) } else { bb };
            st.bytes += 1;
            st.tiers[ns.tier as usize] += 1;
            if ns.inq { st.inq += 1 }
            if w > 0.0 { st.consulted += 1; st.w_sum += w }
            if chosen != bb {
                st.changed += 1;
                let kb = arg(&|i| pk[i]);
                let key = vs[s].key(ns.tier, &looks);
                let _ = write!(notes[s], " @{pos} brasa {:?} {:.2} (H {h:.2}) | bank {:?} {:.2} tier {} n {} len {} key \"{}\" | w {w:.2} -> {:?};",
                    bb as u8 as char, p[bb], kb as u8 as char, pk[kb], ["none", "plain", "local", "anchor"][ns.tier as usize], ns.n, ns.len,
                    String::from_utf8_lossy(key).escape_debug(), chosen as u8 as char);
            }
            chosen as u8
        };
        for s in 0..k {
            let mut head = prompts[base + s].clone().into_bytes();
            head.extend(&prefix[base + s]);
            let l = g.start(m, s, &head, gpu).to_vec();
            next[s] = Some(choose(s, o[s].len(), &o[s], &l, &mut vs, &mut st, &mut notes));
        }
        loop {
            for s in 0..k {
                let Some(b) = next[s] else { continue };
                if chat {
                    o[s].push(b);
                    for end in [&b"\n\n"[..], b"\nPergunta:"] { if o[s].ends_with(end) { let e = o[s].len() - end.len(); o[s].truncate(e); ended[s] = true; } }
                    if !ended[s] { if let Some(e) = repeated(&o[s]) { o[s].truncate(e); ended[s] = true; } }
                    if !ended[s] && o[s].len() >= limit { next[s] = None }
                } else if b == b'\n' { ended[s] = true } else { o[s].push(b); if o[s].len() == limit { next[s] = None } }
                if ended[s] { next[s] = None } else if next[s].is_some() { vs[s].push(b) }
            }
            if next.iter().all(Option::is_none) { break }
            g.step(m, &next, gpu);
            for s in 0..k { if next[s].is_some() { let l = g.logits(s).to_vec(); next[s] = Some(choose(s, o[s].len(), &o[s], &l, &mut vs, &mut st, &mut notes)); } }
        }
        for s in 0..k {
            let c = &corp[keyq[base + s]];
            let _ = writeln!(trace, "=== {}: {}\nkeys from question {}: anchor {:?} ({} windows) | local strings {:?} ({} windows)\nanswer: {}\nchanges:{}\n",
                base + s, qs[base + s], keyq[base + s], c.anchors, c.a.windows, c.strings, c.b.windows, String::from_utf8_lossy(&o[s]), notes[s]);
            out.push((std::mem::take(&mut o[s]), ended[s] || !chat));
        }
    }
    g.free(m, gpu);
    st.total_s = t0.elapsed().as_secs_f64();
    (out, st)
}

fn report(st: &Stats, rule: &str, lmin: usize) {
    let b = st.bytes.max(1) as f64;
    eprintln!("NAV {rule} lmin {lmin} shift {}: {} bytes in {:.1} s = {:.2} ms per byte | consulted {:.1} % (mean w {:.3}) | bank changed the byte {:.2} % | highest tier anchor {:.1} % local {:.1} % plain {:.1} % none {:.1} % | key reaches into question/anchor {:.1} %",
        std::env::var("SHIFT").is_ok(), st.bytes, st.total_s, 1e3 * st.total_s / b, 100.0 * st.consulted as f64 / b,
        if st.consulted > 0 { st.w_sum / st.consulted as f64 } else { 0.0 }, 100.0 * st.changed as f64 / b,
        100.0 * st.tiers[3] as f64 / b, 100.0 * st.tiers[2] as f64 / b, 100.0 * st.tiers[1] as f64 / b, 100.0 * st.tiers[0] as f64 / b, 100.0 * st.inq as f64 / b);
}

fn corpora(ix: &Index, qs: &[String]) -> (Vec<NavQuestion>, Vec<usize>) {
    let n = qs.len();
    let t0 = Instant::now();
    let ns = nav_settings();
    let c = par_map(n, |k| nav_question(ix, &qs[k], &ns));
    eprintln!("corpora of {n} questions in {:.1} s", t0.elapsed().as_secs_f64());
    let keyq = if std::env::var("SHIFT").is_ok() { (0..n).map(|i| (i + n / 2) % n).collect() } else { (0..n).collect() };
    (c, keyq)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 5, "usage: nav CFG WEIGHTS check|tune|chat|facts CONTAINER ...");
    let ix = Index::open(Path::new(&a[4])).expect("container");
    if a[3] == "check" { check(&ix, &a[5]); return }
    // gcands: garimpo anchors and candidates of each question (one per line), no model.
    if a[3] == "gcands" {
        for q in std::fs::read_to_string(&a[5]).expect("questions").lines().filter(|l| !l.trim().is_empty()) {
            let an = iara_brasa::nav_recall::anchors(q);
            let c = iara_brasa::nav_recall::candidates(&ix, q, 200, 15);
            println!("Q {q}
  anchors: {}
  cands: {}", an.iter().map(|x| format!("{}{}", if x.side == iara_brasa::nav_recall::Side::Left { "<" } else { ">" }, x.bytes)).collect::<Vec<_>>().join(" | "),
                c.iter().map(|g| format!("{} ({:.0} docs, {} anchors, {:.2})", String::from_utf8_lossy(&g.text), g.docs, g.n_anchors, g.score)).collect::<Vec<_>>().join(" | "));
        }
        return;
    }
    let cfg = BrasaConfig::from_json(&std::fs::read_to_string(&a[1]).expect("config")).expect("config");
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut m = BrasaModel::new(cfg);
    m.init_weights(1, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    let missing = m.load_weights(Path::new(&a[2]), &mut gpu).expect("weights");
    assert!(missing.is_empty(), "not in the file: {missing:?}");
    match a[3].as_str() {
        "tune" => tune(&ix, &a[5], &mut m, &mut gpu),
        "rerank" => {
            let rule = NavRule::parse(&a[7]).expect("rule");
            // A second copy of BRASA scores the candidates in batches of 8 (its buffers never see the generator's
            // [1, max_seq_len] window, so they stay small).
            let mut scorer = BrasaModel::new(BrasaConfig::from_json(&std::fs::read_to_string(&a[1]).expect("config")).expect("config"));
            scorer.init_weights(1, &mut gpu);
            scorer.init_rope_cache(10000.0, &mut gpu);
            assert!(scorer.load_weights(Path::new(&a[2]), &mut gpu).expect("weights").is_empty());
            rerank(&ix, &a[5], a[6].parse().expect("every"), &rule, a[8].parse().expect("lmin"), &a[9], &mut m, &mut scorer, &mut gpu)
        }
        "trace" => trace_tf(&ix, &a[5], a[6].parse().expect("lmin"), &a[7], &mut m, &mut gpu),
        "chat" => {
            let rule = NavRule::parse(&a[6]).expect("rule");
            let lmin: usize = a[7].parse().expect("lmin");
            let qs: Vec<String> = std::fs::read_to_string(&a[5]).expect("questions").lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
            let (c, keyq) = corpora(&ix, &qs);
            let wlists: Vec<WordList> = par_map(qs.len(), |k| word_list(&ix, &c[k], &qs[k], env("WORDS_K", 40)));
            let mut trace = String::new();
            let (outs, st) = decode(&ix, &c, &wlists, &keyq, &qs, &vec![Vec::new(); qs.len()], &mut m, &rule, lmin, true, &mut trace, &mut gpu);
            for (q, (o, ended)) in qs.iter().zip(&outs) {
                println!("P: {q}\nR:{}{}\n", String::from_utf8_lossy(o), if *ended { "" } else { " [cut at 900 bytes]" });
            }
            std::fs::write(&a[8], trace).expect("trace");
            report(&st, &a[6], lmin);
        }
        "facts" => {
            let rule = NavRule::parse(&a[6]).expect("rule");
            let lmin: usize = a[7].parse().expect("lmin");
            let every: usize = a[8].parse().expect("every");
            let text = std::fs::read_to_string(&a[5]).expect("exam");
            let rows: Vec<Vec<&str>> = text.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|c| c.len() >= 5 && c[1] != "statement").step_by(every).collect();
            let qs: Vec<String> = rows.iter().map(|c| c[3].to_string()).collect();
            let (c, keyq) = corpora(&ix, &qs);
            let wlists: Vec<WordList> = par_map(qs.len(), |k| word_list(&ix, &c[k], &qs[k], env("WORDS_K", 40)));
            let mut trace = String::new();
            let (outs, st) = decode(&ix, &c, &wlists, &keyq, &qs, &vec![Vec::new(); qs.len()], &mut m, &rule, lmin, false, &mut trace, &mut gpu);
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
            std::fs::write(&a[9], trace).expect("trace");
            report(&st, &a[6], lmin);
        }
        x => panic!("unknown mode {x}"),
    }
}
