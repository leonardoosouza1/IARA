//! Questions to a BRASA model, answered greedily from cached state until the line ends.
//!
//! `ask CONFIG.json WEIGHTS facts EXAM.tsv [EVERY]`   exam rows: set, kind, key, question, accepted answers (`;` between them), and optionally a passage to read
//! `ask CONFIG.json WEIGHTS reading EXAM.txt`         documents `Texto:` + pairs `Pergunta:` / `Resposta:`, blank line between documents
//! `ask CONFIG.json WEIGHTS chat QUESTIONS.txt [TEMPERATURE]`  one question per line; the answer ends at a blank line or at the next question
//! SHOTS=1 puts three solved examples before every question (for models that were never taught the format).

use std::collections::BTreeMap;
use std::path::Path;

use iara_brasa::cache::CachedGenerator;
use iara_brasa::generate::draw;
use iara_brasa::model::SimpleRng;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;

const SLOTS: usize = 8;
const SHOTS: &str = "Pergunta: Quantos dias tem uma semana?\nResposta: Sete.\nPergunta: Qual é a cor do céu sem nuvens?\nResposta: Azul.\nPergunta: Que animal mia?\nResposta: O gato.\n";

struct Job { group: String, prompt: String, accepted: Vec<String> }

/// Lower case, letters and digits only, words separated by one space, with a space at both ends.
fn plain(s: &str) -> String {
    let t: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    format!(" {} ", t.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn right(answer: &str, accepted: &[String]) -> bool {
    let a = plain(answer);
    // "Não sei" is right only where it is the accepted answer, and no long answer passes by containing everything.
    accepted.iter().any(|x| { let x = plain(x); x.len() > 2 && a.contains(&x) && a.split_whitespace().count() <= x.split_whitespace().count() + 6 })
}

fn answer(g: &mut CachedGenerator, m: &mut BrasaModel, jobs: &[Job], limit: usize, gpu: &mut GpuContext) -> Vec<String> {
    let best = |l: &[f32]| (0..256).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u8;
    let mut out = vec![Vec::new(); jobs.len()];
    let mut next: Vec<Option<u8>> = vec![None; SLOTS];
    for (s, j) in jobs.iter().enumerate() { next[s] = Some(best(g.start(m, s, j.prompt.as_bytes(), gpu))); }
    loop {
        for s in 0..jobs.len() {
            if let Some(b) = next[s] {
                if b == b'\n' || out[s].len() == limit { next[s] = None } else { out[s].push(b) }
            }
        }
        if next.iter().all(|x| x.is_none()) { break }
        g.step(m, &next, gpu);
        for s in 0..jobs.len() { if next[s].is_some() { next[s] = Some(best(g.logits(s))); } }
    }
    out.iter().map(|o| String::from_utf8_lossy(o).trim().to_string()).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 4, "usage: ask CONFIG.json WEIGHTS facts|reading|chat FILE [EVERY|TEMPERATURE]");
    let cfg = BrasaConfig::from_json(&std::fs::read_to_string(&a[1]).expect("config")).expect("config");
    let text = std::fs::read_to_string(&a[4]).expect("questions");
    let shots = if std::env::var("SHOTS").is_ok() { SHOTS } else { "" };
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut m = BrasaModel::new(cfg);
    m.init_weights(1, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    let missing = m.load_weights(Path::new(&a[2]), &mut gpu).expect("weights");
    assert!(missing.is_empty(), "not in the file: {missing:?}");

    if a[3] == "chat" {
        let temperature: f64 = a.get(5).map_or(0.0, |x| x.parse().expect("temperature"));
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).expect("cached path");
        for (i, q) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let mut rng = SimpleRng::new(1 + i as u64);
            let mut l = g.start(&mut m, 0, format!("{shots}Pergunta: {q}\nResposta:").as_bytes(), &mut gpu).to_vec();
            let (mut o, mut ended) = (Vec::new(), false);
            while o.len() < 900 && !ended {
                let b = if temperature == 0.0 { (0..256).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u8 } else { draw(&l, temperature, &mut rng).expect("logits") };
                o.push(b);
                for end in [&b"\n\n"[..], b"\nPergunta:"] { if o.ends_with(end) { o.truncate(o.len() - end.len()); ended = true; } }
                if !ended { g.step(&mut m, &[Some(b)], &mut gpu); l = g.logits(0).to_vec(); }
            }
            println!("P: {q}\nR:{}{}\n", String::from_utf8_lossy(&o), if ended { "" } else { " [cut at 900 bytes]" });
        }
        return g.free(&mut m, &mut gpu);
    }

    let mut jobs = Vec::new();
    if a[3] == "facts" {
        let every: usize = a.get(5).map_or(1, |x| x.parse().expect("every"));
        let rows = text.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|c| c.len() >= 5 && c[1] != "statement");
        for c in rows.step_by(every) {
            jobs.push(Job { group: format!("{} {}", c[0], c[1]), prompt: format!("{shots}{}Pergunta: {}\nResposta:", c.get(5).map_or(String::new(), |t| format!("Texto: {t}\n")), c[3]), accepted: c[4].split(';').map(String::from).collect() });
        }
    } else {
        for doc in text.split("\n\n") {
            let Some(end) = doc.find("\nPergunta:") else { continue };
            let lines: Vec<&str> = doc[end + 1..].lines().collect();
            for p in lines.chunks(2) {
                let (Some(q), Some(r)) = (p[0].strip_prefix("Pergunta: "), p.get(1).and_then(|r| r.strip_prefix("Resposta: "))) else { continue };
                let unknown = r.starts_with("Não sei");
                jobs.push(Job { group: if unknown { "not in the text" } else { "in the text" }.into(), prompt: format!("{}\nPergunta: {q}\nResposta:", &doc[..end]),
                    accepted: vec![if unknown { "não sei".into() } else { r.trim_end_matches('.').to_string() }] });
            }
        }
    }
    let mut g = CachedGenerator::new(&mut m, SLOTS, &mut gpu).expect("cached path");
    let mut score: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    for part in jobs.chunks(SLOTS) {
        for (j, r) in part.iter().zip(answer(&mut g, &mut m, part, 160, &mut gpu)) {
            let ok = right(&r, &j.accepted);
            let s = score.entry(j.group.clone()).or_default();
            s[0] += ok as usize; s[1] += 1; s[2] += plain(&r).starts_with(" não sei ") as usize;
            let q = j.prompt.lines().rev().nth(1).unwrap_or("");
            println!("{}\t{}\t{}\t{}\t{}", if ok { "RIGHT" } else { "wrong" }, j.group, q, r, j.accepted.join(";"));
        }
    }
    for (k, s) in &score { println!("TOTAL {k}: {} of {} right, {:.1} % | said \"Não sei\" {:.1} %", s[0], s[1], 100.0 * s[0] as f64 / s[1] as f64, 100.0 * s[2] as f64 / s[1] as f64); }
    g.free(&mut m, &mut gpu);
}
