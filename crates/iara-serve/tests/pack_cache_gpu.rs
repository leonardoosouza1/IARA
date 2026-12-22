//! The packed-weight cache must not change a single bit of the model.
//!
//! Loads one GGUF model three ways, one after the other: without a cache, with an
//! empty cache directory (miss: packs and writes the file) and again (hit: reads the
//! file). Each must give the same greedy tokens and bit-identical logits for a fixed
//! prompt. A fourth load after flipping one data byte of the cache file must refuse
//! the file, pack again and still match. Prints the load seconds of each.
//!
//! `IARA_GGUF=<model.gguf>` (skipped when unset), feature `gpu-tests`. The cache goes
//! to `IARA_PACK_CACHE_TEST_DIR`, or to a folder under the build directory; it is
//! deleted at the end.
#![cfg(feature = "gpu-tests")]

use iara_serve::{LoadOptions, ModelServer, PackCacheStatus};
use std::path::{Path, PathBuf};
use std::time::Instant;

const PROMPT: &str = "The river runs to the sea and the wind blows over the hills. Once upon a time";
const STEPS: usize = 24;

/// Greedy tokens and the logits before each of them.
fn run(path: &Path, options: &LoadOptions) -> (f64, PackCacheStatus, Vec<u32>, Vec<Vec<f32>>) {
    let t = Instant::now();
    let mut s = ModelServer::open_with(path, None, 512, options).unwrap();
    let load_s = t.elapsed().as_secs_f64();
    let status = s.pack_cache_status();
    let ids = s.tokenizer().encode(PROMPT);
    let m = s.quant_mut().unwrap();
    // A cancelled single-launch step may round differently: run again until none was.
    for _ in 0..20 {
        let before = m.cancelled_steps;
        m.reset().unwrap();
        let mut tok = m.feed(&ids);
        let (mut toks, mut logits) = (vec![tok], vec![m.read_logits()]);
        for _ in 1..STEPS {
            tok = m.feed(&[tok]);
            toks.push(tok);
            logits.push(m.read_logits());
        }
        if m.cancelled_steps == before {
            return (load_s, status, toks, logits);
        }
    }
    panic!("the single-launch step was cancelled 20 times in a row");
}

fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}

#[test]
fn cache_changes_no_bit() {
    let Ok(gguf) = std::env::var("IARA_GGUF") else {
        eprintln!("IARA_GGUF not set: skipped");
        return;
    };
    let path = Path::new(&gguf);
    let dir = std::env::var_os("IARA_PACK_CACHE_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("pack-cache-gpu"))
        .join(format!("run-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cached = LoadOptions { pack_cache: Some(dir.clone()), ..LoadOptions::default() };

    let (t_off, s_off, toks, logits) = run(path, &LoadOptions::default());
    let (t_miss, s_miss, toks_miss, logits_miss) = run(path, &cached);
    let (t_hit, s_hit, toks_hit, logits_hit) = run(path, &cached);
    println!("load_s off {t_off:.3} miss {t_miss:.3} hit {t_hit:.3}");
    println!("tokens {toks:?}");
    assert_eq!((s_off, s_miss, s_hit), (PackCacheStatus::Off, PackCacheStatus::Miss, PackCacheStatus::Hit));
    assert_eq!(toks, toks_miss, "miss: greedy tokens");
    assert_eq!(toks, toks_hit, "hit: greedy tokens");
    assert!(same_bits(&logits, &logits_miss), "miss: logits differ");
    assert!(same_bits(&logits, &logits_hit), "hit: logits differ");

    // Flip one byte of the packed data: the load must notice, pack
    // again and rewrite the file.
    let file = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|x| x == "bin")).unwrap();
    {
        use std::os::unix::fs::FileExt;
        let f = std::fs::OpenOptions::new().read(true).write(true).open(&file).unwrap();
        // First byte of the first matrix (token_embd): after the table, 4096-aligned.
        let mut tb = [0u8; 8];
        f.read_exact_at(&mut tb, 40).unwrap();
        let at = (56 + u64::from_le_bytes(tb)).next_multiple_of(4096) + 100;
        let mut b = [0u8; 1];
        f.read_exact_at(&mut b, at).unwrap();
        f.write_all_at(&[b[0] ^ 0x40], at).unwrap();
    }
    let (t_bad, s_bad, toks_bad, logits_bad) = run(path, &cached);
    println!("load_s after corruption {t_bad:.3} ({})", s_bad.as_str());
    assert_eq!(s_bad, PackCacheStatus::Miss);
    assert_eq!(toks, toks_bad, "rebuilt: greedy tokens");
    assert!(same_bits(&logits, &logits_bad), "rebuilt: logits differ");
    let (_, s_again, toks_again, logits_again) = run(path, &cached);
    assert_eq!(s_again, PackCacheStatus::Hit, "the rebuilt cache is used");
    assert_eq!(toks, toks_again);
    assert!(same_bits(&logits, &logits_again));

    std::fs::remove_dir_all(&dir).unwrap();
}
