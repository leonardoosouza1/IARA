//! Contracts of the token data loader (docs/CONTRACTS.md, iara-data).

use std::panic::{catch_unwind, AssertUnwindSafe};

use iara_contract::TestRng;
use iara_data::{DataLoader, DataLoaderConfig, Dataset, TokenDataset, TokenWidth};

fn file_of(tokens: &[u32], width: TokenWidth, tag: &str) -> std::path::PathBuf {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("iara-data-contracts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(tag);
    let bytes: Vec<u8> = match width {
        TokenWidth::U32 => tokens.iter().flat_map(|t| t.to_le_bytes()).collect(),
        TokenWidth::U16 => tokens.iter().flat_map(|t| (*t as u16).to_le_bytes()).collect(),
    };
    std::fs::write(&p, bytes).unwrap();
    p
}

/// Contract: one epoch, shuffled or not, serves every sample window exactly
/// once; a window never crosses the end of the file; targets are the inputs
/// shifted by one token; batch sizes add up to the sample count.
#[test]
fn loader_covers_each_window_once() {
    let mut r = TestRng::new(41);
    for k in 0..1500 {
        let n = r.range(1, 2000);
        // Token i holds i, so a window's offset is its first input.
        let tokens: Vec<u32> = (0..n as u32).collect();
        let width = if n < 65_536 && r.chance(1, 2) { TokenWidth::U16 } else { TokenWidth::U32 };
        let p = file_of(&tokens, width, &format!("t{}", k % 4));
        let d = TokenDataset::open(&p, width).unwrap();
        let seq = r.range(1, 100);
        let bsz = r.range(1, 9);
        let samples = n / (seq + 1);
        let mut seen = vec![0u32; samples];
        let cfg = DataLoaderConfig { batch_size: bsz, seq_len: seq, shuffle: r.chance(1, 2), seed: r.next_u64() };
        let mut total = 0;
        for b in DataLoader::new(&d, cfg) {
            assert_eq!((b.input_ids.len(), b.target_ids.len()), (b.batch_size * seq, b.batch_size * seq), "case {k}");
            for row in 0..b.batch_size {
                let inp = &b.input_ids[row * seq..(row + 1) * seq];
                let tgt = &b.target_ids[row * seq..(row + 1) * seq];
                let off = inp[0] as usize;
                assert_eq!(off % (seq + 1), 0, "case {k}: window at {off}");
                assert!(off + seq < n, "case {k}: window crosses the end");
                assert!(inp.iter().enumerate().all(|(j, &t)| t as usize == off + j) && tgt.iter().zip(inp).all(|(t, i)| *t == i + 1), "case {k}");
                seen[off / (seq + 1)] += 1;
            }
            total += b.batch_size;
        }
        assert!(seen.iter().all(|&c| c == 1) && total == samples, "case {k}: {seen:?}");
    }
}

/// Contract: degenerate sizes give an empty loader, not a panic.
#[test]
fn loader_degenerate_sizes() {
    let p = file_of(&[1, 2, 3], TokenWidth::U32, "small");
    let d = TokenDataset::open(&p, TokenWidth::U32).unwrap();
    for (bsz, seq) in [(0, 1), (0, 0), (4, 9), (1, 0)] {
        let r = catch_unwind(AssertUnwindSafe(|| {
            let cfg = DataLoaderConfig { batch_size: bsz, seq_len: seq, shuffle: true, seed: 1 };
            (d.num_batches(bsz, seq), DataLoader::new(&d, cfg).count())
        }));
        let (nb, count) = r.unwrap_or_else(|_| panic!("batch {bsz} seq {seq} panicked"));
        if bsz == 0 { assert_eq!((nb, count), (0, 0)); }
    }
    // A file whose size is not a whole number of tokens is refused.
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("iara-data-contracts-{}", std::process::id()));
    std::fs::write(dir.join("odd"), [0u8; 7]).unwrap();
    assert!(TokenDataset::open(dir.join("odd"), TokenWidth::U32).is_err());
}
