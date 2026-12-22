//! Contracts of the BRASA host code (docs/CONTRACTS.md, iara-brasa): config
//! JSON, byte windows, surprise table file, GEMM plan text. CPU only.

use std::panic::{catch_unwind, AssertUnwindSafe};

use iara_brasa::config::{ArchConfig, Copier, Cut, Hippo};
use iara_brasa::gemm_plan::GemmPlan;
use iara_brasa::surprise::SurpriseTable;
use iara_brasa::{BrasaConfig, ByteDataset, ByteLoader};
use iara_contract::TestRng;

fn no_panic<T>(what: &str, k: usize, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(e) => {
            let msg = e.downcast_ref::<String>().cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            panic!("{what}: case {k} panicked: {msg}");
        }
    }
}

// ── config ──────────────────────────────────────────────────────────────

/// A random configuration that `from_json` may return (fields JSON cannot
/// name keep their `tiny` values).
fn random_config(r: &mut TestRng) -> BrasaConfig {
    const PATH: [&str; 9] = ["/a", "b", ",", "}", "]", " ", "n_layers", "hippocampus", ":"];
    let mut c = BrasaConfig::tiny();
    c.n_kv_heads = 1 << r.below(3);
    c.n_heads = c.n_kv_heads << r.below(3);
    c.d_model = c.n_heads * 2 * r.range(1, 40);
    c.n_layers = r.range(1, 20);
    c.d_ff = r.range(1, 5000);
    c.max_seq_len = r.range(1, 70_000);
    c.byte_embed_dim = r.range(1, 300);
    c.norm_eps = [1e-6, 1e-5, 0.1, 3.0e-7][r.below(4)];
    let mut a = ArchConfig {
        copier: [Copier::Off, Copier::On, Copier::Shuffled, Copier::Bank, Copier::BankShifted, Copier::BankMix][r.below(6)],
        ..Default::default()
    };
    if a.copier.is_residual() { a.bank_alpha_milli = r.range(0, 10_001) as u32; }
    if a.copier == Copier::BankShifted { a.bank_lag = r.range(1, 1 << 20); }
    if r.chance(1, 2) {
        a.liquid_parallel = r.next_u64() & ((1u64 << c.n_layers) - 1);
        c.liquid_tau = (8, 2048);
    }
    c.liquid_channels = if r.chance(1, 2) { 0 } else { r.range(1, 900) };
    if r.chance(1, 2) { c.liquid_tau = (r.range(0, 100), r.range(100, 5000)); }
    if r.chance(1, 2) && c.n_layers >= 4 {
        a.coarse = r.range(1, 2);
        a.in_blocks = r.range(1, 2);
        a.out_blocks = r.range(1, 2);
        a.phrase_blocks = if a.coarse == 2 { 1 } else { 0 };
        a.byte_window = 64 * r.below(20);
        a.no_positions = r.chance(1, 2);
        c.max_seq_len = c.max_seq_len.min(60_000);
        if a.in_blocks + a.out_blocks + a.phrase_blocks + a.coarse > c.n_layers { a.coarse = 0; }
    }
    if a.coarse == 0 { (a.in_blocks, a.out_blocks, a.phrase_blocks, a.byte_window) = (0, 0, 0, 0); }
    else { a.no_positions = r.chance(3, 4); }
    if a.coarse == 0 && r.chance(1, 2) { a.no_positions = true; }
    a.cut = [Cut::Fixed, Cut::Adaptive, Cut::Random][r.below(3)];
    if a.cut != Cut::Fixed || r.chance(1, 3) {
        c.surprise_table = (0..r.range(1, 6)).map(|_| PATH[r.below(PATH.len())]).collect();
    }
    a.hippo = [Hippo::Off, Hippo::Stress, Hippo::Random][r.below(3)];
    if a.hippo != Hippo::Off { a.hippo_entries = r.range(1, 1 << 20); }
    a.hippo_stress = r.range(0, 4_000_000) as i32 - 2_000_000;
    c.arch = a;
    c
}

/// Contract: `from_json(c.to_json()) == c` for every configuration that
/// `from_json` accepts, and `to_json` is a fixed point of the round trip.
#[test]
fn config_round_trips_through_json() {
    let mut r = TestRng::new(31);
    let mut accepted = 0;
    for k in 0..20_000 {
        let c = random_config(&mut r);
        let json = c.to_json();
        let back = no_panic("from_json", k, || BrasaConfig::from_json(&json));
        // The generator may draw a shape `check` refuses; those are skipped.
        if c.arch.check(c.n_layers, c.max_seq_len).is_err() { continue; }
        let back = back.unwrap_or_else(|e| panic!("case {k}: {e}\n{json}"));
        assert_eq!(back, c, "case {k}: {json}");
        assert_eq!(back.to_json(), json, "case {k}");
        accepted += 1;
    }
    assert!(accepted > 10_000, "{accepted}");
}

/// Contract: any text gives a configuration or an error, never a panic; and a
/// configuration it gives has non-zero sizes and divisible heads.
#[test]
fn config_hostile_json() {
    let mut r = TestRng::new(32);
    const TOKENS: [&str; 22] = ["{", "}", "\"", ":", ",", "[", "]", "d_model", "n_heads", "n_kv_heads", "liquid_parallel", "all",
        "scales", "-1", "0", "18446744073709551616", "1e40", "nan", "inf", "\"positions\"", "  ", "\"hippocampus_stress\""];
    for k in 0..20_000 {
        let json: String = if r.chance(1, 2) {
            let mut j = random_config(&mut r).to_json().into_bytes();
            for _ in 0..r.range(1, 3) { r.damage(&mut j); }
            String::from_utf8_lossy(&j).into_owned()
        } else {
            (0..r.range(0, 30)).map(|_| TOKENS[r.below(TOKENS.len())]).collect()
        };
        no_panic("hostile json", k, || {
            if let Ok(c) = BrasaConfig::from_json(&json) {
                assert!(c.d_model > 0 && c.n_heads > 0 && c.n_kv_heads > 0 && c.d_model % c.n_heads == 0 && c.n_heads % c.n_kv_heads == 0);
                assert!(c.norm_eps.is_finite() && c.norm_eps > 0.0, "{json}");
            }
        });
    }
}

#[test]
fn config_refuses_what_would_be_silently_ignored() {
    for bad in [r#"{"copier":"on","copier":"off"}"#, r#"{"norm_eps":-1}"#, r#"{"norm_eps":"nan"}"#, r#"{"norm_eps":0}"#,
        r#"{"liquid_parallel":"all","tau_min":900,"tau_max":10}"#, r#"{"hippocampus":"stress","hippocampus_stress":1e30}"#,
        r#"{"copier":"on","bank_alpha":0.5}"#, r#"{"copier":"bank","bank_alpha":11}"#] {
        assert!(BrasaConfig::from_json(bad).is_err(), "{bad}");
    }
    let c = BrasaConfig::from_json(r#"{"boundaries":"adaptive","surprise_table":"/a,b}/t.bin"}"#).unwrap();
    assert_eq!(c.surprise_table, "/a,b}/t.bin");
}

// ── byte windows ────────────────────────────────────────────────────────

/// Contract of the data loader: in one epoch every window lies inside the
/// file (never crosses its end), windows are `seq_len + 1` consecutive bytes
/// with the target one byte ahead of the input, and each sample offset is
/// served exactly once.
#[test]
fn byte_windows_cover_each_offset_once() {
    let mut r = TestRng::new(33);
    for k in 0..3000 {
        let len = r.range(1, 3000);
        let bytes = r.bytes(len);
        let d = ByteDataset::from_bytes(bytes.clone());
        let seq = r.range(1, 300);
        let bsz = r.range(1, 9);
        let n = d.num_samples(seq);
        assert_eq!(n, len / (seq + 1), "case {k}");
        // The loader is not shuffled: row s of the epoch must be sample s,
        // the bytes at s * (seq + 1). Both ways of reading are checked.
        let mut a = ByteLoader::new(&d, bsz, seq);
        let mut rows = 0;
        while let Some(b) = a.next_batch() {
            for row in 0..b.batch_size {
                let off = rows * (seq + 1);
                assert!(off + seq < len, "case {k}: window crosses the end");
                assert_eq!(&b.input[row * seq..(row + 1) * seq], &bytes[off..off + seq], "case {k}: input of sample {rows}");
                assert_eq!(&b.target[row * seq..(row + 1) * seq], &bytes[off + 1..off + seq + 1], "case {k}: target of sample {rows}");
                rows += 1;
            }
        }
        let it: usize = ByteLoader::new(&d, bsz, seq).map(|b| b.batch_size).sum();
        assert_eq!((rows, it), (n, n), "case {k}");
    }
}

#[test]
fn byte_windows_degenerate_sizes() {
    let d = ByteDataset::from_bytes(vec![1, 2, 3]);
    assert_eq!(d.num_batches(0, 1), 0);
    assert_eq!(d.num_samples(5), 0);
    assert_eq!(ByteLoader::new(&d, 0, 1).count(), 0);
    assert_eq!(ByteLoader::new(&d, 4, 9).count(), 0);
}

// ── surprise table ──────────────────────────────────────────────────────

/// Contract: a table file reads back as written; a damaged one is refused or
/// read without a panic; and no accepted table can make a lookup loop
/// forever.
#[test]
fn surprise_table_file() {
    let mut r = TestRng::new(34);
    let text: Vec<u8> = (0..40_000).map(|_| b"abcd efg "[r.below(9)]).collect();
    let s = SurpriseTable::build(&text, 512);
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("iara-brasa-contracts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("t.bin");
    s.save(&p).unwrap();
    let good = std::fs::read(&p).unwrap();
    let probe = &text[..2000];
    let want: Vec<u16> = (0..probe.len()).map(|t| s.after(probe, t)).collect();
    let l = SurpriseTable::load(&p).unwrap();
    assert_eq!((0..probe.len()).map(|t| l.after(probe, t)).collect::<Vec<_>>(), want);
    for k in 0..3000 {
        let mut img = good.clone();
        for _ in 0..r.range(1, 3) { r.damage(&mut img); }
        std::fs::write(&p, &img).unwrap();
        no_panic("surprise load", k, || {
            if let Ok(t) = SurpriseTable::load(&p) {
                for i in 0..200 { t.after(probe, i); }
            }
        });
    }
    std::fs::remove_dir_all(&dir).ok();
}

// ── GEMM plan ───────────────────────────────────────────────────────────

/// Contract: `parse(to_text(p))` gives the same plan, and any text is parsed
/// or refused without a panic.
#[test]
fn gemm_plan_text() {
    let mut r = TestRng::new(35);
    let built = GemmPlan::built_in();
    assert_eq!(GemmPlan::parse(&built.to_text()).unwrap().to_text(), built.to_text());
    for k in 0..10_000 {
        let mut t = built.to_text().into_bytes();
        for _ in 0..r.range(1, 4) { r.damage(&mut t); }
        let t = String::from_utf8_lossy(&t).into_owned();
        no_panic("gemm plan", k, || {
            if let Ok(p) = GemmPlan::parse(&t) {
                assert_eq!(GemmPlan::parse(&p.to_text()).unwrap().to_text(), p.to_text());
            }
        });
    }
}
