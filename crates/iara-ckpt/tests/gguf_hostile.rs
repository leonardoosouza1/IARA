//! The GGUF header parser on hostile input: truncated, corrupted and crafted files.
//!
//! Every case must return `Ok` or `Err`, never panic or allocate without bound.
//! With `IARA_GGUF_DIR=<folder>` every `.gguf` file in it (for example llama.cpp's
//! vocabulary-only files) is parsed as well, and its header is fuzzed the same way.

use iara_ckpt::gguf::limits;
use iara_ckpt::{GgmlType, GgufBuilder, GgufValue, parse_header};

/// A small valid file: metadata of every kind and three tensors.
fn sample() -> Vec<u8> {
    let mut b = GgufBuilder::new();
    b.set("general.architecture", GgufValue::Str("qwen2".into()))
        .set("qwen2.block_count", GgufValue::U32(1))
        .set("qwen2.rope.freq_base", GgufValue::F32(1e6))
        .set("flag", GgufValue::Bool(true))
        .set("i64", GgufValue::I64(-5))
        .set(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![GgufValue::Str("a".into()), GgufValue::Str("bc".into())]),
        )
        .set("tokenizer.ggml.token_type", GgufValue::Array(vec![GgufValue::I32(1), GgufValue::I32(3)]));
    b.add_tensor("token_embd.weight", &[64, 2], GgmlType::Q8_0).unwrap();
    b.add_tensor("blk.0.attn_q.weight", &[256, 1], GgmlType::Q4K).unwrap();
    b.add_tensor("output_norm.weight", &[64], GgmlType::F32).unwrap();
    let mut out = Vec::new();
    b.write(&mut out, |i, w| w.write_all(&vec![0x11 * (i as u8 + 1); b.tensor_bytes(i)])).unwrap();
    out
}

/// Header bytes, data section excluded.
fn header_len(file: &[u8]) -> usize {
    parse_header(file).unwrap().data_offset
}

struct Xorshift(u64);
impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Truncations, single-byte rewrites and random multi-byte damage of `file`.
/// Returns (cases, accepted).
fn fuzz(file: &[u8], seed: u64, random_rounds: usize) -> (usize, usize) {
    let head = header_len(file).min(file.len());
    let (mut cases, mut accepted) = (0, 0);
    let mut run = |bytes: &[u8]| {
        cases += 1;
        if parse_header(bytes).is_ok() {
            accepted += 1;
        }
    };
    let mut rng = Xorshift(seed | 1);
    if head <= 4096 {
        for cut in 0..file.len().min(head + 64) {
            run(&file[..cut]);
        }
    } else {
        for _ in 0..64 {
            run(&file[..(rng.next() as usize) % file.len()]);
        }
    }
    let mut buf = file.to_vec();
    // Small headers: every byte; large ones (vocabularies): the first 32 bytes and a
    // sample of 32 positions.
    let positions: Vec<usize> = if head <= 4096 {
        (0..head).collect()
    } else {
        (0..32).chain((0..32).map(|_| (rng.next() as usize) % head)).collect()
    };
    for pos in positions {
        let orig = buf[pos];
        for v in [0x00, 0xFF, 0x80, 0x7F, orig.wrapping_add(1), orig.wrapping_sub(1), orig ^ 0x40] {
            buf[pos] = v;
            run(&buf);
        }
        buf[pos] = orig;
    }
    for _ in 0..random_rounds {
        let mut b = file.to_vec();
        for _ in 0..1 + rng.next() % 6 {
            let pos = (rng.next() as usize) % head.max(1);
            b[pos] = rng.next() as u8;
        }
        let cut = if rng.next().is_multiple_of(4) { (rng.next() as usize) % b.len() } else { b.len() };
        run(&b[..cut]);
    }
    (cases, accepted)
}

#[test]
fn sample_parses() {
    let f = sample();
    let h = parse_header(&f).unwrap();
    assert_eq!(h.version, 3);
    assert_eq!(h.tensors.len(), 3);
    assert_eq!(h.metadata["i64"].as_u64(), None, "negative integers are not unsigned");
    assert_eq!(h.metadata["qwen2.block_count"].as_u32(), Some(1));
}

#[test]
fn fuzzed_sample_never_panics() {
    let (cases, accepted) = fuzz(&sample(), 7, 20_000);
    println!("sample: {cases} damaged files, {accepted} still accepted");
    assert!(cases > 20_000);
}

#[test]
fn every_truncation_of_the_header_is_rejected() {
    let f = sample();
    for cut in 0..header_len(&f) {
        assert!(parse_header(&f[..cut]).is_err(), "prefix of {cut} bytes accepted");
    }
    // Tensor data cut short: rejected too.
    assert!(parse_header(&f[..f.len() - 1]).is_err());
}

/// Header with chosen counts and raw bytes after them.
fn raw(tensors: u64, kvs: u64, rest: &[u8]) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend(tensors.to_le_bytes());
    v.extend(kvs.to_le_bytes());
    v.extend_from_slice(rest);
    v
}

fn kv(key: &str, vtype: u32, payload: &[u8]) -> Vec<u8> {
    let mut v = (key.len() as u64).to_le_bytes().to_vec();
    v.extend(key.as_bytes());
    v.extend(vtype.to_le_bytes());
    v.extend_from_slice(payload);
    v
}

fn tensor(name: &str, shape: &[u64], ty: u32, offset: u64) -> Vec<u8> {
    let mut v = (name.len() as u64).to_le_bytes().to_vec();
    v.extend(name.as_bytes());
    v.extend((shape.len() as u32).to_le_bytes());
    for d in shape {
        v.extend(d.to_le_bytes());
    }
    v.extend(ty.to_le_bytes());
    v.extend(offset.to_le_bytes());
    v
}

fn err(bytes: &[u8]) -> String {
    match parse_header(bytes) {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn crafted_headers_are_rejected() {
    // Bad magic, versions.
    assert!(err(b"GGUX\x03\0\0\0").contains("magic"));
    let mut v1 = raw(0, 0, &[]);
    v1[4] = 1;
    assert!(err(&v1).contains("version"));
    // Counts far beyond the file.
    assert!(err(&raw(u64::MAX, 0, &[])).contains("tensor count"));
    assert!(err(&raw(0, u64::MAX, &[])).contains("metadata count"));
    assert!(err(&raw(1 << 19, 0, &[0; 64])).contains("tensor count"));
    // String length past the end / huge.
    let mut s = u64::MAX.to_le_bytes().to_vec();
    s.extend([0u8; 16]);
    assert!(err(&raw(0, 1, &s)).contains("string"));
    let mut s = (100u64).to_le_bytes().to_vec();
    s.extend(b"short, not 100");
    assert!(err(&raw(0, 1, &s)).contains("string"));
    // Invalid UTF-8 key.
    let mut s = 2u64.to_le_bytes().to_vec();
    s.extend([0xC3, 0x28]);
    s.extend(4u32.to_le_bytes());
    s.extend(0u32.to_le_bytes());
    assert!(err(&raw(0, 1, &s)).contains("UTF-8"));
    // Unknown value type, bad bool.
    assert!(err(&raw(0, 1, &kv("k", 13, &[0; 8]))).contains("value type"));
    assert!(err(&raw(0, 1, &kv("k", 7, &[2]))).contains("bool"));
    // Arrays: nested, unknown element type, count beyond the file or the limit.
    let mut p = 9u32.to_le_bytes().to_vec();
    p.extend(1u64.to_le_bytes());
    assert!(err(&raw(0, 1, &kv("k", 9, &p))).contains("nested"));
    let mut p = 77u32.to_le_bytes().to_vec();
    p.extend(1u64.to_le_bytes());
    assert!(err(&raw(0, 1, &kv("k", 9, &p))).contains("element type"));
    let mut p = 4u32.to_le_bytes().to_vec();
    p.extend((u64::MAX / 2).to_le_bytes());
    assert!(err(&raw(0, 1, &kv("k", 9, &p))).contains("does not fit"));
    let mut p = 0u32.to_le_bytes().to_vec();
    p.extend((limits::MAX_ARRAY_ITEMS + 1).to_le_bytes());
    let mut big = kv("k", 9, &p);
    big.resize(big.len() + limits::MAX_ARRAY_ITEMS as usize + 8, 0);
    assert!(err(&raw(0, 1, &big)).contains("does not fit"));
    // Duplicate key.
    let mut two = kv("k", 4, &[1, 0, 0, 0]);
    two.extend(kv("k", 4, &[2, 0, 0, 0]));
    assert!(err(&raw(0, 2, &two)).contains("duplicate"));
    // Alignment: zero, not a power of two, wrong type (ggml would abort on these).
    for (ty, payload) in [(4u32, 0u32.to_le_bytes().to_vec()), (4, 48u32.to_le_bytes().to_vec()), (10, 32u64.to_le_bytes().to_vec())] {
        assert!(err(&raw(0, 1, &kv("general.alignment", ty, &payload))).contains("alignment"));
    }
}

#[test]
fn crafted_tensor_entries_are_rejected() {
    let pad = vec![0u8; 4096];
    let one = |t: Vec<u8>| {
        let mut v = raw(1, 0, &t);
        v.extend(&pad);
        v
    };
    assert!(err(&one(tensor("t", &[1, 1, 1, 1, 1], 0, 0))).contains("dimensions"));
    assert!(err(&one(tensor("t", &[u32::MAX as u64, 1 << 33], 0, 0))).contains("overflow"));
    assert!(err(&one(tensor("t", &[1 << 62, 4], 0, 0))).contains("overflow"));
    assert!(err(&one(tensor("t", &[33], 8, 0))).contains("multiple"));
    assert!(err(&one(tensor("t", &[32], 4, 0))).contains("unknown ggml type"));
    assert!(err(&one(tensor("t", &[32], 0, 16))).contains("offset"));
    assert!(err(&one(tensor("t", &[32], 0, u64::MAX - 31))).to_lowercase().contains("overflow"));
    assert!(err(&one(tensor("t", &[4096], 0, 0))).contains("exceeds file size"));
    assert!(err(&one(tensor(&"n".repeat(300), &[32], 0, 0))).contains("too long"));
    let mut two = tensor("a", &[32], 0, 0);
    two.extend(tensor("a", &[32], 0, 128));
    let mut f = raw(2, 0, &two);
    f.extend(&pad);
    assert!(err(&f).contains("duplicate"));
    let mut two = tensor("a", &[32], 0, 0);
    two.extend(tensor("b", &[32], 0, 64));
    let mut f = raw(2, 0, &two);
    f.extend(&pad);
    assert!(err(&f).contains("overlap"));
    // Zero-sized tensors are fine, as in ggml.
    assert!(parse_header(&one(tensor("t", &[0, 5], 12, 0))).is_ok());
}

#[test]
fn metadata_budget_is_enforced() {
    // Arrays of 1-byte values cost 32 bytes of host memory each: a file of
    // 40 M bytes of u8 arrays would need 1.3 GB and is refused.
    let n = 1u64 << 24;
    let mut p = 0u32.to_le_bytes().to_vec();
    p.extend(n.to_le_bytes());
    let mut body = Vec::new();
    for k in 0..3 {
        body.extend(kv(&format!("k{k}"), 9, &p));
        body.resize(body.len() + n as usize, 0);
    }
    let e = err(&raw(0, 3, &body));
    assert!(e.contains("host memory"), "{e}");
}

#[test]
fn dequantization_rejects_partial_blocks() {
    for t in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q5K, GgmlType::Q4K, GgmlType::Q2K, GgmlType::F32] {
        let data = vec![0u8; 4096];
        let n = t.block_size() * 3;
        assert!(iara_ckpt::dequantize_to_f32(&data, t, n).is_ok(), "{t:?}");
        if t.block_size() > 1 {
            assert!(iara_ckpt::dequantize_to_f32(&data, t, n + 1).is_err(), "{t:?}");
        }
        assert!(iara_ckpt::dequantize_to_f32(&data[..t.type_size() * 3 - 1], t, n).is_err(), "{t:?}");
    }
}

#[test]
fn real_files_parse_and_survive_fuzzing() {
    let Ok(dir) = std::env::var("IARA_GGUF_DIR") else {
        eprintln!("IARA_GGUF_DIR not set: real files skipped");
        return;
    };
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .collect();
    files.sort();
    assert!(!files.is_empty());
    for p in files {
        let f = iara_ckpt::GgufFile::open(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let bytes = std::fs::read(&p).unwrap();
        // Keep the fuzz on the header and a little data: big files are cut.
        let head = header_len(&bytes);
        let (cases, acc) = if bytes.len() <= 16 << 20 { fuzz(&bytes, 11, 20) } else { (0, 0) };
        println!(
            "{}: {} tensors, {} keys, header {head} B, {cases} damaged copies ({acc} accepted)",
            p.file_name().unwrap().to_string_lossy(),
            f.len(),
            f.metadata.len()
        );
    }
}
