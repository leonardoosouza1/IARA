//! Contracts of the checkpoint readers and writers (docs/CONTRACTS.md, iara-ckpt).
//!
//! Every reader gets thousands of damaged and hand-made hostile files. It must
//! return an error or a value that keeps its postconditions: never panic and
//! never allocate from a length it has not checked against the file (the
//! allocator below refuses any single request above `ALLOC_LIMIT`, which turns
//! such an allocation into an abort of this test binary).

use std::alloc::{GlobalAlloc, Layout, System};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use iara_ckpt::*;
use iara_contract::TestRng;

/// Largest single allocation a reader may make while these tests run.
const ALLOC_LIMIT: usize = 256 << 20;

struct Guard;
static LARGEST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Guard {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() > ALLOC_LIMIT {
            return std::ptr::null_mut();
        }
        LARGEST.fetch_max(l.size(), Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if n > ALLOC_LIMIT {
            return std::ptr::null_mut();
        }
        LARGEST.fetch_max(n, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GUARD: Guard = Guard;

/// A scratch file of this test (in the build folder), removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("iara-ckpt-contracts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir.join(tag))
    }
    fn write(&self, bytes: &[u8]) -> &std::path::Path {
        std::fs::write(&self.0, bytes).unwrap();
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
        std::fs::remove_file(self.0.with_extension("fnv1a")).ok();
        let mut side = self.0.as_os_str().to_owned();
        side.push(".fnv1a");
        std::fs::remove_file(PathBuf::from(side)).ok();
    }
}

/// Run `f` on case `k`; a panic fails the test with the case number and input size.
fn no_panic<T>(what: &str, k: usize, len: usize, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(e) => {
            let msg = e.downcast_ref::<String>().cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            panic!("{what}: case {k} ({len} bytes) panicked: {msg}");
        }
    }
}

fn random_name(r: &mut TestRng) -> String {
    const PARTS: [&str; 8] = ["layer", "w", "bias", "ç", "名", "a\"b", "x\\y", "tab\t"];
    let mut s = String::new();
    for _ in 0..r.range(1, 4) {
        s += PARTS[r.below(PARTS.len())];
        s.push('.');
        s += &r.below(100).to_string();
    }
    s
}

// ── safetensors ─────────────────────────────────────────────────────────

/// A random valid file: (image, tensors as (name, dtype, shape, bytes)).
fn random_safetensors(r: &mut TestRng, path: &std::path::Path) -> Vec<(String, SfDType, Vec<usize>, Vec<u8>)> {
    let mut w = CheckpointWriter::new(path);
    let mut out = Vec::new();
    let mut names = std::collections::HashSet::new();
    for _ in 0..r.range(0, 5) {
        let name = random_name(r);
        if !names.insert(name.clone()) { continue; }
        let dtype = [SfDType::F32, SfDType::BF16, SfDType::F16][r.below(3)];
        let shape: Vec<usize> = (0..r.range(0, 3)).map(|_| r.range(0, 5)).collect();
        let n: usize = shape.iter().product::<usize>() * dtype.element_size();
        let bytes = r.bytes(n);
        w.write_tensor(&name, &bytes, &shape, dtype);
        out.push((name, dtype, shape, bytes));
    }
    w.finish().unwrap();
    out
}

/// Postconditions of an opened file, checked on every tensor it claims.
fn safetensors_post(sf: &SafetensorsFile) {
    for name in sf.tensor_names() {
        let info = sf.tensor_info(&name).unwrap();
        let data = sf.tensor_data(&name).unwrap();
        assert_eq!(data.len(), info.byte_len(), "{name}: byte range");
        assert_eq!(info.byte_len(), info.num_elements() * info.dtype.element_size(), "{name}: bytes == elements x element size");
        assert!(info.data_start <= info.data_end);
    }
}

/// Contract: bytes written == bytes read back, for every tensor, including
/// names with quotes, backslashes, control and non-ASCII characters.
#[test]
fn safetensors_round_trip() {
    let mut r = TestRng::new(1);
    let s = Scratch::new("rt.safetensors");
    for k in 0..2000 {
        let want = random_safetensors(&mut r, &s.0);
        let sf = no_panic("safetensors open", k, 0, || SafetensorsFile::open(&s.0)).unwrap();
        assert_eq!(sf.len(), want.len(), "case {k}");
        for (name, dtype, shape, bytes) in &want {
            let info = sf.tensor_info(name).unwrap_or_else(|e| panic!("case {k}: {name:?}: {e}"));
            assert_eq!((info.dtype, &info.shape), (*dtype, shape), "case {k}: {name:?}");
            assert_eq!(sf.tensor_data(name).unwrap(), &bytes[..], "case {k}: {name:?}");
        }
        assert!(verify_checkpoint(&s.0), "case {k}: hash sidecar");
        safetensors_post(&sf);
    }
}

/// Contract: a damaged or hostile file gives an error or a file whose every
/// tensor keeps the postconditions; never a panic.
#[test]
fn safetensors_hostile() {
    let mut r = TestRng::new(2);
    let s = Scratch::new("bad.safetensors");
    for k in 0..5000 {
        random_safetensors(&mut r, &s.0);
        let mut img = std::fs::read(&s.0).unwrap();
        for _ in 0..r.range(1, 3) { r.damage(&mut img); }
        s.write(&img);
        no_panic("safetensors hostile", k, img.len(), || {
            if let Ok(sf) = SafetensorsFile::open(&s.0) { safetensors_post(&sf); }
        });
    }
}

fn safetensors_image(header: &str, data: &[u8]) -> Vec<u8> {
    let mut v = (header.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(header.as_bytes());
    v.extend_from_slice(data);
    v
}

/// Hand-made hostile headers: each must be refused, without a panic.
#[test]
fn safetensors_crafted() {
    let s = Scratch::new("crafted.safetensors");
    let mut cases: Vec<Vec<u8>> = vec![
        u64::MAX.to_le_bytes().to_vec(),
        [u64::MAX - 7, 0].iter().flat_map(|x| x.to_le_bytes()).collect(),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,-1]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[-8,0]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[4294967296,4294967296,16],"data_offsets":[0,8]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,18446744073709551615]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2.5],"data_offsets":[0,8]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8,16]}}"#, &[0; 16]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0.5,8]}}"#, &[0; 8]),
        safetensors_image(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,1e300]}}"#, &[0; 8]),
    ];
    // Nesting 200,000 deep: a recursive parser must not overflow the stack.
    let deep = format!(r#"{{"a":{}{}}}"#, "[".repeat(200_000), "]".repeat(200_000));
    cases.push(safetensors_image(&deep, &[]));
    for (k, img) in cases.iter().enumerate() {
        s.write(img);
        let res = no_panic("safetensors crafted", k, img.len(), || SafetensorsFile::open(&s.0).map(|_| ()));
        assert!(res.is_err(), "crafted case {k} was accepted");
    }
}

/// Contract: a writer refuses a tensor whose bytes do not match its shape and
/// type, and two tensors under one name (the reader would keep only one).
#[test]
fn writer_refuses_what_cannot_round_trip() {
    let s = Scratch::new("refuse.safetensors");
    let mut w = CheckpointWriter::new(&s.0);
    w.write_tensor("a", &[0; 8], &[2], SfDType::F32);
    w.write_tensor("a", &[0; 4], &[1], SfDType::F32);
    assert!(w.finish().is_err(), "duplicate name accepted");
    let mut w = CheckpointWriter::new(&s.0);
    w.write_tensor("a", &[0; 12], &[2], SfDType::F32);
    assert!(w.finish().is_err(), "12 bytes accepted for 2 floats");
}

// ── optimizer state ─────────────────────────────────────────────────────

fn random_moments(r: &mut TestRng) -> Vec<OptimizerParam> {
    (0..r.range(0, 4)).map(|_| {
        let n = r.range(0, 9);
        let f = |r: &mut TestRng| (0..n).map(|_| f32::from_bits(r.next_u64() as u32)).collect::<Vec<f32>>();
        OptimizerParam { name: random_name(r), step: r.next_u64(), m: f(r), v: f(r) }
    }).collect()
}

/// Contract: bytes written == bytes read back (bit patterns, NaN included).
#[test]
fn optimizer_state_round_trip() {
    let mut r = TestRng::new(3);
    let s = Scratch::new("opt.bin");
    for k in 0..2000 {
        let want = random_moments(&mut r);
        save_optimizer_state(&s.0, &want).unwrap();
        let got = load_optimizer_state(&s.0).unwrap();
        assert_eq!(got.len(), want.len(), "case {k}");
        for (a, b) in got.iter().zip(&want) {
            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
            assert!(a.name == b.name && a.step == b.step && bits(&a.m) == bits(&b.m) && bits(&a.v) == bits(&b.v), "case {k}");
        }
    }
}

#[test]
fn optimizer_state_hostile() {
    let mut r = TestRng::new(4);
    let s = Scratch::new("optbad.bin");
    for k in 0..5000 {
        save_optimizer_state(&s.0, &random_moments(&mut r)).unwrap();
        let mut img = std::fs::read(&s.0).unwrap();
        for _ in 0..r.range(1, 3) { r.damage(&mut img); }
        s.write(&img);
        no_panic("optimizer hostile", k, img.len(), || {
            if let Ok(p) = load_optimizer_state(&s.0) {
                assert!(p.iter().all(|x| x.m.len() == x.v.len()));
            }
        });
    }
    // Hostile counts: 2^64-1 parameters, 2^62 elements.
    let mut img = b"IARAOPT1".to_vec();
    img.extend(u64::MAX.to_le_bytes());
    s.write(&img);
    assert!(no_panic("optimizer count", 0, img.len(), || load_optimizer_state(&s.0)).is_err());
    let mut img = b"IARAOPT1".to_vec();
    img.extend(1u64.to_le_bytes());
    img.extend(1u32.to_le_bytes());
    img.push(b'a');
    img.extend(0u64.to_le_bytes());
    img.extend((1u64 << 62).to_le_bytes());
    s.write(&img);
    assert!(no_panic("optimizer elements", 1, img.len(), || load_optimizer_state(&s.0)).is_err());
    // Trailing bytes after the last parameter: the file is not what was written.
    save_optimizer_state(&s.0, &[]).unwrap();
    let mut img = std::fs::read(&s.0).unwrap();
    img.extend([0u8; 4]);
    s.write(&img);
    assert!(load_optimizer_state(&s.0).is_err(), "trailing bytes accepted");
}

// ── GGUF ────────────────────────────────────────────────────────────────

const MAGIC: u32 = 0x4655_4747;

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// A valid GGUF v3 image: metadata (one u32, one string, one array) and tensors
/// of the given (name, ggml type id, shape, data length).
fn gguf_image(r: &mut TestRng, alignment: Option<u32>) -> Vec<u8> {
    // (type id, block, bytes per block)
    const TYPES: [(u32, usize, usize); 7] = [(0, 1, 4), (1, 1, 2), (30, 1, 2), (2, 32, 18), (8, 32, 34), (12, 256, 144), (14, 256, 210)];
    let mut b = Vec::new();
    b.extend(MAGIC.to_le_bytes());
    b.extend(3u32.to_le_bytes());
    let nt = r.range(0, 3);
    let mut meta: Vec<Vec<u8>> = Vec::new();
    let mut kv = Vec::new();
    put_str(&mut kv, "general.architecture");
    kv.extend(8u32.to_le_bytes());
    put_str(&mut kv, "llama");
    meta.push(kv);
    let mut kv = Vec::new();
    put_str(&mut kv, "list");
    kv.extend(9u32.to_le_bytes());
    kv.extend(4u32.to_le_bytes());
    kv.extend(3u64.to_le_bytes());
    for x in [1u32, 2, 3] { kv.extend(x.to_le_bytes()); }
    meta.push(kv);
    if let Some(a) = alignment {
        let mut kv = Vec::new();
        put_str(&mut kv, "general.alignment");
        kv.extend(4u32.to_le_bytes());
        kv.extend(a.to_le_bytes());
        meta.push(kv);
    }
    b.extend((nt as u64).to_le_bytes());
    b.extend((meta.len() as u64).to_le_bytes());
    for kv in &meta { b.extend(kv); }
    let mut data = Vec::new();
    for t in 0..nt {
        let (id, block, bytes) = TYPES[r.below(TYPES.len())];
        let blocks = r.range(1, 3);
        let shape = [(block * blocks) as u64];
        put_str(&mut b, &format!("blk.{t}.attn_q.weight"));
        b.extend(1u32.to_le_bytes());
        for d in shape { b.extend(d.to_le_bytes()); }
        b.extend(id.to_le_bytes());
        b.extend((data.len() as u64).to_le_bytes());
        data.extend(r.bytes(blocks * bytes));
        // Tensor offsets are multiples of the declared alignment (GGUF default 32).
        let align = alignment.unwrap_or(32).max(1) as usize;
        while data.len() % align != 0 { data.push(0); }
    }
    let align = alignment.unwrap_or(32).max(1) as usize;
    while b.len() % align != 0 { b.push(0); }
    b.extend(data);
    b
}

/// Postconditions of an opened GGUF: every tensor's bytes lie in the file and
/// have the length its type and shape say; dequantizing gives that many floats.
fn gguf_post(g: &GgufFile) {
    for (name, info) in &g.tensors {
        if let Ok(raw) = g.tensor_data(name) {
            assert_eq!(raw.len(), info.byte_size(), "{name}");
            if let Ok(v) = dequantize_to_f32(raw, info.ggml_type, info.num_elements()) {
                assert_eq!(v.len(), info.num_elements(), "{name}");
            }
        }
    }
}

#[test]
fn gguf_valid_files_open() {
    let mut r = TestRng::new(5);
    let s = Scratch::new("ok.gguf");
    for k in 0..1000 {
        let align = if r.chance(1, 2) { Some(64) } else { None };
        let img = gguf_image(&mut r, align);
        s.write(&img);
        let g = no_panic("gguf valid", k, img.len(), || GgufFile::open(&s.0)).unwrap_or_else(|e| panic!("case {k}: {e}"));
        for name in g.tensor_names() { assert!(g.tensor_data(&name).is_ok(), "case {k}: {name}"); }
        gguf_post(&g);
    }
}

#[test]
fn gguf_hostile() {
    let mut r = TestRng::new(6);
    let s = Scratch::new("bad.gguf");
    for k in 0..5000 {
        let align = if r.chance(1, 3) { Some(r.below(3) as u32 * 32) } else { None };
        let mut img = gguf_image(&mut r, align);
        for _ in 0..r.range(0, 3) { r.damage(&mut img); }
        s.write(&img);
        no_panic("gguf hostile", k, img.len(), || {
            if let Ok(g) = GgufFile::open(&s.0) { gguf_post(&g); }
        });
    }
}

#[test]
fn gguf_crafted() {
    let s = Scratch::new("crafted.gguf");
    let head = |nt: u64, nkv: u64| {
        let mut b = MAGIC.to_le_bytes().to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(nt.to_le_bytes());
        b.extend(nkv.to_le_bytes());
        b
    };
    let mut cases = Vec::new();
    // Wrong magic, wrong version.
    cases.push([0x46554746u32, 3].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    cases.push([MAGIC, 99].iter().flat_map(|x| x.to_le_bytes()).collect());
    // A tensor with 2^32-1 dimensions.
    let mut b = head(1, 0);
    put_str(&mut b, "t");
    b.extend(u32::MAX.to_le_bytes());
    cases.push(b);
    // Alignment 0.
    let mut b = head(0, 1);
    put_str(&mut b, "general.alignment");
    b.extend(4u32.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    cases.push(b);
    // Arrays of arrays of 10^7 entries each, with nothing behind them.
    let mut b = head(0, 1);
    put_str(&mut b, "a");
    b.extend(9u32.to_le_bytes());
    for _ in 0..8 {
        b.extend(9u32.to_le_bytes());
        b.extend(10_000_000u64.to_le_bytes());
    }
    cases.push(b);
    // A tensor whose element count overflows, and one whose byte size wraps to 0.
    for shape in [[u64::MAX, 2], [1 << 62, 1]] {
        let mut b = head(1, 0);
        put_str(&mut b, "blk.0.attn_q.weight");
        b.extend(2u32.to_le_bytes());
        for d in shape { b.extend(d.to_le_bytes()); }
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        while b.len() % 32 != 0 { b.push(0); }
        cases.push(b);
    }
    for (k, img) in cases.iter().enumerate() {
        s.write(img);
        no_panic("gguf crafted", k, img.len(), || {
            if let Ok(g) = GgufFile::open(&s.0) {
                gguf_post(&g);
                for name in g.tensor_names() {
                    assert!(g.tensor_data(&name).is_err(), "crafted case {k}: tensor {name} accepted");
                }
            }
            let _ = load_gguf(s.0.to_str().unwrap());
        });
    }
}

/// Contract: `dequantize_to_f32` returns exactly `n_elements` floats or an
/// error, for any data length and count (it is public and takes both apart).
#[test]
fn dequantize_lengths() {
    let mut r = TestRng::new(7);
    let types = [GgmlType::F32, GgmlType::F16, GgmlType::BF16, GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q6K];
    for k in 0..20_000 {
        let t = types[r.below(types.len())];
        let len = r.below(1200);
        let data = r.bytes(len);
        let n = match r.below(4) { 0 => r.below(600), 1 => r.below(4) * 256, 2 => r.below(40) * 32, _ => r.hostile_u64() as usize };
        no_panic("dequantize", k, data.len(), || {
            if let Ok(v) = dequantize_to_f32(&data, t, n) { assert_eq!(v.len(), n, "{t:?}"); }
        });
    }
    assert!(LARGEST.load(Ordering::Relaxed) <= ALLOC_LIMIT);
}
