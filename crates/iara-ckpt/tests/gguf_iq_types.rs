//! A GGUF holding IQ* tensors opens (the quantised engine may still refuse to
//! run them, with an error naming the tensor). CPU only. The file is written
//! byte by byte, without `GgufBuilder`, so the test also runs on older readers.

use std::path::PathBuf;

use iara_ckpt::GgufFile;

/// (ggml id, elements per block, bytes per block) of every IQ type, from
/// `ggml-common.h`.
const IQ_TYPES: [(u32, u64, u64); 9] = [
    (16, 256, 66),  // IQ2_XXS
    (17, 256, 74),  // IQ2_XS
    (18, 256, 98),  // IQ3_XXS
    (19, 256, 50),  // IQ1_S
    (20, 32, 18),   // IQ4_NL
    (21, 256, 110), // IQ3_S
    (22, 256, 82),  // IQ2_S
    (23, 256, 136), // IQ4_XS
    (29, 256, 56),  // IQ1_M
];

fn gguf_with(type_id: u32, block: u64, block_bytes: u64) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend_from_slice(&3u32.to_le_bytes()); // version
    f.extend_from_slice(&2u64.to_le_bytes()); // tensors
    f.extend_from_slice(&0u64.to_le_bytes()); // metadata pairs
    let tensors = [("blk.0.ffn_up.weight", type_id, block, block_bytes), ("output_norm.weight", 0, 1, 4)];
    let mut offset = 0u64;
    let mut sizes = Vec::new();
    for (name, ty, blk, bytes) in tensors {
        let (cols, rows) = (blk.max(32), 2u64);
        f.extend_from_slice(&(name.len() as u64).to_le_bytes());
        f.extend_from_slice(name.as_bytes());
        f.extend_from_slice(&2u32.to_le_bytes());
        f.extend_from_slice(&cols.to_le_bytes());
        f.extend_from_slice(&rows.to_le_bytes());
        f.extend_from_slice(&ty.to_le_bytes());
        f.extend_from_slice(&offset.to_le_bytes());
        let size = cols / blk * bytes * rows;
        sizes.push(size);
        offset += size.next_multiple_of(32);
    }
    f.resize(f.len().next_multiple_of(32), 0);
    for size in sizes {
        let start = f.len();
        f.resize(start + size as usize, 0);
        f.resize(f.len().next_multiple_of(32), 0);
    }
    f
}

#[test]
fn gguf_with_iq_tensors_opens() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gguf-iq-types");
    std::fs::create_dir_all(&dir).unwrap();
    let mut refused = Vec::new();
    for (id, block, bytes) in IQ_TYPES {
        let path = dir.join(format!("iq-{id}.gguf"));
        std::fs::write(&path, gguf_with(id, block, bytes)).unwrap();
        match GgufFile::open(&path) {
            Ok(file) => assert_eq!(file.tensors.len(), 2, "type {id}"),
            Err(e) => refused.push(format!("type {id}: {e}")),
        }
        std::fs::remove_file(&path).ok();
    }
    assert!(refused.is_empty(), "GGUF files with IQ tensors did not open:\n{}", refused.join("\n"));
}
