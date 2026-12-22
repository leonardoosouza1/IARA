//! FNV-1a hash for checkpoint verification.
//!
//! Provides 64-bit FNV-1a hashing over raw byte slices and f32 value arrays,
//! plus sidecar file management for checkpoint integrity verification.

use std::path::Path;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Compute 64-bit FNV-1a hash over raw bytes.
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Compute FNV-1a hash over f32 values via their little-endian bit patterns.
///
/// This matches the hash used in d1-loop for bit-identity checks across
/// checkpoint save/load cycles.
pub fn fnv1a_f32(values: &[f32]) -> u64 {
    let mut h = FNV_OFFSET;
    for x in values {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

/// Sidecar file path: `<checkpoint_path>.fnv1a`.
pub(crate) fn sidecar_path(checkpoint_path: &Path) -> std::path::PathBuf {
    let mut p = checkpoint_path.as_os_str().to_owned();
    p.push(".fnv1a");
    std::path::PathBuf::from(p)
}

/// Write a hash sidecar file alongside a checkpoint.
pub fn write_hash_sidecar(checkpoint_path: &Path, hash: u64) -> std::io::Result<()> {
    std::fs::write(sidecar_path(checkpoint_path), hash.to_le_bytes())
}

/// Read the stored hash from a sidecar file.
pub fn read_hash_sidecar(checkpoint_path: &Path) -> std::io::Result<u64> {
    let data = std::fs::read(sidecar_path(checkpoint_path))?;
    if data.len() != 8 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "hash sidecar must be exactly 8 bytes",
        ));
    }
    Ok(u64::from_le_bytes([
        data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
    ]))
}

/// Verify a checkpoint by comparing its stored FNV-1a hash against the computed
/// hash of the file contents.
///
/// Returns `true` if the hash matches. Returns `false` on mismatch or if the
/// checkpoint or sidecar file cannot be read.
pub fn verify_checkpoint(path: &Path) -> bool {
    let Ok(stored) = read_hash_sidecar(path) else {
        return false;
    };
    let Ok(data) = std::fs::read(path) else {
        return false;
    };
    fnv1a_64(&data) == stored
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_empty() {
        assert_eq!(fnv1a_64(b""), FNV_OFFSET);
    }

    #[test]
    fn fnv1a_deterministic() {
        let h = fnv1a_64(b"hello");
        assert_ne!(h, FNV_OFFSET);
        assert_eq!(h, fnv1a_64(b"hello"));
    }

    #[test]
    fn fnv1a_different_inputs() {
        assert_ne!(fnv1a_64(b"hello"), fnv1a_64(b"world"));
    }

    #[test]
    fn fnv1a_f32_deterministic() {
        let vals = vec![1.0_f32, -2.5, 0.0, f32::INFINITY];
        let h1 = fnv1a_f32(&vals);
        let h2 = fnv1a_f32(&vals);
        assert_eq!(h1, h2);
    }

    #[test]
    fn fnv1a_f32_different_values() {
        let a = vec![1.0_f32, 2.0];
        let b = vec![1.0_f32, 2.5];
        assert_ne!(fnv1a_f32(&a), fnv1a_f32(&b));
    }

    #[test]
    fn sidecar_roundtrip() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_hash_sidecar.bin");
        let hash = 0xDEAD_BEEF_CAFE_BABEu64;

        write_hash_sidecar(&path, hash).unwrap();
        let loaded = read_hash_sidecar(&path).unwrap();
        assert_eq!(loaded, hash);

        std::fs::remove_file(sidecar_path(&path)).ok();
    }

    #[test]
    fn verify_ok() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_verify_ok.bin");
        let data = b"checkpoint data here";
        std::fs::write(&path, data).unwrap();
        let hash = fnv1a_64(data);
        write_hash_sidecar(&path, hash).unwrap();

        assert!(verify_checkpoint(&path));

        std::fs::remove_file(&path).ok();
        std::fs::remove_file(sidecar_path(&path)).ok();
    }

    #[test]
    fn verify_tampered() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_verify_tampered.bin");
        std::fs::write(&path, b"original").unwrap();
        write_hash_sidecar(&path, fnv1a_64(b"original")).unwrap();

        // Tamper with the file
        std::fs::write(&path, b"modified").unwrap();
        assert!(!verify_checkpoint(&path));

        std::fs::remove_file(&path).ok();
        std::fs::remove_file(sidecar_path(&path)).ok();
    }

    #[test]
    fn verify_missing_sidecar() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_verify_no_sidecar.bin");
        std::fs::write(&path, b"data").unwrap();
        assert!(!verify_checkpoint(&path));
        std::fs::remove_file(&path).ok();
    }
}
