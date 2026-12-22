//! Optimizer state I/O.
//!
//! Binary format (`IARAOPT1`):
//!
//! ```text
//! "IARAOPT1" (8 bytes magic)
//! num_params: u64 LE
//! For each param:
//!   name_len:     u32 LE
//!   name:         [u8; name_len] (UTF-8)
//!   step:         u64 LE
//!   num_elements: u64 LE
//!   m:            [f32; num_elements] LE  (first moment)
//!   v:            [f32; num_elements] LE  (second moment)
//! ```

use crate::{CkptError, CkptResult};
use std::io::Write;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"IARAOPT1";

/// Per-parameter optimizer state (Adam first and second moments).
#[derive(Debug, Clone)]
pub struct OptimizerParam {
    /// Parameter name (e.g. `"model.layers.0.weight"`).
    pub name: String,
    /// Training step this state corresponds to.
    pub step: u64,
    /// First moment (mean of gradients).
    pub m: Vec<f32>,
    /// Second moment (mean of squared gradients).
    pub v: Vec<f32>,
}

/// Save optimizer state to a binary file.
///
/// Uses atomic write (temp file + rename).
pub fn save_optimizer_state(path: &Path, params: &[OptimizerParam]) -> CkptResult<()> {
    let mut buf = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&(params.len() as u64).to_le_bytes());

    for p in params {
        if p.m.len() != p.v.len() {
            return Err(CkptError::InvalidFormat(format!(
                "m and v have different lengths ({} vs {}) for param '{}'",
                p.m.len(),
                p.v.len(),
                p.name
            )));
        }

        let name_bytes = p.name.as_bytes();
        iara_contract::ensure!(
            u32::try_from(name_bytes.len()).is_ok(),
            CkptError::InvalidFormat(format!("param name of {} bytes does not fit the format", name_bytes.len()))
        );
        buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(&p.step.to_le_bytes());
        buf.extend_from_slice(&(p.m.len() as u64).to_le_bytes());
        for x in &p.m {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in &p.v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    // Atomic write.
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let mut file = std::fs::File::create(&tmp)?;
    file.write_all(&buf)?;
    file.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Load optimizer state from a binary file.
pub fn load_optimizer_state(path: &Path) -> CkptResult<Vec<OptimizerParam>> {
    let data = std::fs::read(path)?;
    let mut pos = 0usize;

    // Magic.
    let magic = read_chunk(&data, &mut pos, 8)?;
    if magic != MAGIC {
        return Err(CkptError::InvalidFormat(format!(
            "expected magic {:?}, got {:?}",
            MAGIC, magic
        )));
    }

    // Number of params.
    let np_bytes = read_chunk(&data, &mut pos, 8)?;
    let num_params = u64::from_le_bytes(np_bytes.try_into().unwrap()) as usize;

    // Contract: never allocate from a count the file has not backed with bytes.
    // Each parameter takes at least 4 + 8 + 8 bytes.
    iara_contract::ensure!(
        num_params <= (data.len() - pos) / 20,
        CkptError::InvalidFormat(format!("{num_params} parameters cannot fit in {} bytes", data.len()))
    );
    let mut params = Vec::with_capacity(num_params);
    for _ in 0..num_params {
        // Name.
        let nl_bytes = read_chunk(&data, &mut pos, 4)?;
        let name_len = u32::from_le_bytes(nl_bytes.try_into().unwrap()) as usize;
        let name_bytes = read_chunk(&data, &mut pos, name_len)?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|e| CkptError::InvalidFormat(format!("invalid param name UTF-8: {e}")))?
            .to_string();

        // Step.
        let step_bytes = read_chunk(&data, &mut pos, 8)?;
        let step = u64::from_le_bytes(step_bytes.try_into().unwrap());

        // Num elements.
        let ne_bytes = read_chunk(&data, &mut pos, 8)?;
        let num_elements = u64::from_le_bytes(ne_bytes.try_into().unwrap()) as usize;

        // First moment (m).
        let byte_len = num_elements.checked_mul(4).ok_or_else(|| {
            CkptError::InvalidFormat(format!(
                "overflow computing byte length for param '{name}' ({num_elements} elements)"
            ))
        })?;
        let m_bytes = read_chunk(&data, &mut pos, byte_len)?;
        let m: Vec<f32> = m_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // Second moment (v).
        let v_bytes = read_chunk(&data, &mut pos, byte_len)?;
        let v: Vec<f32> = v_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        params.push(OptimizerParam { name, step, m, v });
    }

    // Contract: the whole file was read (bytes written == bytes read back).
    iara_contract::ensure!(
        pos == data.len(),
        CkptError::InvalidFormat(format!("{} bytes after the last parameter", data.len() - pos))
    );
    Ok(params)
}

/// Read `n` bytes from `data` at `*pos`, advancing `*pos`.
fn read_chunk<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> CkptResult<&'a [u8]> {
    // `n` may be any value read from the file: compare without adding.
    if n > data.len() - *pos {
        return Err(CkptError::InvalidFormat(format!(
            "unexpected end of optimizer file at byte {} (need {} more, have {})",
            *pos,
            n,
            data.len() - *pos,
        )));
    }
    let slice = &data[*pos..*pos + n];
    *pos += n;
    Ok(slice)
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_load_roundtrip() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_opt_state.bin");

        let params = vec![
            OptimizerParam {
                name: "layer.0.weight".into(),
                step: 100,
                m: vec![0.1, 0.2, 0.3],
                v: vec![0.01, 0.02, 0.03],
            },
            OptimizerParam {
                name: "layer.1.bias".into(),
                step: 100,
                m: vec![-0.5, 0.5],
                v: vec![0.1, 0.2],
            },
        ];

        save_optimizer_state(&path, &params).unwrap();
        let loaded = load_optimizer_state(&path).unwrap();

        assert_eq!(loaded.len(), 2);

        assert_eq!(loaded[0].name, "layer.0.weight");
        assert_eq!(loaded[0].step, 100);
        assert_eq!(loaded[0].m, vec![0.1, 0.2, 0.3]);
        assert_eq!(loaded[0].v, vec![0.01, 0.02, 0.03]);

        assert_eq!(loaded[1].name, "layer.1.bias");
        assert_eq!(loaded[1].step, 100);
        assert_eq!(loaded[1].m, vec![-0.5, 0.5]);
        assert_eq!(loaded[1].v, vec![0.1, 0.2]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn save_load_empty() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_opt_empty.bin");

        save_optimizer_state(&path, &[]).unwrap();
        let loaded = load_optimizer_state(&path).unwrap();
        assert!(loaded.is_empty());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn save_load_large_step() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_opt_large_step.bin");

        let params = vec![OptimizerParam {
            name: "w".into(),
            step: u64::MAX,
            m: vec![1.0],
            v: vec![2.0],
        }];

        save_optimizer_state(&path, &params).unwrap();
        let loaded = load_optimizer_state(&path).unwrap();
        assert_eq!(loaded[0].step, u64::MAX);
        assert_eq!(loaded[0].m, vec![1.0]);
        assert_eq!(loaded[0].v, vec![2.0]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn bad_magic() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_opt_badmagic.bin");
        let mut data = Vec::new();
        data.extend_from_slice(b"NOTMAGIC");
        data.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&path, &data).unwrap();

        let result = load_optimizer_state(&path);
        assert!(result.is_err());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn truncated_file() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_opt_truncated.bin");
        // Magic only, no param count.
        std::fs::write(&path, MAGIC).unwrap();

        let result = load_optimizer_state(&path);
        assert!(result.is_err());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn hash_integration() {
        // Verify that optimizer state files can be hashed and verified.
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_opt_hash.bin");

        let params = vec![OptimizerParam {
            name: "w".into(),
            step: 42,
            m: vec![1.0, 2.0, 3.0],
            v: vec![0.1, 0.2, 0.3],
        }];

        save_optimizer_state(&path, &params).unwrap();

        // Compute and store hash.
        let data = std::fs::read(&path).unwrap();
        let hash = crate::hash::fnv1a_64(&data);
        crate::hash::write_hash_sidecar(&path, hash).unwrap();
        assert!(crate::hash::verify_checkpoint(&path));

        std::fs::remove_file(&path).ok();
        std::fs::remove_file(crate::hash::sidecar_path(&path)).ok();
    }
}
