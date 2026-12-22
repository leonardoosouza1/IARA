//! Checkpoint writer in safetensors format.
//!
//! Builds a standard safetensors file:
//! `[u64 LE header_len][JSON header][tensor data]`.
//!
//! Tensors are appended via [`CheckpointWriter::write_tensor`] and the file is
//! finalized with [`CheckpointWriter::finish`], which writes the safetensors
//! file atomically (via temp + rename) and an FNV-1a hash sidecar.

use crate::hash::{fnv1a_64, write_hash_sidecar};
use crate::safetensors::SfDType;
use crate::{CkptError, CkptResult};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Collected tensor entry pending serialization.
struct TensorEntry {
    name: String,
    data: Vec<u8>,
    shape: Vec<usize>,
    dtype: SfDType,
}

/// Builds and writes a safetensors checkpoint file.
///
/// # Example
///
/// ```ignore
/// let mut w = CheckpointWriter::new(Path::new("model.safetensors"));
/// w.write_tensor("layer.weight", &f32_bytes, &[768, 768], SfDType::F32);
/// w.finish()?;
/// ```
pub struct CheckpointWriter {
    path: PathBuf,
    tensors: Vec<TensorEntry>,
}

impl CheckpointWriter {
    /// Create a new checkpoint writer targeting the given path.
    ///
    /// Nothing is written to disk until [`finish`](Self::finish) is called.
    pub fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            tensors: Vec::new(),
        }
    }

    /// Append a tensor to the checkpoint.
    ///
    /// `data` is the raw byte representation of the tensor in little-endian
    /// format (F32: 4 bytes/elem, BF16/F16: 2 bytes/elem).
    pub fn write_tensor(
        &mut self,
        name: &str,
        data: &[u8],
        shape: &[usize],
        dtype: SfDType,
    ) {
        self.tensors.push(TensorEntry {
            name: name.to_string(),
            data: data.to_vec(),
            shape: shape.to_vec(),
            dtype,
        });
    }

    /// Finalize the checkpoint: write the safetensors file and hash sidecar.
    ///
    /// Uses atomic write (temp file + rename) so a crash never leaves a
    /// half-written checkpoint.
    pub fn finish(self) -> CkptResult<()> {
        // 0. Contract: what is written reads back as written. Each tensor holds
        // exactly the bytes of its shape and type, and each name appears once
        // (the reader keeps one entry per name).
        let mut seen = std::collections::HashSet::new();
        for t in &self.tensors {
            let want = t.shape.iter().try_fold(t.dtype.element_size(), |acc, &d| acc.checked_mul(d));
            iara_contract::ensure!(
                want == Some(t.data.len()),
                CkptError::InvalidFormat(format!(
                    "tensor '{}': {} bytes for shape {:?} of {}",
                    t.name, t.data.len(), t.shape, t.dtype.as_str()
                ))
            );
            iara_contract::ensure!(
                seen.insert(t.name.as_str()),
                CkptError::InvalidFormat(format!("tensor '{}' written twice", t.name))
            );
        }

        // 1. Compute cumulative data offsets (relative to data section start).
        let mut offset = 0usize;
        let mut entries: Vec<(&TensorEntry, usize, usize)> = Vec::new();
        for t in &self.tensors {
            let start = offset;
            let end = offset + t.data.len();
            entries.push((t, start, end));
            offset = end;
        }

        // 2. Build JSON header string (no serde needed).
        let header = build_header_json(&entries);
        let header_bytes = header.as_bytes();
        let header_len = header_bytes.len() as u64;

        // 3. Assemble the complete file in memory.
        let total_size = 8 + header_bytes.len() + offset;
        let mut buf = Vec::with_capacity(total_size);
        buf.extend_from_slice(&header_len.to_le_bytes());
        buf.extend_from_slice(header_bytes);
        for t in &self.tensors {
            buf.extend_from_slice(&t.data);
        }

        // 4. Atomic write: temp file, sync, rename.
        let tmp = PathBuf::from(format!("{}.tmp", self.path.display()));
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(&buf)?;
        file.sync_all()?;
        std::fs::rename(&tmp, &self.path)?;

        // 5. Write FNV-1a hash sidecar for verification.
        let hash = fnv1a_64(&buf);
        write_hash_sidecar(&self.path, hash)?;

        Ok(())
    }
}

// ── JSON serialization ─────────────────────────────────────────────────────

/// Build the safetensors JSON header string from collected tensor entries.
fn build_header_json(entries: &[(&TensorEntry, usize, usize)]) -> String {
    let mut json = String::from("{");
    for (i, (tensor, start, end)) in entries.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push('"');
        escape_json_into(&tensor.name, &mut json);
        json.push_str("\":{\"dtype\":\"");
        json.push_str(tensor.dtype.as_str());
        json.push_str("\",\"shape\":[");
        for (j, dim) in tensor.shape.iter().enumerate() {
            if j > 0 {
                json.push(',');
            }
            json.push_str(&dim.to_string());
        }
        json.push_str("],\"data_offsets\":[");
        json.push_str(&start.to_string());
        json.push(',');
        json.push_str(&end.to_string());
        json.push_str("]}");
    }
    json.push('}');
    json
}

/// Escape a string for safe embedding in a JSON string value.
fn escape_json_into(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                // \u00XX for other control characters.
                let _ = std::fmt::Write::write_fmt(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::SafetensorsFile;

    #[test]
    fn write_read_f32_roundtrip() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_writer_f32.safetensors");

        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut w = CheckpointWriter::new(&path);
        w.write_tensor("layer.weight", &bytes, &[2, 2], SfDType::F32);
        w.finish().unwrap();

        // Read back with the safetensors reader.
        let sf = SafetensorsFile::open(&path).unwrap();
        let info = sf.tensor_info("layer.weight").unwrap();
        assert_eq!(info.dtype, SfDType::F32);
        assert_eq!(info.shape, vec![2, 2]);

        let raw = sf.tensor_data("layer.weight").unwrap();
        let loaded: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(loaded, data);

        // Verify hash sidecar.
        assert!(crate::hash::verify_checkpoint(&path));

        // Cleanup.
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(crate::hash::sidecar_path(&path)).ok();
    }

    #[test]
    fn write_multiple_tensors() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_writer_multi.safetensors");

        let d1: Vec<u8> = vec![0x80, 0x3F, 0x80, 0xBF]; // BF16: 1.0, -1.0
        let d2: Vec<u8> = (0..16u8).collect(); // 4 F32 values

        let mut w = CheckpointWriter::new(&path);
        w.write_tensor("embed", &d1, &[2], SfDType::BF16);
        w.write_tensor("proj", &d2, &[2, 2], SfDType::F32);
        w.finish().unwrap();

        let sf = SafetensorsFile::open(&path).unwrap();
        assert_eq!(sf.len(), 2);

        let e_data = sf.tensor_data("embed").unwrap();
        assert_eq!(e_data, &d1);

        let p_data = sf.tensor_data("proj").unwrap();
        assert_eq!(p_data, &d2);

        std::fs::remove_file(&path).ok();
        std::fs::remove_file(crate::hash::sidecar_path(&path)).ok();
    }

    #[test]
    fn write_empty_checkpoint() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_writer_empty.safetensors");

        let w = CheckpointWriter::new(&path);
        w.finish().unwrap();

        let sf = SafetensorsFile::open(&path).unwrap();
        assert!(sf.is_empty());

        std::fs::remove_file(&path).ok();
        std::fs::remove_file(crate::hash::sidecar_path(&path)).ok();
    }

    #[test]
    fn json_escaping() {
        let mut out = String::new();
        escape_json_into("hello \"world\"\nline2", &mut out);
        assert_eq!(out, r#"hello \"world\"\nline2"#);
    }

    #[test]
    fn json_header_structure() {
        let entry = TensorEntry {
            name: "w".into(),
            data: vec![0; 8],
            shape: vec![2],
            dtype: SfDType::F32,
        };
        let entries = vec![(&entry, 0usize, 8usize)];
        let json = build_header_json(&entries);
        assert!(json.contains(r#""dtype":"F32""#));
        assert!(json.contains(r#""shape":[2]"#));
        assert!(json.contains(r#""data_offsets":[0,8]"#));
    }
}
