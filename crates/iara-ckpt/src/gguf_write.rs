//! GGUF writer: metadata and tensor directory first, then the tensor data streamed
//! one tensor at a time, so a file of any size is written with bounded host memory.
//!
//! The output follows `gguf.cpp`: version 3, every tensor offset a multiple of the
//! alignment, tensors stored back to back in directory order with zero padding.

use crate::gguf::{GgmlType, GgufValue, limits};
use crate::{CkptError, CkptResult};
use std::io::Write;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// One planned tensor.
#[derive(Debug, Clone)]
struct Planned {
    name: String,
    shape: Vec<u64>,
    ty: GgmlType,
    bytes: usize,
}

/// Builder of a GGUF file.
#[derive(Debug, Clone, Default)]
pub struct GgufBuilder {
    kv: Vec<(String, GgufValue)>,
    tensors: Vec<Planned>,
}

/// Append the GGUF encoding of a value (type id, then payload) to `out`.
pub fn encode_value(out: &mut Vec<u8>, v: &GgufValue) {
    out.extend_from_slice(&value_type(v).to_le_bytes());
    encode_payload(out, v);
}

fn value_type(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::Str(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn encode_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn encode_payload(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        GgufValue::Bool(x) => out.push(*x as u8),
        GgufValue::Str(s) => encode_str(out, s),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        GgufValue::Array(items) => {
            // An empty array is written as an array of u8.
            let et = items.first().map(value_type).unwrap_or(0);
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for i in items {
                encode_payload(out, i);
            }
        }
    }
}

impl GgufBuilder {
    /// An empty file description.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a metadata value (replacing an earlier value of the same key).
    pub fn set(&mut self, key: &str, value: GgufValue) -> &mut Self {
        if let Some(slot) = self.kv.iter_mut().find(|(k, _)| k == key) {
            slot.1 = value;
        } else {
            self.kv.push((key.to_string(), value));
        }
        self
    }

    /// The metadata value of `key`, if set.
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Alignment that will be used (`general.alignment` or 32). A value the reader
    /// would refuse is refused by [`check`](Self::check) and by every write.
    pub fn alignment(&self) -> usize {
        match self.get("general.alignment") {
            Some(GgufValue::U32(a)) if a.is_power_of_two() && *a <= limits::MAX_ALIGNMENT => *a as usize,
            _ => 32,
        }
    }

    /// Refuse what `gguf::parse_header` would refuse in the metadata: a
    /// `general.alignment` that is not a U32 power of two up to `MAX_ALIGNMENT`,
    /// nested arrays, arrays whose items are not all of one type, too many items,
    /// too many pairs or tensors, and strings that are too long.
    pub fn check(&self) -> CkptResult<()> {
        let bad = |m: String| Err(CkptError::InvalidFormat(m));
        if self.kv.len() as u64 > limits::MAX_KV || self.tensors.len() as u64 > limits::MAX_TENSORS {
            return bad(format!("{} metadata pairs and {} tensors: at most {} and {}", self.kv.len(), self.tensors.len(),
                limits::MAX_KV, limits::MAX_TENSORS));
        }
        match self.get("general.alignment") {
            None => {}
            Some(GgufValue::U32(a)) if a.is_power_of_two() && *a <= limits::MAX_ALIGNMENT => {}
            Some(v) => return bad(format!("general.alignment {v:?} is not a u32 power of two <= {}", limits::MAX_ALIGNMENT)),
        }
        let long = |t: &str| t.len() as u64 > limits::MAX_STRING_BYTES;
        for (k, v) in &self.kv {
            if long(k) {
                return bad(format!("metadata key of {} bytes is too long", k.len()));
            }
            match v {
                GgufValue::Str(t) if long(t) => return bad(format!("{k}: string of {} bytes is too long", t.len())),
                GgufValue::Array(items) => {
                    if items.len() as u64 > limits::MAX_ARRAY_ITEMS {
                        return bad(format!("{k}: array of {} items (at most {})", items.len(), limits::MAX_ARRAY_ITEMS));
                    }
                    let et = items.first().map(value_type).unwrap_or(0);
                    for i in items {
                        if matches!(i, GgufValue::Array(_)) {
                            return bad(format!("{k}: nested arrays are not allowed"));
                        }
                        if value_type(i) != et {
                            return bad(format!("{k}: array items of different types ({} and {})", et, value_type(i)));
                        }
                        if matches!(i, GgufValue::Str(t) if long(t)) {
                            return bad(format!("{k}: string item is too long"));
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Plan a tensor of `shape` (ggml order, `shape[0]` contiguous) and type `ty`.
    /// Refused like the reader refuses them: more than `MAX_DIMS` dimensions, a
    /// name longer than `MAX_NAME_BYTES`, rows that are not whole blocks, duplicates.
    pub fn add_tensor(&mut self, name: &str, shape: &[u64], ty: GgmlType) -> CkptResult<&mut Self> {
        if shape.len() > limits::MAX_DIMS as usize {
            return Err(CkptError::InvalidFormat(format!("tensor '{name}' has {} dimensions (at most {})", shape.len(), limits::MAX_DIMS)));
        }
        if name.len() > limits::MAX_NAME_BYTES {
            return Err(CkptError::InvalidFormat(format!("tensor name of {} bytes is too long", name.len())));
        }
        if shape.iter().any(|&d| d > i64::MAX as u64) {
            return Err(CkptError::InvalidFormat(format!("tensor '{name}': shape {shape:?} does not fit")));
        }
        let n = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(usize::try_from(d).ok()?));
        let row_ok = shape.first().is_none_or(|r| (*r as usize).is_multiple_of(ty.block_size()));
        let bytes = n.filter(|_| row_ok).and_then(|n| ty.bytes_for(n)).ok_or_else(|| {
            CkptError::InvalidFormat(format!("tensor '{name}': shape {shape:?} does not fit {ty:?} blocks"))
        })?;
        if self.tensors.iter().any(|t| t.name == name) {
            return Err(CkptError::InvalidFormat(format!("duplicate tensor '{name}'")));
        }
        self.tensors.push(Planned { name: name.to_string(), shape: shape.to_vec(), ty, bytes });
        Ok(self)
    }

    /// Bytes of planned tensor `i`.
    pub fn tensor_bytes(&self, i: usize) -> usize {
        self.tensors[i].bytes
    }

    /// Number of planned tensors.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// The header: magic, counts, metadata, tensor directory and padding up to the
    /// start of the data section. Fails where [`check`](Self::check) fails.
    pub fn header(&self) -> CkptResult<Vec<u8>> {
        self.check()?;
        let align = self.alignment();
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            encode_str(&mut out, k);
            encode_value(&mut out, v);
        }
        let mut offset = 0usize;
        for t in &self.tensors {
            encode_str(&mut out, &t.name);
            out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
            for d in &t.shape {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(t.ty as u32).to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset += t.bytes.next_multiple_of(align);
        }
        out.resize(out.len().next_multiple_of(align), 0);
        Ok(out)
    }

    /// Write the whole file. `data(i, sink)` must write exactly the bytes of tensor
    /// `i` (in planning order) to `sink`; it is called once per tensor, in order.
    pub fn write<W: Write>(
        &self,
        out: &mut W,
        mut data: impl FnMut(usize, &mut dyn Write) -> std::io::Result<()>,
    ) -> CkptResult<()> {
        let align = self.alignment();
        out.write_all(&self.header()?)?;
        for (i, t) in self.tensors.iter().enumerate() {
            let mut counted = Counted { inner: &mut *out, n: 0 };
            data(i, &mut counted)?;
            if counted.n != t.bytes {
                return Err(CkptError::InvalidFormat(format!(
                    "tensor '{}': wrote {} bytes, expected {}",
                    t.name, counted.n, t.bytes
                )));
            }
            let pad = t.bytes.next_multiple_of(align) - t.bytes;
            out.write_all(&vec![0u8; pad])?;
        }
        out.flush()?;
        Ok(())
    }
}

/// Writer that counts the bytes passed through.
struct Counted<'a, W: Write> {
    inner: &'a mut W,
    n: usize,
}

impl<W: Write> Write for Counted<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let k = self.inner.write(buf)?;
        self.n += k;
        Ok(k)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::parse_header;

    #[test]
    fn written_file_parses_back() {
        let mut b = GgufBuilder::new();
        b.set("general.architecture", GgufValue::Str("qwen2".into()))
            .set("qwen2.block_count", GgufValue::U32(2))
            .set("tokenizer.ggml.tokens", GgufValue::Array(vec![GgufValue::Str("a".into()), GgufValue::Str("b".into())]))
            .set("general.alignment", GgufValue::U32(64));
        b.add_tensor("a", &[64, 3], GgmlType::Q8_0).unwrap();
        b.add_tensor("b", &[5], GgmlType::F32).unwrap();
        let mut file = Vec::new();
        b.write(&mut file, |i, w| w.write_all(&vec![i as u8 + 1; b.tensor_bytes(i)])).unwrap();
        let h = parse_header(&file).unwrap();
        assert_eq!(h.alignment, 64);
        assert_eq!(h.order, vec!["a", "b"]);
        assert_eq!(h.tensors["a"].offset, 0);
        assert_eq!(h.tensors["b"].offset, (2 * 3 * 34usize).next_multiple_of(64) as u64);
        assert_eq!(h.metadata["qwen2.block_count"], GgufValue::U32(2));
        let start = h.data_offset + h.tensors["b"].offset as usize;
        assert_eq!(&file[start..start + 20], &[2u8; 20]);
    }

    #[test]
    fn wrong_byte_count_is_an_error() {
        let mut b = GgufBuilder::new();
        b.add_tensor("a", &[32], GgmlType::Q8_0).unwrap();
        let mut file = Vec::new();
        assert!(b.write(&mut file, |_, w| w.write_all(&[0u8; 33])).is_err());
    }

    /// What the reader refuses, the writer refuses before writing a byte.
    #[test]
    fn refuses_what_the_reader_refuses() {
        let write = |b: &GgufBuilder| { let mut f = Vec::new(); b.write(&mut f, |_, _| Ok(())).map(|_| f) };
        for a in [GgufValue::U32(48), GgufValue::U32(0), GgufValue::U32(1 << 21), GgufValue::U64(32)] {
            let mut b = GgufBuilder::new();
            b.set("general.alignment", a.clone());
            let e = write(&b).unwrap_err().to_string();
            assert!(e.contains("alignment"), "{a:?}: {e}");
        }
        let mut b = GgufBuilder::new();
        b.set("general.alignment", GgufValue::U32(1 << 20));
        assert!(parse_header(&write(&b).unwrap()).is_ok());
        let mixed = GgufValue::Array(vec![GgufValue::U32(1), GgufValue::Str("x".into())]);
        let nested = GgufValue::Array(vec![GgufValue::Array(vec![])]);
        for (v, want) in [(mixed, "different types"), (nested, "nested")] {
            let mut b = GgufBuilder::new();
            b.set("k", v);
            let e = write(&b).unwrap_err().to_string();
            assert!(e.contains(want), "{e}");
        }
        let mut b = GgufBuilder::new();
        assert!(b.add_tensor("five", &[32, 1, 1, 1, 1], GgmlType::F32).is_err());
        assert!(b.add_tensor(&"n".repeat(257), &[32], GgmlType::F32).is_err());
        b.add_tensor("four", &[32, 1, 1, 2], GgmlType::F32).unwrap();
        b.set("empty", GgufValue::Array(vec![]));
        let mut f = Vec::new();
        b.write(&mut f, |_, w| w.write_all(&[0u8; 256])).unwrap();
        assert_eq!(parse_header(&f).unwrap().tensors["four"].shape, vec![32, 1, 1, 2]);
    }

    #[test]
    fn rejects_partial_blocks_and_duplicates() {
        let mut b = GgufBuilder::new();
        assert!(b.add_tensor("a", &[33, 2], GgmlType::Q8_0).is_err());
        b.add_tensor("a", &[32, 2], GgmlType::Q8_0).unwrap();
        assert!(b.add_tensor("a", &[32], GgmlType::Q8_0).is_err());
    }
}
