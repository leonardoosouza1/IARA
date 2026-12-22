//! GGUF file reader — the binary format used by llama.cpp / ggml.
//!
//! Format overview (all integers little-endian):
//! ```text
//! [magic: u32 = 0x46554747 "GGUF"]
//! [version: u32 = 2 or 3]
//! [tensor_count: u64]
//! [metadata_kv_count: u64]
//! [metadata KV pairs: string key, u32 value type, value]
//! [tensor info entries: string name, u32 n_dims, n_dims x u64 ne, u32 ggml type, u64 offset]
//! [padding to `general.alignment` (default 32)]
//! [tensor data: each tensor at data_start + offset]
//! ```
//!
//! Every file is treated as hostile input: the header parser never panics and never
//! allocates more than a bounded amount, whatever the bytes (see [`limits`]). All
//! tensor ranges are checked against the file size when the file is opened, so
//! [`GgufFile::tensor_data`] on a parsed tensor cannot read out of bounds.
//!
//! Dequantization to host `f32` covers F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1,
//! Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_NL (layouts in
//! `docs/LLAMACPP-LOADING-STUDY.md`).

use crate::{CkptError, CkptResult};
use std::collections::HashMap;
use std::path::Path;

/// Default GGUF alignment (from ggml).
const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// GGUF magic number: the bytes `G G U F` (47 47 55 46) read as a little-endian u32.
const GGUF_MAGIC: u32 = 0x4655_4747;

/// Bounds applied while parsing an untrusted GGUF header.
///
/// They are far above what real models use (Qwen and Llama tokenizers store about
/// 150 k tokens and merges, 5 MB of strings) and keep a malformed file from making
/// the parser allocate unbounded memory.
pub mod limits {
    /// Most tensors in one file.
    pub const MAX_TENSORS: u64 = 1 << 20;
    /// Most metadata key/value pairs.
    pub const MAX_KV: u64 = 1 << 20;
    /// Most dimensions of a tensor (`GGML_MAX_DIMS`).
    pub const MAX_DIMS: u32 = 4;
    /// Longest string (key, tensor name or value), in bytes.
    pub const MAX_STRING_BYTES: u64 = 64 << 20;
    /// Longest tensor name, in bytes (ggml itself stops at 63).
    pub const MAX_NAME_BYTES: usize = 256;
    /// Most elements of one metadata array.
    pub const MAX_ARRAY_ITEMS: u64 = 1 << 24;
    /// Host memory budget of all parsed metadata (strings plus 32 bytes per value).
    pub const MAX_METADATA_BYTES: usize = 1 << 30;
    /// Largest `general.alignment`.
    pub const MAX_ALIGNMENT: u32 = 1 << 20;
}

fn bad(msg: impl Into<String>) -> CkptError {
    CkptError::InvalidFormat(msg.into())
}

// ── GGML tensor types ────────────────────────────────────────────────────

/// Element types as stored in GGUF tensor info (ids of `enum ggml_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
}

impl GgmlType {
    /// The type with ggml id `v`, if it is a type with a known block layout.
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            _ => return None,
        })
    }

    /// Number of elements per quantization block (`ggml_blck_size`).
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::F64 => 1,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::IQ4NL | Self::MXFP4 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => 256,
            Self::IQ2XXS | Self::IQ2XS | Self::IQ2S | Self::IQ3XXS | Self::IQ3S => 256,
            Self::IQ1S | Self::IQ1M | Self::IQ4XS | Self::TQ1_0 | Self::TQ2_0 => 256,
        }
    }

    /// Bytes per block (`ggml_type_size`), from the `static_assert`s of `ggml-common.h`.
    pub fn type_size(&self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 => 1,
            Self::F64 | Self::I64 => 8,
            Self::Q4_0 => 2 + 16,       // f16 scale + 32 nibbles packed in 16 bytes
            Self::Q4_1 => 2 + 2 + 16,   // f16 scale + f16 min + 16 bytes
            Self::Q5_0 => 2 + 4 + 16,   // f16 scale + 4 byte high-bit mask + 16 bytes
            Self::Q5_1 => 2 + 2 + 4 + 16,
            Self::Q8_0 => 2 + 32,       // f16 scale + 32 int8
            Self::Q8_1 => 2 + 2 + 32,   // f16 scale + f16 sum + 32 int8
            Self::Q2K => 256 / 16 + 256 / 4 + 2 + 2,
            Self::Q3K => 256 / 8 + 256 / 4 + 12 + 2,
            Self::Q4K => 2 + 2 + 12 + 256 / 2,
            Self::Q5K => 2 + 2 + 12 + 256 / 8 + 256 / 2,
            Self::Q6K => 256 / 2 + 256 / 4 + 256 / 16 + 2,
            Self::Q8K => 4 + 256 + 256 / 16 * 2,
            Self::IQ2XXS => 2 + 256 / 8 * 2,
            Self::IQ2XS => 2 + 256 / 8 * 2 + 256 / 32,
            Self::IQ2S => 2 + 256 / 4 + 256 / 16,
            Self::IQ3XXS => 2 + 3 * (256 / 8),
            Self::IQ3S => 2 + 13 * (256 / 32) + 256 / 64,
            Self::IQ1S => 2 + 256 / 8 + 256 / 16,
            Self::IQ1M => 256 / 8 + 256 / 16 + 256 / 32,
            Self::IQ4NL => 2 + 16,
            Self::IQ4XS => 2 + 2 + 256 / 64 + 256 / 2,
            Self::TQ1_0 => 2 + 256 / 64 + (256 - 4 * 256 / 64) / 5,
            Self::TQ2_0 => 2 + 256 / 4,
            Self::MXFP4 => 1 + 16,
        }
    }

    /// Bytes of `n_elements` values, or `None` if `n_elements` is not a whole number
    /// of blocks or the size overflows.
    pub fn bytes_for(&self, n_elements: usize) -> Option<usize> {
        let bs = self.block_size();
        if !n_elements.is_multiple_of(bs) {
            return None;
        }
        (n_elements / bs).checked_mul(self.type_size())
    }
}

// ── GGUF metadata value types ────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum GgufMetaValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufMetaValueType {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Uint8),
            1 => Some(Self::Int8),
            2 => Some(Self::Uint16),
            3 => Some(Self::Int16),
            4 => Some(Self::Uint32),
            5 => Some(Self::Int32),
            6 => Some(Self::Float32),
            7 => Some(Self::Bool),
            8 => Some(Self::String),
            9 => Some(Self::Array),
            10 => Some(Self::Uint64),
            11 => Some(Self::Int64),
            12 => Some(Self::Float64),
            _ => None,
        }
    }

    /// Fewest bytes one value of this type takes in the file.
    fn min_bytes(self) -> u64 {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 | Self::String => 8,
            Self::Array => 12,
        }
    }
}

// ── Metadata value ───────────────────────────────────────────────────────

/// A parsed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// The value as u64 if it is a non-negative integer.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as u32 if it is an integer in `0..=u32::MAX` (never truncated).
    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    /// The value as f32 (floats only).
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// The value as a string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

// ── Tensor info (parsed from header) ─────────────────────────────────────

/// Metadata for one tensor in a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    /// Tensor name as stored in the file.
    pub name: String,
    /// Number of dimensions.
    pub n_dims: u32,
    /// Shape in ggml order: `shape[0]` is the row length (contiguous elements).
    pub shape: Vec<u64>,
    /// Element type.
    pub ggml_type: GgmlType,
    /// Byte offset of this tensor's data relative to the data section start.
    pub offset: u64,
}

impl GgufTensorInfo {
    /// Total number of elements (saturates instead of overflowing; parsed tensors
    /// are checked to fit).
    pub fn num_elements(&self) -> usize {
        self.shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(usize::try_from(d).ok()?))
            .unwrap_or(usize::MAX)
    }

    /// Total bytes of this tensor's data.
    pub fn byte_size(&self) -> usize {
        let n_elem = self.num_elements();
        let bs = self.ggml_type.block_size();
        let ts = self.ggml_type.type_size();
        (n_elem / bs).saturating_mul(ts)
    }
}

// ── Binary reader ────────────────────────────────────────────────────────

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Host bytes the parsed metadata may still take.
    budget: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, budget: limits::MAX_METADATA_BYTES }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn read_bytes(&mut self, n: usize) -> CkptResult<&'a [u8]> {
        if n > self.remaining() {
            return Err(bad(format!("unexpected end of file at byte {} (need {n} more bytes)", self.pos)));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> CkptResult<[u8; N]> {
        let b = self.read_bytes(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(b);
        Ok(a)
    }

    fn read_u8(&mut self) -> CkptResult<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_u16(&mut self) -> CkptResult<u16> {
        Ok(u16::from_le_bytes(self.read_array()?))
    }

    fn read_u32(&mut self) -> CkptResult<u32> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    fn read_u64(&mut self) -> CkptResult<u64> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    fn charge(&mut self, bytes: usize) -> CkptResult<()> {
        self.budget = self.budget.checked_sub(bytes).ok_or_else(|| {
            bad(format!("metadata exceeds {} bytes of host memory", limits::MAX_METADATA_BYTES))
        })?;
        Ok(())
    }

    fn read_string(&mut self) -> CkptResult<String> {
        let len = self.read_u64()?;
        if len > limits::MAX_STRING_BYTES || len > self.remaining() as u64 {
            return Err(bad(format!("string of {len} bytes at byte {} does not fit", self.pos)));
        }
        self.charge(len as usize)?;
        let bytes = self.read_bytes(len as usize)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| bad(format!("invalid UTF-8 string: {e}")))
    }

    fn read_typed_value(&mut self, vtype: u32, in_array: bool) -> CkptResult<GgufValue> {
        let vt = GgufMetaValueType::from_u32(vtype)
            .ok_or_else(|| bad(format!("unknown metadata value type: {vtype}")))?;
        self.charge(std::mem::size_of::<GgufValue>())?;
        Ok(match vt {
            GgufMetaValueType::Uint8 => GgufValue::U8(self.read_u8()?),
            GgufMetaValueType::Int8 => GgufValue::I8(self.read_u8()? as i8),
            GgufMetaValueType::Uint16 => GgufValue::U16(self.read_u16()?),
            GgufMetaValueType::Int16 => GgufValue::I16(self.read_u16()? as i16),
            GgufMetaValueType::Uint32 => GgufValue::U32(self.read_u32()?),
            GgufMetaValueType::Int32 => GgufValue::I32(self.read_u32()? as i32),
            GgufMetaValueType::Float32 => GgufValue::F32(f32::from_bits(self.read_u32()?)),
            GgufMetaValueType::Bool => match self.read_u8()? {
                0 => GgufValue::Bool(false),
                1 => GgufValue::Bool(true),
                b => return Err(bad(format!("bool value {b} is neither 0 nor 1"))),
            },
            GgufMetaValueType::String => GgufValue::Str(self.read_string()?),
            GgufMetaValueType::Uint64 => GgufValue::U64(self.read_u64()?),
            GgufMetaValueType::Int64 => GgufValue::I64(self.read_u64()? as i64),
            GgufMetaValueType::Float64 => GgufValue::F64(f64::from_bits(self.read_u64()?)),
            GgufMetaValueType::Array => {
                if in_array {
                    return Err(bad("nested metadata arrays are not allowed"));
                }
                let elem_type = self.read_u32()?;
                let et = GgufMetaValueType::from_u32(elem_type)
                    .ok_or_else(|| bad(format!("unknown array element type: {elem_type}")))?;
                if et == GgufMetaValueType::Array {
                    return Err(bad("nested metadata arrays are not allowed"));
                }
                let count = self.read_u64()?;
                let fits = count.checked_mul(et.min_bytes()).is_some_and(|b| b <= self.remaining() as u64);
                if count > limits::MAX_ARRAY_ITEMS || !fits {
                    return Err(bad(format!("array of {count} {et:?} values at byte {} does not fit", self.pos)));
                }
                self.charge(count as usize * std::mem::size_of::<GgufValue>())?;
                let mut items = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    items.push(self.read_typed_value(elem_type, true)?);
                }
                GgufValue::Array(items)
            }
        })
    }
}

// ── Header parsing (pure, on a byte slice) ────────────────────────────────

/// Everything a GGUF header describes, validated against the file length.
#[derive(Debug, Clone)]
pub struct GgufHeader {
    /// GGUF format version (2 or 3).
    pub version: u32,
    /// Metadata key-value pairs.
    pub metadata: HashMap<String, GgufValue>,
    /// Tensor info entries by name.
    pub tensors: HashMap<String, GgufTensorInfo>,
    /// Tensor names in file order.
    pub order: Vec<String>,
    /// Alignment of the data section and of every tensor offset.
    pub alignment: usize,
    /// Absolute byte offset where the tensor data section begins.
    pub data_offset: usize,
}

/// Parse and validate a GGUF header from the complete file bytes.
///
/// Never panics; returns an error for any malformed, truncated or inconsistent
/// input: bad magic or version, counts or lengths that do not fit in the file,
/// nested arrays, duplicate keys or tensor names, unknown tensor types, more than
/// four dimensions, element counts that overflow or are not a whole number of
/// blocks, an alignment that is not a power of two, and tensor data that is
/// misaligned, overlapping, or extends past the end of the file.
pub fn parse_header(data: &[u8]) -> CkptResult<GgufHeader> {
    parse_header_within(data, limits::MAX_METADATA_BYTES)
}

/// [`parse_header`] with `budget` bytes of host memory for the parsed metadata.
fn parse_header_within(data: &[u8], budget: usize) -> CkptResult<GgufHeader> {
    let mut r = BinReader::new(data);
    r.budget = budget;
    let magic = r.read_u32()?;
    if magic != GGUF_MAGIC {
        return Err(bad(format!("bad GGUF magic: 0x{magic:08X} (expected 0x{GGUF_MAGIC:08X})")));
    }
    let version = r.read_u32()?;
    if !(2..=3).contains(&version) {
        return Err(bad(format!("unsupported GGUF version: {version} (supported: 2, 3)")));
    }
    let tensor_count = r.read_u64()?;
    let kv_count = r.read_u64()?;
    // Each tensor entry takes at least 8 + 4 + 4 + 8 bytes, each pair 8 + 4 + 1.
    if tensor_count > limits::MAX_TENSORS || tensor_count.saturating_mul(24) > r.remaining() as u64 {
        return Err(bad(format!("tensor count {tensor_count} does not fit in the file")));
    }
    if kv_count > limits::MAX_KV || kv_count.saturating_mul(13) > r.remaining() as u64 {
        return Err(bad(format!("metadata count {kv_count} does not fit in the file")));
    }

    // The maps are sized up front: charge their slots (key, value and one control byte
    // per entry) before they are allocated, like every string and value after them.
    r.charge(kv_count as usize * (std::mem::size_of::<(String, GgufValue)>() + 1))?;
    let mut metadata = HashMap::with_capacity(kv_count as usize);
    for _ in 0..kv_count {
        let key = r.read_string()?;
        let vtype = r.read_u32()?;
        let value = r.read_typed_value(vtype, false)?;
        if metadata.contains_key(&key) {
            return Err(bad(format!("duplicate metadata key '{key}'")));
        }
        metadata.insert(key, value);
    }

    let alignment = match metadata.get("general.alignment") {
        None => GGUF_DEFAULT_ALIGNMENT,
        Some(GgufValue::U32(a)) if a.is_power_of_two() && *a <= limits::MAX_ALIGNMENT => *a as usize,
        Some(v) => return Err(bad(format!("general.alignment {v:?} is not a u32 power of two <= {}", limits::MAX_ALIGNMENT))),
    };

    r.charge(tensor_count as usize * (std::mem::size_of::<(String, GgufTensorInfo)>() + 1 + std::mem::size_of::<String>()))?;
    let mut tensors = HashMap::with_capacity(tensor_count as usize);
    let mut order = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = r.read_string()?;
        if name.len() > limits::MAX_NAME_BYTES {
            return Err(bad(format!("tensor name of {} bytes is too long", name.len())));
        }
        let n_dims = r.read_u32()?;
        if n_dims > limits::MAX_DIMS {
            return Err(bad(format!("tensor '{name}' has {n_dims} dimensions (at most {})", limits::MAX_DIMS)));
        }
        // The name is kept three times (map key, entry, file order) and the shape on the heap.
        r.charge(2 * name.len() + 8 * n_dims as usize)?;
        let mut shape = Vec::with_capacity(n_dims as usize);
        let mut n_elem: u64 = 1;
        for _ in 0..n_dims {
            let d = r.read_u64()?;
            n_elem = n_elem
                .checked_mul(d)
                .filter(|n| *n <= i64::MAX as u64)
                .ok_or_else(|| bad(format!("tensor '{name}': element count overflows")))?;
            shape.push(d);
        }
        let type_id = r.read_u32()?;
        let ggml_type = GgmlType::from_u32(type_id)
            .ok_or_else(|| CkptError::UnsupportedDtype(format!("tensor '{name}': unknown ggml type {type_id}")))?;
        let offset = r.read_u64()?;
        let row = shape.first().copied().unwrap_or(1);
        if row % ggml_type.block_size() as u64 != 0 {
            return Err(bad(format!(
                "tensor '{name}': row of {row} elements is not a multiple of the {ggml_type:?} block ({})",
                ggml_type.block_size()
            )));
        }
        let n_elem = usize::try_from(n_elem).map_err(|_| bad(format!("tensor '{name}' is too large")))?;
        ggml_type.bytes_for(n_elem).ok_or_else(|| bad(format!("tensor '{name}': byte size overflows")))?;
        if offset % alignment as u64 != 0 {
            return Err(bad(format!("tensor '{name}': offset {offset} is not a multiple of {alignment}")));
        }
        if tensors.contains_key(&name) {
            return Err(bad(format!("duplicate tensor name '{name}'")));
        }
        order.push(name.clone());
        tensors.insert(name.clone(), GgufTensorInfo { name, n_dims, shape, ggml_type, offset });
    }

    let data_offset = r
        .pos
        .checked_next_multiple_of(alignment)
        .ok_or_else(|| bad("data section offset overflows"))?;
    if data_offset > data.len() && !tensors.is_empty() {
        return Err(bad(format!("data section starts at {data_offset}, past the end of the file ({})", data.len())));
    }

    // Every tensor inside the file, ranges pairwise disjoint.
    let mut ranges = Vec::with_capacity(tensors.len());
    for t in tensors.values() {
        let size = t.byte_size();
        let start = usize::try_from(t.offset)
            .ok()
            .and_then(|o| data_offset.checked_add(o))
            .ok_or_else(|| bad(format!("tensor '{}': offset overflows", t.name)))?;
        let end = start.checked_add(size).ok_or_else(|| bad(format!("tensor '{}': end overflows", t.name)))?;
        if end > data.len() {
            return Err(bad(format!(
                "tensor '{}' data [{start}..{end}) exceeds file size {}",
                t.name,
                data.len()
            )));
        }
        if size > 0 {
            ranges.push((start, end, t.name.as_str()));
        }
    }
    ranges.sort_unstable();
    for w in ranges.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(bad(format!("tensors '{}' and '{}' overlap", w[0].2, w[1].2)));
        }
    }

    Ok(GgufHeader { version, metadata, tensors, order, alignment, data_offset })
}

// ── GgufFile ─────────────────────────────────────────────────────────────

/// A parsed GGUF file providing access to metadata and tensor data.
///
/// The file is memory-mapped read-only; tensor bytes are read in place. The header
/// is fully validated by [`parse_header`] when the file is opened. If another
/// process truncates the file while it is mapped, reads past the new end raise
/// `SIGBUS` (a property of `mmap`, as in llama.cpp).
pub struct GgufFile {
    /// Raw file data (mmap'd).
    mmap: Mmap,
    /// GGUF format version.
    pub version: u32,
    /// Metadata key-value pairs.
    pub metadata: HashMap<String, GgufValue>,
    /// Tensor info entries.
    pub tensors: HashMap<String, GgufTensorInfo>,
    /// Tensor names in file order.
    order: Vec<String>,
    /// Alignment of the data section.
    alignment: usize,
    /// Absolute byte offset where the tensor data section begins.
    data_offset: usize,
}

// SAFETY: the mapping is read-only for the whole life of the value.
unsafe impl Send for GgufFile {}
unsafe impl Sync for GgufFile {}

/// Internal mmap wrapper (same pattern as safetensors.rs).
struct Mmap {
    ptr: *mut u8,
    len: usize,
    /// `(device, inode, mtime in ns)` of the file when it was mapped.
    identity: (u64, u64, i128),
}

impl Mmap {
    fn open(path: &Path) -> CkptResult<Self> {
        use std::os::unix::io::AsRawFd;
        use std::os::unix::fs::MetadataExt;
        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        let identity = (meta.dev(), meta.ino(), meta.mtime() as i128 * 1_000_000_000 + meta.mtime_nsec() as i128);
        let len = usize::try_from(meta.len()).map_err(|_| bad("file too large"))?;
        if len == 0 {
            return Err(bad("empty file"));
        }
        let fd = file.as_raw_fd();
        // SAFETY: fd is valid, len > 0, PROT_READ + MAP_PRIVATE is safe.
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, fd, 0) };
        if ptr == libc::MAP_FAILED {
            return Err(CkptError::Io(std::io::Error::last_os_error()));
        }
        Ok(Self { ptr: ptr as *mut u8, len, identity })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for len bytes from successful mmap.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// `madvise` over the whole pages covering `[start, end)` (clamped to the map).
    fn advise(&self, start: usize, end: usize, advice: libc::c_int) {
        self.advise_checked(start, end, advice);
    }

    /// [`advise`](Self::advise) that says whether the kernel accepted the advice (an
    /// empty range counts as accepted).
    fn advise_checked(&self, start: usize, end: usize, advice: libc::c_int) -> bool {
        // SAFETY: sysconf has no preconditions.
        let page = (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as usize;
        let end = end.min(self.len);
        let start = start / page * page;
        if start >= end {
            return true;
        }
        // SAFETY: [start, end) lies inside the mapping and start is page-aligned. The
        // advice values used here never change the contents seen by readers: dropped
        // pages of a read-only private file mapping are read again from the file, and
        // populating only maps pages that a read would map anyway.
        unsafe { libc::madvise(self.ptr.add(start) as *mut libc::c_void, end - start, advice) == 0 }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: ptr and len match the original mmap call.
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

impl GgufFile {
    /// Open, map and validate a GGUF file (see [`parse_header`]).
    pub fn open(path: &Path) -> CkptResult<Self> {
        let mmap = Mmap::open(path)?;
        let h = parse_header(mmap.as_slice())?;
        Ok(Self {
            mmap,
            version: h.version,
            metadata: h.metadata,
            tensors: h.tensors,
            order: h.order,
            alignment: h.alignment,
            data_offset: h.data_offset,
        })
    }

    /// Absolute byte range of a tensor's data in the file.
    pub fn tensor_range(&self, name: &str) -> CkptResult<std::ops::Range<usize>> {
        let info = self.tensors.get(name).ok_or_else(|| CkptError::TensorNotFound(name.into()))?;
        // Checked again (cheap) in case `tensors` was modified after opening.
        let start = usize::try_from(info.offset)
            .ok()
            .and_then(|o| self.data_offset.checked_add(o))
            .ok_or_else(|| bad(format!("tensor '{name}': offset overflows")))?;
        let end = start
            .checked_add(info.byte_size())
            .filter(|e| *e <= self.mmap.len)
            .ok_or_else(|| bad(format!("tensor '{name}' data exceeds file size {}", self.mmap.len)))?;
        Ok(start..end)
    }

    /// Get raw bytes for a tensor.
    pub fn tensor_data(&self, name: &str) -> CkptResult<&[u8]> {
        let range = self.tensor_range(name)?;
        Ok(&self.mmap.as_slice()[range])
    }

    /// Drop the mapped pages of a tensor from this process (`MADV_DONTNEED`).
    ///
    /// Call it once a tensor has been copied elsewhere (to the GPU): the pages stop
    /// counting towards the resident memory of the process. Reading the tensor again
    /// stays valid and faults the pages back in from the file.
    pub fn release(&self, name: &str) {
        if let Ok(r) = self.tensor_range(name) {
            self.mmap.advise(r.start.next_multiple_of(4096).min(r.end), r.end / 4096 * 4096, libc::MADV_DONTNEED);
        }
    }

    /// Map every page of a tensor into the process now (`MADV_POPULATE_READ`, Linux 5.14+),
    /// in one system call instead of one page fault per 4 KB page when the tensor is read.
    /// Pages not in the page cache are read from the file. Returns `false` when the kernel
    /// refuses the advice (older kernel): nothing changes then, reads fault as before.
    pub fn populate(&self, name: &str) -> bool {
        /// `MADV_POPULATE_READ` from `<linux/mman.h>` (not in every libc crate version).
        const MADV_POPULATE_READ: libc::c_int = 22;
        match self.tensor_range(name) {
            Ok(r) => self.mmap.advise_checked(r.start, r.end, MADV_POPULATE_READ),
            Err(_) => false,
        }
    }

    /// Hint that the tensor data will be read once, front to back.
    pub fn advise_sequential(&self) {
        self.mmap.advise(0, self.mmap.len, libc::MADV_SEQUENTIAL);
    }

    /// Size of the mapped file in bytes.
    pub fn file_len(&self) -> usize {
        self.mmap.len
    }

    /// Alignment of the data section and tensor offsets.
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Absolute byte offset of the data section.
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// Bytes of the header region `[0, data_offset)`: magic, metadata and tensor
    /// table (clamped to the file). Identifies the file for caches built from it.
    pub fn header_bytes(&self) -> &[u8] {
        &self.mmap.as_slice()[..self.data_offset.min(self.mmap.len)]
    }

    /// `(device, inode, modification time in ns)` of the file when it was opened
    /// (from `fstat` of the descriptor that was mapped). Identifies this copy of the
    /// file for caches: a rewrite in place changes the time, a copy the inode.
    pub fn identity(&self) -> (u64, u64, i128) {
        self.mmap.identity
    }

    /// Windows sampling the tensor data: `windows` windows of `window` bytes spread
    /// evenly over `[data_offset, file_len)`, the first and the last included (the
    /// whole region when it is smaller). Detects new weights under an unchanged header
    /// and size without reading the whole file.
    pub fn data_samples(&self, windows: usize, window: usize) -> Vec<&[u8]> {
        let data = &self.mmap.as_slice()[self.data_offset.min(self.mmap.len)..];
        if windows < 2 || data.len() <= windows.saturating_mul(window) {
            return vec![data];
        }
        let span = data.len() - window;
        (0..windows)
            .map(|i| {
                let at = if i == windows - 1 { span } else { span / (windows - 1) * i };
                &data[at..at + window]
            })
            .collect()
    }

    /// Tensor names in file order.
    pub fn tensor_order(&self) -> &[String] {
        &self.order
    }

    /// List tensor names.
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether there are no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Get a metadata value by key.
    pub fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Get model architecture string (e.g. "llama", "qwen2").
    pub fn architecture(&self) -> Option<&str> {
        self.meta("general.architecture").and_then(|v| v.as_str())
    }

    /// Get model name.
    pub fn model_name(&self) -> Option<&str> {
        self.meta("general.name").and_then(|v| v.as_str())
    }
}

// ── Dequantization ───────────────────────────────────────────────────────

/// Convert an F16 bit pattern to f32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;

    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign << 31)
        } else {
            let mut f = frac;
            let mut shift: u32 = 0;
            while f & (1 << 10) == 0 {
                f <<= 1;
                shift += 1;
            }
            f &= 0x3FF;
            let biased_exp = 113u32.saturating_sub(shift);
            if biased_exp == 0 {
                f32::from_bits(sign << 31)
            } else {
                f32::from_bits((sign << 31) | (biased_exp << 23) | (f << 13))
            }
        }
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits((sign << 31) | (0xFF << 23))
        } else {
            f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13))
        }
    } else {
        let new_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (new_exp << 23) | (frac << 13))
    }
}

/// Dequantize Q4_0 block: 2 bytes f16 scale + 16 bytes (32 nibbles).
///
/// ggml order: the low nibble of byte `i` is element `i`, the high nibble is
/// element `i + 16`.
fn dequant_q4_0_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= 18);
    debug_assert!(out.len() >= 32);

    let scale_bits = u16::from_le_bytes([block[0], block[1]]);
    let scale = f16_to_f32(scale_bits);

    for i in 0..16 {
        let byte = block[2 + i];
        let lo = (byte & 0x0F) as i32 - 8;
        let hi = ((byte >> 4) & 0x0F) as i32 - 8;
        out[i] = scale * lo as f32;
        out[i + 16] = scale * hi as f32;
    }
}

/// Dequantize Q4_1 block: 2 bytes f16 scale + 2 bytes f16 min + 16 bytes
/// (same nibble order as Q4_0).
fn dequant_q4_1_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= 20);
    debug_assert!(out.len() >= 32);

    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let min = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));

    for i in 0..16 {
        let byte = block[4 + i];
        let lo = (byte & 0x0F) as f32;
        let hi = ((byte >> 4) & 0x0F) as f32;
        out[i] = scale * lo + min;
        out[i + 16] = scale * hi + min;
    }
}

/// Dequantize Q8_0 block: 2 bytes f16 scale + 32 int8 values.
fn dequant_q8_0_block(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= 34);
    debug_assert!(out.len() >= 32);

    let scale_bits = u16::from_le_bytes([block[0], block[1]]);
    let scale = f16_to_f32(scale_bits);

    for i in 0..32 {
        let q = block[2 + i] as i8;
        out[i] = scale * q as f32;
    }
}

/// Split the 12 packed bytes of a Q4_K super-block into eight 6-bit scales and
/// eight 6-bit mins (one pair per 32-element sub-block).
pub fn q4k_scales_mins(packed: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut ls = [0u8; 8];
    let mut lm = [0u8; 8];
    for i in 0..4 {
        ls[i] = packed[i] & 0x3F;
        lm[i] = packed[4 + i] & 0x3F;
        ls[4 + i] = (packed[8 + i] & 0x0F) | ((packed[i] >> 6) << 4);
        lm[4 + i] = (packed[8 + i] >> 4) | ((packed[4 + i] >> 6) << 4);
    }
    (ls, lm)
}

/// Dequantize one Q4_K super-block: f16 d, f16 dmin, 12 bytes of packed 6-bit
/// scales/mins, 128 bytes of nibbles. 144 bytes -> 256 values.
fn dequant_q4k_block(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let (ls, lm) = q4k_scales_mins(&block[4..16]);
    let q = &block[16..144];
    for sb in 0..8 {
        let scale = d * ls[sb] as f32;
        let min = dmin * lm[sb] as f32;
        for i in 0..32 {
            // Sub-blocks come in pairs sharing 32 bytes: even = low nibbles.
            let byte = q[(sb / 2) * 32 + i];
            let v = if sb % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            out[sb * 32 + i] = scale * v as f32 - min;
        }
    }
}

/// Unsigned 6-bit code (0..63, zero point 32) of element `i` of a Q6_K block.
pub fn q6k_code(block: &[u8], i: usize) -> u8 {
    let half = i / 128;
    let quarter = (i % 128) / 32;
    let j = i % 32;
    let ql = &block[half * 64..half * 64 + 64];
    let qh = block[128 + half * 32 + j];
    let lo = match quarter {
        0 => ql[j] & 0x0F,
        1 => ql[j + 32] & 0x0F,
        2 => ql[j] >> 4,
        _ => ql[j + 32] >> 4,
    };
    lo | (((qh >> (2 * quarter)) & 3) << 4)
}

/// Dequantize one Q6_K super-block: 128 bytes of low nibbles, 64 bytes of high
/// 2-bit fields, 16 i8 scales, f16 d. 210 bytes -> 256 values.
fn dequant_q6k_block(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    for (i, o) in out.iter_mut().enumerate().take(256) {
        let scale = block[192 + i / 16] as i8;
        *o = d * scale as f32 * (q6k_code(block, i) as i32 - 32) as f32;
    }
}

/// Dequantize one Q5_0 block: f16 d, 4 bytes of fifth bits, 16 bytes of nibbles.
/// Element `j < 16` is the low nibble of byte `j` plus bit `j` of `qh` as bit 4;
/// element `j + 16` is the high nibble plus bit `j + 16`. Value `d * (q - 16)`.
fn dequant_q5_0_block(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    for j in 0..16 {
        let b = block[6 + j];
        let lo = (b & 15) as i32 | ((((qh >> j) & 1) as i32) << 4);
        let hi = (b >> 4) as i32 | ((((qh >> (j + 16)) & 1) as i32) << 4);
        out[j] = (lo - 16) as f32 * d;
        out[j + 16] = (hi - 16) as f32 * d;
    }
}

/// Dequantize one Q5_1 block: f16 d, f16 m, 4 bytes of fifth bits, 16 bytes of
/// nibbles (same bit order as Q5_0). Value `d * q + m`.
fn dequant_q5_1_block(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    for j in 0..16 {
        let b = block[8 + j];
        let lo = (b & 15) as u32 | (((qh >> j) & 1) << 4);
        let hi = (b >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
        out[j] = lo as f32 * d + m;
        out[j + 16] = hi as f32 * d + m;
    }
}

/// Dequantize one Q5_K super-block (176 bytes): f16 d, f16 dmin, 12 bytes of 6-bit
/// scales/mins (as Q4_K), 32 bytes `qh`, 128 bytes of nibbles. Element `l` of
/// sub-block `sb` (0..8) takes its low 4 bits like Q4_K and bit 4 from bit `sb` of
/// `qh[l]`. Value `d * sc[sb] * q - dmin * m[sb]`.
fn dequant_q5k_block(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let (ls, lm) = q4k_scales_mins(&block[4..16]);
    let qh = &block[16..48];
    let q = &block[48..176];
    for sb in 0..8 {
        let scale = d * ls[sb] as f32;
        let min = dmin * lm[sb] as f32;
        for l in 0..32 {
            let byte = q[(sb / 2) * 32 + l];
            let lo = if sb % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let v = lo as u32 + (((qh[l] >> sb) & 1) as u32) * 16;
            out[sb * 32 + l] = scale * v as f32 - min;
        }
    }
}

/// Dequantize one Q2_K super-block (84 bytes): 16 bytes of 4-bit scale|min pairs,
/// 64 bytes of 2-bit codes, f16 d, f16 dmin. Element `i` = `128 h + 32 j + 16 k + l`
/// (h half, j shift index, k = 0/1) has code `(qs[32 h + 16 k + l] >> 2 j) & 3` and
/// uses pair `8 h + 2 j + k`. Value `d * (sc & 15) * q - dmin * (sc >> 4)`.
fn dequant_q2k_block(block: &[u8], out: &mut [f32]) {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = f16_to_f32(u16::from_le_bytes([block[80], block[81]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[82], block[83]]));
    for i in 0..256 {
        let (h, j, k, l) = (i / 128, (i % 128) / 32, (i % 32) / 16, i % 16);
        let sc = scales[8 * h + 2 * j + k];
        let q = (qs[32 * h + 16 * k + l] >> (2 * j)) & 3;
        out[i] = d * (sc & 15) as f32 * q as f32 - dmin * (sc >> 4) as f32;
    }
}

/// The sixteen 6-bit scales of a Q3_K super-block (`scales[12]` unpacked).
pub fn q3k_scales(packed: &[u8]) -> [i8; 16] {
    let mut s = [0i8; 16];
    for (i, o) in s.iter_mut().enumerate() {
        let low = if i < 8 { packed[i] & 15 } else { packed[i - 8] >> 4 };
        let high = (packed[8 + i % 4] >> (2 * (i / 4))) & 3;
        *o = (low | (high << 4)) as i8 - 32;
    }
    s
}

/// Dequantize one Q3_K super-block (110 bytes): 32 bytes `hmask`, 64 bytes of 2-bit
/// codes, 12 bytes of 6-bit scales, f16 d. Element `i` (same `h, j, k, l` split as
/// Q2_K) has low bits `(qs[32 h + 16 k + l] >> 2 j) & 3`, minus 4 when bit `4 h + j`
/// of `hmask[16 k + l]` is clear, and scale `8 h + 2 j + k`. Value `d * (s - 32) * q`.
fn dequant_q3k_block(block: &[u8], out: &mut [f32]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let sc = q3k_scales(&block[96..108]);
    let d = f16_to_f32(u16::from_le_bytes([block[108], block[109]]));
    for i in 0..256 {
        let (h, j, k, l) = (i / 128, (i % 128) / 32, (i % 32) / 16, i % 16);
        let low = ((qs[32 * h + 16 * k + l] >> (2 * j)) & 3) as i32;
        let high = (hmask[16 * k + l] >> (4 * h + j)) & 1;
        let q = low - if high == 0 { 4 } else { 0 };
        out[i] = d * sc[8 * h + 2 * j + k] as f32 * q as f32;
    }
}

/// The non-linear code book of IQ4_NL / IQ4_XS (`kvalues_iq4nl`).
pub const IQ4NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Dequantize one IQ4_NL block: f16 d, 16 bytes of nibbles (Q4_0 order) that index
/// [`IQ4NL_VALUES`]. Value `d * table[q]`.
fn dequant_iq4nl_block(block: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for j in 0..16 {
        let b = block[2 + j];
        out[j] = d * IQ4NL_VALUES[(b & 15) as usize] as f32;
        out[j + 16] = d * IQ4NL_VALUES[(b >> 4) as usize] as f32;
    }
}

/// Dequantize a tensor's raw data to f32.
///
/// `n_elements` must be a whole number of blocks of `ggml_type` and `data` must hold
/// at least that many blocks; otherwise an error is returned (never a panic).
pub fn dequantize_to_f32(data: &[u8], ggml_type: GgmlType, n_elements: usize) -> CkptResult<Vec<f32>> {
    let bs = ggml_type.block_size();
    let ts = ggml_type.type_size();
    let need = ggml_type.bytes_for(n_elements).ok_or_else(|| {
        CkptError::InvalidFormat(format!("{ggml_type:?}: {n_elements} elements is not a whole number of {bs}-element blocks"))
    })?;
    if data.len() < need {
        return Err(CkptError::InvalidFormat(format!(
            "{ggml_type:?} data too short: {} bytes for {n_elements} elements (need {need})",
            data.len()
        )));
    }
    let block_fn: fn(&[u8], &mut [f32]) = match ggml_type {
        GgmlType::F32 => |b, o| o[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        GgmlType::F16 => |b, o| o[0] = f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        GgmlType::BF16 => |b, o| o[0] = iara_tensor::dtype::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        GgmlType::Q4_0 => dequant_q4_0_block,
        GgmlType::Q4_1 => dequant_q4_1_block,
        GgmlType::Q5_0 => dequant_q5_0_block,
        GgmlType::Q5_1 => dequant_q5_1_block,
        GgmlType::Q8_0 => dequant_q8_0_block,
        GgmlType::Q2K => dequant_q2k_block,
        GgmlType::Q3K => dequant_q3k_block,
        GgmlType::Q4K => dequant_q4k_block,
        GgmlType::Q5K => dequant_q5k_block,
        GgmlType::Q6K => dequant_q6k_block,
        GgmlType::IQ4NL => dequant_iq4nl_block,
        _ => {
            return Err(CkptError::UnsupportedDtype(format!("dequantization not implemented for {ggml_type:?}")));
        }
    };
    let mut out = vec![0.0f32; n_elements];
    for (block, o) in data[..need].chunks_exact(ts).zip(out.chunks_exact_mut(bs)) {
        block_fn(block, o);
    }
    Ok(out)
}

// ── GGUF name mapping ────────────────────────────────────────────────────

/// Map a GGUF tensor name to IARA's internal naming convention.
///
/// GGUF names follow ggml convention:
/// - `token_embd.weight` → `embed.weight`
/// - `blk.{i}.attn_q.weight` → `layers.{i}.attn.q.weight`
/// - `blk.{i}.attn_k.weight` → `layers.{i}.attn.k.weight`
/// - `blk.{i}.attn_v.weight` → `layers.{i}.attn.v.weight`
/// - `blk.{i}.attn_output.weight` → `layers.{i}.attn.out.weight`
/// - `blk.{i}.ffn_gate.weight` → `layers.{i}.mlp.gate.weight`
/// - `blk.{i}.ffn_up.weight` → `layers.{i}.mlp.up.weight`
/// - `blk.{i}.ffn_down.weight` → `layers.{i}.mlp.down.weight`
/// - `blk.{i}.attn_norm.weight` → `layers.{i}.norm1.weight`
/// - `blk.{i}.ffn_norm.weight` → `layers.{i}.norm2.weight`
/// - `output_norm.weight` → `final_norm.weight`
/// - `output.weight` → `lm_head.weight`
pub fn map_gguf_name(gguf_name: &str) -> Option<String> {
    if gguf_name == "token_embd.weight" {
        return Some("embed.weight".into());
    }
    if gguf_name == "output_norm.weight" {
        return Some("final_norm.weight".into());
    }
    if gguf_name == "output.weight" {
        return Some("lm_head.weight".into());
    }

    if let Some(rest) = gguf_name.strip_prefix("blk.") {
        let dot_pos = rest.find('.')?;
        let layer_idx = &rest[..dot_pos];
        let suffix = &rest[dot_pos + 1..];

        let mapped = match suffix {
            "attn_q.weight" => "attn.q.weight",
            "attn_k.weight" => "attn.k.weight",
            "attn_v.weight" => "attn.v.weight",
            "attn_output.weight" => "attn.out.weight",
            "attn_q.bias" => "attn.q.bias",
            "attn_k.bias" => "attn.k.bias",
            "attn_v.bias" => "attn.v.bias",
            "attn_output.bias" => "attn.out.bias",
            "ffn_gate.weight" => "mlp.gate.weight",
            "ffn_up.weight" => "mlp.up.weight",
            "ffn_down.weight" => "mlp.down.weight",
            "ffn_gate.bias" => "mlp.gate.bias",
            "ffn_up.bias" => "mlp.up.bias",
            "ffn_down.bias" => "mlp.down.bias",
            "attn_norm.weight" => "norm1.weight",
            "ffn_norm.weight" => "norm2.weight",
            _ => return None,
        };

        return Some(format!("layers.{layer_idx}.{mapped}"));
    }

    None
}

/// Load a GGUF file and return all dequantized weights as `HashMap<String, Vec<f32>>`.
///
/// Names are mapped to IARA convention via [`map_gguf_name`]. Unmapped
/// tensors are skipped.
pub fn load_gguf(path: &str) -> CkptResult<HashMap<String, Vec<f32>>> {
    let file = GgufFile::open(Path::new(path))?;
    let mut weights = HashMap::new();

    for (gguf_name, info) in &file.tensors {
        let iara_name = match map_gguf_name(gguf_name) {
            Some(n) => n,
            None => continue,
        };

        let raw = file.tensor_data(gguf_name)?;
        let f32_data = dequantize_to_f32(raw, info.ggml_type, info.num_elements())?;
        weights.insert(iara_name, f32_data);
    }

    Ok(weights)
}

// ── Quantization (F32 → Q4_0) ───────────────────────────────────────────

/// Convert an f32 value to its f16 bit pattern.
pub fn f32_to_f16(val: f32) -> u16 {
    // Round to nearest, ties to even, with subnormals (as a hardware conversion and
    // ggml's GGML_FP32_TO_FP16 do). Truncating and flushing values below 6.1e-5 to zero
    // used to zero whole Q8_0 blocks whose largest weight was below 0.0078.
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac == 0 { 0 } else { 0x200 | (frac >> 13) as u16 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    // Significand with the implicit bit, and the right shift that lands it in f16.
    let (mant, shift) = if e >= 1 { (frac | 0x80_0000, 13) } else if exp == 0 { (frac, 14 - e) } else { (frac | 0x80_0000, 14 - e) };
    if shift > 24 {
        return sign;
    }
    let half = 1u32 << (shift - 1);
    let rest = mant & ((1u32 << shift) - 1);
    let mut m = mant >> shift;
    if rest > half || (rest == half && m & 1 == 1) {
        m += 1;
    }
    // For normals `m` carries the implicit bit (0x400), which adds one to the exponent
    // field; a rounding carry into 0x800 likewise moves to the next exponent.
    let out = if e >= 1 { ((e as u32) << 10) + m - 0x400 } else { m };
    if out >= 0x7C00 { sign | 0x7C00 } else { sign | out as u16 }
}

/// Quantize a contiguous f32 slice to IARA's runtime Q4 format.
///
/// Same 18-byte blocks as ggml Q4_0 but the nibbles are *interleaved* (byte `i`
/// holds elements `2i` and `2i + 1`), which is what `gemv_dequant_q4_fast`
/// reads. Do not write these bytes to a GGUF file.
///
/// Returns the packed Q4_0 bytes. Input length must be a multiple of 32.
/// Each block of 32 elements becomes 18 bytes: 2 bytes (f16 scale) + 16 bytes
/// (packed nibbles, zero-point 8).
pub fn quantize_f32_to_q4_0(data: &[f32]) -> Vec<u8> {
    assert!(
        data.len() % 32 == 0,
        "quantize_f32_to_q4_0: length {} is not a multiple of 32",
        data.len()
    );
    let n_blocks = data.len() / 32;
    let mut out = Vec::with_capacity(n_blocks * 18);

    for b in 0..n_blocks {
        let block = &data[b * 32..(b + 1) * 32];

        // Find absmax to compute scale.
        let mut amax = 0.0f32;
        for &v in block {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }

        // scale = amax / 7.0 (Q4_0 range is -8..+7, so max positive is 7).
        let scale = if amax == 0.0 { 0.0 } else { amax / 7.0 };
        let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        // Write f16 scale.
        let scale_bits = f32_to_f16(scale);
        out.push(scale_bits as u8);
        out.push((scale_bits >> 8) as u8);

        // Pack 32 values into 16 bytes of nibbles.
        for i in 0..16 {
            let v0 = block[i * 2];
            let v1 = block[i * 2 + 1];

            // Quantize: round to nearest int, clamp to [0, 15], add zero-point 8.
            let q0 = ((v0 * inv_scale).round() as i32 + 8).clamp(0, 15) as u8;
            let q1 = ((v1 * inv_scale).round() as i32 + 8).clamp(0, 15) as u8;

            out.push(q0 | (q1 << 4));
        }
    }
    out
}

/// Return the Q4_0 byte count for a tensor with `n_elements` f32 values.
///
/// `n_elements` must be a multiple of 32.
pub fn q4_0_byte_count(n_elements: usize) -> usize {
    assert!(n_elements % 32 == 0);
    (n_elements / 32) * 18
}

// ── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// The up-front map slots count against the budget: a header of `n` one-byte
    /// values with keys of 5 bytes needs, besides keys and values, one map slot per
    /// pair; a budget without the slots is refused, one with them passes.
    #[test]
    fn map_slots_are_charged_to_the_budget() {
        let n = 1000usize;
        let mut f = Vec::new();
        f.extend(GGUF_MAGIC.to_le_bytes());
        f.extend(3u32.to_le_bytes());
        f.extend(0u64.to_le_bytes());
        f.extend((n as u64).to_le_bytes());
        for k in 0..n {
            let key = format!("k{k:04}");
            f.extend((key.len() as u64).to_le_bytes());
            f.extend(key.as_bytes());
            f.extend(0u32.to_le_bytes());
            f.push(7);
        }
        let values = n * (5 + std::mem::size_of::<GgufValue>());
        let slots = n * (std::mem::size_of::<(String, GgufValue)>() + 1);
        assert_eq!(parse_header_within(&f, values + slots).unwrap().metadata.len(), n);
        assert!(parse_header_within(&f, values + slots - 1).is_err());
        assert!(parse_header_within(&f, values).unwrap_err().to_string().contains("host memory"));
    }

    fn build_gguf_v3(metadata: &[(String, GgufValue)], tensors: &[(GgufTensorInfo, Vec<u8>)]) -> Vec<u8> {
        let mut buf = Vec::new();

        // Magic.
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        // Version.
        buf.extend_from_slice(&3u32.to_le_bytes());
        // Tensor count.
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        // Metadata count.
        buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

        // Write metadata KV pairs.
        for (key, val) in metadata {
            // Key string: length (u64) + bytes.
            buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buf.extend_from_slice(key.as_bytes());
            // Value type + value.
            write_gguf_value(&mut buf, val);
        }

        // Calculate data offsets for tensors.
        let mut data_start = 0u64;
        let mut tensor_data_offsets = Vec::new();
        for (info, raw) in tensors {
            let _ = info;
            tensor_data_offsets.push(data_start);
            data_start += (raw.len() as u64).next_multiple_of(GGUF_DEFAULT_ALIGNMENT as u64);
        }

        // Write tensor info entries.
        for (i, (info, _raw)) in tensors.iter().enumerate() {
            // Name string.
            buf.extend_from_slice(&(info.name.len() as u64).to_le_bytes());
            buf.extend_from_slice(info.name.as_bytes());
            // n_dims.
            buf.extend_from_slice(&info.n_dims.to_le_bytes());
            // Shape.
            for &dim in &info.shape {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            // ggml_type.
            buf.extend_from_slice(&(info.ggml_type as u32).to_le_bytes());
            // Offset.
            buf.extend_from_slice(&tensor_data_offsets[i].to_le_bytes());
        }

        // Align to 32 bytes.
        let rem = buf.len() % GGUF_DEFAULT_ALIGNMENT;
        if rem != 0 {
            let pad = GGUF_DEFAULT_ALIGNMENT - rem;
            buf.extend(std::iter::repeat(0u8).take(pad));
        }

        // Write tensor data.
        for (_info, raw) in tensors {
            buf.extend_from_slice(raw);
            buf.resize(buf.len().next_multiple_of(GGUF_DEFAULT_ALIGNMENT), 0);
        }

        buf
    }

    fn write_gguf_value(buf: &mut Vec<u8>, val: &GgufValue) {
        match val {
            GgufValue::U32(v) => {
                buf.extend_from_slice(&(GgufMetaValueType::Uint32 as u32).to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufValue::Str(s) => {
                buf.extend_from_slice(&(GgufMetaValueType::String as u32).to_le_bytes());
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
            GgufValue::F32(v) => {
                buf.extend_from_slice(&(GgufMetaValueType::Float32 as u32).to_le_bytes());
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            _ => unimplemented!("test helper only supports U32, Str, F32"),
        }
    }

    /// New weights under the same header and size change the data samples; a rewrite
    /// in place changes the identity (modification time).
    #[test]
    fn identity_and_data_samples_follow_the_weights() {
        let n = 1 << 18; // 1 MB of f32
        let tensor = |fill: u8| {
            vec![(
                GgufTensorInfo { name: "w".into(), n_dims: 2, shape: vec![512, 512], ggml_type: GgmlType::F32, offset: 0 },
                vec![fill; n * 4],
            )]
        };
        let meta = vec![("general.architecture".into(), GgufValue::Str("llama".into()))];
        let dir = std::env::current_exe().unwrap().parent().unwrap().join(format!("gguf-identity-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (pa, pb) = (dir.join("a.gguf"), dir.join("b.gguf"));
        std::fs::write(&pa, build_gguf_v3(&meta, &tensor(1))).unwrap();
        std::fs::write(&pb, build_gguf_v3(&meta, &tensor(2))).unwrap();
        let (a, b) = (GgufFile::open(&pa).unwrap(), GgufFile::open(&pb).unwrap());
        assert_eq!(a.header_bytes(), b.header_bytes());
        assert_eq!(a.file_len(), b.file_len());
        let (sa, sb) = (a.data_samples(16, 4096), b.data_samples(16, 4096));
        assert_eq!(sa.len(), 16);
        assert!(sa.iter().all(|w| w.len() == 4096));
        assert_ne!(sa, sb, "other weights, same samples");
        assert_ne!(a.identity(), b.identity());
        // Small data region: one sample, the whole region.
        assert_eq!(a.data_samples(16, 1 << 20).len(), 1);
        // Rewrite in place with the same bytes and another modification time.
        let id = a.identity();
        drop(a);
        let f = std::fs::OpenOptions::new().write(true).open(&pa).unwrap();
        f.set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000)).unwrap();
        drop(f);
        let a2 = GgufFile::open(&pa).unwrap();
        assert_eq!(a2.identity().1, id.1, "same inode");
        assert_ne!(a2.identity(), id, "rewrite not seen");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parse_minimal_gguf() {
        let f32_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let tensors = vec![(
            GgufTensorInfo {
                name: "token_embd.weight".into(),
                n_dims: 2,
                shape: vec![2, 2],
                ggml_type: GgmlType::F32,
                offset: 0,
            },
            f32_data,
        )];

        let metadata = vec![
            ("general.architecture".into(), GgufValue::Str("llama".into())),
        ];

        let gguf_bytes = build_gguf_v3(&metadata, &tensors);
        let path = crate::test_scratch().join("iara_ckpt_test_gguf_minimal.gguf");
        std::fs::write(&path, &gguf_bytes).unwrap();

        let file = GgufFile::open(&path).unwrap();
        assert_eq!(file.version, 3);
        assert_eq!(file.len(), 1);
        assert_eq!(file.architecture(), Some("llama"));

        let info = &file.tensors["token_embd.weight"];
        assert_eq!(info.ggml_type, GgmlType::F32);
        assert_eq!(info.shape, vec![2, 2]);
        assert_eq!(info.num_elements(), 4);

        let raw = file.tensor_data("token_embd.weight").unwrap();
        assert_eq!(raw.len(), 16); // 4 × f32

        let values = dequantize_to_f32(raw, GgmlType::F32, 4).unwrap();
        assert_eq!(values, vec![1.0, 2.0, 3.0, 4.0]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn dequant_q4_0() {
        // Build a single Q4_0 block: scale=1.0 (f16 = 0x3C00), all nibbles = 8 (zero-centered).
        let mut block = vec![0u8; 18];
        // f16 for 1.0 = 0x3C00
        block[0] = 0x00;
        block[1] = 0x3C;
        // 16 data bytes: each byte = 0x88 means lo=8, hi=8 → both map to 0.
        for i in 0..16 {
            block[2 + i] = 0x88;
        }
        let values = dequantize_to_f32(&block, GgmlType::Q4_0, 32).unwrap();
        for &v in &values {
            assert!((v - 0.0).abs() < 1e-6, "expected 0.0, got {v}");
        }

        // Test asymmetric: lo=0 (→ -8), hi=15 (→ 7)
        block[2] = 0xF0; // lo nibble = 0 (val = -8), hi nibble = 15 (val = 7)
        let values = dequantize_to_f32(&block, GgmlType::Q4_0, 32).unwrap();
        assert!((values[0] - (-8.0)).abs() < 1e-6);
        assert!((values[16] - 7.0).abs() < 1e-6, "ggml puts the high nibble of byte 0 at element 16");
        assert_eq!(values[1], 0.0);
    }

    /// Undo [`quantize_f32_to_q4_0`]'s interleaved nibble order.
    fn dequant_interleaved(q4: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        for block in q4.chunks_exact(18) {
            let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            for b in &block[2..] {
                out.push(scale * ((b & 0x0F) as f32 - 8.0));
                out.push(scale * ((b >> 4) as f32 - 8.0));
            }
        }
        out
    }

    #[test]
    fn gguf_magic_matches_file_bytes() {
        assert_eq!(GGUF_MAGIC.to_le_bytes(), *b"GGUF");
    }

    #[test]
    fn dequant_q8_0() {
        // Build a single Q8_0 block: scale=0.5 (f16 = 0x3800), values = [1, -1, 2, -2, ...].
        let mut block = vec![0u8; 34];
        // f16 for 0.5 = 0x3800
        block[0] = 0x00;
        block[1] = 0x38;
        for i in 0..32 {
            block[2 + i] = if i % 2 == 0 {
                (i as i8 + 1) as u8
            } else {
                (-(i as i8)) as u8
            };
        }

        let values = dequantize_to_f32(&block, GgmlType::Q8_0, 32).unwrap();
        // values[0] = 0.5 * 1 = 0.5
        assert!((values[0] - 0.5).abs() < 1e-6);
        // values[1] = 0.5 * (-1) = -0.5
        assert!((values[1] - (-0.5)).abs() < 1e-6);
        // values[2] = 0.5 * 3 = 1.5
        assert!((values[2] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn dequant_f16() {
        let f16_data: Vec<u8> = [0x3C00u16, 0xBC00, 0x0000, 0x3800]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let values = dequantize_to_f32(&f16_data, GgmlType::F16, 4).unwrap();
        assert_eq!(values[0], 1.0);
        assert_eq!(values[1], -1.0);
        assert_eq!(values[2], 0.0);
        assert_eq!(values[3], 0.5);
    }

    #[test]
    fn dequant_bf16() {
        let bf16_data: Vec<u8> = [0x3F80u16, 0xBF80, 0x0000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let values = dequantize_to_f32(&bf16_data, GgmlType::BF16, 3).unwrap();
        assert_eq!(values[0], 1.0);
        assert_eq!(values[1], -1.0);
        assert_eq!(values[2], 0.0);
    }

    #[test]
    fn name_mapping() {
        assert_eq!(map_gguf_name("token_embd.weight"), Some("embed.weight".into()));
        assert_eq!(map_gguf_name("output_norm.weight"), Some("final_norm.weight".into()));
        assert_eq!(map_gguf_name("output.weight"), Some("lm_head.weight".into()));
        assert_eq!(map_gguf_name("blk.0.attn_q.weight"), Some("layers.0.attn.q.weight".into()));
        assert_eq!(map_gguf_name("blk.0.attn_k.weight"), Some("layers.0.attn.k.weight".into()));
        assert_eq!(map_gguf_name("blk.0.attn_v.weight"), Some("layers.0.attn.v.weight".into()));
        assert_eq!(map_gguf_name("blk.0.attn_output.weight"), Some("layers.0.attn.out.weight".into()));
        assert_eq!(map_gguf_name("blk.0.ffn_gate.weight"), Some("layers.0.mlp.gate.weight".into()));
        assert_eq!(map_gguf_name("blk.0.ffn_up.weight"), Some("layers.0.mlp.up.weight".into()));
        assert_eq!(map_gguf_name("blk.0.ffn_down.weight"), Some("layers.0.mlp.down.weight".into()));
        assert_eq!(map_gguf_name("blk.0.attn_norm.weight"), Some("layers.0.norm1.weight".into()));
        assert_eq!(map_gguf_name("blk.0.ffn_norm.weight"), Some("layers.0.norm2.weight".into()));
        assert_eq!(map_gguf_name("blk.23.attn_q.bias"), Some("layers.23.attn.q.bias".into()));
        assert_eq!(map_gguf_name("unknown.tensor"), None);
    }

    #[test]
    fn load_gguf_roundtrip() {
        let f32_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let tensors = vec![
            (
                GgufTensorInfo {
                    name: "token_embd.weight".into(),
                    n_dims: 2,
                    shape: vec![2, 3],
                    ggml_type: GgmlType::F32,
                    offset: 0,
                },
                f32_data.clone(),
            ),
            (
                GgufTensorInfo {
                    name: "output_norm.weight".into(),
                    n_dims: 1,
                    shape: vec![3],
                    ggml_type: GgmlType::F32,
                    offset: 0, // will be recalculated
                },
                [7.0f32, 8.0, 9.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        ];

        // Fix offsets.
        let mut fixed_tensors = Vec::new();
        let mut offset = 0u64;
        for (mut info, data) in tensors {
            info.offset = offset;
            offset += data.len() as u64;
            fixed_tensors.push((info, data));
        }

        let metadata = vec![
            ("general.architecture".into(), GgufValue::Str("qwen2".into())),
        ];

        let gguf_bytes = build_gguf_v3(&metadata, &fixed_tensors);
        let path = crate::test_scratch().join("iara_ckpt_test_gguf_roundtrip.gguf");
        std::fs::write(&path, &gguf_bytes).unwrap();

        let weights = load_gguf(path.to_str().unwrap()).unwrap();
        assert_eq!(weights.len(), 2);
        assert_eq!(weights["embed.weight"], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(weights["final_norm.weight"], vec![7.0, 8.0, 9.0]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn bad_magic() {
        let path = crate::test_scratch().join("iara_ckpt_test_gguf_badmagic.gguf");
        std::fs::write(&path, &[0u8; 32]).unwrap();
        assert!(GgufFile::open(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn q4_0_roundtrip_via_gguf_file() {
        // Build a GGUF with one Q4_0 tensor (32 elements = 1 block).
        let mut q4_block = vec![0u8; 18];
        // scale = 2.0 in f16 = 0x4000
        q4_block[0] = 0x00;
        q4_block[1] = 0x40;
        // All nibbles = 0x99 → lo=9(→1), hi=9(→1)
        for i in 0..16 {
            q4_block[2 + i] = 0x99;
        }

        let tensors = vec![(
            GgufTensorInfo {
                name: "blk.0.attn_q.weight".into(),
                n_dims: 1,
                shape: vec![32],
                ggml_type: GgmlType::Q4_0,
                offset: 0,
            },
            q4_block,
        )];
        let metadata = vec![];
        let gguf_bytes = build_gguf_v3(&metadata, &tensors);
        let path = crate::test_scratch().join("iara_ckpt_test_gguf_q4.gguf");
        std::fs::write(&path, &gguf_bytes).unwrap();

        let weights = load_gguf(path.to_str().unwrap()).unwrap();
        assert_eq!(weights.len(), 1);
        let w = &weights["layers.0.attn.q.weight"];
        assert_eq!(w.len(), 32);
        // nibble 9 - 8 = 1, scale = 2.0 → all values should be 2.0
        for &v in w {
            assert!((v - 2.0).abs() < 1e-5, "expected 2.0, got {v}");
        }

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn quantize_roundtrip_q4_0() {
        // 32 values: quantize then dequantize, check roundtrip error.
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();
        let q4 = quantize_f32_to_q4_0(&data);
        assert_eq!(q4.len(), 18); // 1 block = 18 bytes
        let recovered = dequant_interleaved(&q4);
        assert_eq!(recovered.len(), 32);
        // Q4_0 error should be bounded: max error ~ scale/2 where scale=absmax/7.
        let max_err: f32 = data.iter().zip(recovered.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.15, "roundtrip error too large: {max_err}");
    }

    #[test]
    fn quantize_zeros() {
        let data = vec![0.0f32; 64];
        let q4 = quantize_f32_to_q4_0(&data);
        assert_eq!(q4.len(), 36); // 2 blocks
        let recovered = dequant_interleaved(&q4);
        for &v in &recovered {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn q4_0_byte_count_correct() {
        assert_eq!(q4_0_byte_count(32), 18);
        assert_eq!(q4_0_byte_count(1024), 1024 / 32 * 18);
    }

    #[test]
    fn f32_to_f16_rounds_to_nearest_with_subnormals() {
        // Exhaustive over every f16: f16 -> f32 -> f16 is the identity (NaNs stay NaN).
        for b in 0..=u16::MAX {
            let f = f16_to_f32(b);
            let back = f32_to_f16(f);
            if f.is_nan() {
                assert!(f16_to_f32(back).is_nan());
            } else {
                assert_eq!(back, b, "{b:#06x} -> {f} -> {back:#06x}");
            }
        }
        // Midpoints round to even; values just above round up.
        let one = f16_to_f32(0x3C00);
        let ulp = f16_to_f32(0x3C01) - one;
        assert_eq!(f32_to_f16(one + ulp / 2.0), 0x3C00);
        assert_eq!(f32_to_f16(one + ulp * 1.5), 0x3C02);
        assert_eq!(f32_to_f16(one + ulp * 0.51), 0x3C01);
        // Subnormal range and the largest finite value.
        assert_eq!(f32_to_f16(5.96e-8), 0x0001);
        assert_eq!(f32_to_f16(3e-5), f32_to_f16(f16_to_f32(f32_to_f16(3e-5))));
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(1e-9), 0);
    }

    #[test]
    fn f32_to_f16_roundtrip() {
        // Test a few known values.
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        // Verify roundtrip for f16→f32.
        let val = 3.15f32;
        let bits = f32_to_f16(val);
        let recovered = f16_to_f32(bits);
        assert!((val - recovered).abs() < 0.01, "f16 roundtrip: {val} -> {recovered}");
    }
}
