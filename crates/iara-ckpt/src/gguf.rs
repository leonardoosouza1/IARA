//! GGUF file reader — the binary format used by llama.cpp / ggml.
//!
//! Format overview:
//! ```text
//! [magic: u32 = 0x46554747 "GGUF"]
//! [version: u32 = 3]
//! [tensor_count: u64]
//! [metadata_kv_count: u64]
//! [metadata KV pairs...]
//! [tensor info entries...]
//! [alignment padding to GGUF_DEFAULT_ALIGNMENT]
//! [tensor data...]
//! ```
//!
//! Supports dequantization of Q4_0, Q4_1, Q8_0, Q4_K, Q6_K, F16, BF16, and F32 tensors
//! to host-side `Vec<f32>`.

use crate::{CkptError, CkptResult};
use std::collections::HashMap;
use std::path::Path;

/// Default GGUF alignment (from ggml).
const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// GGUF magic number: the bytes `G G U F` (47 47 55 46) read as a little-endian u32.
const GGUF_MAGIC: u32 = 0x4655_4747;

// ── GGML tensor types ────────────────────────────────────────────────────

/// Element types as stored in GGUF tensor info.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
}

impl GgmlType {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    /// Number of elements per quantization block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::I32 => 1,
            Self::F16 | Self::BF16 | Self::I16 => 1,
            Self::I8 => 1,
            Self::F64 | Self::I64 => 1,
            Self::Q4_0 | Self::Q4_1 => 32,
            Self::Q5_0 | Self::Q5_1 => 32,
            Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => 256,
            _ => 32,
        }
    }

    /// Bytes per block.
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
            Self::Q8_1 => 4 + 4 + 32,   // f32 scale + f32 min + 32 int8
            Self::Q2K => 256 / 16 + 256 / 4 + 2 + 2,
            Self::Q3K => 256 / 8 + 256 / 4 + 12 + 2,
            Self::Q4K => 2 + 2 + 12 + 256 / 2,
            Self::Q5K => 2 + 2 + 12 + 256 / 8 + 256 / 2,
            Self::Q6K => 256 / 2 + 256 / 4 + 256 / 16 + 2,
            Self::Q8K => 4 + 256 + 256 / 16 * 2,
            _ => 0,
        }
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
}

// ── Metadata value ───────────────────────────────────────────────────────

/// A parsed GGUF metadata value.
#[derive(Debug, Clone)]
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
    /// Try to get as u32.
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::U64(v) => Some(*v as u32),
            Self::I32(v) => Some(*v as u32),
            _ => None,
        }
    }

    /// Try to get as u64.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::U32(v) => Some(*v as u64),
            Self::I64(v) => Some(*v as u64),
            _ => None,
        }
    }

    /// Try to get as f32.
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// Try to get as string.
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
    /// Shape (GGUF stores in ggml order: row-major with dims reversed).
    pub shape: Vec<u64>,
    /// Element type.
    pub ggml_type: GgmlType,
    /// Byte offset of this tensor's data relative to the data section start.
    pub offset: u64,
}

impl GgufTensorInfo {
    /// Total number of elements.
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product::<u64>() as usize
    }

    /// Total bytes of this tensor's data.
    pub fn byte_size(&self) -> usize {
        let n_elem = self.num_elements();
        let bs = self.ggml_type.block_size();
        let ts = self.ggml_type.type_size();
        (n_elem / bs) * ts
    }
}

// ── Binary reader ────────────────────────────────────────────────────────

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> CkptResult<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(CkptError::InvalidFormat(format!(
                "unexpected EOF at byte {} (need {n} more bytes)",
                self.pos
            )));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> CkptResult<u8> {
        let b = self.read_bytes(1)?;
        Ok(b[0])
    }

    fn read_i8(&mut self) -> CkptResult<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> CkptResult<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> CkptResult<i16> {
        Ok(self.read_u16()? as i16)
    }

    fn read_u32(&mut self) -> CkptResult<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> CkptResult<i32> {
        Ok(self.read_u32()? as i32)
    }

    fn read_u64(&mut self) -> CkptResult<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> CkptResult<i64> {
        Ok(self.read_u64()? as i64)
    }

    fn read_f32(&mut self) -> CkptResult<f32> {
        let bits = self.read_u32()?;
        Ok(f32::from_bits(bits))
    }

    fn read_f64(&mut self) -> CkptResult<f64> {
        let bits = self.read_u64()?;
        Ok(f64::from_bits(bits))
    }

    fn read_bool(&mut self) -> CkptResult<bool> {
        Ok(self.read_u8()? != 0)
    }

    fn read_string(&mut self) -> CkptResult<String> {
        let len = self.read_u64()? as usize;
        if len > 1_000_000 {
            return Err(CkptError::InvalidFormat(format!(
                "string length {len} is suspiciously large"
            )));
        }
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| CkptError::InvalidFormat(format!("invalid UTF-8 string: {e}")))
    }

    fn read_gguf_value(&mut self) -> CkptResult<GgufValue> {
        let vtype = self.read_u32()?;
        self.read_typed_value(vtype)
    }

    fn read_typed_value(&mut self, vtype: u32) -> CkptResult<GgufValue> {
        let vt = GgufMetaValueType::from_u32(vtype).ok_or_else(|| {
            CkptError::InvalidFormat(format!("unknown metadata value type: {vtype}"))
        })?;
        match vt {
            GgufMetaValueType::Uint8 => Ok(GgufValue::U8(self.read_u8()?)),
            GgufMetaValueType::Int8 => Ok(GgufValue::I8(self.read_i8()?)),
            GgufMetaValueType::Uint16 => Ok(GgufValue::U16(self.read_u16()?)),
            GgufMetaValueType::Int16 => Ok(GgufValue::I16(self.read_i16()?)),
            GgufMetaValueType::Uint32 => Ok(GgufValue::U32(self.read_u32()?)),
            GgufMetaValueType::Int32 => Ok(GgufValue::I32(self.read_i32()?)),
            GgufMetaValueType::Float32 => Ok(GgufValue::F32(self.read_f32()?)),
            GgufMetaValueType::Bool => Ok(GgufValue::Bool(self.read_bool()?)),
            GgufMetaValueType::String => Ok(GgufValue::Str(self.read_string()?)),
            GgufMetaValueType::Uint64 => Ok(GgufValue::U64(self.read_u64()?)),
            GgufMetaValueType::Int64 => Ok(GgufValue::I64(self.read_i64()?)),
            GgufMetaValueType::Float64 => Ok(GgufValue::F64(self.read_f64()?)),
            GgufMetaValueType::Array => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()? as usize;
                if count > 10_000_000 {
                    return Err(CkptError::InvalidFormat(format!(
                        "array length {count} is suspiciously large"
                    )));
                }
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.read_typed_value(elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
        }
    }

    fn align_to(&mut self, alignment: usize) {
        let rem = self.pos % alignment;
        if rem != 0 {
            self.pos += alignment - rem;
        }
    }
}

// ── GgufFile ─────────────────────────────────────────────────────────────

/// A parsed GGUF file providing access to metadata and tensor data.
pub struct GgufFile {
    /// Raw file data (mmap'd).
    _mmap: Mmap,
    /// Pointer to the full file data for tensor reads.
    file_data: *const u8,
    file_len: usize,
    /// GGUF format version.
    pub version: u32,
    /// Metadata key-value pairs.
    pub metadata: HashMap<String, GgufValue>,
    /// Tensor info entries.
    pub tensors: HashMap<String, GgufTensorInfo>,
    /// Absolute byte offset where the tensor data section begins.
    data_offset: usize,
}

// SAFETY: Mmap is read-only after construction.
unsafe impl Send for GgufFile {}
unsafe impl Sync for GgufFile {}

/// Internal mmap wrapper (same pattern as safetensors.rs).
struct Mmap {
    ptr: *mut u8,
    len: usize,
}

impl Mmap {
    fn open(path: &Path) -> CkptResult<Self> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(CkptError::InvalidFormat("empty file".into()));
        }
        let fd = file.as_raw_fd();
        // SAFETY: fd is valid, len > 0, PROT_READ + MAP_PRIVATE is safe.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(CkptError::Io(std::io::Error::last_os_error()));
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for len bytes from successful mmap.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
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
    /// Open and parse a GGUF file.
    pub fn open(path: &Path) -> CkptResult<Self> {
        let mmap = Mmap::open(path)?;
        let data = mmap.as_slice();
        let file_data = data.as_ptr();
        let file_len = data.len();

        let mut r = BinReader::new(data);

        // Read and validate magic.
        let magic = r.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(CkptError::InvalidFormat(format!(
                "bad GGUF magic: 0x{magic:08X} (expected 0x{GGUF_MAGIC:08X})"
            )));
        }

        let version = r.read_u32()?;
        if version < 2 || version > 3 {
            return Err(CkptError::InvalidFormat(format!(
                "unsupported GGUF version: {version} (supported: 2, 3)"
            )));
        }

        let tensor_count = r.read_u64()? as usize;
        let metadata_kv_count = r.read_u64()? as usize;

        if tensor_count > 100_000 {
            return Err(CkptError::InvalidFormat(format!(
                "tensor count {tensor_count} is suspiciously large"
            )));
        }
        if metadata_kv_count > 100_000 {
            return Err(CkptError::InvalidFormat(format!(
                "metadata count {metadata_kv_count} is suspiciously large"
            )));
        }

        // Parse metadata.
        let mut metadata = HashMap::with_capacity(metadata_kv_count);
        for _ in 0..metadata_kv_count {
            let key = r.read_string()?;
            let value = r.read_gguf_value()?;
            metadata.insert(key, value);
        }

        // Determine alignment from metadata (default 32).
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT as u32) as usize;

        // Parse tensor info entries.
        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()?;
            let mut shape = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                shape.push(r.read_u64()?);
            }
            let ggml_type_raw = r.read_u32()?;
            let ggml_type = GgmlType::from_u32(ggml_type_raw).ok_or_else(|| {
                CkptError::UnsupportedDtype(format!("unknown ggml type: {ggml_type_raw}"))
            })?;
            let offset = r.read_u64()?;

            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    n_dims,
                    shape,
                    ggml_type,
                    offset,
                },
            );
        }

        // Align to find data section start.
        r.align_to(alignment);
        let data_offset = r.pos;

        Ok(Self {
            _mmap: mmap,
            file_data,
            file_len,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Get raw bytes for a tensor.
    pub fn tensor_data(&self, name: &str) -> CkptResult<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| CkptError::TensorNotFound(name.into()))?;

        // HI-10: use checked arithmetic on untrusted offsets to prevent
        // integer overflow that could lead to out-of-bounds reads.
        let offset_usize = usize::try_from(info.offset).map_err(|_| {
            CkptError::InvalidFormat(format!(
                "tensor '{name}' offset {} does not fit in usize",
                info.offset
            ))
        })?;
        let start = self.data_offset.checked_add(offset_usize).ok_or_else(|| {
            CkptError::InvalidFormat(format!(
                "tensor '{name}' data_offset + offset overflows \
                 (data_offset={}, offset={})",
                self.data_offset, info.offset
            ))
        })?;
        let byte_size = info.byte_size();
        let end = start.checked_add(byte_size).ok_or_else(|| {
            CkptError::InvalidFormat(format!(
                "tensor '{name}' start + byte_size overflows \
                 (start={start}, byte_size={byte_size})"
            ))
        })?;
        if end > self.file_len {
            return Err(CkptError::InvalidFormat(format!(
                "tensor '{name}' data [{start}..{end}) exceeds file size {}",
                self.file_len
            )));
        }
        // SAFETY: file_data is valid for file_len bytes; bounds checked above.
        Ok(unsafe { std::slice::from_raw_parts(self.file_data.add(start), byte_size) })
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

/// Dequantize a tensor's raw data to f32.
pub fn dequantize_to_f32(data: &[u8], ggml_type: GgmlType, n_elements: usize) -> CkptResult<Vec<f32>> {
    let mut out = vec![0.0f32; n_elements];

    match ggml_type {
        GgmlType::F32 => {
            if data.len() < n_elements * 4 {
                return Err(CkptError::InvalidFormat("F32 data too short".into()));
            }
            for (i, chunk) in data.chunks_exact(4).take(n_elements).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            if data.len() < n_elements * 2 {
                return Err(CkptError::InvalidFormat("F16 data too short".into()));
            }
            for (i, chunk) in data.chunks_exact(2).take(n_elements).enumerate() {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out[i] = f16_to_f32(bits);
            }
        }
        GgmlType::BF16 => {
            if data.len() < n_elements * 2 {
                return Err(CkptError::InvalidFormat("BF16 data too short".into()));
            }
            for (i, chunk) in data.chunks_exact(2).take(n_elements).enumerate() {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out[i] = iara_tensor::dtype::bf16_to_f32(bits);
            }
        }
        GgmlType::Q4_0 => {
            let block_size = 32;
            let type_size = 18; // 2 + 16
            let n_blocks = n_elements / block_size;
            if data.len() < n_blocks * type_size {
                return Err(CkptError::InvalidFormat("Q4_0 data too short".into()));
            }
            for b in 0..n_blocks {
                let block = &data[b * type_size..(b + 1) * type_size];
                dequant_q4_0_block(block, &mut out[b * block_size..(b + 1) * block_size]);
            }
        }
        GgmlType::Q4_1 => {
            let block_size = 32;
            let type_size = 20; // 2 + 2 + 16
            let n_blocks = n_elements / block_size;
            if data.len() < n_blocks * type_size {
                return Err(CkptError::InvalidFormat("Q4_1 data too short".into()));
            }
            for b in 0..n_blocks {
                let block = &data[b * type_size..(b + 1) * type_size];
                dequant_q4_1_block(block, &mut out[b * block_size..(b + 1) * block_size]);
            }
        }
        GgmlType::Q8_0 => {
            let block_size = 32;
            let type_size = 34; // 2 + 32
            let n_blocks = n_elements / block_size;
            if data.len() < n_blocks * type_size {
                return Err(CkptError::InvalidFormat("Q8_0 data too short".into()));
            }
            for b in 0..n_blocks {
                let block = &data[b * type_size..(b + 1) * type_size];
                dequant_q8_0_block(block, &mut out[b * block_size..(b + 1) * block_size]);
            }
        }
        GgmlType::Q4K | GgmlType::Q6K => {
            let type_size = ggml_type.type_size();
            let n_blocks = n_elements / 256;
            if n_elements % 256 != 0 || data.len() < n_blocks * type_size {
                return Err(CkptError::InvalidFormat(format!("{ggml_type:?} data too short or not a multiple of 256")));
            }
            for (block, o) in data.chunks_exact(type_size).zip(out.chunks_exact_mut(256)) {
                if ggml_type == GgmlType::Q4K {
                    dequant_q4k_block(block, o);
                } else {
                    dequant_q6k_block(block, o);
                }
            }
        }
        _ => {
            return Err(CkptError::UnsupportedDtype(format!(
                "dequantization not implemented for {:?}",
                ggml_type
            )));
        }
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
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;

    if exp == 255 {
        // Inf or NaN.
        if frac == 0 {
            return sign | 0x7C00;
        } else {
            return sign | 0x7C00 | ((frac >> 13) as u16).max(1);
        }
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        // Overflow → Inf.
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        // Underflow → zero (we don't need subnormals for quantization scales).
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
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
            data_start += raw.len() as u64;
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
        let path = std::env::temp_dir().join("iara_ckpt_test_gguf_minimal.gguf");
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
        let path = std::env::temp_dir().join("iara_ckpt_test_gguf_roundtrip.gguf");
        std::fs::write(&path, &gguf_bytes).unwrap();

        let weights = load_gguf(path.to_str().unwrap()).unwrap();
        assert_eq!(weights.len(), 2);
        assert_eq!(weights["embed.weight"], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(weights["final_norm.weight"], vec![7.0, 8.0, 9.0]);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn bad_magic() {
        let path = std::env::temp_dir().join("iara_ckpt_test_gguf_badmagic.gguf");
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
        let path = std::env::temp_dir().join("iara_ckpt_test_gguf_q4.gguf");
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
    fn f32_to_f16_roundtrip() {
        // Test a few known values.
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        // Verify roundtrip for f16→f32.
        let val = 3.14f32;
        let bits = f32_to_f16(val);
        let recovered = f16_to_f32(bits);
        assert!((val - recovered).abs() < 0.01, "f16 roundtrip: {val} -> {recovered}");
    }
}
