//! Safetensors file reader with mmap and zero-copy tensor access.
//!
//! Format: `[8-byte u64 LE header_len][JSON header][raw tensor data]`
//!
//! The JSON header maps tensor names to `{dtype, shape, data_offsets}`.
//! Data offsets are relative to the start of the data section (byte 8 + header_len).

use crate::{CkptError, CkptResult};
use iara_tensor::DType;
use std::collections::HashMap;
use std::path::Path;

// ── Dtype handling ─────────────────────────────────────────────────────────

/// Dtype as stored in safetensors header JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SfDType {
    /// 32-bit IEEE 754 float (4 bytes per element).
    F32,
    /// Brain float 16 (2 bytes per element).
    BF16,
    /// IEEE 754 half precision (2 bytes per element).
    F16,
}

impl SfDType {
    /// Parse from safetensors dtype string.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "F32" => Some(SfDType::F32),
            "BF16" => Some(SfDType::BF16),
            "F16" => Some(SfDType::F16),
            _ => None,
        }
    }

    /// Bytes per element.
    pub const fn element_size(&self) -> usize {
        match self {
            SfDType::F32 => 4,
            SfDType::BF16 | SfDType::F16 => 2,
        }
    }

    /// Convert to iara-tensor [`DType`]. F16 has no equivalent and returns `None`.
    pub fn to_dtype(&self) -> Option<DType> {
        match self {
            SfDType::F32 => Some(DType::F32),
            SfDType::BF16 => Some(DType::BF16),
            SfDType::F16 => None,
        }
    }

    /// Safetensors dtype string for serialization.
    pub const fn as_str(&self) -> &'static str {
        match self {
            SfDType::F32 => "F32",
            SfDType::BF16 => "BF16",
            SfDType::F16 => "F16",
        }
    }
}

// ── Tensor info ────────────────────────────────────────────────────────────

/// Metadata for one tensor in a safetensors file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Element data type.
    pub dtype: SfDType,
    /// Shape dimensions.
    pub shape: Vec<usize>,
    /// Byte offset of the first byte (relative to data section start).
    pub data_start: usize,
    /// Byte offset past the last byte (relative to data section start).
    pub data_end: usize,
}

impl TensorInfo {
    /// Number of raw bytes.
    pub fn byte_len(&self) -> usize {
        self.data_end - self.data_start
    }

    /// Number of elements.
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }
}

// ── Mmap wrapper (libc) ───────────────────────────────────────────────────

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
        // SAFETY: fd is valid, len > 0, PROT_READ + MAP_PRIVATE is safe for
        // read-only access to file contents.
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
        // File descriptor can be closed now; the kernel keeps the mapping.
        Ok(Self {
            ptr: ptr as *mut u8,
            len,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for len bytes (from successful mmap), and the
        // mapping is read-only so no concurrent mutation.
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

// SAFETY: The mmap is read-only after construction; no interior mutability.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

// ── SafetensorsFile ────────────────────────────────────────────────────────

/// A memory-mapped safetensors file providing zero-copy access to tensor data.
pub struct SafetensorsFile {
    mmap: Mmap,
    tensors: HashMap<String, TensorInfo>,
    /// Absolute byte offset in the file where the data section begins.
    data_offset: usize,
}

impl SafetensorsFile {
    /// Open and parse a safetensors file.
    ///
    /// The file is memory-mapped; tensor data is not copied until accessed.
    pub fn open(path: &Path) -> CkptResult<Self> {
        let mmap = Mmap::open(path)?;
        let bytes = mmap.as_slice();

        if bytes.len() < 8 {
            return Err(CkptError::InvalidFormat(
                "file too small for header length".into(),
            ));
        }

        let header_len = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) as usize;

        // Contract: the header lies inside the file (no wrap-around on a hostile length).
        if header_len > bytes.len() - 8 {
            return Err(CkptError::InvalidFormat(format!(
                "header length ({header_len}) exceeds file size ({})",
                bytes.len()
            )));
        }

        let header_json = std::str::from_utf8(&bytes[8..8 + header_len])
            .map_err(|e| CkptError::InvalidFormat(format!("header is not valid UTF-8: {e}")))?;

        let tensors = parse_header(header_json)?;
        let data_offset = 8 + header_len;

        // Contract: every tensor's byte range lies inside the data section.
        for (name, info) in &tensors {
            if info.data_end > bytes.len() - data_offset {
                return Err(CkptError::InvalidFormat(format!(
                    "tensor '{name}' data range [{}, {}) exceeds file size {}",
                    data_offset + info.data_start,
                    data_offset + info.data_end,
                    bytes.len(),
                )));
            }
        }

        Ok(Self {
            mmap,
            tensors,
            data_offset,
        })
    }

    /// List all tensor names.
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Get metadata for a tensor by name.
    pub fn tensor_info(&self, name: &str) -> CkptResult<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| CkptError::TensorNotFound(name.into()))
    }

    /// Get raw tensor data as a byte slice (zero-copy from the mmap).
    pub fn tensor_data(&self, name: &str) -> CkptResult<&[u8]> {
        let info = self.tensor_info(name)?;
        let start = self.data_offset + info.data_start;
        let end = self.data_offset + info.data_end;
        Ok(&self.mmap.as_slice()[start..end])
    }

    /// Number of tensors in the file.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the file contains no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Total file size in bytes.
    pub fn file_size(&self) -> usize {
        self.mmap.len
    }
}

// ── Minimal JSON parser ────────────────────────────────────────────────────
//
// Hand-written recursive-descent parser for safetensors header JSON.
// Supports: objects, arrays, strings, integers, booleans, null.
// No external crate dependency.

#[derive(Debug)]
enum JVal {
    Obj(Vec<(String, JVal)>),
    Arr(Vec<JVal>),
    Str(String),
    Num(i64),
    /// A number with a fraction or an exponent: never a size or an offset.
    #[allow(dead_code)]
    Frac(f64),
    #[allow(dead_code)]
    Bool(bool),
    #[allow(dead_code)]
    Null,
}

/// Deepest nesting of objects and arrays accepted (a safetensors header needs 3).
const MAX_DEPTH: usize = 64;

struct JParser<'a> {
    src: &'a [u8],
    pos: usize,
    /// Objects and arrays open at `pos`.
    depth: usize,
}

impl<'a> JParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn eat(&mut self, expected: u8) -> CkptResult<()> {
        self.skip_ws();
        match self.peek() {
            Some(c) if c == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(c) => Err(CkptError::JsonParse(format!(
                "expected '{}', got '{}' at byte {}",
                expected as char, c as char, self.pos
            ))),
            None => Err(CkptError::JsonParse(format!(
                "expected '{}', got EOF at byte {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_string(&mut self) -> CkptResult<String> {
        self.skip_ws();
        self.eat(b'"')?;
        // Raw bytes first: the header is UTF-8 and a name may hold any character.
        let mut s: Vec<u8> = Vec::new();
        let push = |s: &mut Vec<u8>, c: char| s.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
        loop {
            if self.pos >= self.src.len() {
                return Err(CkptError::JsonParse("unterminated string".into()));
            }
            let c = self.src[self.pos];
            self.pos += 1;
            match c {
                b'"' => {
                    return String::from_utf8(s).map_err(|_| CkptError::JsonParse("string is not UTF-8".into()));
                }
                b'\\' => {
                    if self.pos >= self.src.len() {
                        return Err(CkptError::JsonParse("unterminated escape".into()));
                    }
                    let esc = self.src[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => s.push(b'"'),
                        b'\\' => s.push(b'\\'),
                        b'/' => s.push(b'/'),
                        b'b' => s.push(0x08),
                        b'f' => s.push(0x0c),
                        b'n' => s.push(b'\n'),
                        b'r' => s.push(b'\r'),
                        b't' => s.push(b'\t'),
                        b'u' => {
                            if self.pos + 4 > self.src.len() {
                                return Err(CkptError::JsonParse(
                                    "incomplete \\u escape".into(),
                                ));
                            }
                            let mut cp = self.hex4()?;
                            // A high surrogate takes the low one of the next escape.
                            if (0xD800..0xDC00).contains(&cp)
                                && self.src[self.pos..].starts_with(b"\\u")
                            {
                                self.pos += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(CkptError::JsonParse("unpaired surrogate".into()));
                                }
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            }
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| CkptError::JsonParse("unpaired surrogate".into()))?;
                            push(&mut s, ch);
                        }
                        _ => {
                            s.push(b'\\');
                            s.push(esc);
                        }
                    }
                }
                _ => s.push(c),
            }
        }
    }

    /// Four hex digits of a `\\u` escape.
    fn hex4(&mut self) -> CkptResult<u32> {
        let digits = self.src.get(self.pos..self.pos + 4)
            .ok_or_else(|| CkptError::JsonParse("incomplete \\u escape".into()))?;
        let mut v = 0u32;
        for &d in digits {
            v = v << 4 | (d as char).to_digit(16)
                .ok_or_else(|| CkptError::JsonParse("invalid \\u hex digits".into()))?;
        }
        self.pos += 4;
        Ok(v)
    }

    fn parse_number(&mut self) -> CkptResult<JVal> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        // Skip fractional part (safetensors header should not have floats in
        // tensor entries, but handle gracefully).
        let has_frac = self.pos < self.src.len() && self.src[self.pos] == b'.';
        if has_frac {
            self.pos += 1;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        // Skip exponent.
        if self.pos < self.src.len()
            && (self.src[self.pos] == b'e' || self.src[self.pos] == b'E')
        {
            self.pos += 1;
            if self.pos < self.src.len()
                && (self.src[self.pos] == b'+' || self.src[self.pos] == b'-')
            {
                self.pos += 1;
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| CkptError::JsonParse("invalid number bytes".into()))?;
        if has_frac || s.contains('e') || s.contains('E') {
            let f: f64 = s
                .parse()
                .map_err(|_| CkptError::JsonParse(format!("invalid float: {s}")))?;
            Ok(JVal::Frac(f))
        } else {
            s.parse::<i64>()
                .map(JVal::Num)
                .map_err(|_| CkptError::JsonParse(format!("invalid integer: {s}")))
        }
    }

    fn parse_value(&mut self) -> CkptResult<JVal> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object().map(JVal::Obj),
            Some(b'[') => self.parse_array().map(JVal::Arr),
            Some(b'"') => self.parse_string().map(JVal::Str),
            Some(b't') => {
                if self.src[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JVal::Bool(true))
                } else {
                    Err(CkptError::JsonParse(format!(
                        "unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(b'f') => {
                if self.src[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JVal::Bool(false))
                } else {
                    Err(CkptError::JsonParse(format!(
                        "unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(b'n') => {
                if self.src[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JVal::Null)
                } else {
                    Err(CkptError::JsonParse(format!(
                        "unexpected token at byte {}",
                        self.pos
                    )))
                }
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_number(),
            Some(c) => Err(CkptError::JsonParse(format!(
                "unexpected '{}' at byte {}",
                c as char, self.pos
            ))),
            None => Err(CkptError::JsonParse("unexpected EOF".into())),
        }
    }

    fn enter(&mut self) -> CkptResult<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(CkptError::JsonParse(format!("nesting deeper than {MAX_DEPTH}")));
        }
        Ok(())
    }

    fn parse_object(&mut self) -> CkptResult<Vec<(String, JVal)>> {
        self.enter()?;
        let r = self.parse_object_inner();
        self.depth -= 1;
        r
    }

    fn parse_array(&mut self) -> CkptResult<Vec<JVal>> {
        self.enter()?;
        let r = self.parse_array_inner();
        self.depth -= 1;
        r
    }

    fn parse_object_inner(&mut self) -> CkptResult<Vec<(String, JVal)>> {
        self.eat(b'{')?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(entries);
        }
        loop {
            let key = self.parse_string()?;
            self.skip_ws();
            self.eat(b':')?;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                    // Tolerate trailing comma.
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Ok(entries);
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(entries);
                }
                _ => {
                    return Err(CkptError::JsonParse(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array_inner(&mut self) -> CkptResult<Vec<JVal>> {
        self.eat(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                    // Tolerate trailing comma.
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Ok(items);
                    }
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => {
                    return Err(CkptError::JsonParse(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

// ── Header parsing ─────────────────────────────────────────────────────────

/// Parse safetensors header JSON into a map of tensor metadata.
fn parse_header(json: &str) -> CkptResult<HashMap<String, TensorInfo>> {
    let mut parser = JParser::new(json);
    let root = parser.parse_object()?;
    let mut tensors = HashMap::new();

    for (name, val) in root {
        // Skip the metadata entry.
        if name == "__metadata__" {
            continue;
        }
        // Contract: one entry per name (a map would silently keep only one).
        if tensors.contains_key(&name) {
            return Err(CkptError::JsonParse(format!("tensor '{name}' appears twice")));
        }

        let JVal::Obj(fields) = val else {
            return Err(CkptError::JsonParse(format!(
                "tensor '{name}' value is not an object"
            )));
        };

        let mut dtype_str: Option<String> = None;
        let mut shape: Option<Vec<usize>> = None;
        let mut data_offsets: Option<(usize, usize)> = None;

        for (key, fval) in fields {
            match key.as_str() {
                "dtype" => {
                    if let JVal::Str(s) = fval {
                        dtype_str = Some(s);
                    }
                }
                "shape" => {
                    if let JVal::Arr(arr) = fval {
                        let dims: CkptResult<Vec<usize>> = arr
                            .into_iter()
                            .map(|v| match v {
                                JVal::Num(n) if n >= 0 => Ok(n as usize),
                                JVal::Num(n) => Err(CkptError::JsonParse(format!(
                                    "negative shape dimension {n}"
                                ))),
                                _ => Err(CkptError::JsonParse(
                                    "shape element is not a number".into(),
                                )),
                            })
                            .collect();
                        shape = Some(dims?);
                    }
                }
                "data_offsets" => {
                    if let JVal::Arr(arr) = fval {
                        if arr.len() != 2 {
                            return Err(CkptError::JsonParse(format!(
                                "tensor '{name}': data_offsets needs 2 entries, has {}",
                                arr.len()
                            )));
                        }
                        let start = match &arr[0] {
                            JVal::Num(n) if *n >= 0 => *n as usize,
                            _ => {
                                return Err(CkptError::JsonParse(
                                    "data_offsets[0] is not a non-negative integer".into(),
                                ));
                            }
                        };
                        let end = match &arr[1] {
                            JVal::Num(n) if *n >= 0 => *n as usize,
                            _ => {
                                return Err(CkptError::JsonParse(
                                    "data_offsets[1] is not a non-negative integer".into(),
                                ));
                            }
                        };
                        data_offsets = Some((start, end));
                    }
                }
                _ => {} // ignore unknown fields
            }
        }

        let dtype_s = dtype_str.ok_or_else(|| {
            CkptError::JsonParse(format!("tensor '{name}' missing 'dtype'"))
        })?;
        let dtype = SfDType::parse(&dtype_s)
            .ok_or_else(|| CkptError::UnsupportedDtype(dtype_s.clone()))?;
        let shape = shape.ok_or_else(|| {
            CkptError::JsonParse(format!("tensor '{name}' missing 'shape'"))
        })?;
        let (data_start, data_end) = data_offsets.ok_or_else(|| {
            CkptError::JsonParse(format!("tensor '{name}' missing 'data_offsets'"))
        })?;
        // Contract: start <= end, and the range holds exactly the elements
        // the shape and type say (no overflow on hostile dimensions).
        let want = shape
            .iter()
            .try_fold(dtype.element_size(), |acc, &d| acc.checked_mul(d));
        if data_start > data_end || want != Some(data_end - data_start) {
            return Err(CkptError::InvalidFormat(format!(
                "tensor '{name}': data_offsets [{data_start}, {data_end}) do not hold shape {shape:?} of {}",
                dtype.as_str()
            )));
        }

        tensors.insert(
            name,
            TensorInfo {
                dtype,
                shape,
                data_start,
                data_end,
            },
        );
    }

    Ok(tensors)
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_header() {
        let json = r#"{
            "weight": {
                "dtype": "F32",
                "shape": [2, 3],
                "data_offsets": [0, 24]
            },
            "__metadata__": {"format": "pt"}
        }"#;
        let tensors = parse_header(json).unwrap();
        assert_eq!(tensors.len(), 1);
        let info = &tensors["weight"];
        assert_eq!(info.dtype, SfDType::F32);
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(info.data_start, 0);
        assert_eq!(info.data_end, 24);
    }

    #[test]
    fn parse_multi_tensor_header() {
        let json = r#"{
            "embed": {"dtype": "BF16", "shape": [100, 64], "data_offsets": [0, 12800]},
            "proj":  {"dtype": "F32",  "shape": [64, 64],  "data_offsets": [12800, 29184]}
        }"#;
        let tensors = parse_header(json).unwrap();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors["embed"].dtype, SfDType::BF16);
        assert_eq!(tensors["embed"].num_elements(), 6400);
        assert_eq!(tensors["proj"].dtype, SfDType::F32);
    }

    #[test]
    fn parse_f16_header() {
        let json = r#"{"w": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}"#;
        let tensors = parse_header(json).unwrap();
        assert_eq!(tensors["w"].dtype, SfDType::F16);
        assert!(tensors["w"].dtype.to_dtype().is_none());
    }

    #[test]
    fn parse_empty_header() {
        let tensors = parse_header("{}").unwrap();
        assert!(tensors.is_empty());
    }

    #[test]
    fn parse_metadata_only() {
        let json = r#"{"__metadata__": {"format": "pt", "version": "1"}}"#;
        let tensors = parse_header(json).unwrap();
        assert!(tensors.is_empty());
    }

    #[test]
    fn sfdtype_roundtrip() {
        for dt in [SfDType::F32, SfDType::BF16, SfDType::F16] {
            assert_eq!(SfDType::parse(dt.as_str()), Some(dt));
        }
    }

    #[test]
    fn open_roundtrip() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_sf_read.safetensors");

        // Build a safetensors file manually.
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let data_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let header = format!(
            r#"{{"test.weight":{{"dtype":"F32","shape":[2,3],"data_offsets":[0,{}]}}}}"#,
            data_bytes.len()
        );
        let header_bytes = header.as_bytes();
        let header_len = header_bytes.len() as u64;

        let mut file_data = Vec::new();
        file_data.extend_from_slice(&header_len.to_le_bytes());
        file_data.extend_from_slice(header_bytes);
        file_data.extend_from_slice(&data_bytes);
        std::fs::write(&path, &file_data).unwrap();

        // Read it back.
        let sf = SafetensorsFile::open(&path).unwrap();
        assert_eq!(sf.len(), 1);
        assert!(!sf.is_empty());

        let names = sf.tensor_names();
        assert!(names.contains(&"test.weight".to_string()));

        let info = sf.tensor_info("test.weight").unwrap();
        assert_eq!(info.dtype, SfDType::F32);
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(info.num_elements(), 6);
        assert_eq!(info.byte_len(), 24);

        let raw = sf.tensor_data("test.weight").unwrap();
        assert_eq!(raw.len(), 24);

        // Verify data values.
        let loaded: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(loaded, data);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn tensor_not_found() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_sf_notfound.safetensors");
        let header = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut file_data = Vec::new();
        file_data.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file_data.extend_from_slice(header.as_bytes());
        file_data.extend_from_slice(&[0u8; 4]);
        std::fs::write(&path, &file_data).unwrap();

        let sf = SafetensorsFile::open(&path).unwrap();
        assert!(sf.tensor_info("nonexistent").is_err());
        assert!(sf.tensor_data("nonexistent").is_err());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn file_too_small() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_sf_toosmall.safetensors");
        std::fs::write(&path, &[0u8; 4]).unwrap();
        assert!(SafetensorsFile::open(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn header_exceeds_file() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_sf_headerlarge.safetensors");
        // header_len says 1000 but file is only 16 bytes.
        let mut file_data = Vec::new();
        file_data.extend_from_slice(&1000u64.to_le_bytes());
        file_data.extend_from_slice(&[0u8; 8]);
        std::fs::write(&path, &file_data).unwrap();
        assert!(SafetensorsFile::open(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn bf16_tensor_data() {
        let dir = crate::test_scratch();
        let path = dir.join("iara_ckpt_test_sf_bf16.safetensors");

        // BF16 for [1.0, -1.0] = [0x3F80, 0xBF80]
        let bf16_bytes: Vec<u8> = vec![0x80, 0x3F, 0x80, 0xBF];
        let header = format!(
            r#"{{"w":{{"dtype":"BF16","shape":[2],"data_offsets":[0,{}]}}}}"#,
            bf16_bytes.len()
        );
        let header_bytes = header.as_bytes();

        let mut file_data = Vec::new();
        file_data.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_data.extend_from_slice(header_bytes);
        file_data.extend_from_slice(&bf16_bytes);
        std::fs::write(&path, &file_data).unwrap();

        let sf = SafetensorsFile::open(&path).unwrap();
        let info = sf.tensor_info("w").unwrap();
        assert_eq!(info.dtype, SfDType::BF16);
        assert_eq!(info.dtype.to_dtype(), Some(DType::BF16));

        let raw = sf.tensor_data("w").unwrap();
        assert_eq!(raw, &bf16_bytes);

        // Convert to f32.
        let values: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                iara_tensor::dtype::bf16_to_f32(bits)
            })
            .collect();
        assert_eq!(values[0], 1.0);
        assert_eq!(values[1], -1.0);

        std::fs::remove_file(&path).ok();
    }
}
