//! Kernel signatures read from the metadata of a compiled code object.
//!
//! The HIP module API takes kernel arguments as an untyped list of addresses:
//! one argument too many or in the wrong place makes the kernel read shifted
//! slots, without any error. The compiler records the parameter list of every
//! kernel in the code object (ELF note `NT_AMDGPU_METADATA`, MessagePack), so
//! [`signatures`] recovers it and the launch path can compare.

use crate::kernel::MAX_ARGS;

/// Parameter list of one kernel: a count and, per parameter (bit `i` =
/// parameter `i`), what it takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Signature {
    /// Number of explicit parameters.
    pub count: u32,
    /// Parameters that are device pointers.
    pub pointers: u32,
    /// Parameters passed by value that take at most 4 bytes.
    pub words: u32,
}

impl Signature {
    /// Short form for messages: `p` pointer, `w` 4-byte value, `?` other.
    pub fn describe(&self) -> String {
        (0..self.count)
            .map(|i| match (self.pointers >> i & 1, self.words >> i & 1) {
                (1, _) => 'p',
                (_, 1) => 'w',
                _ => '?',
            })
            .collect()
    }
}

/// Name and signature of every kernel in `image`: a code object (ELF) or an
/// uncompressed Clang offload bundle holding one.
pub fn signatures(image: &[u8]) -> Result<Vec<(String, Signature)>, String> {
    let note = metadata_note(device_elf(image)?)?;
    let root = Reader { data: note, pos: 0 }.value(0)?;
    let kernels = root.get("amdhsa.kernels").and_then(Value::array).ok_or("no kernel list in the metadata")?;
    kernels
        .iter()
        .map(|k| {
            let name = k.get(".name").and_then(Value::string).ok_or("kernel without a name")?;
            let params = k.get(".args").and_then(Value::array).unwrap_or(&[]);
            signature(params).map(|s| (name.to_string(), s)).map_err(|e| format!("kernel '{name}': {e}"))
        })
        .collect()
}

fn signature(params: &[Value]) -> Result<Signature, String> {
    let mut s = Signature::default();
    for p in params {
        let kind = p.get(".value_kind").and_then(Value::string).ok_or("parameter without a kind")?;
        if kind.starts_with("hidden_") {
            continue; // Filled in by the runtime.
        }
        let i = s.count;
        if i as usize >= MAX_ARGS {
            return Err(format!("more than {MAX_ARGS} parameters (raise kernel::MAX_ARGS)"));
        }
        match (kind, p.get(".size").and_then(Value::uint)) {
            ("global_buffer" | "dynamic_shared_pointer", _) => s.pointers |= 1 << i,
            ("by_value", Some(1..=4)) => s.words |= 1 << i,
            ("by_value", Some(5..=8)) => {}
            (kind, size) => {
                return Err(format!("parameter {i} ({kind}, {size:?} bytes) does not fit an argument slot"));
            }
        }
        s.count += 1;
    }
    Ok(s)
}

// ── Containers ──────────────────────────────────────────────────────────────

fn slice(d: &[u8], at: u64, len: u64) -> Result<&[u8], String> {
    let (at, len) = (at as usize, len as usize);
    at.checked_add(len).and_then(|end| d.get(at..end)).ok_or_else(|| "truncated code object".to_string())
}

fn uint(d: &[u8], at: u64, len: u64) -> Result<u64, String> {
    Ok(slice(d, at, len)?.iter().rev().fold(0, |v, &b| v << 8 | b as u64))
}

/// The device ELF inside an offload bundle, or `image` itself.
fn device_elf(image: &[u8]) -> Result<&[u8], String> {
    const BUNDLE: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";
    if image.starts_with(b"\x7fELF") {
        return Ok(image);
    }
    if !image.starts_with(BUNDLE) {
        return Err("neither an ELF nor an uncompressed offload bundle".into());
    }
    let mut at = BUNDLE.len() as u64 + 8;
    for _ in 0..uint(image, at - 8, 8)? {
        let (offset, size, id_len) = (uint(image, at, 8)?, uint(image, at + 8, 8)?, uint(image, at + 16, 8)?);
        let id = slice(image, at + 24, id_len)?;
        if size > 0 && id.windows(6).any(|w| w == b"amdgcn") {
            return slice(image, offset, size);
        }
        at += 24 + id_len;
    }
    Err("no amdgcn entry in the offload bundle".into())
}

/// Contents of the `NT_AMDGPU_METADATA` note of a 64-bit little-endian ELF.
fn metadata_note(elf: &[u8]) -> Result<&[u8], String> {
    const PT_NOTE: u64 = 4;
    const NT_AMDGPU_METADATA: u64 = 32;
    if !elf.starts_with(b"\x7fELF\x02\x01") {
        return Err("not a 64-bit little-endian ELF".into());
    }
    let (table, entry, entries) = (uint(elf, 32, 8)?, uint(elf, 54, 2)?, uint(elf, 56, 2)?);
    for header in (0..entries).map(|i| table + i * entry) {
        if uint(elf, header, 4)? != PT_NOTE {
            continue;
        }
        let notes = slice(elf, uint(elf, header + 8, 8)?, uint(elf, header + 32, 8)?)?;
        let mut at = 0;
        while at + 12 <= notes.len() as u64 {
            let (name, desc, kind) = (uint(notes, at, 4)?, uint(notes, at + 4, 4)?, uint(notes, at + 8, 4)?);
            let body = at + 12 + name.next_multiple_of(4);
            if kind == NT_AMDGPU_METADATA && slice(notes, at + 12, name)? == b"AMDGPU\0" {
                return slice(notes, body, desc);
            }
            at = body + desc.next_multiple_of(4);
        }
    }
    Err("no AMDGPU metadata note".into())
}

// ── MessagePack ─────────────────────────────────────────────────────────────

/// Decoded MessagePack value, reduced to what the metadata needs.
enum Value<'a> {
    Uint(u64),
    Str(&'a str),
    Array(Vec<Value<'a>>),
    Map(Vec<(Value<'a>, Value<'a>)>),
    Other,
}

impl<'a> Value<'a> {
    fn get(&self, key: &str) -> Option<&Value<'a>> {
        let Value::Map(m) = self else { return None };
        m.iter().find(|(k, _)| k.string() == Some(key)).map(|(_, v)| v)
    }
    fn array(&self) -> Option<&[Value<'a>]> {
        if let Value::Array(a) = self { Some(a) } else { None }
    }
    fn string(&self) -> Option<&'a str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    fn uint(&self) -> Option<u64> {
        if let Value::Uint(u) = self { Some(*u) } else { None }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: u64,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: u64) -> Result<&'a [u8], String> {
        let b = slice(self.data, self.pos, n)?;
        self.pos += n;
        Ok(b)
    }

    /// Big-endian unsigned integer of `n` bytes.
    fn number(&mut self, n: u64) -> Result<u64, String> {
        Ok(self.bytes(n)?.iter().fold(0, |v, &b| v << 8 | b as u64))
    }

    fn string(&mut self, n: u64) -> Result<Value<'a>, String> {
        std::str::from_utf8(self.bytes(n)?).map(Value::Str).map_err(|e| e.to_string())
    }

    fn array(&mut self, n: u64, depth: u32) -> Result<Value<'a>, String> {
        (0..n).map(|_| self.value(depth + 1)).collect::<Result<_, _>>().map(Value::Array)
    }

    fn map(&mut self, n: u64, depth: u32) -> Result<Value<'a>, String> {
        (0..n)
            .map(|_| Ok((self.value(depth + 1)?, self.value(depth + 1)?)))
            .collect::<Result<_, String>>()
            .map(Value::Map)
    }

    fn skip(&mut self, n: u64) -> Result<Value<'a>, String> {
        self.bytes(n).map(|_| Value::Other)
    }

    fn value(&mut self, depth: u32) -> Result<Value<'a>, String> {
        if depth > 32 {
            return Err("metadata nested too deeply".into());
        }
        let tag = self.number(1)?;
        match tag {
            0x00..=0x7f => Ok(Value::Uint(tag)),
            0x80..=0x8f => self.map(tag & 0x0f, depth),
            0x90..=0x9f => self.array(tag & 0x0f, depth),
            0xa0..=0xbf => self.string(tag & 0x1f),
            0xc4..=0xc6 => {
                let n = self.number(1 << (tag - 0xc4))?;
                self.skip(n)
            }
            0xca => self.skip(4),
            0xcb => self.skip(8),
            0xcc..=0xcf => self.number(1 << (tag - 0xcc)).map(Value::Uint),
            0xd0..=0xd3 => self.skip(1 << (tag - 0xd0)),
            0xd9..=0xdb => {
                let n = self.number(1 << (tag - 0xd9))?;
                self.string(n)
            }
            0xdc | 0xdd => {
                let n = self.number(2 << (tag - 0xdc))?;
                self.array(n, depth)
            }
            0xde | 0xdf => {
                let n = self.number(2 << (tag - 0xde))?;
                self.map(n, depth)
            }
            0xc0 | 0xc2 | 0xc3 | 0xe0..=0xff => Ok(Value::Other), // nil, bool, small negatives
            _ => Err(format!("unsupported MessagePack tag {tag:#x}")),
        }
    }
}
