//! Minimal GGUF metadata + tensor-index reader (GGUF v3 only).
//!
//! Streams the header, metadata key-value pairs, and tensor info entries
//! without loading tensor weights into memory — essential for 28+ GB GGUF
//! files on a 16 GB RAM machine.
//!
//! Spec notes (GGUF v3, as implemented by llama.cpp's converter):
//! magic "GGUF", version u32, tensor count u64, metadata count u64, then
//! packed metadata KV entries (NO padding between KV entries): key string,
//! value-type u32, value. Value types:
//! 0=uint8 1=int8 2=uint16 3=int16 4=uint32 5=int32 6=float32 7=bool
//! 8=string 9=array 10=uint64 11=int64 12=float64.
//! Immediately following the metadata KV entries are `tensor_count` tensor
//! info entries: name string, n_dims u32, dims [u64; n_dims], ggml_type u32,
//! offset u64. Alignment padding (`general.alignment`, default 32) only
//! applies once after the tensor info table before tensor data.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<MetadataValue>),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
}

impl fmt::Display for MetadataValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MetadataValue::UInt8(v) => write!(f, "{}", v),
            MetadataValue::Int8(v) => write!(f, "{}", v),
            MetadataValue::UInt16(v) => write!(f, "{}", v),
            MetadataValue::Int16(v) => write!(f, "{}", v),
            MetadataValue::UInt32(v) => write!(f, "{}", v),
            MetadataValue::Int32(v) => write!(f, "{}", v),
            MetadataValue::Float32(v) => write!(f, "{}", v),
            MetadataValue::Bool(v) => write!(f, "{}", v),
            MetadataValue::Str(v) => write!(f, "\"{}\"", v),
            MetadataValue::Array(items) => {
                write!(f, "[")?;
                let limit = if items.len() > 8 { 4 } else { items.len() };
                for (i, item) in items.iter().take(limit).enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", item)?;
                }
                if items.len() > 8 {
                    write!(f, ", ... ({} items total)", items.len())?;
                }
                write!(f, "]")
            }
            MetadataValue::UInt64(v) => write!(f, "{}", v),
            MetadataValue::Int64(v) => write!(f, "{}", v),
            MetadataValue::Float64(v) => write!(f, "{}", v),
        }
    }
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            MetadataValue::UInt32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetadataValue::UInt8(v) => Some(*v as u64),
            MetadataValue::UInt16(v) => Some(*v as u64),
            MetadataValue::UInt32(v) => Some(*v as u64),
            MetadataValue::UInt64(v) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
    /// Byte offset in the GGUF file where tensor data begins (aligned to `general.alignment`, default 32).
    pub data_offset: u64,
}

impl GgufFile {
    /// e.g. "qwen4exp" for Qwen4-35B-A3B GGUF files.
    pub fn architecture(&self) -> Option<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
    }

    pub fn name(&self) -> Option<&str> {
        self.metadata.get("general.name").and_then(|v| v.as_str())
    }
}

const MAX_ARRAY_DEPTH: usize = 8;
const MAX_TENSOR_DIMS: u32 = 8;
const MAX_PREALLOC: usize = 4096;
const MAX_STRING_LEN: usize = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 1_000_000;
const MAX_KV_COUNT: u64 = 1_000_000;
const MAX_TENSOR_COUNT: u64 = 1_000_000;

#[derive(Debug)]
pub enum GgufError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    BadValueType(u32),
    BadUtf8,
    UnexpectedEof,
    LimitExceeded(String),
    Io(io::Error),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::TooShort => write!(f, "file too short for a GGUF header"),
            GgufError::BadMagic => write!(f, "not a GGUF file (bad magic)"),
            GgufError::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version {} (this reader takes v3)", v)
            }
            GgufError::BadValueType(t) => write!(f, "unknown metadata value type {}", t),
            GgufError::BadUtf8 => write!(f, "metadata string is not valid UTF-8"),
            GgufError::UnexpectedEof => write!(f, "unexpected end of file"),
            GgufError::LimitExceeded(msg) => write!(f, "GGUF limit exceeded: {}", msg),
            GgufError::Io(e) => write!(f, "I/O error reading GGUF: {}", e),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<io::Error> for GgufError {
    fn from(err: io::Error) -> Self {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            GgufError::UnexpectedEof
        } else {
            GgufError::Io(err)
        }
    }
}

struct CountingReader<R: Read> {
    inner: R,
    bytes_read: u64,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes_read += n as u64;
        Ok(n)
    }
}

struct Reader<R: Read> {
    inner: CountingReader<R>,
}

impl<R: Read> Reader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner: CountingReader {
                inner,
                bytes_read: 0,
            },
        }
    }

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_bytes::<8>()?))
    }

    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.read_bytes::<1>()?[0] as i8)
    }

    fn i16(&mut self) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.read_bytes::<8>()?))
    }

    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_bytes::<8>()?))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len_u64 = self.u64()?;
        let len = usize::try_from(len_u64)
            .ok()
            .filter(|&l| l <= MAX_STRING_LEN)
            .ok_or_else(|| {
                GgufError::LimitExceeded(format!(
                    "GGUF string length {} exceeds max {}",
                    len_u64, MAX_STRING_LEN
                ))
            })?;
        let mut buf = Vec::with_capacity(len.min(MAX_PREALLOC));
        let mut limited = (&mut self.inner).take(len as u64);
        limited.read_to_end(&mut buf)?;
        if buf.len() != len {
            return Err(GgufError::UnexpectedEof);
        }
        String::from_utf8(buf).map_err(|_| GgufError::BadUtf8)
    }

    fn value(&mut self, ty: u32, depth: usize) -> Result<MetadataValue, GgufError> {
        Ok(match ty {
            0 => MetadataValue::UInt8(self.u8()?),
            1 => MetadataValue::Int8(self.i8()?),
            2 => MetadataValue::UInt16(self.u16()?),
            3 => MetadataValue::Int16(self.i16()?),
            4 => MetadataValue::UInt32(self.u32()?),
            5 => MetadataValue::Int32(self.i32()?),
            6 => MetadataValue::Float32(self.f32()?),
            7 => MetadataValue::Bool(self.u8()? != 0),
            8 => MetadataValue::Str(self.string()?),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::LimitExceeded(format!(
                        "GGUF array nesting depth {} exceeds max {}",
                        depth + 1,
                        MAX_ARRAY_DEPTH
                    )));
                }
                let elem_ty = self.u32()?;
                let count = self.u64()?;
                if count > MAX_ARRAY_LEN {
                    return Err(GgufError::LimitExceeded(format!(
                        "GGUF array length {} exceeds max {}",
                        count, MAX_ARRAY_LEN
                    )));
                }
                let cap = usize::try_from(count).map_err(|_| GgufError::UnexpectedEof)?;
                let mut items = Vec::with_capacity(cap.min(MAX_PREALLOC));
                for _ in 0..count {
                    items.push(self.value(elem_ty, depth + 1)?);
                }
                MetadataValue::Array(items)
            }
            10 => MetadataValue::UInt64(self.u64()?),
            11 => MetadataValue::Int64(self.i64()?),
            12 => MetadataValue::Float64(self.f64()?),
            other => return Err(GgufError::BadValueType(other)),
        })
    }

    fn tensor_info(&mut self) -> Result<TensorInfo, GgufError> {
        let name = self.string()?;
        let n_dims = self.u32()?;
        if n_dims > MAX_TENSOR_DIMS {
            return Err(GgufError::LimitExceeded(format!(
                "tensor '{}' n_dims {} exceeds max {}",
                name, n_dims, MAX_TENSOR_DIMS
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(self.u64()?);
        }
        let ggml_type = self.u32()?;
        let offset = self.u64()?;
        Ok(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        })
    }
}

fn compute_data_offset(end_of_header: u64, alignment: u64) -> Result<u64, GgufError> {
    end_of_header
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or_else(|| {
            GgufError::LimitExceeded(format!(
                "data_offset overflow for end_of_header={} alignment={}",
                end_of_header, alignment
            ))
        })
}

/// Stream the header, metadata KVs, and tensor info table from any `Read`.
/// Tensor weight payloads are not read.
pub fn read_gguf_metadata_from_reader<R: Read>(reader: R) -> Result<GgufFile, GgufError> {
    let mut r = Reader::new(reader);
    let header = r.read_bytes::<24>().map_err(|e| match e {
        GgufError::UnexpectedEof => GgufError::TooShort,
        other => other,
    })?;
    if &header[0..4] != b"GGUF" {
        return Err(GgufError::BadMagic);
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let kv_count = u64::from_le_bytes(header[16..24].try_into().unwrap());

    if tensor_count > MAX_TENSOR_COUNT {
        return Err(GgufError::LimitExceeded(format!(
            "tensor_count {} exceeds max {}",
            tensor_count, MAX_TENSOR_COUNT
        )));
    }
    if kv_count > MAX_KV_COUNT {
        return Err(GgufError::LimitExceeded(format!(
            "kv_count {} exceeds max {}",
            kv_count, MAX_KV_COUNT
        )));
    }

    let mut metadata = HashMap::new();
    for _ in 0..kv_count {
        let key = r.string()?;
        let ty = r.u32()?;
        let value = r.value(ty, 0)?;
        metadata.insert(key, value);
    }

    let tensor_cap = usize::try_from(tensor_count).map_err(|_| GgufError::UnexpectedEof)?;
    let mut tensors = Vec::with_capacity(tensor_cap.min(MAX_PREALLOC));
    for _ in 0..tensor_count {
        tensors.push(r.tensor_info()?);
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .filter(|&a| a > 0)
        .unwrap_or(32);
    let end_of_header = r.inner.bytes_read;
    let data_offset = compute_data_offset(end_of_header, alignment)?;

    Ok(GgufFile {
        version,
        tensor_count,
        metadata,
        tensors,
        data_offset,
    })
}

/// Stream GGUF v3 header, metadata, and tensor info directly from a file path
/// using a 64 KiB buffered reader (safe for multi-GB GGUF files).
pub fn read_gguf_metadata_from_file(path: &Path) -> Result<GgufFile, GgufError> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(64 * 1024, file);
    read_gguf_metadata_from_reader(reader)
}

/// Read the header, metadata, and tensor info of a GGUF v3 byte slice.
pub fn read_gguf_metadata(bytes: &[u8]) -> Result<GgufFile, GgufError> {
    if bytes.len() < 24 {
        return Err(GgufError::TooShort);
    }
    read_gguf_metadata_from_reader(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn write_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn write_str(buf: &mut Vec<u8>, s: &str) {
        write_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }
    fn write_tensor(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
        write_str(buf, name);
        write_u32(buf, dims.len() as u32);
        for &d in dims {
            write_u64(buf, d);
        }
        write_u32(buf, ggml_type);
        write_u64(buf, offset);
    }

    fn synthetic_gguf() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3); // version
        write_u64(&mut buf, 2); // tensor count
        write_u64(&mut buf, 3); // kv count
        // Packed GGUF v3 KV entries (no padding between KV entries)
        // general.architecture = "qwen4exp"
        write_str(&mut buf, "general.architecture");
        write_u32(&mut buf, 8);
        write_str(&mut buf, "qwen4exp");
        // general.alignment = 32
        write_str(&mut buf, "general.alignment");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, 32);
        // general.name = "Qwen4-35B-A3B"
        write_str(&mut buf, "general.name");
        write_u32(&mut buf, 8);
        write_str(&mut buf, "Qwen4-35B-A3B");
        // Tensor info entries
        write_tensor(&mut buf, "blk.0.ffn_gate_inp.weight", &[2048, 256], 0, 0);
        write_tensor(&mut buf, "blk.1.ple.weight", &[248320, 2048], 8, 2097152);
        buf
    }

    #[test]
    fn parses_synthetic_header_and_tensors() {
        let bytes = synthetic_gguf();
        let file = read_gguf_metadata(&bytes).unwrap();
        assert_eq!(file.version, 3);
        assert_eq!(file.tensor_count, 2);
        assert_eq!(file.architecture(), Some("qwen4exp"));
        assert_eq!(file.name(), Some("Qwen4-35B-A3B"));
        assert_eq!(
            file.metadata.get("general.alignment"),
            Some(&MetadataValue::UInt32(32))
        );
        assert_eq!(file.tensors.len(), 2);
        assert_eq!(file.tensors[0].name, "blk.0.ffn_gate_inp.weight");
        assert_eq!(file.tensors[0].dims, vec![2048, 256]);
        assert_eq!(file.tensors[0].ggml_type, 0);
        assert_eq!(file.tensors[0].offset, 0);
        assert_eq!(file.tensors[1].name, "blk.1.ple.weight");
        assert_eq!(file.tensors[1].dims, vec![248320, 2048]);
        assert_eq!(file.tensors[1].ggml_type, 8);
        assert_eq!(file.tensors[1].offset, 2097152);
    }

    #[test]
    fn streams_via_buf_reader() {
        let bytes = synthetic_gguf();
        let reader = BufReader::new(Cursor::new(bytes));
        let file = read_gguf_metadata_from_reader(reader).unwrap();
        assert_eq!(file.architecture(), Some("qwen4exp"));
        assert_eq!(file.tensors.len(), 2);
    }

    #[test]
    fn truncates_large_array_display() {
        let items: Vec<MetadataValue> = (0..10).map(MetadataValue::UInt32).collect();
        let val = MetadataValue::Array(items);
        let formatted = format!("{}", val);
        assert_eq!(formatted, "[0, 1, 2, 3, ... (10 items total)]");

        let small: Vec<MetadataValue> = (0..3).map(MetadataValue::UInt32).collect();
        assert_eq!(format!("{}", MetadataValue::Array(small)), "[0, 1, 2]");
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = synthetic_gguf();
        bytes[0] = b'X';
        assert!(matches!(
            read_gguf_metadata(&bytes),
            Err(GgufError::BadMagic)
        ));
    }

    #[test]
    fn rejects_short_file() {
        assert!(matches!(
            read_gguf_metadata(b"GGUF"),
            Err(GgufError::TooShort)
        ));
        assert!(matches!(
            read_gguf_metadata_from_reader(Cursor::new(b"GGUF")),
            Err(GgufError::TooShort)
        ));
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut bytes = synthetic_gguf();
        bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            read_gguf_metadata(&bytes),
            Err(GgufError::UnsupportedVersion(2))
        ));
    }

    #[test]
    fn rejects_excessive_n_dims_and_array_nesting_and_overflow() {
        // 1. n_dims > 8
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3);
        write_u64(&mut buf, 1);
        write_u64(&mut buf, 0);
        write_str(&mut buf, "bad.tensor");
        write_u32(&mut buf, 9);
        assert!(matches!(
            read_gguf_metadata(&buf),
            Err(GgufError::LimitExceeded(_))
        ));

        // 2. array nesting depth > 8 (9 nested array headers)
        let mut deep = Vec::new();
        deep.extend_from_slice(b"GGUF");
        write_u32(&mut deep, 3);
        write_u64(&mut deep, 0);
        write_u64(&mut deep, 1);
        write_str(&mut deep, "deep.arr");
        write_u32(&mut deep, 9);
        for _ in 0..8 {
            write_u32(&mut deep, 9);
            write_u64(&mut deep, 1);
        }
        write_u32(&mut deep, 4);
        write_u64(&mut deep, 1);
        write_u32(&mut deep, 42);
        assert!(matches!(
            read_gguf_metadata(&deep),
            Err(GgufError::LimitExceeded(_))
        ));

        // 3. huge tensor_count / array count rejected safely without OOM
        let mut huge_tc = Vec::new();
        huge_tc.extend_from_slice(b"GGUF");
        write_u32(&mut huge_tc, 3);
        write_u64(&mut huge_tc, u64::MAX);
        write_u64(&mut huge_tc, 0);
        assert!(matches!(
            read_gguf_metadata(&huge_tc),
            Err(GgufError::LimitExceeded(_))
        ));

        // 4. checked_mul overflow in compute_data_offset
        assert!(matches!(
            compute_data_offset((1u64 << 63) + 100, (1u64 << 63) + 50),
            Err(GgufError::LimitExceeded(_))
        ));
    }
}
