//! Split-GGUF read-only memory-mapped weight loader.
//!
//! Opens Shard 1, discovers any sibling shards from `split.count`, memory-maps
//! each shard without copying weights into heap RAM, and exposes zero-copy
//! tensor/row/expert byte slices.

use crate::dequant::row_byte_size;
use crate::EngineError;
use memmap2::{Mmap, MmapOptions};
use qwen4_core::gguf::{read_gguf_metadata_from_file, GgufFile, MetadataValue, TensorInfo};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Metadata and byte location of one tensor inside a memory-mapped shard.
#[derive(Debug, Clone)]
pub struct MappedTensor {
    pub shard_idx: usize,
    pub info: TensorInfo,
    /// Absolute byte offset from the start of `shards[shard_idx]`.
    pub byte_offset: usize,
    /// Exact byte length of the packed tensor data.
    pub byte_len: usize,
}

/// Read-only memory-mapped view over a single- or multi-shard GGUF model.
pub struct SplitGgufMmap {
    shards: Vec<Mmap>,
    metadata: HashMap<String, MetadataValue>,
    tensors: HashMap<String, MappedTensor>,
}

fn shard_sibling_path(shard1_path: &Path, shard_idx: usize, split_count: usize) -> Result<PathBuf, EngineError> {
    if shard_idx == 0 {
        return Ok(shard1_path.to_path_buf());
    }
    let file_name = shard1_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| EngineError::SplitShardError("shard path has no UTF-8 file name".into()))?;
    let needle = format!("-{:05}-of-{:05}", 1, split_count);
    let replacement = format!("-{:05}-of-{:05}", shard_idx + 1, split_count);
    if !file_name.contains(&needle) {
        return Err(EngineError::SplitShardError(format!(
            "cannot derive shard {} of {} path from file name '{}': expected '{}' suffix",
            shard_idx + 1,
            split_count,
            file_name,
            needle
        )));
    }
    let sibling_name = file_name.replacen(&needle, &replacement, 1);
    let sibling_path = match shard1_path.parent() {
        Some(dir) => dir.join(sibling_name),
        None => PathBuf::from(sibling_name),
    };
    if !sibling_path.exists() {
        return Err(EngineError::SplitShardError(format!(
            "missing sibling GGUF shard: {}",
            sibling_path.display()
        )));
    }
    Ok(sibling_path)
}

fn tensor_byte_len(info: &TensorInfo) -> Result<usize, EngineError> {
    if info.dims.is_empty() || info.dims[0] == 0 {
        return Err(EngineError::InvalidShape(format!(
            "tensor '{}' has empty or zero dim[0] (dims={:?})",
            info.name, info.dims
        )));
    }
    let row_elems = usize::try_from(info.dims[0]).map_err(|_| {
        EngineError::InvalidShape(format!("tensor '{}' dim[0] exceeds usize", info.name))
    })?;
    let row_bytes = row_byte_size(info.ggml_type, row_elems)?;
    let mut num_rows: usize = 1;
    for &d in &info.dims[1..] {
        let d_usize = usize::try_from(d).map_err(|_| {
            EngineError::InvalidShape(format!("tensor '{}' dim exceeds usize", info.name))
        })?;
        num_rows = num_rows.checked_mul(d_usize).ok_or_else(|| {
            EngineError::InvalidShape(format!("tensor '{}' row count overflow", info.name))
        })?;
    }
    row_bytes.checked_mul(num_rows).ok_or_else(|| {
        EngineError::InvalidShape(format!("tensor '{}' byte length overflow", info.name))
    })
}

fn map_shard_read_only(path: &Path) -> Result<Mmap, EngineError> {
    let file = File::open(path)?;
    // SAFETY: GGUF weight files are treated as immutable read-only model assets
    // for the lifetime of the `SplitGgufMmap`.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    Ok(mmap)
}

fn index_shard(
    shard_idx: usize,
    gguf: &GgufFile,
    mmap_len: usize,
    tensors: &mut HashMap<String, MappedTensor>,
) -> Result<(), EngineError> {
    for info in &gguf.tensors {
        let abs_offset_u64 = gguf
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| EngineError::InvalidShape(format!("offset overflow for '{}'", info.name)))?;
        let byte_offset = usize::try_from(abs_offset_u64)
            .map_err(|_| EngineError::InvalidShape(format!("offset exceeds usize for '{}'", info.name)))?;
        let byte_len = tensor_byte_len(info)?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| EngineError::InvalidShape(format!("end offset overflow for '{}'", info.name)))?;
        if end > mmap_len {
            return Err(EngineError::InvalidShape(format!(
                "tensor '{}' range {}..{} exceeds shard {} size {}",
                info.name, byte_offset, end, shard_idx, mmap_len
            )));
        }
        if tensors.contains_key(&info.name) {
            return Err(EngineError::SplitShardError(format!(
                "duplicate tensor '{}' across GGUF shards",
                info.name
            )));
        }
        tensors.insert(
            info.name.clone(),
            MappedTensor {
                shard_idx,
                info: info.clone(),
                byte_offset,
                byte_len,
            },
        );
    }
    Ok(())
}

impl SplitGgufMmap {
    /// Open Shard 1 (or a single-file GGUF), auto-discover any sibling split
    /// shards in the same directory, memory-map all shards read-only, and index
    /// every tensor by name.
    pub fn open(shard1_path: &Path) -> Result<Self, EngineError> {
        let shard1_gguf = read_gguf_metadata_from_file(shard1_path)?;
        let split_count_u64 = shard1_gguf
            .metadata
            .get("split.count")
            .and_then(|v| v.as_u64())
            .unwrap_or(1);
        let split_count = usize::try_from(split_count_u64)
            .ok()
            .filter(|&c| c > 0 && c <= 1024)
            .ok_or_else(|| {
                EngineError::SplitShardError(format!("invalid split.count {}", split_count_u64))
            })?;
        if let Some(split_no) = shard1_gguf.metadata.get("split.no").and_then(|v| v.as_u64()) {
            if split_no != 0 {
                return Err(EngineError::SplitShardError(format!(
                    "expected shard 1 to have split.no = 0, got {}",
                    split_no
                )));
            }
        }

        let expected_total_tensors = shard1_gguf
            .metadata
            .get("split.tensors.count")
            .and_then(|v| v.as_u64());

        let mut shards = Vec::with_capacity(split_count);
        let mut tensors = HashMap::new();

        let shard1_mmap = map_shard_read_only(shard1_path)?;
        index_shard(0, &shard1_gguf, shard1_mmap.len(), &mut tensors)?;
        shards.push(shard1_mmap);

        for shard_idx in 1..split_count {
            let sibling_path = shard_sibling_path(shard1_path, shard_idx, split_count)?;
            let sibling_gguf = read_gguf_metadata_from_file(&sibling_path)?;
            if let Some(split_no) = sibling_gguf.metadata.get("split.no").and_then(|v| v.as_u64()) {
                if split_no != shard_idx as u64 {
                    return Err(EngineError::SplitShardError(format!(
                        "shard '{}' has split.no = {}, expected {}",
                        sibling_path.display(),
                        split_no,
                        shard_idx
                    )));
                }
            }
            let sibling_mmap = map_shard_read_only(&sibling_path)?;
            index_shard(shard_idx, &sibling_gguf, sibling_mmap.len(), &mut tensors)?;
            shards.push(sibling_mmap);
        }

        if let Some(expected) = expected_total_tensors {
            if tensors.len() as u64 != expected {
                return Err(EngineError::SplitShardError(format!(
                    "indexed {} tensors across {} shards, but split.tensors.count = {}",
                    tensors.len(),
                    split_count,
                    expected
                )));
            }
        }

        Ok(Self {
            shards,
            metadata: shard1_gguf.metadata,
            tensors,
        })
    }

    pub fn metadata(&self) -> &HashMap<String, MetadataValue> {
        &self.metadata
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn get_tensor(&self, name: &str) -> Result<&MappedTensor, EngineError> {
        self.tensors
            .get(name)
            .ok_or_else(|| EngineError::TensorNotFound(name.to_string()))
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    /// Return the zero-copy packed byte slice for the entire tensor `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], EngineError> {
        let entry = self.get_tensor(name)?;
        let shard = &self.shards[entry.shard_idx];
        Ok(&shard[entry.byte_offset..entry.byte_offset + entry.byte_len])
    }

    /// Return the zero-copy packed byte slice for row `row_idx` of tensor `name`
    /// (where each row has `dims[0]` elements, and total rows is `product(dims[1..])`).
    pub fn row_bytes(&self, name: &str, row_idx: usize) -> Result<&[u8], EngineError> {
        self.slice_rows_bytes(name, row_idx, 1)
    }

    /// Return a contiguous zero-copy slice of `num_rows` rows starting at `start_row`
    /// (useful for slicing a single MoE expert out of `ffn_{gate,up,down}_exps.weight`).
    pub fn slice_rows_bytes(
        &self,
        name: &str,
        start_row: usize,
        num_rows: usize,
    ) -> Result<&[u8], EngineError> {
        let entry = self.get_tensor(name)?;
        if entry.info.dims.is_empty() || entry.info.dims[0] == 0 {
            return Err(EngineError::InvalidShape(format!(
                "tensor '{}' has empty or zero dim[0]",
                name
            )));
        }
        let row_elems = usize::try_from(entry.info.dims[0]).map_err(|_| {
            EngineError::InvalidShape(format!("tensor '{}' dim[0] exceeds usize", name))
        })?;
        let row_bytes = row_byte_size(entry.info.ggml_type, row_elems)?;
        if row_bytes == 0 {
            return Err(EngineError::InvalidShape(format!(
                "tensor '{}' has zero row byte size",
                name
            )));
        }
        let total_rows = entry.byte_len / row_bytes;
        let end_row = start_row.checked_add(num_rows).ok_or_else(|| {
            EngineError::InvalidShape(format!("row range overflow for '{}'", name))
        })?;
        if end_row > total_rows {
            return Err(EngineError::InvalidShape(format!(
                "row slice {}..{} out of bounds for '{}' ({} rows)",
                start_row, end_row, name, total_rows
            )));
        }
        let start_off = start_row.checked_mul(row_bytes).ok_or_else(|| {
            EngineError::InvalidShape(format!("row offset overflow for '{}'", name))
        })?;
        let start = entry.byte_offset.checked_add(start_off).ok_or_else(|| {
            EngineError::InvalidShape(format!("byte offset overflow for '{}'", name))
        })?;
        let len = num_rows.checked_mul(row_bytes).ok_or_else(|| {
            EngineError::InvalidShape(format!("row len overflow for '{}'", name))
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            EngineError::InvalidShape(format!("slice end overflow for '{}'", name))
        })?;
        Ok(&self.shards[entry.shard_idx][start..end])
    }

    /// Return the zero-copy packed byte slice for `expert_idx` in a 3D MoE
    /// tensor (`dims = [cols, rows, num_experts]`, e.g. `ffn_gate_exps.weight`).
    pub fn expert_bytes(&self, name: &str, expert_idx: usize) -> Result<&[u8], EngineError> {
        let entry = self.get_tensor(name)?;
        if entry.info.dims.len() != 3 {
            return Err(EngineError::InvalidShape(format!(
                "tensor '{}' is not 3D (dims={:?})",
                name, entry.info.dims
            )));
        }
        let expert_rows = usize::try_from(entry.info.dims[1]).map_err(|_| {
            EngineError::InvalidShape(format!("tensor '{}' dim[1] exceeds usize", name))
        })?;
        let num_experts = usize::try_from(entry.info.dims[2]).map_err(|_| {
            EngineError::InvalidShape(format!("tensor '{}' dim[2] exceeds usize", name))
        })?;
        if expert_idx >= num_experts {
            return Err(EngineError::InvalidShape(format!(
                "expert_idx {} out of bounds for '{}' ({} experts)",
                expert_idx, name, num_experts
            )));
        }
        let start_row = expert_idx.checked_mul(expert_rows).ok_or_else(|| {
            EngineError::InvalidShape(format!("expert row offset overflow for '{}'", name))
        })?;
        self.slice_rows_bytes(name, start_row, expert_rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::{
        dequantize_row, GGML_TYPE_F32, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL,
    };
    use std::io::Write;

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

    fn build_synthetic_split_shard(
        split_no: u32,
        split_count: u32,
        total_tensors: u32,
        tensor_name: &str,
        dims: &[u64],
        data: &[u8],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3); // version
        write_u64(&mut buf, 1); // tensor_count in this shard
        write_u64(&mut buf, 3); // kv_count

        write_str(&mut buf, "split.count");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, split_count);

        write_str(&mut buf, "split.no");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, split_no);

        write_str(&mut buf, "split.tensors.count");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, total_tensors);

        write_str(&mut buf, tensor_name);
        write_u32(&mut buf, dims.len() as u32);
        for &d in dims {
            write_u64(&mut buf, d);
        }
        write_u32(&mut buf, GGML_TYPE_F32);
        write_u64(&mut buf, 0);

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(data);
        buf
    }

    #[test]
    fn opens_two_synthetic_shards_and_slices_rows() {
        let dir = std::env::temp_dir().join(format!("qwen4_mmap_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("test-model-00001-of-00002.gguf");
        let p2 = dir.join("test-model-00002-of-00002.gguf");

        let mut data1 = Vec::new();
        for v in [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            data1.extend_from_slice(&v.to_le_bytes());
        }
        let mut data2 = Vec::new();
        for v in [10.0_f32, 20.0, 30.0, 40.0] {
            data2.extend_from_slice(&v.to_le_bytes());
        }

        let b1 = build_synthetic_split_shard(0, 2, 2, "t1.weight", &[3, 2], &data1);
        let b2 = build_synthetic_split_shard(1, 2, 2, "t2.weight", &[2, 2], &data2);
        File::create(&p1).unwrap().write_all(&b1).unwrap();
        File::create(&p2).unwrap().write_all(&b2).unwrap();

        let mmap = SplitGgufMmap::open(&p1).unwrap();
        assert_eq!(mmap.shard_count(), 2);
        assert_eq!(mmap.tensor_count(), 2);
        assert_eq!(mmap.tensor_bytes("t1.weight").unwrap(), data1.as_slice());
        assert_eq!(mmap.tensor_bytes("t2.weight").unwrap(), data2.as_slice());

        let mut row1 = [0.0_f32; 3];
        dequantize_row(GGML_TYPE_F32, mmap.row_bytes("t1.weight", 1).unwrap(), &mut row1).unwrap();
        assert_eq!(row1, [4.0, 5.0, 6.0]);

        let mut row0_t2 = [0.0_f32; 2];
        dequantize_row(GGML_TYPE_F32, mmap.row_bytes("t2.weight", 0).unwrap(), &mut row0_t2).unwrap();
        assert_eq!(row0_t2, [10.0, 20.0]);

        drop(mmap);
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn rejects_zero_dim0_without_div_zero() {
        let info = TensorInfo {
            name: "zero.weight".to_string(),
            dims: vec![0, 4],
            ggml_type: GGML_TYPE_F32,
            offset: 0,
        };
        assert!(matches!(
            tensor_byte_len(&info),
            Err(EngineError::InvalidShape(_))
        ));
    }

    #[test]
    #[ignore = "requires 28.7 GB Qwen4-35B-A3B GGUF shards on disk"]
    fn real_qwen4_gguf_mmap_and_dequant_smoke() {
        let shard1 = Path::new(r"C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        assert!(shard1.exists(), "missing shard 1 at {}", shard1.display());

        let mmap = SplitGgufMmap::open(shard1).expect("open split GGUF mmap");
        assert_eq!(mmap.shard_count(), 2);
        assert_eq!(mmap.tensor_count(), 912);

        let checks = [
            ("token_embd.weight", GGML_TYPE_IQ4_NL),
            ("per_layer_token_embd.weight", GGML_TYPE_IQ4_NL),
            ("blk.0.ffn_gate_exps.weight", GGML_TYPE_IQ3_XXS),
            ("blk.0.ffn_down_exps.weight", GGML_TYPE_IQ3_S),
        ];
        for (name, expected_ty) in checks {
            let info = &mmap.get_tensor(name).expect("tensor present").info;
            assert_eq!(
                info.ggml_type, expected_ty,
                "unexpected ggml_type for {}",
                name
            );
            let row = mmap.row_bytes(name, 0).expect("row 0 bytes");
            let mut dst = vec![0.0_f32; info.dims[0] as usize];
            dequantize_row(info.ggml_type, row, &mut dst).expect("dequantize row 0");
            assert!(
                dst.iter().all(|v| v.is_finite()),
                "non-finite value in dequantized row 0 of {}",
                name
            );
            assert!(
                dst.iter().any(|&v| v != 0.0),
                "unexpected all-zero row 0 in {}",
                name
            );
        }
    }
}
