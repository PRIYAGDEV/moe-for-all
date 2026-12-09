//! qwen4-engine: split-GGUF memory-mapped weight loader and ggml dequantizers
//! for Qwen4-35B-A3B.

#[cfg(feature = "cuda")]
pub mod cuda_backend;
pub mod dequant;
pub mod gguf_mmap;
pub mod llama_arch;
pub mod model;
pub mod mtp;
pub mod prefetch;
pub mod ram_cache;
pub mod registry;
pub mod tokenizer;

use qwen4_core::gguf::GgufError;
use std::fmt;
use std::io;

/// Errors returned by `qwen4-engine` weight loading and dequantization.
#[derive(Debug)]
pub enum EngineError {
    Io(io::Error),
    Gguf(GgufError),
    Candle(candle_core::Error),
    TensorNotFound(String),
    UnsupportedDequantType(u32),
    InvalidShape(String),
    SplitShardError(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Io(e) => write!(f, "I/O error: {}", e),
            EngineError::Gguf(e) => write!(f, "GGUF error: {}", e),
            EngineError::Candle(e) => write!(f, "candle error: {}", e),
            EngineError::TensorNotFound(name) => write!(f, "tensor not found: {}", name),
            EngineError::UnsupportedDequantType(ty) => {
                write!(f, "unsupported ggml dequantization type: {}", ty)
            }
            EngineError::InvalidShape(msg) => write!(f, "invalid tensor shape/buffer: {}", msg),
            EngineError::SplitShardError(msg) => write!(f, "split GGUF shard error: {}", msg),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<io::Error> for EngineError {
    fn from(err: io::Error) -> Self {
        EngineError::Io(err)
    }
}

impl From<GgufError> for EngineError {
    fn from(err: GgufError) -> Self {
        EngineError::Gguf(err)
    }
}

impl From<candle_core::Error> for EngineError {
    fn from(err: candle_core::Error) -> Self {
        EngineError::Candle(err)
    }
}
