//! qwen4-core: pure-Rust building blocks for a Qwen4-35B-A3B inference engine.
//!
//! This crate has no GPU code and no model weights. It holds the pieces that
//! are the same on every backend: config parsing, MoE top-k gating, the
//! hot-expert cache, the 1-layer-ahead predictor, and a minimal GGUF metadata
//! reader. The GPU forward pass lives in the mistral.rs fork (milestone M1).

pub mod cache;
pub mod config;
pub mod gguf;
pub mod predictor;
pub mod router;
pub mod trace;
