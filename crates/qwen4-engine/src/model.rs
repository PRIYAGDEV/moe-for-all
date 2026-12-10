//! Pure-Rust inference runtime for `qwen4exp` (`Qwen4-35B-A3B`).
//!
//! Keeps all GGUF weights memory-mapped via `SplitGgufMmap` (zero full-matrix
//! copies in RAM) and executes all 40 decoder layers (30 Gated DeltaNet + 10 QSA
//! + Layer-1 PLE + 4-stream Hyper-Connections + 256-expert top-8 MoE + shared
//! expert) strictly following `docs/qwen4exp-spec.md`.

use crate::dequant::{
    dequantize_row, expert_slice_bytes, matvec2_quantized, matvec2_quantized_serial,
    matvec_quantized, matvec_quantized_serial, row_byte_size, GGML_TYPE_Q8_0,
};
use crate::gguf_mmap::SplitGgufMmap;
use crate::mtp::{DraftVocabSet, MtpDraftHead, MtpState};
use crate::prefetch::ExpertCacheManager;
use crate::ram_cache::WarmRamExpertCache;
use crate::tokenizer::GgufTokenizer;
use crate::EngineError;
use qwen4_core::gguf::MetadataValue;
use qwen4_core::router::topk_gating;
use qwen4_core::trace::{ExpertTraceRecord, TraceWriter};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[cfg(feature = "cuda")]
pub use crate::cuda_backend::CudaRuntime;
#[cfg(not(feature = "cuda"))]
pub struct CudaRuntime;

const DEFAULT_MAX_CTX: usize = 4096;

/// Architectural hyperparameters loaded dynamically from `qwen4exp.*` GGUF metadata.
#[derive(Debug, Clone)]
pub struct Qwen4HyperParams {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub recurrent_layers: Vec<bool>,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_group_count: usize,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_time_step_rank: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ff_len: usize,
    pub shared_ff_len: usize,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
}

fn meta_u64(meta: &HashMap<String, MetadataValue>, key: &str) -> Result<u64, EngineError> {
    meta.get(key)
        .and_then(|v| match v {
            MetadataValue::UInt8(x) => Some(*x as u64),
            MetadataValue::UInt16(x) => Some(*x as u64),
            MetadataValue::UInt32(x) => Some(*x as u64),
            MetadataValue::UInt64(x) => Some(*x),
            MetadataValue::Int8(x) if *x >= 0 => Some(*x as u64),
            MetadataValue::Int16(x) if *x >= 0 => Some(*x as u64),
            MetadataValue::Int32(x) if *x >= 0 => Some(*x as u64),
            MetadataValue::Int64(x) if *x >= 0 => Some(*x as u64),
            _ => None,
        })
        .ok_or_else(|| EngineError::InvalidShape(format!("missing/invalid u64 metadata: {}", key)))
}

fn meta_f32(meta: &HashMap<String, MetadataValue>, key: &str) -> Result<f32, EngineError> {
    meta.get(key)
        .and_then(|v| match v {
            MetadataValue::Float32(x) => Some(*x),
            MetadataValue::Float64(x) => Some(*x as f32),
            MetadataValue::UInt32(x) => Some(*x as f32),
            MetadataValue::UInt64(x) => Some(*x as f32),
            _ => None,
        })
        .ok_or_else(|| EngineError::InvalidShape(format!("missing/invalid f32 metadata: {}", key)))
}

fn meta_u64_vec(meta: &HashMap<String, MetadataValue>, key: &str) -> Result<Vec<u64>, EngineError> {
    let Some(MetadataValue::Array(items)) = meta.get(key) else {
        return Err(EngineError::InvalidShape(format!(
            "missing/invalid array metadata: {}",
            key
        )));
    };
    items
        .iter()
        .map(|v| match v {
            MetadataValue::UInt8(x) => Ok(*x as u64),
            MetadataValue::UInt16(x) => Ok(*x as u64),
            MetadataValue::UInt32(x) => Ok(*x as u64),
            MetadataValue::UInt64(x) => Ok(*x),
            MetadataValue::Int64(x) if *x >= 0 => Ok(*x as u64),
            MetadataValue::Int32(x) if *x >= 0 => Ok(*x as u64),
            _ => Err(EngineError::InvalidShape(format!(
                "non-integer item in metadata array: {}",
                key
            ))),
        })
        .collect()
}

fn meta_bool_vec(meta: &HashMap<String, MetadataValue>, key: &str) -> Result<Vec<bool>, EngineError> {
    let Some(MetadataValue::Array(items)) = meta.get(key) else {
        return Err(EngineError::InvalidShape(format!(
            "missing/invalid bool array metadata: {}",
            key
        )));
    };
    items
        .iter()
        .map(|v| match v {
            MetadataValue::Bool(b) => Ok(*b),
            _ => Err(EngineError::InvalidShape(format!(
                "non-bool item in metadata array: {}",
                key
            ))),
        })
        .collect()
}

impl Qwen4HyperParams {
    pub fn from_mmap(mmap: &SplitGgufMmap) -> Result<Self, EngineError> {
        let meta = mmap.metadata();
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen4exp");
        if arch != "qwen4exp" {
            return Err(EngineError::InvalidShape(format!(
                "expected architecture 'qwen4exp', got '{}'",
                arch
            )));
        }

        let block_count = meta_u64(meta, "qwen4exp.block_count")? as usize;
        let mtp_layers = meta_u64(meta, "qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        let num_layers = block_count.saturating_sub(mtp_layers);
        let token_embd = mmap.get_tensor("token_embd.weight")?;
        let vocab_size = token_embd.info.dims[1] as usize;

        let mut recurrent_layers = meta_bool_vec(meta, "qwen4exp.attention.recurrent_layers")?;
        recurrent_layers.truncate(num_layers);
        if recurrent_layers.len() != num_layers {
            return Err(EngineError::InvalidShape(format!(
                "recurrent_layers len {} < num_layers {}",
                recurrent_layers.len(),
                num_layers
            )));
        }

        let ple_layers = meta_u64_vec(meta, "qwen4exp.ple.layers")?
            .into_iter()
            .map(|x| x as usize)
            .collect();

        Ok(Self {
            num_layers,
            hidden_size: meta_u64(meta, "qwen4exp.embedding_length")? as usize,
            vocab_size,
            rms_norm_eps: meta_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon")?,
            hc_count: meta_u64(meta, "qwen4exp.hyper_connection.count")? as usize,
            hc_low_rank: meta_u64(meta, "qwen4exp.hyper_connection.low_rank")? as usize,
            head_count: meta_u64(meta, "qwen4exp.attention.head_count")? as usize,
            head_count_kv: meta_u64(meta, "qwen4exp.attention.head_count_kv")? as usize,
            key_length: meta_u64(meta, "qwen4exp.attention.key_length")? as usize,
            value_length: meta_u64(meta, "qwen4exp.attention.value_length")? as usize,
            rope_dim: meta_u64(meta, "qwen4exp.rope.dimension_count")? as usize,
            rope_freq_base: meta_f32(meta, "qwen4exp.rope.freq_base")?,
            recurrent_layers,
            indexer_head_count: meta_u64(meta, "qwen4exp.attention.indexer.head_count")? as usize,
            indexer_key_length: meta_u64(meta, "qwen4exp.attention.indexer.key_length")? as usize,
            indexer_top_k: meta_u64(meta, "qwen4exp.attention.indexer.top_k")? as usize,
            ssm_conv_kernel: meta_u64(meta, "qwen4exp.ssm.conv_kernel")? as usize,
            ssm_group_count: meta_u64(meta, "qwen4exp.ssm.group_count")? as usize,
            ssm_inner_size: meta_u64(meta, "qwen4exp.ssm.inner_size")? as usize,
            ssm_state_size: meta_u64(meta, "qwen4exp.ssm.state_size")? as usize,
            ssm_time_step_rank: meta_u64(meta, "qwen4exp.ssm.time_step_rank")? as usize,
            expert_count: meta_u64(meta, "qwen4exp.expert_count")? as usize,
            expert_used_count: meta_u64(meta, "qwen4exp.expert_used_count")? as usize,
            expert_ff_len: meta_u64(meta, "qwen4exp.expert_feed_forward_length")? as usize,
            shared_ff_len: meta_u64(meta, "qwen4exp.expert_shared_feed_forward_length")? as usize,
            ple_layers,
            ple_ngram_size: meta_u64(meta, "qwen4exp.ple.ngram_size")? as usize,
            ple_heads_per_ngram: meta_u64(meta, "qwen4exp.ple.heads_per_ngram")? as usize,
            ple_embed_dim: meta_u64(meta, "qwen4exp.embedding_length_per_layer_input")? as usize,
            ple_conv_kernel: meta_u64(meta, "qwen4exp.ple.conv_kernel")? as usize,
            ple_eos_token_id: meta_u64(meta, "qwen4exp.ple.eos_token_id")? as u32,
            ple_multipliers: meta_u64_vec(meta, "qwen4exp.ple.layer_multipliers")?,
            ple_head_offsets: meta_u64_vec(meta, "qwen4exp.ple.head_offsets")?,
            ple_head_vocab_sizes: meta_u64_vec(meta, "qwen4exp.ple.head_vocab_sizes")?,
        })
    }
}

/// Per-layer recurrent & KV cache state across up to `max_ctx` tokens.
pub struct KvAndRecurrentState {
    pub max_ctx: usize,
    gdn: Vec<Option<GdnLayerState>>,
    qsa: Vec<Option<QsaLayerState>>,
    ple_token_history: Vec<u32>,
    ple_conv_state: Vec<f32>, // [hc_dim * ple_conv_state_len], oldest-to-newest per channel
    ple_conv_state_len: usize,
}

struct GdnLayerState {
    conv_dim: usize,
    conv_state_len: usize, // kernel - 1 = 3
    conv_state: Vec<f32>,  // [conv_dim * 3]
    num_v_heads: usize,
    d_k: usize,
    d_v: usize,
    s_state: Vec<f32>, // [num_v_heads * d_k * d_v] (key-major: s[hv, ik, iv])
}

pub(crate) struct QsaLayerState {
    k_cache: Vec<f32>,         // kv_len * kv_heads * key_length
    v_cache: Vec<f32>,         // kv_len * kv_heads * value_length
    idx_k_raw_cache: Vec<f32>, // kv_len * idx_k_dim
    idx_cos_cache: Vec<f32>,   // kv_len * (rope_dim / 2)
    idx_sin_cache: Vec<f32>,   // kv_len * (rope_dim / 2)
}

impl QsaLayerState {
    pub(crate) fn new() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            idx_k_raw_cache: Vec::new(),
            idx_cos_cache: Vec::new(),
            idx_sin_cache: Vec::new(),
        }
    }

    pub(crate) fn len(&self, hp: &Qwen4HyperParams) -> usize {
        let kv_stride = hp.head_count_kv * hp.key_length;
        if kv_stride == 0 {
            0
        } else {
            self.k_cache.len() / kv_stride
        }
    }

    pub(crate) fn truncate(&mut self, new_len: usize, hp: &Qwen4HyperParams) {
        let kv_stride = hp.head_count_kv * hp.key_length;
        let v_stride = hp.head_count_kv * hp.value_length;
        let half_rope = hp.rope_dim / 2;
        self.k_cache.truncate(new_len * kv_stride);
        self.v_cache.truncate(new_len * v_stride);
        self.idx_k_raw_cache.truncate(new_len * hp.indexer_key_length);
        self.idx_cos_cache.truncate(new_len * half_rope);
        self.idx_sin_cache.truncate(new_len * half_rope);
    }
}

/// Snapshot of recurrent & KV cache state used to roll back rejected
/// speculative draft tokens cleanly with zero drift.
#[derive(Debug, Clone)]
pub struct StateCheckpoint {
    gdn: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    qsa_lens: Vec<Option<usize>>,
    ple_token_history: Vec<u32>,
    ple_conv_state: Vec<f32>,
}

impl KvAndRecurrentState {
    pub fn new(hp: &Qwen4HyperParams, max_ctx: usize) -> Self {
        let mut gdn = Vec::with_capacity(hp.num_layers);
        let mut qsa = Vec::with_capacity(hp.num_layers);
        let conv_dim = 2 * hp.ssm_group_count * hp.ssm_state_size + hp.ssm_inner_size;
        let conv_state_len = hp.ssm_conv_kernel.saturating_sub(1);
        let d_v = hp.ssm_inner_size / hp.ssm_time_step_rank;

        for &is_rec in &hp.recurrent_layers {
            if is_rec {
                gdn.push(Some(GdnLayerState {
                    conv_dim,
                    conv_state_len,
                    conv_state: vec![0.0_f32; conv_dim * conv_state_len],
                    num_v_heads: hp.ssm_time_step_rank,
                    d_k: hp.ssm_state_size,
                    d_v,
                    s_state: vec![0.0_f32; hp.ssm_time_step_rank * hp.ssm_state_size * d_v],
                }));
                qsa.push(None);
            } else {
                gdn.push(None);
                qsa.push(Some(QsaLayerState::new()));
            }
        }

        let hc_dim = hp.hc_count * hp.hidden_size;
        let ple_conv_state_len = hp.ple_conv_kernel.saturating_sub(1) * 3;
        Self {
            max_ctx,
            gdn,
            qsa,
            ple_token_history: Vec::new(),
            ple_conv_state: vec![0.0_f32; hc_dim * ple_conv_state_len],
            ple_conv_state_len,
        }
    }

    /// Capture a checkpoint of all GDN, QSA length, and PLE states.
    pub fn checkpoint(&self, hp: &Qwen4HyperParams) -> StateCheckpoint {
        let gdn = self
            .gdn
            .iter()
            .map(|opt| opt.as_ref().map(|g| (g.conv_state.clone(), g.s_state.clone())))
            .collect();
        let qsa_lens = self
            .qsa
            .iter()
            .map(|opt| opt.as_ref().map(|q| q.len(hp)))
            .collect();
        StateCheckpoint {
            gdn,
            qsa_lens,
            ple_token_history: self.ple_token_history.clone(),
            ple_conv_state: self.ple_conv_state.clone(),
        }
    }

    /// Restore recurrent, PLE, and QSA KV-cache lengths to `ckpt`.
    pub fn restore(&mut self, hp: &Qwen4HyperParams, ckpt: &StateCheckpoint) {
        for (layer, opt_gdn) in self.gdn.iter_mut().enumerate() {
            if let (Some(g), Some((ref conv, ref s))) = (opt_gdn.as_mut(), &ckpt.gdn[layer]) {
                g.conv_state.copy_from_slice(conv);
                g.s_state.copy_from_slice(s);
            }
        }
        for (layer, opt_qsa) in self.qsa.iter_mut().enumerate() {
            if let (Some(q), Some(len)) = (opt_qsa.as_mut(), ckpt.qsa_lens[layer]) {
                q.truncate(len, hp);
            }
        }
        self.ple_token_history.clone_from(&ckpt.ple_token_history);
        self.ple_conv_state.clone_from(&ckpt.ple_conv_state);
    }
}

/// Per-component wall-clock latency breakdown (in milliseconds) accumulated
/// when profiling is enabled.
#[derive(Debug, Clone, Default)]
pub struct DecodeProfile {
    pub embed_ple_ms: f64,
    pub gdn_ms: f64,
    pub qsa_ms: f64,
    pub hc_ms: f64,
    pub moe_router_ms: f64,
    pub moe_experts_ms: f64,
    pub moe_shared_ms: f64,
    pub lm_head_ms: f64,
    pub mtp_ms: f64,
    pub tokens_profiled: usize,
}

/// Statistics returned by `Qwen4Model::generate_greedy` and `generate_greedy_mtp`.
#[derive(Debug, Clone)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub prompt_tok_s: f64,
    pub decode_tok_s: f64,
    pub generated_ids: Vec<u32>,
    pub generated_text: String,
    pub profile: Option<DecodeProfile>,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
    pub mtp_accept_rate: f64,
}

/// Loaded memory-mapped Qwen4-35B-A3B model + tokenizer.
pub struct Qwen4Model {
    pub mmap: Arc<SplitGgufMmap>,
    pub tokenizer: GgufTokenizer,
    pub hp: Qwen4HyperParams,
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// RMSNorm with optional `+1.0` weight shift (Gemma/Qwen4 convention when `shifted = true`).
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, shifted: bool, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0_f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0 / ((ss / (n as f32)) + eps).sqrt();
    let shift = if shifted { 1.0 } else { 0.0 };
    for i in 0..n {
        out[i] = x[i] * inv_rms * (shift + weight[i]);
    }
}

/// Grouped RMSNorm over `groups` independent chunks of `group_dim`.
pub(crate) fn grouped_rmsnorm(
    x: &[f32],
    weight: &[f32],
    groups: usize,
    group_dim: usize,
    eps: f32,
    shifted: bool,
    out: &mut [f32],
) {
    for g in 0..groups {
        let s = g * group_dim;
        let e = s + group_dim;
        rmsnorm(&x[s..e], &weight[s..e], eps, shifted, &mut out[s..e]);
    }
}

/// Compute partial NeoX RoPE `(cos, sin)` tables of length `rot_dim / 2`.
pub fn rope_cos_sin(pos: usize, rot_dim: usize, freq_base: f32) -> (Vec<f32>, Vec<f32>) {
    let half = rot_dim / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    let pos_f = pos as f32;
    for i in 0..half {
        let inv_freq = 1.0 / freq_base.powf((2 * i) as f32 / (rot_dim as f32));
        let angle = pos_f * inv_freq;
        cos.push(angle.cos());
        sin.push(angle.sin());
    }
    (cos, sin)
}

/// Apply half-split NeoX RoPE in place to the leading `rot_dim` components of `head`.
pub fn apply_partial_neox_rope(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let x0 = head[i];
        let x1 = head[i + half];
        let c = cos[i];
        let s = sin[i];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x1 * c + x0 * s;
    }
}

/// Compute the 16 row indices in `per_layer_token_embd.weight` for token `token_id`
/// given prior `history`, following `docs/qwen4exp-spec.md` Section 3.1.
pub fn ple_ngram_row_indices(
    token_id: u32,
    history: &[u32],
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: u32,
    multipliers: &[u64],
    head_offsets: &[u64],
    head_vocab_sizes: &[u64],
) -> Vec<usize> {
    let mut ctx = vec![eos_token_id as u64; ngram_size];
    ctx[0] = token_id as u64;
    let mut cut = false;
    for s in 1..ngram_size {
        if !cut && history.len() >= s {
            let prev = history[history.len() - s];
            if prev == eos_token_id {
                cut = true;
            } else {
                ctx[s] = prev as u64;
            }
        } else {
            cut = true;
        }
    }

    let mut rows = Vec::with_capacity((ngram_size - 1) * heads_per_ngram);
    for n in 2..=ngram_size {
        let mut mixed = 0u64;
        for j in 0..n {
            mixed ^= ctx[j].wrapping_mul(multipliers[j]);
        }
        for g in 0..heads_per_ngram {
            let h = (n - 2) * heads_per_ngram + g;
            let row = (mixed % head_vocab_sizes[h]) + head_offsets[h];
            rows.push(row as usize);
        }
    }
    rows
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gdn_recurrent_step_avx2(
    s_state: &mut [f32],
    q_hat: &[f32],
    k_hat: &[f32],
    v: &[f32],
    gamma: f32,
    beta: f32,
    d_k: usize,
    d_v: usize,
    y_out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mut kv_mem = [0.0_f32; 256];
    let mut delta = [0.0_f32; 256];
    let kv_ptr = kv_mem.as_mut_ptr();
    let delta_ptr = delta.as_mut_ptr();
    let v_ptr = v.as_ptr();
    let y_ptr = y_out.as_mut_ptr();
    let v_gamma = _mm256_set1_ps(gamma);
    let v_beta = _mm256_set1_ps(beta);

    // Pass 1: fused S <- gamma * S and kv_mem = S^T @ k_hat.
    for ik in 0..d_k {
        let v_k = _mm256_set1_ps(*k_hat.get_unchecked(ik));
        let row_ptr = s_state.as_mut_ptr().add(ik * d_v);
        let mut iv = 0usize;
        while iv < d_v {
            let s = _mm256_loadu_ps(row_ptr.add(iv));
            let s_dec = _mm256_mul_ps(s, v_gamma);
            _mm256_storeu_ps(row_ptr.add(iv), s_dec);
            let kv = _mm256_loadu_ps(kv_ptr.add(iv));
            _mm256_storeu_ps(kv_ptr.add(iv), _mm256_fmadd_ps(s_dec, v_k, kv));
            iv += 8;
        }
    }

    // delta = (v - kv_mem) * beta
    let mut iv = 0usize;
    while iv < d_v {
        let vv = _mm256_loadu_ps(v_ptr.add(iv));
        let kv = _mm256_loadu_ps(kv_ptr.add(iv));
        let d = _mm256_mul_ps(_mm256_sub_ps(vv, kv), v_beta);
        _mm256_storeu_ps(delta_ptr.add(iv), d);
        iv += 8;
    }

    // Zero y_out and run Pass 2: fused S += k_hat \otimes delta and y = S^T @ q_hat.
    let v_zero = _mm256_setzero_ps();
    let mut iv = 0usize;
    while iv < d_v {
        _mm256_storeu_ps(y_ptr.add(iv), v_zero);
        iv += 8;
    }

    for ik in 0..d_k {
        let v_k = _mm256_set1_ps(*k_hat.get_unchecked(ik));
        let v_q = _mm256_set1_ps(*q_hat.get_unchecked(ik));
        let row_ptr = s_state.as_mut_ptr().add(ik * d_v);
        let mut iv = 0usize;
        while iv < d_v {
            let s = _mm256_loadu_ps(row_ptr.add(iv));
            let d = _mm256_loadu_ps(delta_ptr.add(iv));
            let upd = _mm256_fmadd_ps(v_k, d, s);
            _mm256_storeu_ps(row_ptr.add(iv), upd);
            let y = _mm256_loadu_ps(y_ptr.add(iv));
            _mm256_storeu_ps(y_ptr.add(iv), _mm256_fmadd_ps(upd, v_q, y));
            iv += 8;
        }
    }
}

fn gdn_recurrent_step_scalar(
    s_state: &mut [f32],
    q_hat: &[f32],
    k_hat: &[f32],
    v: &[f32],
    gamma: f32,
    beta: f32,
    d_k: usize,
    d_v: usize,
    y_out: &mut [f32],
) {
    let mut kv_mem = vec![0.0_f32; d_v];
    for ik in 0..d_k {
        let kk = k_hat[ik];
        let row = &mut s_state[ik * d_v..(ik + 1) * d_v];
        for iv in 0..d_v {
            let s_dec = row[iv] * gamma;
            row[iv] = s_dec;
            kv_mem[iv] += s_dec * kk;
        }
    }

    let mut delta = vec![0.0_f32; d_v];
    for iv in 0..d_v {
        delta[iv] = (v[iv] - kv_mem[iv]) * beta;
    }

    y_out.fill(0.0);
    for ik in 0..d_k {
        let kk = k_hat[ik];
        let qq = q_hat[ik];
        let row = &mut s_state[ik * d_v..(ik + 1) * d_v];
        for iv in 0..d_v {
            let updated = row[iv] + kk * delta[iv];
            row[iv] = updated;
            y_out[iv] += updated * qq;
        }
    }
}

/// One Gated DeltaNet recurrent step for a single V-head on `s_state` (`[d_k, d_v]`).
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step(
    s_state: &mut [f32],
    q_hat: &[f32],
    k_hat: &[f32],
    v: &[f32],
    gamma: f32,
    beta: f32,
    d_k: usize,
    d_v: usize,
    y_out: &mut [f32],
) {
    let expected_state_len = d_k
        .checked_mul(d_v)
        .expect("gdn_recurrent_step: d_k * d_v overflow");
    assert!(
        s_state.len() >= expected_state_len,
        "gdn_recurrent_step: s_state len {} < d_k * d_v ({})",
        s_state.len(),
        expected_state_len
    );
    assert!(
        q_hat.len() >= d_k,
        "gdn_recurrent_step: q_hat len {} < d_k ({})",
        q_hat.len(),
        d_k
    );
    assert!(
        k_hat.len() >= d_k,
        "gdn_recurrent_step: k_hat len {} < d_k ({})",
        k_hat.len(),
        d_k
    );
    assert!(
        v.len() >= d_v,
        "gdn_recurrent_step: v len {} < d_v ({})",
        v.len(),
        d_v
    );
    assert!(
        y_out.len() >= d_v,
        "gdn_recurrent_step: y_out len {} < d_v ({})",
        y_out.len(),
        d_v
    );

    #[cfg(target_arch = "x86_64")]
    if d_v > 0
        && d_v <= 256
        && d_v % 8 == 0
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: runtime AVX2+FMA verified; slice lengths asserted above and
        // `d_v % 8 == 0 && d_v <= 256` ensures stack buffers (`kv_mem`, `delta`)
        // and slices (`s_state`, `q_hat`, `k_hat`, `v`, `y_out`) have sufficient
        // elements for every unchecked index and 8-lane load/store.
        unsafe {
            gdn_recurrent_step_avx2(s_state, q_hat, k_hat, v, gamma, beta, d_k, d_v, y_out);
        }
        return;
    }
    gdn_recurrent_step_scalar(s_state, q_hat, k_hat, v, gamma, beta, d_k, d_v, y_out);
}

pub(crate) fn read_f32_vec_mmap(mmap: &SplitGgufMmap, name: &str) -> Result<Vec<f32>, EngineError> {
    let entry = mmap.get_tensor(name)?;
    let bytes = mmap.tensor_bytes(name)?;
    let len: usize = entry.info.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0_f32; len];
    dequantize_row(entry.info.ggml_type, bytes, &mut out)?;
    Ok(out)
}

pub(crate) fn matvec_named_mmap(
    mmap: &SplitGgufMmap,
    name: &str,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    let entry = mmap.get_tensor(name)?;
    let cols = entry.info.dims[0] as usize;
    let rows = entry.info.dims[1..].iter().map(|&d| d as usize).product();
    let bytes = mmap.tensor_bytes(name)?;
    matvec_quantized(entry.info.ggml_type, bytes, rows, cols, x, out)
}

pub(crate) fn matvec2_named_mmap(
    mmap: &SplitGgufMmap,
    name: &str,
    x0: &[f32],
    x1: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) -> Result<(), EngineError> {
    let entry = mmap.get_tensor(name)?;
    let cols = entry.info.dims[0] as usize;
    let rows = entry.info.dims[1..].iter().map(|&d| d as usize).product();
    let bytes = mmap.tensor_bytes(name)?;
    matvec2_quantized(entry.info.ggml_type, bytes, rows, cols, x0, x1, out0, out1)
}

pub(crate) fn matvec_named_dispatch(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    name: &str,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), EngineError> {
    #[cfg(feature = "cuda")]
    if let Some(rt) = cuda {
        if rt.dense.matvec(name, x, out)? {
            return Ok(());
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = cuda;
    matvec_named_mmap(mmap, name, x, out)
}

pub(crate) fn matvec2_named_dispatch(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    name: &str,
    x0: &[f32],
    x1: &[f32],
    out0: &mut [f32],
    out1: &mut [f32],
) -> Result<(), EngineError> {
    #[cfg(feature = "cuda")]
    if let Some(rt) = cuda {
        if rt.dense.matvec2(name, x0, x1, out0, out1)? {
            return Ok(());
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = cuda;
    matvec2_named_mmap(mmap, name, x0, x1, out0, out1)
}

fn matvec_batch_named_dispatch(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    names: &[&str],
    x: &[f32],
    outs: &mut [&mut [f32]],
) -> Result<(), EngineError> {
    #[cfg(feature = "cuda")]
    if let Some(rt) = cuda {
        let mut gpu_names: Vec<&str> = Vec::with_capacity(names.len());
        let mut gpu_outs: Vec<&mut [f32]> = Vec::with_capacity(names.len());
        let mut cpu_names: Vec<&str> = Vec::with_capacity(names.len());
        let mut cpu_outs: Vec<&mut [f32]> = Vec::with_capacity(names.len());
        for (idx, out) in outs.iter_mut().enumerate() {
            let slice: &mut [f32] = *out;
            if rt.dense.contains(names[idx]) {
                gpu_names.push(names[idx]);
                gpu_outs.push(slice);
            } else {
                cpu_names.push(names[idx]);
                cpu_outs.push(slice);
            }
        }
        if !gpu_names.is_empty() && cpu_names.is_empty() {
            rt.dense.matvec_batch(&gpu_names, x, &mut gpu_outs)?;
            return Ok(());
        }
        if !gpu_names.is_empty() && !cpu_names.is_empty() {
            let (gpu_res, cpu_res) = rayon::join(
                || rt.dense.matvec_batch(&gpu_names, x, &mut gpu_outs),
                || -> Result<(), EngineError> {
                    for (name, out) in cpu_names.iter().zip(cpu_outs.iter_mut()) {
                        matvec_named_mmap(mmap, name, x, out)?;
                    }
                    Ok(())
                },
            );
            gpu_res?;
            cpu_res?;
            return Ok(());
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = cuda;
    for (name, out) in names.iter().zip(outs.iter_mut()) {
        matvec_named_mmap(mmap, name, x, out)?;
    }
    Ok(())
}

fn matvec2_batch_named_dispatch(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    names: &[&str],
    x0: &[f32],
    x1: &[f32],
    outs0: &mut [&mut [f32]],
    outs1: &mut [&mut [f32]],
) -> Result<(), EngineError> {
    #[cfg(feature = "cuda")]
    if let Some(rt) = cuda {
        let mut gpu_names: Vec<&str> = Vec::with_capacity(names.len());
        let mut gpu_outs0: Vec<&mut [f32]> = Vec::with_capacity(names.len());
        let mut gpu_outs1: Vec<&mut [f32]> = Vec::with_capacity(names.len());
        let mut cpu_names: Vec<&str> = Vec::with_capacity(names.len());
        let mut cpu_outs0: Vec<&mut [f32]> = Vec::with_capacity(names.len());
        let mut cpu_outs1: Vec<&mut [f32]> = Vec::with_capacity(names.len());
        for (idx, (o0, o1)) in outs0.iter_mut().zip(outs1.iter_mut()).enumerate() {
            let s0: &mut [f32] = *o0;
            let s1: &mut [f32] = *o1;
            if rt.dense.contains(names[idx]) {
                gpu_names.push(names[idx]);
                gpu_outs0.push(s0);
                gpu_outs1.push(s1);
            } else {
                cpu_names.push(names[idx]);
                cpu_outs0.push(s0);
                cpu_outs1.push(s1);
            }
        }
        if !gpu_names.is_empty() && cpu_names.is_empty() {
            rt.dense
                .matvec2_batch(&gpu_names, x0, x1, &mut gpu_outs0, &mut gpu_outs1)?;
            return Ok(());
        }
        if !gpu_names.is_empty() && !cpu_names.is_empty() {
            let (gpu_res, cpu_res) = rayon::join(
                || {
                    rt.dense
                        .matvec2_batch(&gpu_names, x0, x1, &mut gpu_outs0, &mut gpu_outs1)
                },
                || -> Result<(), EngineError> {
                    for i in 0..cpu_names.len() {
                        matvec2_named_mmap(mmap, cpu_names[i], x0, x1, cpu_outs0[i], cpu_outs1[i])?;
                    }
                    Ok(())
                },
            );
            gpu_res?;
            cpu_res?;
            return Ok(());
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = cuda;
    for i in 0..names.len() {
        matvec2_named_mmap(mmap, names[i], x0, x1, outs0[i], outs1[i])?;
    }
    Ok(())
}

pub(crate) fn lm_head_argmax_dispatch(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    h_mix: &[f32],
) -> Result<u32, EngineError> {
    let lm_name = if mmap.get_tensor("output.weight").is_ok() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    #[cfg(feature = "cuda")]
    if let Some(rt) = cuda {
        if let Some(tok) = rt.dense.lm_head_argmax(lm_name, h_mix)? {
            return Ok(tok);
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = cuda;
    let mut logits = vec![0.0_f32; hp.vocab_size];
    matvec_named_mmap(mmap, lm_name, h_mix, &mut logits)?;
    Ok(argmax(&logits))
}

fn lm_head_argmax2_dispatch(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    h0: &[f32],
    h1: &[f32],
) -> Result<(u32, u32), EngineError> {
    let lm_name = if mmap.get_tensor("output.weight").is_ok() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    #[cfg(feature = "cuda")]
    if let Some(rt) = cuda {
        if let Some(pair) = rt.dense.lm_head_argmax2(lm_name, h0, h1)? {
            return Ok(pair);
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = cuda;
    let mut logits0 = vec![0.0_f32; hp.vocab_size];
    let mut logits1 = vec![0.0_f32; hp.vocab_size];
    matvec2_named_mmap(mmap, lm_name, h0, h1, &mut logits0, &mut logits1)?;
    Ok((argmax(&logits0), argmax(&logits1)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_mix_and_inject_mmap(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    xn: &[f32],
    down_inject_name: &str,
    up_name: &str,
    h_out: &mut [f32],
    inject_out: &mut [f32],
) -> Result<(), EngineError> {
    let hc_dim = hp.hc_count * hp.hidden_size;
    let rank = hp.hc_low_rank;

    let mut down_inject = vec![0.0_f32; rank + hp.hc_count];
    matvec_named_dispatch(mmap, cuda, down_inject_name, xn, &mut down_inject)?;

    let mut lo = vec![0.0_f32; rank];
    for i in 0..rank {
        lo[i] = silu(down_inject[i] * 0.25);
    }
    inject_out.copy_from_slice(&down_inject[rank..rank + hp.hc_count]);

    let mut gate_logits = vec![0.0_f32; hc_dim];
    matvec_named_dispatch(mmap, cuda, up_name, &lo, &mut gate_logits)?;

    hc_weighted_stream_mean(hp, xn, &gate_logits, h_out);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_mix_and_inject2_mmap(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    xn0: &[f32],
    xn1: &[f32],
    down_inject_name: &str,
    up_name: &str,
    h0: &mut [f32],
    inj0: &mut [f32],
    h1: &mut [f32],
    inj1: &mut [f32],
) -> Result<(), EngineError> {
    let hc_dim = hp.hc_count * hp.hidden_size;
    let rank = hp.hc_low_rank;

    let mut di0 = vec![0.0_f32; rank + hp.hc_count];
    let mut di1 = vec![0.0_f32; rank + hp.hc_count];
    matvec2_named_dispatch(mmap, cuda, down_inject_name, xn0, xn1, &mut di0, &mut di1)?;

    let mut lo0 = vec![0.0_f32; rank];
    let mut lo1 = vec![0.0_f32; rank];
    for i in 0..rank {
        lo0[i] = silu(di0[i] * 0.25);
        lo1[i] = silu(di1[i] * 0.25);
    }
    inj0.copy_from_slice(&di0[rank..rank + hp.hc_count]);
    inj1.copy_from_slice(&di1[rank..rank + hp.hc_count]);

    let mut gl0 = vec![0.0_f32; hc_dim];
    let mut gl1 = vec![0.0_f32; hc_dim];
    matvec2_named_dispatch(mmap, cuda, up_name, &lo0, &lo1, &mut gl0, &mut gl1)?;

    hc_weighted_stream_mean(hp, xn0, &gl0, h0);
    hc_weighted_stream_mean(hp, xn1, &gl1, h1);
    Ok(())
}

pub(crate) fn hc_final_mix_mmap(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    xn: &[f32],
    down_name: &str,
    up_name: &str,
    h_out: &mut [f32],
) -> Result<(), EngineError> {
    let hc_dim = hp.hc_count * hp.hidden_size;
    let mut lo = vec![0.0_f32; hp.hc_low_rank];
    matvec_named_dispatch(mmap, cuda, down_name, xn, &mut lo)?;
    for v in lo.iter_mut() {
        *v = silu(*v * 0.25);
    }
    let mut gate_logits = vec![0.0_f32; hc_dim];
    matvec_named_dispatch(mmap, cuda, up_name, &lo, &mut gate_logits)?;
    hc_weighted_stream_mean(hp, xn, &gate_logits, h_out);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_final_mix2_mmap(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    xn0: &[f32],
    xn1: &[f32],
    down_name: &str,
    up_name: &str,
    h0: &mut [f32],
    h1: &mut [f32],
) -> Result<(), EngineError> {
    let hc_dim = hp.hc_count * hp.hidden_size;
    let mut lo0 = vec![0.0_f32; hp.hc_low_rank];
    let mut lo1 = vec![0.0_f32; hp.hc_low_rank];
    matvec2_named_dispatch(mmap, cuda, down_name, xn0, xn1, &mut lo0, &mut lo1)?;
    for i in 0..hp.hc_low_rank {
        lo0[i] = silu(lo0[i] * 0.25);
        lo1[i] = silu(lo1[i] * 0.25);
    }
    let mut gl0 = vec![0.0_f32; hc_dim];
    let mut gl1 = vec![0.0_f32; hc_dim];
    matvec2_named_dispatch(mmap, cuda, up_name, &lo0, &lo1, &mut gl0, &mut gl1)?;
    hc_weighted_stream_mean(hp, xn0, &gl0, h0);
    hc_weighted_stream_mean(hp, xn1, &gl1, h1);
    Ok(())
}

fn hc_weighted_stream_mean(
    hp: &Qwen4HyperParams,
    xn: &[f32],
    gate_logits: &[f32],
    h_out: &mut [f32],
) {
    h_out.fill(0.0);
    for g in 0..hp.hc_count {
        let base = g * hp.hidden_size;
        for d in 0..hp.hidden_size {
            let idx = base + d;
            h_out[d] += xn[idx] * sigmoid(gate_logits[idx]);
        }
    }
    let inv_streams = 1.0 / (hp.hc_count as f32);
    for v in h_out.iter_mut() {
        *v *= inv_streams;
    }
}

pub(crate) fn hc_combine_slice(hp: &Qwen4HyperParams, res: &mut [f32], out: &[f32], inject: &[f32]) {
    for g in 0..hp.hc_count {
        let alpha = 2.0 * sigmoid(inject[g] * 0.25);
        let base = g * hp.hidden_size;
        for d in 0..hp.hidden_size {
            res[base + d] += alpha * out[d];
        }
    }
}

impl Qwen4Model {
    /// Load a split GGUF model from `shard1_path` with zero weight-matrix copying.
    pub fn load(shard1_path: &Path) -> Result<Self, EngineError> {
        let mmap = Arc::new(SplitGgufMmap::open(shard1_path)?);
        let tokenizer = GgufTokenizer::from_metadata(mmap.metadata())?;
        let hp = Qwen4HyperParams::from_mmap(&mmap)?;
        Ok(Self {
            mmap,
            tokenizer,
            hp,
        })
    }

    fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, EngineError> {
        read_f32_vec_mmap(&self.mmap, name)
    }

    fn matvec_named(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
        matvec_named_mmap(&self.mmap, name, x, out)
    }

    fn matvec2_named(
        &self,
        name: &str,
        x0: &[f32],
        x1: &[f32],
        out0: &mut [f32],
        out1: &mut [f32],
    ) -> Result<(), EngineError> {
        matvec2_named_mmap(&self.mmap, name, x0, x1, out0, out1)
    }

    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32]) {
        hc_combine_slice(&self.hp, res, out, inject);
    }

    fn apply_ple(
        &self,
        layer: usize,
        token_id: u32,
        res: &mut [f32],
        state: &mut KvAndRecurrentState,
        cuda: Option<&CudaRuntime>,
    ) -> Result<(), EngineError> {
        let hp = &self.hp;
        let hc_dim = hp.hc_count * hp.hidden_size;
        let row_indices = ple_ngram_row_indices(
            token_id,
            &state.ple_token_history,
            hp.ple_ngram_size,
            hp.ple_heads_per_ngram,
            hp.ple_eos_token_id,
            &hp.ple_multipliers,
            &hp.ple_head_offsets,
            &hp.ple_head_vocab_sizes,
        );
        state.ple_token_history.push(token_id);

        let ple_info = self.mmap.get_tensor("per_layer_token_embd.weight")?.info.clone();
        let ple_row_bytes_len = row_byte_size(ple_info.ggml_type, hp.ple_embed_dim)?;
        let mut stack_row_buf = [0u8; 256];
        let mut heap_row_buf = Vec::new();
        let row_buf: &mut [u8] = if ple_row_bytes_len <= stack_row_buf.len() {
            &mut stack_row_buf[..ple_row_bytes_len]
        } else {
            heap_row_buf.resize(ple_row_bytes_len, 0);
            &mut heap_row_buf
        };
        let mut emb = vec![0.0_f32; hp.hidden_size];
        for (h_idx, row_idx) in row_indices.into_iter().enumerate() {
            self.mmap
                .read_row_into("per_layer_token_embd.weight", row_idx, row_buf)?;
            let start = h_idx * hp.ple_embed_dim;
            dequantize_row(
                ple_info.ggml_type,
                row_buf,
                &mut emb[start..start + hp.ple_embed_dim],
            )?;
        }

        let key_name = format!("blk.{}.ple_key.weight", layer);
        let val_name = format!("blk.{}.ple_value.weight", layer);
        let nk_name = format!("blk.{}.ple_norm_key.weight", layer);
        let nq_name = format!("blk.{}.ple_norm_query.weight", layer);
        let nc_name = format!("blk.{}.ple_norm_conv.weight", layer);
        let conv_name = format!("blk.{}.ple_conv1d.weight", layer);

        let mut key_proj = vec![0.0_f32; hc_dim];
        let mut val_proj = vec![0.0_f32; hp.hidden_size];
        matvec_named_dispatch(&self.mmap, cuda, &key_name, &emb, &mut key_proj)?;
        matvec_named_dispatch(&self.mmap, cuda, &val_name, &emb, &mut val_proj)?;

        let nk_w = self.read_f32_vec(&nk_name)?;
        let nq_w = self.read_f32_vec(&nq_name)?;
        let nc_w = self.read_f32_vec(&nc_name)?;
        let conv_w = self.read_f32_vec(&conv_name)?;

        let mut k_norm = vec![0.0_f32; hc_dim];
        let mut q_norm = vec![0.0_f32; hc_dim];
        grouped_rmsnorm(
            &key_proj,
            &nk_w,
            hp.hc_count,
            hp.hidden_size,
            hp.rms_norm_eps,
            false,
            &mut k_norm,
        );
        grouped_rmsnorm(
            res,
            &nq_w,
            hp.hc_count,
            hp.hidden_size,
            hp.rms_norm_eps,
            false,
            &mut q_norm,
        );

        let inv_sqrt_h = 1.0 / (hp.hidden_size as f32).sqrt();
        let mut gated = vec![0.0_f32; hc_dim];
        for g in 0..hp.hc_count {
            let base = g * hp.hidden_size;
            let mut dot = 0.0_f32;
            for d in 0..hp.hidden_size {
                dot += k_norm[base + d] * q_norm[base + d];
            }
            dot *= inv_sqrt_h;
            let s = if dot > 0.0 {
                1.0
            } else if dot < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = sigmoid(s * dot.abs().max(1e-6).sqrt());
            for d in 0..hp.hidden_size {
                gated[base + d] = gate * val_proj[d];
            }
        }

        let mut normed = vec![0.0_f32; hc_dim];
        grouped_rmsnorm(
            &gated,
            &nc_w,
            hp.hc_count,
            hp.hidden_size,
            hp.rms_norm_eps,
            false,
            &mut normed,
        );

        let st_len = state.ple_conv_state_len;
        let kernel = hp.ple_conv_kernel;
        let mut conv_out = vec![0.0_f32; hc_dim];
        for c in 0..hc_dim {
            let st_base = c * st_len;
            let w_base = c * kernel;
            let mut acc = 0.0_f32;
            for k in 0..kernel - 1 {
                let offset = st_len - (kernel - 1 - k) * 3;
                acc += state.ple_conv_state[st_base + offset] * conv_w[w_base + k];
            }
            acc += normed[c] * conv_w[w_base + kernel - 1];
            conv_out[c] = silu(acc);

            // Shift trailing 9 frames.
            state
                .ple_conv_state
                .copy_within(st_base + 1..st_base + st_len, st_base);
            state.ple_conv_state[st_base + st_len - 1] = normed[c];
        }

        for i in 0..hc_dim {
            res[i] += gated[i] + conv_out[i];
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn gdn_step_token(
    hp: &Qwen4HyperParams,
    gdn: &mut GdnLayerState,
    qkv_raw: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    conv_w: &[f32],
    ssm_a: &[f32],
    dt_bias: &[f32],
    ssm_norm_w: &[f32],
) -> Vec<f32> {
    let key_dim = hp.ssm_group_count * hp.ssm_state_size;
    let val_dim = hp.ssm_inner_size;
    let conv_dim = gdn.conv_dim;

    // Causal depthwise conv1d (kernel=4, dilation=1) + SiLU
    let mut qkv = vec![0.0_f32; conv_dim];
    let k_len = hp.ssm_conv_kernel;
    let st_len = gdn.conv_state_len;
    for c in 0..conv_dim {
        let st_base = c * st_len;
        let w_base = c * k_len;
        let mut acc = 0.0_f32;
        for k in 0..st_len {
            acc += gdn.conv_state[st_base + k] * conv_w[w_base + k];
        }
        acc += qkv_raw[c] * conv_w[w_base + st_len];
        qkv[c] = silu(acc);

        if st_len > 1 {
            gdn.conv_state
                .copy_within(st_base + 1..st_base + st_len, st_base);
        }
        if st_len > 0 {
            gdn.conv_state[st_base + st_len - 1] = qkv_raw[c];
        }
    }

    let q_all = &qkv[0..key_dim];
    let k_all = &qkv[key_dim..2 * key_dim];
    let v_all = &qkv[2 * key_dim..conv_dim];

    // L2-normalize q & k per k-head (16 heads x 128), scale q by 1/sqrt(128).
    let d_k = gdn.d_k;
    let d_v = gdn.d_v;
    let inv_sqrt_dk = 1.0 / (d_k as f32).sqrt();
    let mut q_hat_heads = vec![0.0_f32; key_dim];
    let mut k_hat_heads = vec![0.0_f32; key_dim];
    for hk in 0..hp.ssm_group_count {
        let s = hk * d_k;
        let mut q_norm_sq = 0.0_f32;
        let mut k_norm_sq = 0.0_f32;
        for i in 0..d_k {
            q_norm_sq += q_all[s + i] * q_all[s + i];
            k_norm_sq += k_all[s + i] * k_all[s + i];
        }
        let q_scale = inv_sqrt_dk / (q_norm_sq + 1e-6).sqrt();
        let k_scale = 1.0 / (k_norm_sq + 1e-6).sqrt();
        for i in 0..d_k {
            q_hat_heads[s + i] = q_all[s + i] * q_scale;
            k_hat_heads[s + i] = k_all[s + i] * k_scale;
        }
    }

    // Recurrent update across 32 independent V-heads using Tiled layout: hk = hv % 16.
    let mut y_all = vec![0.0_f32; val_dim];
    let head_state_len = d_k * d_v;
    let num_v_heads = gdn.num_v_heads;
    let ssm_group_count = hp.ssm_group_count;
    let eps = hp.rms_norm_eps;

    let run_head_chunk =
        |chunk_idx: usize, heads_per_chunk: usize, s_chunk: &mut [f32], y_chunk: &mut [f32]| {
            let mut y_head_buf = [0.0_f32; 256];
            let mut y_norm_buf = [0.0_f32; 256];
            let mut y_head_dyn = Vec::new();
            let mut y_norm_dyn = Vec::new();
            let (y_head, y_norm_head) = if d_v <= 256 {
                (&mut y_head_buf[..d_v], &mut y_norm_buf[..d_v])
            } else {
                y_head_dyn.resize(d_v, 0.0);
                y_norm_dyn.resize(d_v, 0.0);
                (y_head_dyn.as_mut_slice(), y_norm_dyn.as_mut_slice())
            };
            let n_local = s_chunk.len() / head_state_len;
            let hv_base = chunk_idx * heads_per_chunk;
            for h_local in 0..n_local {
                let hv = hv_base + h_local;
                let hk = hv % ssm_group_count;
                let q_hat = &q_hat_heads[hk * d_k..(hk + 1) * d_k];
                let k_hat = &k_hat_heads[hk * d_k..(hk + 1) * d_k];
                let v_head = &v_all[hv * d_v..(hv + 1) * d_v];

                let beta = sigmoid(b_raw[hv]);
                let g_t = ssm_a[hv] * softplus(a_raw[hv] + dt_bias[hv]);
                let gamma = g_t.exp();

                let s_off = h_local * head_state_len;
                gdn_recurrent_step(
                    &mut s_chunk[s_off..s_off + head_state_len],
                    q_hat,
                    k_hat,
                    v_head,
                    gamma,
                    beta,
                    d_k,
                    d_v,
                    y_head,
                );

                rmsnorm(y_head, ssm_norm_w, eps, false, y_norm_head);
                let y_off = h_local * d_v;
                let z_off = hv * d_v;
                for iv in 0..d_v {
                    y_chunk[y_off + iv] = y_norm_head[iv] * sigmoid(z[z_off + iv]);
                }
            }
        };

    if head_state_len >= 4096 && num_v_heads >= 4 {
        let heads_per_chunk = 4usize;
        gdn.s_state
            .par_chunks_mut(heads_per_chunk * head_state_len)
            .zip(y_all.par_chunks_mut(heads_per_chunk * d_v))
            .enumerate()
            .for_each(|(chunk_idx, (s_chunk, y_chunk))| {
                run_head_chunk(chunk_idx, heads_per_chunk, s_chunk, y_chunk);
            });
    } else {
        run_head_chunk(0, num_v_heads, &mut gdn.s_state, &mut y_all);
    }
    y_all
}

#[allow(clippy::too_many_arguments)]
fn qsa_attend_token(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    layer: usize,
    pos: usize,
    h: &[f32],
    q_gate: &[f32],
    k: &[f32],
    v: &[f32],
    raw_idx_k: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    qsa: &mut QsaLayerState,
) -> Result<Vec<f32>, EngineError> {
    let n_q = hp.head_count;
    let n_kv = hp.head_count_kv;
    let d_h = hp.key_length;
    let n_kv_groups = n_q / n_kv;
    let idx_k_dim = hp.indexer_key_length;

    let (cos, sin) = rope_cos_sin(pos, hp.rope_dim, hp.rope_freq_base);
    let mut q_heads = vec![0.0_f32; n_q * d_h];
    for hq in 0..n_q {
        let src = &q_gate[hq * 2 * d_h..hq * 2 * d_h + d_h];
        let dst = &mut q_heads[hq * d_h..(hq + 1) * d_h];
        rmsnorm(src, q_norm_w, hp.rms_norm_eps, false, dst);
        apply_partial_neox_rope(dst, &cos, &sin);
    }

    let mut k_normed = vec![0.0_f32; n_kv * d_h];
    for hkv in 0..n_kv {
        let src = &k[hkv * d_h..(hkv + 1) * d_h];
        let dst = &mut k_normed[hkv * d_h..(hkv + 1) * d_h];
        rmsnorm(src, k_norm_w, hp.rms_norm_eps, false, dst);
        apply_partial_neox_rope(dst, &cos, &sin);
    }

    qsa.k_cache.extend_from_slice(&k_normed);
    qsa.v_cache.extend_from_slice(v);
    qsa.idx_k_raw_cache.extend_from_slice(raw_idx_k);
    qsa.idx_cos_cache.extend_from_slice(&cos);
    qsa.idx_sin_cache.extend_from_slice(&sin);

    let kv_len = pos + 1;
    let ratio = 4usize;
    let dense_threshold = hp.indexer_top_k + ratio - 1;

    let admitted_mask: Option<Vec<bool>> = if kv_len <= dense_threshold {
        None
    } else {
        let idx_n_heads = hp.indexer_head_count;
        let mut idx_q = vec![0.0_f32; idx_n_heads * idx_k_dim];
        matvec_named_dispatch(mmap, cuda, &format!("blk.{}.indexer.q_proj.weight", layer), h, &mut idx_q)?;
        let iq_norm_w = read_f32_vec_mmap(mmap, &format!("blk.{}.indexer.q_norm.weight", layer))?;
        let ik_norm_w = read_f32_vec_mmap(mmap, &format!("blk.{}.indexer.k_norm.weight", layer))?;

        let mut idx_q_hat = vec![0.0_f32; idx_n_heads * idx_k_dim];
        for ih in 0..idx_n_heads {
            let s = ih * idx_k_dim;
            rmsnorm(
                &idx_q[s..s + idx_k_dim],
                &iq_norm_w,
                hp.rms_norm_eps,
                false,
                &mut idx_q_hat[s..s + idx_k_dim],
            );
            apply_partial_neox_rope(&mut idx_q_hat[s..s + idx_k_dim], &cos, &sin);
        }

        let nb = kv_len / ratio;
        let half_rope = hp.rope_dim / 2;
        let inv_sqrt_ik = 1.0 / (idx_k_dim as f32).sqrt();
        let mut mean_k = vec![0.0_f32; idx_k_dim];
        let mut blk_k = vec![0.0_f32; idx_k_dim];
        let mut scores: Vec<(usize, f32)> = Vec::with_capacity(nb);

        for b in 0..nb {
            mean_k.fill(0.0);
            let t0 = b * ratio;
            for dt in 0..ratio {
                let base = (t0 + dt) * idx_k_dim;
                for d in 0..idx_k_dim {
                    mean_k[d] += qsa.idx_k_raw_cache[base + d];
                }
            }
            for d in 0..idx_k_dim {
                mean_k[d] *= 0.25;
            }
            rmsnorm(&mean_k, &ik_norm_w, hp.rms_norm_eps, false, &mut blk_k);
            let cs_base = t0 * half_rope;
            apply_partial_neox_rope(
                &mut blk_k,
                &qsa.idx_cos_cache[cs_base..cs_base + half_rope],
                &qsa.idx_sin_cache[cs_base..cs_base + half_rope],
            );

            let mut score = 0.0_f32;
            for ih in 0..idx_n_heads {
                let s = ih * idx_k_dim;
                let mut dot = 0.0_f32;
                for d in 0..idx_k_dim {
                    dot += idx_q_hat[s + d] * blk_k[d];
                }
                if dot > 0.0 {
                    score += dot;
                }
            }
            scores.push((b, score * inv_sqrt_ik));
        }

        let top_blocks = hp.indexer_top_k / ratio;
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut mask = vec![false; kv_len];
        for &(b, _) in scores.iter().take(top_blocks) {
            for dt in 0..ratio {
                mask[b * ratio + dt] = true;
            }
        }
        for t in (nb * ratio)..kv_len {
            mask[t] = true;
        }
        Some(mask)
    };

    let attn_scale = 1.0 / (d_h as f32).sqrt();
    let kv_stride = n_kv * d_h;
    let mut y_gated = vec![0.0_f32; n_q * d_h];
    let mut logits = vec![0.0_f32; kv_len];

    for hq in 0..n_q {
        let hkv = hq / n_kv_groups;
        let qh = &q_heads[hq * d_h..(hq + 1) * d_h];
        let mut max_s = f32::NEG_INFINITY;

        for t in 0..kv_len {
            if let Some(ref mask) = admitted_mask {
                if !mask[t] {
                    logits[t] = f32::NEG_INFINITY;
                    continue;
                }
            }
            let k_off = t * kv_stride + hkv * d_h;
            let kh = &qsa.k_cache[k_off..k_off + d_h];
            let mut dot = 0.0_f32;
            for d in 0..d_h {
                dot += qh[d] * kh[d];
            }
            let s = dot * attn_scale;
            logits[t] = s;
            if s > max_s {
                max_s = s;
            }
        }

        let mut sum_exp = 0.0_f32;
        for t in 0..kv_len {
            if logits[t] == f32::NEG_INFINITY {
                logits[t] = 0.0;
            } else {
                let e = (logits[t] - max_s).exp();
                logits[t] = e;
                sum_exp += e;
            }
        }
        let inv_sum = 1.0 / sum_exp;

        let y_off = hq * d_h;
        let gate_off = hq * 2 * d_h + d_h;
        for t in 0..kv_len {
            let p = logits[t] * inv_sum;
            if p == 0.0 {
                continue;
            }
            let v_off = t * kv_stride + hkv * d_h;
            let vh = &qsa.v_cache[v_off..v_off + d_h];
            for d in 0..d_h {
                y_gated[y_off + d] += p * vh[d];
            }
        }
        for d in 0..d_h {
            y_gated[y_off + d] *= sigmoid(q_gate[gate_off + d]);
        }
    }

    Ok(y_gated)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_qsa_layer(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    layer: usize,
    pos: usize,
    h: &[f32],
    qsa: &mut QsaLayerState,
    max_ctx: usize,
) -> Result<Vec<f32>, EngineError> {
    if pos >= max_ctx {
        return Err(EngineError::InvalidShape(format!(
            "position {} exceeds max_ctx {}",
            pos, max_ctx
        )));
    }
    let n_q = hp.head_count;
    let n_kv = hp.head_count_kv;
    let d_h = hp.key_length;
    let idx_k_dim = hp.indexer_key_length;

    let mut q_gate = vec![0.0_f32; n_q * 2 * d_h];
    let mut k = vec![0.0_f32; n_kv * d_h];
    let mut v = vec![0.0_f32; n_kv * d_h];
    let mut raw_idx_k = vec![0.0_f32; idx_k_dim];
    let q_name = format!("blk.{}.attn_q.weight", layer);
    let k_name = format!("blk.{}.attn_k.weight", layer);
    let v_name = format!("blk.{}.attn_v.weight", layer);
    let ik_name = format!("blk.{}.indexer.k_proj.weight", layer);
    matvec_batch_named_dispatch(
        mmap,
        cuda,
        &[&q_name, &k_name, &v_name, &ik_name],
        h,
        &mut [&mut q_gate, &mut k, &mut v, &mut raw_idx_k],
    )?;

    let q_norm_w = read_f32_vec_mmap(mmap, &format!("blk.{}.attn_q_norm.weight", layer))?;
    let k_norm_w = read_f32_vec_mmap(mmap, &format!("blk.{}.attn_k_norm.weight", layer))?;

    let y_gated = qsa_attend_token(
        mmap,
        cuda,
        hp,
        layer,
        pos,
        h,
        &q_gate,
        &k,
        &v,
        &raw_idx_k,
        &q_norm_w,
        &k_norm_w,
        qsa,
    )?;

    let mut out = vec![0.0_f32; hp.hidden_size];
    matvec_named_dispatch(mmap, cuda, &format!("blk.{}.attn_output.weight", layer), &y_gated, &mut out)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn forward_qsa2_layer(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    layer: usize,
    pos0: usize,
    h0: &[f32],
    h1: &[f32],
    qsa: &mut QsaLayerState,
    max_ctx: usize,
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    let pos1 = pos0 + 1;
    if pos1 >= max_ctx {
        return Err(EngineError::InvalidShape(format!(
            "position {} exceeds max_ctx {}",
            pos1, max_ctx
        )));
    }
    let n_q = hp.head_count;
    let n_kv = hp.head_count_kv;
    let d_h = hp.key_length;
    let idx_k_dim = hp.indexer_key_length;

    let mut q_gate0 = vec![0.0_f32; n_q * 2 * d_h];
    let mut q_gate1 = vec![0.0_f32; n_q * 2 * d_h];
    let mut k0 = vec![0.0_f32; n_kv * d_h];
    let mut k1 = vec![0.0_f32; n_kv * d_h];
    let mut v0 = vec![0.0_f32; n_kv * d_h];
    let mut v1 = vec![0.0_f32; n_kv * d_h];
    let mut ik0 = vec![0.0_f32; idx_k_dim];
    let mut ik1 = vec![0.0_f32; idx_k_dim];

    let q_name = format!("blk.{}.attn_q.weight", layer);
    let k_name = format!("blk.{}.attn_k.weight", layer);
    let v_name = format!("blk.{}.attn_v.weight", layer);
    let ik_name = format!("blk.{}.indexer.k_proj.weight", layer);
    matvec2_batch_named_dispatch(
        mmap,
        cuda,
        &[&q_name, &k_name, &v_name, &ik_name],
        h0,
        h1,
        &mut [&mut q_gate0, &mut k0, &mut v0, &mut ik0],
        &mut [&mut q_gate1, &mut k1, &mut v1, &mut ik1],
    )?;

    let q_norm_w = read_f32_vec_mmap(mmap, &format!("blk.{}.attn_q_norm.weight", layer))?;
    let k_norm_w = read_f32_vec_mmap(mmap, &format!("blk.{}.attn_k_norm.weight", layer))?;

    let yg0 = qsa_attend_token(
        mmap, cuda, hp, layer, pos0, h0, &q_gate0, &k0, &v0, &ik0, &q_norm_w, &k_norm_w, qsa,
    )?;
    let yg1 = qsa_attend_token(
        mmap, cuda, hp, layer, pos1, h1, &q_gate1, &k1, &v1, &ik1, &q_norm_w, &k_norm_w, qsa,
    )?;

    let mut out0 = vec![0.0_f32; hp.hidden_size];
    let mut out1 = vec![0.0_f32; hp.hidden_size];
    matvec2_named_dispatch(
        mmap,
        cuda,
        &format!("blk.{}.attn_output.weight", layer),
        &yg0,
        &yg1,
        &mut out0,
        &mut out1,
    )?;
    Ok((out0, out1))
}

#[derive(Default)]
struct MoeScratch {
    g0: Vec<f32>,
    g1: Vec<f32>,
    u0: Vec<f32>,
    u1: Vec<f32>,
    h0: Vec<f32>,
    h1: Vec<f32>,
    d0: Vec<f32>,
    d1: Vec<f32>,
}

impl MoeScratch {
    fn ensure_single(&mut self, ff: usize, hidden: usize) {
        if self.g0.len() != ff {
            self.g0.resize(ff, 0.0);
            self.u0.resize(ff, 0.0);
            self.h0.resize(ff, 0.0);
        }
        if self.d0.len() != hidden {
            self.d0.resize(hidden, 0.0);
        }
    }

    fn ensure_pair(&mut self, ff: usize, hidden: usize) {
        self.ensure_single(ff, hidden);
        if self.g1.len() != ff {
            self.g1.resize(ff, 0.0);
            self.u1.resize(ff, 0.0);
            self.h1.resize(ff, 0.0);
        }
        if self.d1.len() != hidden {
            self.d1.resize(hidden, 0.0);
        }
    }
}

thread_local! {
    static MOE_SCRATCH: RefCell<MoeScratch> = RefCell::new(MoeScratch::default());
}

/// Execute CPU-fallback routed experts in parallel using thread-local scratch
/// buffers (zero per-expert heap allocations), checking Tier 2 `warm_ram`
/// before Tier 3 cold mmap, and add weighted outputs into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cpu_experts_parallel(
    mmap: &SplitGgufMmap,
    layer: usize,
    hidden_size: usize,
    expert_ff_len: usize,
    expert_count: usize,
    h: &[f32],
    routed: &[(usize, f32)],
    out: &mut [f32],
    warm_ram: Option<&WarmRamExpertCache>,
) -> Result<(), EngineError> {
    if routed.is_empty() {
        return Ok(());
    }
    let gate_name = format!("blk.{}.ffn_gate_exps.weight", layer);
    let up_name = format!("blk.{}.ffn_up_exps.weight", layer);
    let down_name = format!("blk.{}.ffn_down_exps.weight", layer);

    let gate_ty = mmap.get_tensor(&gate_name)?.info.ggml_type;
    let up_ty = mmap.get_tensor(&up_name)?.info.ggml_type;
    let down_ty = mmap.get_tensor(&down_name)?.info.ggml_type;

    let gate_bytes = mmap.tensor_bytes(&gate_name)?;
    let up_bytes = mmap.tensor_bytes(&up_name)?;
    let down_bytes = mmap.tensor_bytes(&down_name)?;

    let partials: Vec<(f32, Vec<f32>)> = routed
        .par_iter()
        .map(|&(e, w)| -> Result<(f32, Vec<f32>), EngineError> {
            let (g_ty, g_slice, u_ty, u_slice, d_ty, d_slice) = if let Some(re) =
                warm_ram.and_then(|rc| rc.lookup_counted(layer, e as u32, 1))
            {
                (
                    re.gate_ty,
                    re.gate.as_slice(),
                    re.up_ty,
                    re.up.as_slice(),
                    re.down_ty,
                    re.down.as_slice(),
                )
            } else {
                (
                    gate_ty,
                    expert_slice_bytes(gate_ty, gate_bytes, expert_ff_len, hidden_size, expert_count, e)?,
                    up_ty,
                    expert_slice_bytes(up_ty, up_bytes, expert_ff_len, hidden_size, expert_count, e)?,
                    down_ty,
                    expert_slice_bytes(down_ty, down_bytes, hidden_size, expert_ff_len, expert_count, e)?,
                )
            };

            MOE_SCRATCH.with(|cell| {
                let mut s = cell.borrow_mut();
                s.ensure_single(expert_ff_len, hidden_size);
                let MoeScratch { g0, u0, h0, d0, .. } = &mut *s;
                matvec_quantized_serial(g_ty, g_slice, expert_ff_len, hidden_size, h, g0)?;
                matvec_quantized_serial(u_ty, u_slice, expert_ff_len, hidden_size, h, u0)?;
                for i in 0..expert_ff_len {
                    h0[i] = silu(g0[i]) * u0[i];
                }
                matvec_quantized_serial(d_ty, d_slice, hidden_size, expert_ff_len, h0, d0)?;
                Ok((w, d0.clone()))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    for (w, e_down) in partials {
        for d in 0..hidden_size {
            out[d] += w * e_down[d];
        }
    }
    Ok(())
}

/// Execute batched 2-token CPU-fallback routed experts in parallel using
/// `matvec2_quantized_serial` for shared experts, Tier 2 `warm_ram` before Tier 3
/// cold mmap, and thread-local scratch buffers, adding weighted outputs into
/// `out0` and `out1`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn run_cpu_experts_pair_parallel(
    mmap: &SplitGgufMmap,
    layer: usize,
    hidden_size: usize,
    expert_ff_len: usize,
    expert_count: usize,
    h0: &[f32],
    h1: &[f32],
    jobs: &[(usize, Option<f32>, Option<f32>)],
    out0: &mut [f32],
    out1: &mut [f32],
    warm_ram: Option<&WarmRamExpertCache>,
) -> Result<(), EngineError> {
    if jobs.is_empty() {
        return Ok(());
    }
    let gate_name = format!("blk.{}.ffn_gate_exps.weight", layer);
    let up_name = format!("blk.{}.ffn_up_exps.weight", layer);
    let down_name = format!("blk.{}.ffn_down_exps.weight", layer);

    let gate_ty = mmap.get_tensor(&gate_name)?.info.ggml_type;
    let up_ty = mmap.get_tensor(&up_name)?.info.ggml_type;
    let down_ty = mmap.get_tensor(&down_name)?.info.ggml_type;

    let gate_bytes = mmap.tensor_bytes(&gate_name)?;
    let up_bytes = mmap.tensor_bytes(&up_name)?;
    let down_bytes = mmap.tensor_bytes(&down_name)?;

    let partials: Vec<(Option<(f32, Vec<f32>)>, Option<(f32, Vec<f32>)>)> = jobs
        .par_iter()
        .map(
            |&(e, w0_opt, w1_opt)| -> Result<(Option<(f32, Vec<f32>)>, Option<(f32, Vec<f32>)>), EngineError> {
                let uses = (w0_opt.is_some() as u64) + (w1_opt.is_some() as u64);
                let (g_ty, g_slice, u_ty, u_slice, d_ty, d_slice) = if let Some(re) =
                    warm_ram.and_then(|rc| rc.lookup_counted(layer, e as u32, uses))
                {
                    (
                        re.gate_ty,
                        re.gate.as_slice(),
                        re.up_ty,
                        re.up.as_slice(),
                        re.down_ty,
                        re.down.as_slice(),
                    )
                } else {
                    (
                        gate_ty,
                        expert_slice_bytes(gate_ty, gate_bytes, expert_ff_len, hidden_size, expert_count, e)?,
                        up_ty,
                        expert_slice_bytes(up_ty, up_bytes, expert_ff_len, hidden_size, expert_count, e)?,
                        down_ty,
                        expert_slice_bytes(down_ty, down_bytes, hidden_size, expert_ff_len, expert_count, e)?,
                    )
                };

                MOE_SCRATCH.with(|cell| {
                    let mut s = cell.borrow_mut();
                    s.ensure_pair(expert_ff_len, hidden_size);
                    let MoeScratch {
                        g0,
                        g1,
                        u0,
                        u1,
                        h0: hid0,
                        h1: hid1,
                        d0,
                        d1,
                    } = &mut *s;
                    match (w0_opt, w1_opt) {
                        (Some(w0), Some(w1)) => {
                            matvec2_quantized_serial(
                                g_ty, g_slice, expert_ff_len, hidden_size, h0, h1, g0, g1,
                            )?;
                            matvec2_quantized_serial(
                                u_ty, u_slice, expert_ff_len, hidden_size, h0, h1, u0, u1,
                            )?;
                            for i in 0..expert_ff_len {
                                hid0[i] = silu(g0[i]) * u0[i];
                                hid1[i] = silu(g1[i]) * u1[i];
                            }
                            matvec2_quantized_serial(
                                d_ty, d_slice, hidden_size, expert_ff_len, hid0, hid1, d0, d1,
                            )?;
                            Ok((Some((w0, d0.clone())), Some((w1, d1.clone()))))
                        }
                        (Some(w0), None) => {
                            matvec_quantized_serial(
                                g_ty, g_slice, expert_ff_len, hidden_size, h0, g0,
                            )?;
                            matvec_quantized_serial(
                                u_ty, u_slice, expert_ff_len, hidden_size, h0, u0,
                            )?;
                            for i in 0..expert_ff_len {
                                hid0[i] = silu(g0[i]) * u0[i];
                            }
                            matvec_quantized_serial(
                                d_ty, d_slice, hidden_size, expert_ff_len, hid0, d0,
                            )?;
                            Ok((Some((w0, d0.clone())), None))
                        }
                        (None, Some(w1)) => {
                            matvec_quantized_serial(
                                g_ty, g_slice, expert_ff_len, hidden_size, h1, g0,
                            )?;
                            matvec_quantized_serial(
                                u_ty, u_slice, expert_ff_len, hidden_size, h1, u0,
                            )?;
                            for i in 0..expert_ff_len {
                                hid0[i] = silu(g0[i]) * u0[i];
                            }
                            matvec_quantized_serial(
                                d_ty, d_slice, hidden_size, expert_ff_len, hid0, d0,
                            )?;
                            Ok((None, Some((w1, d0.clone()))))
                        }
                        (None, None) => Ok((None, None)),
                    }
                })
            },
        )
        .collect::<Result<Vec<_>, _>>()?;

    for (p0, p1) in partials {
        if let Some((w0, dn0)) = p0 {
            for d in 0..hidden_size {
                out0[d] += w0 * dn0[d];
            }
        }
        if let Some((w1, dn1)) = p1 {
            for d in 0..hidden_size {
                out1[d] += w1 * dn1[d];
            }
        }
    }
    Ok(())
}

/// Parallelized MoE layer: outer Rayon loop across the 8 selected experts using
/// single-threaded `matvec_*_serial` inside each worker (eliminating 960 inner
/// fork-join barriers per token).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_moe_layer(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    layer: usize,
    token_id: u32,
    token_idx: usize,
    h: &[f32],
    trace: Option<&mut TraceWriter>,
    cache_mgr: Option<&ExpertCacheManager>,
    warm_ram: Option<&WarmRamExpertCache>,
    mut profile: Option<&mut DecodeProfile>,
) -> Result<Vec<f32>, EngineError> {
    // 1. Router logits -> top-8 gating
    let t_router = profile.as_ref().map(|_| Instant::now());
    let mut router_logits = vec![0.0_f32; hp.expert_count];
    matvec_named_dispatch(mmap, cuda, &format!("blk.{}.ffn_gate_inp.weight", layer), h, &mut router_logits)?;
    let chosen = topk_gating(&router_logits, hp.expert_used_count);
    let experts: Vec<u32> = chosen.iter().map(|&(idx, _)| idx as u32).collect();
    let weights: Vec<f32> = chosen.iter().map(|&(_, w)| w).collect();

    if let Some(writer) = trace {
        writer.record(&ExpertTraceRecord {
            token_idx,
            token_id,
            layer,
            experts: experts.clone(),
            weights: weights.clone(),
        })?;
    }

    if let Some(mgr) = cache_mgr {
        mgr.request_prefetch(layer, &experts);
    }
    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_router) {
        p.moe_router_ms += t.elapsed().as_secs_f64() * 1000.0;
    }

    // 2. Execute ONLY the 8 selected routed experts (VRAM GPU LRU cache or parallel CPU AVX2)
    let t_exp = profile.as_ref().map(|_| Instant::now());
    let mut out = vec![0.0_f32; hp.hidden_size];

    #[cfg(feature = "cuda")]
    let used_gpu_experts = if let Some(rt) = cuda {
        if layer < hp.num_layers {
            if let Some(ref static_cache) = rt.static_cache {
                static_cache.forward_experts_split(layer, h, &chosen, &mut out, warm_ram)?;
                true
            } else if let Some(ref gpu_cache) = rt.expert_cache {
                gpu_cache.request_prefetch(layer, &experts);
                gpu_cache.forward_experts_gpu(layer, h, &chosen, &mut out, warm_ram)?;
                true
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(not(feature = "cuda"))]
    let used_gpu_experts = {
        let _ = cuda;
        false
    };

    if !used_gpu_experts {
        if let Some(mgr) = cache_mgr {
            let expert_outputs: Vec<Vec<f32>> = experts
                .par_iter()
                .map(|&exp_id| -> Result<Vec<f32>, EngineError> {
                    let cached = mgr.get_or_load(layer, exp_id)?;
                    let mut e_gate = vec![0.0_f32; hp.expert_ff_len];
                    let mut e_up = vec![0.0_f32; hp.expert_ff_len];
                    let mut e_hidden = vec![0.0_f32; hp.expert_ff_len];
                    let mut e_down = vec![0.0_f32; hp.hidden_size];
                    matvec_quantized_serial(
                        GGML_TYPE_Q8_0,
                        &cached.gate_q8,
                        hp.expert_ff_len,
                        hp.hidden_size,
                        h,
                        &mut e_gate,
                    )?;
                    matvec_quantized_serial(
                        GGML_TYPE_Q8_0,
                        &cached.up_q8,
                        hp.expert_ff_len,
                        hp.hidden_size,
                        h,
                        &mut e_up,
                    )?;
                    for i in 0..hp.expert_ff_len {
                        e_hidden[i] = silu(e_gate[i]) * e_up[i];
                    }
                    matvec_quantized_serial(
                        GGML_TYPE_Q8_0,
                        &cached.down_q8,
                        hp.hidden_size,
                        hp.expert_ff_len,
                        &e_hidden,
                        &mut e_down,
                    )?;
                    Ok(e_down)
                })
                .collect::<Result<Vec<_>, _>>()?;
            for (e_down, &w) in expert_outputs.iter().zip(weights.iter()) {
                for d in 0..hp.hidden_size {
                    out[d] += w * e_down[d];
                }
            }
        } else {
            run_cpu_experts_parallel(
                mmap,
                layer,
                hp.hidden_size,
                hp.expert_ff_len,
                hp.expert_count,
                h,
                &chosen,
                &mut out,
                warm_ram,
            )?;
        }
    }
    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_exp) {
        p.moe_experts_ms += t.elapsed().as_secs_f64() * 1000.0;
    }

    // 3. Shared expert + sigmoid gate
    let t_sh = profile.as_ref().map(|_| Instant::now());
    #[cfg(feature = "cuda")]
    let shared_done_gpu = if let Some(rt) = cuda {
        if let Some(sh_out) = rt.dense.forward_shared_expert_gpu(layer, h)? {
            for d in 0..hp.hidden_size {
                out[d] += sh_out[d];
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(not(feature = "cuda"))]
    let shared_done_gpu = false;

    if !shared_done_gpu {
        let mut sh_gate = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_up = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_hidden = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_down = vec![0.0_f32; hp.hidden_size];
        matvec_named_dispatch(mmap, cuda, &format!("blk.{}.ffn_gate_shexp.weight", layer), h, &mut sh_gate)?;
        matvec_named_dispatch(mmap, cuda, &format!("blk.{}.ffn_up_shexp.weight", layer), h, &mut sh_up)?;
        for i in 0..hp.shared_ff_len {
            sh_hidden[i] = silu(sh_gate[i]) * sh_up[i];
        }
        matvec_named_dispatch(
            mmap,
            cuda,
            &format!("blk.{}.ffn_down_shexp.weight", layer),
            &sh_hidden,
            &mut sh_down,
        )?;

        let sh_gate_inp_w = read_f32_vec_mmap(mmap, &format!("blk.{}.ffn_gate_inp_shexp.weight", layer))?;
        let mut dot_sh = 0.0_f32;
        for d in 0..hp.hidden_size {
            dot_sh += h[d] * sh_gate_inp_w[d];
        }
        let g_shared = sigmoid(dot_sh);
        for d in 0..hp.hidden_size {
            out[d] += g_shared * sh_down[d];
        }
    }
    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_sh) {
        p.moe_shared_ms += t.elapsed().as_secs_f64() * 1000.0;
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn forward_moe2_layer(
    mmap: &SplitGgufMmap,
    cuda: Option<&CudaRuntime>,
    hp: &Qwen4HyperParams,
    layer: usize,
    tok0: u32,
    tok1: u32,
    pos0: usize,
    h0: &[f32],
    h1: &[f32],
    collect_traces: bool,
    cache_mgr: Option<&ExpertCacheManager>,
    warm_ram: Option<&WarmRamExpertCache>,
    mut profile: Option<&mut DecodeProfile>,
) -> Result<(Vec<f32>, Vec<f32>, Option<ExpertTraceRecord>, Option<ExpertTraceRecord>), EngineError> {
    let t_router = profile.as_ref().map(|_| Instant::now());
    let mut rlog0 = vec![0.0_f32; hp.expert_count];
    let mut rlog1 = vec![0.0_f32; hp.expert_count];
    matvec2_named_dispatch(
        mmap,
        cuda,
        &format!("blk.{}.ffn_gate_inp.weight", layer),
        h0,
        h1,
        &mut rlog0,
        &mut rlog1,
    )?;

    let chosen0 = topk_gating(&rlog0, hp.expert_used_count);
    let chosen1 = topk_gating(&rlog1, hp.expert_used_count);
    let experts0: Vec<u32> = chosen0.iter().map(|&(idx, _)| idx as u32).collect();
    let weights0: Vec<f32> = chosen0.iter().map(|&(_, w)| w).collect();
    let experts1: Vec<u32> = chosen1.iter().map(|&(idx, _)| idx as u32).collect();
    let weights1: Vec<f32> = chosen1.iter().map(|&(_, w)| w).collect();

    let tr0 = collect_traces.then(|| ExpertTraceRecord {
        token_idx: pos0,
        token_id: tok0,
        layer,
        experts: experts0.clone(),
        weights: weights0.clone(),
    });
    let tr1 = collect_traces.then(|| ExpertTraceRecord {
        token_idx: pos0 + 1,
        token_id: tok1,
        layer,
        experts: experts1.clone(),
        weights: weights1.clone(),
    });

    if let Some(mgr) = cache_mgr {
        mgr.request_prefetch(layer, &experts0);
        mgr.request_prefetch(layer, &experts1);
    }
    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_router) {
        p.moe_router_ms += t.elapsed().as_secs_f64() * 1000.0;
    }

    let t_exp = profile.as_ref().map(|_| Instant::now());
    let mut out0 = vec![0.0_f32; hp.hidden_size];
    let mut out1 = vec![0.0_f32; hp.hidden_size];

    #[cfg(feature = "cuda")]
    let used_gpu_experts = if let Some(rt) = cuda {
        if layer < hp.num_layers {
            if let Some(ref static_cache) = rt.static_cache {
                static_cache.forward_experts_pair_split(
                    layer,
                    h0,
                    h1,
                    &chosen0,
                    &chosen1,
                    &mut out0,
                    &mut out1,
                    warm_ram,
                )?;
                true
            } else if let Some(ref gpu_cache) = rt.expert_cache {
                gpu_cache.request_prefetch(layer, &experts0);
                gpu_cache.request_prefetch(layer, &experts1);
                gpu_cache.forward_experts_gpu_pair(
                    layer,
                    h0,
                    h1,
                    &chosen0,
                    &chosen1,
                    &mut out0,
                    &mut out1,
                    warm_ram,
                )?;
                true
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(not(feature = "cuda"))]
    let used_gpu_experts = {
        let _ = cuda;
        false
    };

    if !used_gpu_experts {
        if let Some(mgr) = cache_mgr {
            let mut jobs: Vec<(u32, bool, bool)> = Vec::with_capacity(experts0.len() + experts1.len());
            for &e in &experts0 {
                if let Some(j) = jobs.iter_mut().find(|x| x.0 == e) {
                    j.1 = true;
                } else {
                    jobs.push((e, true, false));
                }
            }
            for &e in &experts1 {
                if let Some(j) = jobs.iter_mut().find(|x| x.0 == e) {
                    j.2 = true;
                } else {
                    jobs.push((e, false, true));
                }
            }

            let job_results: Vec<(u32, Option<Vec<f32>>, Option<Vec<f32>>)> = jobs
                .par_iter()
                .map(|&(exp_id, u0, u1)| -> Result<(u32, Option<Vec<f32>>, Option<Vec<f32>>), EngineError> {
                    let cached = mgr.get_or_load(layer, exp_id)?;
                    if u0 && u1 {
                        let mut g0 = vec![0.0_f32; hp.expert_ff_len];
                        let mut g1 = vec![0.0_f32; hp.expert_ff_len];
                        let mut up0 = vec![0.0_f32; hp.expert_ff_len];
                        let mut up1 = vec![0.0_f32; hp.expert_ff_len];
                        let mut hid0 = vec![0.0_f32; hp.expert_ff_len];
                        let mut hid1 = vec![0.0_f32; hp.expert_ff_len];
                        let mut d0 = vec![0.0_f32; hp.hidden_size];
                        let mut d1 = vec![0.0_f32; hp.hidden_size];
                        matvec2_quantized_serial(
                            GGML_TYPE_Q8_0, &cached.gate_q8, hp.expert_ff_len, hp.hidden_size, h0, h1, &mut g0, &mut g1,
                        )?;
                        matvec2_quantized_serial(
                            GGML_TYPE_Q8_0, &cached.up_q8, hp.expert_ff_len, hp.hidden_size, h0, h1, &mut up0, &mut up1,
                        )?;
                        for i in 0..hp.expert_ff_len {
                            hid0[i] = silu(g0[i]) * up0[i];
                            hid1[i] = silu(g1[i]) * up1[i];
                        }
                        matvec2_quantized_serial(
                            GGML_TYPE_Q8_0, &cached.down_q8, hp.hidden_size, hp.expert_ff_len, &hid0, &hid1, &mut d0, &mut d1,
                        )?;
                        Ok((exp_id, Some(d0), Some(d1)))
                    } else {
                        let hx = if u0 { h0 } else { h1 };
                        let mut g = vec![0.0_f32; hp.expert_ff_len];
                        let mut up = vec![0.0_f32; hp.expert_ff_len];
                        let mut hid = vec![0.0_f32; hp.expert_ff_len];
                        let mut dn = vec![0.0_f32; hp.hidden_size];
                        matvec_quantized_serial(
                            GGML_TYPE_Q8_0, &cached.gate_q8, hp.expert_ff_len, hp.hidden_size, hx, &mut g,
                        )?;
                        matvec_quantized_serial(
                            GGML_TYPE_Q8_0, &cached.up_q8, hp.expert_ff_len, hp.hidden_size, hx, &mut up,
                        )?;
                        for i in 0..hp.expert_ff_len {
                            hid[i] = silu(g[i]) * up[i];
                        }
                        matvec_quantized_serial(
                            GGML_TYPE_Q8_0, &cached.down_q8, hp.hidden_size, hp.expert_ff_len, &hid, &mut dn,
                        )?;
                        if u0 {
                            Ok((exp_id, Some(dn), None))
                        } else {
                            Ok((exp_id, None, Some(dn)))
                        }
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;

            for (&exp_id, &w) in experts0.iter().zip(weights0.iter()) {
                if let Some((_, Some(ref dn0), _)) = job_results.iter().find(|r| r.0 == exp_id) {
                    for d in 0..hp.hidden_size {
                        out0[d] += w * dn0[d];
                    }
                }
            }
            for (&exp_id, &w) in experts1.iter().zip(weights1.iter()) {
                if let Some((_, _, Some(ref dn1))) = job_results.iter().find(|r| r.0 == exp_id) {
                    for d in 0..hp.hidden_size {
                        out1[d] += w * dn1[d];
                    }
                }
            }
        } else {
            let mut jobs: Vec<(usize, Option<f32>, Option<f32>)> =
                Vec::with_capacity(chosen0.len() + chosen1.len());
            for &(e, w) in &chosen0 {
                if let Some(j) = jobs.iter_mut().find(|x| x.0 == e) {
                    j.1 = Some(w);
                } else {
                    jobs.push((e, Some(w), None));
                }
            }
            for &(e, w) in &chosen1 {
                if let Some(j) = jobs.iter_mut().find(|x| x.0 == e) {
                    j.2 = Some(w);
                } else {
                    jobs.push((e, None, Some(w)));
                }
            }
            run_cpu_experts_pair_parallel(
                mmap,
                layer,
                hp.hidden_size,
                hp.expert_ff_len,
                hp.expert_count,
                h0,
                h1,
                &jobs,
                &mut out0,
                &mut out1,
                warm_ram,
            )?;
        }
    }
    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_exp) {
        p.moe_experts_ms += t.elapsed().as_secs_f64() * 1000.0;
    }

    let t_sh = profile.as_ref().map(|_| Instant::now());
    #[cfg(feature = "cuda")]
    let shared_done_gpu = if let Some(rt) = cuda {
        if let Some((sd0, sd1)) = rt.dense.forward_shared_expert_gpu_pair(layer, h0, h1)? {
            for d in 0..hp.hidden_size {
                out0[d] += sd0[d];
                out1[d] += sd1[d];
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(not(feature = "cuda"))]
    let shared_done_gpu = false;

    if !shared_done_gpu {
        let mut sh_g0 = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_g1 = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_u0 = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_u1 = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_h0 = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_h1 = vec![0.0_f32; hp.shared_ff_len];
        let mut sh_d0 = vec![0.0_f32; hp.hidden_size];
        let mut sh_d1 = vec![0.0_f32; hp.hidden_size];

        matvec2_named_dispatch(
            mmap,
            cuda,
            &format!("blk.{}.ffn_gate_shexp.weight", layer),
            h0,
            h1,
            &mut sh_g0,
            &mut sh_g1,
        )?;
        matvec2_named_dispatch(
            mmap,
            cuda,
            &format!("blk.{}.ffn_up_shexp.weight", layer),
            h0,
            h1,
            &mut sh_u0,
            &mut sh_u1,
        )?;
        for i in 0..hp.shared_ff_len {
            sh_h0[i] = silu(sh_g0[i]) * sh_u0[i];
            sh_h1[i] = silu(sh_g1[i]) * sh_u1[i];
        }
        matvec2_named_dispatch(
            mmap,
            cuda,
            &format!("blk.{}.ffn_down_shexp.weight", layer),
            &sh_h0,
            &sh_h1,
            &mut sh_d0,
            &mut sh_d1,
        )?;

        let sh_gate_inp_w = read_f32_vec_mmap(mmap, &format!("blk.{}.ffn_gate_inp_shexp.weight", layer))?;
        let mut dot0 = 0.0_f32;
        let mut dot1 = 0.0_f32;
        for d in 0..hp.hidden_size {
            dot0 += h0[d] * sh_gate_inp_w[d];
            dot1 += h1[d] * sh_gate_inp_w[d];
        }
        let g0 = sigmoid(dot0);
        let g1 = sigmoid(dot1);
        for d in 0..hp.hidden_size {
            out0[d] += g0 * sh_d0[d];
            out1[d] += g1 * sh_d1[d];
        }
    }
    if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_sh) {
        p.moe_shared_ms += t.elapsed().as_secs_f64() * 1000.0;
    }

    Ok((out0, out1, tr0, tr1))
}

impl Qwen4Model {
    fn forward_gdn(
        &self,
        layer: usize,
        h: &[f32],
        state: &mut KvAndRecurrentState,
        cuda: Option<&CudaRuntime>,
    ) -> Result<Vec<f32>, EngineError> {
        let hp = &self.hp;
        let gdn = state.gdn[layer]
            .as_mut()
            .ok_or_else(|| EngineError::InvalidShape(format!("missing GDN state at {}", layer)))?;

        let val_dim = hp.ssm_inner_size;
        let conv_dim = gdn.conv_dim;

        let mut qkv_z = vec![0.0_f32; conv_dim + val_dim];
        let mut ba = vec![0.0_f32; 2 * hp.ssm_time_step_rank];
        let qkvz_name = format!("blk.{}.attn_qkv_gate.weight", layer);
        let ba_name = format!("blk.{}.ssm_beta_alpha.weight", layer);
        matvec_batch_named_dispatch(
            &self.mmap,
            cuda,
            &[&qkvz_name, &ba_name],
            h,
            &mut [&mut qkv_z, &mut ba],
        )?;
        let qkv_raw = &qkv_z[0..conv_dim];
        let z = &qkv_z[conv_dim..conv_dim + val_dim];
        let b_raw = &ba[0..hp.ssm_time_step_rank];
        let a_raw = &ba[hp.ssm_time_step_rank..2 * hp.ssm_time_step_rank];

        let conv_w = self.read_f32_vec(&format!("blk.{}.ssm_conv1d.weight", layer))?;
        let ssm_a = self.read_f32_vec(&format!("blk.{}.ssm_a", layer))?;
        let dt_bias = self.read_f32_vec(&format!("blk.{}.ssm_dt.bias", layer))?;
        let ssm_norm_w = self.read_f32_vec(&format!("blk.{}.ssm_norm.weight", layer))?;

        let y_all = gdn_step_token(
            hp, gdn, qkv_raw, z, b_raw, a_raw, &conv_w, &ssm_a, &dt_bias, &ssm_norm_w,
        );

        let mut out = vec![0.0_f32; hp.hidden_size];
        matvec_named_dispatch(&self.mmap, cuda, &format!("blk.{}.ssm_out.weight", layer), &y_all, &mut out)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_gdn2(
        &self,
        layer: usize,
        h0: &[f32],
        h1: &[f32],
        state: &mut KvAndRecurrentState,
        cuda: Option<&CudaRuntime>,
    ) -> Result<(Vec<f32>, Vec<f32>, (Vec<f32>, Vec<f32>)), EngineError> {
        let hp = &self.hp;
        let gdn = state.gdn[layer]
            .as_mut()
            .ok_or_else(|| EngineError::InvalidShape(format!("missing GDN state at {}", layer)))?;

        let val_dim = hp.ssm_inner_size;
        let conv_dim = gdn.conv_dim;

        let mut qkvz0 = vec![0.0_f32; conv_dim + val_dim];
        let mut qkvz1 = vec![0.0_f32; conv_dim + val_dim];
        let mut ba0 = vec![0.0_f32; 2 * hp.ssm_time_step_rank];
        let mut ba1 = vec![0.0_f32; 2 * hp.ssm_time_step_rank];
        let qkvz_name = format!("blk.{}.attn_qkv_gate.weight", layer);
        let ba_name = format!("blk.{}.ssm_beta_alpha.weight", layer);
        matvec2_batch_named_dispatch(
            &self.mmap,
            cuda,
            &[&qkvz_name, &ba_name],
            h0,
            h1,
            &mut [&mut qkvz0, &mut ba0],
            &mut [&mut qkvz1, &mut ba1],
        )?;

        let conv_w = self.read_f32_vec(&format!("blk.{}.ssm_conv1d.weight", layer))?;
        let ssm_a = self.read_f32_vec(&format!("blk.{}.ssm_a", layer))?;
        let dt_bias = self.read_f32_vec(&format!("blk.{}.ssm_dt.bias", layer))?;
        let ssm_norm_w = self.read_f32_vec(&format!("blk.{}.ssm_norm.weight", layer))?;

        let y0 = gdn_step_token(
            hp,
            gdn,
            &qkvz0[0..conv_dim],
            &qkvz0[conv_dim..conv_dim + val_dim],
            &ba0[0..hp.ssm_time_step_rank],
            &ba0[hp.ssm_time_step_rank..2 * hp.ssm_time_step_rank],
            &conv_w,
            &ssm_a,
            &dt_bias,
            &ssm_norm_w,
        );
        let gdn_ckpt = (gdn.conv_state.clone(), gdn.s_state.clone());

        let y1 = gdn_step_token(
            hp,
            gdn,
            &qkvz1[0..conv_dim],
            &qkvz1[conv_dim..conv_dim + val_dim],
            &ba1[0..hp.ssm_time_step_rank],
            &ba1[hp.ssm_time_step_rank..2 * hp.ssm_time_step_rank],
            &conv_w,
            &ssm_a,
            &dt_bias,
            &ssm_norm_w,
        );

        let mut out0 = vec![0.0_f32; hp.hidden_size];
        let mut out1 = vec![0.0_f32; hp.hidden_size];
        matvec2_named_dispatch(
            &self.mmap,
            cuda,
            &format!("blk.{}.ssm_out.weight", layer),
            &y0,
            &y1,
            &mut out0,
            &mut out1,
        )?;
        Ok((out0, out1, gdn_ckpt))
    }

    fn forward_qsa(
        &self,
        layer: usize,
        pos: usize,
        h: &[f32],
        state: &mut KvAndRecurrentState,
        cuda: Option<&CudaRuntime>,
    ) -> Result<Vec<f32>, EngineError> {
        let max_ctx = state.max_ctx;
        let qsa = state.qsa[layer]
            .as_mut()
            .ok_or_else(|| EngineError::InvalidShape(format!("missing QSA state at {}", layer)))?;
        forward_qsa_layer(&self.mmap, cuda, &self.hp, layer, pos, h, qsa, max_ctx)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_core(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut KvAndRecurrentState,
        mut trace: Option<&mut TraceWriter>,
        token_idx: usize,
        cache_mgr: Option<&ExpertCacheManager>,
        warm_ram: Option<&WarmRamExpertCache>,
        cuda: Option<&CudaRuntime>,
        mut profile: Option<&mut DecodeProfile>,
    ) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        let hp = &self.hp;
        let hc_dim = hp.hc_count * hp.hidden_size;

        // 1. Token embedding row lookup + repeat across 4 HC streams
        let t_emb = profile.as_ref().map(|_| Instant::now());
        let emb_info = self.mmap.get_tensor("token_embd.weight")?.info.clone();
        let emb_row = self.mmap.row_bytes("token_embd.weight", token_id as usize)?;
        let mut x0 = vec![0.0_f32; hp.hidden_size];
        dequantize_row(emb_info.ggml_type, emb_row, &mut x0)?;

        let mut res = vec![0.0_f32; hc_dim];
        for g in 0..hp.hc_count {
            res[g * hp.hidden_size..(g + 1) * hp.hidden_size].copy_from_slice(&x0);
        }
        if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_emb) {
            p.embed_ple_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        let mut xn = vec![0.0_f32; hc_dim];
        let mut h_mix = vec![0.0_f32; hp.hidden_size];
        let mut inject = vec![0.0_f32; hp.hc_count];

        // 2. Decoder layers 0..40
        for layer in 0..hp.num_layers {
            if hp.ple_layers.contains(&layer) {
                let t_ple = profile.as_ref().map(|_| Instant::now());
                self.apply_ple(layer, token_id, &mut res, state, cuda)?;
                if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_ple) {
                    p.embed_ple_ms += t.elapsed().as_secs_f64() * 1000.0;
                }
            }

            // Token-mixer HC block
            let t_hc1 = profile.as_ref().map(|_| Instant::now());
            let hc_attn_norm_w = self.read_f32_vec(&format!("blk.{}.hc_attn_norm.weight", layer))?;
            grouped_rmsnorm(
                &res,
                &hc_attn_norm_w,
                hp.hc_count,
                hp.hidden_size,
                hp.rms_norm_eps,
                false,
                &mut xn,
            );
            hc_mix_and_inject_mmap(
                &self.mmap,
                cuda,
                hp,
                &xn,
                &format!("blk.{}.hc_attn_down_inject.weight", layer),
                &format!("blk.{}.hc_attn_up.weight", layer),
                &mut h_mix,
                &mut inject,
            )?;
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_hc1) {
                p.hc_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            let t_mix = profile.as_ref().map(|_| Instant::now());
            let is_gdn = hp.recurrent_layers[layer];
            let mixer_out = if is_gdn {
                self.forward_gdn(layer, &h_mix, state, cuda)?
            } else {
                self.forward_qsa(layer, pos, &h_mix, state, cuda)?
            };
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_mix) {
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                if is_gdn {
                    p.gdn_ms += ms;
                } else {
                    p.qsa_ms += ms;
                }
            }

            let t_hc2 = profile.as_ref().map(|_| Instant::now());
            self.hc_combine(&mut res, &mixer_out, &inject);

            // MoE FFN HC block
            let hc_ffn_norm_w = self.read_f32_vec(&format!("blk.{}.hc_ffn_norm.weight", layer))?;
            grouped_rmsnorm(
                &res,
                &hc_ffn_norm_w,
                hp.hc_count,
                hp.hidden_size,
                hp.rms_norm_eps,
                false,
                &mut xn,
            );
            hc_mix_and_inject_mmap(
                &self.mmap,
                cuda,
                hp,
                &xn,
                &format!("blk.{}.hc_ffn_down_inject.weight", layer),
                &format!("blk.{}.hc_ffn_up.weight", layer),
                &mut h_mix,
                &mut inject,
            )?;
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_hc2) {
                p.hc_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            let moe_out = forward_moe_layer(
                &self.mmap,
                cuda,
                hp,
                layer,
                token_id,
                token_idx,
                &h_mix,
                trace.as_deref_mut(),
                cache_mgr,
                warm_ram,
                profile.as_deref_mut(),
            )?;

            let t_hc3 = profile.as_ref().map(|_| Instant::now());
            self.hc_combine(&mut res, &moe_out, &inject);
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_hc3) {
                p.hc_ms += t.elapsed().as_secs_f64() * 1000.0;
            }
        }

        let target_hidden = res.clone();

        let t_hc_out = profile.as_ref().map(|_| Instant::now());
        let out_hc_norm_w = self.read_f32_vec("output_hc_norm.weight")?;
        grouped_rmsnorm(
            &res,
            &out_hc_norm_w,
            hp.hc_count,
            hp.hidden_size,
            hp.rms_norm_eps,
            false,
            &mut xn,
        );
        hc_final_mix_mmap(
            &self.mmap,
            cuda,
            hp,
            &xn,
            "output_hc_down.weight",
            "output_hc_up.weight",
            &mut h_mix,
        )?;
        if let (Some(p), Some(t)) = (profile, t_hc_out) {
            p.hc_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        Ok((h_mix, target_hidden))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_greedy_with_hidden(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut KvAndRecurrentState,
        trace: Option<&mut TraceWriter>,
        token_idx: usize,
        cache_mgr: Option<&ExpertCacheManager>,
        warm_ram: Option<&WarmRamExpertCache>,
        cuda: Option<&CudaRuntime>,
        mut profile: Option<&mut DecodeProfile>,
    ) -> Result<(u32, Vec<f32>), EngineError> {
        let (h_mix, target_hidden) = self.forward_token_core(
            token_id,
            pos,
            state,
            trace,
            token_idx,
            cache_mgr,
            warm_ram,
            cuda,
            profile.as_deref_mut(),
        )?;
        let t_lm = profile.as_ref().map(|_| Instant::now());
        let next_tok = lm_head_argmax_dispatch(&self.mmap, cuda, &self.hp, &h_mix)?;
        if let (Some(p), Some(t)) = (profile, t_lm) {
            p.lm_head_ms += t.elapsed().as_secs_f64() * 1000.0;
            p.tokens_profiled += 1;
        }
        Ok((next_tok, target_hidden))
    }

    /// Run a full 40-layer forward pass for a single token `token_id` at
    /// position `pos`, returning `(logits, pre_output_4stream_hidden)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token_with_hidden(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut KvAndRecurrentState,
        trace: Option<&mut TraceWriter>,
        token_idx: usize,
        cache_mgr: Option<&ExpertCacheManager>,
        mut profile: Option<&mut DecodeProfile>,
    ) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        let (h_mix, target_hidden) = self.forward_token_core(
            token_id,
            pos,
            state,
            trace,
            token_idx,
            cache_mgr,
            None,
            None,
            profile.as_deref_mut(),
        )?;
        let t_lm = profile.as_ref().map(|_| Instant::now());
        let mut logits = vec![0.0_f32; self.hp.vocab_size];
        if self.mmap.get_tensor("output.weight").is_ok() {
            self.matvec_named("output.weight", &h_mix, &mut logits)?;
        } else {
            self.matvec_named("token_embd.weight", &h_mix, &mut logits)?;
        }
        if let (Some(p), Some(t)) = (profile, t_lm) {
            p.lm_head_ms += t.elapsed().as_secs_f64() * 1000.0;
            p.tokens_profiled += 1;
        }
        Ok((logits, target_hidden))
    }

    /// Run a full 40-layer forward pass for a single token `token_id` at
    /// position `pos`, returning logits of length `vocab_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        state: &mut KvAndRecurrentState,
        trace: Option<&mut TraceWriter>,
        token_idx: usize,
        cache_mgr: Option<&ExpertCacheManager>,
        profile: Option<&mut DecodeProfile>,
    ) -> Result<Vec<f32>, EngineError> {
        let (logits, _) = self.forward_token_with_hidden(
            token_id,
            pos,
            state,
            trace,
            token_idx,
            cache_mgr,
            profile,
        )?;
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_two_tokens_core(
        &self,
        tok0: u32,
        tok1: u32,
        pos0: usize,
        state: &mut KvAndRecurrentState,
        collect_traces: bool,
        cache_mgr: Option<&ExpertCacheManager>,
        warm_ram: Option<&WarmRamExpertCache>,
        cuda: Option<&CudaRuntime>,
        mut profile: Option<&mut DecodeProfile>,
    ) -> Result<
        (
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            StateCheckpoint,
            Vec<ExpertTraceRecord>,
            Vec<ExpertTraceRecord>,
        ),
        EngineError,
    > {
        let hp = &self.hp;
        let hc_dim = hp.hc_count * hp.hidden_size;

        let qsa_lens_tok0: Vec<Option<usize>> = state
            .qsa
            .iter()
            .map(|opt| opt.as_ref().map(|q| q.len(hp) + 1))
            .collect();
        let mut gdn_ckpt: Vec<Option<(Vec<f32>, Vec<f32>)>> = vec![None; hp.num_layers];
        let mut ple_hist_ckpt = state.ple_token_history.clone();
        let mut ple_conv_ckpt = state.ple_conv_state.clone();

        let t_emb = profile.as_ref().map(|_| Instant::now());
        let emb_info = self.mmap.get_tensor("token_embd.weight")?.info.clone();
        let mut x0 = vec![0.0_f32; hp.hidden_size];
        let mut x1 = vec![0.0_f32; hp.hidden_size];
        dequantize_row(
            emb_info.ggml_type,
            self.mmap.row_bytes("token_embd.weight", tok0 as usize)?,
            &mut x0,
        )?;
        dequantize_row(
            emb_info.ggml_type,
            self.mmap.row_bytes("token_embd.weight", tok1 as usize)?,
            &mut x1,
        )?;

        let mut res0 = vec![0.0_f32; hc_dim];
        let mut res1 = vec![0.0_f32; hc_dim];
        for g in 0..hp.hc_count {
            let s = g * hp.hidden_size;
            let e = s + hp.hidden_size;
            res0[s..e].copy_from_slice(&x0);
            res1[s..e].copy_from_slice(&x1);
        }
        if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_emb) {
            p.embed_ple_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        let mut xn0 = vec![0.0_f32; hc_dim];
        let mut xn1 = vec![0.0_f32; hc_dim];
        let mut h0 = vec![0.0_f32; hp.hidden_size];
        let mut h1 = vec![0.0_f32; hp.hidden_size];
        let mut inj0 = vec![0.0_f32; hp.hc_count];
        let mut inj1 = vec![0.0_f32; hp.hc_count];
        let mut tok0_traces = Vec::new();
        let mut tok1_traces = Vec::new();

        for layer in 0..hp.num_layers {
            if hp.ple_layers.contains(&layer) {
                let t_ple = profile.as_ref().map(|_| Instant::now());
                self.apply_ple(layer, tok0, &mut res0, state, cuda)?;
                ple_hist_ckpt = state.ple_token_history.clone();
                ple_conv_ckpt = state.ple_conv_state.clone();
                self.apply_ple(layer, tok1, &mut res1, state, cuda)?;
                if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_ple) {
                    p.embed_ple_ms += t.elapsed().as_secs_f64() * 1000.0;
                }
            }

            let t_hc1 = profile.as_ref().map(|_| Instant::now());
            let hc_attn_norm_w = self.read_f32_vec(&format!("blk.{}.hc_attn_norm.weight", layer))?;
            grouped_rmsnorm(
                &res0,
                &hc_attn_norm_w,
                hp.hc_count,
                hp.hidden_size,
                hp.rms_norm_eps,
                false,
                &mut xn0,
            );
            grouped_rmsnorm(
                &res1,
                &hc_attn_norm_w,
                hp.hc_count,
                hp.hidden_size,
                hp.rms_norm_eps,
                false,
                &mut xn1,
            );
            hc_mix_and_inject2_mmap(
                &self.mmap,
                cuda,
                hp,
                &xn0,
                &xn1,
                &format!("blk.{}.hc_attn_down_inject.weight", layer),
                &format!("blk.{}.hc_attn_up.weight", layer),
                &mut h0,
                &mut inj0,
                &mut h1,
                &mut inj1,
            )?;
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_hc1) {
                p.hc_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            let t_mix = profile.as_ref().map(|_| Instant::now());
            let is_gdn = hp.recurrent_layers[layer];
            let (mix0, mix1) = if is_gdn {
                let (m0, m1, ckpt) = self.forward_gdn2(layer, &h0, &h1, state, cuda)?;
                gdn_ckpt[layer] = Some(ckpt);
                (m0, m1)
            } else {
                let max_ctx = state.max_ctx;
                let qsa = state.qsa[layer].as_mut().ok_or_else(|| {
                    EngineError::InvalidShape(format!("missing QSA state at {}", layer))
                })?;
                forward_qsa2_layer(&self.mmap, cuda, hp, layer, pos0, &h0, &h1, qsa, max_ctx)?
            };
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_mix) {
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                if is_gdn {
                    p.gdn_ms += ms;
                } else {
                    p.qsa_ms += ms;
                }
            }

            let t_hc2 = profile.as_ref().map(|_| Instant::now());
            self.hc_combine(&mut res0, &mix0, &inj0);
            self.hc_combine(&mut res1, &mix1, &inj1);

            let hc_ffn_norm_w = self.read_f32_vec(&format!("blk.{}.hc_ffn_norm.weight", layer))?;
            grouped_rmsnorm(
                &res0,
                &hc_ffn_norm_w,
                hp.hc_count,
                hp.hidden_size,
                hp.rms_norm_eps,
                false,
                &mut xn0,
            );
            grouped_rmsnorm(
                &res1,
                &hc_ffn_norm_w,
                hp.hc_count,
                hp.hidden_size,
                hp.rms_norm_eps,
                false,
                &mut xn1,
            );
            hc_mix_and_inject2_mmap(
                &self.mmap,
                cuda,
                hp,
                &xn0,
                &xn1,
                &format!("blk.{}.hc_ffn_down_inject.weight", layer),
                &format!("blk.{}.hc_ffn_up.weight", layer),
                &mut h0,
                &mut inj0,
                &mut h1,
                &mut inj1,
            )?;
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_hc2) {
                p.hc_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            let (moe0, moe1, tr0, tr1) = forward_moe2_layer(
                &self.mmap,
                cuda,
                hp,
                layer,
                tok0,
                tok1,
                pos0,
                &h0,
                &h1,
                collect_traces,
                cache_mgr,
                warm_ram,
                profile.as_deref_mut(),
            )?;
            if let Some(r0) = tr0 {
                tok0_traces.push(r0);
            }
            if let Some(r1) = tr1 {
                tok1_traces.push(r1);
            }

            let t_hc3 = profile.as_ref().map(|_| Instant::now());
            self.hc_combine(&mut res0, &moe0, &inj0);
            self.hc_combine(&mut res1, &moe1, &inj1);
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), t_hc3) {
                p.hc_ms += t.elapsed().as_secs_f64() * 1000.0;
            }
        }

        let hidden0 = res0.clone();
        let hidden1 = res1.clone();

        let t_hc_out = profile.as_ref().map(|_| Instant::now());
        let out_hc_norm_w = self.read_f32_vec("output_hc_norm.weight")?;
        grouped_rmsnorm(
            &res0,
            &out_hc_norm_w,
            hp.hc_count,
            hp.hidden_size,
            hp.rms_norm_eps,
            false,
            &mut xn0,
        );
        grouped_rmsnorm(
            &res1,
            &out_hc_norm_w,
            hp.hc_count,
            hp.hidden_size,
            hp.rms_norm_eps,
            false,
            &mut xn1,
        );
        hc_final_mix2_mmap(
            &self.mmap,
            cuda,
            hp,
            &xn0,
            &xn1,
            "output_hc_down.weight",
            "output_hc_up.weight",
            &mut h0,
            &mut h1,
        )?;
        if let (Some(p), Some(t)) = (profile, t_hc_out) {
            p.hc_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        let ckpt = StateCheckpoint {
            gdn: gdn_ckpt,
            qsa_lens: qsa_lens_tok0,
            ple_token_history: ple_hist_ckpt,
            ple_conv_state: ple_conv_ckpt,
        };
        Ok((h0, hidden0, h1, hidden1, ckpt, tok0_traces, tok1_traces))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_two_tokens_greedy(
        &self,
        tok0: u32,
        tok1: u32,
        pos0: usize,
        state: &mut KvAndRecurrentState,
        collect_traces: bool,
        cache_mgr: Option<&ExpertCacheManager>,
        warm_ram: Option<&WarmRamExpertCache>,
        cuda: Option<&CudaRuntime>,
        mut profile: Option<&mut DecodeProfile>,
    ) -> Result<
        (
            u32,
            Vec<f32>,
            u32,
            Vec<f32>,
            StateCheckpoint,
            Vec<ExpertTraceRecord>,
            Vec<ExpertTraceRecord>,
        ),
        EngineError,
    > {
        let (h0, hidden0, h1, hidden1, ckpt, tr0, tr1) = self.forward_two_tokens_core(
            tok0,
            tok1,
            pos0,
            state,
            collect_traces,
            cache_mgr,
            warm_ram,
            cuda,
            profile.as_deref_mut(),
        )?;
        let t_lm = profile.as_ref().map(|_| Instant::now());
        let (y0, y1) = lm_head_argmax2_dispatch(&self.mmap, cuda, &self.hp, &h0, &h1)?;
        if let (Some(p), Some(t)) = (profile, t_lm) {
            p.lm_head_ms += t.elapsed().as_secs_f64() * 1000.0;
            p.tokens_profiled += 2;
        }
        Ok((y0, hidden0, y1, hidden1, ckpt, tr0, tr1))
    }

    /// Run a 2-token batched forward pass for `(tok0, tok1)` at `(pos0, pos0 + 1)`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_two_tokens(
        &self,
        tok0: u32,
        tok1: u32,
        pos0: usize,
        state: &mut KvAndRecurrentState,
        collect_traces: bool,
        cache_mgr: Option<&ExpertCacheManager>,
        mut profile: Option<&mut DecodeProfile>,
    ) -> Result<
        (
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            StateCheckpoint,
            Vec<ExpertTraceRecord>,
            Vec<ExpertTraceRecord>,
        ),
        EngineError,
    > {
        let (h0, hidden0, h1, hidden1, ckpt, tr0, tr1) = self.forward_two_tokens_core(
            tok0,
            tok1,
            pos0,
            state,
            collect_traces,
            cache_mgr,
            None,
            None,
            profile.as_deref_mut(),
        )?;

        let t_lm = profile.as_ref().map(|_| Instant::now());
        let mut logits0 = vec![0.0_f32; self.hp.vocab_size];
        let mut logits1 = vec![0.0_f32; self.hp.vocab_size];
        let lm_name = if self.mmap.get_tensor("output.weight").is_ok() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        self.matvec2_named(lm_name, &h0, &h1, &mut logits0, &mut logits1)?;
        if let (Some(p), Some(t)) = (profile, t_lm) {
            p.lm_head_ms += t.elapsed().as_secs_f64() * 1000.0;
            p.tokens_profiled += 2;
        }

        Ok((logits0, hidden0, logits1, hidden1, ckpt, tr0, tr1))
    }

    /// Greedy (temperature 0) generation on CPU.
    pub fn generate_greedy(
        &self,
        prompt: &str,
        n_predict: usize,
        trace_path: Option<&Path>,
        cache_mgr: Option<&ExpertCacheManager>,
        enable_profile: bool,
    ) -> Result<GenerateStats, EngineError> {
        self.generate_greedy_with_cuda(prompt, n_predict, trace_path, cache_mgr, None, enable_profile)
    }

    /// Greedy (temperature 0) generation with optional `CudaRuntime` GPU acceleration.
    pub fn generate_greedy_with_cuda(
        &self,
        prompt: &str,
        n_predict: usize,
        trace_path: Option<&Path>,
        cache_mgr: Option<&ExpertCacheManager>,
        cuda: Option<&CudaRuntime>,
        enable_profile: bool,
    ) -> Result<GenerateStats, EngineError> {
        self.generate_greedy_with_cuda_and_ram(
            prompt,
            n_predict,
            trace_path,
            cache_mgr,
            None,
            cuda,
            enable_profile,
        )
    }

    /// Greedy (temperature 0) generation with optional `WarmRamExpertCache` and
    /// `CudaRuntime` GPU acceleration.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_with_cuda_and_ram(
        &self,
        prompt: &str,
        n_predict: usize,
        trace_path: Option<&Path>,
        cache_mgr: Option<&ExpertCacheManager>,
        warm_ram: Option<&WarmRamExpertCache>,
        cuda: Option<&CudaRuntime>,
        enable_profile: bool,
    ) -> Result<GenerateStats, EngineError> {
        let prompt_ids = self.tokenizer.encode(prompt);
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidShape(
                "prompt encoded to zero tokens".into(),
            ));
        }

        let mut trace_writer = match trace_path {
            Some(p) => {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                Some(TraceWriter::create(p)?)
            }
            None => None,
        };

        let mut state = KvAndRecurrentState::new(&self.hp, DEFAULT_MAX_CTX);
        let mut profile = enable_profile.then(DecodeProfile::default);

        let prefill_start = Instant::now();
        let mut next_tok = 0u32;
        for (pos, &tok_id) in prompt_ids.iter().enumerate() {
            let (tok, _) = self.forward_token_greedy_with_hidden(
                tok_id,
                pos,
                &mut state,
                trace_writer.as_mut(),
                pos,
                cache_mgr,
                warm_ram,
                cuda,
                profile.as_mut(),
            )?;
            next_tok = tok;
        }
        let prefill_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated_ids = Vec::with_capacity(n_predict);
        let eos = self.tokenizer.eos_token_id();

        let decode_start = Instant::now();
        let mut decode_steps = 0usize;
        if n_predict > 0 {
            for step in 0..n_predict {
                generated_ids.push(next_tok);
                if Some(next_tok) == eos || step + 1 >= n_predict {
                    break;
                }
                let pos = prompt_ids.len() + step;
                let (tok, _) = self.forward_token_greedy_with_hidden(
                    next_tok,
                    pos,
                    &mut state,
                    trace_writer.as_mut(),
                    pos,
                    cache_mgr,
                    warm_ram,
                    cuda,
                    profile.as_mut(),
                )?;
                decode_steps += 1;
                next_tok = tok;
            }
        }
        let decode_secs = decode_start.elapsed().as_secs_f64();

        if let Some(ref mut w) = trace_writer {
            w.flush()?;
        }

        let prompt_tok_s = prompt_ids.len() as f64 / prefill_secs.max(1e-9);
        let decode_tok_s = if decode_steps > 0 {
            decode_steps as f64 / decode_secs.max(1e-9)
        } else if !generated_ids.is_empty() {
            generated_ids.len() as f64 / prefill_secs.max(1e-9)
        } else {
            0.0
        };
        let generated_text = self.tokenizer.decode(&generated_ids);

        Ok(GenerateStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated_ids.len(),
            prefill_secs,
            decode_secs,
            prompt_tok_s,
            decode_tok_s,
            generated_ids,
            generated_text,
            profile,
            mtp_drafted: 0,
            mtp_accepted: 0,
            mtp_accept_rate: 0.0,
        })
    }

    /// Greedy (temperature 0) speculative generation using `blk.40.*` MTP draft
    /// head on CPU.
    pub fn generate_greedy_mtp(
        &self,
        prompt: &str,
        n_predict: usize,
        trace_path: Option<&Path>,
        cache_mgr: Option<&ExpertCacheManager>,
        enable_profile: bool,
    ) -> Result<GenerateStats, EngineError> {
        self.generate_greedy_mtp_with_cuda(
            prompt,
            n_predict,
            trace_path,
            cache_mgr,
            None,
            enable_profile,
        )
    }

    /// Greedy (temperature 0) speculative generation using `blk.40.*` MTP draft
    /// head + 2-token batched verification + optional `CudaRuntime` GPU acceleration.
    pub fn generate_greedy_mtp_with_cuda(
        &self,
        prompt: &str,
        n_predict: usize,
        trace_path: Option<&Path>,
        cache_mgr: Option<&ExpertCacheManager>,
        cuda: Option<&CudaRuntime>,
        enable_profile: bool,
    ) -> Result<GenerateStats, EngineError> {
        self.generate_greedy_mtp_with_cuda_and_ram(
            prompt,
            n_predict,
            trace_path,
            cache_mgr,
            None,
            cuda,
            enable_profile,
        )
    }

    /// Greedy (temperature 0) speculative generation using `blk.40.*` MTP draft
    /// head + 2-token batched verification + optional `WarmRamExpertCache` and
    /// `CudaRuntime` GPU acceleration.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_mtp_with_cuda_and_ram(
        &self,
        prompt: &str,
        n_predict: usize,
        trace_path: Option<&Path>,
        cache_mgr: Option<&ExpertCacheManager>,
        warm_ram: Option<&WarmRamExpertCache>,
        cuda: Option<&CudaRuntime>,
        enable_profile: bool,
    ) -> Result<GenerateStats, EngineError> {
        self.generate_greedy_mtp_with_draft_vocab(
            prompt,
            n_predict,
            trace_path,
            cache_mgr,
            warm_ram,
            cuda,
            enable_profile,
            0,
        )
    }

    /// Greedy (temperature 0) speculative generation using `blk.40.*` MTP draft
    /// head with optional draft vocabulary pruning (`mtp_draft_vocab > 0`),
    /// 2-token batched verification against the full vocabulary, and optional
    /// `WarmRamExpertCache` / `CudaRuntime` GPU acceleration.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_mtp_with_draft_vocab(
        &self,
        prompt: &str,
        n_predict: usize,
        trace_path: Option<&Path>,
        cache_mgr: Option<&ExpertCacheManager>,
        warm_ram: Option<&WarmRamExpertCache>,
        cuda: Option<&CudaRuntime>,
        enable_profile: bool,
        mtp_draft_vocab: usize,
    ) -> Result<GenerateStats, EngineError> {
        let prompt_ids = self.tokenizer.encode(prompt);
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidShape(
                "prompt encoded to zero tokens".into(),
            ));
        }

        let mtp = MtpDraftHead::from_model(self)?;
        let mut mtp_state = MtpState::new(&self.hp, DEFAULT_MAX_CTX);
        let mut draft_vocab = (mtp_draft_vocab > 0 && mtp_draft_vocab < self.hp.vocab_size)
            .then(|| {
                let mut dv = DraftVocabSet::new(mtp_draft_vocab, self.hp.vocab_size);
                for &id in &prompt_ids {
                    dv.insert_token(id);
                }
                dv
            });

        let mut trace_writer = match trace_path {
            Some(p) => {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                Some(TraceWriter::create(p)?)
            }
            None => None,
        };

        let mut state = KvAndRecurrentState::new(&self.hp, DEFAULT_MAX_CTX);
        let mut profile = enable_profile.then(DecodeProfile::default);

        let prefill_start = Instant::now();
        let mut first_tok = 0u32;
        let mut last_hidden = Vec::new();
        for (pos, &tok_id) in prompt_ids.iter().enumerate() {
            let (tok, hidden) = self.forward_token_greedy_with_hidden(
                tok_id,
                pos,
                &mut state,
                trace_writer.as_mut(),
                pos,
                cache_mgr,
                warm_ram,
                cuda,
                profile.as_mut(),
            )?;
            if pos + 1 < prompt_ids.len() {
                let t_mtp = profile.as_ref().map(|_| Instant::now());
                mtp.prefill_step_with_cuda(
                    prompt_ids[pos + 1],
                    &hidden,
                    pos,
                    &mut mtp_state,
                    cuda,
                )?;
                if let (Some(p), Some(t)) = (profile.as_mut(), t_mtp) {
                    p.mtp_ms += t.elapsed().as_secs_f64() * 1000.0;
                }
            }
            first_tok = tok;
            last_hidden = hidden;
        }
        let prefill_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated_ids = Vec::with_capacity(n_predict);
        let eos = self.tokenizer.eos_token_id();
        let decode_start = Instant::now();
        let mut decode_steps = 0usize;
        let mut mtp_drafted = 0usize;
        let mut mtp_accepted = 0usize;

        if n_predict > 0 {
            let mut t_cur = first_tok;
            generated_ids.push(t_cur);
            if let Some(ref mut dv) = draft_vocab {
                dv.insert_token(t_cur);
                dv.record_verified_token(t_cur);
            }
            let mut prev_hidden = last_hidden;
            let mut target_pos = prompt_ids.len();

            while generated_ids.len() < n_predict && Some(t_cur) != eos {
                if generated_ids.len() + 1 == n_predict {
                    let (tok, _hidden) = self.forward_token_greedy_with_hidden(
                        t_cur,
                        target_pos,
                        &mut state,
                        trace_writer.as_mut(),
                        target_pos,
                        cache_mgr,
                        warm_ram,
                        cuda,
                        profile.as_mut(),
                    )?;
                    decode_steps += 1;
                    t_cur = tok;
                    generated_ids.push(t_cur);
                    break;
                }

                // 1. Draft d1 at position (target_pos - 1)
                let t_mtp = profile.as_ref().map(|_| Instant::now());
                let d1 = match draft_vocab.as_ref().filter(|dv| !dv.use_full_vocab()) {
                    Some(dv) => mtp.draft_next_pruned_with_cuda(
                        &prev_hidden,
                        t_cur,
                        target_pos - 1,
                        &mut mtp_state,
                        cuda,
                        dv.as_slice(),
                    )?,
                    None => mtp.draft_next_with_cuda(
                        &prev_hidden,
                        t_cur,
                        target_pos - 1,
                        &mut mtp_state,
                        cuda,
                    )?,
                };
                if let (Some(p), Some(t)) = (profile.as_mut(), t_mtp) {
                    p.mtp_ms += t.elapsed().as_secs_f64() * 1000.0;
                }
                mtp_drafted += 1;

                // 2. Verify [t_cur, d1] in a single 2-token batched pass
                let (y0, hidden0, y1, hidden1, post_tok0_ckpt, tok0_tr, tok1_tr) =
                    self.forward_two_tokens_greedy(
                        t_cur,
                        d1,
                        target_pos,
                        &mut state,
                        trace_writer.is_some(),
                        cache_mgr,
                        warm_ram,
                        cuda,
                        profile.as_mut(),
                    )?;

                if let Some(ref mut w) = trace_writer {
                    for rec in &tok0_tr {
                        w.record(rec)?;
                    }
                }

                if let Some(ref mut dv) = draft_vocab {
                    dv.record_draft_outcome(y0 == d1);
                }

                if y0 == d1 {
                    mtp_accepted += 1;
                    if let Some(ref mut w) = trace_writer {
                        for rec in &tok1_tr {
                            w.record(rec)?;
                        }
                    }
                    generated_ids.push(d1);
                    if let Some(ref mut dv) = draft_vocab {
                        dv.insert_token(d1);
                        dv.record_verified_token(d1);
                    }
                    decode_steps += 1;
                    if Some(d1) == eos || generated_ids.len() >= n_predict {
                        break;
                    }

                    generated_ids.push(y1);
                    if let Some(ref mut dv) = draft_vocab {
                        dv.insert_token(y1);
                        dv.record_verified_token(y1);
                    }
                    decode_steps += 1;
                    if Some(y1) == eos || generated_ids.len() >= n_predict {
                        break;
                    }

                    // Refresh MTP KV cache for target_pos with verified (d1, hidden0)
                    let t_mtp_ref = profile.as_ref().map(|_| Instant::now());
                    mtp.prefill_step_with_cuda(d1, &hidden0, target_pos, &mut mtp_state, cuda)?;
                    if let (Some(p), Some(t)) = (profile.as_mut(), t_mtp_ref) {
                        p.mtp_ms += t.elapsed().as_secs_f64() * 1000.0;
                    }

                    t_cur = y1;
                    prev_hidden = hidden1;
                    target_pos += 2;
                } else {
                    // Reject d1: roll back target state to exact post-t_cur checkpoint
                    state.restore(&self.hp, &post_tok0_ckpt);
                    generated_ids.push(y0);
                    if let Some(ref mut dv) = draft_vocab {
                        dv.insert_token(y0);
                        dv.record_verified_token(y0);
                    }
                    decode_steps += 1;
                    t_cur = y0;
                    prev_hidden = hidden0;
                    target_pos += 1;
                }
            }
        }
        let decode_secs = decode_start.elapsed().as_secs_f64();

        if let Some(ref mut w) = trace_writer {
            w.flush()?;
        }

        let prompt_tok_s = prompt_ids.len() as f64 / prefill_secs.max(1e-9);
        let decode_tok_s = if decode_steps > 0 {
            decode_steps as f64 / decode_secs.max(1e-9)
        } else if !generated_ids.is_empty() {
            generated_ids.len() as f64 / prefill_secs.max(1e-9)
        } else {
            0.0
        };
        let mtp_accept_rate = if mtp_drafted > 0 {
            mtp_accepted as f64 / mtp_drafted as f64
        } else {
            0.0
        };
        let generated_text = self.tokenizer.decode(&generated_ids);

        Ok(GenerateStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated_ids.len(),
            prefill_secs,
            decode_secs,
            prompt_tok_s,
            decode_tok_s,
            generated_ids,
            generated_text,
            profile,
            mtp_drafted,
            mtp_accepted,
            mtp_accept_rate,
        })
    }

    /// Stream tokens as UTF-8 text chunks via `on_token(delta)`. Returning
    /// `false` from `on_token` cancels generation cleanly.
    pub fn generate_streaming(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        on_token: impl FnMut(&str) -> bool,
    ) -> Result<GenerateStats, EngineError> {
        self.generate_streaming_with_cuda(prompt, max_tokens, temperature, None, None, on_token)
    }

    /// Stream tokens as UTF-8 text chunks with optional `CudaRuntime` and
    /// `WarmRamExpertCache` acceleration. When `temperature <= 1e-6` and the
    /// `blk.40` MTP head is present, automatically engages MTP speculative
    /// decoding with `draft_vocab = 8192` + `forward_two_tokens` and emits
    /// verified tokens immediately to `on_token`. Returning `false` from
    /// `on_token` cancels generation cleanly.
    pub fn generate_streaming_with_cuda(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        warm_ram: Option<&WarmRamExpertCache>,
        cuda: Option<&CudaRuntime>,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> Result<GenerateStats, EngineError> {
        let prompt_ids = self.tokenizer.encode(prompt);
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidShape(
                "prompt encoded to zero tokens".into(),
            ));
        }

        if temperature <= 1e-6 {
            if let Some(mtp) = MtpDraftHead::try_load(&self.mmap) {
                const STREAMING_MTP_DRAFT_VOCAB: usize = 8192;
                let mut mtp_state = MtpState::new(&self.hp, DEFAULT_MAX_CTX);
                let mut draft_vocab = (STREAMING_MTP_DRAFT_VOCAB < self.hp.vocab_size).then(|| {
                    let mut dv = DraftVocabSet::new(STREAMING_MTP_DRAFT_VOCAB, self.hp.vocab_size);
                    for &id in &prompt_ids {
                        dv.insert_token(id);
                    }
                    dv
                });
                let mut state = KvAndRecurrentState::new(&self.hp, DEFAULT_MAX_CTX);

                let prefill_start = Instant::now();
                let mut first_tok = 0u32;
                let mut last_hidden = Vec::new();
                for (pos, &tok_id) in prompt_ids.iter().enumerate() {
                    let (tok, hidden) = self.forward_token_greedy_with_hidden(
                        tok_id,
                        pos,
                        &mut state,
                        None,
                        pos,
                        None,
                        warm_ram,
                        cuda,
                        None,
                    )?;
                    if pos + 1 < prompt_ids.len() {
                        mtp.prefill_step_with_cuda(
                            prompt_ids[pos + 1],
                            &hidden,
                            pos,
                            &mut mtp_state,
                            cuda,
                        )?;
                    }
                    first_tok = tok;
                    last_hidden = hidden;
                }
                let prefill_secs = prefill_start.elapsed().as_secs_f64();

                let mut generated_ids = Vec::with_capacity(max_tokens);
                let mut emitted_bytes = 0usize;
                let eos = self.tokenizer.eos_token_id();
                let decode_start = Instant::now();
                let mut decode_steps = 0usize;
                let mut mtp_drafted = 0usize;
                let mut mtp_accepted = 0usize;

                let mut emit_verified = |tok: u32,
                                         generated_ids: &mut Vec<u32>,
                                         draft_vocab: &mut Option<DraftVocabSet>|
                 -> bool {
                    generated_ids.push(tok);
                    if let Some(ref mut dv) = draft_vocab {
                        dv.insert_token(tok);
                        dv.record_verified_token(tok);
                    }
                    let full_text = self.tokenizer.decode(generated_ids);
                    if full_text.len() > emitted_bytes {
                        let delta = &full_text[emitted_bytes..];
                        emitted_bytes = full_text.len();
                        if !on_token(delta) {
                            return false;
                        }
                    }
                    true
                };

                if max_tokens > 0 && Some(first_tok) != eos {
                    if emit_verified(first_tok, &mut generated_ids, &mut draft_vocab) {
                        let mut t_cur = first_tok;
                        let mut prev_hidden = last_hidden;
                        let mut target_pos = prompt_ids.len();

                        while generated_ids.len() < max_tokens {
                            if generated_ids.len() + 1 == max_tokens {
                                let (tok, _hidden) = self.forward_token_greedy_with_hidden(
                                    t_cur,
                                    target_pos,
                                    &mut state,
                                    None,
                                    target_pos,
                                    None,
                                    warm_ram,
                                    cuda,
                                    None,
                                )?;
                                decode_steps += 1;
                                if Some(tok) != eos {
                                    let _ =
                                        emit_verified(tok, &mut generated_ids, &mut draft_vocab);
                                }
                                break;
                            }

                            let d1 = match draft_vocab.as_ref().filter(|dv| !dv.use_full_vocab()) {
                                Some(dv) => mtp.draft_next_pruned_with_cuda(
                                    &prev_hidden,
                                    t_cur,
                                    target_pos - 1,
                                    &mut mtp_state,
                                    cuda,
                                    dv.as_slice(),
                                )?,
                                None => mtp.draft_next_with_cuda(
                                    &prev_hidden,
                                    t_cur,
                                    target_pos - 1,
                                    &mut mtp_state,
                                    cuda,
                                )?,
                            };
                            mtp_drafted += 1;

                            let (y0, hidden0, y1, hidden1, post_tok0_ckpt, _, _) = self
                                .forward_two_tokens_greedy(
                                    t_cur,
                                    d1,
                                    target_pos,
                                    &mut state,
                                    false,
                                    None,
                                    warm_ram,
                                    cuda,
                                    None,
                                )?;

                            if let Some(ref mut dv) = draft_vocab {
                                dv.record_draft_outcome(y0 == d1);
                            }

                            if y0 == d1 {
                                mtp_accepted += 1;
                                decode_steps += 1;
                                if Some(d1) == eos {
                                    break;
                                }
                                if !emit_verified(d1, &mut generated_ids, &mut draft_vocab) {
                                    break;
                                }
                                if generated_ids.len() >= max_tokens {
                                    break;
                                }

                                decode_steps += 1;
                                if Some(y1) == eos {
                                    break;
                                }
                                if !emit_verified(y1, &mut generated_ids, &mut draft_vocab) {
                                    break;
                                }
                                if generated_ids.len() >= max_tokens {
                                    break;
                                }

                                mtp.prefill_step_with_cuda(
                                    d1,
                                    &hidden0,
                                    target_pos,
                                    &mut mtp_state,
                                    cuda,
                                )?;

                                t_cur = y1;
                                prev_hidden = hidden1;
                                target_pos += 2;
                            } else {
                                state.restore(&self.hp, &post_tok0_ckpt);
                                decode_steps += 1;
                                if Some(y0) == eos {
                                    break;
                                }
                                if !emit_verified(y0, &mut generated_ids, &mut draft_vocab) {
                                    break;
                                }
                                t_cur = y0;
                                prev_hidden = hidden0;
                                target_pos += 1;
                            }
                        }
                    }
                }

                let decode_secs = decode_start.elapsed().as_secs_f64();
                let prompt_tok_s = prompt_ids.len() as f64 / prefill_secs.max(1e-9);
                let decode_tok_s = if decode_steps > 0 {
                    decode_steps as f64 / decode_secs.max(1e-9)
                } else if !generated_ids.is_empty() {
                    generated_ids.len() as f64 / prefill_secs.max(1e-9)
                } else {
                    0.0
                };
                let mtp_accept_rate = if mtp_drafted > 0 {
                    mtp_accepted as f64 / mtp_drafted as f64
                } else {
                    0.0
                };
                let generated_text = self.tokenizer.decode(&generated_ids);

                return Ok(GenerateStats {
                    prompt_tokens: prompt_ids.len(),
                    generated_tokens: generated_ids.len(),
                    prefill_secs,
                    decode_secs,
                    prompt_tok_s,
                    decode_tok_s,
                    generated_ids,
                    generated_text,
                    profile: None,
                    mtp_drafted,
                    mtp_accepted,
                    mtp_accept_rate,
                });
            }
        }

        let mut state = KvAndRecurrentState::new(&self.hp, DEFAULT_MAX_CTX);
        let mut rng_state = 0x517C_C1B7_2722_0A95_u64;

        let step_next_tok = |tok_id: u32,
                             pos: usize,
                             state: &mut KvAndRecurrentState,
                             rng: &mut u64|
         -> Result<u32, EngineError> {
            if temperature <= 1e-6 {
                let (tok, _) = self.forward_token_greedy_with_hidden(
                    tok_id, pos, state, None, pos, None, warm_ram, cuda, None,
                )?;
                Ok(tok)
            } else {
                let (h_mix, _) = self.forward_token_core(
                    tok_id, pos, state, None, pos, None, warm_ram, cuda, None,
                )?;
                let mut logits = vec![0.0_f32; self.hp.vocab_size];
                if self.mmap.get_tensor("output.weight").is_ok() {
                    self.matvec_named("output.weight", &h_mix, &mut logits)?;
                } else {
                    self.matvec_named("token_embd.weight", &h_mix, &mut logits)?;
                }
                Ok(crate::llama_arch::sample_logits(&logits, temperature, rng))
            }
        };

        let prefill_start = Instant::now();
        let mut next_tok = 0u32;
        for (pos, &tok_id) in prompt_ids.iter().enumerate() {
            next_tok = step_next_tok(tok_id, pos, &mut state, &mut rng_state)?;
        }
        let prefill_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated_ids = Vec::with_capacity(max_tokens);
        let mut emitted_bytes = 0usize;
        let eos = self.tokenizer.eos_token_id();
        let decode_start = Instant::now();
        let mut decode_steps = 0usize;

        if max_tokens > 0 {
            for step in 0..max_tokens {
                if Some(next_tok) == eos {
                    break;
                }
                generated_ids.push(next_tok);
                let full_text = self.tokenizer.decode(&generated_ids);
                if full_text.len() > emitted_bytes {
                    let delta = &full_text[emitted_bytes..];
                    emitted_bytes = full_text.len();
                    if !on_token(delta) {
                        break;
                    }
                }
                if step + 1 >= max_tokens {
                    break;
                }
                let pos = prompt_ids.len() + step;
                next_tok = step_next_tok(next_tok, pos, &mut state, &mut rng_state)?;
                decode_steps += 1;
            }
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        let prompt_tok_s = prompt_ids.len() as f64 / prefill_secs.max(1e-9);
        let decode_tok_s = if decode_steps > 0 {
            decode_steps as f64 / decode_secs.max(1e-9)
        } else if !generated_ids.is_empty() {
            generated_ids.len() as f64 / prefill_secs.max(1e-9)
        } else {
            0.0
        };
        let generated_text = self.tokenizer.decode(&generated_ids);

        Ok(GenerateStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated_ids.len(),
            prefill_secs,
            decode_secs,
            prompt_tok_s,
            decode_tok_s,
            generated_ids,
            generated_text,
            profile: None,
            mtp_drafted: 0,
            mtp_accepted: 0,
            mtp_accept_rate: 0.0,
        })
    }
}

pub(crate) fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_shifted_vs_unshifted() {
        let x = [3.0_f32, 4.0];
        let w = [0.5_f32, -0.25];
        // mean(x^2) = (9+16)/2 = 12.5, rms = sqrt(12.5)
        let inv_rms = 1.0 / 12.5_f32.sqrt();
        let mut out_shifted = [0.0_f32; 2];
        let mut out_unshifted = [0.0_f32; 2];

        rmsnorm(&x, &w, 0.0, true, &mut out_shifted);
        rmsnorm(&x, &w, 0.0, false, &mut out_unshifted);

        assert!((out_shifted[0] - 3.0 * inv_rms * 1.5).abs() < 1e-6);
        assert!((out_shifted[1] - 4.0 * inv_rms * 0.75).abs() < 1e-6);
        assert!((out_unshifted[0] - 3.0 * inv_rms * 0.5).abs() < 1e-6);
        assert!((out_unshifted[1] - 4.0 * inv_rms * (-0.25)).abs() < 1e-6);
    }

    #[test]
    fn partial_neox_rope_preserves_norm_and_tail() {
        let (cos, sin) = rope_cos_sin(7, 4, 10_000.0);
        let mut head = [1.0_f32, 2.0, 3.0, 4.0, 99.0, -42.0];
        let norm_before: f32 = head[0..4].iter().map(|v| v * v).sum();
        apply_partial_neox_rope(&mut head, &cos, &sin);
        let norm_after: f32 = head[0..4].iter().map(|v| v * v).sum();

        assert!((norm_before - norm_after).abs() < 1e-5);
        // Untouched dimensions 4..6 remain exact
        assert_eq!(head[4], 99.0);
        assert_eq!(head[5], -42.0);
        // pos=0 is identity
        let (c0, s0) = rope_cos_sin(0, 4, 10_000.0);
        let mut h0 = [1.0_f32, 2.0, 3.0, 4.0];
        apply_partial_neox_rope(&mut h0, &c0, &s0);
        assert_eq!(h0, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn ple_ngram_hash_respects_eos_cut_and_missing_history() {
        let mults = [23703573157769u64, 20109073645365, 8052911324071];
        let offsets = [0u64, 100, 200, 300];
        let vocabs = [97u64, 101, 103, 107];
        let eos = 248044u32;

        // At pos=0 (empty history): both prior slots are cut to EOS.
        let r0 = ple_ngram_row_indices(42, &[], 3, 2, eos, &mults, &offsets, &vocabs);
        // With history [10, eos]: s=1 is eos -> cut=true -> both s=1 and s=2 become eos!
        let r_eos = ple_ngram_row_indices(42, &[10, eos], 3, 2, eos, &mults, &offsets, &vocabs);
        assert_eq!(r0, r_eos);
        assert_eq!(r0.len(), 4);

        // With history [eos, 10]: s=1 is 10, s=2 is eos -> differs from empty history on 3-gram!
        let r_prev10 = ple_ngram_row_indices(42, &[eos, 10], 3, 2, eos, &mults, &offsets, &vocabs);
        assert_ne!(r0[0], r_prev10[0]);
    }

    #[test]
    fn gdn_recurrent_step_is_finite_and_decays() {
        let d_k = 4;
        let d_v = 4;
        let mut s = vec![0.0_f32; d_k * d_v];
        let q = [0.5_f32, 0.0, 0.0, 0.0];
        let k = [1.0_f32, 0.0, 0.0, 0.0];
        let v = [2.0_f32, 4.0, 6.0, 8.0];
        let mut y = [0.0_f32; 4];

        gdn_recurrent_step(&mut s, &q, &k, &v, 0.5, 1.0, d_k, d_v, &mut y);
        // S[0] = v, y = 0.5 * v = [1, 2, 3, 4]
        assert_eq!(y, [1.0, 2.0, 3.0, 4.0]);

        // Second step with zero input and gamma=0.5: state decays by 0.5, beta=0 -> y halves
        let v_zero = [0.0_f32; 4];
        gdn_recurrent_step(&mut s, &q, &k, &v_zero, 0.5, 0.0, d_k, d_v, &mut y);
        assert_eq!(y, [0.5, 1.0, 1.5, 2.0]);
        assert!(s.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn gdn_recurrent_step_avx2_matches_scalar() {
        let d_k = 128usize;
        let d_v = 128usize;
        let mut s_avx: Vec<f32> = (0..d_k * d_v)
            .map(|i| ((i as f32) * 0.0073).sin() * 0.1)
            .collect();
        let mut s_ref = s_avx.clone();
        let q: Vec<f32> = (0..d_k).map(|i| ((i as f32) * 0.031).cos() * 0.1).collect();
        let k: Vec<f32> = (0..d_k).map(|i| ((i as f32) * 0.047).sin() * 0.1).collect();
        let v: Vec<f32> = (0..d_v).map(|i| ((i as f32) * 0.019).sin() * 0.5).collect();
        let mut y_avx = vec![0.0_f32; d_v];
        let mut y_ref = vec![0.0_f32; d_v];

        gdn_recurrent_step(&mut s_avx, &q, &k, &v, 0.87, 0.62, d_k, d_v, &mut y_avx);
        gdn_recurrent_step_scalar(&mut s_ref, &q, &k, &v, 0.87, 0.62, d_k, d_v, &mut y_ref);

        for (a, b) in y_avx.iter().zip(y_ref.iter()) {
            assert!((a - b).abs() < 1e-5, "gdn y mismatch {} vs {}", a, b);
        }
        for (a, b) in s_avx.iter().zip(s_ref.iter()) {
            assert!((a - b).abs() < 1e-5, "gdn s mismatch {} vs {}", a, b);
        }
    }

    #[test]
    #[should_panic(expected = "s_state len")]
    fn gdn_recurrent_step_rejects_short_slices() {
        let mut s = vec![0.0_f32; 8]; // too short for 8 * 8 = 64
        let q = vec![0.0_f32; 8];
        let k = vec![0.0_f32; 8];
        let v = vec![0.0_f32; 8];
        let mut y = vec![0.0_f32; 8];
        gdn_recurrent_step(&mut s, &q, &k, &v, 0.5, 0.5, 8, 8, &mut y);
    }
}
