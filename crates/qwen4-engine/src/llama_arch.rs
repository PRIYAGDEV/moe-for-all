//! Universal pure-Rust dense GGUF Transformer runtime supporting `llama`,
//! `qwen2`, `qwen3`, `mistral`, `gemma2`, and `phi3` architectures.
//!
//! Reuses `SplitGgufMmap`, `GgufTokenizer`, and the AVX2+FMA `matvec_quantized`
//! kernels from `dequant.rs` with zero duplicated dequantization code.

use crate::dequant::{dequantize_row, matvec_quantized};
use crate::gguf_mmap::SplitGgufMmap;
use crate::model::{apply_partial_neox_rope, argmax, rmsnorm, rope_cos_sin, silu, GenerateStats};
use crate::tokenizer::GgufTokenizer;
use crate::EngineError;
use qwen4_core::gguf::MetadataValue;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const LLAMA_DEFAULT_MAX_CTX: usize = 8192;

fn meta_u64(mmap: &SplitGgufMmap, arch: &str, key: &str) -> Option<u64> {
    let md = mmap.metadata();
    let full = format!("{}.{}", arch, key);
    if let Some(v) = md.get(&full).and_then(|m| m.as_u64()) {
        return Some(v);
    }
    let suffix = format!(".{}", key);
    for (k, v) in md {
        if k.ends_with(&suffix) {
            if let Some(n) = v.as_u64() {
                return Some(n);
            }
        }
    }
    None
}

fn meta_f32(mmap: &SplitGgufMmap, arch: &str, key: &str) -> Option<f32> {
    let md = mmap.metadata();
    let as_f32 = |m: &MetadataValue| -> Option<f32> {
        match m {
            MetadataValue::Float32(v) => Some(*v),
            MetadataValue::Float64(v) => Some(*v as f32),
            _ => None,
        }
    };
    let full = format!("{}.{}", arch, key);
    if let Some(v) = md.get(&full).and_then(as_f32) {
        return Some(v);
    }
    let suffix = format!(".{}", key);
    for (k, v) in md {
        if k.ends_with(&suffix) {
            if let Some(f) = as_f32(v) {
                return Some(f);
            }
        }
    }
    None
}

/// Architecture hyperparameters parsed dynamically from GGUF shard 1 metadata.
#[derive(Debug, Clone)]
pub struct LlamaHyperParams {
    pub architecture: String,
    pub block_count: usize,
    pub hidden_size: usize,
    pub inter_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_neox: bool,
    pub rms_eps: f32,
    pub norm_shifted: bool,
    pub embed_scale: f32,
    pub attn_logit_softcap: Option<f32>,
    pub final_logit_softcap: Option<f32>,
    pub vocab_size: usize,
}

impl LlamaHyperParams {
    /// Parse dense transformer hyperparameters from a loaded `SplitGgufMmap`.
    pub fn from_mmap(mmap: &SplitGgufMmap) -> Result<Self, EngineError> {
        let architecture = mmap
            .metadata()
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();
        if !matches!(
            architecture.as_str(),
            "llama" | "qwen2" | "qwen3" | "mistral" | "gemma2" | "phi3"
        ) {
            return Err(EngineError::InvalidShape(format!(
                "unsupported LlamaArchModel architecture '{}'",
                architecture
            )));
        }

        let block_count = meta_u64(mmap, &architecture, "block_count").ok_or_else(|| {
            EngineError::InvalidShape("missing block_count in GGUF metadata".into())
        })? as usize;
        let hidden_size =
            meta_u64(mmap, &architecture, "embedding_length").ok_or_else(|| {
                EngineError::InvalidShape("missing embedding_length in GGUF metadata".into())
            })? as usize;
        let inter_size =
            meta_u64(mmap, &architecture, "feed_forward_length").ok_or_else(|| {
                EngineError::InvalidShape("missing feed_forward_length in GGUF metadata".into())
            })? as usize;
        let n_heads =
            meta_u64(mmap, &architecture, "attention.head_count").ok_or_else(|| {
                EngineError::InvalidShape("missing attention.head_count in GGUF metadata".into())
            })? as usize;
        let n_kv_heads =
            meta_u64(mmap, &architecture, "attention.head_count_kv").unwrap_or(n_heads as u64)
                as usize;
        let head_dim = meta_u64(mmap, &architecture, "attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| hidden_size / n_heads.max(1));
        let rope_dim = meta_u64(mmap, &architecture, "rope.dimension_count")
            .map(|v| v as usize)
            .unwrap_or(head_dim)
            .min(head_dim);
        let rope_freq_base =
            meta_f32(mmap, &architecture, "rope.freq_base").unwrap_or(10_000.0);
        let rms_eps =
            meta_f32(mmap, &architecture, "attention.layer_norm_rms_epsilon").unwrap_or(1e-5);

        let rope_neox = matches!(
            architecture.as_str(),
            "qwen2" | "qwen3" | "gemma2" | "phi3"
        );
        let norm_shifted = architecture == "gemma2";
        let embed_scale = if architecture == "gemma2" {
            (hidden_size as f32).sqrt()
        } else {
            1.0
        };
        let attn_logit_softcap = meta_f32(mmap, &architecture, "attn_logit_softcapping")
            .filter(|&v| v > 0.0);
        let final_logit_softcap = meta_f32(mmap, &architecture, "final_logit_softcapping")
            .filter(|&v| v > 0.0);

        let embd = mmap.get_tensor("token_embd.weight")?;
        let vocab_size = *embd.info.dims.get(1).unwrap_or(&0) as usize;

        Ok(Self {
            architecture,
            block_count,
            hidden_size,
            inter_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base,
            rope_neox,
            rms_eps,
            norm_shifted,
            embed_scale,
            attn_logit_softcap,
            final_logit_softcap,
            vocab_size,
        })
    }
}

/// Preallocated GQA KV cache across all transformer layers.
#[derive(Debug, Clone)]
pub struct LlamaKvCache {
    pub max_ctx: usize,
    pub kv_dim: usize,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl LlamaKvCache {
    pub fn new(hp: &LlamaHyperParams, max_ctx: usize) -> Self {
        let kv_dim = hp.n_kv_heads * hp.head_dim;
        let k = (0..hp.block_count)
            .map(|_| vec![0.0_f32; max_ctx * kv_dim])
            .collect();
        let v = (0..hp.block_count)
            .map(|_| vec![0.0_f32; max_ctx * kv_dim])
            .collect();
        Self {
            max_ctx,
            kv_dim,
            k,
            v,
        }
    }
}

/// Apply standard interleaved RoPE pairs `(2i, 2i + 1)` in place over `rot_dim`.
pub fn apply_interleaved_rope(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let x0 = head[2 * i];
        let x1 = head[2 * i + 1];
        let c = cos[i];
        let s = sin[i];
        head[2 * i] = x0 * c - x1 * s;
        head[2 * i + 1] = x1 * c + x0 * s;
    }
}

/// SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608_f32;
    const COEFF: f32 = 0.044715_f32;
    let inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// GeGLU activation (used by `gemma2`): `out[i] = gelu_tanh(gate[i]) * up[i]`.
pub fn geglu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = gelu_tanh(gate[i]) * up[i];
    }
}

/// Compute causal GQA attention for one query token at sequence length `kv_len = pos + 1`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_token(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    softcap: Option<f32>,
    out: &mut [f32],
) {
    let kv_dim = n_kv_heads * head_dim;
    let heads_per_kv = (n_heads / n_kv_heads.max(1)).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0_f32; kv_len];

    out.fill(0.0);
    for h in 0..n_heads {
        let kv_h = (h / heads_per_kv).min(n_kv_heads - 1);
        let q_h = &q[h * head_dim..(h + 1) * head_dim];

        let mut max_s = f32::NEG_INFINITY;
        for t in 0..kv_len {
            let k_t = &k_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
            let mut dot = 0.0_f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_t[d];
            }
            let mut s = dot * scale;
            if let Some(cap) = softcap {
                s = (s / cap).tanh() * cap;
            }
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }

        let mut sum_exp = 0.0_f32;
        for s in &mut scores {
            let e = (*s - max_s).exp();
            *s = e;
            sum_exp += e;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        for (t, &prob) in scores.iter().enumerate() {
            let w = prob * inv_sum;
            let v_t = &v_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
            for d in 0..head_dim {
                out_h[d] += w * v_t[d];
            }
        }
    }
}

/// Sample next token from `logits` (`temperature <= 0.0` uses exact greedy `argmax`).
pub fn sample_logits(logits: &[f32], temperature: f32, rng_state: &mut u64) -> u32 {
    if temperature <= 0.0 || logits.is_empty() {
        return argmax(logits);
    }

    let inv_temp = 1.0 / temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        let s = v * inv_temp;
        if s > max_l {
            max_l = s;
        }
    }

    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &v in logits {
        let p = ((v * inv_temp - max_l) as f64).exp();
        sum += p;
        probs.push(p);
    }
    if sum <= 0.0 {
        return argmax(logits);
    }

    // xorshift64* PRNG in [0, 1)
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let r = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64)
        / ((1u64 << 53) as f64);

    let target = r * sum;
    let mut cdf = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        cdf += p;
        if cdf >= target {
            return idx as u32;
        }
    }
    (logits.len() - 1) as u32
}

/// Pure-Rust memory-mapped dense GGUF Transformer runtime.
pub struct LlamaArchModel {
    pub mmap: Arc<SplitGgufMmap>,
    pub tokenizer: GgufTokenizer,
    pub hp: LlamaHyperParams,
}

impl LlamaArchModel {
    /// Open and validate a dense GGUF model (shard 1 or single `.gguf`).
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        let mmap = Arc::new(SplitGgufMmap::open(path)?);
        let tokenizer = GgufTokenizer::from_metadata(mmap.metadata())?;
        let hp = LlamaHyperParams::from_mmap(&mmap)?;
        Ok(Self {
            mmap,
            tokenizer,
            hp,
        })
    }

    fn read_1d(&self, name: &str, len: usize) -> Result<Vec<f32>, EngineError> {
        let t = self.mmap.get_tensor(name)?;
        let bytes = self.mmap.tensor_bytes(name)?;
        let mut out = vec![0.0_f32; len];
        dequantize_row(t.info.ggml_type, bytes, &mut out)?;
        Ok(out)
    }

    fn try_read_1d(&self, name: &str, len: usize) -> Result<Option<Vec<f32>>, EngineError> {
        if self.mmap.get_tensor(name).is_err() {
            return Ok(None);
        }
        Ok(Some(self.read_1d(name, len)?))
    }

    fn matvec(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        let t = self.mmap.get_tensor(name)?;
        let bytes = self.mmap.tensor_bytes(name)?;
        matvec_quantized(t.info.ggml_type, bytes, rows, cols, x, out)
    }

    /// Run one autoregressive forward pass at `pos`, updating `kv` and returning logits `[vocab_size]`.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut LlamaKvCache,
    ) -> Result<Vec<f32>, EngineError> {
        if pos >= kv.max_ctx {
            return Err(EngineError::InvalidShape(format!(
                "pos {} exceeds max_ctx {}",
                pos, kv.max_ctx
            )));
        }

        let hidden = self.hp.hidden_size;
        let q_dim = self.hp.n_heads * self.hp.head_dim;
        let kv_dim = self.hp.n_kv_heads * self.hp.head_dim;

        let embd_t = self.mmap.get_tensor("token_embd.weight")?;
        let embd_row = self.mmap.row_bytes("token_embd.weight", token_id as usize)?;
        let mut x = vec![0.0_f32; hidden];
        dequantize_row(embd_t.info.ggml_type, embd_row, &mut x)?;
        if self.hp.embed_scale != 1.0 {
            for v in &mut x {
                *v *= self.hp.embed_scale;
            }
        }

        let (cos, sin) = rope_cos_sin(pos, self.hp.rope_dim, self.hp.rope_freq_base);
        let mut norm_buf = vec![0.0_f32; hidden];
        let mut q_buf = vec![0.0_f32; q_dim];
        let mut k_buf = vec![0.0_f32; kv_dim];
        let mut v_buf = vec![0.0_f32; kv_dim];
        let mut attn_out = vec![0.0_f32; q_dim];
        let mut proj_buf = vec![0.0_f32; hidden];
        let mut gate_buf = vec![0.0_f32; self.hp.inter_size];
        let mut up_buf = vec![0.0_f32; self.hp.inter_size];
        let mut act_buf = vec![0.0_f32; self.hp.inter_size];

        for l in 0..self.hp.block_count {
            let attn_norm_w = self.read_1d(&format!("blk.{}.attn_norm.weight", l), hidden)?;
            rmsnorm(
                &x,
                &attn_norm_w,
                self.hp.rms_eps,
                self.hp.norm_shifted,
                &mut norm_buf,
            );

            let qkv_name = format!("blk.{}.attn_qkv.weight", l);
            if self.mmap.get_tensor(&qkv_name).is_ok() {
                let total_qkv = q_dim + 2 * kv_dim;
                let mut qkv = vec![0.0_f32; total_qkv];
                self.matvec(&qkv_name, total_qkv, hidden, &norm_buf, &mut qkv)?;
                q_buf.copy_from_slice(&qkv[..q_dim]);
                k_buf.copy_from_slice(&qkv[q_dim..q_dim + kv_dim]);
                v_buf.copy_from_slice(&qkv[q_dim + kv_dim..]);
            } else {
                self.matvec(
                    &format!("blk.{}.attn_q.weight", l),
                    q_dim,
                    hidden,
                    &norm_buf,
                    &mut q_buf,
                )?;
                self.matvec(
                    &format!("blk.{}.attn_k.weight", l),
                    kv_dim,
                    hidden,
                    &norm_buf,
                    &mut k_buf,
                )?;
                self.matvec(
                    &format!("blk.{}.attn_v.weight", l),
                    kv_dim,
                    hidden,
                    &norm_buf,
                    &mut v_buf,
                )?;
            }

            if let Some(qb) = self.try_read_1d(&format!("blk.{}.attn_q.bias", l), q_dim)? {
                for i in 0..q_dim {
                    q_buf[i] += qb[i];
                }
            }
            if let Some(kb) = self.try_read_1d(&format!("blk.{}.attn_k.bias", l), kv_dim)? {
                for i in 0..kv_dim {
                    k_buf[i] += kb[i];
                }
            }
            if let Some(vb) = self.try_read_1d(&format!("blk.{}.attn_v.bias", l), kv_dim)? {
                for i in 0..kv_dim {
                    v_buf[i] += vb[i];
                }
            }

            if let Some(qn) =
                self.try_read_1d(&format!("blk.{}.attn_q_norm.weight", l), self.hp.head_dim)?
            {
                let mut tmp = vec![0.0_f32; self.hp.head_dim];
                for h in 0..self.hp.n_heads {
                    let s = h * self.hp.head_dim;
                    rmsnorm(
                        &q_buf[s..s + self.hp.head_dim],
                        &qn,
                        self.hp.rms_eps,
                        self.hp.norm_shifted,
                        &mut tmp,
                    );
                    q_buf[s..s + self.hp.head_dim].copy_from_slice(&tmp);
                }
            }
            if let Some(kn) =
                self.try_read_1d(&format!("blk.{}.attn_k_norm.weight", l), self.hp.head_dim)?
            {
                let mut tmp = vec![0.0_f32; self.hp.head_dim];
                for h in 0..self.hp.n_kv_heads {
                    let s = h * self.hp.head_dim;
                    rmsnorm(
                        &k_buf[s..s + self.hp.head_dim],
                        &kn,
                        self.hp.rms_eps,
                        self.hp.norm_shifted,
                        &mut tmp,
                    );
                    k_buf[s..s + self.hp.head_dim].copy_from_slice(&tmp);
                }
            }

            for h in 0..self.hp.n_heads {
                let s = h * self.hp.head_dim;
                if self.hp.rope_neox {
                    apply_partial_neox_rope(&mut q_buf[s..s + self.hp.rope_dim], &cos, &sin);
                } else {
                    apply_interleaved_rope(&mut q_buf[s..s + self.hp.rope_dim], &cos, &sin);
                }
            }
            for h in 0..self.hp.n_kv_heads {
                let s = h * self.hp.head_dim;
                if self.hp.rope_neox {
                    apply_partial_neox_rope(&mut k_buf[s..s + self.hp.rope_dim], &cos, &sin);
                } else {
                    apply_interleaved_rope(&mut k_buf[s..s + self.hp.rope_dim], &cos, &sin);
                }
            }

            let dst = pos * kv_dim;
            kv.k[l][dst..dst + kv_dim].copy_from_slice(&k_buf);
            kv.v[l][dst..dst + kv_dim].copy_from_slice(&v_buf);

            gqa_attention_token(
                &q_buf,
                &kv.k[l],
                &kv.v[l],
                pos + 1,
                self.hp.n_heads,
                self.hp.n_kv_heads,
                self.hp.head_dim,
                self.hp.attn_logit_softcap,
                &mut attn_out,
            );

            self.matvec(
                &format!("blk.{}.attn_output.weight", l),
                hidden,
                q_dim,
                &attn_out,
                &mut proj_buf,
            )?;

            if let Some(post_attn) =
                self.try_read_1d(&format!("blk.{}.post_attention_norm.weight", l), hidden)?
            {
                let mut post_buf = vec![0.0_f32; hidden];
                rmsnorm(
                    &proj_buf,
                    &post_attn,
                    self.hp.rms_eps,
                    self.hp.norm_shifted,
                    &mut post_buf,
                );
                for i in 0..hidden {
                    x[i] += post_buf[i];
                }
            } else {
                for i in 0..hidden {
                    x[i] += proj_buf[i];
                }
            }

            let ffn_norm_w = self.read_1d(&format!("blk.{}.ffn_norm.weight", l), hidden)?;
            rmsnorm(
                &x,
                &ffn_norm_w,
                self.hp.rms_eps,
                self.hp.norm_shifted,
                &mut norm_buf,
            );

            let gate_up_name = format!("blk.{}.ffn_gate_up.weight", l);
            if self.mmap.get_tensor(&gate_up_name).is_ok() {
                let two_inter = 2 * self.hp.inter_size;
                let mut gu = vec![0.0_f32; two_inter];
                self.matvec(&gate_up_name, two_inter, hidden, &norm_buf, &mut gu)?;
                gate_buf.copy_from_slice(&gu[..self.hp.inter_size]);
                up_buf.copy_from_slice(&gu[self.hp.inter_size..]);
            } else {
                self.matvec(
                    &format!("blk.{}.ffn_gate.weight", l),
                    self.hp.inter_size,
                    hidden,
                    &norm_buf,
                    &mut gate_buf,
                )?;
                self.matvec(
                    &format!("blk.{}.ffn_up.weight", l),
                    self.hp.inter_size,
                    hidden,
                    &norm_buf,
                    &mut up_buf,
                )?;
            }

            if self.hp.architecture == "gemma2" {
                geglu_mul(&gate_buf, &up_buf, &mut act_buf);
            } else {
                swiglu_mul(&gate_buf, &up_buf, &mut act_buf);
            }

            self.matvec(
                &format!("blk.{}.ffn_down.weight", l),
                hidden,
                self.hp.inter_size,
                &act_buf,
                &mut proj_buf,
            )?;

            if let Some(post_ffw) =
                self.try_read_1d(&format!("blk.{}.post_ffw_norm.weight", l), hidden)?
            {
                let mut post_buf = vec![0.0_f32; hidden];
                rmsnorm(
                    &proj_buf,
                    &post_ffw,
                    self.hp.rms_eps,
                    self.hp.norm_shifted,
                    &mut post_buf,
                );
                for i in 0..hidden {
                    x[i] += post_buf[i];
                }
            } else {
                for i in 0..hidden {
                    x[i] += proj_buf[i];
                }
            }
        }

        let out_norm_w = self.read_1d("output_norm.weight", hidden)?;
        rmsnorm(
            &x,
            &out_norm_w,
            self.hp.rms_eps,
            self.hp.norm_shifted,
            &mut norm_buf,
        );

        let mut logits = vec![0.0_f32; self.hp.vocab_size];
        let out_name = if self.mmap.get_tensor("output.weight").is_ok() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        self.matvec(out_name, self.hp.vocab_size, hidden, &norm_buf, &mut logits)?;
        if let Some(cap) = self.hp.final_logit_softcap {
            for v in &mut logits {
                *v = (*v / cap).tanh() * cap;
            }
        }
        Ok(logits)
    }

    /// Stream tokens as UTF-8 text chunks via `on_token(delta)`. Returning
    /// `false` from `on_token` cancels generation cleanly.
    pub fn generate_streaming(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> Result<GenerateStats, EngineError> {
        let mut prompt_ids = self.tokenizer.encode(prompt);
        if prompt_ids.is_empty() {
            if let Some(bos) = self.tokenizer.bos_token_id() {
                prompt_ids.push(bos);
            } else {
                return Err(EngineError::InvalidShape(
                    "prompt encoded to zero tokens".into(),
                ));
            }
        }

        let mut kv = LlamaKvCache::new(&self.hp, LLAMA_DEFAULT_MAX_CTX);
        let mut rng_state = 0x517C_C1B7_2722_0A95_u64;

        let prefill_start = Instant::now();
        let mut next_tok = 0u32;
        for (pos, &tok_id) in prompt_ids.iter().enumerate() {
            let logits = self.forward_token(tok_id, pos, &mut kv)?;
            next_tok = sample_logits(&logits, temperature, &mut rng_state);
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
                let logits = self.forward_token(next_tok, pos, &mut kv)?;
                decode_steps += 1;
                next_tok = sample_logits(&logits, temperature, &mut rng_state);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::GGML_TYPE_F32;

    #[test]
    fn swiglu_and_geglu_activations_match_formula() {
        let gate = vec![0.0_f32, 1.0, -2.0, 3.0];
        let up = vec![2.0_f32, -1.5, 4.0, 0.5];
        let mut out_swi = vec![0.0_f32; 4];
        swiglu_mul(&gate, &up, &mut out_swi);
        for i in 0..4 {
            let expected = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            assert!((out_swi[i] - expected).abs() < 1e-6);
        }

        let mut out_ge = vec![0.0_f32; 4];
        geglu_mul(&gate, &up, &mut out_ge);
        assert!(out_ge[0].abs() < 1e-6);
        assert!(out_ge[1] < 0.0);
    }

    #[test]
    fn gqa_attention_attends_proportionally_across_kv_groups() {
        // 4 Q heads, 2 KV heads, head_dim = 2, kv_len = 2
        let q = vec![
            1.0, 0.0, // Q0 -> KV0
            1.0, 0.0, // Q1 -> KV0
            0.0, 1.0, // Q2 -> KV1
            0.0, 1.0, // Q3 -> KV1
        ];
        // t=0: KV0=[10,0], KV1=[0,0]; t=1: KV0=[0,0], KV1=[0,10]
        let k_cache = vec![
            10.0, 0.0, 0.0, 0.0, // t=0
            0.0, 0.0, 0.0, 10.0, // t=1
        ];
        let v_cache = vec![
            1.0, 2.0, 3.0, 4.0, // t=0
            5.0, 6.0, 7.0, 8.0, // t=1
        ];
        let mut out = vec![0.0_f32; 8];
        gqa_attention_token(&q, &k_cache, &v_cache, 2, 4, 2, 2, None, &mut out);

        // Q0, Q1 strongly attend t=0 -> V0(t=0)=[1, 2]
        assert!((out[0] - 1.0).abs() < 1e-2);
        assert!((out[1] - 2.0).abs() < 1e-2);
        assert!((out[2] - 1.0).abs() < 1e-2);
        // Q2, Q3 strongly attend t=1 -> V1(t=1)=[7, 8]
        assert!((out[4] - 7.0).abs() < 1e-2);
        assert!((out[5] - 8.0).abs() < 1e-2);
        assert!((out[6] - 7.0).abs() < 1e-2);
    }

    #[test]
    fn interleaved_and_neox_rope_preserve_head_norm() {
        let (cos, sin) = rope_cos_sin(7, 8, 500_000.0);
        let mut h_inter = vec![0.3, -0.7, 1.2, 0.4, -0.9, 0.2, 0.5, -0.1];
        let mut h_neox = h_inter.clone();
        let norm_orig: f32 = h_inter.iter().map(|v| v * v).sum();

        apply_interleaved_rope(&mut h_inter, &cos, &sin);
        apply_partial_neox_rope(&mut h_neox, &cos, &sin);

        let norm_i: f32 = h_inter.iter().map(|v| v * v).sum();
        let norm_n: f32 = h_neox.iter().map(|v| v * v).sum();
        assert!((norm_i - norm_orig).abs() < 1e-5);
        assert!((norm_n - norm_orig).abs() < 1e-5);
        assert!((h_inter[0] - h_neox[0]).abs() > 1e-4 || (h_inter[1] - h_neox[1]).abs() > 1e-4);
    }

    #[test]
    fn sample_logits_respects_greedy_and_temperature_distribution() {
        let logits = vec![0.0_f32, 0.5, 4.0, -1.0];
        let mut rng = 12345u64;
        assert_eq!(sample_logits(&logits, 0.0, &mut rng), 2);

        let mut counts = [0usize; 4];
        for _ in 0..200 {
            let tok = sample_logits(&logits, 0.8, &mut rng) as usize;
            counts[tok] += 1;
        }
        assert!(counts[2] > counts[1] && counts[2] > counts[0] && counts[2] > counts[3]);
    }

    #[test]
    fn synthetic_llama_arch_model_forwards_and_streams_with_cancel() {
        let dir = std::env::temp_dir().join(format!("qwen4_llama_arch_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_llama.gguf");

        let vocab = 6usize;
        let hidden = 4usize;
        let inter = 8usize;
        let heads = 2usize;
        let kv_heads = 2usize;
        let head_dim = 2usize;

        let mut buf = Vec::new();
        let write_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let write_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let write_f32 = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
        let write_str = |b: &mut Vec<u8>, s: &str| {
            write_u64(b, s.len() as u64);
            b.extend_from_slice(s.as_bytes());
        };

        let mut data = Vec::<u8>::new();
        let mut tensors: Vec<(&str, Vec<u64>, u64)> = Vec::new();
        let mut push_f32_tensor = |name: &'static str, dims: Vec<u64>, vals: &[f32]| {
            while data.len() % 32 != 0 {
                data.push(0);
            }
            let offset = data.len() as u64;
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push((name, dims, offset));
        };

        let mk = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) * seed + 0.1).sin() * 0.2).collect()
        };

        let mut out_w = vec![0.0_f32; vocab * hidden];
        // Basis rows on tokens 0,1,3,4,5 and zero on eos_token_id (=2) guarantee non-EOS wins every step.
        out_w[0 * hidden + 0] = -1.0;
        out_w[1 * hidden + 2] = 1.0;
        out_w[3 * hidden + 0] = 1.0;
        out_w[4 * hidden + 1] = 1.0;
        out_w[5 * hidden + 1] = -1.0;
        push_f32_tensor("token_embd.weight", vec![hidden as u64, vocab as u64], &mk(vocab * hidden, 0.31));
        push_f32_tensor("output_norm.weight", vec![hidden as u64], &vec![1.0_f32; hidden]);
        push_f32_tensor("output.weight", vec![hidden as u64, vocab as u64], &out_w);
        push_f32_tensor("blk.0.attn_norm.weight", vec![hidden as u64], &vec![1.0_f32; hidden]);
        push_f32_tensor("blk.0.attn_q.weight", vec![hidden as u64, hidden as u64], &mk(hidden * hidden, 0.17));
        push_f32_tensor("blk.0.attn_k.weight", vec![hidden as u64, hidden as u64], &mk(hidden * hidden, 0.23));
        push_f32_tensor("blk.0.attn_v.weight", vec![hidden as u64, hidden as u64], &mk(hidden * hidden, 0.29));
        push_f32_tensor("blk.0.attn_output.weight", vec![hidden as u64, hidden as u64], &mk(hidden * hidden, 0.37));
        push_f32_tensor("blk.0.ffn_norm.weight", vec![hidden as u64], &vec![1.0_f32; hidden]);
        push_f32_tensor("blk.0.ffn_gate.weight", vec![hidden as u64, inter as u64], &mk(inter * hidden, 0.13));
        push_f32_tensor("blk.0.ffn_up.weight", vec![hidden as u64, inter as u64], &mk(inter * hidden, 0.19));
        push_f32_tensor("blk.0.ffn_down.weight", vec![inter as u64, hidden as u64], &mk(hidden * inter, 0.27));

        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3);
        write_u64(&mut buf, tensors.len() as u64);
        write_u64(&mut buf, 10); // kv_count

        write_str(&mut buf, "general.architecture");
        write_u32(&mut buf, 8);
        write_str(&mut buf, "llama");

        write_str(&mut buf, "llama.block_count");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, 1);

        write_str(&mut buf, "llama.embedding_length");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, hidden as u32);

        write_str(&mut buf, "llama.feed_forward_length");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, inter as u32);

        write_str(&mut buf, "llama.attention.head_count");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, heads as u32);

        write_str(&mut buf, "llama.attention.head_count_kv");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, kv_heads as u32);

        write_str(&mut buf, "llama.attention.key_length");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, head_dim as u32);

        write_str(&mut buf, "llama.rope.freq_base");
        write_u32(&mut buf, 6);
        write_f32(&mut buf, 10_000.0);

        write_str(&mut buf, "tokenizer.ggml.tokens");
        write_u32(&mut buf, 9);
        write_u32(&mut buf, 8);
        write_u64(&mut buf, vocab as u64);
        for tok in ["<unk>", "<s>", "</s>", "a", "b", "c"] {
            write_str(&mut buf, tok);
        }

        write_str(&mut buf, "tokenizer.ggml.eos_token_id");
        write_u32(&mut buf, 4);
        write_u32(&mut buf, 2);

        for (name, dims, off) in tensors {
            write_str(&mut buf, name);
            write_u32(&mut buf, dims.len() as u32);
            for d in dims {
                write_u64(&mut buf, d);
            }
            write_u32(&mut buf, GGML_TYPE_F32);
            write_u64(&mut buf, off);
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&data);
        std::fs::write(&path, buf).unwrap();

        let model = LlamaArchModel::load(&path).unwrap();
        let mut chunks = Vec::new();
        let stats = model
            .generate_streaming("ab", 5, 0.0, |chunk| {
                chunks.push(chunk.to_string());
                chunks.len() < 2
            })
            .unwrap();
        assert_eq!(stats.generated_tokens, 2);
        assert_eq!(chunks.len(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
