//! Multi-Token Prediction (MTP) draft head (`blk.40.*` / `nextn_predict_layers = 1`)
//! for `qwen4exp` (`Qwen4-35B-A3B`).
//!
//! Strictly implements Section 9 of `docs/qwen4exp-spec.md`:
//! - Never reads PLE.
//! - Uses its own QSA KV cache (`MtpState`), sharing `token_embd.weight` and `output.weight`.
//! - Applies GGUF norm weights directly without adding `+1.0`.

use crate::dequant::{dequantize_row, matvec_subset_quantized};
use crate::gguf_mmap::SplitGgufMmap;
use crate::model::{
    forward_moe_layer, forward_qsa_layer, grouped_rmsnorm, hc_combine_slice, hc_final_mix_mmap,
    hc_mix_and_inject_mmap, lm_head_argmax_dispatch, matvec2_named_dispatch, matvec_named_dispatch,
    read_f32_vec_mmap, rmsnorm, CudaRuntime, QsaLayerState, Qwen4HyperParams, Qwen4Model,
};
use crate::EngineError;
use std::collections::HashSet;
use std::sync::Arc;

const DRAFT_ROLLING_WINDOW: usize = 32;

/// Dynamic draft vocabulary set (`0..base_len` unioned with all token IDs observed
/// in the current prompt and generated sequence so far), plus a rolling 32-token
/// shortlist hit/acceptance tracker for adaptive full-vocab fallback.
pub struct DraftVocabSet {
    base_len: usize,
    vocab_size: usize,
    indices: Vec<usize>,
    extra_seen: HashSet<usize>,
    token_misses: [bool; DRAFT_ROLLING_WINDOW],
    token_head: usize,
    token_count: usize,
    token_miss_sum: usize,
    draft_accepts: [bool; DRAFT_ROLLING_WINDOW],
    draft_head: usize,
    draft_count: usize,
    draft_accept_sum: usize,
    fallback_full_vocab: bool,
}

impl DraftVocabSet {
    pub fn new(base_len: usize, vocab_size: usize) -> Self {
        let clamped_base = base_len.min(vocab_size);
        let indices: Vec<usize> = (0..clamped_base).collect();
        Self {
            base_len: clamped_base,
            vocab_size,
            indices,
            extra_seen: HashSet::new(),
            token_misses: [false; DRAFT_ROLLING_WINDOW],
            token_head: 0,
            token_count: 0,
            token_miss_sum: 0,
            draft_accepts: [false; DRAFT_ROLLING_WINDOW],
            draft_head: 0,
            draft_count: 0,
            draft_accept_sum: 0,
            fallback_full_vocab: false,
        }
    }

    pub fn insert_token(&mut self, token_id: u32) {
        let idx = token_id as usize;
        if idx >= self.base_len && idx < self.vocab_size && self.extra_seen.insert(idx) {
            self.indices.push(idx);
        }
    }

    /// Returns `true` if `token_id` is present in the draft shortlist
    /// (`0..base_len` or previously observed `extra_seen` tokens).
    pub fn contains(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        idx < self.base_len || self.extra_seen.contains(&idx)
    }

    /// Record whether a verified target token fell outside the static shortlist
    /// (`0..base_len`) in the rolling 32-token window.
    pub fn record_verified_token(&mut self, token_id: u32) {
        let missed = (token_id as usize) >= self.base_len;
        if self.token_count == DRAFT_ROLLING_WINDOW {
            if self.token_misses[self.token_head] {
                self.token_miss_sum -= 1;
            }
        } else {
            self.token_count += 1;
        }
        self.token_misses[self.token_head] = missed;
        if missed {
            self.token_miss_sum += 1;
        }
        self.token_head = (self.token_head + 1) % DRAFT_ROLLING_WINDOW;
        self.update_fallback_state();
    }

    /// Record whether a speculative draft token was accepted by target verification.
    pub fn record_draft_outcome(&mut self, accepted: bool) {
        if self.draft_count == DRAFT_ROLLING_WINDOW {
            if self.draft_accepts[self.draft_head] {
                self.draft_accept_sum -= 1;
            }
        } else {
            self.draft_count += 1;
        }
        self.draft_accepts[self.draft_head] = accepted;
        if accepted {
            self.draft_accept_sum += 1;
        }
        self.draft_head = (self.draft_head + 1) % DRAFT_ROLLING_WINDOW;
        self.update_fallback_state();
    }

    /// Returns `true` when adaptive tracking has fallen back to full-vocab drafting.
    pub fn use_full_vocab(&self) -> bool {
        self.fallback_full_vocab
    }

    /// Number of verified tokens in the current rolling window (up to 32) that
    /// fell outside the static shortlist `0..base_len`.
    pub fn rolling_miss_count(&self) -> usize {
        self.token_miss_sum
    }

    fn update_fallback_state(&mut self) {
        if self.token_count < DRAFT_ROLLING_WINDOW {
            return;
        }
        // >20% misses in a 32-token window => >= 7 / 32
        let high_miss = self.token_miss_sum * 5 > self.token_count;
        if !self.fallback_full_vocab {
            let low_accept =
                self.draft_count >= 8 && (self.draft_accept_sum * 5 < self.draft_count * 2);
            if high_miss && low_accept {
                self.fallback_full_vocab = true;
            }
        } else if !high_miss {
            self.fallback_full_vocab = false;
        }
    }

    pub fn as_slice(&self) -> &[usize] {
        &self.indices
    }
}

/// Dedicated KV cache state for the `blk.40` MTP QSA layer.
pub struct MtpState {
    pub(crate) qsa: QsaLayerState,
    pub max_ctx: usize,
}

impl MtpState {
    /// Allocate an empty MTP KV state for up to `max_ctx` positions.
    pub fn new(_hp: &Qwen4HyperParams, max_ctx: usize) -> Self {
        Self {
            qsa: QsaLayerState::new(),
            max_ctx,
        }
    }

    /// Current cached KV token count in the MTP QSA cache.
    pub fn kv_len(&self, hp: &Qwen4HyperParams) -> usize {
        self.qsa.len(hp)
    }

    /// Rewind the MTP QSA KV cache back to `new_len` tokens.
    pub fn truncate(&mut self, new_len: usize, hp: &Qwen4HyperParams) {
        self.qsa.truncate(new_len, hp);
    }
}

/// Memory-mapped `blk.{num_layers}.*` MTP Draft Head (`blk.40.*` in `Qwen4-35B-A3B`).
pub struct MtpDraftHead {
    pub mmap: Arc<SplitGgufMmap>,
    pub hp: Qwen4HyperParams,
    pub layer_idx: usize,
}

impl MtpDraftHead {
    /// Construct an `MtpDraftHead` referencing the already-mmap'd `Qwen4Model`.
    pub fn from_model(model: &Qwen4Model) -> Result<Self, EngineError> {
        Self::new(Arc::clone(&model.mmap), model.hp.clone())
    }

    /// Try loading `MtpDraftHead` from `mmap`, returning `None` if `blk.{num_layers}.*`
    /// MTP tensors are absent or hyperparameters cannot be parsed.
    pub fn try_load(mmap: &Arc<SplitGgufMmap>) -> Option<Self> {
        let hp = Qwen4HyperParams::from_mmap(mmap).ok()?;
        Self::new(Arc::clone(mmap), hp).ok()
    }

    /// Validate that all required `blk.{layer_idx}.*` and `nextn.*` tensors exist
    /// in `mmap` and return an initialized `MtpDraftHead`.
    pub fn new(mmap: Arc<SplitGgufMmap>, hp: Qwen4HyperParams) -> Result<Self, EngineError> {
        let layer_idx = hp.num_layers;
        let required = [
            format!("blk.{}.nextn.enorm.weight", layer_idx),
            format!("blk.{}.nextn.hnorm.weight", layer_idx),
            format!("blk.{}.nextn.eh_proj.weight", layer_idx),
            format!("blk.{}.nextn.hc_head_norm.weight", layer_idx),
            format!("blk.{}.nextn.hc_head_down.weight", layer_idx),
            format!("blk.{}.nextn.hc_head_up.weight", layer_idx),
            format!("blk.{}.hc_attn_norm.weight", layer_idx),
            format!("blk.{}.hc_attn_down_inject.weight", layer_idx),
            format!("blk.{}.hc_attn_up.weight", layer_idx),
            format!("blk.{}.attn_q.weight", layer_idx),
            format!("blk.{}.attn_k.weight", layer_idx),
            format!("blk.{}.attn_v.weight", layer_idx),
            format!("blk.{}.attn_output.weight", layer_idx),
            format!("blk.{}.hc_ffn_norm.weight", layer_idx),
            format!("blk.{}.hc_ffn_down_inject.weight", layer_idx),
            format!("blk.{}.hc_ffn_up.weight", layer_idx),
            format!("blk.{}.ffn_gate_inp.weight", layer_idx),
        ];
        for name in &required {
            mmap.get_tensor(name)?;
        }
        Ok(Self {
            mmap,
            hp,
            layer_idx,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_mtp_internal(
        &self,
        target_hidden_4stream: &[f32],
        next_token_id: u32,
        pos: usize,
        mtp_state: &mut MtpState,
        cuda: Option<&CudaRuntime>,
        compute_logits: bool,
        draft_vocab: Option<&[usize]>,
    ) -> Result<Option<u32>, EngineError> {
        let hp = &self.hp;
        let l = self.layer_idx;
        let hc_dim = hp.hc_count * hp.hidden_size;
        if target_hidden_4stream.len() != hc_dim {
            return Err(EngineError::InvalidShape(format!(
                "MTP target_hidden len {} != expected {}",
                target_hidden_4stream.len(),
                hc_dim
            )));
        }
        if pos >= mtp_state.max_ctx {
            return Err(EngineError::InvalidShape(format!(
                "MTP pos {} exceeds max_ctx {}",
                pos, mtp_state.max_ctx
            )));
        }

        // 1. Embed `next_token_id` from shared `token_embd.weight`
        let emb_info = self.mmap.get_tensor("token_embd.weight")?.info.clone();
        let emb_row = self
            .mmap
            .row_bytes("token_embd.weight", next_token_id as usize)?;
        let mut emb = vec![0.0_f32; hp.hidden_size];
        dequantize_row(emb_info.ggml_type, emb_row, &mut emb)?;

        // 2. Pre-FC RMSNorms (GGUF norm weights already include +1.0 -> shifted=false)
        let enorm_w = read_f32_vec_mmap(&self.mmap, &format!("blk.{}.nextn.enorm.weight", l))?;
        let hnorm_w = read_f32_vec_mmap(&self.mmap, &format!("blk.{}.nextn.hnorm.weight", l))?;

        let mut e_norm = vec![0.0_f32; hp.hidden_size];
        rmsnorm(&emb, &enorm_w, hp.rms_norm_eps, false, &mut e_norm);

        let mut h_norm = vec![0.0_f32; hc_dim];
        rmsnorm(
            target_hidden_4stream,
            &hnorm_w,
            hp.rms_norm_eps,
            false,
            &mut h_norm,
        );

        // Concatenate [e_norm ; h_norm_s] per stream s in 0..hc_count and project via eh_proj.
        let eh_name = format!("blk.{}.nextn.eh_proj.weight", l);
        let concat_dim = 2 * hp.hidden_size;
        let mut res_mtp = vec![0.0_f32; hc_dim];
        let mut s = 0usize;
        while s + 1 < hp.hc_count {
            let mut c0 = Vec::with_capacity(concat_dim);
            c0.extend_from_slice(&e_norm);
            c0.extend_from_slice(&h_norm[s * hp.hidden_size..(s + 1) * hp.hidden_size]);

            let mut c1 = Vec::with_capacity(concat_dim);
            c1.extend_from_slice(&e_norm);
            c1.extend_from_slice(&h_norm[(s + 1) * hp.hidden_size..(s + 2) * hp.hidden_size]);

            let (left, right) = res_mtp.split_at_mut((s + 1) * hp.hidden_size);
            let out0 = &mut left[s * hp.hidden_size..(s + 1) * hp.hidden_size];
            let out1 = &mut right[0..hp.hidden_size];
            matvec2_named_dispatch(&self.mmap, cuda, &eh_name, &c0, &c1, out0, out1)?;
            s += 2;
        }
        while s < hp.hc_count {
            let mut c = Vec::with_capacity(concat_dim);
            c.extend_from_slice(&e_norm);
            c.extend_from_slice(&h_norm[s * hp.hidden_size..(s + 1) * hp.hidden_size]);
            matvec_named_dispatch(
                &self.mmap,
                cuda,
                &eh_name,
                &c,
                &mut res_mtp[s * hp.hidden_size..(s + 1) * hp.hidden_size],
            )?;
            s += 1;
        }

        // 3. Single QSA + MoE layer (`blk.40`)
        let mut xn = vec![0.0_f32; hc_dim];
        let mut h_mix = vec![0.0_f32; hp.hidden_size];
        let mut inject = vec![0.0_f32; hp.hc_count];

        let hc_attn_norm_w = read_f32_vec_mmap(&self.mmap, &format!("blk.{}.hc_attn_norm.weight", l))?;
        grouped_rmsnorm(
            &res_mtp,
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
            &format!("blk.{}.hc_attn_down_inject.weight", l),
            &format!("blk.{}.hc_attn_up.weight", l),
            &mut h_mix,
            &mut inject,
        )?;
        let qsa_out = forward_qsa_layer(
            &self.mmap,
            cuda,
            hp,
            l,
            pos,
            &h_mix,
            &mut mtp_state.qsa,
            mtp_state.max_ctx,
        )?;
        hc_combine_slice(hp, &mut res_mtp, &qsa_out, &inject);

        let hc_ffn_norm_w = read_f32_vec_mmap(&self.mmap, &format!("blk.{}.hc_ffn_norm.weight", l))?;
        grouped_rmsnorm(
            &res_mtp,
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
            &format!("blk.{}.hc_ffn_down_inject.weight", l),
            &format!("blk.{}.hc_ffn_up.weight", l),
            &mut h_mix,
            &mut inject,
        )?;
        let moe_out = forward_moe_layer(
            &self.mmap,
            cuda,
            hp,
            l,
            next_token_id,
            pos,
            &h_mix,
            None,
            None,
            None,
            None,
        )?;
        hc_combine_slice(hp, &mut res_mtp, &moe_out, &inject);

        if !compute_logits {
            return Ok(None);
        }

        // 4. Head mixer (`nextn.hc_head_*`) + shared `output.weight` -> greedy draft d1
        let hc_head_norm_w =
            read_f32_vec_mmap(&self.mmap, &format!("blk.{}.nextn.hc_head_norm.weight", l))?;
        grouped_rmsnorm(
            &res_mtp,
            &hc_head_norm_w,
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
            &format!("blk.{}.nextn.hc_head_down.weight", l),
            &format!("blk.{}.nextn.hc_head_up.weight", l),
            &mut h_mix,
        )?;

        let tok = match draft_vocab.filter(|v| !v.is_empty()) {
            Some(row_indices) => {
                let lm_name = if self.mmap.get_tensor("output.weight").is_ok() {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                let info = &self.mmap.get_tensor(lm_name)?.info;
                let weight_bytes = self.mmap.tensor_bytes(lm_name)?;
                let cols = info.dims[0] as usize;
                let (tok, _) =
                    matvec_subset_quantized(info.ggml_type, weight_bytes, cols, row_indices, &h_mix)?;
                tok
            }
            None => lm_head_argmax_dispatch(&self.mmap, cuda, hp, &h_mix)?,
        };
        Ok(Some(tok))
    }

    /// Update MTP's QSA KV cache for `pos` using `(next_token_id, target_hidden_4stream)`
    /// without computing the vocabulary `lm_head` projection.
    pub fn prefill_step(
        &self,
        next_token_id: u32,
        target_hidden_4stream: &[f32],
        pos: usize,
        mtp_state: &mut MtpState,
    ) -> Result<(), EngineError> {
        self.prefill_step_with_cuda(next_token_id, target_hidden_4stream, pos, mtp_state, None)
    }

    /// CUDA-capable variant of `prefill_step`.
    pub fn prefill_step_with_cuda(
        &self,
        next_token_id: u32,
        target_hidden_4stream: &[f32],
        pos: usize,
        mtp_state: &mut MtpState,
        cuda: Option<&CudaRuntime>,
    ) -> Result<(), EngineError> {
        self.forward_mtp_internal(
            target_hidden_4stream,
            next_token_id,
            pos,
            mtp_state,
            cuda,
            false,
            None,
        )?;
        Ok(())
    }

    /// Draft greedy next token `d_1` given 4-stream `target_hidden_4stream` and
    /// `next_token_id` at `pos`, advancing `mtp_state`.
    pub fn draft_next(
        &self,
        target_hidden_4stream: &[f32],
        next_token_id: u32,
        pos: usize,
        mtp_state: &mut MtpState,
    ) -> Result<u32, EngineError> {
        self.draft_next_with_cuda(target_hidden_4stream, next_token_id, pos, mtp_state, None)
    }

    /// CUDA-capable variant of `draft_next`.
    pub fn draft_next_with_cuda(
        &self,
        target_hidden_4stream: &[f32],
        next_token_id: u32,
        pos: usize,
        mtp_state: &mut MtpState,
        cuda: Option<&CudaRuntime>,
    ) -> Result<u32, EngineError> {
        let tok = self
            .forward_mtp_internal(
                target_hidden_4stream,
                next_token_id,
                pos,
                mtp_state,
                cuda,
                true,
                None,
            )?
            .ok_or_else(|| EngineError::InvalidShape("MTP draft_next missing logits".into()))?;
        Ok(tok)
    }

    /// Draft greedy next token `d_1` scoring only the `draft_vocab` row subset of `output.weight`.
    pub fn draft_next_pruned(
        &self,
        target_hidden_4stream: &[f32],
        next_token_id: u32,
        pos: usize,
        mtp_state: &mut MtpState,
        draft_vocab: &[usize],
    ) -> Result<u32, EngineError> {
        self.draft_next_pruned_with_cuda(
            target_hidden_4stream,
            next_token_id,
            pos,
            mtp_state,
            None,
            draft_vocab,
        )
    }

    /// CUDA-capable variant of `draft_next_pruned`.
    pub fn draft_next_pruned_with_cuda(
        &self,
        target_hidden_4stream: &[f32],
        next_token_id: u32,
        pos: usize,
        mtp_state: &mut MtpState,
        cuda: Option<&CudaRuntime>,
        draft_vocab: &[usize],
    ) -> Result<u32, EngineError> {
        let tok = self
            .forward_mtp_internal(
                target_hidden_4stream,
                next_token_id,
                pos,
                mtp_state,
                cuda,
                true,
                Some(draft_vocab),
            )?
            .ok_or_else(|| {
                EngineError::InvalidShape("MTP draft_next_pruned missing logits".into())
            })?;
        Ok(tok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::GGML_TYPE_F32;
    use crate::model::KvAndRecurrentState;
    use std::path::Path;

    const GGUF_MAGIC: u32 = 0x4655_4747;

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_str(buf: &mut Vec<u8>, s: &str) {
        push_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }
    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        push_u32(buf, 8);
        push_str(buf, val);
    }
    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        push_u32(buf, 4);
        push_u32(buf, val);
    }
    fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        push_str(buf, key);
        push_u32(buf, 6);
        push_f32(buf, val);
    }
    fn push_kv_str_arr(buf: &mut Vec<u8>, key: &str, vals: &[&str]) {
        push_str(buf, key);
        push_u32(buf, 9);
        push_u32(buf, 8);
        push_u64(buf, vals.len() as u64);
        for v in vals {
            push_str(buf, v);
        }
    }
    fn push_kv_u64_arr(buf: &mut Vec<u8>, key: &str, vals: &[u64]) {
        push_str(buf, key);
        push_u32(buf, 9);
        push_u32(buf, 10);
        push_u64(buf, vals.len() as u64);
        for &v in vals {
            push_u64(buf, v);
        }
    }
    fn push_kv_bool_arr(buf: &mut Vec<u8>, key: &str, vals: &[bool]) {
        push_str(buf, key);
        push_u32(buf, 9);
        push_u32(buf, 7);
        push_u64(buf, vals.len() as u64);
        for &v in vals {
            buf.push(u8::from(v));
        }
    }

    struct SynthTensor {
        name: String,
        dims: Vec<u64>,
        data: Vec<f32>,
    }

    impl SynthTensor {
        fn new(name: impl Into<String>, dims: Vec<u64>, seed: u32, scale: f32) -> Self {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n);
            let mut s = seed.wrapping_add(1);
            for _ in 0..n {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                data.push(u * scale);
            }
            Self {
                name: name.into(),
                dims,
                data,
            }
        }
    }

    fn build_synthetic_qwen4_with_mtp_gguf() -> Vec<u8> {
        // Minimal 2-layer (GDN blk.0 + PLE/QSA blk.1) + blk.2 MTP F32 GGUF
        let h = 16u64;
        let hc = 4u64;
        let hc_dim = hc * h; // 64
        let rank = 8u64;
        let vocab = 12u64;
        let n_q = 2u64;
        let n_kv = 1u64;
        let d_h = 8u64;
        let rope_dim = 4u64;
        let idx_heads = 2u64;
        let idx_dim = 8u64;
        let ssm_k = 2u64;
        let ssm_v = 4u64;
        let ssm_d = 8u64;
        let ssm_inner = ssm_v * ssm_d; // 32
        let conv_dim = 2 * ssm_k * ssm_d + ssm_inner; // 64
        let n_exp = 4u64;
        let exp_ff = 16u64;
        let sh_ff = 16u64;
        let ple_dim = 8u64; // 2 heads * 8 = 16 = h

        let mut tensors: Vec<SynthTensor> = Vec::new();
        let mut seed = 10u32;
        let mut add = |name: String, dims: Vec<u64>, scale: f32| {
            seed += 1;
            tensors.push(SynthTensor::new(name, dims, seed, scale));
        };

        add("token_embd.weight".into(), vec![h, vocab], 0.2);
        add("output.weight".into(), vec![h, vocab], 0.2);
        // PLE table: 2 heads of size 17 each -> 34 rows of width ple_dim=8
        add("per_layer_token_embd.weight".into(), vec![ple_dim, 34], 0.15);
        add("output_hc_norm.weight".into(), vec![hc_dim], 1.0);
        add("output_hc_down.weight".into(), vec![hc_dim, rank], 0.1);
        add("output_hc_up.weight".into(), vec![rank, hc_dim], 0.1);

        // blk.0 (GDN) & blk.1 (PLE + QSA) & blk.2 (MTP QSA)
        for l in 0..=2usize {
            add(format!("blk.{}.hc_attn_norm.weight", l), vec![hc_dim], 1.0);
            add(
                format!("blk.{}.hc_attn_down_inject.weight", l),
                vec![hc_dim, rank + hc],
                0.1,
            );
            add(format!("blk.{}.hc_attn_up.weight", l), vec![rank, hc_dim], 0.1);
            add(format!("blk.{}.hc_ffn_norm.weight", l), vec![hc_dim], 1.0);
            add(
                format!("blk.{}.hc_ffn_down_inject.weight", l),
                vec![hc_dim, rank + hc],
                0.1,
            );
            add(format!("blk.{}.hc_ffn_up.weight", l), vec![rank, hc_dim], 0.1);

            add(format!("blk.{}.ffn_gate_inp.weight", l), vec![h, n_exp], 0.15);
            add(
                format!("blk.{}.ffn_gate_exps.weight", l),
                vec![h, exp_ff, n_exp],
                0.1,
            );
            add(
                format!("blk.{}.ffn_up_exps.weight", l),
                vec![h, exp_ff, n_exp],
                0.1,
            );
            add(
                format!("blk.{}.ffn_down_exps.weight", l),
                vec![exp_ff, h, n_exp],
                0.1,
            );
            add(format!("blk.{}.ffn_gate_inp_shexp.weight", l), vec![h], 0.1);
            add(format!("blk.{}.ffn_gate_shexp.weight", l), vec![h, sh_ff], 0.1);
            add(format!("blk.{}.ffn_up_shexp.weight", l), vec![h, sh_ff], 0.1);
            add(format!("blk.{}.ffn_down_shexp.weight", l), vec![sh_ff, h], 0.1);

            if l == 0 {
                add(
                    format!("blk.{}.attn_qkv_gate.weight", l),
                    vec![h, conv_dim + ssm_inner],
                    0.1,
                );
                add(
                    format!("blk.{}.ssm_beta_alpha.weight", l),
                    vec![h, 2 * ssm_v],
                    0.1,
                );
                add(format!("blk.{}.ssm_conv1d.weight", l), vec![4, conv_dim], 0.1);
                add(format!("blk.{}.ssm_dt.bias", l), vec![ssm_v], 0.05);
                add(format!("blk.{}.ssm_norm.weight", l), vec![ssm_d], 1.0);
                add(format!("blk.{}.ssm_out.weight", l), vec![ssm_inner, h], 0.1);
            } else {
                add(
                    format!("blk.{}.attn_q.weight", l),
                    vec![h, n_q * 2 * d_h],
                    0.1,
                );
                add(format!("blk.{}.attn_k.weight", l), vec![h, n_kv * d_h], 0.1);
                add(format!("blk.{}.attn_v.weight", l), vec![h, n_kv * d_h], 0.1);
                add(
                    format!("blk.{}.attn_output.weight", l),
                    vec![n_q * d_h, h],
                    0.1,
                );
                add(format!("blk.{}.attn_q_norm.weight", l), vec![d_h], 1.0);
                add(format!("blk.{}.attn_k_norm.weight", l), vec![d_h], 1.0);
                add(
                    format!("blk.{}.indexer.q_proj.weight", l),
                    vec![h, idx_heads * idx_dim],
                    0.1,
                );
                add(
                    format!("blk.{}.indexer.k_proj.weight", l),
                    vec![h, idx_dim],
                    0.1,
                );
                add(format!("blk.{}.indexer.q_norm.weight", l), vec![idx_dim], 1.0);
                add(format!("blk.{}.indexer.k_norm.weight", l), vec![idx_dim], 1.0);
            }

            if l == 1 {
                add(format!("blk.{}.ple_key.weight", l), vec![h, hc_dim], 0.1);
                add(format!("blk.{}.ple_value.weight", l), vec![h, h], 0.1);
                add(format!("blk.{}.ple_norm_key.weight", l), vec![hc_dim], 1.0);
                add(format!("blk.{}.ple_norm_query.weight", l), vec![hc_dim], 1.0);
                add(format!("blk.{}.ple_norm_conv.weight", l), vec![hc_dim], 1.0);
                add(format!("blk.{}.ple_conv1d.weight", l), vec![4, hc_dim], 0.1);
            }
        }

        // MTP-specific nextn.* tensors on blk.2
        add("blk.2.nextn.enorm.weight".into(), vec![h], 1.0);
        add("blk.2.nextn.hnorm.weight".into(), vec![hc_dim], 1.0);
        add("blk.2.nextn.eh_proj.weight".into(), vec![2 * h, h], 0.1);
        add("blk.2.nextn.hc_head_norm.weight".into(), vec![hc_dim], 1.0);
        add("blk.2.nextn.hc_head_down.weight".into(), vec![hc_dim, rank], 0.1);
        add("blk.2.nextn.hc_head_up.weight".into(), vec![rank, hc_dim], 0.1);
        drop(add);
        // ssm_a must be negative for decay exp(ssm_a * softplus(...)) <= 1
        tensors.push(SynthTensor {
            name: "blk.0.ssm_a".into(),
            dims: vec![ssm_v],
            data: vec![-0.25_f32; ssm_v as usize],
        });

        let tokens = [
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", " ", "<|endoftext|>",
        ];

        let mut kv_bytes = Vec::new();
        let mut kv_count = 0u64;
        macro_rules! kv {
            ($call:expr) => {{
                $call;
                kv_count += 1;
            }};
        }

        kv!(push_kv_str(&mut kv_bytes, "general.architecture", "qwen4exp"));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.block_count", 3));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.nextn_predict_layers", 1));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.embedding_length", h as u32));
        kv!(push_kv_f32(&mut kv_bytes, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.hyper_connection.count", hc as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.hyper_connection.low_rank", rank as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.attention.head_count", n_q as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.attention.head_count_kv", n_kv as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.attention.key_length", d_h as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.attention.value_length", d_h as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.rope.dimension_count", rope_dim as u32));
        kv!(push_kv_f32(&mut kv_bytes, "qwen4exp.rope.freq_base", 10_000.0));
        kv!(push_kv_bool_arr(
            &mut kv_bytes,
            "qwen4exp.attention.recurrent_layers",
            &[true, false, false],
        ));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.attention.indexer.head_count", idx_heads as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.attention.indexer.key_length", idx_dim as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.attention.indexer.top_k", 16));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ssm.conv_kernel", 4));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ssm.group_count", ssm_k as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ssm.inner_size", ssm_inner as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ssm.state_size", ssm_d as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ssm.time_step_rank", ssm_v as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.expert_count", n_exp as u32));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.expert_used_count", 2));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.expert_feed_forward_length", exp_ff as u32));
        kv!(push_kv_u32(
            &mut kv_bytes,
            "qwen4exp.expert_shared_feed_forward_length",
            sh_ff as u32,
        ));
        kv!(push_kv_u64_arr(&mut kv_bytes, "qwen4exp.ple.layers", &[1]));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ple.ngram_size", 3));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ple.heads_per_ngram", 1));
        kv!(push_kv_u32(
            &mut kv_bytes,
            "qwen4exp.embedding_length_per_layer_input",
            ple_dim as u32,
        ));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ple.conv_kernel", 4));
        kv!(push_kv_u32(&mut kv_bytes, "qwen4exp.ple.eos_token_id", 11));
        kv!(push_kv_u64_arr(&mut kv_bytes, "qwen4exp.ple.layer_multipliers", &[13, 29, 47]));
        kv!(push_kv_u64_arr(&mut kv_bytes, "qwen4exp.ple.head_offsets", &[0, 17]));
        kv!(push_kv_u64_arr(&mut kv_bytes, "qwen4exp.ple.head_vocab_sizes", &[17, 17]));
        kv!(push_kv_str_arr(&mut kv_bytes, "tokenizer.ggml.tokens", &tokens));
        kv!(push_kv_str_arr(&mut kv_bytes, "tokenizer.ggml.merges", &[]));
        kv!(push_kv_u32(&mut kv_bytes, "tokenizer.ggml.eos_token_id", 11));

        let mut buf = Vec::new();
        push_u32(&mut buf, GGUF_MAGIC);
        push_u32(&mut buf, 3);
        push_u64(&mut buf, tensors.len() as u64);
        push_u64(&mut buf, kv_count);
        buf.extend_from_slice(&kv_bytes);

        let mut data_offset = 0u64;
        for t in &tensors {
            push_str(&mut buf, &t.name);
            push_u32(&mut buf, t.dims.len() as u32);
            for &d in &t.dims {
                push_u64(&mut buf, d);
            }
            push_u32(&mut buf, GGML_TYPE_F32);
            push_u64(&mut buf, data_offset);
            let bytes = (t.data.len() * 4) as u64;
            let aligned = (bytes + 31) & !31;
            data_offset += aligned;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for t in &tensors {
            for &v in &t.data {
                push_f32(&mut buf, v);
            }
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
        }
        buf
    }

    #[test]
    fn synthetic_mtp_matches_greedy_and_checkpoint_restores() {
        let gguf_bytes = build_synthetic_qwen4_with_mtp_gguf();
        let path = std::env::temp_dir().join("qwen4_synth_mtp_test.gguf");
        std::fs::write(&path, &gguf_bytes).unwrap();

        let model = Qwen4Model::load(&path).unwrap();
        let plain = model.generate_greedy("abc", 10, None, None, false).unwrap();
        let mtp = model
            .generate_greedy_mtp("abc", 10, None, None, true)
            .unwrap();

        let _ = std::fs::remove_file(&path);

        assert_eq!(plain.generated_ids.len(), 10);
        assert_eq!(
            mtp.generated_ids, plain.generated_ids,
            "MTP output MUST match plain greedy token-for-token!"
        );
        assert!(mtp.mtp_drafted > 0);
        assert!(mtp.profile.is_some());

        // Verify StateCheckpoint::checkpoint + restore restores exact logits
        let gguf_bytes2 = build_synthetic_qwen4_with_mtp_gguf();
        std::fs::write(&path, &gguf_bytes2).unwrap();
        let model2 = Qwen4Model::load(&path).unwrap();
        let mut st = KvAndRecurrentState::new(&model2.hp, 64);
        let _ = model2.forward_token(0, 0, &mut st, None, 0, None, None).unwrap();
        let ckpt = st.checkpoint(&model2.hp);
        let l_ref = model2.forward_token(1, 1, &mut st, None, 1, None, None).unwrap();
        let _ = model2.forward_token(2, 2, &mut st, None, 2, None, None).unwrap();
        st.restore(&model2.hp, &ckpt);
        let l_restored = model2.forward_token(1, 1, &mut st, None, 1, None, None).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(l_ref, l_restored);
    }

    #[test]
    fn synthetic_mtp_pruned_draft_matches_greedy_output() {
        let gguf_bytes = build_synthetic_qwen4_with_mtp_gguf();
        let path = std::env::temp_dir().join("qwen4_synth_mtp_pruned_test.gguf");
        std::fs::write(&path, &gguf_bytes).unwrap();

        let model = Qwen4Model::load(&path).unwrap();
        let plain = model.generate_greedy("abc", 10, None, None, false).unwrap();
        let pruned = model
            .generate_greedy_mtp_with_draft_vocab("abc", 10, None, None, None, None, false, 4)
            .unwrap();

        let _ = std::fs::remove_file(&path);
        assert_eq!(
            pruned.generated_ids, plain.generated_ids,
            "Pruned MTP output MUST match plain greedy token-for-token!"
        );
    }

    #[test]
    fn streaming_greedy_automatically_uses_mtp_and_emits_verified_tokens() {
        let gguf_bytes = build_synthetic_qwen4_with_mtp_gguf();
        let path = std::env::temp_dir().join("qwen4_synth_streaming_mtp_test.gguf");
        std::fs::write(&path, &gguf_bytes).unwrap();

        let model = Qwen4Model::load(&path).unwrap();
        assert!(MtpDraftHead::try_load(&model.mmap).is_some());

        let plain = model.generate_greedy("abc", 10, None, None, false).unwrap();
        let mut chunks = Vec::new();
        let streamed = model
            .generate_streaming_with_cuda("abc", 10, 0.0, None, None, |delta| {
                chunks.push(delta.to_string());
                true
            })
            .unwrap();

        let _ = std::fs::remove_file(&path);

        assert_eq!(streamed.generated_ids, plain.generated_ids);
        assert!(streamed.mtp_drafted > 0, "expected streaming greedy to engage MTP");
        assert_eq!(chunks.concat(), streamed.generated_text);
    }

    #[test]
    fn draft_vocab_set_contains_and_adaptive_fallback_window() {
        let mut dv = DraftVocabSet::new(100, 1000);
        assert!(dv.contains(0));
        assert!(dv.contains(99));
        assert!(!dv.contains(100));
        assert!(!dv.contains(1500));

        dv.insert_token(250);
        assert!(dv.contains(250));
        dv.insert_token(1500);
        assert!(!dv.contains(1500));

        assert!(!dv.use_full_vocab());

        // 6 misses out of 32 (<= 20%) should NOT trigger fallback even with low accept
        for i in 0..32u32 {
            let tok = if i >= 26 { 500 + i } else { i };
            dv.record_verified_token(tok);
            dv.record_draft_outcome(false);
        }
        assert_eq!(dv.rolling_miss_count(), 6);
        assert!(!dv.use_full_vocab());

        // Push 1 more miss (evicting hit `0`) so rolling window has 7/32 (>20%) misses + <40% accept -> fallback!
        dv.record_verified_token(600);
        dv.record_draft_outcome(false);
        assert_eq!(dv.rolling_miss_count(), 7);
        assert!(dv.use_full_vocab());

        // Subsequent 32 in-shortlist tokens recover and re-enable shortlist pruning
        for i in 0..32u32 {
            dv.record_verified_token(i);
            dv.record_draft_outcome(true);
        }
        assert_eq!(dv.rolling_miss_count(), 0);
        assert!(!dv.use_full_vocab());
    }

    #[test]
    #[ignore = "requires 28.7 GB Qwen4-35B-A3B GGUF shards on disk"]
    fn real_qwen4_mtp_matches_greedy_10_tokens() {
        let path = Path::new(r"C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        let model = Qwen4Model::load(path).unwrap();
        let prompt = "Write a Python function that reverses a linked list, with a short explanation.";
        let plain = model.generate_greedy(prompt, 10, None, None, false).unwrap();
        let mtp = model
            .generate_greedy_mtp(prompt, 10, None, None, false)
            .unwrap();
        println!(
            "plain={:?}\nmtp={:?}\ndrafted={} accepted={} rate={:.2}%",
            plain.generated_ids,
            mtp.generated_ids,
            mtp.mtp_drafted,
            mtp.mtp_accepted,
            mtp.mtp_accept_rate * 100.0
        );
        assert_eq!(mtp.generated_ids, plain.generated_ids);
    }
}
