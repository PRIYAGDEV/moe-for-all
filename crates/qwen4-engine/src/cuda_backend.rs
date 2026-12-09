//! CUDA GPU acceleration backend using `candle-core 0.11.1` (`QStorage` /
//! `QTensor` / `QMatMul` — zero hand-written CUDA kernels).
//!
//! Designed for 6 GB GPUs (e.g. RTX 3050 6GB):
//! - `GpuWeightBank` uploads all 2D non-expert dense weights across `blk.0..40`
//!   plus `output.weight` (`lm_head`) in supported `GgmlDType`s (`F32`, `F16`,
//!   `BF16`, `Q8_0`, `Q4_K`, `Q6_K`), keeping `token_embd.weight` (`IQ4_NL`),
//!   1D norms, conv1d weights, and Shard 2 `per_layer_token_embd.weight` in RAM.
//! - `GpuExpertCacheManager` keeps hot routed experts repacked as `Q8_0` `QMatMul`
//!   in VRAM with an LRU cache + background prefetch thread driven by
//!   `ExpertTransitionPredictor`.

use crate::dequant::{
    dequantize_row, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
};
use crate::gguf_mmap::SplitGgufMmap;
use crate::model::{run_cpu_experts_pair_parallel, run_cpu_experts_parallel};
use crate::prefetch::CachedExpert;
use crate::ram_cache::WarmRamExpertCache;
use crate::EngineError;
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Tensor, D};
use qwen4_core::cache::{trim_queue, CacheStats, ExpertCache, PrefetchQueue};
use qwen4_core::predictor::ExpertTransitionPredictor;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

fn ggml_type_to_candle(ggml_type: u32) -> Result<GgmlDType, EngineError> {
    match ggml_type {
        GGML_TYPE_F32 => Ok(GgmlDType::F32),
        GGML_TYPE_F16 => Ok(GgmlDType::F16),
        GGML_TYPE_Q8_0 => Ok(GgmlDType::Q8_0),
        GGML_TYPE_Q4_K => Ok(GgmlDType::Q4K),
        GGML_TYPE_Q6_K => Ok(GgmlDType::Q6K),
        GGML_TYPE_BF16 => Ok(GgmlDType::BF16),
        10 => Ok(GgmlDType::Q2K),
        11 => Ok(GgmlDType::Q3K),
        13 => Ok(GgmlDType::Q5K),
        15 => Ok(GgmlDType::Q8K),
        other => Err(EngineError::UnsupportedDequantType(other)),
    }
}

/// Upload raw GGUF quantized bytes `[rows, cols]` (`[cols, rows]` in GGUF
/// col-major dims) into a CUDA `QMatMul` safely, copying unaligned slices into
/// a 4-byte-aligned buffer so `candle_core::quantized::as_t_slice` never panics.
pub fn upload_qmatmul(
    bytes: &[u8],
    rows: usize,
    cols: usize,
    ggml_type: u32,
    device: &Device,
) -> Result<QMatMul, EngineError> {
    let dtype = ggml_type_to_candle(ggml_type)?;
    if bytes.len() % dtype.type_size() != 0 {
        return Err(EngineError::InvalidShape(format!(
            "CUDA upload byte len {} not divisible by block size {}",
            bytes.len(),
            dtype.type_size()
        )));
    }
    if cols % dtype.block_size() != 0 {
        return Err(EngineError::InvalidShape(format!(
            "CUDA upload cols {} not divisible by dtype block size {}",
            cols,
            dtype.block_size()
        )));
    }

    let storage = if (bytes.as_ptr() as usize) % 4 == 0 {
        QStorage::from_data(Cow::Borrowed(bytes), device, dtype)?
    } else {
        let words = bytes.len().div_ceil(4);
        let mut aligned = vec![0u32; words];
        // SAFETY: `aligned` is 4-byte aligned and has at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                aligned.as_mut_ptr() as *mut u8,
                bytes.len(),
            );
        }
        // SAFETY: reading back exactly `bytes.len()` initialized bytes from `aligned`.
        let aligned_bytes =
            unsafe { std::slice::from_raw_parts(aligned.as_ptr() as *const u8, bytes.len()) };
        QStorage::from_data(Cow::Borrowed(aligned_bytes), device, dtype)?
    };

    let qt = QTensor::new(storage, (rows, cols))?;
    Ok(QMatMul::from_qtensor(qt)?)
}

fn upload_qtensor_aligned<S: Into<candle_core::Shape>>(
    bytes: &[u8],
    shape: S,
    dtype: GgmlDType,
    device: &Device,
) -> Result<QTensor, EngineError> {
    let storage = if (bytes.as_ptr() as usize) % 4 == 0 {
        QStorage::from_data(Cow::Borrowed(bytes), device, dtype)?
    } else {
        let words = bytes.len().div_ceil(4);
        let mut aligned = vec![0u32; words];
        // SAFETY: `aligned` is 4-byte aligned and has at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                aligned.as_mut_ptr() as *mut u8,
                bytes.len(),
            );
        }
        // SAFETY: reading back exactly `bytes.len()` initialized bytes from `aligned`.
        let aligned_bytes =
            unsafe { std::slice::from_raw_parts(aligned.as_ptr() as *const u8, bytes.len()) };
        QStorage::from_data(Cow::Borrowed(aligned_bytes), device, dtype)?
    };
    Ok(QTensor::new(storage, shape)?)
}

/// GPU-resident dense & `lm_head` weights (`QMatMul`) on CUDA device 0.
pub struct GpuWeightBank {
    pub device: Device,
    pub weights: HashMap<String, QMatMul>,
    pub total_bytes: usize,
}

impl GpuWeightBank {
    /// Upload all 2D non-expert dense weights across `blk.0..40` plus
    /// `output.weight` and `output_hc_{down,up}.weight` in supported ggml dtypes
    /// (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K`) to CUDA device 0.
    pub fn load_dense(mmap: &SplitGgufMmap) -> Result<Self, EngineError> {
        let device = Device::new_cuda(0)?;
        let mut names: Vec<String> = mmap.tensor_names().map(|s| s.to_string()).collect();
        names.sort();

        let mut weights = HashMap::new();
        let mut total_bytes = 0usize;

        for name in names {
            if name == "token_embd.weight"
                || name == "per_layer_token_embd.weight"
                || name.contains("_exps.weight")
                || name.contains("conv1d.weight")
            {
                continue;
            }
            let entry = mmap.get_tensor(&name)?;
            let is_shared_gate_inp = entry.info.dims.len() == 1
                && name.ends_with(".ffn_gate_inp_shexp.weight")
                && entry.info.ggml_type == GGML_TYPE_F32;
            if entry.info.dims.len() != 2 && !is_shared_gate_inp {
                continue;
            }
            let Ok(dtype) = ggml_type_to_candle(entry.info.ggml_type) else {
                continue;
            };

            let cols = entry.info.dims[0] as usize;
            let rows = if is_shared_gate_inp {
                1usize
            } else {
                entry.info.dims[1] as usize
            };
            if cols % dtype.block_size() != 0 {
                continue;
            }
            // Skip tiny dense matrices (< 2M params) that are faster on CPU AVX2
            // than a PCIe cudaStreamSynchronize round-trip, while keeping all
            // `ffn_*_shexp` tensors on GPU so `forward_shared_expert_gpu` runs
            // fused with 1 PCIe round-trip per layer.
            if rows * cols < 2_097_152 && !name.contains("shexp") {
                continue;
            }

            let bytes = mmap.tensor_bytes(&name)?;
            let qmm = upload_qmatmul(bytes, rows, cols, entry.info.ggml_type, &device)?;
            let vram_bytes = match dtype {
                // QMatMul::from_qtensor dequantizes F16/BF16 to F32 on GPU
                GgmlDType::F16 | GgmlDType::BF16 => rows * cols * 4,
                _ => bytes.len(),
            };
            total_bytes += vram_bytes;
            weights.insert(name, qmm);
        }

        println!(
            "CUDA dense bank: uploaded {} tensors ({:.2} MiB) to GPU",
            weights.len(),
            (total_bytes as f64) / (1024.0 * 1024.0)
        );

        Ok(Self {
            device,
            weights,
            total_bytes,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.weights.contains_key(name)
    }

    /// Execute `out = W * x` on GPU if `name` is loaded in `weights`.
    /// Returns `Ok(true)` if executed on GPU, `Ok(false)` to fall back to CPU.
    pub fn matvec(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<bool, EngineError> {
        let Some(qmm) = self.weights.get(name) else {
            return Ok(false);
        };
        let x_gpu = Tensor::from_slice(x, (1, x.len()), &self.device)?;
        let y_gpu = qmm.forward(&x_gpu)?;
        let vals = y_gpu.flatten_all()?.to_vec1::<f32>()?;
        if vals.len() != out.len() {
            return Err(EngineError::InvalidShape(format!(
                "GPU matvec '{}' output len {} != expected {}",
                name,
                vals.len(),
                out.len()
            )));
        }
        out.copy_from_slice(&vals);
        Ok(true)
    }

    /// Execute batched 2-token `out0 = W * x0`, `out1 = W * x1` as a single
    /// `[2, cols]` GPU `QMatMul` call if `name` is loaded in `weights`.
    pub fn matvec2(
        &self,
        name: &str,
        x0: &[f32],
        x1: &[f32],
        out0: &mut [f32],
        out1: &mut [f32],
    ) -> Result<bool, EngineError> {
        let Some(qmm) = self.weights.get(name) else {
            return Ok(false);
        };
        let cols = x0.len();
        if x1.len() != cols || out0.len() != out1.len() {
            return Err(EngineError::InvalidShape(format!(
                "GPU matvec2 '{}' shape mismatch",
                name
            )));
        }
        let mut stacked = Vec::with_capacity(2 * cols);
        stacked.extend_from_slice(x0);
        stacked.extend_from_slice(x1);
        let x2_gpu = Tensor::from_vec(stacked, (2, cols), &self.device)?;
        let y2_gpu = qmm.forward(&x2_gpu)?;
        let vals = y2_gpu.flatten_all()?.to_vec1::<f32>()?;
        let rows = out0.len();
        if vals.len() != 2 * rows {
            return Err(EngineError::InvalidShape(format!(
                "GPU matvec2 '{}' output len {} != {}",
                name,
                vals.len(),
                2 * rows
            )));
        }
        out0.copy_from_slice(&vals[0..rows]);
        out1.copy_from_slice(&vals[rows..2 * rows]);
        Ok(true)
    }

    /// Run `output.weight` projection + `argmax` completely on GPU and download
    /// only the single `u32` token ID (avoiding ~1 MB logits PCIe copy).
    pub fn lm_head_argmax(&self, name: &str, h: &[f32]) -> Result<Option<u32>, EngineError> {
        let Some(qmm) = self.weights.get(name) else {
            return Ok(None);
        };
        let x_gpu = Tensor::from_slice(h, (1, h.len()), &self.device)?;
        let logits_gpu = qmm.forward(&x_gpu)?;
        let id = logits_gpu.argmax(D::Minus1)?.to_vec1::<u32>()?[0];
        Ok(Some(id))
    }

    /// Batched 2-token `lm_head` projection + `argmax` on GPU, downloading only
    /// 2 `u32` token IDs.
    pub fn lm_head_argmax2(
        &self,
        name: &str,
        h0: &[f32],
        h1: &[f32],
    ) -> Result<Option<(u32, u32)>, EngineError> {
        let Some(qmm) = self.weights.get(name) else {
            return Ok(None);
        };
        let cols = h0.len();
        let mut stacked = Vec::with_capacity(2 * cols);
        stacked.extend_from_slice(h0);
        stacked.extend_from_slice(h1);
        let x2_gpu = Tensor::from_vec(stacked, (2, cols), &self.device)?;
        let logits2_gpu = qmm.forward(&x2_gpu)?;
        let ids = logits2_gpu.argmax(D::Minus1)?.to_vec1::<u32>()?;
        Ok(Some((ids[0], ids[1])))
    }

    /// Execute multiple `out_i = W_i * x` sharing a single input vector `x`
    /// with 1 GPU HtoD upload and 1 concatenated DtoH download.
    pub fn matvec_batch(
        &self,
        names: &[&str],
        x: &[f32],
        outs: &mut [&mut [f32]],
    ) -> Result<bool, EngineError> {
        if names.len() != outs.len() || names.is_empty() {
            return Ok(false);
        }
        let mut qmms: Vec<&QMatMul> = Vec::with_capacity(names.len());
        for &name in names {
            let Some(qmm) = self.weights.get(name) else {
                return Ok(false);
            };
            qmms.push(qmm);
        }

        let x_gpu = Tensor::from_slice(x, (1, x.len()), &self.device)?;
        let mut ys: Vec<Tensor> = Vec::with_capacity(qmms.len());
        let mut total_rows = 0usize;
        for (idx, qmm) in qmms.into_iter().enumerate() {
            let y = qmm.forward(&x_gpu)?;
            let expected = outs[idx].len();
            if y.dim(D::Minus1)? != expected {
                return Err(EngineError::InvalidShape(format!(
                    "GPU matvec_batch '{}' output len != expected {}",
                    names[idx], expected
                )));
            }
            total_rows += expected;
            ys.push(y);
        }
        let cat = Tensor::cat(&ys, D::Minus1)?;
        let vals = cat.flatten_all()?.to_vec1::<f32>()?;
        if vals.len() != total_rows {
            return Err(EngineError::InvalidShape(format!(
                "GPU matvec_batch total len {} != expected {}",
                vals.len(),
                total_rows
            )));
        }
        let mut off = 0usize;
        for out in outs.iter_mut() {
            let n = out.len();
            out.copy_from_slice(&vals[off..off + n]);
            off += n;
        }
        Ok(true)
    }

    /// Execute multiple batched 2-token `out_{0,i} = W_i * x0`,
    /// `out_{1,i} = W_i * x1` with 1 GPU HtoD upload and 1 concatenated DtoH download.
    pub fn matvec2_batch(
        &self,
        names: &[&str],
        x0: &[f32],
        x1: &[f32],
        outs0: &mut [&mut [f32]],
        outs1: &mut [&mut [f32]],
    ) -> Result<bool, EngineError> {
        if names.len() != outs0.len() || names.len() != outs1.len() || names.is_empty() {
            return Ok(false);
        }
        let cols = x0.len();
        if x1.len() != cols {
            return Err(EngineError::InvalidShape(
                "GPU matvec2_batch input len mismatch".into(),
            ));
        }
        let mut qmms: Vec<&QMatMul> = Vec::with_capacity(names.len());
        for &name in names {
            let Some(qmm) = self.weights.get(name) else {
                return Ok(false);
            };
            qmms.push(qmm);
        }

        let mut stacked = Vec::with_capacity(2 * cols);
        stacked.extend_from_slice(x0);
        stacked.extend_from_slice(x1);
        let x2_gpu = Tensor::from_vec(stacked, (2, cols), &self.device)?;

        let mut ys: Vec<Tensor> = Vec::with_capacity(qmms.len());
        let mut total_rows = 0usize;
        for (idx, qmm) in qmms.into_iter().enumerate() {
            let y = qmm.forward(&x2_gpu)?;
            let expected = outs0[idx].len();
            if outs1[idx].len() != expected || y.dim(D::Minus1)? != expected {
                return Err(EngineError::InvalidShape(format!(
                    "GPU matvec2_batch '{}' output len mismatch",
                    names[idx]
                )));
            }
            total_rows += expected;
            ys.push(y);
        }
        let cat = Tensor::cat(&ys, D::Minus1)?;
        let vals = cat.flatten_all()?.to_vec1::<f32>()?;
        if vals.len() != 2 * total_rows {
            return Err(EngineError::InvalidShape(format!(
                "GPU matvec2_batch total len {} != {}",
                vals.len(),
                2 * total_rows
            )));
        }
        let mut off0 = 0usize;
        let mut off1 = total_rows;
        for i in 0..outs0.len() {
            let n = outs0[i].len();
            outs0[i].copy_from_slice(&vals[off0..off0 + n]);
            outs1[i].copy_from_slice(&vals[off1..off1 + n]);
            off0 += n;
            off1 += n;
        }
        Ok(true)
    }

    fn eval_shared_expert_tensor(
        gate: &QMatMul,
        up: &QMatMul,
        down: &QMatMul,
        gate_inp: &QMatMul,
        x_gpu: &Tensor,
    ) -> Result<Tensor, EngineError> {
        let sh_g = gate.forward(x_gpu)?.silu()?;
        let sh_u = up.forward(x_gpu)?;
        let sh_h = (sh_g * sh_u)?;
        let sh_d = down.forward(&sh_h)?;
        let logit = gate_inp.forward(x_gpu)?;
        let g = (logit.neg()?.exp()? + 1.0)?.recip()?;
        Ok(sh_d.broadcast_mul(&g)?)
    }

    /// Execute the entire shared expert (`gate`, `up`, `silu*up`, `down`,
    /// `sigmoid(gate_inp @ x) * down`) on GPU with 1 upload and 1 download.
    pub fn forward_shared_expert_gpu(
        &self,
        layer: usize,
        x: &[f32],
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let g_name = format!("blk.{}.ffn_gate_shexp.weight", layer);
        let u_name = format!("blk.{}.ffn_up_shexp.weight", layer);
        let d_name = format!("blk.{}.ffn_down_shexp.weight", layer);
        let gi_name = format!("blk.{}.ffn_gate_inp_shexp.weight", layer);
        let (Some(gate), Some(up), Some(down), Some(gate_inp)) = (
            self.weights.get(&g_name),
            self.weights.get(&u_name),
            self.weights.get(&d_name),
            self.weights.get(&gi_name),
        ) else {
            return Ok(None);
        };
        let x_gpu = Tensor::from_slice(x, (1, x.len()), &self.device)?;
        let out_gpu = Self::eval_shared_expert_tensor(gate, up, down, gate_inp, &x_gpu)?;
        Ok(Some(out_gpu.flatten_all()?.to_vec1::<f32>()?))
    }

    /// Execute batched 2-token shared expert on GPU with 1 upload and 1 download.
    pub fn forward_shared_expert_gpu_pair(
        &self,
        layer: usize,
        x0: &[f32],
        x1: &[f32],
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>, EngineError> {
        let g_name = format!("blk.{}.ffn_gate_shexp.weight", layer);
        let u_name = format!("blk.{}.ffn_up_shexp.weight", layer);
        let d_name = format!("blk.{}.ffn_down_shexp.weight", layer);
        let gi_name = format!("blk.{}.ffn_gate_inp_shexp.weight", layer);
        let (Some(gate), Some(up), Some(down), Some(gate_inp)) = (
            self.weights.get(&g_name),
            self.weights.get(&u_name),
            self.weights.get(&d_name),
            self.weights.get(&gi_name),
        ) else {
            return Ok(None);
        };
        let cols = x0.len();
        if x1.len() != cols {
            return Err(EngineError::InvalidShape(
                "GPU shared expert pair input len mismatch".into(),
            ));
        }
        let mut stacked = Vec::with_capacity(2 * cols);
        stacked.extend_from_slice(x0);
        stacked.extend_from_slice(x1);
        let x2_gpu = Tensor::from_vec(stacked, (2, cols), &self.device)?;
        let out2_gpu = Self::eval_shared_expert_tensor(gate, up, down, gate_inp, &x2_gpu)?;
        let vals = out2_gpu.flatten_all()?.to_vec1::<f32>()?;
        Ok(Some((vals[0..cols].to_vec(), vals[cols..2 * cols].to_vec())))
    }
}

/// One routed MoE expert stored in VRAM as `Q8_0` `QMatMul` matrices.
pub struct GpuCachedExpert {
    pub gate: QMatMul,
    pub up: QMatMul,
    pub down: QMatMul,
}

impl GpuCachedExpert {
    pub fn from_mmap(
        mmap: &SplitGgufMmap,
        layer: usize,
        expert_id: u32,
        hidden: usize,
        moe_inter: usize,
        device: &Device,
    ) -> Result<Self, EngineError> {
        let cpu_q8 = CachedExpert::from_mmap(mmap, layer, expert_id, hidden, moe_inter)?;
        let gate = upload_qmatmul(
            &cpu_q8.gate_q8,
            moe_inter,
            hidden,
            GGML_TYPE_Q8_0,
            device,
        )?;
        let up = upload_qmatmul(&cpu_q8.up_q8, moe_inter, hidden, GGML_TYPE_Q8_0, device)?;
        let down = upload_qmatmul(
            &cpu_q8.down_q8,
            hidden,
            moe_inter,
            GGML_TYPE_Q8_0,
            device,
        )?;
        Ok(Self { gate, up, down })
    }

    fn forward_1(&self, x_gpu: &Tensor) -> Result<Tensor, EngineError> {
        let g = self.gate.forward(x_gpu)?.silu()?;
        let u = self.up.forward(x_gpu)?;
        let h = (g * u)?;
        Ok(self.down.forward(&h)?)
    }
}

struct LayerGpuCache {
    slots: usize,
    lru: ExpertCache,
    map: HashMap<u32, Arc<GpuCachedExpert>>,
}

impl LayerGpuCache {
    fn new(slots: usize) -> Self {
        Self {
            slots,
            lru: ExpertCache::new(slots),
            map: HashMap::with_capacity(slots),
        }
    }

    fn insert(&mut self, expert_id: u32, expert: Arc<GpuCachedExpert>) {
        if self.slots == 0 {
            return;
        }
        if let Some(evicted) = self.lru.insert_evicting(expert_id) {
            self.map.remove(&evicted);
        }
        self.map.insert(expert_id, expert);
    }
}

struct GpuPrefetchState {
    queue: PrefetchQueue,
    shutdown: bool,
}

/// Manages per-layer VRAM `Q8_0` LRU expert caches and an asynchronous
/// 1-layer-ahead prefetch worker thread that converts `IQ3_XXS`/`IQ3_S` ->
/// `Q8_0` on CPU and uploads `QMatMul` into VRAM off the critical path.
pub struct GpuExpertCacheManager {
    mmap: Arc<SplitGgufMmap>,
    device: Device,
    predictor: Option<Arc<ExpertTransitionPredictor>>,
    layers: Arc<Vec<Mutex<LayerGpuCache>>>,
    num_layers: usize,
    hidden: usize,
    moe_inter: usize,
    expert_count: usize,
    prefetch_k: usize,
    prefetched_count: Arc<AtomicU64>,
    queue_state: Arc<(Mutex<GpuPrefetchState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl GpuExpertCacheManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mmap: Arc<SplitGgufMmap>,
        device: Device,
        predictor: Option<Arc<ExpertTransitionPredictor>>,
        num_layers: usize,
        hidden: usize,
        moe_inter: usize,
        expert_count: usize,
        slots_per_layer: usize,
        prefetch_k: usize,
    ) -> Self {
        let layers: Arc<Vec<Mutex<LayerGpuCache>>> = Arc::new(
            (0..num_layers)
                .map(|_| Mutex::new(LayerGpuCache::new(slots_per_layer)))
                .collect(),
        );
        let prefetched_count = Arc::new(AtomicU64::new(0));
        let queue_state = Arc::new((
            Mutex::new(GpuPrefetchState {
                queue: PrefetchQueue::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let worker = if slots_per_layer > 0 {
            let w_mmap = Arc::clone(&mmap);
            let w_dev = device.clone();
            let w_layers = Arc::clone(&layers);
            let w_state = Arc::clone(&queue_state);
            let w_count = Arc::clone(&prefetched_count);
            Some(thread::spawn(move || {
                Self::worker_loop(w_mmap, w_dev, w_layers, w_state, w_count, hidden, moe_inter);
            }))
        } else {
            None
        };

        Self {
            mmap,
            device,
            predictor,
            layers,
            num_layers,
            hidden,
            moe_inter,
            expert_count,
            prefetch_k,
            prefetched_count,
            queue_state,
            worker,
        }
    }

    fn worker_loop(
        mmap: Arc<SplitGgufMmap>,
        device: Device,
        layers: Arc<Vec<Mutex<LayerGpuCache>>>,
        queue_state: Arc<(Mutex<GpuPrefetchState>, Condvar)>,
        prefetched_count: Arc<AtomicU64>,
        hidden: usize,
        moe_inter: usize,
    ) {
        let (lock, cvar) = &*queue_state;
        loop {
            let task = {
                let mut guard = lock.lock().expect("GPU prefetch queue lock poisoned");
                while !guard.shutdown && guard.queue.is_empty() {
                    guard = cvar.wait(guard).expect("GPU prefetch condvar wait poisoned");
                }
                if guard.shutdown {
                    break;
                }
                guard.queue.pop()
            };

            let Some((layer, expert_id)) = task else {
                continue;
            };
            if layer >= layers.len() {
                continue;
            }
            {
                let guard = layers[layer].lock().expect("GPU layer cache lock poisoned");
                if guard.lru.is_cached(expert_id) {
                    continue;
                }
            }
            let Ok(expert) =
                GpuCachedExpert::from_mmap(&mmap, layer, expert_id, hidden, moe_inter, &device)
            else {
                continue;
            };
            let arc_expert = Arc::new(expert);
            let mut guard = layers[layer].lock().expect("GPU layer cache lock poisoned");
            if !guard.lru.is_cached(expert_id) {
                guard.insert(expert_id, arc_expert);
                prefetched_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn request_prefetch(&self, current_layer: usize, chosen_experts: &[u32]) {
        if self.worker.is_none() || current_layer + 1 >= self.num_layers {
            return;
        }
        let Some(ref predictor) = self.predictor else {
            return;
        };
        let next_layer = current_layer + 1;
        let preds = predictor.predict_top_k(current_layer, chosen_experts, self.prefetch_k);
        if preds.is_empty() {
            return;
        }

        let uncached: Vec<u32> = {
            let guard = self.layers[next_layer]
                .lock()
                .expect("GPU layer cache lock poisoned");
            preds
                .into_iter()
                .map(|(exp_id, _)| exp_id)
                .filter(|exp_id| !guard.lru.is_cached(*exp_id))
                .collect()
        };
        if uncached.is_empty() {
            return;
        }

        let (lock, cvar) = &*self.queue_state;
        let mut guard = lock.lock().expect("GPU prefetch queue lock poisoned");
        if guard.shutdown {
            return;
        }
        let max_q = (self.prefetch_k * 2).max(16);
        for exp_id in uncached {
            guard.queue.push(next_layer, exp_id);
        }
        trim_queue(&mut guard.queue, max_q);
        cvar.notify_one();
    }

    fn try_get_cached(&self, layer: usize, expert_id: u32) -> Option<Arc<GpuCachedExpert>> {
        let mut guard = self.layers[layer]
            .lock()
            .expect("GPU layer cache lock poisoned");
        if guard.slots == 0 {
            return None;
        }
        if guard.lru.contains(expert_id) {
            return guard.map.get(&expert_id).map(Arc::clone);
        }
        None
    }

    fn enqueue_misses_if_needed(&self, layer: usize, missed_ids: &[u32]) {
        if self.worker.is_none() || missed_ids.is_empty() {
            return;
        }
        let should_demand_load = if self.predictor.is_none() {
            true
        } else {
            let guard = self.layers[layer]
                .lock()
                .expect("GPU layer cache lock poisoned");
            guard.map.len() < guard.slots
        };
        if !should_demand_load {
            return;
        }
        let (lock, cvar) = &*self.queue_state;
        let mut guard = lock.lock().expect("GPU prefetch queue lock poisoned");
        if guard.shutdown {
            return;
        }
        let max_q = (self.prefetch_k * 2).max(32);
        for &exp_id in missed_ids {
            guard.queue.push(layer, exp_id);
        }
        trim_queue(&mut guard.queue, max_q);
        cvar.notify_one();
    }

    /// Execute the 8 routed experts for one token: VRAM-cached `Q8_0` hits run
    /// on GPU (`acc`), while cache misses fall back immediately to parallel
    /// CPU AVX2 (and asynchronously promote via the background worker without
    /// blocking the critical path).
    pub fn forward_experts_gpu(
        &self,
        layer: usize,
        x: &[f32],
        routed: &[(usize, f32)],
        out: &mut [f32],
        warm_ram: Option<&WarmRamExpertCache>,
    ) -> Result<(), EngineError> {
        let mut gpu_hits: Vec<(Arc<GpuCachedExpert>, f32)> = Vec::with_capacity(routed.len());
        let mut cpu_fallbacks: Vec<(usize, f32)> = Vec::new();
        let mut missed_ids: Vec<u32> = Vec::new();

        for &(exp_idx, w) in routed {
            if let Some(exp) = self.try_get_cached(layer, exp_idx as u32) {
                gpu_hits.push((exp, w));
            } else {
                cpu_fallbacks.push((exp_idx, w));
                missed_ids.push(exp_idx as u32);
            }
        }
        self.enqueue_misses_if_needed(layer, &missed_ids);

        if !gpu_hits.is_empty() {
            let refs: Vec<(&GpuCachedExpert, f32)> =
                gpu_hits.iter().map(|(e, w)| (e.as_ref(), *w)).collect();
            let vals = eval_gpu_hits_1(&self.device, self.hidden, x, &refs)?;
            out.copy_from_slice(&vals);
        } else {
            out.fill(0.0);
        }

        if !cpu_fallbacks.is_empty() {
            run_cpu_experts_parallel(
                &self.mmap,
                layer,
                self.hidden,
                self.moe_inter,
                self.expert_count,
                x,
                &cpu_fallbacks,
                out,
                warm_ram,
            )?;
        }
        Ok(())
    }

    /// Batched 2-token routed-expert execution on GPU for MTP verification:
    /// deduplicates overlapping experts across token 0 and token 1 so shared
    /// cached experts execute once on `[2, hidden]`, and cache misses run in
    /// parallel on CPU AVX2 without blocking the critical path.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_experts_gpu_pair(
        &self,
        layer: usize,
        x0: &[f32],
        x1: &[f32],
        routed0: &[(usize, f32)],
        routed1: &[(usize, f32)],
        out0: &mut [f32],
        out1: &mut [f32],
        warm_ram: Option<&WarmRamExpertCache>,
    ) -> Result<(), EngineError> {
        let jobs = deduplicate_pair_jobs(routed0, routed1);
        let mut gpu_jobs: Vec<(Arc<GpuCachedExpert>, Option<f32>, Option<f32>)> =
            Vec::with_capacity(jobs.len());
        let mut cpu_jobs: Vec<(usize, Option<f32>, Option<f32>)> = Vec::new();
        let mut missed_ids: Vec<u32> = Vec::new();

        for (exp_idx, w0_opt, w1_opt) in jobs {
            if let Some(exp) = self.try_get_cached(layer, exp_idx as u32) {
                gpu_jobs.push((exp, w0_opt, w1_opt));
            } else {
                missed_ids.push(exp_idx as u32);
                cpu_jobs.push((exp_idx, w0_opt, w1_opt));
            }
        }
        self.enqueue_misses_if_needed(layer, &missed_ids);

        if !gpu_jobs.is_empty() {
            let refs: Vec<(&GpuCachedExpert, Option<f32>, Option<f32>)> = gpu_jobs
                .iter()
                .map(|(e, w0, w1)| (e.as_ref(), *w0, *w1))
                .collect();
            let (vals0, vals1) = eval_gpu_jobs_pair(&self.device, self.hidden, x0, x1, &refs)?;
            out0.copy_from_slice(&vals0);
            out1.copy_from_slice(&vals1);
        } else {
            out0.fill(0.0);
            out1.fill(0.0);
        }

        if !cpu_jobs.is_empty() {
            run_cpu_experts_pair_parallel(
                &self.mmap,
                layer,
                self.hidden,
                self.moe_inter,
                self.expert_count,
                x0,
                x1,
                &cpu_jobs,
                out0,
                out1,
                warm_ram,
            )?;
        }
        Ok(())
    }

    pub fn aggregate_stats(&self) -> (CacheStats, u64) {
        let mut total = CacheStats::default();
        for l in self.layers.iter() {
            let guard = l.lock().expect("GPU layer cache lock poisoned");
            let s = CacheStats::from(&guard.lru);
            total.slots_used += s.slots_used;
            total.hits += s.hits;
            total.misses += s.misses;
        }
        let look = total.hits + total.misses;
        total.hit_rate = if look == 0 {
            0.0
        } else {
            (total.hits as f64) / (look as f64)
        };
        (total, self.prefetched_count.load(Ordering::Relaxed))
    }
}

impl Drop for GpuExpertCacheManager {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.queue_state;
        {
            let mut guard = lock.lock().expect("GPU prefetch queue lock poisoned");
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn deduplicate_pair_jobs(
    routed0: &[(usize, f32)],
    routed1: &[(usize, f32)],
) -> Vec<(usize, Option<f32>, Option<f32>)> {
    let mut jobs: Vec<(usize, Option<f32>, Option<f32>)> =
        Vec::with_capacity(routed0.len() + routed1.len());
    for &(e, w) in routed0 {
        if let Some(j) = jobs.iter_mut().find(|x| x.0 == e) {
            j.1 = Some(w);
        } else {
            jobs.push((e, Some(w), None));
        }
    }
    for &(e, w) in routed1 {
        if let Some(j) = jobs.iter_mut().find(|x| x.0 == e) {
            j.2 = Some(w);
        } else {
            jobs.push((e, None, Some(w)));
        }
    }
    jobs
}

fn eval_gpu_hits_1(
    device: &Device,
    hidden: usize,
    x: &[f32],
    gpu_hits: &[(&GpuCachedExpert, f32)],
) -> Result<Vec<f32>, EngineError> {
    let x_gpu = Tensor::from_slice(x, (1, hidden), device)?;
    let mut acc = Tensor::zeros((1, hidden), DType::F32, device)?;
    for &(exp, w) in gpu_hits {
        let d = exp.forward_1(&x_gpu)?;
        acc = (acc + (d * (w as f64))?)?;
    }
    Ok(acc.flatten_all()?.to_vec1::<f32>()?)
}

fn eval_gpu_jobs_pair(
    device: &Device,
    hidden: usize,
    x0: &[f32],
    x1: &[f32],
    gpu_jobs: &[(&GpuCachedExpert, Option<f32>, Option<f32>)],
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    let need_x0 = gpu_jobs.iter().any(|j| j.1.is_some() && j.2.is_none());
    let need_x1 = gpu_jobs.iter().any(|j| j.1.is_none() && j.2.is_some());
    let has_shared = gpu_jobs.iter().any(|j| j.1.is_some() && j.2.is_some());
    let x0_gpu = if need_x0 {
        Some(Tensor::from_slice(x0, (1, hidden), device)?)
    } else {
        None
    };
    let x1_gpu = if need_x1 {
        Some(Tensor::from_slice(x1, (1, hidden), device)?)
    } else {
        None
    };
    let x2_gpu = if has_shared {
        let mut stacked = Vec::with_capacity(2 * hidden);
        stacked.extend_from_slice(x0);
        stacked.extend_from_slice(x1);
        Some(Tensor::from_vec(stacked, (2, hidden), device)?)
    } else {
        None
    };

    let mut acc0 = Tensor::zeros((1, hidden), DType::F32, device)?;
    let mut acc1 = Tensor::zeros((1, hidden), DType::F32, device)?;
    let mut hits0 = 0usize;
    let mut hits1 = 0usize;

    for &(exp, w0_opt, w1_opt) in gpu_jobs {
        match (w0_opt, w1_opt) {
            (Some(w0), Some(w1)) => {
                let x2 = x2_gpu.as_ref().expect("x2_gpu initialized");
                let d2 = exp.forward_1(x2)?;
                let d0 = d2.narrow(0, 0, 1)?;
                let d1 = d2.narrow(0, 1, 1)?;
                acc0 = (acc0 + (d0 * (w0 as f64))?)?;
                acc1 = (acc1 + (d1 * (w1 as f64))?)?;
                hits0 += 1;
                hits1 += 1;
            }
            (Some(w0), None) => {
                let x0t = x0_gpu.as_ref().expect("x0_gpu initialized");
                let d0 = exp.forward_1(x0t)?;
                acc0 = (acc0 + (d0 * (w0 as f64))?)?;
                hits0 += 1;
            }
            (None, Some(w1)) => {
                let x1t = x1_gpu.as_ref().expect("x1_gpu initialized");
                let d1 = exp.forward_1(x1t)?;
                acc1 = (acc1 + (d1 * (w1 as f64))?)?;
                hits1 += 1;
            }
            (None, None) => {}
        }
    }

    let out0 = if hits0 > 0 {
        acc0.flatten_all()?.to_vec1::<f32>()?
    } else {
        vec![0.0_f32; hidden]
    };
    let out1 = if hits1 > 0 {
        acc1.flatten_all()?.to_vec1::<f32>()?
    } else {
        vec![0.0_f32; hidden]
    };
    Ok((out0, out1))
}

struct LayerStaticQ4k {
    expert_to_slot: HashMap<u32, u32>,
    gate_exps: Option<QTensor>, // [num_slots, moe_inter, hidden] Q4K
    up_exps: Option<QTensor>,   // [num_slots, moe_inter, hidden] Q4K
    down_exps: Option<QTensor>, // [num_slots, hidden, moe_inter] Q4K
}

fn dequant_and_quantize_q4k_cpu(
    mmap: &SplitGgufMmap,
    tensor_name: &str,
    expert_id: usize,
    rows: usize,
    cols: usize,
    scratch: &mut [f32],
) -> Result<Vec<u8>, EngineError> {
    let ty = mmap.get_tensor(tensor_name)?.info.ggml_type;
    let bytes = mmap.expert_bytes(tensor_name, expert_id)?;
    dequantize_row(ty, bytes, scratch)?;
    let cpu_t = Tensor::from_slice(scratch, (rows, cols), &Device::Cpu)?;
    let qt = QTensor::quantize_onto(&cpu_t, GgmlDType::Q4K, &Device::Cpu)?;
    Ok(qt.data()?.into_owned())
}

fn eval_static_q4k_1(
    device: &Device,
    hidden: usize,
    layer_q4k: &LayerStaticQ4k,
    x: &[f32],
    gpu_hits: &[(u32, f32)],
) -> Result<Vec<f32>, EngineError> {
    let k = gpu_hits.len();
    let x_gpu = Tensor::from_slice(x, (1, 1, hidden), device)?;
    let mut ids_vec = Vec::with_capacity(k);
    let mut w_vec = Vec::with_capacity(k);
    for &(slot, w) in gpu_hits {
        ids_vec.push(slot);
        w_vec.push(w);
    }
    let ids = Tensor::from_vec(ids_vec, (1, k), device)?;
    let weights = Tensor::from_vec(w_vec, (1, k, 1), device)?;

    let gate = layer_q4k
        .gate_exps
        .as_ref()
        .expect("layer has hits so gate_exps is present")
        .indexed_moe_forward(&x_gpu, &ids)?;
    let up = layer_q4k
        .up_exps
        .as_ref()
        .expect("layer has hits so up_exps is present")
        .indexed_moe_forward(&x_gpu, &ids)?;
    let act = (gate.silu()? * up)?;
    let down = layer_q4k
        .down_exps
        .as_ref()
        .expect("layer has hits so down_exps is present")
        .indexed_moe_forward(&act, &ids)?;
    let out = down
        .broadcast_mul(&weights)?
        .sum(1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(out)
}

fn eval_static_q4k_pair(
    device: &Device,
    hidden: usize,
    layer_q4k: &LayerStaticQ4k,
    x0: &[f32],
    x1: &[f32],
    hits0: &[(u32, f32)],
    hits1: &[(u32, f32)],
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    if hits0.is_empty() {
        let g1 = eval_static_q4k_1(device, hidden, layer_q4k, x1, hits1)?;
        return Ok((vec![0.0_f32; hidden], g1));
    }
    if hits1.is_empty() {
        let g0 = eval_static_q4k_1(device, hidden, layer_q4k, x0, hits0)?;
        return Ok((g0, vec![0.0_f32; hidden]));
    }

    let k_max = hits0.len().max(hits1.len());
    let mut stacked_x = Vec::with_capacity(2 * hidden);
    stacked_x.extend_from_slice(x0);
    stacked_x.extend_from_slice(x1);
    let x_gpu = Tensor::from_vec(stacked_x, (2, 1, hidden), device)?;

    let mut ids_vec = vec![0u32; 2 * k_max];
    let mut w_vec = vec![0.0_f32; 2 * k_max];
    for (i, &(slot, w)) in hits0.iter().enumerate() {
        ids_vec[i] = slot;
        w_vec[i] = w;
    }
    for (i, &(slot, w)) in hits1.iter().enumerate() {
        ids_vec[k_max + i] = slot;
        w_vec[k_max + i] = w;
    }

    let ids = Tensor::from_vec(ids_vec, (2, k_max), device)?;
    let weights = Tensor::from_vec(w_vec, (2, k_max, 1), device)?;

    let gate = layer_q4k
        .gate_exps
        .as_ref()
        .expect("layer has hits so gate_exps is present")
        .indexed_moe_forward(&x_gpu, &ids)?;
    let up = layer_q4k
        .up_exps
        .as_ref()
        .expect("layer has hits so up_exps is present")
        .indexed_moe_forward(&x_gpu, &ids)?;
    let act = (gate.silu()? * up)?;
    let down = layer_q4k
        .down_exps
        .as_ref()
        .expect("layer has hits so down_exps is present")
        .indexed_moe_forward(&act, &ids)?;
    let flat = down
        .broadcast_mul(&weights)?
        .sum(1)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok((flat[..hidden].to_vec(), flat[hidden..].to_vec()))
}

/// Lock-free static hot-expert VRAM cache preloaded once at startup from
/// `ExpertTransitionPredictor` marginal frequencies using stacked `Q4K`
/// `QTensor`s and fused `QTensor::indexed_moe_forward` (~1.69 MiB/expert, ZERO
/// `Mutex`, ZERO background thread, ZERO mid-decode `cudaMalloc`/`cudaFree`
/// calls). Active routed experts are partitioned into GPU hits and CPU misses
/// and executed concurrently via `rayon::join`.
pub struct StaticGpuExpertCache {
    mmap: Arc<SplitGgufMmap>,
    device: Device,
    hidden: usize,
    moe_inter: usize,
    expert_count: usize,
    layers: Vec<LayerStaticQ4k>,
    pub total_slots: usize,
    pub total_vram_bytes: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl StaticGpuExpertCache {
    /// Pre-convert the top `slots_per_layer` marginal experts per layer from
    /// `IQ3_XXS`/`IQ3_S` to stacked `Q4K` in parallel with Rayon and upload them
    /// once into VRAM as `[num_slots, out_dim, in_dim]` `QTensor`s for fused
    /// `indexed_moe_forward`.
    #[allow(clippy::too_many_arguments)]
    pub fn preload_from_predictor(
        mmap: Arc<SplitGgufMmap>,
        predictor: &ExpertTransitionPredictor,
        num_layers: usize,
        hidden: usize,
        moe_inter: usize,
        expert_count: usize,
        slots_per_layer: usize,
        device: &Device,
    ) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let mut targets: Vec<(usize, u32)> = Vec::with_capacity(num_layers * slots_per_layer);
        for layer in 0..num_layers {
            for exp_id in predictor.top_marginal_experts(layer, slots_per_layer) {
                targets.push((layer, exp_id));
            }
        }

        let elem_count = hidden * moe_inter;
        let converted: Vec<(usize, u32, Vec<u8>, Vec<u8>, Vec<u8>)> = targets
            .into_par_iter()
            .map(|(layer, exp_id)| {
                let mut scratch = vec![0.0_f32; elem_count];
                let e = exp_id as usize;
                let gate_q4k = dequant_and_quantize_q4k_cpu(
                    &mmap,
                    &format!("blk.{}.ffn_gate_exps.weight", layer),
                    e,
                    moe_inter,
                    hidden,
                    &mut scratch,
                )?;
                let up_q4k = dequant_and_quantize_q4k_cpu(
                    &mmap,
                    &format!("blk.{}.ffn_up_exps.weight", layer),
                    e,
                    moe_inter,
                    hidden,
                    &mut scratch,
                )?;
                let down_q4k = dequant_and_quantize_q4k_cpu(
                    &mmap,
                    &format!("blk.{}.ffn_down_exps.weight", layer),
                    e,
                    hidden,
                    moe_inter,
                    &mut scratch,
                )?;
                Ok((layer, exp_id, gate_q4k, up_q4k, down_q4k))
            })
            .collect::<Result<Vec<_>, EngineError>>()?;

        let mut grouped: Vec<Vec<(u32, Vec<u8>, Vec<u8>, Vec<u8>)>> = (0..num_layers)
            .map(|_| Vec::with_capacity(slots_per_layer))
            .collect();
        for (layer, exp_id, g, u, d) in converted {
            grouped[layer].push((exp_id, g, u, d));
        }

        let mut layers: Vec<LayerStaticQ4k> = Vec::with_capacity(num_layers);
        let mut total_slots = 0usize;
        let mut total_vram_bytes = 0usize;

        for layer_entries in grouped {
            let num_slots = layer_entries.len();
            if num_slots == 0 {
                layers.push(LayerStaticQ4k {
                    expert_to_slot: HashMap::new(),
                    gate_exps: None,
                    up_exps: None,
                    down_exps: None,
                });
                continue;
            }

            let mut expert_to_slot = HashMap::with_capacity(num_slots);
            let gate_len = layer_entries[0].1.len();
            let up_len = layer_entries[0].2.len();
            let down_len = layer_entries[0].3.len();
            let mut gate_buf = Vec::with_capacity(num_slots * gate_len);
            let mut up_buf = Vec::with_capacity(num_slots * up_len);
            let mut down_buf = Vec::with_capacity(num_slots * down_len);

            for (slot_idx, (exp_id, g, u, d)) in layer_entries.into_iter().enumerate() {
                expert_to_slot.insert(exp_id, slot_idx as u32);
                gate_buf.extend_from_slice(&g);
                up_buf.extend_from_slice(&u);
                down_buf.extend_from_slice(&d);
            }

            total_vram_bytes += gate_buf.len() + up_buf.len() + down_buf.len();
            total_slots += num_slots;

            let gate_exps = upload_qtensor_aligned(
                &gate_buf,
                (num_slots, moe_inter, hidden),
                GgmlDType::Q4K,
                device,
            )?;
            let up_exps = upload_qtensor_aligned(
                &up_buf,
                (num_slots, moe_inter, hidden),
                GgmlDType::Q4K,
                device,
            )?;
            let down_exps = upload_qtensor_aligned(
                &down_buf,
                (num_slots, hidden, moe_inter),
                GgmlDType::Q4K,
                device,
            )?;

            layers.push(LayerStaticQ4k {
                expert_to_slot,
                gate_exps: Some(gate_exps),
                up_exps: Some(up_exps),
                down_exps: Some(down_exps),
            });
        }

        println!(
            "Static GPU expert cache (Q4K indexed_moe_forward): preloaded {} experts ({:.2} MiB VRAM, {} slots/layer) in {:.2}s",
            total_slots,
            (total_vram_bytes as f64) / (1024.0 * 1024.0),
            slots_per_layer,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            mmap,
            device: device.clone(),
            hidden,
            moe_inter,
            expert_count,
            layers,
            total_slots,
            total_vram_bytes,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn stats(&self) -> (usize, u64, u64, f64) {
        let hits = self.hits.load(Ordering::Relaxed);
        let misses = self.misses.load(Ordering::Relaxed);
        let total = hits + misses;
        let rate = if total == 0 {
            0.0
        } else {
            (hits as f64) / (total as f64)
        };
        (self.total_slots, hits, misses, rate)
    }

    /// Execute 1-token routed experts by splitting hits (GPU fused
    /// `indexed_moe_forward`) and misses (CPU, checking Tier 2 `warm_ram`
    /// before Tier 3 cold mmap) concurrently via `rayon::join`.
    pub fn forward_experts_split(
        &self,
        layer: usize,
        x: &[f32],
        routed: &[(usize, f32)],
        out: &mut [f32],
        warm_ram: Option<&WarmRamExpertCache>,
    ) -> Result<(), EngineError> {
        let layer_q4k = &self.layers[layer];
        let mut gpu_hits: Vec<(u32, f32)> = Vec::with_capacity(routed.len());
        let mut cpu_misses: Vec<(usize, f32)> = Vec::with_capacity(routed.len());
        for &(exp_idx, w) in routed {
            if let Some(&slot) = layer_q4k.expert_to_slot.get(&(exp_idx as u32)) {
                gpu_hits.push((slot, w));
            } else {
                cpu_misses.push((exp_idx, w));
            }
        }
        self.hits
            .fetch_add(gpu_hits.len() as u64, Ordering::Relaxed);
        self.misses
            .fetch_add(cpu_misses.len() as u64, Ordering::Relaxed);

        if gpu_hits.is_empty() {
            out.fill(0.0);
            return run_cpu_experts_parallel(
                &self.mmap,
                layer,
                self.hidden,
                self.moe_inter,
                self.expert_count,
                x,
                &cpu_misses,
                out,
                warm_ram,
            );
        }
        if cpu_misses.is_empty() {
            let vals = eval_static_q4k_1(&self.device, self.hidden, layer_q4k, x, &gpu_hits)?;
            out.copy_from_slice(&vals);
            return Ok(());
        }

        let (gpu_res, cpu_res) = rayon::join(
            || eval_static_q4k_1(&self.device, self.hidden, layer_q4k, x, &gpu_hits),
            || -> Result<Vec<f32>, EngineError> {
                let mut cpu_out = vec![0.0_f32; self.hidden];
                run_cpu_experts_parallel(
                    &self.mmap,
                    layer,
                    self.hidden,
                    self.moe_inter,
                    self.expert_count,
                    x,
                    &cpu_misses,
                    &mut cpu_out,
                    warm_ram,
                )?;
                Ok(cpu_out)
            },
        );
        let gpu_out = gpu_res?;
        let cpu_out = cpu_res?;
        for d in 0..self.hidden {
            out[d] = gpu_out[d] + cpu_out[d];
        }
        Ok(())
    }

    /// Execute 2-token MTP-verify routed experts by splitting hits (GPU fused
    /// batched `indexed_moe_forward`) and deduplicated misses (CPU, Tier 2
    /// `warm_ram` -> Tier 3 cold mmap) concurrently via `rayon::join`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_experts_pair_split(
        &self,
        layer: usize,
        x0: &[f32],
        x1: &[f32],
        routed0: &[(usize, f32)],
        routed1: &[(usize, f32)],
        out0: &mut [f32],
        out1: &mut [f32],
        warm_ram: Option<&WarmRamExpertCache>,
    ) -> Result<(), EngineError> {
        let layer_q4k = &self.layers[layer];
        let mut gpu_hits0: Vec<(u32, f32)> = Vec::with_capacity(routed0.len());
        let mut gpu_hits1: Vec<(u32, f32)> = Vec::with_capacity(routed1.len());
        let mut cpu_misses0: Vec<(usize, f32)> = Vec::with_capacity(routed0.len());
        let mut cpu_misses1: Vec<(usize, f32)> = Vec::with_capacity(routed1.len());

        for &(exp_idx, w) in routed0 {
            if let Some(&slot) = layer_q4k.expert_to_slot.get(&(exp_idx as u32)) {
                gpu_hits0.push((slot, w));
            } else {
                cpu_misses0.push((exp_idx, w));
            }
        }
        for &(exp_idx, w) in routed1 {
            if let Some(&slot) = layer_q4k.expert_to_slot.get(&(exp_idx as u32)) {
                gpu_hits1.push((slot, w));
            } else {
                cpu_misses1.push((exp_idx, w));
            }
        }

        let n_hits = (gpu_hits0.len() + gpu_hits1.len()) as u64;
        let n_misses = (cpu_misses0.len() + cpu_misses1.len()) as u64;
        self.hits.fetch_add(n_hits, Ordering::Relaxed);
        self.misses.fetch_add(n_misses, Ordering::Relaxed);

        let cpu_jobs = deduplicate_pair_jobs(&cpu_misses0, &cpu_misses1);
        let has_gpu = !gpu_hits0.is_empty() || !gpu_hits1.is_empty();

        if !has_gpu {
            out0.fill(0.0);
            out1.fill(0.0);
            return run_cpu_experts_pair_parallel(
                &self.mmap,
                layer,
                self.hidden,
                self.moe_inter,
                self.expert_count,
                x0,
                x1,
                &cpu_jobs,
                out0,
                out1,
                warm_ram,
            );
        }
        if cpu_jobs.is_empty() {
            let (g0, g1) = eval_static_q4k_pair(
                &self.device,
                self.hidden,
                layer_q4k,
                x0,
                x1,
                &gpu_hits0,
                &gpu_hits1,
            )?;
            out0.copy_from_slice(&g0);
            out1.copy_from_slice(&g1);
            return Ok(());
        }

        let (gpu_res, cpu_res) = rayon::join(
            || {
                eval_static_q4k_pair(
                    &self.device,
                    self.hidden,
                    layer_q4k,
                    x0,
                    x1,
                    &gpu_hits0,
                    &gpu_hits1,
                )
            },
            || -> Result<(Vec<f32>, Vec<f32>), EngineError> {
                let mut c0 = vec![0.0_f32; self.hidden];
                let mut c1 = vec![0.0_f32; self.hidden];
                run_cpu_experts_pair_parallel(
                    &self.mmap,
                    layer,
                    self.hidden,
                    self.moe_inter,
                    self.expert_count,
                    x0,
                    x1,
                    &cpu_jobs,
                    &mut c0,
                    &mut c1,
                    warm_ram,
                )?;
                Ok((c0, c1))
            },
        );
        let (g0, g1) = gpu_res?;
        let (c0, c1) = cpu_res?;
        for d in 0..self.hidden {
            out0[d] = g0[d] + c0[d];
            out1[d] = g1[d] + c1[d];
        }
        Ok(())
    }
}

/// Combined GPU runtime state (dense weights + optional VRAM MoE expert cache).
pub struct CudaRuntime {
    pub dense: GpuWeightBank,
    pub expert_cache: Option<GpuExpertCacheManager>,
    pub static_cache: Option<StaticGpuExpertCache>,
}

impl CudaRuntime {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        mmap: Arc<SplitGgufMmap>,
        predictor: Option<Arc<ExpertTransitionPredictor>>,
        num_layers: usize,
        hidden: usize,
        moe_inter: usize,
        expert_count: usize,
        cache_slots: usize,
        prefetch_k: usize,
        static_hot_slots: usize,
    ) -> Result<Self, EngineError> {
        let dense = GpuWeightBank::load_dense(&mmap)?;
        let static_cache = if static_hot_slots > 0 {
            let pred = predictor.as_ref().ok_or_else(|| {
                EngineError::InvalidShape("--static-hot-slots requires --predictor".to_string())
            })?;
            Some(StaticGpuExpertCache::preload_from_predictor(
                Arc::clone(&mmap),
                pred,
                num_layers,
                hidden,
                moe_inter,
                expert_count,
                static_hot_slots,
                &dense.device,
            )?)
        } else {
            None
        };
        let expert_cache = if static_cache.is_none() && cache_slots > 0 {
            Some(GpuExpertCacheManager::new(
                mmap,
                dense.device.clone(),
                predictor,
                num_layers,
                hidden,
                moe_inter,
                expert_count,
                cache_slots,
                prefetch_k,
            ))
        } else {
            None
        };
        Ok(Self {
            dense,
            expert_cache,
            static_cache,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::matvec_quantized;
    use crate::prefetch::quantize_f32_to_q8_0;

    #[test]
    fn cuda_upload_matvec_and_argmax_match_cpu() {
        let Ok(device) = Device::new_cuda(0) else {
            return;
        };
        let rows = 64usize;
        let cols = 128usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let q8 = quantize_f32_to_q8_0(&w_f32);

        // Exercise unaligned byte slice path (offset by 1 byte)
        let mut padded = vec![0u8; q8.len() + 1];
        padded[1..].copy_from_slice(&q8);
        let unaligned_slice = &padded[1..];

        let qmm = upload_qmatmul(unaligned_slice, rows, cols, GGML_TYPE_Q8_0, &device).unwrap();
        let mut weights = HashMap::new();
        weights.insert("test.weight".to_string(), qmm);
        let bank = GpuWeightBank {
            device,
            weights,
            total_bytes: q8.len(),
        };

        let x0: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).cos()).collect();
        let x1: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.053).sin()).collect();

        let mut cpu0 = vec![0.0_f32; rows];
        let mut cpu1 = vec![0.0_f32; rows];
        matvec_quantized(GGML_TYPE_Q8_0, unaligned_slice, rows, cols, &x0, &mut cpu0).unwrap();
        matvec_quantized(GGML_TYPE_Q8_0, unaligned_slice, rows, cols, &x1, &mut cpu1).unwrap();

        let mut gpu0 = vec![0.0_f32; rows];
        assert!(bank.matvec("test.weight", &x0, &mut gpu0).unwrap());
        for (a, b) in cpu0.iter().zip(gpu0.iter()) {
            assert!((a - b).abs() < 0.05, "gpu0 {} vs cpu0 {}", a, b);
        }

        let mut b0 = vec![0.0_f32; rows];
        let mut b1 = vec![0.0_f32; rows];
        assert!(bank
            .matvec2("test.weight", &x0, &x1, &mut b0, &mut b1)
            .unwrap());
        for (a, b) in cpu0.iter().zip(b0.iter()) {
            assert!((a - b).abs() < 0.05, "b0 {} vs cpu0 {}", a, b);
        }
        for (a, b) in cpu1.iter().zip(b1.iter()) {
            assert!((a - b).abs() < 0.05, "b1 {} vs cpu1 {}", a, b);
        }

        let cpu_arg0 = cpu0
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        let cpu_arg1 = cpu1
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        assert_eq!(
            bank.lm_head_argmax("test.weight", &x0).unwrap(),
            Some(cpu_arg0)
        );
        assert_eq!(
            bank.lm_head_argmax2("test.weight", &x0, &x1).unwrap(),
            Some((cpu_arg0, cpu_arg1))
        );
    }

    fn build_synthetic_moe_gguf(
        path: &std::path::Path,
        hidden: usize,
        moe_inter: usize,
        expert_count: usize,
    ) {
        let write_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let write_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            write_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };

        let mut gate_f32 = Vec::with_capacity(expert_count * moe_inter * hidden);
        let mut up_f32 = Vec::with_capacity(expert_count * moe_inter * hidden);
        let mut down_f32 = Vec::with_capacity(expert_count * hidden * moe_inter);
        for i in 0..(expert_count * moe_inter * hidden) {
            gate_f32.push(((i as f32) * 0.013).sin() * 0.25);
            up_f32.push(((i as f32) * 0.029).cos() * 0.25);
        }
        for i in 0..(expert_count * hidden * moe_inter) {
            down_f32.push(((i as f32) * 0.019).sin() * 0.25);
        }
        let gate_q8 = quantize_f32_to_q8_0(&gate_f32);
        let up_q8 = quantize_f32_to_q8_0(&up_f32);
        let down_q8 = quantize_f32_to_q8_0(&down_f32);

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3);
        write_u64(&mut buf, 3); // tensor_count
        write_u64(&mut buf, 0); // kv_count

        let tensors: [(&str, [u64; 3], &[u8], u64); 3] = [
            (
                "blk.0.ffn_gate_exps.weight",
                [hidden as u64, moe_inter as u64, expert_count as u64],
                &gate_q8,
                0,
            ),
            (
                "blk.0.ffn_up_exps.weight",
                [hidden as u64, moe_inter as u64, expert_count as u64],
                &up_q8,
                gate_q8.len() as u64,
            ),
            (
                "blk.0.ffn_down_exps.weight",
                [moe_inter as u64, hidden as u64, expert_count as u64],
                &down_q8,
                (gate_q8.len() + up_q8.len()) as u64,
            ),
        ];

        for (name, dims, _, off) in tensors {
            write_str(&mut buf, name);
            write_u32(&mut buf, 3);
            for d in dims {
                write_u64(&mut buf, d);
            }
            write_u32(&mut buf, GGML_TYPE_Q8_0);
            write_u64(&mut buf, off);
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for (_, _, bytes, _) in tensors {
            buf.extend_from_slice(bytes);
        }
        std::fs::write(path, &buf).unwrap();
    }

    #[test]
    fn static_gpu_cache_split_and_pair_match_cpu() {
        let Ok(device) = Device::new_cuda(0) else {
            return;
        };
        let hidden = 256usize;
        let moe_inter = 256usize;
        let expert_count = 4usize;

        let dir = std::env::temp_dir().join(format!("qwen4_static_cache_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("moe.gguf");
        build_synthetic_moe_gguf(&path, hidden, moe_inter, expert_count);

        let mmap = Arc::new(SplitGgufMmap::open(&path).unwrap());

        // Predictor ranks experts 0 and 2 highest at layer 0.
        let mut pred = ExpertTransitionPredictor::new(1, expert_count);
        for _ in 0..5 {
            pred.observe(0, &[0, 2], &[1]);
        }
        pred.observe(0, &[0], &[1]);

        let static_cache = StaticGpuExpertCache::preload_from_predictor(
            Arc::clone(&mmap),
            &pred,
            1,
            hidden,
            moe_inter,
            expert_count,
            2,
            &device,
        )
        .unwrap();
        assert_eq!(static_cache.total_slots, 2);

        let x0: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.041).sin() * 0.5)
            .collect();
        let x1: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.063).cos() * 0.5)
            .collect();
        let routed0 = vec![(0usize, 0.4_f32), (1usize, 0.3_f32), (2usize, 0.3_f32)];
        let routed1 = vec![(2usize, 0.5_f32), (3usize, 0.5_f32)];

        // 1-token split (GPU hits {0,2} || CPU miss {1}) vs pure CPU reference
        let mut cpu_out = vec![0.0_f32; hidden];
        run_cpu_experts_parallel(
            &mmap,
            0,
            hidden,
            moe_inter,
            expert_count,
            &x0,
            &routed0,
            &mut cpu_out,
            None,
        )
        .unwrap();
        let mut split_out = vec![0.0_f32; hidden];
        static_cache
            .forward_experts_split(0, &x0, &routed0, &mut split_out, None)
            .unwrap();

        let layer_q4k = &static_cache.layers[0];
        let gate_f = layer_q4k
            .gate_exps
            .as_ref()
            .unwrap()
            .dequantize(&device)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let up_f = layer_q4k
            .up_exps
            .as_ref()
            .unwrap()
            .dequantize(&device)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let down_f = layer_q4k
            .down_exps
            .as_ref()
            .unwrap()
            .dequantize(&device)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let eval_q4k_ref = |x: &[f32], routed: &[(usize, f32)]| -> Vec<f32> {
            let x_t = Tensor::from_slice(x, (1, hidden), &Device::Cpu).unwrap();
            let mut acc = vec![0.0_f32; hidden];
            for &(exp_idx, w) in routed {
                if let Some(&slot) = layer_q4k.expert_to_slot.get(&(exp_idx as u32)) {
                    let s = slot as usize;
                    let g = gate_f.get(s).unwrap().matmul(&x_t.t().unwrap()).unwrap();
                    let u = up_f.get(s).unwrap().matmul(&x_t.t().unwrap()).unwrap();
                    let act = (g.silu().unwrap() * u).unwrap();
                    let d = down_f
                        .get(s)
                        .unwrap()
                        .matmul(&act)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    for i in 0..hidden {
                        acc[i] += w * d[i];
                    }
                } else {
                    let mut miss_out = vec![0.0_f32; hidden];
                    run_cpu_experts_parallel(
                        &mmap,
                        0,
                        hidden,
                        moe_inter,
                        expert_count,
                        x,
                        &[(exp_idx, w)],
                        &mut miss_out,
                        None,
                    )
                    .unwrap();
                    for i in 0..hidden {
                        acc[i] += miss_out[i];
                    }
                }
            }
            acc
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (na * nb).max(1e-12)
        };

        let q4k_ref0 = eval_q4k_ref(&x0, &routed0);
        let max_q4k_err1 = q4k_ref0
            .iter()
            .zip(split_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_q4k_err1 < 0.08,
            "Q4K GPU vs Q4K CPU mismatch: {}",
            max_q4k_err1
        );
        assert!(
            cos_sim(&cpu_out, &split_out) > 0.99,
            "split1 cosine similarity too low: {}",
            cos_sim(&cpu_out, &split_out)
        );

        // 2-token split (GPU hits {0,2} || CPU misses {1,3}) vs pure CPU reference
        let jobs = deduplicate_pair_jobs(&routed0, &routed1);
        let mut cpu0 = vec![0.0_f32; hidden];
        let mut cpu1 = vec![0.0_f32; hidden];
        run_cpu_experts_pair_parallel(
            &mmap,
            0,
            hidden,
            moe_inter,
            expert_count,
            &x0,
            &x1,
            &jobs,
            &mut cpu0,
            &mut cpu1,
            None,
        )
        .unwrap();
        let mut s0 = vec![0.0_f32; hidden];
        let mut s1 = vec![0.0_f32; hidden];
        static_cache
            .forward_experts_pair_split(0, &x0, &x1, &routed0, &routed1, &mut s0, &mut s1, None)
            .unwrap();
        let q4k_ref1 = eval_q4k_ref(&x1, &routed1);
        let max_q4k_err2_0 = q4k_ref0
            .iter()
            .zip(s0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_q4k_err2_1 = q4k_ref1
            .iter()
            .zip(s1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_q4k_err2_0 < 0.08,
            "split2_0 Q4K GPU vs CPU mismatch: {}",
            max_q4k_err2_0
        );
        assert!(
            max_q4k_err2_1 < 0.08,
            "split2_1 Q4K GPU vs CPU mismatch: {}",
            max_q4k_err2_1
        );
        assert!(
            cos_sim(&cpu0, &s0) > 0.99 && cos_sim(&cpu1, &s1) > 0.99,
            "split2 cosine similarity too low: {}, {}",
            cos_sim(&cpu0, &s0),
            cos_sim(&cpu1, &s1)
        );
        for (a, b) in split_out.iter().zip(s0.iter()) {
            assert!((a - b).abs() < 1e-4, "split1 {} vs split2_0 {}", a, b);
        }
        let (slots, hits, misses, rate) = static_cache.stats();
        assert_eq!(slots, 2);
        assert_eq!(hits, 5);
        assert_eq!(misses, 3);
        assert!((rate - 5.0 / 8.0).abs() < 1e-9);
        drop(static_cache);
        drop(mmap);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn matvec_batch_and_shared_expert_gpu_match_cpu() {
        let Ok(device) = Device::new_cuda(0) else {
            return;
        };
        let hidden = 64usize;
        let sh_ff = 32usize;
        let mk = |n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) * s).sin() * 0.35).collect()
        };
        let w_g_f = mk(sh_ff * hidden, 0.013);
        let w_u_f = mk(sh_ff * hidden, 0.021);
        let w_d_f = mk(hidden * sh_ff, 0.031);
        let w_gi_f = mk(hidden, 0.047);

        let w_g = quantize_f32_to_q8_0(&w_g_f);
        let w_u = quantize_f32_to_q8_0(&w_u_f);
        let w_d = quantize_f32_to_q8_0(&w_d_f);
        let w_gi_bytes: Vec<u8> = w_gi_f.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut weights = HashMap::new();
        weights.insert(
            "blk.0.ffn_gate_shexp.weight".to_string(),
            upload_qmatmul(&w_g, sh_ff, hidden, GGML_TYPE_Q8_0, &device).unwrap(),
        );
        weights.insert(
            "blk.0.ffn_up_shexp.weight".to_string(),
            upload_qmatmul(&w_u, sh_ff, hidden, GGML_TYPE_Q8_0, &device).unwrap(),
        );
        weights.insert(
            "blk.0.ffn_down_shexp.weight".to_string(),
            upload_qmatmul(&w_d, hidden, sh_ff, GGML_TYPE_Q8_0, &device).unwrap(),
        );
        weights.insert(
            "blk.0.ffn_gate_inp_shexp.weight".to_string(),
            upload_qmatmul(&w_gi_bytes, 1, hidden, GGML_TYPE_F32, &device).unwrap(),
        );

        let bank = GpuWeightBank {
            device,
            weights,
            total_bytes: w_g.len() + w_u.len() + w_d.len() + w_gi_bytes.len(),
        };

        let x0: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.029).cos()).collect();
        let x1: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.043).sin()).collect();

        // Check matvec_batch / matvec2_batch on [gate, up]
        let mut cg0 = vec![0.0_f32; sh_ff];
        let mut cu0 = vec![0.0_f32; sh_ff];
        let mut cg1 = vec![0.0_f32; sh_ff];
        let mut cu1 = vec![0.0_f32; sh_ff];
        matvec_quantized(GGML_TYPE_Q8_0, &w_g, sh_ff, hidden, &x0, &mut cg0).unwrap();
        matvec_quantized(GGML_TYPE_Q8_0, &w_u, sh_ff, hidden, &x0, &mut cu0).unwrap();
        matvec_quantized(GGML_TYPE_Q8_0, &w_g, sh_ff, hidden, &x1, &mut cg1).unwrap();
        matvec_quantized(GGML_TYPE_Q8_0, &w_u, sh_ff, hidden, &x1, &mut cu1).unwrap();

        let mut bg0 = vec![0.0_f32; sh_ff];
        let mut bu0 = vec![0.0_f32; sh_ff];
        assert!(bank
            .matvec_batch(
                &["blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight"],
                &x0,
                &mut [&mut bg0, &mut bu0],
            )
            .unwrap());
        for (a, b) in cg0.iter().zip(bg0.iter()) {
            assert!((a - b).abs() < 0.05);
        }
        for (a, b) in cu0.iter().zip(bu0.iter()) {
            assert!((a - b).abs() < 0.05);
        }

        let mut b2g0 = vec![0.0_f32; sh_ff];
        let mut b2u0 = vec![0.0_f32; sh_ff];
        let mut b2g1 = vec![0.0_f32; sh_ff];
        let mut b2u1 = vec![0.0_f32; sh_ff];
        assert!(bank
            .matvec2_batch(
                &["blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight"],
                &x0,
                &x1,
                &mut [&mut b2g0, &mut b2u0],
                &mut [&mut b2g1, &mut b2u1],
            )
            .unwrap());
        for (a, b) in cg1.iter().zip(b2g1.iter()) {
            assert!((a - b).abs() < 0.05);
        }
        for (a, b) in cu1.iter().zip(b2u1.iter()) {
            assert!((a - b).abs() < 0.05);
        }

        // Check fused shared expert 1-tok & 2-tok vs CPU reference
        let cpu_shared = |x: &[f32], g: &[f32], u: &[f32]| -> Vec<f32> {
            let mut hid = vec![0.0_f32; sh_ff];
            for i in 0..sh_ff {
                let s = g[i] / (1.0 + (-g[i]).exp());
                hid[i] = s * u[i];
            }
            let mut down = vec![0.0_f32; hidden];
            matvec_quantized(GGML_TYPE_Q8_0, &w_d, hidden, sh_ff, &hid, &mut down).unwrap();
            let dot: f32 = x.iter().zip(w_gi_f.iter()).map(|(a, b)| a * b).sum();
            let gate = 1.0 / (1.0 + (-dot).exp());
            down.into_iter().map(|v| v * gate).collect()
        };
        let cs0 = cpu_shared(&x0, &cg0, &cu0);
        let cs1 = cpu_shared(&x1, &cg1, &cu1);

        // Verify F32 1D gate_inp QMatMul matches CPU dot product closely (< 1e-4)
        let mut bg_inp = [0.0_f32; 1];
        assert!(bank
            .matvec("blk.0.ffn_gate_inp_shexp.weight", &x0, &mut bg_inp)
            .unwrap());
        let cpu_dot: f32 = x0.iter().zip(w_gi_f.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (bg_inp[0] - cpu_dot).abs() < 1e-3,
            "gate_inp gpu {} vs cpu {}",
            bg_inp[0],
            cpu_dot
        );

        let gs0 = bank.forward_shared_expert_gpu(0, &x0).unwrap().unwrap();
        let (gp0, gp1) = bank
            .forward_shared_expert_gpu_pair(0, &x0, &x1)
            .unwrap()
            .unwrap();
        for (a, b) in cs0.iter().zip(gs0.iter()) {
            assert!((a - b).abs() < 0.25, "shared1 {} vs {}", a, b);
        }
        for (a, b) in cs0.iter().zip(gp0.iter()) {
            assert!((a - b).abs() < 0.25, "shared2_0 {} vs {}", a, b);
        }
        for (a, b) in cs1.iter().zip(gp1.iter()) {
            assert!((a - b).abs() < 0.25, "shared2_1 {} vs {}", a, b);
        }
    }
}
