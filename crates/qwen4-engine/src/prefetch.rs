//! Background prefetch thread and hot-expert Q8_0 LRU cache for MoE layers.
//!
//! Keeps hot routed experts in compact `Q8_0` format (~3.34 MB per expert,
//! 3.2–4.2 GB across 40 layers x 24–32 slots) so cache hits execute directly via
//! the AVX2+FMA `Q8_0` dot product without `IQ3_XXS`/`IQ3_S` unpacking.

use crate::dequant::{dequantize_row, GGML_TYPE_Q8_0};
use crate::gguf_mmap::SplitGgufMmap;
use crate::EngineError;
use half::f16;
use qwen4_core::cache::{trim_queue, CacheStats, ExpertCache, PrefetchQueue};
use qwen4_core::predictor::ExpertTransitionPredictor;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

const QK8_0: usize = 32;

/// Pack an `f32` slice (length divisible by 32) into ggml `Q8_0` blocks
/// (`2`-byte `f16` scale + `32` `i8` quants = `34` bytes per 32 elements).
pub fn quantize_f32_to_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(
        src.len() % QK8_0,
        0,
        "quantize_f32_to_q8_0 requires length divisible by 32"
    );
    let nb = src.len() / QK8_0;
    let mut out = Vec::with_capacity(nb * 34);
    for blk in src.chunks_exact(QK8_0) {
        let mut amax = 0.0_f32;
        for &v in blk {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for &v in blk {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Pack an `f32` slice (length divisible by 32) into ggml `BlockQ4_0` layout
/// (`2`-byte `f16` scale + `16` nibble-packed bytes = `18` bytes per 32 elements),
/// matching `candle-core`'s `BlockQ4_0::from_float` bit-for-bit.
pub fn quantize_f32_to_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(
        src.len() % QK8_0,
        0,
        "quantize_f32_to_q4_0 requires length divisible by 32"
    );
    let nb = src.len() / QK8_0;
    let mut out = Vec::with_capacity(nb * 18);
    for blk in src.chunks_exact(QK8_0) {
        let mut max = 0.0_f32;
        let mut amax = 0.0_f32;
        for &v in blk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let x0 = blk[j] * id;
            let x1 = blk[16 + j] * id;
            let xi0 = u8::min(15, (x0 + 8.5) as u8);
            let xi1 = u8::min(15, (x1 + 8.5) as u8);
            out.push(xi0 | (xi1 << 4));
        }
    }
    out
}

/// One routed expert's `gate`, `up`, and `down` projections stored in `Q8_0`.
#[derive(Debug, Clone)]
pub struct CachedExpert {
    pub gate_q8: Vec<u8>,
    pub up_q8: Vec<u8>,
    pub down_q8: Vec<u8>,
}

impl CachedExpert {
    /// Dequantize expert `expert_id` at `layer` from `mmap` and repack into `Q8_0`.
    pub fn from_mmap(
        mmap: &SplitGgufMmap,
        layer: usize,
        expert_id: u32,
        hidden: usize,
        moe_inter: usize,
    ) -> Result<Self, EngineError> {
        let gate_name = format!("blk.{}.ffn_gate_exps.weight", layer);
        let up_name = format!("blk.{}.ffn_up_exps.weight", layer);
        let down_name = format!("blk.{}.ffn_down_exps.weight", layer);

        let gate_ty = mmap.get_tensor(&gate_name)?.info.ggml_type;
        let up_ty = mmap.get_tensor(&up_name)?.info.ggml_type;
        let down_ty = mmap.get_tensor(&down_name)?.info.ggml_type;

        let e = expert_id as usize;
        let gate_bytes = mmap.expert_bytes(&gate_name, e)?;
        let up_bytes = mmap.expert_bytes(&up_name, e)?;
        let down_bytes = mmap.expert_bytes(&down_name, e)?;

        let mut scratch = vec![0.0_f32; hidden * moe_inter];

        dequantize_row(gate_ty, gate_bytes, &mut scratch)?;
        let gate_q8 = if gate_ty == GGML_TYPE_Q8_0 {
            gate_bytes.to_vec()
        } else {
            quantize_f32_to_q8_0(&scratch)
        };

        dequantize_row(up_ty, up_bytes, &mut scratch)?;
        let up_q8 = if up_ty == GGML_TYPE_Q8_0 {
            up_bytes.to_vec()
        } else {
            quantize_f32_to_q8_0(&scratch)
        };

        dequantize_row(down_ty, down_bytes, &mut scratch)?;
        let down_q8 = if down_ty == GGML_TYPE_Q8_0 {
            down_bytes.to_vec()
        } else {
            quantize_f32_to_q8_0(&scratch)
        };

        Ok(Self {
            gate_q8,
            up_q8,
            down_q8,
        })
    }
}

struct LayerExpertCache {
    slots: usize,
    lru: ExpertCache,
    map: HashMap<u32, Arc<CachedExpert>>,
}

impl LayerExpertCache {
    fn new(slots: usize) -> Self {
        Self {
            slots,
            lru: ExpertCache::new(slots),
            map: HashMap::with_capacity(slots),
        }
    }

    fn insert(&mut self, expert_id: u32, expert: Arc<CachedExpert>) {
        if self.slots == 0 {
            return;
        }
        if let Some(evicted) = self.lru.insert_evicting(expert_id) {
            self.map.remove(&evicted);
        }
        self.map.insert(expert_id, expert);
    }
}

struct PrefetchState {
    queue: PrefetchQueue,
    shutdown: bool,
}

/// Manages per-layer hot-expert `Q8_0` LRU caches and an asynchronous
/// 1-layer-ahead prefetch worker thread driven by `ExpertTransitionPredictor`.
pub struct ExpertCacheManager {
    mmap: Arc<SplitGgufMmap>,
    predictor: Option<Arc<ExpertTransitionPredictor>>,
    layers: Arc<Vec<Mutex<LayerExpertCache>>>,
    num_layers: usize,
    hidden: usize,
    moe_inter: usize,
    prefetch_k: usize,
    prefetched_count: Arc<AtomicU64>,
    queue_state: Arc<(Mutex<PrefetchState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl ExpertCacheManager {
    pub fn new(
        mmap: Arc<SplitGgufMmap>,
        predictor: Option<Arc<ExpertTransitionPredictor>>,
        num_layers: usize,
        hidden: usize,
        moe_inter: usize,
        slots_per_layer: usize,
        prefetch_k: usize,
    ) -> Self {
        let layers: Arc<Vec<Mutex<LayerExpertCache>>> = Arc::new(
            (0..num_layers)
                .map(|_| Mutex::new(LayerExpertCache::new(slots_per_layer)))
                .collect(),
        );
        let prefetched_count = Arc::new(AtomicU64::new(0));
        let queue_state = Arc::new((
            Mutex::new(PrefetchState {
                queue: PrefetchQueue::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let worker = if slots_per_layer > 0 && prefetch_k > 0 && predictor.is_some() {
            let w_mmap = Arc::clone(&mmap);
            let w_layers = Arc::clone(&layers);
            let w_state = Arc::clone(&queue_state);
            let w_count = Arc::clone(&prefetched_count);
            Some(thread::spawn(move || {
                Self::worker_loop(w_mmap, w_layers, w_state, w_count, hidden, moe_inter);
            }))
        } else {
            None
        };

        Self {
            mmap,
            predictor,
            layers,
            num_layers,
            hidden,
            moe_inter,
            prefetch_k,
            prefetched_count,
            queue_state,
            worker,
        }
    }

    fn worker_loop(
        mmap: Arc<SplitGgufMmap>,
        layers: Arc<Vec<Mutex<LayerExpertCache>>>,
        queue_state: Arc<(Mutex<PrefetchState>, Condvar)>,
        prefetched_count: Arc<AtomicU64>,
        hidden: usize,
        moe_inter: usize,
    ) {
        let (lock, cvar) = &*queue_state;
        loop {
            let task = {
                let mut guard = lock.lock().expect("prefetch queue lock poisoned");
                while !guard.shutdown && guard.queue.is_empty() {
                    guard = cvar.wait(guard).expect("prefetch condvar wait poisoned");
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
                let guard = layers[layer].lock().expect("layer cache lock poisoned");
                if guard.lru.is_cached(expert_id) {
                    continue;
                }
            }
            let Ok(expert) = CachedExpert::from_mmap(&mmap, layer, expert_id, hidden, moe_inter)
            else {
                continue;
            };
            let arc_expert = Arc::new(expert);
            let mut guard = layers[layer].lock().expect("layer cache lock poisoned");
            if !guard.lru.is_cached(expert_id) {
                guard.insert(expert_id, arc_expert);
                prefetched_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Predict top-`prefetch_k` experts for `current_layer + 1` from
    /// `chosen_experts` and enqueue any uncached ones for the prefetch thread.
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

        let to_queue: Vec<u32> = {
            let guard = self.layers[next_layer]
                .lock()
                .expect("layer cache lock poisoned");
            preds
                .into_iter()
                .map(|(id, _)| id)
                .filter(|&id| !guard.lru.is_cached(id))
                .collect()
        };
        if to_queue.is_empty() {
            return;
        }

        let (lock, cvar) = &*self.queue_state;
        let mut guard = lock.lock().expect("prefetch queue lock poisoned");
        if guard.shutdown {
            return;
        }
        for exp_id in to_queue {
            guard.queue.push(next_layer, exp_id);
        }
        trim_queue(&mut guard.queue, self.prefetch_k * 2);
        cvar.notify_one();
    }

    /// Fetch `(layer, expert_id)` from the hot LRU cache, or load/repack from
    /// mmap on miss (inserting into the LRU cache).
    pub fn get_or_load(
        &self,
        layer: usize,
        expert_id: u32,
    ) -> Result<Arc<CachedExpert>, EngineError> {
        {
            let mut guard = self.layers[layer]
                .lock()
                .expect("layer cache lock poisoned");
            if guard.lru.contains(expert_id) {
                if let Some(cached) = guard.map.get(&expert_id) {
                    return Ok(Arc::clone(cached));
                }
            }
        }

        let loaded = Arc::new(CachedExpert::from_mmap(
            &self.mmap,
            layer,
            expert_id,
            self.hidden,
            self.moe_inter,
        )?);
        let mut guard = self.layers[layer]
            .lock()
            .expect("layer cache lock poisoned");
        if guard.slots > 0 && !guard.map.contains_key(&expert_id) {
            guard.insert(expert_id, Arc::clone(&loaded));
        }
        Ok(loaded)
    }

    /// Aggregate `(CacheStats, prefetched_count)` across all layers.
    pub fn aggregate_stats(&self) -> (CacheStats, u64) {
        let mut total = CacheStats::default();
        for layer_lock in self.layers.iter() {
            let guard = layer_lock.lock().expect("layer cache lock poisoned");
            let s = CacheStats::from(&guard.lru);
            total.hits += s.hits;
            total.misses += s.misses;
            total.slots_used += s.slots_used;
        }
        let lookups = total.hits + total.misses;
        total.hit_rate = if lookups == 0 {
            0.0
        } else {
            total.hits as f64 / lookups as f64
        };
        (total, self.prefetched_count.load(Ordering::Relaxed))
    }
}

impl Drop for ExpertCacheManager {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.queue_state;
        {
            let mut guard = lock.lock().expect("prefetch queue lock poisoned");
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::{dot_row_quantized, GGML_TYPE_F32};
    use std::fs::File;
    use std::io::Write;
    use std::time::Duration;

    #[test]
    fn quantize_f32_to_q8_0_accuracy_and_dot() {
        let src: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.137).sin() * 0.95)
            .collect();
        let q8 = quantize_f32_to_q8_0(&src);
        assert_eq!(q8.len(), (128 / 32) * 34);

        let mut deq = vec![0.0_f32; 128];
        dequantize_row(GGML_TYPE_Q8_0, &q8, &mut deq).unwrap();
        let max_err = src
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 0.02, "max quantization error too high: {}", max_err);

        let x: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.05).cos()).collect();
        let dot_q8 = dot_row_quantized(GGML_TYPE_Q8_0, &q8, &x).unwrap();
        let dot_ref: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_q8 - dot_ref).abs() < 1e-3);
    }

    #[test]
    fn quantize_f32_to_q4_0_round_trips_through_candle() {
        use candle_core::quantized::{GgmlDType, QStorage, QTensor};
        use candle_core::Device;
        use std::borrow::Cow;

        let src: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.137).sin() * 0.95)
            .collect();
        let q4 = quantize_f32_to_q4_0(&src);
        assert_eq!(q4.len(), (128 / 32) * 18);

        let words = q4.len().div_ceil(4);
        let mut aligned = vec![0u32; words];
        unsafe {
            std::ptr::copy_nonoverlapping(q4.as_ptr(), aligned.as_mut_ptr() as *mut u8, q4.len());
        }
        let aligned_bytes =
            unsafe { std::slice::from_raw_parts(aligned.as_ptr() as *const u8, q4.len()) };
        let storage = QStorage::from_data(Cow::Borrowed(aligned_bytes), &Device::Cpu, GgmlDType::Q4_0)
            .unwrap();
        let qt = QTensor::new(storage, (1, 128)).unwrap();
        let deq = qt.dequantize(&Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(deq.len(), 128);
        let max_err = src
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 0.16, "max Q4_0 quantization error too high: {}", max_err);
    }

    #[test]
    fn layer_cache_lru_eviction_keeps_map_bounded() {
        let mut cache = LayerExpertCache::new(2);
        let dummy = || {
            Arc::new(CachedExpert {
                gate_q8: vec![1],
                up_q8: vec![2],
                down_q8: vec![3],
            })
        };
        cache.insert(10, dummy());
        cache.insert(20, dummy());
        assert!(cache.lru.contains(10)); // refresh 10 -> 20 is LRU
        cache.insert(30, dummy()); // evicts 20
        assert_eq!(cache.lru.len(), 2);
        assert_eq!(cache.map.len(), 2);
        assert!(cache.map.contains_key(&10));
        assert!(cache.map.contains_key(&30));
        assert!(!cache.map.contains_key(&20));
    }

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

    fn build_synthetic_moe_gguf(hidden: usize, moe_inter: usize, num_experts: usize) -> Vec<u8> {
        let tensors = [
            ("blk.1.ffn_gate_exps.weight", vec![hidden as u64, moe_inter as u64, num_experts as u64]),
            ("blk.1.ffn_up_exps.weight", vec![hidden as u64, moe_inter as u64, num_experts as u64]),
            ("blk.1.ffn_down_exps.weight", vec![moe_inter as u64, hidden as u64, num_experts as u64]),
        ];
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3);
        write_u64(&mut buf, tensors.len() as u64);
        write_u64(&mut buf, 0);

        let per_exp_bytes = hidden * moe_inter * 4;
        let per_tensor_bytes = num_experts * per_exp_bytes;
        for (idx, (name, dims)) in tensors.iter().enumerate() {
            write_str(&mut buf, name);
            write_u32(&mut buf, dims.len() as u32);
            for &d in dims {
                write_u64(&mut buf, d);
            }
            write_u32(&mut buf, GGML_TYPE_F32);
            write_u64(&mut buf, (idx * per_tensor_bytes) as u64);
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for t_idx in 0..tensors.len() {
            for e in 0..num_experts {
                for i in 0..(hidden * moe_inter) {
                    let val = ((t_idx + 1) as f32) * 0.01 * ((e + 1) as f32) + (i as f32) * 1e-4;
                    buf.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        buf
    }

    #[test]
    fn prefetch_thread_warms_next_layer_asynchronously() {
        let hidden = 32;
        let moe_inter = 32;
        let num_experts = 4;
        let gguf_bytes = build_synthetic_moe_gguf(hidden, moe_inter, num_experts);

        let dir = std::env::temp_dir().join(format!("qwen4_prefetch_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("moe-test.gguf");
        File::create(&path).unwrap().write_all(&gguf_bytes).unwrap();

        let mmap = Arc::new(SplitGgufMmap::open(&path).unwrap());
        let mut pred = ExpertTransitionPredictor::new(2, num_experts);
        for _ in 0..5 {
            pred.observe(0, &[1], &[3]);
        }

        let mgr = ExpertCacheManager::new(
            Arc::clone(&mmap),
            Some(Arc::new(pred)),
            2,
            hidden,
            moe_inter,
            4,
            1,
        );
        mgr.request_prefetch(0, &[1]);

        let mut warmed = false;
        for _ in 0..100 {
            let (_, prefetched) = mgr.aggregate_stats();
            if prefetched >= 1 {
                warmed = true;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(warmed, "background prefetch thread did not warm expert 3 in time");

        let _exp = mgr.get_or_load(1, 3).unwrap();
        let (stats, prefetched) = mgr.aggregate_stats();
        assert_eq!(prefetched, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 0);

        drop(mgr);
        drop(mmap);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
