//! Tier 2 warm resident-RAM expert cache (`WarmRamExpertCache`).
//!
//! Stores raw quantized expert bytes (`IQ3_XXS`/`IQ3_S`, ~1.19 MiB/expert) on the
//! heap for the next hottest experts *after* skipping the top-`skip_top` experts
//! resident in Tier 1 VRAM, guaranteeing 100% disjoint Tier 1 / Tier 2 sets with
//! zero OS SSD page faults on Tier 2 hits.

use crate::gguf_mmap::SplitGgufMmap;
use crate::EngineError;
use qwen4_core::predictor::ExpertTransitionPredictor;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Raw quantized weights of a single routed MoE expert kept resident in RAM.
#[derive(Debug, Clone)]
pub struct WarmRamExpert {
    pub gate_ty: u32,
    pub gate: Vec<u8>,
    pub up_ty: u32,
    pub up: Vec<u8>,
    pub down_ty: u32,
    pub down: Vec<u8>,
}

impl WarmRamExpert {
    /// Copy raw packed slices for expert `expert_id` at `layer` from mmap.
    pub fn from_mmap(
        mmap: &SplitGgufMmap,
        layer: usize,
        expert_id: u32,
    ) -> Result<Self, EngineError> {
        let gate_name = format!("blk.{}.ffn_gate_exps.weight", layer);
        let up_name = format!("blk.{}.ffn_up_exps.weight", layer);
        let down_name = format!("blk.{}.ffn_down_exps.weight", layer);

        let gate_ty = mmap.get_tensor(&gate_name)?.info.ggml_type;
        let up_ty = mmap.get_tensor(&up_name)?.info.ggml_type;
        let down_ty = mmap.get_tensor(&down_name)?.info.ggml_type;

        let e = expert_id as usize;
        let gate = mmap.expert_bytes(&gate_name, e)?.to_vec();
        let up = mmap.expert_bytes(&up_name, e)?.to_vec();
        let down = mmap.expert_bytes(&down_name, e)?.to_vec();

        Ok(Self {
            gate_ty,
            gate,
            up_ty,
            up,
            down_ty,
            down,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }
}

/// Lock-free Tier 2 resident-RAM cache of raw quantized MoE experts.
pub struct WarmRamExpertCache {
    layers: Vec<HashMap<u32, WarmRamExpert>>,
    pub total_slots: usize,
    pub total_ram_bytes: usize,
    pub skipped_top: usize,
    ram_hits: AtomicU64,
    cold_mmap_misses: AtomicU64,
}

impl WarmRamExpertCache {
    /// Preload up to `ram_slots_per_layer` raw quantized experts per layer from
    /// `predictor.top_marginal_experts(layer, skip_top + ram_slots_per_layer)`,
    /// skipping the first `skip_top` experts that already live in Tier 1 VRAM.
    pub fn preload_from_predictor(
        mmap: &SplitGgufMmap,
        predictor: &ExpertTransitionPredictor,
        num_layers: usize,
        skip_top: usize,
        ram_slots_per_layer: usize,
    ) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let mut targets: Vec<(usize, u32)> = Vec::with_capacity(num_layers * ram_slots_per_layer);
        for layer in 0..num_layers {
            let top = predictor.top_marginal_experts(layer, skip_top + ram_slots_per_layer);
            for exp_id in top.into_iter().skip(skip_top).take(ram_slots_per_layer) {
                targets.push((layer, exp_id));
            }
        }

        let loaded: Vec<(usize, u32, WarmRamExpert)> = targets
            .into_par_iter()
            .map(|(layer, exp_id)| {
                let exp = WarmRamExpert::from_mmap(mmap, layer, exp_id)?;
                Ok((layer, exp_id, exp))
            })
            .collect::<Result<Vec<_>, EngineError>>()?;

        let mut layers: Vec<HashMap<u32, WarmRamExpert>> = (0..num_layers)
            .map(|_| HashMap::with_capacity(ram_slots_per_layer))
            .collect();
        let mut total_slots = 0usize;
        let mut total_ram_bytes = 0usize;

        for (layer, exp_id, exp) in loaded {
            total_ram_bytes += exp.byte_len();
            total_slots += 1;
            layers[layer].insert(exp_id, exp);
        }

        println!(
            "Warm RAM expert cache: preloaded {} experts ({:.2} MiB RAM, {} slots/layer, skipped top {}) in {:.2}s",
            total_slots,
            (total_ram_bytes as f64) / (1024.0 * 1024.0),
            ram_slots_per_layer,
            skip_top,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            layers,
            total_slots,
            total_ram_bytes,
            skipped_top: skip_top,
            ram_hits: AtomicU64::new(0),
            cold_mmap_misses: AtomicU64::new(0),
        })
    }

    /// Look up `(layer, expert_id)` without mutating counters.
    pub fn get(&self, layer: usize, expert_id: u32) -> Option<&WarmRamExpert> {
        self.layers.get(layer).and_then(|m| m.get(&expert_id))
    }

    /// Look up `(layer, expert_id)` and atomically attribute `uses` token-expert
    /// lookups to `ram_hits` or `cold_mmap_misses`.
    pub fn lookup_counted(
        &self,
        layer: usize,
        expert_id: u32,
        uses: u64,
    ) -> Option<&WarmRamExpert> {
        match self.get(layer, expert_id) {
            Some(exp) => {
                self.ram_hits.fetch_add(uses, Ordering::Relaxed);
                Some(exp)
            }
            None => {
                self.cold_mmap_misses.fetch_add(uses, Ordering::Relaxed);
                None
            }
        }
    }

    /// Returns `(total_slots, ram_hits, cold_mmap_misses, total_ram_bytes)`.
    pub fn stats(&self) -> (usize, u64, u64, usize) {
        (
            self.total_slots,
            self.ram_hits.load(Ordering::Relaxed),
            self.cold_mmap_misses.load(Ordering::Relaxed),
            self.total_ram_bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::GGML_TYPE_Q8_0;
    use crate::model::{run_cpu_experts_pair_parallel, run_cpu_experts_parallel};
    use crate::prefetch::quantize_f32_to_q8_0;
    use std::collections::HashSet;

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
            gate_f32.push(((i as f32) * 0.017).sin() * 0.25);
            up_f32.push(((i as f32) * 0.023).cos() * 0.25);
        }
        for i in 0..(expert_count * hidden * moe_inter) {
            down_f32.push(((i as f32) * 0.011).sin() * 0.25);
        }
        let gate_q8 = quantize_f32_to_q8_0(&gate_f32);
        let up_q8 = quantize_f32_to_q8_0(&up_f32);
        let down_q8 = quantize_f32_to_q8_0(&down_f32);

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3);
        write_u64(&mut buf, 3);
        write_u64(&mut buf, 0);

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
    fn warm_ram_cache_skips_top_and_matches_mmap_bit_for_bit() {
        let hidden = 64usize;
        let moe_inter = 32usize;
        let expert_count = 6usize;

        let dir = std::env::temp_dir().join(format!("qwen4_ram_cache_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("moe.gguf");
        build_synthetic_moe_gguf(&path, hidden, moe_inter, expert_count);
        let mmap = SplitGgufMmap::open(&path).unwrap();

        // Layer 0 ranking: 4 (count 5), 1 (count 4), 3 (count 3), 0 (count 2), 5 (count 1)
        let mut pred = ExpertTransitionPredictor::new(1, expert_count);
        for _ in 0..5 {
            pred.observe(0, &[4], &[0]);
        }
        for _ in 0..4 {
            pred.observe(0, &[1], &[0]);
        }
        for _ in 0..3 {
            pred.observe(0, &[3], &[0]);
        }
        for _ in 0..2 {
            pred.observe(0, &[0], &[0]);
        }
        pred.observe(0, &[5], &[0]);

        let skip_top = 2usize;
        let ram_slots = 2usize;
        let tier1: HashSet<u32> = pred
            .top_marginal_experts(0, skip_top)
            .into_iter()
            .collect();
        assert_eq!(tier1, HashSet::from([4u32, 1u32]));

        let cache =
            WarmRamExpertCache::preload_from_predictor(&mmap, &pred, 1, skip_top, ram_slots)
                .unwrap();
        assert_eq!(cache.total_slots, 2);
        // Must contain [3, 0] and be 100% disjoint from Tier 1 [4, 1] and cold [2, 5].
        assert!(cache.get(0, 3).is_some());
        assert!(cache.get(0, 0).is_some());
        for &t1 in &tier1 {
            assert!(cache.get(0, t1).is_none());
        }
        assert!(cache.get(0, 2).is_none());
        assert!(cache.get(0, 5).is_none());

        // Bit-for-bit equivalence: 1-token MoE with warm RAM cache vs cold mmap.
        let x0: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let x1: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.059).cos() * 0.5)
            .collect();
        let routed0 = vec![(0usize, 0.5_f32), (3usize, 0.3_f32), (5usize, 0.2_f32)];

        let mut mmap_out = vec![0.0_f32; hidden];
        run_cpu_experts_parallel(
            &mmap,
            0,
            hidden,
            moe_inter,
            expert_count,
            &x0,
            &routed0,
            &mut mmap_out,
            None,
        )
        .unwrap();

        let mut ram_out = vec![0.0_f32; hidden];
        run_cpu_experts_parallel(
            &mmap,
            0,
            hidden,
            moe_inter,
            expert_count,
            &x0,
            &routed0,
            &mut ram_out,
            Some(&cache),
        )
        .unwrap();
        assert_eq!(ram_out, mmap_out);

        // Bit-for-bit equivalence: 2-token batched MoE (expert 3 shared -> 2 hits, 0 -> 1 hit, 5 -> 1 miss, 2 -> 1 miss).
        let jobs = vec![
            (0usize, Some(0.4_f32), None),
            (3usize, Some(0.3_f32), Some(0.6_f32)),
            (5usize, Some(0.3_f32), None),
            (2usize, None, Some(0.4_f32)),
        ];
        let mut mmap0 = vec![0.0_f32; hidden];
        let mut mmap1 = vec![0.0_f32; hidden];
        run_cpu_experts_pair_parallel(
            &mmap,
            0,
            hidden,
            moe_inter,
            expert_count,
            &x0,
            &x1,
            &jobs,
            &mut mmap0,
            &mut mmap1,
            None,
        )
        .unwrap();

        let mut ram0 = vec![0.0_f32; hidden];
        let mut ram1 = vec![0.0_f32; hidden];
        run_cpu_experts_pair_parallel(
            &mmap,
            0,
            hidden,
            moe_inter,
            expert_count,
            &x0,
            &x1,
            &jobs,
            &mut ram0,
            &mut ram1,
            Some(&cache),
        )
        .unwrap();
        assert_eq!(ram0, mmap0);
        assert_eq!(ram1, mmap1);

        let (slots, ram_hits, cold_misses, bytes) = cache.stats();
        assert_eq!(slots, 2);
        assert!(bytes > 0);
        // 1-tok: 0(hit), 3(hit), 5(miss) => +2 hits, +1 miss
        // 2-tok: 0(1 hit), 3(2 hits), 5(1 miss), 2(1 miss) => +3 hits, +2 misses
        assert_eq!(ram_hits, 5);
        assert_eq!(cold_misses, 3);

        drop(cache);
        drop(mmap);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
