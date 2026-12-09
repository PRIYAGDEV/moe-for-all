//! Hot-expert cache: which experts stay on the GPU, and what to prefetch.
//!
//! Per decode token the router picks 8 of 256 experts per layer, so most
//! experts are cold. The cache keeps the hot set on the 6GB GPU; misses
//! stream in from RAM. [`PrefetchQueue`] carries the predictor's guesses
//! (layer, expert) to the loader thread, deduplicated so the same expert
//! is never queued twice.

use std::collections::{HashMap, HashSet, VecDeque};

/// LRU cache of expert ids, bounded by slot count. A "slot" is one whole
/// expert (all of its gate/up/down weights for one layer).
pub struct ExpertCache {
    capacity_slots: usize,
    /// Least-recently-used first, most-recently-used last.
    order: VecDeque<u32>,
    present: HashSet<u32>,
    pub hits: u64,
    pub misses: u64,
}

impl ExpertCache {
    pub fn new(capacity_slots: usize) -> Self {
        Self {
            capacity_slots,
            order: VecDeque::new(),
            present: HashSet::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// True if `expert` is currently cached without updating LRU order or stats.
    pub fn is_cached(&self, expert: u32) -> bool {
        self.present.contains(&expert)
    }

    /// True if the expert is cached. Hits move it to most-recently-used.
    pub fn contains(&mut self, expert: u32) -> bool {
        if self.present.contains(&expert) {
            self.hits += 1;
            if let Some(pos) = self.order.iter().position(|&e| e == expert) {
                self.order.remove(pos);
            }
            self.order.push_back(expert);
            true
        } else {
            self.misses += 1;
            false
        }
    }

    /// Insert an expert, evicting the least-recently-used one when full.
    /// Inserting an already-present expert just refreshes it.
    pub fn insert(&mut self, expert: u32) {
        let _ = self.insert_evicting(expert);
    }

    /// Insert an expert and return the evicted expert ID (if any) when full.
    pub fn insert_evicting(&mut self, expert: u32) -> Option<u32> {
        if self.present.contains(&expert) {
            self.contains(expert);
            return None;
        }
        if self.capacity_slots == 0 {
            return None;
        }
        let evicted = if self.order.len() >= self.capacity_slots {
            if let Some(ev) = self.order.pop_front() {
                self.present.remove(&ev);
                Some(ev)
            } else {
                None
            }
        } else {
            None
        };
        self.order.push_back(expert);
        self.present.insert(expert);
        evicted
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Fraction of lookups that hit, 0.0 when nothing was looked up.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Per-slot residency metadata for [`AdaptiveExpertCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentMeta {
    pub looks: u8,
    pub last_step: u64,
}

/// Basalt-inspired frequency-decayed admission & look-capped victim expert cache.
///
/// Cold 1-shot misses do not evict hot resident experts; a cold expert must be
/// seen `promote_uses` times within `promote_window` steps before displacing
/// the resident victim with the lowest `(looks, last_step)`.
pub struct AdaptiveExpertCache {
    capacity_slots: usize,
    look_cap: u8,
    half_life: u64,
    promote_window: u64,
    promote_uses: u32,
    step: u64,
    resident: HashMap<u32, ResidentMeta>,
    cold_uses: HashMap<u32, (u32, u64)>,
    pub hits: u64,
    pub misses: u64,
}

impl AdaptiveExpertCache {
    pub fn new(capacity_slots: usize) -> Self {
        Self::with_params(capacity_slots, 128, 64, 3)
    }

    pub fn with_params(
        capacity_slots: usize,
        half_life: u64,
        promote_window: u64,
        promote_uses: u32,
    ) -> Self {
        Self {
            capacity_slots,
            look_cap: 15,
            half_life,
            promote_window,
            promote_uses: promote_uses.max(1),
            step: 0,
            resident: HashMap::with_capacity(capacity_slots),
            cold_uses: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn is_cached(&self, expert: u32) -> bool {
        self.resident.contains_key(&expert)
    }

    pub fn len(&self) -> usize {
        self.resident.len()
    }

    pub fn is_empty(&self) -> bool {
        self.resident.is_empty()
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    /// Record an access to `expert`. Returns `true` on resident hit, `false` on miss.
    pub fn access(&mut self, expert: u32) -> bool {
        self.step += 1;
        if self.capacity_slots == 0 {
            self.misses += 1;
            return false;
        }

        if self.half_life > 0 && self.step % self.half_life == 0 {
            for meta in self.resident.values_mut() {
                meta.looks /= 2;
            }
            self.cold_uses.retain(|_, (uses, _)| {
                *uses /= 2;
                *uses > 0
            });
        }

        if let Some(meta) = self.resident.get_mut(&expert) {
            self.hits += 1;
            meta.looks = (meta.looks + 1).min(self.look_cap);
            meta.last_step = self.step;
            return true;
        }

        self.misses += 1;
        if self.resident.len() < self.capacity_slots {
            self.cold_uses.remove(&expert);
            self.resident.insert(
                expert,
                ResidentMeta {
                    looks: 1,
                    last_step: self.step,
                },
            );
            return false;
        }

        let uses = {
            let entry = self.cold_uses.entry(expert).or_insert((0, self.step));
            if self.step.saturating_sub(entry.1) > self.promote_window {
                entry.0 = 1;
            } else {
                entry.0 = entry.0.saturating_add(1);
            }
            entry.1 = self.step;
            entry.0
        };

        if uses >= self.promote_uses {
            if let Some((&victim, _)) = self
                .resident
                .iter()
                .min_by_key(|(&id, m)| (m.looks, m.last_step, id))
            {
                self.resident.remove(&victim);
            }
            self.cold_uses.remove(&expert);
            self.resident.insert(
                expert,
                ResidentMeta {
                    looks: 1,
                    last_step: self.step,
                },
            );
        }

        false
    }
}

/// Deduplicated queue of (layer, expert) pairs the predictor wants loaded
/// before the compute thread reaches that layer.
pub struct PrefetchQueue {
    queue: VecDeque<(usize, u32)>,
    queued: HashSet<(usize, u32)>,
}

impl PrefetchQueue {
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            queued: HashSet::new(),
        }
    }

    /// Queue one prefetch. Returns false when it was already queued.
    pub fn push(&mut self, layer: usize, expert: u32) -> bool {
        if self.queued.contains(&(layer, expert)) {
            return false;
        }
        self.queued.insert((layer, expert));
        self.queue.push_back((layer, expert));
        true
    }

    pub fn pop(&mut self) -> Option<(usize, u32)> {
        let item = self.queue.pop_front()?;
        self.queued.remove(&item);
        Some(item)
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// Snapshot of what the cache knows, for logging/telemetry.
#[derive(Debug, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
    pub slots_used: usize,
}

impl From<&ExpertCache> for CacheStats {
    fn from(c: &ExpertCache) -> Self {
        Self {
            hits: c.hits,
            misses: c.misses,
            hit_rate: c.hit_rate(),
            slots_used: c.len(),
        }
    }
}

/// Keep the prefetch queue bounded: never queue more than `max_pending`
/// pairs ahead of the compute thread.
pub fn trim_queue(queue: &mut PrefetchQueue, max_pending: usize) {
    while queue.len() > max_pending {
        queue.pop();
    }
}

// Re-exported for the predictor's benefit: a layer's chosen expert set.
pub type ExpertSet = Vec<u32>;

/// Canonical form of an expert set: sorted, deduplicated.
pub fn canonical_set(experts: &[u32]) -> ExpertSet {
    let mut set: ExpertSet = experts.to_vec();
    set.sort_unstable();
    set.dedup();
    set
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_least_recent() {
        let mut cache = ExpertCache::new(2);
        cache.insert(1);
        cache.insert(2);
        assert!(cache.contains(1)); // refresh 1, so 2 is now LRU
        cache.insert(3); // evicts 2
        assert!(cache.contains(1));
        assert!(cache.contains(3));
        assert!(!cache.contains(2));
    }

    #[test]
    fn hit_rate_math() {
        let mut cache = ExpertCache::new(4);
        cache.insert(10);
        assert!(cache.contains(10)); // hit
        assert!(!cache.contains(11)); // miss
        assert!(!cache.contains(12)); // miss
        assert!((cache.hit_rate() - 1.0 / 3.0).abs() < 1e-9);
        let stats = CacheStats::from(&cache);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 2);
    }

    #[test]
    fn prefetch_queue_dedups() {
        let mut q = PrefetchQueue::new();
        assert!(q.push(5, 42));
        assert!(!q.push(5, 42)); // same layer+expert: duplicate
        assert!(q.push(6, 42)); // different layer: fine
        assert_eq!(q.len(), 2);
        assert_eq!(q.pop(), Some((5, 42)));
        assert!(q.push(5, 42)); // popped, so it can be queued again
    }

    #[test]
    fn canonical_set_sorts_and_dedups() {
        assert_eq!(canonical_set(&[7, 3, 7, 1]), vec![1, 3, 7]);
    }

    #[test]
    fn zero_capacity_never_stores() {
        let mut cache = ExpertCache::new(0);
        cache.insert(1);
        assert!(cache.is_empty());
        assert!(!cache.contains(1));
    }

    #[test]
    fn adaptive_cache_blocks_one_shot_misses_and_promotes_warm_experts() {
        let mut cache = AdaptiveExpertCache::new(2);
        // Fill 2 slots with hot experts 1 and 2, building their `looks`
        assert!(!cache.access(1));
        assert!(!cache.access(2));
        for _ in 0..5 {
            assert!(cache.access(1));
            assert!(cache.access(2));
        }

        // 1-shot cold misses must NOT evict hot experts 1 or 2
        for cold in 100..120 {
            assert!(!cache.access(cold));
            assert!(cache.is_cached(1));
            assert!(cache.is_cached(2));
            assert!(!cache.is_cached(cold));
        }

        // Repeated warm expert (3 hits within promote_window=64) SHOULD promote,
        // evicting whichever resident has the lowest (looks, last_step)
        assert!(!cache.access(200)); // use 1
        assert!(!cache.access(200)); // use 2
        assert!(!cache.access(200)); // use 3 -> promoted!
        assert!(cache.is_cached(200));
        assert_eq!(cache.len(), 2);
        // Expert 2 was accessed more recently than expert 1 at equal looks=6
        assert!(cache.is_cached(2));
        assert!(!cache.is_cached(1));
    }

    #[test]
    fn adaptive_cache_decays_looks_and_resets_stale_cold_uses() {
        let mut cache = AdaptiveExpertCache::with_params(1, 10, 4, 3);
        assert!(!cache.access(10)); // step 1: looks=1
        for _ in 0..14 {
            assert!(cache.access(10));
        }
        // At step 10, looks=9 halved to 4 then bumped to 5; steps 11..15 bump to 10.
        assert_eq!(cache.resident.get(&10).unwrap().looks, 10);

        // Cold expert 20 seen twice, then stale gap > promote_window=4
        assert!(!cache.access(20));
        assert!(!cache.access(20));
        for _ in 0..6 {
            assert!(cache.access(10));
        }
        // Next access to 20 resets cold_uses to 1 (does not promote)
        assert!(!cache.access(20));
        assert!(!cache.is_cached(20));
        assert!(cache.is_cached(10));
    }
}
