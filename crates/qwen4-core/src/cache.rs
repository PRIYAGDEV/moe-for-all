//! Hot-expert cache: which experts stay on the GPU, and what to prefetch.
//!
//! Per decode token the router picks 8 of 256 experts per layer, so most
//! experts are cold. The cache keeps the hot set on the 6GB GPU; misses
//! stream in from RAM. [`PrefetchQueue`] carries the predictor's guesses
//! (layer, expert) to the loader thread, deduplicated so the same expert
//! is never queued twice.

use std::collections::{HashSet, VecDeque};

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
}
