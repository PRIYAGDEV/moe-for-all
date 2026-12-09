//! 1-layer-ahead expert-set predictor.
//!
//! Idea: the experts layer L+1 needs depend on the experts layer L used.
//! Record (layer L set -> layer L+1 set) transitions from real runs, then
//! predict the next layer's set from the current one. The prefetch thread
//! loads the predicted experts while layer L still computes.
//!
//! This is a frequency predictor, not a neural net: it is cheap, exact
//! about what it has seen, and honest about what it has not — unseen
//! transitions return no prediction instead of a guess. M1 measures its
//! hit rate on logged traces before any prefetch thread is built.

use crate::cache::canonical_set;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, BufWriter};
use std::path::Path;

/// Counts of (current set -> next set) per layer.
pub struct TransitionPredictor {
    transitions: HashMap<usize, HashMap<Vec<u32>, HashMap<Vec<u32>, u64>>>,
    pub observations: u64,
}

impl TransitionPredictor {
    pub fn new() -> Self {
        Self {
            transitions: HashMap::new(),
            observations: 0,
        }
    }

    /// Record one observed transition: at `layer` the router picked
    /// `current`, at `layer + 1` it picked `next`.
    pub fn observe(&mut self, layer: usize, current: &[u32], next: &[u32]) {
        let current = canonical_set(current);
        let next = canonical_set(next);
        let entry = self
            .transitions
            .entry(layer)
            .or_default()
            .entry(current)
            .or_default();
        *entry.entry(next).or_insert(0) += 1;
        self.observations += 1;
    }

    /// Candidate next sets for `current` at `layer`, most likely first,
    /// as (set, probability). Empty when the transition was never seen.
    pub fn predict(&self, layer: usize, current: &[u32]) -> Vec<(Vec<u32>, f64)> {
        let current = canonical_set(current);
        let Some(by_current) = self.transitions.get(&layer) else {
            return Vec::new();
        };
        let Some(by_next) = by_current.get(&current) else {
            return Vec::new();
        };
        let total: u64 = by_next.values().sum();
        let mut out: Vec<(Vec<u32>, f64)> = by_next
            .iter()
            .map(|(set, &count)| (set.clone(), count as f64 / total as f64))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Fraction of `cases` where the true next set is inside the top-`n`
    /// predictions. `cases` are (layer, current set, true next set).
    pub fn hit_rate(&self, cases: &[(usize, Vec<u32>, Vec<u32>)], top_n: usize) -> f64 {
        if cases.is_empty() {
            return 0.0;
        }
        let mut hits = 0usize;
        for (layer, current, next) in cases {
            let next = canonical_set(next);
            let preds = self.predict(*layer, current);
            if preds.iter().take(top_n).any(|(set, _)| *set == next) {
                hits += 1;
            }
        }
        hits as f64 / cases.len() as f64
    }
}

/// Pairwise co-occurrence predictor for MoE experts across consecutive layers.
///
/// Unlike `TransitionPredictor` (which keys on exact full sets and misses on
/// any unseen combination), this predictor aggregates conditional probabilities
/// `P(dst | src)` from each active expert `src` at `layer` to each candidate
/// `dst` at `layer + 1`, smoothed with a small `0.01 * P_marginal(dst)` prior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertTransitionPredictor {
    pub num_layers: usize,
    pub num_experts: usize,
    pub observations: u64,
    transitions: Vec<HashMap<u32, HashMap<u32, u64>>>,
    marginal: Vec<Vec<u64>>,
}

impl ExpertTransitionPredictor {
    /// Create a zero-initialized predictor for `num_layers` transitions and
    /// `num_experts` experts per layer.
    pub fn new(num_layers: usize, num_experts: usize) -> Self {
        Self {
            num_layers,
            num_experts,
            observations: 0,
            transitions: vec![HashMap::new(); num_layers],
            marginal: vec![vec![0; num_experts]; num_layers],
        }
    }

    /// Record all `(src, dst)` co-occurrences from `current` at `layer` to
    /// `next` at `layer + 1`, updating per-layer marginal counts and total
    /// `observations`.
    pub fn observe(&mut self, layer: usize, current: &[u32], next: &[u32]) {
        if layer >= self.num_layers {
            return;
        }
        let layer_tx = &mut self.transitions[layer];
        let layer_marg = &mut self.marginal[layer];

        for &dst in next {
            if (dst as usize) < self.num_experts {
                layer_marg[dst as usize] += 1;
            }
        }

        for &src in current {
            if (src as usize) >= self.num_experts {
                continue;
            }
            let row = layer_tx.entry(src).or_default();
            for &dst in next {
                if (dst as usize) < self.num_experts {
                    *row.entry(dst).or_insert(0) += 1;
                }
            }
        }

        self.observations += 1;
    }

    /// Predict the top-`k` experts for `layer + 1` given `current` at `layer`.
    ///
    /// For each `dst in 0..num_experts`, sums `count(src -> dst) / total_from(src)`
    /// over `src` in `current` (when `total_from(src) > 0`), plus `0.01 * P_marginal(dst)`
    /// as a tie-breaker and cold-start prior.
    pub fn predict_top_k(&self, layer: usize, current: &[u32], k: usize) -> Vec<(u32, f64)> {
        if layer >= self.num_layers || self.num_experts == 0 || k == 0 {
            return Vec::new();
        }

        let mut scores = vec![0.0_f64; self.num_experts];
        let layer_tx = &self.transitions[layer];

        for &src in current {
            if let Some(row) = layer_tx.get(&src) {
                let total_from: u64 = row.values().sum();
                if total_from > 0 {
                    let inv_total = 1.0 / (total_from as f64);
                    for (&dst, &cnt) in row {
                        if (dst as usize) < self.num_experts {
                            scores[dst as usize] += (cnt as f64) * inv_total;
                        }
                    }
                }
            }
        }

        let layer_marg = &self.marginal[layer];
        let marginal_total: u64 = layer_marg.iter().sum();
        if marginal_total > 0 {
            let inv_marg = 0.01 / (marginal_total as f64);
            for (dst, &cnt) in layer_marg.iter().enumerate() {
                scores[dst] += (cnt as f64) * inv_marg;
            }
        }

        let mut ranked: Vec<(u32, f64)> = scores
            .into_iter()
            .enumerate()
            .map(|(dst, score)| (dst as u32, score))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(k.min(self.num_experts));
        ranked
    }

    /// Return the top-`k` most frequently firing experts at `layer` (descending
    /// frequency, tie-broken ascending by expert ID).
    ///
    /// Note that `observe(l, current, next)` accumulates `next` (layer `l + 1`)
    /// into `marginal[l]`, so `layer == 0` aggregates source counts from
    /// `transitions[0]` while `layer >= 1` reads `marginal[layer - 1]`.
    pub fn top_marginal_experts(&self, layer: usize, k: usize) -> Vec<u32> {
        if k == 0 || self.num_experts == 0 {
            return Vec::new();
        }
        let counts: Vec<u64> = if layer == 0 {
            let Some(layer0_tx) = self.transitions.first() else {
                return Vec::new();
            };
            let mut c = vec![0u64; self.num_experts];
            for (&src, row) in layer0_tx {
                if (src as usize) < self.num_experts {
                    c[src as usize] = row.values().sum();
                }
            }
            c
        } else if layer <= self.num_layers {
            self.marginal[layer - 1].clone()
        } else {
            return Vec::new();
        };

        let mut ranked: Vec<(u32, u64)> = counts
            .into_iter()
            .enumerate()
            .filter(|&(_, cnt)| cnt > 0)
            .map(|(id, cnt)| (id as u32, cnt))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k.min(self.num_experts));
        ranked.into_iter().map(|(id, _)| id).collect()
    }

    /// Fraction of true next-layer experts across `cases` that appear in
    /// `predict_top_k(layer, current, prefetch_k)`.
    pub fn expert_recall(&self, cases: &[(usize, Vec<u32>, Vec<u32>)], prefetch_k: usize) -> f64 {
        let mut hits = 0usize;
        let mut total = 0usize;
        for (layer, current, true_next) in cases {
            if true_next.is_empty() {
                continue;
            }
            let preds: HashSet<u32> = self
                .predict_top_k(*layer, current, prefetch_k)
                .into_iter()
                .map(|(e, _)| e)
                .collect();
            for &dst in true_next {
                total += 1;
                if preds.contains(&dst) {
                    hits += 1;
                }
            }
        }
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        }
    }

    /// Per-layer expert recall `(layer, recall)` sorted ascending by `layer`.
    pub fn per_layer_recall(
        &self,
        cases: &[(usize, Vec<u32>, Vec<u32>)],
        prefetch_k: usize,
    ) -> Vec<(usize, f64)> {
        let mut stats: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (layer, current, true_next) in cases {
            if true_next.is_empty() {
                continue;
            }
            let preds: HashSet<u32> = self
                .predict_top_k(*layer, current, prefetch_k)
                .into_iter()
                .map(|(e, _)| e)
                .collect();
            let entry = stats.entry(*layer).or_insert((0, 0));
            for &dst in true_next {
                entry.1 += 1;
                if preds.contains(&dst) {
                    entry.0 += 1;
                }
            }
        }
        stats
            .into_iter()
            .map(|(layer, (hits, total))| {
                let recall = if total == 0 {
                    0.0
                } else {
                    hits as f64 / total as f64
                };
                (layer, recall)
            })
            .collect()
    }

    /// Serialize predictor tables to JSON on disk.
    pub fn save_json(&self, path: &Path) -> io::Result<()> {
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer(writer, self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Load predictor tables from a JSON file created by `save_json`.
    pub fn load_json(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        serde_json::from_reader(reader)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trained() -> TransitionPredictor {
        let mut p = TransitionPredictor::new();
        // Layer 0: set [1,2] is usually followed by [3,4], sometimes [5,6].
        for _ in 0..7 {
            p.observe(0, &[1, 2], &[3, 4]);
        }
        for _ in 0..3 {
            p.observe(0, &[1, 2], &[5, 6]);
        }
        p
    }

    #[test]
    fn predict_ranks_by_frequency() {
        let p = trained();
        let preds = p.predict(0, &[2, 1]); // order-insensitive
        assert_eq!(preds.len(), 2);
        assert_eq!(preds[0].0, vec![3, 4]);
        assert!((preds[0].1 - 0.7).abs() < 1e-9);
        assert!((preds[1].1 - 0.3).abs() < 1e-9);
    }

    #[test]
    fn unseen_transition_predicts_nothing() {
        let p = trained();
        assert!(p.predict(0, &[9, 9]).is_empty());
        assert!(p.predict(39, &[1, 2]).is_empty());
    }

    #[test]
    fn hit_rate_counts_top_n() {
        let p = trained();
        let cases = vec![
            (0, vec![1, 2], vec![3, 4]),
            (0, vec![1, 2], vec![5, 6]),
            (0, vec![1, 2], vec![7, 8]), // never seen: miss
        ];
        assert!((p.hit_rate(&cases, 1) - 1.0 / 3.0).abs() < 1e-9);
        assert!((p.hit_rate(&cases, 2) - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn expert_predictor_ranks_by_cooccurrence() {
        let mut p = ExpertTransitionPredictor::new(4, 16);
        for _ in 0..7 {
            p.observe(0, &[1, 2], &[3, 4]);
        }
        for _ in 0..3 {
            p.observe(0, &[1, 2], &[5, 6]);
        }
        assert_eq!(p.observations, 10);

        let top = p.predict_top_k(0, &[1, 2], 4);
        assert_eq!(top.len(), 4);
        // Experts 3 and 4 each appear in 7/10 transitions for both src=1 and src=2.
        let top2: HashSet<u32> = top.iter().take(2).map(|&(e, _)| e).collect();
        assert_eq!(top2, HashSet::from([3, 4]));
        assert!(top[0].1 > top[2].1);
        let next2: HashSet<u32> = top.iter().skip(2).take(2).map(|&(e, _)| e).collect();
        assert_eq!(next2, HashSet::from([5, 6]));
    }

    #[test]
    fn expert_predictor_generalizes_to_partial_overlap() {
        // Exact set [1, 2, 9] was never seen during training, yet src=1 and src=2
        // still vote strongly for 10 and 11.
        let mut p = ExpertTransitionPredictor::new(2, 16);
        for _ in 0..5 {
            p.observe(0, &[1, 3], &[10, 12]);
            p.observe(0, &[2, 4], &[11, 10]);
        }
        let top = p.predict_top_k(0, &[1, 2, 9], 2);
        let predicted: Vec<u32> = top.iter().map(|&(e, _)| e).collect();
        // 10 is voted by both 1 and 2; 11 is voted by 2 (and 12 by 1).
        assert_eq!(predicted[0], 10);
        assert!(predicted[1] == 11 || predicted[1] == 12);
    }

    #[test]
    fn expert_predictor_cold_start_uses_marginal_prior() {
        let mut p = ExpertTransitionPredictor::new(2, 8);
        p.observe(0, &[0], &[5, 5, 2]);
        p.observe(0, &[1], &[5]);
        // Query an unseen source expert [7]: falls back purely to 0.01 * P_marginal(dst).
        let top = p.predict_top_k(0, &[7], 2);
        assert_eq!(top[0].0, 5);
        assert_eq!(top[1].0, 2);
        // Marginal total = 4; P(5) = 3/4 -> score = 0.01 * 0.75 = 0.0075
        assert!((top[0].1 - 0.0075).abs() < 1e-12);
        assert!((top[1].1 - 0.0025).abs() < 1e-12);
    }

    #[test]
    fn expert_predictor_recall_and_per_layer_recall_math() {
        let mut p = ExpertTransitionPredictor::new(3, 8);
        p.observe(0, &[1], &[2, 3]);
        p.observe(1, &[4], &[5, 6]);

        let cases = vec![
            (0, vec![1], vec![2, 3, 7]), // 2 of 3 hit at k=2 (2 and 3 predicted)
            (1, vec![4], vec![5, 6]),    // 2 of 2 hit at k=2
        ];
        // Total hits = 4, total true experts = 5 -> recall = 0.8
        assert!((p.expert_recall(&cases, 2) - 0.8).abs() < 1e-9);

        let per_layer = p.per_layer_recall(&cases, 2);
        assert_eq!(per_layer.len(), 2);
        assert_eq!(per_layer[0].0, 0);
        assert!((per_layer[0].1 - (2.0 / 3.0)).abs() < 1e-9);
        assert_eq!(per_layer[1].0, 1);
        assert!((per_layer[1].1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn expert_predictor_json_round_trip() {
        let mut p = ExpertTransitionPredictor::new(2, 8);
        p.observe(0, &[1, 2], &[3, 4]);
        p.observe(1, &[3, 4], &[5, 6]);

        let dir = std::env::temp_dir();
        let path = dir.join(format!("qwen4_predictor_test_{}.json", std::process::id()));
        p.save_json(&path).expect("save_json");
        let loaded = ExpertTransitionPredictor::load_json(&path).expect("load_json");
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.num_layers, p.num_layers);
        assert_eq!(loaded.num_experts, p.num_experts);
        assert_eq!(loaded.observations, p.observations);
        assert_eq!(loaded.predict_top_k(0, &[1, 2], 4), p.predict_top_k(0, &[1, 2], 4));
        assert_eq!(loaded.predict_top_k(1, &[3, 4], 4), p.predict_top_k(1, &[3, 4], 4));
    }

    #[test]
    fn top_marginal_experts_ranks_by_frequency() {
        let mut p = ExpertTransitionPredictor::new(3, 8);
        p.observe(0, &[2, 5], &[3, 7]);
        p.observe(0, &[5], &[3, 1]);
        p.observe(1, &[3, 7], &[6, 4]);
        p.observe(1, &[3, 1], &[6]);

        // Layer 0: expert 5 fired twice (total row sum 4), expert 2 once (row sum 2).
        assert_eq!(p.top_marginal_experts(0, 2), vec![5, 2]);
        // Layer 1 (from marginal[0]): expert 3 fired twice, 1 & 7 once each (tie-break ascending).
        assert_eq!(p.top_marginal_experts(1, 3), vec![3, 1, 7]);
        // Layer 2 (from marginal[1]): expert 6 fired twice, 4 once.
        assert_eq!(p.top_marginal_experts(2, 2), vec![6, 4]);
        assert!(p.top_marginal_experts(99, 4).is_empty());
        assert!(p.top_marginal_experts(0, 0).is_empty());
    }
}
