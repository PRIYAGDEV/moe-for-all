//! MoE top-k gating: softmax over the router logits, pick the top-k
//! experts, renormalize their weights to sum to 1.
//!
//! Qwen4-35B-A3B routes each token to top-8 of 256 experts per layer.
//! This is pure math — no weights, no GPU — so it is unit-tested here
//! and reused by every backend.

/// Numerically stable softmax.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|x| x / sum).collect()
}

/// Returns `(expert_id, weight)` for the top-`k` experts, weights
/// renormalized to sum to 1, ordered by descending weight.
pub fn topk_gating(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    if logits.is_empty() || k == 0 {
        return Vec::new();
    }
    let probs = softmax(logits);
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let k = k.min(idx.len());
    let chosen = &idx[..k];
    let sum: f32 = chosen.iter().map(|&i| probs[i]).sum();
    chosen.iter().map(|&i| (i, probs[i] / sum)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax(&[1.0, 2.0, 3.0, 0.5]);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn topk_picks_highest_and_renormalizes() {
        // logits [1, 2, 3, 0.5] -> experts 2 and 1, in that order.
        let top = topk_gating(&[1.0, 2.0, 3.0, 0.5], 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].0, 2);
        assert_eq!(top[1].0, 1);
        assert!(top[0].1 > top[1].1);
        let sum: f32 = top.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn topk_clamps_to_expert_count() {
        let top = topk_gating(&[0.1, 0.2], 8);
        assert_eq!(top.len(), 2);
    }

    #[test]
    fn topk_empty_is_empty() {
        assert!(topk_gating(&[], 8).is_empty());
        assert!(topk_gating(&[1.0, 2.0], 0).is_empty());
    }
}
