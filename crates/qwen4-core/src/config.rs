//! Qwen4 `config.json` parsing and shape checks.
//!
//! Dimensions are read from the model's own `config.json` at load time —
//! never hardcoded — because Qwen4 variants disagree on field names.
//! The only hardcoded facts are the shape checks in [`Qwen4Config::check_shape`],
//! which come from the Qwen4-35B-A3B model card and the Rust engines that run it.

use serde::Deserialize;

/// Subset of the Qwen4 config we actually need. Unknown fields are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Config {
    pub architectures: Option<Vec<String>>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: Option<usize>,
    pub moe_intermediate_size: Option<usize>,
    pub num_experts: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    pub vocab_size: usize,
    pub max_position_embeddings: Option<usize>,
    pub rms_norm_eps: Option<f32>,
    pub rope_theta: Option<f32>,
    pub tie_word_embeddings: Option<bool>,
}

impl Qwen4Config {
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    pub fn from_file(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    }

    /// Number of routed experts (256 on Qwen4-35B-A3B), if the config says so.
    pub fn num_experts(&self) -> Option<usize> {
        self.num_experts
    }

    /// Experts picked per token per layer (top-8 on Qwen4-35B-A3B).
    pub fn experts_per_token(&self) -> Option<usize> {
        self.num_experts_per_tok
    }

    /// Returns warnings when the config disagrees with the known
    /// Qwen4-35B-A3B shape: 40 layers, 256 experts, top-8, vocab 248320.
    /// An empty list means the shape matches.
    pub fn check_shape(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.num_hidden_layers != 40 {
            warnings.push(format!(
                "num_hidden_layers is {}, expected 40 (30 Gated DeltaNet + 10 QSA)",
                self.num_hidden_layers
            ));
        }
        if let Some(n) = self.num_experts {
            if n != 256 {
                warnings.push(format!("num_experts is {}, expected 256", n));
            }
        }
        if let Some(k) = self.num_experts_per_tok {
            if k != 8 {
                warnings.push(format!("num_experts_per_tok is {}, expected 8", k));
            }
        }
        if self.vocab_size != 248320 {
            warnings.push(format!("vocab_size is {}, expected 248320", self.vocab_size));
        }
        warnings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> &'static str {
        r#"{
            "architectures": ["Qwen4MoeForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "moe_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "vocab_size": 248320,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": true
        }"#
    }

    #[test]
    fn parses_and_shape_matches() {
        let cfg = Qwen4Config::from_json(sample_config()).unwrap();
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.num_experts(), Some(256));
        assert_eq!(cfg.experts_per_token(), Some(8));
        assert!(cfg.check_shape().is_empty());
    }

    #[test]
    fn shape_mismatch_warns() {
        let mut cfg = Qwen4Config::from_json(sample_config()).unwrap();
        cfg.num_hidden_layers = 32;
        cfg.vocab_size = 151936;
        assert_eq!(cfg.check_shape().len(), 2);
    }
}
