//! GPT-2 / Qwen4 byte-level BPE tokenizer loaded directly from GGUF metadata.
//!
//! Reads `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`,
//! `tokenizer.ggml.token_type`, `tokenizer.ggml.pre`, and
//! `tokenizer.ggml.eos_token_id` / `bos_token_id`.

use crate::EngineError;
use fancy_regex::Regex;
use qwen4_core::gguf::{GgufFile, MetadataValue};
use std::collections::HashMap;

/// Pre-tokenization regex used by Qwen3.5 / Qwen4 in `llama.cpp`.
const QWEN4_PRE_REGEX: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Build the GPT-2 byte <-> Unicode bijection.
fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2u = ['\0'; 256];
    let mut is_direct = [false; 256];
    for b in 0x21u8..=0x7Eu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut next_cp = 256u32;
    let mut u2b = HashMap::with_capacity(256);
    for b in 0u16..256 {
        let ch = if is_direct[b as usize] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(next_cp).expect("valid unicode scalar");
            next_cp += 1;
            c
        };
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

/// Pure-Rust byte-level BPE tokenizer initialized from GGUF metadata.
pub struct GgufTokenizer {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    is_special: Vec<bool>,
    special_tokens: Vec<(String, u32)>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    pre_regex: Regex,
    ignore_merges: bool,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
}

impl GgufTokenizer {
    /// Load tokenizer tables from a parsed `GgufFile`.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        Self::from_metadata(&gguf.metadata)
    }

    /// Load tokenizer tables directly from a GGUF metadata map.
    pub fn from_metadata(metadata: &HashMap<String, MetadataValue>) -> Result<Self, EngineError> {
        let token_arr = match metadata.get("tokenizer.ggml.tokens") {
            Some(MetadataValue::Array(items)) => items,
            _ => {
                return Err(EngineError::InvalidShape(
                    "missing or invalid tokenizer.ggml.tokens array in GGUF metadata".into(),
                ))
            }
        };

        let mut tokens = Vec::with_capacity(token_arr.len());
        let mut token_to_id = HashMap::with_capacity(token_arr.len());
        for (idx, val) in token_arr.iter().enumerate() {
            let s = val.as_str().ok_or_else(|| {
                EngineError::InvalidShape(format!(
                    "tokenizer.ggml.tokens[{}] is not a string",
                    idx
                ))
            })?;
            let owned = s.to_string();
            token_to_id.entry(owned.clone()).or_insert(idx as u32);
            tokens.push(owned);
        }

        let token_types: Option<&Vec<MetadataValue>> = match metadata.get("tokenizer.ggml.token_type") {
            Some(MetadataValue::Array(items)) if items.len() == tokens.len() => Some(items),
            _ => None,
        };

        let mut is_special = vec![false; tokens.len()];
        let mut special_tokens = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let marked_special = match token_types {
                // In ggml/llama.cpp: 3 = control, 4 = user_defined.
                Some(types) => matches!(types[idx].as_u64(), Some(3) | Some(4)),
                None => tok.starts_with("<|") && tok.ends_with("|>") && tok.len() > 4,
            };
            if marked_special && !tok.is_empty() {
                is_special[idx] = true;
                special_tokens.push((tok.clone(), idx as u32));
            }
        }
        // Match longest special token first when scanning text.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merges = HashMap::new();
        if let Some(MetadataValue::Array(merge_items)) = metadata.get("tokenizer.ggml.merges") {
            merges.reserve(merge_items.len());
            for (rank, val) in merge_items.iter().enumerate() {
                let s = val.as_str().ok_or_else(|| {
                    EngineError::InvalidShape(format!(
                        "tokenizer.ggml.merges[{}] is not a string",
                        rank
                    ))
                })?;
                if let Some((left, right)) = s.split_once(' ') {
                    merges
                        .entry((left.to_string(), right.to_string()))
                        .or_insert(rank);
                }
            }
        }

        let pre_name = metadata
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen4");
        let ignore_merges = matches!(
            pre_name,
            "qwen4" | "llama3" | "llama-v3" | "llama-bpe" | "gpt-4o" | "qwen35"
        ) && pre_name != "qwen35";

        let pre_regex = Regex::new(QWEN4_PRE_REGEX).map_err(|e| {
            EngineError::InvalidShape(format!("failed to compile pre-tokenizer regex: {}", e))
        })?;

        let eos_token_id = metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let bos_token_id = metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);

        let (byte_to_unicode, unicode_to_byte) = build_byte_tables();

        Ok(Self {
            tokens,
            token_to_id,
            merges,
            is_special,
            special_tokens,
            byte_to_unicode,
            unicode_to_byte,
            pre_regex,
            ignore_merges,
            eos_token_id,
            bos_token_id,
        })
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    fn bytes_to_bpe_word(&self, bytes: &[u8]) -> String {
        let mut word = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            word.push(self.byte_to_unicode[b as usize]);
        }
        word
    }

    fn bpe_encode_word(&self, word: &str, out: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }
        if self.ignore_merges {
            if let Some(&id) = self.token_to_id.get(word) {
                out.push(id);
                return;
            }
        }

        let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if symbols.len() == 1 {
            if let Some(&id) = self.token_to_id.get(&symbols[0]) {
                out.push(id);
            }
            return;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..symbols.len() - 1 {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(key);
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };

            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == first && symbols[i + 1] == second {
                    let mut combined = String::with_capacity(first.len() + second.len());
                    combined.push_str(&first);
                    combined.push_str(&second);
                    merged.push(combined);
                    i += 2;
                } else {
                    merged.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = merged;
            if symbols.len() == 1 {
                break;
            }
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            }
        }
    }

    fn encode_plain(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        let mut pos = 0usize;
        while pos < chunk.len() {
            match self.pre_regex.find_from_pos(chunk, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos {
                        let gap = self.bytes_to_bpe_word(chunk[pos..m.start()].as_bytes());
                        self.bpe_encode_word(&gap, out);
                    }
                    let piece = self.bytes_to_bpe_word(m.as_str().as_bytes());
                    self.bpe_encode_word(&piece, out);
                    pos = if m.end() > pos {
                        m.end()
                    } else {
                        pos + chunk[pos..].chars().next().map_or(1, |c| c.len_utf8())
                    };
                }
                _ => {
                    let rest = self.bytes_to_bpe_word(chunk[pos..].as_bytes());
                    self.bpe_encode_word(&rest, out);
                    break;
                }
            }
        }
    }

    /// Encode UTF-8 `text` into token IDs (recognizing special tokens and
    /// applying Qwen4 pre-tokenization + byte-level BPE).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        if self.special_tokens.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }

        let mut pos = 0usize;
        while pos < text.len() {
            let mut next_match: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_tokens {
                if let Some(rel) = text[pos..].find(tok.as_str()) {
                    let abs = pos + rel;
                    let replace = match next_match {
                        None => true,
                        Some((best_abs, best_len, _)) => {
                            abs < best_abs || (abs == best_abs && tok.len() > best_len)
                        }
                    };
                    if replace {
                        next_match = Some((abs, tok.len(), *id));
                    }
                }
            }

            match next_match {
                Some((abs, len, id)) => {
                    if abs > pos {
                        self.encode_plain(&text[pos..abs], &mut out);
                    }
                    out.push(id);
                    pos = abs + len;
                }
                None => {
                    self.encode_plain(&text[pos..], &mut out);
                    break;
                }
            }
        }
        out
    }

    /// Decode a sequence of token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        let mut utf8_tmp = [0u8; 4];
        for &id in ids {
            let idx = id as usize;
            let Some(tok) = self.tokens.get(idx) else {
                continue;
            };
            if self.is_special.get(idx).copied().unwrap_or(false) {
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.unicode_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    bytes.extend_from_slice(ch.encode_utf8(&mut utf8_tmp).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen4_core::gguf::read_gguf_metadata_from_file;
    use std::path::Path;

    fn synthetic_tokenizer() -> GgufTokenizer {
        let (b2u, _) = build_byte_tables();
        let mut vocab: Vec<String> = Vec::new();
        let mut token_types: Vec<MetadataValue> = Vec::new();
        // Add all 256 byte-level base tokens first.
        for b in 0u16..256 {
            vocab.push(b2u[b as usize].to_string());
            token_types.push(MetadataValue::UInt32(1));
        }
        let g = b2u[b' ' as usize];
        let extra: Vec<String> = vec![
            "hi".into(),
            "he".into(),
            "hel".into(),
            "hell".into(),
            "hello".into(),
            format!("{}wo", g),
            format!("{}wor", g),
            format!("{}worl", g),
            format!("{}world", g),
            "<|im_start|>".into(),
            "<|im_end|>".into(),
        ];
        for (i, t) in extra.iter().enumerate() {
            vocab.push(t.clone());
            let ty = if i >= 9 { 3 } else { 1 };
            token_types.push(MetadataValue::UInt32(ty));
        }

        let merges: Vec<String> = vec![
            "h i".into(),
            "h e".into(),
            "he l".into(),
            "hel l".into(),
            "hell o".into(),
            format!("{} w", g),
            format!("{}w o", g),
            format!("{}wo r", g),
            format!("{}wor l", g),
            format!("{}worl d", g),
        ];

        let mut metadata = HashMap::new();
        metadata.insert(
            "tokenizer.ggml.tokens".into(),
            MetadataValue::Array(vocab.into_iter().map(MetadataValue::Str).collect()),
        );
        metadata.insert(
            "tokenizer.ggml.merges".into(),
            MetadataValue::Array(merges.into_iter().map(MetadataValue::Str).collect()),
        );
        metadata.insert("tokenizer.ggml.token_type".into(), MetadataValue::Array(token_types));
        metadata.insert("tokenizer.ggml.pre".into(), MetadataValue::Str("qwen4".into()));
        metadata.insert("tokenizer.ggml.eos_token_id".into(), MetadataValue::UInt32(266));

        GgufTokenizer::from_metadata(&metadata).expect("synthetic tokenizer")
    }

    #[test]
    fn synthetic_bpe_encode_decode_and_special_tokens() {
        let tok = synthetic_tokenizer();
        assert_eq!(tok.eos_token_id(), Some(266));
        assert_eq!(tok.vocab_size(), 267);

        let text = "<|im_start|>hello world!<|im_end|>";
        let ids = tok.encode(text);
        assert_eq!(
            ids,
            vec![
                tok.token_to_id("<|im_start|>").unwrap(),
                tok.token_to_id("hello").unwrap(),
                tok.token_to_id(&format!("{}world", tok.byte_to_unicode[b' ' as usize])).unwrap(),
                tok.token_to_id("!").unwrap(),
                tok.token_to_id("<|im_end|>").unwrap(),
            ]
        );
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn utf8_multibyte_round_trip() {
        let tok = synthetic_tokenizer();
        let text = "café 🚀\n\t123";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    #[ignore = "requires Qwen4-35B-A3B GGUF shard 1 on disk"]
    fn real_qwen4_gguf_tokenizer_round_trip() {
        let shard1 = Path::new(r"C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf");
        let gguf = read_gguf_metadata_from_file(shard1).expect("read shard 1 GGUF");
        let tok = GgufTokenizer::from_gguf(&gguf).expect("build GgufTokenizer");
        assert_eq!(tok.vocab_size(), 248_320);

        let prompt = "Write a Python function that reverses a linked list, with a short explanation.";
        let ids = tok.encode(prompt);
        println!("prompt token count = {}, ids = {:?}", ids.len(), ids);
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids), prompt);
    }
}
