//! Expert routing trace recording and chronological train/eval splitting.
//!
//! Records per-token, per-layer MoE router decisions (`ExpertTraceRecord`) to
//! JSON Lines (`TraceWriter`) and reconstructs consecutive-layer transitions
//! `(layer, experts_at_L, experts_at_L+1)` without leaking tokens across splits.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// One router decision for a single token at a single MoE layer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExpertTraceRecord {
    pub token_idx: usize,
    pub token_id: u32,
    pub layer: usize,
    pub experts: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Streaming JSONL writer for `ExpertTraceRecord`s.
pub struct TraceWriter {
    writer: BufWriter<File>,
}

impl TraceWriter {
    /// Create (or truncate) a JSONL trace file at `path`.
    pub fn create(path: &Path) -> io::Result<Self> {
        let file = File::create(path)?;
        Ok(Self {
            writer: BufWriter::new(file),
        })
    }

    /// Wrap an already-opened writable `File`.
    pub fn new(file: File) -> Self {
        Self {
            writer: BufWriter::new(file),
        }
    }

    /// Serialize `rec` as one JSON line and append a newline.
    pub fn record(&mut self, rec: &ExpertTraceRecord) -> io::Result<()> {
        serde_json::to_writer(&mut self.writer, rec)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.writer.write_all(b"\n")
    }

    /// Flush buffered trace lines to the underlying file.
    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

/// Read all `ExpertTraceRecord` lines from a JSONL file on disk.
pub fn read_trace_jsonl(path: &Path) -> io::Result<Vec<ExpertTraceRecord>> {
    let file = File::open(path)?;
    read_trace_jsonl_from_reader(BufReader::new(file))
}

/// Read all `ExpertTraceRecord` lines from any `BufRead` source.
pub fn read_trace_jsonl_from_reader<R: BufRead>(reader: R) -> io::Result<Vec<ExpertTraceRecord>> {
    let mut records = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: ExpertTraceRecord = serde_json::from_str(trimmed)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        records.push(rec);
    }
    Ok(records)
}

fn transitions_for_token(mut token_records: Vec<&ExpertTraceRecord>) -> Vec<(usize, Vec<u32>, Vec<u32>)> {
    token_records.sort_by_key(|r| r.layer);
    let mut out = Vec::new();
    for pair in token_records.windows(2) {
        let cur = pair[0];
        let next = pair[1];
        if next.layer == cur.layer + 1 {
            out.push((cur.layer, cur.experts.clone(), next.experts.clone()));
        }
    }
    out
}

/// Group `records` by `token_idx`, sort each token's records by `layer`, and
/// emit `(layer, experts_at_L, experts_at_L_plus_1)` whenever consecutive
/// layers `L` and `L + 1` exist for that token.
pub fn build_transitions(records: &[ExpertTraceRecord]) -> Vec<(usize, Vec<u32>, Vec<u32>)> {
    let mut by_token: BTreeMap<usize, Vec<&ExpertTraceRecord>> = BTreeMap::new();
    for rec in records {
        by_token.entry(rec.token_idx).or_default().push(rec);
    }
    let mut transitions = Vec::new();
    for (_, recs) in by_token {
        transitions.extend(transitions_for_token(recs));
    }
    transitions
}

/// Chronologically split `records` by `token_idx` into `(train, eval)`
/// transition lists so no single token's layers span both splits.
pub fn split_transitions_by_token(
    records: &[ExpertTraceRecord],
    train_fraction: f64,
) -> (Vec<(usize, Vec<u32>, Vec<u32>)>, Vec<(usize, Vec<u32>, Vec<u32>)>) {
    let mut by_token: BTreeMap<usize, Vec<&ExpertTraceRecord>> = BTreeMap::new();
    for rec in records {
        by_token.entry(rec.token_idx).or_default().push(rec);
    }

    let n_tokens = by_token.len();
    if n_tokens == 0 {
        return (Vec::new(), Vec::new());
    }

    let frac = if train_fraction.is_nan() {
        0.0
    } else {
        train_fraction.clamp(0.0, 1.0)
    };
    let train_token_count = ((n_tokens as f64) * frac).round() as usize;
    let train_token_count = train_token_count.min(n_tokens);

    let mut train = Vec::new();
    let mut eval = Vec::new();
    for (idx, (_, recs)) in by_token.into_iter().enumerate() {
        let tx = transitions_for_token(recs);
        if idx < train_token_count {
            train.extend(tx);
        } else {
            eval.extend(tx);
        }
    }
    (train, eval)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn rec(token_idx: usize, layer: usize, experts: Vec<u32>) -> ExpertTraceRecord {
        ExpertTraceRecord {
            token_idx,
            token_id: (100 + token_idx) as u32,
            layer,
            experts,
            weights: vec![0.5, 0.5],
        }
    }

    #[test]
    fn jsonl_round_trip_via_writer_and_reader() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("qwen4_trace_test_{}.jsonl", std::process::id()));
        let input = vec![
            rec(0, 0, vec![1, 2, 3]),
            rec(0, 1, vec![4, 5, 6]),
            rec(1, 0, vec![7, 8, 9]),
        ];

        {
            let mut w = TraceWriter::create(&path).expect("create trace file");
            for r in &input {
                w.record(r).expect("write record");
            }
            w.flush().expect("flush");
        }

        let loaded = read_trace_jsonl(&path).expect("read trace file");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, input);
    }

    #[test]
    fn reader_skips_blank_lines() {
        let data = concat!(
            "{\"token_idx\":0,\"token_id\":42,\"layer\":0,\"experts\":[1,2],\"weights\":[0.6,0.4]}\n",
            "\n",
            "   \n",
            "{\"token_idx\":0,\"token_id\":42,\"layer\":1,\"experts\":[3,4],\"weights\":[0.7,0.3]}\n"
        );
        let loaded = read_trace_jsonl_from_reader(Cursor::new(data)).expect("parse");
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].token_id, 42);
        assert_eq!(loaded[1].experts, vec![3, 4]);
    }

    #[test]
    fn build_transitions_sorts_layers_and_requires_consecutive() {
        // Out-of-order layers for token 0, plus a gap between layer 1 and 3.
        let records = vec![
            rec(0, 3, vec![30]),
            rec(0, 1, vec![10]),
            rec(0, 0, vec![0]),
            rec(1, 0, vec![100]),
            rec(1, 1, vec![101]),
        ];
        let tx = build_transitions(&records);
        assert_eq!(
            tx,
            vec![
                (0, vec![0], vec![10]),
                (0, vec![100], vec![101]),
            ]
        );
    }

    #[test]
    fn split_transitions_by_token_is_chronological_and_leak_free() {
        // 5 tokens, each with layers 0 -> 1 -> 2 (2 transitions per token).
        let mut records = Vec::new();
        for tok in (0..5).rev() {
            records.push(rec(tok, 0, vec![tok as u32 * 10]));
            records.push(rec(tok, 1, vec![tok as u32 * 10 + 1]));
            records.push(rec(tok, 2, vec![tok as u32 * 10 + 2]));
        }
        let (train, eval) = split_transitions_by_token(&records, 0.8);
        // 4 train tokens * 2 transitions = 8; 1 eval token (tok=4) * 2 transitions = 2.
        assert_eq!(train.len(), 8);
        assert_eq!(eval.len(), 2);
        assert_eq!(eval[0], (0, vec![40], vec![41]));
        assert_eq!(eval[1], (1, vec![41], vec![42]));
        // Ensure token 4's expert IDs (40..42) never appear in train.
        assert!(train.iter().all(|(_, c, n)| c[0] < 40 && n[0] < 40));
    }
}
