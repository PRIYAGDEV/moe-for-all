//! qwen4-bench: measurement harness for the Qwen4 Rust engine.
//!
//! Four commands:
//!   inspect <model.gguf> [--all-tensors]
//!                         — stream GGUF arch, metadata, and tensor summary.
//!   bench [--server URL] [--prompt "..."] [--n-predict N] [--openai] [--model NAME]
//!                         — fixed prompt against a running llama.cpp (/completion)
//!                           or OpenAI-compatible (/v1/completions, e.g. mistralrs-server)
//!                           endpoint, prints decode + prompt tok/s.
//!   train-predictor <trace.jsonl> [--train-frac 0.8] [--k 8,16,24,32] [--save predictor.json]
//!                         — train 1-layer-ahead expert predictor and evaluate recall.
//!   trace <shard1.gguf> [--prompt "..."] [--n-predict N] [--out traces/m1-trace.jsonl]
//!                       [--predictor predictor.json] [--cache-slots N] [--prefetch-k K]
//!                       [--static-hot-slots N] [--ram-warm-slots N] [--profile] [--mtp] [--cuda]
//!                         — run pure-Rust CPU (or CUDA GPU with `--cuda`) greedy decode,
//!                           optionally logging trace, using the hot-expert LRU cache + prefetch
//!                           thread, profiling, and/or enabling MTP (`blk.40`) speculative decoding.
//!
//! The bench prompt is fixed on purpose: same prompt, same token count,
//! temperature 0, so numbers compare across runs, engines and quants.

use qwen4_core::cache::{AdaptiveExpertCache, ExpertCache};
use qwen4_core::gguf::{read_gguf_metadata_from_file, TensorInfo};
use qwen4_core::predictor::ExpertTransitionPredictor;
use qwen4_core::trace::{read_trace_jsonl, split_transitions_by_token};
#[cfg(feature = "cuda")]
use qwen4_engine::cuda_backend::CudaRuntime;
use qwen4_engine::model::Qwen4Model;
use qwen4_engine::prefetch::ExpertCacheManager;
use qwen4_engine::ram_cache::WarmRamExpertCache;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const DEFAULT_PROMPT: &str =
    "Write a Python function that reverses a linked list, with a short explanation.";
const DEFAULT_SERVER: &str = "http://127.0.0.1:8080";
const HIGHLIGHT_PATTERNS: [&str; 5] = ["ple", "ngram", "gate_inp", "exps", "mtp"];
const HIGHLIGHT_CAP: usize = 40;

fn usage() -> ExitCode {
    eprintln!("usage:");
    eprintln!("  qwen4-bench inspect <model.gguf> [--all-tensors]");
    eprintln!("  qwen4-bench bench [--server URL] [--prompt \"...\"] [--n-predict N] [--openai] [--model NAME]");
    eprintln!("  qwen4-bench train-predictor <trace.jsonl> [--train-frac 0.8] [--k 8,16,24,32] [--save predictor.json]");
    eprintln!("  qwen4-bench compare-cache <trace.jsonl> [--slots 16,24,32]");
    eprintln!("  qwen4-bench trace <shard1.gguf> [--prompt \"...\"] [--n-predict N] [--out traces/m1-trace.jsonl] [--predictor predictor.json] [--cache-slots N] [--prefetch-k K] [--static-hot-slots N] [--ram-warm-slots N] [--profile] [--mtp] [--mtp-draft-vocab N] [--cuda]");
    ExitCode::from(2)
}

fn ggml_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        _ => "UNKNOWN",
    }
}

fn format_dims(dims: &[u64]) -> String {
    let parts: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
    format!("[{}]", parts.join(" x "))
}

fn print_tensor(idx: usize, t: &TensorInfo) {
    println!(
        "  [{:>4}] {:<48} shape={:<20} type={} ({}) offset={}",
        idx,
        t.name,
        format_dims(&t.dims),
        ggml_type_name(t.ggml_type),
        t.ggml_type,
        t.offset
    );
}

fn inspect(args: &[String]) -> ExitCode {
    let mut path: Option<String> = None;
    let mut all_tensors = false;
    for arg in args {
        match arg.as_str() {
            "--all-tensors" => all_tensors = true,
            other if other.starts_with('-') => {
                eprintln!("unknown flag: {}", other);
                return usage();
            }
            other => {
                if path.is_some() {
                    eprintln!("unexpected extra argument: {}", other);
                    return usage();
                }
                path = Some(other.to_string());
            }
        }
    }
    let Some(path) = path else {
        return usage();
    };

    let file = match read_gguf_metadata_from_file(Path::new(&path)) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("GGUF parse failed for {}: {}", path, e);
            return ExitCode::from(1);
        }
    };
    println!("file: {}", path);
    println!("GGUF version: {}", file.version);
    println!("tensor count: {}", file.tensor_count);
    println!(
        "architecture: {}",
        file.architecture().unwrap_or("(missing)")
    );
    println!("name: {}", file.name().unwrap_or("(missing)"));

    let mut keys: Vec<&String> = file.metadata.keys().collect();
    keys.sort();
    println!("metadata ({} keys):", keys.len());
    for key in keys {
        println!("  {} = {}", key, file.metadata[key]);
    }

    let mut type_counts: BTreeMap<u32, usize> = BTreeMap::new();
    for t in &file.tensors {
        *type_counts.entry(t.ggml_type).or_insert(0) += 1;
    }
    println!("tensor summary ({} tensors):", file.tensors.len());
    for (ty, count) in &type_counts {
        println!("  type {} ({}): {} tensors", ggml_type_name(*ty), ty, count);
    }

    if all_tensors {
        println!("all tensors ({}):", file.tensors.len());
        for (idx, t) in file.tensors.iter().enumerate() {
            print_tensor(idx, t);
        }
    } else {
        let preview = file.tensors.len().min(20);
        println!("first {} tensors:", preview);
        for (idx, t) in file.tensors.iter().take(preview).enumerate() {
            print_tensor(idx, t);
        }

        let highlighted: Vec<(usize, &TensorInfo)> = file
            .tensors
            .iter()
            .enumerate()
            .filter(|(idx, t)| {
                *idx >= preview && HIGHLIGHT_PATTERNS.iter().any(|p| t.name.contains(p))
            })
            .collect();
        if !highlighted.is_empty() {
            let shown = highlighted.len().min(HIGHLIGHT_CAP);
            println!(
                "key Qwen4 tensors matching [ple, ngram, gate_inp, exps, mtp] (showing {} of {}):",
                shown,
                highlighted.len()
            );
            for (idx, t) in highlighted.into_iter().take(shown) {
                print_tensor(idx, t);
            }
        }
    }

    if file.architecture() != Some("qwen4exp") {
        eprintln!("warning: architecture is not qwen4exp — check the file is a Qwen4 GGUF");
    }
    ExitCode::SUCCESS
}

fn bench(args: &[String]) -> ExitCode {
    let mut server = DEFAULT_SERVER.to_string();
    let mut prompt = DEFAULT_PROMPT.to_string();
    let mut n_predict = 200u32;
    let mut openai = false;
    let mut model = "default".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--server" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--server requires a value");
                    return usage();
                };
                server = val.clone();
            }
            "--prompt" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--prompt requires a value");
                    return usage();
                };
                prompt = val.clone();
            }
            "--n-predict" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--n-predict requires a value");
                    return usage();
                };
                n_predict = match val.parse() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!("invalid --n-predict value: {}", val);
                        return usage();
                    }
                };
            }
            "--openai" => {
                openai = true;
            }
            "--model" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--model requires a value");
                    return usage();
                };
                model = val.clone();
            }
            other => {
                eprintln!("unknown flag: {}", other);
                return usage();
            }
        }
        i += 1;
    }

    let (url, body) = if openai {
        (
            format!("{}/v1/completions", server.trim_end_matches('/')),
            serde_json::json!({
                "model": model,
                "prompt": prompt,
                "max_tokens": n_predict,
                "temperature": 0,
            }),
        )
    } else {
        (
            format!("{}/completion", server.trim_end_matches('/')),
            serde_json::json!({
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": 0,
            }),
        )
    };

    let started = Instant::now();
    let resp = match ureq::post(&url)
        .set("Content-Type", "application/json")
        .send_string(&body.to_string())
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("request to {} failed: {}", url, e);
            if openai {
                eprintln!("is the OpenAI-compatible server (e.g. mistralrs-server) running?");
            } else {
                eprintln!("is the llama.cpp server running? (Test 1 from the test pack)");
            }
            return ExitCode::from(1);
        }
    };
    let text = match resp.into_string() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("could not read server response: {}", e);
            return ExitCode::from(1);
        }
    };
    let elapsed_s = started.elapsed().as_secs_f64();
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("server returned non-JSON: {} ({})", e, text);
            return ExitCode::from(1);
        }
    };

    if openai {
        let predicted_n = v["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        let prompt_n = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        let content = v["choices"][0]["text"].as_str().unwrap_or("").trim();
        let timings = &v["timings"];
        let predicted_ms = timings["predicted_ms"].as_f64().unwrap_or(0.0);
        let prompt_ms = timings["prompt_ms"].as_f64().unwrap_or(0.0);

        if predicted_n == 0 && predicted_ms <= 0.0 {
            eprintln!("OpenAI server returned no completion tokens or timings: {}", text);
            return ExitCode::from(1);
        }
        let decode_tps = if predicted_ms > 0.0 {
            let n = timings["predicted_n"].as_u64().unwrap_or(predicted_n);
            n as f64 / (predicted_ms / 1000.0)
        } else {
            predicted_n as f64 / elapsed_s.max(1e-9)
        };
        let prompt_tps = if prompt_ms > 0.0 {
            let n = timings["prompt_n"].as_u64().unwrap_or(prompt_n);
            n as f64 / (prompt_ms / 1000.0)
        } else {
            0.0
        };
        println!("server: {} (openai)", server);
        println!("tokens predicted: {}", predicted_n);
        if predicted_ms > 0.0 {
            println!("decode tok/s: {:.2}", decode_tps);
        } else {
            println!("decode tok/s (wall-clock): {:.2}", decode_tps);
        }
        if prompt_tps > 0.0 {
            println!("prompt tok/s: {:.2}", prompt_tps);
        }
        println!("content: {}", content);
        return ExitCode::SUCCESS;
    }

    let timings = &v["timings"];
    let predicted_n = timings["predicted_n"].as_u64().unwrap_or(0);
    let predicted_ms = timings["predicted_ms"].as_f64().unwrap_or(0.0);
    let prompt_n = timings["prompt_n"].as_u64().unwrap_or(0);
    let prompt_ms = timings["prompt_ms"].as_f64().unwrap_or(0.0);
    if predicted_ms <= 0.0 {
        eprintln!("server returned no timings: {}", text);
        return ExitCode::from(1);
    }
    let decode_tps = predicted_n as f64 / (predicted_ms / 1000.0);
    let prompt_tps = if prompt_ms > 0.0 {
        prompt_n as f64 / (prompt_ms / 1000.0)
    } else {
        0.0
    };
    println!("server: {}", server);
    println!("tokens predicted: {}", predicted_n);
    println!("decode tok/s: {:.2}", decode_tps);
    println!("prompt tok/s: {:.2}", prompt_tps);
    println!("content: {}", v["content"].as_str().unwrap_or("").trim());
    ExitCode::SUCCESS
}

fn train_predictor(args: &[String]) -> ExitCode {
    let mut trace_path: Option<String> = None;
    let mut train_frac = 0.8_f64;
    let mut k_values: Vec<usize> = vec![8, 16, 24, 32];
    let mut save_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--train-frac" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--train-frac requires a value");
                    return usage();
                };
                train_frac = match val.parse::<f64>() {
                    Ok(f) if f.is_finite() && (0.0..=1.0).contains(&f) => f,
                    _ => {
                        eprintln!("invalid --train-frac value (expected 0.0..=1.0): {}", val);
                        return usage();
                    }
                };
            }
            "--k" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--k requires a comma-separated list of integers");
                    return usage();
                };
                let mut parsed = Vec::new();
                for part in val.split(',') {
                    let trimmed = part.trim();
                    match trimmed.parse::<usize>() {
                        Ok(k) if k > 0 => parsed.push(k),
                        _ => {
                            eprintln!("invalid --k value: {}", val);
                            return usage();
                        }
                    }
                }
                if parsed.is_empty() {
                    eprintln!("--k requires at least one positive integer");
                    return usage();
                }
                k_values = parsed;
            }
            "--save" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--save requires a file path");
                    return usage();
                };
                save_path = Some(val.clone());
            }
            other if other.starts_with('-') => {
                eprintln!("unknown flag: {}", other);
                return usage();
            }
            other => {
                if trace_path.is_some() {
                    eprintln!("unexpected extra argument: {}", other);
                    return usage();
                }
                trace_path = Some(other.to_string());
            }
        }
        i += 1;
    }

    let Some(trace_path) = trace_path else {
        return usage();
    };

    let records = match read_trace_jsonl(Path::new(&trace_path)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("failed to read trace {}: {}", trace_path, e);
            return ExitCode::from(1);
        }
    };

    let (train, eval) = split_transitions_by_token(&records, train_frac);
    let mut predictor = ExpertTransitionPredictor::new(40, 256);
    for (layer, current, next) in &train {
        predictor.observe(*layer, current, next);
    }

    println!("trace: {}", trace_path);
    println!("records: {}", records.len());
    println!(
        "chronological split (train_frac={:.2}): train_transitions={}, eval_transitions={}",
        train_frac,
        train.len(),
        eval.len()
    );
    println!("predictor observations: {}", predictor.observations);

    if eval.is_empty() {
        eprintln!("warning: eval split is empty; recall will be 0.00%");
    }

    let mut target_met = false;
    for &k in &k_values {
        let recall = predictor.expert_recall(&eval, k);
        let per_layer = predictor.per_layer_recall(&eval, k);
        let met = recall >= 0.70;
        if met {
            target_met = true;
        }
        if let (Some(min_l), Some(max_l)) = (
            per_layer.iter().min_by(|a, b| a.1.total_cmp(&b.1)),
            per_layer.iter().max_by(|a, b| a.1.total_cmp(&b.1)),
        ) {
            println!(
                "k={:>3}: held-out recall = {:>6.2}%  (per-layer min={:.2}% @ L{}, max={:.2}% @ L{})  [{}]",
                k,
                recall * 100.0,
                min_l.1 * 100.0,
                min_l.0,
                max_l.1 * 100.0,
                max_l.0,
                if met { "MEETS >= 70% target" } else { "BELOW 70% target" }
            );
        } else {
            println!(
                "k={:>3}: held-out recall = {:>6.2}%  [{}]",
                k,
                recall * 100.0,
                if met { "MEETS >= 70% target" } else { "BELOW 70% target" }
            );
        }
    }
    println!(
        "overall >= 70% target: {}",
        if target_met { "MET" } else { "NOT MET" }
    );

    if let Some(save) = save_path {
        if let Err(e) = predictor.save_json(Path::new(&save)) {
            eprintln!("failed to save predictor to {}: {}", save, e);
            return ExitCode::from(1);
        }
        println!("saved predictor to: {}", save);
    }

    ExitCode::SUCCESS
}

fn compare_cache(args: &[String]) -> ExitCode {
    let mut trace_path: Option<String> = None;
    let mut slot_list: Vec<usize> = vec![16, 24, 32];

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--slots" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--slots requires a comma-separated list of integers");
                    return usage();
                };
                let mut parsed = Vec::new();
                for part in val.split(',') {
                    match part.trim().parse::<usize>() {
                        Ok(n) if n > 0 => parsed.push(n),
                        _ => {
                            eprintln!("invalid --slots value: {}", val);
                            return usage();
                        }
                    }
                }
                if parsed.is_empty() {
                    eprintln!("--slots requires at least one positive integer");
                    return usage();
                }
                slot_list = parsed;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown flag: {}", other);
                return usage();
            }
            other => {
                if trace_path.is_some() {
                    eprintln!("unexpected extra argument: {}", other);
                    return usage();
                }
                trace_path = Some(other.to_string());
            }
        }
        i += 1;
    }

    let Some(trace_path) = trace_path else {
        return usage();
    };
    let records = match read_trace_jsonl(Path::new(&trace_path)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("failed to read trace {}: {}", trace_path, e);
            return ExitCode::from(1);
        }
    };
    if records.is_empty() {
        eprintln!("trace {} has 0 records", trace_path);
        return ExitCode::from(1);
    }

    let num_layers = records.iter().map(|r| r.layer).max().unwrap_or(0) + 1;
    let total_lookups: u64 = records.iter().map(|r| r.experts.len() as u64).sum();

    // Oracle global marginal frequency per layer
    let mut marginal: Vec<HashMap<u32, u64>> = vec![HashMap::new(); num_layers];
    for rec in &records {
        for &e in &rec.experts {
            *marginal[rec.layer].entry(e).or_insert(0) += 1;
        }
    }

    println!(
        "trace: {} (records={}, layers={}, expert_lookups={})",
        trace_path,
        records.len(),
        num_layers,
        total_lookups
    );

    for &slots in &slot_list {
        let mut lru_layers: Vec<ExpertCache> =
            (0..num_layers).map(|_| ExpertCache::new(slots)).collect();
        let mut adaptive_layers: Vec<AdaptiveExpertCache> = (0..num_layers)
            .map(|_| AdaptiveExpertCache::new(slots))
            .collect();

        let static_top: Vec<HashSet<u32>> = marginal
            .iter()
            .map(|counts| {
                let mut pairs: Vec<(u32, u64)> = counts.iter().map(|(&e, &c)| (e, c)).collect();
                pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                pairs.into_iter().take(slots).map(|(e, _)| e).collect()
            })
            .collect();

        let mut static_hits = 0u64;
        for rec in &records {
            let l = rec.layer;
            for &e in &rec.experts {
                if !lru_layers[l].contains(e) {
                    lru_layers[l].insert(e);
                }
                adaptive_layers[l].access(e);
                if static_top[l].contains(&e) {
                    static_hits += 1;
                }
            }
        }

        let lru_hits: u64 = lru_layers.iter().map(|c| c.hits).sum();
        let adaptive_hits: u64 = adaptive_layers.iter().map(|c| c.hits).sum();
        let pct = |h: u64| (h as f64) * 100.0 / (total_lookups.max(1) as f64);

        println!(
            "slots={:>2}: Plain LRU = {:>6.2}% ({}/{}) | Basalt Adaptive = {:>6.2}% ({}/{}) | Static Top-N (oracle) = {:>6.2}% ({}/{})",
            slots,
            pct(lru_hits),
            lru_hits,
            total_lookups,
            pct(adaptive_hits),
            adaptive_hits,
            total_lookups,
            pct(static_hits),
            static_hits,
            total_lookups
        );
    }

    ExitCode::SUCCESS
}

fn trace_cmd(args: &[String]) -> ExitCode {
    let mut shard1: Option<String> = None;
    let mut prompt = DEFAULT_PROMPT.to_string();
    let mut n_predict = 200usize;
    let mut out_path: Option<String> = None;
    let mut predictor_path: Option<String> = None;
    let mut cache_slots: Option<usize> = None;
    let mut prefetch_k = 24usize;
    let mut static_hot_slots = 0usize;
    let mut ram_warm_slots = 0usize;
    let mut enable_profile = false;
    let mut enable_mtp = false;
    let mut mtp_draft_vocab = 0usize;
    let mut enable_cuda = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--prompt requires a value");
                    return usage();
                };
                prompt = val.clone();
            }
            "--n-predict" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--n-predict requires a value");
                    return usage();
                };
                n_predict = match val.parse() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!("invalid --n-predict value: {}", val);
                        return usage();
                    }
                };
            }
            "--out" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--out requires a value");
                    return usage();
                };
                out_path = Some(val.clone());
            }
            "--predictor" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--predictor requires a value");
                    return usage();
                };
                predictor_path = Some(val.clone());
            }
            "--cache-slots" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--cache-slots requires a value");
                    return usage();
                };
                cache_slots = match val.parse() {
                    Ok(n) => Some(n),
                    Err(_) => {
                        eprintln!("invalid --cache-slots value: {}", val);
                        return usage();
                    }
                };
            }
            "--prefetch-k" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--prefetch-k requires a value");
                    return usage();
                };
                prefetch_k = match val.parse() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!("invalid --prefetch-k value: {}", val);
                        return usage();
                    }
                };
            }
            "--static-hot-slots" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--static-hot-slots requires a value");
                    return usage();
                };
                static_hot_slots = match val.parse() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!("invalid --static-hot-slots value: {}", val);
                        return usage();
                    }
                };
            }
            "--ram-warm-slots" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--ram-warm-slots requires a value");
                    return usage();
                };
                ram_warm_slots = match val.parse() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!("invalid --ram-warm-slots value: {}", val);
                        return usage();
                    }
                };
            }
            "--profile" => {
                enable_profile = true;
            }
            "--mtp" => {
                enable_mtp = true;
            }
            "--mtp-draft-vocab" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--mtp-draft-vocab requires a value");
                    return usage();
                };
                mtp_draft_vocab = match val.parse() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!("invalid --mtp-draft-vocab value: {}", val);
                        return usage();
                    }
                };
            }
            "--cuda" => {
                enable_cuda = true;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown flag: {}", other);
                return usage();
            }
            other => {
                if shard1.is_some() {
                    eprintln!("unexpected extra argument: {}", other);
                    return usage();
                }
                shard1 = Some(other.to_string());
            }
        }
        i += 1;
    }

    let Some(shard1) = shard1 else {
        return usage();
    };

    let load_start = Instant::now();
    let model = match Qwen4Model::load(Path::new(&shard1)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("failed to load model {}: {}", shard1, e);
            return ExitCode::from(1);
        }
    };
    println!(
        "loaded {} ({} shards, {} tensors) in {:.2}s",
        shard1,
        model.mmap.shard_count(),
        model.mmap.tensor_count(),
        load_start.elapsed().as_secs_f64()
    );

    let predictor = match &predictor_path {
        Some(p) => match ExpertTransitionPredictor::load_json(Path::new(p)) {
            Ok(pred) => {
                println!(
                    "loaded predictor {} ({} observations)",
                    p, pred.observations
                );
                Some(Arc::new(pred))
            }
            Err(e) => {
                eprintln!("failed to load predictor {}: {}", p, e);
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    let slots = cache_slots.unwrap_or(if static_hot_slots > 0 || ram_warm_slots > 0 {
        0
    } else if predictor.is_some() {
        if enable_cuda {
            16
        } else {
            32
        }
    } else {
        0
    });
    if static_hot_slots > 0 && !enable_cuda {
        eprintln!("error: --static-hot-slots requires --cuda");
        return ExitCode::from(2);
    }
    if (static_hot_slots > 0 || ram_warm_slots > 0) && predictor.is_none() {
        eprintln!("error: --static-hot-slots / --ram-warm-slots requires --predictor <path>");
        return ExitCode::from(2);
    }
    let use_cache = predictor.is_some() || slots > 0 || static_hot_slots > 0 || ram_warm_slots > 0;
    let effective_out = match out_path {
        Some(p) => Some(p),
        None if !use_cache && !enable_profile && !enable_mtp && !enable_cuda => {
            Some("traces/m1-trace.jsonl".to_string())
        }
        None => None,
    };

    #[cfg(not(feature = "cuda"))]
    if enable_cuda {
        eprintln!(
            "error: --cuda requested, but qwen4-bench was compiled without `--features cuda`.\n\
             Rebuild with: cargo build --release -p qwen4-bench --features cuda"
        );
        return ExitCode::from(1);
    }

    let warm_ram = if ram_warm_slots > 0 {
        let pred = predictor.as_ref().expect("checked predictor is Some");
        let skip_top = if enable_cuda { static_hot_slots } else { 0 };
        match WarmRamExpertCache::preload_from_predictor(
            &model.mmap,
            pred,
            model.hp.num_layers,
            skip_top,
            ram_warm_slots,
        ) {
            Ok(rc) => Some(rc),
            Err(e) => {
                eprintln!("failed to preload warm RAM expert cache: {}", e);
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    let (cache_mgr, cuda_rt): (Option<ExpertCacheManager>, Option<CudaRuntime>) = if enable_cuda {
        let cuda_load_start = Instant::now();
        let rt = match CudaRuntime::load(
            Arc::clone(&model.mmap),
            predictor,
            model.hp.num_layers,
            model.hp.hidden_size,
            model.hp.expert_ff_len,
            model.hp.expert_count,
            slots,
            prefetch_k,
            static_hot_slots,
        ) {
            Ok(rt) => rt,
            Err(e) => {
                eprintln!("failed to initialize CUDA runtime: {}", e);
                return ExitCode::from(1);
            }
        };
        println!(
            "CUDA ready in {:.2}s (gpu_cache_slots={}, static_hot_slots={}, ram_warm_slots={})",
            cuda_load_start.elapsed().as_secs_f64(),
            slots,
            static_hot_slots,
            ram_warm_slots,
        );
        (None, Some(rt))
    } else {
        let mgr = if use_cache && warm_ram.is_none() {
            Some(ExpertCacheManager::new(
                Arc::clone(&model.mmap),
                predictor,
                model.hp.num_layers,
                model.hp.hidden_size,
                model.hp.expert_ff_len,
                slots,
                prefetch_k,
            ))
        } else {
            None
        };
        (mgr, None)
    };

    #[cfg(not(feature = "cuda"))]
    let cache_mgr = if use_cache && warm_ram.is_none() {
        Some(ExpertCacheManager::new(
            Arc::clone(&model.mmap),
            predictor,
            model.hp.num_layers,
            model.hp.hidden_size,
            model.hp.expert_ff_len,
            slots,
            prefetch_k,
        ))
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    let gen_res = if enable_mtp {
        model.generate_greedy_mtp_with_draft_vocab(
            &prompt,
            n_predict,
            effective_out.as_deref().map(Path::new),
            cache_mgr.as_ref(),
            warm_ram.as_ref(),
            cuda_rt.as_ref(),
            enable_profile,
            mtp_draft_vocab,
        )
    } else {
        model.generate_greedy_with_cuda_and_ram(
            &prompt,
            n_predict,
            effective_out.as_deref().map(Path::new),
            cache_mgr.as_ref(),
            warm_ram.as_ref(),
            cuda_rt.as_ref(),
            enable_profile,
        )
    };

    #[cfg(not(feature = "cuda"))]
    let gen_res = if enable_mtp {
        model.generate_greedy_mtp_with_draft_vocab(
            &prompt,
            n_predict,
            effective_out.as_deref().map(Path::new),
            cache_mgr.as_ref(),
            warm_ram.as_ref(),
            None,
            enable_profile,
            mtp_draft_vocab,
        )
    } else {
        model.generate_greedy_with_cuda_and_ram(
            &prompt,
            n_predict,
            effective_out.as_deref().map(Path::new),
            cache_mgr.as_ref(),
            warm_ram.as_ref(),
            None,
            enable_profile,
        )
    };
    let stats = match gen_res {
        Ok(s) => s,
        Err(e) => {
            eprintln!("generation failed: {}", e);
            return ExitCode::from(1);
        }
    };

    println!("prompt tokens: {}", stats.prompt_tokens);
    println!("generated tokens: {}", stats.generated_tokens);
    println!("prompt tok/s: {:.2}", stats.prompt_tok_s);
    println!("decode tok/s: {:.2}", stats.decode_tok_s);
    if enable_mtp {
        println!("mtp draft vocab: {}", if mtp_draft_vocab == 0 { "full".to_string() } else { mtp_draft_vocab.to_string() });
        println!("mtp drafted: {}", stats.mtp_drafted);
        println!("mtp accepted: {}", stats.mtp_accepted);
        println!("mtp accept rate: {:.2}%", stats.mtp_accept_rate * 100.0);
    }
    if let Some(ref prof) = stats.profile {
        let total_ms = prof.embed_ple_ms
            + prof.gdn_ms
            + prof.qsa_ms
            + prof.hc_ms
            + prof.moe_router_ms
            + prof.moe_experts_ms
            + prof.moe_shared_ms
            + prof.lm_head_ms
            + prof.mtp_ms;
        let denom = if total_ms > 0.0 { total_ms } else { 1.0 };
        let toks = prof.tokens_profiled.max(1) as f64;
        println!(
            "profile (tokens={} total_ms={:.2} avg_ms_per_tok={:.2}):",
            prof.tokens_profiled,
            total_ms,
            total_ms / toks
        );
        for (name, ms) in [
            ("embed_ple_ms", prof.embed_ple_ms),
            ("gdn_ms", prof.gdn_ms),
            ("qsa_ms", prof.qsa_ms),
            ("hc_ms", prof.hc_ms),
            ("moe_router_ms", prof.moe_router_ms),
            ("moe_experts_ms", prof.moe_experts_ms),
            ("moe_shared_ms", prof.moe_shared_ms),
            ("lm_head_ms", prof.lm_head_ms),
        ] {
            println!(
                "  {:<15} total={:8.2} ms  avg={:7.2} ms/tok  ({:5.1}%)",
                name,
                ms,
                ms / toks,
                (ms / denom) * 100.0
            );
        }
        if prof.mtp_ms > 0.0 {
            println!(
                "  {:<15} total={:8.2} ms  avg={:7.2} ms/tok  ({:5.1}%)",
                "mtp_ms",
                prof.mtp_ms,
                prof.mtp_ms / toks,
                (prof.mtp_ms / denom) * 100.0
            );
        }
    }
    #[cfg(feature = "cuda")]
    let vram_hits_misses = cuda_rt.as_ref().and_then(|rt| {
        rt.static_cache.as_ref().map(|sc| {
            let (slots_used, hits, misses, hit_rate) = sc.stats();
            println!(
                "static gpu cache stats: slots_used={} hits={} misses={} hit_rate={:.2}%",
                slots_used,
                hits,
                misses,
                hit_rate * 100.0,
            );
            (hits, misses)
        })
    });
    #[cfg(not(feature = "cuda"))]
    let vram_hits_misses: Option<(u64, u64)> = None;

    #[cfg(feature = "cuda")]
    if let Some(ref rt) = cuda_rt {
        if let Some(ref gpu_cache) = rt.expert_cache {
            let (cstats, prefetched) = gpu_cache.aggregate_stats();
            println!(
                "cuda cache stats: slots_used={} hits={} misses={} hit_rate={:.2}% prefetched={}",
                cstats.slots_used,
                cstats.hits,
                cstats.misses,
                cstats.hit_rate * 100.0,
                prefetched
            );
        }
    }
    if let Some(ref rc) = warm_ram {
        let (ram_slots, ram_hits, cold_misses, ram_bytes) = rc.stats();
        println!(
            "warm ram cache stats: slots_used={} ram_mib={:.2} hits={} cold_misses={}",
            ram_slots,
            (ram_bytes as f64) / (1024.0 * 1024.0),
            ram_hits,
            cold_misses
        );
        let t1_hits = vram_hits_misses.map(|(h, _)| h).unwrap_or(0);
        let total = t1_hits + ram_hits + cold_misses;
        let pct = |n: u64| -> f64 {
            if total == 0 {
                0.0
            } else {
                (n as f64) * 100.0 / (total as f64)
            }
        };
        println!("3-tier expert breakdown (total={}):", total);
        println!("  tier1 VRAM hits: {:>6} ({:.2}%)", t1_hits, pct(t1_hits));
        println!("  tier2 RAM hits:  {:>6} ({:.2}%)", ram_hits, pct(ram_hits));
        println!(
            "  tier3 SSD/mmap:  {:>6} ({:.2}%)",
            cold_misses,
            pct(cold_misses)
        );
    }
    if let Some(ref mgr) = cache_mgr {
        let (cstats, prefetched) = mgr.aggregate_stats();
        println!(
            "cache stats: slots_used={} hits={} misses={} hit_rate={:.2}% prefetched={}",
            cstats.slots_used,
            cstats.hits,
            cstats.misses,
            cstats.hit_rate * 100.0,
            prefetched
        );
    }
    if let Some(ref p) = effective_out {
        println!("trace file: {}", p);
    }
    println!("generated text: {:?}", stats.generated_text);
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("inspect") => inspect(&args[2..]),
        Some("bench") => bench(&args[2..]),
        Some("train-predictor") => train_predictor(&args[2..]),
        Some("compare-cache") => compare_cache(&args[2..]),
        Some("trace") => trace_cmd(&args[2..]),
        _ => usage(),
    }
}
