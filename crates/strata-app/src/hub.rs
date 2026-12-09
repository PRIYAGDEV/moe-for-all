//! Full Hugging Face Model Hub Client (Live Search, Trending/Downloads/Likes/Recent,
//! Recursive Tree GGUF Quant Grouping, Hardware Fit Badges, Resumable Multi-Shard
//! Downloader, and Auto-Fetch Turbo Runtime).

use eframe::egui;
use qwen4_engine::registry::HardwareProfile;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Hardware fit badge tier for a GGUF model on the current machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitLevel {
    FitsVram,
    HybridMoe,
    TooLarge,
}

/// Evaluate whether a model of `size_bytes` (`is_moe`) fits in VRAM, runs
/// cleanly via Hybrid MoE / RAM offload, or exceeds host memory capacity.
pub fn evaluate_fit(size_bytes: u64, is_moe: bool, hw: &HardwareProfile) -> (FitLevel, String) {
    let size_mib = size_bytes / (1024 * 1024);
    let size_gb = size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let vram_cap_mib = if hw.vram_free_mib > 0 {
        (hw.vram_free_mib as f64 * 0.90) as u64
    } else {
        (hw.vram_total_mib as f64 * 0.85) as u64
    };

    if hw.vram_total_mib > 0 && size_mib + 512 <= vram_cap_mib {
        return (
            FitLevel::FitsVram,
            format!(
                "Fits VRAM ({:.1} GB <= {:.1} GB free)",
                size_gb,
                hw.vram_free_mib as f64 / 1024.0
            ),
        );
    }

    let combined_mib = hw.ram_total_mib + hw.vram_total_mib;
    let hybrid_limit_mib = if is_moe {
        (combined_mib as f64 * 1.65) as u64
    } else {
        hw.ram_total_mib
    };

    if is_moe && hw.ram_total_mib >= 12 * 1024 && size_mib <= hybrid_limit_mib {
        return (
            FitLevel::HybridMoe,
            format!("Hybrid MoE ({:.1} GB via VRAM + mmap)", size_gb),
        );
    }

    if !is_moe && size_mib <= hw.ram_total_mib {
        return (
            FitLevel::HybridMoe,
            format!("CPU/RAM Offload ({:.1} GB)", size_gb),
        );
    }

    (
        FitLevel::TooLarge,
        format!(
            "Too Large ({:.1} GB > {:.1} GB RAM+VRAM)",
            size_gb,
            combined_mib as f64 / 1024.0
        ),
    )
}

/// Sort order for Hugging Face Hub queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfSort {
    Trending,
    Downloads,
    Likes,
    Recent,
}

impl HfSort {
    pub fn api_param(self) -> &'static str {
        match self {
            HfSort::Trending => "trendingScore",
            HfSort::Downloads => "downloads",
            HfSort::Likes => "likes",
            HfSort::Recent => "lastModified",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            HfSort::Trending => "Trending",
            HfSort::Downloads => "Downloads",
            HfSort::Likes => "Likes",
            HfSort::Recent => "Recent",
        }
    }
}

/// Curated starter model recommendation in the Model Hub.
#[derive(Debug, Clone)]
pub struct CatalogModel {
    pub title: &'static str,
    pub repo_id: &'static str,
    pub quant_hint: &'static str,
    pub approx_bytes: u64,
    pub is_moe: bool,
    pub summary: &'static str,
}

pub fn curated_catalog() -> Vec<CatalogModel> {
    const GB: u64 = 1024 * 1024 * 1024;
    vec![
        CatalogModel {
            title: "Qwen4-35B-A3B (UD-IQ3_XXS)",
            repo_id: "unsloth/Qwen4-35B-A3B-GGUF",
            quant_hint: "UD-IQ3_XXS",
            approx_bytes: (28.7 * GB as f64) as u64,
            is_moe: true,
            summary: "35B total / 3B active MoE with PLE & MTP — hybrid VRAM+RAM flag bearer.",
        },
        CatalogModel {
            title: "Qwen3-30B-A3B (Q4_K_M)",
            repo_id: "unsloth/Qwen3-30B-A3B-GGUF",
            quant_hint: "Q4_K_M",
            approx_bytes: (18.6 * GB as f64) as u64,
            is_moe: true,
            summary: "30B / 3B active MoE — fast coding & reasoning with low active compute.",
        },
        CatalogModel {
            title: "Qwen2.5-Coder-7B-Instruct (Q4_K_M)",
            repo_id: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
            quant_hint: "Q4_K_M",
            approx_bytes: (4.7 * GB as f64) as u64,
            is_moe: false,
            summary: "Compact 7B coding specialist that fits cleanly inside 6 GB VRAM.",
        },
        CatalogModel {
            title: "Meta-Llama-3.1-8B-Instruct (Q4_K_M)",
            repo_id: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            quant_hint: "Q4_K_M",
            approx_bytes: (4.9 * GB as f64) as u64,
            is_moe: false,
            summary: "General-purpose 8B Llama 3.1 Instruct quantized for fast local GPU decode.",
        },
        CatalogModel {
            title: "DeepSeek-R1-Distill-Qwen-7B (Q4_K_M)",
            repo_id: "unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
            quant_hint: "Q4_K_M",
            approx_bytes: (4.7 * GB as f64) as u64,
            is_moe: false,
            summary: "Step-by-step reasoning 7B dense model fitting inside 6 GB VRAM.",
        },
    ]
}

/// Model card returned from the Hugging Face `/api/models` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfModelCard {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    pub tags: Vec<String>,
    pub is_gguf: bool,
    pub gated: bool,
    pub is_moe_guess: bool,
}

/// One grouped downloadable quantization (collapsing multi-shard splits into 1 entry).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfQuantOption {
    pub label: String,
    pub quant_label: String,
    pub repo_id: String,
    pub files: Vec<String>,
    pub total_bytes: u64,
    pub is_moe: bool,
}

/// Async events emitted by Model Hub browse, quant-inspect, download, and runtime fetch tasks.
#[derive(Debug, Clone)]
pub enum HubEvent {
    BrowseDone(Result<Vec<HfModelCard>, String>),
    RepoQuantsDone {
        repo_id: String,
        result: Result<Vec<HfQuantOption>, String>,
    },
    DownloadProgress {
        label: String,
        downloaded_bytes: u64,
        total_bytes: u64,
        speed_mbps: f64,
    },
    DownloadFinished(Result<PathBuf, String>),
    RuntimeFetchStatus(String),
    RuntimeFetchFinished(Result<PathBuf, String>),
}

/// Return `%LOCALAPPDATA%\MoEForAll\runtimes` (or `./runtimes` fallback).
pub fn runtime_install_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("MoEForAll")
        .join("runtimes")
}

/// Format integer counts compactly (e.g. `42100` -> `"42.1k"`, `1250000` -> `"1.2M"`).
pub fn format_compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format!("{}", n)
    }
}

/// Background controller for Model Hub browsing, resumable downloads, and runtime fetch.
pub struct HubWorker {
    event_rx: Receiver<HubEvent>,
    event_tx: Sender<HubEvent>,
    cancel_download: Arc<AtomicBool>,
    active_job: Option<JoinHandle<()>>,
}

impl HubWorker {
    pub fn new() -> Self {
        let (event_tx, event_rx) = mpsc::channel();
        Self {
            event_rx,
            event_tx,
            cancel_download: Arc::new(AtomicBool::new(false)),
            active_job: None,
        }
    }

    pub fn drain_events(&self) -> Vec<HubEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.event_rx.try_recv() {
            out.push(ev);
        }
        out
    }

    pub fn cancel(&self) {
        self.cancel_download.store(true, Ordering::Relaxed);
    }

    pub fn start_browse(
        &self,
        ctx: egui::Context,
        query: String,
        sort: HfSort,
        gguf_only: bool,
        limit: usize,
        hf_token: Option<String>,
    ) {
        let tx = self.event_tx.clone();
        thread::spawn(move || {
            let res = browse_hf_models(&query, sort, gguf_only, limit, hf_token.as_deref());
            let _ = tx.send(HubEvent::BrowseDone(res));
            ctx.request_repaint();
        });
    }

    pub fn start_list_repo(
        &self,
        ctx: egui::Context,
        repo_id: String,
        is_moe_hint: bool,
        hf_token: Option<String>,
    ) {
        let tx = self.event_tx.clone();
        thread::spawn(move || {
            let res = list_hf_repo_ggufs(&repo_id, is_moe_hint, hf_token.as_deref());
            let _ = tx.send(HubEvent::RepoQuantsDone {
                repo_id,
                result: res,
            });
            ctx.request_repaint();
        });
    }

    pub fn start_download(
        &mut self,
        ctx: egui::Context,
        group: HfQuantOption,
        models_root: PathBuf,
        hf_token: Option<String>,
    ) {
        self.cancel_download.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.cancel_download);
        let tx = self.event_tx.clone();
        self.active_job = Some(thread::spawn(move || {
            let res = download_hf_group(
                &group,
                &models_root,
                hf_token.as_deref(),
                &cancel,
                &tx,
                &ctx,
            );
            let _ = tx.send(HubEvent::DownloadFinished(res));
            ctx.request_repaint();
        }));
    }

    pub fn start_runtime_fetch(&mut self, ctx: egui::Context, has_nvidia_gpu: bool) {
        self.cancel_download.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.cancel_download);
        let tx = self.event_tx.clone();
        self.active_job = Some(thread::spawn(move || {
            let res = auto_fetch_turbo_runtime(has_nvidia_gpu, &cancel, &tx, &ctx);
            let _ = tx.send(HubEvent::RuntimeFetchFinished(res));
            ctx.request_repaint();
        }));
    }
}

impl Drop for HubWorker {
    fn drop(&mut self) {
        self.cancel_download.store(true, Ordering::Relaxed);
        if let Some(h) = self.active_job.take() {
            let _ = h.join();
        }
    }
}

fn run_curl_stdout(args: &[String]) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new("curl.exe");
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to execute curl.exe: {}", e))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("curl.exe failed ({}): {}", out.status, err.trim()));
    }
    Ok(out.stdout)
}

fn url_encode_query(q: &str) -> String {
    let mut out = String::with_capacity(q.len());
    for b in q.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => out.push(b as char),
            b' ' => out.push_str("%20"),
            other => out.push_str(&format!("%{:02X}", other)),
        }
    }
    out
}

/// Build the live Hugging Face `/api/models` query URL cleanly.
pub fn build_hf_search_url(query: &str, sort: HfSort, gguf_only: bool, limit: usize) -> String {
    let mut url = format!(
        "https://huggingface.co/api/models?sort={}&direction=-1&limit={}",
        sort.api_param(),
        limit.max(1)
    );
    let q = query.trim();
    if !q.is_empty() {
        url.push_str("&search=");
        url.push_str(&url_encode_query(q));
    }
    if gguf_only {
        url.push_str("&filter=gguf");
    }
    url
}

/// Parse a Hugging Face `/api/models` JSON response into `HfModelCard`s.
pub fn parse_hf_models_json(raw: &[u8]) -> Result<Vec<HfModelCard>, String> {
    let val: Value =
        serde_json::from_slice(raw).map_err(|e| format!("invalid HF search JSON: {}", e))?;
    let arr = val
        .as_array()
        .ok_or_else(|| "HF search response was not an array".to_string())?;
    let mut cards = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(repo_id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let tags: Vec<String> = item
            .get("tags")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|t| t.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let lower = repo_id.to_ascii_lowercase();
        let is_gguf = tags.iter().any(|t| t.eq_ignore_ascii_case("gguf")) || lower.contains("gguf");
        let gated = match item.get("gated") {
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) => !s.eq_ignore_ascii_case("false") && !s.is_empty(),
            _ => false,
        };
        let is_moe_guess = lower.contains("a3b")
            || lower.contains("moe")
            || lower.contains("mixtral")
            || tags.iter().any(|t| t.eq_ignore_ascii_case("moe"));
        cards.push(HfModelCard {
            repo_id: repo_id.to_string(),
            downloads: item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0),
            likes: item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0),
            tags,
            is_gguf,
            gated,
            is_moe_guess,
        });
    }
    Ok(cards)
}

/// Browse or search live Hugging Face models via `curl.exe`.
pub fn browse_hf_models(
    query: &str,
    sort: HfSort,
    gguf_only: bool,
    limit: usize,
    hf_token: Option<&str>,
) -> Result<Vec<HfModelCard>, String> {
    let url = build_hf_search_url(query, sort, gguf_only, limit);
    let mut args = vec!["-sL".to_string(), "--fail".to_string()];
    if let Some(tok) = hf_token.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        args.push("-H".to_string());
        args.push(format!("Authorization: Bearer {}", tok));
    }
    args.push(url);
    let raw = run_curl_stdout(&args)?;
    parse_hf_models_json(&raw)
}

fn parse_split_suffix(filename: &str) -> Option<(String, usize)> {
    let stem = filename.strip_suffix(".gguf")?;
    let (prefix_and_part, total_str) = stem.rsplit_once("-of-")?;
    if total_str.is_empty() || !total_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (base, part_str) = prefix_and_part.rsplit_once('-')?;
    if part_str.is_empty() || !part_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let part = part_str.parse::<usize>().ok()?;
    Some((format!("{}.gguf", base), part))
}

fn extract_quant_label(canonical: &str) -> String {
    let file_name = Path::new(canonical)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(canonical);
    let stem = file_name.strip_suffix(".gguf").unwrap_or(file_name);
    let parts: Vec<&str> = stem.split(['-', '.']).filter(|s| !s.is_empty()).collect();
    if let Some(idx) = parts.iter().rposition(|p| {
        let u = p.to_ascii_uppercase();
        u.starts_with('Q')
            || u.starts_with("IQ")
            || u == "BF16"
            || u == "F16"
            || u == "F32"
            || u.starts_with("TQ")
            || u.starts_with("MXFP")
    }) {
        if idx > 0 && parts[idx - 1].eq_ignore_ascii_case("UD") {
            return format!("UD-{}", parts[idx]);
        }
        return parts[idx].to_string();
    }
    stem.to_string()
}

/// Group raw `(rel_path, size_bytes)` GGUF entries from a repo into sorted `HfQuantOption`s,
/// collapsing multi-shard splits (`*-00001-of-00002.gguf` + `*-00002-of-00002.gguf`) into 1 entry.
pub fn group_repo_gguf_entries(
    repo_id: &str,
    entries: &[(String, u64)],
    is_moe_hint: bool,
) -> Vec<HfQuantOption> {
    let mut grouped: BTreeMap<String, Vec<(usize, String, u64)>> = BTreeMap::new();
    for (rel_path, size) in entries {
        if !rel_path.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        if let Some((canonical, part)) = parse_split_suffix(rel_path) {
            grouped
                .entry(canonical)
                .or_default()
                .push((part, rel_path.clone(), *size));
        } else {
            grouped
                .entry(rel_path.clone())
                .or_default()
                .push((1, rel_path.clone(), *size));
        }
    }

    let lower_repo = repo_id.to_ascii_lowercase();
    let moe = is_moe_hint
        || lower_repo.contains("a3b")
        || lower_repo.contains("moe")
        || lower_repo.contains("mixtral");

    let mut out = Vec::with_capacity(grouped.len());
    for (canonical, mut shards) in grouped {
        shards.sort_by_key(|(p, _, _)| *p);
        let total_bytes: u64 = shards.iter().map(|(_, _, sz)| *sz).sum();
        let files: Vec<String> = shards.into_iter().map(|(_, f, _)| f).collect();
        let quant_label = extract_quant_label(&canonical);
        let short_name = Path::new(&canonical)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&canonical);
        let label = if files.len() > 1 {
            format!("{} ({} shards)", short_name, files.len())
        } else {
            short_name.to_string()
        };
        out.push(HfQuantOption {
            label,
            quant_label,
            repo_id: repo_id.to_string(),
            files,
            total_bytes,
            is_moe: moe,
        });
    }
    out
}

pub fn list_hf_repo_ggufs(
    repo_id: &str,
    is_moe: bool,
    hf_token: Option<&str>,
) -> Result<Vec<HfQuantOption>, String> {
    let clean_repo = repo_id.trim().trim_matches('/');
    if !clean_repo.contains('/') {
        return Err("Enter a Hugging Face repo ID like 'owner/model-GGUF'".to_string());
    }

    let auth_header = hf_token
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|tok| format!("Authorization: Bearer {}", tok));

    // Prefer recursive tree API so sharded GGUFs in subdirectories (e.g. Q4_K_M/model-00001-of-00002.gguf) appear with sizes.
    let tree_url = format!(
        "https://huggingface.co/api/models/{}/tree/main?recursive=true",
        clean_repo
    );
    let mut tree_args = vec!["-sL".to_string(), "--fail".to_string()];
    if let Some(ref h) = auth_header {
        tree_args.push("-H".to_string());
        tree_args.push(h.clone());
    }
    tree_args.push(tree_url);

    if let Ok(raw_tree) = run_curl_stdout(&tree_args) {
        if let Ok(Value::Array(items)) = serde_json::from_slice::<Value>(&raw_tree) {
            let mut files = Vec::new();
            for item in items {
                let is_file = item
                    .get("type")
                    .and_then(|v| v.as_str())
                    .map(|t| t == "file")
                    .unwrap_or(true);
                if !is_file {
                    continue;
                }
                let Some(path) = item.get("path").and_then(|v| v.as_str()) else {
                    continue;
                };
                if !path.to_ascii_lowercase().ends_with(".gguf") {
                    continue;
                }
                let size = item
                    .get("lfs")
                    .and_then(|l| l.get("size"))
                    .and_then(|v| v.as_u64())
                    .or_else(|| item.get("size").and_then(|v| v.as_u64()))
                    .unwrap_or(0);
                files.push((path.to_string(), size));
            }
            return Ok(group_repo_gguf_entries(clean_repo, &files, is_moe));
        }
    }

    // Fallback to model blobs endpoint
    let model_url = format!("https://huggingface.co/api/models/{}?blobs=true", clean_repo);
    let mut model_args = vec!["-sL".to_string(), "--fail".to_string()];
    if let Some(ref h) = auth_header {
        model_args.push("-H".to_string());
        model_args.push(h.clone());
    }
    model_args.push(model_url);

    let raw = run_curl_stdout(&model_args)?;
    let val: Value =
        serde_json::from_slice(&raw).map_err(|e| format!("invalid HF repo JSON: {}", e))?;
    let siblings = val
        .get("siblings")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "HF repo has no file list".to_string())?;

    let mut files = Vec::new();
    for s in siblings {
        let Some(name) = s.get("rfilename").and_then(|v| v.as_str()) else {
            continue;
        };
        if !name.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let size = s
            .get("size")
            .and_then(|v| v.as_u64())
            .or_else(|| s.get("lfs").and_then(|l| l.get("size")).and_then(|v| v.as_u64()))
            .unwrap_or(0);
        files.push((name.to_string(), size));
    }
    Ok(group_repo_gguf_entries(clean_repo, &files, is_moe))
}

#[allow(clippy::too_many_arguments)]
fn download_resumable_file(
    url: &str,
    dest: &Path,
    label: &str,
    prior_bytes: u64,
    total_bytes: u64,
    hf_token: Option<&str>,
    cancel: &AtomicBool,
    tx: &Sender<HubEvent>,
    ctx: &egui::Context,
) -> Result<u64, String> {
    let mut cmd = Command::new("curl.exe");
    cmd.arg("-L")
        .arg("-C")
        .arg("-")
        .arg("--fail")
        .arg("-sS");
    if let Some(tok) = hf_token.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        cmd.arg("-H").arg(format!("Authorization: Bearer {}", tok));
    }
    cmd.arg("-o")
        .arg(dest)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch curl.exe: {}", e))?;
    let initial_cur = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    let t_start = Instant::now();

    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Download cancelled (partial progress saved for resume).".to_string());
        }
        let cur = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
        let delta = cur.saturating_sub(initial_cur);
        let secs = t_start.elapsed().as_secs_f64();
        let speed_mbps = if secs > 0.2 {
            (delta as f64 / (1024.0 * 1024.0)) / secs
        } else {
            0.0
        };
        let _ = tx.send(HubEvent::DownloadProgress {
            label: label.to_string(),
            downloaded_bytes: prior_bytes + cur,
            total_bytes,
            speed_mbps,
        });
        ctx.request_repaint();

        match child.try_wait() {
            Ok(Some(status)) => {
                if status.success() {
                    let final_sz = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
                    return Ok(final_sz);
                }
                let mut err_msg = String::new();
                if let Some(mut se) = child.stderr.take() {
                    use std::io::Read;
                    let _ = se.read_to_string(&mut err_msg);
                }
                return Err(format!("curl exited {}: {}", status, err_msg.trim()));
            }
            Ok(None) => thread::sleep(Duration::from_millis(250)),
            Err(e) => return Err(format!("curl wait error: {}", e)),
        }
    }
}

fn download_hf_group(
    group: &HfQuantOption,
    models_root: &Path,
    hf_token: Option<&str>,
    cancel: &AtomicBool,
    tx: &Sender<HubEvent>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let slug = group.repo_id.replace('/', "--");
    let target_dir = models_root.join(slug);
    std::fs::create_dir_all(&target_dir)
        .map_err(|e| format!("failed to create {}: {}", target_dir.display(), e))?;

    let mut prior_bytes = 0u64;
    for (idx, rel) in group.files.iter().enumerate() {
        let file_name = Path::new(rel)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf");
        let dest = target_dir.join(file_name);
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            group.repo_id, rel
        );
        let lbl = format!("{} [{}/{}]", group.label, idx + 1, group.files.len());
        let got = download_resumable_file(
            &url,
            &dest,
            &lbl,
            prior_bytes,
            group.total_bytes,
            hf_token,
            cancel,
            tx,
            ctx,
        )?;
        prior_bytes += got;
    }
    Ok(target_dir)
}

fn auto_fetch_turbo_runtime(
    has_nvidia_gpu: bool,
    cancel: &AtomicBool,
    tx: &Sender<HubEvent>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let emit_status = |msg: &str| {
        let _ = tx.send(HubEvent::RuntimeFetchStatus(msg.to_string()));
        ctx.request_repaint();
    };

    emit_status("Querying latest llama.cpp release...");
    let raw = run_curl_stdout(&[
        "-sL".to_string(),
        "--fail".to_string(),
        "-H".to_string(),
        "User-Agent: MoE-For-All".to_string(),
        "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest".to_string(),
    ])?;
    let val: Value =
        serde_json::from_slice(&raw).map_err(|e| format!("invalid GitHub release JSON: {}", e))?;
    let assets = val
        .get("assets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "release JSON missing assets".to_string())?;

    let mut urls: Vec<(String, String, u64)> = Vec::new();
    let find_asset = |pred: &dyn Fn(&str) -> bool| -> Option<(String, String, u64)> {
        for a in assets {
            let Some(name) = a.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            if pred(&name.to_ascii_lowercase()) {
                let url = a
                    .get("browser_download_url")
                    .and_then(|v| v.as_str())?
                    .to_string();
                let sz = a.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                return Some((name.to_string(), url, sz));
            }
        }
        None
    };

    if has_nvidia_gpu {
        if let Some(cuda_zip) = find_asset(&|n| {
            n.ends_with(".zip")
                && n.contains("win-cuda")
                && (n.contains("x64") || n.contains("win64"))
                && !n.starts_with("cudart-")
        }) {
            urls.push(cuda_zip);
        }
        if let Some(cudart_zip) =
            find_asset(&|n| n.ends_with(".zip") && n.starts_with("cudart-") && n.contains("win-cuda"))
        {
            urls.push(cudart_zip);
        }
    }
    if urls.is_empty() {
        if let Some(cpu_zip) =
            find_asset(&|n| n.ends_with(".zip") && n.contains("bin-win-cpu-x64"))
        {
            urls.push(cpu_zip);
        }
    }
    if urls.is_empty() {
        return Err(
            "No matching Windows x64 llama.cpp binary zip found in latest release.".to_string(),
        );
    }

    let install_dir = runtime_install_dir();
    std::fs::create_dir_all(&install_dir)
        .map_err(|e| format!("failed to create {}: {}", install_dir.display(), e))?;
    let total_bytes: u64 = urls.iter().map(|(_, _, sz)| *sz).sum();
    let mut prior = 0u64;

    for (name, url, _) in urls {
        emit_status(&format!("Downloading {}...", name));
        let zip_path = install_dir.join(&name);
        let got = download_resumable_file(
            &url,
            &zip_path,
            &name,
            prior,
            total_bytes,
            None,
            cancel,
            tx,
            ctx,
        )?;
        prior += got;

        emit_status(&format!("Extracting {}...", name));
        let ps_cmd = format!(
            "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
            zip_path.display().to_string().replace('\'', "''"),
            install_dir.display().to_string().replace('\'', "''")
        );
        let mut ps = Command::new("powershell");
        ps.args(["-NoProfile", "-Command", &ps_cmd])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            ps.creation_flags(CREATE_NO_WINDOW);
        }
        let status = ps
            .status()
            .map_err(|e| format!("failed to extract {}: {}", name, e))?;
        if !status.success() {
            return Err(format!("Expand-Archive failed for {} ({})", name, status));
        }
        let _ = std::fs::remove_file(&zip_path);
    }

    let exe_path = install_dir.join("llama-server.exe");
    if exe_path.is_file() {
        Ok(exe_path)
    } else {
        Ok(install_dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluate_fit_classifies_4gb_dense_28gb_moe_and_80gb_on_6gb_vram_16gb_ram() {
        let hw = HardwareProfile {
            gpu_name: Some("NVIDIA GeForce RTX 3050 6GB".to_string()),
            vram_total_mib: 6144,
            vram_free_mib: 5800,
            ram_total_mib: 16384,
            ram_avail_mib: 12000,
            cpu_threads: 16,
            llama_server_path: None,
        };
        const GB: u64 = 1024 * 1024 * 1024;

        let (fit_4g, _) = evaluate_fit(4 * GB, false, &hw);
        assert_eq!(fit_4g, FitLevel::FitsVram);

        let (fit_28g, _) = evaluate_fit((28.7 * GB as f64) as u64, true, &hw);
        assert_eq!(fit_28g, FitLevel::HybridMoe);

        let (fit_80g, _) = evaluate_fit(80 * GB, true, &hw);
        assert_eq!(fit_80g, FitLevel::TooLarge);
    }

    #[test]
    fn build_hf_search_url_formats_trending_and_filtered_queries() {
        assert_eq!(
            build_hf_search_url("", HfSort::Trending, true, 30),
            "https://huggingface.co/api/models?sort=trendingScore&direction=-1&limit=30&filter=gguf"
        );
        assert_eq!(
            build_hf_search_url("qwen 3.5", HfSort::Downloads, false, 20),
            "https://huggingface.co/api/models?sort=downloads&direction=-1&limit=20&search=qwen%203.5"
        );
    }

    #[test]
    fn parse_hf_models_json_parses_cards_tags_and_gated() {
        let raw = br#"[
            {"id":"unsloth/Qwen4-35B-A3B-GGUF","downloads":42100,"likes":512,"tags":["gguf","moe"],"gated":false},
            {"id":"meta-llama/Llama-3.1-8B","downloads":120000,"likes":900,"tags":["transformers"],"gated":"manual"}
        ]"#;
        let cards = parse_hf_models_json(raw).unwrap();
        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0].repo_id, "unsloth/Qwen4-35B-A3B-GGUF");
        assert!(cards[0].is_gguf);
        assert!(cards[0].is_moe_guess);
        assert!(!cards[0].gated);
        assert!(!cards[1].is_gguf);
        assert!(cards[1].gated);
    }

    #[test]
    fn group_repo_gguf_entries_collapses_split_shards_and_extracts_quants() {
        let entries = vec![
            (
                "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf".to_string(),
                12_000_000_000,
            ),
            (
                "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf".to_string(),
                16_700_000_000,
            ),
            (
                "Qwen4-35B-A3B-Q4_K_M.gguf".to_string(),
                21_000_000_000,
            ),
        ];
        let groups = group_repo_gguf_entries("unsloth/Qwen4-35B-A3B-GGUF", &entries, true);
        assert_eq!(groups.len(), 2);

        let q4 = groups.iter().find(|g| g.quant_label == "Q4_K_M").unwrap();
        assert_eq!(q4.files, vec!["Qwen4-35B-A3B-Q4_K_M.gguf"]);
        assert_eq!(q4.total_bytes, 21_000_000_000);

        let iq3 = groups
            .iter()
            .find(|g| g.quant_label == "UD-IQ3_XXS")
            .unwrap();
        assert_eq!(
            iq3.files,
            vec![
                "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
                "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
            ]
        );
        assert_eq!(iq3.total_bytes, 28_700_000_000);
        assert!(iq3.label.contains("2 shards"));
    }
}
