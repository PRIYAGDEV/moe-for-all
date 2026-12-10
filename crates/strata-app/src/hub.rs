//! Full Hugging Face Model Hub Client (Live Search, Trending/Downloads/Likes/Recent,
//! Recursive Tree GGUF Quant Grouping, Hardware Fit Badges, Resumable Multi-Shard
//! Downloader, and Auto-Fetch Turbo Runtime).

use eframe::egui;
use qwen4_engine::registry::HardwareProfile;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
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

/// Return `%LOCALAPPDATA%\MoEForAll\runtimes-prism` (or `./runtimes-prism` fallback).
pub fn prism_runtime_install_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("MoEForAll")
        .join("runtimes-prism")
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

    pub fn start_prism_runtime_fetch(&mut self, ctx: egui::Context, prefer_cuda: bool) {
        self.cancel_download.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.cancel_download);
        let tx = self.event_tx.clone();
        self.active_job = Some(thread::spawn(move || {
            let res = auto_fetch_prism_runtime(prefer_cuda, &cancel, &tx, &ctx);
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

const ALLOWED_DOWNLOAD_HOSTS: &[&str] = &[
    "huggingface.co",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
];
const ALLOWED_API_HOSTS: &[&str] = &[
    "huggingface.co",
    "api.github.com",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
];

/// Validate a Hugging Face repo ID (`owner/repo`, `[A-Za-z0-9._-]+`, no `.`/`..`/`\`/`:`).
pub fn validate_repo_id(repo_id: &str) -> Result<String, String> {
    let clean = repo_id.trim();
    let mut parts = clean.split('/');
    let (Some(owner), Some(repo), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err("Enter a Hugging Face repo ID like 'owner/model-GGUF'".to_string());
    };
    for seg in [owner, repo] {
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || seg.contains("..")
            || !seg
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        {
            return Err(format!(
                "Invalid repo ID '{}': must be 'owner/repo' using [A-Za-z0-9._-]",
                clean
            ));
        }
    }
    Ok(format!("{}/{}", owner, repo))
}

/// Validate that `name` is a single normal path component with no traversal or separators.
pub fn validate_single_filename(name: &str) -> Result<&str, String> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(['/', '\\', ':', '\0'])
    {
        return Err(format!("Unsafe filename '{}'", name));
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(name),
        _ => Err(format!("Filename '{}' is not a single normal component", name)),
    }
}

fn validate_repo_rel_path(rel: &str) -> Result<&str, String> {
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.ends_with('/')
        || rel.contains(['\\', ':', '\0', '?', '#'])
        || rel.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(format!("Unsafe repo file path '{}'", rel));
    }
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg.contains("..") {
            return Err(format!("Unsafe repo file segment in '{}'", rel));
        }
    }
    Ok(rel)
}

fn validate_https_url(url: &str, allowed_hosts: &[&str]) -> Result<(), String> {
    if url.is_empty() || url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("URL contains invalid whitespace or control characters".to_string());
    }
    let Some(rest) = url.strip_prefix("https://") else {
        return Err(format!("Refusing non-HTTPS URL: {}", url));
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err(format!("Invalid URL authority in {}", url));
    }
    let host = match authority.split_once(':') {
        Some((h, port)) => {
            if port.is_empty()
                || !port.bytes().all(|b| b.is_ascii_digit())
                || port.parse::<u16>().is_err()
            {
                return Err(format!("Invalid port in URL {}", url));
            }
            h
        }
        None => authority,
    };
    if !allowed_hosts
        .iter()
        .any(|allowed| host.eq_ignore_ascii_case(allowed))
    {
        return Err(format!("Host '{}' is not in the allowlist", host));
    }
    Ok(())
}

/// Validate a model/runtime download URL (`https://` + allowlisted hosts).
pub fn validate_download_url(url: &str) -> Result<(), String> {
    validate_https_url(url, ALLOWED_DOWNLOAD_HOSTS)
}

/// Format an authorization header config line for `curl.exe --config -`.
pub fn build_curl_auth_config(token: &str) -> Result<String, String> {
    let tok = token.trim();
    if tok.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
        return Err("HF token contains invalid control characters".to_string());
    }
    let escaped = tok.replace('\\', "\\\\").replace('"', "\\\"");
    Ok(format!("header = \"Authorization: Bearer {}\"\n", escaped))
}

/// Validate a single ZIP archive entry path against Zip Slip traversal.
pub fn validate_zip_entry_path(name: &str) -> Result<(), String> {
    if name.is_empty() || name.contains('\0') || name.contains(':') {
        return Err(format!("Unsafe zip entry path '{}'", name));
    }
    if name.starts_with('/') || name.starts_with('\\') {
        return Err(format!("Absolute zip entry path '{}'", name));
    }
    let mut has_normal = false;
    for seg in name.split(['/', '\\']) {
        if seg.is_empty() {
            continue;
        }
        if seg == "." || seg == ".." || seg.contains("..") {
            return Err(format!("Path traversal in zip entry '{}'", name));
        }
        has_normal = true;
    }
    if !has_normal {
        return Err(format!("Invalid zip entry path '{}'", name));
    }
    Ok(())
}

/// Validate all Central Directory entries in a ZIP reader against Zip Slip before extraction.
pub fn validate_zip_reader<R: Read + Seek>(mut reader: R) -> Result<Vec<String>, String> {
    let file_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|e| format!("failed to seek zip end: {}", e))?;
    if file_len < 22 {
        return Err("zip file is too short".to_string());
    }
    let tail_len = file_len.min(65_557) as usize;
    reader
        .seek(SeekFrom::Start(file_len - tail_len as u64))
        .map_err(|e| format!("failed to seek zip EOCD: {}", e))?;
    let mut tail = vec![0u8; tail_len];
    reader
        .read_exact(&mut tail)
        .map_err(|e| format!("failed to read zip tail: {}", e))?;

    let mut eocd_idx = None;
    for i in (0..=tail.len().saturating_sub(22)).rev() {
        if tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            let comment_len = u16::from_le_bytes([tail[i + 20], tail[i + 21]]) as usize;
            if i + 22 + comment_len == tail.len() {
                eocd_idx = Some(i);
                break;
            }
        }
    }
    let i = eocd_idx.ok_or_else(|| "invalid zip: EOCD record not found".to_string())?;
    let disk_no = u16::from_le_bytes([tail[i + 4], tail[i + 5]]);
    let cd_disk = u16::from_le_bytes([tail[i + 6], tail[i + 7]]);
    let total_entries = u16::from_le_bytes([tail[i + 10], tail[i + 11]]);
    let cd_size = u32::from_le_bytes(tail[i + 12..i + 16].try_into().unwrap()) as u64;
    let cd_offset = u32::from_le_bytes(tail[i + 16..i + 20].try_into().unwrap()) as u64;

    if disk_no != 0
        || cd_disk != 0
        || total_entries == 0xFFFF
        || cd_size == 0xFFFF_FFFF
        || cd_offset == 0xFFFF_FFFF
    {
        return Err("unsupported multi-disk or Zip64 archive".to_string());
    }
    if cd_size > 32 * 1024 * 1024 {
        return Err("zip central directory exceeds 32 MiB limit".to_string());
    }
    let eocd_abs = file_len - tail.len() as u64 + i as u64;
    if cd_offset.checked_add(cd_size).is_none_or(|end| end > eocd_abs) {
        return Err("invalid zip central directory bounds".to_string());
    }

    reader
        .seek(SeekFrom::Start(cd_offset))
        .map_err(|e| format!("failed to seek zip central directory: {}", e))?;
    let mut cd = vec![0u8; cd_size as usize];
    reader
        .read_exact(&mut cd)
        .map_err(|e| format!("failed to read zip central directory: {}", e))?;

    let mut names = Vec::with_capacity((total_entries as usize).min(4096));
    let mut pos = 0usize;
    for _ in 0..total_entries {
        if pos + 46 > cd.len() || cd[pos..pos + 4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err("invalid zip central directory entry header".to_string());
        }
        let version_made_by_hi = cd[pos + 5];
        let ext_attr = u32::from_le_bytes(cd[pos + 38..pos + 42].try_into().unwrap());
        if (version_made_by_hi == 3 || version_made_by_hi == 19)
            && ((ext_attr >> 16) & 0o170_000) == 0o120_000
        {
            return Err("refusing zip archive containing Unix symlink".to_string());
        }
        let name_len = u16::from_le_bytes([cd[pos + 28], cd[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd[pos + 30], cd[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd[pos + 32], cd[pos + 33]]) as usize;
        let name_start = pos + 46;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| "zip entry name length overflow".to_string())?;
        let next_pos = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| "zip entry length overflow".to_string())?;
        if next_pos > cd.len() {
            return Err("truncated zip central directory entry".to_string());
        }
        let name = std::str::from_utf8(&cd[name_start..name_end])
            .map_err(|_| "zip entry filename is not valid UTF-8".to_string())?;
        validate_zip_entry_path(name)?;
        names.push(name.to_string());
        pos = next_pos;
    }
    Ok(names)
}

fn validate_zip_file(zip_path: &Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path)
        .map_err(|e| format!("failed to open {}: {}", zip_path.display(), e))?;
    validate_zip_reader(file).map(|_| ())
}

fn run_curl_stdout(
    extra_args: &[&str],
    url: &str,
    hf_token: Option<&str>,
) -> Result<Vec<u8>, String> {
    validate_https_url(url, ALLOWED_API_HOSTS)?;
    let auth_cfg = match hf_token.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(tok) => Some(build_curl_auth_config(tok)?),
        None => None,
    };

    let mut cmd = Command::new("curl.exe");
    cmd.args(["-sL", "--fail", "--proto", "=https", "--proto-redir", "=https"]);
    cmd.args(extra_args);
    if auth_cfg.is_some() {
        cmd.args(["--config", "-"]);
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.arg("--").arg(url);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to execute curl.exe: {}", e))?;
    if let Some(cfg) = auth_cfg {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(cfg.as_bytes());
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for curl.exe: {}", e))?;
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
        let Ok(repo_id) = validate_repo_id(repo_id) else {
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
            repo_id,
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
    let raw = run_curl_stdout(&[], &url, hf_token)?;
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
            || u.starts_with("PTQ")
            || u.starts_with("PQ")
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
    let clean_repo = validate_repo_id(repo_id)?;

    // Prefer recursive tree API so sharded GGUFs in subdirectories (e.g. Q4_K_M/model-00001-of-00002.gguf) appear with sizes.
    let tree_url = format!(
        "https://huggingface.co/api/models/{}/tree/main?recursive=true",
        clean_repo
    );

    if let Ok(raw_tree) = run_curl_stdout(&[], &tree_url, hf_token) {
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
            return Ok(group_repo_gguf_entries(&clean_repo, &files, is_moe));
        }
    }

    // Fallback to model blobs endpoint
    let model_url = format!("https://huggingface.co/api/models/{}?blobs=true", clean_repo);
    let raw = run_curl_stdout(&[], &model_url, hf_token)?;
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
    Ok(group_repo_gguf_entries(&clean_repo, &files, is_moe))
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
    validate_download_url(url)?;
    let auth_cfg = match hf_token.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(tok) => Some(build_curl_auth_config(tok)?),
        None => None,
    };

    let mut cmd = Command::new("curl.exe");
    cmd.args([
        "-L",
        "-C",
        "-",
        "--fail",
        "-sS",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
    ]);
    if auth_cfg.is_some() {
        cmd.args(["--config", "-"]);
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.arg("-o")
        .arg(dest)
        .arg("--")
        .arg(url)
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
    if let Some(cfg) = auth_cfg {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(cfg.as_bytes());
        }
    }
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
                    let secs = t_start.elapsed().as_secs_f64();
                    let delta = final_sz.saturating_sub(initial_cur);
                    let speed_mbps = if secs > 0.2 {
                        (delta as f64 / (1024.0 * 1024.0)) / secs
                    } else {
                        0.0
                    };
                    let _ = tx.send(HubEvent::DownloadProgress {
                        label: label.to_string(),
                        downloaded_bytes: prior_bytes + final_sz,
                        total_bytes,
                        speed_mbps,
                    });
                    ctx.request_repaint();
                    return Ok(final_sz);
                }
                let mut err_msg = String::new();
                if let Some(mut se) = child.stderr.take() {
                    use std::io::Read;
                    let _ = se.read_to_string(&mut err_msg);
                }
                return Err(format!("curl exited {}: {}", status, err_msg.trim()));
            }
            Ok(None) => thread::sleep(Duration::from_millis(150)),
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
    let clean_repo = validate_repo_id(&group.repo_id)?;
    let slug = clean_repo.replace('/', "--");
    validate_single_filename(&slug)?;
    let target_dir = models_root.join(slug);
    std::fs::create_dir_all(&target_dir)
        .map_err(|e| format!("failed to create {}: {}", target_dir.display(), e))?;

    let mut prior_bytes = 0u64;
    for (idx, rel) in group.files.iter().enumerate() {
        validate_repo_rel_path(rel)?;
        let file_name = Path::new(rel)
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("Invalid model filename in '{}'", rel))?;
        validate_single_filename(file_name)?;
        let dest = target_dir.join(file_name);
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            clean_repo, rel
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

pub type ReleaseAsset = (String, String, Option<String>, u64);

/// Select Windows x64 `llama.cpp` release assets from GitHub `/releases?per_page=10` JSON.
///
/// Iterates through the releases array and picks the first release containing a matching
/// Windows x64 binary zip (`*bin-win-cuda-12.4-x64.zip` or `*bin-win-cuda-*-x64.zip` when
/// `prefer_cuda`, plus its matching `cudart-llama-bin-win-cuda-*.zip` if present; or
/// `*bin-win-cpu-x64.zip` / `*bin-win-avx2-x64.zip` / `*bin-win-vulkan-x64.zip` fallback).
pub fn select_llama_release_assets(
    releases_json: &str,
    prefer_cuda: bool,
) -> Result<Vec<ReleaseAsset>, String> {
    let val: Value = serde_json::from_str(releases_json)
        .map_err(|e| format!("invalid GitHub releases JSON: {}", e))?;
    let releases = val
        .as_array()
        .ok_or_else(|| "GitHub releases JSON was not an array".to_string())?;

    for release in releases {
        if release.get("draft").and_then(|v| v.as_bool()) == Some(true) {
            continue;
        }
        let Some(assets) = release.get("assets").and_then(|v| v.as_array()) else {
            continue;
        };

        let find_asset = |pred: &dyn Fn(&str) -> bool| -> Option<ReleaseAsset> {
            for a in assets {
                let Some(name) = a.get("name").and_then(|v| v.as_str()) else {
                    continue;
                };
                if pred(&name.to_ascii_lowercase()) {
                    let url = a
                        .get("browser_download_url")
                        .and_then(|v| v.as_str())?
                        .to_string();
                    let digest = a
                        .get("digest")
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                    let size = a.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                    return Some((name.to_string(), url, digest, size));
                }
            }
            None
        };

        let mut selected = Vec::new();
        if prefer_cuda {
            let cuda_zip = find_asset(&|n| {
                !n.starts_with("cudart-") && n.ends_with("bin-win-cuda-12.4-x64.zip")
            })
            .or_else(|| {
                find_asset(&|n| {
                    !n.starts_with("cudart-")
                        && n.contains("bin-win-cuda-")
                        && n.ends_with("-x64.zip")
                })
            });

            if let Some(cuda_asset) = cuda_zip {
                let cuda_lower = cuda_asset.0.to_ascii_lowercase();
                let cudart_suffix = cuda_lower
                    .split_once("bin-win-cuda-")
                    .map(|(_, rest)| format!("cudart-llama-bin-win-cuda-{}", rest));
                let cudart_zip = cudart_suffix
                    .as_deref()
                    .and_then(|expected| find_asset(&|n| n == expected))
                    .or_else(|| {
                        find_asset(&|n| {
                            n.starts_with("cudart-llama-bin-win-cuda-") && n.ends_with("-x64.zip")
                        })
                    });

                selected.push(cuda_asset);
                if let Some(cudart) = cudart_zip {
                    selected.push(cudart);
                }
                return Ok(selected);
            }
        }

        if let Some(fallback_zip) = find_asset(&|n| {
            !n.starts_with("cudart-") && n.ends_with("bin-win-cpu-x64.zip")
        })
        .or_else(|| {
            find_asset(&|n| !n.starts_with("cudart-") && n.ends_with("bin-win-avx2-x64.zip"))
        })
        .or_else(|| {
            find_asset(&|n| !n.starts_with("cudart-") && n.ends_with("bin-win-vulkan-x64.zip"))
        }) {
            selected.push(fallback_zip);
            return Ok(selected);
        }
    }

    Err("No matching Windows x64 llama.cpp binary zip found in recent releases.".to_string())
}

fn parse_sha256_hex(digest: &str) -> Result<String, String> {
    let trimmed = digest.trim();
    let hex_part = if let Some(rest) = trimmed.strip_prefix("sha256:") {
        rest.trim()
    } else if let Some(rest) = trimmed.strip_prefix("SHA256:") {
        rest.trim()
    } else if trimmed.contains(':') {
        return Err(format!("Unsupported digest algorithm '{}'", trimmed));
    } else {
        trimmed
    };
    if hex_part.len() != 64 || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("Invalid SHA-256 digest '{}'", digest));
    }
    Ok(hex_part.to_ascii_lowercase())
}

/// Verify a downloaded file against a GitHub asset SHA-256 digest (`"sha256:<hex>"` or `<hex>`).
pub fn verify_file_sha256(path: &Path, expected_digest: &str) -> Result<(), String> {
    use sha2::{Digest, Sha256};

    let expected = parse_sha256_hex(expected_digest)?;
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("failed to open {} for SHA-256: {}", path.display(), e))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read {} for SHA-256: {}", path.display(), e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let hash = hasher.finalize();
    let mut actual = String::with_capacity(64);
    for b in hash {
        use std::fmt::Write;
        let _ = write!(&mut actual, "{:02x}", b);
    }
    if actual != expected {
        return Err(format!(
            "SHA-256 mismatch for {}: expected {}, got {}",
            path.display(),
            expected,
            actual
        ));
    }
    Ok(())
}

/// Select Windows x64 `PrismML-Eng/llama.cpp` release assets (`PTQ1_0` / `PQ2_0`).
pub fn select_prism_release_assets(
    releases_json: &str,
    prefer_cuda: bool,
) -> Result<Vec<ReleaseAsset>, String> {
    select_llama_release_assets(releases_json, prefer_cuda)
}

fn fetch_llama_runtime_from_releases(
    releases_url: &str,
    install_dir: &Path,
    status_label: &str,
    prefer_cuda: bool,
    selector: fn(&str, bool) -> Result<Vec<ReleaseAsset>, String>,
    cancel: &AtomicBool,
    tx: &Sender<HubEvent>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let emit_status = |msg: &str| {
        let _ = tx.send(HubEvent::RuntimeFetchStatus(msg.to_string()));
        ctx.request_repaint();
    };

    emit_status(&format!("Querying recent {} releases...", status_label));
    let raw = run_curl_stdout(&["-H", "User-Agent: MoE-For-All"], releases_url, None)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("Runtime fetch cancelled.".to_string());
    }
    let releases_json = std::str::from_utf8(&raw)
        .map_err(|e| format!("GitHub releases response was not valid UTF-8: {}", e))?;
    let selected = selector(releases_json, prefer_cuda)?;

    std::fs::create_dir_all(install_dir)
        .map_err(|e| format!("failed to create {}: {}", install_dir.display(), e))?;
    let total_bytes: u64 = selected.iter().map(|(_, _, _, sz)| *sz).sum();
    let asset_count = selected.len();
    let mut prior = 0u64;

    for (idx, (name, url, digest, _size)) in selected.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("Runtime fetch cancelled.".to_string());
        }
        validate_single_filename(&name)?;
        validate_download_url(&url)?;
        let lbl = if asset_count > 1 {
            format!("{} [{}/{}]", name, idx + 1, asset_count)
        } else {
            name.clone()
        };
        emit_status(&format!("Downloading {}...", lbl));
        let zip_path = install_dir.join(&name);
        let got = download_resumable_file(
            &url,
            &zip_path,
            &lbl,
            prior,
            total_bytes,
            None,
            cancel,
            tx,
            ctx,
        )?;
        prior += got;

        if cancel.load(Ordering::Relaxed) {
            return Err("Runtime fetch cancelled.".to_string());
        }

        if let Some(expected_digest) = digest.as_deref() {
            emit_status(&format!("Verifying SHA-256 of {}...", name));
            if let Err(err) = verify_file_sha256(&zip_path, expected_digest) {
                let _ = std::fs::remove_file(&zip_path);
                return Err(err);
            }
        }

        emit_status(&format!("Validating {}...", name));
        validate_zip_file(&zip_path)?;

        if cancel.load(Ordering::Relaxed) {
            return Err("Runtime fetch cancelled.".to_string());
        }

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
        return Ok(exe_path);
    }
    if let Ok(entries) = std::fs::read_dir(install_dir) {
        for entry in entries.flatten() {
            let nested = entry.path().join("llama-server.exe");
            if nested.is_file() {
                return Ok(nested);
            }
        }
    }
    Ok(install_dir.to_path_buf())
}

fn auto_fetch_turbo_runtime(
    has_nvidia_gpu: bool,
    cancel: &AtomicBool,
    tx: &Sender<HubEvent>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let install_dir = runtime_install_dir();
    fetch_llama_runtime_from_releases(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        &install_dir,
        "llama.cpp",
        has_nvidia_gpu,
        select_llama_release_assets,
        cancel,
        tx,
        ctx,
    )
}

/// Download, SHA-256 verify, Zip-Slip validate, and extract `PrismML-Eng/llama.cpp`
/// (`PTQ1_0` / `PQ2_0` ternary support) into `%LOCALAPPDATA%\MoEForAll\runtimes-prism`.
pub fn auto_fetch_prism_runtime(
    prefer_cuda: bool,
    cancel: &AtomicBool,
    tx: &Sender<HubEvent>,
    ctx: &egui::Context,
) -> Result<PathBuf, String> {
    let install_dir = prism_runtime_install_dir();
    fetch_llama_runtime_from_releases(
        "https://api.github.com/repos/PrismML-Eng/llama.cpp/releases?per_page=5",
        &install_dir,
        "PrismML llama.cpp",
        prefer_cuda,
        select_prism_release_assets,
        cancel,
        tx,
        ctx,
    )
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
            prism_llama_server_path: None,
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

    #[test]
    fn validates_repo_id_filenames_urls_tokens_and_zip_slip() {
        assert_eq!(
            validate_repo_id("unsloth/Qwen4-35B-A3B-GGUF").unwrap(),
            "unsloth/Qwen4-35B-A3B-GGUF"
        );
        assert!(validate_repo_id("../etc/passwd").is_err());
        assert!(validate_repo_id("owner/..").is_err());
        assert!(validate_repo_id("owner/.").is_err());
        assert!(validate_repo_id("owner\\repo").is_err());
        assert!(validate_repo_id("owner/repo:bad").is_err());
        assert!(validate_repo_id("owner/repo/extra").is_err());

        assert!(validate_single_filename("model-00001-of-00002.gguf").is_ok());
        assert!(validate_single_filename("../evil.gguf").is_err());
        assert!(validate_single_filename("sub/file.gguf").is_err());
        assert!(validate_single_filename("C:evil.gguf").is_err());
        assert!(validate_single_filename("..").is_err());

        assert!(validate_download_url("https://huggingface.co/owner/repo/resolve/main/a.gguf").is_ok());
        assert!(validate_download_url("https://github.com/ggml-org/llama.cpp/releases/download/b1/a.zip").is_ok());
        assert!(validate_download_url("https://objects.githubusercontent.com/abc").is_ok());
        assert!(validate_download_url("https://release-assets.githubusercontent.com/abc").is_ok());
        assert!(validate_download_url("http://huggingface.co/owner/repo").is_err());
        assert!(validate_download_url("https://evil.com/a.zip").is_err());
        assert!(validate_download_url("https://huggingface.co@evil.com/a.zip").is_err());
        assert!(validate_download_url("https://huggingface.co.evil.com/a.zip").is_err());

        assert_eq!(
            build_curl_auth_config("hf_abc123").unwrap(),
            "header = \"Authorization: Bearer hf_abc123\"\n"
        );
        assert!(build_curl_auth_config("hf_bad\nheader = x").is_err());

        assert!(validate_zip_entry_path("bin/llama-server.exe").is_ok());
        assert!(validate_zip_entry_path("../evil.exe").is_err());
        assert!(validate_zip_entry_path("..\\evil.exe").is_err());
        assert!(validate_zip_entry_path("C:\\evil.exe").is_err());
        assert!(validate_zip_entry_path("/etc/passwd").is_err());

        // Synthetic zip central directory with a Zip Slip entry "../evil.exe"
        fn build_synthetic_zip(entry_name: &str) -> Vec<u8> {
            let name_bytes = entry_name.as_bytes();
            let cd_offset = 0u32;
            let mut cd = Vec::new();
            cd.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            cd.extend_from_slice(&[0u8; 24]);
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&[0u8; 12]);
            cd.extend_from_slice(name_bytes);
            let cd_size = cd.len() as u32;

            let mut eocd = Vec::new();
            eocd.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
            eocd.extend_from_slice(&0u16.to_le_bytes());
            eocd.extend_from_slice(&0u16.to_le_bytes());
            eocd.extend_from_slice(&1u16.to_le_bytes());
            eocd.extend_from_slice(&1u16.to_le_bytes());
            eocd.extend_from_slice(&cd_size.to_le_bytes());
            eocd.extend_from_slice(&cd_offset.to_le_bytes());
            eocd.extend_from_slice(&0u16.to_le_bytes());

            let mut out = cd;
            out.extend_from_slice(&eocd);
            out
        }

        let good_zip = build_synthetic_zip("llama-server.exe");
        assert_eq!(
            validate_zip_reader(std::io::Cursor::new(good_zip)).unwrap(),
            vec!["llama-server.exe"]
        );

        let evil_zip = build_synthetic_zip("../../Windows/System32/evil.exe");
        assert!(validate_zip_reader(std::io::Cursor::new(evil_zip)).is_err());
    }

    #[test]
    fn select_llama_release_assets_skips_tag_without_windows_zips() {
        let releases_json = r#"[
            {
                "tag_name": "v1.1.1",
                "draft": false,
                "assets": [
                    {
                        "name": "llama-v1.1.1-linux-x64.tar.gz",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/v1.1.1/llama-v1.1.1-linux-x64.tar.gz",
                        "digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000"
                    }
                ]
            },
            {
                "tag_name": "b13070",
                "draft": false,
                "assets": [
                    {
                        "name": "cudart-llama-bin-win-cuda-13.5-arm64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13070/cudart-llama-bin-win-cuda-13.5-arm64.zip",
                        "digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "size": 100
                    },
                    {
                        "name": "cudart-llama-bin-win-cuda-12.4-x64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13070/cudart-llama-bin-win-cuda-12.4-x64.zip",
                        "digest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                        "size": 52428800
                    },
                    {
                        "name": "llama-b13070-bin-win-cpu-x64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13070/llama-b13070-bin-win-cpu-x64.zip",
                        "digest": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
                        "size": 31457280
                    },
                    {
                        "name": "llama-b13070-bin-win-cuda-12.4-x64.zip",
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13070/llama-b13070-bin-win-cuda-12.4-x64.zip",
                        "digest": "sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
                        "size": 125829120
                    }
                ]
            }
        ]"#;

        let cuda_selected = select_llama_release_assets(releases_json, true).unwrap();
        assert_eq!(
            cuda_selected,
            vec![
                (
                    "llama-b13070-bin-win-cuda-12.4-x64.zip".to_string(),
                    "https://github.com/ggml-org/llama.cpp/releases/download/b13070/llama-b13070-bin-win-cuda-12.4-x64.zip".to_string(),
                    Some("sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd".to_string()),
                    125_829_120,
                ),
                (
                    "cudart-llama-bin-win-cuda-12.4-x64.zip".to_string(),
                    "https://github.com/ggml-org/llama.cpp/releases/download/b13070/cudart-llama-bin-win-cuda-12.4-x64.zip".to_string(),
                    Some("sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string()),
                    52_428_800,
                ),
            ]
        );

        let cpu_selected = select_llama_release_assets(releases_json, false).unwrap();
        assert_eq!(
            cpu_selected,
            vec![(
                "llama-b13070-bin-win-cpu-x64.zip".to_string(),
                "https://github.com/ggml-org/llama.cpp/releases/download/b13070/llama-b13070-bin-win-cpu-x64.zip".to_string(),
                Some("sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc".to_string()),
                31_457_280,
            )]
        );
    }

    #[test]
    fn verify_file_sha256_accepts_match_and_rejects_mismatch() {
        let dir = std::env::temp_dir().join("moe_for_all_sha256_test");
        let _ = std::fs::create_dir_all(&dir);
        let file_path = dir.join("sample.bin");
        std::fs::write(&file_path, b"abc").unwrap();

        // NIST SHA-256("abc")
        let expected = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(verify_file_sha256(&file_path, expected).is_ok());
        assert!(verify_file_sha256(
            &file_path,
            "sha256:0000000000000000000000000000000000000000000000000000000000000000"
        )
        .is_err());

        let _ = std::fs::remove_file(&file_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn select_prism_release_assets_picks_prism_cuda_and_cpu_windows_zips() {
        let prism_releases_json = r#"[
            {
                "tag_name": "prism-b12335-2a9effa",
                "draft": false,
                "assets": [
                    {
                        "name": "cudart-llama-bin-win-cuda-12.4-x64.zip",
                        "browser_download_url": "https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12335-2a9effa/cudart-llama-bin-win-cuda-12.4-x64.zip",
                        "digest": "sha256:8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4de0000000001",
                        "size": 195000000
                    },
                    {
                        "name": "cudart-llama-bin-win-cuda-13.3-x64.zip",
                        "browser_download_url": "https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12335-2a9effa/cudart-llama-bin-win-cuda-13.3-x64.zip",
                        "digest": "sha256:1462a050eb4c684921ba51dcc4cc488a036674c3e73e9945ee705b0000000002",
                        "size": 210000000
                    },
                    {
                        "name": "llama-prism-b12335-2a9effa-bin-win-cpu-x64.zip",
                        "browser_download_url": "https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12335-2a9effa/llama-prism-b12335-2a9effa-bin-win-cpu-x64.zip",
                        "digest": "sha256:8898044e71548bb74e2168351461e55335127dcba45b92f235a4030000000003",
                        "size": 45000000
                    },
                    {
                        "name": "llama-prism-b12335-2a9effa-bin-win-cuda-12.4-x64.zip",
                        "browser_download_url": "https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12335-2a9effa/llama-prism-b12335-2a9effa-bin-win-cuda-12.4-x64.zip",
                        "digest": "sha256:c1ee4f4cbb47e1a55566318da066047bd0a89083587bdb825be3d40000000004",
                        "size": 145000000
                    },
                    {
                        "name": "llama-prism-b12335-2a9effa-bin-win-cuda-13.3-x64.zip",
                        "browser_download_url": "https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12335-2a9effa/llama-prism-b12335-2a9effa-bin-win-cuda-13.3-x64.zip",
                        "digest": "sha256:26f8f2af914f3d5689c09f3f8fd10b7f758a83a511448e1310edd50000000005",
                        "size": 150000000
                    }
                ]
            }
        ]"#;

        let cuda_assets = select_prism_release_assets(prism_releases_json, true).unwrap();
        assert_eq!(cuda_assets.len(), 2);
        assert_eq!(
            cuda_assets[0].0,
            "llama-prism-b12335-2a9effa-bin-win-cuda-12.4-x64.zip"
        );
        assert_eq!(cuda_assets[0].3, 145_000_000);
        assert_eq!(cuda_assets[1].0, "cudart-llama-bin-win-cuda-12.4-x64.zip");
        assert_eq!(cuda_assets[1].3, 195_000_000);

        let cpu_assets = select_prism_release_assets(prism_releases_json, false).unwrap();
        assert_eq!(cpu_assets.len(), 1);
        assert_eq!(
            cpu_assets[0].0,
            "llama-prism-b12335-2a9effa-bin-win-cpu-x64.zip"
        );
        assert_eq!(cpu_assets[0].3, 45_000_000);
        assert!(prism_runtime_install_dir().ends_with("runtimes-prism"));
    }
}
