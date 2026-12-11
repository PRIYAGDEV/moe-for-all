//! Hardware capability detection, recursive split-GGUF model scanner, and
//! smart per-model launch planning (`Auto`, `PureRustCpu`, `PureRustCuda`,
//! `TurboLlamaCpp`).

use qwen4_core::gguf::{read_gguf_metadata_from_file, GgufFile};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Host CPU, RAM, NVIDIA GPU, and external `llama-server.exe` capabilities.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HardwareProfile {
    pub gpu_name: Option<String>,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
    pub ram_total_mib: u64,
    pub ram_avail_mib: u64,
    pub cpu_threads: usize,
    pub llama_server_path: Option<PathBuf>,
    #[serde(default)]
    pub prism_llama_server_path: Option<PathBuf>,
}

impl HardwareProfile {
    /// Probe local GPU (`nvidia-smi`), system RAM (`GlobalMemoryStatusEx` on
    /// Windows), CPU parallelism, and installed `llama-server` binaries.
    pub fn detect() -> Self {
        let (gpu_name, vram_total_mib, vram_free_mib) = query_nvidia_smi();
        let (ram_total_mib, ram_avail_mib) = query_system_memory_mib();
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let llama_server_path = find_llama_server();
        let prism_llama_server_path = find_prism_llama_server();
        Self {
            gpu_name,
            vram_total_mib,
            vram_free_mib,
            ram_total_mib,
            ram_avail_mib,
            cpu_threads,
            llama_server_path,
            prism_llama_server_path,
        }
    }
}

fn query_nvidia_smi() -> (Option<String>, u64, u64) {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ])
    .stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let Ok(output) = cmd.output() else {
        return (None, 0, 0);
    };
    if !output.status.success() {
        return (None, 0, 0);
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let Some(first_line) = stdout.lines().find(|l| !l.trim().is_empty()) else {
        return (None, 0, 0);
    };
    let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return (None, 0, 0);
    }
    let name = parts[0].to_string();
    let total = parts[1].parse::<u64>().unwrap_or(0);
    let free = parts[2].parse::<u64>().unwrap_or(0);
    (Some(name), total, free)
}

#[cfg(windows)]
fn query_system_memory_mib() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `dw_length` is initialized to `size_of::<MemoryStatusEx>()` as required by Win32.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status as *mut MemoryStatusEx) };
    if ok != 0 {
        let mib = 1024 * 1024;
        (status.ull_total_phys / mib, status.ull_avail_phys / mib)
    } else {
        (0, 0)
    }
}

#[cfg(not(windows))]
fn query_system_memory_mib() -> (u64, u64) {
    let Ok(info) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in info.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    (total_kb / 1024, avail_kb / 1024)
}

fn find_llama_server_in_dir(rt_dir: &Path) -> Option<PathBuf> {
    let direct = rt_dir.join("llama-server.exe");
    if direct.is_file() {
        return Some(direct);
    }
    if let Ok(entries) = std::fs::read_dir(rt_dir) {
        for entry in entries.flatten() {
            let p = entry.path().join("llama-server.exe");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn find_prism_llama_server() -> Option<PathBuf> {
    let local_app_data = std::env::var_os("LOCALAPPDATA")?;
    let rt_dir = PathBuf::from(local_app_data)
        .join("MoEForAll")
        .join("runtimes-prism");
    find_llama_server_in_dir(&rt_dir)
}

fn find_llama_server() -> Option<PathBuf> {
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        let rt_dir = PathBuf::from(local_app_data)
            .join("MoEForAll")
            .join("runtimes");
        if let Some(found) = find_llama_server_in_dir(&rt_dir) {
            return Some(found);
        }
    }
    let candidates = [
        PathBuf::from(r"C:\tools\llama-b13070\llama-server.exe"),
        PathBuf::from(r".\llama-server.exe"),
        PathBuf::from("./llama-server"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        let exe_names: &[&str] = if cfg!(windows) {
            &["llama-server.exe"]
        } else {
            &["llama-server", "llama-server.exe"]
        };
        for dir in std::env::split_paths(&path_var) {
            for exe in exe_names {
                let candidate = dir.join(exe);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Native reasoning / thinking control capability of a local GGUF model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningCapability {
    None,
    ToggleAndEffort,
    EffortOnly,
}

/// Discovered LoRA adapter GGUF metadata.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoraEntry {
    pub name: String,
    pub path: PathBuf,
    pub architecture: String,
    pub size_bytes: u64,
}

fn is_adapter_gguf(gguf: &GgufFile) -> bool {
    gguf.metadata
        .get("general.type")
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("adapter"))
        .unwrap_or(false)
        || gguf
            .metadata
            .get("adapter.type")
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("lora"))
            .unwrap_or(false)
}

/// Inspect a `.gguf` file and return `Some(LoraEntry)` when it declares
/// `general.type == "adapter"` or `adapter.type == "lora"`.
pub fn inspect_lora_gguf(path: &Path) -> Option<LoraEntry> {
    let gguf = read_gguf_metadata_from_file(path).ok()?;
    if !is_adapter_gguf(&gguf) {
        return None;
    }
    let architecture = gguf.architecture().unwrap_or("unknown").to_string();
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("lora")
        .to_string();
    let name = gguf
        .name()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or(fallback_name);
    let size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    Some(LoraEntry {
        name,
        path: path.to_path_buf(),
        architecture,
        size_bytes,
    })
}

/// Discovered local GGUF model (with split multi-shard files collapsed into 1 entry).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelEntry {
    pub path: PathBuf,
    pub name: String,
    pub architecture: String,
    pub block_count: usize,
    #[serde(default)]
    pub mtp_layers: usize,
    pub expert_count: usize,
    pub context_length: usize,
    pub has_ple: bool,
    pub has_mtp: bool,
    #[serde(default)]
    pub is_prism_ternary: bool,
    pub total_bytes: u64,
    pub shard_count: usize,
}

impl ModelEntry {
    /// Build a `ModelEntry` directly from a shard-1 (or single-file) GGUF path.
    /// Returns `None` for adapter/LoRA GGUFs (`general.type == "adapter"`).
    pub fn from_gguf_path(path: &Path, total_bytes: u64, shard_count: usize) -> Option<Self> {
        let gguf = read_gguf_metadata_from_file(path).ok()?;
        if is_adapter_gguf(&gguf) {
            return None;
        }
        Some(Self::from_parsed_gguf(path, &gguf, total_bytes, shard_count))
    }

    /// Populate metadata fields from an already-parsed `GgufFile` header.
    pub fn from_parsed_gguf(
        path: &Path,
        gguf: &GgufFile,
        total_bytes: u64,
        shard_count: usize,
    ) -> Self {
        let architecture = gguf.architecture().unwrap_or("unknown").to_string();
        let fallback_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        let name = gguf
            .name()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string())
            .unwrap_or(fallback_name);

        let get_usize = |suffix: &str| -> Option<usize> {
            let keyed = format!("{}.{}", architecture, suffix);
            if let Some(v) = gguf.metadata.get(&keyed).and_then(|m| m.as_u64()) {
                return Some(v as usize);
            }
            let dot_suffix = format!(".{}", suffix);
            for (k, v) in &gguf.metadata {
                if k.ends_with(&dot_suffix) {
                    if let Some(n) = v.as_u64() {
                        return Some(n as usize);
                    }
                }
            }
            None
        };

        let block_count = get_usize("block_count").unwrap_or(0);
        let expert_count = get_usize("expert_count").unwrap_or(0);
        let context_length = get_usize("context_length").unwrap_or(4096);
        let has_ple = get_usize("ple.embedding_length").is_some()
            || get_usize("embedding_length_per_layer_input").is_some()
            || gguf.metadata.keys().any(|k| k.contains(".ple."))
            || gguf
                .tensors
                .iter()
                .any(|t| t.name.contains("per_layer_token_embd") || t.name.contains(".ple_"));
        let nextn = get_usize("nextn_predict_layers").unwrap_or(0);
        let active_guess = block_count.saturating_sub(nextn);
        let mtp_prefix = if active_guess > 0 {
            format!("blk.{}.", active_guess)
        } else {
            String::from("__none__")
        };
        let file_name_lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let has_mtp = nextn > 0
            || file_name_lower.contains("-mtp")
            || gguf
                .tensors
                .iter()
                .any(|t| t.name.starts_with(&mtp_prefix) || t.name.contains("nextn."));
        let mtp_layers = if nextn > 0 {
            nextn
        } else if has_mtp {
            1
        } else {
            0
        };
        let is_prism_ternary = file_name_lower.contains("ptq1_0")
            || file_name_lower.contains("pq2_0")
            || gguf
                .tensors
                .iter()
                .any(|t| matches!(t.ggml_type, 34..=45));

        Self {
            path: path.to_path_buf(),
            name,
            architecture,
            block_count,
            mtp_layers,
            expert_count,
            context_length,
            has_ple,
            has_mtp,
            is_prism_ternary,
            total_bytes,
            shard_count: shard_count.max(1),
        }
    }

    /// Infer whether this model supports toggling thinking on/off (`ToggleAndEffort`),
    /// always reasons with adjustable effort (`EffortOnly`), or is a standard non-reasoning model.
    pub fn reasoning_capability(&self) -> ReasoningCapability {
        let arch = self.architecture.to_ascii_lowercase();
        let lower_name = self.name.to_ascii_lowercase();
        let lower_path = self.path.to_string_lossy().to_ascii_lowercase();
        let has_any = |needle: &str| lower_name.contains(needle) || lower_path.contains(needle);

        if matches!(
            arch.as_str(),
            "qwen4exp" | "qwen3" | "qwen3moe" | "qwen35moe" | "qwen3next"
        ) || has_any("qwen4")
            || has_any("qwen3")
            || has_any("glm-4")
            || has_any("glm-5")
        {
            ReasoningCapability::ToggleAndEffort
        } else if has_any("deepseek-r1")
            || has_any("-r1")
            || has_any("qwq")
            || has_any("gpt-oss")
            || has_any("thinking")
            || has_any("reason")
        {
            ReasoningCapability::EffortOnly
        } else {
            ReasoningCapability::None
        }
    }
}

/// Parse `<base>-XXXXX-of-YYYYY.gguf` split shard naming if present.
/// Returns `Some((canonical_base, part_index, total_parts))`.
fn parse_split_gguf_name(file_name: &str) -> Option<(String, usize, usize)> {
    let stem = file_name.strip_suffix(".gguf")?;
    let (prefix_and_part, total_str) = stem.rsplit_once("-of-")?;
    if total_str.is_empty() || !total_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (base, part_str) = prefix_and_part.rsplit_once('-')?;
    if part_str.is_empty() || !part_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let part = part_str.parse::<usize>().ok()?;
    let total = total_str.parse::<usize>().ok()?;
    if part == 0 || total == 0 || part > total {
        return None;
    }
    Some((base.to_string(), part, total))
}

fn collect_gguf_files_recursive(dir: &Path, out: &mut Vec<(PathBuf, u64)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            collect_gguf_files_recursive(&path, out);
        } else if meta.is_file() {
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
            if is_gguf {
                out.push((path, meta.len()));
            }
        }
    }
}

/// Recursively scan `dir` for `.gguf` files, collapsing split shards
/// (`*-00001-of-00002.gguf` + `*-00002-of-00002.gguf`) into a single `ModelEntry`.
pub fn scan_models_dir(dir: &Path) -> Vec<ModelEntry> {
    let mut raw_files = Vec::new();
    collect_gguf_files_recursive(dir, &mut raw_files);

    #[derive(Hash, PartialEq, Eq, PartialOrd, Ord)]
    struct GroupKey {
        parent: PathBuf,
        base: String,
        declared_total: usize,
    }

    let mut split_groups: BTreeMap<GroupKey, Vec<(usize, PathBuf, u64)>> = BTreeMap::new();
    let mut singles: Vec<(PathBuf, u64)> = Vec::new();

    for (path, size) in raw_files {
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if let Some((base, part, total)) = parse_split_gguf_name(file_name) {
            let parent = path.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
            split_groups
                .entry(GroupKey {
                    parent,
                    base,
                    declared_total: total,
                })
                .or_default()
                .push((part, path, size));
        } else {
            singles.push((path, size));
        }
    }

    let mut entries = Vec::new();
    for (key, mut parts) in split_groups {
        parts.sort_by_key(|(part, _, _)| *part);
        let total_bytes: u64 = parts.iter().map(|(_, _, sz)| *sz).sum();
        let shard_count = parts.len().max(key.declared_total);
        if let Some((_, shard1_path, _)) = parts.first() {
            if let Some(entry) = ModelEntry::from_gguf_path(shard1_path, total_bytes, shard_count) {
                entries.push(entry);
            }
        }
    }

    for (path, size) in singles {
        if let Some(entry) = ModelEntry::from_gguf_path(&path, size, 1) {
            entries.push(entry);
        }
    }

    entries.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    entries
}

/// Selectable execution backend for `qwen4-engine` / `strata-app`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendChoice {
    Auto,
    PureRustCpu,
    PureRustCuda,
    TurboLlamaCpp,
}

/// Hardware-aware launch configuration computed for a `ModelEntry`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AutoLaunchPlan {
    pub effective_backend: BackendChoice,
    pub ctx_len: usize,
    pub threads: usize,
    pub n_gpu_layers: i32,
    pub n_cpu_moe: usize,
    pub override_tensors: Vec<String>,
    pub ctk: String,
    pub ctv: String,
    pub static_hot_slots: usize,
    pub use_mtp: bool,
    pub reason: String,
}

fn is_hybrid_or_small_kv(arch: &str) -> bool {
    matches!(arch, "qwen4exp" | "qwen3next" | "qwen35moe" | "mamba")
}

fn is_pure_rust_supported(arch: &str) -> bool {
    matches!(
        arch,
        "qwen4exp" | "llama" | "qwen2" | "qwen3" | "mistral" | "gemma2" | "phi3"
    )
}

impl AutoLaunchPlan {
    /// Compute an optimal launch plan from `model` metadata, host `hw`, and
    /// user `choice`, keeping GPU allocations under ~85-90% of `vram_free_mib`.
    pub fn recommend(model: &ModelEntry, hw: &HardwareProfile, choice: BackendChoice) -> Self {
        Self::recommend_with_ctx(model, hw, choice, None)
    }

    /// Compute an optimal launch plan with an optional explicit context window
    /// override (`ctx_override`), scaling KV cache VRAM overhead and `n_cpu_moe`
    /// accordingly to prevent WDDM shared-memory spill on large contexts.
    pub fn recommend_with_ctx(
        model: &ModelEntry,
        hw: &HardwareProfile,
        choice: BackendChoice,
        ctx_override: Option<usize>,
    ) -> Self {
        let model_mib = model.total_bytes / (1024 * 1024);
        let is_hybrid = is_hybrid_or_small_kv(&model.architecture);

        let ctx_len = match ctx_override.filter(|&c| c > 0) {
            Some(c) => c,
            None => {
                if is_hybrid {
                    16384.min(model.context_length.max(16384))
                } else if model.is_prism_ternary {
                    16384.min(model.context_length.max(2048))
                } else {
                    8192.min(model.context_length.max(2048))
                }
            }
        };

        // Cap physical-core utilization safely on hybrid Intel CPUs (e.g. 16 threads -> 8).
        let threads = if hw.cpu_threads >= 12 {
            (hw.cpu_threads / 2).clamp(4, 10)
        } else {
            hw.cpu_threads.max(1)
        };

        let effective_backend = if model.is_prism_ternary {
            BackendChoice::TurboLlamaCpp
        } else {
            match choice {
                BackendChoice::Auto => {
                    if hw.vram_total_mib == 0 {
                        if is_pure_rust_supported(&model.architecture) {
                            BackendChoice::PureRustCpu
                        } else if hw.llama_server_path.is_some() {
                            BackendChoice::TurboLlamaCpp
                        } else {
                            BackendChoice::PureRustCpu
                        }
                    } else if hw.llama_server_path.is_some() {
                        BackendChoice::TurboLlamaCpp
                    } else if model.architecture == "qwen4exp" && hw.vram_free_mib >= 3500 {
                        BackendChoice::PureRustCuda
                    } else {
                        BackendChoice::PureRustCpu
                    }
                }
                BackendChoice::TurboLlamaCpp => {
                    if hw.llama_server_path.is_some() {
                        BackendChoice::TurboLlamaCpp
                    } else if is_pure_rust_supported(&model.architecture) && hw.vram_free_mib >= 3500
                    {
                        BackendChoice::PureRustCuda
                    } else {
                        BackendChoice::PureRustCpu
                    }
                }
                BackendChoice::PureRustCuda => {
                    if hw.vram_total_mib > 0 {
                        BackendChoice::PureRustCuda
                    } else {
                        BackendChoice::PureRustCpu
                    }
                }
                BackendChoice::PureRustCpu => BackendChoice::PureRustCpu,
            }
        };

        // Target ~88% of free VRAM to prevent Windows WDDM shared-memory spill.
        let vram_budget_mib = ((hw.vram_free_mib as f64) * 0.88) as u64;
        let constrained_vram = hw.vram_total_mib > 0 && hw.vram_total_mib <= 8192;
        let (ctk, ctv) = if model.is_prism_ternary {
            // PrismML rotated PTQ1_0 / PQ2_0 activations degrade under q8_0 KV quantization.
            ("f16".to_string(), "f16".to_string())
        } else if is_hybrid || constrained_vram {
            ("q8_0".to_string(), "q8_0".to_string())
        } else {
            ("f16".to_string(), "f16".to_string())
        };

        let mut override_tensors = Vec::new();
        if model.has_ple && model_mib > vram_budget_mib {
            override_tensors.push("per_layer_token_embd=CPU".to_string());
        }

        let extra_kv_mib: u64 = if is_hybrid {
            ((ctx_len.saturating_sub(16384)) * 12 / 1024) as u64
        } else {
            ((ctx_len.saturating_sub(8192)) * 32 / 1024) as u64
        };
        let base_kv_overhead_mib: u64 = if is_hybrid { 450 } else { 512 };
        let kv_overhead_mib: u64 = base_kv_overhead_mib + extra_kv_mib;
        let active_layers = model.block_count.saturating_sub(model.mtp_layers).max(1);

        let (n_gpu_layers, n_cpu_moe, static_hot_slots, reason) =
            if effective_backend == BackendChoice::PureRustCpu || hw.vram_total_mib == 0 {
                (
                    0,
                    active_layers,
                    0,
                    format!(
                        "Pure-Rust CPU AVX2 ({} threads, ctx={})",
                        threads, ctx_len
                    ),
                )
            } else if model.is_prism_ternary {
                let reason = format!(
                    "{:?}: PrismML auto-fit GPU layers (-fit on, ctx={}, kv={}/{})",
                    effective_backend, ctx_len, ctk, ctv
                );
                (-1, 0, 0, reason)
            } else if model.expert_count > 0 {
                let target_vram = ((hw.vram_free_mib * 88) / 100).saturating_sub(extra_kv_mib);
                let gpu_moe_layers = if model.architecture == "qwen4exp" || model.has_ple {
                    ((target_vram.saturating_sub(2500)) / 315) as usize
                } else {
                    let dense_plus_kv_mib = (model_mib * 14 / 100) + base_kv_overhead_mib;
                    let moe_total_mib = ((model_mib * 86 / 100) as f64).max(1.0);
                    let moe_per_layer_mib = moe_total_mib / (active_layers as f64);
                    let rem_vram = target_vram.saturating_sub(dense_plus_kv_mib);
                    ((rem_vram as f64) / moe_per_layer_mib).floor() as usize
                }
                .min(active_layers);
                let cpu_moe = active_layers.saturating_sub(gpu_moe_layers);
                let hot_slots = if effective_backend == BackendChoice::PureRustCuda {
                    let spare = target_vram.saturating_sub(2400);
                    (((spare as f64) / (1.69 * (active_layers as f64))).floor() as usize)
                        .min(32)
                } else {
                    0
                };

                let reason = format!(
                    "{:?}: {}/{} MoE layers on GPU (n_cpu_moe={}), PLE={}, ctx={}, kv={}/{} (~88% of {} MiB free VRAM)",
                    effective_backend,
                    active_layers - cpu_moe,
                    active_layers,
                    cpu_moe,
                    if model.has_ple { "CPU" } else { "none" },
                    ctx_len,
                    ctk,
                    ctv,
                    hw.vram_free_mib
                );
                (999, cpu_moe, hot_slots, reason)
            } else if model_mib + kv_overhead_mib <= vram_budget_mib {
                let reason = format!(
                    "{:?}: fits 100% in VRAM ({} MiB + {} MiB KV <= {} MiB budget, ctx={})",
                    effective_backend, model_mib, kv_overhead_mib, vram_budget_mib, ctx_len
                );
                (999, 0, 0, reason)
            } else {
                let per_layer_mib = (model_mib as f64 / (active_layers as f64)).max(1.0);
                let ngl = ((vram_budget_mib.saturating_sub(kv_overhead_mib) as f64)
                    / per_layer_mib)
                    .floor() as i32;
                let reason = format!(
                    "{:?}: partial GPU offload ({}/{} layers in {} MiB VRAM budget, ctx={})",
                    effective_backend, ngl, active_layers, vram_budget_mib, ctx_len
                );
                (ngl.max(0), 0, 0, reason)
            };

        let file_name_lower = model
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let use_mtp = model.has_mtp || file_name_lower.contains("-mtp");

        Self {
            effective_backend,
            ctx_len,
            threads,
            n_gpu_layers,
            n_cpu_moe,
            override_tensors,
            ctk,
            ctv,
            static_hot_slots,
            use_mtp,
            reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_synthetic_gguf_header(path: &Path, arch: &str, name: &str, blocks: u32) {
        let mut buf = Vec::new();
        let write_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let write_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let write_str = |b: &mut Vec<u8>, s: &str| {
            write_u64(b, s.len() as u64);
            b.extend_from_slice(s.as_bytes());
        };

        let is_qwen4 = arch == "qwen4exp";
        let kv_count = if is_qwen4 { 5 } else { 3 };

        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3);
        write_u64(&mut buf, 0); // tensor_count
        write_u64(&mut buf, kv_count);

        write_str(&mut buf, "general.architecture");
        write_u32(&mut buf, 8); // str
        write_str(&mut buf, arch);

        write_str(&mut buf, "general.name");
        write_u32(&mut buf, 8);
        write_str(&mut buf, name);

        write_str(&mut buf, &format!("{}.block_count", arch));
        write_u32(&mut buf, 4); // uint32
        write_u32(&mut buf, blocks);

        if is_qwen4 {
            write_str(&mut buf, "qwen4exp.embedding_length_per_layer_input");
            write_u32(&mut buf, 4);
            write_u32(&mut buf, 128);

            write_str(&mut buf, "qwen4exp.nextn_predict_layers");
            write_u32(&mut buf, 4);
            write_u32(&mut buf, 1);
        }

        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn scan_models_dir_collapses_split_shards_into_one_entry() {
        let root =
            std::env::temp_dir().join(format!("qwen4_registry_scan_{}", std::process::id()));
        let sub = root.join("qwen4-35b");
        std::fs::create_dir_all(&sub).unwrap();

        let shard1 = sub.join("Qwen4-Test-00001-of-00002.gguf");
        let shard2 = sub.join("Qwen4-Test-00002-of-00002.gguf");
        let dense = root.join("Llama-3-8B-Q4_K_M.gguf");

        write_synthetic_gguf_header(&shard1, "qwen4exp", "Qwen4-Test", 41);
        write_synthetic_gguf_header(&shard2, "qwen4exp", "Qwen4-Test", 41);
        write_synthetic_gguf_header(&dense, "llama", "Llama-3-8B", 32);

        let expected_split_bytes =
            std::fs::metadata(&shard1).unwrap().len() + std::fs::metadata(&shard2).unwrap().len();

        let entries = scan_models_dir(&root);
        assert_eq!(entries.len(), 2);

        let llama = entries.iter().find(|e| e.architecture == "llama").unwrap();
        assert_eq!(llama.shard_count, 1);
        assert_eq!(llama.block_count, 32);
        assert!(!llama.has_ple);

        let qwen = entries
            .iter()
            .find(|e| e.architecture == "qwen4exp")
            .unwrap();
        assert_eq!(qwen.path, shard1);
        assert_eq!(qwen.shard_count, 2);
        assert_eq!(qwen.total_bytes, expected_split_bytes);
        assert_eq!(qwen.block_count, 41);
        assert_eq!(qwen.mtp_layers, 1);
        assert!(qwen.has_ple);
        assert!(qwen.has_mtp);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn recommend_plan_for_qwen4exp_on_6gb_vram_and_small_4gb_llama() {
        let hw = HardwareProfile {
            gpu_name: Some("NVIDIA GeForce RTX 3050 6GB".to_string()),
            vram_total_mib: 6144,
            vram_free_mib: 5143,
            ram_total_mib: 16384,
            ram_avail_mib: 12000,
            cpu_threads: 16,
            llama_server_path: Some(PathBuf::from(r"C:\tools\llama-b13070\llama-server.exe")),
            prism_llama_server_path: None,
        };

        let qwen4 = ModelEntry {
            path: PathBuf::from("qwen4-00001-of-00002.gguf"),
            name: "Qwen4-35B-A3B".to_string(),
            architecture: "qwen4exp".to_string(),
            block_count: 41,
            mtp_layers: 1,
            expert_count: 256,
            context_length: 262144,
            has_ple: true,
            has_mtp: true,
            is_prism_ternary: false,
            total_bytes: 28_700 * 1024 * 1024,
            shard_count: 2,
        };
        let plan_q = AutoLaunchPlan::recommend(&qwen4, &hw, BackendChoice::Auto);
        assert_eq!(plan_q.effective_backend, BackendChoice::TurboLlamaCpp);
        assert_eq!(plan_q.ctx_len, 16384);
        assert_eq!(plan_q.threads, 8);
        assert_eq!(plan_q.n_cpu_moe, 34);
        assert_eq!(plan_q.ctk, "q8_0");
        assert_eq!(plan_q.ctv, "q8_0");
        assert!(plan_q
            .override_tensors
            .iter()
            .any(|s| s.contains("per_layer_token_embd")));
        assert!(plan_q.use_mtp);

        let plan_cuda = AutoLaunchPlan::recommend(&qwen4, &hw, BackendChoice::PureRustCuda);
        assert_eq!(plan_cuda.effective_backend, BackendChoice::PureRustCuda);
        assert!(plan_cuda.static_hot_slots >= 28 && plan_cuda.static_hot_slots <= 32);

        let small_llama = ModelEntry {
            path: PathBuf::from("llama-4gb.gguf"),
            name: "Llama-Small-Q4".to_string(),
            architecture: "llama".to_string(),
            block_count: 32,
            mtp_layers: 0,
            expert_count: 0,
            context_length: 32768,
            has_ple: false,
            has_mtp: false,
            is_prism_ternary: false,
            total_bytes: 3800 * 1024 * 1024,
            shard_count: 1,
        };
        let plan_l = AutoLaunchPlan::recommend(&small_llama, &hw, BackendChoice::Auto);
        assert_eq!(plan_l.n_gpu_layers, 999);
        assert_eq!(plan_l.n_cpu_moe, 0);
        assert_eq!(plan_l.ctx_len, 8192);
        assert!(plan_l.override_tensors.is_empty());
        assert!(!plan_l.use_mtp);
    }

    #[test]
    fn recommend_increases_n_cpu_moe_for_larger_ctx_override() {
        let hw = HardwareProfile {
            gpu_name: Some("NVIDIA GeForce RTX 3050 6GB".to_string()),
            vram_total_mib: 6144,
            vram_free_mib: 5143,
            ram_total_mib: 16384,
            ram_avail_mib: 12000,
            cpu_threads: 16,
            llama_server_path: Some(PathBuf::from(r"C:\tools\llama-b13070\llama-server.exe")),
            prism_llama_server_path: None,
        };

        let qwen4 = ModelEntry {
            path: PathBuf::from("qwen4-00001-of-00002.gguf"),
            name: "Qwen4-35B-A3B".to_string(),
            architecture: "qwen4exp".to_string(),
            block_count: 41,
            mtp_layers: 1,
            expert_count: 256,
            context_length: 262144,
            has_ple: true,
            has_mtp: true,
            is_prism_ternary: false,
            total_bytes: 28_700 * 1024 * 1024,
            shard_count: 2,
        };
        let plan_16k =
            AutoLaunchPlan::recommend_with_ctx(&qwen4, &hw, BackendChoice::Auto, Some(16384));
        let plan_48k =
            AutoLaunchPlan::recommend_with_ctx(&qwen4, &hw, BackendChoice::Auto, Some(49152));
        assert_eq!(plan_16k.ctx_len, 16384);
        assert_eq!(plan_48k.ctx_len, 49152);
        assert!(
            plan_48k.n_cpu_moe > plan_16k.n_cpu_moe,
            "expected n_cpu_moe to increase from {} to >{} at 49152 ctx",
            plan_16k.n_cpu_moe,
            plan_48k.n_cpu_moe
        );

        let deepseek = ModelEntry {
            path: PathBuf::from("deepseek-moe.gguf"),
            name: "DeepSeek-MoE".to_string(),
            architecture: "deepseek2".to_string(),
            block_count: 32,
            mtp_layers: 0,
            expert_count: 64,
            context_length: 131072,
            has_ple: false,
            has_mtp: false,
            is_prism_ternary: false,
            total_bytes: 16_000 * 1024 * 1024,
            shard_count: 1,
        };
        let ds_16k =
            AutoLaunchPlan::recommend_with_ctx(&deepseek, &hw, BackendChoice::Auto, Some(16384));
        let ds_48k =
            AutoLaunchPlan::recommend_with_ctx(&deepseek, &hw, BackendChoice::Auto, Some(49152));
        assert!(
            ds_48k.n_cpu_moe > ds_16k.n_cpu_moe,
            "expected deepseek2 n_cpu_moe to increase at 49152 ctx ({} -> {})",
            ds_16k.n_cpu_moe,
            ds_48k.n_cpu_moe
        );
    }

    #[test]
    fn reasoning_capability_classifies_qwen4_r1_and_llama() {
        let mk = |name: &str, arch: &str| ModelEntry {
            path: PathBuf::from(format!("{}.gguf", name)),
            name: name.to_string(),
            architecture: arch.to_string(),
            block_count: 32,
            mtp_layers: 0,
            expert_count: 0,
            context_length: 32768,
            has_ple: false,
            has_mtp: false,
            is_prism_ternary: false,
            total_bytes: 4_000_000_000,
            shard_count: 1,
        };

        assert_eq!(
            mk("Qwen4-35B-A3B", "qwen4exp").reasoning_capability(),
            ReasoningCapability::ToggleAndEffort
        );
        assert_eq!(
            mk("GLM-4-9B", "chatglm").reasoning_capability(),
            ReasoningCapability::ToggleAndEffort
        );
        assert_eq!(
            mk("DeepSeek-R1-Distill-Qwen-7B", "qwen2").reasoning_capability(),
            ReasoningCapability::EffortOnly
        );
        assert_eq!(
            mk("Meta-Llama-3.1-8B-Instruct", "llama").reasoning_capability(),
            ReasoningCapability::None
        );
    }

    #[test]
    fn detects_prism_ternary_from_filename_or_tensor_type_and_plans_offload() {
        use qwen4_core::gguf::{MetadataValue, TensorInfo};
        use std::collections::HashMap;

        let make_gguf = |ggml_type: u32| -> GgufFile {
            let mut metadata = HashMap::new();
            metadata.insert(
                "general.architecture".to_string(),
                MetadataValue::Str("qwen3".to_string()),
            );
            metadata.insert(
                "qwen3.block_count".to_string(),
                MetadataValue::UInt32(36),
            );
            metadata.insert(
                "qwen3.context_length".to_string(),
                MetadataValue::UInt32(32768),
            );
            GgufFile {
                version: 3,
                tensor_count: 1,
                metadata,
                tensors: vec![TensorInfo {
                    name: "blk.0.attn_q.weight".to_string(),
                    dims: vec![4096, 4096],
                    ggml_type,
                    offset: 0,
                }],
                data_offset: 32,
            }
        };

        let by_ptq_name = ModelEntry::from_parsed_gguf(
            Path::new("PrismML-Bonsai-8B-PTQ1_0.gguf"),
            &make_gguf(0),
            6_230_000_000,
            1,
        );
        assert!(by_ptq_name.is_prism_ternary);

        let by_pq_name = ModelEntry::from_parsed_gguf(
            Path::new("PrismML-Bonsai-4B-PQ2_0-mtp.gguf"),
            &make_gguf(0),
            2_500_000_000,
            1,
        );
        assert!(by_pq_name.is_prism_ternary);
        assert!(by_pq_name.has_mtp);

        let by_tensor_type = ModelEntry::from_parsed_gguf(
            Path::new("Bonsai-Custom-Weights.gguf"),
            &make_gguf(40),
            6_230_000_000,
            1,
        );
        assert!(by_tensor_type.is_prism_ternary);

        let standard = ModelEntry::from_parsed_gguf(
            Path::new("Qwen3-8B-Q4_K_M.gguf"),
            &make_gguf(12),
            4_800_000_000,
            1,
        );
        assert!(!standard.is_prism_ternary);

        let hw = HardwareProfile {
            gpu_name: Some("NVIDIA GeForce RTX 3050 6GB".to_string()),
            vram_total_mib: 6144,
            vram_free_mib: 5056,
            ram_total_mib: 16384,
            ram_avail_mib: 12000,
            cpu_threads: 16,
            llama_server_path: None,
            prism_llama_server_path: Some(PathBuf::from(
                r"C:\Users\Test\AppData\Local\MoEForAll\runtimes-prism\llama-server.exe",
            )),
        };

        let partial_plan = AutoLaunchPlan::recommend(&by_ptq_name, &hw, BackendChoice::Auto);
        assert_eq!(partial_plan.effective_backend, BackendChoice::TurboLlamaCpp);
        assert_eq!(partial_plan.ctx_len, 16384);
        assert_eq!(partial_plan.ctk, "f16");
        assert_eq!(partial_plan.ctv, "f16");
        assert_eq!(partial_plan.n_gpu_layers, -1);

        let full_plan = AutoLaunchPlan::recommend(&by_pq_name, &hw, BackendChoice::Auto);
        assert_eq!(full_plan.effective_backend, BackendChoice::TurboLlamaCpp);
        assert_eq!(full_plan.ctk, "f16");
        assert_eq!(full_plan.ctv, "f16");
        assert_eq!(full_plan.n_gpu_layers, -1);
        assert!(full_plan.use_mtp);

        // Non-Prism model on 6 GB GPU still uses q8_0 KV cache
        let std_hw = HardwareProfile {
            llama_server_path: Some(PathBuf::from("llama-server.exe")),
            ..hw
        };
        let std_plan = AutoLaunchPlan::recommend(&standard, &std_hw, BackendChoice::Auto);
        assert_eq!(std_plan.ctk, "q8_0");
        assert_eq!(std_plan.ctv, "q8_0");
    }

    fn write_synthetic_lora_gguf(path: &Path, arch: &str, name: &str, include_general_type: bool) {
        let mut buf = Vec::new();
        let write_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let write_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let write_str = |b: &mut Vec<u8>, s: &str| {
            write_u64(b, s.len() as u64);
            b.extend_from_slice(s.as_bytes());
        };

        let kv_count = if include_general_type { 4 } else { 3 };
        buf.extend_from_slice(b"GGUF");
        write_u32(&mut buf, 3);
        write_u64(&mut buf, 0);
        write_u64(&mut buf, kv_count);

        write_str(&mut buf, "general.architecture");
        write_u32(&mut buf, 8);
        write_str(&mut buf, arch);

        write_str(&mut buf, "general.name");
        write_u32(&mut buf, 8);
        write_str(&mut buf, name);

        if include_general_type {
            write_str(&mut buf, "general.type");
            write_u32(&mut buf, 8);
            write_str(&mut buf, "adapter");
        }

        write_str(&mut buf, "adapter.type");
        write_u32(&mut buf, 8);
        write_str(&mut buf, "lora");

        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn scan_models_dir_skips_adapter_ggufs_and_inspect_lora_parses_them() {
        let root = std::env::temp_dir().join(format!("qwen4_lora_scan_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();

        let base_model = root.join("Qwen4-35B-A3B.gguf");
        let adapter_full = root.join("Qwen4-35B-A3B-Cyber-LoRA.gguf");
        let adapter_type_only = root.join("Custom-Lora-Only.gguf");

        write_synthetic_gguf_header(&base_model, "qwen4exp", "Qwen4-35B-A3B", 41);
        write_synthetic_lora_gguf(&adapter_full, "qwen4exp", "Qwen4-35B-A3B-Cyber-LoRA", true);
        write_synthetic_lora_gguf(&adapter_type_only, "llama", "Custom-Lora-Only", false);

        let entries = scan_models_dir(&root);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "Qwen4-35B-A3B");

        assert!(inspect_lora_gguf(&base_model).is_none());

        let parsed = inspect_lora_gguf(&adapter_full).expect("expected adapter GGUF to parse");
        assert_eq!(parsed.name, "Qwen4-35B-A3B-Cyber-LoRA");
        assert_eq!(parsed.architecture, "qwen4exp");
        assert_eq!(parsed.path, adapter_full);
        assert_eq!(
            parsed.size_bytes,
            std::fs::metadata(&adapter_full).unwrap().len()
        );

        let parsed_alt =
            inspect_lora_gguf(&adapter_type_only).expect("expected adapter.type=lora to parse");
        assert_eq!(parsed_alt.name, "Custom-Lora-Only");
        assert_eq!(parsed_alt.architecture, "llama");

        let _ = std::fs::remove_dir_all(&root);
    }
}
