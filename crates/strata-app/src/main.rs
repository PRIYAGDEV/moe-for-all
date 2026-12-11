//! MOE FOR ALL — Native pure-Rust multi-model MoE + Dense LLM studio with
//! Local OpenAI + Ollama HTTP API (`127.0.0.1:11435`) and Hugging Face GGUF Hub.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod api_server;
mod backend;
mod hub;

use api_server::{ApiServerHandle, ApiSharedState};
use backend::{AppCommand, AppEvent, BackendHandle, ChatMessage, ReasoningMode};
use eframe::egui::{self, Color32, CornerRadius, FontId, RichText, Stroke};
use hub::{
    curated_catalog, evaluate_fit, format_compact_count, prism_runtime_install_dir,
    runtime_install_dir, CatalogModel, FitLevel, HfModelCard, HfQuantOption, HfSort, HubEvent,
    HubWorker,
};
use qwen4_engine::registry::{
    inspect_lora_gguf, AutoLaunchPlan, BackendChoice, HardwareProfile, LoraEntry, ModelEntry,
    ReasoningCapability,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;

const BG_CANVAS: Color32 = Color32::from_rgb(15, 23, 42); // #0F172A OLED Canvas
const BG_PANEL: Color32 = Color32::from_rgb(19, 27, 46); // #131B2E Sidebar / Panel
const BG_CARD: Color32 = Color32::from_rgb(27, 35, 54); // #1B2336 Card
const BG_INPUT: Color32 = Color32::from_rgb(39, 47, 66); // #272F42 Muted / Input
const BG_CODE: Color32 = Color32::from_rgb(9, 14, 26); // Deep OLED code block
const BG_USER_BUBBLE: Color32 = Color32::from_rgb(23, 37, 74); // Tinted user message card
const ACCENT: Color32 = Color32::from_rgb(59, 130, 246); // #3B82F6 Electric Blue
const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248); // #38BDF8 Info / Highlight
const DANGER: Color32 = Color32::from_rgb(239, 68, 68); // #EF4444 Unload / Stop / Danger
const SUCCESS: Color32 = Color32::from_rgb(34, 197, 94); // #22C55E Primary CTA / Emerald
const AMBER: Color32 = Color32::from_rgb(245, 158, 11); // #F59E0B Hybrid / Warning
const TEXT_PRIMARY: Color32 = Color32::from_rgb(248, 250, 252); // #F8FAFC Foreground
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184); // #94A3B8 Muted text
const BORDER_SUBTLE: Color32 = Color32::from_rgb(51, 65, 85); // #334155 Subtle 1px border
const BORDER_HOVER: Color32 = Color32::from_rgb(71, 85, 105); // #475569 Hover border

const STARTER_PROMPTS: [&str; 3] = [
    "Write a Python linked-list reverser",
    "Build a 3D Three.js interactive page",
    "Explain MoE routing in 5 bullets",
];

const DEFAULT_CYBER_LORA_PATH: &str = r"D:\Qwen4-35B-A3B-Cyber-LoRA.gguf";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SidebarTab {
    Library,
    ModelHub,
    ApiSettings,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MessageSegment<'a> {
    Text(&'a str),
    Code { lang: &'a str, code: &'a str },
    Think { content: &'a str, closed: bool },
}

fn split_markdown_blocks(input: &str) -> Vec<MessageSegment<'_>> {
    let mut segments = Vec::new();
    let mut rest = input;

    while let Some(start_idx) = rest.find("```") {
        let before = &rest[..start_idx];
        if !before.is_empty() {
            segments.push(MessageSegment::Text(before));
        }
        let after_fence = &rest[start_idx + 3..];
        let (lang, body_start) = match after_fence.find('\n') {
            Some(nl) => (after_fence[..nl].trim(), &after_fence[nl + 1..]),
            None => ("", after_fence),
        };
        if let Some(end_idx) = body_start.find("```") {
            let code = body_start[..end_idx].trim_end_matches(['\r', '\n']);
            segments.push(MessageSegment::Code { lang, code });
            rest = body_start[end_idx + 3..].trim_start_matches(['\r', '\n']);
        } else {
            segments.push(MessageSegment::Code {
                lang,
                code: body_start,
            });
            rest = "";
            break;
        }
    }

    if !rest.is_empty() {
        segments.push(MessageSegment::Text(rest));
    }
    segments
}

fn split_message_segments(input: &str) -> Vec<MessageSegment<'_>> {
    let mut out = Vec::new();
    let mut rest = input;

    while let Some(start_idx) = rest.find("<think>") {
        let before = rest[..start_idx].trim_end_matches(['\r', '\n']);
        if !before.is_empty() {
            out.extend(split_markdown_blocks(before));
        }
        let after_open = &rest[start_idx + "<think>".len()..];
        if let Some(end_idx) = after_open.find("</think>") {
            let content = after_open[..end_idx].trim();
            out.push(MessageSegment::Think {
                content,
                closed: true,
            });
            rest = after_open[end_idx + "</think>".len()..].trim_start_matches(['\r', '\n']);
        } else {
            out.push(MessageSegment::Think {
                content: after_open.trim_start_matches(['\r', '\n']),
                closed: false,
            });
            rest = "";
            break;
        }
    }

    if !rest.is_empty() {
        out.extend(split_markdown_blocks(rest));
    }
    out
}

fn context_usage_summary(used: usize, total: usize) -> (usize, f32) {
    let left = total.saturating_sub(used);
    let frac = if total > 0 {
        (used as f32 / total as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (left, frac)
}

const SYSTEM_PROMPT_PRESETS: [(&str, &str); 4] = [
    ("Clear", ""),
    (
        "Coder",
        "You are an expert software engineer. Write clean, complete, bug-free code with concise explanations.",
    ),
    ("Concise", "Be direct, accurate, and concise. Skip filler."),
    (
        "Direct",
        "Answer directly and thoroughly without unnecessary caveats.",
    ),
];

fn estimate_context_tokens(messages: &[ChatMessage], system_prompt: &str) -> usize {
    let total_chars: usize = messages.iter().map(|m| m.content.chars().count()).sum();
    (total_chars / 4) + (system_prompt.trim().len() / 4)
}

fn format_with_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn preview_html_in_browser(html: &str) -> Result<PathBuf, String> {
    let path = std::env::temp_dir().join("moe-for-all-preview.html");
    std::fs::write(&path, html)
        .map_err(|e| format!("failed to write {}: {}", path.display(), e))?;
    let path_str = path.to_string_lossy().to_string();
    let mut cmd = std::process::Command::new("cmd");
    cmd.args(["/C", "start", "", &path_str]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd.spawn()
        .map_err(|e| format!("failed to open HTML preview: {}", e))?;
    Ok(path)
}

fn fit_badge_colors(level: FitLevel) -> (&'static str, Color32) {
    match level {
        FitLevel::FitsVram => ("Fits VRAM", SUCCESS),
        FitLevel::HybridMoe => ("Hybrid MoE", AMBER),
        FitLevel::TooLarge => ("Too Large", DANGER),
    }
}

fn lora_matches_model(
    lora_path_input: &str,
    lora_info: Option<&LoraEntry>,
    model: &ModelEntry,
) -> bool {
    let trimmed = lora_path_input.trim();
    if trimmed.is_empty() || !Path::new(trimmed).exists() {
        return false;
    }
    match lora_info {
        Some(info) => {
            info.architecture == "unknown" || info.architecture.eq_ignore_ascii_case(&model.architecture)
        }
        None => model.architecture.eq_ignore_ascii_case("qwen4exp"),
    }
}

struct MoeForAllApp {
    backend: BackendHandle,
    hub_worker: HubWorker,
    api_shared: Arc<RwLock<ApiSharedState>>,
    api_server: Option<ApiServerHandle>,
    api_enabled: bool,
    api_port: u16,
    api_token: String,
    api_error: Option<String>,

    sidebar_tab: SidebarTab,
    hw: HardwareProfile,
    models_dir: String,
    models: Vec<ModelEntry>,
    selected_idx: Option<usize>,

    backend_choice: BackendChoice,
    ctx_override: usize,
    max_tokens: usize,
    temperature: f32,
    reasoning_mode: ReasoningMode,
    reasoning_cap: ReasoningCapability,
    lora_path_input: String,
    lora_scale: f32,
    lora_enabled: bool,
    lora_info: Option<LoraEntry>,

    active_model: Option<String>,
    active_backend_label: String,
    loaded_model_path: Option<PathBuf>,
    loaded_plan: Option<AutoLaunchPlan>,
    pending_load: Option<(PathBuf, AutoLaunchPlan)>,
    ctx_used_tokens: usize,
    status_text: String,
    is_loading: bool,
    is_generating: bool,
    live_tok_s: f64,
    last_tps: f64,
    streamed_chunks: usize,
    gen_started_at: Option<Instant>,

    // Model Hub state
    catalog: Vec<CatalogModel>,
    hf_query: String,
    hf_repo_input: String,
    hf_sort: HfSort,
    hf_gguf_only: bool,
    hf_limit: usize,
    hf_token: String,
    hub_loaded_once: bool,
    hf_searching: bool,
    hf_cards: Vec<HfModelCard>,
    hf_inspected_repo: Option<String>,
    hf_inspected_done: bool,
    hf_repo_files: Vec<HfQuantOption>,
    hub_status: String,
    download_active: bool,
    download_label: String,
    download_bytes: u64,
    download_total: u64,
    download_speed_mbps: f64,
    runtime_fetching: bool,
    runtime_fetch_is_prism: bool,
    runtime_status: String,

    messages: Vec<ChatMessage>,
    composer: String,
    system_prompt: String,
    show_system_prompt_bar: bool,
    copied_flash_until: Option<Instant>,
}

impl MoeForAllApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_strata_theme(&cc.egui_ctx);
        configure_fallback_fonts(&cc.egui_ctx);
        let backend = BackendHandle::start(cc.egui_ctx.clone());
        let hub_worker = HubWorker::new();
        let default_dir = PathBuf::from(r"C:\models");
        let models_dir = default_dir.to_string_lossy().to_string();
        if default_dir.is_dir() {
            backend.send(AppCommand::ScanModels(default_dir));
        }

        let api_token = api_server::generate_api_token();
        let api_shared = Arc::new(RwLock::new(ApiSharedState {
            auth_token: Some(api_token.clone()),
            ..Default::default()
        }));
        let api_port = 11435u16;
        let (api_server, api_enabled, api_error) =
            match ApiServerHandle::start(api_port, Arc::clone(&api_shared)) {
                Ok(handle) => (Some(handle), true, None),
                Err(e) => (None, false, Some(e)),
            };

        let default_lora = Path::new(DEFAULT_CYBER_LORA_PATH);
        let (lora_path_input, lora_enabled, lora_info) = if default_lora.exists() {
            (
                DEFAULT_CYBER_LORA_PATH.to_string(),
                true,
                inspect_lora_gguf(default_lora),
            )
        } else {
            (String::new(), false, None)
        };

        Self {
            backend,
            hub_worker,
            api_shared,
            api_server,
            api_enabled,
            api_port,
            api_token,
            api_error,
            sidebar_tab: SidebarTab::Library,
            hw: HardwareProfile::detect(),
            models_dir,
            models: Vec::new(),
            selected_idx: None,
            backend_choice: BackendChoice::Auto,
            ctx_override: 0,
            max_tokens: 0,
            temperature: 0.7,
            reasoning_mode: ReasoningMode::Off,
            reasoning_cap: ReasoningCapability::None,
            lora_path_input,
            lora_scale: 1.0,
            lora_enabled,
            lora_info,
            active_model: None,
            active_backend_label: "No Model".to_string(),
            loaded_model_path: None,
            loaded_plan: None,
            pending_load: None,
            ctx_used_tokens: 0,
            status_text: "Ready — select a GGUF model or browse Model Hub.".to_string(),
            is_loading: false,
            is_generating: false,
            live_tok_s: 0.0,
            last_tps: 0.0,
            streamed_chunks: 0,
            gen_started_at: None,
            catalog: curated_catalog(),
            hf_query: String::new(),
            hf_repo_input: "unsloth/Qwen4-35B-A3B-GGUF".to_string(),
            hf_sort: HfSort::Trending,
            hf_gguf_only: true,
            hf_limit: 30,
            hf_token: String::new(),
            hub_loaded_once: false,
            hf_searching: false,
            hf_cards: Vec::new(),
            hf_inspected_repo: None,
            hf_inspected_done: false,
            hf_repo_files: Vec::new(),
            hub_status: "Open Model Hub to browse live Hugging Face models.".to_string(),
            download_active: false,
            download_label: String::new(),
            download_bytes: 0,
            download_total: 0,
            download_speed_mbps: 0.0,
            runtime_fetching: false,
            runtime_fetch_is_prism: false,
            runtime_status: String::new(),
            messages: Vec::new(),
            composer: String::new(),
            system_prompt: String::new(),
            show_system_prompt_bar: false,
            copied_flash_until: None,
        }
    }

    fn sync_api_token(&self) {
        let mut guard = self.api_shared.write().expect("API shared lock poisoned");
        let trimmed = self.api_token.trim();
        guard.auth_token = (!trimmed.is_empty()).then(|| trimmed.to_string());
    }

    fn restart_api(&mut self, enable: bool, port: u16) {
        if let Some(mut old) = self.api_server.take() {
            old.stop();
        }
        self.api_port = port;
        if !enable {
            self.api_enabled = false;
            self.api_error = None;
            return;
        }
        match ApiServerHandle::start(port, Arc::clone(&self.api_shared)) {
            Ok(h) => {
                self.api_server = Some(h);
                self.api_enabled = true;
                self.api_error = None;
            }
            Err(e) => {
                self.api_server = None;
                self.api_enabled = false;
                self.api_error = Some(e);
            }
        }
    }

    fn process_events(&mut self) {
        for ev in self.backend.drain_events() {
            match ev {
                AppEvent::ModelsScanned(list) => {
                    {
                        let mut guard = self.api_shared.write().expect("API shared lock poisoned");
                        guard.models = list.clone();
                    }
                    self.models = list;
                    if !self.models.is_empty() && self.selected_idx.is_none() {
                        self.selected_idx = Some(0);
                    }
                }
                AppEvent::HardwareUpdated(hw) => {
                    self.hw = hw;
                }
                AppEvent::StatusChanged { message, busy } => {
                    self.status_text = message;
                    self.is_loading = busy;
                }
                AppEvent::ModelLoaded {
                    model_name,
                    backend_label,
                    vram_note,
                    reasoning_cap,
                } => {
                    {
                        let mut guard = self.api_shared.write().expect("API shared lock poisoned");
                        guard.active_model = Some(model_name.clone());
                        guard.turbo_ready = backend_label.starts_with("Turbo");
                        guard.active_backend = backend_label.clone();
                    }
                    if let Some((path, plan)) = self.pending_load.take() {
                        self.loaded_model_path = Some(path);
                        self.loaded_plan = Some(plan);
                    }
                    self.reasoning_cap = reasoning_cap;
                    self.reasoning_mode = match reasoning_cap {
                        ReasoningCapability::ToggleAndEffort => ReasoningMode::Off,
                        ReasoningCapability::EffortOnly => ReasoningMode::Medium,
                        ReasoningCapability::None => ReasoningMode::Off,
                    };
                    self.active_model = Some(model_name.clone());
                    self.active_backend_label = backend_label;
                    self.status_text = format!("Loaded {} — {}", model_name, vram_note);
                    self.is_loading = false;
                }
                AppEvent::ModelUnloaded => {
                    {
                        let mut guard = self.api_shared.write().expect("API shared lock poisoned");
                        guard.active_model = None;
                        guard.turbo_ready = false;
                        guard.active_backend.clear();
                    }
                    self.active_model = None;
                    self.active_backend_label = "No Model".to_string();
                    self.loaded_model_path = None;
                    self.loaded_plan = None;
                    self.pending_load = None;
                    self.reasoning_cap = ReasoningCapability::None;
                    self.reasoning_mode = ReasoningMode::Off;
                    self.ctx_used_tokens = 0;
                    self.is_loading = false;
                    self.is_generating = false;
                    self.live_tok_s = 0.0;
                    self.last_tps = 0.0;
                    self.gen_started_at = None;
                }
                AppEvent::LoadFailed(err) => {
                    {
                        let mut guard = self.api_shared.write().expect("API shared lock poisoned");
                        guard.active_model = None;
                        guard.turbo_ready = false;
                    }
                    self.pending_load = None;
                    self.is_loading = false;
                    self.status_text = format!("Load error: {}", err);
                }
                AppEvent::TokenDelta(delta) => {
                    self.streamed_chunks += 1;
                    self.ctx_used_tokens = self.ctx_used_tokens.saturating_add(1);
                    if let Some(t0) = self.gen_started_at {
                        let secs = t0.elapsed().as_secs_f64();
                        if self.streamed_chunks >= 2 && secs > 0.05 {
                            self.live_tok_s = (self.streamed_chunks - 1) as f64 / secs;
                        }
                    } else {
                        self.gen_started_at = Some(Instant::now());
                    }
                    if let Some(last) = self.messages.last_mut() {
                        if last.role == "assistant" {
                            last.content.push_str(&delta);
                        }
                    }
                }
                AppEvent::GenerationDone {
                    tokens,
                    tok_s,
                    ctx_used,
                } => {
                    self.is_generating = false;
                    self.live_tok_s = tok_s;
                    self.last_tps = tok_s;
                    self.gen_started_at = None;
                    let fallback_ctx =
                        estimate_context_tokens(&self.messages, &self.system_prompt).max(tokens);
                    self.ctx_used_tokens = ctx_used
                        .filter(|&c| c > 0)
                        .unwrap_or(fallback_ctx);
                    self.status_text = format!("Done ({} tokens @ {:.2} tok/s)", tokens, tok_s);
                }
                AppEvent::GenerationFailed(err) => {
                    self.is_generating = false;
                    self.gen_started_at = None;
                    self.status_text = format!("Generation error: {}", err);
                }
            }
        }

        for hev in self.hub_worker.drain_events() {
            match hev {
                HubEvent::BrowseDone(res) => {
                    self.hf_searching = false;
                    match res {
                        Ok(cards) => {
                            self.hub_status = format!("Showing {} Hugging Face models.", cards.len());
                            self.hf_cards = cards;
                        }
                        Err(e) => {
                            self.hub_status = format!("Hub error: {}", e);
                        }
                    }
                }
                HubEvent::RepoQuantsDone { repo_id, result } => {
                    self.hf_searching = false;
                    self.hf_inspected_repo = Some(repo_id.clone());
                    self.hf_inspected_done = true;
                    match result {
                        Ok(groups) => {
                            self.hub_status = if groups.is_empty() {
                                format!("{}: 0 .gguf files found.", repo_id)
                            } else {
                                format!("{}: {} GGUF quant(s) available.", repo_id, groups.len())
                            };
                            self.hf_repo_files = groups;
                        }
                        Err(e) => {
                            self.hf_repo_files.clear();
                            self.hub_status = format!("Repo inspect failed: {}", e);
                        }
                    }
                }
                HubEvent::DownloadProgress {
                    label,
                    downloaded_bytes,
                    total_bytes,
                    speed_mbps,
                } => {
                    self.download_label = label;
                    self.download_bytes = downloaded_bytes;
                    self.download_total = total_bytes;
                    self.download_speed_mbps = speed_mbps;
                }
                HubEvent::DownloadFinished(res) => {
                    self.download_active = false;
                    match res {
                        Ok(dir) => {
                            self.hub_status = format!("Downloaded to {}", dir.display());
                            self.backend
                                .send(AppCommand::ScanModels(PathBuf::from(&self.models_dir)));
                        }
                        Err(e) => {
                            self.hub_status = e;
                        }
                    }
                }
                HubEvent::RuntimeFetchStatus(msg) => {
                    self.runtime_status = msg;
                }
                HubEvent::RuntimeFetchFinished(res) => {
                    self.runtime_fetching = false;
                    self.runtime_fetch_is_prism = false;
                    match res {
                        Ok(p) => {
                            self.hw = HardwareProfile::detect();
                            self.runtime_status = format!("Installed runtime at {}", p.display());
                        }
                        Err(e) => {
                            self.runtime_status = if e.to_ascii_lowercase().contains("cancelled") {
                                e
                            } else {
                                format!("Runtime fetch error: {}", e)
                            };
                        }
                    }
                }
            }
        }
    }

    fn begin_runtime_fetch(&mut self, ctx: &egui::Context, is_prism: bool) {
        self.runtime_fetching = true;
        self.runtime_fetch_is_prism = is_prism;
        self.download_bytes = 0;
        self.download_total = 0;
        self.download_speed_mbps = 0.0;
        self.download_label.clear();
        if is_prism {
            self.runtime_status = "Starting PrismML llama.cpp runtime download...".to_string();
            self.hub_worker
                .start_prism_runtime_fetch(ctx.clone(), self.hw.gpu_name.is_some());
        } else {
            self.runtime_status = "Starting llama.cpp runtime download...".to_string();
            self.hub_worker
                .start_runtime_fetch(ctx.clone(), self.hw.gpu_name.is_some());
        }
    }

    fn render_runtime_progress_ui(
        ui: &mut egui::Ui,
        download_label: &str,
        runtime_status: &str,
        downloaded_bytes: u64,
        total_bytes: u64,
        speed_mbps: f64,
    ) -> bool {
        let mut cancel_clicked = false;
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(BG_CANVAS)
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::same(6))
            .stroke(Stroke::new(1.0_f32, ACCENT.linear_multiply(0.7)))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let header = if !download_label.is_empty() {
                    download_label
                } else if !runtime_status.is_empty() {
                    runtime_status
                } else {
                    "Preparing runtime fetch..."
                };
                ui.label(
                    RichText::new(header)
                        .size(10.5)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                let (frac, bar_text) = format_runtime_progress_bar(
                    downloaded_bytes,
                    total_bytes,
                    speed_mbps,
                    runtime_status,
                );
                ui.add(egui::ProgressBar::new(frac).fill(ACCENT).text(bar_text));
                if !runtime_status.is_empty()
                    && (runtime_status.starts_with("Verifying")
                        || runtime_status.starts_with("Validating")
                        || runtime_status.starts_with("Extracting")
                        || runtime_status.starts_with("Cancelling"))
                {
                    ui.label(RichText::new(runtime_status).size(10.0).color(TEXT_MUTED));
                }
                ui.add_space(4.0);
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Cancel")
                                .size(11.0)
                                .color(Color32::WHITE),
                        )
                        .fill(DANGER)
                        .corner_radius(CornerRadius::same(6)),
                    )
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    cancel_clicked = true;
                }
            });
        cancel_clicked
    }

    fn effective_ctx_override(&self) -> Option<usize> {
        (self.ctx_override > 0).then_some(self.ctx_override)
    }

    fn current_plan(&self) -> Option<AutoLaunchPlan> {
        let model = self.selected_idx.and_then(|i| self.models.get(i))?;
        let plan = AutoLaunchPlan::recommend_with_ctx(
            model,
            &self.hw,
            self.backend_choice,
            self.effective_ctx_override(),
        );
        Some(plan)
    }

    fn refresh_lora_info(&mut self) {
        let trimmed = self.lora_path_input.trim();
        self.lora_info = if trimmed.is_empty() {
            None
        } else {
            inspect_lora_gguf(Path::new(trimmed))
        };
    }

    fn clear_lora(&mut self) {
        self.lora_path_input.clear();
        self.lora_enabled = false;
        self.lora_scale = 1.0;
        self.lora_info = None;
        if self.active_model.is_some() {
            self.status_text = "LoRA cleared — click Unload -> Load to apply.".to_string();
        }
    }

    fn model_matches_lora(&self, model: &ModelEntry) -> bool {
        lora_matches_model(&self.lora_path_input, self.lora_info.as_ref(), model)
    }

    fn effective_lora_for_model(&self, model: &ModelEntry) -> Option<PathBuf> {
        if !self.lora_enabled {
            return None;
        }
        let trimmed = self.lora_path_input.trim();
        if trimmed.is_empty() {
            return None;
        }
        let path = PathBuf::from(trimmed);
        if !path.exists() {
            return None;
        }
        if let Some(info) = &self.lora_info {
            if info.architecture != "unknown"
                && !info.architecture.eq_ignore_ascii_case(&model.architecture)
            {
                return None;
            }
        }
        Some(path)
    }

    fn trigger_load(&mut self, idx: usize) {
        if let Some(model) = self.models.get(idx).cloned() {
            self.selected_idx = Some(idx);
            let ctx_override = self.effective_ctx_override();
            let plan = AutoLaunchPlan::recommend_with_ctx(
                &model,
                &self.hw,
                self.backend_choice,
                ctx_override,
            );
            let predictor = PathBuf::from(r"traces\m1-predictor.json");
            let predictor_path = predictor.is_file().then_some(predictor);
            let lora_path = self.effective_lora_for_model(&model);
            let lora_scale = self.lora_scale;
            self.is_loading = true;
            self.pending_load = Some((model.path.clone(), plan.clone()));
            self.status_text = if let Some(lp) = &lora_path {
                let lora_name = lp.file_stem().and_then(|s| s.to_str()).unwrap_or("LoRA");
                format!("Loading {} + {}...", model.name, lora_name)
            } else {
                format!("Loading {}...", model.name)
            };
            self.backend.send(AppCommand::LoadModel {
                model,
                plan,
                ctx_override,
                predictor_path,
                lora_path,
                lora_scale,
            });
        }
    }

    fn trigger_unload(&mut self) {
        if self.active_model.is_none() && !self.is_loading {
            return;
        }
        self.backend.cancel_generation();
        self.backend.send(AppCommand::Unload);
        {
            let mut guard = self.api_shared.write().expect("API shared lock poisoned");
            guard.active_model = None;
            guard.turbo_ready = false;
            guard.active_backend.clear();
        }
        self.is_generating = false;
        self.is_loading = false;
        self.active_model = None;
        self.active_backend_label = "No Model".to_string();
        self.loaded_model_path = None;
        self.loaded_plan = None;
        self.pending_load = None;
        self.reasoning_cap = ReasoningCapability::None;
        self.reasoning_mode = ReasoningMode::Off;
        self.ctx_used_tokens = 0;
        self.live_tok_s = 0.0;
        self.last_tps = 0.0;
        self.gen_started_at = None;
        self.status_text = "Unloading model...".to_string();
    }

    fn dispatch_generation(&mut self) {
        if self.active_model.is_none() {
            self.status_text = "Load a model from the left sidebar first.".to_string();
            return;
        }
        let request_messages = self.messages.clone();
        self.ctx_used_tokens = estimate_context_tokens(&request_messages, &self.system_prompt);
        self.messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: String::new(),
        });
        self.is_generating = true;
        self.streamed_chunks = 0;
        self.live_tok_s = 0.0;
        self.gen_started_at = None;
        self.backend.reset_cancel();
        self.backend.send(AppCommand::Generate {
            messages: request_messages,
            system_prompt: self.system_prompt.clone(),
            max_tokens: self.max_tokens,
            temperature: self.temperature,
            reasoning: self.reasoning_mode,
            reasoning_cap: self.reasoning_cap,
        });
    }

    fn trigger_send(&mut self) {
        let text = self.composer.trim().to_string();
        if text.is_empty() || self.is_generating || self.is_loading {
            return;
        }
        if self.active_model.is_none() {
            self.status_text = "Load a model from the left sidebar first.".to_string();
            return;
        }
        self.composer.clear();
        self.messages.push(ChatMessage {
            role: "user".to_string(),
            content: text,
        });
        self.dispatch_generation();
    }

    fn trigger_regenerate(&mut self) {
        if self.is_generating || self.is_loading || self.active_model.is_none() {
            return;
        }
        if self.messages.last().is_some_and(|m| m.role == "assistant") {
            self.messages.pop();
        }
        if self.messages.is_empty() {
            return;
        }
        self.dispatch_generation();
    }

    fn trigger_continue(&mut self) {
        if self.is_generating || self.is_loading || self.active_model.is_none() {
            return;
        }
        self.messages.push(ChatMessage {
            role: "user".to_string(),
            content: "Continue exactly where you left off.".to_string(),
        });
        self.dispatch_generation();
    }

    fn clear_chat(&mut self) {
        self.messages.clear();
        self.live_tok_s = 0.0;
        self.last_tps = 0.0;
        self.ctx_used_tokens = 0;
    }

    fn render_fit_badge(ui: &mut egui::Ui, size_bytes: u64, is_moe: bool, hw: &HardwareProfile) {
        let (level, tooltip) = evaluate_fit(size_bytes, is_moe, hw);
        let (label, color) = fit_badge_colors(level);
        egui::Frame::new()
            .fill(color.linear_multiply(0.22))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(6, 2))
            .stroke(Stroke::new(1.0_f32, color))
            .show(ui, |ui| {
                ui.label(RichText::new(label).size(10.5).strong().color(color))
                    .on_hover_text(tooltip);
            });
    }

    fn render_library_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Model Library")
                    .strong()
                    .size(13.5)
                    .color(TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
                if ui
                    .button("Rescan")
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    self.backend
                        .send(AppCommand::ScanModels(PathBuf::from(&self.models_dir)));
                }
            });
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let input_w = (ui.available_width() - 72.0).max(120.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.models_dir)
                    .desired_width(input_w)
                    .hint_text(r"C:\models"),
            );
            ui.spacing_mut().button_padding = egui::vec2(10.0, 5.0);
            if ui
                .button("Scan")
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .clicked()
            {
                self.backend
                    .send(AppCommand::ScanModels(PathBuf::from(&self.models_dir)));
            }
        });
        ui.add_space(8.0);

        let list_max_h = (ui.available_height() - 190.0).max(160.0);
        egui::ScrollArea::vertical()
            .id_salt("model_list")
            .max_height(list_max_h)
            .show(ui, |ui| {
                if self.models.is_empty() {
                    ui.label(
                        RichText::new("No GGUF files found. Visit Model Hub to download one.")
                            .size(12.0)
                            .color(TEXT_MUTED),
                    );
                }
                let mut load_clicked: Option<usize> = None;
                let mut unload_clicked = false;
                let mut fetch_prism_clicked = false;
                let mut cancel_runtime_clicked = false;
                let mut toggle_lora_clicked: Option<bool> = None;
                let mut clear_lora_clicked = false;
                for (idx, m) in self.models.iter().enumerate() {
                    let selected = self.selected_idx == Some(idx);
                    let is_loaded_card = self.active_model.is_some()
                        && self.loaded_model_path.as_ref() == Some(&m.path);
                    let matches_lora = self.model_matches_lora(m);
                    let border = if is_loaded_card {
                        Stroke::new(2.0_f32, SUCCESS)
                    } else if selected {
                        Stroke::new(2.0_f32, ACCENT_CYAN)
                    } else {
                        Stroke::new(1.0_f32, BORDER_SUBTLE)
                    };
                    egui::Frame::new()
                        .fill(BG_CARD)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(10))
                        .stroke(border)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            if ui
                                .add(
                                    egui::Label::new(
                                        RichText::new(&m.name)
                                            .strong()
                                            .size(13.5)
                                            .color(TEXT_PRIMARY),
                                    )
                                    .sense(egui::Sense::click()),
                                )
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .clicked()
                            {
                                self.selected_idx = Some(idx);
                            }
                            ui.add_space(2.0);
                            ui.horizontal_wrapped(|ui| {
                                egui::Frame::new()
                                    .fill(ACCENT.linear_multiply(0.22))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(egui::Margin::symmetric(6, 2))
                                    .stroke(Stroke::new(1.0_f32, ACCENT_CYAN.linear_multiply(0.5)))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(&m.architecture)
                                                .size(10.5)
                                                .color(ACCENT_CYAN),
                                        );
                                    });
                                Self::render_fit_badge(ui, m.total_bytes, m.expert_count > 0, &self.hw);
                                if m.is_prism_ternary {
                                    egui::Frame::new()
                                        .fill(AMBER.linear_multiply(0.18))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(egui::Margin::symmetric(6, 2))
                                        .stroke(Stroke::new(1.0_f32, AMBER.linear_multiply(0.55)))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new("PTQ1_0 / PQ2_0")
                                                    .size(10.5)
                                                    .color(AMBER),
                                            );
                                        });
                                }
                                if matches_lora && self.lora_enabled {
                                    egui::Frame::new()
                                        .fill(SUCCESS.linear_multiply(0.18))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(egui::Margin::symmetric(6, 2))
                                        .stroke(Stroke::new(1.0_f32, SUCCESS.linear_multiply(0.55)))
                                        .show(ui, |ui| {
                                            let badge_txt = if (self.lora_scale - 1.0).abs() > 0.01 {
                                                format!("LoRA {:.2}x", self.lora_scale)
                                            } else {
                                                "LoRA".to_string()
                                            };
                                            ui.label(
                                                RichText::new(badge_txt)
                                                    .size(10.5)
                                                    .color(SUCCESS),
                                            );
                                        });
                                }
                                let gb = m.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                                ui.label(
                                    RichText::new(format!(
                                        "{:.1} GB • {} shard{}",
                                        gb,
                                        m.shard_count,
                                        if m.shard_count == 1 { "" } else { "s" }
                                    ))
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                                );
                            });
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                if is_loaded_card {
                                    if ui
                                        .add_enabled(
                                            !self.is_loading,
                                            egui::Button::new(
                                                RichText::new("Unload")
                                                    .strong()
                                                    .color(TEXT_PRIMARY),
                                            )
                                            .fill(DANGER)
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                                        .clicked()
                                    {
                                        unload_clicked = true;
                                    }
                                } else {
                                    let load_btn = ui
                                        .add_enabled(
                                            !self.is_loading && !self.is_generating,
                                            egui::Button::new(
                                                RichText::new("Load")
                                                    .strong()
                                                    .color(BG_CANVAS),
                                            )
                                            .fill(SUCCESS)
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                                    if load_btn.clicked() {
                                        load_clicked = Some(idx);
                                    }
                                }
                                if matches_lora {
                                    let lora_name = self
                                        .lora_info
                                        .as_ref()
                                        .map(|l| l.name.as_str())
                                        .unwrap_or("LoRA");
                                    let (toggle_lbl, toggle_fill, toggle_txt_col, tip) =
                                        if self.lora_enabled {
                                            (
                                                "Disable LoRA",
                                                ACCENT_CYAN.linear_multiply(0.20),
                                                ACCENT_CYAN,
                                                format!(
                                                    "Active on next load: {} (scale {:.2}). Click to disable.",
                                                    lora_name, self.lora_scale
                                                ),
                                            )
                                        } else {
                                            (
                                                "Enable LoRA",
                                                BG_INPUT,
                                                TEXT_MUTED,
                                                format!(
                                                    "Enable {} (scale {:.2}) for next load.",
                                                    lora_name, self.lora_scale
                                                ),
                                            )
                                        };
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(toggle_lbl)
                                                    .size(11.0)
                                                    .color(toggle_txt_col),
                                            )
                                            .fill(toggle_fill)
                                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .on_hover_text(tip)
                                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                                        .clicked()
                                    {
                                        toggle_lora_clicked = Some(!self.lora_enabled);
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Clear")
                                                    .size(11.0)
                                                    .color(TEXT_MUTED),
                                            )
                                            .fill(BG_INPUT)
                                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                            .corner_radius(CornerRadius::same(6)),
                                        )
                                        .on_hover_text("Clear LoRA path & disable")
                                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                                        .clicked()
                                    {
                                        clear_lora_clicked = true;
                                    }
                                }
                            });
                            if m.is_prism_ternary && self.hw.prism_llama_server_path.is_none() {
                                ui.add_space(4.0);
                                if ui
                                    .add_enabled(
                                        !self.runtime_fetching && !self.download_active,
                                        egui::Button::new(
                                            RichText::new("Fetch PrismML Runtime (PTQ1_0)")
                                                .size(11.0)
                                                .color(Color32::WHITE),
                                        )
                                        .fill(ACCENT)
                                        .corner_radius(CornerRadius::same(6)),
                                    )
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .clicked()
                                {
                                    fetch_prism_clicked = true;
                                }
                                if self.runtime_fetching
                                    && self.runtime_fetch_is_prism
                                    && Self::render_runtime_progress_ui(
                                        ui,
                                        &self.download_label,
                                        &self.runtime_status,
                                        self.download_bytes,
                                        self.download_total,
                                        self.download_speed_mbps,
                                    )
                                {
                                    cancel_runtime_clicked = true;
                                }
                            }
                        });
                    ui.add_space(6.0);
                }
                if cancel_runtime_clicked {
                    self.hub_worker.cancel();
                    self.runtime_status = "Cancelling runtime download...".to_string();
                }
                if fetch_prism_clicked {
                    self.begin_runtime_fetch(ui.ctx(), true);
                }
                if clear_lora_clicked {
                    self.clear_lora();
                } else if let Some(next_enabled) = toggle_lora_clicked {
                    self.lora_enabled = next_enabled;
                    if self.active_model.is_some() {
                        self.status_text =
                            "LoRA setting changed — click Unload -> Load to apply.".to_string();
                    }
                }
                if unload_clicked {
                    self.trigger_unload();
                } else if let Some(idx) = load_clicked {
                    self.trigger_load(idx);
                }
            });

        ui.separator();
        let (profile_title, shown_plan) = if let Some(active) = &self.loaded_plan {
            ("Active Loaded Profile", Some(active.clone()))
        } else {
            ("Auto-Profile", self.current_plan())
        };
        ui.label(
            RichText::new(profile_title)
                .strong()
                .size(13.5)
                .color(TEXT_PRIMARY),
        );
        if let Some(plan) = shown_plan {
            egui::Frame::new()
                .fill(BG_CARD)
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::same(8))
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new(format!(
                            "Backend: {:?}\nCtx: {}  |  Threads: {}\nCPU MoE: {}  |  KV: {}/{}",
                            plan.effective_backend,
                            plan.ctx_len,
                            plan.threads,
                            plan.n_cpu_moe,
                            plan.ctk,
                            plan.ctv
                        ))
                        .size(11.5)
                        .color(TEXT_PRIMARY),
                    );
                    ui.add_space(4.0);
                    ui.label(RichText::new(&plan.reason).size(11.0).color(TEXT_MUTED));
                });
        } else {
            ui.label(
                RichText::new("Select a model to inspect auto-plan.")
                    .size(11.5)
                    .color(TEXT_MUTED),
            );
        }

        ui.add_space(8.0);
        ui.label(RichText::new("System Prompt").strong().size(13.5));
        egui::Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.render_system_prompt_presets(ui);
                ui.add_space(4.0);
                ui.add(
                    egui::TextEdit::multiline(&mut self.system_prompt)
                        .desired_width(f32::INFINITY)
                        .desired_rows(4)
                        .hint_text("Optional system instructions prepended to every chat turn..."),
                );
                let sys_trimmed = self.system_prompt.trim();
                let hint = if sys_trimmed.is_empty() {
                    "Empty — no system message sent.".to_string()
                } else {
                    format!(
                        "Active (~{} tokens, {} chars)",
                        sys_trimmed.len() / 4,
                        sys_trimmed.chars().count()
                    )
                };
                ui.label(RichText::new(hint).size(10.5).color(TEXT_MUTED));
            });

        ui.add_space(8.0);
        if ui
            .add_enabled(
                !self.is_generating,
                egui::Button::new(RichText::new("+ New Chat").strong().color(TEXT_PRIMARY))
                    .fill(BG_INPUT)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(6))
                    .min_size(egui::vec2(ui.available_width(), 32.0)),
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            self.clear_chat();
        }
    }

    fn clear_hub_quants(&mut self) {
        self.hf_inspected_repo = None;
        self.hf_inspected_done = false;
        self.hf_repo_files.clear();
    }

    fn trigger_hf_browse(&mut self, ctx: &egui::Context) {
        self.hub_loaded_once = true;
        self.hf_searching = true;
        let q = self.hf_query.trim();
        self.hub_status = if q.is_empty() {
            format!("Loading {} models from Hugging Face...", self.hf_sort.label())
        } else {
            format!("Searching Hugging Face for '{}'...", q)
        };
        let tok = (!self.hf_token.trim().is_empty()).then(|| self.hf_token.clone());
        self.hub_worker.start_browse(
            ctx.clone(),
            self.hf_query.clone(),
            self.hf_sort,
            self.hf_gguf_only,
            self.hf_limit,
            tok,
        );
    }

    fn trigger_inspect_repo(&mut self, ctx: &egui::Context, repo_id: String, is_moe: bool) {
        self.hf_searching = true;
        self.hf_inspected_done = false;
        self.hf_repo_input = repo_id.clone();
        self.hub_status = format!("Fetching files in {}...", repo_id);
        let tok = (!self.hf_token.trim().is_empty()).then(|| self.hf_token.clone());
        self.hub_worker
            .start_list_repo(ctx.clone(), repo_id, is_moe, tok);
    }

    fn render_hub_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if !self.hub_loaded_once && !self.hf_searching {
            self.trigger_hf_browse(ctx);
        }

        ui.horizontal(|ui| {
            ui.label(RichText::new("Hugging Face Hub").strong().size(13.5));
            if self.hf_searching {
                ui.spinner();
            }
        });
        ui.label(RichText::new(&self.hub_status).size(11.0).color(TEXT_MUTED));
        ui.add_space(4.0);

        let mut run_browse = false;
        ui.horizontal(|ui| {
            let input_w = (ui.available_width() - 82.0).max(120.0);
            let search_resp = ui.add(
                egui::TextEdit::singleline(&mut self.hf_query)
                    .desired_width(input_w)
                    .hint_text("Search all Hugging Face models..."),
            );
            if search_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                self.hf_limit = 30;
                self.clear_hub_quants();
                run_browse = true;
            }
            ui.spacing_mut().button_padding = egui::vec2(8.0, 5.0);
            if ui
                .add_enabled(!self.hf_searching, egui::Button::new("Search"))
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .clicked()
            {
                self.hf_limit = 30;
                self.clear_hub_quants();
                run_browse = true;
            }
        });

        ui.horizontal_wrapped(|ui| {
            for s in [
                HfSort::Trending,
                HfSort::Downloads,
                HfSort::Likes,
                HfSort::Recent,
            ] {
                if ui
                    .selectable_label(self.hf_sort == s, RichText::new(s.label()).size(11.0))
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                    && self.hf_sort != s
                {
                    self.hf_sort = s;
                    self.hf_limit = 30;
                    self.clear_hub_quants();
                    run_browse = true;
                }
            }
            if ui
                .checkbox(&mut self.hf_gguf_only, RichText::new("GGUF only").size(11.0))
                .changed()
            {
                self.hf_limit = 30;
                self.clear_hub_quants();
                run_browse = true;
            }
        });

        if run_browse && !self.hf_searching {
            self.trigger_hf_browse(ctx);
        }

        ui.horizontal(|ui| {
            let input_w = (ui.available_width() - 82.0).max(120.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.hf_repo_input)
                    .desired_width(input_w)
                    .hint_text("owner/repo-GGUF"),
            );
            ui.spacing_mut().button_padding = egui::vec2(8.0, 5.0);
            if ui
                .add_enabled(!self.hf_searching, egui::Button::new("Quants"))
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .clicked()
                && !self.hf_repo_input.trim().is_empty()
            {
                let repo = self.hf_repo_input.clone();
                let moe = repo.to_ascii_lowercase().contains("moe")
                    || repo.to_ascii_lowercase().contains("a3b");
                self.trigger_inspect_repo(ctx, repo, moe);
            }
        });

        if self.download_active {
            ui.add_space(6.0);
            egui::Frame::new()
                .fill(BG_CARD)
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::same(8))
                .stroke(Stroke::new(1.0_f32, ACCENT))
                .show(ui, |ui| {
                    let frac = if self.download_total > 0 {
                        (self.download_bytes as f32 / self.download_total as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let got_gb = self.download_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    let tot_gb = self.download_total as f64 / (1024.0 * 1024.0 * 1024.0);
                    ui.label(RichText::new(&self.download_label).size(11.0).strong());
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(ACCENT)
                            .text(format!(
                                "{:.2}/{:.2} GB ({:.0}%) • {:.1} MB/s",
                                got_gb,
                                tot_gb,
                                frac * 100.0,
                                self.download_speed_mbps
                            )),
                    );
                    if ui
                        .add(egui::Button::new("Cancel Download").fill(DANGER))
                        .clicked()
                    {
                        self.hub_worker.cancel();
                    }
                });
        }

        ui.add_space(6.0);
        let mut find_gguf_query: Option<String> = None;
        let mut inspect_req: Option<(String, bool)> = None;
        let mut load_more = false;
        let mut close_quants = false;

        egui::ScrollArea::vertical()
            .id_salt("hub_scroll")
            .show(ui, |ui| {
                if let Some(repo) = self.hf_inspected_repo.clone() {
                    if self.hf_inspected_done {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("Quants in {}", repo)).strong().size(12.0));
                            if ui.small_button("← Back to Models").clicked() {
                                close_quants = true;
                            }
                        });
                        if !close_quants {
                            if self.hf_repo_files.is_empty() {
                                ui.label(
                                    RichText::new("No .gguf files in this repo.")
                                        .size(11.0)
                                        .color(TEXT_MUTED),
                                );
                                let short = repo.split('/').next_back().unwrap_or(&repo).to_string();
                                if ui
                                    .button(format!("Find GGUF conversions of {}", short))
                                    .clicked()
                                {
                                    find_gguf_query = Some(format!("{} GGUF", short));
                                }
                            } else {
                                let mut dl_group: Option<HfQuantOption> = None;
                                for g in &self.hf_repo_files {
                                    egui::Frame::new()
                                        .fill(BG_CARD)
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(egui::Margin::same(6))
                                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.horizontal_wrapped(|ui| {
                                                egui::Frame::new()
                                                    .fill(ACCENT.linear_multiply(0.22))
                                                    .corner_radius(CornerRadius::same(5))
                                                    .inner_margin(egui::Margin::symmetric(5, 1))
                                                    .show(ui, |ui| {
                                                        ui.label(
                                                            RichText::new(&g.quant_label)
                                                                .size(10.5)
                                                                .strong()
                                                                .color(Color32::WHITE),
                                                        );
                                                    });
                                                Self::render_fit_badge(
                                                    ui,
                                                    g.total_bytes,
                                                    g.is_moe,
                                                    &self.hw,
                                                );
                                                let gb =
                                                    g.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{:.2} GB • {}f",
                                                        gb,
                                                        g.files.len()
                                                    ))
                                                    .size(11.0)
                                                    .color(TEXT_MUTED),
                                                );
                                            });
                                            ui.label(
                                                RichText::new(&g.label).size(10.5).color(TEXT_MUTED),
                                            );
                                            if ui
                                                .add_enabled(
                                                    !self.download_active && !self.runtime_fetching,
                                                    egui::Button::new("Download").fill(ACCENT),
                                                )
                                                .clicked()
                                            {
                                                dl_group = Some(g.clone());
                                            }
                                        });
                                    ui.add_space(4.0);
                                }
                                if let Some(group) = dl_group {
                                    self.download_active = true;
                                    self.download_bytes = 0;
                                    self.download_total = group.total_bytes;
                                    self.download_speed_mbps = 0.0;
                                    self.download_label = group.label.clone();
                                    let tok = (!self.hf_token.trim().is_empty())
                                        .then(|| self.hf_token.clone());
                                    self.hub_worker.start_download(
                                        ctx.clone(),
                                        group,
                                        PathBuf::from(&self.models_dir),
                                        tok,
                                    );
                                }
                            }
                            ui.separator();
                        }
                    }
                }

                if !self.hf_cards.is_empty() {
                    ui.label(
                        RichText::new(format!("Hugging Face ({})", self.hf_sort.label()))
                            .strong()
                            .size(12.0),
                    );
                    for card in &self.hf_cards {
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(7))
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new(&card.repo_id).size(11.5).strong());
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "↓ {}  ♥ {}",
                                            format_compact_count(card.downloads),
                                            format_compact_count(card.likes)
                                        ))
                                        .size(10.5)
                                        .color(TEXT_MUTED),
                                    );
                                    if card.is_gguf {
                                        egui::Frame::new()
                                            .fill(SUCCESS.linear_multiply(0.2))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(egui::Margin::symmetric(4, 1))
                                            .show(ui, |ui| {
                                                ui.label(
                                                    RichText::new("GGUF")
                                                        .size(9.5)
                                                        .color(SUCCESS),
                                                );
                                            });
                                    }
                                    if card.gated {
                                        egui::Frame::new()
                                            .fill(AMBER.linear_multiply(0.2))
                                            .corner_radius(CornerRadius::same(4))
                                            .inner_margin(egui::Margin::symmetric(4, 1))
                                            .show(ui, |ui| {
                                                ui.label(
                                                    RichText::new("Gated").size(9.5).color(AMBER),
                                                );
                                            });
                                    }
                                });
                                if ui
                                    .add_enabled(!self.hf_searching, egui::Button::new("View Quants"))
                                    .clicked()
                                {
                                    inspect_req = Some((card.repo_id.clone(), card.is_moe_guess));
                                }
                            });
                        ui.add_space(4.0);
                    }
                    if ui
                        .add_enabled(!self.hf_searching, egui::Button::new("Load More (+30)"))
                        .clicked()
                    {
                        load_more = true;
                    }
                    ui.separator();
                }

                ui.label(RichText::new("Starter Catalog").strong().size(12.0));
                for cat in &self.catalog {
                    egui::Frame::new()
                        .fill(BG_CARD)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(8))
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(RichText::new(cat.title).strong().size(12.5));
                            ui.horizontal(|ui| {
                                Self::render_fit_badge(ui, cat.approx_bytes, cat.is_moe, &self.hw);
                                ui.label(
                                    RichText::new(cat.quant_hint)
                                        .size(10.5)
                                        .color(TEXT_MUTED),
                                );
                            });
                            ui.label(RichText::new(cat.summary).size(11.0).color(TEXT_MUTED));
                            ui.add_space(3.0);
                            if ui
                                .add_enabled(!self.hf_searching, egui::Button::new("View Quants"))
                                .clicked()
                            {
                                inspect_req = Some((cat.repo_id.to_string(), cat.is_moe));
                            }
                        });
                    ui.add_space(6.0);
                }
            });

        if close_quants {
            self.clear_hub_quants();
        } else if let Some(q) = find_gguf_query {
            self.hf_query = q;
            self.hf_gguf_only = true;
            self.hf_limit = 30;
            self.clear_hub_quants();
            self.trigger_hf_browse(ctx);
        } else if let Some((repo, moe)) = inspect_req {
            self.trigger_inspect_repo(ctx, repo, moe);
        } else if load_more {
            self.hf_limit += 30;
            self.trigger_hf_browse(ctx);
        }
    }

    fn render_api_settings_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        egui::ScrollArea::vertical()
            .id_salt("api_settings_scroll")
            .show(ui, |ui| {
                self.render_api_settings_inner(ui, ctx);
            });
    }

    fn render_api_settings_inner(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(
            RichText::new("Local OpenAI + Ollama + Anthropic API")
                .strong()
                .size(13.5),
        );
        egui::Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let mut enabled = self.api_enabled;
                if ui.checkbox(&mut enabled, "Enable Local API Server").changed() {
                    self.restart_api(enabled, self.api_port);
                }
                let url = format!("http://127.0.0.1:{}", self.api_port);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&url)
                            .monospace()
                            .size(12.0)
                            .color(TEXT_PRIMARY),
                    );
                    ui.spacing_mut().button_padding = egui::vec2(7.0, 3.0);
                    if ui
                        .small_button("Copy URL")
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked()
                    {
                        ui.ctx().copy_text(url);
                    }
                });
                ui.horizontal(|ui| {
                    ui.spacing_mut().button_padding = egui::vec2(6.0, 3.0);
                    ui.label(RichText::new("Port:").size(11.5).color(TEXT_MUTED));
                    for port in [11435u16, 11434u16, 8080u16] {
                        let active = self.api_port == port;
                        if ui
                            .selectable_label(active, format!("{}", port))
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                            && !active
                        {
                            self.restart_api(self.api_enabled, port);
                        }
                    }
                });
                if let Some(err) = &self.api_error {
                    ui.label(RichText::new(err).size(11.0).color(DANGER));
                } else {
                    ui.label(
                        RichText::new("Routes: /health, /v1/models, /v1/chat/completions, /v1/completions, /v1/messages, /api/tags, /api/chat, /api/generate")
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                }
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().button_padding = egui::vec2(7.0, 3.0);
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.label(RichText::new("Bearer:").size(11.0).color(TEXT_MUTED));
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut self.api_token)
                                .desired_width(102.0)
                                .hint_text("(optional — empty disables auth)"),
                        )
                        .changed()
                    {
                        self.sync_api_token();
                    }
                    if ui
                        .small_button("Copy")
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked()
                    {
                        ui.ctx().copy_text(self.api_token.clone());
                        self.copied_flash_until =
                            Some(Instant::now() + std::time::Duration::from_secs(2));
                    }
                    if ui
                        .small_button("New")
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked()
                    {
                        self.api_token = api_server::generate_api_token();
                        self.sync_api_token();
                    }
                });
            });

        ui.add_space(8.0);
        ui.label(RichText::new("Agent Setup Snippets").strong().size(13.5));
        egui::Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let model_id = self
                    .active_model
                    .as_deref()
                    .unwrap_or("Qwen4-35B-A3B");
                let tok = self.api_token.trim();
                let auth_val = if tok.is_empty() { "moe-for-all" } else { tok };
                let claude_cmd = format!(
                    "ANTHROPIC_BASE_URL=http://127.0.0.1:{} ANTHROPIC_AUTH_TOKEN={} claude --model {}",
                    self.api_port, auth_val, model_id
                );
                let openai_snippet = if tok.is_empty() {
                    format!("http://127.0.0.1:{}/v1", self.api_port)
                } else {
                    format!(
                        "Base URL: http://127.0.0.1:{}/v1\nAPI Key: {}",
                        self.api_port, tok
                    )
                };
                let ollama_snippet = if tok.is_empty() {
                    format!("http://127.0.0.1:{}", self.api_port)
                } else {
                    format!(
                        "http://127.0.0.1:{}\nAuthorization: Bearer {}",
                        self.api_port, tok
                    )
                };

                for (title, snippet) in [
                    ("Claude Code", claude_cmd.as_str()),
                    ("Cline / Kilo / OpenCode", openai_snippet.as_str()),
                    ("Ollama clients", ollama_snippet.as_str()),
                ] {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(title).strong().size(11.5));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().button_padding = egui::vec2(7.0, 3.0);
                            if ui
                                .small_button("Copy")
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .clicked()
                            {
                                ui.ctx().copy_text(snippet.to_string());
                                self.copied_flash_until = Some(
                                    Instant::now() + std::time::Duration::from_secs(2),
                                );
                            }
                        });
                    });
                    ui.label(
                        RichText::new(snippet)
                            .monospace()
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                    ui.add_space(4.0);
                }
            });

        ui.add_space(8.0);
        ui.label(RichText::new("Turbo Runtime (llama.cpp)").strong().size(13.5));
        egui::Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                match &self.hw.llama_server_path {
                    Some(p) => {
                        ui.label(RichText::new("Ready").strong().size(12.0).color(SUCCESS));
                        ui.label(
                            RichText::new(p.display().to_string())
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                    }
                    None => {
                        ui.label(
                            RichText::new("llama-server.exe not detected")
                                .strong()
                                .size(12.0)
                                .color(AMBER),
                        );
                    }
                }
                ui.label(
                    RichText::new(format!("Runtime dir: {}", runtime_install_dir().display()))
                        .size(10.5)
                        .color(TEXT_MUTED),
                );
                if ui
                    .add_enabled(
                        !self.runtime_fetching && !self.download_active,
                        egui::Button::new("Auto-Fetch Turbo Runtime").fill(ACCENT),
                    )
                    .clicked()
                {
                    self.begin_runtime_fetch(ctx, false);
                }
                if self.runtime_fetching
                    && !self.runtime_fetch_is_prism
                    && Self::render_runtime_progress_ui(
                        ui,
                        &self.download_label,
                        &self.runtime_status,
                        self.download_bytes,
                        self.download_total,
                        self.download_speed_mbps,
                    )
                {
                    self.hub_worker.cancel();
                    self.runtime_status = "Cancelling runtime download...".to_string();
                }

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("PrismML Runtime (PTQ1_0 / PQ2_0)")
                            .strong()
                            .size(12.0),
                    );
                    match &self.hw.prism_llama_server_path {
                        Some(_) => {
                            ui.label(RichText::new("Ready").strong().size(11.5).color(SUCCESS));
                        }
                        None => {
                            ui.label(
                                RichText::new("Not installed")
                                    .strong()
                                    .size(11.5)
                                    .color(AMBER),
                            );
                        }
                    }
                });
                if let Some(p) = &self.hw.prism_llama_server_path {
                    ui.label(
                        RichText::new(p.display().to_string())
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                } else {
                    ui.label(
                        RichText::new(format!(
                            "Runtime dir: {}",
                            prism_runtime_install_dir().display()
                        ))
                        .size(10.5)
                        .color(TEXT_MUTED),
                    );
                }
                if ui
                    .add_enabled(
                        !self.runtime_fetching && !self.download_active,
                        egui::Button::new("Auto-Fetch PrismML Runtime").fill(ACCENT),
                    )
                    .clicked()
                {
                    self.begin_runtime_fetch(ctx, true);
                }
                if self.runtime_fetching
                    && self.runtime_fetch_is_prism
                    && Self::render_runtime_progress_ui(
                        ui,
                        &self.download_label,
                        &self.runtime_status,
                        self.download_bytes,
                        self.download_total,
                        self.download_speed_mbps,
                    )
                {
                    self.hub_worker.cancel();
                    self.runtime_status = "Cancelling runtime download...".to_string();
                }

                if !self.runtime_fetching && !self.runtime_status.is_empty() {
                    ui.label(RichText::new(&self.runtime_status).size(11.0).color(TEXT_MUTED));
                }
            });

        ui.add_space(8.0);
        ui.label(RichText::new("Inference Settings").strong().size(13.5));
        ui.add_space(4.0);

        let backend_label = match self.backend_choice {
            BackendChoice::Auto => "Auto (Recommended)",
            BackendChoice::TurboLlamaCpp => "Turbo (llama.cpp)",
            BackendChoice::PureRustCuda => "Pure Rust (CUDA)",
            BackendChoice::PureRustCpu => "Pure Rust (CPU)",
        };
        egui::ComboBox::from_label("Backend")
            .selected_text(backend_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut self.backend_choice,
                    BackendChoice::Auto,
                    "Auto (Recommended)",
                );
                ui.selectable_value(
                    &mut self.backend_choice,
                    BackendChoice::TurboLlamaCpp,
                    "Turbo (llama.cpp)",
                );
                ui.selectable_value(
                    &mut self.backend_choice,
                    BackendChoice::PureRustCuda,
                    "Pure Rust (CUDA)",
                );
                ui.selectable_value(
                    &mut self.backend_choice,
                    BackendChoice::PureRustCpu,
                    "Pure Rust (CPU)",
                );
            });

        let ctx_label = if self.ctx_override == 0 {
            match self.current_plan() {
                Some(p) => format!("Auto ({})", p.ctx_len),
                None => "Auto".to_string(),
            }
        } else {
            format!("{}", self.ctx_override)
        };
        egui::ComboBox::from_label("Context")
            .selected_text(ctx_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.ctx_override, 0, "Auto");
                for c in [4096usize, 8192, 16384, 32768, 49152] {
                    ui.selectable_value(&mut self.ctx_override, c, format!("{}", c));
                }
            });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().button_padding = egui::vec2(7.0, 3.0);
            ui.label(RichText::new("Max Tokens:").size(11.5).color(TEXT_MUTED));
            for (lbl, val) in [
                ("Unlimited", 0usize),
                ("2048", 2048),
                ("4096", 4096),
                ("8192", 8192),
                ("16384", 16384),
            ] {
                if ui
                    .selectable_label(self.max_tokens == val, lbl)
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    self.max_tokens = val;
                }
            }
        });

        ui.add(
            egui::Slider::new(&mut self.temperature, 0.0..=1.2)
                .step_by(0.05)
                .text("Temp"),
        );

        ui.add_space(8.0);
        ui.label(RichText::new("LoRA Adapter").strong().size(13.5));
        egui::Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut self.lora_enabled, "Enable LoRA").changed()
                        && self.active_model.is_some()
                    {
                        self.status_text =
                            "LoRA setting changed — click Unload -> Load to apply.".to_string();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().button_padding = egui::vec2(7.0, 3.0);
                        if ui
                            .small_button("Clear")
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            self.clear_lora();
                        }
                        if Path::new(DEFAULT_CYBER_LORA_PATH).exists()
                            && self.lora_path_input.trim() != DEFAULT_CYBER_LORA_PATH
                            && ui
                                .small_button("Cyber-LoRA")
                                .on_hover_text(DEFAULT_CYBER_LORA_PATH)
                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                .clicked()
                        {
                            self.lora_path_input = DEFAULT_CYBER_LORA_PATH.to_string();
                            self.lora_enabled = true;
                            self.refresh_lora_info();
                        }
                    });
                });

                let was_empty = self.lora_path_input.trim().is_empty();
                let path_resp = ui.add(
                    egui::TextEdit::singleline(&mut self.lora_path_input)
                        .desired_width(f32::INFINITY)
                        .hint_text(r"Path to .gguf LoRA (e.g. D:\Qwen4-35B-A3B-Cyber-LoRA.gguf)"),
                );
                if path_resp.changed() {
                    self.refresh_lora_info();
                    if was_empty && self.lora_info.is_some() {
                        self.lora_enabled = true;
                    }
                    if self.active_model.is_some() {
                        self.status_text =
                            "LoRA path changed — click Unload -> Load to apply.".to_string();
                    }
                }

                let trimmed_lora = self.lora_path_input.trim();
                if trimmed_lora.is_empty() {
                    ui.label(
                        RichText::new("No LoRA adapter selected.")
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                } else if let Some(info) = &self.lora_info {
                    let mb = info.size_bytes as f64 / (1024.0 * 1024.0);
                    let col = if self.lora_enabled {
                        SUCCESS
                    } else {
                        TEXT_MUTED
                    };
                    ui.label(
                        RichText::new(format!(
                            "{} ({}, {:.1} MB)",
                            info.name, info.architecture, mb
                        ))
                        .size(10.5)
                        .color(col),
                    );
                } else if Path::new(trimmed_lora).exists() {
                    ui.label(
                        RichText::new("Warning: file is not a valid LoRA adapter GGUF")
                            .size(10.5)
                            .color(AMBER),
                    );
                } else {
                    ui.label(
                        RichText::new("LoRA file not found at path")
                            .size(10.5)
                            .color(DANGER),
                    );
                }

                ui.horizontal(|ui| {
                    let slider_resp = ui.add(
                        egui::Slider::new(&mut self.lora_scale, 0.1..=2.0)
                            .step_by(0.05)
                            .text("Scale"),
                    );
                    if slider_resp.changed() && self.active_model.is_some() {
                        self.status_text =
                            "LoRA scale changed — click Unload -> Load to apply.".to_string();
                    }
                    if (self.lora_scale - 1.0).abs() > 0.01
                        && ui
                            .small_button("1.0")
                            .on_hover_text("Reset LoRA scale to 1.0")
                            .clicked()
                    {
                        self.lora_scale = 1.0;
                    }
                });

                let note_color = if self.active_model.is_some() {
                    AMBER
                } else {
                    TEXT_MUTED
                };
                ui.label(
                    RichText::new("Note: changing LoRA requires clicking Unload -> Load.")
                        .size(10.5)
                        .color(note_color),
                );
            });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("HF Token:").size(11.5).color(TEXT_MUTED));
            let tok_w = (ui.available_width() - 8.0).max(120.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.hf_token)
                    .password(true)
                    .desired_width(tok_w)
                    .hint_text("hf_... (optional, gated repos)"),
            );
        });

        ui.add_space(8.0);
        ui.label(RichText::new("System Prompt").strong().size(13.5));
        egui::Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(8))
            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.render_system_prompt_presets(ui);
                ui.add_space(4.0);
                ui.add(
                    egui::TextEdit::multiline(&mut self.system_prompt)
                        .desired_width(f32::INFINITY)
                        .desired_rows(4)
                        .hint_text("Optional system instructions prepended to every chat turn..."),
                );
                let sys_trimmed = self.system_prompt.trim();
                let hint = if sys_trimmed.is_empty() {
                    "Empty — no system message sent.".to_string()
                } else {
                    format!(
                        "Active (~{} tokens, {} chars)",
                        sys_trimmed.len() / 4,
                        sys_trimmed.chars().count()
                    )
                };
                ui.label(RichText::new(hint).size(10.5).color(TEXT_MUTED));
            });

        ui.add_space(8.0);
        if ui
            .add_enabled(
                !self.is_generating,
                egui::Button::new(RichText::new("+ New Chat").strong().color(TEXT_PRIMARY))
                    .fill(BG_INPUT)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(6))
                    .min_size(egui::vec2(ui.available_width(), 32.0)),
            )
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            self.clear_chat();
        }
    }

    fn render_sidebar_tabs(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.spacing_mut().button_padding = egui::vec2(8.0, 6.0);
            for (tab, label) in [
                (SidebarTab::Library, "Library"),
                (SidebarTab::ModelHub, "Model Hub"),
                (SidebarTab::ApiSettings, "API & Settings"),
            ] {
                let active = self.sidebar_tab == tab;
                let btn = egui::Button::new(
                    RichText::new(label)
                        .size(12.0)
                        .strong()
                        .color(if active { TEXT_PRIMARY } else { TEXT_MUTED }),
                )
                .fill(if active { BG_CARD } else { Color32::TRANSPARENT })
                .stroke(Stroke::new(
                    if active { 1.5_f32 } else { 1.0_f32 },
                    if active { ACCENT_CYAN } else { BORDER_SUBTLE },
                ))
                .corner_radius(CornerRadius::same(7));
                if ui
                    .add(btn)
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    self.sidebar_tab = tab;
                }
            }
        });
    }

    fn render_system_prompt_presets(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().button_padding = egui::vec2(7.0, 2.5);
            ui.spacing_mut().item_spacing.x = 4.0;
            for (label, preset) in SYSTEM_PROMPT_PRESETS {
                let active = !preset.is_empty() && self.system_prompt.trim() == preset;
                let chip = egui::Button::new(
                    RichText::new(label)
                        .size(10.5)
                        .color(if active { TEXT_PRIMARY } else { TEXT_MUTED }),
                )
                .fill(if active { BG_INPUT } else { Color32::TRANSPARENT })
                .stroke(Stroke::new(
                    1.0_f32,
                    if active { ACCENT_CYAN } else { BORDER_SUBTLE },
                ))
                .corner_radius(CornerRadius::same(5));
                if ui
                    .add(chip)
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    self.system_prompt = preset.to_string();
                }
            }
        });
    }

    fn render_sys_pill(&mut self, ui: &mut egui::Ui) {
        ui.spacing_mut().button_padding = egui::vec2(6.0, 3.0);
        let has_sys = !self.system_prompt.trim().is_empty();
        let active = self.show_system_prompt_bar || has_sys;
        let label = if has_sys { "Sys •" } else { "Sys" };
        let pill = egui::Button::new(
            RichText::new(label)
                .size(10.5)
                .color(if active { TEXT_PRIMARY } else { TEXT_MUTED }),
        )
        .fill(if active { BG_INPUT } else { Color32::TRANSPARENT })
        .stroke(Stroke::new(
            1.0_f32,
            if active { ACCENT_CYAN } else { BORDER_SUBTLE },
        ))
        .corner_radius(CornerRadius::same(5));
        if ui
            .add(pill)
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text("Toggle System Prompt bar (also editable in API & Settings)")
            .clicked()
        {
            self.show_system_prompt_bar = !self.show_system_prompt_bar;
        }
    }

    fn render_collapsible_system_prompt_bar(&mut self, ui: &mut egui::Ui) {
        if !self.show_system_prompt_bar {
            return;
        }
        egui::Frame::new()
            .fill(BG_CARD)
            .corner_radius(CornerRadius::same(10))
            .inner_margin(egui::Margin::symmetric(10, 8))
            .stroke(Stroke::new(1.0_f32, ACCENT_CYAN.linear_multiply(0.6)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("System Prompt")
                            .strong()
                            .size(11.5)
                            .color(TEXT_PRIMARY),
                    );
                    self.render_system_prompt_presets(ui);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().button_padding = egui::vec2(6.0, 2.0);
                        if ui
                            .small_button("Hide")
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            self.show_system_prompt_bar = false;
                        }
                    });
                });
                ui.add_space(4.0);
                ui.add(
                    egui::TextEdit::multiline(&mut self.system_prompt)
                        .desired_width(f32::INFINITY)
                        .desired_rows(2)
                        .hint_text("Optional system prompt prepended before chat history..."),
                );
            });
        ui.add_space(6.0);
    }

    fn render_reasoning_controls(&mut self, ui: &mut egui::Ui) {
        ui.spacing_mut().button_padding = egui::vec2(6.0, 3.0);
        ui.spacing_mut().item_spacing.x = 4.0;
        match self.reasoning_cap {
            ReasoningCapability::ToggleAndEffort => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Think:").size(10.5).color(TEXT_MUTED));
                    for (lbl, mode) in [
                        ("Off", ReasoningMode::Off),
                        ("Low", ReasoningMode::Low),
                        ("Med", ReasoningMode::Medium),
                        ("High", ReasoningMode::High),
                    ] {
                        let active = self.reasoning_mode == mode;
                        let pill = egui::Button::new(
                            RichText::new(lbl)
                                .size(10.5)
                                .color(if active { TEXT_PRIMARY } else { TEXT_MUTED }),
                        )
                        .fill(if active { BG_INPUT } else { Color32::TRANSPARENT })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if active { ACCENT_CYAN } else { BORDER_SUBTLE },
                        ))
                        .corner_radius(CornerRadius::same(5));
                        if ui
                            .add(pill)
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            self.reasoning_mode = mode;
                        }
                    }
                });
            }
            ReasoningCapability::EffortOnly => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Effort:").size(10.5).color(TEXT_MUTED));
                    for (lbl, mode) in [
                        ("Low", ReasoningMode::Low),
                        ("Med", ReasoningMode::Medium),
                        ("High", ReasoningMode::High),
                    ] {
                        let active = self.reasoning_mode == mode;
                        let pill = egui::Button::new(
                            RichText::new(lbl)
                                .size(10.5)
                                .color(if active { TEXT_PRIMARY } else { TEXT_MUTED }),
                        )
                        .fill(if active { BG_INPUT } else { Color32::TRANSPARENT })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if active { ACCENT_CYAN } else { BORDER_SUBTLE },
                        ))
                        .corner_radius(CornerRadius::same(5));
                        if ui
                            .add(pill)
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            self.reasoning_mode = mode;
                        }
                    }
                });
            }
            ReasoningCapability::None => {
                ui.label(RichText::new("Standard").size(10.5).color(TEXT_MUTED));
            }
        }
    }
}

impl eframe::App for MoeForAllApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.process_events();

        // Top Telemetry HUD Bar
        egui::TopBottomPanel::top("hud_bar")
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(14, 8))
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new("MOE FOR ALL")
                                .font(FontId::proportional(17.0))
                                .strong()
                                .color(TEXT_PRIMARY),
                        )
                        .wrap_mode(egui::TextWrapMode::Extend),
                    );
                    ui.add_space(8.0);

                    let pill_text = match &self.active_model {
                        Some(name) => format!("{}  |  {}", name, self.active_backend_label),
                        None => "No model loaded".to_string(),
                    };
                    egui::Frame::new()
                        .fill(BG_CARD)
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(9, 4))
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(pill_text).size(12.0).color(TEXT_PRIMARY),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );
                        });

                    if self.active_model.is_some() {
                        ui.spacing_mut().button_padding = egui::vec2(10.0, 5.0);
                        if ui
                            .add_enabled(
                                !self.is_loading,
                                egui::Button::new(
                                    RichText::new("Unload")
                                        .size(11.5)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                )
                                .fill(DANGER)
                                .corner_radius(CornerRadius::same(8)),
                            )
                            .on_hover_text("Unload model and free all VRAM/RAM")
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            self.trigger_unload();
                        }
                    }

                    let (api_text, api_col) = if self.api_enabled {
                        (format!("API :{}", self.api_port), SUCCESS)
                    } else {
                        ("API Off".to_string(), TEXT_MUTED)
                    };
                    let api_tip = if self.api_enabled {
                        format!(
                            "OpenAI + Ollama API listening on http://127.0.0.1:{}",
                            self.api_port
                        )
                    } else {
                        self.api_error
                            .clone()
                            .unwrap_or_else(|| "API server disabled".to_string())
                    };
                    let api_resp = egui::Frame::new()
                        .fill(api_col.linear_multiply(0.18))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .stroke(Stroke::new(1.0_f32, api_col))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(api_text).size(11.5).strong().color(api_col),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );
                        });
                    if api_resp
                        .response
                        .interact(egui::Sense::click())
                        .on_hover_text(api_tip)
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked()
                    {
                        self.sidebar_tab = SidebarTab::ApiSettings;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let tok_color = if self.is_generating {
                            SUCCESS
                        } else {
                            TEXT_MUTED
                        };
                        let shown_tps = if self.is_generating && self.live_tok_s > 0.0 {
                            self.live_tok_s
                        } else {
                            self.last_tps
                        };
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(egui::Margin::symmetric(9, 4))
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!("{:.1} tok/s", shown_tps))
                                            .strong()
                                            .size(12.0)
                                            .color(tok_color),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            });

                        ui.add_space(6.0);

                        let ram_total_gb = self.hw.ram_total_mib as f32 / 1024.0;
                        let ram_used_gb = self
                            .hw
                            .ram_total_mib
                            .saturating_sub(self.hw.ram_avail_mib)
                            as f32
                            / 1024.0;
                        let ram_frac = if ram_total_gb > 0.0 {
                            (ram_used_gb / ram_total_gb).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(8, 4))
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format!(
                                                "RAM {:.1}/{:.1} GB",
                                                ram_used_gb, ram_total_gb
                                            ))
                                            .size(11.5)
                                            .color(TEXT_PRIMARY),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    );
                                    ui.add(
                                        egui::ProgressBar::new(ram_frac)
                                            .desired_width(48.0)
                                            .desired_height(6.0)
                                            .fill(ACCENT_CYAN),
                                    );
                                });
                            });

                        ui.add_space(6.0);

                        if self.hw.vram_total_mib > 0 {
                            let vram_total_gb = self.hw.vram_total_mib as f32 / 1024.0;
                            let vram_used_gb = self
                                .hw
                                .vram_total_mib
                                .saturating_sub(self.hw.vram_free_mib)
                                as f32
                                / 1024.0;
                            let vram_frac = (vram_used_gb / vram_total_gb).clamp(0.0, 1.0);
                            egui::Frame::new()
                                .fill(BG_CARD)
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(egui::Margin::symmetric(8, 4))
                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(format!(
                                                    "VRAM {:.1}/{:.1} GB",
                                                    vram_used_gb, vram_total_gb
                                                ))
                                                .size(11.5)
                                                .color(TEXT_PRIMARY),
                                            )
                                            .wrap_mode(egui::TextWrapMode::Extend),
                                        );
                                        ui.add(
                                            egui::ProgressBar::new(vram_frac)
                                                .desired_width(48.0)
                                                .desired_height(6.0)
                                                .fill(ACCENT),
                                        );
                                    });
                                });
                        } else {
                            ui.add(
                                egui::Label::new(
                                    RichText::new("CPU-Only").size(12.0).color(TEXT_MUTED),
                                )
                                .wrap_mode(egui::TextWrapMode::Extend),
                            );
                        }
                    });
                });
            });

        // Left Sidebar (280px)
        egui::SidePanel::left("sidebar")
            .exact_width(280.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::same(12))
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                self.render_sidebar_tabs(ui);
                ui.separator();

                match self.sidebar_tab {
                    SidebarTab::Library => self.render_library_tab(ui),
                    SidebarTab::ModelHub => self.render_hub_tab(ui, ctx),
                    SidebarTab::ApiSettings => self.render_api_settings_tab(ui, ctx),
                }
            });

        // Bottom-Anchored Composer inside main chat pane
        egui::TopBottomPanel::bottom("composer_panel")
            .frame(
                egui::Frame::new()
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::symmetric(16, 12)),
            )
            .show(ctx, |ui| {
                let avail_w = ui.available_width();
                let col_w = avail_w.min(860.0);
                let side_pad = ((avail_w - col_w) * 0.5).max(0.0);

                ui.horizontal(|ui| {
                    if side_pad > 0.0 {
                        ui.add_space(side_pad);
                    }
                    ui.vertical(|ui| {
                        ui.set_width(col_w);
                        self.render_collapsible_system_prompt_bar(ui);
                        egui::Frame::new()
                            .fill(BG_PANEL)
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(egui::Margin::same(10))
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .show(ui, |ui| {
                                let composer_id = ui.make_persistent_id("chat_composer");
                                let mut send_now = !self.is_generating
                                    && !self.is_loading
                                    && ctx.memory(|m| m.has_focus(composer_id))
                                    && ctx.input_mut(|i| {
                                        i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                                    });

                                ui.horizontal(|ui| {
                                    let controls_w = match self.reasoning_cap {
                                        ReasoningCapability::ToggleAndEffort => 256.0,
                                        ReasoningCapability::EffortOnly => 222.0,
                                        ReasoningCapability::None => 158.0,
                                    };
                                    let input_w = (ui.available_width() - controls_w).max(200.0);
                                    ui.add_sized(
                                        [input_w, 72.0],
                                        egui::TextEdit::multiline(&mut self.composer)
                                            .id(composer_id)
                                            .hint_text(
                                                "Message model... (Enter to send, Shift+Enter for newline)",
                                            ),
                                    );

                                    ui.vertical(|ui| {
                                        if self.is_generating {
                                            if ui
                                                .add_sized(
                                                    [96.0, 34.0],
                                                    egui::Button::new(
                                                        RichText::new("Stop")
                                                            .strong()
                                                            .color(TEXT_PRIMARY),
                                                    )
                                                    .fill(DANGER)
                                                    .corner_radius(CornerRadius::same(8)),
                                                )
                                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                                .clicked()
                                            {
                                                self.backend.cancel_generation();
                                                self.status_text =
                                                    "Stopping generation...".to_string();
                                            }
                                        } else if ui
                                            .add_enabled(
                                                !self.is_loading
                                                    && !self.composer.trim().is_empty(),
                                                egui::Button::new(
                                                    RichText::new("Send")
                                                        .strong()
                                                        .color(BG_CANVAS),
                                                )
                                                .fill(SUCCESS)
                                                .corner_radius(CornerRadius::same(8))
                                                .min_size(egui::vec2(96.0, 34.0)),
                                            )
                                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                                            .clicked()
                                        {
                                            send_now = true;
                                        }

                                        ui.add_space(4.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 4.0;
                                            self.render_sys_pill(ui);
                                            self.render_reasoning_controls(ui);
                                        });
                                    });
                                });

                                if send_now {
                                    self.trigger_send();
                                }
                            });
                    });
                });
            });

        // Main Chat Canvas
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::symmetric(16, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if self.is_loading || self.is_generating {
                        ui.spinner();
                    }
                    ui.label(RichText::new(&self.status_text).size(12.0).color(TEXT_MUTED));
                    if let Some(until) = self.copied_flash_until {
                        if Instant::now() < until {
                            ui.label(RichText::new("  Copied!").size(12.0).color(SUCCESS));
                        } else {
                            self.copied_flash_until = None;
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ctx_total = self
                            .loaded_plan
                            .as_ref()
                            .map(|p| p.ctx_len)
                            .or_else(|| self.current_plan().map(|p| p.ctx_len))
                            .unwrap_or_else(|| {
                                if self.ctx_override > 0 {
                                    self.ctx_override
                                } else {
                                    16384
                                }
                            });
                        let (ctx_left, ctx_frac) =
                            context_usage_summary(self.ctx_used_tokens, ctx_total);
                        let ctx_col = if ctx_frac > 0.90 {
                            DANGER
                        } else if ctx_frac >= 0.70 {
                            AMBER
                        } else {
                            SUCCESS
                        };
                        let ctx_pct = (ctx_frac * 100.0).round() as u32;
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(8, 3))
                            .stroke(Stroke::new(1.0_f32, ctx_col.linear_multiply(0.6)))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format!(
                                                "Ctx: {} / {} ({} left • {}%)",
                                                format_with_commas(self.ctx_used_tokens),
                                                format_with_commas(ctx_total),
                                                format_with_commas(ctx_left),
                                                ctx_pct
                                            ))
                                            .size(11.0)
                                            .color(ctx_col),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    );
                                    ui.add(
                                        egui::ProgressBar::new(ctx_frac)
                                            .desired_width(56.0)
                                            .desired_height(6.0)
                                            .fill(ctx_col),
                                    );
                                });
                            });
                    });
                });
                ui.add_space(6.0);

                let mut regen_requested = false;
                let mut continue_requested = false;
                let mut preview_html: Option<String> = None;
                let mut starter_clicked: Option<&'static str> = None;
                let msg_count = self.messages.len();

                if self.messages.is_empty() {
                    let avail_h = ui.available_height();
                    let hero_h = 188.0;
                    let top_pad = ((avail_h - hero_h) * 0.45).max(20.0);

                    ui.vertical_centered(|ui| {
                        ui.add_space(top_pad);
                        ui.label(
                            RichText::new("MOE FOR ALL")
                                .size(30.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "Pure-Rust & Turbo MoE Inference • Local OpenAI & Ollama API",
                            )
                            .size(14.5)
                            .color(TEXT_MUTED),
                        );
                        ui.add_space(22.0);

                        let chips_w = ui.available_width().min(760.0);
                        ui.allocate_ui(egui::vec2(chips_w, 56.0), |ui| {
                            ui.columns(STARTER_PROMPTS.len(), |cols| {
                                for (idx, prompt) in STARTER_PROMPTS.iter().enumerate() {
                                    cols[idx].vertical_centered(|ui| {
                                        let chip = egui::Button::new(
                                            RichText::new(*prompt)
                                                .size(12.5)
                                                .color(TEXT_PRIMARY),
                                        )
                                        .fill(BG_CARD)
                                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                        .corner_radius(CornerRadius::same(10))
                                        .min_size(egui::vec2(
                                            (ui.available_width() - 4.0).max(160.0),
                                            44.0,
                                        ));
                                        if ui
                                            .add(chip)
                                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                                            .clicked()
                                        {
                                            starter_clicked = Some(*prompt);
                                        }
                                    });
                                }
                            });
                        });
                    });
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("chat_scroll")
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            let avail_w = ui.available_width();
                            let col_w = avail_w.min(860.0);
                            let side_pad = ((avail_w - col_w) * 0.5).max(0.0);

                            ui.horizontal(|ui| {
                                if side_pad > 0.0 {
                                    ui.add_space(side_pad);
                                }
                                ui.vertical(|ui| {
                                    ui.set_width(col_w);
                                    for (msg_idx, msg) in self.messages.iter().enumerate() {
                                        let is_user = msg.role == "user";
                                        let is_last_assistant =
                                            !is_user && msg_idx + 1 == msg_count;
                                        let card_fill = if is_user {
                                            BG_USER_BUBBLE
                                        } else {
                                            BG_CARD
                                        };
                                        let card_stroke = if is_user {
                                            Stroke::new(1.0_f32, ACCENT.linear_multiply(0.5))
                                        } else {
                                            Stroke::new(1.0_f32, BORDER_SUBTLE)
                                        };
                                        let role_label = if is_user { "You" } else { "Assistant" };
                                        egui::Frame::new()
                                            .fill(card_fill)
                                            .corner_radius(CornerRadius::same(10))
                                            .inner_margin(egui::Margin::same(14))
                                            .stroke(card_stroke)
                                            .show(ui, |ui| {
                                                ui.set_width(ui.available_width());
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        RichText::new(role_label)
                                                            .strong()
                                                            .size(12.5)
                                                            .color(if is_user {
                                                                ACCENT_CYAN
                                                            } else {
                                                                SUCCESS
                                                            }),
                                                    );
                                                    if !is_user {
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                ui.spacing_mut().button_padding =
                                                                    egui::vec2(8.0, 3.0);
                                                                let can_act = !self.is_generating
                                                                    && !self.is_loading
                                                                    && self.active_model.is_some();
                                                                if is_last_assistant {
                                                                    if ui
                                                                        .add_enabled(
                                                                            can_act,
                                                                            egui::Button::new(
                                                                                "Continue",
                                                                            )
                                                                            .small(),
                                                                        )
                                                                        .on_hover_cursor(
                                                                            egui::CursorIcon::PointingHand,
                                                                        )
                                                                        .clicked()
                                                                    {
                                                                        continue_requested = true;
                                                                    }
                                                                    if ui
                                                                        .add_enabled(
                                                                            can_act,
                                                                            egui::Button::new(
                                                                                "Regenerate",
                                                                            )
                                                                            .small(),
                                                                        )
                                                                        .on_hover_cursor(
                                                                            egui::CursorIcon::PointingHand,
                                                                        )
                                                                        .clicked()
                                                                    {
                                                                        regen_requested = true;
                                                                    }
                                                                }
                                                                if ui
                                                                    .small_button("Copy")
                                                                    .on_hover_cursor(
                                                                        egui::CursorIcon::PointingHand,
                                                                    )
                                                                    .clicked()
                                                                {
                                                                    ui.ctx().copy_text(
                                                                        msg.content.clone(),
                                                                    );
                                                                    self.copied_flash_until = Some(
                                                                        Instant::now()
                                                                            + std::time::Duration::from_secs(2),
                                                                    );
                                                                }
                                                            },
                                                        );
                                                    }
                                                });
                                                ui.add_space(4.0);
                                                for (seg_idx, seg) in
                                                    split_message_segments(&msg.content)
                                                        .into_iter()
                                                        .enumerate()
                                                {
                                                    match seg {
                                                        MessageSegment::Text(txt) => {
                                                            ui.label(
                                                                RichText::new(txt)
                                                                    .size(14.5)
                                                                    .color(TEXT_PRIMARY),
                                                            );
                                                        }
                                                        MessageSegment::Think {
                                                            content,
                                                            closed,
                                                        } => {
                                                            let header = if closed {
                                                                "Thinking..."
                                                            } else {
                                                                "Thinking (streaming)..."
                                                            };
                                                            egui::CollapsingHeader::new(
                                                                RichText::new(header)
                                                                    .size(12.0)
                                                                    .italics()
                                                                    .color(TEXT_MUTED),
                                                            )
                                                            .id_salt((
                                                                "think_block",
                                                                msg_idx,
                                                                seg_idx,
                                                            ))
                                                            .default_open(false)
                                                            .show(ui, |ui| {
                                                                egui::Frame::new()
                                                                    .fill(BG_CODE)
                                                                    .corner_radius(
                                                                        CornerRadius::same(6),
                                                                    )
                                                                    .inner_margin(
                                                                        egui::Margin::same(8),
                                                                    )
                                                                    .stroke(Stroke::new(
                                                                        1.0_f32,
                                                                        BORDER_SUBTLE,
                                                                    ))
                                                                    .show(ui, |ui| {
                                                                        ui.set_width(
                                                                            ui.available_width(),
                                                                        );
                                                                        ui.label(
                                                                            RichText::new(content)
                                                                                .size(12.5)
                                                                                .color(TEXT_MUTED),
                                                                        );
                                                                    });
                                                            });
                                                            ui.add_space(4.0);
                                                        }
                                                        MessageSegment::Code { lang, code } => {
                                                            egui::Frame::new()
                                                                .fill(BG_CODE)
                                                                .corner_radius(CornerRadius::same(
                                                                    8,
                                                                ))
                                                                .inner_margin(egui::Margin::same(
                                                                    10,
                                                                ))
                                                                .stroke(Stroke::new(
                                                                    1.0_f32,
                                                                    BORDER_SUBTLE,
                                                                ))
                                                                .show(ui, |ui| {
                                                                    ui.set_width(
                                                                        ui.available_width(),
                                                                    );
                                                                    ui.horizontal(|ui| {
                                                                        let tag =
                                                                            if lang.is_empty() {
                                                                                "code"
                                                                            } else {
                                                                                lang
                                                                            };
                                                                        ui.label(
                                                                            RichText::new(tag)
                                                                                .size(11.5)
                                                                                .color(TEXT_MUTED),
                                                                        );
                                                                        ui.with_layout(
                                                                            egui::Layout::right_to_left(
                                                                                egui::Align::Center,
                                                                            ),
                                                                            |ui| {
                                                                                ui.spacing_mut().button_padding = egui::vec2(8.0, 3.0);
                                                                                if ui
                                                                                    .small_button(
                                                                                        "Copy",
                                                                                    )
                                                                                    .on_hover_cursor(
                                                                                        egui::CursorIcon::PointingHand,
                                                                                    )
                                                                                    .clicked()
                                                                                {
                                                                                    ui.ctx()
                                                                                        .copy_text(
                                                                                            code.to_string(),
                                                                                        );
                                                                                    self.copied_flash_until = Some(
                                                                                        Instant::now()
                                                                                            + std::time::Duration::from_secs(2),
                                                                                    );
                                                                                }
                                                                                if (lang.eq_ignore_ascii_case("html")
                                                                                    || lang.eq_ignore_ascii_case("htm"))
                                                                                    && ui
                                                                                        .small_button(
                                                                                            "Preview HTML",
                                                                                        )
                                                                                        .on_hover_cursor(
                                                                                            egui::CursorIcon::PointingHand,
                                                                                        )
                                                                                        .clicked()
                                                                                {
                                                                                    preview_html = Some(code.to_string());
                                                                                }
                                                                            },
                                                                        );
                                                                    });
                                                                    ui.add_space(4.0);
                                                                    ui.label(
                                                                        RichText::new(code)
                                                                            .monospace()
                                                                            .size(13.0)
                                                                            .color(TEXT_PRIMARY),
                                                                    );
                                                                });
                                                            ui.add_space(4.0);
                                                        }
                                                    }
                                                }
                                            });
                                        ui.add_space(8.0);
                                    }
                                });
                            });
                        });
                }

                if let Some(prompt) = starter_clicked {
                    self.composer = prompt.to_string();
                    if self.active_model.is_some() && !self.is_generating && !self.is_loading {
                        self.trigger_send();
                    } else if self.active_model.is_none() {
                        self.status_text =
                            "Prompt loaded — select & load a model from Library to send."
                                .to_string();
                    }
                }

                if let Some(html) = preview_html {
                    match preview_html_in_browser(&html) {
                        Ok(p) => {
                            self.status_text = format!("Opened HTML preview: {}", p.display());
                        }
                        Err(e) => {
                            self.status_text = e;
                        }
                    }
                }
                if regen_requested {
                    self.trigger_regenerate();
                } else if continue_requested {
                    self.trigger_continue();
                }
            });
    }
}

fn configure_fallback_fonts(ctx: &egui::Context) {
    let fonts = build_windows_fonts(
        Some(("win_segoe_ui", r"C:\Windows\Fonts\segoeui.ttf")),
        Some(("win_consolas", r"C:\Windows\Fonts\consola.ttf")),
        &[
            ("win_segoe_emoji", r"C:\Windows\Fonts\seguiemj.ttf"),
            ("win_msyh", r"C:\Windows\Fonts\msyh.ttc"),
        ],
    );
    ctx.set_fonts(fonts);
}

#[cfg(test)]
fn build_windows_fallback_fonts(candidates: &[(&str, &str)]) -> egui::FontDefinitions {
    build_windows_fonts(None, None, candidates)
}

fn build_windows_fonts(
    primary_proportional: Option<(&str, &str)>,
    primary_monospace: Option<(&str, &str)>,
    fallbacks: &[(&str, &str)],
) -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    if let Some((name, path)) = primary_proportional {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert(name.to_string(), Arc::new(egui::FontData::from_owned(bytes)));
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, name.to_string());
        }
    }
    if let Some((name, path)) = primary_monospace {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert(name.to_string(), Arc::new(egui::FontData::from_owned(bytes)));
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .insert(0, name.to_string());
        }
    }
    for (name, path) in fallbacks {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert((*name).to_string(), Arc::new(egui::FontData::from_owned(bytes)));
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push((*name).to_string());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push((*name).to_string());
        }
    }
    fonts
}

fn apply_strata_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 7.0);
    style
        .text_styles
        .insert(egui::TextStyle::Body, FontId::proportional(14.5));

    let mut visuals = egui::Visuals::dark();
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.window_fill = BG_CANVAS;
    visuals.panel_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_INPUT;
    visuals.faint_bg_color = BG_CARD;
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_fill = BG_INPUT;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(49, 59, 82);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_HOVER);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.active.bg_fill = ACCENT;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT_CYAN);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.selection.bg_fill = ACCENT.linear_multiply(0.35);
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT_CYAN);
    style.visuals = visuals;
    ctx.set_style(style);
}

fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let len_sq = vx * vx + vy * vy;
    let t = if len_sq > 0.0 {
        ((wx * vx + wy * vy) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = ax + t * vx;
    let cy = ay + t * vy;
    ((px - cx).powi(2) + (py - cy).powi(2)).sqrt()
}

fn alpha_blend(dst: [u8; 4], src: [u8; 3], src_a: f32) -> [u8; 4] {
    let a = src_a.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    let out_r = (src[0] as f32 * a + dst[0] as f32 * inv).round() as u8;
    let out_g = (src[1] as f32 * a + dst[1] as f32 * inv).round() as u8;
    let out_b = (src[2] as f32 * a + dst[2] as f32 * inv).round() as u8;
    let out_a = ((dst[3] as f32 / 255.0 + a * (1.0 - dst[3] as f32 / 255.0)) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8;
    [out_r, out_g, out_b, out_a]
}

/// Generate a crisp 64x64 RGBA icon (`#0D1117` rounded square, `#3B82F6`/`#38BDF8`
/// stylized MoE routing mesh / "M" emblem).
fn build_app_icon_rgba() -> Vec<u8> {
    const SIZE: usize = 64;
    let mut rgba = vec![0u8; SIZE * SIZE * 4];
    let radius = 14.0_f32;
    let half = 32.0_f32;
    let box_half = 30.0_f32;

    // Keyframe points of the MoE "M" routing emblem
    let p_bl = (15.0_f32, 47.0_f32);
    let p_tl = (15.0_f32, 18.0_f32);
    let p_mid = (32.0_f32, 36.0_f32);
    let p_tr = (49.0_f32, 18.0_f32);
    let p_br = (49.0_f32, 47.0_f32);
    let p_top_hub = (32.0_f32, 14.0_f32);

    let main_segs = [
        (p_bl, p_tl),
        (p_tl, p_mid),
        (p_mid, p_tr),
        (p_tr, p_br),
    ];
    let mesh_segs = [
        (p_tl, p_top_hub),
        (p_top_hub, p_tr),
        (p_top_hub, p_mid),
        (p_bl, p_mid),
        (p_mid, p_br),
    ];
    let nodes = [p_bl, p_tl, p_mid, p_tr, p_br, p_top_hub];

    for y in 0..SIZE {
        for x in 0..SIZE {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;

            // Signed distance to rounded rectangle
            let dx = (px - half).abs() - (box_half - radius);
            let dy = (py - half).abs() - (box_half - radius);
            let outside = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt()
                + dx.min(0.0).max(dy.min(0.0))
                - radius;
            let bg_cov = (0.75 - outside).clamp(0.0, 1.0);
            if bg_cov <= 0.0 {
                continue;
            }

            let mut pixel = [0x0D_u8, 0x11_u8, 0x17_u8, (bg_cov * 255.0).round() as u8];

            // Subtle glowing outer border inside rounded edge
            if outside > -2.2 && outside < 0.6 {
                let border_a = (1.0 - (outside + 1.1).abs() / 1.4).clamp(0.0, 1.0) * 0.75;
                pixel = alpha_blend(pixel, [0x3B, 0x82, 0xF6], border_a * bg_cov);
            }

            // Secondary MoE routing lines (dim electric blue)
            let mut d_mesh = f32::MAX;
            for &(a, b) in &mesh_segs {
                d_mesh = d_mesh.min(dist_to_segment(px, py, a.0, a.1, b.0, b.1));
            }
            if d_mesh < 1.8 {
                let a = (1.3 - d_mesh).clamp(0.0, 1.0) * 0.45;
                pixel = alpha_blend(pixel, [0x38, 0xBD, 0xF8], a);
            }

            // Primary "M" stroke (electric blue -> cyan vertical gradient)
            let mut d_main = f32::MAX;
            for &(a, b) in &main_segs {
                d_main = d_main.min(dist_to_segment(px, py, a.0, a.1, b.0, b.1));
            }
            if d_main < 3.4 {
                let cov = (2.8 - d_main).clamp(0.0, 1.0);
                let t = ((py - 14.0) / 34.0).clamp(0.0, 1.0);
                let r = ((0x38 as f32) + ((0x3B as f32) - (0x38 as f32)) * t) as u8;
                let g = ((0xBD as f32) + ((0x82 as f32) - (0xBD as f32)) * t) as u8;
                let b = ((0xF8 as f32) + ((0xF6 as f32) - (0xF8 as f32)) * t) as u8;
                pixel = alpha_blend(pixel, [r, g, b], cov);
            }

            // Expert/router nodes
            for (idx, &(nx, ny)) in nodes.iter().enumerate() {
                let d_node = ((px - nx).powi(2) + (py - ny).powi(2)).sqrt();
                let rad = if idx == 2 || idx == 5 { 3.8 } else { 3.1 };
                if d_node < rad + 1.2 {
                    let cov = (rad + 0.6 - d_node).clamp(0.0, 1.0);
                    let col = if idx == 2 || idx == 5 {
                        [0xE0, 0xF2, 0xFE]
                    } else {
                        [0x38, 0xBD, 0xF8]
                    };
                    pixel = alpha_blend(pixel, col, cov);
                }
            }

            let off = (y * SIZE + x) * 4;
            rgba[off..off + 4].copy_from_slice(&pixel);
        }
    }
    rgba
}

fn build_app_icon_data() -> egui::IconData {
    egui::IconData {
        rgba: build_app_icon_rgba(),
        width: 64,
        height: 64,
    }
}

#[cfg(test)]
fn encode_ico_32bpp(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let row_mask_bytes = ((w + 31) / 32) * 4;
    let and_mask_size = row_mask_bytes * h;
    let dib_size = 40 + (w * h * 4) + and_mask_size;
    let mut ico = Vec::with_capacity(22 + dib_size);

    // ICONDIR (6 bytes)
    ico.extend_from_slice(&0u16.to_le_bytes()); // reserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // type = ICO
    ico.extend_from_slice(&1u16.to_le_bytes()); // count = 1

    // ICONDIRENTRY (16 bytes)
    ico.push(if width >= 256 { 0 } else { width as u8 });
    ico.push(if height >= 256 { 0 } else { height as u8 });
    ico.push(0); // color count
    ico.push(0); // reserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // planes
    ico.extend_from_slice(&32u16.to_le_bytes()); // bit count
    ico.extend_from_slice(&(dib_size as u32).to_le_bytes());
    ico.extend_from_slice(&22u32.to_le_bytes()); // image offset

    // BITMAPINFOHEADER (40 bytes)
    ico.extend_from_slice(&40u32.to_le_bytes()); // biSize
    ico.extend_from_slice(&(width as i32).to_le_bytes());
    ico.extend_from_slice(&((height * 2) as i32).to_le_bytes()); // XOR + AND mask height
    ico.extend_from_slice(&1u16.to_le_bytes()); // planes
    ico.extend_from_slice(&32u16.to_le_bytes()); // bpp
    ico.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    ico.extend_from_slice(&((w * h * 4) as u32).to_le_bytes());
    ico.extend_from_slice(&[0u8; 16]); // ppm / colors

    // Bottom-up BGRA pixels
    for y in (0..h).rev() {
        for x in 0..w {
            let off = (y * w + x) * 4;
            ico.push(rgba[off + 2]);
            ico.push(rgba[off + 1]);
            ico.push(rgba[off]);
            ico.push(rgba[off + 3]);
        }
    }
    ico.resize(ico.len() + and_mask_size, 0u8);
    ico
}

fn format_runtime_progress_bar(
    downloaded_bytes: u64,
    total_bytes: u64,
    speed_mbps: f64,
    runtime_status: &str,
) -> (f32, String) {
    let is_extracting_or_verifying = (total_bytes > 0 && downloaded_bytes >= total_bytes)
        || runtime_status.starts_with("Verifying")
        || runtime_status.starts_with("Validating")
        || runtime_status.starts_with("Extracting");

    if total_bytes > 0 && downloaded_bytes >= total_bytes {
        return (1.0, "Extracting & verifying...".to_string());
    }
    if is_extracting_or_verifying && total_bytes > 0 {
        let frac = (downloaded_bytes as f32 / total_bytes as f32).clamp(0.0, 1.0);
        return (frac, "Extracting & verifying...".to_string());
    }
    if total_bytes > 0 {
        let frac = (downloaded_bytes as f32 / total_bytes as f32).clamp(0.0, 1.0);
        let got_mb = downloaded_bytes as f64 / (1024.0 * 1024.0);
        let tot_mb = total_bytes as f64 / (1024.0 * 1024.0);
        return (
            frac,
            format!(
                "{:.1} / {:.1} MB ({:.0}%) • {:.1} MB/s",
                got_mb,
                tot_mb,
                frac * 100.0,
                speed_mbps
            ),
        );
    }
    if downloaded_bytes > 0 {
        let got_mb = downloaded_bytes as f64 / (1024.0 * 1024.0);
        return (0.0, format!("{:.1} MB • {:.1} MB/s", got_mb, speed_mbps));
    }
    let msg = if runtime_status.is_empty() {
        "Querying release..."
    } else {
        runtime_status
    };
    (0.0, msg.to_string())
}

fn main() -> eframe::Result<()> {
    let icon = std::sync::Arc::new(build_app_icon_data());
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title("MOE FOR ALL")
            .with_icon(icon),
        ..Default::default()
    };
    eframe::run_native(
        "MOE FOR ALL",
        options,
        Box::new(|cc| Ok(Box::new(MoeForAllApp::new(cc)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_markdown_blocks_separates_text_and_fenced_code() {
        let md = "Intro text.\n```python\ndef hi():\n    return 1\n```\nOutro.";
        let segs = split_markdown_blocks(md);
        assert_eq!(
            segs,
            vec![
                MessageSegment::Text("Intro text.\n"),
                MessageSegment::Code {
                    lang: "python",
                    code: "def hi():\n    return 1",
                },
                MessageSegment::Text("Outro."),
            ]
        );
    }

    #[test]
    fn split_message_segments_handles_think_blocks_and_code() {
        let msg = "<think>\nStep 1\nStep 2\n</think>\nHere is the game:\n```html\n<h1>Hi</h1>\n```";
        let segs = split_message_segments(msg);
        assert_eq!(
            segs,
            vec![
                MessageSegment::Think {
                    content: "Step 1\nStep 2",
                    closed: true,
                },
                MessageSegment::Text("Here is the game:\n"),
                MessageSegment::Code {
                    lang: "html",
                    code: "<h1>Hi</h1>",
                },
            ]
        );

        let streaming = "<think>\nThinking in progress...";
        assert_eq!(
            split_message_segments(streaming),
            vec![MessageSegment::Think {
                content: "Thinking in progress...",
                closed: false,
            }]
        );
    }

    #[test]
    fn context_usage_summary_computes_left_and_fraction() {
        let (left, frac) = context_usage_summary(2140, 16384);
        assert_eq!(left, 14244);
        assert!((frac - (2140.0 / 16384.0)).abs() < 1e-6);

        let (left_over, frac_over) = context_usage_summary(20000, 16384);
        assert_eq!(left_over, 0);
        assert_eq!(frac_over, 1.0);

        assert_eq!(format_with_commas(2140), "2,140");
        assert_eq!(format_with_commas(16384), "16,384");
    }

    #[test]
    fn app_icon_and_ico_generation_are_valid() {
        let icon = build_app_icon_data();
        assert_eq!(icon.width, 64);
        assert_eq!(icon.height, 64);
        assert_eq!(icon.rgba.len(), 64 * 64 * 4);
        // Corners transparent outside rounded square, center opaque
        assert_eq!(icon.rgba[3], 0);
        let center_a = icon.rgba[(32 * 64 + 32) * 4 + 3];
        assert_eq!(center_a, 255);

        let ico = encode_ico_32bpp(&icon.rgba, 64, 64);
        assert_eq!(&ico[0..6], &[0, 0, 1, 0, 1, 0]);
        assert_eq!(ico[6], 64);
        assert_eq!(ico[7], 64);

        let ico_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("moe-for-all.ico");
        if let Some(parent) = ico_path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&ico_path, &ico).unwrap();
        assert!(ico_path.is_file());
    }

    #[test]
    fn windows_fallback_fonts_registers_existing_fonts_in_both_families() {
        let fonts = build_windows_fallback_fonts(&[
            ("win_segoe_emoji", r"C:\Windows\Fonts\seguiemj.ttf"),
            ("win_msyh", r"C:\Windows\Fonts\msyh.ttc"),
        ]);
        if std::path::Path::new(r"C:\Windows\Fonts\seguiemj.ttf").is_file() {
            assert!(fonts.font_data.contains_key("win_segoe_emoji"));
            assert!(fonts.families[&egui::FontFamily::Proportional]
                .contains(&"win_segoe_emoji".to_string()));
            assert!(fonts.families[&egui::FontFamily::Monospace]
                .contains(&"win_segoe_emoji".to_string()));
        }
        if std::path::Path::new(r"C:\Windows\Fonts\msyh.ttc").is_file() {
            assert!(fonts.font_data.contains_key("win_msyh"));
            assert!(fonts.families[&egui::FontFamily::Proportional]
                .contains(&"win_msyh".to_string()));
            assert!(fonts.families[&egui::FontFamily::Monospace]
                .contains(&"win_msyh".to_string()));
        }
    }

    #[test]
    fn windows_primary_fonts_prepend_segoe_ui_and_consolas() {
        let fonts = build_windows_fonts(
            Some(("win_segoe_ui", r"C:\Windows\Fonts\segoeui.ttf")),
            Some(("win_consolas", r"C:\Windows\Fonts\consola.ttf")),
            &[
                ("win_segoe_emoji", r"C:\Windows\Fonts\seguiemj.ttf"),
                ("win_msyh", r"C:\Windows\Fonts\msyh.ttc"),
            ],
        );
        if std::path::Path::new(r"C:\Windows\Fonts\segoeui.ttf").is_file() {
            assert_eq!(
                fonts.families[&egui::FontFamily::Proportional]
                    .first()
                    .map(String::as_str),
                Some("win_segoe_ui")
            );
        }
        if std::path::Path::new(r"C:\Windows\Fonts\consola.ttf").is_file() {
            assert_eq!(
                fonts.families[&egui::FontFamily::Monospace]
                    .first()
                    .map(String::as_str),
                Some("win_consolas")
            );
        }
    }

    #[test]
    fn runtime_progress_bar_formats_mb_speed_and_extracting_states() {
        let mb = 1024 * 1024;
        let (frac, text) = format_runtime_progress_bar(
            50 * mb,
            200 * mb,
            12.4,
            "Downloading llama-prism.zip...",
        );
        assert!((frac - 0.25).abs() < 1e-6);
        assert_eq!(text, "50.0 / 200.0 MB (25%) • 12.4 MB/s");

        let (frac_done, text_done) = format_runtime_progress_bar(
            200 * mb,
            200 * mb,
            12.4,
            "Downloading llama-prism.zip...",
        );
        assert_eq!(frac_done, 1.0);
        assert_eq!(text_done, "Extracting & verifying...");

        let (frac_ext, text_ext) = format_runtime_progress_bar(
            100 * mb,
            200 * mb,
            0.0,
            "Extracting llama-prism.zip...",
        );
        assert!((frac_ext - 0.5).abs() < 1e-6);
        assert_eq!(text_ext, "Extracting & verifying...");

        let (frac_init, text_init) =
            format_runtime_progress_bar(0, 0, 0.0, "Querying recent releases...");
        assert_eq!(frac_init, 0.0);
        assert_eq!(text_init, "Querying recent releases...");
    }

    #[test]
    fn estimate_context_tokens_includes_system_prompt() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "12345678".to_string(),
        }];
        assert_eq!(estimate_context_tokens(&msgs, ""), 2);
        assert_eq!(estimate_context_tokens(&msgs, "   "), 2);
        assert_eq!(
            estimate_context_tokens(&msgs, "Be direct, accurate, and concise. Skip filler."),
            2 + ("Be direct, accurate, and concise. Skip filler.".len() / 4)
        );
    }

    #[test]
    fn lora_matches_model_respects_architecture_and_file_presence() {
        let qwen_model = ModelEntry {
            path: PathBuf::from("Qwen4-35B-A3B.gguf"),
            name: "Qwen4-35B-A3B".to_string(),
            architecture: "qwen4exp".to_string(),
            block_count: 41,
            mtp_layers: 1,
            expert_count: 256,
            context_length: 262144,
            has_ple: true,
            has_mtp: true,
            is_prism_ternary: false,
            total_bytes: 28_000_000_000,
            shard_count: 1,
        };
        let llama_model = ModelEntry {
            architecture: "llama".to_string(),
            ..qwen_model.clone()
        };

        let tmp = std::env::temp_dir().join(format!("main-lora-match-{}.gguf", std::process::id()));
        std::fs::write(&tmp, b"GGUF").unwrap();
        let tmp_str = tmp.to_string_lossy().to_string();

        let info = LoraEntry {
            name: "Cyber-LoRA".to_string(),
            path: tmp.clone(),
            architecture: "qwen4exp".to_string(),
            size_bytes: 4,
        };

        assert!(lora_matches_model(&tmp_str, Some(&info), &qwen_model));
        assert!(!lora_matches_model(&tmp_str, Some(&info), &llama_model));
        assert!(!lora_matches_model("", Some(&info), &qwen_model));
        assert!(!lora_matches_model(
            r"C:\nonexistent\missing-lora.gguf",
            Some(&info),
            &qwen_model
        ));

        let _ = std::fs::remove_file(&tmp);
    }
}
