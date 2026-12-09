//! MOE FOR ALL — Native pure-Rust multi-model MoE + Dense LLM studio with
//! Local OpenAI + Ollama HTTP API (`127.0.0.1:11435`) and Hugging Face GGUF Hub.

#![cfg_attr(all(not(debug_assertions), not(test)), windows_subsystem = "windows")]

mod api_server;
mod backend;
mod hub;

use api_server::{ApiServerHandle, ApiSharedState};
use backend::{AppCommand, AppEvent, BackendHandle, ChatMessage};
use eframe::egui::{self, Color32, CornerRadius, FontId, RichText, Stroke};
use hub::{
    curated_catalog, evaluate_fit, runtime_install_dir, CatalogModel, FitLevel, HfDownloadGroup,
    HfSearchHit, HubEvent, HubWorker,
};
use qwen4_engine::registry::{AutoLaunchPlan, BackendChoice, HardwareProfile, ModelEntry};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Instant;

const BG_CANVAS: Color32 = Color32::from_rgb(0x0D, 0x11, 0x17);
const BG_PANEL: Color32 = Color32::from_rgb(0x16, 0x1B, 0x22);
const BG_CARD: Color32 = Color32::from_rgb(0x1F, 0x29, 0x37);
const BG_CODE: Color32 = Color32::from_rgb(0x09, 0x0C, 0x10);
const ACCENT: Color32 = Color32::from_rgb(0x3B, 0x82, 0xF6);
const DANGER: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);
const SUCCESS: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
const AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
const TEXT_MUTED: Color32 = Color32::from_rgb(0x9C, 0xA3, 0xAF);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x30, 0x36, 0x3D);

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

fn fit_badge_colors(level: FitLevel) -> (&'static str, Color32) {
    match level {
        FitLevel::FitsVram => ("Fits VRAM", SUCCESS),
        FitLevel::HybridMoe => ("Hybrid MoE", AMBER),
        FitLevel::TooLarge => ("Too Large", DANGER),
    }
}

struct MoeForAllApp {
    backend: BackendHandle,
    hub_worker: HubWorker,
    api_shared: Arc<RwLock<ApiSharedState>>,
    api_server: Option<ApiServerHandle>,
    api_enabled: bool,
    api_port: u16,
    api_error: Option<String>,

    sidebar_tab: SidebarTab,
    hw: HardwareProfile,
    models_dir: String,
    models: Vec<ModelEntry>,
    selected_idx: Option<usize>,

    backend_choice: BackendChoice,
    ctx_override: usize,
    temperature: f32,

    active_model: Option<String>,
    active_backend_label: String,
    status_text: String,
    is_loading: bool,
    is_generating: bool,
    live_tok_s: f64,
    streamed_chunks: usize,
    gen_started_at: Option<Instant>,

    // Model Hub state
    catalog: Vec<CatalogModel>,
    hf_query: String,
    hf_repo_input: String,
    hf_searching: bool,
    hf_hits: Vec<HfSearchHit>,
    hf_inspected_repo: Option<String>,
    hf_repo_files: Vec<HfDownloadGroup>,
    hub_status: String,
    download_active: bool,
    download_label: String,
    download_bytes: u64,
    download_total: u64,
    runtime_fetching: bool,
    runtime_status: String,

    messages: Vec<ChatMessage>,
    composer: String,
    copied_flash_until: Option<Instant>,
}

impl MoeForAllApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_strata_theme(&cc.egui_ctx);
        let backend = BackendHandle::start(cc.egui_ctx.clone());
        let hub_worker = HubWorker::new();
        let default_dir = PathBuf::from(r"C:\models");
        let models_dir = default_dir.to_string_lossy().to_string();
        if default_dir.is_dir() {
            backend.send(AppCommand::ScanModels(default_dir));
        }

        let api_shared = Arc::new(RwLock::new(ApiSharedState::default()));
        let api_port = 11435u16;
        let (api_server, api_enabled, api_error) =
            match ApiServerHandle::start(api_port, Arc::clone(&api_shared)) {
                Ok(handle) => (Some(handle), true, None),
                Err(e) => (None, false, Some(e)),
            };

        Self {
            backend,
            hub_worker,
            api_shared,
            api_server,
            api_enabled,
            api_port,
            api_error,
            sidebar_tab: SidebarTab::Library,
            hw: HardwareProfile::detect(),
            models_dir,
            models: Vec::new(),
            selected_idx: None,
            backend_choice: BackendChoice::Auto,
            ctx_override: 16384,
            temperature: 0.7,
            active_model: None,
            active_backend_label: "No Model".to_string(),
            status_text: "Ready — select a GGUF model or browse Model Hub.".to_string(),
            is_loading: false,
            is_generating: false,
            live_tok_s: 0.0,
            streamed_chunks: 0,
            gen_started_at: None,
            catalog: curated_catalog(),
            hf_query: String::new(),
            hf_repo_input: "unsloth/Qwen4-35B-A3B-GGUF".to_string(),
            hf_searching: false,
            hf_hits: Vec::new(),
            hf_inspected_repo: None,
            hf_repo_files: Vec::new(),
            hub_status: "Select a starter model or search Hugging Face GGUF repos.".to_string(),
            download_active: false,
            download_label: String::new(),
            download_bytes: 0,
            download_total: 0,
            runtime_fetching: false,
            runtime_status: String::new(),
            messages: Vec::new(),
            composer: String::new(),
            copied_flash_until: None,
        }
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
                        let plan = AutoLaunchPlan::recommend(
                            &self.models[0],
                            &self.hw,
                            self.backend_choice,
                        );
                        self.ctx_override = plan.ctx_len;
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
                } => {
                    {
                        let mut guard = self.api_shared.write().expect("API shared lock poisoned");
                        guard.active_model = Some(model_name.clone());
                        guard.turbo_ready = backend_label.starts_with("Turbo");
                        guard.active_backend = backend_label.clone();
                    }
                    self.active_model = Some(model_name.clone());
                    self.active_backend_label = backend_label;
                    self.status_text = format!("Loaded {} — {}", model_name, vram_note);
                    self.is_loading = false;
                }
                AppEvent::LoadFailed(err) => {
                    {
                        let mut guard = self.api_shared.write().expect("API shared lock poisoned");
                        guard.active_model = None;
                        guard.turbo_ready = false;
                    }
                    self.is_loading = false;
                    self.status_text = format!("Load error: {}", err);
                }
                AppEvent::TokenDelta(delta) => {
                    self.streamed_chunks += 1;
                    if let Some(t0) = self.gen_started_at {
                        let secs = t0.elapsed().as_secs_f64();
                        if secs > 0.05 {
                            self.live_tok_s = self.streamed_chunks as f64 / secs;
                        }
                    }
                    if let Some(last) = self.messages.last_mut() {
                        if last.role == "assistant" {
                            last.content.push_str(&delta);
                        }
                    }
                }
                AppEvent::GenerationDone { tokens, tok_s } => {
                    self.is_generating = false;
                    self.live_tok_s = tok_s;
                    self.gen_started_at = None;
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
                HubEvent::SearchDone(res) => {
                    self.hf_searching = false;
                    match res {
                        Ok(hits) => {
                            self.hub_status = format!("Found {} GGUF repos.", hits.len());
                            self.hf_hits = hits;
                        }
                        Err(e) => {
                            self.hub_status = format!("Search failed: {}", e);
                        }
                    }
                }
                HubEvent::RepoFilesDone { repo_id, result } => {
                    self.hf_searching = false;
                    match result {
                        Ok(groups) => {
                            self.hub_status = format!(
                                "{}: {} downloadable GGUF entry/entries.",
                                repo_id,
                                groups.len()
                            );
                            self.hf_inspected_repo = Some(repo_id);
                            self.hf_repo_files = groups;
                        }
                        Err(e) => {
                            self.hub_status = format!("Repo inspect failed: {}", e);
                        }
                    }
                }
                HubEvent::DownloadProgress {
                    label,
                    downloaded_bytes,
                    total_bytes,
                } => {
                    self.download_label = label;
                    self.download_bytes = downloaded_bytes;
                    self.download_total = total_bytes;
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
                    match res {
                        Ok(p) => {
                            self.hw = HardwareProfile::detect();
                            self.runtime_status = format!("Installed runtime at {}", p.display());
                        }
                        Err(e) => {
                            self.runtime_status = format!("Runtime fetch error: {}", e);
                        }
                    }
                }
            }
        }
    }

    fn current_plan(&self) -> Option<AutoLaunchPlan> {
        let model = self.selected_idx.and_then(|i| self.models.get(i))?;
        let mut plan = AutoLaunchPlan::recommend(model, &self.hw, self.backend_choice);
        plan.ctx_len = self.ctx_override;
        Some(plan)
    }

    fn trigger_load(&mut self, idx: usize) {
        if let Some(model) = self.models.get(idx).cloned() {
            self.selected_idx = Some(idx);
            let mut plan = AutoLaunchPlan::recommend(&model, &self.hw, self.backend_choice);
            plan.ctx_len = self.ctx_override;
            let predictor = PathBuf::from(r"traces\m1-predictor.json");
            let predictor_path = predictor.is_file().then_some(predictor);
            self.is_loading = true;
            self.backend.send(AppCommand::LoadModel {
                model,
                plan,
                predictor_path,
            });
        }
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
        let request_messages = self.messages.clone();
        self.messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: String::new(),
        });
        self.is_generating = true;
        self.streamed_chunks = 0;
        self.live_tok_s = 0.0;
        self.gen_started_at = Some(Instant::now());
        self.backend.reset_cancel();
        self.backend.send(AppCommand::Generate {
            messages: request_messages,
            max_tokens: 2048,
            temperature: self.temperature,
        });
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
            ui.label(RichText::new("Model Library").strong().size(13.5));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Rescan").clicked() {
                    self.backend
                        .send(AppCommand::ScanModels(PathBuf::from(&self.models_dir)));
                }
            });
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.models_dir)
                    .desired_width(198.0)
                    .hint_text(r"C:\models"),
            );
            if ui.button("Scan").clicked() {
                self.backend
                    .send(AppCommand::ScanModels(PathBuf::from(&self.models_dir)));
            }
        });
        ui.add_space(8.0);

        egui::ScrollArea::vertical()
            .id_salt("model_list")
            .max_height(300.0)
            .show(ui, |ui| {
                if self.models.is_empty() {
                    ui.label(
                        RichText::new("No GGUF files found. Visit Model Hub to download one.")
                            .size(12.0)
                            .color(TEXT_MUTED),
                    );
                }
                let mut load_clicked: Option<usize> = None;
                for (idx, m) in self.models.iter().enumerate() {
                    let selected = self.selected_idx == Some(idx);
                    let border = if selected {
                        Stroke::new(1.5_f32, ACCENT)
                    } else {
                        Stroke::new(1.0_f32, BORDER_SUBTLE)
                    };
                    let resp = egui::Frame::new()
                        .fill(BG_CARD)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(8))
                        .stroke(border)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(RichText::new(&m.name).strong().size(13.0));
                            ui.add_space(2.0);
                            ui.horizontal_wrapped(|ui| {
                                egui::Frame::new()
                                    .fill(ACCENT.linear_multiply(0.25))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(egui::Margin::symmetric(6, 2))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(&m.architecture)
                                                .size(10.5)
                                                .color(Color32::WHITE),
                                        );
                                    });
                                Self::render_fit_badge(ui, m.total_bytes, m.expert_count > 0, &self.hw);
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
                            let load_btn = ui.add_enabled(
                                !self.is_loading && !self.is_generating,
                                egui::Button::new("Load").fill(ACCENT),
                            );
                            if load_btn.clicked() {
                                load_clicked = Some(idx);
                            }
                        });
                    if resp.response.interact(egui::Sense::click()).clicked() {
                        self.selected_idx = Some(idx);
                        let plan = AutoLaunchPlan::recommend(m, &self.hw, self.backend_choice);
                        self.ctx_override = plan.ctx_len;
                    }
                    ui.add_space(6.0);
                }
                if let Some(idx) = load_clicked {
                    self.trigger_load(idx);
                }
            });

        ui.separator();
        ui.label(RichText::new("Auto-Profile").strong().size(13.5));
        if let Some(plan) = self.current_plan() {
            egui::Frame::new()
                .fill(BG_CARD)
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::same(8))
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .show(ui, |ui| {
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
                        .size(11.5),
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
        if ui
            .add_enabled(
                !self.is_generating,
                egui::Button::new("+ New Chat").min_size(egui::vec2(252.0, 28.0)),
            )
            .clicked()
        {
            self.messages.clear();
            self.live_tok_s = 0.0;
        }
    }

    fn render_hub_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(RichText::new("Model Hub (Hugging Face)").strong().size(13.5));
        ui.label(RichText::new(&self.hub_status).size(11.0).color(TEXT_MUTED));
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.hf_query)
                    .desired_width(190.0)
                    .hint_text("Search HF GGUF (e.g. qwen4)..."),
            );
            if ui
                .add_enabled(!self.hf_searching, egui::Button::new("Search"))
                .clicked()
                && !self.hf_query.trim().is_empty()
            {
                self.hf_searching = true;
                self.hub_status = format!("Searching '{}'...", self.hf_query.trim());
                self.hub_worker
                    .start_search(ctx.clone(), self.hf_query.clone());
            }
        });

        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.hf_repo_input)
                    .desired_width(190.0)
                    .hint_text("owner/repo-GGUF"),
            );
            if ui
                .add_enabled(!self.hf_searching, egui::Button::new("Files"))
                .clicked()
                && !self.hf_repo_input.trim().is_empty()
            {
                self.hf_searching = true;
                self.hub_status = format!("Listing {}...", self.hf_repo_input.trim());
                self.hub_worker
                    .start_list_repo(ctx.clone(), self.hf_repo_input.clone(), false);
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
                            .text(format!("{:.2} / {:.2} GB ({:.0}%)", got_gb, tot_gb, frac * 100.0)),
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
        egui::ScrollArea::vertical()
            .id_salt("hub_scroll")
            .max_height(460.0)
            .show(ui, |ui| {
                if !self.hf_repo_files.is_empty() {
                    ui.label(
                        RichText::new(format!(
                            "Files in {}",
                            self.hf_inspected_repo.as_deref().unwrap_or("")
                        ))
                        .strong()
                        .size(12.0),
                    );
                    let mut dl_group: Option<HfDownloadGroup> = None;
                    for g in &self.hf_repo_files {
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(6))
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new(&g.label).size(11.5).strong());
                                ui.horizontal_wrapped(|ui| {
                                    Self::render_fit_badge(ui, g.total_bytes, g.is_moe, &self.hw);
                                    let gb = g.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                                    ui.label(
                                        RichText::new(format!("{:.2} GB", gb))
                                            .size(11.0)
                                            .color(TEXT_MUTED),
                                    );
                                    if ui
                                        .add_enabled(
                                            !self.download_active,
                                            egui::Button::new("Download").fill(ACCENT),
                                        )
                                        .clicked()
                                    {
                                        dl_group = Some(g.clone());
                                    }
                                });
                            });
                        ui.add_space(4.0);
                    }
                    if let Some(group) = dl_group {
                        self.download_active = true;
                        self.download_bytes = 0;
                        self.download_total = group.total_bytes;
                        self.download_label = group.label.clone();
                        self.hub_worker.start_download(
                            ctx.clone(),
                            group,
                            PathBuf::from(&self.models_dir),
                        );
                    }
                    ui.separator();
                }

                if !self.hf_hits.is_empty() {
                    ui.label(RichText::new("HF Search Results").strong().size(12.0));
                    for hit in &self.hf_hits {
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(6))
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new(&hit.repo_id).size(11.5).strong());
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{} dl • {} likes",
                                            hit.downloads, hit.likes
                                        ))
                                        .size(10.5)
                                        .color(TEXT_MUTED),
                                    );
                                    if ui.small_button("Inspect Files").clicked() {
                                        self.hf_searching = true;
                                        self.hf_repo_input = hit.repo_id.clone();
                                        self.hub_worker.start_list_repo(
                                            ctx.clone(),
                                            hit.repo_id.clone(),
                                            hit.is_moe_guess,
                                        );
                                    }
                                });
                            });
                        ui.add_space(4.0);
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
                                .add_enabled(!self.hf_searching, egui::Button::new("Inspect Repo"))
                                .clicked()
                            {
                                self.hf_searching = true;
                                self.hf_repo_input = cat.repo_id.to_string();
                                self.hub_status = format!("Listing {}...", cat.repo_id);
                                self.hub_worker.start_list_repo(
                                    ctx.clone(),
                                    cat.repo_id.to_string(),
                                    cat.is_moe,
                                );
                            }
                        });
                    ui.add_space(6.0);
                }
            });
    }

    fn render_api_settings_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(
            RichText::new("Local OpenAI + Ollama API")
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
                    ui.label(RichText::new(&url).monospace().size(12.0).color(Color32::WHITE));
                    if ui.small_button("Copy URL").clicked() {
                        ui.ctx().copy_text(url);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Port:").size(11.5).color(TEXT_MUTED));
                    for port in [11435u16, 11434u16, 8080u16] {
                        let active = self.api_port == port;
                        if ui.selectable_label(active, format!("{}", port)).clicked() && !active {
                            self.restart_api(self.api_enabled, port);
                        }
                    }
                });
                if let Some(err) = &self.api_error {
                    ui.label(RichText::new(err).size(11.0).color(DANGER));
                } else {
                    ui.label(
                        RichText::new("Routes: /health, /v1/models, /v1/chat/completions, /api/tags, /api/chat, /api/generate")
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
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
                    self.runtime_fetching = true;
                    self.runtime_status = "Starting llama.cpp runtime download...".to_string();
                    self.hub_worker
                        .start_runtime_fetch(ctx.clone(), self.hw.gpu_name.is_some());
                }
                if !self.runtime_status.is_empty() {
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

        egui::ComboBox::from_label("Context")
            .selected_text(format!("{}", self.ctx_override))
            .show_ui(ui, |ui| {
                for c in [4096usize, 8192, 16384, 32768] {
                    ui.selectable_value(&mut self.ctx_override, c, format!("{}", c));
                }
            });

        ui.add(
            egui::Slider::new(&mut self.temperature, 0.0..=1.2)
                .step_by(0.05)
                .text("Temp"),
        );

        ui.add_space(8.0);
        if ui
            .add_enabled(
                !self.is_generating,
                egui::Button::new("+ New Chat").min_size(egui::vec2(252.0, 28.0)),
            )
            .clicked()
        {
            self.messages.clear();
            self.live_tok_s = 0.0;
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
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("MOE FOR ALL")
                            .font(FontId::proportional(18.0))
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.add_space(10.0);

                    let pill_text = match &self.active_model {
                        Some(name) => format!("{}  |  {}", name, self.active_backend_label),
                        None => "No model loaded".to_string(),
                    };
                    egui::Frame::new()
                        .fill(BG_CARD)
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(egui::Margin::symmetric(10, 4))
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .show(ui, |ui| {
                            ui.label(RichText::new(pill_text).size(12.5).color(Color32::WHITE));
                        });

                    let (api_text, api_col) = if self.api_enabled {
                        (format!("API :{}", self.api_port), SUCCESS)
                    } else {
                        ("API Off".to_string(), TEXT_MUTED)
                    };
                    egui::Frame::new()
                        .fill(api_col.linear_multiply(0.18))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .stroke(Stroke::new(1.0_f32, api_col))
                        .show(ui, |ui| {
                            ui.label(RichText::new(api_text).size(11.5).strong().color(api_col));
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let tok_color = if self.is_generating {
                            SUCCESS
                        } else {
                            TEXT_MUTED
                        };
                        egui::Frame::new()
                            .fill(BG_CARD)
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(egui::Margin::symmetric(10, 4))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!("{:.1} tok/s", self.live_tok_s))
                                        .strong()
                                        .size(12.5)
                                        .color(tok_color),
                                );
                            });

                        ui.add_space(10.0);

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
                        ui.add(
                            egui::ProgressBar::new(ram_frac)
                                .desired_width(120.0)
                                .text(format!("RAM {:.1}/{:.1} GB", ram_used_gb, ram_total_gb)),
                        );

                        ui.add_space(8.0);

                        if self.hw.vram_total_mib > 0 {
                            let vram_total_gb = self.hw.vram_total_mib as f32 / 1024.0;
                            let vram_used_gb = self
                                .hw
                                .vram_total_mib
                                .saturating_sub(self.hw.vram_free_mib)
                                as f32
                                / 1024.0;
                            let vram_frac = (vram_used_gb / vram_total_gb).clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(vram_frac)
                                    .desired_width(130.0)
                                    .fill(ACCENT)
                                    .text(format!(
                                        "VRAM {:.1}/{:.1} GB",
                                        vram_used_gb, vram_total_gb
                                    )),
                            );
                        } else {
                            ui.label(RichText::new("CPU-Only").size(12.0).color(TEXT_MUTED));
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
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.sidebar_tab, SidebarTab::Library, "Library");
                    ui.selectable_value(&mut self.sidebar_tab, SidebarTab::ModelHub, "Model Hub");
                    ui.selectable_value(
                        &mut self.sidebar_tab,
                        SidebarTab::ApiSettings,
                        "API & Settings",
                    );
                });
                ui.separator();

                match self.sidebar_tab {
                    SidebarTab::Library => self.render_library_tab(ui),
                    SidebarTab::ModelHub => self.render_hub_tab(ui, ctx),
                    SidebarTab::ApiSettings => self.render_api_settings_tab(ui, ctx),
                }
            });

        // Main Chat Canvas
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_CANVAS).inner_margin(egui::Margin::same(16)))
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
                });
                ui.add_space(6.0);

                let composer_height = 104.0;
                let chat_height = (ui.available_height() - composer_height - 12.0).max(160.0);

                egui::ScrollArea::vertical()
                    .id_salt("chat_scroll")
                    .max_height(chat_height)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if self.messages.is_empty() {
                            ui.vertical_centered(|ui| {
                                ui.add_space(80.0);
                                ui.label(
                                    RichText::new("MOE FOR ALL")
                                        .size(26.0)
                                        .strong()
                                        .color(Color32::WHITE),
                                );
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(
                                        "Load a local GGUF model or pull one from Model Hub.",
                                    )
                                    .size(13.5)
                                    .color(TEXT_MUTED),
                                );
                            });
                        }

                        for msg in &self.messages {
                            let is_user = msg.role == "user";
                            let card_fill = if is_user {
                                Color32::from_rgb(0x17, 0x25, 0x54)
                            } else {
                                BG_CARD
                            };
                            let role_label = if is_user { "You" } else { "Assistant" };
                            egui::Frame::new()
                                .fill(card_fill)
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(egui::Margin::same(12))
                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(role_label)
                                            .strong()
                                            .size(12.0)
                                            .color(if is_user {
                                                Color32::LIGHT_BLUE
                                            } else {
                                                ACCENT
                                            }),
                                    );
                                    ui.add_space(4.0);
                                    for seg in split_markdown_blocks(&msg.content) {
                                        match seg {
                                            MessageSegment::Text(txt) => {
                                                ui.label(RichText::new(txt).size(14.0));
                                            }
                                            MessageSegment::Code { lang, code } => {
                                                egui::Frame::new()
                                                    .fill(BG_CODE)
                                                    .corner_radius(CornerRadius::same(8))
                                                    .inner_margin(egui::Margin::same(10))
                                                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                                    .show(ui, |ui| {
                                                        ui.set_width(ui.available_width());
                                                        ui.horizontal(|ui| {
                                                            let tag = if lang.is_empty() {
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
                                                                    if ui.small_button("Copy").clicked()
                                                                    {
                                                                        ui.ctx().copy_text(
                                                                            code.to_string(),
                                                                        );
                                                                        self.copied_flash_until = Some(
                                                                            Instant::now()
                                                                                + std::time::Duration::from_secs(2),
                                                                        );
                                                                    }
                                                                },
                                                            );
                                                        });
                                                        ui.add_space(4.0);
                                                        ui.label(
                                                            RichText::new(code)
                                                                .monospace()
                                                                .size(13.0)
                                                                .color(Color32::from_rgb(
                                                                    0xE5, 0xE7, 0xEB,
                                                                )),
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

                ui.add_space(8.0);
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .corner_radius(CornerRadius::same(10))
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
                            let input_w = (ui.available_width() - 108.0).max(200.0);
                            ui.add_sized(
                                [input_w, 72.0],
                                egui::TextEdit::multiline(&mut self.composer)
                                    .id(composer_id)
                                    .hint_text("Message model... (Enter to send, Shift+Enter for newline)"),
                            );

                            ui.vertical(|ui| {
                                if self.is_generating {
                                    if ui
                                        .add_sized(
                                            [92.0, 34.0],
                                            egui::Button::new(
                                                RichText::new("Stop")
                                                    .strong()
                                                    .color(Color32::WHITE),
                                            )
                                            .fill(DANGER),
                                        )
                                        .clicked()
                                    {
                                        self.backend.cancel_generation();
                                        self.status_text = "Stopping generation...".to_string();
                                    }
                                } else if ui
                                    .add_enabled(
                                        !self.is_loading && !self.composer.trim().is_empty(),
                                        egui::Button::new(
                                            RichText::new("Send")
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(ACCENT)
                                        .min_size(egui::vec2(92.0, 34.0)),
                                    )
                                    .clicked()
                                {
                                    send_now = true;
                                }
                            });
                        });

                        if send_now {
                            self.trigger_send();
                        }
                    });
            });
    }
}

fn apply_strata_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_CANVAS;
    visuals.panel_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_CODE;
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.inactive.bg_fill = BG_CARD;
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x2A, 0x35, 0x46);
    visuals.widgets.active.bg_fill = ACCENT;
    visuals.selection.bg_fill = ACCENT;
    ctx.set_visuals(visuals);
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title("MOE FOR ALL"),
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
}
