//! Background inference worker & hardware telemetry poller for `strata-app`.
//!
//! Runs model loading, external `llama-server.exe` lifecycle management, and
//! pure-Rust token streaming completely off the `egui` UI thread, waking the
//! UI via `egui::Context::request_repaint()` on every streamed chunk.

use eframe::egui;
#[cfg(feature = "cuda")]
use qwen4_core::predictor::ExpertTransitionPredictor;
use qwen4_engine::llama_arch::LlamaArchModel;
use qwen4_engine::model::Qwen4Model;
use qwen4_engine::mtp::MtpDraftHead;
use qwen4_engine::registry::{
    AutoLaunchPlan, BackendChoice, HardwareProfile, ModelEntry, ReasoningCapability,
};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use qwen4_engine::cuda_backend::CudaRuntime;

const LLAMA_SERVER_HOST: &str = "127.0.0.1";
const LLAMA_SERVER_PORT: u16 = 18080;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// One turn in the conversation history.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// User-selected reasoning / thinking mode for models that support it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningMode {
    Off,
    Low,
    Medium,
    High,
}

impl ReasoningMode {
    pub fn effort_str(self) -> &'static str {
        match self {
            ReasoningMode::Off | ReasoningMode::Low => "low",
            ReasoningMode::Medium => "medium",
            ReasoningMode::High => "high",
        }
    }
}

/// Commands dispatched from the `egui` UI thread to the background worker.
#[derive(Debug, Clone)]
pub enum AppCommand {
    ScanModels(PathBuf),
    LoadModel {
        model: ModelEntry,
        plan: AutoLaunchPlan,
        ctx_override: Option<usize>,
        predictor_path: Option<PathBuf>,
        lora_path: Option<PathBuf>,
        lora_scale: f32,
    },
    Unload,
    Generate {
        messages: Vec<ChatMessage>,
        system_prompt: String,
        max_tokens: usize,
        temperature: f32,
        reasoning: ReasoningMode,
        reasoning_cap: ReasoningCapability,
    },
    Shutdown,
}

/// Asynchronous updates sent from background threads to the `egui` UI thread.
#[derive(Debug, Clone)]
pub enum AppEvent {
    ModelsScanned(Vec<ModelEntry>),
    HardwareUpdated(HardwareProfile),
    StatusChanged { message: String, busy: bool },
    ModelLoaded {
        model_name: String,
        backend_label: String,
        vram_note: String,
        reasoning_cap: ReasoningCapability,
    },
    ModelUnloaded,
    LoadFailed(String),
    TokenDelta(String),
    GenerationDone {
        tokens: usize,
        tok_s: f64,
        ctx_used: Option<usize>,
    },
    GenerationFailed(String),
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new() -> Self {
        Self(None)
    }

    fn set(&mut self, child: Child) {
        self.kill_existing();
        self.0 = Some(child);
    }

    fn as_mut(&mut self) -> Option<&mut Child> {
        self.0.as_mut()
    }

    fn kill_existing(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_existing();
    }
}

enum LoadedBackend {
    None,
    TurboServer {
        model_name: String,
    },
    PureRustQwen4 {
        model: Qwen4Model,
        #[cfg(feature = "cuda")]
        cuda: Option<CudaRuntime>,
        ctx_len: usize,
    },
    PureRustLlama {
        model: LlamaArchModel,
        ctx_len: usize,
    },
}

/// Typed delta extracted from an OpenAI-compatible SSE `data: {...}` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseDelta {
    Content(String),
    Reasoning(String),
}

/// Parse one OpenAI-compatible SSE `data: {...}` line into a typed content or reasoning delta.
pub fn parse_sse_delta_typed(line: &str) -> Option<SseDelta> {
    let trimmed = line.trim();
    let payload = trimmed.strip_prefix("data:")?.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let val: serde_json::Value = serde_json::from_str(payload).ok()?;
    let choices = val.get("choices")?.as_array()?;
    let first = choices.first()?;
    let delta = first.get("delta")?;
    if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
        if !content.is_empty() {
            return Some(SseDelta::Content(content.to_string()));
        }
    }
    if let Some(reasoning) = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(|v| v.as_str())
    {
        if !reasoning.is_empty() {
            return Some(SseDelta::Reasoning(reasoning.to_string()));
        }
    }
    None
}

/// Parse one OpenAI-compatible SSE `data: {...}` line into its text delta
/// (checking `delta.content` and `delta.reasoning_content`).
pub fn parse_sse_delta(line: &str) -> Option<String> {
    match parse_sse_delta_typed(line) {
        Some(SseDelta::Content(s)) | Some(SseDelta::Reasoning(s)) => Some(s),
        None => None,
    }
}

/// Attach model-appropriate `chat_template_kwargs` / `reasoning_effort` fields
/// to a `llama-server` `/v1/chat/completions` JSON request body.
pub fn apply_reasoning_params(
    body: &mut serde_json::Value,
    reasoning: ReasoningMode,
    cap: ReasoningCapability,
) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    match cap {
        ReasoningCapability::ToggleAndEffort => {
            let enabled = reasoning != ReasoningMode::Off;
            obj.insert(
                "chat_template_kwargs".to_string(),
                serde_json::json!({ "enable_thinking": enabled }),
            );
            if enabled {
                obj.insert(
                    "reasoning_effort".to_string(),
                    serde_json::json!(reasoning.effort_str()),
                );
            }
        }
        ReasoningCapability::EffortOnly => {
            obj.insert(
                "reasoning_effort".to_string(),
                serde_json::json!(reasoning.effort_str()),
            );
        }
        ReasoningCapability::None => {}
    }
}

/// Extract `(predicted_n, predicted_per_second)` from a final `llama-server`
/// SSE JSON chunk when `timings` is included.
pub fn parse_sse_timings(line: &str) -> Option<(usize, f64)> {
    let trimmed = line.trim();
    let payload = trimmed.strip_prefix("data:")?.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let val: serde_json::Value = serde_json::from_str(payload).ok()?;
    let timings = val.get("timings")?;
    let tps = timings.get("predicted_per_second")?.as_f64()?;
    if tps <= 0.0 {
        return None;
    }
    let n = timings
        .get("predicted_n")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    Some((n, tps))
}

/// Apply an explicit user context window override (`Some(ctx)` with `ctx > 0`)
/// to both `plan.ctx_len` and `plan.reason` so `llama-server -c` and UI banners
/// always reflect the active context size.
pub fn apply_ctx_override(plan: &mut AutoLaunchPlan, ctx_override: Option<usize>) {
    if let Some(ctx) = ctx_override.filter(|&c| c > 0) {
        let old_tag = format!("ctx={}", plan.ctx_len);
        let new_tag = format!("ctx={}", ctx);
        if plan.reason.contains(&old_tag) {
            plan.reason = plan.reason.replace(&old_tag, &new_tag);
        } else {
            plan.reason = format!("{} (ctx={})", plan.reason, ctx);
        }
        plan.ctx_len = ctx;
    }
}

/// Finalize `(tokens, tok_s, ctx_used)` with non-zero fallbacks when `llama-server`
/// or a pure-Rust backend omits `timings`/`usage` on short or 1-chunk replies.
pub fn finalize_generation_metrics(
    messages: &[ChatMessage],
    generated_chars: usize,
    tokens_generated: usize,
    reported_tps: f64,
    reported_ctx_used: Option<usize>,
    elapsed: Duration,
) -> (usize, f64, usize) {
    let tok_s = if reported_tps > 0.0 && reported_tps.is_finite() {
        reported_tps
    } else {
        tokens_generated.max(1) as f64 / elapsed.as_secs_f64().max(0.05)
    };
    let total_chars: usize = messages
        .iter()
        .map(|m| m.content.chars().count())
        .sum::<usize>()
        + generated_chars;
    let fallback_ctx = (total_chars / 4).max(tokens_generated);
    let ctx_used = reported_ctx_used
        .filter(|&c| c > 0)
        .unwrap_or(fallback_ctx);
    (tokens_generated, tok_s, ctx_used)
}

/// Extract total context tokens used (`timings.prompt_n + timings.predicted_n` or
/// `usage.total_tokens`) from an SSE JSON chunk when reported by `llama-server`.
pub fn parse_sse_context_usage(line: &str) -> Option<usize> {
    let trimmed = line.trim();
    let payload = trimmed.strip_prefix("data:")?.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let val: serde_json::Value = serde_json::from_str(payload).ok()?;
    if let Some(timings) = val.get("timings") {
        let prompt_n = timings.get("prompt_n").and_then(|v| v.as_u64());
        let pred_n = timings.get("predicted_n").and_then(|v| v.as_u64());
        if let (Some(p), Some(g)) = (prompt_n, pred_n) {
            let total = (p + g) as usize;
            if total > 0 {
                return Some(total);
            }
        }
    }
    if let Some(usage) = val.get("usage") {
        if let Some(total) = usage.get("total_tokens").and_then(|v| v.as_u64()) {
            if total > 0 {
                return Some(total as usize);
            }
        }
        if let (Some(p), Some(c)) = (
            usage.get("prompt_tokens").and_then(|v| v.as_u64()),
            usage.get("completion_tokens").and_then(|v| v.as_u64()),
        ) {
            let total = (p + c) as usize;
            if total > 0 {
                return Some(total);
            }
        }
    }
    None
}

/// Prepend a trimmed `"system"` message when `system_prompt` is non-empty.
pub fn with_system_prompt(messages: &[ChatMessage], system_prompt: &str) -> Vec<ChatMessage> {
    let trimmed = system_prompt.trim();
    if trimmed.is_empty() {
        messages.to_vec()
    } else {
        let mut out = Vec::with_capacity(messages.len() + 1);
        out.push(ChatMessage {
            role: "system".to_string(),
            content: trimmed.to_string(),
        });
        out.extend_from_slice(messages);
        out
    }
}

/// Build the OpenAI-compatible `/v1/chat/completions` JSON request body for `llama-server`.
pub fn build_turbo_chat_body(
    model_name: &str,
    messages: &[ChatMessage],
    system_prompt: &str,
    max_tokens: usize,
    temperature: f32,
    reasoning: ReasoningMode,
    reasoning_cap: ReasoningCapability,
) -> serde_json::Value {
    let effective_messages = with_system_prompt(messages, system_prompt);
    let mut body = serde_json::json!({
        "model": model_name,
        "messages": effective_messages,
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": temperature,
    });
    if max_tokens > 0 {
        if let Some(obj) = body.as_object_mut() {
            obj.insert("max_tokens".to_string(), serde_json::json!(max_tokens));
        }
    }
    apply_reasoning_params(&mut body, reasoning, reasoning_cap);
    body
}

/// Format multi-turn `messages` into a model-appropriate chat prompt for
/// in-process pure-Rust `generate_streaming`.
pub fn format_chat_prompt(messages: &[ChatMessage], architecture: &str) -> String {
    let mut out = String::new();
    match architecture {
        "qwen4exp" | "qwen2" | "qwen3" => {
            for m in messages {
                out.push_str("<|im_start|>");
                out.push_str(&m.role);
                out.push('\n');
                out.push_str(&m.content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
        }
        "llama" => {
            out.push_str("<|begin_of_text|>");
            for m in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(&m.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&m.content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        "gemma2" => {
            for m in messages {
                let role = if m.role == "assistant" {
                    "model"
                } else {
                    m.role.as_str()
                };
                out.push_str("<start_of_turn>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&m.content);
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
        }
        "phi3" => {
            for m in messages {
                out.push_str("<|");
                out.push_str(&m.role);
                out.push_str("|>\n");
                out.push_str(&m.content);
                out.push_str("<|end|>\n");
            }
            out.push_str("<|assistant|>\n");
        }
        _ => {
            // Mistral / generic fallback
            for m in messages {
                if m.role == "assistant" {
                    out.push_str(&m.content);
                    out.push_str("</s>");
                } else {
                    out.push_str("[INST] ");
                    out.push_str(&m.content);
                    out.push_str(" [/INST]");
                }
            }
        }
    }
    out
}

/// Handle held by `StrataApp` to drive inference & telemetry cleanly.
pub struct BackendHandle {
    cmd_tx: Sender<AppCommand>,
    event_rx: Receiver<AppEvent>,
    cancel_flag: Arc<AtomicBool>,
    shutdown_flag: Arc<AtomicBool>,
    worker_thread: Option<JoinHandle<()>>,
    telemetry_thread: Option<JoinHandle<()>>,
}

impl BackendHandle {
    pub fn start(ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<AppCommand>();
        let (event_tx, event_rx) = mpsc::channel::<AppEvent>();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::new(AtomicBool::new(false));

        let worker_tx = event_tx.clone();
        let worker_ctx = ctx.clone();
        let worker_cancel = Arc::clone(&cancel_flag);
        let worker_thread = thread::spawn(move || {
            run_worker(cmd_rx, worker_tx, worker_ctx, worker_cancel);
        });

        let tele_tx = event_tx;
        let tele_ctx = ctx;
        let tele_shutdown = Arc::clone(&shutdown_flag);
        let telemetry_thread = thread::spawn(move || {
            while !tele_shutdown.load(Ordering::Relaxed) {
                let hw = HardwareProfile::detect();
                if tele_tx.send(AppEvent::HardwareUpdated(hw)).is_err() {
                    break;
                }
                tele_ctx.request_repaint();
                for _ in 0..20 {
                    if tele_shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
        });

        Self {
            cmd_tx,
            event_rx,
            cancel_flag,
            shutdown_flag,
            worker_thread: Some(worker_thread),
            telemetry_thread: Some(telemetry_thread),
        }
    }

    pub fn send(&self, cmd: AppCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn cancel_generation(&self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
    }

    pub fn reset_cancel(&self) {
        self.cancel_flag.store(false, Ordering::Relaxed);
    }

    pub fn drain_events(&self) -> Vec<AppEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.event_rx.try_recv() {
            out.push(ev);
        }
        out
    }
}

impl Drop for BackendHandle {
    fn drop(&mut self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
        self.shutdown_flag.store(true, Ordering::Relaxed);
        let _ = self.cmd_tx.send(AppCommand::Shutdown);
        if let Some(h) = self.worker_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.telemetry_thread.take() {
            let _ = h.join();
        }
    }
}

fn emit(tx: &Sender<AppEvent>, ctx: &egui::Context, ev: AppEvent) {
    let _ = tx.send(ev);
    ctx.request_repaint();
}

fn run_worker(
    cmd_rx: Receiver<AppCommand>,
    event_tx: Sender<AppEvent>,
    ctx: egui::Context,
    cancel_flag: Arc<AtomicBool>,
) {
    let mut server_child = ChildGuard::new();
    let mut loaded = LoadedBackend::None;
    let mut active_arch = String::from("qwen4exp");

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            AppCommand::Shutdown => break,
            AppCommand::ScanModels(dir) => {
                emit(
                    &event_tx,
                    &ctx,
                    AppEvent::StatusChanged {
                        message: format!("Scanning {}...", dir.display()),
                        busy: true,
                    },
                );
                let entries = qwen4_engine::registry::scan_models_dir(&dir);
                let count = entries.len();
                emit(&event_tx, &ctx, AppEvent::ModelsScanned(entries));
                emit(
                    &event_tx,
                    &ctx,
                    AppEvent::StatusChanged {
                        message: format!("Found {} model(s) in {}", count, dir.display()),
                        busy: false,
                    },
                );
            }
            AppCommand::Unload => {
                cancel_flag.store(true, Ordering::Relaxed);
                loaded = LoadedBackend::None;
                server_child.kill_existing();
                emit(&event_tx, &ctx, AppEvent::ModelUnloaded);
                emit(
                    &event_tx,
                    &ctx,
                    AppEvent::HardwareUpdated(HardwareProfile::detect()),
                );
                emit(
                    &event_tx,
                    &ctx,
                    AppEvent::StatusChanged {
                        message: "Model unloaded — VRAM and RAM freed.".to_string(),
                        busy: false,
                    },
                );
            }
            AppCommand::LoadModel {
                model,
                mut plan,
                ctx_override,
                predictor_path,
                lora_path,
                lora_scale,
            } => {
                apply_ctx_override(&mut plan, ctx_override);
                cancel_flag.store(false, Ordering::Relaxed);
                loaded = LoadedBackend::None;
                server_child.kill_existing();
                active_arch = model.architecture.clone();

                emit(
                    &event_tx,
                    &ctx,
                    AppEvent::StatusChanged {
                        message: format!("Loading {} ({:?})...", model.name, plan.effective_backend),
                        busy: true,
                    },
                );

                let reasoning_cap = model.reasoning_capability();
                match plan.effective_backend {
                    BackendChoice::TurboLlamaCpp | BackendChoice::Auto => {
                        match launch_turbo_server(
                            &model,
                            &plan,
                            lora_path.as_deref(),
                            lora_scale,
                            &mut server_child,
                            &cancel_flag,
                        ) {
                            Ok(()) => {
                                loaded = LoadedBackend::TurboServer {
                                    model_name: model.name.clone(),
                                };
                                let backend_label = format_turbo_backend_label(
                                    model.is_prism_ternary,
                                    lora_path.as_deref(),
                                    lora_scale,
                                );
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::ModelLoaded {
                                        model_name: model.name,
                                        backend_label,
                                        vram_note: plan.reason,
                                        reasoning_cap,
                                    },
                                );
                            }
                            Err(e) => {
                                server_child.kill_existing();
                                emit(&event_tx, &ctx, AppEvent::LoadFailed(e));
                            }
                        }
                    }
                    BackendChoice::PureRustCpu => {
                        if lora_path.is_some() {
                            emit(
                                &event_tx,
                                &ctx,
                                AppEvent::LoadFailed(
                                    "LoRA adapters require Turbo (llama.cpp) backend.".to_string(),
                                ),
                            );
                        } else {
                            match load_pure_rust_model(
                                &model,
                                false,
                                predictor_path.as_deref(),
                                &plan,
                            ) {
                                Ok((backend, label)) => {
                                    loaded = backend;
                                    emit(
                                        &event_tx,
                                        &ctx,
                                        AppEvent::ModelLoaded {
                                            model_name: model.name,
                                            backend_label: label,
                                            vram_note: plan.reason,
                                            reasoning_cap,
                                        },
                                    );
                                }
                                Err(e) => emit(&event_tx, &ctx, AppEvent::LoadFailed(e)),
                            }
                        }
                    }
                    BackendChoice::PureRustCuda => {
                        if lora_path.is_some() {
                            emit(
                                &event_tx,
                                &ctx,
                                AppEvent::LoadFailed(
                                    "LoRA adapters require Turbo (llama.cpp) backend.".to_string(),
                                ),
                            );
                        } else {
                            match load_pure_rust_model(
                                &model,
                                true,
                                predictor_path.as_deref(),
                                &plan,
                            ) {
                                Ok((backend, label)) => {
                                    loaded = backend;
                                    emit(
                                        &event_tx,
                                        &ctx,
                                        AppEvent::ModelLoaded {
                                            model_name: model.name,
                                            backend_label: label,
                                            vram_note: plan.reason,
                                            reasoning_cap,
                                        },
                                    );
                                }
                                Err(e) => emit(&event_tx, &ctx, AppEvent::LoadFailed(e)),
                            }
                        }
                    }
                }
            }
            AppCommand::Generate {
                messages,
                system_prompt,
                max_tokens,
                temperature,
                reasoning,
                reasoning_cap,
            } => {
                cancel_flag.store(false, Ordering::Relaxed);
                match &loaded {
                    LoadedBackend::None => {
                        emit(
                            &event_tx,
                            &ctx,
                            AppEvent::GenerationFailed("No model loaded yet.".to_string()),
                        );
                    }
                    LoadedBackend::TurboServer { model_name } => {
                        match stream_turbo_chat(
                            model_name,
                            &messages,
                            &system_prompt,
                            max_tokens,
                            temperature,
                            reasoning,
                            reasoning_cap,
                            &cancel_flag,
                            &event_tx,
                            &ctx,
                        ) {
                            Ok((tokens, tok_s, ctx_used)) => {
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::GenerationDone {
                                        tokens,
                                        tok_s,
                                        ctx_used,
                                    },
                                );
                            }
                            Err(e) => {
                                emit(&event_tx, &ctx, AppEvent::GenerationFailed(e));
                            }
                        }
                    }
                    LoadedBackend::PureRustQwen4 {
                        model,
                        #[cfg(feature = "cuda")]
                        cuda,
                        ctx_len,
                    } => {
                        let effective_messages = with_system_prompt(&messages, &system_prompt);
                        let prompt = format_chat_prompt(&effective_messages, &active_arch);
                        let eff_max = if max_tokens == 0 { *ctx_len } else { max_tokens };
                        let t0 = Instant::now();
                        let mut tokens = 0usize;
                        let mut generated_chars = 0usize;
                        let cb = |chunk: &str| -> bool {
                            tokens += 1;
                            generated_chars += chunk.chars().count();
                            emit(&event_tx, &ctx, AppEvent::TokenDelta(chunk.to_string()));
                            !cancel_flag.load(Ordering::Relaxed)
                        };
                        #[cfg(feature = "cuda")]
                        let res = model.generate_streaming_with_cuda(
                            &prompt,
                            eff_max,
                            temperature,
                            None,
                            cuda.as_ref(),
                            cb,
                        );
                        #[cfg(not(feature = "cuda"))]
                        let res = model.generate_streaming(&prompt, eff_max, temperature, cb);

                        match res {
                            Ok(stats) => {
                                let (out_tokens, tok_s, ctx_used) = finalize_generation_metrics(
                                    &effective_messages,
                                    generated_chars,
                                    stats.generated_tokens.max(tokens),
                                    stats.decode_tok_s,
                                    Some(stats.prompt_tokens + stats.generated_tokens),
                                    t0.elapsed(),
                                );
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::GenerationDone {
                                        tokens: out_tokens,
                                        tok_s,
                                        ctx_used: Some(ctx_used),
                                    },
                                );
                            }
                            Err(e) => {
                                emit(&event_tx, &ctx, AppEvent::GenerationFailed(e.to_string()));
                            }
                        }
                    }
                    LoadedBackend::PureRustLlama { model, ctx_len } => {
                        let effective_messages = with_system_prompt(&messages, &system_prompt);
                        let prompt = format_chat_prompt(&effective_messages, &active_arch);
                        let eff_max = if max_tokens == 0 { *ctx_len } else { max_tokens };
                        let t0 = Instant::now();
                        let mut tokens = 0usize;
                        let mut generated_chars = 0usize;
                        let res = model.generate_streaming(&prompt, eff_max, temperature, |chunk| {
                            tokens += 1;
                            generated_chars += chunk.chars().count();
                            emit(&event_tx, &ctx, AppEvent::TokenDelta(chunk.to_string()));
                            !cancel_flag.load(Ordering::Relaxed)
                        });
                        match res {
                            Ok(stats) => {
                                let (out_tokens, tok_s, ctx_used) = finalize_generation_metrics(
                                    &effective_messages,
                                    generated_chars,
                                    stats.generated_tokens.max(tokens),
                                    stats.decode_tok_s,
                                    Some(stats.prompt_tokens + stats.generated_tokens),
                                    t0.elapsed(),
                                );
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::GenerationDone {
                                        tokens: out_tokens,
                                        tok_s,
                                        ctx_used: Some(ctx_used),
                                    },
                                );
                            }
                            Err(e) => {
                                emit(&event_tx, &ctx, AppEvent::GenerationFailed(e.to_string()));
                            }
                        }
                    }
                }
            }
        }
    }
}

fn load_pure_rust_model(
    model: &ModelEntry,
    use_cuda: bool,
    predictor_path: Option<&std::path::Path>,
    plan: &AutoLaunchPlan,
) -> Result<(LoadedBackend, String), String> {
    if model.architecture == "qwen4exp" {
        let qwen = Qwen4Model::load(&model.path).map_err(|e| e.to_string())?;
        let has_mtp = MtpDraftHead::try_load(&qwen.mmap).is_some();
        #[cfg(feature = "cuda")]
        if use_cuda {
            let pred = predictor_path
                .filter(|p| p.is_file())
                .and_then(|p| ExpertTransitionPredictor::load_json(p).ok())
                .map(Arc::new);
            let slots = if pred.is_some() {
                plan.static_hot_slots
            } else {
                0
            };
            let cuda = CudaRuntime::load(
                Arc::clone(&qwen.mmap),
                pred,
                qwen.hp.num_layers,
                qwen.hp.hidden_size,
                qwen.hp.expert_ff_len,
                qwen.hp.expert_count,
                0,
                0,
                slots,
            )
            .map_err(|e| e.to_string())?;
            let label = if has_mtp {
                "Pure Rust CUDA (Qwen4 + MTP)".to_string()
            } else {
                "Pure Rust CUDA (Qwen4)".to_string()
            };
            return Ok((
                LoadedBackend::PureRustQwen4 {
                    model: qwen,
                    cuda: Some(cuda),
                    ctx_len: plan.ctx_len.max(512),
                },
                label,
            ));
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (use_cuda, predictor_path);
        let label = if has_mtp {
            "Pure Rust CPU (Qwen4 + MTP)".to_string()
        } else {
            "Pure Rust CPU (Qwen4)".to_string()
        };
        Ok((
            LoadedBackend::PureRustQwen4 {
                model: qwen,
                #[cfg(feature = "cuda")]
                cuda: None,
                ctx_len: plan.ctx_len.max(512),
            },
            label,
        ))
    } else {
        let _ = (use_cuda, predictor_path);
        let llama = LlamaArchModel::load(&model.path).map_err(|e| e.to_string())?;
        let label = format!("Pure Rust CPU ({})", model.architecture);
        Ok((
            LoadedBackend::PureRustLlama {
                model: llama,
                ctx_len: plan.ctx_len.max(512),
            },
            label,
        ))
    }
}

fn turbo_cache_ram_mib(ram_total_mib: u64) -> &'static str {
    if ram_total_mib <= 20_480 {
        "512"
    } else {
        "2048"
    }
}

fn slot_cache_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("MoEForAll")
        .join("slot-cache")
}

fn turbo_ngl_args(n_gpu_layers: i32) -> Vec<String> {
    if n_gpu_layers < 0 {
        vec![
            "-ngl".to_string(),
            "99".to_string(),
            "-fit".to_string(),
            "on".to_string(),
        ]
    } else {
        vec!["-ngl".to_string(), n_gpu_layers.to_string()]
    }
}

/// Format `llama-server` CLI arguments for an optional LoRA GGUF adapter.
/// Uses `--lora <path>` when `lora_scale` is within `0.01` of `1.0`, or
/// `--lora-scaled <path>:<scale>` otherwise. Returns empty if `lora_path`
/// is `None` or does not exist on disk.
pub fn turbo_lora_args(lora_path: Option<&Path>, lora_scale: f32) -> Vec<String> {
    let Some(p) = lora_path else {
        return Vec::new();
    };
    if !p.exists() {
        return Vec::new();
    }
    if (lora_scale - 1.0).abs() > 0.01 {
        vec![
            "--lora-scaled".to_string(),
            format!("{}:{:.2}", p.display(), lora_scale),
        ]
    } else {
        vec!["--lora".to_string(), p.display().to_string()]
    }
}

fn format_turbo_backend_label(
    is_prism_ternary: bool,
    lora_path: Option<&Path>,
    lora_scale: f32,
) -> String {
    let base = if is_prism_ternary {
        "PrismML llama.cpp"
    } else {
        "Turbo llama.cpp"
    };
    if let Some(p) = lora_path.filter(|p| p.exists()) {
        let lora_name = p
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("LoRA");
        if (lora_scale - 1.0).abs() > 0.01 {
            format!("{} + {} ({:.2}x)", base, lora_name, lora_scale)
        } else {
            format!("{} + {}", base, lora_name)
        }
    } else {
        base.to_string()
    }
}

fn launch_turbo_server(
    model: &ModelEntry,
    plan: &AutoLaunchPlan,
    lora_path: Option<&Path>,
    lora_scale: f32,
    server_child: &mut ChildGuard,
    cancel_flag: &AtomicBool,
) -> Result<(), String> {
    let hw = HardwareProfile::detect();
    let exe = if model.is_prism_ternary {
        hw.prism_llama_server_path.ok_or_else(|| {
            "PrismML runtime (PTQ1_0 / PQ2_0) not installed. Click 'Fetch PrismML Runtime (PTQ1_0)' in API & Settings or Model Library.".to_string()
        })?
    } else {
        hw.llama_server_path.ok_or_else(|| {
            "llama-server.exe not found in C:\\tools\\llama-b13070\\, current dir, or PATH"
                .to_string()
        })?
    };

    let stderr_log = std::env::temp_dir().join("moe-for-all-llama-server.log");
    let stderr_stdio = std::fs::File::create(&stderr_log)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let cache_ram_mib = turbo_cache_ram_mib(hw.ram_total_mib);
    let slot_cache = slot_cache_dir();

    let mut cmd = Command::new(&exe);
    cmd.arg("-m")
        .arg(&model.path)
        .arg("-c")
        .arg(plan.ctx_len.to_string())
        .arg("-np")
        .arg("1")
        .args(turbo_ngl_args(plan.n_gpu_layers))
        .arg("-fa")
        .arg("on")
        .arg("--jinja")
        .arg("-ctk")
        .arg(&plan.ctk)
        .arg("-ctv")
        .arg(&plan.ctv)
        .arg("--cache-ram")
        .arg(cache_ram_mib)
        .arg("-t")
        .arg(plan.threads.to_string())
        .arg("--host")
        .arg(LLAMA_SERVER_HOST)
        .arg("--port")
        .arg(LLAMA_SERVER_PORT.to_string())
        .stdout(Stdio::null())
        .stderr(stderr_stdio);

    if std::fs::create_dir_all(&slot_cache).is_ok() {
        cmd.arg("--slot-save-path").arg(&slot_cache);
    }

    if plan.n_cpu_moe > 0 {
        cmd.arg("--n-cpu-moe").arg(plan.n_cpu_moe.to_string());
    }
    for ot in &plan.override_tensors {
        cmd.arg("-ot").arg(ot);
    }
    cmd.args(turbo_lora_args(lora_path, lora_scale));

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch {}: {}", exe.display(), e))?;
    server_child.set(child);

    let health_url = format!("http://{}:{}/health", LLAMA_SERVER_HOST, LLAMA_SERVER_PORT);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(2))
        .timeout_read(Duration::from_secs(2))
        .build();

    let deadline = Instant::now() + Duration::from_secs(180);
    while Instant::now() < deadline {
        if cancel_flag.load(Ordering::Relaxed) {
            return Err("Model load cancelled.".to_string());
        }
        if let Some(child) = server_child.as_mut() {
            if let Ok(Some(status)) = child.try_wait() {
                let tail = std::fs::read_to_string(&stderr_log)
                    .map(|txt| {
                        let lines: Vec<&str> =
                            txt.lines().filter(|l| !l.trim().is_empty()).collect();
                        let start = lines.len().saturating_sub(6);
                        lines[start..].join(" | ")
                    })
                    .unwrap_or_default();
                if tail.is_empty() {
                    return Err(format!("llama-server exited early with status {}", status));
                }
                return Err(format!(
                    "llama-server exited ({}): {}",
                    status, tail
                ));
            }
        }
        if let Ok(resp) = agent.get(&health_url).call() {
            if resp.status() == 200 {
                return Ok(());
            }
        }
        thread::sleep(Duration::from_millis(300));
    }

    Err("Timed out waiting for llama-server /health after 180s".to_string())
}

#[allow(clippy::too_many_arguments)]
fn stream_turbo_chat(
    model_name: &str,
    messages: &[ChatMessage],
    system_prompt: &str,
    max_tokens: usize,
    temperature: f32,
    reasoning: ReasoningMode,
    reasoning_cap: ReasoningCapability,
    cancel_flag: &AtomicBool,
    event_tx: &Sender<AppEvent>,
    ctx: &egui::Context,
) -> Result<(usize, f64, Option<usize>), String> {
    let url = format!(
        "http://{}:{}/v1/chat/completions",
        LLAMA_SERVER_HOST, LLAMA_SERVER_PORT
    );
    let effective_messages = with_system_prompt(messages, system_prompt);
    let body = build_turbo_chat_body(
        model_name,
        messages,
        system_prompt,
        max_tokens,
        temperature,
        reasoning,
        reasoning_cap,
    );

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(60))
        .build();

    let payload = serde_json::to_string(&body)
        .map_err(|e| format!("failed to serialize chat request: {}", e))?;
    let req_start = Instant::now();
    let resp = agent
        .post(&url)
        .set("Content-Type", "application/json")
        .send_string(&payload)
        .map_err(|e| format!("llama-server chat request failed: {}", e))?;

    let mut reader = BufReader::new(resp.into_reader());
    let mut line = String::new();
    let mut tokens = 0usize;
    let mut generated_chars = 0usize;
    let mut first_token_at: Option<Instant> = None;
    let mut reported_timings: Option<(usize, f64)> = None;
    let mut reported_ctx_used: Option<usize> = None;
    let mut in_reasoning = false;

    loop {
        if cancel_flag.load(Ordering::Relaxed) {
            break;
        }
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("SSE read error: {}", e))?;
        if n == 0 {
            break;
        }
        if line.trim() == "data: [DONE]" {
            break;
        }
        if let Some((pred_n, pred_tps)) = parse_sse_timings(&line) {
            reported_timings = Some((pred_n, pred_tps));
        }
        if let Some(ctx_used) = parse_sse_context_usage(&line) {
            reported_ctx_used = Some(ctx_used);
        }
        match parse_sse_delta_typed(&line) {
            Some(SseDelta::Reasoning(r)) => {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                tokens += 1;
                generated_chars += r.chars().count();
                if !in_reasoning {
                    in_reasoning = true;
                    emit(event_tx, ctx, AppEvent::TokenDelta(format!("<think>{}", r)));
                } else {
                    emit(event_tx, ctx, AppEvent::TokenDelta(r));
                }
            }
            Some(SseDelta::Content(c)) => {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                tokens += 1;
                generated_chars += c.chars().count();
                if in_reasoning {
                    in_reasoning = false;
                    emit(event_tx, ctx, AppEvent::TokenDelta(format!("</think>\n{}", c)));
                } else {
                    emit(event_tx, ctx, AppEvent::TokenDelta(c));
                }
            }
            None => {}
        }
    }
    if in_reasoning {
        emit(event_tx, ctx, AppEvent::TokenDelta("</think>\n".to_string()));
    }

    let (final_tokens, reported_tps) = match reported_timings {
        Some((pred_n, pred_tps)) => (pred_n.max(tokens), pred_tps),
        None => {
            if tokens >= 2 {
                let decode_secs = first_token_at
                    .map(|t| t.elapsed().as_secs_f64())
                    .unwrap_or_else(|| req_start.elapsed().as_secs_f64())
                    .max(0.05);
                (tokens, (tokens - 1) as f64 / decode_secs)
            } else {
                (tokens, 0.0)
            }
        }
    };
    let elapsed = first_token_at
        .filter(|_| tokens >= 2)
        .map(|t| t.elapsed())
        .unwrap_or_else(|| req_start.elapsed());
    let (out_tokens, out_tps, out_ctx) = finalize_generation_metrics(
        &effective_messages,
        generated_chars,
        final_tokens,
        reported_tps,
        reported_ctx_used,
        elapsed,
    );
    Ok((out_tokens, out_tps, Some(out_ctx)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sse_delta_handles_content_done_and_noise() {
        let valid = r#"data: {"id":"1","choices":[{"index":0,"delta":{"content":"Hello"}}]}"#;
        assert_eq!(parse_sse_delta(valid), Some("Hello".to_string()));

        let reasoning =
            r#"data: {"id":"1","choices":[{"index":0,"delta":{"reasoning_content":"Step 1"}}]}"#;
        assert_eq!(
            parse_sse_delta_typed(reasoning),
            Some(SseDelta::Reasoning("Step 1".to_string()))
        );
        assert_eq!(parse_sse_delta(reasoning), Some("Step 1".to_string()));

        let role_only = r#"data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#;
        assert_eq!(parse_sse_delta(role_only), None);

        assert_eq!(parse_sse_delta("data: [DONE]"), None);
        assert_eq!(parse_sse_delta(": keep-alive"), None);
        assert_eq!(parse_sse_delta(""), None);
        assert_eq!(parse_sse_delta("data: {broken json"), None);
    }

    #[test]
    fn apply_reasoning_params_adapts_to_capability() {
        let mut qwen_off = serde_json::json!({"model": "qwen4"});
        apply_reasoning_params(&mut qwen_off, ReasoningMode::Off, ReasoningCapability::ToggleAndEffort);
        assert_eq!(qwen_off["chat_template_kwargs"]["enable_thinking"], false);
        assert!(qwen_off.get("reasoning_effort").is_none());

        let mut qwen_high = serde_json::json!({"model": "qwen4"});
        apply_reasoning_params(&mut qwen_high, ReasoningMode::High, ReasoningCapability::ToggleAndEffort);
        assert_eq!(qwen_high["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(qwen_high["reasoning_effort"], "high");

        let mut r1 = serde_json::json!({"model": "r1"});
        apply_reasoning_params(&mut r1, ReasoningMode::Off, ReasoningCapability::EffortOnly);
        assert_eq!(r1["reasoning_effort"], "low");
        assert!(r1.get("chat_template_kwargs").is_none());

        let mut std_m = serde_json::json!({"model": "llama"});
        apply_reasoning_params(&mut std_m, ReasoningMode::High, ReasoningCapability::None);
        assert!(std_m.get("chat_template_kwargs").is_none());
        assert!(std_m.get("reasoning_effort").is_none());
    }

    #[test]
    fn parse_sse_timings_extracts_predicted_per_second() {
        let chunk = r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"timings":{"predicted_n":14,"predicted_per_second":21.84}}"#;
        assert_eq!(parse_sse_timings(chunk), Some((14, 21.84)));
        assert_eq!(parse_sse_timings("data: [DONE]"), None);
    }

    #[test]
    fn parse_sse_context_usage_reads_timings_and_usage() {
        let with_timings = r#"data: {"timings":{"prompt_n":120,"predicted_n":45}}"#;
        assert_eq!(parse_sse_context_usage(with_timings), Some(165));

        let with_usage = r#"data: {"usage":{"prompt_tokens":200,"completion_tokens":80,"total_tokens":280}}"#;
        assert_eq!(parse_sse_context_usage(with_usage), Some(280));

        assert_eq!(parse_sse_context_usage("data: [DONE]"), None);
    }

    #[test]
    fn format_chat_prompt_formats_qwen_llama_and_gemma() {
        let msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: "Hello!".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Code?".to_string(),
            },
        ];

        let qwen = format_chat_prompt(&msgs, "qwen4exp");
        assert!(qwen.contains("<|im_start|>user\nHi<|im_end|>"));
        assert!(qwen.ends_with("<|im_start|>assistant\n"));

        let llama = format_chat_prompt(&msgs, "llama");
        assert!(llama.starts_with("<|begin_of_text|>"));
        assert!(llama.contains("<|start_header_id|>user<|end_header_id|>"));
        assert!(llama.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        let gemma = format_chat_prompt(&msgs, "gemma2");
        assert!(gemma.contains("<start_of_turn>model\nHello!<end_of_turn>"));
        assert!(gemma.ends_with("<start_of_turn>model\n"));
    }

    #[test]
    fn apply_ctx_override_updates_ctx_len_and_reason() {
        let mut plan = AutoLaunchPlan {
            effective_backend: BackendChoice::TurboLlamaCpp,
            ctx_len: 16384,
            threads: 8,
            n_gpu_layers: 999,
            n_cpu_moe: 28,
            override_tensors: Vec::new(),
            ctk: "q8_0".to_string(),
            ctv: "q8_0".to_string(),
            static_hot_slots: 0,
            use_mtp: false,
            reason: "TurboLlamaCpp: 12/40 MoE layers on GPU (n_cpu_moe=28), PLE=CPU, ctx=16384, kv=q8_0/q8_0 (~88% of 7000 MiB free VRAM)".to_string(),
        };

        apply_ctx_override(&mut plan, None);
        assert_eq!(plan.ctx_len, 16384);
        assert!(plan.reason.contains("ctx=16384"));

        apply_ctx_override(&mut plan, Some(0));
        assert_eq!(plan.ctx_len, 16384);

        apply_ctx_override(&mut plan, Some(8192));
        assert_eq!(plan.ctx_len, 8192);
        assert!(plan.reason.contains("ctx=8192"));
        assert!(!plan.reason.contains("ctx=16384"));
    }

    #[test]
    fn finalize_generation_metrics_computes_fallbacks_when_missing() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "Please explain Rust ownership in one paragraph.".to_string(),
        }];
        let (toks, tps, ctx_used) = finalize_generation_metrics(
            &msgs,
            20,
            1,
            0.0,
            None,
            Duration::from_millis(100),
        );
        assert_eq!(toks, 1);
        assert!((tps - 10.0).abs() < 1e-6);
        assert_eq!(ctx_used, (46 + 20) / 4);

        // Even with 0 chars, minimum is tokens_generated
        let (_, tps_fast, ctx_min) = finalize_generation_metrics(
            &[],
            0,
            5,
            0.0,
            Some(0),
            Duration::from_millis(10),
        );
        assert!((tps_fast - 100.0).abs() < 1e-6);
        assert_eq!(ctx_min, 5);
    }

    #[test]
    fn turbo_cache_ram_caps_16gb_hosts_and_expands_larger_hosts() {
        assert_eq!(turbo_cache_ram_mib(16_384), "512");
        assert_eq!(turbo_cache_ram_mib(20_480), "512");
        assert_eq!(turbo_cache_ram_mib(32_768), "2048");
        assert!(slot_cache_dir().ends_with("slot-cache"));
    }

    #[test]
    fn system_prompt_prepended_when_non_empty_and_omitted_when_empty() {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
        }];

        // Empty / whitespace system prompt omitted in both Turbo JSON and format_chat_prompt
        let empty_body = build_turbo_chat_body(
            "demo",
            &msgs,
            "   \n\t ",
            0,
            0.7,
            ReasoningMode::Off,
            ReasoningCapability::None,
        );
        let empty_arr = empty_body["messages"].as_array().unwrap();
        assert_eq!(empty_arr.len(), 1);
        assert_eq!(empty_arr[0]["role"], "user");
        assert_eq!(empty_arr[0]["content"], "Hello");

        let empty_prompt = format_chat_prompt(&with_system_prompt(&msgs, ""), "qwen4exp");
        assert!(!empty_prompt.contains("<|im_start|>system"));

        // Non-empty system prompt prepended and trimmed in both Turbo JSON and format_chat_prompt
        let sys = "  Be direct, accurate, and concise.  ";
        let with_sys_body = build_turbo_chat_body(
            "demo",
            &msgs,
            sys,
            512,
            0.2,
            ReasoningMode::Off,
            ReasoningCapability::None,
        );
        let sys_arr = with_sys_body["messages"].as_array().unwrap();
        assert_eq!(sys_arr.len(), 2);
        assert_eq!(sys_arr[0]["role"], "system");
        assert_eq!(sys_arr[0]["content"], "Be direct, accurate, and concise.");
        assert_eq!(sys_arr[1]["role"], "user");
        assert_eq!(sys_arr[1]["content"], "Hello");

        let qwen_sys = format_chat_prompt(&with_system_prompt(&msgs, sys), "qwen4exp");
        assert!(qwen_sys.starts_with("<|im_start|>system\nBe direct, accurate, and concise.<|im_end|>\n<|im_start|>user\nHello<|im_end|>"));
    }

    #[test]
    fn turbo_ngl_args_handles_prism_fit_sentinel_and_explicit_layers() {
        assert_eq!(turbo_ngl_args(-1), vec!["-ngl", "99", "-fit", "on"]);
        assert_eq!(turbo_ngl_args(24), vec!["-ngl", "24"]);
    }

    #[test]
    fn turbo_lora_args_formats_default_and_scaled_paths() {
        assert!(turbo_lora_args(None, 1.0).is_empty());

        let missing = std::env::temp_dir().join("nonexistent-cyber-lora-12345.gguf");
        assert!(turbo_lora_args(Some(&missing), 1.0).is_empty());
        assert!(turbo_lora_args(Some(&missing), 0.75).is_empty());

        let tmp = std::env::temp_dir().join(format!("test-lora-{}.gguf", std::process::id()));
        std::fs::write(&tmp, b"GGUF").unwrap();

        assert_eq!(
            turbo_lora_args(Some(&tmp), 1.0),
            vec!["--lora".to_string(), tmp.display().to_string()]
        );
        assert_eq!(
            turbo_lora_args(Some(&tmp), 1.005),
            vec!["--lora".to_string(), tmp.display().to_string()]
        );
        assert_eq!(
            turbo_lora_args(Some(&tmp), 0.75),
            vec![
                "--lora-scaled".to_string(),
                format!("{}:0.75", tmp.display())
            ]
        );
        assert_eq!(
            turbo_lora_args(Some(&tmp), 1.5),
            vec![
                "--lora-scaled".to_string(),
                format!("{}:1.50", tmp.display())
            ]
        );

        let label = format_turbo_backend_label(false, Some(&tmp), 1.0);
        assert!(label.starts_with("Turbo llama.cpp + test-lora-"));
        let scaled_label = format_turbo_backend_label(false, Some(&tmp), 0.8);
        assert!(scaled_label.ends_with("(0.80x)"));

        let _ = std::fs::remove_file(&tmp);
    }
}
