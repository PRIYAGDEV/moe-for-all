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
use qwen4_engine::registry::{AutoLaunchPlan, BackendChoice, HardwareProfile, ModelEntry};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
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

/// Commands dispatched from the `egui` UI thread to the background worker.
#[derive(Debug, Clone)]
pub enum AppCommand {
    ScanModels(PathBuf),
    LoadModel {
        model: ModelEntry,
        plan: AutoLaunchPlan,
        predictor_path: Option<PathBuf>,
    },
    Generate {
        messages: Vec<ChatMessage>,
        max_tokens: usize,
        temperature: f32,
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
    },
    LoadFailed(String),
    TokenDelta(String),
    GenerationDone { tokens: usize, tok_s: f64 },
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
    },
    PureRustLlama {
        model: LlamaArchModel,
    },
}

/// Parse one OpenAI-compatible SSE `data: {...}` line into its text delta.
pub fn parse_sse_delta(line: &str) -> Option<String> {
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
            return Some(content.to_string());
        }
    }
    None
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
            AppCommand::LoadModel {
                model,
                plan,
                predictor_path,
            } => {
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

                match plan.effective_backend {
                    BackendChoice::TurboLlamaCpp | BackendChoice::Auto => {
                        match launch_turbo_server(
                            &model,
                            &plan,
                            &mut server_child,
                            &cancel_flag,
                        ) {
                            Ok(()) => {
                                loaded = LoadedBackend::TurboServer {
                                    model_name: model.name.clone(),
                                };
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::ModelLoaded {
                                        model_name: model.name,
                                        backend_label: "Turbo llama.cpp".to_string(),
                                        vram_note: plan.reason,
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
                        match load_pure_rust_model(&model, false, predictor_path.as_deref(), &plan)
                        {
                            Ok((backend, label)) => {
                                loaded = backend;
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::ModelLoaded {
                                        model_name: model.name,
                                        backend_label: label,
                                        vram_note: plan.reason,
                                    },
                                );
                            }
                            Err(e) => emit(&event_tx, &ctx, AppEvent::LoadFailed(e)),
                        }
                    }
                    BackendChoice::PureRustCuda => {
                        match load_pure_rust_model(&model, true, predictor_path.as_deref(), &plan)
                        {
                            Ok((backend, label)) => {
                                loaded = backend;
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::ModelLoaded {
                                        model_name: model.name,
                                        backend_label: label,
                                        vram_note: plan.reason,
                                    },
                                );
                            }
                            Err(e) => emit(&event_tx, &ctx, AppEvent::LoadFailed(e)),
                        }
                    }
                }
            }
            AppCommand::Generate {
                messages,
                max_tokens,
                temperature,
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
                            max_tokens,
                            temperature,
                            &cancel_flag,
                            &event_tx,
                            &ctx,
                        ) {
                            Ok((tokens, tok_s)) => {
                                emit(&event_tx, &ctx, AppEvent::GenerationDone { tokens, tok_s });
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
                    } => {
                        let prompt = format_chat_prompt(&messages, &active_arch);
                        let t0 = Instant::now();
                        let mut tokens = 0usize;
                        let cb = |chunk: &str| -> bool {
                            tokens += 1;
                            emit(&event_tx, &ctx, AppEvent::TokenDelta(chunk.to_string()));
                            !cancel_flag.load(Ordering::Relaxed)
                        };
                        #[cfg(feature = "cuda")]
                        let res = model.generate_streaming_with_cuda(
                            &prompt,
                            max_tokens,
                            temperature,
                            None,
                            cuda.as_ref(),
                            cb,
                        );
                        #[cfg(not(feature = "cuda"))]
                        let res = model.generate_streaming(&prompt, max_tokens, temperature, cb);

                        match res {
                            Ok(stats) => {
                                let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
                                let tok_s = if stats.decode_tok_s > 0.0 {
                                    stats.decode_tok_s
                                } else {
                                    tokens as f64 / elapsed
                                };
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::GenerationDone {
                                        tokens: stats.generated_tokens,
                                        tok_s,
                                    },
                                );
                            }
                            Err(e) => {
                                emit(&event_tx, &ctx, AppEvent::GenerationFailed(e.to_string()));
                            }
                        }
                    }
                    LoadedBackend::PureRustLlama { model } => {
                        let prompt = format_chat_prompt(&messages, &active_arch);
                        let mut tokens = 0usize;
                        let res = model.generate_streaming(&prompt, max_tokens, temperature, |chunk| {
                            tokens += 1;
                            emit(&event_tx, &ctx, AppEvent::TokenDelta(chunk.to_string()));
                            !cancel_flag.load(Ordering::Relaxed)
                        });
                        match res {
                            Ok(stats) => {
                                emit(
                                    &event_tx,
                                    &ctx,
                                    AppEvent::GenerationDone {
                                        tokens: stats.generated_tokens.max(tokens),
                                        tok_s: stats.decode_tok_s,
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
            return Ok((
                LoadedBackend::PureRustQwen4 {
                    model: qwen,
                    cuda: Some(cuda),
                },
                "Pure Rust CUDA (Qwen4)".to_string(),
            ));
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (use_cuda, predictor_path, plan);
        Ok((
            LoadedBackend::PureRustQwen4 {
                model: qwen,
                #[cfg(feature = "cuda")]
                cuda: None,
            },
            "Pure Rust CPU (Qwen4)".to_string(),
        ))
    } else {
        let _ = (use_cuda, predictor_path, plan);
        let llama = LlamaArchModel::load(&model.path).map_err(|e| e.to_string())?;
        let label = format!("Pure Rust CPU ({})", model.architecture);
        Ok((LoadedBackend::PureRustLlama { model: llama }, label))
    }
}

fn launch_turbo_server(
    model: &ModelEntry,
    plan: &AutoLaunchPlan,
    server_child: &mut ChildGuard,
    cancel_flag: &AtomicBool,
) -> Result<(), String> {
    let hw = HardwareProfile::detect();
    let exe = hw.llama_server_path.ok_or_else(|| {
        "llama-server.exe not found in C:\\tools\\llama-b13070\\, current dir, or PATH".to_string()
    })?;

    let stderr_log = std::env::temp_dir().join("moe-for-all-llama-server.log");
    let stderr_stdio = std::fs::File::create(&stderr_log)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut cmd = Command::new(&exe);
    cmd.arg("-m")
        .arg(&model.path)
        .arg("-c")
        .arg(plan.ctx_len.to_string())
        .arg("-np")
        .arg("1")
        .arg("-ngl")
        .arg(plan.n_gpu_layers.to_string())
        .arg("-fa")
        .arg("on")
        .arg("--jinja")
        .arg("-ctk")
        .arg(&plan.ctk)
        .arg("-ctv")
        .arg(&plan.ctv)
        .arg("-t")
        .arg(plan.threads.to_string())
        .arg("--host")
        .arg(LLAMA_SERVER_HOST)
        .arg("--port")
        .arg(LLAMA_SERVER_PORT.to_string())
        .stdout(Stdio::null())
        .stderr(stderr_stdio);

    if plan.n_cpu_moe > 0 {
        cmd.arg("--n-cpu-moe").arg(plan.n_cpu_moe.to_string());
    }
    for ot in &plan.override_tensors {
        cmd.arg("-ot").arg(ot);
    }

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

fn stream_turbo_chat(
    model_name: &str,
    messages: &[ChatMessage],
    max_tokens: usize,
    temperature: f32,
    cancel_flag: &AtomicBool,
    event_tx: &Sender<AppEvent>,
    ctx: &egui::Context,
) -> Result<(usize, f64), String> {
    let url = format!(
        "http://{}:{}/v1/chat/completions",
        LLAMA_SERVER_HOST, LLAMA_SERVER_PORT
    );
    let body = serde_json::json!({
        "model": model_name,
        "messages": messages,
        "stream": true,
        "temperature": temperature,
        "max_tokens": max_tokens,
    });

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(60))
        .build();

    let payload = serde_json::to_string(&body)
        .map_err(|e| format!("failed to serialize chat request: {}", e))?;
    let resp = agent
        .post(&url)
        .set("Content-Type", "application/json")
        .send_string(&payload)
        .map_err(|e| format!("llama-server chat request failed: {}", e))?;

    let mut reader = BufReader::new(resp.into_reader());
    let mut line = String::new();
    let mut tokens = 0usize;
    let mut first_token_at: Option<Instant> = None;
    let mut reported_timings: Option<(usize, f64)> = None;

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
        if let Some(delta) = parse_sse_delta(&line) {
            if first_token_at.is_none() {
                first_token_at = Some(Instant::now());
            }
            tokens += 1;
            emit(event_tx, ctx, AppEvent::TokenDelta(delta));
        }
    }

    if let Some((pred_n, pred_tps)) = reported_timings {
        return Ok((pred_n.max(tokens), pred_tps));
    }
    let decode_secs = first_token_at
        .map(|t| t.elapsed().as_secs_f64())
        .unwrap_or(0.0)
        .max(1e-6);
    let decode_tokens = tokens.saturating_sub(1).max(if tokens > 0 { 1 } else { 0 });
    Ok((tokens, decode_tokens as f64 / decode_secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sse_delta_handles_content_done_and_noise() {
        let valid = r#"data: {"id":"1","choices":[{"index":0,"delta":{"content":"Hello"}}]}"#;
        assert_eq!(parse_sse_delta(valid), Some("Hello".to_string()));

        let role_only = r#"data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#;
        assert_eq!(parse_sse_delta(role_only), None);

        assert_eq!(parse_sse_delta("data: [DONE]"), None);
        assert_eq!(parse_sse_delta(": keep-alive"), None);
        assert_eq!(parse_sse_delta(""), None);
        assert_eq!(parse_sse_delta("data: {broken json"), None);
    }

    #[test]
    fn parse_sse_timings_extracts_predicted_per_second() {
        let chunk = r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"timings":{"predicted_n":14,"predicted_per_second":21.84}}"#;
        assert_eq!(parse_sse_timings(chunk), Some((14, 21.84)));
        assert_eq!(parse_sse_timings("data: [DONE]"), None);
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
}
