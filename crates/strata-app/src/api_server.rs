//! Pure-Rust local HTTP/1.1 OpenAI + Ollama compatible API server
//! (`127.0.0.1:11435` by default, zero extra crates).

use crate::backend::{parse_sse_delta, ChatMessage};
use qwen4_engine::registry::ModelEntry;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const TURBO_BACKEND_PORT: u16 = 18080;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADERS: usize = 64;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_CONCURRENT_CONNECTIONS: usize = 32;

/// Generate a per-session default bearer token using OS-seeded `RandomState`.
pub fn generate_api_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let s1 = RandomState::new().build_hasher().finish();
    let s2 = RandomState::new().build_hasher().finish();
    format!("moe-{:016x}{:016x}", s1, s2)
}

/// Return true only for `http://localhost`, `http://localhost:<port>`,
/// `http://127.0.0.1`, or `http://127.0.0.1:<port>`.
pub fn is_allowed_localhost_origin(origin: &str) -> bool {
    if origin.contains(['\r', '\n', ' ', '\t', '\0']) {
        return false;
    }
    let lower = origin.to_ascii_lowercase();
    let rest = if let Some(r) = lower.strip_prefix("http://localhost") {
        r
    } else if let Some(r) = lower.strip_prefix("http://127.0.0.1") {
        r
    } else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    if let Some(port_str) = rest.strip_prefix(':') {
        !port_str.is_empty()
            && port_str.bytes().all(|b| b.is_ascii_digit())
            && port_str.parse::<u16>().is_ok_and(|p| p > 0)
    } else {
        false
    }
}

/// Build localhost-only CORS headers (echoes validated localhost `Origin`, never `*`).
pub fn cors_headers_for_origin(origin: Option<&str>) -> String {
    match origin.filter(|o| is_allowed_localhost_origin(o)) {
        Some(allowed) => format!(
            "Access-Control-Allow-Origin: {}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
            allowed
        ),
        None => "Vary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n".to_string(),
    }
}

struct ActiveConnGuard(Arc<AtomicUsize>);

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_conn_slot(counter: &Arc<AtomicUsize>) -> Option<ActiveConnGuard> {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        if cur >= MAX_CONCURRENT_CONNECTIONS {
            return None;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(ActiveConnGuard(Arc::clone(counter))),
            Err(actual) => cur = actual,
        }
    }
}

/// Live model state visible to incoming API requests.
#[derive(Debug, Clone, Default)]
pub struct ApiSharedState {
    pub models: Vec<ModelEntry>,
    pub active_model: Option<String>,
    pub active_backend: String,
    pub turbo_ready: bool,
    pub auth_token: Option<String>,
}

/// Handle managing the background HTTP/1.1 listener thread.
pub struct ApiServerHandle {
    running: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl ApiServerHandle {
    pub fn start(port: u16, shared: Arc<RwLock<ApiSharedState>>) -> Result<Self, String> {
        let addr = format!("127.0.0.1:{}", port);
        let listener = TcpListener::bind(&addr)
            .map_err(|e| format!("failed to bind API server on {}: {}", addr, e))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure API listener: {}", e))?;

        let running = Arc::new(AtomicBool::new(true));
        let active_conns = Arc::new(AtomicUsize::new(0));
        let thread_running = Arc::clone(&running);
        let thread_shared = Arc::clone(&shared);

        let join = thread::spawn(move || {
            while thread_running.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _addr)) => {
                        let Some(guard) = try_acquire_conn_slot(&active_conns) else {
                            write_json_response(
                                &mut stream,
                                503,
                                &json!({"error": {"message": "too many concurrent API connections"}}),
                                None,
                            );
                            continue;
                        };
                        let s = Arc::clone(&thread_shared);
                        thread::spawn(move || {
                            let _conn_guard = guard;
                            handle_connection(stream, &s);
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(50));
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(50));
                    }
                }
            }
        });

        Ok(Self {
            running,
            join: Some(join),
        })
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ApiServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Build an OpenAI `GET /v1/models` JSON response from the scanned model list.
pub fn build_openai_models_json(models: &[ModelEntry]) -> Value {
    let now = unix_now_secs();
    let data: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.name,
                "object": "model",
                "created": now,
                "owned_by": "moe-for-all",
                "architecture": m.architecture,
                "size_bytes": m.total_bytes,
            })
        })
        .collect();
    json!({
        "object": "list",
        "data": data,
    })
}

/// Build an Ollama `GET /api/tags` JSON response from the scanned model list.
pub fn build_ollama_tags_json(models: &[ModelEntry]) -> Value {
    let items: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "name": m.name,
                "model": m.name,
                "size": m.total_bytes,
                "details": {
                    "format": "gguf",
                    "family": m.architecture,
                    "parameter_size": if m.expert_count > 0 { "MoE" } else { "Dense" },
                }
            })
        })
        .collect();
    json!({ "models": items })
}

/// Translate an Ollama `/api/chat` or `/api/generate` JSON payload into an
/// OpenAI `/v1/chat/completions` JSON payload plus `(model_name, stream, is_chat)`.
pub fn translate_ollama_chat_request(
    req: &Value,
    default_model: &str,
) -> Result<(Value, String, bool, bool), String> {
    let model = req
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();

    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let options = req.get("options");
    let temperature = options
        .and_then(|o| o.get("temperature"))
        .and_then(|v| v.as_f64())
        .or_else(|| req.get("temperature").and_then(|v| v.as_f64()));
    let max_tokens = options
        .and_then(|o| o.get("num_predict"))
        .and_then(|v| v.as_u64())
        .or_else(|| req.get("max_tokens").and_then(|v| v.as_u64()));

    let (messages, is_chat): (Vec<ChatMessage>, bool) =
        if let Some(arr) = req.get("messages").and_then(|v| v.as_array()) {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let role = item
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content = item
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                out.push(ChatMessage { role, content });
            }
            (out, true)
        } else if let Some(prompt) = req.get("prompt").and_then(|v| v.as_str()) {
            let mut out = Vec::new();
            if let Some(sys) = req.get("system").and_then(|v| v.as_str()) {
                if !sys.is_empty() {
                    out.push(ChatMessage {
                        role: "system".to_string(),
                        content: sys.to_string(),
                    });
                }
            }
            out.push(ChatMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            });
            (out, false)
        } else {
            return Err("missing 'messages' or 'prompt' in Ollama request".to_string());
        };

    let mut openai = json!({
        "model": model,
        "messages": messages,
        "stream": stream,
    });
    if let Some(obj) = openai.as_object_mut() {
        if let Some(t) = temperature {
            obj.insert("temperature".to_string(), json!(t));
        }
        if let Some(mt) = max_tokens {
            obj.insert("max_tokens".to_string(), json!(mt));
        }
    }

    Ok((openai, model, stream, is_chat))
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    remaining_budget: &mut usize,
) -> Result<usize, u16> {
    buf.clear();
    loop {
        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(_) => return Err(400),
        };
        if available.is_empty() {
            return Ok(buf.len());
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if take > *remaining_budget {
                return Err(431);
            }
            buf.extend_from_slice(&available[..take]);
            *remaining_budget -= take;
            reader.consume(take);
            return Ok(buf.len());
        } else {
            let take = available.len();
            if take > *remaining_budget {
                return Err(431);
            }
            buf.extend_from_slice(available);
            *remaining_budget -= take;
            reader.consume(take);
        }
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_bearer(val: &str) -> Option<&str> {
    let trimmed = val.trim();
    if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
        let tok = trimmed[7..].trim();
        (!tok.is_empty()).then_some(tok)
    } else {
        None
    }
}

fn handle_connection(mut stream: TcpStream, shared: &Arc<RwLock<ApiSharedState>>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));

    let Ok(read_clone) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(read_clone);
    let mut header_budget = MAX_HEADER_BYTES;
    let mut line_buf = Vec::with_capacity(256);

    match read_bounded_line(&mut reader, &mut line_buf, &mut header_budget) {
        Ok(0) => return,
        Ok(_) => {}
        Err(code) => {
            write_json_response(
                &mut stream,
                code,
                &json!({"error": {"message": "request line too large or invalid"}}),
                None,
            );
            return;
        }
    }
    let request_line = String::from_utf8_lossy(&line_buf);
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or(raw_path).to_string();

    let mut content_length = 0usize;
    let mut anthropic_version: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut bearer_token: Option<String> = None;
    let mut x_api_key: Option<String> = None;
    let mut header_count = 0usize;

    loop {
        match read_bounded_line(&mut reader, &mut line_buf, &mut header_budget) {
            Ok(0) => break,
            Ok(_) => {}
            Err(code) => {
                write_json_response(
                    &mut stream,
                    code,
                    &json!({"error": {"message": "request headers exceed 64 KiB limit"}}),
                    origin.as_deref(),
                );
                return;
            }
        }
        if line_buf == b"\r\n" || line_buf == b"\n" {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADERS {
            write_json_response(
                &mut stream,
                431,
                &json!({"error": {"message": "too many request headers (max 64)"}}),
                origin.as_deref(),
            );
            return;
        }
        let header_line = String::from_utf8_lossy(&line_buf);
        if let Some((k, v)) = header_line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                match val.parse::<usize>() {
                    Ok(n) if n <= MAX_BODY_BYTES => content_length = n,
                    _ => {
                        write_json_response(
                            &mut stream,
                            413,
                            &json!({"error": {"message": "invalid or oversized Content-Length"}}),
                            origin.as_deref(),
                        );
                        return;
                    }
                }
            } else if key.eq_ignore_ascii_case("anthropic-version") {
                anthropic_version = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("origin") {
                origin = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("authorization") {
                bearer_token = extract_bearer(val).map(str::to_string);
            } else if key.eq_ignore_ascii_case("x-api-key") && !val.is_empty() {
                x_api_key = Some(val.to_string());
            }
        }
    }

    if method == "OPTIONS" {
        let hdr = build_options_response(origin.as_deref());
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.flush();
        return;
    }

    let mut body = vec![0u8; content_length];
    if !body.is_empty() && reader.read_exact(&mut body).is_err() {
        write_json_response(
            &mut stream,
            400,
            &json!({"error": "incomplete request body"}),
            origin.as_deref(),
        );
        return;
    }

    if method == "GET" && path == "/health" {
        write_json_response(
            &mut stream,
            200,
            &json!({"status": "ok", "app": "moe-for-all"}),
            origin.as_deref(),
        );
        return;
    }

    let expected_token = {
        let guard = shared.read().expect("API state lock poisoned");
        guard
            .auth_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    if let Some(ref expected) = expected_token {
        let provided = bearer_token
            .as_deref()
            .or(x_api_key.as_deref())
            .unwrap_or("");
        if !constant_time_eq(provided.as_bytes(), expected.as_bytes()) {
            write_json_response(
                &mut stream,
                401,
                &json!({"error": {"message": "unauthorized: invalid or missing bearer token"}}),
                origin.as_deref(),
            );
            return;
        }
    }

    match (method.as_str(), path.as_str()) {
        ("GET", "/v1/models") => {
            let guard = shared.read().expect("API state lock poisoned");
            let val = build_openai_models_json(&guard.models);
            write_json_response(&mut stream, 200, &val, origin.as_deref());
        }
        ("GET", "/api/tags") => {
            let guard = shared.read().expect("API state lock poisoned");
            let val = build_ollama_tags_json(&guard.models);
            write_json_response(&mut stream, 200, &val, origin.as_deref());
        }
        ("POST", "/v1/chat/completions") => {
            proxy_upstream_post(
                &mut stream,
                &body,
                shared,
                "/v1/chat/completions",
                None,
                origin.as_deref(),
            );
        }
        ("POST", "/v1/completions") => {
            proxy_upstream_post(
                &mut stream,
                &body,
                shared,
                "/v1/completions",
                None,
                origin.as_deref(),
            );
        }
        ("POST", "/v1/messages") => {
            proxy_upstream_post(
                &mut stream,
                &body,
                shared,
                "/v1/messages",
                anthropic_version.as_deref(),
                origin.as_deref(),
            );
        }
        ("POST", "/api/chat") | ("POST", "/api/generate") => {
            handle_ollama_endpoint(&mut stream, &body, shared, origin.as_deref());
        }
        _ => {
            write_json_response(
                &mut stream,
                404,
                &json!({"error": {"message": format!("unknown route {} {}", method, path)}}),
                origin.as_deref(),
            );
        }
    }
}

/// Build an HTTP/1.1 `204 No Content` CORS preflight response.
pub fn build_options_response(origin: Option<&str>) -> String {
    format!(
        "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: close\r\n\r\n",
        cors_headers_for_origin(origin)
    )
}

fn check_turbo_ready(shared: &Arc<RwLock<ApiSharedState>>) -> Result<String, (u16, Value)> {
    let guard = shared.read().expect("API state lock poisoned");
    if guard.active_model.is_none() {
        return Err((
            503,
            json!({"error": {"message": "No model loaded in MOE FOR ALL."}}),
        ));
    }
    if !guard.turbo_ready {
        return Err((
            503,
            json!({
                "error": {
                    "message": format!(
                        "Active backend '{}' is in-process; load with Turbo (llama.cpp) or Auto backend to serve HTTP API traffic.",
                        guard.active_backend
                    )
                }
            }),
        ));
    }
    Ok(guard
        .active_model
        .clone()
        .unwrap_or_else(|| "default".to_string()))
}

fn build_upstream_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_write(Duration::from_secs(60))
        .timeout_read(Duration::from_secs(300))
        .build()
}

fn write_upstream_error(
    client: &mut TcpStream,
    url: &str,
    err: ureq::Error,
    origin: Option<&str>,
) {
    match err {
        ureq::Error::Status(code, resp) => {
            let status = if code >= 400 { code } else { 502 };
            let body = resp.into_string().unwrap_or_default();
            let trimmed = body.trim();
            if !trimmed.is_empty() && serde_json::from_str::<Value>(trimmed).is_ok() {
                write_raw_json(client, status, trimmed, origin);
            } else {
                let msg = if trimmed.is_empty() {
                    format!("upstream {} returned HTTP {}", url, code)
                } else {
                    trimmed.to_string()
                };
                write_json_response(
                    client,
                    status,
                    &json!({"error": {"message": msg}}),
                    origin,
                );
            }
        }
        ureq::Error::Transport(transport) => {
            write_json_response(
                client,
                502,
                &json!({"error": {"message": format!("upstream error ({}): {}", url, transport)}}),
                origin,
            );
        }
    }
}

fn proxy_upstream_post(
    client: &mut TcpStream,
    body: &[u8],
    shared: &Arc<RwLock<ApiSharedState>>,
    upstream_path: &str,
    anthropic_version: Option<&str>,
    origin: Option<&str>,
) {
    let base_url = format!("http://127.0.0.1:{}", TURBO_BACKEND_PORT);
    proxy_upstream_post_to(
        client,
        body,
        shared,
        &base_url,
        upstream_path,
        anthropic_version,
        origin,
    );
}

fn proxy_upstream_post_to(
    client: &mut TcpStream,
    body: &[u8],
    shared: &Arc<RwLock<ApiSharedState>>,
    upstream_base_url: &str,
    upstream_path: &str,
    anthropic_version: Option<&str>,
    origin: Option<&str>,
) {
    if let Err((code, err_val)) = check_turbo_ready(shared) {
        write_json_response(client, code, &err_val, origin);
        return;
    }

    let Ok(req_json) = serde_json::from_slice::<Value>(body) else {
        write_json_response(
            client,
            400,
            &json!({"error": {"message": "invalid JSON"}}),
            origin,
        );
        return;
    };
    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let url = format!("{}{}", upstream_base_url, upstream_path);
    let agent = build_upstream_agent();
    let payload = serde_json::to_string(&req_json).unwrap_or_default();
    let mut req = agent.post(&url).set("Content-Type", "application/json");
    if let Some(ver) = anthropic_version {
        req = req.set("anthropic-version", ver);
    }
    let resp = match req.send_string(&payload) {
        Ok(r) => r,
        Err(e) => {
            write_upstream_error(client, &url, e, origin);
            return;
        }
    };

    if is_stream {
        let _ = client.set_nodelay(true);
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n",
            cors_headers_for_origin(origin)
        );
        if client.write_all(hdr.as_bytes()).is_err() || client.flush().is_err() {
            return;
        }
        let mut reader = BufReader::new(resp.into_reader());
        let mut line = String::new();
        loop {
            line.clear();
            let Ok(n) = reader.read_line(&mut line) else {
                break;
            };
            if n == 0 {
                break;
            }
            if client.write_all(line.as_bytes()).is_err() || client.flush().is_err() {
                break;
            }
        }
    } else {
        let text = resp.into_string().unwrap_or_else(|_| "{}".to_string());
        write_raw_json(client, 200, &text, origin);
    }
}

fn handle_ollama_endpoint(
    client: &mut TcpStream,
    body: &[u8],
    shared: &Arc<RwLock<ApiSharedState>>,
    origin: Option<&str>,
) {
    let active_model = match check_turbo_ready(shared) {
        Ok(m) => m,
        Err((code, err_val)) => {
            write_json_response(client, code, &err_val, origin);
            return;
        }
    };
    let Ok(req_json) = serde_json::from_slice::<Value>(body) else {
        write_json_response(client, 400, &json!({"error": "invalid JSON"}), origin);
        return;
    };
    let (openai_req, model_name, is_stream, is_chat) =
        match translate_ollama_chat_request(&req_json, &active_model) {
            Ok(v) => v,
            Err(e) => {
                write_json_response(client, 400, &json!({"error": e}), origin);
                return;
            }
        };

    let url = format!("http://127.0.0.1:{}/v1/chat/completions", TURBO_BACKEND_PORT);
    let agent = build_upstream_agent();
    let payload = serde_json::to_string(&openai_req).unwrap_or_default();
    let resp = match agent
        .post(&url)
        .set("Content-Type", "application/json")
        .send_string(&payload)
    {
        Ok(r) => r,
        Err(e) => {
            write_upstream_error(client, &url, e, origin);
            return;
        }
    };

    if is_stream {
        let _ = client.set_nodelay(true);
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n",
            cors_headers_for_origin(origin)
        );
        if client.write_all(hdr.as_bytes()).is_err() || client.flush().is_err() {
            return;
        }
        let mut reader = BufReader::new(resp.into_reader());
        let mut line = String::new();
        loop {
            line.clear();
            let Ok(n) = reader.read_line(&mut line) else {
                break;
            };
            if n == 0 {
                break;
            }
            if line.trim() == "data: [DONE]" {
                break;
            }
            if let Some(delta) = parse_sse_delta(&line) {
                let chunk = if is_chat {
                    json!({
                        "model": model_name,
                        "message": { "role": "assistant", "content": delta },
                        "done": false,
                    })
                } else {
                    json!({
                        "model": model_name,
                        "response": delta,
                        "done": false,
                    })
                };
                let mut out = serde_json::to_string(&chunk).unwrap_or_default();
                out.push('\n');
                if client.write_all(out.as_bytes()).is_err() || client.flush().is_err() {
                    return;
                }
            }
        }
        let final_chunk = if is_chat {
            json!({
                "model": model_name,
                "message": { "role": "assistant", "content": "" },
                "done": true,
                "done_reason": "stop",
            })
        } else {
            json!({
                "model": model_name,
                "response": "",
                "done": true,
                "done_reason": "stop",
            })
        };
        let mut out = serde_json::to_string(&final_chunk).unwrap_or_default();
        out.push('\n');
        let _ = client.write_all(out.as_bytes());
        let _ = client.flush();
    } else {
        let text = resp.into_string().unwrap_or_else(|_| "{}".to_string());
        let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let content = parsed
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string();
        let reply = if is_chat {
            json!({
                "model": model_name,
                "message": { "role": "assistant", "content": content },
                "done": true,
                "done_reason": "stop",
            })
        } else {
            json!({
                "model": model_name,
                "response": content,
                "done": true,
                "done_reason": "stop",
            })
        };
        write_json_response(client, 200, &reply, origin);
    }
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    }
}

fn write_json_response(stream: &mut TcpStream, code: u16, val: &Value, origin: Option<&str>) {
    let body = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
    write_raw_json(stream, code, &body, origin);
}

fn write_raw_json(stream: &mut TcpStream, code: u16, json_body: &str, origin: Option<&str>) {
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        code,
        status_reason(code),
        cors_headers_for_origin(origin),
        json_body.len(),
        json_body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn sample_models() -> Vec<ModelEntry> {
        vec![
            ModelEntry {
                path: PathBuf::from("qwen4.gguf"),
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
            },
            ModelEntry {
                path: PathBuf::from("llama.gguf"),
                name: "Llama-3.1-8B".to_string(),
                architecture: "llama".to_string(),
                block_count: 32,
                mtp_layers: 0,
                expert_count: 0,
                context_length: 131072,
                has_ple: false,
                has_mtp: false,
                is_prism_ternary: false,
                total_bytes: 4_800 * 1024 * 1024,
                shard_count: 1,
            },
        ]
    }

    #[test]
    fn build_openai_models_json_lists_scanned_models() {
        let val = build_openai_models_json(&sample_models());
        assert_eq!(val["object"], "list");
        let arr = val["data"].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["id"], "Qwen4-35B-A3B");
        assert_eq!(arr[0]["owned_by"], "moe-for-all");
        assert_eq!(arr[1]["id"], "Llama-3.1-8B");
    }

    #[test]
    fn build_ollama_tags_json_formats_gguf_entries() {
        let val = build_ollama_tags_json(&sample_models());
        let models = val["models"].as_array().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0]["name"], "Qwen4-35B-A3B");
        assert_eq!(models[0]["details"]["family"], "qwen4exp");
        assert_eq!(models[0]["details"]["parameter_size"], "MoE");
        assert_eq!(models[1]["details"]["parameter_size"], "Dense");
    }

    #[test]
    fn translate_ollama_chat_request_handles_chat_and_generate() {
        let chat_req = json!({
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": false,
            "options": {"temperature": 0.3, "num_predict": 128}
        });
        let (oai, model, stream, is_chat) =
            translate_ollama_chat_request(&chat_req, "fallback").unwrap();
        assert_eq!(model, "Qwen4-35B-A3B");
        assert!(!stream);
        assert!(is_chat);
        assert_eq!(oai["messages"][0]["content"], "Hello");
        assert_eq!(oai["max_tokens"], 128);
        assert!((oai["temperature"].as_f64().unwrap() - 0.3).abs() < 1e-6);

        let gen_req = json!({
            "prompt": "Reverse a linked list",
            "system": "Be concise."
        });
        let (oai2, model2, stream2, is_chat2) =
            translate_ollama_chat_request(&gen_req, "Qwen4-35B-A3B").unwrap();
        assert_eq!(model2, "Qwen4-35B-A3B");
        assert!(stream2);
        assert!(!is_chat2);
        assert_eq!(oai2["messages"][0]["role"], "system");
        assert_eq!(oai2["messages"][1]["content"], "Reverse a linked list");
    }

    #[test]
    fn options_cors_preflight_and_agent_routes_dispatch() {
        let opt = build_options_response(Some("http://localhost:3000"));
        assert!(opt.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(opt.contains("Access-Control-Allow-Origin: http://localhost:3000\r\n"));
        assert!(!opt.contains("Access-Control-Allow-Origin: *"));
        assert!(opt.contains("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"));

        let opt_evil = build_options_response(Some("https://evil.com"));
        assert!(!opt_evil.contains("Access-Control-Allow-Origin"));
        assert!(is_allowed_localhost_origin("http://127.0.0.1:8080"));
        assert!(!is_allowed_localhost_origin("http://localhost.evil.com"));

        // Find a free ephemeral port cleanly
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let shared = Arc::new(RwLock::new(ApiSharedState {
            auth_token: Some("secret-tok".to_string()),
            ..Default::default()
        }));
        let mut srv = ApiServerHandle::start(port, shared).unwrap();

        let send_raw = |req: &str| -> String {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        };

        let r_opt = send_raw(
            "OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\nOrigin: http://127.0.0.1:5173\r\n\r\n",
        );
        assert!(r_opt.starts_with("HTTP/1.1 204 No Content"));
        assert!(r_opt.contains("Access-Control-Allow-Origin: http://127.0.0.1:5173"));
        assert!(!r_opt.contains("Access-Control-Allow-Origin: *"));

        // /health remains open; /v1/* requires bearer token when configured
        let r_health = send_raw("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r_health.starts_with("HTTP/1.1 200 OK"));

        let r_unauth = send_raw(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(r_unauth.starts_with("HTTP/1.1 401 Unauthorized"));

        // POST /v1/messages and POST /v1/completions with bearer / x-api-key route to proxy_upstream_post
        let r_msg = send_raw(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: secret-tok\r\nanthropic-version: 2023-06-01\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(r_msg.starts_with("HTTP/1.1 503 Service Unavailable"));

        let r_comp = send_raw(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-tok\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(r_comp.starts_with("HTTP/1.1 503 Service Unavailable"));
        assert!(r_comp.contains("No model loaded"));

        // > 64 headers rejected with 431
        let mut many_hdrs = String::from("GET /health HTTP/1.1\r\nHost: localhost\r\n");
        for i in 0..65 {
            many_hdrs.push_str(&format!("X-H-{}: 1\r\n", i));
        }
        many_hdrs.push_str("\r\n");
        let r_many = send_raw(&many_hdrs);
        assert!(r_many.starts_with("HTTP/1.1 431"));

        // > 64 KiB header rejected with 431
        let big_hdr = format!(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Big: {}\r\n\r\n",
            "a".repeat(70 * 1024)
        );
        let r_big = send_raw(&big_hdr);
        assert!(r_big.starts_with("HTTP/1.1 431"));

        srv.stop();
    }

    #[test]
    fn concurrent_connection_cap_enforces_32_slots() {
        let counter = Arc::new(AtomicUsize::new(0));
        let mut guards = Vec::new();
        for _ in 0..MAX_CONCURRENT_CONNECTIONS {
            guards.push(try_acquire_conn_slot(&counter).unwrap());
        }
        assert!(try_acquire_conn_slot(&counter).is_none());
        guards.pop();
        assert!(try_acquire_conn_slot(&counter).is_some());
    }

    fn connected_tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        (client, server)
    }

    fn drain_http_request(stream: &mut TcpStream) {
        let mut reader = BufReader::new(stream);
        let mut content_len = 0usize;
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        if content_len > 0 {
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body).unwrap();
        }
    }

    #[test]
    fn proxy_upstream_post_forwards_delayed_sse_and_4xx_error_bodies() {
        let mock_upstream = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream_port = mock_upstream.local_addr().unwrap().port();

        let upstream_thread = thread::spawn(move || {
            // 1. First request: simulate 200ms prompt prefill delay then stream SSE chunks
            let (mut s1, _) = mock_upstream.accept().unwrap();
            drain_http_request(&mut s1);
            thread::sleep(Duration::from_millis(200));
            s1.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
            s1.flush().unwrap();
            s1.write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n")
                .unwrap();
            s1.flush().unwrap();
            s1.write_all(b"data: [DONE]\n\n").unwrap();
            s1.flush().unwrap();
            drop(s1);

            // 2. Second request: simulate upstream 400 exceed_context_size_error JSON
            let (mut s2, _) = mock_upstream.accept().unwrap();
            drain_http_request(&mut s2);
            let err_json = r#"{"error":{"code":400,"message":"request (21161 tokens) exceeds the available context size (16384 tokens), try increasing it","type":"exceed_context_size_error"}}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err_json.len(),
                err_json
            );
            s2.write_all(resp.as_bytes()).unwrap();
            s2.flush().unwrap();
            drop(s2);
        });

        let shared = Arc::new(RwLock::new(ApiSharedState {
            active_model: Some("GLM-4.7-Flash".to_string()),
            active_backend: "Turbo llama.cpp".to_string(),
            turbo_ready: true,
            ..Default::default()
        }));
        let base_url = format!("http://127.0.0.1:{}", upstream_port);

        // Case 1: delayed SSE streaming
        let (mut cli_sse, mut srv_sse) = connected_tcp_pair();
        let sse_body = br#"{"model":"GLM-4.7-Flash","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        proxy_upstream_post_to(
            &mut srv_sse,
            sse_body,
            &shared,
            &base_url,
            "/v1/chat/completions",
            None,
            None,
        );
        drop(srv_sse);
        let mut sse_out = String::new();
        cli_sse.read_to_string(&mut sse_out).unwrap();
        assert!(sse_out.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"));
        assert!(sse_out.contains("data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}"));
        assert!(sse_out.contains("data: [DONE]"));

        // Case 2: upstream 400 error JSON forwarded verbatim with 400 status
        let (mut cli_err, mut srv_err) = connected_tcp_pair();
        let err_body = br#"{"model":"GLM-4.7-Flash","messages":[{"role":"user","content":"huge prompt"}],"stream":true}"#;
        proxy_upstream_post_to(
            &mut srv_err,
            err_body,
            &shared,
            &base_url,
            "/v1/chat/completions",
            None,
            None,
        );
        drop(srv_err);
        let mut err_out = String::new();
        cli_err.read_to_string(&mut err_out).unwrap();
        assert!(err_out.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(err_out.contains("exceed_context_size_error"));
        assert!(err_out.contains("exceeds the available context size (16384 tokens)"));

        upstream_thread.join().unwrap();
    }
}
