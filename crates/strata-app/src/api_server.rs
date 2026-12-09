//! Pure-Rust local HTTP/1.1 OpenAI + Ollama compatible API server
//! (`127.0.0.1:11435` by default, zero extra crates).

use crate::backend::{parse_sse_delta, ChatMessage};
use qwen4_engine::registry::ModelEntry;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const TURBO_BACKEND_PORT: u16 = 18080;
const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

/// Live model state visible to incoming API requests.
#[derive(Debug, Clone, Default)]
pub struct ApiSharedState {
    pub models: Vec<ModelEntry>,
    pub active_model: Option<String>,
    pub active_backend: String,
    pub turbo_ready: bool,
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
        let thread_running = Arc::clone(&running);
        let thread_shared = Arc::clone(&shared);

        let join = thread::spawn(move || {
            while thread_running.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _addr)) => {
                        let s = Arc::clone(&thread_shared);
                        thread::spawn(move || {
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

fn handle_connection(mut stream: TcpStream, shared: &Arc<RwLock<ApiSharedState>>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

    let Ok(read_clone) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(read_clone);

    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or(raw_path);

    let mut content_length = 0usize;
    let mut anthropic_version: Option<String> = None;
    let mut header_line = String::new();
    loop {
        header_line.clear();
        let n = reader.read_line(&mut header_line).unwrap_or(0);
        if n == 0 || header_line == "\r\n" || header_line == "\n" {
            break;
        }
        if let Some((k, v)) = header_line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            } else if k.trim().eq_ignore_ascii_case("anthropic-version") {
                anthropic_version = Some(v.trim().to_string());
            }
        }
    }

    let mut body = vec![0u8; content_length.min(16 * 1024 * 1024)];
    if !body.is_empty() && reader.read_exact(&mut body).is_err() {
        write_json_response(&mut stream, 400, &json!({"error": "incomplete request body"}));
        return;
    }

    if method == "OPTIONS" {
        let hdr = build_options_response();
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.flush();
        return;
    }

    match (method, path) {
        ("GET", "/health") => {
            write_json_response(
                &mut stream,
                200,
                &json!({"status": "ok", "app": "moe-for-all"}),
            );
        }
        ("GET", "/v1/models") => {
            let guard = shared.read().expect("API state lock poisoned");
            let val = build_openai_models_json(&guard.models);
            write_json_response(&mut stream, 200, &val);
        }
        ("GET", "/api/tags") => {
            let guard = shared.read().expect("API state lock poisoned");
            let val = build_ollama_tags_json(&guard.models);
            write_json_response(&mut stream, 200, &val);
        }
        ("POST", "/v1/chat/completions") => {
            proxy_upstream_post(&mut stream, &body, shared, "/v1/chat/completions", None);
        }
        ("POST", "/v1/completions") => {
            proxy_upstream_post(&mut stream, &body, shared, "/v1/completions", None);
        }
        ("POST", "/v1/messages") => {
            proxy_upstream_post(
                &mut stream,
                &body,
                shared,
                "/v1/messages",
                anthropic_version.as_deref(),
            );
        }
        ("POST", "/api/chat") | ("POST", "/api/generate") => {
            handle_ollama_endpoint(&mut stream, &body, shared);
        }
        _ => {
            write_json_response(
                &mut stream,
                404,
                &json!({"error": {"message": format!("unknown route {} {}", method, path)}}),
            );
        }
    }
}

/// Build an HTTP/1.1 `204 No Content` CORS preflight response.
pub fn build_options_response() -> String {
    format!(
        "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: close\r\n\r\n",
        CORS_HEADERS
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

fn proxy_upstream_post(
    client: &mut TcpStream,
    body: &[u8],
    shared: &Arc<RwLock<ApiSharedState>>,
    upstream_path: &str,
    anthropic_version: Option<&str>,
) {
    if let Err((code, err_val)) = check_turbo_ready(shared) {
        write_json_response(client, code, &err_val);
        return;
    }

    let Ok(req_json) = serde_json::from_slice::<Value>(body) else {
        write_json_response(client, 400, &json!({"error": {"message": "invalid JSON"}}));
        return;
    };
    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let url = format!("http://127.0.0.1:{}{}", TURBO_BACKEND_PORT, upstream_path);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(120))
        .build();
    let payload = serde_json::to_string(&req_json).unwrap_or_default();
    let mut req = agent.post(&url).set("Content-Type", "application/json");
    if let Some(ver) = anthropic_version {
        req = req.set("anthropic-version", ver);
    }
    let resp = match req.send_string(&payload) {
        Ok(r) => r,
        Err(e) => {
            write_json_response(
                client,
                502,
                &json!({"error": {"message": format!("upstream error: {}", e)}}),
            );
            return;
        }
    };

    if is_stream {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n",
            CORS_HEADERS
        );
        if client.write_all(hdr.as_bytes()).is_err() {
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
        write_raw_json(client, 200, &text);
    }
}

fn handle_ollama_endpoint(
    client: &mut TcpStream,
    body: &[u8],
    shared: &Arc<RwLock<ApiSharedState>>,
) {
    let active_model = match check_turbo_ready(shared) {
        Ok(m) => m,
        Err((code, err_val)) => {
            write_json_response(client, code, &err_val);
            return;
        }
    };
    let Ok(req_json) = serde_json::from_slice::<Value>(body) else {
        write_json_response(client, 400, &json!({"error": "invalid JSON"}));
        return;
    };
    let (openai_req, model_name, is_stream, is_chat) =
        match translate_ollama_chat_request(&req_json, &active_model) {
            Ok(v) => v,
            Err(e) => {
                write_json_response(client, 400, &json!({"error": e}));
                return;
            }
        };

    let url = format!("http://127.0.0.1:{}/v1/chat/completions", TURBO_BACKEND_PORT);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(120))
        .build();
    let payload = serde_json::to_string(&openai_req).unwrap_or_default();
    let resp = match agent
        .post(&url)
        .set("Content-Type", "application/json")
        .send_string(&payload)
    {
        Ok(r) => r,
        Err(e) => {
            write_json_response(
                client,
                502,
                &json!({"error": format!("upstream error: {}", e)}),
            );
            return;
        }
    };

    if is_stream {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n",
            CORS_HEADERS
        );
        if client.write_all(hdr.as_bytes()).is_err() {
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
        write_json_response(client, 200, &reply);
    }
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn write_json_response(stream: &mut TcpStream, code: u16, val: &Value) {
    let body = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
    write_raw_json(stream, code, &body);
}

fn write_raw_json(stream: &mut TcpStream, code: u16, json_body: &str) {
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        code,
        status_reason(code),
        CORS_HEADERS,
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
        let opt = build_options_response();
        assert!(opt.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(opt.contains("Access-Control-Allow-Origin: *\r\n"));
        assert!(opt.contains("Access-Control-Allow-Headers: *\r\n"));
        assert!(opt.contains("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"));

        // Find a free ephemeral port cleanly
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let shared = Arc::new(RwLock::new(ApiSharedState::default()));
        let mut srv = ApiServerHandle::start(port, shared).unwrap();

        let send_raw = |req: &str| -> String {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        };

        let r_opt = send_raw("OPTIONS /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r_opt.starts_with("HTTP/1.1 204 No Content"));
        assert!(r_opt.contains("Access-Control-Allow-Origin: *"));
        assert!(r_opt.contains("Access-Control-Allow-Headers: *"));
        assert!(r_opt.contains("Access-Control-Allow-Methods: GET, POST, OPTIONS"));

        // POST /v1/messages and POST /v1/completions route to proxy_upstream_post (503 when no model loaded, NOT 404)
        let r_msg = send_raw(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nanthropic-version: 2023-06-01\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(r_msg.starts_with("HTTP/1.1 503 Service Unavailable"));
        assert!(r_msg.contains("Access-Control-Allow-Headers: *"));

        let r_comp = send_raw(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        );
        assert!(r_comp.starts_with("HTTP/1.1 503 Service Unavailable"));
        assert!(r_comp.contains("No model loaded"));

        srv.stop();
    }
}
