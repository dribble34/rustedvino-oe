//! Optional llama.cpp ("rusted.cpp") backend for NVIDIA cards.
//!
//! A model folder that holds a `.gguf` file and no `OpenVINO` IR runs in a `llama-server` child
//! process instead of an `OpenVINO` pipeline. `ModelManager` loads, unloads and budgets it like any
//! other text model; `/v1/chat/completions` and `/v1/completions` are passed through to the child
//! unchanged, so llama.cpp's own chat template and sampling apply.
//!
//! The program and its options come from `llama.json` next to the server binary, never from the
//! model folder: a downloaded model must not be able to choose what gets executed.
//!
//! ```json
//! { "server": "C:/llm/llama.cpp/llama-server.exe",
//!   "args": { "my-gguf-model": ["-c", "65536"] } }
//! ```

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, Sender};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;

use crate::handlers::chat::{ClientSampling, apply_sampling_profile, validate_sampling_params};
use crate::handlers::error::openai_error_with_param;
use crate::model_manager::ModelManager;
use crate::model_manager::engine::{ManagedEngine, ModelKind};
use crate::model_manager::sampling::{SamplingProfile, SamplingSource};
use crate::ov_cb::GenParams;
use crate::thinking_budget::{RawThinkingFields, parse_request, resolve};

/// How long a load may take before the child is given up on.
const LOAD_TIMEOUT: Duration = Duration::from_secs(600);
/// Requests admitted at once; llama-server queues what its slots cannot run yet.
const MAX_CONCURRENT: usize = 8;

/// Whether `dir` is a llama.cpp model: it has GGUF weights and no `OpenVINO` IR.
#[must_use]
pub fn is_gguf_dir(dir: &Path) -> bool {
    !dir.join("openvino_model.xml").is_file()
        && !dir.join("openvino_language_model.xml").is_file()
        && model_file(dir).is_some()
}

/// The GGUF to hand to `llama-server`: the first by name (part 1 of a split model), ignoring the
/// vision projector and draft files that sit beside it.
fn model_file(dir: &Path) -> Option<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            p.extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
                && !name.starts_with("mmproj")
                && !name.starts_with("mtp-")
        })
        .collect();
    files.sort();
    files.into_iter().next()
}

/// The contents of `llama.json`.
#[derive(Debug, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    server: Option<PathBuf>,
    #[serde(default)]
    args: std::collections::HashMap<String, Vec<String>>,
}

fn settings(install_dir: &Path) -> anyhow::Result<Settings> {
    let path = install_dir.join("llama.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|e| anyhow::anyhow!("cannot parse {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Settings::default()),
        Err(e) => Err(anyhow::anyhow!("cannot read {}: {e}", path.display())),
    }
}

#[derive(Debug)]
struct Shared {
    port: u16,
    key: String,
    active: AtomicUsize,
    /// The `reasoning_effort` words the model's template renders (empty: unknown, send as is).
    efforts: Vec<String>,
    exited: Arc<AtomicBool>,
    stop: Sender<()>,
}

/// A running `llama-server`. The process is stopped when the last clone is dropped.
#[derive(Clone, Debug)]
pub struct LlamaHandle(Arc<Shared>);

impl LlamaHandle {
    /// Stop the child now, ending any request in flight.
    pub fn request_shutdown(&self) {
        let _ = self.0.stop.send(());
    }

    /// Whether the child process is still running.
    #[must_use]
    pub fn alive(&self) -> bool {
        !self.0.exited.load(Ordering::Acquire)
    }
}

impl ManagedEngine for LlamaHandle {
    fn kind(&self) -> ModelKind {
        ModelKind::TextGen
    }
    fn active(&self) -> usize {
        self.0.active.load(Ordering::Acquire)
    }
    fn max_concurrency(&self) -> usize {
        MAX_CONCURRENT
    }
}

/// Counts one request for as long as it lives (held by the response body).
struct InFlight(LlamaHandle);

impl InFlight {
    fn start(handle: LlamaHandle) -> Option<Self> {
        handle
            .0
            .active
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < MAX_CONCURRENT).then_some(n + 1)
            })
            .ok()?;
        Some(Self(handle))
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.0.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Start `llama-server` for the model in `model_dir` and wait until it answers.
///
/// # Errors
/// The device is not NVIDIA, the program is not found, or the child exits or stays unready.
pub fn load(
    model_dir: &Path,
    model_id: &str,
    device: &str,
) -> anyhow::Result<(LlamaHandle, std::thread::JoinHandle<()>)> {
    anyhow::ensure!(
        device.contains("NVIDIA"),
        "model '{model_id}' is a GGUF model, which runs through llama.cpp on NVIDIA cards only; \
         its device is '{device}' (set \"device\": \"NVIDIA\")"
    );
    let model = model_file(model_dir)
        .ok_or_else(|| anyhow::anyhow!("no .gguf file in {}", model_dir.display()))?;
    let install_dir = std::env::current_exe()?
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let mut cfg = settings(&install_dir)?;
    let program = cfg.server.take().unwrap_or_else(|| {
        install_dir
            .join("llama.cpp")
            .join(format!("llama-server{}", std::env::consts::EXE_SUFFIX))
    });
    anyhow::ensure!(
        program.is_file(),
        "llama-server not found at {}; set \"server\" in llama.json next to rustedvino",
        program.display()
    );

    let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?
        .local_addr()?
        .port();
    let key = uuid::Uuid::new_v4().to_string();
    let mut command = Command::new(&program);
    command
        .arg("-m")
        .arg(&model)
        .args(["--alias", model_id])
        .args(["--parallel", "1", "--jinja", "--no-ui"])
        .args(cfg.args.get(model_id).map_or(&[][..], Vec::as_slice))
        // Last, so a model's options cannot move the server off the private port.
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .env("LLAMA_API_KEY", &key)
        .stdin(Stdio::null());
    let mut child = command
        .spawn()
        .map_err(|e| anyhow::anyhow!("cannot start {}: {e}", program.display()))?;
    let job = job::tie_to_this_process(&child);

    if let Err(e) = wait_until_ready(&mut child, port) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }

    let efforts = effort_levels(port, &key);
    let exited = Arc::new(AtomicBool::new(false));
    let (stop, stopped) = std::sync::mpsc::channel::<()>();
    let thread_exited = Arc::clone(&exited);
    let id = model_id.to_owned();
    let thread = std::thread::Builder::new()
        .name(format!("llama-{model_id}"))
        .spawn(move || {
            let _job = job;
            loop {
                match stopped.recv_timeout(Duration::from_millis(500)) {
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                    Err(RecvTimeoutError::Timeout) => {
                        if !thread_exited.load(Ordering::Acquire)
                            && let Ok(Some(status)) = child.try_wait()
                        {
                            thread_exited.store(true, Ordering::Release);
                            tracing::error!(model_id = %id, %status, "llama-server exited");
                        }
                    }
                }
            }
            thread_exited.store(true, Ordering::Release);
            let _ = child.kill();
            let _ = child.wait();
        })?;

    let handle = LlamaHandle(Arc::new(Shared {
        port,
        key,
        active: AtomicUsize::new(0),
        efforts,
        exited,
        stop,
    }));
    Ok((handle, thread))
}

fn wait_until_ready(child: &mut Child, port: u16) -> anyhow::Result<()> {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let started = Instant::now();
    while started.elapsed() < LOAD_TIMEOUT {
        if let Some(status) = child.try_wait()? {
            anyhow::bail!("llama-server exited while loading ({status}); see the server log");
        }
        if healthy(address) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    anyhow::bail!(
        "llama-server was not ready after {} s",
        LOAD_TIMEOUT.as_secs()
    )
}

fn healthy(address: SocketAddr) -> bool {
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_secs(1)) else {
        return false;
    };
    let mut head = [0_u8; 12];
    stream.set_read_timeout(Some(Duration::from_secs(5))).is_ok()
        && stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .is_ok()
        && stream.read_exact(&mut head).is_ok()
        && head == *b"HTTP/1.1 200"
}

/// The template's effort levels, from the child's `/props`. Empty when they cannot be read.
fn effort_levels(port: u16, key: &str) -> Vec<String> {
    let read = || -> Option<Vec<String>> {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(1)).ok()?;
        stream.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
        write!(
            stream,
            "GET /props HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\n\
             Connection: close\r\n\r\n"
        )
        .ok()?;
        let mut reply = String::new();
        stream.read_to_string(&mut reply).ok()?;
        let body = reply.split_once("\r\n\r\n")?.1;
        let props: serde_json::Value = serde_json::from_str(body).ok()?;
        serde_json::from_value(props["chat_template_caps"]["reasoning_effort_levels"].clone()).ok()
    };
    read().unwrap_or_default()
}

/// `wanted` if the template has it, else the next level up that it has, else its highest.
fn nearest_effort<'a>(wanted: &'a str, supported: &'a [String]) -> &'a str {
    const ORDER: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];
    let has = |level: &str| supported.iter().any(|s| s == level);
    if supported.is_empty() || has(wanted) {
        return wanted;
    }
    let from = ORDER.iter().position(|l| *l == wanted).unwrap_or(0);
    ORDER[from..]
        .iter()
        .chain(ORDER[..from].iter().rev())
        .copied()
        .find(|l| has(l))
        .unwrap_or(wanted)
}

/// What `ModelManager` knows about one loaded llama.cpp model, read per request so `rv patch`
/// applies to the next one.
pub(crate) struct LlamaModel {
    pub handle: LlamaHandle,
    pub sampling: SamplingProfile,
    pub thinking_budget: Option<u32>,
}

/// The sampling and thinking fields of a request body; every other field passes through.
#[derive(serde::Deserialize)]
struct Controls {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    tools: Option<Vec<serde_json::Value>>,
    tool_choice: Option<serde_json::Value>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<serde_json::Value>,
    thinking_budget_tokens: Option<serde_json::Value>,
    thinking_token_budget: Option<serde_json::Value>,
    chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
}

fn bad_request(message: String, code: &'static str, param: Option<&'static str>) -> Response {
    openai_error_with_param(
        StatusCode::BAD_REQUEST,
        message,
        "invalid_request_error",
        Some(code),
        param,
    )
}

/// Apply `RustedVINO`'s sampling rules (request, then the model's settings) and, for chat, its
/// thinking controls to a request body, in the names llama.cpp reads.
///
/// Two differences from the `OpenVINO` engines: the server's 1.1 repetition-penalty default is not
/// added (llama.cpp's own options decide), and a spent thinking budget ends the thinking and lets
/// the model answer instead of ending the reply.
#[allow(clippy::result_large_err)] // a ready-built HTTP error, as in the handlers
fn translate(
    body: &[u8],
    chat: bool,
    model: &LlamaModel,
    efforts: &[String],
) -> Result<Bytes, Response> {
    let unreadable = |e: serde_json::Error| {
        bad_request(format!("invalid request body: {e}"), "invalid_request", None)
    };
    let mut fields: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(body).map_err(unreadable)?;
    let c: Controls =
        serde_json::from_value(serde_json::Value::Object(fields.clone())).map_err(unreadable)?;
    if let Some(refusal) = validate_sampling_params(
        c.temperature,
        c.top_p,
        c.presence_penalty,
        c.frequency_penalty,
        None,
    ) {
        return Err(refusal);
    }

    let tools_active = chat
        && c.tools.as_ref().is_some_and(|t| !t.is_empty())
        && c.tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    let mut params = GenParams::default();
    apply_sampling_profile(
        &mut params,
        ClientSampling {
            temperature: c.temperature,
            top_p: c.top_p,
            top_k: c.top_k,
            repetition_penalty: c.repetition_penalty,
            presence_penalty: c.presence_penalty,
            frequency_penalty: c.frequency_penalty,
        },
        tools_active,
        &model.sampling,
        false,
        "llama.cpp",
    );
    let mut set = |name: &str, value: Option<serde_json::Value>| {
        if let Some(value) = value {
            fields.insert(name.to_owned(), value);
        }
    };
    set("temperature", params.temperature.map(Into::into));
    set("top_p", params.top_p.map(Into::into));
    set("top_k", params.top_k.map(Into::into));
    set("presence_penalty", params.presence_penalty.map(Into::into));
    set("frequency_penalty", params.frequency_penalty.map(Into::into));
    let stated = model.sampling.repetition_penalty_src != SamplingSource::ServerDefault;
    set(
        "repeat_penalty",
        c.repetition_penalty
            .or_else(|| stated.then_some(model.sampling.repetition_penalty))
            .map(Into::into),
    );
    fields.remove("repetition_penalty");

    if chat {
        let thinking = parse_request(RawThinkingFields {
            enable_thinking: c.enable_thinking,
            reasoning_effort: c.reasoning_effort.as_ref(),
            thinking_budget_tokens: c.thinking_budget_tokens.as_ref(),
            thinking_token_budget: c.thinking_token_budget.as_ref(),
            kwargs: c.chat_template_kwargs.as_ref(),
        })
        .map_err(|e| bad_request(e.message, e.code, Some(e.param)))?;
        let max_tokens = c.max_tokens.or(c.max_completion_tokens).unwrap_or(0);
        let plan = resolve(
            &thinking,
            model.thinking_budget,
            usize::try_from(max_tokens).unwrap_or(usize::MAX),
        );
        for name in [
            "enable_thinking",
            "reasoning_effort",
            "thinking_budget_tokens",
            "thinking_token_budget",
            "chat_template_kwargs",
        ] {
            fields.remove(name);
        }
        let mut kwargs = serde_json::Map::new();
        if let Some(on) = plan.template.enable_thinking {
            kwargs.insert("enable_thinking".to_owned(), on.into());
        }
        if let Some(keep) = plan.template.preserve_thinking {
            kwargs.insert("preserve_thinking".to_owned(), keep.into());
        }
        if !kwargs.is_empty() {
            fields.insert("chat_template_kwargs".to_owned(), kwargs.into());
        }
        if plan.template.enable_thinking != Some(false) {
            // The client's own word: `xhigh` and `max` are levels some templates tell apart.
            let word = c
                .reasoning_effort
                .as_ref()
                .or_else(|| c.chat_template_kwargs.as_ref()?.get("reasoning_effort"))
                .and_then(|v| v.as_str());
            if let Some(word) = word {
                fields.insert(
                    "reasoning_effort".to_owned(),
                    nearest_effort(word, efforts).into(),
                );
            }
        }
        if let Some(budget) = plan.budget {
            fields.insert("thinking_budget_tokens".to_owned(), budget.into());
        }
    }
    serde_json::to_vec(&fields)
        .map(Bytes::from)
        .map_err(unreadable)
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod job {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };

    /// A kill-on-close job: Windows stops the child if this process dies for any reason.
    pub(super) struct Job(HANDLE);

    // SAFETY: a job handle may be used and closed from any thread.
    unsafe impl Send for Job {}

    impl Drop for Job {
        fn drop(&mut self) {
            // SAFETY: the handle was created by `CreateJobObjectW` and is closed only here.
            unsafe { CloseHandle(self.0) };
        }
    }

    pub(super) fn tie_to_this_process(child: &std::process::Child) -> Option<Job> {
        // SAFETY: plain Win32 calls on a handle created here and the child's live handle;
        // `info` is a zero-initialised plain struct passed with its own size.
        let job = unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle.is_null() {
                return None;
            }
            let job = Job(handle);
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let set = SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                u32::try_from(size_of_val(&info)).unwrap_or(0),
            );
            if set == 0 || AssignProcessToJobObject(handle, child.as_raw_handle()) == 0 {
                tracing::warn!("llama-server is not tied to this process; it may outlive a crash");
            }
            job
        };
        Some(job)
    }
}

#[cfg(not(windows))]
mod job {
    pub(super) fn tie_to_this_process(_child: &std::process::Child) {}
}

fn error(status: StatusCode, message: &str) -> Response {
    let body = serde_json::json!({
        "error": { "message": message, "type": "server_error", "param": null, "code": null }
    });
    (status, axum::Json(body)).into_response()
}

#[derive(serde::Deserialize)]
struct RequestedModel {
    model: String,
}

/// Route layer for the text endpoints: a request for a loaded llama.cpp model goes to its
/// `llama-server`; every other request continues to the normal handler untouched.
pub(crate) async fn proxy(
    State(manager): State<Option<Arc<ModelManager>>>,
    request: Request,
    next: Next,
) -> Response {
    let Some(manager) = manager.filter(|m| m.has_llama_models()) else {
        return next.run(request).await;
    };
    let (parts, body) = request.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, crate::MAX_REQUEST_BODY).await else {
        return error(StatusCode::PAYLOAD_TOO_LARGE, "request body is too large");
    };
    let model = serde_json::from_slice::<RequestedModel>(&bytes)
        .ok()
        .and_then(|r| manager.llama_model(&r.model));
    match model {
        Some(model) => {
            let path = parts.uri.path();
            let chat = path == "/v1/chat/completions";
            match translate(&bytes, chat, &model, &model.handle.0.efforts) {
                Ok(body) => forward(model.handle.clone(), path, body).await,
                Err(refusal) => refusal,
            }
        }
        None => {
            next.run(Request::from_parts(parts, Body::from(bytes)))
                .await
        }
    }
}

async fn forward(handle: LlamaHandle, path: &str, body: Bytes) -> Response {
    static CLIENT: OnceLock<Client<HttpConnector, Body>> = OnceLock::new();
    if !handle.alive() {
        return error(
            StatusCode::BAD_GATEWAY,
            "the llama.cpp process has exited; unload the model and load it again",
        );
    }
    let port = handle.0.port;
    let key = handle.0.key.clone();
    let Some(guard) = InFlight::start(handle) else {
        return error(
            StatusCode::TOO_MANY_REQUESTS,
            "too many requests for this model",
        );
    };
    let Ok(upstream) = axum::http::Request::post(format!("http://127.0.0.1:{port}{path}"))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, format!("Bearer {key}"))
        .body(Body::from(body))
    else {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "cannot build the request");
    };
    let client =
        CLIENT.get_or_init(|| Client::builder(TokioExecutor::new()).build(HttpConnector::new()));
    match client.request(upstream).await {
        Ok(reply) => {
            let status = reply.status();
            let content_type = reply.headers().get(header::CONTENT_TYPE).cloned();
            let stream = Body::new(reply.into_body())
                .into_data_stream()
                .map(move |chunk| {
                    let _held = &guard;
                    chunk
                });
            let mut response = Response::new(Body::from_stream(stream));
            *response.status_mut() = status;
            if let Some(value) = content_type {
                response.headers_mut().insert(header::CONTENT_TYPE, value);
            }
            response
        }
        Err(e) => {
            tracing::warn!(error = %e, "llama-server request failed");
            error(StatusCode::BAD_GATEWAY, "llama.cpp did not answer")
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn dir_with(files: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for file in files {
            std::fs::write(dir.path().join(file), b"").unwrap();
        }
        dir
    }

    #[test]
    fn a_folder_with_gguf_and_no_ir_is_a_llama_model() {
        assert!(is_gguf_dir(dir_with(&["m.gguf"]).path()));
        assert!(!is_gguf_dir(
            dir_with(&["m.gguf", "openvino_model.xml"]).path()
        ));
        assert!(!is_gguf_dir(dir_with(&["mmproj-m.gguf"]).path()));
        assert!(!is_gguf_dir(dir_with(&["config.json"]).path()));
    }

    #[test]
    fn the_first_part_of_a_split_model_is_chosen() {
        let dir = dir_with(&["a-00002-of-00002.gguf", "a-00001-of-00002.gguf", "mtp-a.gguf"]);
        assert_eq!(
            model_file(dir.path()).unwrap(),
            dir.path().join("a-00001-of-00002.gguf")
        );
    }

    #[test]
    fn a_device_other_than_nvidia_is_refused() {
        let dir = dir_with(&["m.gguf"]);
        let err = load(dir.path(), "m", "GPU").unwrap_err().to_string();
        assert!(err.contains("NVIDIA cards only"), "{err}");
    }

    fn model(sampling: SamplingProfile, thinking_budget: Option<u32>) -> LlamaModel {
        let (stop, _) = std::sync::mpsc::channel();
        LlamaModel {
            handle: LlamaHandle(Arc::new(Shared {
                port: 0,
                key: String::new(),
                active: AtomicUsize::new(0),
                efforts: Vec::new(),
                exited: Arc::default(),
                stop,
            })),
            sampling,
            thinking_budget,
        }
    }

    fn sent(body: serde_json::Value, model: &LlamaModel) -> serde_json::Value {
        let efforts = ["low", "high", "xhigh"].map(str::to_owned);
        let out = translate(body.to_string().as_bytes(), true, model, &efforts).unwrap();
        serde_json::from_slice(&out).unwrap()
    }

    #[test]
    fn a_bare_request_to_a_model_without_settings_is_left_alone() {
        let body = serde_json::json!({"model": "m", "messages": []});
        assert_eq!(
            sent(body.clone(), &model(SamplingProfile::default(), None)),
            body
        );
    }

    #[test]
    fn model_settings_fill_what_the_request_leaves_out() {
        let config = crate::model_manager::config::SamplingConfig {
            temperature: Some(0.5),
            repetition_penalty: Some(1.25),
            ..Default::default()
        };
        let profile = SamplingProfile::resolve(Some(&config), &Default::default());
        let m = model(profile, None);
        let out = sent(serde_json::json!({"model": "m"}), &m);
        assert_eq!(out["temperature"], 0.5);
        assert_eq!(out["repeat_penalty"], 1.25);
        let out = sent(
            serde_json::json!({"model": "m", "temperature": 0.25, "repetition_penalty": 1.5}),
            &m,
        );
        assert_eq!(out["temperature"], 0.25);
        assert_eq!(out["repeat_penalty"], 1.5);
        assert!(out.get("repetition_penalty").is_none());
    }

    #[test]
    fn thinking_controls_become_llama_fields() {
        let m = model(SamplingProfile::default(), None);
        let out = sent(serde_json::json!({"model": "m", "reasoning_effort": "medium"}), &m);
        assert_eq!(out["reasoning_effort"], "high");
        assert_eq!(out["thinking_budget_tokens"], 4096);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], true);

        let out = sent(serde_json::json!({"model": "m", "reasoning_effort": "none"}), &m);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], false);
        assert!(out.get("reasoning_effort").is_none());
        assert!(out.get("thinking_budget_tokens").is_none());

        let out = sent(serde_json::json!({"model": "m"}), &model(SamplingProfile::default(), Some(99)));
        assert_eq!(out["thinking_budget_tokens"], 99);
    }

    #[test]
    fn a_wrong_effort_word_is_a_400() {
        let m = model(SamplingProfile::default(), None);
        let body = br#"{"model":"m","reasoning_effort":"huge"}"#;
        let refusal = translate(body, true, &m, &[]).unwrap_err();
        assert_eq!(refusal.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn a_misspelt_settings_key_is_an_error() {
        let dir = dir_with(&[]);
        std::fs::write(dir.path().join("llama.json"), r#"{"sever":"x"}"#).unwrap();
        assert!(settings(dir.path()).is_err());
    }
}
