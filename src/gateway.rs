use std::convert::Infallible;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::Utc;
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use tokio::sync::broadcast;
use tokio_stream::wrappers::BroadcastStream;
use tracing::{info, warn};
use uuid::Uuid;

use crate::arbiter::Arbiter;
use crate::colab::ColabClient;
use crate::config::{MiraConfig, expand_tilde};
use crate::jobs::JobRegistry;
use crate::ledger::{JobRecord, Ledger};
use crate::mac_mlx::{MacMlxRunner, MusicGenRequest};
use crate::telemetry::TelemetryHub;
use crate::voice::{SpeechRequest, VoiceManager};
use crate::web;
use crate::wsl::{ImageGenRequest, VideoGenRequest, WorkflowRunRequest, WslRunner};

pub struct AppState {
    pub cfg: MiraConfig,
    pub outputs_dir: PathBuf,
    pub arbiter: Arc<Arbiter>,
    pub ledger: Arc<Ledger>,
    pub telemetry: Arc<TelemetryHub>,
    pub jobs: Arc<JobRegistry>,
    pub voice: Arc<VoiceManager>,
    pub wsl: Arc<WslRunner>,
    pub mac_mlx: Arc<MacMlxRunner>,
    pub colab: Arc<ColabClient>,
}

#[derive(Deserialize)]
struct JobsQuery {
    limit: Option<usize>,
    modality: Option<String>,
}

#[derive(Deserialize)]
struct PinBody {
    pinned: bool,
}

#[derive(Deserialize)]
struct CacheQuery {
    prune: Option<bool>,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let api_router = Router::new()
        .route("/overview", get(api_overview))
        .route("/models", get(api_list_models))
        .route("/models/{*id_action}", post(api_model_action))
        .route("/voices", get(api_list_voices))
        .route("/voice/synthesize", post(api_voice_synthesize))
        .route("/voice/transcribe", post(api_voice_transcribe))
        .route("/voice/unload", post(api_voice_unload))
        .route("/jobs", get(api_list_jobs))
        .route("/jobs/{id}", get(api_get_job).delete(api_delete_job))
        .route("/jobs/{id}/events", get(api_job_events))
        .route("/jobs/{id}/cancel", post(api_cancel_job))
        .route("/gallery", get(api_gallery))
        .route("/workflows", get(api_list_workflows).post(api_run_workflow))
        .route("/images/generate", post(api_generate_image))
        .route("/videos/generate", post(api_generate_video))
        .route("/music/generate", post(api_generate_music))
        .route("/colab/status", get(api_colab_status))
        .route("/colab/wake", post(api_colab_wake))
        .route("/colab/stop", post(api_colab_stop))
        .route("/wsl/probe", get(api_wsl_probe))
        .route("/wsl/unload", post(api_wsl_unload))
        .route("/wsl/cache", get(api_wsl_cache).post(api_wsl_cache_prune))
        .route("/telemetry/stream", get(api_telemetry_stream))
        .route("/ledger/summary", get(api_ledger_summary))
        .route("/artifacts/{job_id}/{filename}", get(api_serve_artifact))
        .route("/i18n/{locale}", get(web::serve_locale));

    Router::new()
        .route("/", get(web::serve_index))
        .route("/assets/{*path}", get(web::serve_asset))
        .route("/health", get(health_handler))
        .route("/v1", post(v1_chat_alias).options(cors_preflight))
        .route("/v1/", post(v1_chat_alias).options(cors_preflight))
        .route("/v1/models", get(v1_models).options(cors_preflight))
        .route(
            "/v1/audio/speech",
            post(v1_audio_speech).options(cors_preflight),
        )
        .route(
            "/v1/audio/transcriptions",
            post(v1_audio_transcriptions).options(cors_preflight),
        )
        .route(
            "/v1/audio/music",
            post(v1_audio_music).options(cors_preflight),
        )
        .route(
            "/v1/images/generations",
            post(v1_images_generations).options(cors_preflight),
        )
        .route(
            "/v1/videos/generations",
            post(v1_videos_generations).options(cors_preflight),
        )
        .route(
            "/v1/workflows/run",
            post(v1_workflows_run).options(cors_preflight),
        )
        .route(
            "/v1/{*rest}",
            post(v1_proxy_handler)
                .get(v1_proxy_handler)
                .options(cors_preflight),
        )
        .nest("/api", api_router)
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state)
}

pub async fn run_server(cfg: MiraConfig) -> anyhow::Result<()> {
    cfg.ensure_storage_dirs()?;
    let outputs_dir = expand_tilde(&cfg.storage.outputs_dir);
    let ledger = Ledger::open(expand_tilde(&cfg.storage.ledger_db))?;
    let arbiter = Arbiter::new(cfg.llm.clone());
    let wsl_enabled = cfg.nodes.get("wsl_cuda").is_some_and(|n| n.enabled);
    let colab_enabled = cfg.nodes.get("colab").is_some_and(|n| n.enabled);
    let telemetry = TelemetryHub::new(
        Arc::clone(&arbiter),
        Arc::clone(&ledger),
        wsl_enabled,
        colab_enabled,
    );
    let jobs = JobRegistry::new();
    let voice = VoiceManager::new(cfg.clone(), Arc::clone(&ledger));
    let wsl = WslRunner::new(
        &cfg,
        Arc::clone(&jobs),
        Arc::clone(&ledger),
        Arc::clone(&telemetry),
    );
    let mac_mlx = MacMlxRunner::new(
        &cfg,
        Arc::clone(&arbiter),
        Arc::clone(&jobs),
        Arc::clone(&ledger),
    );
    let colab = ColabClient::new(&cfg, Arc::clone(&telemetry));

    telemetry.spawn_background();

    // Non-blocking initial WSL & Colab idle probes if enabled
    if wsl.is_enabled() {
        let wsl_init = Arc::clone(&wsl);
        tokio::spawn(async move {
            let _ = wsl_init.probe_gpu(None).await;
        });
    }
    if colab.is_enabled() {
        let colab_init = Arc::clone(&colab);
        tokio::spawn(async move {
            let _ = colab_init.probe(true).await;
        });
    }

    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        outputs_dir,
        arbiter: Arc::clone(&arbiter),
        ledger,
        telemetry,
        jobs,
        voice: Arc::clone(&voice),
        wsl,
        mac_mlx,
        colab,
    });

    let app = build_router(state);
    let addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    let (specs, _) = arbiter.current_specs();
    info!(
        bind = %addr,
        models = specs.len(),
        max_hot = cfg.llm.max_hot,
        wsl_enabled,
        "Mira server ready"
    );

    let shutdown_arbiter = Arc::clone(&arbiter);
    let shutdown_voice = Arc::clone(&voice);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            info!("shutting down Mira daemon");
            shutdown_voice.shutdown().await;
            shutdown_arbiter.shutdown_managed_children().await;
        })
        .await?;
    Ok(())
}

fn cors_headers(req_headers: &HeaderMap, resp_headers: &mut HeaderMap) {
    let origin = req_headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("*");
    if let Ok(hv) = HeaderValue::from_str(origin) {
        resp_headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, hv);
    }
    resp_headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
    );
    let allow_headers = req_headers
        .get("access-control-request-headers")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("authorization, content-type");
    if let Ok(hv) = HeaderValue::from_str(allow_headers) {
        resp_headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, hv);
    }
    resp_headers.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static("86400"),
    );
    resp_headers.insert(header::VARY, HeaderValue::from_static("Origin"));
}

async fn cors_preflight(headers: HeaderMap) -> Response {
    let mut resp = StatusCode::NO_CONTENT.into_response();
    cors_headers(&headers, resp.headers_mut());
    resp
}

fn json_with_cors(
    req_headers: &HeaderMap,
    status: StatusCode,
    body: serde_json::Value,
) -> Response {
    let mut resp = (status, Json(body)).into_response();
    cors_headers(req_headers, resp.headers_mut());
    resp
}

fn json_error(req_headers: &HeaderMap, status: StatusCode, msg: impl Into<String>) -> Response {
    json_with_cors(
        req_headers,
        status,
        serde_json::json!({ "error": { "message": msg.into() } }),
    )
}

fn check_bearer(headers: &HeaderMap, expected_key: &str) -> bool {
    let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    auth.strip_prefix("Bearer ") == Some(expected_key)
}

/// For embedded WebUI `/api/*` routes: allow either Bearer token OR loopback same-origin browser calls.
fn check_api_access(headers: &HeaderMap, expected_key: &str) -> bool {
    if check_bearer(headers, expected_key) {
        return true;
    }
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        return origin.starts_with("http://127.0.0.1")
            || origin.starts_with("http://localhost")
            || origin.starts_with("http://[::1]");
    }
    true
}

async fn health_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let snap = state.arbiter.health_snapshot(true).await;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(snap).unwrap_or_default(),
    )
}

async fn v1_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_bearer(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let (_, ordered_ids) = state.arbiter.refresh_models_sync(true);
    let created = Utc::now().timestamp();
    let data: Vec<serde_json::Value> = ordered_ids
        .into_iter()
        .map(|id| {
            serde_json::json!({
                "id": id,
                "object": "model",
                "created": created,
                "owned_by": "splash",
            })
        })
        .collect();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({ "object": "list", "data": data }),
    )
}

async fn v1_chat_alias(
    State(state): State<Arc<AppState>>,
    method: Method,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    proxy_to_splash(
        state,
        method,
        "/v1/chat/completions".to_string(),
        headers,
        body,
    )
    .await
}

async fn v1_proxy_handler(
    State(state): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| uri.path().to_string());
    proxy_to_splash(state, method, path_and_query, headers, body).await
}

struct InflightGuard {
    arbiter: Arc<Arbiter>,
    ledger: Arc<Ledger>,
    model: String,
    modality: String,
    started: Instant,
    created_at: String,
    ttft_ms: Option<i64>,
    prompt_tokens: Option<i64>,
    completion_tokens: Option<i64>,
    tok_per_sec: Option<f64>,
    status_ok: bool,
    released: bool,
}

impl InflightGuard {
    fn finish(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        self.arbiter.release_inflight(&self.model);
        let dur_ms = self.started.elapsed().as_millis() as i64;
        let dur_sec = self.started.elapsed().as_secs_f64();
        let computed_tps = self.tok_per_sec.or_else(|| {
            self.completion_tokens.and_then(|toks| {
                let decode_sec = if let Some(ttft) = self.ttft_ms {
                    (dur_sec - (ttft as f64 / 1000.0)).max(0.01)
                } else {
                    dur_sec.max(0.01)
                };
                if toks > 0 {
                    Some(((toks as f64 / decode_sec) * 10.0).round() / 10.0)
                } else {
                    None
                }
            })
        });

        self.ledger.record_job_async(JobRecord {
            id: format!("llm-{}", &Uuid::new_v4().to_string()[..8]),
            modality: self.modality.clone(),
            node: "mac_local".to_string(),
            model: self.model.clone(),
            status: if self.status_ok {
                "succeeded".to_string()
            } else {
                "failed".to_string()
            },
            created_at: self.created_at.clone(),
            finished_at: Some(Utc::now().to_rfc3339()),
            duration_ms: Some(dur_ms),
            ttft_ms: self.ttft_ms,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            tok_per_sec: computed_tps,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some((dur_sec * 100.0).round() / 100.0),
            estimated_cu: None,
            artifact_path: None,
            summary: None,
            error: None,
        });
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Zero-copy streaming body wrapper that measures TTFT and token usage without buffering chunks.
struct InstrumentedStream<S> {
    inner: Pin<Box<S>>,
    guard: InflightGuard,
    tail_buf: String,
    chunk_count: usize,
}

impl<S> Stream for InstrumentedStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if !chunk.is_empty() {
                    if self.guard.ttft_ms.is_none() {
                        self.guard.ttft_ms = Some(self.guard.started.elapsed().as_millis() as i64);
                    }
                    self.chunk_count += 1;
                    if let Ok(txt) = std::str::from_utf8(&chunk) {
                        // Keep a small rolling tail buffer (~4KB) to extract OpenAI `usage` if present
                        self.tail_buf.push_str(txt);
                        if self.tail_buf.len() > 4096 {
                            let mut cut = self.tail_buf.len() - 4096;
                            while !self.tail_buf.is_char_boundary(cut) {
                                cut += 1;
                            }
                            self.tail_buf.drain(..cut);
                        }
                    }
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                self.guard.status_ok = false;
                self.guard.finish();
                Poll::Ready(Some(Err(std::io::Error::other(err))))
            }
            Poll::Ready(None) => {
                let this = self.get_mut();
                extract_usage_from_tail(&this.tail_buf, &mut this.guard);
                this.guard.finish();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

fn extract_usage_from_tail(tail: &str, guard: &mut InflightGuard) {
    // Check SSE `data: {...}` lines from last to first, or plain JSON body
    for line in tail.lines().rev() {
        let trimmed = line.trim();
        let candidate = trimmed
            .strip_prefix("data:")
            .map(str::trim)
            .unwrap_or(trimmed);
        if candidate.is_empty() || candidate == "[DONE]" || !candidate.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate)
            && let Some(usage) = val.get("usage")
            && usage.is_object()
        {
            guard.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_i64());
            guard.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_i64());
            if let Some(timings) = val.get("timings")
                && let Some(tps) = timings
                    .get("predicted_per_second")
                    .or_else(|| timings.get("tokens_per_second"))
                    .and_then(|v| v.as_f64())
            {
                guard.tok_per_sec = Some((tps * 10.0).round() / 10.0);
            }
            return;
        }
    }
}

fn payload_has_vision(payload: &serde_json::Value) -> bool {
    let Some(msgs) = payload.get("messages").and_then(|v| v.as_array()) else {
        return false;
    };
    for msg in msgs {
        if let Some(parts) = msg.get("content").and_then(|v| v.as_array()) {
            for part in parts {
                if part.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                    return true;
                }
            }
        }
    }
    false
}

async fn proxy_to_splash(
    state: Arc<AppState>,
    method: Method,
    upstream_path: String,
    req_headers: HeaderMap,
    mut body: Bytes,
) -> Response {
    if !check_bearer(&req_headers, &state.cfg.server.api_key) {
        return json_error(&req_headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }

    let mut model = state.arbiter.default_model();
    let mut modality = "chat".to_string();
    let path_only = upstream_path.split('?').next().unwrap_or(&upstream_path);

    if method == Method::POST && !body.is_empty() {
        match serde_json::from_slice::<serde_json::Value>(&body) {
            Ok(mut payload) => {
                if let Some(obj) = payload.as_object_mut() {
                    if let Some(req_model) = obj.get("model") {
                        if !req_model.is_null() && !req_model.is_string() {
                            return json_error(
                                &req_headers,
                                StatusCode::BAD_REQUEST,
                                "model must be a string",
                            );
                        }
                        if let Some(s) = req_model.as_str()
                            && !s.is_empty()
                        {
                            model = Some(s.to_string());
                        }
                    }
                    let Some(resolved_model) = model.clone() else {
                        return json_error(
                            &req_headers,
                            StatusCode::SERVICE_UNAVAILABLE,
                            "no valid Splash models found on disk",
                        );
                    };
                    if state.arbiter.resolve_spec(&resolved_model).is_none() {
                        let (_, available) = state.arbiter.current_specs();
                        return json_error(
                            &req_headers,
                            StatusCode::NOT_FOUND,
                            format!(
                                "unknown or unavailable model '{resolved_model}'; available models: {}",
                                available.join(", ")
                            ),
                        );
                    }
                    obj.entry("model".to_string())
                        .or_insert_with(|| serde_json::Value::String(resolved_model));
                    if path_only == "/v1/chat/completions" {
                        obj.entry("reasoning_effort".to_string())
                            .or_insert_with(|| serde_json::Value::String("none".to_string()));
                        // Request usage chunk in streaming mode for ledger accounting without modifying content
                        if obj.get("stream").and_then(|v| v.as_bool()) == Some(true)
                            && !obj.contains_key("stream_options")
                        {
                            obj.insert(
                                "stream_options".to_string(),
                                serde_json::json!({ "include_usage": true }),
                            );
                        }
                    }
                    if payload_has_vision(&payload) {
                        modality = "vision".to_string();
                    }
                    if let Ok(encoded) = serde_json::to_vec(&payload) {
                        body = Bytes::from(encoded);
                    }
                }
            }
            Err(_) => {
                return json_error(
                    &req_headers,
                    StatusCode::BAD_REQUEST,
                    "invalid JSON request body",
                );
            }
        }
    }

    let Some(model_id) = model else {
        return json_error(
            &req_headers,
            StatusCode::SERVICE_UNAVAILABLE,
            "no valid Splash models found on disk",
        );
    };

    let started = Instant::now();
    let created_at = Utc::now().to_rfc3339();
    let mut spec = match state.arbiter.acquire(&model_id, false).await {
        Ok(s) => s,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Splash lifecycle error for '{model_id}': {err}"),
            );
        }
    };

    let mut upstream_resp = None;
    for attempt in 0..2 {
        let url = format!("http://127.0.0.1:{}{}", spec.port, upstream_path);
        let mut req_builder = state
            .arbiter
            .http_client()
            .request(method.clone(), &url)
            .timeout(Duration::from_secs(600));

        for (name, val) in &req_headers {
            let lname = name.as_str().to_ascii_lowercase();
            if matches!(
                lname.as_str(),
                "host"
                    | "origin"
                    | "referer"
                    | "content-length"
                    | "connection"
                    | "keep-alive"
                    | "transfer-encoding"
                    | "upgrade"
            ) {
                continue;
            }
            req_builder = req_builder.header(name, val);
        }
        if !body.is_empty() {
            req_builder = req_builder.body(body.clone());
        }

        match req_builder.send().await {
            Ok(resp) => {
                upstream_resp = Some(resp);
                break;
            }
            Err(err) if attempt == 0 => {
                warn!(model = %model_id, %err, "upstream connection failed; re-checking Splash backend");
                state.arbiter.release_inflight(&model_id);
                state.arbiter.invalidate(&model_id);
                match state.arbiter.acquire(&model_id, true).await {
                    Ok(s) => spec = s,
                    Err(e) => {
                        return json_error(
                            &req_headers,
                            StatusCode::BAD_GATEWAY,
                            format!("Splash recovery failed for '{model_id}': {e}"),
                        );
                    }
                }
            }
            Err(err) => {
                state.arbiter.release_inflight(&model_id);
                return json_error(
                    &req_headers,
                    StatusCode::BAD_GATEWAY,
                    format!("Splash upstream error: {err}"),
                );
            }
        }
    }

    let resp = upstream_resp.expect("loop either broke with Some or returned");
    let status = resp.status();
    let resp_headers = resp.headers().clone();

    let guard = InflightGuard {
        arbiter: Arc::clone(&state.arbiter),
        ledger: Arc::clone(&state.ledger),
        model: model_id,
        modality,
        started,
        created_at,
        ttft_ms: None,
        prompt_tokens: None,
        completion_tokens: None,
        tok_per_sec: None,
        status_ok: status.is_success(),
        released: false,
    };

    let stream = InstrumentedStream {
        inner: Box::pin(resp.bytes_stream()),
        guard,
        tail_buf: String::new(),
        chunk_count: 0,
    };

    let mut builder = Response::builder().status(status);
    for (name, val) in &resp_headers {
        let lname = name.as_str().to_ascii_lowercase();
        if matches!(
            lname.as_str(),
            "connection"
                | "keep-alive"
                | "transfer-encoding"
                | "upgrade"
                | "access-control-allow-origin"
                | "content-length"
        ) {
            continue;
        }
        if let Ok(hn) = HeaderName::from_bytes(name.as_str().as_bytes()) {
            builder = builder.header(hn, val);
        }
    }

    let mut final_resp = builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    cors_headers(&req_headers, final_resp.headers_mut());
    final_resp
}

// --- OpenAI-compatible Multimodal Endpoints (/v1/*) ---

async fn v1_audio_speech(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    if !check_bearer(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    match state.voice.synthesize(req).await {
        Ok(res) => match std::fs::read(&res.artifact_path) {
            Ok(wav) => {
                let mut resp = (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"))],
                    wav,
                )
                    .into_response();
                cors_headers(&headers, resp.headers_mut());
                resp
            }
            Err(err) => json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
        },
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn v1_audio_transcriptions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Response {
    if !check_bearer(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    handle_transcription_multipart(state, headers, multipart).await
}

fn dispatch_image_job(state: &AppState, req: ImageGenRequest) -> anyhow::Result<String> {
    if matches!(req.node.as_deref(), Some("mac" | "mac_local" | "mac_mlx")) {
        state.mac_mlx.spawn_image_job(
            req.prompt, req.model, req.width, req.height, req.steps, req.seed,
        )
    } else {
        state.wsl.spawn_image_job(req)
    }
}

fn dispatch_video_job(state: &AppState, req: VideoGenRequest) -> anyhow::Result<String> {
    if matches!(req.node.as_deref(), Some("mac" | "mac_local" | "mac_mlx")) {
        state.mac_mlx.spawn_video_job(
            req.prompt,
            req.model,
            req.width,
            req.height,
            req.num_frames,
            req.steps,
            req.seed,
        )
    } else {
        state.wsl.spawn_video_job(req)
    }
}

async fn v1_audio_music(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MusicGenRequest>,
) -> Response {
    if !check_bearer(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    match state.mac_mlx.spawn_music_job(req) {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn v1_images_generations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ImageGenRequest>,
) -> Response {
    if !check_bearer(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    match dispatch_image_job(&state, req) {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn v1_videos_generations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VideoGenRequest>,
) -> Response {
    if !check_bearer(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    match dispatch_video_job(&state, req) {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn v1_workflows_run(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<WorkflowRunRequest>,
) -> Response {
    if !check_bearer(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    match state.wsl.spawn_workflow_job(req) {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

// --- WebUI & Control-Plane Endpoints (/api/*) ---

async fn api_overview(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let telemetry = state.telemetry.collect_once().await;
    let summary = state.ledger.summary().ok();
    let recent_jobs = state.ledger.list_jobs(15, None).unwrap_or_default();
    let active_jobs = state.jobs.list();
    let voices = state.voice.list_voices();

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "default_locale": state.cfg.server.default_locale,
            "default_model": state.arbiter.default_model(),
            "max_hot": state.cfg.llm.max_hot,
            "api_key_configured": !state.cfg.server.api_key.is_empty(),
            "telemetry": telemetry,
            "summary": summary,
            "active_jobs": active_jobs,
            "recent_jobs": recent_jobs,
            "voices_count": voices.len(),
        }),
    )
}

async fn api_list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let models = state.arbiter.model_snapshots(true).await;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "default_model": state.arbiter.default_model(),
            "max_hot": state.cfg.llm.max_hot,
            "models": models,
        }),
    )
}

async fn api_model_action(
    State(state): State<Arc<AppState>>,
    Path(id_action): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let Some((model_id, action)) = id_action.rsplit_once('/') else {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "expected /api/models/<id>/<action>",
        );
    };
    match action {
        "pin" => {
            let parsed: PinBody = serde_json::from_slice(&body).unwrap_or(PinBody { pinned: true });
            if state.arbiter.set_pinned(model_id, parsed.pinned) {
                json_with_cors(
                    &headers,
                    StatusCode::OK,
                    serde_json::json!({ "ok": true, "model_id": model_id, "pinned": parsed.pinned }),
                )
            } else {
                json_error(
                    &headers,
                    StatusCode::NOT_FOUND,
                    format!("unknown model '{model_id}'"),
                )
            }
        }
        "release" => match state.arbiter.manual_release(model_id).await {
            Ok(released) => json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::json!({ "ok": released, "model_id": model_id }),
            ),
            Err(err) => json_error(&headers, StatusCode::CONFLICT, err.to_string()),
        },
        "load" => match state.arbiter.manual_load(model_id).await {
            Ok(spec) => json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::json!({ "ok": true, "model_id": spec.model_id, "port": spec.port }),
            ),
            Err(err) => json_error(&headers, StatusCode::SERVICE_UNAVAILABLE, err.to_string()),
        },
        _ => json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("unknown action '{action}'"),
        ),
    }
}

async fn api_list_voices(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let voices = state.voice.list_voices();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "tts_enabled": state.cfg.voice.tts.enabled,
            "asr_enabled": state.cfg.voice.asr.enabled,
            "voices": voices,
        }),
    )
}

async fn api_voice_synthesize(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.voice.synthesize(req).await {
        Ok(res) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(res).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_voice_transcribe(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    handle_transcription_multipart(state, headers, multipart).await
}

async fn handle_transcription_multipart(
    state: Arc<AppState>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut filename = "audio.wav".to_string();
    let mut language = "Chinese".to_string();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            if let Some(fname) = field.file_name() {
                filename = fname.to_string();
            }
            match field.bytes().await {
                Ok(b) => audio_bytes = Some(b.to_vec()),
                Err(err) => {
                    return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string());
                }
            }
        } else if name == "language"
            && let Ok(txt) = field.text().await
            && !txt.trim().is_empty()
        {
            language = txt.trim().to_string();
        }
    }

    let Some(bytes) = audio_bytes else {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "missing multipart field 'file'",
        );
    };

    match state
        .voice
        .transcribe_bytes(&bytes, &filename, &language)
        .await
    {
        Ok(res) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(res).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_voice_unload(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    state.voice.unload_all().await;
    json_with_cors(&headers, StatusCode::OK, serde_json::json!({ "ok": true }))
}

async fn api_list_jobs(
    State(state): State<Arc<AppState>>,
    Query(q): Query<JobsQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let limit = q.limit.unwrap_or(50);
    let ledger_jobs = state
        .ledger
        .list_jobs(limit, q.modality.as_deref())
        .unwrap_or_default();
    let active_jobs = state.jobs.list();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "active": active_jobs,
            "history": ledger_jobs,
        }),
    )
}

async fn api_get_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if let Some(job) = state.jobs.get(&id) {
        return json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(job).unwrap_or_default(),
        );
    }
    json_error(
        &headers,
        StatusCode::NOT_FOUND,
        format!("job '{id}' not found"),
    )
}

async fn api_cancel_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if state.jobs.cancel_job(&id) {
        json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({ "ok": true, "job_id": id }),
        )
    } else {
        json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("job '{id}' not found"),
        )
    }
}

async fn api_delete_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if id.is_empty()
        || id.contains("..")
        || id.contains('/')
        || id.contains('\\')
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return json_error(&headers, StatusCode::BAD_REQUEST, "invalid job id");
    }
    if let Some(active) = state.jobs.get(&id)
        && (active.status == "running" || active.status == "queued")
    {
        return json_error(
            &headers,
            StatusCode::CONFLICT,
            "cannot delete a running job; cancel it first",
        );
    }

    let dir = state.outputs_dir.join(&id);
    let mut removed_disk = false;
    if dir.is_dir() {
        if let Err(err) = std::fs::remove_dir_all(&dir) {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to delete artifact directory: {err}"),
            );
        }
        removed_disk = true;
    }
    state.jobs.remove(&id);
    state.ledger.delete_job(&id).await;
    info!(job_id = %id, removed_disk, "deleted job record and disk artifacts");

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "job_id": id,
            "removed_disk": removed_disk,
        }),
    )
}

async fn api_gallery(
    State(state): State<Arc<AppState>>,
    Query(q): Query<JobsQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let limit = q.limit.unwrap_or(24).clamp(1, 100);
    let jobs = state
        .ledger
        .list_jobs(limit, q.modality.as_deref())
        .unwrap_or_default();

    let mut items = Vec::new();
    for job in jobs {
        if job.status != "succeeded" {
            continue;
        }
        let dir = state.outputs_dir.join(&job.id);
        if !dir.is_dir() {
            continue;
        }
        let media_file = std::fs::read_dir(&dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .filter_map(|e| e.file_name().to_str().map(ToString::to_string))
            .find(|name| {
                let low = name.to_ascii_lowercase();
                if low == "ref.png" || low.starts_with("ref.") {
                    return false;
                }
                low.ends_with(".png")
                    || low.ends_with(".jpg")
                    || low.ends_with(".webp")
                    || low.ends_with(".mp4")
                    || low.ends_with(".webm")
                    || low.ends_with(".wav")
                    || low.ends_with(".mp3")
            });
        let Some(fname) = media_file else {
            continue;
        };
        let meta: serde_json::Value = std::fs::read_to_string(dir.join("metadata.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(serde_json::Value::Null);
        let ref_image_url = if dir.join("ref.png").is_file() {
            Some(format!("/api/artifacts/{}/ref.png", job.id))
        } else {
            None
        };

        items.push(serde_json::json!({
            "job_id": job.id,
            "modality": job.modality,
            "node": job.node,
            "model": job.model,
            "created_at": job.created_at,
            "duration_ms": job.duration_ms,
            "peak_vram_mb": job.peak_vram_mb,
            "avg_power_w": job.avg_power_w,
            "media_url": format!("/api/artifacts/{}/{}", job.id, fname),
            "ref_image_url": ref_image_url,
            "filename": fname,
            "prompt": meta.get("prompt").and_then(|v| v.as_str()).unwrap_or(""),
            "negative_prompt": meta.get("negative_prompt").and_then(|v| v.as_str()).unwrap_or(""),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "steps": meta.get("steps"),
            "guidance": meta.get("guidance"),
            "seed": meta.get("seed"),
            "num_frames": meta.get("num_frames"),
            "fps": meta.get("fps"),
            "lora": meta.get("lora"),
            "has_input_image": meta.get("has_input_image").and_then(|v| v.as_bool()).unwrap_or(false),
            "strength": meta.get("strength"),
            "gen_sec": meta.get("gen_sec"),
            "load_sec": meta.get("load_sec"),
            "warm_hit": meta.get("warm_hit"),
            "metadata": meta,
        }));
    }

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({ "items": items }),
    )
}

async fn api_job_events(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let Some(rx) = state.jobs.subscribe(&id) else {
        return json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("job '{id}' not found"),
        );
    };
    let stream = BroadcastStream::new(rx).filter_map(|msg| async move {
        match msg {
            Ok(ev) => {
                let payload = serde_json::to_string(&ev).ok()?;
                Some(Ok::<Event, Infallible>(
                    Event::default().event(ev.kind).data(payload),
                ))
            }
            Err(_) => None,
        }
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
        .into_response()
}

async fn api_list_workflows(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let workflows = state.ledger.list_workflows(50).unwrap_or_default();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({ "workflows": workflows }),
    )
}

async fn api_run_workflow(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<WorkflowRunRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.wsl.spawn_workflow_job(req) {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn api_generate_image(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ImageGenRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match dispatch_image_job(&state, req) {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn api_generate_video(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VideoGenRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match dispatch_video_job(&state, req) {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn api_generate_music(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MusicGenRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.mac_mlx.spawn_music_job(req) {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

#[derive(Deserialize)]
struct ColabWakeBody {
    #[serde(default)]
    profile: Option<String>,
}

async fn api_colab_status(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let detail = state.colab.probe(true).await;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(detail).unwrap_or_default(),
    )
}

async fn api_colab_wake(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let parsed: ColabWakeBody =
        serde_json::from_slice(&body).unwrap_or(ColabWakeBody { profile: None });
    match state.colab.wake(parsed.profile).await {
        Ok(res) => json_with_cors(&headers, StatusCode::OK, res),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_colab_stop(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.colab.stop().await {
        Ok(res) => json_with_cors(&headers, StatusCode::OK, res),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_wsl_probe(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let snap = state.wsl.probe_gpu(None).await;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(snap).unwrap_or_default(),
    )
}

async fn api_wsl_unload(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.wsl.unload_warm_worker().await {
        Ok(snap) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(snap).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_wsl_cache(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CacheQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.wsl.inspect_cache(q.prune.unwrap_or(false)).await {
        Ok(report) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(report).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_wsl_cache_prune(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.wsl.inspect_cache(true).await {
        Ok(report) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(report).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_telemetry_stream(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let initial = state.telemetry.collect_once().await;
    let rx: broadcast::Receiver<_> = state.telemetry.subscribe();

    let first = futures_util::stream::once(async move {
        let payload = serde_json::to_string(&initial).unwrap_or_default();
        Ok::<Event, Infallible>(Event::default().event("telemetry").data(payload))
    });
    let live = BroadcastStream::new(rx).filter_map(|res| async move {
        match res {
            Ok(snap) => {
                let payload = serde_json::to_string(&snap).ok()?;
                Some(Ok::<Event, Infallible>(
                    Event::default().event("telemetry").data(payload),
                ))
            }
            Err(_) => None,
        }
    });

    Sse::new(first.chain(live))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
        .into_response()
}

async fn api_ledger_summary(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.ledger.summary() {
        Ok(summary) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(summary).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn api_serve_artifact(
    State(state): State<Arc<AppState>>,
    Path((job_id, filename)): Path<(String, String)>,
) -> Response {
    if job_id.contains("..")
        || job_id.contains('/')
        || filename.contains("..")
        || filename.contains('/')
    {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let full = state.outputs_dir.join(&job_id).join(&filename);
    match tokio::fs::read(&full).await {
        Ok(bytes) => {
            let mime = mime_guess::from_path(&full).first_or_octet_stream();
            let mut resp = (StatusCode::OK, bytes).into_response();
            if let Ok(hv) = HeaderValue::from_str(mime.as_ref()) {
                resp.headers_mut().insert(header::CONTENT_TYPE, hv);
            }
            resp
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}
