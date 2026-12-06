use std::convert::Infallible;
use std::path::{Path as StdPath, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::Utc;
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use tokio::process::Command;
use tokio::sync::broadcast;
use tokio_stream::wrappers::BroadcastStream;
use tracing::{info, warn};
use uuid::Uuid;

use crate::arbiter::{Arbiter, ResidencyState};
use crate::colab::ColabClient;
use crate::config::{MiraConfig, NodeConfig, expand_tilde};
use crate::jobs::JobRegistry;
use crate::ledger::{JobRecord, Ledger};
use crate::mac_mlx::{MacMlxRunner, MusicGenRequest};
use crate::nodes::{
    self, KIND_COLAB_GATE, KIND_LOCAL_MAC, KIND_REMOTE_SSH, MAC_LOCAL_ID, NodeProbeRequest,
    NodeUpsertRequest,
};
use crate::telemetry::TelemetryHub;
use crate::voice::{SpeechRequest, VoiceManager};
use crate::web;
use crate::wsl::{ImageGenRequest, VideoGenRequest, WorkflowRunRequest, WslRunner};

pub struct AppState {
    pub cfg: MiraConfig,
    pub config_path: PathBuf,
    pub config: Arc<RwLock<MiraConfig>>,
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

#[derive(Deserialize)]
struct ArtifactQuery {
    format: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PromptEnhanceRequest {
    prompt: String,
    #[serde(default = "default_enhance_modality")]
    modality: String,
    #[serde(default)]
    target_model: Option<String>,
    #[serde(default)]
    chat_model: Option<String>,
    #[serde(default)]
    has_reference_image: bool,
    #[serde(default)]
    language: Option<String>,
}

fn default_enhance_modality() -> String {
    "image".to_string()
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let api_router = Router::new()
        .route("/overview", get(api_overview))
        .route("/nodes", get(api_list_nodes).post(api_create_node))
        .route("/nodes/probe", post(api_probe_draft_node))
        .route("/nodes/{id}", put(api_update_node).delete(api_delete_node))
        .route("/nodes/{id}/probe", post(api_probe_saved_node))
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
        .route("/prompts/enhance", post(api_enhance_prompt))
        .route("/colab/status", get(api_colab_status))
        .route("/colab/workflows", get(api_colab_workflows))
        .route(
            "/colab/vlm/{action}",
            post(api_colab_vlm_action).get(api_colab_vlm_get),
        )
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

pub async fn run_server(cfg: MiraConfig, config_path: PathBuf) -> anyhow::Result<()> {
    cfg.ensure_storage_dirs()?;
    let outputs_dir = expand_tilde(&cfg.storage.outputs_dir);
    let ledger = Ledger::open(expand_tilde(&cfg.storage.ledger_db))?;
    let arbiter = Arbiter::new(cfg.llm.clone());
    let wsl_enabled = nodes::has_enabled_remote_ssh(&cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&cfg);
    let live_config = Arc::new(RwLock::new(cfg.clone()));
    let telemetry = TelemetryHub::new(
        Arc::clone(&arbiter),
        Arc::clone(&ledger),
        wsl_enabled,
        colab_enabled,
    );
    let jobs = JobRegistry::new();
    let voice = VoiceManager::new(cfg.clone(), Arc::clone(&ledger));
    let wsl = WslRunner::new(
        Arc::clone(&live_config),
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
    let colab = ColabClient::new(Arc::clone(&live_config), Arc::clone(&telemetry));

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
    // Lightweight periodic background Colab status sync (never on /v1/models hot path)
    {
        let colab_bg = Arc::clone(&colab);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(30));
            ticker.tick().await;
            loop {
                ticker.tick().await;
                if colab_bg.is_enabled() {
                    let _ = colab_bg.probe(false).await;
                }
            }
        });
    }

    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        config_path,
        config: live_config,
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
        HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"),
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
    let mut data: Vec<serde_json::Value> = ordered_ids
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
    // Zero-I/O cache lookup: include Colab VLM models when cached as ready
    for (colab_id, max_len) in state.colab.cached_ready_vlm_models() {
        let mut entry = serde_json::json!({
            "id": colab_id,
            "object": "model",
            "created": created,
            "owned_by": "colab-vlm",
        });
        if let Some(ctx) = max_len
            && let Some(obj) = entry.as_object_mut()
        {
            obj.insert("max_model_len".to_string(), serde_json::json!(ctx));
        }
        data.push(entry);
    }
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
    arbiter: Option<Arc<Arbiter>>,
    ledger: Arc<Ledger>,
    node: String,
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
        if let Some(ref arbiter) = self.arbiter {
            arbiter.release_inflight(&self.model);
        }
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
            node: self.node.clone(),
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
    is_sse: bool,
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
                    if self.is_sse && self.guard.ttft_ms.is_none() {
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
                if payload_has_vision(&payload) {
                    modality = "vision".to_string();
                }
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
                            && !s.trim().is_empty()
                            && !matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto")
                        {
                            model = Some(s.trim().to_string());
                        }
                    }

                    // Transparent Colab VLM branch BEFORE touching local Splash arbiter (zero hot-path tax)
                    if let Some(ref requested) = model
                        && let Some(upstream_model) = requested.strip_prefix("colab/")
                    {
                        let upstream_model = upstream_model.trim().to_string();
                        if upstream_model.is_empty() {
                            return json_error(
                                &req_headers,
                                StatusCode::BAD_REQUEST,
                                "missing model name after 'colab/' prefix",
                            );
                        }
                        return proxy_to_colab_vlm(
                            state,
                            method,
                            upstream_path,
                            req_headers,
                            payload,
                            upstream_model,
                            modality,
                        )
                        .await;
                    }

                    let Some(resolved_model) = model.clone() else {
                        return json_error(
                            &req_headers,
                            StatusCode::SERVICE_UNAVAILABLE,
                            "no valid Splash models found on disk",
                        );
                    };
                    let resolved_spec = if let Some(spec) =
                        state.arbiter.resolve_spec(&resolved_model)
                    {
                        spec
                    } else if state.colab.matches_unprefixed_vlm_model(&resolved_model) {
                        return proxy_to_colab_vlm(
                            state,
                            method,
                            upstream_path,
                            req_headers,
                            payload,
                            resolved_model,
                            modality,
                        )
                        .await;
                    } else {
                        let (_, available) = state.arbiter.current_specs();
                        return json_error(
                            &req_headers,
                            StatusCode::NOT_FOUND,
                            format!(
                                "unknown or unavailable model '{resolved_model}'; available models: {}",
                                available.join(", ")
                            ),
                        );
                    };
                    let canonical_model = resolved_spec.model_id.clone();
                    model = Some(canonical_model.clone());
                    obj.insert(
                        "model".to_string(),
                        serde_json::Value::String(canonical_model),
                    );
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
        arbiter: Some(Arc::clone(&state.arbiter)),
        ledger: Arc::clone(&state.ledger),
        node: MAC_LOCAL_ID.to_string(),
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

    let is_sse = resp_headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("text/event-stream"));
    let stream = InstrumentedStream {
        inner: Box::pin(resp.bytes_stream()),
        guard,
        tail_buf: String::new(),
        chunk_count: 0,
        is_sse,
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

async fn proxy_to_colab_vlm(
    state: Arc<AppState>,
    method: Method,
    upstream_path: String,
    req_headers: HeaderMap,
    mut payload: serde_json::Value,
    upstream_model: String,
    modality: String,
) -> Response {
    let base = match state.colab.base_url() {
        Ok(b) => b,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::SERVICE_UNAVAILABLE,
                err.to_string(),
            );
        }
    };
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "model".to_string(),
            serde_json::Value::String(upstream_model.clone()),
        );
        if obj.get("stream").and_then(|v| v.as_bool()) == Some(true)
            && !obj.contains_key("stream_options")
        {
            obj.insert(
                "stream_options".to_string(),
                serde_json::json!({ "include_usage": true }),
            );
        }
    }
    let body = match serde_json::to_vec(&payload) {
        Ok(b) => Bytes::from(b),
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::BAD_REQUEST,
                format!("failed to encode Colab VLM request: {err}"),
            );
        }
    };

    let started = Instant::now();
    let created_at = Utc::now().to_rfc3339();
    let url = format!("{base}{upstream_path}");
    let mut req_builder = state
        .colab
        .http_client()
        .request(method, &url)
        .timeout(Duration::from_secs(900));

    for (name, val) in &req_headers {
        let lname = name.as_str().to_ascii_lowercase();
        if matches!(
            lname.as_str(),
            "host"
                | "origin"
                | "referer"
                | "authorization"
                | "content-type"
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
    req_builder = req_builder
        .header(header::CONTENT_TYPE, "application/json")
        .body(body);

    let resp = match req_builder.send().await {
        Ok(r) => r,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::BAD_GATEWAY,
                format!("Colab VLM upstream error: {err}"),
            );
        }
    };

    let status = resp.status();
    let resp_headers = resp.headers().clone();

    let guard = InflightGuard {
        arbiter: None,
        ledger: Arc::clone(&state.ledger),
        node: "colab".to_string(),
        model: format!("colab/{upstream_model}"),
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

    let is_sse = resp_headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("text/event-stream"));
    let stream = InstrumentedStream {
        inner: Box::pin(resp.bytes_stream()),
        guard,
        tail_buf: String::new(),
        chunk_count: 0,
        is_sse,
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
        let entries: Vec<String> = std::fs::read_dir(&dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .filter_map(|e| e.file_name().to_str().map(ToString::to_string))
            .collect();
        let Some(fname) = pick_primary_media_file(&entries) else {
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

async fn api_colab_workflows(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let data = state.colab.workflows_overview().await;
    json_with_cors(&headers, StatusCode::OK, data)
}

async fn api_colab_vlm_action(
    State(state): State<Arc<AppState>>,
    Path(action): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if !matches!(
        action.as_str(),
        "load" | "unload" | "sleep" | "wake" | "status"
    ) {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            format!(
                "invalid Colab VLM action '{action}'; expected load, unload, sleep, wake, or status"
            ),
        );
    }
    match state.colab.vlm_action(&action).await {
        Ok(res) => json_with_cors(&headers, StatusCode::OK, res),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_colab_vlm_get(
    State(state): State<Arc<AppState>>,
    Path(action): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if action != "status" {
        return json_error(
            &headers,
            StatusCode::METHOD_NOT_ALLOWED,
            "use POST for Colab VLM lifecycle mutations",
        );
    }
    match state.colab.vlm_action("status").await {
        Ok(res) => json_with_cors(&headers, StatusCode::OK, res),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

// --- Compute Nodes CRUD & Probe Endpoints (/api/nodes*) ---

async fn api_list_nodes(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.config.read().unwrap().clone();
    let views = nodes::build_node_views(&cfg_snap, &state.arbiter, &state.telemetry);
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({ "nodes": views }),
    )
}

async fn api_create_node(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<NodeUpsertRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    upsert_node_inner(state, headers, None, req).await
}

async fn api_update_node(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(req): Json<NodeUpsertRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    upsert_node_inner(state, headers, Some(id), req).await
}

async fn upsert_node_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    path_id: Option<String>,
    req: NodeUpsertRequest,
) -> Response {
    let mut next_cfg = state.config.read().unwrap().clone();
    let lookup_id = path_id
        .as_deref()
        .or(req.id.as_deref())
        .map(|s| s.trim().to_ascii_lowercase());
    let existing = lookup_id.as_deref().and_then(|k| next_cfg.nodes.get(k));

    let (id, node) = match nodes::normalize_upsert(path_id.as_deref(), req, existing) {
        Ok(pair) => pair,
        Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    };

    next_cfg.nodes.insert(id.clone(), node);
    if let Err(err) = next_cfg.persist_nodes(&state.config_path) {
        return json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to persist mira.toml: {err}"),
        );
    }

    let wsl_enabled = nodes::has_enabled_remote_ssh(&next_cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&next_cfg);
    *state.config.write().unwrap() = next_cfg.clone();
    state.telemetry.set_wsl_enabled(wsl_enabled);
    state.telemetry.set_colab_enabled(colab_enabled);

    let views = nodes::build_node_views(&next_cfg, &state.arbiter, &state.telemetry);
    let saved = views.iter().find(|v| v.id == id).cloned();
    info!(node_id = %id, "saved compute node configuration");

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "node": saved,
            "nodes": views,
        }),
    )
}

async fn api_delete_node(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let normalized_id = id.trim().to_ascii_lowercase();
    if normalized_id == MAC_LOCAL_ID {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "cannot delete built-in node 'mac_local'",
        );
    }
    let mut next_cfg = state.config.read().unwrap().clone();
    if next_cfg.nodes.remove(&normalized_id).is_none() && next_cfg.nodes.remove(&id).is_none() {
        return json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("node '{id}' not found"),
        );
    }
    if let Err(err) = next_cfg.persist_nodes(&state.config_path) {
        return json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to persist mira.toml: {err}"),
        );
    }

    let wsl_enabled = nodes::has_enabled_remote_ssh(&next_cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&next_cfg);
    *state.config.write().unwrap() = next_cfg.clone();
    state.telemetry.set_wsl_enabled(wsl_enabled);
    state.telemetry.set_colab_enabled(colab_enabled);

    let views = nodes::build_node_views(&next_cfg, &state.arbiter, &state.telemetry);
    info!(node_id = %id, "deleted compute node configuration");

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "id": id,
            "nodes": views,
        }),
    )
}

async fn api_probe_draft_node(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<NodeProbeRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let kind_raw = req
        .kind
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            if req
                .ssh_host
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                Some(KIND_REMOTE_SSH)
            } else if req
                .base_url
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            {
                Some(KIND_COLAB_GATE)
            } else {
                None
            }
        });
    let Some(kind_raw) = kind_raw else {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "kind is required (local_mac, remote_ssh, or colab_gate)",
        );
    };
    let draft = NodeConfig {
        enabled: true,
        kind: kind_raw.to_string(),
        label: req.label,
        ssh_host: req.ssh_host,
        base_url: req.base_url,
        uv_bin: req.uv_bin,
        nvidia_smi_bin: req.nvidia_smi_bin,
        ..Default::default()
    };
    match nodes::probe_node(kind_raw, &draft, &state.arbiter, state.colab.http_client()).await {
        Ok((result, _)) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(result).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn api_probe_saved_node(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let (kind, node_cfg, is_active_ssh, is_active_colab) = {
        let guard = state.config.read().unwrap();
        if id == MAC_LOCAL_ID {
            let n = guard
                .nodes
                .get(MAC_LOCAL_ID)
                .cloned()
                .unwrap_or_else(|| NodeConfig {
                    enabled: true,
                    kind: KIND_LOCAL_MAC.to_string(),
                    ..Default::default()
                });
            (KIND_LOCAL_MAC.to_string(), n, false, false)
        } else {
            let Some(n) = guard.nodes.get(&id).cloned() else {
                return json_error(
                    &headers,
                    StatusCode::NOT_FOUND,
                    format!("node '{id}' not found"),
                );
            };
            let active_ssh =
                nodes::active_remote_ssh_node(&guard).is_some_and(|(aid, _)| aid == id);
            let active_colab =
                nodes::active_colab_gate_node(&guard).is_some_and(|(aid, _)| aid == id);
            (n.kind.clone(), n, active_ssh, active_colab)
        }
    };

    match nodes::probe_node(&kind, &node_cfg, &state.arbiter, state.colab.http_client()).await {
        Ok((result, gpu_snap)) => {
            if is_active_ssh && let Some(snap) = gpu_snap {
                state.telemetry.update_wsl(snap);
            }
            if is_active_colab {
                let _ = state.colab.probe(false).await;
            }
            json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::to_value(result).unwrap_or_default(),
            )
        }
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

// --- AI Prompt Enhancer (/api/prompts/enhance) ---

struct SplashInflightRelease {
    arbiter: Arc<Arbiter>,
    model: String,
}

impl Drop for SplashInflightRelease {
    fn drop(&mut self) {
        self.arbiter.release_inflight(&self.model);
    }
}

async fn api_enhance_prompt(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PromptEnhanceRequest>,
) -> Response {
    if !check_api_access(&headers, &state.cfg.server.api_key) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let raw_prompt = req.prompt.trim();
    if raw_prompt.is_empty() {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "prompt must not be empty",
        );
    }
    let modality = req.modality.trim().to_ascii_lowercase();
    if modality != "image" && modality != "video" {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "modality must be 'image' or 'video'",
        );
    }

    let chosen_model = if let Some(explicit) = req
        .chat_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        if state.arbiter.resolve_spec(explicit).is_none() {
            return json_error(
                &headers,
                StatusCode::NOT_FOUND,
                format!("unknown local Splash model '{explicit}'"),
            );
        }
        explicit.to_string()
    } else {
        let snaps = state.arbiter.model_snapshots(false).await;
        if let Some(hot) = snaps
            .into_iter()
            .find(|m| m.state == ResidencyState::Loaded)
        {
            hot.model_id
        } else if let Some(def) = state.arbiter.default_model() {
            def
        } else {
            return json_error(
                &headers,
                StatusCode::SERVICE_UNAVAILABLE,
                "no local Splash models available for prompt enhancement",
            );
        }
    };

    let system_prompt = build_prompt_enhancer_system(
        &modality,
        req.target_model.as_deref(),
        req.has_reference_image,
        req.language.as_deref(),
    );
    let user_msg =
        format!("Rewrite and enrich the following {modality} generation prompt:\n\n{raw_prompt}");

    let started = Instant::now();
    let spec = match state.arbiter.acquire(&chosen_model, false).await {
        Ok(s) => s,
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("failed to load local Splash model '{chosen_model}': {err}"),
            );
        }
    };
    let _release_guard = SplashInflightRelease {
        arbiter: Arc::clone(&state.arbiter),
        model: chosen_model.clone(),
    };

    let url = format!("http://127.0.0.1:{}/v1/chat/completions", spec.port);
    let payload = serde_json::json!({
        "model": chosen_model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_msg }
        ],
        "reasoning_effort": "none",
        "temperature": 0.6,
        "max_tokens": 512,
        "stream": false,
    });

    let resp = match state
        .arbiter
        .http_client()
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(120))
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::BAD_GATEWAY,
                format!("Splash prompt enhancement request failed: {err}"),
            );
        }
    };

    let status = resp.status();
    let body_json: serde_json::Value = match resp.json().await {
        Ok(v) => v,
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::BAD_GATEWAY,
                format!("invalid JSON from Splash: {err}"),
            );
        }
    };
    if !status.is_success() {
        let msg = body_json
            .pointer("/error/message")
            .and_then(|v| v.as_str())
            .unwrap_or("Splash returned error");
        return json_error(&headers, StatusCode::BAD_GATEWAY, msg);
    }

    let content = body_json
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let (enhanced_prompt, negative_prompt) = parse_enhanced_prompt_response(content, raw_prompt);
    let duration_ms = started.elapsed().as_millis() as u64;

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "enhanced_prompt": enhanced_prompt,
            "negative_prompt": negative_prompt,
            "chat_model": chosen_model,
            "duration_ms": duration_ms,
        }),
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
    Query(q): Query<ArtifactQuery>,
    headers: HeaderMap,
) -> Response {
    if job_id.is_empty()
        || filename.is_empty()
        || job_id.contains("..")
        || job_id.contains('/')
        || job_id.contains('\\')
        || filename.contains("..")
        || filename.contains('/')
        || filename.contains('\\')
    {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let job_dir = state.outputs_dir.join(&job_id);
    let src_path = job_dir.join(&filename);

    if let Some(raw_fmt) = q.format.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let Some(fmt) = AudioExportFormat::parse(raw_fmt) else {
            return json_error(
                &headers,
                StatusCode::BAD_REQUEST,
                format!("unsupported format '{raw_fmt}'; allowed: flac, mp3, m4a, wav"),
            );
        };
        if !src_path.is_file() {
            return StatusCode::NOT_FOUND.into_response();
        }
        let src_ext = src_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if !matches!(
            src_ext.as_str(),
            "wav" | "flac" | "mp3" | "m4a" | "ogg" | "aac"
        ) {
            return json_error(
                &headers,
                StatusCode::BAD_REQUEST,
                "audio format transcode is only supported for audio artifacts",
            );
        }

        let target_path = if src_ext == fmt.ext() {
            src_path.clone()
        } else {
            let stem = src_path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("audio");
            let cached = job_dir.join(format!("{stem}.{}", fmt.ext()));
            if !cached.is_file() {
                let tmp = job_dir.join(format!(
                    ".transcode-{}.{}",
                    &Uuid::new_v4().to_string()[..8],
                    fmt.ext()
                ));
                let mut cmd = Command::new(resolve_ffmpeg_bin());
                cmd.args(["-y", "-v", "error", "-i"])
                    .arg(&src_path)
                    .args(fmt.ffmpeg_codec_args())
                    .arg(&tmp);
                let out = match cmd.output().await {
                    Ok(o) => o,
                    Err(err) => {
                        let _ = tokio::fs::remove_file(&tmp).await;
                        return json_error(
                            &headers,
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("failed to spawn ffmpeg: {err}"),
                        );
                    }
                };
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    let _ = tokio::fs::remove_file(&tmp).await;
                    return json_error(
                        &headers,
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("ffmpeg transcode failed: {stderr}"),
                    );
                }
                if let Err(err) = tokio::fs::rename(&tmp, &cached).await {
                    let _ = tokio::fs::remove_file(&tmp).await;
                    if !cached.is_file() {
                        return json_error(
                            &headers,
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("failed to commit transcoded audio: {err}"),
                        );
                    }
                }
            }
            cached
        };

        return match tokio::fs::read(&target_path).await {
            Ok(bytes) => {
                let safe_stem: String = job_id
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                    .collect();
                let dl_name = if safe_stem.is_empty() {
                    format!("audio.{}", fmt.ext())
                } else {
                    format!("{safe_stem}.{}", fmt.ext())
                };
                let mut resp = (StatusCode::OK, bytes).into_response();
                resp.headers_mut()
                    .insert(header::CONTENT_TYPE, HeaderValue::from_static(fmt.mime()));
                if let Ok(hv) =
                    HeaderValue::from_str(&format!("attachment; filename=\"{dl_name}\""))
                {
                    resp.headers_mut().insert(header::CONTENT_DISPOSITION, hv);
                }
                cors_headers(&headers, resp.headers_mut());
                resp
            }
            Err(_) => StatusCode::NOT_FOUND.into_response(),
        };
    }

    match tokio::fs::read(&src_path).await {
        Ok(bytes) => {
            let mime = mime_guess::from_path(&src_path).first_or_octet_stream();
            let mut resp = (StatusCode::OK, bytes).into_response();
            if let Ok(hv) = HeaderValue::from_str(mime.as_ref()) {
                resp.headers_mut().insert(header::CONTENT_TYPE, hv);
            }
            resp
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AudioExportFormat {
    Wav,
    Flac,
    Mp3,
    M4a,
}

impl AudioExportFormat {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wav" => Some(Self::Wav),
            "flac" => Some(Self::Flac),
            "mp3" => Some(Self::Mp3),
            "m4a" => Some(Self::M4a),
            _ => None,
        }
    }

    pub(crate) fn ext(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
            Self::M4a => "m4a",
        }
    }

    pub(crate) fn mime(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Flac => "audio/flac",
            Self::Mp3 => "audio/mpeg",
            Self::M4a => "audio/mp4",
        }
    }

    pub(crate) fn ffmpeg_codec_args(self) -> &'static [&'static str] {
        match self {
            Self::Flac => &["-c:a", "flac", "-compression_level", "5"],
            Self::Mp3 => &["-c:a", "libmp3lame", "-b:a", "320k"],
            Self::M4a => &["-c:a", "aac", "-b:a", "256k"],
            Self::Wav => &["-c:a", "pcm_s16le"],
        }
    }
}

fn resolve_ffmpeg_bin() -> &'static str {
    for candidate in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
        if StdPath::new(candidate).is_file() {
            return candidate;
        }
    }
    "ffmpeg"
}

/// Deterministically select a single primary media artifact from a job output directory.
/// Skips reference images (`ref.*`), hidden/temp files, and prefers primary `.wav` / `.flac`
/// over lazily transcoded sibling files so gallery never shows duplicate or wrong variants.
pub(crate) fn pick_primary_media_file(entries: &[String]) -> Option<String> {
    let mut best: Option<(u8, &String)> = None;
    for name in entries {
        if name.starts_with('.') {
            continue;
        }
        let low = name.to_ascii_lowercase();
        if low == "ref.png" || low.starts_with("ref.") {
            continue;
        }
        let rank = if low.ends_with(".mp4") || low.ends_with(".webm") {
            0
        } else if low.ends_with(".png")
            || low.ends_with(".jpg")
            || low.ends_with(".jpeg")
            || low.ends_with(".webp")
        {
            1
        } else if low.ends_with(".wav") {
            2
        } else if low.ends_with(".flac") {
            3
        } else if low.ends_with(".m4a") {
            4
        } else if low.ends_with(".mp3") {
            5
        } else {
            continue;
        };
        match best {
            None => best = Some((rank, name)),
            Some((cur_rank, cur_name))
                if rank < cur_rank || (rank == cur_rank && name < cur_name) =>
            {
                best = Some((rank, name));
            }
            _ => {}
        }
    }
    best.map(|(_, n)| n.clone())
}

pub(crate) fn build_prompt_enhancer_system(
    modality: &str,
    target_model: Option<&str>,
    has_reference_image: bool,
    language: Option<&str>,
) -> String {
    let target_low = target_model.unwrap_or("").to_ascii_lowercase();
    let is_minimax_or_s3 = target_low.contains("minimax")
        || target_low.contains("sulphur")
        || target_low.contains("h3")
        || target_low.contains("s3");
    let is_z_image_turbo = target_low.contains("z-image") || target_low.contains("turbo");

    let model_guidance = if modality == "video" && is_minimax_or_s3 {
        "Target model: MiniMax-H3 / Sulphur-3 (synchronized audio+visual cinematic video). \
         Craft a cohesive audiovisual prompt detailing subject action, camera movement (dolly, tracking, pan, lens feel), \
         lighting/color mood, AND synchronized ambient soundscape, Foley effects, or vocal/musical atmosphere. \
         Provide a concise negative_prompt avoiding flicker, distorted anatomy, garbled audio, and text watermarks."
    } else if modality == "video" {
        "Target model: Wan2.2 720P 24fps cinematic video diffusion. \
         Describe continuous subject motion, camera trajectory, lighting evolution, atmospheric dynamics, and depth of field \
         in natural prose. Provide a concise negative_prompt preventing temporal flicker, morphing artifacts, extra limbs, \
         blurriness, and watermarks."
    } else if is_z_image_turbo {
        "Target model: Z-Image-Turbo (fast photorealistic/editorial image diffusion). \
         Write crisp, concrete visual prose covering subject details, composition/framing, lighting direction, material textures, \
         color palette, and lens depth. Avoid cliché tag-spam ('masterpiece, 8k, trending on artstation'). \
         Keep negative_prompt as an empty string \"\" unless explicit exclusion is needed."
    } else {
        "Target model: High-fidelity image diffusion. \
         Write vivid, concrete visual prose covering subject, composition, lighting, textures, color grading, and atmosphere. \
         Avoid cliché tag-spam. Include a brief negative_prompt for unwanted visual artifacts."
    };

    let ref_guidance = if has_reference_image {
        if modality == "video" {
            "A reference first-frame image is provided: focus on smooth motion, camera movement, lighting change, and sound/action \
             evolving naturally from that reference frame without contradicting its identity or layout."
        } else {
            "A reference image is provided: preserve key subject identity/composition from the reference while clearly specifying \
             the desired transformation, lighting, and styling."
        }
    } else {
        ""
    };

    let lang_guidance = match language.map(|l| l.trim().to_ascii_lowercase()) {
        Some(ref l) if l.starts_with("zh") => {
            "Write enhanced_prompt in the same language as the user's input (Chinese if input is Chinese, English if input is English)."
        }
        Some(ref l) if l.starts_with("en") => "Write enhanced_prompt in natural, vivid English.",
        _ => "Match the language of the user's input prompt.",
    };

    format!(
        "You are an expert generative media prompt engineer.\n\
         {model_guidance}\n\
         {ref_guidance}\n\
         {lang_guidance}\n\
         Keep enhanced_prompt concise (60-140 words or equivalent Chinese characters) and faithful to the user's intent.\n\
         Output STRICTLY a single JSON object with keys \"enhanced_prompt\" and \"negative_prompt\" (strings), with no markdown fences or extra commentary."
    )
}

pub(crate) fn parse_enhanced_prompt_response(raw: &str, fallback_prompt: &str) -> (String, String) {
    // Strip any accidental <think>...</think> reasoning block
    let stripped = if let Some(end) = raw.find("</think>") {
        &raw[end + "</think>".len()..]
    } else {
        raw
    };
    let mut cleaned = stripped.trim();

    // Strip optional markdown code fences
    if let Some(rest) = cleaned.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        cleaned = rest.trim();
        if let Some(inner) = cleaned.strip_suffix("```") {
            cleaned = inner.trim();
        }
    }

    let try_parse = |candidate: &str| -> Option<(String, String)> {
        let val = serde_json::from_str::<serde_json::Value>(candidate).ok()?;
        let enhanced = val
            .get("enhanced_prompt")
            .or_else(|| val.get("prompt"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())?
            .to_string();
        let negative = val
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        Some((enhanced, negative))
    };

    if let Some(parsed) = try_parse(cleaned) {
        return parsed;
    }
    if let (Some(start), Some(end)) = (cleaned.find('{'), cleaned.rfind('}'))
        && start < end
        && let Some(parsed) = try_parse(&cleaned[start..=end])
    {
        return parsed;
    }

    let plain = cleaned.trim_matches('"').trim();
    if plain.is_empty() {
        (fallback_prompt.to_string(), String::new())
    } else {
        (plain.to_string(), String::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_export_format_enforces_strict_allowlist() {
        assert_eq!(
            AudioExportFormat::parse("flac"),
            Some(AudioExportFormat::Flac)
        );
        assert_eq!(
            AudioExportFormat::parse("MP3"),
            Some(AudioExportFormat::Mp3)
        );
        assert_eq!(
            AudioExportFormat::parse("m4a"),
            Some(AudioExportFormat::M4a)
        );
        assert_eq!(
            AudioExportFormat::parse("wav"),
            Some(AudioExportFormat::Wav)
        );
        assert_eq!(AudioExportFormat::parse("ogg"), None);
        assert_eq!(AudioExportFormat::parse("flac; rm -rf /"), None);
        assert_eq!(AudioExportFormat::parse("../wav"), None);
        assert_eq!(AudioExportFormat::Flac.mime(), "audio/flac");
        assert_eq!(AudioExportFormat::Mp3.mime(), "audio/mpeg");
        assert_eq!(AudioExportFormat::M4a.mime(), "audio/mp4");
    }

    #[test]
    fn gallery_picks_primary_audio_without_duplicating_transcodes() {
        let files = vec![
            "metadata.json".to_string(),
            ".transcode-abc.flac".to_string(),
            "music.mp3".to_string(),
            "music.flac".to_string(),
            "music.m4a".to_string(),
            "music.wav".to_string(),
        ];
        assert_eq!(
            pick_primary_media_file(&files).as_deref(),
            Some("music.wav")
        );

        let flac_only = vec![
            "music.mp3".to_string(),
            "music.flac".to_string(),
            "ref.png".to_string(),
        ];
        assert_eq!(
            pick_primary_media_file(&flac_only).as_deref(),
            Some("music.flac")
        );
    }

    #[test]
    fn parses_enhanced_prompt_from_json_fences_and_fallback() {
        let direct = r#"{"enhanced_prompt":"Warm morning sunlight across tatami","negative_prompt":"blur, watermark"}"#;
        assert_eq!(
            parse_enhanced_prompt_response(direct, "sunlight"),
            (
                "Warm morning sunlight across tatami".to_string(),
                "blur, watermark".to_string()
            )
        );

        let fenced = "<think>drafting</think>\n```json\n{\"enhanced_prompt\":\"Tracking shot through misty pine forest with distant rain\",\"negative_prompt\":\"flicker\"}\n```";
        assert_eq!(
            parse_enhanced_prompt_response(fenced, "forest"),
            (
                "Tracking shot through misty pine forest with distant rain".to_string(),
                "flicker".to_string()
            )
        );

        let plain = "A golden hour street portrait shot on 50mm lens";
        assert_eq!(
            parse_enhanced_prompt_response(plain, "portrait"),
            (plain.to_string(), String::new())
        );
    }

    #[test]
    fn enhancer_system_prompt_adapts_by_target_model() {
        let z = build_prompt_enhancer_system(
            "image",
            Some("Tongyi-MAI/Z-Image-Turbo"),
            false,
            Some("zh-CN"),
        );
        assert!(z.contains("Z-Image-Turbo"));

        let wan = build_prompt_enhancer_system(
            "video",
            Some("Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
            true,
            Some("en-US"),
        );
        assert!(wan.contains("Wan2.2"));
        assert!(wan.contains("reference first-frame"));

        let s3 = build_prompt_enhancer_system("video", Some("MiniMax-H3 / Sulphur-3"), false, None);
        assert!(s3.contains("audio+visual"));
    }

    fn write_tiny_wav(path: &StdPath) {
        // Minimal valid 44-byte header + 1600 samples of 16-bit mono 16kHz PCM silence/tone
        let num_samples: u32 = 1600;
        let data_size = num_samples * 2;
        let riff_size = 36 + data_size;
        let mut buf = Vec::with_capacity(44 + data_size as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&1u16.to_le_bytes()); // mono
        buf.extend_from_slice(&16000u32.to_le_bytes());
        buf.extend_from_slice(&32000u32.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_size.to_le_bytes());
        for i in 0..num_samples {
            let sample = (((i as f32 * 0.1).sin()) * 8000.0) as i16;
            buf.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(path, buf).unwrap();
    }

    #[tokio::test]
    async fn nodes_crud_probe_and_flac_export_work_end_to_end() {
        let dir = std::env::temp_dir().join(format!("mira-gw-test-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        std::fs::create_dir_all(&outputs_dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        std::fs::write(&cfg_path, include_str!("../mira.example.toml")).unwrap();

        let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let live_config = Arc::new(RwLock::new(cfg.clone()));
        let telemetry = TelemetryHub::new(Arc::clone(&arbiter), Arc::clone(&ledger), false, false);
        let jobs = JobRegistry::new();
        let voice = VoiceManager::new(cfg.clone(), Arc::clone(&ledger));
        let wsl = WslRunner::new(
            Arc::clone(&live_config),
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
        let colab = ColabClient::new(Arc::clone(&live_config), Arc::clone(&telemetry));

        let state = Arc::new(AppState {
            cfg: cfg.clone(),
            config_path: cfg_path.clone(),
            config: live_config,
            outputs_dir: outputs_dir.clone(),
            arbiter,
            ledger,
            telemetry,
            jobs,
            voice,
            wsl,
            mac_mlx,
            colab,
        });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. GET /api/nodes includes built-in mac_local + canonicalized legacy nodes
        let list: serde_json::Value = client
            .get(format!("{base}/api/nodes"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let arr = list["nodes"].as_array().unwrap();
        assert_eq!(arr[0]["id"], "mac_local");
        assert_eq!(arr[0]["builtin"], true);
        assert!(
            arr.iter()
                .any(|n| n["id"] == "wsl_cuda" && n["kind"] == "remote_ssh")
        );
        assert!(
            arr.iter()
                .any(|n| n["id"] == "colab" && n["kind"] == "colab_gate")
        );

        // 2. POST /api/nodes creates new node & persists atomically (accepting numeric idle_ttl & float cache max)
        let created_resp = client
            .post(format!("{base}/api/nodes"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "id": "rtx_lab",
                "kind": "remote_ssh",
                "label": "Lab GPU",
                "enabled": true,
                "ssh_host": "lab-gpu-box",
                "idle_ttl": 300,
                "model_cache_max_gb": 120.0
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(created_resp.status(), StatusCode::OK);
        let created_json: serde_json::Value = created_resp.json().await.unwrap();
        assert_eq!(created_json["node"]["idle_ttl"], 300);
        assert_eq!(created_json["node"]["model_cache_max_gb"], 120);
        let on_disk = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert!(on_disk.nodes.contains_key("rtx_lab"));
        assert_eq!(on_disk.server.api_key, cfg.server.api_key);

        // 3. PUT /api/nodes/rtx_lab updates label
        let upd_resp = client
            .put(format!("{base}/api/nodes/rtx_lab"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "kind": "remote_ssh",
                "label": "Lab GPU Updated",
                "enabled": true,
                "ssh_host": "lab-gpu-box"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(upd_resp.status(), StatusCode::OK);
        let upd_json: serde_json::Value = upd_resp.json().await.unwrap();
        assert_eq!(upd_json["node"]["label"], "Lab GPU Updated");

        // 4. DELETE /api/nodes/mac_local refused; DELETE /api/nodes/rtx_lab succeeds
        let del_mac = client
            .delete(format!("{base}/api/nodes/mac_local"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_mac.status(), StatusCode::BAD_REQUEST);

        let del_lab = client
            .delete(format!("{base}/api/nodes/rtx_lab"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_lab.status(), StatusCode::OK);

        // 5. POST /api/nodes/probe validates ssh_host boundary & probes local_mac
        let bad_probe = client
            .post(format!("{base}/api/nodes/probe"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "kind": "remote_ssh",
                "ssh_host": "-oProxyCommand=id"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_probe.status(), StatusCode::BAD_REQUEST);

        let mac_probe: serde_json::Value = client
            .post(format!("{base}/api/nodes/mac_local/probe"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(mac_probe["ok"], true);
        assert_eq!(mac_probe["reachable"], true);

        // 6. POST /api/colab/vlm/bogus rejected with 400
        let bad_vlm = client
            .post(format!("{base}/api/colab/vlm/bogus"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(bad_vlm.status(), StatusCode::BAD_REQUEST);

        // 7. Music artifact format allowlist + real ffmpeg FLAC transcode
        let mus_dir = outputs_dir.join("mus-test01");
        std::fs::create_dir_all(&mus_dir).unwrap();
        let wav_path = mus_dir.join("track.wav");
        write_tiny_wav(&wav_path);

        let bad_fmt = client
            .get(format!(
                "{base}/api/artifacts/mus-test01/track.wav?format=ogg"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_fmt.status(), StatusCode::BAD_REQUEST);

        let flac_resp = client
            .get(format!(
                "{base}/api/artifacts/mus-test01/track.wav?format=flac"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(flac_resp.status(), StatusCode::OK);
        assert_eq!(
            flac_resp
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("audio/flac")
        );
        assert_eq!(
            flac_resp
                .headers()
                .get(header::CONTENT_DISPOSITION)
                .and_then(|v| v.to_str().ok()),
            Some("attachment; filename=\"mus-test01.flac\"")
        );
        let flac_bytes = flac_resp.bytes().await.unwrap();
        assert!(
            flac_bytes.starts_with(b"fLaC"),
            "expected valid FLAC header"
        );
        assert!(
            mus_dir.join("track.flac").is_file(),
            "expected cached FLAC sibling"
        );

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
