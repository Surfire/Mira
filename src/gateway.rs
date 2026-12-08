use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::io::SeekFrom;
use std::path::{Path as StdPath, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, OnceLock, RwLock};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::Utc;
use futures_util::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::process::Command;
use tokio::sync::broadcast;
use tokio_stream::wrappers::BroadcastStream;
use tokio_util::io::ReaderStream;
use tracing::{info, warn};
use uuid::Uuid;

use crate::arbiter::{Arbiter, ResidencyState};
use crate::catalog::{self, CatalogAddRequest, CatalogDeleteRequest, CatalogModel, CatalogStore};
use crate::colab::{ColabClient, ColabWakeOptions};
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

pub const MIRA_REPO_URL: &str = "https://github.com/Surfire/Mira";
pub const MIRA_RELEASES_API_URL: &str = "https://api.github.com/repos/Surfire/Mira/releases/latest";
pub const MIRA_RELEASES_PAGE_URL: &str = "https://github.com/Surfire/Mira/releases";
pub const MIRA_SLOGAN_ZH: &str = "用爱与 Gemini 打造";
pub const MIRA_SLOGAN_EN: &str = "Crafted with ♥ and Gemini";
pub const SESSION_COOKIE_NAME: &str = "mira_session";
const UPDATE_CHECK_CACHE_TTL: Duration = Duration::from_secs(15 * 60);

#[derive(Debug, Clone, Serialize)]
pub struct UpdateCheckResult {
    pub current: String,
    pub latest: Option<String>,
    pub update_available: bool,
    pub up_to_date: bool,
    pub release_url: String,
    pub release_notes: Option<String>,
    pub status: String,
}

pub type TranscodeLockMap =
    Arc<parking_lot::Mutex<HashMap<(String, String, &'static str), Arc<tokio::sync::Mutex<()>>>>>;

pub struct AppState {
    pub config_path: PathBuf,
    pub config: Arc<RwLock<MiraConfig>>,
    pub session_token: String,
    pub outputs_dir: PathBuf,
    pub arbiter: Arc<Arbiter>,
    pub ledger: Arc<Ledger>,
    pub telemetry: Arc<TelemetryHub>,
    pub jobs: Arc<JobRegistry>,
    pub voice: Arc<VoiceManager>,
    pub wsl: Arc<WslRunner>,
    pub mac_mlx: Arc<MacMlxRunner>,
    pub colab: Arc<ColabClient>,
    pub catalog: Arc<CatalogStore>,
    pub update_cache: Arc<tokio::sync::RwLock<Option<(Instant, UpdateCheckResult)>>>,
    pub transcode_locks: TranscodeLockMap,
}

impl AppState {
    pub fn new_session_token() -> String {
        format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
    }

    pub fn cfg_snapshot(&self) -> MiraConfig {
        self.config.read().unwrap().clone()
    }

    pub fn api_key(&self) -> String {
        self.config.read().unwrap().server.api_key.clone()
    }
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

#[derive(Deserialize)]
struct UpdateCheckQuery {
    #[serde(default)]
    force: Option<bool>,
}

#[derive(Deserialize)]
struct CatalogQuery {
    #[serde(default)]
    refresh_wsl: Option<bool>,
}

#[derive(Deserialize)]
struct CatalogDeleteQuery {
    #[serde(default)]
    node: Option<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    delete_files: Option<bool>,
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

#[derive(Debug, Deserialize)]
struct MusicPromptRequest {
    #[serde(default)]
    idea: String,
    #[serde(default)]
    genre: Option<String>,
    #[serde(default)]
    mood: Option<String>,
    #[serde(default)]
    vocal: Option<String>,
    #[serde(default)]
    tempo: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    chat_model: Option<String>,
}

fn default_enhance_modality() -> String {
    "image".to_string()
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let api_router = Router::new()
        .route("/overview", get(api_overview))
        .route("/overview/charts", get(api_overview_charts))
        .route("/version", get(api_version))
        .route("/update/check", get(api_update_check))
        .route("/nodes", get(api_list_nodes).post(api_create_node))
        .route("/nodes/probe", post(api_probe_draft_node))
        .route("/nodes/{id}", put(api_update_node).delete(api_delete_node))
        .route("/nodes/{id}/probe", post(api_probe_saved_node))
        .route("/models", get(api_list_models))
        .route("/models/{*id_action}", post(api_model_action))
        .route("/catalog", get(api_catalog))
        .route("/catalog/add", post(api_catalog_add))
        .route("/catalog/item", delete(api_catalog_delete_item))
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
        .route("/prompts/music", post(api_music_prompt))
        .route("/colab/status", get(api_colab_status))
        .route("/colab/workflows", get(api_colab_workflows))
        .route(
            "/colab/vlm/{action}",
            post(api_colab_vlm_action).get(api_colab_vlm_get),
        )
        .route("/colab/wake", post(api_colab_wake))
        .route("/colab/stop", post(api_colab_stop))
        .route("/colab/prepare", post(api_colab_prepare))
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
    arbiter.set_logs_dir(expand_tilde(&cfg.storage.data_dir).join("logs"));
    let wsl_enabled = nodes::has_enabled_remote_ssh(&cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&cfg);
    let live_config = Arc::new(RwLock::new(cfg.clone()));
    let telemetry = TelemetryHub::new(
        Arc::clone(&arbiter),
        Arc::clone(&ledger),
        wsl_enabled,
        colab_enabled,
    );
    telemetry
        .set_widget_snapshot_path(expand_tilde(&cfg.storage.data_dir).join("widget-snapshot.json"));
    let jobs = JobRegistry::new();
    let voice = VoiceManager::new(Arc::clone(&live_config), Arc::clone(&ledger));
    let wsl = WslRunner::new(
        Arc::clone(&live_config),
        Arc::clone(&jobs),
        Arc::clone(&ledger),
        Arc::clone(&telemetry),
    );
    let mac_mlx = MacMlxRunner::new(
        Arc::clone(&live_config),
        Arc::clone(&arbiter),
        Arc::clone(&jobs),
        Arc::clone(&ledger),
    );
    let colab = ColabClient::new(
        Arc::clone(&live_config),
        Arc::clone(&telemetry),
        Arc::clone(&jobs),
        Arc::clone(&ledger),
        outputs_dir.clone(),
    );
    let catalog = CatalogStore::new(
        catalog::default_custom_models_path(),
        catalog::default_mac_mlx_cache_dir(),
    );

    telemetry.spawn_background();

    // Non-blocking initial WSL & Colab idle probes if enabled
    if wsl.is_enabled() {
        let wsl_init = Arc::clone(&wsl);
        tokio::spawn(async move {
            let snap = wsl_init.probe_gpu(None).await;
            let ttl = wsl_init.configured_idle_ttl();
            wsl_init.arm_post_idle_probe_if_warm(&snap, ttl.as_deref(), 300, 60);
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
    // Single-source-of-truth idle reaper for unpinned local Splash models (pinned models stay hot)
    {
        let arbiter_bg = Arc::clone(&arbiter);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(30));
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let _ = arbiter_bg.reap_idle_models().await;
            }
        });
    }

    let state = Arc::new(AppState {
        config_path,
        config: live_config,
        session_token: AppState::new_session_token(),
        outputs_dir,
        arbiter: Arc::clone(&arbiter),
        ledger: Arc::clone(&ledger),
        telemetry,
        jobs,
        voice: Arc::clone(&voice),
        wsl,
        mac_mlx: Arc::clone(&mac_mlx),
        colab,
        catalog,
        update_cache: Arc::new(tokio::sync::RwLock::new(None)),
        transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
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
    let shutdown_mac_mlx = Arc::clone(&mac_mlx);
    let shutdown_ledger = Arc::clone(&ledger);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            wait_for_shutdown_signal().await;
            info!("shutting down Mira daemon cleanly");
            shutdown_mac_mlx.shutdown().await;
            shutdown_voice.shutdown().await;
            shutdown_arbiter.shutdown_managed_children().await;
            shutdown_ledger.shutdown().await;
        })
        .await?;
    Ok(())
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

pub(crate) fn is_loopback_host(raw: &str) -> bool {
    let host = raw.trim().to_ascii_lowercase();
    if host.is_empty() || host.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    if let Some(rest) = host.strip_prefix("[::1]") {
        return rest.is_empty()
            || rest
                .strip_prefix(':')
                .is_some_and(|p| p.parse::<u16>().is_ok_and(|n| n > 0));
    }
    let (name, port_opt) = match host.rsplit_once(':') {
        Some((n, p)) if !n.contains(':') => (n, Some(p)),
        _ => (host.as_str(), None),
    };
    if let Some(p) = port_opt
        && !p.parse::<u16>().is_ok_and(|n| n > 0)
    {
        return false;
    }
    matches!(name, "127.0.0.1" | "localhost")
}

pub(crate) fn is_valid_loopback_origin(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    let Ok(parsed) = reqwest::Url::parse(trimmed) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || parsed.path() != "/"
    {
        return false;
    }
    matches!(
        parsed.host_str().map(|h| h.to_ascii_lowercase()).as_deref(),
        Some("127.0.0.1" | "localhost" | "[::1]")
    )
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn has_valid_session_cookie(headers: &HeaderMap, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    for cookie_hdr in headers.get_all(header::COOKIE) {
        let Ok(raw) = cookie_hdr.to_str() else {
            continue;
        };
        for pair in raw.split(';') {
            let trimmed = pair.trim();
            if let Some((name, val)) = trimmed.split_once('=')
                && name.trim() == SESSION_COOKIE_NAME
                && constant_time_eq(val.trim().as_bytes(), expected.as_bytes())
            {
                return true;
            }
        }
    }
    false
}

fn cors_headers(req_headers: &HeaderMap, resp_headers: &mut HeaderMap) {
    if let Some(origin) = req_headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        && is_valid_loopback_origin(origin)
        && let Ok(hv) = HeaderValue::from_str(origin.trim())
    {
        resp_headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, hv);
        resp_headers.insert(
            header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
            HeaderValue::from_static("true"),
        );
        resp_headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"),
        );
        resp_headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("authorization, content-type"),
        );
        resp_headers.insert(
            header::ACCESS_CONTROL_MAX_AGE,
            HeaderValue::from_static("86400"),
        );
    }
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
    if expected_key.is_empty() {
        return false;
    }
    let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    auth.strip_prefix("Bearer ")
        .is_some_and(|token| constant_time_eq(token.as_bytes(), expected_key.as_bytes()))
}

/// Zero-trust local access guard for `/api/*` and `/v1/*`:
/// Allows either a valid `Authorization: Bearer <api_key>` token OR an `HttpOnly; SameSite=Strict`
/// session cookie issued on a validated loopback `Host` with strictly parsed loopback `Origin`.
fn check_access(state: &AppState, headers: &HeaderMap) -> bool {
    let expected_key = state.api_key();
    if check_bearer(headers, &expected_key) {
        return true;
    }
    let host_ok = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .is_none_or(is_loopback_host);
    if !host_ok {
        return false;
    }
    let origin_ok = headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .is_none_or(is_valid_loopback_origin);
    if !origin_ok {
        return false;
    }
    has_valid_session_cookie(headers, &state.session_token)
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
    if !check_access(&state, &headers) {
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
    // Zero-I/O cache lookup: always expose Colab VLM models whenever the Colab node is enabled
    for colab_model in state.colab.exposed_vlm_models() {
        let mut entry = serde_json::json!({
            "id": colab_model.id,
            "object": "model",
            "created": created,
            "owned_by": "colab-vlm",
            "on_demand": colab_model.on_demand,
        });
        if let Some(ctx) = colab_model.max_model_len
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
    colab_vlm_lease: Option<tokio::sync::OwnedRwLockReadGuard<()>>,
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
        self.colab_vlm_lease.take();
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

const TAIL_RING_CAPACITY: usize = 8192;
const MAX_SSE_LINE_PROBE_BYTES: usize = 64 * 1024;

fn push_tail_bytes(buf: &mut VecDeque<u8>, chunk: &[u8]) {
    if chunk.len() >= TAIL_RING_CAPACITY {
        buf.clear();
        buf.extend(&chunk[chunk.len() - TAIL_RING_CAPACITY..]);
        return;
    }
    let overflow = (buf.len() + chunk.len()).saturating_sub(TAIL_RING_CAPACITY);
    if overflow > 0 {
        buf.drain(..overflow);
    }
    buf.extend(chunk);
}

#[derive(Deserialize)]
struct SseDeltaProbe<'a> {
    #[serde(default, borrow)]
    choices: Vec<SseChoiceProbe<'a>>,
}

#[derive(Deserialize)]
struct SseChoiceProbe<'a> {
    #[serde(default, borrow)]
    delta: Option<SseDeltaFields<'a>>,
    #[serde(default, borrow)]
    text: Option<std::borrow::Cow<'a, str>>,
}

#[derive(Deserialize)]
struct SseDeltaFields<'a> {
    #[serde(default, borrow)]
    content: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    reasoning_content: Option<std::borrow::Cow<'a, str>>,
    #[serde(default, borrow)]
    reasoning: Option<std::borrow::Cow<'a, str>>,
    #[serde(default)]
    tool_calls: Option<serde::de::IgnoredAny>,
}

fn sse_line_has_content_delta(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return false;
    }
    let Some(payload) = trimmed.strip_prefix("data:").map(str::trim) else {
        return false;
    };
    if payload.is_empty() || payload == "[DONE]" || !payload.starts_with('{') {
        return false;
    }
    let Ok(parsed) = serde_json::from_str::<SseDeltaProbe<'_>>(payload) else {
        return false;
    };
    parsed.choices.iter().any(|choice| {
        if choice.text.as_deref().is_some_and(|t| !t.is_empty()) {
            return true;
        }
        choice.delta.as_ref().is_some_and(|d| {
            d.content.as_deref().is_some_and(|s| !s.is_empty())
                || d.reasoning_content
                    .as_deref()
                    .is_some_and(|s| !s.is_empty())
                || d.reasoning.as_deref().is_some_and(|s| !s.is_empty())
                || d.tool_calls.is_some()
        })
    })
}

/// Zero-copy streaming body wrapper that measures TTFT on the first non-empty SSE delta
/// and keeps a fixed 8KB rolling byte ring decoded only once on completion or Drop.
struct InstrumentedStream<S> {
    inner: Pin<Box<S>>,
    guard: InflightGuard,
    tail_bytes: VecDeque<u8>,
    sse_line_buf: Vec<u8>,
    is_sse: bool,
    finalized: bool,
}

impl<S> InstrumentedStream<S> {
    fn new(inner: S, guard: InflightGuard, is_sse: bool) -> Self {
        Self {
            inner: Box::pin(inner),
            guard,
            tail_bytes: VecDeque::with_capacity(TAIL_RING_CAPACITY.min(4096)),
            sse_line_buf: Vec::new(),
            is_sse,
            finalized: false,
        }
    }

    fn inspect_sse_ttft(&mut self, chunk: &[u8]) {
        if !self.is_sse || self.guard.ttft_ms.is_some() {
            return;
        }
        for &b in chunk {
            if b == b'\n' {
                let line = std::str::from_utf8(&self.sse_line_buf)
                    .unwrap_or("")
                    .trim_end_matches('\r');
                let hit = sse_line_has_content_delta(line);
                self.sse_line_buf.clear();
                if hit {
                    self.guard.ttft_ms = Some(self.guard.started.elapsed().as_millis() as i64);
                    self.sse_line_buf.shrink_to_fit();
                    return;
                }
            } else if self.sse_line_buf.len() < MAX_SSE_LINE_PROBE_BYTES {
                self.sse_line_buf.push(b);
            }
        }
    }

    fn finalize(&mut self) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        if !self.tail_bytes.is_empty() {
            let slice = self.tail_bytes.make_contiguous();
            let tail = String::from_utf8_lossy(slice);
            extract_usage_from_tail(&tail, &mut self.guard);
        }
        self.guard.finish();
    }
}

impl<S> Drop for InstrumentedStream<S> {
    fn drop(&mut self) {
        self.finalize();
    }
}

impl<S> Stream for InstrumentedStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if !chunk.is_empty() {
                    this.inspect_sse_ttft(&chunk);
                    push_tail_bytes(&mut this.tail_bytes, &chunk);
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                this.guard.status_ok = false;
                this.finalize();
                Poll::Ready(Some(Err(std::io::Error::other(err))))
            }
            Poll::Ready(None) => {
                this.finalize();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

fn extract_usage_from_tail(tail: &str, guard: &mut InflightGuard) {
    // 1. Check SSE `data: {...}` lines from last to first, or complete JSON body.
    for line in tail.lines().rev() {
        let trimmed = line.trim();
        let candidate = trimmed
            .strip_prefix("data:")
            .map(str::trim)
            .unwrap_or(trimmed);
        if candidate.is_empty() || candidate == "[DONE]" || !candidate.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) {
            if guard.prompt_tokens.is_none()
                && let Some(usage) = val.get("usage")
                && usage.is_object()
            {
                guard.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_i64());
                guard.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_i64());
            }
            if guard.tok_per_sec.is_none()
                && let Some(timings) = val.get("timings")
                && let Some(tps) = timings
                    .get("predicted_per_second")
                    .or_else(|| timings.get("tokens_per_second"))
                    .and_then(|v| v.as_f64())
                && tps.is_finite()
                && tps > 0.0
            {
                guard.tok_per_sec = Some((tps * 10.0).round() / 10.0);
            }
            if guard.prompt_tokens.is_some() && guard.tok_per_sec.is_some() {
                return;
            }
        }
    }

    // 2. Fallback for large (>4KB) non-streaming JSON bodies where tail_buf starts mid-object:
    // extract trailing `"usage":{...}` and `"timings":{...}` sub-objects directly.
    if guard.prompt_tokens.is_none()
        && let Some(usage) = extract_trailing_json_object(tail, "\"usage\"")
    {
        guard.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_i64());
        guard.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_i64());
    }
    if guard.tok_per_sec.is_none()
        && let Some(timings) = extract_trailing_json_object(tail, "\"timings\"")
        && let Some(tps) = timings
            .get("predicted_per_second")
            .or_else(|| timings.get("tokens_per_second"))
            .and_then(|v| v.as_f64())
        && tps.is_finite()
        && tps > 0.0
    {
        guard.tok_per_sec = Some((tps * 10.0).round() / 10.0);
    }
}

fn extract_trailing_json_object(haystack: &str, key_literal: &str) -> Option<serde_json::Value> {
    let idx = haystack.rfind(key_literal)?;
    let after = &haystack[idx + key_literal.len()..];
    let colon = after.find(':')?;
    let rest = after[colon + 1..].trim_start();
    if !rest.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (offset, ch) in rest.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return serde_json::from_str(&rest[..=offset]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

#[derive(Debug, PartialEq, Eq)]
enum ModelField {
    MissingOrNull,
    Valid(String),
    InvalidType,
}

impl<'de> Deserialize<'de> for ModelField {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ModelVisitor;
        impl<'de> serde::de::Visitor<'de> for ModelVisitor {
            type Value = ModelField;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("optional model string")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ModelField::Valid(v.to_string()))
            }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(ModelField::Valid(v))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ModelField::MissingOrNull)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(ModelField::MissingOrNull)
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ModelField::InvalidType)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ModelField::InvalidType)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ModelField::InvalidType)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ModelField::InvalidType)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(ModelField::InvalidType)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(ModelField::InvalidType)
            }
        }
        deserializer.deserialize_any(ModelVisitor)
    }
}

struct OptBoolField(Option<bool>);

impl<'de> Deserialize<'de> for OptBoolField {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BoolVisitor;
        impl<'de> serde::de::Visitor<'de> for BoolVisitor {
            type Value = OptBoolField;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("optional boolean")
            }
            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(OptBoolField(Some(v)))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(OptBoolField(None))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(OptBoolField(None))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(OptBoolField(None))
            }
        }
        deserializer.deserialize_any(BoolVisitor)
    }
}

struct VisionPartProbe(bool);

impl<'de> Deserialize<'de> for VisionPartProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PartVisitor;
        impl<'de> serde::de::Visitor<'de> for PartVisitor {
            type Value = VisionPartProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("message content part")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut is_vision = false;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    if key == "type" {
                        let val = map.next_value::<ModelField>()?;
                        if let ModelField::Valid(t) = val
                            && (t == "image_url" || t == "image")
                        {
                            is_vision = true;
                        }
                    } else {
                        let _ = map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(VisionPartProbe(is_vision))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionPartProbe(false))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(VisionPartProbe(false))
            }
        }
        deserializer.deserialize_any(PartVisitor)
    }
}

struct VisionContentProbe(bool);

impl<'de> Deserialize<'de> for VisionContentProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContentVisitor;
        impl<'de> serde::de::Visitor<'de> for ContentVisitor {
            type Value = VisionContentProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("message content")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut found = false;
                while let Some(part) = seq.next_element::<VisionPartProbe>()? {
                    if part.0 {
                        found = true;
                    }
                }
                Ok(VisionContentProbe(found))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionContentProbe(false))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(VisionContentProbe(false))
            }
        }
        deserializer.deserialize_any(ContentVisitor)
    }
}

struct VisionMessageProbe(bool);

impl<'de> Deserialize<'de> for VisionMessageProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MsgVisitor;
        impl<'de> serde::de::Visitor<'de> for MsgVisitor {
            type Value = VisionMessageProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("chat message")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut found = false;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    if key == "content" {
                        if map.next_value::<VisionContentProbe>()?.0 {
                            found = true;
                        }
                    } else {
                        let _ = map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(VisionMessageProbe(found))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessageProbe(false))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(VisionMessageProbe(false))
            }
        }
        deserializer.deserialize_any(MsgVisitor)
    }
}

struct VisionMessagesProbe(bool);

impl<'de> Deserialize<'de> for VisionMessagesProbe {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MessagesVisitor;
        impl<'de> serde::de::Visitor<'de> for MessagesVisitor {
            type Value = VisionMessagesProbe;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("messages array")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut found = false;
                while let Some(msg) = seq.next_element::<VisionMessageProbe>()? {
                    if msg.0 {
                        found = true;
                    }
                }
                Ok(VisionMessagesProbe(found))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(VisionMessagesProbe(false))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(VisionMessagesProbe(false))
            }
        }
        deserializer.deserialize_any(MessagesVisitor)
    }
}

struct ProxyBodyHead {
    model: ModelField,
    stream: Option<bool>,
    has_stream_options: bool,
    has_reasoning_effort: bool,
    has_vision: bool,
}

enum ProxyBodyParsed {
    Object(ProxyBodyHead),
    NonObject,
}

impl<'de> Deserialize<'de> for ProxyBodyParsed {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BodyVisitor;
        impl<'de> serde::de::Visitor<'de> for BodyVisitor {
            type Value = ProxyBodyParsed;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON request body")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut model = ModelField::MissingOrNull;
                let mut stream = None;
                let mut has_stream_options = false;
                let mut has_reasoning_effort = false;
                let mut has_vision = false;
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    match key.as_ref() {
                        "model" => model = map.next_value::<ModelField>()?,
                        "stream" => stream = map.next_value::<OptBoolField>()?.0,
                        "stream_options" => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                            has_stream_options = true;
                        }
                        "reasoning_effort" => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                            has_reasoning_effort = true;
                        }
                        "messages" => {
                            if map.next_value::<VisionMessagesProbe>()?.0 {
                                has_vision = true;
                            }
                        }
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(ProxyBodyParsed::Object(ProxyBodyHead {
                    model,
                    stream,
                    has_stream_options,
                    has_reasoning_effort,
                    has_vision,
                }))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(ProxyBodyParsed::NonObject)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(ProxyBodyParsed::NonObject)
            }
        }
        deserializer.deserialize_any(BodyVisitor)
    }
}

#[inline]
fn is_hop_by_hop_req_header(name: &HeaderName, strip_auth_and_ct: bool) -> bool {
    let s = name.as_str();
    s.eq_ignore_ascii_case("host")
        || s.eq_ignore_ascii_case("origin")
        || s.eq_ignore_ascii_case("referer")
        || s.eq_ignore_ascii_case("content-length")
        || s.eq_ignore_ascii_case("connection")
        || s.eq_ignore_ascii_case("keep-alive")
        || s.eq_ignore_ascii_case("transfer-encoding")
        || s.eq_ignore_ascii_case("upgrade")
        || (strip_auth_and_ct
            && (s.eq_ignore_ascii_case("authorization") || s.eq_ignore_ascii_case("content-type")))
}

#[inline]
fn is_hop_by_hop_resp_header(name: &HeaderName) -> bool {
    let s = name.as_str();
    s.eq_ignore_ascii_case("connection")
        || s.eq_ignore_ascii_case("keep-alive")
        || s.eq_ignore_ascii_case("transfer-encoding")
        || s.eq_ignore_ascii_case("upgrade")
        || s.eq_ignore_ascii_case("access-control-allow-origin")
        || s.eq_ignore_ascii_case("content-length")
}

#[inline]
fn is_event_stream_content_type(headers: &HeaderMap) -> bool {
    const NEEDLE: &[u8] = b"text/event-stream";
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| {
            s.as_bytes()
                .windows(NEEDLE.len())
                .any(|w| w.eq_ignore_ascii_case(NEEDLE))
        })
}

async fn proxy_to_splash(
    state: Arc<AppState>,
    method: Method,
    upstream_path: String,
    req_headers: HeaderMap,
    mut body: Bytes,
) -> Response {
    if !check_access(&state, &req_headers) {
        return json_error(&req_headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }

    let model: Option<String>;
    let mut modality = "chat".to_string();
    let path_only = upstream_path.split('?').next().unwrap_or(&upstream_path);

    if method == Method::POST && !body.is_empty() {
        match serde_json::from_slice::<ProxyBodyParsed>(&body) {
            Ok(ProxyBodyParsed::Object(head)) => {
                if head.has_vision {
                    modality = "vision".to_string();
                }
                let raw_model: Option<String> = match head.model {
                    ModelField::InvalidType => {
                        return json_error(
                            &req_headers,
                            StatusCode::BAD_REQUEST,
                            "model must be a string",
                        );
                    }
                    ModelField::MissingOrNull => None,
                    ModelField::Valid(s) => Some(s),
                };

                let explicit_model = raw_model
                    .as_deref()
                    .map(str::trim)
                    .filter(|trimmed| {
                        !trimmed.is_empty()
                            && !trimmed.eq_ignore_ascii_case("default")
                            && !trimmed.eq_ignore_ascii_case("auto")
                    })
                    .map(ToString::to_string);

                // Only resolve default model from memory cache when request omitted model or used default/auto.
                let requested_model =
                    explicit_model.or_else(|| state.arbiter.default_model_cached());

                // Transparent Colab VLM branch BEFORE touching local Splash arbiter (zero hot-path tax)
                if let Some(ref requested) = requested_model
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
                    let needs_stream_usage = head.stream == Some(true) && !head.has_stream_options;
                    return proxy_to_colab_vlm(
                        state,
                        method,
                        upstream_path,
                        req_headers,
                        body,
                        true,
                        needs_stream_usage,
                        upstream_model,
                        modality,
                    )
                    .await;
                }

                let Some(resolved_model) = requested_model else {
                    return json_error(
                        &req_headers,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "no valid Splash models found on disk",
                    );
                };
                let resolved_spec = if let Some(spec) = state.arbiter.resolve_spec(&resolved_model)
                {
                    spec
                } else if state.colab.matches_unprefixed_vlm_model(&resolved_model) {
                    let needs_model_rewrite = raw_model.as_deref() != Some(resolved_model.as_str());
                    let needs_stream_usage = head.stream == Some(true) && !head.has_stream_options;
                    return proxy_to_colab_vlm(
                        state,
                        method,
                        upstream_path,
                        req_headers,
                        body,
                        needs_model_rewrite,
                        needs_stream_usage,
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

                let needs_model_rewrite = raw_model.as_deref() != Some(canonical_model.as_str());
                let needs_reasoning_default =
                    path_only == "/v1/chat/completions" && !head.has_reasoning_effort;
                let needs_stream_usage = path_only == "/v1/chat/completions"
                    && head.stream == Some(true)
                    && !head.has_stream_options;

                // Zero-DOM fast path: skip full JSON round-trip when no field requires injection.
                if (needs_model_rewrite || needs_reasoning_default || needs_stream_usage)
                    && let Ok(mut payload) = serde_json::from_slice::<serde_json::Value>(&body)
                    && let Some(obj) = payload.as_object_mut()
                {
                    if needs_model_rewrite {
                        obj.insert(
                            "model".to_string(),
                            serde_json::Value::String(canonical_model),
                        );
                    }
                    if needs_reasoning_default {
                        obj.insert(
                            "reasoning_effort".to_string(),
                            serde_json::Value::String("none".to_string()),
                        );
                    }
                    if needs_stream_usage {
                        obj.insert(
                            "stream_options".to_string(),
                            serde_json::json!({ "include_usage": true }),
                        );
                    }
                    if let Ok(encoded) = serde_json::to_vec(&payload) {
                        body = Bytes::from(encoded);
                    }
                }
            }
            Ok(ProxyBodyParsed::NonObject) => {
                model = state.arbiter.default_model_cached();
            }
            Err(_) => {
                return json_error(
                    &req_headers,
                    StatusCode::BAD_REQUEST,
                    "invalid JSON request body",
                );
            }
        }
    } else {
        model = state.arbiter.default_model_cached();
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
            if is_hop_by_hop_req_header(name, false) {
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
        colab_vlm_lease: None,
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

    let is_sse = is_event_stream_content_type(&resp_headers);
    let stream = InstrumentedStream::new(resp.bytes_stream(), guard, is_sse);

    let mut builder = Response::builder().status(status);
    for (name, val) in &resp_headers {
        if is_hop_by_hop_resp_header(name) {
            continue;
        }
        builder = builder.header(name, val);
    }

    let mut final_resp = builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    cors_headers(&req_headers, final_resp.headers_mut());
    final_resp
}

#[allow(clippy::too_many_arguments)]
async fn proxy_to_colab_vlm(
    state: Arc<AppState>,
    method: Method,
    upstream_path: String,
    req_headers: HeaderMap,
    mut body: Bytes,
    needs_model_rewrite: bool,
    needs_stream_usage: bool,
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
    if needs_model_rewrite || needs_stream_usage {
        let mut payload = match serde_json::from_slice::<serde_json::Value>(&body) {
            Ok(v) => v,
            Err(err) => {
                return json_error(
                    &req_headers,
                    StatusCode::BAD_REQUEST,
                    format!("failed to parse Colab VLM request: {err}"),
                );
            }
        };
        if let Some(obj) = payload.as_object_mut() {
            if needs_model_rewrite {
                obj.insert(
                    "model".to_string(),
                    serde_json::Value::String(upstream_model.clone()),
                );
            }
            if needs_stream_usage {
                obj.insert(
                    "stream_options".to_string(),
                    serde_json::json!({ "include_usage": true }),
                );
            }
        }
        body = match serde_json::to_vec(&payload) {
            Ok(b) => Bytes::from(b),
            Err(err) => {
                return json_error(
                    &req_headers,
                    StatusCode::BAD_REQUEST,
                    format!("failed to encode Colab VLM request: {err}"),
                );
            }
        };
    }

    // Acquire shared Colab VLM GPU lease (mutually exclusive with ComfyUI media runs)
    // and transparently wake Colab VM & load VLM if sleeping/allocating/unloaded.
    let vlm_lease = match state.colab.acquire_vlm_lease().await {
        Ok(lease) => lease,
        Err(err) => {
            return json_error(
                &req_headers,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Colab VLM auto-wake/load failed: {err}"),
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
        if is_hop_by_hop_req_header(name, true) {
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
        colab_vlm_lease: Some(vlm_lease),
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

    let is_sse = is_event_stream_content_type(&resp_headers);
    let stream = InstrumentedStream::new(resp.bytes_stream(), guard, is_sse);

    let mut builder = Response::builder().status(status);
    for (name, val) in &resp_headers {
        if is_hop_by_hop_resp_header(name) {
            continue;
        }
        builder = builder.header(name, val);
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    match state.voice.synthesize(req).await {
        Ok(res) => match tokio::fs::read(&res.artifact_path).await {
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    handle_transcription_multipart(state, headers, multipart).await
}

fn is_colab_dispatch(node: Option<&str>, model: Option<&str>) -> bool {
    if matches!(node, Some("colab" | "colab_gate")) {
        return true;
    }
    node.is_none() && model.is_some_and(|m| m.trim().to_ascii_lowercase().starts_with("colab/"))
}

fn dispatch_image_job(state: &AppState, req: ImageGenRequest) -> anyhow::Result<String> {
    if is_colab_dispatch(req.node.as_deref(), req.model.as_deref()) {
        state.colab.spawn_image_job(req)
    } else if matches!(req.node.as_deref(), Some("mac" | "mac_local" | "mac_mlx")) {
        state.mac_mlx.spawn_image_job(
            req.prompt,
            req.model,
            req.width,
            req.height,
            req.steps.unwrap_or(8),
            req.seed,
        )
    } else {
        state.wsl.spawn_image_job(req)
    }
}

fn dispatch_video_job(state: &AppState, req: VideoGenRequest) -> anyhow::Result<String> {
    if is_colab_dispatch(req.node.as_deref(), req.model.as_deref()) {
        state.colab.spawn_video_job(req)
    } else if matches!(req.node.as_deref(), Some("mac" | "mac_local" | "mac_mlx")) {
        state.mac_mlx.spawn_video_job(
            req.prompt,
            req.model,
            req.width.unwrap_or(1280),
            req.height.unwrap_or(704),
            req.num_frames.unwrap_or(49),
            req.steps.unwrap_or(24),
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    let telemetry = match state.telemetry.fresh_snapshot(Duration::from_secs(2)) {
        Some(snap) => snap,
        None => state.telemetry.collect_once().await,
    };
    let (summary, recent_jobs) = tokio::join!(
        state.ledger.summary_async(),
        state.ledger.list_jobs_async(15, None),
    );
    let summary = summary.ok();
    let recent_jobs = recent_jobs.unwrap_or_default();
    let active_jobs = state.jobs.list_summaries();
    let voices = state.voice.list_voices();

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "default_locale": cfg_snap.server.default_locale,
            "default_model": state.arbiter.default_model_cached(),
            "max_hot": cfg_snap.llm.max_hot,
            "api_key_configured": !cfg_snap.server.api_key.is_empty(),
            "telemetry": telemetry,
            "summary": summary,
            "active_jobs": active_jobs,
            "recent_jobs": recent_jobs,
            "voices_count": voices.len(),
        }),
    )
}

async fn api_overview_charts(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.ledger.overview_charts_async().await {
        Ok(charts) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(charts).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn api_version(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "name": "Mira",
            "version": env!("CARGO_PKG_VERSION"),
            "slogan_zh": MIRA_SLOGAN_ZH,
            "slogan_en": MIRA_SLOGAN_EN,
            "repo": MIRA_REPO_URL,
            "license": "MIT",
        }),
    )
}

async fn api_update_check(
    State(state): State<Arc<AppState>>,
    Query(q): Query<UpdateCheckQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let force = q.force.unwrap_or(false);
    if !force {
        let guard = state.update_cache.read().await;
        if let Some((fetched_at, cached)) = guard.as_ref()
            && fetched_at.elapsed() < UPDATE_CHECK_CACHE_TTL
        {
            return json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::to_value(cached).unwrap_or_default(),
            );
        }
    }
    let result = check_github_release(None).await;
    if result.status != "check_failed" {
        *state.update_cache.write().await = Some((Instant::now(), result.clone()));
    }
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(result).unwrap_or_default(),
    )
}

async fn api_list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let models = state.arbiter.model_snapshots(true).await;
    let max_hot = state.cfg_snapshot().llm.max_hot;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "default_model": state.arbiter.default_model(),
            "max_hot": max_hot,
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
    if !check_access(&state, &headers) {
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
                let pinned_list = state.arbiter.pinned_models();
                let cfg_snapshot = {
                    let mut guard = state.config.write().unwrap();
                    guard.llm.pinned_models = pinned_list.clone();
                    guard.clone()
                };
                if let Err(err) =
                    cfg_snapshot.persist_pinned_models(&state.config_path, &pinned_list)
                {
                    tracing::warn!(error = %err, "failed to persist pinned_models to mira.toml");
                }
                state.telemetry.refresh_widget_snapshot_now().await;
                json_with_cors(
                    &headers,
                    StatusCode::OK,
                    serde_json::json!({
                        "ok": true,
                        "model_id": model_id,
                        "pinned": parsed.pinned,
                        "pinned_models": pinned_list,
                    }),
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
            Ok(released) => {
                state.telemetry.refresh_widget_snapshot_now().await;
                json_with_cors(
                    &headers,
                    StatusCode::OK,
                    serde_json::json!({ "ok": released, "model_id": model_id }),
                )
            }
            Err(err) => json_error(&headers, StatusCode::CONFLICT, err.to_string()),
        },
        "load" => match state.arbiter.manual_load(model_id).await {
            Ok(spec) => {
                state.telemetry.refresh_widget_snapshot_now().await;
                json_with_cors(
                    &headers,
                    StatusCode::OK,
                    serde_json::json!({ "ok": true, "model_id": spec.model_id, "port": spec.port }),
                )
            }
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    let voices = state.voice.list_voices();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "tts_enabled": cfg_snap.voice.tts.enabled,
            "asr_enabled": cfg_snap.voice.asr.enabled,
            "voices": voices,
        }),
    )
}

async fn api_voice_synthesize(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let limit = q.limit.unwrap_or(50);
    let ledger_jobs = state
        .ledger
        .list_jobs_async(limit, q.modality)
        .await
        .unwrap_or_default();
    let active_jobs = state.jobs.list_summaries();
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if tokio::fs::metadata(&dir)
        .await
        .map(|m| m.is_dir())
        .unwrap_or(false)
    {
        if let Err(err) = tokio::fs::remove_dir_all(&dir).await {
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let limit = q.limit.unwrap_or(24).clamp(1, 100);
    let jobs = state
        .ledger
        .list_jobs_async(limit, q.modality)
        .await
        .unwrap_or_default();

    let outputs_dir = state.outputs_dir.clone();
    let items = tokio::task::spawn_blocking(move || {
        let mut items = Vec::new();
        for job in jobs {
            if job.status != "succeeded" {
                continue;
            }
            let dir = outputs_dir.join(&job.id);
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
        items
    })
    .await
    .unwrap_or_default();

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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let workflows = state
        .ledger
        .list_workflows_async(50)
        .await
        .unwrap_or_default();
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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

async fn api_colab_status(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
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

async fn select_local_splash_model(
    state: &AppState,
    explicit_model: Option<&str>,
    purpose: &str,
) -> Result<String, (StatusCode, String)> {
    if let Some(explicit) = explicit_model
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        if state.arbiter.resolve_spec(explicit).is_none() {
            return Err((
                StatusCode::NOT_FOUND,
                format!("unknown local Splash model '{explicit}'"),
            ));
        }
        return Ok(explicit.to_string());
    }
    let snaps = state.arbiter.model_snapshots(false).await;
    if let Some(hot) = snaps
        .into_iter()
        .find(|m| m.state == ResidencyState::Loaded)
    {
        Ok(hot.model_id)
    } else if let Some(def) = state.arbiter.default_model() {
        Ok(def)
    } else {
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            format!("no local Splash models available for {purpose}"),
        ))
    }
}

async fn api_enhance_prompt(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PromptEnhanceRequest>,
) -> Response {
    if !check_access(&state, &headers) {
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

    let chosen_model =
        match select_local_splash_model(&state, req.chat_model.as_deref(), "prompt enhancement")
            .await
        {
            Ok(m) => m,
            Err((code, msg)) => return json_error(&headers, code, msg),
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

async fn api_music_prompt(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MusicPromptRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let idea = req.idea.trim();
    let genre = req
        .genre
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mood = req.mood.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let vocal = req
        .vocal
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let tempo = req
        .tempo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let language = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if idea.is_empty() && genre.is_none() && mood.is_none() && vocal.is_none() && tempo.is_none() {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "idea or at least one style attribute (genre/mood/vocal/tempo) must be provided",
        );
    }

    let instrumental_hint = is_instrumental_hint(vocal, idea);
    let chosen_model =
        match select_local_splash_model(&state, req.chat_model.as_deref(), "music songwriting")
            .await
        {
            Ok(m) => m,
            Err((code, msg)) => return json_error(&headers, code, msg),
        };

    let system_prompt = build_music_songwriter_system(language, instrumental_hint);
    let mut brief_parts = Vec::new();
    if !idea.is_empty() {
        brief_parts.push(format!("Idea / Theme: {idea}"));
    }
    if let Some(g) = genre {
        brief_parts.push(format!("Genre: {g}"));
    }
    if let Some(m) = mood {
        brief_parts.push(format!("Mood: {m}"));
    }
    if let Some(v) = vocal {
        brief_parts.push(format!("Vocal style: {v}"));
    }
    if let Some(t) = tempo {
        brief_parts.push(format!("Tempo: {t}"));
    }
    if let Some(l) = language {
        brief_parts.push(format!("Preferred language: {l}"));
    }
    let user_msg = format!(
        "Compose a cohesive music production prompt and song structure from this brief:\n{}",
        brief_parts.join("\n")
    );
    let fallback_style = brief_parts.join(", ");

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
        "temperature": 0.75,
        "max_tokens": 768,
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
                format!("Splash music songwriting request failed: {err}"),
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
    let (prompt, lyrics, duration_sec, instrumental) =
        parse_music_prompt_response(content, &fallback_style, instrumental_hint);
    let duration_ms = started.elapsed().as_millis() as u64;

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "prompt": prompt,
            "lyrics": lyrics,
            "duration_sec": duration_sec,
            "instrumental": instrumental,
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let opts: ColabWakeOptions = if body.is_empty() {
        ColabWakeOptions::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(err) => {
                return json_error(
                    &headers,
                    StatusCode::BAD_REQUEST,
                    format!("invalid Colab wake request: {err}"),
                );
            }
        }
    };
    match state.colab.wake(opts).await {
        Ok(res) => {
            state.telemetry.refresh_widget_snapshot_now().await;
            json_with_cors(&headers, StatusCode::OK, res)
        }
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_colab_stop(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.colab.stop().await {
        Ok(res) => {
            state.telemetry.refresh_widget_snapshot_now().await;
            json_with_cors(&headers, StatusCode::OK, res)
        }
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_colab_prepare(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.colab.spawn_prepare_job() {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "ok": true,
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn api_catalog(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CatalogQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let resp = catalog::build_unified_catalog(
        &state.catalog,
        &state.arbiter,
        &state.wsl,
        &state.colab,
        q.refresh_wsl.unwrap_or(false),
    )
    .await;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(resp).unwrap_or_default(),
    )
}

async fn api_catalog_add(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CatalogAddRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let entry = match catalog::validate_add_request(&req) {
        Ok(e) => e,
        Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    };
    let saved = match state.catalog.upsert_custom(entry) {
        Ok(s) => s,
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to persist custom model: {err}"),
            );
        }
    };

    let mut job_id: Option<String> = None;
    let mut detail = "User custom model".to_string();

    if req.download_now {
        match saved.node.as_str() {
            "mac_local" => {
                let hf_endpoint = {
                    let guard = state.config.read().unwrap();
                    guard
                        .nodes
                        .get("wsl_cuda")
                        .and_then(|n| n.hf_endpoint.clone())
                        .unwrap_or_else(|| "https://hf-mirror.com".to_string())
                };
                match catalog::spawn_mac_download_job(
                    state.catalog.mac_mlx_cache_dir().to_path_buf(),
                    hf_endpoint,
                    saved.repo_or_url.clone(),
                    Arc::clone(&state.jobs),
                    Arc::clone(&state.ledger),
                ) {
                    Ok(id) => {
                        detail = "Downloading on Mac (ModelScope-first)".to_string();
                        job_id = Some(id);
                    }
                    Err(err) => {
                        return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string());
                    }
                }
            }
            "wsl_cuda" => match state.wsl.spawn_download_job(saved.repo_or_url.clone()) {
                Ok(id) => {
                    detail = "Downloading on WSL CUDA (ModelScope-first)".to_string();
                    job_id = Some(id);
                }
                Err(err) => {
                    return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string());
                }
            },
            "colab" => match state.colab.spawn_prepare_job() {
                Ok(id) => {
                    detail = "Triggered 0-CU Colab GDrive cache sync".to_string();
                    job_id = Some(id);
                }
                Err(_) => {
                    detail = "Registered for Colab. Run POST /api/colab/prepare to sync 0-CU GDrive cache.".to_string();
                }
            },
            _ => {}
        }
    }

    let model_view = CatalogModel {
        id: saved.id,
        name: saved.name,
        node: saved.node,
        modality: saved.modality,
        source: "custom".to_string(),
        repo_or_url: saved.repo_or_url,
        size_gb: None,
        status: "remote".to_string(),
        pinned: false,
        deletable: true,
        default_steps: saved.default_steps,
        default_guidance: saved.default_guidance,
        detail,
    };

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "model": model_view,
            "job_id": job_id,
        }),
    )
}

async fn api_catalog_delete_item(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CatalogDeleteQuery>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }

    let req: CatalogDeleteRequest = if let (Some(node), Some(id)) = (q.node, q.id) {
        CatalogDeleteRequest {
            node,
            id,
            delete_files: q.delete_files.unwrap_or(false),
        }
    } else if !body.is_empty() {
        match serde_json::from_slice::<CatalogDeleteRequest>(&body) {
            Ok(v) => v,
            Err(err) => {
                return json_error(
                    &headers,
                    StatusCode::BAD_REQUEST,
                    format!("invalid catalog delete body: {err}"),
                );
            }
        }
    } else {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "missing required 'node' and 'id' query parameters or JSON body",
        );
    };

    let node = match catalog::normalize_catalog_node(&req.node) {
        Ok(n) => n,
        Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    };
    let id = match catalog::validate_catalog_item_id(&req.id) {
        Ok(v) => v,
        Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    };

    let removed_custom = match state.catalog.remove_custom(node, &id) {
        Ok(r) => r,
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to update models.json: {err}"),
            );
        }
    };

    let mut deleted_files = false;
    if req.delete_files {
        match node {
            "mac_local" => match state.catalog.delete_mac_mlx_files(&id) {
                Ok(d) => deleted_files = d,
                Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
            },
            "wsl_cuda" => match state.wsl.delete_cached_model(&id).await {
                Ok(d) => deleted_files = d,
                Err(err) => return json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
            },
            "colab" => {
                // Never delete remote Google Drive checkpoints from Mira API
                deleted_files = false;
            }
            _ => {}
        }
    }

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "node": node,
            "id": id,
            "removed_custom": removed_custom,
            "deleted_files": deleted_files,
        }),
    )
}

async fn api_wsl_probe(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.wsl.unload_warm_worker().await {
        Ok(snap) => {
            state.telemetry.refresh_widget_snapshot_now().await;
            json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::to_value(snap).unwrap_or_default(),
            )
        }
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_wsl_cache(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CacheQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if q.prune == Some(true) {
        return json_error(
            &headers,
            StatusCode::METHOD_NOT_ALLOWED,
            "use POST /api/wsl/cache to prune remote cache",
        );
    }
    match state.wsl.inspect_cache(false).await {
        Ok(report) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(report).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

async fn api_wsl_cache_prune(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_access(&state, &headers) {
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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let rx: broadcast::Receiver<_> = state.telemetry.subscribe();
    let initial = match state.telemetry.fresh_snapshot(Duration::from_secs(2)) {
        Some(snap) => snap,
        None => state.telemetry.collect_once().await,
    };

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
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.ledger.summary_async().await {
        Ok(summary) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(summary).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

enum ByteRangeParse {
    None,
    Valid(u64, u64),
    Unsatisfiable,
}

fn parse_single_byte_range(headers: &HeaderMap, total_len: u64) -> ByteRangeParse {
    let Some(raw) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) else {
        return ByteRangeParse::None;
    };
    let trimmed = raw.trim();
    let Some(spec) = trimmed
        .strip_prefix("bytes=")
        .or_else(|| trimmed.strip_prefix("BYTES="))
    else {
        return ByteRangeParse::None;
    };
    // Only handle single byte-range specs (ignore multi-range cleanly as full response)
    if spec.contains(',') {
        return ByteRangeParse::None;
    }
    let Some((start_s, end_s)) = spec.trim().split_once('-') else {
        return ByteRangeParse::Unsatisfiable;
    };
    if total_len == 0 {
        return ByteRangeParse::Unsatisfiable;
    }
    let start_s = start_s.trim();
    let end_s = end_s.trim();
    if start_s.is_empty() {
        // Suffix byte range: bytes=-N
        let Ok(suffix) = end_s.parse::<u64>() else {
            return ByteRangeParse::Unsatisfiable;
        };
        if suffix == 0 {
            return ByteRangeParse::Unsatisfiable;
        }
        let start = total_len.saturating_sub(suffix);
        return ByteRangeParse::Valid(start, total_len - 1);
    }
    let Ok(start) = start_s.parse::<u64>() else {
        return ByteRangeParse::Unsatisfiable;
    };
    if start >= total_len {
        return ByteRangeParse::Unsatisfiable;
    }
    let end = if end_s.is_empty() {
        total_len - 1
    } else {
        let Ok(e) = end_s.parse::<u64>() else {
            return ByteRangeParse::Unsatisfiable;
        };
        if e < start {
            return ByteRangeParse::Unsatisfiable;
        }
        e.min(total_len - 1)
    };
    ByteRangeParse::Valid(start, end)
}

async fn serve_file_streaming(
    path: &StdPath,
    content_type: Option<HeaderValue>,
    content_disposition: Option<HeaderValue>,
    req_headers: &HeaderMap,
) -> Response {
    let Ok(mut file) = tokio::fs::File::open(path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(meta) = file.metadata().await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let total_len = meta.len();

    match parse_single_byte_range(req_headers, total_len) {
        ByteRangeParse::Unsatisfiable => {
            let mut resp = StatusCode::RANGE_NOT_SATISFIABLE.into_response();
            if let Ok(hv) = HeaderValue::from_str(&format!("bytes */{total_len}")) {
                resp.headers_mut().insert(header::CONTENT_RANGE, hv);
            }
            resp.headers_mut()
                .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            cors_headers(req_headers, resp.headers_mut());
            resp
        }
        ByteRangeParse::Valid(start, end) => {
            if file.seek(SeekFrom::Start(start)).await.is_err() {
                return StatusCode::INTERNAL_SERVER_ERROR.into_response();
            }
            let chunk_len = end - start + 1;
            let stream = ReaderStream::with_capacity(file.take(chunk_len), 64 * 1024);
            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
            if let Some(ct) = content_type {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            if let Some(cd) = content_disposition {
                resp.headers_mut().insert(header::CONTENT_DISPOSITION, cd);
            }
            resp.headers_mut()
                .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            if let Ok(hv) = HeaderValue::from_str(&format!("bytes {start}-{end}/{total_len}")) {
                resp.headers_mut().insert(header::CONTENT_RANGE, hv);
            }
            if let Ok(hv) = HeaderValue::from_str(&chunk_len.to_string()) {
                resp.headers_mut().insert(header::CONTENT_LENGTH, hv);
            }
            cors_headers(req_headers, resp.headers_mut());
            resp
        }
        ByteRangeParse::None => {
            let stream = ReaderStream::with_capacity(file, 64 * 1024);
            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = StatusCode::OK;
            if let Some(ct) = content_type {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            if let Some(cd) = content_disposition {
                resp.headers_mut().insert(header::CONTENT_DISPOSITION, cd);
            }
            resp.headers_mut()
                .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            if let Ok(hv) = HeaderValue::from_str(&total_len.to_string()) {
                resp.headers_mut().insert(header::CONTENT_LENGTH, hv);
            }
            cors_headers(req_headers, resp.headers_mut());
            resp
        }
    }
}

async fn api_serve_artifact(
    State(state): State<Arc<AppState>>,
    Path((job_id, filename)): Path<(String, String)>,
    Query(q): Query<ArtifactQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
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
    let Ok(canon_root) = tokio::fs::canonicalize(&state.outputs_dir).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(canon_src) = tokio::fs::canonicalize(&src_path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let is_regular_file = tokio::fs::metadata(&canon_src)
        .await
        .map(|m| m.is_file())
        .unwrap_or(false);
    if !canon_src.starts_with(&canon_root) || !is_regular_file {
        return StatusCode::FORBIDDEN.into_response();
    }

    if let Some(raw_fmt) = q.format.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let Some(fmt) = AudioExportFormat::parse(raw_fmt) else {
            return json_error(
                &headers,
                StatusCode::BAD_REQUEST,
                format!("unsupported format '{raw_fmt}'; allowed: flac, mp3, m4a, wav"),
            );
        };
        let src_ext = canon_src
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
            canon_src.clone()
        } else {
            let stem = canon_src
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("audio");
            let cached = job_dir.join(format!("{stem}.{}", fmt.ext()));
            if !tokio::fs::try_exists(&cached).await.unwrap_or(false) {
                // Singleflight per (job_id, stem, format) prevents duplicate concurrent ffmpeg runs.
                let lock = {
                    let mut locks = state.transcode_locks.lock();
                    locks.retain(|_, v| Arc::strong_count(v) > 1);
                    Arc::clone(
                        locks
                            .entry((job_id.clone(), stem.to_string(), fmt.ext()))
                            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
                    )
                };
                let _flight_guard = lock.lock().await;
                if !tokio::fs::try_exists(&cached).await.unwrap_or(false) {
                    let tmp = job_dir.join(format!(
                        ".transcode-{}.{}",
                        &Uuid::new_v4().to_string()[..8],
                        fmt.ext()
                    ));
                    let mut cmd = Command::new(resolve_ffmpeg_bin());
                    cmd.args(["-y", "-v", "error", "-i"])
                        .arg(&canon_src)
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
                        if !tokio::fs::try_exists(&cached).await.unwrap_or(false) {
                            return json_error(
                                &headers,
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("failed to commit transcoded audio: {err}"),
                            );
                        }
                    }
                }
            }
            cached
        };

        let safe_stem: String = job_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        let dl_name = if safe_stem.is_empty() {
            format!("audio.{}", fmt.ext())
        } else {
            format!("{safe_stem}.{}", fmt.ext())
        };
        let disposition =
            HeaderValue::from_str(&format!("attachment; filename=\"{dl_name}\"")).ok();
        return serve_file_streaming(
            &target_path,
            Some(HeaderValue::from_static(fmt.mime())),
            disposition,
            &headers,
        )
        .await;
    }

    let mime = mime_guess::from_path(&canon_src).first_or_octet_stream();
    serve_file_streaming(
        &canon_src,
        HeaderValue::from_str(mime.as_ref()).ok(),
        None,
        &headers,
    )
    .await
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

pub(crate) fn is_instrumental_hint(vocal: Option<&str>, idea: &str) -> bool {
    let matches_kw = |s: &str| {
        let low = s.to_ascii_lowercase();
        low.contains("instrumental")
            || low.contains("no vocal")
            || low.contains("no vocals")
            || s.contains("纯音乐")
            || s.contains("无人声")
            || s.contains("器乐")
    };
    if let Some(v) = vocal {
        return matches_kw(v);
    }
    matches_kw(idea)
}

pub(crate) fn build_music_songwriter_system(
    language: Option<&str>,
    instrumental_hint: bool,
) -> String {
    let lang_rule = match language.map(|l| l.trim().to_ascii_lowercase()) {
        Some(ref l) if l.starts_with("zh") => {
            "Write `prompt` as a cohesive, vivid music-production style description (English or concise bilingual studio tags covering genre, instruments, rhythm/BPM feel, vocal timbre, and mix atmosphere). Write `lyrics` in natural, singable Mandarin Chinese (or Cantonese if requested in vocal/idea)."
        }
        Some(ref l) if l.starts_with("en") => {
            "Write `prompt` as a cohesive English music-production style description covering genre, instrumentation, tempo/BPM feel, vocal tone, and production texture. Write `lyrics` in natural, singable English."
        }
        _ => {
            "Write `prompt` as a cohesive music-production style description covering genre, instrumentation, tempo/BPM feel, vocal tone, and mix texture. Match `lyrics` language to the user's idea (Chinese if Chinese, English if English)."
        }
    };
    let structure_rule = if instrumental_hint {
        "This track is INSTRUMENTAL: set \"instrumental\": true and \"lyrics\": \"\", focusing `prompt` on rich instrumental arrangement, melody lead, rhythm, dynamics, and sonic space."
    } else {
        "Set \"instrumental\": false and craft complete, singable structured `lyrics` using section markers `[Intro]`, `[Verse]`, `[Chorus]`, `[Bridge]`, and `[Outro]` with natural phrasing and rhythm."
    };

    format!(
        "You are an expert AI music producer and songwriter crafting inputs for neural music generation.\n\
         {lang_rule}\n\
         {structure_rule}\n\
         Choose \"duration_sec\" as either 30 or 60 (prefer 60 for full multi-section songs with lyrics, 30 for short instrumental loops).\n\
         Output STRICTLY a single JSON object with keys \"prompt\" (string), \"lyrics\" (string), \"duration_sec\" (30 or 60), and \"instrumental\" (boolean), with no markdown fences or extra commentary."
    )
}

pub(crate) fn parse_music_prompt_response(
    raw: &str,
    fallback_style: &str,
    instrumental_hint: bool,
) -> (String, String, u32, bool) {
    let stripped = if let Some(end) = raw.find("</think>") {
        &raw[end + "</think>".len()..]
    } else {
        raw
    };
    let mut cleaned = stripped.trim();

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

    let normalize_duration = |raw_dur: Option<u64>, instrumental: bool, has_lyrics: bool| -> u32 {
        match raw_dur {
            Some(d) if d <= 45 => 30,
            Some(_) => 60,
            None => {
                if !instrumental && has_lyrics {
                    60
                } else {
                    30
                }
            }
        }
    };

    let try_parse = |candidate: &str| -> Option<(String, String, u32, bool)> {
        let val = serde_json::from_str::<serde_json::Value>(candidate).ok()?;
        let prompt = val
            .get("prompt")
            .or_else(|| val.get("style"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())?
            .to_string();
        let raw_lyrics = val
            .get("lyrics")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let instrumental = val
            .get("instrumental")
            .and_then(|v| v.as_bool())
            .unwrap_or(instrumental_hint || raw_lyrics.is_empty());
        let lyrics = if instrumental {
            String::new()
        } else {
            raw_lyrics
        };
        let raw_dur = val
            .get("duration_sec")
            .or_else(|| val.get("duration"))
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.round() as u64)));
        let duration_sec = normalize_duration(raw_dur, instrumental, !lyrics.is_empty());
        Some((prompt, lyrics, duration_sec, instrumental))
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
    if instrumental_hint {
        let style = if plain.is_empty() {
            fallback_style.to_string()
        } else {
            plain.to_string()
        };
        (style, String::new(), 30, true)
    } else if plain.contains("[Verse") || plain.contains("[Chorus") {
        (fallback_style.to_string(), plain.to_string(), 60, false)
    } else {
        let style = if plain.is_empty() {
            fallback_style.to_string()
        } else {
            plain.to_string()
        };
        (style, String::new(), 30, true)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedSemver {
    major: u64,
    minor: u64,
    patch: u64,
    pre: Option<Vec<String>>,
}

fn parse_semver(raw: &str) -> Option<ParsedSemver> {
    let trimmed = raw.trim().trim_start_matches('v').trim_start_matches('V');
    let without_build = trimmed.split('+').next().unwrap_or(trimmed);
    let (core, pre_str) = match without_build.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (without_build, None),
    };
    let mut nums = core.split('.');
    let major = nums.next()?.parse::<u64>().ok()?;
    let minor = nums.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = nums.next().unwrap_or("0").parse::<u64>().ok()?;
    let pre = pre_str
        .filter(|s| !s.is_empty())
        .map(|s| s.split('.').map(|id| id.to_string()).collect());
    Some(ParsedSemver {
        major,
        minor,
        patch,
        pre,
    })
}

fn cmp_prerelease(a: &[String], b: &[String]) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    for (ia, ib) in a.iter().zip(b.iter()) {
        let ord = match (ia.parse::<u64>(), ib.parse::<u64>()) {
            (Ok(na), Ok(nb)) => na.cmp(&nb),
            (Ok(_), Err(_)) => Ordering::Less,
            (Err(_), Ok(_)) => Ordering::Greater,
            (Err(_), Err(_)) => ia.cmp(ib),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

pub fn is_newer_version(current: &str, latest: &str) -> bool {
    use std::cmp::Ordering;
    let (Some(cur), Some(lat)) = (parse_semver(current), parse_semver(latest)) else {
        let c = current.trim().trim_start_matches(['v', 'V']);
        let l = latest.trim().trim_start_matches(['v', 'V']);
        return !l.is_empty() && l != c;
    };
    match (cur.major, cur.minor, cur.patch).cmp(&(lat.major, lat.minor, lat.patch)) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => match (&cur.pre, &lat.pre) {
            (None, None) => false,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (Some(a), Some(b)) => cmp_prerelease(a, b) == Ordering::Less,
        },
    }
}

fn shared_github_release_client(no_proxy: bool) -> &'static reqwest::Client {
    static DEFAULT_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    static NO_PROXY_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    let slot = if no_proxy {
        &NO_PROXY_CLIENT
    } else {
        &DEFAULT_CLIENT
    };
    slot.get_or_init(|| {
        let mut builder = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .user_agent(concat!("mira/", env!("CARGO_PKG_VERSION")));
        if no_proxy {
            builder = builder.no_proxy();
        }
        builder
            .build()
            .expect("failed to build shared GitHub release HTTP client")
    })
}

pub async fn check_github_release(api_url_override: Option<&str>) -> UpdateCheckResult {
    let current = env!("CARGO_PKG_VERSION").to_string();
    let url = api_url_override.unwrap_or(MIRA_RELEASES_API_URL);
    let client = shared_github_release_client(api_url_override.is_some());

    let resp = match client
        .get(url)
        .header(header::ACCEPT, "application/vnd.github+json")
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            return UpdateCheckResult {
                current,
                latest: None,
                update_available: false,
                up_to_date: false,
                release_url: MIRA_RELEASES_PAGE_URL.to_string(),
                release_notes: Some(format!("network error: {err}")),
                status: "check_failed".to_string(),
            };
        }
    };

    let status_code = resp.status();
    if status_code == StatusCode::NOT_FOUND {
        return UpdateCheckResult {
            current,
            latest: None,
            update_available: false,
            up_to_date: true,
            release_url: MIRA_RELEASES_PAGE_URL.to_string(),
            release_notes: None,
            status: "no_releases".to_string(),
        };
    }
    if !status_code.is_success() {
        return UpdateCheckResult {
            current,
            latest: None,
            update_available: false,
            up_to_date: false,
            release_url: MIRA_RELEASES_PAGE_URL.to_string(),
            release_notes: Some(format!("GitHub API returned HTTP {}", status_code.as_u16())),
            status: "check_failed".to_string(),
        };
    }

    let body: serde_json::Value = match resp.json().await {
        Ok(v) => v,
        Err(err) => {
            return UpdateCheckResult {
                current,
                latest: None,
                update_available: false,
                up_to_date: false,
                release_url: MIRA_RELEASES_PAGE_URL.to_string(),
                release_notes: Some(format!("invalid release JSON: {err}")),
                status: "check_failed".to_string(),
            };
        }
    };

    let raw_tag = body
        .get("tag_name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .unwrap_or("");
    let latest_clean = raw_tag.trim_start_matches(['v', 'V']).to_string();
    if latest_clean.is_empty() {
        return UpdateCheckResult {
            current,
            latest: None,
            update_available: false,
            up_to_date: true,
            release_url: MIRA_RELEASES_PAGE_URL.to_string(),
            release_notes: None,
            status: "no_releases".to_string(),
        };
    }

    let release_url = body
        .get("html_url")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(MIRA_RELEASES_PAGE_URL)
        .to_string();
    let release_notes = body
        .get("body")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            if s.chars().count() > 2000 {
                let truncated: String = s.chars().take(2000).collect();
                format!("{truncated}…")
            } else {
                s.to_string()
            }
        });

    let update_available = is_newer_version(&current, &latest_clean);
    UpdateCheckResult {
        current,
        latest: Some(latest_clean),
        update_available,
        up_to_date: !update_available,
        release_url,
        release_notes,
        status: if update_available {
            "update_available".to_string()
        } else {
            "up_to_date".to_string()
        },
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

    #[test]
    fn colab_dispatch_requires_explicit_node_or_prefix() {
        assert!(!is_colab_dispatch(None, None));
        assert!(!is_colab_dispatch(None, Some("wsl/minimax-h3-image")));
        assert!(!is_colab_dispatch(None, Some("wsl/minimax-h3-video")));
        assert!(!is_colab_dispatch(
            Some("wsl_cuda"),
            Some("colab/minimax-h3-image")
        ));
        assert!(is_colab_dispatch(Some("colab"), None));
        assert!(is_colab_dispatch(Some("colab_gate"), None));
        assert!(is_colab_dispatch(None, Some("colab/minimax-h3-video")));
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
        let voice = VoiceManager::new(Arc::clone(&live_config), Arc::clone(&ledger));
        let wsl = WslRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            Arc::clone(&telemetry),
        );
        let mac_mlx = MacMlxRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&arbiter),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        );
        let colab = ColabClient::new(
            Arc::clone(&live_config),
            Arc::clone(&telemetry),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            outputs_dir.clone(),
        );
        let catalog = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));

        let state = Arc::new(AppState {
            config_path: cfg_path.clone(),
            config: live_config,
            session_token: AppState::new_session_token(),
            outputs_dir: outputs_dir.clone(),
            arbiter,
            ledger,
            telemetry,
            jobs,
            voice,
            wsl,
            mac_mlx,
            colab,
            catalog,
            update_cache: Arc::new(tokio::sync::RwLock::new(None)),
            transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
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
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(bad_fmt.status(), StatusCode::BAD_REQUEST);

        let has_ffmpeg = std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_ok_and(|o| o.status.success());
        let flac_resp = client
            .get(format!(
                "{base}/api/artifacts/mus-test01/track.wav?format=flac"
            ))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        if has_ffmpeg {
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
        } else {
            assert_eq!(flac_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        }

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn semver_comparison_handles_prerelease_and_tags() {
        assert!(is_newer_version("0.1.0-alpha.2", "0.1.0-alpha.3"));
        assert!(is_newer_version("0.1.0-alpha.2", "v0.1.0-alpha.10"));
        assert!(is_newer_version("0.1.0-alpha.2", "0.1.0-beta.1"));
        assert!(is_newer_version("0.1.0-alpha.2", "0.1.0"));
        assert!(is_newer_version("0.1.0", "0.2.0"));
        assert!(!is_newer_version("0.1.0-alpha.2", "0.1.0-alpha.2"));
        assert!(!is_newer_version("0.1.0", "0.1.0-alpha.9"));
        assert!(!is_newer_version("0.2.0", "0.1.9"));
    }

    #[test]
    fn parses_music_songwriter_response_cleanly() {
        let fenced = "<think>drafting</think>\n```json\n{\"prompt\":\"Dreamy city pop, warm Rhodes piano, crisp snare, airy female vocal, 108 BPM\",\"lyrics\":\"[Intro]\\nNeon rain\\n[Verse]\\nWalking through Tokyo nights\\n[Chorus]\\nHold the starlight\",\"duration_sec\":58,\"instrumental\":false}\n```";
        let (prompt, lyrics, dur, inst) = parse_music_prompt_response(fenced, "fallback", false);
        assert!(prompt.contains("Dreamy city pop"));
        assert!(lyrics.contains("[Chorus]"));
        assert_eq!(dur, 60);
        assert!(!inst);

        assert!(is_instrumental_hint(Some("纯音乐"), ""));
        let (_, inst_lyrics, inst_dur, is_inst) = parse_music_prompt_response(
            r#"{"prompt":"Ambient synth pad and cello","lyrics":"ignored","duration_sec":32,"instrumental":true}"#,
            "fallback",
            true,
        );
        assert!(is_inst);
        assert!(inst_lyrics.is_empty());
        assert_eq!(inst_dur, 30);
    }

    #[tokio::test]
    async fn github_release_check_handles_404_and_newer_semver() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mode = Arc::new(AtomicUsize::new(0));
        let mode_clone = Arc::clone(&mode);
        let mock_app = Router::new().route(
            "/releases/latest",
            get(move || {
                let m = mode_clone.load(Ordering::SeqCst);
                async move {
                    match m {
                        0 => (
                            StatusCode::NOT_FOUND,
                            Json(serde_json::json!({ "message": "Not Found" })),
                        ),
                        1 => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "tag_name": "v9.9.9",
                                "html_url": "https://github.com/Surfire/Mira/releases/tag/v9.9.9",
                                "body": "New release"
                            })),
                        ),
                        _ => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "tag_name": format!("v{}", env!("CARGO_PKG_VERSION")),
                                "html_url": "https://github.com/Surfire/Mira/releases/tag/current",
                                "body": "Same release"
                            })),
                        ),
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });
        let url = format!("http://{addr}/releases/latest");

        let r404 = check_github_release(Some(&url)).await;
        assert_eq!(r404.status, "no_releases");
        assert!(r404.up_to_date);
        assert!(!r404.update_available);

        mode.store(1, Ordering::SeqCst);
        let r_new = check_github_release(Some(&url)).await;
        assert_eq!(r_new.status, "update_available");
        assert!(r_new.update_available);
        assert!(!r_new.up_to_date);
        assert_eq!(r_new.latest.as_deref(), Some("9.9.9"));

        mode.store(2, Ordering::SeqCst);
        let r_same = check_github_release(Some(&url)).await;
        assert_eq!(r_same.status, "up_to_date");
        assert!(r_same.up_to_date);
        assert!(!r_same.update_available);

        srv.abort();
    }

    #[tokio::test]
    async fn colab_vlm_always_visible_and_transparently_auto_wakes_and_proxies() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MockGateState {
            stage: std::sync::Mutex<String>,
            vlm_state: std::sync::Mutex<String>,
            status_calls: AtomicUsize,
            wake_calls: AtomicUsize,
            vlm_load_calls: AtomicUsize,
            chat_calls: AtomicUsize,
            last_wake_body: std::sync::Mutex<Option<serde_json::Value>>,
        }
        let gate_state = Arc::new(MockGateState {
            stage: std::sync::Mutex::new("sleeping".to_string()),
            vlm_state: std::sync::Mutex::new("unloaded".to_string()),
            status_calls: AtomicUsize::new(0),
            wake_calls: AtomicUsize::new(0),
            vlm_load_calls: AtomicUsize::new(0),
            chat_calls: AtomicUsize::new(0),
            last_wake_body: std::sync::Mutex::new(None),
        });

        let gs_status = Arc::clone(&gate_state);
        let gs_wake = Arc::clone(&gate_state);
        let gs_load = Arc::clone(&gate_state);
        let gs_chat = Arc::clone(&gate_state);

        let mock_gate = Router::new()
            .route(
                "/_gate/status",
                get(move || {
                    let gs = Arc::clone(&gs_status);
                    async move {
                        gs.status_calls.fetch_add(1, Ordering::SeqCst);
                        let mut st = gs.stage.lock().unwrap();
                        let cur = st.clone();
                        // Advance allocating -> ready on next status poll
                        if *st == "allocating" {
                            *st = "ready".to_string();
                        }
                        let vs = gs.vlm_state.lock().unwrap().clone();
                        Json(serde_json::json!({
                            "state": cur,
                            "profile": "minimax-h3-studio",
                            "vlm": {
                                "model": "qwen3.8-27b-heretic",
                                "context": 131072,
                                "state": vs
                            }
                        }))
                    }
                }),
            )
            .route(
                "/_gate/wake",
                post(move |Json(body): Json<serde_json::Value>| {
                    let gs = Arc::clone(&gs_wake);
                    async move {
                        gs.wake_calls.fetch_add(1, Ordering::SeqCst);
                        *gs.last_wake_body.lock().unwrap() = Some(body);
                        *gs.stage.lock().unwrap() = "allocating".to_string();
                        (
                            StatusCode::ACCEPTED,
                            Json(serde_json::json!({ "joined": false, "state": "allocating" })),
                        )
                    }
                }),
            )
            .route(
                "/_gate/vlm/load",
                post(move || {
                    let gs = Arc::clone(&gs_load);
                    async move {
                        gs.vlm_load_calls.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        *gs.vlm_state.lock().unwrap() = "ready".to_string();
                        Json(serde_json::json!({
                            "model": "qwen3.8-27b-heretic",
                            "context": 131072,
                            "state": "ready"
                        }))
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |Json(body): Json<serde_json::Value>| {
                    let gs = Arc::clone(&gs_chat);
                    async move {
                        gs.chat_calls.fetch_add(1, Ordering::SeqCst);
                        let model = body["model"].as_str().unwrap_or("").to_string();
                        Json(serde_json::json!({
                            "id": "chatcmpl-mock",
                            "object": "chat.completion",
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": "hello from colab 27b" },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12 }
                        }))
                    }
                }),
            );

        let gate_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gate_addr = gate_listener.local_addr().unwrap();
        let gate_server = tokio::spawn(async move {
            let _ = axum::serve(gate_listener, mock_gate).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-colab-e2e-{}", Uuid::new_v4()));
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
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: "colab_gate".to_string(),
                base_url: Some(format!("http://{gate_addr}")),
                accelerator_order: Some(vec!["G4".to_string(), "A100".to_string()]),
                fallback_timeout_secs: Some(45),
                idle_timeout_min: Some(10),
                ..Default::default()
            },
        );

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let live_config = Arc::new(RwLock::new(cfg.clone()));
        let telemetry = TelemetryHub::new(Arc::clone(&arbiter), Arc::clone(&ledger), false, true);
        let jobs = JobRegistry::new();
        let voice = VoiceManager::new(Arc::clone(&live_config), Arc::clone(&ledger));
        let wsl = WslRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            Arc::clone(&telemetry),
        );
        let mac_mlx = MacMlxRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&arbiter),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        );
        let colab = ColabClient::new_with_poll_interval(
            Arc::clone(&live_config),
            Arc::clone(&telemetry),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            outputs_dir.clone(),
            Duration::from_millis(15),
        );
        let catalog = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));

        let state = Arc::new(AppState {
            config_path: cfg_path.clone(),
            config: live_config,
            session_token: AppState::new_session_token(),
            outputs_dir,
            arbiter,
            ledger,
            telemetry,
            jobs,
            voice,
            wsl,
            mac_mlx,
            colab,
            catalog,
            update_cache: Arc::new(tokio::sync::RwLock::new(None)),
            transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        });

        let mira_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mira_addr = mira_listener.local_addr().unwrap();
        let app = build_router(state);
        let mira_server = tokio::spawn(async move {
            let _ = axum::serve(mira_listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{mira_addr}");

        // 1. GET /v1/models lists colab/qwen3.8-27b-heretic with on_demand: true and ZERO gate I/O
        let models_resp: serde_json::Value = client
            .get(format!("{base}/v1/models"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(gate_state.status_calls.load(Ordering::SeqCst), 0);
        let heretic = models_resp["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == "colab/qwen3.8-27b-heretic")
            .expect("colab/qwen3.8-27b-heretic must always be listed when colab node is enabled");
        assert_eq!(heretic["owned_by"], "colab-vlm");
        assert_eq!(heretic["on_demand"], true);

        // 2. GET /api/version & GET /api/overview/charts respond cleanly
        let ver: serde_json::Value = client
            .get(format!("{base}/api/version"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ver["name"], "Mira");
        assert_eq!(ver["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(ver["slogan_zh"], MIRA_SLOGAN_ZH);
        assert_eq!(ver["slogan_en"], MIRA_SLOGAN_EN);
        assert_eq!(ver["license"], "MIT");

        let charts: serde_json::Value = client
            .get(format!("{base}/api/overview/charts"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(charts["memory_series"].is_array());
        assert!(charts["llm_series"].is_array());
        assert!(charts["modality_counts"].is_array());

        // 2b. GET /api/nodes exposes Colab priority, fallback timeout & idle timeout
        let nodes_json: serde_json::Value = client
            .get(format!("{base}/api/nodes"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let colab_view = nodes_json["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["id"] == "colab")
            .unwrap();
        assert_eq!(
            colab_view["accelerator_order"],
            serde_json::json!(["G4", "A100"])
        );
        assert_eq!(colab_view["fallback_timeout_secs"], 45);
        assert_eq!(colab_view["idle_timeout_min"], 10);

        // 2c. POST /api/prompts/music rejects empty brief with 400
        let empty_music = client
            .post(format!("{base}/api/prompts/music"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({ "idea": "   " }))
            .send()
            .await
            .unwrap();
        assert_eq!(empty_music.status(), StatusCode::BAD_REQUEST);

        // 3. Fire two concurrent /v1/chat/completions requests while Colab is sleeping:
        //    wake_lock must serialize so wake and vlm/load each fire ONCE and both requests succeed!
        let req_body = serde_json::json!({
            "model": "colab/qwen3.8-27b-heretic",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": false
        });
        let (r1, r2) = tokio::join!(
            client
                .post(format!("{base}/v1/chat/completions"))
                .bearer_auth(&cfg.server.api_key)
                .json(&req_body)
                .send(),
            client
                .post(format!("{base}/v1/chat/completions"))
                .bearer_auth(&cfg.server.api_key)
                .json(&req_body)
                .send(),
        );
        let r1 = r1.unwrap();
        let r2 = r2.unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        assert_eq!(r2.status(), StatusCode::OK);
        let j1: serde_json::Value = r1.json().await.unwrap();
        let j2: serde_json::Value = r2.json().await.unwrap();
        assert_eq!(j1["model"], "qwen3.8-27b-heretic");
        assert_eq!(
            j1["choices"][0]["message"]["content"],
            "hello from colab 27b"
        );
        assert_eq!(
            j2["choices"][0]["message"]["content"],
            "hello from colab 27b"
        );

        assert_eq!(gate_state.wake_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gate_state.vlm_load_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gate_state.chat_calls.load(Ordering::SeqCst), 2);
        let wake_body = gate_state.last_wake_body.lock().unwrap().clone().unwrap();
        assert_eq!(
            wake_body["accelerator_order"],
            serde_json::json!(["G4", "A100"])
        );
        assert_eq!(wake_body["fallback_timeout_secs"], 45);
        assert_eq!(wake_body["idle_timeout_min"], 10);

        // 4. After auto-wake + VLM load, GET /v1/models reflects on_demand: false
        let models_after: serde_json::Value = client
            .get(format!("{base}/v1/models"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let heretic_after = models_after["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == "colab/qwen3.8-27b-heretic")
            .unwrap();
        assert_eq!(heretic_after["on_demand"], false);

        mira_server.abort();
        gate_server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn colab_comfyui_image_and_video_dispatch_and_catalog_crud_work_end_to_end() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MockComfyGate {
            stage: std::sync::Mutex<String>,
            vlm_state: std::sync::Mutex<String>,
            wake_calls: AtomicUsize,
            vlm_sleep_calls: AtomicUsize,
            upload_calls: AtomicUsize,
            prompts: std::sync::Mutex<std::collections::HashMap<String, serde_json::Value>>,
        }
        let gate = Arc::new(MockComfyGate {
            stage: std::sync::Mutex::new("sleeping".to_string()),
            vlm_state: std::sync::Mutex::new("ready".to_string()),
            wake_calls: AtomicUsize::new(0),
            vlm_sleep_calls: AtomicUsize::new(0),
            upload_calls: AtomicUsize::new(0),
            prompts: std::sync::Mutex::new(std::collections::HashMap::new()),
        });

        let g_status = Arc::clone(&gate);
        let g_wake = Arc::clone(&gate);
        let g_sleep = Arc::clone(&gate);
        let g_upload = Arc::clone(&gate);
        let g_prompt = Arc::clone(&gate);
        let g_hist = Arc::clone(&gate);

        let mock_gate = Router::new()
            .route(
                "/_gate/status",
                get(move || {
                    let g = Arc::clone(&g_status);
                    async move {
                        let mut st = g.stage.lock().unwrap();
                        let cur = st.clone();
                        if *st == "allocating" {
                            *st = "ready".to_string();
                        }
                        let vs = g.vlm_state.lock().unwrap().clone();
                        Json(serde_json::json!({
                            "state": cur,
                            "profile": "minimax-h3-studio",
                            "accelerator": "A100",
                            "models": { "on_demand": [], "fetching": [], "fetch_error": "" },
                            "vlm": { "model": "qwen3.8-27b-heretic", "context": 131072, "state": vs }
                        }))
                    }
                }),
            )
            .route(
                "/_gate/profiles",
                get(|| async {
                    Json(serde_json::json!({
                        "default": "minimax-h3-studio",
                        "profiles": [{
                            "id": "minimax-h3-studio",
                            "workflows": [{ "id": "image-t2i", "title": "MiniMax H3 Image", "size_gb": 45.18 }]
                        }]
                    }))
                }),
            )
            .route(
                "/_gate/wake",
                post(move |Json(_body): Json<serde_json::Value>| {
                    let g = Arc::clone(&g_wake);
                    async move {
                        g.wake_calls.fetch_add(1, Ordering::SeqCst);
                        *g.stage.lock().unwrap() = "allocating".to_string();
                        (StatusCode::ACCEPTED, Json(serde_json::json!({ "state": "allocating" })))
                    }
                }),
            )
            .route(
                "/_gate/vlm/sleep",
                post(move || {
                    let g = Arc::clone(&g_sleep);
                    async move {
                        g.vlm_sleep_calls.fetch_add(1, Ordering::SeqCst);
                        *g.vlm_state.lock().unwrap() = "sleeping".to_string();
                        Json(serde_json::json!({ "state": "sleeping" }))
                    }
                }),
            )
            .route("/system_stats", get(|| async { Json(serde_json::json!({ "system": {} })) }))
            .route(
                "/object_info/CLIPLoader",
                get(|| async {
                    Json(serde_json::json!({
                        "CLIPLoader": {
                            "input": {
                                "required": {
                                    "clip_name": [[crate::colab::H3_CLIP_INT8]]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/upload/image",
                post(move |_body: Bytes| {
                    let g = Arc::clone(&g_upload);
                    async move {
                        g.upload_calls.fetch_add(1, Ordering::SeqCst);
                        Json(serde_json::json!({ "name": "uploaded_ref.png", "subfolder": "" }))
                    }
                }),
            )
            .route(
                "/prompt",
                post(move |Json(body): Json<serde_json::Value>| {
                    let g = Arc::clone(&g_prompt);
                    async move {
                        let pid = body["prompt_id"].as_str().unwrap_or("p1").to_string();
                        g.prompts.lock().unwrap().insert(pid.clone(), body);
                        Json(serde_json::json!({ "prompt_id": pid }))
                    }
                }),
            )
            .route(
                "/history/{prompt_id}",
                get(move |Path(pid): Path<String>| {
                    let g = Arc::clone(&g_hist);
                    async move {
                        let map = g.prompts.lock().unwrap();
                        if let Some(sub) = map.get(&pid) {
                            let is_video = sub["partial_execution_targets"]
                                .as_array()
                                .is_some_and(|a| a.iter().any(|x| x == "92"));
                            let (nid, fname) = if is_video {
                                ("92", "out_00001.mp4")
                            } else {
                                ("9", "out_00001.png")
                            };
                            Json(serde_json::json!({
                                pid: {
                                    "status": { "status_str": "success" },
                                    "outputs": {
                                        nid: {
                                            "images": [{
                                                "filename": fname,
                                                "subfolder": "",
                                                "type": "output"
                                            }]
                                        }
                                    }
                                }
                            }))
                        } else {
                            Json(serde_json::json!({}))
                        }
                    }
                }),
            )
            .route(
                "/view",
                get(|| async {
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, HeaderValue::from_static("application/octet-stream"))],
                        b"\x89PNG\r\n\x1a\nmock-media-bytes".to_vec(),
                    )
                }),
            );

        let gate_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gate_addr = gate_listener.local_addr().unwrap();
        let gate_server = tokio::spawn(async move {
            let _ = axum::serve(gate_listener, mock_gate).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-p3-e2e-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let outputs_dir = dir.join("outputs");
        std::fs::create_dir_all(&outputs_dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "test-p3-key".to_string();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().to_string();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().to_string();
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_COLAB_GATE.to_string(),
                base_url: Some(format!("http://{gate_addr}")),
                model_cache_dir: Some(dir.join("colab-state").to_string_lossy().to_string()),
                accelerator_order: Some(vec!["A100".to_string()]),
                fallback_timeout_secs: Some(30),
                idle_timeout_min: Some(10),
                ..Default::default()
            },
        );
        std::fs::create_dir_all(dir.join("colab-state")).unwrap();

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let live_config = Arc::new(RwLock::new(cfg.clone()));
        let telemetry = TelemetryHub::new(Arc::clone(&arbiter), Arc::clone(&ledger), false, true);
        let jobs = JobRegistry::new();
        let voice = VoiceManager::new(Arc::clone(&live_config), Arc::clone(&ledger));
        let wsl = WslRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            Arc::clone(&telemetry),
        );
        let mac_mlx = MacMlxRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&arbiter),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        );
        let colab = ColabClient::new_with_poll_interval(
            Arc::clone(&live_config),
            Arc::clone(&telemetry),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            outputs_dir.clone(),
            Duration::from_millis(10),
        );
        let catalog = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));
        let state = Arc::new(AppState {
            config_path: cfg_path,
            config: live_config,
            session_token: AppState::new_session_token(),
            outputs_dir: outputs_dir.clone(),
            arbiter,
            ledger,
            telemetry,
            jobs,
            voice,
            wsl,
            mac_mlx,
            colab,
            catalog,
            update_cache: Arc::new(tokio::sync::RwLock::new(None)),
            transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. Dispatch Colab Image T2I -> auto-wakes, sleeps VLM, detects A100 INT8 CLIP, writes PNG + metadata
        let img_res: serde_json::Value = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "colab",
                "model": "colab/minimax-h3-image",
                "prompt": "editorial ceramic teacup in morning sunlight",
                "width": 1024,
                "height": 1024,
                "steps": 6
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let img_job_id = img_res["job_id"].as_str().unwrap().to_string();

        for _ in 0..80 {
            let st: serde_json::Value = client
                .get(format!("{base}/api/jobs/{img_job_id}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if st["status"] == "succeeded" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(gate.wake_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gate.vlm_sleep_calls.load(Ordering::SeqCst), 1);
        assert!(outputs_dir.join(&img_job_id).join("output.png").is_file());
        let img_meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(outputs_dir.join(&img_job_id).join("metadata.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(img_meta["node"], "colab");
        assert_eq!(img_meta["accelerator"], "A100");
        assert_eq!(img_meta["clip_encoder"], crate::colab::H3_CLIP_INT8);

        // 2. Dispatch Colab Sulphur-3 I2V with base64 reference image
        let vid_res: serde_json::Value = client
            .post(format!("{base}/api/videos/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "colab",
                "model": "colab/sulphur-3",
                "prompt": "ocean waves at golden hour with gentle surf audio",
                "width": 1280,
                "height": 704,
                "num_frames": 121,
                "steps": 8,
                "input_image_base64": "data:image/png;base64,iVBORw0KGgo="
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let vid_job_id = vid_res["job_id"].as_str().unwrap().to_string();
        for _ in 0..80 {
            let st: serde_json::Value = client
                .get(format!("{base}/api/jobs/{vid_job_id}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if st["status"] == "succeeded" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(gate.upload_calls.load(Ordering::SeqCst), 1);
        assert!(outputs_dir.join(&vid_job_id).join("output.mp4").is_file());
        assert!(outputs_dir.join(&vid_job_id).join("ref.png").is_file());
        let vid_meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(outputs_dir.join(&vid_job_id).join("metadata.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(vid_meta["model"], "colab/sulphur-3");
        assert_eq!(vid_meta["has_input_image"], true);
        assert_eq!(vid_meta["num_frames"], 124);

        // 3. Unified Model Catalog CRUD + validation
        let add_bad = client
            .post(format!("{base}/api/catalog/add"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "wsl_cuda",
                "modality": "image",
                "repo_or_url": "../evil;rm -rf /",
                "download_now": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(add_bad.status(), StatusCode::BAD_REQUEST);

        let add_ok: serde_json::Value = client
            .post(format!("{base}/api/catalog/add"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "wsl_cuda",
                "modality": "image",
                "repo_or_url": "black-forest-labs/FLUX.1-schnell",
                "name": "FLUX.1 Schnell",
                "default_steps": 4,
                "default_guidance": 0.0,
                "download_now": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(add_ok["ok"], true);
        assert_eq!(add_ok["model"]["id"], "black-forest-labs/FLUX.1-schnell");

        let cat: serde_json::Value = client
            .get(format!("{base}/api/catalog"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cat["summary"]["custom_count"], 1);
        assert!(
            cat["models"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["id"] == "black-forest-labs/FLUX.1-schnell" && m["source"] == "custom")
        );

        let del_ok: serde_json::Value = client
            .delete(format!(
                "{base}/api/catalog/item?node=wsl_cuda&id=black-forest-labs/FLUX.1-schnell&delete_files=false"
            ))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(del_ok["ok"], true);
        assert_eq!(del_ok["removed_custom"], true);

        let cat_after: serde_json::Value = client
            .get(format!("{base}/api/catalog"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cat_after["summary"]["custom_count"], 0);

        server.abort();
        gate_server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn zero_trust_local_boundary_blocks_bypass_cors_csrf_and_symlink_escape() {
        assert!(is_loopback_host("127.0.0.1:8003"));
        assert!(is_loopback_host("localhost:8003"));
        assert!(is_loopback_host("[::1]:8003"));
        assert!(!is_loopback_host("localhost.evil.com:8003"));
        assert!(!is_loopback_host("127.0.0.1.evil.com"));

        assert!(is_valid_loopback_origin("http://127.0.0.1:8003"));
        assert!(is_valid_loopback_origin("http://localhost:8003"));
        assert!(is_valid_loopback_origin("http://[::1]:8003"));
        assert!(!is_valid_loopback_origin("http://localhost.evil.com"));
        assert!(!is_valid_loopback_origin("https://attacker.example"));

        let dir = std::env::temp_dir().join(format!("mira-sec-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        let job_dir = outputs_dir.join("job-sec1");
        std::fs::create_dir_all(&job_dir).unwrap();
        let ok_file = job_dir.join("ok.txt");
        std::fs::write(&ok_file, b"hello").unwrap();
        let outside_secret = dir.join("secret.txt");
        std::fs::write(&outside_secret, b"TOP_SECRET").unwrap();
        #[cfg(unix)]
        {
            let _ = std::os::unix::fs::symlink(&outside_secret, job_dir.join("escape.txt"));
        }

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-secret-unit-key".to_string();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let live_config = Arc::new(RwLock::new(cfg.clone()));
        let telemetry = TelemetryHub::new(Arc::clone(&arbiter), Arc::clone(&ledger), false, false);
        let jobs = JobRegistry::new();
        let voice = VoiceManager::new(Arc::clone(&live_config), Arc::clone(&ledger));
        let wsl = WslRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            Arc::clone(&telemetry),
        );
        let mac_mlx = MacMlxRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&arbiter),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        );
        let colab = ColabClient::new(
            Arc::clone(&live_config),
            Arc::clone(&telemetry),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            outputs_dir.clone(),
        );
        let catalog = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));
        let state = Arc::new(AppState {
            config_path: dir.join("mira.toml"),
            config: live_config,
            session_token: AppState::new_session_token(),
            outputs_dir: outputs_dir.clone(),
            arbiter,
            ledger,
            telemetry,
            jobs,
            voice,
            wsl,
            mac_mlx,
            colab,
            catalog,
            update_cache: Arc::new(tokio::sync::RwLock::new(None)),
            transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. Unauthenticated /api/*, /api/artifacts/*, /v1/models rejected with 401
        assert_eq!(
            client
                .get(format!("{base}/api/version"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            client
                .get(format!("{base}/api/artifacts/job-sec1/ok.txt"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            client
                .get(format!("{base}/v1/models"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );

        // 2. Forged localhost.evil.com Origin must NOT be reflected in CORS and must be 401
        let evil = client
            .get(format!("{base}/api/nodes"))
            .header(header::ORIGIN, "http://localhost.evil.com")
            .send()
            .await
            .unwrap();
        assert_eq!(evil.status(), StatusCode::UNAUTHORIZED);
        assert!(
            evil.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .is_none()
        );

        // 3. GET / on loopback sets HttpOnly SameSite=Strict session cookie & CSP header
        let idx = client.get(format!("{base}/")).send().await.unwrap();
        assert_eq!(idx.status(), StatusCode::OK);
        assert!(idx.headers().get(header::CONTENT_SECURITY_POLICY).is_some());
        let set_cookie = idx
            .headers()
            .get(header::SET_COOKIE)
            .and_then(|v| v.to_str().ok())
            .expect("GET / on loopback must set session cookie")
            .to_string();
        assert!(set_cookie.contains("HttpOnly"));
        assert!(set_cookie.contains("SameSite=Strict"));
        let cookie_pair = set_cookie.split(';').next().unwrap().to_string();

        // 4. Valid loopback session cookie grants seamless WebUI access to /api/*, /v1/models, /api/artifacts/*
        let ver_cookie = client
            .get(format!("{base}/api/version"))
            .header(header::COOKIE, &cookie_pair)
            .send()
            .await
            .unwrap();
        assert_eq!(ver_cookie.status(), StatusCode::OK);
        let models_cookie = client
            .get(format!("{base}/v1/models"))
            .header(header::COOKIE, &cookie_pair)
            .send()
            .await
            .unwrap();
        assert_eq!(models_cookie.status(), StatusCode::OK);
        let art_cookie = client
            .get(format!("{base}/api/artifacts/job-sec1/ok.txt"))
            .header(header::COOKIE, &cookie_pair)
            .send()
            .await
            .unwrap();
        assert_eq!(art_cookie.status(), StatusCode::OK);

        // 5. Session cookie with attacker Origin (CSRF) or Host (DNS Rebinding) is rejected with 401
        let csrf = client
            .get(format!("{base}/api/version"))
            .header(header::COOKIE, &cookie_pair)
            .header(header::ORIGIN, "http://localhost.evil.com")
            .send()
            .await
            .unwrap();
        assert_eq!(csrf.status(), StatusCode::UNAUTHORIZED);

        let rebind = client
            .get(format!("{base}/api/version"))
            .header(header::COOKIE, &cookie_pair)
            .header(header::HOST, "attacker.example:8003")
            .send()
            .await
            .unwrap();
        assert_eq!(rebind.status(), StatusCode::UNAUTHORIZED);

        // 6. GET /api/wsl/cache?prune=true rejected with 405
        let get_prune = client
            .get(format!("{base}/api/wsl/cache?prune=true"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(get_prune.status(), StatusCode::METHOD_NOT_ALLOWED);

        // 7. Symlink escaping outputs_dir rejected with 403 Forbidden
        #[cfg(unix)]
        {
            let escape = client
                .get(format!("{base}/api/artifacts/job-sec1/escape.txt"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap();
            assert_eq!(escape.status(), StatusCode::FORBIDDEN);
        }

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zero_dom_proxy_head_detects_vision_and_validates_model() {
        let text_only = br#"{"model":"org/m1","stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"none","messages":[{"role":"user","content":"please explain image_url format"}]}"#;
        let ProxyBodyParsed::Object(head) = serde_json::from_slice(text_only).unwrap() else {
            panic!("expected object");
        };
        assert_eq!(head.model, ModelField::Valid("org/m1".into()));
        assert_eq!(head.stream, Some(true));
        assert!(head.has_stream_options);
        assert!(head.has_reasoning_effort);
        assert!(
            !head.has_vision,
            "plain text mentioning image_url must not trigger vision modality"
        );

        let vision_req = br#"{"model":"org/vlm","messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}"#;
        let ProxyBodyParsed::Object(vhead) = serde_json::from_slice(vision_req).unwrap() else {
            panic!("expected object");
        };
        assert!(vhead.has_vision);
        assert!(!vhead.has_stream_options);
        assert!(!vhead.has_reasoning_effort);

        let bad_model = br#"{"model":123,"messages":[]}"#;
        let ProxyBodyParsed::Object(bhead) = serde_json::from_slice(bad_model).unwrap() else {
            panic!("expected object");
        };
        assert_eq!(bhead.model, ModelField::InvalidType);
    }

    #[tokio::test]
    async fn instrumented_stream_measures_first_content_delta_and_extracts_usage_on_drop() {
        assert!(!sse_line_has_content_delta(": keepalive"));
        assert!(!sse_line_has_content_delta(""));
        assert!(!sse_line_has_content_delta("data: [DONE]"));
        assert!(!sse_line_has_content_delta(
            r#"data: {"choices":[{"delta":{"role":"assistant","content":""}}]}"#
        ));
        assert!(sse_line_has_content_delta(
            r#"data: {"choices":[{"delta":{"reasoning_content":"think"}}]}"#
        ));
        assert!(sse_line_has_content_delta(
            r#"data: {"choices":[{"delta":{"content":"hello"}}]}"#
        ));

        let dir = std::env::temp_dir().join(format!("mira-stream-drop-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();

        let chunks: Vec<Result<Bytes, reqwest::Error>> = vec![
            Ok(Bytes::from_static(b": keepalive\n\n")),
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            )),
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n",
            )),
            Ok(Bytes::from_static(
                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":34}}\n\n",
            )),
            // Unconsumed trailing chunk to simulate mid-stream client disconnect
            Ok(Bytes::from_static(b"data: [DONE]\n\n")),
        ];
        let guard = InflightGuard {
            arbiter: None,
            colab_vlm_lease: None,
            ledger: Arc::clone(&ledger),
            node: MAC_LOCAL_ID.to_string(),
            model: "test/model".to_string(),
            modality: "chat".to_string(),
            started: Instant::now(),
            created_at: Utc::now().to_rfc3339(),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            status_ok: true,
            released: false,
        };
        let mut stream = InstrumentedStream::new(futures_util::stream::iter(chunks), guard, true);
        // Consume keepalive + role-only frame -> TTFT must still be None
        let _ = stream.next().await;
        assert!(stream.guard.ttft_ms.is_none());
        let _ = stream.next().await;
        assert!(stream.guard.ttft_ms.is_none());
        // Consume first non-empty content delta -> TTFT recorded
        let _ = stream.next().await;
        assert!(stream.guard.ttft_ms.is_some());
        // Consume usage chunk, then DROP stream before EOF!
        let _ = stream.next().await;
        drop(stream);

        tokio::time::sleep(Duration::from_millis(80)).await;
        let jobs = ledger.list_jobs_async(10, None).await.unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].prompt_tokens, Some(12));
        assert_eq!(jobs[0].completion_tokens, Some(34));
        assert!(jobs[0].ttft_ms.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn artifact_range_streaming_supports_206_partial_content_and_416() {
        let dir = std::env::temp_dir().join(format!("mira-range-test-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        let job_dir = outputs_dir.join("job-range-1");
        std::fs::create_dir_all(&job_dir).unwrap();
        let payload: Vec<u8> = (0u8..100u8).collect();
        std::fs::write(job_dir.join("clip.bin"), &payload).unwrap();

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
        let voice = VoiceManager::new(Arc::clone(&live_config), Arc::clone(&ledger));
        let wsl = WslRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            Arc::clone(&telemetry),
        );
        let mac_mlx = MacMlxRunner::new(
            Arc::clone(&live_config),
            Arc::clone(&arbiter),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        );
        let colab = ColabClient::new(
            Arc::clone(&live_config),
            Arc::clone(&telemetry),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            outputs_dir.clone(),
        );
        let catalog = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));
        let state = Arc::new(AppState {
            config_path: cfg_path,
            config: live_config,
            session_token: AppState::new_session_token(),
            outputs_dir: outputs_dir.clone(),
            arbiter,
            ledger,
            telemetry,
            jobs,
            voice,
            wsl,
            mac_mlx,
            colab,
            catalog,
            update_cache: Arc::new(tokio::sync::RwLock::new(None)),
            transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{addr}/api/artifacts/job-range-1/clip.bin");

        // Auth boundary still enforced
        let unauth = client.get(&url).send().await.unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Full 200 OK with Accept-Ranges: bytes
        let full = client
            .get(&url)
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(full.status(), StatusCode::OK);
        assert_eq!(
            full.headers()
                .get(header::ACCEPT_RANGES)
                .and_then(|v| v.to_str().ok()),
            Some("bytes")
        );
        assert_eq!(full.bytes().await.unwrap().as_ref(), payload.as_slice());

        // Bounded byte range -> 206 Partial Content
        let r1 = client
            .get(&url)
            .bearer_auth(&cfg.server.api_key)
            .header(header::ORIGIN, "http://127.0.0.1:8003")
            .header(header::RANGE, "bytes=10-25")
            .send()
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            r1.headers()
                .get(header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok()),
            Some("bytes 10-25/100")
        );
        assert_eq!(
            r1.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://127.0.0.1:8003")
        );
        assert_eq!(r1.bytes().await.unwrap().as_ref(), &payload[10..=25]);

        // Open-ended byte range -> 206
        let r2 = client
            .get(&url)
            .bearer_auth(&cfg.server.api_key)
            .header(header::RANGE, "bytes=90-")
            .send()
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            r2.headers()
                .get(header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok()),
            Some("bytes 90-99/100")
        );
        assert_eq!(r2.bytes().await.unwrap().as_ref(), &payload[90..]);

        // Suffix byte range -> 206
        let r3 = client
            .get(&url)
            .bearer_auth(&cfg.server.api_key)
            .header(header::RANGE, "bytes=-5")
            .send()
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            r3.headers()
                .get(header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok()),
            Some("bytes 95-99/100")
        );
        assert_eq!(r3.bytes().await.unwrap().as_ref(), &payload[95..]);

        // Out-of-bounds range -> 416 Range Not Satisfiable
        let r416 = client
            .get(&url)
            .bearer_auth(&cfg.server.api_key)
            .header(header::RANGE, "bytes=200-300")
            .send()
            .await
            .unwrap();
        assert_eq!(r416.status(), StatusCode::RANGE_NOT_SATISFIABLE);
        assert_eq!(
            r416.headers()
                .get(header::CONTENT_RANGE)
                .and_then(|v| v.to_str().ok()),
            Some("bytes */100")
        );

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
