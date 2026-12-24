mod api_catalog;
mod api_eval;
mod api_media;
mod api_models;
mod api_nodes;
mod api_prompts;
mod api_system;
pub(crate) mod artifacts;
pub(crate) mod asr_stream;
mod auth;
mod error;
pub(crate) mod priority_gate;
mod proxy_llm;
pub(crate) mod vision_cache;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::middleware;
use axum::routing::{delete, get, post, put};
use tracing::info;
use uuid::Uuid;

use crate::arbiter::Arbiter;
use crate::catalog::{self, CatalogStore};
use crate::colab::ColabClient;
use crate::config::{MiraConfig, expand_tilde};
use crate::jobs::JobRegistry;
use crate::ledger::Ledger;
use crate::mac_mlx::MacMlxRunner;
use crate::nodes;
use crate::telemetry::TelemetryHub;
use crate::voice::VoiceManager;
use crate::web;
use crate::wsl::WslRunner;

pub use api_eval::EvalRunRequest;
pub use api_system::{
    MIRA_RELEASES_API_URL, MIRA_RELEASES_PAGE_URL, MIRA_REPO_URL, MIRA_SLOGAN_EN, MIRA_SLOGAN_ZH,
    UpdateCheckResult, check_github_release, is_newer_version,
};
pub use artifacts::ArtifactResolutionCache;
pub use auth::{SESSION_COOKIE_NAME, is_loopback_host, is_valid_loopback_origin};
pub use error::MiraError;
pub use priority_gate::InteractivePriorityGate;
pub use vision_cache::VisionByteCache;

const DEFAULT_CONTROL_BODY_LIMIT: usize = 16 * 1024 * 1024;
const LARGE_MEDIA_BODY_LIMIT: usize = 160 * 1024 * 1024;

pub type TranscodeLockMap =
    Arc<parking_lot::Mutex<HashMap<(String, String, &'static str), Arc<tokio::sync::Mutex<()>>>>>;

pub struct AppState {
    pub config_path: PathBuf,
    pub config: Arc<RwLock<MiraConfig>>,
    /// Serializes all `mira.toml` read-modify-write persistence (`persist_pinned_models`, `persist_llm_gpu_share`, & `persist_nodes`)
    /// so concurrent config mutations can never lose updates.
    pub config_write_lock: Arc<tokio::sync::Mutex<()>>,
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
    pub fetch_inflight: Arc<parking_lot::Mutex<HashSet<String>>>,
    pub vision_cache: Arc<vision_cache::VisionByteCache>,
    pub priority_gate: Arc<priority_gate::InteractivePriorityGate>,
    pub artifact_cache: Arc<artifacts::ArtifactResolutionCache>,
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

    pub async fn persist_pinned_models_serialized(
        &self,
        pinned_list: Vec<String>,
    ) -> anyhow::Result<()> {
        let _guard = self.config_write_lock.lock().await;
        let cfg_snapshot = {
            let mut cfg_guard = self.config.write().unwrap();
            cfg_guard.llm.pinned_models = pinned_list.clone();
            cfg_guard.clone()
        };
        let path = self.config_path.clone();
        tokio::task::spawn_blocking(move || {
            cfg_snapshot.persist_pinned_models(&path, &pinned_list)
        })
        .await??;
        Ok(())
    }

    pub async fn persist_llm_gpu_share_serialized(&self, gpu_share: u8) -> anyhow::Result<()> {
        let _guard = self.config_write_lock.lock().await;
        let cfg_snapshot = {
            let mut cfg_guard = self.config.write().unwrap();
            cfg_guard.llm.gpu_share = Some(gpu_share);
            cfg_guard.clone()
        };
        let path = self.config_path.clone();
        tokio::task::spawn_blocking(move || cfg_snapshot.persist_llm_gpu_share(&path, gpu_share))
            .await??;
        Ok(())
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let api_router = Router::new()
        .route("/overview", get(api_system::api_overview))
        .route("/overview/charts", get(api_system::api_overview_charts))
        .route("/version", get(api_system::api_version))
        .route("/update/check", get(api_system::api_update_check))
        .route(
            "/nodes",
            get(api_nodes::api_list_nodes).post(api_nodes::api_create_node),
        )
        .route("/nodes/probe", post(api_nodes::api_probe_draft_node))
        .route(
            "/nodes/{id}",
            put(api_nodes::api_update_node).delete(api_nodes::api_delete_node),
        )
        .route("/nodes/{id}/probe", post(api_nodes::api_probe_saved_node))
        .route("/models", get(api_models::api_list_models))
        .route("/models/default", post(api_models::api_set_default_model))
        .route("/models/{*id_action}", post(api_models::api_model_action))
        .route(
            "/llm/gpu-share",
            get(api_models::api_get_gpu_share).post(api_models::api_set_gpu_share),
        )
        .route(
            "/catalog",
            get(api_catalog::api_catalog).post(api_catalog::api_catalog_add),
        )
        .route("/catalog/add", post(api_catalog::api_catalog_add))
        .route("/catalog/import", post(api_catalog::api_catalog_import))
        .route(
            "/catalog/download-preview",
            post(api_catalog::api_catalog_download_preview),
        )
        .route("/catalog/download", post(api_catalog::api_catalog_download))
        .route(
            "/catalog/download/{job_id}/pause",
            post(api_catalog::api_catalog_download_pause),
        )
        .route(
            "/catalog/download/{job_id}/resume",
            post(api_catalog::api_catalog_download_resume),
        )
        .route(
            "/catalog/download/{job_id}/retry",
            post(api_catalog::api_catalog_download_retry),
        )
        .route(
            "/catalog/delete-plan",
            post(api_catalog::api_catalog_delete_plan),
        )
        .route(
            "/catalog/delete-execute",
            post(api_catalog::api_catalog_delete_execute),
        )
        .route(
            "/catalog/item",
            delete(api_catalog::api_catalog_delete_item),
        )
        .route("/eval/run", post(api_eval::api_eval_run))
        .route("/eval/runs", get(api_eval::api_eval_runs))
        .route("/eval/runs/{id}", get(api_eval::api_eval_get_run))
        .route("/eval/compare", post(api_eval::api_eval_compare))
        .route(
            "/voices",
            get(api_media::api_list_voices).post(api_media::api_create_voice),
        )
        .route(
            "/voices/{id}",
            put(api_media::api_update_voice).delete(api_media::api_delete_voice),
        )
        .route(
            "/voices/{id}/styles",
            post(api_media::api_upsert_voice_style)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/voices/{id}/styles/{style_id}",
            delete(api_media::api_delete_voice_style),
        )
        .route(
            "/voices/{id}/styles/{style_id}/audio",
            get(api_media::api_serve_voice_style_audio),
        )
        .route("/voice/synthesize", post(api_media::api_voice_synthesize))
        .route(
            "/voice/transcribe",
            post(api_media::api_voice_transcribe)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route("/voice/unload", post(api_media::api_voice_unload))
        .route("/jobs", get(api_media::api_list_jobs))
        .route(
            "/jobs/{id}",
            get(api_media::api_get_job).delete(api_media::api_delete_job),
        )
        .route("/jobs/{id}/events", get(api_media::api_job_events))
        .route("/jobs/{id}/cancel", post(api_media::api_cancel_job))
        .route("/jobs/{id}/fetch", post(api_media::api_fetch_job))
        .route("/gallery", get(api_media::api_gallery))
        .route(
            "/workflows",
            get(api_media::api_list_workflows)
                .post(api_media::api_run_workflow)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/images/generate",
            post(api_media::api_generate_image)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/videos/generate",
            post(api_media::api_generate_video)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route("/music/generate", post(api_media::api_generate_music))
        .route("/prompts/enhance", post(api_prompts::api_enhance_prompt))
        .route("/prompts/music", post(api_prompts::api_music_prompt))
        .route("/colab/status", get(api_nodes::api_colab_status))
        .route("/colab/workflows", get(api_nodes::api_colab_workflows))
        .route(
            "/colab/vlm/{action}",
            post(api_nodes::api_colab_vlm_action).get(api_nodes::api_colab_vlm_get),
        )
        .route("/colab/wake", post(api_nodes::api_colab_wake))
        .route("/colab/stop", post(api_nodes::api_colab_stop))
        .route("/colab/prepare", post(api_nodes::api_colab_prepare))
        .route("/wsl/probe", get(api_nodes::api_wsl_probe))
        .route("/wsl/unload", post(api_nodes::api_wsl_unload))
        .route(
            "/wsl/cache",
            get(api_nodes::api_wsl_cache).post(api_nodes::api_wsl_cache_prune),
        )
        .route("/telemetry/stream", get(api_system::api_telemetry_stream))
        .route("/ledger/summary", get(api_system::api_ledger_summary))
        .route(
            "/artifacts/{job_id}/{filename}",
            get(artifacts::api_serve_artifact),
        )
        .route("/i18n/{locale}", get(web::serve_locale))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            auth::api_cors_auth_middleware,
        ));

    let v1_router = Router::new()
        .route(
            "/",
            post(proxy_llm::v1_chat_alias).layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/chat/completions",
            post(proxy_llm::v1_proxy_handler)
                .get(proxy_llm::v1_proxy_handler)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/chat/prefill",
            post(proxy_llm::v1_chat_prefill)
                .get(proxy_llm::v1_chat_prefill)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/vision/cache",
            post(vision_cache::v1_vision_cache)
                .layer(DefaultBodyLimit::max(DEFAULT_CONTROL_BODY_LIMIT)),
        )
        .route("/models", get(api_models::v1_models))
        .route("/models/{*id}", get(api_models::v1_get_model))
        .route("/audio/speech", post(api_media::v1_audio_speech))
        .route(
            "/audio/transcriptions",
            post(api_media::v1_audio_transcriptions)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/audio/transcriptions/stream",
            get(asr_stream::v1_audio_transcriptions_stream),
        )
        .route("/audio/music", post(api_media::v1_audio_music))
        .route(
            "/images/generations",
            post(api_media::v1_images_generations)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/videos/generations",
            post(api_media::v1_videos_generations)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/workflows/run",
            post(api_media::v1_workflows_run).layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .route(
            "/{*rest}",
            post(proxy_llm::v1_proxy_handler)
                .get(proxy_llm::v1_proxy_handler)
                .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT)),
        )
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            auth::v1_cors_auth_middleware,
        ));

    let v1_slash_router = Router::new()
        .route(
            "/v1/",
            post(proxy_llm::v1_chat_alias).options(auth::cors_preflight),
        )
        .layer(DefaultBodyLimit::max(LARGE_MEDIA_BODY_LIMIT))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            auth::v1_cors_auth_middleware,
        ));

    Router::new()
        .route("/", get(web::serve_index))
        .route("/assets/{*path}", get(web::serve_asset))
        .route("/health", get(api_system::health_handler))
        .merge(v1_slash_router)
        .nest("/v1", v1_router)
        .nest("/api", api_router)
        .layer(DefaultBodyLimit::max(DEFAULT_CONTROL_BODY_LIMIT))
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
    let custom_models_path = config_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join("models.json"))
        .unwrap_or_else(catalog::default_custom_models_path);
    let catalog = CatalogStore::new(custom_models_path, catalog::default_mac_mlx_cache_dir());

    telemetry.spawn_background();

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
        config_write_lock: Arc::new(tokio::sync::Mutex::new(())),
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
        fetch_inflight: Arc::new(parking_lot::Mutex::new(HashSet::new())),
        vision_cache: Arc::new(vision_cache::VisionByteCache::default()),
        priority_gate: Arc::new(priority_gate::InteractivePriorityGate::new()),
        artifact_cache: Arc::new(artifacts::ArtifactResolutionCache::default()),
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

#[cfg(test)]
mod tests {
    use std::path::Path as StdPath;

    use axum::Json;
    use axum::extract::Path;
    use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
    use axum::response::IntoResponse;
    use bytes::Bytes;
    use chrono::Utc;
    use futures_util::StreamExt;

    use super::api_media::is_colab_dispatch;
    use super::api_prompts::{
        build_prompt_enhancer_system, is_instrumental_hint, parse_enhanced_prompt_response,
        parse_music_prompt_response,
    };
    use super::artifacts::{AudioExportFormat, pick_primary_media_file};
    use super::proxy_llm::{
        InflightGuard, InstrumentedStream, ModelField, ProxyBodyParsed, is_hop_by_hop_req_header,
        probe_messages_has_vision, probe_messages_str_has_vision, rewrite_top_level_json,
        sse_line_has_content_delta,
    };
    use super::*;
    use crate::config::NodeConfig;
    use crate::nodes::{KIND_COLAB_GATE, MAC_LOCAL_ID};

    pub(super) fn make_test_state(
        dir: &StdPath,
        cfg: MiraConfig,
        cfg_path: PathBuf,
        poll_interval: Option<Duration>,
    ) -> Arc<AppState> {
        let outputs_dir = expand_tilde(&cfg.storage.outputs_dir);
        let _ = std::fs::create_dir_all(&outputs_dir);
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        arbiter.set_logs_dir(dir.join("logs"));
        let live_config = Arc::new(RwLock::new(cfg.clone()));
        let colab_enabled = nodes::has_enabled_colab_gate(&cfg);
        let wsl_enabled = nodes::has_enabled_remote_ssh(&cfg);
        let telemetry = TelemetryHub::new(
            Arc::clone(&arbiter),
            Arc::clone(&ledger),
            wsl_enabled,
            colab_enabled,
        );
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
        let colab = match poll_interval {
            Some(iv) => ColabClient::new_with_poll_interval(
                Arc::clone(&live_config),
                Arc::clone(&telemetry),
                Arc::clone(&jobs),
                Arc::clone(&ledger),
                outputs_dir.clone(),
                iv,
            ),
            None => ColabClient::new(
                Arc::clone(&live_config),
                Arc::clone(&telemetry),
                Arc::clone(&jobs),
                Arc::clone(&ledger),
                outputs_dir.clone(),
            ),
        };
        let catalog = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));
        Arc::new(AppState {
            config_path: cfg_path,
            config: live_config,
            config_write_lock: Arc::new(tokio::sync::Mutex::new(())),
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
            fetch_inflight: Arc::new(parking_lot::Mutex::new(HashSet::new())),
            vision_cache: Arc::new(vision_cache::VisionByteCache::default()),
            priority_gate: Arc::new(priority_gate::InteractivePriorityGate::new()),
            artifact_cache: Arc::new(artifacts::ArtifactResolutionCache::default()),
        })
    }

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

    #[test]
    fn mira_error_formats_openai_compatible_structured_envelope() {
        let err = MiraError::not_found("model 'ghost' not found")
            .with_code("model_not_found")
            .with_hint("Use GET /v1/models");
        let val = err.to_json_value();
        assert_eq!(val["error"]["message"], "model 'ghost' not found");
        assert_eq!(val["error"]["type"], "not_found_error");
        assert_eq!(val["error"]["code"], "model_not_found");
        assert_eq!(val["error"]["retryable"], false);
        assert_eq!(val["error"]["hint"], "Use GET /v1/models");

        let transient = MiraError::service_unavailable("engine cold");
        let tv = transient.to_json_value();
        assert_eq!(tv["error"]["retryable"], true);
        assert_eq!(tv["error"]["type"], "service_unavailable");
        assert_eq!(tv["error"]["code"], "service_unavailable");
        assert!(tv["error"]["hint"].is_string());
    }

    fn write_tiny_wav(path: &StdPath) {
        let num_samples: u32 = 1600;
        let data_size = num_samples * 2;
        let riff_size = 36 + data_size;
        let mut buf = Vec::with_capacity(44 + data_size as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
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
        std::fs::write(&cfg_path, include_str!("../../mira.example.toml")).unwrap();

        let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), cfg_path.clone(), None);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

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

        let bad_vlm = client
            .post(format!("{base}/api/colab/vlm/bogus"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(bad_vlm.status(), StatusCode::BAD_REQUEST);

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
        std::fs::write(&cfg_path, include_str!("../../mira.example.toml")).unwrap();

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

        let state = make_test_state(&dir, cfg.clone(), cfg_path, Some(Duration::from_millis(15)));

        let mira_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mira_addr = mira_listener.local_addr().unwrap();
        let app = build_router(state);
        let mira_server = tokio::spawn(async move {
            let _ = axum::serve(mira_listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{mira_addr}");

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

        // GET /v1/models/{*id} returns Colab model object with ZERO cold-start and ZERO gate calls
        let single_model: serde_json::Value = client
            .get(format!("{base}/v1/models/colab/qwen3.8-27b-heretic"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(single_model["id"], "colab/qwen3.8-27b-heretic");
        assert_eq!(single_model["object"], "model");
        assert_eq!(gate_state.status_calls.load(Ordering::SeqCst), 0);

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

        let empty_music = client
            .post(format!("{base}/api/prompts/music"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({ "idea": "   " }))
            .send()
            .await
            .unwrap();
        assert_eq!(empty_music.status(), StatusCode::BAD_REQUEST);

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
                        (
                            StatusCode::ACCEPTED,
                            Json(serde_json::json!({ "state": "allocating" })),
                        )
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
            .route(
                "/system_stats",
                get(|| async { Json(serde_json::json!({ "system": {} })) }),
            )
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
                get(
                    |axum::extract::Query(q): axum::extract::Query<HashMap<String, String>>| async move {
                        let body = if q
                            .get("filename")
                            .is_some_and(|f| f.to_ascii_lowercase().ends_with(".mp4"))
                        {
                            b"\x00\x00\x00\x18ftypisommock-mp4-bytes".to_vec()
                        } else {
                            b"\x89PNG\r\n\x1a\nmock-media-bytes".to_vec()
                        };
                        (
                            StatusCode::OK,
                            [(
                                header::CONTENT_TYPE,
                                HeaderValue::from_static("application/octet-stream"),
                            )],
                            body,
                        )
                    },
                ),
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

        let state = make_test_state(&dir, cfg.clone(), cfg_path, Some(Duration::from_millis(10)));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. Dispatch Colab Image T2I (async)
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

        // 1b. OpenAI sync /v1/images/generations?wait=true with b64_json returns standard {created, data:[{b64_json}]}
        let sync_b64_resp = client
            .post(format!("{base}/v1/images/generations?wait=true"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "colab",
                "model": "colab/minimax-h3-image",
                "prompt": "sunlit stoneware mug",
                "response_format": "b64_json"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(sync_b64_resp.status(), StatusCode::OK);
        let sync_b64: serde_json::Value = sync_b64_resp.json().await.unwrap();
        assert!(sync_b64["created"].is_i64());
        let b64_str = sync_b64["data"][0]["b64_json"].as_str().unwrap();
        assert_eq!(
            crate::colab::decode_base64_image(b64_str).unwrap(),
            b"\x89PNG\r\n\x1a\nmock-media-bytes"
        );

        // 1c. OpenAI sync body {"sync": true, "response_format": "url"} returns {created, data:[{url}]}
        let sync_url_resp = client
            .post(format!("{base}/v1/images/generations"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "colab",
                "model": "colab/minimax-h3-image",
                "prompt": "morning light on linen",
                "sync": true,
                "response_format": "url"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(sync_url_resp.status(), StatusCode::OK);
        let sync_url: serde_json::Value = sync_url_resp.json().await.unwrap();
        assert!(
            sync_url["data"][0]["url"]
                .as_str()
                .unwrap()
                .ends_with("/output.png")
        );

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
    async fn openai_models_get_and_unknown_v1_routes_never_cold_start_and_return_structured_errors()
    {
        let dir = std::env::temp_dir().join(format!("mira-oai-parity-{}", Uuid::new_v4()));
        let models_root = dir.join("models");
        let fake_model_dir = models_root.join("community").join("Fake-Flint-7B");
        std::fs::create_dir_all(&fake_model_dir).unwrap();
        std::fs::write(
            fake_model_dir.join("config.json"),
            r#"{"model_type":"flint"}"#,
        )
        .unwrap();
        std::fs::write(fake_model_dir.join("model.safetensors"), b"fake").unwrap();
        std::fs::write(fake_model_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(fake_model_dir.join("tokenizer_config.json"), "{}").unwrap();

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-oai-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        // Point splash_bin to a non-existent binary: any cold-start attempt would fail or be noticeable!
        cfg.llm.splash_bin = dir
            .join("does-not-exist-splash")
            .to_string_lossy()
            .into_owned();
        cfg.llm.models_root = models_root.to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let arbiter_ref = Arc::clone(&state.arbiter);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. GET /v1/models/{id} returns OpenAI model object with 200 OK without acquiring Splash
        let found = client
            .get(format!("{base}/v1/models/local/Fake-Flint-7B"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(found.status(), StatusCode::OK);
        let found_json: serde_json::Value = found.json().await.unwrap();
        assert_eq!(found_json["id"], "local/Fake-Flint-7B");
        assert_eq!(found_json["object"], "model");
        assert_eq!(found_json["owned_by"], "splash");

        // 2. GET /v1/models/{unknown} returns structured 404 without cold-start
        let missing = client
            .get(format!("{base}/v1/models/acme/does-not-exist"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let missing_json: serde_json::Value = missing.json().await.unwrap();
        assert_eq!(missing_json["error"]["code"], "model_not_found");
        assert_eq!(missing_json["error"]["type"], "not_found_error");
        assert_eq!(missing_json["error"]["retryable"], false);
        assert!(missing_json["error"]["hint"].is_string());

        // 3. GET /v1/unknown-route returns structured 404 without cold-start
        let unknown_get = client
            .get(format!("{base}/v1/not-a-real-endpoint"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(unknown_get.status(), StatusCode::NOT_FOUND);
        let ug_json: serde_json::Value = unknown_get.json().await.unwrap();
        assert_eq!(ug_json["error"]["code"], "endpoint_not_found");

        // 4. GET /v1/chat/completions returns 405 Method Not Allowed without cold-start
        let wrong_method = client
            .get(format!("{base}/v1/chat/completions"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(wrong_method.status(), StatusCode::METHOD_NOT_ALLOWED);
        let wm_json: serde_json::Value = wrong_method.json().await.unwrap();
        assert_eq!(wm_json["error"]["code"], "method_not_allowed");

        // 5. Invalid response_format on /v1/audio/speech and /v1/images/generations rejected cleanly with 400
        let bad_speech = client
            .post(format!("{base}/v1/audio/speech"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "input": "hello",
                "response_format": "ogg"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_speech.status(), StatusCode::BAD_REQUEST);
        let bs_json: serde_json::Value = bad_speech.json().await.unwrap();
        assert_eq!(bs_json["error"]["code"], "invalid_response_format");

        let bad_img_fmt = client
            .post(format!("{base}/v1/images/generations"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "prompt": "test",
                "response_format": "bmp"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_img_fmt.status(), StatusCode::BAD_REQUEST);

        // Verify arbiter never loaded/spawned the local model during any of the read-only probes
        let snaps = arbiter_ref.model_snapshots(false).await;
        assert!(
            snaps
                .iter()
                .all(|s| s.state != crate::arbiter::ResidencyState::Loaded),
            "read-only /v1/models and unknown GET /v1/* probes must never cold-start Splash"
        );

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn serialized_config_persistence_prevents_lost_updates_between_pin_and_nodes() {
        let dir = std::env::temp_dir().join(format!("mira-cfg-serial-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        std::fs::write(&cfg_path, include_str!("../../mira.example.toml")).unwrap();

        let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), cfg_path.clone(), None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state_for_pin = Arc::clone(&state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // Fire concurrent pin persistence and node creation
        let (pin_res, node_res) = tokio::join!(
            state_for_pin.persist_pinned_models_serialized(vec!["acme/pinned-model".to_string()]),
            client
                .post(format!("{base}/api/nodes"))
                .bearer_auth(&cfg.server.api_key)
                .json(&serde_json::json!({
                    "id": "rtx_second",
                    "kind": "remote_ssh",
                    "ssh_host": "second-gpu",
                    "enabled": true
                }))
                .send()
        );
        pin_res.unwrap();
        assert_eq!(node_res.unwrap().status(), StatusCode::OK);

        // Both mutations MUST survive on disk with zero Lost-Update!
        let reloaded = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(
            reloaded.llm.pinned_models,
            vec!["acme/pinned-model".to_string()]
        );
        assert!(reloaded.nodes.contains_key("rtx_second"));

        server.abort();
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

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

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

        let get_prune = client
            .get(format!("{base}/api/wsl/cache?prune=true"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(get_prune.status(), StatusCode::METHOD_NOT_ALLOWED);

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
            Ok(Bytes::from_static(b"data: [DONE]\n\n")),
        ];
        let guard = InflightGuard {
            arbiter: None,
            colab_vlm_lease: None,
            foreground_guard: None,
            ledger: Arc::clone(&ledger),
            node: MAC_LOCAL_ID.to_string(),
            model: "test/model".to_string(),
            modality: "chat".to_string(),
            started: Instant::now(),
            upstream_started: Instant::now(),
            created_at: Utc::now().to_rfc3339(),
            request_mode: Some("stream".to_string()),
            queue_load_ms: Some(0),
            ttft_ms: None,
            first_visible_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            cached_tokens: None,
            prompt_ms: None,
            tok_per_sec: None,
            vision_cache_hits: 0,
            status_ok: true,
            released: false,
        };
        let mut stream = InstrumentedStream::new(futures_util::stream::iter(chunks), guard, true);
        let _ = stream.next().await;
        assert!(stream.guard.ttft_ms.is_none());
        let _ = stream.next().await;
        assert!(stream.guard.ttft_ms.is_none());
        let _ = stream.next().await;
        assert!(stream.guard.ttft_ms.is_some());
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
        std::fs::write(&cfg_path, include_str!("../../mira.example.toml")).unwrap();
        let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{addr}/api/artifacts/job-range-1/clip.bin");

        let unauth = client.get(&url).send().await.unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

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

    #[tokio::test]
    async fn route_scoped_body_limit_blocks_17mb_on_control_but_allows_on_media_route() {
        let dir = std::env::temp_dir().join(format!("mira-body-limit-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-limit-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");
        let big_body = vec![b'a'; 17 * 1024 * 1024];

        // Control endpoint (/api/nodes) enforces 16 MB limit -> 413 Payload Too Large
        let ctrl_resp = client
            .post(format!("{base}/api/nodes"))
            .bearer_auth(&cfg.server.api_key)
            .header(header::CONTENT_TYPE, "application/json")
            .body(big_body.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(ctrl_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // Media endpoint (/api/images/generate) allows up to 160 MB -> NOT 413 (fails JSON parse with 400/422)
        let media_resp = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .header(header::CONTENT_TYPE, "application/json")
            .body(big_body)
            .send()
            .await
            .unwrap();
        assert_ne!(
            media_resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "media route must allow >16MB up to 160MB"
        );

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mira_error_response_includes_cors_for_loopback_origin() {
        let mut req_headers = HeaderMap::new();
        req_headers.insert(
            header::ORIGIN,
            HeaderValue::from_static("http://127.0.0.1:8003"),
        );
        let resp = MiraError::unauthorized("missing token").into_response_with_cors(&req_headers);
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            resp.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://127.0.0.1:8003")
        );
        assert!(
            resp.headers()
                .get(header::ACCESS_CONTROL_ALLOW_CREDENTIALS)
                .is_none(),
            "CORS responses must never emit Access-Control-Allow-Credentials: true"
        );
    }

    #[tokio::test]
    async fn cross_port_cookie_non_utf8_fail_closed_and_api_cors_preflight_enforced() {
        let dir = std::env::temp_dir().join(format!("mira-p0-sec-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-p0-secret-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let state_ref = Arc::clone(&state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // Issue session cookie via loopback GET /
        let idx = client.get(format!("{base}/")).send().await.unwrap();
        assert_eq!(idx.status(), StatusCode::OK);
        let set_cookie = idx
            .headers()
            .get(header::SET_COOKIE)
            .and_then(|v| v.to_str().ok())
            .expect("GET / must set session cookie")
            .to_string();
        let cookie_pair = set_cookie.split(';').next().unwrap().to_string();

        // 1) Cross-port loopback Origin + valid Cookie -> MUST return 401 on /api/overview & /v1/workflows/run
        let xport_overview = client
            .get(format!("{base}/api/overview"))
            .header(header::HOST, "localhost:8003")
            .header(header::ORIGIN, "http://localhost:3000")
            .header(header::COOKIE, &cookie_pair)
            .send()
            .await
            .unwrap();
        assert_eq!(xport_overview.status(), StatusCode::UNAUTHORIZED);

        let xport_wf = client
            .post(format!("{base}/v1/workflows/run"))
            .header(header::HOST, "localhost:8003")
            .header(header::ORIGIN, "http://localhost:3000")
            .header(header::COOKIE, &cookie_pair)
            .json(&serde_json::json!({ "name": "test" }))
            .send()
            .await
            .unwrap();
        assert_eq!(xport_wf.status(), StatusCode::UNAUTHORIZED);

        // Cross-host same-port (localhost vs 127.0.0.1) + Cookie -> MUST return 401
        let xhost_cookie = client
            .get(format!("{base}/api/overview"))
            .header(header::HOST, "127.0.0.1:8003")
            .header(header::ORIGIN, "http://localhost:8003")
            .header(header::COOKIE, &cookie_pair)
            .send()
            .await
            .unwrap();
        assert_eq!(xhost_cookie.status(), StatusCode::UNAUTHORIZED);

        // 2) Strict same-host + same-port Origin + Host + valid Cookie -> 200 OK
        let same_origin_cookie = client
            .get(format!("{base}/api/overview"))
            .header(header::HOST, "127.0.0.1:8003")
            .header(header::ORIGIN, "http://127.0.0.1:8003")
            .header(header::COOKIE, &cookie_pair)
            .send()
            .await
            .unwrap();
        assert_eq!(same_origin_cookie.status(), StatusCode::OK);
        let overview_json: serde_json::Value = same_origin_cookie.json().await.unwrap();
        assert!(overview_json["today"]["jobs"].is_i64());
        assert!(overview_json["today"]["tokens"].is_i64());
        assert!(overview_json["today"]["media_counts"]["image"].is_i64());
        assert!(overview_json["summary"].is_object());
        assert!(overview_json["recent_jobs"].is_array());

        // 3) Cross-port Origin + Bearer Token -> 200 OK, ACAO echoed, NO Access-Control-Allow-Credentials
        let xport_bearer = client
            .get(format!("{base}/api/overview"))
            .header(header::ORIGIN, "http://localhost:3000")
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(xport_bearer.status(), StatusCode::OK);
        assert_eq!(
            xport_bearer
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );
        assert!(
            xport_bearer
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_CREDENTIALS)
                .is_none()
        );

        // 4) Non-UTF-8 Host / Origin MUST fail-closed (401 in check_access & over HTTP; no cookie on GET /)
        {
            let mut h_bad_host = HeaderMap::new();
            h_bad_host.insert(header::COOKIE, HeaderValue::from_str(&cookie_pair).unwrap());
            h_bad_host.insert(
                header::HOST,
                HeaderValue::from_bytes(b"127.0.0.1:\xff").unwrap(),
            );
            assert!(!auth::check_access(&state_ref, &h_bad_host));

            let mut h_bad_origin = HeaderMap::new();
            h_bad_origin.insert(header::COOKIE, HeaderValue::from_str(&cookie_pair).unwrap());
            h_bad_origin.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8003"));
            h_bad_origin.insert(
                header::ORIGIN,
                HeaderValue::from_bytes(b"http://127.0.0.1:\xff").unwrap(),
            );
            assert!(!auth::check_access(&state_ref, &h_bad_origin));
        }
        let non_utf8_origin_http = client
            .get(format!("{base}/api/overview"))
            .header(header::COOKIE, &cookie_pair)
            .header(
                header::ORIGIN,
                HeaderValue::from_bytes(b"http://127.0.0.1:\xff").unwrap(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(non_utf8_origin_http.status(), StatusCode::UNAUTHORIZED);

        let non_utf8_host_index = client
            .get(format!("{base}/"))
            .header(
                header::HOST,
                HeaderValue::from_bytes(b"127.0.0.1:\xff").unwrap(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(non_utf8_host_index.status(), StatusCode::OK);
        assert!(
            non_utf8_host_index
                .headers()
                .get(header::SET_COOKIE)
                .is_none()
        );

        // 5) OPTIONS /api/overview & OPTIONS /v1/chat/completions return 204 (not 405), no credentials header
        let opt_api = client
            .request(axum::http::Method::OPTIONS, format!("{base}/api/overview"))
            .header(header::ORIGIN, "http://localhost:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(opt_api.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            opt_api
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );
        assert!(
            opt_api
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_CREDENTIALS)
                .is_none()
        );

        let opt_v1 = client
            .request(
                axum::http::Method::OPTIONS,
                format!("{base}/v1/chat/completions"),
            )
            .header(header::ORIGIN, "http://localhost:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(opt_v1.status(), StatusCode::NO_CONTENT);

        let opt_v1_root = client
            .request(axum::http::Method::OPTIONS, format!("{base}/v1"))
            .header(header::ORIGIN, "http://localhost:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(opt_v1_root.status(), StatusCode::NO_CONTENT);

        let unauth_v1_root = client
            .post(format!("{base}/v1"))
            .json(&serde_json::json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth_v1_root.status(), StatusCode::UNAUTHORIZED);

        // Trailing-slash `/v1/` alias must also be routed (not 404) with auth + OPTIONS preflight.
        let opt_v1_slash = client
            .request(axum::http::Method::OPTIONS, format!("{base}/v1/"))
            .header(header::ORIGIN, "http://localhost:3000")
            .send()
            .await
            .unwrap();
        assert_eq!(opt_v1_slash.status(), StatusCode::NO_CONTENT);

        let unauth_v1_slash = client
            .post(format!("{base}/v1/"))
            .json(&serde_json::json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth_v1_slash.status(), StatusCode::UNAUTHORIZED);

        let auth_v1_slash = client
            .post(format!("{base}/v1/"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({ "model": "nonexistent-model" }))
            .send()
            .await
            .unwrap();
        assert_ne!(auth_v1_slash.status(), StatusCode::UNAUTHORIZED);
        let auth_v1_slash_body: serde_json::Value = auth_v1_slash.json().await.unwrap();
        assert!(
            auth_v1_slash_body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("nonexistent-model"),
            "POST /v1/ must reach v1_chat_alias instead of 404 router miss: {auth_v1_slash_body}"
        );

        // Anthropic `x-api-key` header works without `Authorization: Bearer`, while invalid key fails 401.
        let x_api_key_ok = client
            .get(format!("{base}/v1/models"))
            .header("x-api-key", &cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(x_api_key_ok.status(), StatusCode::OK);

        let x_api_key_bad = client
            .get(format!("{base}/v1/models"))
            .header("x-api-key", "wrong-key")
            .send()
            .await
            .unwrap();
        assert_eq!(x_api_key_bad.status(), StatusCode::UNAUTHORIZED);

        // 6) Public routes (/health, /api/i18n/zh-CN) remain accessible without auth
        let health = client.get(format!("{base}/health")).send().await.unwrap();
        assert_eq!(health.status(), StatusCode::OK);
        let locale = client
            .get(format!("{base}/api/i18n/zh-CN"))
            .send()
            .await
            .unwrap();
        assert_eq!(locale.status(), StatusCode::OK);

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn proxy_strips_credentials_and_rewrites_top_level_json_zero_copy() {
        // 1) Credential headers MUST be stripped for both Splash and Colab upstreams
        for strip_ct in [false, true] {
            assert!(is_hop_by_hop_req_header(&header::COOKIE, strip_ct));
            assert!(is_hop_by_hop_req_header(&header::AUTHORIZATION, strip_ct));
            assert!(is_hop_by_hop_req_header(
                &axum::http::HeaderName::from_static("x-api-key"),
                strip_ct
            ));
            assert!(is_hop_by_hop_req_header(
                &header::PROXY_AUTHORIZATION,
                strip_ct
            ));
            assert!(!is_hop_by_hop_req_header(&header::ACCEPT, strip_ct));
        }

        // 2) Zero-copy top-level rewrite preserves verbatim `messages` bytes (including spacing & base64)
        let verbatim_messages = r#"[  {"role":"user","content":[{"type":"text","text":"compare"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="}},{"type":"input_image","image_url":"data:image/jpeg;base64,/9j/4AAQ"}]}  ]"#;
        let raw_body = format!(
            r#"{{"model":"short-alias","stream":true,"temperature":0.2,"messages":{verbatim_messages}}}"#
        );
        let rewritten =
            rewrite_top_level_json(raw_body.as_bytes(), Some("org/canonical-vlm"), true, true)
                .expect("zero-copy rewrite must succeed");
        let rewritten_str = std::str::from_utf8(&rewritten).unwrap();
        assert!(
            rewritten_str.contains(verbatim_messages),
            "messages payload bytes must be preserved verbatim without DOM re-serialization"
        );
        let parsed: serde_json::Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(parsed["model"], "org/canonical-vlm");
        assert_eq!(parsed["reasoning_effort"], "none");
        assert_eq!(parsed["stream_options"]["include_usage"], true);
        assert_eq!(parsed["temperature"], 0.2);

        // 3) Vision probe detects image_url & input_image and short-circuits immediately
        let input_img_raw = serde_json::value::RawValue::from_string(
            r#"[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AAAA"},{"type":"text","text":"later"}]}]"#.to_string(),
        )
        .unwrap();
        assert!(probe_messages_has_vision(input_img_raw.as_ref()));

        // Short-circuit proof: even if trailing bytes after the first match are invalid JSON,
        // probe_messages_str_has_vision returns true immediately at `"type":"image_url"`.
        let truncated_after_match =
            r#"[{"role":"user","content":[{"type":"image_url","image_url":{"url":"BROKEN"#;
        assert!(probe_messages_str_has_vision(truncated_after_match));
    }

    #[tokio::test]
    async fn proxy_to_colab_vlm_never_leaks_cookie_or_authorization_headers() {
        let seen_headers = Arc::new(std::sync::Mutex::new(Vec::<(String, String)>::new()));
        let seen_clone = Arc::clone(&seen_headers);

        let mock_gate = Router::new()
            .route(
                "/_gate/status",
                get(|| async {
                    Json(serde_json::json!({
                        "state": "ready",
                        "profile": "minimax-h3-studio",
                        "vlm": {
                            "model": "qwen3.8-27b-heretic",
                            "context": 131072,
                            "state": "ready"
                        }
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(
                    move |headers: HeaderMap, Json(body): Json<serde_json::Value>| {
                        let seen = Arc::clone(&seen_clone);
                        async move {
                            let pairs: Vec<(String, String)> = headers
                                .iter()
                                .map(|(k, v)| {
                                    (
                                        k.as_str().to_ascii_lowercase(),
                                        v.to_str().unwrap_or("").to_string(),
                                    )
                                })
                                .collect();
                            *seen.lock().unwrap() = pairs;
                            Json(serde_json::json!({
                                "id": "chatcmpl-cred-test",
                                "object": "chat.completion",
                                "model": body["model"],
                                "choices": [{
                                    "index": 0,
                                    "message": { "role": "assistant", "content": "ok" },
                                    "finish_reason": "stop"
                                }]
                            }))
                        }
                    },
                ),
            );

        let gate_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gate_addr = gate_listener.local_addr().unwrap();
        let gate_srv = tokio::spawn(async move {
            let _ = axum::serve(gate_listener, mock_gate).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-cred-strip-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-top-secret-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_COLAB_GATE.to_string(),
                base_url: Some(format!("http://{gate_addr}")),
                ..Default::default()
            },
        );

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .bearer_auth(&cfg.server.api_key)
            .header(header::COOKIE, "mira_session=super-secret-cookie")
            .json(&serde_json::json!({
                "model": "colab/qwen3.8-27b-heretic",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let forwarded = seen_headers.lock().unwrap().clone();
        assert!(
            !forwarded.iter().any(|(k, _)| k == "cookie"),
            "upstream must never receive Cookie header: {forwarded:?}"
        );
        assert!(
            !forwarded.iter().any(|(k, _)| k == "authorization"),
            "upstream must never receive inbound Authorization header: {forwarded:?}"
        );

        srv.abort();
        gate_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn api_probe_saved_node_writes_offline_ssh_telemetry_on_failure() {
        let dir = std::env::temp_dir().join(format!("mira-ssh-offline-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-probe-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "wsl_cuda".to_string(),
            NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("nonexistent-mira-host.invalid".to_string()),
                ..Default::default()
            },
        );

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        // Seed stale online telemetry before probing the unreachable primary SSH node
        state
            .telemetry
            .update_wsl(crate::telemetry::WslGpuTelemetry {
                enabled: true,
                reachable: true,
                gpu_name: Some("RTX 4090".to_string()),
                updated_at: Some(Utc::now().to_rfc3339()),
                ..Default::default()
            });
        assert!(state.telemetry.current_wsl().reachable);

        let telemetry_ref = Arc::clone(&state.telemetry);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = client
            .post(format!("http://{addr}/api/nodes/wsl_cuda/probe"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["reachable"], false);

        let after = telemetry_ref.current_wsl();
        assert!(
            !after.reachable,
            "failed primary SSH probe must mark telemetry.wsl reachable=false"
        );
        assert!(after.updated_at.is_some());

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn image_dispatch_validates_backend_capabilities_on_manual_mac_and_unreachable_fallback()
    {
        let dir = std::env::temp_dir().join(format!("mira-img-cap-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        std::fs::create_dir_all(&outputs_dir).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-cap-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "wsl_cuda".to_string(),
            NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("unreachable-wsl.invalid".to_string()),
                fallback_node: Some("mac_local".to_string()),
                ..Default::default()
            },
        );
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_COLAB_GATE.to_string(),
                base_url: Some("http://127.0.0.1:19999".to_string()),
                ..Default::default()
            },
        );

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        // Mark primary remote SSH node unreachable in telemetry so fallback triggers immediately
        state
            .telemetry
            .update_wsl(crate::telemetry::WslGpuTelemetry {
                enabled: true,
                reachable: false,
                updated_at: Some(Utc::now().to_rfc3339()),
                ..Default::default()
            });
        // Hold Mac MLX execution lock so accepted txt2img test jobs pause cleanly before spawning uv
        let mac_mlx_ref = Arc::clone(&state.mac_mlx);
        let mlx_guard = mac_mlx_ref.mlx_lock.lock().await;
        let jobs_ref = Arc::clone(&state.jobs);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1. Manual Mac WITH reference image -> MUST reject cleanly (no silent img2img -> txt2img)
        let mac_ref = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "prompt": "editorial portrait",
                "input_image_base64": "data:image/png;base64,iVBORw0KGgo="
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(mac_ref.status(), StatusCode::BAD_REQUEST);
        let mac_ref_body: serde_json::Value = mac_ref.json().await.unwrap();
        let mac_ref_msg = mac_ref_body["error"]["message"].as_str().unwrap_or("");
        assert!(
            mac_ref_msg.contains("mac_local") && mac_ref_msg.contains("reference image"),
            "unexpected error: {mac_ref_msg}"
        );

        // 2. Manual Mac WITH input_images_base64 + LoRA -> MUST reject naming BOTH parameters
        let mac_lora = client
            .post(format!("{base}/v1/images/generations"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "prompt": "editorial portrait",
                "lora": "style_lora.safetensors",
                "input_images_base64": ["iVBORw0KGgo="]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(mac_lora.status(), StatusCode::BAD_REQUEST);
        let mac_lora_body: serde_json::Value = mac_lora.json().await.unwrap();
        let mac_lora_msg = mac_lora_body["error"]["message"].as_str().unwrap_or("");
        assert!(
            mac_lora_msg.contains("mac_local")
                && mac_lora_msg.contains("reference image")
                && mac_lora_msg.contains("lora"),
            "unexpected error: {mac_lora_msg}"
        );

        // 3. Remote unreachable (fallback -> mac_local) WITH reference image -> MUST NOT silently degrade
        let fb_ref = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "wsl_cuda",
                "prompt": "relight portrait",
                "input_image_base64": "data:image/png;base64,iVBORw0KGgo="
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(fb_ref.status(), StatusCode::BAD_REQUEST);
        let fb_ref_body: serde_json::Value = fb_ref.json().await.unwrap();
        let fb_ref_msg = fb_ref_body["error"]["message"].as_str().unwrap_or("");
        assert!(
            fb_ref_msg.contains("wsl_cuda")
                && fb_ref_msg.contains("mac_local")
                && fb_ref_msg.contains("reference image"),
            "unexpected error: {fb_ref_msg}"
        );

        // 4. Remote unreachable (implicit default -> wsl_cuda -> fallback mac_local) WITH LoRA -> MUST reject
        let fb_lora = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "prompt": "cyberpunk poster",
                "lora": "neon_v2.safetensors"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(fb_lora.status(), StatusCode::BAD_REQUEST);
        let fb_lora_body: serde_json::Value = fb_lora.json().await.unwrap();
        let fb_lora_msg = fb_lora_body["error"]["message"].as_str().unwrap_or("");
        assert!(
            fb_lora_msg.contains("wsl_cuda")
                && fb_lora_msg.contains("mac_local")
                && fb_lora_msg.contains("lora"),
            "unexpected error: {fb_lora_msg}"
        );

        // 5. Colab with 2 reference images or LoRA -> MUST reject naming unsupported params
        let colab_multi = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "colab",
                "prompt": "blend two refs",
                "lora": "custom.safetensors",
                "input_images_base64": ["iVBORw0KGgo=", "SGVsbG8="]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(colab_multi.status(), StatusCode::BAD_REQUEST);
        let colab_msg = colab_multi.json::<serde_json::Value>().await.unwrap()["error"]["message"]
            .as_str()
            .unwrap_or("")
            .to_string();
        assert!(
            colab_msg.contains("colab")
                && colab_msg.contains("multiple reference images")
                && colab_msg.contains("lora"),
            "unexpected error: {colab_msg}"
        );

        // Zero jobs should have been created by any rejected request
        assert!(
            jobs_ref.list_summaries().is_empty(),
            "rejected capability checks must not spawn jobs"
        );

        // 6. Manual Mac WITHOUT ref image / LoRA (including standard Web UI default fields) -> 202 Accepted on mac_local
        let mac_ok = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "prompt": "ceramic vase in morning light",
                "width": 1024,
                "height": 1024,
                "steps": 6,
                "guidance": 0.0,
                "lora": null,
                "lora_scale": 1.0,
                "negative_prompt": null,
                "input_images_base64": [],
                "strength": 0.65,
                "encoder": "auto"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(mac_ok.status(), StatusCode::ACCEPTED);
        let mac_job_id = mac_ok.json::<serde_json::Value>().await.unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(jobs_ref.get(&mac_job_id).unwrap().node, "mac_local");
        assert!(jobs_ref.cancel_job(&mac_job_id));

        // 7. Remote unreachable (fallback -> mac_local) WITHOUT ref image / LoRA -> 202 Accepted on mac_local
        let fb_ok = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "wsl_cuda",
                "prompt": "sunlit forest trail",
                "width": 1024,
                "height": 1024,
                "steps": 6,
                "guidance": 1.0,
                "strength": 0.65,
                "encoder": "auto"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(fb_ok.status(), StatusCode::ACCEPTED);
        let fb_job_id = fb_ok.json::<serde_json::Value>().await.unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(jobs_ref.get(&fb_job_id).unwrap().node, "mac_local");
        assert!(jobs_ref.cancel_job(&fb_job_id));

        drop(mlx_guard);
        tokio::time::sleep(Duration::from_millis(30)).await;
        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn explicit_multi_colab_nodes_route_independently_without_crosstalk() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MockColabGate {
            accelerator: &'static str,
            payload_bytes: &'static [u8],
            status_calls: AtomicUsize,
            wake_calls: AtomicUsize,
            prompt_calls: AtomicUsize,
            last_wake_body: std::sync::Mutex<Option<serde_json::Value>>,
            prompts: std::sync::Mutex<std::collections::HashMap<String, serde_json::Value>>,
            state: std::sync::Mutex<String>,
        }

        async fn spawn_gate(
            accelerator: &'static str,
            payload_bytes: &'static [u8],
        ) -> (
            Arc<MockColabGate>,
            std::net::SocketAddr,
            tokio::task::JoinHandle<()>,
        ) {
            let gate = Arc::new(MockColabGate {
                accelerator,
                payload_bytes,
                status_calls: AtomicUsize::new(0),
                wake_calls: AtomicUsize::new(0),
                prompt_calls: AtomicUsize::new(0),
                last_wake_body: std::sync::Mutex::new(None),
                prompts: std::sync::Mutex::new(std::collections::HashMap::new()),
                state: std::sync::Mutex::new("sleeping".to_string()),
            });
            let g_st = Arc::clone(&gate);
            let g_wk = Arc::clone(&gate);
            let g_pr = Arc::clone(&gate);
            let g_hi = Arc::clone(&gate);
            let g_vw = Arc::clone(&gate);

            let app = Router::new()
                .route(
                    "/_gate/status",
                    get(move || {
                        let g = Arc::clone(&g_st);
                        async move {
                            g.status_calls.fetch_add(1, Ordering::SeqCst);
                            let mut st = g.state.lock().unwrap();
                            let cur = st.clone();
                            if *st == "allocating" {
                                *st = "ready".to_string();
                            }
                            Json(serde_json::json!({
                                "state": cur,
                                "accelerator": g.accelerator,
                                "models": { "on_demand": [], "fetching": [] },
                                "vlm": { "state": "unloaded" }
                            }))
                        }
                    }),
                )
                .route(
                    "/_gate/wake",
                    post(move |Json(body): Json<serde_json::Value>| {
                        let g = Arc::clone(&g_wk);
                        async move {
                            g.wake_calls.fetch_add(1, Ordering::SeqCst);
                            *g.last_wake_body.lock().unwrap() = Some(body);
                            *g.state.lock().unwrap() = "allocating".to_string();
                            (
                                StatusCode::ACCEPTED,
                                Json(serde_json::json!({ "ok": true, "state": "allocating" })),
                            )
                        }
                    }),
                )
                .route(
                    "/system_stats",
                    get(|| async { Json(serde_json::json!({ "system": {} })) }),
                )
                .route(
                    "/object_info/CLIPLoader",
                    get(|| async {
                        Json(serde_json::json!({
                            "CLIPLoader": {
                                "input": {
                                    "required": {
                                        "clip_name": [[crate::colab::H3_CLIP_NVFP4]]
                                    }
                                }
                            }
                        }))
                    }),
                )
                .route(
                    "/prompt",
                    post(move |Json(body): Json<serde_json::Value>| {
                        let g = Arc::clone(&g_pr);
                        async move {
                            g.prompt_calls.fetch_add(1, Ordering::SeqCst);
                            let pid = body["prompt_id"].as_str().unwrap_or("p1").to_string();
                            g.prompts.lock().unwrap().insert(pid.clone(), body);
                            Json(serde_json::json!({ "prompt_id": pid }))
                        }
                    }),
                )
                .route(
                    "/history/{prompt_id}",
                    get(move |Path(pid): Path<String>| {
                        let g = Arc::clone(&g_hi);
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
                    get(
                        move |axum::extract::Query(q): axum::extract::Query<
                            HashMap<String, String>,
                        >| {
                            let bytes = if q
                                .get("filename")
                                .is_some_and(|f| f.to_ascii_lowercase().ends_with(".mp4"))
                            {
                                b"\x00\x00\x00\x18ftypisomFROM-COLAB".to_vec()
                            } else {
                                g_vw.payload_bytes.to_vec()
                            };
                            async move {
                                (
                                    StatusCode::OK,
                                    [(
                                        header::CONTENT_TYPE,
                                        HeaderValue::from_static("application/octet-stream"),
                                    )],
                                    bytes,
                                )
                            }
                        },
                    ),
                );

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            (gate, addr, handle)
        }

        let (gate_a, addr_a, srv_a) = spawn_gate("G4", b"\x89PNG\r\n\x1a\nFROM-COLAB-A").await;
        let (gate_b, addr_b, srv_b) = spawn_gate("H100", b"\x89PNG\r\n\x1a\nFROM-COLAB-B").await;

        let dir = std::env::temp_dir().join(format!("mira-multi-colab-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        std::fs::create_dir_all(&outputs_dir).unwrap();
        let state_a = dir.join("state-a");
        let state_b = dir.join("state-b");
        std::fs::create_dir_all(&state_a).unwrap();
        std::fs::create_dir_all(&state_b).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-multi-colab-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "colab_a".to_string(),
            NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_COLAB_GATE.to_string(),
                base_url: Some(format!("http://{addr_a}")),
                model_cache_dir: Some(state_a.to_string_lossy().into_owned()),
                accelerator_order: Some(vec!["G4".to_string()]),
                fallback_timeout_secs: Some(45),
                idle_timeout_min: Some(8),
                ..Default::default()
            },
        );
        cfg.nodes.insert(
            "colab_b".to_string(),
            NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_COLAB_GATE.to_string(),
                base_url: Some(format!("http://{addr_b}")),
                model_cache_dir: Some(state_b.to_string_lossy().into_owned()),
                accelerator_order: Some(vec!["H100".to_string()]),
                fallback_timeout_secs: Some(90),
                idle_timeout_min: Some(15),
                ..Default::default()
            },
        );
        // Legacy routing array lists Colab nodes first; implicit dispatch must still refuse silent CU spend
        cfg.routing.image_default = vec!["colab_a".into(), "colab_b".into()];
        cfg.routing.video_default = vec!["colab_a".into(), "colab_b".into()];

        let state = make_test_state(
            &dir,
            cfg.clone(),
            dir.join("mira.toml"),
            Some(Duration::from_millis(10)),
        );
        let colab_ref = Arc::clone(&state.colab);
        let ledger_ref = Arc::clone(&state.ledger);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 0. Implicit image request without node/model must NOT silently wake either Colab gate
        let implicit_resp = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({ "prompt": "no node specified" }))
            .send()
            .await
            .unwrap();
        assert_eq!(implicit_resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(gate_a.status_calls.load(Ordering::SeqCst), 0);
        assert_eq!(gate_b.status_calls.load(Ordering::SeqCst), 0);

        // 1. Target colab_a explicitly -> ONLY gate_a is called; gate_b remains untouched
        let job_a_id = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "colab_a",
                "model": "colab/minimax-h3-image",
                "prompt": "editorial portrait on colab_a"
            }))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();

        for _ in 0..80 {
            let st: serde_json::Value = client
                .get(format!("{base}/api/jobs/{job_a_id}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if st["status"] == "succeeded" {
                assert_eq!(st["node"], "colab_a");
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(gate_a.wake_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gate_a.prompt_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gate_b.status_calls.load(Ordering::SeqCst), 0);
        assert_eq!(gate_b.wake_calls.load(Ordering::SeqCst), 0);
        assert_eq!(gate_b.prompt_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            gate_a.last_wake_body.lock().unwrap().as_ref().unwrap()["accelerator_order"],
            serde_json::json!(["G4"])
        );
        assert_eq!(
            std::fs::read(outputs_dir.join(&job_a_id).join("output.png")).unwrap(),
            b"\x89PNG\r\n\x1a\nFROM-COLAB-A"
        );
        let meta_a: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(outputs_dir.join(&job_a_id).join("metadata.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(meta_a["node"], "colab_a");
        assert_eq!(meta_a["accelerator"], "G4");

        // 2. Target colab_b explicitly while HOLDING colab_a's GPU lease -> ONLY gate_b is called & not blocked by A
        let a_status_before = gate_a.status_calls.load(Ordering::SeqCst);
        let a_lease = colab_ref.gpu_lease_for("colab_a");
        let _hold_a = a_lease.write().await;

        let job_b_id = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "colab_b",
                "model": "colab/minimax-h3-image",
                "prompt": "editorial portrait on colab_b"
            }))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();

        for _ in 0..80 {
            let st: serde_json::Value = client
                .get(format!("{base}/api/jobs/{job_b_id}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if st["status"] == "succeeded" {
                assert_eq!(st["node"], "colab_b");
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(gate_b.wake_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gate_b.prompt_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gate_a.status_calls.load(Ordering::SeqCst), a_status_before);
        assert_eq!(gate_a.prompt_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            gate_b.last_wake_body.lock().unwrap().as_ref().unwrap()["accelerator_order"],
            serde_json::json!(["H100"])
        );
        assert_eq!(
            std::fs::read(outputs_dir.join(&job_b_id).join("output.png")).unwrap(),
            b"\x89PNG\r\n\x1a\nFROM-COLAB-B"
        );
        let meta_b: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(outputs_dir.join(&job_b_id).join("metadata.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(meta_b["node"], "colab_b");
        assert_eq!(meta_b["accelerator"], "H100");

        // 3. Video job targeting colab_b also routes strictly to gate_b
        let vid_b_id = client
            .post(format!("{base}/api/videos/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "colab_b",
                "model": "colab/sulphur-3",
                "prompt": "ocean waves on colab_b",
                "width": 1280,
                "height": 704,
                "num_frames": 121,
                "steps": 8
            }))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();

        for _ in 0..80 {
            let st: serde_json::Value = client
                .get(format!("{base}/api/jobs/{vid_b_id}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if st["status"] == "succeeded" {
                assert_eq!(st["node"], "colab_b");
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(gate_b.prompt_calls.load(Ordering::SeqCst), 2);
        assert_eq!(gate_a.prompt_calls.load(Ordering::SeqCst), 1);

        // 4. Ledger records exact execution nodes (colab_a vs colab_b)
        ledger_ref.shutdown().await;
        let history = ledger_ref.list_jobs(10, None).unwrap();
        let rec_a = history.iter().find(|j| j.id == job_a_id).unwrap();
        let rec_b = history.iter().find(|j| j.id == job_b_id).unwrap();
        let rec_v = history.iter().find(|j| j.id == vid_b_id).unwrap();
        assert_eq!(rec_a.node, "colab_a");
        assert_eq!(rec_b.node, "colab_b");
        assert_eq!(rec_v.node, "colab_b");

        drop(_hold_a);
        srv.abort();
        srv_a.abort();
        srv_b.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn primary_artifact_selector_is_modality_aware_and_validates_media_headers() {
        use super::artifacts::{
            collect_job_artifacts, is_valid_media_file, pick_primary_media_file_for_modality,
            pick_primary_media_url,
        };

        // 1. music: metadata.json + music.wav -> music.wav
        let music_meta = vec!["metadata.json".to_string(), "music.wav".to_string()];
        assert_eq!(
            pick_primary_media_file_for_modality("music", &music_meta).as_deref(),
            Some("music.wav")
        );

        // 2. music: cover.png + music.wav -> music.wav (never cover.png!)
        let music_cover = vec!["cover.png".to_string(), "music.wav".to_string()];
        assert_eq!(
            pick_primary_media_file_for_modality("music", &music_cover).as_deref(),
            Some("music.wav")
        );
        // music with ONLY cover.png + metadata.json -> None
        let music_cover_only = vec!["cover.png".to_string(), "metadata.json".to_string()];
        assert_eq!(
            pick_primary_media_file_for_modality("music", &music_cover_only),
            None
        );
        // tts / voice prefer lossless .wav over lazily transcoded siblings and never pick PNG
        let voice_mix = vec![
            "cover.png".to_string(),
            "speech.mp3".to_string(),
            "speech.m4a".to_string(),
            "speech.flac".to_string(),
            "speech.wav".to_string(),
        ];
        assert_eq!(
            pick_primary_media_file_for_modality("tts", &voice_mix).as_deref(),
            Some("speech.wav")
        );
        assert_eq!(
            pick_primary_media_file_for_modality("voice", &music_cover_only),
            None
        );

        // 3. image: ref.png + output.webp -> output.webp
        let img_entries = vec![
            "ref.png".to_string(),
            "ref_02.png".to_string(),
            "pose_1.png".to_string(),
            "char_alice.png".to_string(),
            "preview.png".to_string(),
            "thumb.jpg".to_string(),
            "poster.png".to_string(),
            ".tmp-output.png".to_string(),
            "output.webp".to_string(),
        ];
        assert_eq!(
            pick_primary_media_file_for_modality("image", &img_entries).as_deref(),
            Some("output.webp")
        );

        // 4. video: first_frame.png + output.mp4 -> output.mp4; never image-only
        let vid_entries = vec![
            "first_frame.png".to_string(),
            "last_frame.png".to_string(),
            "poster.jpg".to_string(),
            "output.mp4".to_string(),
        ];
        assert_eq!(
            pick_primary_media_file_for_modality("video", &vid_entries).as_deref(),
            Some("output.mp4")
        );
        assert_eq!(
            pick_primary_media_file_for_modality(
                "video",
                &["first_frame.png".to_string(), "poster.jpg".to_string()]
            ),
            None
        );

        // 5. script-only & metadata-only -> None (never falls back to first entry)
        assert_eq!(
            pick_primary_media_file_for_modality("workflow", &["workflow.py".to_string()]),
            None
        );
        assert_eq!(
            pick_primary_media_file_for_modality("workflow", &["metadata.json".to_string()]),
            None
        );
        assert_eq!(
            pick_primary_media_url(
                "music",
                &[
                    "/api/artifacts/mus-1/metadata.json".to_string(),
                    "/api/artifacts/mus-1/cover.png".to_string(),
                    "/api/artifacts/mus-1/music.wav".to_string(),
                ]
            )
            .as_deref(),
            Some("/api/artifacts/mus-1/music.wav")
        );

        // 6. On-disk file sanity check: 0-byte / truncated / bogus magic rejected; valid magic accepted
        let dir = std::env::temp_dir().join(format!("mira-art-sanity-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let empty_png = dir.join("empty.png");
        std::fs::write(&empty_png, b"").unwrap();
        assert!(!is_valid_media_file(&empty_png));

        let truncated_png = dir.join("trunc.png");
        std::fs::write(&truncated_png, b"\x89PNG").unwrap();
        assert!(!is_valid_media_file(&truncated_png));

        let bogus_wav = dir.join("bogus.wav");
        std::fs::write(&bogus_wav, b"<html>502 Bad Gateway</html>").unwrap();
        assert!(!is_valid_media_file(&bogus_wav));

        let valid_wav = dir.join("valid.wav");
        std::fs::write(&valid_wav, b"RIFF\x24\x00\x00\x00WAVEfmt ").unwrap();
        assert!(is_valid_media_file(&valid_wav));

        let valid_webp = dir.join("valid.webp");
        std::fs::write(&valid_webp, b"RIFF\x10\x00\x00\x00WEBPVP8 ").unwrap();
        assert!(is_valid_media_file(&valid_webp));

        let valid_jpg = dir.join("valid.jpg");
        std::fs::write(&valid_jpg, b"\xFF\xD8\xFF\xE0JFIF").unwrap();
        assert!(is_valid_media_file(&valid_jpg));

        let valid_flac = dir.join("valid.flac");
        std::fs::write(&valid_flac, b"fLaC\x00\x00\x00\x22").unwrap();
        assert!(is_valid_media_file(&valid_flac));

        let valid_mp4 = dir.join("valid.mp4");
        std::fs::write(&valid_mp4, b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00").unwrap();
        assert!(is_valid_media_file(&valid_mp4));

        let valid_webm = dir.join("valid.webm");
        std::fs::write(&valid_webm, b"\x1A\x45\xDF\xA3\x9F\x42\x86\x81").unwrap();
        assert!(is_valid_media_file(&valid_webm));

        // collect_job_artifacts places primary media URL at index 0 and drops corrupt/0-byte media
        let job_dir = dir.join("mus-collect");
        std::fs::create_dir_all(&job_dir).unwrap();
        std::fs::write(job_dir.join("metadata.json"), b"{}").unwrap();
        std::fs::write(
            job_dir.join(".tmp-music.wav"),
            b"RIFF\x24\x00\x00\x00WAVEfmt ",
        )
        .unwrap();
        std::fs::write(job_dir.join("a_corrupt.wav"), b"not-a-wav-file").unwrap();
        std::fs::write(job_dir.join("music.wav"), b"RIFF\x24\x00\x00\x00WAVEfmt ").unwrap();
        std::fs::write(job_dir.join("cover.png"), b"\x89PNG\r\n\x1a\ncover").unwrap();
        let (urls, primary) = collect_job_artifacts("mus-collect", "music", &job_dir);
        assert_eq!(
            primary.as_deref(),
            Some("/api/artifacts/mus-collect/music.wav")
        );
        assert_eq!(urls[0], "/api/artifacts/mus-collect/music.wav");
        assert!(urls.contains(&"/api/artifacts/mus-collect/metadata.json".to_string()));
        assert!(!urls.iter().any(|u| u.contains(".tmp-")));
        assert!(!urls.iter().any(|u| u.contains("a_corrupt.wav")));

        // Generic workflow with 0 media files succeeds cleanly with primary == None
        let wf_dir = dir.join("wf-nomedia");
        std::fs::create_dir_all(&wf_dir).unwrap();
        std::fs::write(wf_dir.join("workflow.py"), b"print('hi')").unwrap();
        std::fs::write(wf_dir.join("report.json"), b"{\"ok\":true}").unwrap();
        let (wf_urls, wf_primary) = collect_job_artifacts("wf-nomedia", "workflow", &wf_dir);
        assert_eq!(wf_primary, None);
        assert_eq!(wf_urls, vec!["/api/artifacts/wf-nomedia/report.json"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn legacy_readonly_resolution_handles_metadata_dir_and_missing_without_mutating_db() {
        use crate::ledger::JobRecord;

        let dir = std::env::temp_dir().join(format!("mira-legacy-compat-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        std::fs::create_dir_all(&outputs_dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "legacy-test-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);

        // 1. Legacy music job whose DB artifact_path erroneously points to metadata.json,
        // while disk has metadata.json + cover.png + valid music.wav.
        let mus_dir = outputs_dir.join("mus-legacy1");
        std::fs::create_dir_all(&mus_dir).unwrap();
        std::fs::write(mus_dir.join("metadata.json"), r#"{"prompt":"lofi rain"}"#).unwrap();
        std::fs::write(mus_dir.join("cover.png"), b"\x89PNG\r\n\x1a\ncoverdata").unwrap();
        std::fs::write(mus_dir.join("music.wav"), b"RIFF\x24\x00\x00\x00WAVEfmt ").unwrap();

        let make_rec = |id: &str, modality: &str, artifact_path: Option<String>| JobRecord {
            id: id.to_string(),
            modality: modality.to_string(),
            node: "mac_local".to_string(),
            model: "test-model".to_string(),
            status: "succeeded".to_string(),
            created_at: Utc::now().to_rfc3339(),
            finished_at: Some(Utc::now().to_rfc3339()),
            duration_ms: Some(1200),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(1.2),
            estimated_cu: None,
            artifact_path,
            summary: Some("legacy".to_string()),
            error: None,
            delivery_state: None,
            remote_handle: None,
            request_mode: None,
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        };

        state
            .ledger
            .record_job(make_rec(
                "mus-legacy1",
                "music",
                Some("/api/artifacts/mus-legacy1/metadata.json".to_string()),
            ))
            .await;

        // 2. Legacy image job whose DB artifact_path points to raw directory, disk has ref.png + output.webp
        let img_dir = outputs_dir.join("img-legacy2");
        std::fs::create_dir_all(&img_dir).unwrap();
        std::fs::write(img_dir.join("ref.png"), b"\x89PNG\r\n\x1a\nrefdata").unwrap();
        std::fs::write(img_dir.join("output.webp"), b"RIFF\x10\x00\x00\x00WEBPVP8 ").unwrap();
        state
            .ledger
            .record_job(make_rec(
                "img-legacy2",
                "image",
                Some(img_dir.to_string_lossy().into_owned()),
            ))
            .await;

        // 3. Legacy music job whose disk artifact was deleted (truly missing on disk)
        state
            .ledger
            .record_job(make_rec(
                "mus-missing3",
                "music",
                Some("/api/artifacts/mus-missing3/music.wav".to_string()),
            ))
            .await;

        // 4. Generic workflow job with 0 media files -> must NOT be marked artifact_missing
        let wf_dir = outputs_dir.join("wf-empty4");
        std::fs::create_dir_all(&wf_dir).unwrap();
        std::fs::write(wf_dir.join("workflow.py"), b"print(1)").unwrap();
        state
            .ledger
            .record_job(make_rec("wf-empty4", "workflow", None))
            .await;

        // 5. Voice TTS job using local path convention (must stay compatible)
        let tts_dir = outputs_dir.join("tts-voice5");
        std::fs::create_dir_all(&tts_dir).unwrap();
        let tts_wav = tts_dir.join("speech.wav");
        std::fs::write(&tts_wav, b"RIFF\x24\x00\x00\x00WAVEfmt ").unwrap();
        state
            .ledger
            .record_job(make_rec(
                "tts-voice5",
                "tts",
                Some(tts_wav.to_string_lossy().into_owned()),
            ))
            .await;

        state.ledger.shutdown().await;

        let router = build_router(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // Check GET /api/jobs
        let list_json: serde_json::Value = client
            .get(format!("{base}/api/jobs?limit=20"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let history = list_json["history"].as_array().unwrap();
        let find_h = |id: &str| {
            history
                .iter()
                .find(|j| j["id"].as_str() == Some(id))
                .cloned()
                .unwrap()
        };

        let h_mus = find_h("mus-legacy1");
        assert_eq!(
            h_mus["artifact_path"].as_str(),
            Some("/api/artifacts/mus-legacy1/music.wav")
        );
        assert!(h_mus.get("artifact_missing").is_none());

        let h_img = find_h("img-legacy2");
        assert_eq!(
            h_img["artifact_path"].as_str(),
            Some("/api/artifacts/img-legacy2/output.webp")
        );
        assert!(h_img.get("artifact_missing").is_none());

        let h_miss = find_h("mus-missing3");
        assert_eq!(
            h_miss["artifact_path"].as_str(),
            Some("/api/artifacts/mus-missing3/music.wav")
        );
        assert_eq!(h_miss["artifact_missing"].as_bool(), Some(true));

        let h_wf = find_h("wf-empty4");
        assert!(h_wf["artifact_path"].is_null());
        assert!(h_wf.get("artifact_missing").is_none());

        let h_tts = find_h("tts-voice5");
        assert_eq!(
            h_tts["artifact_path"].as_str(),
            Some(tts_wav.to_string_lossy().as_ref())
        );
        assert!(h_tts.get("artifact_missing").is_none());

        // Check GET /api/jobs/{id} ledger fallback (none of these are in in-memory JobRegistry!)
        let get_mus: serde_json::Value = client
            .get(format!("{base}/api/jobs/mus-legacy1"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(get_mus["id"], "mus-legacy1");
        assert_eq!(get_mus["status"], "succeeded");
        assert_eq!(
            get_mus["artifact_path"],
            "/api/artifacts/mus-legacy1/music.wav"
        );
        assert_eq!(
            get_mus["artifacts"][0],
            "/api/artifacts/mus-legacy1/music.wav"
        );
        assert!(get_mus.get("artifact_missing").is_none());

        let get_miss: serde_json::Value = client
            .get(format!("{base}/api/jobs/mus-missing3"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(get_miss["id"], "mus-missing3");
        assert_eq!(get_miss["artifact_missing"], true);
        assert_eq!(
            get_miss["artifact_path"],
            "/api/artifacts/mus-missing3/music.wav"
        );

        // Check GET /api/gallery
        let gallery_json: serde_json::Value = client
            .get(format!("{base}/api/gallery?limit=20"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let items = gallery_json["items"].as_array().unwrap();
        let g_mus = items
            .iter()
            .find(|i| i["job_id"] == "mus-legacy1")
            .expect("mus-legacy1 should appear in gallery");
        assert_eq!(g_mus["media_url"], "/api/artifacts/mus-legacy1/music.wav");
        let g_img = items
            .iter()
            .find(|i| i["job_id"] == "img-legacy2")
            .expect("img-legacy2 should appear in gallery");
        assert_eq!(g_img["media_url"], "/api/artifacts/img-legacy2/output.webp");
        let g_tts = items
            .iter()
            .find(|i| i["job_id"] == "tts-voice5")
            .expect("tts-voice5 should appear in gallery");
        assert_eq!(g_tts["media_url"], "/api/artifacts/tts-voice5/speech.wav");
        assert!(
            !items.iter().any(|i| i["job_id"] == "mus-missing3"),
            "missing artifact must not appear as broken gallery item"
        );
        assert!(
            !items.iter().any(|i| i["job_id"] == "wf-empty4"),
            "0-media workflow must not appear in gallery"
        );

        // Verify SQLite rows were NEVER mutated by read-only resolution!
        let db_mus = state.ledger.get_job("mus-legacy1").unwrap().unwrap();
        assert_eq!(
            db_mus.artifact_path.as_deref(),
            Some("/api/artifacts/mus-legacy1/metadata.json")
        );
        let db_img = state.ledger.get_job("img-legacy2").unwrap().unwrap();
        assert_eq!(
            db_img.artifact_path.as_deref(),
            Some(img_dir.to_string_lossy().as_ref())
        );
        let db_miss = state.ledger.get_job("mus-missing3").unwrap().unwrap();
        assert_eq!(
            db_miss.artifact_path.as_deref(),
            Some("/api/artifacts/mus-missing3/music.wav")
        );

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn http_job_cancel_idempotency_and_delete_conflict_guards() {
        let dir = std::env::temp_dir().join(format!("mira-gw-life-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.server.api_key = "test-life-key".to_string();

        let cfg_path = dir.join("mira.toml");
        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);
        let app = build_router(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let base = format!("http://{addr}");
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // 1. Active running job -> cancel transitions to cancelling; repeat cancel is idempotent; DELETE returns 409
        let _rx1 = state.jobs.create_job(
            "img-act1".into(),
            "image".into(),
            "wsl_cuda".into(),
            "flux".into(),
        );
        let c1 = client
            .post(format!("{base}/api/jobs/img-act1/cancel"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(c1.status(), StatusCode::OK);
        let c1_json: serde_json::Value = c1.json().await.unwrap();
        assert_eq!(c1_json["status"], "cancelling");
        assert_eq!(c1_json["cancelled"], true);

        let c2 = client
            .post(format!("{base}/api/jobs/img-act1/cancel"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(c2.status(), StatusCode::OK);
        let c2_json: serde_json::Value = c2.json().await.unwrap();
        assert_eq!(c2_json["status"], "cancelling");
        assert_eq!(c2_json["cancelled"], true);

        let del_cancelling = client
            .delete(format!("{base}/api/jobs/img-act1"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_cancelling.status(), StatusCode::CONFLICT);

        // 2. Terminal job with cleanup_state = pending_confirm still blocks DELETE with 409
        assert!(state.jobs.finish_job_with_cleanup(
            "img-act1",
            "cancelled",
            Vec::new(),
            Some("remote teardown unconfirmed".into()),
            false,
        ));
        let c3 = client
            .post(format!("{base}/api/jobs/img-act1/cancel"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(c3.status(), StatusCode::OK);
        let c3_json: serde_json::Value = c3.json().await.unwrap();
        assert_eq!(c3_json["status"], "cancelled");
        assert_eq!(c3_json["cancelled"], false);

        let del_pending = client
            .delete(format!("{base}/api/jobs/img-act1"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_pending.status(), StatusCode::CONFLICT);

        // 3. Clean terminal job -> late cancel returns 200 cancelled=false and preserves succeeded; DELETE succeeds
        let _rx2 = state.jobs.create_job(
            "img-done2".into(),
            "image".into(),
            "mac_local".into(),
            "m".into(),
        );
        state.jobs.finish_job(
            "img-done2",
            "succeeded",
            vec!["/api/artifacts/img-done2/output.png".into()],
            None,
        );
        let c_late = client
            .post(format!("{base}/api/jobs/img-done2/cancel"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(c_late.status(), StatusCode::OK);
        let c_late_json: serde_json::Value = c_late.json().await.unwrap();
        assert_eq!(c_late_json["status"], "succeeded");
        assert_eq!(c_late_json["cancelled"], false);
        assert_eq!(state.jobs.get("img-done2").unwrap().status, "succeeded");

        let del_ok = client
            .delete(format!("{base}/api/jobs/img-done2"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_ok.status(), StatusCode::OK);

        // 4. Ledger-only terminal job returns 200 idempotently with cancelled=false; unknown job returns 404
        let now = chrono::Utc::now().to_rfc3339();
        state
            .ledger
            .record_job_commit(crate::ledger::JobRecord {
                id: "img-ledger3".into(),
                modality: "image".into(),
                node: "colab".into(),
                model: "h3".into(),
                status: "succeeded".into(),
                created_at: now.clone(),
                finished_at: Some(now),
                duration_ms: Some(500),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: None,
                estimated_cu: None,
                artifact_path: None,
                summary: None,
                error: None,
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
            .unwrap();
        let c_ledger = client
            .post(format!("{base}/api/jobs/img-ledger3/cancel"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(c_ledger.status(), StatusCode::OK);
        let c_ledger_json: serde_json::Value = c_ledger.json().await.unwrap();
        assert_eq!(c_ledger_json["status"], "succeeded");
        assert_eq!(c_ledger_json["cancelled"], false);

        let c_404 = client
            .post(format!("{base}/api/jobs/no-such-job/cancel"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(c_404.status(), StatusCode::NOT_FOUND);

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn colab_fetch_failure_decouples_gpu_lock_and_recovers_via_fetch_endpoint_with_zero_reinference()
     {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Notify;

        #[derive(Clone)]
        struct MockColabState {
            prompt_hits: Arc<AtomicUsize>,
            view_hits: Arc<AtomicUsize>,
            view_mode: Arc<std::sync::Mutex<&'static str>>,
            view_entered: Arc<Notify>,
            view_release: Arc<Notify>,
            last_prompt_id: Arc<std::sync::Mutex<String>>,
        }

        let mock = MockColabState {
            prompt_hits: Arc::new(AtomicUsize::new(0)),
            view_hits: Arc::new(AtomicUsize::new(0)),
            view_mode: Arc::new(std::sync::Mutex::new("fail_503")),
            view_entered: Arc::new(Notify::new()),
            view_release: Arc::new(Notify::new()),
            last_prompt_id: Arc::new(std::sync::Mutex::new(String::new())),
        };

        let mock_router = Router::new()
            .route(
                "/_gate/status",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "state": "ready",
                        "accelerator": "G4",
                        "profile": "minimax-h3-studio",
                        "cu_used": 1.0,
                        "vlm": { "state": "unloaded" }
                    }))
                }),
            )
            .route(
                "/_gate/profiles",
                get(|| async { axum::Json(serde_json::json!({ "profiles": [] })) }),
            )
            .route(
                "/system_stats",
                get(|| async { axum::Json(serde_json::json!({ "system": {} })) }),
            )
            .route(
                "/object_info/CLIPLoader",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "CLIPLoader": {
                            "input": {
                                "required": {
                                    "clip_name": [["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"]]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/prompt",
                post({
                    let mock = mock.clone();
                    move |axum::Json(body): axum::Json<serde_json::Value>| {
                        let mock = mock.clone();
                        async move {
                            mock.prompt_hits.fetch_add(1, Ordering::SeqCst);
                            let pid = body["prompt_id"].as_str().unwrap_or("p-mock").to_string();
                            *mock.last_prompt_id.lock().unwrap() = pid.clone();
                            axum::Json(serde_json::json!({ "prompt_id": pid }))
                        }
                    }
                }),
            )
            .route(
                "/history/{pid}",
                get(|Path(pid): Path<String>| async move {
                    axum::Json(serde_json::json!({
                        pid: {
                            "status": { "status_str": "success" },
                            "outputs": {
                                "9": {
                                    "images": [{
                                        "filename": "mira_recovered_00001.png",
                                        "subfolder": "mira",
                                        "type": "output"
                                    }]
                                }
                            }
                        }
                    }))
                }),
            )
            .route(
                "/view",
                get({
                    let mock = mock.clone();
                    move || {
                        let mock = mock.clone();
                        async move {
                            mock.view_hits.fetch_add(1, Ordering::SeqCst);
                            let mode = *mock.view_mode.lock().unwrap();
                            mock.view_entered.notify_one();
                            mock.view_release.notified().await;
                            match mode {
                                "fail_503" => {
                                    (StatusCode::SERVICE_UNAVAILABLE, "transient gateway reset")
                                        .into_response()
                                }
                                "gone_404" => (StatusCode::NOT_FOUND, "expired").into_response(),
                                _ => {
                                    (
                                        StatusCode::OK,
                                        [(
                                            header::CONTENT_TYPE,
                                            HeaderValue::from_static("image/png"),
                                        )],
                                        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRmock-recovered-png"
                                            .to_vec(),
                                    )
                                        .into_response()
                                }
                            }
                        }
                    }
                }),
            );

        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_srv = tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_router).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-fetch-rec-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.server.api_key = "test-fetch-key".to_string();
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_COLAB_GATE.to_string(),
                base_url: Some(format!("http://{mock_addr}")),
                model_cache_dir: Some(dir.join("colab-state").to_string_lossy().into_owned()),
                ..Default::default()
            },
        );

        let cfg_path = dir.join("mira.toml");
        let state = make_test_state(&dir, cfg.clone(), cfg_path, Some(Duration::from_millis(20)));
        let app = build_router(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://{addr}");
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // 1. Trigger a Colab image job; /view will pause and then return 503.
        let gen_resp: serde_json::Value = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "prompt": "editorial ceramic lantern",
                "node": "colab",
                "model": "colab/minimax-h3-image"
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let job_id = gen_resp["job_id"].as_str().unwrap().to_string();

        // Wait until /view is actively downloading.
        tokio::time::timeout(Duration::from_secs(5), mock.view_entered.notified())
            .await
            .expect("mock /view must be reached");

        // GPU lock MUST ALREADY be released before /view download begins!
        {
            let gpu_lease = state.colab.gpu_lease_for("colab");
            let guard = gpu_lease.try_write();
            assert!(
                guard.is_ok(),
                "Colab GPU lease must be released before /view artifact download"
            );
        }

        // Let /view return 503 to simulate post-inference fetch failure.
        mock.view_release.notify_one();

        // Poll until job terminates as failed with delivery_state=fetch_failed.
        let mut failed_job = serde_json::Value::Null;
        for _ in 0..80 {
            let j: serde_json::Value = client
                .get(format!("{base}/api/jobs/{job_id}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if j["status"].as_str() == Some("failed") {
                failed_job = j;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(failed_job["status"], "failed");
        assert_eq!(failed_job["delivery_state"], "fetch_failed");
        assert_eq!(failed_job["fetch_retryable"], true);
        assert!(
            failed_job["error"]
                .as_str()
                .unwrap_or("")
                .contains("artwork generated, remote fetch failed"),
            "unexpected error: {failed_job:?}"
        );
        assert_eq!(mock.prompt_hits.load(Ordering::SeqCst), 1);

        // Verify SQLite row persisted delivery_state and structured RemoteFetchHandle.
        let db_rec = state.ledger.get_job(&job_id).unwrap().unwrap();
        assert_eq!(db_rec.delivery_state.as_deref(), Some("fetch_failed"));
        assert!(db_rec.artifact_path.is_none());
        let parsed_handle = crate::ledger::RemoteFetchHandle::parse_validated(
            db_rec.remote_handle.as_deref().unwrap(),
        )
        .expect("stored remote_handle must validate");
        assert!(matches!(
            parsed_handle,
            crate::ledger::RemoteFetchHandle::ColabComfy { ref filename, ref subfolder, .. }
            if filename == "mira_recovered_00001.png" && subfolder == "mira"
        ));

        // 2. Unauthenticated POST /api/jobs/{id}/fetch must return 401.
        let unauth = client
            .post(format!("{base}/api/jobs/{job_id}/fetch"))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // 3. Switch /view to succeed, hold the Colab GPU write lease (proving /fetch needs NO GPU lock),
        //    and verify concurrent /fetch + DELETE both return 409 Conflict while fetch #1 is in-flight!
        *mock.view_mode.lock().unwrap() = "ok_png";
        let gpu_lease = state.colab.gpu_lease_for("colab");
        let _held_gpu = gpu_lease.write().await;

        let fetch1_client = client.clone();
        let fetch1_url = format!("{base}/api/jobs/{job_id}/fetch");
        let fetch1_key = cfg.server.api_key.clone();
        let fetch1_task = tokio::spawn(async move {
            fetch1_client
                .post(fetch1_url)
                .bearer_auth(fetch1_key)
                .send()
                .await
                .unwrap()
        });

        tokio::time::timeout(Duration::from_secs(5), mock.view_entered.notified())
            .await
            .expect("retry /view must be entered even while GPU lock is held");

        // Concurrent /fetch returns 409 Conflict
        let fetch2 = client
            .post(format!("{base}/api/jobs/{job_id}/fetch"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(fetch2.status(), StatusCode::CONFLICT);

        // DELETE blocked with 409 Conflict while fetch retry is in-flight
        let del_inflight = client
            .delete(format!("{base}/api/jobs/{job_id}"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_inflight.status(), StatusCode::CONFLICT);

        // Release /view and await recovery completion (still holding _held_gpu!)
        mock.view_release.notify_one();
        let fetch1_resp = fetch1_task.await.unwrap();
        assert_eq!(fetch1_resp.status(), StatusCode::OK);
        let fetch1_json: serde_json::Value = fetch1_resp.json().await.unwrap();
        assert_eq!(fetch1_json["status"], "succeeded");
        assert_eq!(fetch1_json["delivery_state"], "local");
        assert_eq!(
            fetch1_json["artifact_path"],
            format!("/api/artifacts/{job_id}/output.png")
        );
        drop(_held_gpu);

        // Zero re-inference occurred!
        assert_eq!(mock.prompt_hits.load(Ordering::SeqCst), 1);

        // /api/jobs/{id} and /api/gallery immediately reflect the recovered artifact
        let recovered_job: serde_json::Value = client
            .get(format!("{base}/api/jobs/{job_id}"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(recovered_job["status"], "succeeded");
        assert_eq!(recovered_job["delivery_state"], "local");
        assert!(recovered_job.get("fetch_retryable").is_none());
        assert_eq!(
            recovered_job["artifacts"][0],
            format!("/api/artifacts/{job_id}/output.png")
        );

        let gallery: serde_json::Value = client
            .get(format!("{base}/api/gallery?limit=10"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            gallery["items"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item["job_id"] == job_id),
            "recovered job must immediately appear in /api/gallery"
        );

        // 4. Expired 410 Gone transitions delivery_state to expired and clears remote_handle
        let now = chrono::Utc::now().to_rfc3339();
        let expired_handle = crate::ledger::RemoteFetchHandle::ColabComfy {
            node_id: "colab".into(),
            prompt_id: "p-exp".into(),
            filename: "gone.png".into(),
            subfolder: "".into(),
            file_type: "output".into(),
        }
        .to_json_string()
        .unwrap();
        state
            .ledger
            .record_job_commit(crate::ledger::JobRecord {
                id: "img-expired1".into(),
                modality: "image".into(),
                node: "colab".into(),
                model: "colab/minimax-h3-image".into(),
                status: "failed".into(),
                created_at: now.clone(),
                finished_at: Some(now.clone()),
                duration_ms: Some(1500),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(1.5),
                estimated_cu: Some(0.1),
                artifact_path: None,
                summary: None,
                error: Some("artwork generated, remote fetch failed: timeout".into()),
                delivery_state: Some("fetch_failed".into()),
                remote_handle: Some(expired_handle),
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
            .unwrap();
        *mock.view_mode.lock().unwrap() = "gone_404";
        let exp_task = tokio::spawn({
            let c = client.clone();
            let u = format!("{base}/api/jobs/img-expired1/fetch");
            let k = cfg.server.api_key.clone();
            async move { c.post(u).bearer_auth(k).send().await.unwrap() }
        });
        tokio::time::timeout(Duration::from_secs(5), mock.view_entered.notified())
            .await
            .expect("mock /view must be called for expired check");
        mock.view_release.notify_one();
        let exp_resp = exp_task.await.unwrap();
        assert_eq!(exp_resp.status(), StatusCode::GONE);
        let exp_row = state.ledger.get_job("img-expired1").unwrap().unwrap();
        assert_eq!(exp_row.delivery_state.as_deref(), Some("expired"));
        assert!(exp_row.remote_handle.is_none());

        // 5. Path-traversal remote_handle in DB is rejected with 400 Bad Request
        state
            .ledger
            .record_job_commit(crate::ledger::JobRecord {
                id: "img-trav1".into(),
                modality: "image".into(),
                node: "wsl_cuda".into(),
                model: "flux".into(),
                status: "failed".into(),
                created_at: now.clone(),
                finished_at: Some(now),
                duration_ms: Some(1000),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(1.0),
                estimated_cu: None,
                artifact_path: None,
                summary: None,
                error: Some("artwork generated, remote fetch failed".into()),
                delivery_state: Some("fetch_failed".into()),
                remote_handle: Some(
                    r#"{"kind":"wsl_tmp","node_id":"wsl_cuda","job_id":"../etc/passwd"}"#
                        .to_string(),
                ),
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
            .unwrap();
        let trav_resp = client
            .post(format!("{base}/api/jobs/img-trav1/fetch"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(trav_resp.status(), StatusCode::BAD_REQUEST);

        srv.abort();
        mock_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn video_capability_matrix_and_failover_and_post_route_image_warnings_and_ssh_ttl() {
        let dir = std::env::temp_dir().join(format!("mira-vid-cap-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        std::fs::create_dir_all(&outputs_dir).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-vidcap-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "wsl_cuda".to_string(),
            NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("mira_no_such_user@127.0.0.1".to_string()),
                fallback_node: Some("mac_local".to_string()),
                ..Default::default()
            },
        );
        cfg.nodes.insert(
            "rtx_lab".to_string(),
            NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("lab-4090.invalid".to_string()),
                ..Default::default()
            },
        );
        cfg.nodes.insert(
            "colab_disabled".to_string(),
            NodeConfig {
                enabled: false,
                kind: KIND_COLAB_GATE.to_string(),
                base_url: Some("http://127.0.0.1:19998".to_string()),
                ..Default::default()
            },
        );
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_COLAB_GATE.to_string(),
                base_url: Some("http://127.0.0.1:19999".to_string()),
                ..Default::default()
            },
        );

        let cfg_path = dir.join("mira.toml");
        std::fs::write(&cfg_path, "").unwrap();
        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);

        // 1. Per-node SSH health TTL expiration + config invalidation forcing fresh probe & failover
        state.telemetry.record_wsl_reachability("wsl_cuda", true);
        let fresh_dec = api_media::resolve_route_with_health(
            &state,
            crate::router::RouteModality::Video,
            Some("wsl_cuda"),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            fresh_dec.target,
            crate::router::RouteTarget::RemoteSsh("wsl_cuda".into()),
            "fresh reachable cache must avoid redundant SSH probe"
        );

        // Age wsl_cuda past 45s TTL -> triggers fresh quick_reachability_check (fails) -> failover to mac_local
        state
            .telemetry
            .set_wsl_node_age_for_test("wsl_cuda", Duration::from_secs(60));
        let expired_dec = api_media::resolve_route_with_health(
            &state,
            crate::router::RouteModality::Video,
            Some("wsl_cuda"),
            None,
        )
        .await
        .unwrap();
        assert_eq!(expired_dec.target, crate::router::RouteTarget::MacLocal);
        assert!(expired_dec.used_fallback);
        assert_eq!(
            state
                .telemetry
                .fresh_wsl_reachable("wsl_cuda", Duration::from_secs(45)),
            Some(false),
            "fresh probe result must be cached in per-node telemetry"
        );

        // Re-seed reachable=true, then update node via API -> invalidate_node_health forces fresh probe/failover!
        state.telemetry.record_wsl_reachability("wsl_cuda", true);
        let mac_mlx_ref = Arc::clone(&state.mac_mlx);
        let mlx_guard = mac_mlx_ref.mlx_lock.lock().await;
        let jobs_ref = Arc::clone(&state.jobs);
        let state_ref = Arc::clone(&state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        let upd = client
            .put(format!("{base}/api/nodes/wsl_cuda"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "kind": "remote_ssh",
                "enabled": true,
                "ssh_host": "mira_no_such_user@127.0.0.1",
                "fallback_node": "mac_local"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(upd.status(), StatusCode::OK);
        assert_eq!(
            state_ref
                .telemetry
                .fresh_wsl_reachable("wsl_cuda", Duration::from_secs(45)),
            None,
            "node config mutation must invalidate cached SSH health"
        );

        // 2. Verify /api/nodes exposes read-only media_capabilities on every node
        let nodes_json: serde_json::Value = client
            .get(format!("{base}/api/nodes"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let node_items = nodes_json["nodes"].as_array().unwrap();
        let mac_view = node_items.iter().find(|n| n["id"] == "mac_local").unwrap();
        assert_eq!(
            mac_view["media_capabilities"]["video"]["supports_custom_fps"],
            false
        );
        let wsl_view = node_items.iter().find(|n| n["id"] == "wsl_cuda").unwrap();
        assert_eq!(
            wsl_view["media_capabilities"]["video_h3_ref2v"]["supports_input_audio"],
            true
        );
        assert_eq!(
            wsl_view["media_capabilities"]["video_h3_ref2v"]["max_reference_images"],
            9
        );
        let colab_view = node_items.iter().find(|n| n["id"] == "colab").unwrap();
        assert_eq!(
            colab_view["media_capabilities"]["video"]["supports_custom_fps"],
            true
        );
        assert_eq!(
            colab_view["media_capabilities"]["video"]["supports_custom_guidance"],
            false
        );

        // 3. Video capability matrix — explicit MacLocal rejects unsupported params and suggests ONLY enabled nodes
        let mac_bad = client
            .post(format!("{base}/api/videos/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "prompt": "sunset timelapse",
                "input_image_base64": "iVBORw0KGgo=",
                "lora": "style.safetensors",
                "fps": 16,
                "guidance": 7.5,
                "negative_prompt": "blurry",
                "encoder": "nvfp4"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(mac_bad.status(), StatusCode::BAD_REQUEST);
        let mac_bad_msg = mac_bad.json::<serde_json::Value>().await.unwrap()["error"]["message"]
            .as_str()
            .unwrap_or("")
            .to_string();
        assert!(
            mac_bad_msg.contains("mac_local")
                && mac_bad_msg.contains("reference image")
                && mac_bad_msg.contains("lora")
                && mac_bad_msg.contains("fps")
                && mac_bad_msg.contains("guidance")
                && mac_bad_msg.contains("negative_prompt")
                && mac_bad_msg.contains("encoder")
                && !mac_bad_msg.contains("colab_disabled"),
            "unexpected Mac rejection: {mac_bad_msg}"
        );

        // 4. Legacy Web UI default payload on MacLocal (fps=24, guidance=5.0, encoder="auto") MUST still be accepted!
        let mac_legacy_ok = client
            .post(format!("{base}/api/videos/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "prompt": "calm river in mist",
                "width": 1280,
                "height": 704,
                "num_frames": 49,
                "fps": 24,
                "steps": 24,
                "guidance": 5.0,
                "lora": null,
                "lora_scale": 1.0,
                "negative_prompt": null,
                "input_images_base64": [],
                "encoder": "auto"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(mac_legacy_ok.status(), StatusCode::ACCEPTED);
        let mac_vid_id = mac_legacy_ok.json::<serde_json::Value>().await.unwrap()["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(jobs_ref.get(&mac_vid_id).unwrap().node, "mac_local");
        assert!(jobs_ref.cancel_job(&mac_vid_id));

        // 5. Failover wsl_cuda (unreachable) -> mac_local with custom fps/ref image MUST reject (no silent drop!)
        state_ref
            .telemetry
            .record_wsl_reachability("wsl_cuda", false);
        let fb_vid_bad = client
            .post(format!("{base}/api/videos/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "wsl_cuda",
                "prompt": "city rain",
                "input_image_base64": "iVBORw0KGgo=",
                "fps": 16
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(fb_vid_bad.status(), StatusCode::BAD_REQUEST);
        let fb_vid_msg = fb_vid_bad.json::<serde_json::Value>().await.unwrap()["error"]["message"]
            .as_str()
            .unwrap_or("")
            .to_string();
        assert!(
            fb_vid_msg.contains("wsl_cuda")
                && fb_vid_msg.contains("mac_local")
                && fb_vid_msg.contains("reference image")
                && fb_vid_msg.contains("fps")
                && fb_vid_msg.contains("rtx_lab"),
            "unexpected failover rejection: {fb_vid_msg}"
        );

        // 6. Direct capability matrix checks for Colab, WSL H3, WSL H3 Ref2V, and WSL Wan/diffusers
        let cfg_snap = state_ref.cfg_snapshot();
        let make_vid_req = |json: serde_json::Value| -> crate::wsl::VideoGenRequest {
            serde_json::from_value(json).unwrap()
        };

        // Colab: rejects multi-ref, audio, negative_prompt, encoder, non-default guidance; accepts 1 ref + lora + custom fps
        let colab_dec = crate::router::RouteDecision {
            target: crate::router::RouteTarget::Colab("colab".into()),
            used_fallback: false,
            fallback_from: None,
        };
        assert!(
            api_media::validate_video_request_for_target(
                &make_vid_req(serde_json::json!({
                    "prompt": "ok",
                    "input_image_base64": "a",
                    "lora": "turbo",
                    "fps": 16
                })),
                &colab_dec,
                "colab/minimax-h3-video",
                &cfg_snap.nodes,
            )
            .is_ok()
        );
        let colab_err = api_media::validate_video_request_for_target(
            &make_vid_req(serde_json::json!({
                "prompt": "bad",
                "input_images_base64": ["a", "b"],
                "input_audio_base64": "aud",
                "negative_prompt": "blur",
                "encoder": "int8",
                "guidance": 6.5
            })),
            &colab_dec,
            "colab/minimax-h3-video",
            &cfg_snap.nodes,
        )
        .unwrap_err()
        .to_string();
        assert!(
            colab_err.contains("multiple reference images")
                && colab_err.contains("input_audio_base64")
                && colab_err.contains("negative_prompt")
                && colab_err.contains("encoder")
                && colab_err.contains("guidance")
        );

        // RemoteSsh H3 (non-Ref2V): rejects negative_prompt, non-default guidance, multi-ref, audio; accepts 1 ref + encoder + lora + custom fps
        let wsl_dec = crate::router::RouteDecision {
            target: crate::router::RouteTarget::RemoteSsh("rtx_lab".into()),
            used_fallback: false,
            fallback_from: None,
        };
        assert!(
            api_media::validate_video_request_for_target(
                &make_vid_req(serde_json::json!({
                    "prompt": "ok h3",
                    "input_image_base64": "a",
                    "encoder": "nvfp4",
                    "lora": "turbo",
                    "fps": 30
                })),
                &wsl_dec,
                "wsl/minimax-h3-video",
                &cfg_snap.nodes,
            )
            .is_ok()
        );
        let h3_ref_err = api_media::validate_video_request_for_target(
            &make_vid_req(serde_json::json!({
                "prompt": "need ref2v",
                "input_images_base64": ["a", "b"],
                "input_audio_base64": "aud"
            })),
            &wsl_dec,
            "wsl/minimax-h3-video",
            &cfg_snap.nodes,
        )
        .unwrap_err()
        .to_string();
        assert!(h3_ref_err.contains("wsl/minimax-h3-ref2v"));

        // RemoteSsh H3 Ref2V: accepts multi-ref + audio + encoder + custom fps; rejects negative_prompt & non-default guidance
        assert!(
            api_media::validate_video_request_for_target(
                &make_vid_req(serde_json::json!({
                    "prompt": "ok ref2v",
                    "input_images_base64": ["a", "b"],
                    "input_audio_base64": "aud",
                    "encoder": "nvfp4",
                    "fps": 24
                })),
                &wsl_dec,
                "wsl/minimax-h3-ref2v",
                &cfg_snap.nodes,
            )
            .is_ok()
        );
        assert!(
            api_media::validate_video_request_for_target(
                &make_vid_req(serde_json::json!({
                    "prompt": "bad ref2v",
                    "negative_prompt": "ugly",
                    "guidance": 7.0
                })),
                &wsl_dec,
                "wsl/minimax-h3-ref2v",
                &cfg_snap.nodes,
            )
            .is_err()
        );

        // RemoteSsh non-H3 (Wan diffusers): accepts negative_prompt + guidance + 1 ref + lora; rejects multi-ref, audio, encoder
        assert!(
            api_media::validate_video_request_for_target(
                &make_vid_req(serde_json::json!({
                    "prompt": "ok wan",
                    "input_image_base64": "a",
                    "negative_prompt": "blurry",
                    "guidance": 6.5,
                    "fps": 16
                })),
                &wsl_dec,
                "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                &cfg_snap.nodes,
            )
            .is_ok()
        );
        let wan_err = api_media::validate_video_request_for_target(
            &make_vid_req(serde_json::json!({
                "prompt": "bad wan",
                "input_images_base64": ["a", "b"],
                "input_audio_base64": "aud",
                "encoder": "nvfp4"
            })),
            &wsl_dec,
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            &cfg_snap.nodes,
        )
        .unwrap_err()
        .to_string();
        assert!(
            wan_err.contains("multiple reference images")
                && wan_err.contains("input_audio_base64")
                && wan_err.contains("encoder")
        );

        // 7. api_generate_image computes guardrail warnings AFTER route resolution (no false H3 warning on Mac!)
        let mac_img_resp: serde_json::Value = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "prompt": "quiet studio portrait",
                "steps": 20
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            mac_img_resp.get("warnings").is_none(),
            "mac_local with omitted model must NOT emit false wsl/minimax-h3-image distilled-steps warning: {mac_img_resp:?}"
        );
        if let Some(jid) = mac_img_resp["job_id"].as_str() {
            let _ = jobs_ref.cancel_job(jid);
        }

        drop(mlx_guard);
        tokio::time::sleep(Duration::from_millis(30)).await;
        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn colab_vlm_proxy_records_resolved_custom_node_id_in_ledger() {
        let mock_vlm = Router::new()
            .route(
                "/_gate/status",
                get(|| async {
                    Json(serde_json::json!({
                        "state": "ready",
                        "accelerator": "G4",
                        "vlm": { "model": "qwen3.8-27b-heretic", "context": 131072, "state": "ready" }
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    Json(serde_json::json!({
                        "id": "chatcmpl-custom-colab",
                        "object": "chat.completion",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "hi from colab_g4" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9 }
                    }))
                }),
            );
        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let mock_srv = tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_vlm).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-colab-vlm-id-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-vlm-id-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "colab_g4".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_COLAB_GATE.to_string(),
                base_url: Some(format!("http://{mock_addr}")),
                ..Default::default()
            },
        );
        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let ledger_ref = Arc::clone(&state.ledger);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "model": "colab/qwen3.8-27b-heretic",
                "messages": [{ "role": "user", "content": "hello" }],
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.text().await.unwrap();
        ledger_ref.shutdown().await;

        let jobs = ledger_ref.list_jobs(10, Some("chat")).unwrap();
        assert!(
            jobs.iter().any(|j| j.node == "colab_g4"),
            "expected ledger job recorded with resolved node 'colab_g4', got: {jobs:?}"
        );

        srv.abort();
        mock_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn task_g_late_sse_events_job_filters_gallery_sql_and_version_contract() {
        let dir = std::env::temp_dir().join(format!("mira-task-gh-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "mira-task-gh-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let jobs_ref = Arc::clone(&state.jobs);
        let ledger_ref = Arc::clone(&state.ledger);
        let outputs_dir = state.outputs_dir.clone();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // 1. /api/version returns all 6 required fields + non-empty git_commit, 8-char web_hash, build_time
        let ver: serde_json::Value = client
            .get(format!("{base}/api/version"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(ver["name"].as_str(), Some("Mira"));
        assert!(ver["version"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(ver["slogan_zh"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(ver["slogan_en"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(ver["repo"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(ver["license"].as_str(), Some("MIT"));
        assert!(
            ver["git_commit"].as_str().is_some_and(|s| !s.is_empty()),
            "git_commit must be non-empty: {ver:?}"
        );
        let web_hash = ver["web_hash"].as_str().expect("web_hash must be present");
        assert_eq!(web_hash.len(), 8);
        assert!(web_hash.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(
            ver["build_time"].as_str().is_some_and(|s| !s.is_empty()),
            "build_time must be non-empty: {ver:?}"
        );

        // 2. Late-SSE on already-succeeded, failed, cancelled jobs in JobRegistry returns single terminal frame and closes immediately
        let _rx_ok = jobs_ref.create_job(
            "job-mem-ok".into(),
            "image".into(),
            "wsl_cuda".into(),
            "flux".into(),
        );
        jobs_ref.finish_job_with_delivery(
            "job-mem-ok",
            "succeeded",
            vec!["/api/artifacts/job-mem-ok/output.png".into()],
            None,
            true,
            Some("local".into()),
            None,
        );
        let _rx_fail = jobs_ref.create_job(
            "job-mem-fail".into(),
            "video".into(),
            "wsl_cuda".into(),
            "wan".into(),
        );
        jobs_ref.finish_job_with_delivery(
            "job-mem-fail",
            "failed",
            vec![],
            Some("remote fetch failed".into()),
            true,
            Some("fetch_failed".into()),
            Some(true),
        );
        let _rx_cancel = jobs_ref.create_job(
            "job-mem-cancel".into(),
            "image".into(),
            "mac_local".into(),
            "z".into(),
        );
        jobs_ref.finish_job(
            "job-mem-cancel",
            "cancelled",
            vec![],
            Some("cancelled by user".into()),
        );

        for (jid, expected_event, expected_status) in [
            ("job-mem-ok", "event: done", "succeeded"),
            ("job-mem-fail", "event: error", "failed"),
            ("job-mem-cancel", "event: error", "cancelled"),
        ] {
            let resp = tokio::time::timeout(
                Duration::from_secs(2),
                client
                    .get(format!("{base}/api/jobs/{jid}/events"))
                    .bearer_auth(&cfg.server.api_key)
                    .send(),
            )
            .await
            .expect("late-SSE headers must not hang")
            .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let body = tokio::time::timeout(Duration::from_secs(2), resp.text())
                .await
                .expect("late-SSE body must close immediately without hanging")
                .unwrap();
            assert!(body.contains(expected_event), "body={body}");
            assert!(
                body.contains(&format!("\"status\":\"{expected_status}\"")),
                "body={body}"
            );
            if jid == "job-mem-fail" {
                assert!(
                    body.contains("\"delivery_state\":\"fetch_failed\""),
                    "body={body}"
                );
                assert!(body.contains("\"fetch_retryable\":true"), "body={body}");
            }
        }

        // 3. Ledger-only job (not in JobRegistry / post-eviction) also yields single terminal SSE frame and closes
        let png_bytes: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0];
        let evicted_dir = outputs_dir.join("job-evicted-ok");
        std::fs::create_dir_all(&evicted_dir).unwrap();
        std::fs::write(evicted_dir.join("output.png"), png_bytes).unwrap();
        let now = Utc::now().to_rfc3339();
        ledger_ref
            .record_job_commit(crate::ledger::JobRecord {
                id: "job-evicted-ok".into(),
                modality: "image".into(),
                node: "wsl_cuda".into(),
                model: "flux".into(),
                status: "succeeded".into(),
                created_at: now.clone(),
                finished_at: Some(now.clone()),
                duration_ms: Some(900),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: Some(0.9),
                estimated_cu: None,
                artifact_path: Some("/api/artifacts/job-evicted-ok/output.png".into()),
                summary: Some("ok".into()),
                error: None,
                delivery_state: Some("local".into()),
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
            .unwrap();
        let ev_resp = tokio::time::timeout(
            Duration::from_secs(2),
            client
                .get(format!("{base}/api/jobs/job-evicted-ok/events"))
                .bearer_auth(&cfg.server.api_key)
                .send(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(ev_resp.status(), StatusCode::OK);
        let ev_body = tokio::time::timeout(Duration::from_secs(2), ev_resp.text())
            .await
            .expect("ledger-only late-SSE must close immediately")
            .unwrap();
        assert!(ev_body.contains("event: done"), "body={ev_body}");
        assert!(
            ev_body.contains("/api/artifacts/job-evicted-ok/output.png"),
            "body={ev_body}"
        );

        // 4. Unknown job returns 404 on /events
        let missing_resp = client
            .get(format!("{base}/api/jobs/no-such-job/events"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);

        // 5. Active job SSE emits initial status snapshot, then live done event, and closes cleanly
        let _rx_live = jobs_ref.create_job(
            "job-live-1".into(),
            "video".into(),
            "wsl_cuda".into(),
            "wan".into(),
        );
        jobs_ref.set_progress("job-live-1", 42.0, "sampling".into());
        let jobs_fin = Arc::clone(&jobs_ref);
        let finisher = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            jobs_fin.finish_job(
                "job-live-1",
                "succeeded",
                vec!["/api/artifacts/job-live-1/output.mp4".into()],
                None,
            );
        });
        let live_resp = client
            .get(format!("{base}/api/jobs/job-live-1/events"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(live_resp.status(), StatusCode::OK);
        let live_body = tokio::time::timeout(Duration::from_secs(3), live_resp.text())
            .await
            .expect("active SSE stream must close right after terminal frame")
            .unwrap();
        finisher.await.unwrap();
        assert!(
            live_body.contains("event: status"),
            "must emit initial snapshot: {live_body}"
        );
        assert!(
            live_body.contains("42.0"),
            "snapshot must include current progress: {live_body}"
        );
        assert!(
            live_body.contains("event: done"),
            "must emit terminal done event: {live_body}"
        );

        // 6. GET /api/jobs?modality=video&limit=1 excludes completed in-memory jobs and other modalities
        let _rx_v1 = jobs_ref.create_job(
            "vid-act-1".into(),
            "video".into(),
            "wsl_cuda".into(),
            "wan".into(),
        );
        let _rx_v2 = jobs_ref.create_job(
            "vid-act-2".into(),
            "video".into(),
            "wsl_cuda".into(),
            "wan".into(),
        );
        let _rx_img = jobs_ref.create_job(
            "img-act-1".into(),
            "image".into(),
            "wsl_cuda".into(),
            "flux".into(),
        );

        let jobs_filtered: serde_json::Value = client
            .get(format!("{base}/api/jobs?modality=video&limit=1"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let active_arr = jobs_filtered["active"].as_array().unwrap();
        assert_eq!(
            active_arr.len(),
            1,
            "active must respect limit=1: {active_arr:?}"
        );
        assert_eq!(active_arr[0]["modality"].as_str(), Some("video"));
        assert_eq!(active_arr[0]["status"].as_str(), Some("running"));

        // /api/overview active_jobs excludes terminal jobs (job-mem-ok/fail/cancel/job-live-1)
        let ov: serde_json::Value = client
            .get(format!("{base}/api/overview"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let ov_active = ov["active_jobs"].as_array().unwrap();
        assert_eq!(
            ov_active.len(),
            3,
            "overview active_jobs must contain only 3 running jobs: {ov_active:?}"
        );
        assert!(
            ov_active
                .iter()
                .all(|j| j["status"].as_str() == Some("running"))
        );
        assert_eq!(ov["today"]["window"].as_str(), Some("local_today"));

        // 7. GET /api/gallery?modality=image&limit=1 still returns succeeded image even when 3 newer failed images precede it
        let base_ts = Utc::now();
        for i in 1..=3i64 {
            let ts = (base_ts + chrono::Duration::seconds(10 + i)).to_rfc3339();
            ledger_ref
                .record_job_commit(crate::ledger::JobRecord {
                    id: format!("img-fail-newer-{i}"),
                    modality: "image".into(),
                    node: "wsl_cuda".into(),
                    model: "flux".into(),
                    status: "failed".into(),
                    created_at: ts.clone(),
                    finished_at: Some(ts),
                    duration_ms: Some(100),
                    ttft_ms: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    tok_per_sec: None,
                    rtf: None,
                    peak_vram_mb: None,
                    avg_power_w: None,
                    gpu_seconds: None,
                    estimated_cu: None,
                    artifact_path: None,
                    summary: None,
                    error: Some("oom".into()),
                    delivery_state: None,
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await
                .unwrap();
        }
        for compact in [false, true] {
            let gal: serde_json::Value = client
                .get(format!(
                    "{base}/api/gallery?modality=image&limit=1&compact={compact}"
                ))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            let items = gal["items"].as_array().unwrap();
            assert_eq!(
                items.len(),
                1,
                "gallery must filter status='succeeded' inside SQL before LIMIT: {gal:?}"
            );
            assert_eq!(items[0]["job_id"].as_str(), Some("job-evicted-ok"));
        }

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Build a spec-compliant uncompressed-DEFLATE RGB PNG of `(width, height)` in pure Rust.
    fn build_test_rgb_png(width: u32, height: u32) -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc: u32 = 0xFFFF_FFFF;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }
        fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(tag);
            out.extend_from_slice(payload);
            let crc = crc32(&out[start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }

        let row_bytes = 1 + (width as usize) * 3;
        let mut raw = Vec::with_capacity(row_bytes * (height as usize));
        for y in 0..height {
            raw.push(0); // filter = None
            for x in 0..width {
                raw.push(((x ^ y) & 0xFF) as u8);
                raw.push(((x.wrapping_mul(3).wrapping_add(y)) & 0xFF) as u8);
                raw.push(((y.wrapping_mul(5).wrapping_add(x)) & 0xFF) as u8);
            }
        }

        let mut adler_a: u32 = 1;
        let mut adler_b: u32 = 0;
        for &b in &raw {
            adler_a = (adler_a + b as u32) % 65521;
            adler_b = (adler_b + adler_a) % 65521;
        }
        let adler = (adler_b << 16) | adler_a;

        let mut zlib = Vec::with_capacity(raw.len() + 64);
        zlib.push(0x78);
        zlib.push(0x01);
        let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let is_last = idx + 1 == chunks.len();
            zlib.push(if is_last { 0x01 } else { 0x00 });
            let len = chunk.len() as u16;
            let nlen = !len;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&nlen.to_le_bytes());
            zlib.extend_from_slice(chunk);
        }
        zlib.extend_from_slice(&adler.to_be_bytes());

        let mut png = Vec::with_capacity(zlib.len() + 128);
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    fn find_test_ffmpeg() -> Option<&'static str> {
        [
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
            "ffmpeg",
        ]
        .into_iter()
        .find(|&cand| {
            std::process::Command::new(cand)
                .arg("-version")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
    }

    #[tokio::test]
    async fn discovery_endpoints_use_coalesced_cache_and_support_refresh_query() {
        let dir = std::env::temp_dir().join(format!("mira-gw-discovery-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "test-discovery-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("hf").to_string_lossy().into_owned();
        cfg.llm.scan_ttl_secs = 60;

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let arbiter_ref = Arc::clone(&state.arbiter);
        arbiter_ref.reset_test_scan_count();

        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // Default calls hit TTL cache -> 0 disk rescans
        for path in ["/v1/models", "/api/models", "/health"] {
            let resp = client
                .get(format!("{base}{path}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "path {path} must succeed");
        }
        assert_eq!(
            arbiter_ref.test_scan_count(),
            0,
            "default /v1/models, /api/models, /health must use TTL-cached discovery"
        );

        // Explicit ?refresh=true forces an immediate rescan on each endpoint
        for (idx, path) in [
            "/v1/models?refresh=true",
            "/api/models?refresh=true",
            "/health?refresh=true",
        ]
        .into_iter()
        .enumerate()
        {
            let resp = client
                .get(format!("{base}{path}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                arbiter_ref.test_scan_count(),
                idx + 1,
                "{path} must force a discovery rescan"
            );
        }

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn artifact_thumbnails_generate_cached_jpeg_fallback_on_audio_and_expose_gallery_thumb_url()
     {
        let dir = std::env::temp_dir().join(format!("mira-gw-thumb-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        std::fs::create_dir_all(outputs_dir.join("job-thumb-img")).unwrap();
        std::fs::create_dir_all(outputs_dir.join("job-thumb-audio")).unwrap();
        std::fs::create_dir_all(outputs_dir.join("job-thumb-vid")).unwrap();

        // 1. Real 1024x1024 PNG (~3.1 MB uncompressed DEFLATE)
        let large_png = build_test_rgb_png(1024, 1024);
        assert!(large_png.len() > 1_000_000);
        std::fs::write(outputs_dir.join("job-thumb-img/out.png"), &large_png).unwrap();

        let image_metadata = serde_json::json!({
            "prompt": "An editorial desk under a warm lamp",
            "negative_prompt": "blurred surfaces, blown highlights",
            "width": 1024, "height": 1024, "steps": 34, "guidance": 7.5, "seed": 1234,
            "quant": "q4",
            "worker": {"version": "test", "resolution": [1024, 1024], "device": "test"},
        });
        let music_metadata = serde_json::json!({
            "prompt": "Test fixture",
            "lyrics": "[Verse]\nFixture text",
            "instrumental": false,
            "timing": {"duration_sec": 60, "queue_sec": 4.1, "generation_sec": 22.5},
        });
        for (id, metadata) in [
            ("job-thumb-img", &image_metadata),
            ("job-thumb-audio", &music_metadata),
        ] {
            std::fs::write(
                outputs_dir.join(id).join("metadata.json"),
                serde_json::to_vec(metadata).unwrap(),
            )
            .unwrap();
        }

        // 2. Valid WAV audio artifact
        let wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88\x58\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00";
        std::fs::write(outputs_dir.join("job-thumb-audio/speech.wav"), wav_bytes).unwrap();

        // 3. Real short MP4 if ffmpeg is present, else valid MP4 magic stub for gallery URL check
        let vid_path = outputs_dir.join("job-thumb-vid/out.mp4");
        let has_real_mp4 = if let Some(ffmpeg) = find_test_ffmpeg() {
            let ok = std::process::Command::new(ffmpeg)
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=s=640x360:d=0.4:r=10",
                    "-pix_fmt",
                    "yuv420p",
                ])
                .arg(&vid_path)
                .status()
                .is_ok_and(|s| s.success());
            ok && vid_path.is_file()
        } else {
            false
        };
        if !has_real_mp4 {
            std::fs::write(&vid_path, b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42").unwrap();
        }

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "test-thumb-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let ledger_ref = Arc::clone(&state.ledger);
        let now = Utc::now();
        for (idx, (jid, modality, fname)) in [
            ("job-thumb-img", "image", "out.png"),
            ("job-thumb-vid", "video", "out.mp4"),
            ("job-thumb-audio", "music", "speech.wav"),
        ]
        .into_iter()
        .enumerate()
        {
            let ts = (now + chrono::Duration::seconds(idx as i64)).to_rfc3339();
            ledger_ref
                .record_job_commit(crate::ledger::JobRecord {
                    id: jid.into(),
                    modality: modality.into(),
                    node: "mac_local".into(),
                    model: "test".into(),
                    status: "succeeded".into(),
                    created_at: ts.clone(),
                    finished_at: Some(ts),
                    duration_ms: Some(120),
                    ttft_ms: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    tok_per_sec: None,
                    rtf: None,
                    peak_vram_mb: None,
                    avg_power_w: None,
                    gpu_seconds: None,
                    estimated_cu: None,
                    artifact_path: Some(format!("/api/artifacts/{jid}/{fname}")),
                    summary: None,
                    error: None,
                    delivery_state: Some("local".into()),
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await
                .unwrap();
        }

        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // Image ?thumb=1 produces valid cached .thumb-out.jpg < 1/10 size of 1024x1024 PNG
        let img_resp = client
            .get(format!(
                "{base}/api/artifacts/job-thumb-img/out.png?thumb=1"
            ))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(img_resp.status(), StatusCode::OK);
        assert_eq!(
            img_resp
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("image/jpeg")
        );
        assert_eq!(
            img_resp
                .headers()
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("private, max-age=86400")
        );
        let thumb_bytes = img_resp.bytes().await.unwrap();
        assert!(thumb_bytes.len() >= 3 && thumb_bytes[..3] == [0xFF, 0xD8, 0xFF]);
        assert!(
            thumb_bytes.len() * 10 < large_png.len(),
            "thumbnail ({} bytes) must be < 1/10 original ({} bytes)",
            thumb_bytes.len(),
            large_png.len()
        );
        assert!(outputs_dir.join("job-thumb-img/.thumb-out.jpg").is_file());

        // Dot-prefixed thumbnail is ignored by pick_primary_media_file_for_modality
        assert_eq!(
            artifacts::pick_primary_media_file_for_modality(
                "image",
                &[".thumb-out.jpg".into(), "out.png".into()]
            )
            .as_deref(),
            Some("out.png")
        );
        assert_eq!(
            artifacts::pick_primary_media_file_for_modality("image", &[".thumb-out.jpg".into()]),
            None
        );

        // Video ?thumb=1 produces valid cached JPEG when real MP4 + ffmpeg available
        if has_real_mp4 {
            let vid_resp = client
                .get(format!(
                    "{base}/api/artifacts/job-thumb-vid/out.mp4?thumb=1"
                ))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap();
            assert_eq!(vid_resp.status(), StatusCode::OK);
            assert_eq!(
                vid_resp
                    .headers()
                    .get(header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok()),
                Some("image/jpeg")
            );
            let vbytes = vid_resp.bytes().await.unwrap();
            assert!(vbytes.len() >= 3 && vbytes[..3] == [0xFF, 0xD8, 0xFF]);
            assert!(outputs_dir.join("job-thumb-vid/.thumb-out.jpg").is_file());
        }

        // Audio ?thumb=1 falls back gracefully to original file without 500
        let audio_resp = client
            .get(format!(
                "{base}/api/artifacts/job-thumb-audio/speech.wav?thumb=1"
            ))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(audio_resp.status(), StatusCode::OK);
        assert_eq!(audio_resp.bytes().await.unwrap().as_ref(), wav_bytes);

        // Both gallery responses use the same ordering and top-level fields.
        let fetch_gallery = |compact: bool| {
            let query = if compact {
                "limit=10&compact=true"
            } else {
                "limit=10"
            };
            let request = client
                .get(format!("{base}/api/gallery?{query}"))
                .bearer_auth(&cfg.server.api_key);
            async move {
                request
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap()
            }
        };
        let full = fetch_gallery(false).await;
        let compact = fetch_gallery(true).await;
        eprintln!(
            "gallery body bytes: full={}, compact={}",
            full.len(),
            compact.len()
        );
        assert!(compact.len() < full.len());
        let mut expected: serde_json::Value = serde_json::from_slice(&full).unwrap();
        for item in expected["items"].as_array_mut().unwrap() {
            item["metadata"] = match item["job_id"].as_str().unwrap() {
                "job-thumb-img" => {
                    assert_eq!(item["metadata"], image_metadata);
                    serde_json::json!({"quant": "q4"})
                }
                "job-thumb-audio" => {
                    assert_eq!(item["metadata"], music_metadata);
                    serde_json::json!({"lyrics": "[Verse]\nFixture text", "instrumental": false})
                }
                _ => serde_json::json!({}),
            };
        }
        let gal: serde_json::Value = serde_json::from_slice(&compact).unwrap();
        assert_eq!(gal, expected);

        let details: serde_json::Value = client
            .get(format!("{base}/api/artifacts/job-thumb-img/metadata.json"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(details, image_metadata);

        // The compact gallery still emits thumb_url for image and video only.
        let items = gal["items"].as_array().unwrap();
        let find_item = |id: &str| {
            items
                .iter()
                .find(|it| it["job_id"].as_str() == Some(id))
                .expect("expected gallery item")
        };
        let img_item = find_item("job-thumb-img");
        assert_eq!(
            img_item["media_url"].as_str(),
            Some("/api/artifacts/job-thumb-img/out.png")
        );
        assert_eq!(
            img_item["thumb_url"].as_str(),
            Some("/api/artifacts/job-thumb-img/out.png?thumb=1")
        );
        let vid_item = find_item("job-thumb-vid");
        assert_eq!(
            vid_item["media_url"].as_str(),
            Some("/api/artifacts/job-thumb-vid/out.mp4")
        );
        assert_eq!(
            vid_item["thumb_url"].as_str(),
            Some("/api/artifacts/job-thumb-vid/out.mp4?thumb=1")
        );
        let audio_item = find_item("job-thumb-audio");
        assert_eq!(
            audio_item["media_url"].as_str(),
            Some("/api/artifacts/job-thumb-audio/speech.wav")
        );
        assert!(
            audio_item
                .get("thumb_url")
                .and_then(|v| v.as_str())
                .is_none(),
            "audio/music gallery item must not emit thumb_url: {audio_item}"
        );

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ref_artifacts_enforces_security_boundaries_capability_guards_and_last_frame() {
        let dir = std::env::temp_dir().join(format!("mira-gw-refart-{}", Uuid::new_v4()));
        let outputs_dir = dir.join("outputs");
        std::fs::create_dir_all(outputs_dir.join("job-ref-ok")).unwrap();
        std::fs::create_dir_all(outputs_dir.join("job-thumb-only")).unwrap();
        std::fs::create_dir_all(outputs_dir.join("job-vid-chain")).unwrap();

        let small_png = build_test_rgb_png(32, 32);
        std::fs::write(outputs_dir.join("job-ref-ok/out.png"), &small_png).unwrap();
        let fake_jpeg = [0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F'];
        std::fs::write(outputs_dir.join("job-ref-ok/.thumb-out.jpg"), fake_jpeg).unwrap();
        // job-thumb-only has ONLY a derived .thumb-* file and NO original image
        std::fs::write(outputs_dir.join("job-thumb-only/.thumb-out.jpg"), fake_jpeg).unwrap();

        // 1. Direct resolution: valid image ref populates input_images_base64 with exact original PNG
        let mut resolved_imgs: Vec<String> = Vec::new();
        api_media::resolve_ref_artifacts_into_images(
            &outputs_dir,
            &[crate::wsl::ArtifactRef {
                job_id: "job-ref-ok".into(),
                filename: None,
                role: Some("image".into()),
            }],
            None,
            &mut resolved_imgs,
        )
        .await
        .expect("valid original image artifact must resolve");
        assert_eq!(resolved_imgs.len(), 1);
        assert_eq!(
            resolved_imgs[0],
            api_media::encode_base64_standard(&small_png)
        );

        // Resolved request passes validation on capable remote_ssh node and fails on mac_local
        let mut img_req: crate::wsl::ImageGenRequest = serde_json::from_value(serde_json::json!({
            "prompt": "restyle portrait",
            "ref_artifacts": [{ "job_id": "job-ref-ok", "role": "image" }]
        }))
        .unwrap();
        img_req.input_images_base64 = resolved_imgs.clone();
        let ssh_decision = crate::router::RouteDecision {
            target: crate::router::RouteTarget::RemoteSsh("wsl_cuda".into()),
            used_fallback: false,
            fallback_from: None,
        };
        assert!(api_media::validate_image_request_for_target(&img_req, &ssh_decision).is_ok());
        let mac_decision = crate::router::RouteDecision {
            target: crate::router::RouteTarget::MacLocal,
            used_fallback: false,
            fallback_from: None,
        };
        assert!(api_media::validate_image_request_for_target(&img_req, &mac_decision).is_err());

        // Unconditional last_frame path/type guards
        let err_wrong_type = artifacts::resolve_artifact_file_strict(
            &outputs_dir,
            "job-ref-ok",
            Some("out.png"),
            "last_frame",
        )
        .await
        .unwrap_err();
        assert_eq!(err_wrong_type.0, StatusCode::BAD_REQUEST);
        let err_no_vid =
            artifacts::resolve_artifact_file_strict(&outputs_dir, "job-ref-ok", None, "last_frame")
                .await
                .unwrap_err();
        assert_eq!(err_no_vid.0, StatusCode::NOT_FOUND);
        let err_trav =
            artifacts::resolve_artifact_file_strict(&outputs_dir, "../escape", None, "last_frame")
                .await
                .unwrap_err();
        assert_eq!(err_trav.0, StatusCode::BAD_REQUEST);

        // Real last_frame extraction from tiny test MP4 when ffmpeg is available
        let vid_path = outputs_dir.join("job-vid-chain/out.mp4");
        let has_test_mp4 = if let Some(ffmpeg) = find_test_ffmpeg() {
            let ok = std::process::Command::new(ffmpeg)
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=64x64:d=0.3:r=10",
                    "-pix_fmt",
                    "yuv420p",
                ])
                .arg(&vid_path)
                .status()
                .is_ok_and(|s| s.success());
            ok && vid_path.is_file()
        } else {
            false
        };
        if has_test_mp4 {
            let mut last_frames = Vec::new();
            api_media::resolve_ref_artifacts_into_images(
                &outputs_dir,
                &[crate::wsl::ArtifactRef {
                    job_id: "job-vid-chain".into(),
                    filename: None,
                    role: Some("last_frame".into()),
                }],
                None,
                &mut last_frames,
            )
            .await
            .expect("last_frame extraction must succeed on valid mp4");
            assert_eq!(last_frames.len(), 1);
            // Base64 of PNG signature `\x89PNG\r\n\x1a\n` always starts with `iVBORw0KGgo`
            assert!(
                last_frames[0].starts_with("iVBORw0KGgo"),
                "extracted last frame must be a valid PNG"
            );
        }

        // 2. End-to-end HTTP checks on POST /api/images/generate and /api/videos/generate
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "test-refart-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "mac_local".into(),
            crate::config::NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_LOCAL_MAC.into(),
                ..Default::default()
            },
        );

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // Valid ref_artifact on mac_local -> resolved then rejected by MacLocal capability guard (400)
        let resp_mac = client
            .post(format!("{base}/api/images/generate"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "prompt": "edit image",
                "node": "mac_local",
                "ref_artifacts": [{ "job_id": "job-ref-ok", "role": "image" }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_mac.status(), StatusCode::BAD_REQUEST);
        let body_mac = resp_mac.text().await.unwrap();
        assert!(
            body_mac.contains("reference image"),
            "MacLocal capability guard must reject resolved ref_artifact: {body_mac}"
        );

        // Path traversal & dot-prefixed .thumb-* refs rejected with 400
        for bad_ref in [
            serde_json::json!({ "job_id": "../etc", "role": "image" }),
            serde_json::json!({ "job_id": "job-ref-ok", "filename": "../secret.png", "role": "image" }),
            serde_json::json!({ "job_id": "job-ref-ok", "filename": ".thumb-out.jpg", "role": "image" }),
        ] {
            let resp = client
                .post(format!("{base}/api/images/generate"))
                .bearer_auth(&cfg.server.api_key)
                .json(&serde_json::json!({
                    "prompt": "bad ref",
                    "node": "mac_local",
                    "ref_artifacts": [bad_ref]
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "traversal/.thumb ref must return 400"
            );
        }

        // Missing original (even when .thumb-* exists!) MUST return 404, NEVER substitute .thumb-*
        for missing_ref in [
            serde_json::json!({ "job_id": "job-thumb-only", "role": "image" }),
            serde_json::json!({ "job_id": "job-does-not-exist", "role": "image" }),
            serde_json::json!({ "job_id": "job-ref-ok", "filename": "missing.png", "role": "image" }),
        ] {
            let resp = client
                .post(format!("{base}/api/images/generate"))
                .bearer_auth(&cfg.server.api_key)
                .json(&serde_json::json!({
                    "prompt": "missing ref",
                    "node": "mac_local",
                    "ref_artifacts": [missing_ref]
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::NOT_FOUND,
                "missing original artifact must return 404 (never fall back to .thumb-*)"
            );
        }

        // Video endpoint with last_frame ref on mac_local also resolves and triggers capability guard (400)
        if has_test_mp4 {
            let resp_vid = client
                .post(format!("{base}/api/videos/generate"))
                .bearer_auth(&cfg.server.api_key)
                .json(&serde_json::json!({
                    "prompt": "continue scene",
                    "node": "mac_local",
                    "ref_artifacts": [{ "job_id": "job-vid-chain", "role": "last_frame" }]
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(resp_vid.status(), StatusCode::BAD_REQUEST);
            let body_vid = resp_vid.text().await.unwrap();
            assert!(
                body_vid.contains("reference image"),
                "video MacLocal capability guard must reject resolved last_frame ref: {body_vid}"
            );
        }

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_test_pcm16_wav(sample_rate: u32, duration_sec: f64) -> Vec<u8> {
        let total = (sample_rate as f64 * duration_sec) as usize;
        let data_bytes = (total * 2) as u32;
        let mut out = Vec::with_capacity((44 + data_bytes) as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..total {
            let t = (i as f64) / (sample_rate as f64);
            let amp = if (t % 1.0) >= 0.75 {
                0.001
            } else {
                0.04 + 0.51 * (0.5 * (1.0 - (2.0 * std::f64::consts::PI * t / 1.5).cos()))
            };
            let s = (amp * (2.0 * std::f64::consts::PI * 220.0 * t).sin() * 32767.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[tokio::test]
    async fn voice_studio_legacy_compat_crud_style_upload_and_range_streaming() {
        let dir = std::env::temp_dir().join(format!("mira-gw-voice-{}", Uuid::new_v4()));
        let voices_dir = dir.join("voices");
        let legacy_dir = voices_dir.join("legacy_hero");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        let legacy_wav = make_test_pcm16_wav(24000, 1.0);
        std::fs::write(legacy_dir.join("ref.wav"), &legacy_wav).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "test-voice-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = voices_dir.to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.voice.tts.default_temperature = 0.78;

        let state = make_test_state(&dir, cfg.clone(), dir.join("mira.toml"), None);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1) Legacy ref.wav-only voice loads cleanly as default style WITHOUT mutating disk
        let list_resp: serde_json::Value = client
            .get(format!("{base}/api/voices"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!((list_resp["default_temperature"].as_f64().unwrap() - 0.78).abs() < 1e-4);
        assert_eq!(list_resp["prompt_cards"].as_array().unwrap().len(), 6);
        let legacy = list_resp["voices"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["id"] == "legacy_hero")
            .expect("legacy voice must appear");
        assert_eq!(legacy["mode"], "clone");
        assert_eq!(legacy["ready"], true);
        assert_eq!(legacy["default_style"], "default");
        assert_eq!(legacy["styles"][0]["id"], "default");
        assert_eq!(
            legacy["styles"][0]["audio_url"],
            "/api/voices/legacy_hero/styles/default/audio"
        );
        assert!(
            !legacy_dir.join("profile.json").exists(),
            "GET /api/voices must remain read-only and never mutate legacy directories"
        );

        // 2) Audio streaming serves legacy ref.wav with HTTP 206 Range and Cache-Control: no-store
        let range_resp = client
            .get(format!(
                "{base}/api/voices/legacy_hero/styles/default/audio"
            ))
            .bearer_auth(&cfg.server.api_key)
            .header(reqwest::header::RANGE, "bytes=0-63")
            .send()
            .await
            .unwrap();
        assert_eq!(range_resp.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            range_resp
                .headers()
                .get(reqwest::header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
        assert_eq!(
            range_resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("audio/wav")
        );
        let chunk = range_resp.bytes().await.unwrap();
        assert_eq!(chunk.len(), 64);
        assert_eq!(&chunk[..], &legacy_wav[..64]);

        // 3) Create Chinese-named voice character (auto-slug) + reject built-in & traversal
        let create_resp = client
            .post(format!("{base}/api/voices"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "name": "林小晚",
                "language": "chinese",
                "description": "个人播客音色"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(create_resp.status(), StatusCode::CREATED);
        let created: serde_json::Value = create_resp.json().await.unwrap();
        let zh_id = created["voice"]["id"].as_str().unwrap().to_string();
        assert!(zh_id.starts_with("voice-"), "got id {zh_id}");
        assert_eq!(created["voice"]["ready"], false);

        let overview: serde_json::Value = client
            .get(format!("{base}/api/overview"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            overview["voices_count"],
            list_resp["voices"].as_array().unwrap().len() + 1,
            "new voices without a reference recording still count"
        );

        for bad_id in ["Vivian", "vivian", "../escape", "bad/slash"] {
            let bad = client
                .post(format!("{base}/api/voices"))
                .bearer_auth(&cfg.server.api_key)
                .json(&serde_json::json!({ "name": "Bad", "id": bad_id }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                bad.status(),
                StatusCode::BAD_REQUEST,
                "expected 400 for id={bad_id}"
            );
        }

        // Built-in cannot be updated or deleted
        assert_eq!(
            client
                .put(format!("{base}/api/voices/Vivian"))
                .bearer_auth(&cfg.server.api_key)
                .json(&serde_json::json!({ "name": "Hacked" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            client
                .delete(format!("{base}/api/voices/Vivian"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );

        // 4) Update metadata via PUT /api/voices/{id}
        let upd_resp = client
            .put(format!("{base}/api/voices/{zh_id}"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({
                "name": "林小晚·播客版",
                "default_temperature": 0.82
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(upd_resp.status(), StatusCode::OK);
        let upd_json: serde_json::Value = upd_resp.json().await.unwrap();
        assert_eq!(upd_json["voice"]["name"], "林小晚·播客版");

        // 5) Upload style via multipart POST /api/voices/{id}/styles (when ffmpeg available)
        if find_test_ffmpeg().is_some() {
            let clip_wav = make_test_pcm16_wav(24000, 8.0);
            let boundary = "----MiraVoiceTestBoundary987654";
            let mut body: Vec<u8> = Vec::new();
            for (k, v) in [
                ("style_id", "warm"),
                ("label", "温柔治愈"),
                ("mood", "warm"),
                ("ref_text", "辛苦了一整天，先歇一会儿吧。"),
                ("trim_silence", "false"),
                ("temperature", "0.75"),
                ("top_p", "0.94"),
                ("set_default", "true"),
            ] {
                body.extend_from_slice(
                    format!(
                        "--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
                    )
                    .as_bytes(),
                );
            }
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"warm.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
                )
                .as_bytes(),
            );
            body.extend_from_slice(&clip_wav);
            body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

            let up_resp = client
                .post(format!("{base}/api/voices/{zh_id}/styles"))
                .bearer_auth(&cfg.server.api_key)
                .header(
                    reqwest::header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(up_resp.status(), StatusCode::OK);
            let up_json: serde_json::Value = up_resp.json().await.unwrap();
            assert_eq!(up_json["voice"]["ready"], true);
            assert_eq!(up_json["style"]["id"], "warm");
            assert_eq!(up_json["quality"]["quality_grade"], "great");
            assert!(
                up_json["style"].get("ref_audio").is_none(),
                "style API must never leak raw host filesystem path"
            );
            let audio_url = up_json["style"]["audio_url"].as_str().unwrap();
            assert_eq!(audio_url, format!("/api/voices/{zh_id}/styles/warm/audio"));

            // Stream the uploaded style audio
            let play = client
                .get(format!("{base}{audio_url}"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap();
            assert_eq!(play.status(), StatusCode::OK);

            // Delete style via DELETE /api/voices/{id}/styles/{style_id}
            let del_st = client
                .delete(format!("{base}/api/voices/{zh_id}/styles/warm"))
                .bearer_auth(&cfg.server.api_key)
                .send()
                .await
                .unwrap();
            assert_eq!(del_st.status(), StatusCode::OK);
            let del_st_json: serde_json::Value = del_st.json().await.unwrap();
            assert_eq!(del_st_json["deleted_style"], "warm");
            assert_eq!(del_st_json["voice"]["ready"], false);
            assert!(!voices_dir.join(&zh_id).join("styles/warm.wav").exists());
        }

        // 6) Delete voice via DELETE /api/voices/{id}
        let del_resp = client
            .delete(format!("{base}/api/voices/{zh_id}"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::OK);
        let del_json: serde_json::Value = del_resp.json().await.unwrap();
        assert_eq!(del_json["deleted"], true);
        assert_eq!(del_json["id"], zh_id);
        assert!(!voices_dir.join(&zh_id).exists());

        // An unreadable library must not replace the user's last good list with built-ins.
        std::fs::rename(&voices_dir, dir.join("moved-voices")).unwrap();
        std::fs::write(&voices_dir, "not a directory").unwrap();
        let unavailable = client
            .get(format!("{base}/api/voices"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(unavailable.status(), StatusCode::SERVICE_UNAVAILABLE);
        let overview: serde_json::Value = client
            .get(format!("{base}/api/overview"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(overview["voices_count"].is_null());

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn api_llm_gpu_share_validates_auth_applies_live_and_persists_to_toml() {
        use std::collections::BTreeMap;

        use crate::discovery::ModelSpec;

        let dir = std::env::temp_dir().join(format!("mira-gw-gpu-share-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        std::fs::write(&cfg_path, include_str!("../../mira.example.toml")).unwrap();

        let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        cfg.server.api_key = "gpu-share-test-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        // Mock Splash 1.8.2 backend accepting strictly {"percent": N}
        let splash_seen = Arc::new(parking_lot::Mutex::new(Vec::<serde_json::Value>::new()));
        let splash_seen_srv = Arc::clone(&splash_seen);
        let splash_app = Router::new().route(
            "/v1/gpu-share",
            post(move |Json(body): Json<serde_json::Value>| {
                let log = Arc::clone(&splash_seen_srv);
                async move {
                    log.lock().push(body.clone());
                    let pct = body.get("percent").and_then(|v| v.as_u64()).unwrap_or(0);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({ "gpu_share": { "percent": pct } })),
                    )
                }
            }),
        );
        let splash_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let splash_port = splash_listener.local_addr().unwrap().port();
        let splash_srv = tokio::spawn(async move {
            let _ = axum::serve(splash_listener, splash_app).await;
        });

        let state = make_test_state(&dir, cfg.clone(), cfg_path.clone(), None);
        let spec = ModelSpec {
            model_id: "incoai/Qwen4-35B-A3B-Splash".to_string(),
            port: splash_port,
            service: "qwen4".to_string(),
            family: "Qwen4-35B-A3B".to_string(),
            model_dir: "/models/qwen4".to_string(),
            draft_dir: None,
            max_memory: "52G".to_string(),
            extra_args: Vec::new(),
            weight_key: "/models/qwen4/model.safetensors".to_string(),
            ..Default::default()
        };
        let mut specs = BTreeMap::new();
        specs.insert(spec.model_id.clone(), spec.clone());
        state
            .arbiter
            .set_test_catalog(specs, vec![spec.model_id.clone()]);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state_ref = Arc::clone(&state);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");

        // 1) Unauthorized requests are rejected.
        let unauth_get = client
            .get(format!("{base}/api/llm/gpu-share"))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth_get.status(), StatusCode::UNAUTHORIZED);
        let unauth_post = client
            .post(format!("{base}/api/llm/gpu-share"))
            .json(&serde_json::json!({ "gpu_share": 75 }))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth_post.status(), StatusCode::UNAUTHORIZED);

        // 2) Out-of-range and malformed payloads return 400 Bad Request.
        for bad_body in [
            serde_json::json!({ "gpu_share": 49 }),
            serde_json::json!({ "gpu_share": 101 }),
            serde_json::json!({ "gpu_share": -10 }),
            serde_json::json!({}),
        ] {
            let bad = client
                .post(format!("{base}/api/llm/gpu-share"))
                .bearer_auth(&cfg.server.api_key)
                .json(&bad_body)
                .send()
                .await
                .unwrap();
            assert_eq!(bad.status(), StatusCode::BAD_REQUEST, "body={bad_body}");
        }

        // 3) Valid POST applies live to mock Splash, updates in-memory config, and persists to TOML.
        let ok_resp = client
            .post(format!("{base}/api/llm/gpu-share"))
            .bearer_auth(&cfg.server.api_key)
            .json(&serde_json::json!({ "gpu_share": 65 }))
            .send()
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let ok_json: serde_json::Value = ok_resp.json().await.unwrap();
        assert_eq!(ok_json["ok"], true);
        assert_eq!(ok_json["gpu_share"], 65);
        assert_eq!(
            ok_json["applied"],
            serde_json::json!(["incoai/Qwen4-35B-A3B-Splash"])
        );
        assert_eq!(ok_json["skipped"], serde_json::json!([]));
        assert_eq!(ok_json["failed"], serde_json::json!([]));
        assert_eq!(ok_json["persisted"], true);
        assert_eq!(
            *splash_seen.lock(),
            vec![serde_json::json!({ "percent": 65 })]
        );
        assert_eq!(state_ref.cfg_snapshot().llm.gpu_share, Some(65));

        // 4) GET /api/llm/gpu-share and GET /api/models both reflect 65; mira.toml persisted 65.
        let get_json: serde_json::Value = client
            .get(format!("{base}/api/llm/gpu-share"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(get_json, serde_json::json!({ "ok": true, "gpu_share": 65 }));

        let models_json: serde_json::Value = client
            .get(format!("{base}/api/models"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(models_json["gpu_share"], 65);

        let reloaded = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(reloaded.llm.gpu_share, Some(65));

        srv.abort();
        splash_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_media_job_record(
        id: &str,
        modality: &str,
        artifact_path: Option<String>,
    ) -> crate::ledger::JobRecord {
        crate::ledger::JobRecord {
            id: id.to_string(),
            modality: modality.to_string(),
            node: "mac_local".to_string(),
            model: "test-model".to_string(),
            status: "succeeded".to_string(),
            created_at: Utc::now().to_rfc3339(),
            finished_at: Some(Utc::now().to_rfc3339()),
            duration_ms: Some(1200),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(1.2),
            estimated_cu: None,
            artifact_path,
            summary: Some("cache-test".to_string()),
            error: None,
            delivery_state: Some("local".to_string()),
            remote_handle: None,
            request_mode: None,
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        }
    }

    #[test]
    fn artifact_cache_hits_avoid_header_reads_and_respect_key_isolation() {
        let dir = std::env::temp_dir().join(format!("mira-art-cache-hit-{}", Uuid::new_v4()));
        let job_dir = dir.join("job-hit-1");
        std::fs::create_dir_all(&job_dir).unwrap();
        let png_path = job_dir.join("output.png");
        std::fs::write(&png_path, b"\x89PNG\r\n\x1a\nvalid-png-payload").unwrap();

        let cache = ArtifactResolutionCache::new();
        let rec = make_media_job_record(
            "job-hit-1",
            "image",
            Some("/api/artifacts/job-hit-1/output.png".to_string()),
        );

        let first = artifacts::resolve_job_artifact_cached(&cache, &dir, &rec);
        assert!(!first.artifact_missing);
        assert_eq!(first.primary_filename.as_deref(), Some("output.png"));
        let s1 = cache.stats();
        assert_eq!(s1.misses, 1);
        assert_eq!(s1.hits, 0);
        assert_eq!(s1.entries, 1);

        // On Unix, strip read permissions so File::open would fail with EACCES if attempted.
        // std::fs::metadata still succeeds and mtime/len remain unchanged, proving warm hits
        // skip opening the file and reading the 16-byte magic header.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&png_path, std::fs::Permissions::from_mode(0o000)).unwrap();
        }

        let second = artifacts::resolve_job_artifact_cached(&cache, &dir, &rec);
        assert_eq!(second, first);
        let s2 = cache.stats();
        assert_eq!(s2.misses, 1);
        assert_eq!(s2.hits, 1);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&png_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        }

        // Changing modality or stored artifact_path must not collide with the cached image entry.
        let mut diff_modality = rec.clone();
        diff_modality.modality = "video".to_string();
        let video_res = artifacts::resolve_job_artifact_cached(&cache, &dir, &diff_modality);
        assert!(video_res.artifact_missing);
        assert!(video_res.primary_filename.is_none());
        let s3 = cache.stats();
        assert_eq!(s3.misses, 2);
        assert_eq!(s3.hits, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn artifact_cache_invalidates_on_file_truncation_replacement_and_recovery() {
        let dir = std::env::temp_dir().join(format!("mira-art-cache-mut-{}", Uuid::new_v4()));
        let job_dir = dir.join("job-mut-1");
        std::fs::create_dir_all(&job_dir).unwrap();
        let png_path = job_dir.join("output.png");
        std::fs::write(&png_path, b"\x89PNG\r\n\x1a\nvalid-png-payload").unwrap();

        let cache = ArtifactResolutionCache::new();
        let rec = make_media_job_record(
            "job-mut-1",
            "image",
            Some("/api/artifacts/job-mut-1/output.png".to_string()),
        );

        let r1 = artifacts::resolve_job_artifact_cached(&cache, &dir, &rec);
        assert!(!r1.artifact_missing);
        assert_eq!(r1.primary_filename.as_deref(), Some("output.png"));

        // Truncate to 0 bytes: size changes, forcing revalidation -> artifact_missing = true.
        std::fs::write(&png_path, b"").unwrap();
        let r2 = artifacts::resolve_job_artifact_cached(&cache, &dir, &rec);
        assert!(r2.artifact_missing);
        assert!(r2.primary_filename.is_none());

        // Warm poll while still truncated hits the missing-artifact cache entry.
        let hits_before = cache.stats().hits;
        let r3 = artifacts::resolve_job_artifact_cached(&cache, &dir, &rec);
        assert!(r3.artifact_missing);
        assert_eq!(cache.stats().hits, hits_before + 1);

        // Replace in-place with valid PNG bytes: signature changes -> immediately valid again.
        std::fs::write(&png_path, b"\x89PNG\r\n\x1a\nrecovered-valid-png-data").unwrap();
        let r4 = artifacts::resolve_job_artifact_cached(&cache, &dir, &rec);
        assert!(!r4.artifact_missing);
        assert_eq!(r4.primary_filename.as_deref(), Some("output.png"));

        // Replace with corrupt non-PNG bytes of different length -> immediately invalidated.
        std::fs::write(&png_path, b"corrupt-header-not-a-png").unwrap();
        let r5 = artifacts::resolve_job_artifact_cached(&cache, &dir, &rec);
        assert!(r5.artifact_missing);
        assert!(r5.primary_filename.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn artifact_cache_evicts_oldest_entries_at_capacity() {
        let dir = std::env::temp_dir().join(format!("mira-art-cache-cap-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let cache = ArtifactResolutionCache::with_capacity(4);
        let mut records = Vec::new();
        for i in 0..6 {
            let id = format!("job-cap-{i}");
            let jdir = dir.join(&id);
            std::fs::create_dir_all(&jdir).unwrap();
            std::fs::write(jdir.join("output.png"), b"\x89PNG\r\n\x1a\ncapacity-test").unwrap();
            let rec = make_media_job_record(
                &id,
                "image",
                Some(format!("/api/artifacts/{id}/output.png")),
            );
            let res = artifacts::resolve_job_artifact_cached(&cache, &dir, &rec);
            assert!(!res.artifact_missing);
            records.push(rec);
        }

        let s_after_fill = cache.stats();
        assert_eq!(s_after_fill.entries, 4);
        assert_eq!(s_after_fill.misses, 6);
        assert_eq!(s_after_fill.hits, 0);

        // Most recent entry (job-cap-5) is still cached -> hit.
        let _ = artifacts::resolve_job_artifact_cached(&cache, &dir, &records[5]);
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 6);

        // Oldest entry (job-cap-0) was evicted -> miss, and total entries stays capped at 4.
        let _ = artifacts::resolve_job_artifact_cached(&cache, &dir, &records[0]);
        assert_eq!(cache.stats().misses, 7);
        assert_eq!(cache.stats().entries, 4);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn artifact_cache_delete_and_fetch_recovery_invalidate_immediately() {
        let dir = std::env::temp_dir().join(format!("mira-art-cache-api-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // Mock Colab /view server returning a valid PNG for fetch recovery.
        let colab_app = Router::new().route(
            "/view",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "image/png")],
                    b"\x89PNG\r\n\x1a\ncolab-recovered-png-payload".as_slice(),
                )
            }),
        );
        let colab_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let colab_addr = colab_listener.local_addr().unwrap();
        let colab_srv = tokio::spawn(async move {
            let _ = axum::serve(colab_listener, colab_app).await;
        });

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "test-art-cache-key".to_string();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().to_string();
        cfg.nodes.insert(
            "colab-mock".to_string(),
            NodeConfig {
                kind: KIND_COLAB_GATE.to_string(),
                enabled: true,
                base_url: Some(format!("http://{colab_addr}")),
                ..Default::default()
            },
        );
        let cfg_path = dir.join("mira.toml");
        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);

        // 1) Seed a succeeded job with a valid PNG, warm the cache via GET /api/jobs & /api/gallery.
        let del_id = "job-del-cache-1";
        let del_dir = state.outputs_dir.join(del_id);
        std::fs::create_dir_all(&del_dir).unwrap();
        std::fs::write(del_dir.join("output.png"), b"\x89PNG\r\n\x1a\ndelete-me").unwrap();
        state
            .ledger
            .record_job_commit(make_media_job_record(
                del_id,
                "image",
                Some(format!("/api/artifacts/{del_id}/output.png")),
            ))
            .await
            .unwrap();

        // 2) Seed a fetch_failed job eligible for Colab /view recovery.
        let fetch_id = "job-fetch-cache-1";
        let mut fetch_rec = make_media_job_record(fetch_id, "image", None);
        fetch_rec.status = "failed".to_string();
        fetch_rec.delivery_state = Some("fetch_failed".to_string());
        fetch_rec.remote_handle = Some(
            serde_json::to_string(&crate::ledger::RemoteFetchHandle::ColabComfy {
                node_id: "colab-mock".to_string(),
                prompt_id: "prompt-123".to_string(),
                filename: "recovered.png".to_string(),
                subfolder: String::new(),
                file_type: "output".to_string(),
            })
            .unwrap(),
        );
        state.ledger.record_job_commit(fetch_rec).await.unwrap();

        let state_ref = Arc::clone(&state);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // Cold poll populates the cache for del_id.
        let list1: serde_json::Value = client
            .get(format!("{base}/api/jobs"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(list1["history"].as_array().unwrap().len(), 2);
        assert_eq!(state_ref.artifact_cache.stats().entries, 1);

        // Warm poll of /api/jobs and /api/gallery hits the cache.
        let gallery1: serde_json::Value = client
            .get(format!("{base}/api/gallery"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(gallery1["items"].as_array().unwrap().len(), 1);
        assert!(state_ref.artifact_cache.stats().hits >= 1);

        // DELETE /api/jobs/{del_id} immediately evicts del_id from artifact_cache.
        let del_resp = client
            .delete(format!("{base}/api/jobs/{del_id}"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::OK);
        assert_eq!(state_ref.artifact_cache.stats().entries, 0);

        let gallery_after_del: serde_json::Value = client
            .get(format!("{base}/api/gallery"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(gallery_after_del["items"].as_array().unwrap().len(), 0);

        // Pre-populate a stale missing entry for fetch_id to prove api_fetch_job invalidates it.
        let stale_rec = make_media_job_record(fetch_id, "image", None);
        let stale_res = artifacts::resolve_job_artifact_cached(
            &state_ref.artifact_cache,
            &state_ref.outputs_dir,
            &stale_rec,
        );
        assert!(stale_res.artifact_missing);
        assert_eq!(state_ref.artifact_cache.stats().entries, 1);

        // POST /api/jobs/{fetch_id}/fetch recovers the PNG and invalidates the stale cache entry.
        let fetch_resp = client
            .post(format!("{base}/api/jobs/{fetch_id}/fetch"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap();
        assert_eq!(fetch_resp.status(), StatusCode::OK);
        assert_eq!(state_ref.artifact_cache.stats().entries, 0);

        // Subsequent GET /api/jobs/{fetch_id} and GET /api/gallery immediately reflect the recovered artifact.
        let job_after_fetch: serde_json::Value = client
            .get(format!("{base}/api/jobs/{fetch_id}"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(job_after_fetch["status"], "succeeded");
        assert!(job_after_fetch.get("artifact_missing").is_none());
        assert!(
            job_after_fetch["artifact_path"]
                .as_str()
                .unwrap_or("")
                .starts_with(&format!("/api/artifacts/{fetch_id}/"))
        );

        let gallery_after_fetch: serde_json::Value = client
            .get(format!("{base}/api/gallery"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(gallery_after_fetch["items"].as_array().unwrap().len(), 1);
        assert_eq!(gallery_after_fetch["items"][0]["job_id"], fetch_id);

        srv.abort();
        colab_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn artifact_cache_benchmark_jobs_and_gallery_cold_vs_warm() {
        let dir = std::env::temp_dir().join(format!("mira-art-cache-bench-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "bench-key".to_string();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().to_string();
        let cfg_path = dir.join("mira.toml");
        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);

        // Seed 500 succeeded image jobs with valid PNGs + metadata.json on disk.
        let total_jobs = 500usize;
        let mut records = Vec::with_capacity(total_jobs);
        for i in 0..total_jobs {
            let id = format!("bench-job-{i:04}");
            let jdir = state.outputs_dir.join(&id);
            std::fs::create_dir_all(&jdir).unwrap();
            std::fs::write(
                jdir.join("output.png"),
                b"\x89PNG\r\n\x1a\nbench-png-payload-0123456789",
            )
            .unwrap();
            std::fs::write(
                jdir.join("metadata.json"),
                r#"{"prompt":"benchmark scene","width":1024,"height":1024}"#,
            )
            .unwrap();
            let rec = make_media_job_record(
                &id,
                "image",
                Some(format!("/api/artifacts/{id}/output.png")),
            );
            state.ledger.record_job_commit(rec.clone()).await.unwrap();
            records.push(rec);
        }

        // Before (uncached resolve_job_artifact_readonly) baseline for 50 and 500 rows.
        let t_uncached_50_start = Instant::now();
        for rec in records.iter().take(50) {
            let r = artifacts::resolve_job_artifact_readonly(&state.outputs_dir, rec);
            assert!(!r.artifact_missing);
        }
        let uncached_50 = t_uncached_50_start.elapsed();

        let t_uncached_500_start = Instant::now();
        for rec in &records {
            let r = artifacts::resolve_job_artifact_readonly(&state.outputs_dir, rec);
            assert!(!r.artifact_missing);
        }
        let uncached_500 = t_uncached_500_start.elapsed();

        let state_ref = Arc::clone(&state);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // 1) api_list_jobs?limit=50 (cold vs warm)
        let t_cold_50 = Instant::now();
        let cold_50: serde_json::Value = client
            .get(format!("{base}/api/jobs?limit=50"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let cold_50_dur = t_cold_50.elapsed();
        assert_eq!(cold_50["history"].as_array().unwrap().len(), 50);

        let misses_after_cold_50 = state_ref.artifact_cache.stats().misses;
        let t_warm_50 = Instant::now();
        let warm_50: serde_json::Value = client
            .get(format!("{base}/api/jobs?limit=50"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let warm_50_dur = t_warm_50.elapsed();
        assert_eq!(cold_50, warm_50);
        assert_eq!(
            state_ref.artifact_cache.stats().misses,
            misses_after_cold_50
        );

        // 2) api_list_jobs?limit=500 (cold vs warm)
        let t_cold_500 = Instant::now();
        let cold_500: serde_json::Value = client
            .get(format!("{base}/api/jobs?limit=500"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let cold_500_dur = t_cold_500.elapsed();
        assert_eq!(cold_500["history"].as_array().unwrap().len(), 500);

        let misses_after_cold_500 = state_ref.artifact_cache.stats().misses;
        let t_warm_500 = Instant::now();
        let warm_500: serde_json::Value = client
            .get(format!("{base}/api/jobs?limit=500"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let warm_500_dur = t_warm_500.elapsed();
        assert_eq!(cold_500, warm_500);
        assert_eq!(
            state_ref.artifact_cache.stats().misses,
            misses_after_cold_500
        );

        // 3) api_gallery?limit=24 (fresh cold vs warm)
        for rec in records.iter().take(24) {
            state_ref.artifact_cache.invalidate(&rec.id);
        }
        // Invalidate the 24 newest jobs that api_gallery returns.
        for rec in records.iter().rev().take(24) {
            state_ref.artifact_cache.invalidate(&rec.id);
        }
        let t_cold_gallery = Instant::now();
        let cold_gallery: serde_json::Value = client
            .get(format!("{base}/api/gallery?limit=24"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let cold_gallery_dur = t_cold_gallery.elapsed();
        assert_eq!(cold_gallery["items"].as_array().unwrap().len(), 24);

        let misses_after_cold_gal = state_ref.artifact_cache.stats().misses;
        let t_warm_gallery = Instant::now();
        let warm_gallery: serde_json::Value = client
            .get(format!("{base}/api/gallery?limit=24"))
            .bearer_auth(&cfg.server.api_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let warm_gallery_dur = t_warm_gallery.elapsed();
        assert_eq!(cold_gallery, warm_gallery);
        assert_eq!(
            state_ref.artifact_cache.stats().misses,
            misses_after_cold_gal
        );

        let stats = state_ref.artifact_cache.stats();
        println!(
            "artifact_cache benchmark: uncached_50={uncached_50:?} cold_50={cold_50_dur:?} warm_50={warm_50_dur:?} | uncached_500={uncached_500:?} cold_500={cold_500_dur:?} warm_500={warm_500_dur:?} | cold_gallery_24={cold_gallery_dur:?} warm_gallery_24={warm_gallery_dur:?} | stats={stats:?}"
        );

        srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
