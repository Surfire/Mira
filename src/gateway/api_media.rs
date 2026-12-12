use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::{Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use chrono::Utc;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio_stream::wrappers::BroadcastStream;
use tracing::{info, warn};

use crate::colab::ColabViewFetchError;
use crate::ledger::{RemoteFetchHandle, validate_safe_job_id};
use crate::mac_mlx::MusicGenRequest;
use crate::nodes::active_remote_ssh_node;
use crate::router::{CapabilityRouter, RouteDecision, RouteModality, RouteTarget};
use crate::voice::SpeechRequest;
use crate::wsl::{ImageGenRequest, VideoGenRequest, WorkflowRunRequest, WslRemoteFetchError};

use super::AppState;
use super::artifacts::{
    AudioExportFormat, collect_job_artifacts, ensure_transcoded_audio, is_valid_media_bytes,
    pick_primary_media_url, pick_valid_primary_media_file, resolve_job_artifact_readonly,
};
use super::auth::{check_access, cors_headers, json_error, json_with_cors};
use super::error::MiraError;

#[derive(Deserialize)]
pub(crate) struct JobsQuery {
    limit: Option<usize>,
    modality: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct ImageGenQuery {
    #[serde(default)]
    wait: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OpenAiSpeechRequest {
    #[serde(flatten)]
    speech: SpeechRequest,
    #[serde(default)]
    response_format: Option<String>,
}

#[cfg(test)]
pub(crate) fn is_colab_dispatch(node: Option<&str>, model: Option<&str>) -> bool {
    CapabilityRouter::is_explicit_colab_request(node, model)
}

async fn resolve_route_with_health(
    state: &AppState,
    modality: RouteModality,
    req_node: Option<&str>,
    req_model: Option<&str>,
) -> anyhow::Result<RouteDecision> {
    let cfg = state.cfg_snapshot();
    let mut reachability: HashMap<String, bool> = HashMap::new();

    // Seed from zero-I/O live telemetry snapshots when previously probed
    if let Some((active_ssh_id, _)) = active_remote_ssh_node(&cfg) {
        let wsl_snap = state.telemetry.current_wsl();
        if wsl_snap.updated_at.is_some() {
            reachability.insert(active_ssh_id, wsl_snap.reachable);
        }
    }

    // First optimistic resolution
    let initial = CapabilityRouter::resolve(&cfg, modality, req_node, req_model, &reachability)?;
    // If primary is a remote SSH node with an explicit fallback_node and no cached health yet,
    // do a single fast 2s reachability check so fallback triggers automatically when unreachable.
    if let RouteTarget::RemoteSsh(ref node_id) = initial.target
        && !reachability.contains_key(node_id)
        && cfg
            .nodes
            .get(node_id)
            .and_then(|n| n.fallback_node.as_deref())
            .is_some_and(|s| !s.trim().is_empty())
    {
        let ok = state.wsl.quick_reachability_check(node_id).await;
        reachability.insert(node_id.clone(), ok);
        if !ok {
            let fallback =
                CapabilityRouter::resolve(&cfg, modality, req_node, req_model, &reachability)?;
            if fallback.used_fallback {
                warn!(
                    from = %node_id,
                    to = %fallback.target.node_id(),
                    ?modality,
                    "primary remote_ssh node unreachable; routed to fallback_node"
                );
            }
            return Ok(fallback);
        }
    }
    Ok(initial)
}

/// Validate that the resolved execution backend can fulfill every requested image parameter.
/// Rejects unsupported parameters upfront instead of silently degrading img2img/LoRA/negative_prompt
/// requests (both on explicit node selection and on unreachable-remote fallback).
pub(crate) fn validate_image_request_for_target(
    req: &ImageGenRequest,
    decision: &RouteDecision,
) -> anyhow::Result<()> {
    let mut unsupported: Vec<&'static str> = Vec::new();
    match &decision.target {
        RouteTarget::MacLocal => {
            if req.has_reference_images() {
                unsupported.push("reference image (input_image_base64 / input_images_base64)");
            }
            if req.has_lora() {
                unsupported.push("lora");
            }
            if req.has_negative_prompt() {
                unsupported.push("negative_prompt");
            }
            if req.has_explicit_encoder() {
                unsupported.push("encoder");
            }
        }
        RouteTarget::Colab(_) => {
            if req.reference_image_count() > 1 {
                unsupported.push("multiple reference images (Colab supports at most 1)");
            }
            if req.has_lora() {
                unsupported.push("lora");
            }
            if req.has_negative_prompt() {
                unsupported.push("negative_prompt");
            }
            if req.has_explicit_encoder() {
                unsupported.push("encoder");
            }
        }
        RouteTarget::RemoteSsh(_) => {}
    }

    if unsupported.is_empty() {
        return Ok(());
    }

    let params = unsupported.join(", ");
    let target_id = decision.target.node_id();
    if decision.used_fallback {
        let from = decision
            .fallback_from
            .as_deref()
            .unwrap_or("primary remote node");
        return Err(anyhow::anyhow!(
            "primary node '{from}' is unavailable and fallback node '{target_id}' does not support requested image parameter(s): {params}; refusing to silently degrade request"
        ));
    }

    Err(anyhow::anyhow!(
        "target node '{target_id}' does not support requested image parameter(s): {params}; use a remote SSH CUDA node or remove unsupported parameter(s)"
    ))
}

pub(crate) async fn dispatch_image_job(
    state: &AppState,
    req: ImageGenRequest,
) -> anyhow::Result<String> {
    if req.prompt.trim().is_empty() {
        return Err(anyhow::anyhow!("prompt must not be empty"));
    }
    let decision = resolve_route_with_health(
        state,
        RouteModality::Image,
        req.node.as_deref(),
        req.model.as_deref(),
    )
    .await?;
    validate_image_request_for_target(&req, &decision)?;
    match decision.target {
        RouteTarget::Colab(node_id) => state.colab.spawn_image_job_on_node(Some(&node_id), req),
        RouteTarget::MacLocal => {
            let (width, height) = req.resolved_dimensions();
            state.mac_mlx.spawn_image_job(
                req.prompt,
                req.model,
                width,
                height,
                req.steps.unwrap_or(8),
                req.seed,
            )
        }
        RouteTarget::RemoteSsh(node_id) => state.wsl.spawn_image_job_on_node(Some(&node_id), req),
    }
}

pub(crate) async fn dispatch_video_job(
    state: &AppState,
    req: VideoGenRequest,
) -> anyhow::Result<String> {
    let decision = resolve_route_with_health(
        state,
        RouteModality::Video,
        req.node.as_deref(),
        req.model.as_deref(),
    )
    .await?;
    match decision.target {
        RouteTarget::Colab(node_id) => state.colab.spawn_video_job_on_node(Some(&node_id), req),
        RouteTarget::MacLocal => state.mac_mlx.spawn_video_job(
            req.prompt,
            req.model,
            req.width.unwrap_or(1280),
            req.height.unwrap_or(704),
            req.num_frames.unwrap_or(49),
            req.steps.unwrap_or(24),
            req.seed,
        ),
        RouteTarget::RemoteSsh(node_id) => state.wsl.spawn_video_job_on_node(Some(&node_id), req),
    }
}

pub(crate) async fn dispatch_workflow_job(
    state: &AppState,
    req: WorkflowRunRequest,
) -> anyhow::Result<String> {
    let decision = resolve_route_with_health(
        state,
        RouteModality::Workflow,
        req.node.as_deref(),
        req.model.as_deref(),
    )
    .await?;
    match decision.target {
        RouteTarget::RemoteSsh(node_id) => {
            state.wsl.spawn_workflow_job_on_node(Some(&node_id), req)
        }
        other => Err(anyhow::anyhow!(
            "node '{}' does not support PEP 723 workflows",
            other.node_id()
        )),
    }
}

/// Standard RFC 4648 base64 encoder for OpenAI `b64_json` image responses.
pub(crate) fn encode_base64_standard(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

async fn wait_for_job_terminal(
    state: &AppState,
    job_id: &str,
    timeout: Duration,
) -> Result<crate::jobs::ActiveJob, MiraError> {
    let mut rx = state.jobs.subscribe(job_id);
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(job) = state.jobs.get(job_id)
            && !crate::jobs::is_active_status(&job.status)
        {
            return Ok(job);
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(MiraError::from_status(
                StatusCode::GATEWAY_TIMEOUT,
                format!("timed out waiting for job '{job_id}' to finish"),
            ));
        };
        if let Some(ref mut ch) = rx {
            match tokio::time::timeout(remaining.min(Duration::from_secs(2)), ch.recv()).await {
                Ok(Ok(_)) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => {
                    rx = None;
                }
                Err(_) => continue,
            }
        } else {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

// --- OpenAI-compatible Multimodal Endpoints (/v1/*) ---

pub(crate) async fn v1_audio_speech(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<OpenAiSpeechRequest>,
) -> Response {
    let export_fmt = match req
        .response_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => AudioExportFormat::Wav,
        Some(raw) => match AudioExportFormat::parse(raw) {
            Some(fmt) => fmt,
            None => {
                return MiraError::bad_request(format!(
                    "unsupported response_format '{raw}'; allowed: wav, flac, mp3, m4a"
                ))
                .with_code("invalid_response_format")
                .into_response_with_cors(&headers);
            }
        },
    };

    match state.voice.synthesize(req.speech).await {
        Ok(res) => {
            let final_path = if export_fmt == AudioExportFormat::Wav {
                res.artifact_path
            } else {
                let target_dir = res
                    .artifact_path
                    .parent()
                    .unwrap_or(state.outputs_dir.as_path());
                match ensure_transcoded_audio(
                    &state,
                    &res.job_id,
                    &res.artifact_path,
                    target_dir,
                    export_fmt,
                )
                .await
                {
                    Ok(p) => p,
                    Err(msg) => {
                        return json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, msg);
                    }
                }
            };
            match tokio::fs::read(&final_path).await {
                Ok(bytes) => {
                    let mut resp = (
                        StatusCode::OK,
                        [(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static(export_fmt.mime()),
                        )],
                        bytes,
                    )
                        .into_response();
                    cors_headers(&headers, resp.headers_mut());
                    resp
                }
                Err(err) => {
                    json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, err.to_string())
                }
            }
        }
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

pub(crate) async fn v1_audio_transcriptions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Response {
    handle_transcription_multipart(state, headers, multipart).await
}

pub(crate) async fn v1_audio_music(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MusicGenRequest>,
) -> Response {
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

pub(crate) async fn v1_images_generations(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ImageGenQuery>,
    headers: HeaderMap,
    Json(req): Json<ImageGenRequest>,
) -> Response {
    let response_format = req
        .response_format
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "url".to_string());
    if response_format != "url" && response_format != "b64_json" {
        return MiraError::bad_request(format!(
            "unsupported response_format '{response_format}'; expected 'url' or 'b64_json'"
        ))
        .with_code("invalid_response_format")
        .into_response_with_cors(&headers);
    }
    let sync_wait = q.wait.unwrap_or(false) || req.sync.unwrap_or(false);

    let job_id = match dispatch_image_job(&state, req).await {
        Ok(id) => id,
        Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    };

    if !sync_wait {
        return json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        );
    }

    let job = match wait_for_job_terminal(&state, &job_id, Duration::from_secs(600)).await {
        Ok(j) => j,
        Err(err) => return err.into_response_with_cors(&headers),
    };
    if job.status != "succeeded" {
        let msg = job
            .error
            .unwrap_or_else(|| format!("image generation job '{job_id}' {}", job.status));
        return MiraError::bad_gateway(msg).into_response_with_cors(&headers);
    }

    let primary_url = pick_primary_media_url("image", &job.artifacts);
    let Some(artifact_url) = primary_url else {
        return MiraError::bad_gateway(format!(
            "image job '{job_id}' succeeded but produced no image artifact"
        ))
        .into_response_with_cors(&headers);
    };

    let created = Utc::now().timestamp();
    if response_format == "b64_json" {
        let fname = artifact_url.rsplit('/').next().unwrap_or("output.png");
        let disk_path = state.outputs_dir.join(&job_id).join(fname);
        match tokio::fs::read(&disk_path).await {
            Ok(bytes) => {
                let b64 = encode_base64_standard(&bytes);
                json_with_cors(
                    &headers,
                    StatusCode::OK,
                    serde_json::json!({
                        "created": created,
                        "data": [{ "b64_json": b64 }],
                    }),
                )
            }
            Err(err) => json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to read generated image artifact: {err}"),
            ),
        }
    } else {
        json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "created": created,
                "data": [{ "url": artifact_url }],
            }),
        )
    }
}

pub(crate) async fn v1_videos_generations(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VideoGenRequest>,
) -> Response {
    match dispatch_video_job(&state, req).await {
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

pub(crate) async fn v1_workflows_run(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<WorkflowRunRequest>,
) -> Response {
    match dispatch_workflow_job(&state, req).await {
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

// --- Voice, Jobs, Gallery & Studio Media Endpoints (/api/*) ---

pub(crate) async fn api_list_voices(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_voice_synthesize(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SpeechRequest>,
) -> Response {
    match state.voice.synthesize(req).await {
        Ok(res) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(res).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

pub(crate) async fn api_voice_transcribe(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Response {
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
    let mut response_format = "json".to_string();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name() {
                    filename = fname.to_string();
                }
                match field.bytes().await {
                    Ok(b) => audio_bytes = Some(b.to_vec()),
                    Err(err) => {
                        return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string());
                    }
                }
            }
            "language" => {
                if let Ok(txt) = field.text().await
                    && !txt.trim().is_empty()
                {
                    language = txt.trim().to_string();
                }
            }
            "response_format" => {
                if let Ok(txt) = field.text().await
                    && !txt.trim().is_empty()
                {
                    response_format = txt.trim().to_ascii_lowercase();
                }
            }
            _ => {}
        }
    }

    if !matches!(
        response_format.as_str(),
        "json" | "verbose_json" | "text" | "srt"
    ) {
        return MiraError::bad_request(format!(
            "unsupported response_format '{response_format}'; allowed: json, text, srt"
        ))
        .with_code("invalid_response_format")
        .into_response_with_cors(&headers);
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
        Ok(res) => match response_format.as_str() {
            "text" => {
                let mut resp = (
                    StatusCode::OK,
                    [(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/plain; charset=utf-8"),
                    )],
                    res.text,
                )
                    .into_response();
                cors_headers(&headers, resp.headers_mut());
                resp
            }
            "srt" => {
                let mut resp = (
                    StatusCode::OK,
                    [(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("application/x-subrip; charset=utf-8"),
                    )],
                    res.srt,
                )
                    .into_response();
                cors_headers(&headers, resp.headers_mut());
                resp
            }
            _ => json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::to_value(res).unwrap_or_default(),
            ),
        },
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

pub(crate) async fn api_voice_unload(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    state.voice.unload_all().await;
    json_with_cors(&headers, StatusCode::OK, serde_json::json!({ "ok": true }))
}

#[derive(Serialize)]
struct ResolvedJobHistoryRecord {
    #[serde(flatten)]
    record: crate::ledger::JobRecord,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    artifact_missing: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fetch_retryable: Option<bool>,
}

pub(crate) async fn api_list_jobs(
    State(state): State<Arc<AppState>>,
    Query(q): Query<JobsQuery>,
    headers: HeaderMap,
) -> Response {
    let limit = q.limit.unwrap_or(50);
    let ledger_jobs = state
        .ledger
        .list_jobs_async(limit, q.modality)
        .await
        .unwrap_or_default();
    let outputs_dir = state.outputs_dir.clone();
    let resolved_history = tokio::task::spawn_blocking(move || {
        ledger_jobs
            .into_iter()
            .map(|mut rec| {
                let resolved = resolve_job_artifact_readonly(&outputs_dir, &rec);
                rec.artifact_path = resolved.artifact_path;
                let fetch_retryable = if rec.is_fetch_retryable() {
                    Some(true)
                } else {
                    None
                };
                ResolvedJobHistoryRecord {
                    record: rec,
                    artifact_missing: resolved.artifact_missing,
                    fetch_retryable,
                }
            })
            .collect::<Vec<_>>()
    })
    .await
    .unwrap_or_default();
    let active_jobs = state.jobs.list_summaries();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "active": active_jobs,
            "history": resolved_history,
        }),
    )
}

pub(crate) async fn api_get_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if let Some(job) = state.jobs.get(&id) {
        return json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(job).unwrap_or_default(),
        );
    }
    if let Ok(Some(rec)) = state.ledger.get_job_async(id.clone()).await {
        let outputs_dir = state.outputs_dir.clone();
        let payload = tokio::task::spawn_blocking(move || {
            let resolved = resolve_job_artifact_readonly(&outputs_dir, &rec);
            let dir = outputs_dir.join(&rec.id);
            let artifacts = if !rec.id.contains("..")
                && !rec.id.contains('/')
                && !rec.id.contains('\\')
                && dir.is_dir()
            {
                let (mut collected, primary) = collect_job_artifacts(&rec.id, &rec.modality, &dir);
                if primary.is_none()
                    && let Some(ref ap) = resolved.artifact_path
                    && ap.starts_with("/api/artifacts/")
                    && !resolved.artifact_missing
                    && !collected.contains(ap)
                {
                    collected.insert(0, ap.clone());
                }
                collected
            } else {
                Vec::new()
            };
            let progress_pct: Option<f64> = if rec.status == "succeeded" {
                Some(100.0)
            } else {
                None
            };
            let mut obj = serde_json::json!({
                "id": rec.id,
                "modality": rec.modality,
                "node": rec.node,
                "model": rec.model,
                "status": rec.status,
                "created_at": rec.created_at,
                "finished_at": rec.finished_at,
                "duration_ms": rec.duration_ms,
                "progress_pct": progress_pct,
                "step_info": rec.summary,
                "artifacts": artifacts,
                "artifact_path": resolved.artifact_path,
                "logs": serde_json::Value::Array(Vec::new()),
                "error": rec.error,
                "summary": rec.summary,
            });
            if resolved.artifact_missing
                && let Some(map) = obj.as_object_mut()
            {
                map.insert(
                    "artifact_missing".to_string(),
                    serde_json::Value::Bool(true),
                );
            }
            if let Some(map) = obj.as_object_mut() {
                if let Some(ref ds) = rec.delivery_state {
                    map.insert(
                        "delivery_state".to_string(),
                        serde_json::Value::String(ds.clone()),
                    );
                }
                if rec.is_fetch_retryable() {
                    map.insert("fetch_retryable".to_string(), serde_json::Value::Bool(true));
                }
            }
            obj
        })
        .await;
        if let Ok(body) = payload {
            return json_with_cors(&headers, StatusCode::OK, body);
        }
    }
    json_error(
        &headers,
        StatusCode::NOT_FOUND,
        format!("job '{id}' not found"),
    )
}

pub(crate) async fn api_cancel_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    match state.jobs.cancel_job_detailed(&id) {
        crate::jobs::CancelOutcome::Requested | crate::jobs::CancelOutcome::AlreadyCancelling => {
            json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::json!({
                    "ok": true,
                    "id": id,
                    "job_id": id,
                    "status": "cancelling",
                    "cancelled": true,
                }),
            )
        }
        crate::jobs::CancelOutcome::AlreadyTerminal(status) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "ok": true,
                "id": id,
                "job_id": id,
                "status": status,
                "cancelled": false,
            }),
        ),
        crate::jobs::CancelOutcome::NotFound => {
            if let Ok(Some(rec)) = state.ledger.get_job_async(id.clone()).await
                && crate::jobs::is_terminal_status(&rec.status)
            {
                return json_with_cors(
                    &headers,
                    StatusCode::OK,
                    serde_json::json!({
                        "ok": true,
                        "id": id,
                        "job_id": id,
                        "status": rec.status,
                        "cancelled": false,
                    }),
                );
            }
            json_error(
                &headers,
                StatusCode::NOT_FOUND,
                format!("job '{id}' not found"),
            )
        }
    }
}

struct FetchInflightGuard {
    set: Arc<parking_lot::Mutex<std::collections::HashSet<String>>>,
    job_id: String,
}

impl FetchInflightGuard {
    fn acquire(
        set: &Arc<parking_lot::Mutex<std::collections::HashSet<String>>>,
        job_id: &str,
    ) -> Option<Self> {
        let mut guard = set.lock();
        if !guard.insert(job_id.to_string()) {
            return None;
        }
        Some(Self {
            set: Arc::clone(set),
            job_id: job_id.to_string(),
        })
    }
}

impl Drop for FetchInflightGuard {
    fn drop(&mut self) {
        self.set.lock().remove(&self.job_id);
    }
}

fn colab_recovery_artifact_name(modality: &str, remote_filename: &str) -> String {
    let ext = std::path::Path::new(remote_filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    match modality.trim().to_ascii_lowercase().as_str() {
        "video" => match ext.as_deref() {
            Some("webm") => "output.webm".to_string(),
            Some("mov") => "output.mov".to_string(),
            Some("mkv") => "output.mkv".to_string(),
            _ => "output.mp4".to_string(),
        },
        "image" => match ext.as_deref() {
            Some("jpg" | "jpeg") => "output.jpg".to_string(),
            Some("webp") => "output.webp".to_string(),
            Some("gif") => "output.gif".to_string(),
            _ => "output.png".to_string(),
        },
        _ => match ext.as_deref() {
            Some("mp4") => "output.mp4".to_string(),
            Some("png") => "output.png".to_string(),
            _ => "output.bin".to_string(),
        },
    }
}

pub(crate) async fn api_fetch_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if !validate_safe_job_id(&id) {
        return json_error(&headers, StatusCode::BAD_REQUEST, "invalid job id");
    }

    let Some(_flight_guard) = FetchInflightGuard::acquire(&state.fetch_inflight, &id) else {
        return json_error(
            &headers,
            StatusCode::CONFLICT,
            "remote fetch retry is already in progress for this job",
        );
    };

    if let Some(active) = state.jobs.get(&id)
        && crate::jobs::is_active_status(&active.status)
    {
        return json_error(
            &headers,
            StatusCode::CONFLICT,
            format!("job '{id}' is still active (status: '{}')", active.status),
        );
    }

    let mut rec = match state.ledger.get_job_async(id.clone()).await {
        Ok(Some(r)) => r,
        Ok(None) => {
            return json_error(
                &headers,
                StatusCode::NOT_FOUND,
                format!("job '{id}' not found"),
            );
        }
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to read job from ledger: {err}"),
            );
        }
    };

    match rec.delivery_state.as_deref() {
        Some("fetch_failed") => {}
        Some("expired") => {
            return json_error(
                &headers,
                StatusCode::GONE,
                "remote artifact has expired and can no longer be fetched",
            );
        }
        Some("local") => {
            return json_error(
                &headers,
                StatusCode::CONFLICT,
                "job artifact is already stored locally",
            );
        }
        _ => {
            return json_error(
                &headers,
                StatusCode::BAD_REQUEST,
                "job does not have a retryable remote fetch failure",
            );
        }
    }

    let Some(raw_handle) = rec.remote_handle.as_deref() else {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "job is missing remote_handle metadata",
        );
    };
    let handle = match RemoteFetchHandle::parse_validated(raw_handle) {
        Ok(h) => h,
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::BAD_REQUEST,
                format!("invalid remote_handle: {err}"),
            );
        }
    };

    let local_out_dir = state.outputs_dir.join(&id);
    if let Err(err) = tokio::fs::create_dir_all(&local_out_dir).await {
        return json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to create local output directory: {err}"),
        );
    }

    // Helper to mark job expired in both SQLite ledger and in-memory registry.
    let mark_expired = |mut expired_rec: crate::ledger::JobRecord, reason: String| {
        let ledger = Arc::clone(&state.ledger);
        let jobs = Arc::clone(&state.jobs);
        let jid = id.clone();
        async move {
            expired_rec.delivery_state = Some("expired".to_string());
            expired_rec.remote_handle = None;
            expired_rec.error = Some(reason.clone());
            if let Err(err) = ledger.record_job_commit(expired_rec).await {
                warn!(job_id = %jid, %err, "failed to commit expired remote fetch state");
            }
            jobs.update_after_fetch_retry(
                &jid,
                "failed",
                Vec::new(),
                Some(reason),
                Some("expired".to_string()),
                None,
            );
        }
    };

    let mut wsl_cleanup_target: Option<(String, String)> = None;
    match handle {
        RemoteFetchHandle::WslTmp {
            node_id,
            job_id: remote_job_id,
        } => {
            match state
                .wsl
                .fetch_remote_job_artifacts(&node_id, &remote_job_id, &local_out_dir)
                .await
            {
                Ok(()) => {
                    wsl_cleanup_target = Some((node_id, remote_job_id));
                }
                Err(WslRemoteFetchError::Expired(msg)) => {
                    let err_msg = format!("remote output expired: {msg}");
                    mark_expired(rec, err_msg.clone()).await;
                    return json_error(&headers, StatusCode::GONE, err_msg);
                }
                Err(WslRemoteFetchError::Transient(err)) => {
                    return json_error(
                        &headers,
                        StatusCode::BAD_GATEWAY,
                        format!("remote SSH fetch retry failed: {err}"),
                    );
                }
            }
        }
        RemoteFetchHandle::ColabComfy {
            node_id,
            prompt_id: _,
            filename,
            subfolder,
            file_type,
        } => {
            let bytes = match state
                .colab
                .retry_download_comfy_view(&node_id, &filename, &subfolder, &file_type)
                .await
            {
                Ok(b) => b,
                Err(ColabViewFetchError::Expired(msg)) => {
                    let err_msg = format!("remote Colab output expired: {msg}");
                    mark_expired(rec, err_msg.clone()).await;
                    return json_error(&headers, StatusCode::GONE, err_msg);
                }
                Err(ColabViewFetchError::Transient(err)) => {
                    return json_error(
                        &headers,
                        StatusCode::BAD_GATEWAY,
                        format!("Colab /view fetch retry failed: {err}"),
                    );
                }
            };
            let artifact_name = colab_recovery_artifact_name(&rec.modality, &filename);
            if !is_valid_media_bytes(&artifact_name, &bytes) {
                return json_error(
                    &headers,
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "Colab /view returned invalid or corrupted {} artifact ({artifact_name})",
                        rec.modality
                    ),
                );
            }
            if let Err(err) =
                crate::colab::atomic_write_bytes_async(local_out_dir.join(&artifact_name), bytes)
                    .await
            {
                return json_error(
                    &headers,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to write recovered artifact: {err}"),
                );
            }
        }
    }

    let id_scan = id.clone();
    let modality_scan = rec.modality.clone();
    let dir_scan = local_out_dir.clone();
    let (artifacts, primary_url, valid_primary) = tokio::task::spawn_blocking(move || {
        let valid_primary = pick_valid_primary_media_file(&modality_scan, &dir_scan);
        let (arts, primary_url) = collect_job_artifacts(&id_scan, &modality_scan, &dir_scan);
        (arts, primary_url, valid_primary)
    })
    .await
    .unwrap_or_else(|_| (Vec::new(), None, None));

    let is_media_modality = matches!(
        rec.modality.trim().to_ascii_lowercase().as_str(),
        "image" | "video" | "music" | "tts" | "voice"
    );
    if is_media_modality && (valid_primary.is_none() || primary_url.is_none()) {
        return json_error(
            &headers,
            StatusCode::BAD_GATEWAY,
            format!(
                "remote fetch completed but produced no valid {} artifact",
                rec.modality
            ),
        );
    }

    if let Some((node_id, remote_job_id)) = wsl_cleanup_target {
        state
            .wsl
            .cleanup_remote_job_dir(&node_id, &remote_job_id)
            .await;
    }

    rec.status = "succeeded".to_string();
    rec.delivery_state = Some("local".to_string());
    rec.remote_handle = None;
    rec.artifact_path = primary_url.clone();
    rec.error = None;
    if rec.finished_at.is_none() {
        rec.finished_at = Some(Utc::now().to_rfc3339());
    }

    if let Err(err) = state.ledger.record_job_commit(rec.clone()).await {
        return json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to commit recovered job record: {err}"),
        );
    }
    state.jobs.update_after_fetch_retry(
        &id,
        "succeeded",
        artifacts.clone(),
        None,
        Some("local".to_string()),
        None,
    );
    info!(job_id = %id, artifact = ?primary_url, "recovered remote job artifact via fetch retry");

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "id": id,
            "job_id": id,
            "status": "succeeded",
            "delivery_state": "local",
            "artifact_path": primary_url,
            "artifacts": artifacts,
        }),
    )
}

pub(crate) async fn api_delete_job(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !validate_safe_job_id(&id) {
        return json_error(&headers, StatusCode::BAD_REQUEST, "invalid job id");
    }
    if state.fetch_inflight.lock().contains(&id) {
        return json_error(
            &headers,
            StatusCode::CONFLICT,
            "cannot delete a job while a remote fetch retry is in progress",
        );
    }
    if let Some(active) = state.jobs.get(&id) {
        if crate::jobs::is_active_status(&active.status) {
            return json_error(
                &headers,
                StatusCode::CONFLICT,
                format!(
                    "cannot delete an active job (status: '{}'); wait for completion or cancellation first",
                    active.status
                ),
            );
        }
        if crate::jobs::is_cleanup_pending(&active) {
            return json_error(
                &headers,
                StatusCode::CONFLICT,
                "cannot delete a job while resource cleanup confirmation is pending",
            );
        }
    }

    let remote_wsl_cleanup = state
        .ledger
        .get_job_async(id.clone())
        .await
        .ok()
        .flatten()
        .and_then(|rec| {
            if rec.delivery_state.as_deref() != Some("fetch_failed") {
                return None;
            }
            match RemoteFetchHandle::parse_validated(rec.remote_handle.as_deref()?).ok()? {
                RemoteFetchHandle::WslTmp { node_id, job_id } => Some((node_id, job_id)),
                RemoteFetchHandle::ColabComfy { .. } => None,
            }
        });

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
    if let Some((node_id, remote_job_id)) = remote_wsl_cleanup {
        state
            .wsl
            .spawn_best_effort_remote_cleanup(node_id, remote_job_id);
    }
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

pub(crate) async fn api_gallery(
    State(state): State<Arc<AppState>>,
    Query(q): Query<JobsQuery>,
    headers: HeaderMap,
) -> Response {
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
            let resolved = resolve_job_artifact_readonly(&outputs_dir, &job);
            let Some(fname) = resolved.primary_filename else {
                continue;
            };
            let dir = outputs_dir.join(&job.id);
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

pub(crate) async fn api_job_events(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_list_workflows(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_run_workflow(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<WorkflowRunRequest>,
) -> Response {
    match dispatch_workflow_job(&state, req).await {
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

pub(crate) async fn api_generate_image(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ImageGenRequest>,
) -> Response {
    let preview_model = req
        .model
        .clone()
        .unwrap_or_else(|| "wsl/minimax-h3-image".to_string());
    let preview_steps = req.steps.unwrap_or(6);
    let warnings = req.collect_guardrail_warnings(&preview_model, preview_steps);
    match dispatch_image_job(&state, req).await {
        Ok(job_id) => {
            let mut body = serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            });
            if !warnings.is_empty() {
                body["warnings"] = serde_json::json!(warnings);
            }
            json_with_cors(&headers, StatusCode::ACCEPTED, body)
        }
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

pub(crate) async fn api_generate_video(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VideoGenRequest>,
) -> Response {
    match dispatch_video_job(&state, req).await {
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

pub(crate) async fn api_generate_music(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MusicGenRequest>,
) -> Response {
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
