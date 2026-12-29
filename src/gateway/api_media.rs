use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::{Extension, Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use chrono::Utc;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio_stream::wrappers::BroadcastStream;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::colab::ColabViewFetchError;
use crate::config::{MiraConfig, NodeConfig};
use crate::ledger::{RemoteFetchHandle, validate_safe_job_id};
use crate::mac_mlx::MusicGenRequest;
use crate::nodes::{
    KIND_COLAB_GATE, KIND_LOCAL_MAC, KIND_REMOTE_SSH, canonical_node_kind,
    enabled_remote_ssh_nodes, image_capabilities_for_kind, video_capabilities_for_target,
};
use crate::router::{CapabilityRouter, RouteDecision, RouteModality, RouteTarget};
use crate::voice::{
    CreateVoiceRequest, SpeechRequest, StyleUploadOptions, UpdateVoiceRequest, VoiceOpError,
    voice_prompt_cards,
};
use crate::wsl::{
    ArtifactRef, ImageGenRequest, VideoGenRequest, WorkflowRunRequest, WslRemoteFetchError,
    is_ref2v_model, is_wsl_h3_model, resolve_wsl_image_defaults,
};

use super::AppState;
use super::artifacts::{
    AudioExportFormat, cached_gallery_meta, collect_job_artifacts, encode_image_file_as_base64,
    ensure_transcoded_audio, extract_video_last_frame_png_base64, invalidate_gallery_meta_cache,
    is_thumbnailable_media_filename, is_valid_media_bytes, pick_primary_media_url,
    pick_valid_primary_media_file, resolve_artifact_file_strict, resolve_job_artifact_readonly,
    serve_file_streaming, spawn_pregenerate_thumbnail_from_url,
};
use super::auth::{check_access, cors_headers, json_error, json_with_cors};
use super::error::MiraError;

#[derive(Deserialize)]
pub(crate) struct JobsQuery {
    limit: Option<usize>,
    modality: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct GalleryQuery {
    limit: Option<usize>,
    offset: Option<usize>,
    modality: Option<String>,
    q: Option<String>,
    #[serde(default)]
    compact: bool,
}

#[derive(Deserialize)]
pub(crate) struct LorasQuery {
    node: Option<String>,
    model: Option<String>,
    #[serde(default)]
    refresh: bool,
    #[serde(default)]
    matched_only: bool,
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
    #[serde(default)]
    stream: Option<bool>,
}

#[cfg(test)]
pub(crate) fn is_colab_dispatch(node: Option<&str>, model: Option<&str>) -> bool {
    CapabilityRouter::is_explicit_colab_request(node, model)
}

const SSH_HEALTH_FRESHNESS_TTL: Duration = Duration::from_secs(45);

fn node_affects_media_failover(
    cfg: &MiraConfig,
    modality: RouteModality,
    req_node: Option<&str>,
    req_model: Option<&str>,
    node_id: &str,
) -> bool {
    if cfg
        .nodes
        .get(node_id)
        .and_then(|n| n.fallback_node.as_deref())
        .is_some_and(|s| !s.trim().is_empty())
    {
        return true;
    }
    let has_explicit_node = req_node.map(str::trim).is_some_and(|s| !s.is_empty());
    if has_explicit_node || CapabilityRouter::is_explicit_colab_request(None, req_model) {
        return false;
    }
    let configured_default = match modality {
        RouteModality::Image => cfg.routing.default_image_node.as_deref(),
        RouteModality::Video => cfg.routing.default_video_node.as_deref(),
        RouteModality::Workflow => cfg.routing.default_workflow_node.as_deref(),
    }
    .map(str::trim)
    .filter(|s| !s.is_empty());
    if configured_default.is_some() {
        return false;
    }
    let legacy_list: &[String] = match modality {
        RouteModality::Image => &cfg.routing.image_default,
        RouteModality::Video => &cfg.routing.video_default,
        RouteModality::Workflow => &[],
    };
    let mut saw_current = false;
    for candidate in legacy_list {
        let trimmed = candidate.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !saw_current {
            if trimmed.eq_ignore_ascii_case(node_id) {
                saw_current = true;
            }
            continue;
        }
        let is_colab = matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "colab" | "colab_gate" | "colab-gate"
        ) || cfg
            .nodes
            .iter()
            .find(|(id, _)| id.eq_ignore_ascii_case(trimmed))
            .is_some_and(|(_, n)| canonical_node_kind(&n.kind) == Some(KIND_COLAB_GATE));
        if !is_colab {
            return true;
        }
    }
    false
}

pub(crate) async fn resolve_route_with_health(
    state: &AppState,
    modality: RouteModality,
    req_node: Option<&str>,
    req_model: Option<&str>,
    eval: Option<&crate::eval::EvalParams>,
) -> anyhow::Result<RouteDecision> {
    let cfg = state.cfg_snapshot();
    let mut reachability: HashMap<String, bool> = HashMap::new();

    // Seed ONLY from fresh per-node SSH telemetry snapshots (45s TTL, invalidated on node CRUD).
    for (ssh_id, _) in enabled_remote_ssh_nodes(&cfg) {
        if let Some(reachable) = state
            .telemetry
            .fresh_wsl_reachable(&ssh_id, SSH_HEALTH_FRESHNESS_TTL)
        {
            reachability.insert(ssh_id, reachable);
        }
    }

    let max_probes = cfg.nodes.len().max(1);
    for _ in 0..=max_probes {
        let decision =
            CapabilityRouter::resolve(&cfg, modality, req_node, req_model, &reachability)?;
        // An evaluation measures one node. A fallback would misattribute results and
        // could spend cloud credits without consent. Never probe or dispatch a substitute.
        if let Some(params) = eval {
            let actual = decision.target.node_id();
            if decision.used_fallback
                || !req_node.is_some_and(|node| node.eq_ignore_ascii_case(actual))
            {
                anyhow::bail!(
                    "evaluation requires node '{}'; fallback to '{actual}' is disabled",
                    req_node.unwrap_or_default()
                );
            }
            if matches!(decision.target, RouteTarget::Colab(_)) && !params.allow_cloud_wake {
                anyhow::bail!("Colab evaluation requires allow_cloud_wake: true");
            }
            return Ok(decision);
        }

        if let RouteTarget::RemoteSsh(ref node_id) = decision.target
            && !reachability.contains_key(node_id)
            && node_affects_media_failover(&cfg, modality, req_node, req_model, node_id)
        {
            let ok = state.wsl.quick_reachability_check(node_id).await;
            state.telemetry.record_wsl_reachability(node_id, ok);
            reachability.insert(node_id.clone(), ok);
            if !ok {
                let next =
                    CapabilityRouter::resolve(&cfg, modality, req_node, req_model, &reachability)?;
                if next.used_fallback {
                    warn!(
                        from = %node_id,
                        to = %next.target.node_id(),
                        ?modality,
                        "primary remote_ssh node unreachable; routed to fallback_node"
                    );
                }
                if let RouteTarget::RemoteSsh(ref next_id) = next.target
                    && !reachability.contains_key(next_id)
                    && node_affects_media_failover(&cfg, modality, req_node, req_model, next_id)
                {
                    continue;
                }
                return Ok(next);
            }
        }
        return Ok(decision);
    }

    CapabilityRouter::resolve(&cfg, modality, req_node, req_model, &reachability)
}

/// Validate that the resolved execution backend can fulfill every requested image parameter.
/// Rejects unsupported parameters upfront instead of silently degrading img2img/LoRA/negative_prompt
/// requests (both on explicit node selection and on unreachable-remote fallback).
pub(crate) fn validate_image_request_for_target(
    req: &ImageGenRequest,
    decision: &RouteDecision,
) -> anyhow::Result<()> {
    if matches!(decision.target, RouteTarget::MacLocal) {
        if decision.used_fallback {
            let from = decision
                .fallback_from
                .as_deref()
                .unwrap_or("primary remote node");
            return Err(anyhow::anyhow!(
                "primary node '{from}' is unavailable and fallback node 'mac_local' no longer supports local image generation; use a remote SSH CUDA node (wsl_cuda) or colab"
            ));
        }
        return Err(anyhow::anyhow!(
            "target node 'mac_local' no longer supports local image generation; use 'wsl_cuda' or 'colab' instead"
        ));
    }
    let kind = match &decision.target {
        RouteTarget::MacLocal => KIND_LOCAL_MAC,
        RouteTarget::Colab(_) => KIND_COLAB_GATE,
        RouteTarget::RemoteSsh(_) => KIND_REMOTE_SSH,
    };
    let caps = image_capabilities_for_kind(kind);
    let mut unsupported: Vec<&'static str> = Vec::new();
    let ref_count = req.reference_image_count();
    if ref_count > caps.max_reference_images {
        if caps.max_reference_images == 0 {
            unsupported.push("reference image (input_image_base64 / input_images_base64)");
        } else {
            unsupported.push("multiple reference images (Colab supports at most 1)");
        }
    }
    if req.has_lora() && !caps.supports_lora {
        unsupported.push("lora");
    }
    if req.has_negative_prompt() && !caps.supports_negative_prompt {
        unsupported.push("negative_prompt");
    }
    if req.has_explicit_encoder() && !caps.supports_encoder {
        unsupported.push("encoder");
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

fn collect_video_unsupported_params(
    req: &VideoGenRequest,
    kind: &str,
    resolved_model: &str,
) -> Vec<&'static str> {
    let caps = video_capabilities_for_target(kind, resolved_model);
    let mut unsupported: Vec<&'static str> = Vec::new();
    let ref_count = req.reference_image_count();
    if ref_count > caps.max_reference_images {
        if caps.max_reference_images == 0 {
            unsupported.push("reference image (input_image_base64 / input_images_base64)");
        } else if kind == KIND_COLAB_GATE {
            unsupported.push("multiple reference images (Colab supports at most 1)");
        } else if kind == KIND_REMOTE_SSH && is_wsl_h3_model(resolved_model) {
            unsupported.push(
                "multiple reference images (requires a Ref2V model such as wsl/minimax-h3-ref2v)",
            );
        } else {
            unsupported.push("multiple reference images (diffusers/Wan supports at most 1)");
        }
    }
    if req.has_input_audio() && !caps.supports_input_audio {
        if kind == KIND_REMOTE_SSH
            && is_wsl_h3_model(resolved_model)
            && !is_ref2v_model(resolved_model)
        {
            unsupported
                .push("input_audio_base64 (requires a Ref2V model such as wsl/minimax-h3-ref2v)");
        } else {
            unsupported.push("input_audio_base64");
        }
    }
    if req.has_lora() && !caps.supports_lora {
        unsupported.push("lora");
    }
    if req.has_negative_prompt() && !caps.supports_negative_prompt {
        unsupported.push("negative_prompt");
    }
    if req.has_explicit_encoder() && !caps.supports_encoder {
        unsupported.push("encoder");
    }
    if req.has_explicit_non_default_fps() && !caps.supports_custom_fps {
        unsupported.push("fps (non-default)");
    }
    if req.has_explicit_non_default_guidance() && !caps.supports_custom_guidance {
        unsupported.push("guidance (non-default)");
    }
    unsupported
}

fn find_capable_video_alternatives(
    req: &VideoGenRequest,
    target_id: &str,
    nodes: &BTreeMap<String, NodeConfig>,
) -> Vec<String> {
    let mut suggestions = Vec::new();
    for (id, cfg) in nodes {
        if !cfg.enabled || id.eq_ignore_ascii_case(target_id) {
            continue;
        }
        let kind = canonical_node_kind(&cfg.kind).unwrap_or(cfg.kind.as_str());
        match kind {
            KIND_REMOTE_SSH => {
                if cfg.ssh_host.as_deref().is_none_or(|h| h.trim().is_empty()) {
                    continue;
                }
                let default_model = cfg
                    .default_video_model
                    .as_deref()
                    .unwrap_or("Wan-AI/Wan2.2-TI2V-5B-Diffusers");
                if collect_video_unsupported_params(req, KIND_REMOTE_SSH, default_model).is_empty()
                    || collect_video_unsupported_params(
                        req,
                        KIND_REMOTE_SSH,
                        "wsl/minimax-h3-video",
                    )
                    .is_empty()
                    || collect_video_unsupported_params(
                        req,
                        KIND_REMOTE_SSH,
                        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                    )
                    .is_empty()
                {
                    suggestions.push(id.clone());
                } else if collect_video_unsupported_params(
                    req,
                    KIND_REMOTE_SSH,
                    "wsl/minimax-h3-ref2v",
                )
                .is_empty()
                {
                    suggestions.push(format!("{id} (with model wsl/minimax-h3-ref2v)"));
                }
            }
            KIND_COLAB_GATE
                if collect_video_unsupported_params(
                    req,
                    KIND_COLAB_GATE,
                    "colab/minimax-h3-video",
                )
                .is_empty() =>
            {
                suggestions.push(id.clone());
            }
            KIND_LOCAL_MAC
                if collect_video_unsupported_params(req, KIND_LOCAL_MAC, "").is_empty() =>
            {
                suggestions.push(id.clone());
            }
            _ => {}
        }
    }
    suggestions
}

/// Validate that the final resolved video execution backend & model can fulfill every requested
/// video parameter (both on explicit node selection and on unreachable-remote failover).
pub(crate) fn validate_video_request_for_target(
    req: &VideoGenRequest,
    decision: &RouteDecision,
    resolved_model: &str,
    nodes: &BTreeMap<String, NodeConfig>,
) -> anyhow::Result<()> {
    let kind = match &decision.target {
        RouteTarget::MacLocal => KIND_LOCAL_MAC,
        RouteTarget::Colab(_) => KIND_COLAB_GATE,
        RouteTarget::RemoteSsh(_) => KIND_REMOTE_SSH,
    };
    let unsupported = collect_video_unsupported_params(req, kind, resolved_model);
    if unsupported.is_empty() {
        return Ok(());
    }

    let params = unsupported.join(", ");
    let target_id = decision.target.node_id();
    let mut alternatives = find_capable_video_alternatives(req, target_id, nodes);
    if kind == KIND_REMOTE_SSH
        && is_wsl_h3_model(resolved_model)
        && !is_ref2v_model(resolved_model)
        && collect_video_unsupported_params(req, KIND_REMOTE_SSH, "wsl/minimax-h3-ref2v").is_empty()
    {
        alternatives.insert(0, format!("{target_id} (with model wsl/minimax-h3-ref2v)"));
    }

    let hint = if alternatives.is_empty() {
        "remove unsupported parameter(s) or enable a capable compute node".to_string()
    } else {
        format!(
            "capable enabled alternative(s): {}; or remove unsupported parameter(s)",
            alternatives.join(", ")
        )
    };

    if decision.used_fallback {
        let from = decision
            .fallback_from
            .as_deref()
            .unwrap_or("primary remote node");
        return Err(anyhow::anyhow!(
            "primary node '{from}' is unavailable and fallback node '{target_id}' (model '{resolved_model}') does not support requested video parameter(s): {params}; refusing to silently degrade request ({hint})"
        ));
    }

    Err(anyhow::anyhow!(
        "target node '{target_id}' (model '{resolved_model}') does not support requested video parameter(s): {params}; {hint}"
    ))
}

fn resolve_image_model_and_steps(
    cfg: &MiraConfig,
    decision: &RouteDecision,
    req: &ImageGenRequest,
) -> (String, u32) {
    match &decision.target {
        RouteTarget::Colab(_) => {
            let model = crate::colab::normalize_colab_image_model(req.model.as_deref());
            let steps = req
                .steps
                .filter(|&s| s > 0)
                .map(|s| s.clamp(1, 50))
                .unwrap_or(6);
            (model, steps)
        }
        RouteTarget::MacLocal => {
            let model = req
                .model
                .clone()
                .filter(|m| !m.trim().is_empty())
                .or_else(|| {
                    cfg.nodes
                        .get("mac_local")
                        .and_then(|n| n.default_image_model.clone())
                })
                .unwrap_or_else(|| "mac_local".to_string());
            let steps = req.steps.filter(|&s| s > 0).unwrap_or(8);
            (model, steps)
        }
        RouteTarget::RemoteSsh(node_id) => {
            let model = req
                .model
                .clone()
                .filter(|m| !m.trim().is_empty())
                .or_else(|| {
                    cfg.nodes
                        .get(node_id)
                        .and_then(|n| n.default_image_model.clone())
                })
                .unwrap_or_else(|| "Tongyi-MAI/Z-Image-Turbo".to_string());
            let steps = resolve_wsl_image_defaults(&model, req.steps);
            (model, steps)
        }
    }
}

fn resolve_video_model_for_target(
    cfg: &MiraConfig,
    decision: &RouteDecision,
    req_model: Option<&str>,
) -> String {
    match &decision.target {
        RouteTarget::Colab(_) => crate::colab::normalize_colab_video_model(req_model),
        RouteTarget::MacLocal => req_model
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(ToString::to_string)
            .or_else(|| {
                cfg.nodes
                    .get("mac_local")
                    .and_then(|n| n.default_video_model.clone())
            })
            .unwrap_or_else(|| "mac_local".to_string()),
        RouteTarget::RemoteSsh(node_id) => req_model
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(ToString::to_string)
            .or_else(|| {
                cfg.nodes
                    .get(node_id)
                    .and_then(|n| n.default_video_model.clone())
            })
            .unwrap_or_else(|| "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_string()),
    }
}

const MAX_REF_ARTIFACTS: usize = 16;

struct ResolvedHttpCharacters {
    profiles: Vec<crate::characters::CharacterProfile>,
    encoded_faces: Vec<String>,
}

async fn load_http_characters(
    characters_dir: std::path::PathBuf,
    specs: Vec<String>,
) -> Result<ResolvedHttpCharacters, (StatusCode, String)> {
    tokio::task::spawn_blocking(move || {
        let mut profiles = Vec::with_capacity(specs.len());
        let mut encoded_faces = Vec::with_capacity(specs.len());
        for raw_id in &specs {
            let resolved = crate::characters::resolve_character_by_id(&characters_dir, raw_id)
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            let Some(ref face_path) = resolved.face_path else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!(
                        "character '{}' has no face anchor image yet; run `mira char anchor {} --from <photo> --apply` or `mira char save {} --face <1024x1024.png>`",
                        resolved.profile.id, resolved.profile.id, resolved.profile.id
                    ),
                ));
            };
            let bytes = std::fs::read(face_path).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    format!(
                        "failed to read character '{}' face anchor: {e}",
                        resolved.profile.id
                    ),
                )
            })?;
            encoded_faces.push(encode_base64_standard(&bytes));
            profiles.push(resolved.profile);
        }
        Ok(ResolvedHttpCharacters {
            profiles,
            encoded_faces,
        })
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("character resolution task failed: {e}"),
        )
    })?
}

fn collect_existing_unique_refs(primary: Option<&str>, list: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |s: &str| {
        let trimmed = s.trim();
        if !trimmed.is_empty() && !out.iter().any(|existing: &String| existing == trimmed) {
            out.push(trimmed.to_string());
        }
    };
    if let Some(p) = primary {
        push_unique(p);
    }
    for item in list {
        push_unique(item);
    }
    out
}

pub(crate) async fn resolve_image_request_characters(
    characters_dir: &std::path::Path,
    req: &mut ImageGenRequest,
) -> Result<(), (StatusCode, String)> {
    let specs = crate::characters::parse_character_specs(req.character.as_deref(), &req.characters);
    if specs.is_empty() {
        return Ok(());
    }
    let loaded = load_http_characters(characters_dir.to_path_buf(), specs).await?;
    let existing =
        collect_existing_unique_refs(req.input_image_base64.as_deref(), &req.input_images_base64);
    let mut merged = Vec::with_capacity(loaded.encoded_faces.len() + existing.len());
    for face in loaded.encoded_faces {
        merged.push(face);
    }
    for item in existing {
        if !merged.iter().any(|e| e == &item) {
            merged.push(item);
        }
    }
    if merged.len() > crate::characters::MAX_REFERENCE_IMAGES {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "at most {} reference images are supported (got {})",
                crate::characters::MAX_REFERENCE_IMAGES,
                merged.len()
            ),
        ));
    }
    req.input_image_base64 = merged.first().cloned();
    req.input_images_base64 = if merged.len() > 1 || !req.ref_artifacts.is_empty() {
        merged
    } else {
        Vec::new()
    };
    let profile_refs: Vec<&crate::characters::CharacterProfile> = loaded.profiles.iter().collect();
    req.prompt =
        crate::characters::compose_multi_character_prompt(&req.prompt, &profile_refs, 1, None);
    req.negative_prompt =
        crate::characters::merge_character_negatives(req.negative_prompt.take(), &profile_refs);
    req.character = None;
    req.characters.clear();
    Ok(())
}

pub(crate) async fn resolve_video_request_characters(
    characters_dir: &std::path::Path,
    outputs_dir: &std::path::Path,
    req: &mut VideoGenRequest,
) -> Result<(), (StatusCode, String)> {
    let specs = crate::characters::parse_character_specs(req.character.as_deref(), &req.characters);
    if specs.is_empty() {
        resolve_ref_artifacts_into_images(
            outputs_dir,
            &req.ref_artifacts,
            req.input_image_base64.as_deref(),
            &mut req.input_images_base64,
        )
        .await?;
        return Ok(());
    }

    let mut leading_last_frames = Vec::new();
    let mut other_artifacts = Vec::new();
    for art in std::mem::take(&mut req.ref_artifacts) {
        let is_last_frame = art
            .role
            .as_deref()
            .map(str::trim)
            .is_some_and(|r| r.eq_ignore_ascii_case("last_frame"));
        if is_last_frame {
            leading_last_frames.push(art);
        } else {
            other_artifacts.push(art);
        }
    }

    let mut merged = Vec::new();
    if !leading_last_frames.is_empty() {
        resolve_ref_artifacts_into_images(outputs_dir, &leading_last_frames, None, &mut merged)
            .await?;
    }
    let char_start_slot = merged.len() + 1;
    let loaded = load_http_characters(characters_dir.to_path_buf(), specs).await?;
    for face in loaded.encoded_faces {
        merged.push(face);
    }
    let existing =
        collect_existing_unique_refs(req.input_image_base64.as_deref(), &req.input_images_base64);
    for item in existing {
        if !merged.iter().any(|e| e == &item) {
            merged.push(item);
        }
    }
    if !other_artifacts.is_empty() {
        resolve_ref_artifacts_into_images(outputs_dir, &other_artifacts, None, &mut merged).await?;
    }
    if merged.len() > crate::characters::MAX_REFERENCE_IMAGES {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "at most {} reference images are supported (got {})",
                crate::characters::MAX_REFERENCE_IMAGES,
                merged.len()
            ),
        ));
    }
    req.input_image_base64 = merged.first().cloned();
    req.input_images_base64 = if merged.len() > 1 { merged } else { Vec::new() };
    let profile_refs: Vec<&crate::characters::CharacterProfile> = loaded.profiles.iter().collect();
    req.prompt = crate::characters::compose_multi_character_prompt(
        &req.prompt,
        &profile_refs,
        char_start_slot,
        None,
    );
    req.negative_prompt =
        crate::characters::merge_character_negatives(req.negative_prompt.take(), &profile_refs);
    req.character = None;
    req.characters.clear();
    Ok(())
}

pub(crate) async fn resolve_ref_artifacts_into_images(
    outputs_dir: &std::path::Path,
    ref_artifacts: &[ArtifactRef],
    input_image_base64: Option<&str>,
    input_images_base64: &mut Vec<String>,
) -> Result<(), (StatusCode, String)> {
    if ref_artifacts.is_empty() {
        return Ok(());
    }
    if ref_artifacts.len() > MAX_REF_ARTIFACTS {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("too many ref_artifacts (max {MAX_REF_ARTIFACTS})"),
        ));
    }
    for r in ref_artifacts {
        let role = r
            .role
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("image");
        let path =
            resolve_artifact_file_strict(outputs_dir, &r.job_id, r.filename.as_deref(), role)
                .await?;
        let b64 = match role.to_ascii_lowercase().as_str() {
            "last_frame" => extract_video_last_frame_png_base64(&path)
                .await
                .map_err(|msg| (StatusCode::BAD_REQUEST, msg))?,
            _ => encode_image_file_as_base64(&path)
                .await
                .map_err(|msg| (StatusCode::BAD_REQUEST, msg))?,
        };
        let dup_primary = input_image_base64.map(str::trim).is_some_and(|p| p == b64);
        let dup_list = input_images_base64
            .iter()
            .any(|existing| existing.trim() == b64);
        if !dup_primary && !dup_list {
            input_images_base64.push(b64);
        }
    }
    Ok(())
}

async fn dispatch_image_job_with_warnings(
    state: &AppState,
    mut req: ImageGenRequest,
    eval: Option<&crate::eval::EvalParams>,
) -> Result<(String, Vec<String>), (StatusCode, String)> {
    if req.prompt.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "prompt must not be empty".to_string(),
        ));
    }
    let chars_dir = crate::config::expand_tilde(&state.cfg_snapshot().storage.characters_dir);
    resolve_image_request_characters(&chars_dir, &mut req).await?;
    resolve_ref_artifacts_into_images(
        &state.outputs_dir,
        &req.ref_artifacts,
        req.input_image_base64.as_deref(),
        &mut req.input_images_base64,
    )
    .await?;
    if req.reference_image_count() > crate::characters::MAX_REFERENCE_IMAGES {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "at most {} reference images are supported",
                crate::characters::MAX_REFERENCE_IMAGES
            ),
        ));
    }
    let decision = resolve_route_with_health(
        state,
        RouteModality::Image,
        req.node.as_deref(),
        req.model.as_deref(),
        eval,
    )
    .await
    .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string()))?;
    validate_image_request_for_target(&req, &decision)
        .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string()))?;
    let cfg = state.cfg_snapshot();
    let (resolved_model, resolved_steps) = resolve_image_model_and_steps(&cfg, &decision, &req);
    let warnings = req.collect_guardrail_warnings(&resolved_model, resolved_steps);
    let job_id = match decision.target {
        RouteTarget::Colab(node_id) => state
            .colab
            .spawn_image_job_on_node(Some(&node_id), req)
            .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string()))?,
        RouteTarget::MacLocal => {
            return Err((
                    StatusCode::BAD_REQUEST,
                    "target node 'mac_local' no longer supports local image generation; use 'wsl_cuda' or 'colab' instead"
                        .to_string(),
                ));
        }
        RouteTarget::RemoteSsh(node_id) => {
            state
                .wsl
                .spawn_image_job_on_node(Some(&node_id), req)
                .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string()))?
        }
    };
    Ok((job_id, warnings))
}

pub(crate) async fn dispatch_image_job(
    state: &AppState,
    req: ImageGenRequest,
    eval: Option<&crate::eval::EvalParams>,
) -> Result<String, (StatusCode, String)> {
    let (job_id, _) = dispatch_image_job_with_warnings(state, req, eval).await?;
    Ok(job_id)
}

pub(crate) async fn dispatch_video_job(
    state: &AppState,
    mut req: VideoGenRequest,
    eval: Option<&crate::eval::EvalParams>,
) -> Result<String, (StatusCode, String)> {
    let chars_dir = crate::config::expand_tilde(&state.cfg_snapshot().storage.characters_dir);
    resolve_video_request_characters(&chars_dir, &state.outputs_dir, &mut req).await?;
    let decision = resolve_route_with_health(
        state,
        RouteModality::Video,
        req.node.as_deref(),
        req.model.as_deref(),
        eval,
    )
    .await
    .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string()))?;
    let cfg = state.cfg_snapshot();
    let resolved_model = resolve_video_model_for_target(&cfg, &decision, req.model.as_deref());
    validate_video_request_for_target(&req, &decision, &resolved_model, &cfg.nodes)
        .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string()))?;
    match decision.target {
        RouteTarget::Colab(node_id) => state
            .colab
            .spawn_video_job_on_node(Some(&node_id), req)
            .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string())),
        RouteTarget::MacLocal => state
            .mac_mlx
            .spawn_video_job(
                req.prompt,
                req.model,
                req.width.unwrap_or(1280),
                req.height.unwrap_or(704),
                req.num_frames.unwrap_or(49),
                req.steps.unwrap_or(24),
                req.seed,
            )
            .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string())),
        RouteTarget::RemoteSsh(node_id) => state
            .wsl
            .spawn_video_job_on_node(Some(&node_id), req)
            .map_err(|err| (StatusCode::BAD_REQUEST, err.to_string())),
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
        None,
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

    if export_fmt == AudioExportFormat::Wav && req.stream == Some(true) {
        return match state.voice.synthesize_speech_stream(req.speech).await {
            Ok(stream_resp) => {
                let content_type = stream_resp.content_type;
                let sample_rate_hdr = HeaderValue::from_str(&stream_resp.sample_rate.to_string())
                    .unwrap_or_else(|_| HeaderValue::from_static("24000"));
                let body = axum::body::Body::from_stream(stream_resp.bytes_stream());
                let mut resp = (
                    StatusCode::OK,
                    [
                        (header::CONTENT_TYPE, HeaderValue::from_static(content_type)),
                        (
                            header::CACHE_CONTROL,
                            HeaderValue::from_static("no-store, no-transform"),
                        ),
                        (
                            header::HeaderName::from_static("x-mira-tts-stream"),
                            HeaderValue::from_static("1"),
                        ),
                        (
                            header::HeaderName::from_static("x-mira-sample-rate"),
                            sample_rate_hdr,
                        ),
                    ],
                    body,
                )
                    .into_response();
                cors_headers(&headers, resp.headers_mut());
                resp
            }
            Err(err) => voice_op_error_response(&headers, err),
        };
    }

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

    let job_id = match dispatch_image_job(&state, req, None).await {
        Ok(id) => id,
        Err((status, msg)) => return json_error(&headers, status, msg),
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
    match dispatch_video_job(&state, req, None).await {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err((status, msg)) => json_error(&headers, status, msg),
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

fn voice_op_error_response(headers: &HeaderMap, err: VoiceOpError) -> Response {
    let status = match &err {
        VoiceOpError::BadRequest(_) => StatusCode::BAD_REQUEST,
        VoiceOpError::NotFound(_) => StatusCode::NOT_FOUND,
        VoiceOpError::Conflict(_) => StatusCode::CONFLICT,
        VoiceOpError::Forbidden(_) => StatusCode::FORBIDDEN,
        VoiceOpError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    json_error(headers, status, err.to_string())
}

fn parse_form_bool(raw: &str, default: bool) -> bool {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
}

pub(crate) async fn api_list_voices(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let cfg_snap = state.cfg_snapshot();
    let Ok(voices) = state.voice.list_voices().await else {
        return MiraError::service_unavailable("Could not read the voice directory")
            .with_code("voice_directory_unavailable")
            .into_response_with_cors(&headers);
    };
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "tts_enabled": cfg_snap.voice.tts.enabled,
            "asr_enabled": cfg_snap.voice.asr.enabled,
            "moss_enabled": !cfg_snap.voice.tts.moss_model_dir.trim().is_empty(),
            "voxcpm2_enabled": !cfg_snap.voice.tts.voxcpm2_model_dir.trim().is_empty(),
            "default_model": cfg_snap.voice.tts.default_model,
            "default_temperature": cfg_snap.voice.tts.default_temperature,
            "voices": voices,
            "prompt_cards": voice_prompt_cards(),
        }),
    )
}

pub(crate) async fn api_create_voice(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CreateVoiceRequest>,
) -> Response {
    let voice_mgr = Arc::clone(&state.voice);
    match tokio::task::spawn_blocking(move || voice_mgr.create_voice(req)).await {
        Ok(Ok(voice)) => json_with_cors(
            &headers,
            StatusCode::CREATED,
            serde_json::json!({ "voice": voice }),
        ),
        Ok(Err(err)) => voice_op_error_response(&headers, err),
        Err(err) => json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("voice create task failed: {err}"),
        ),
    }
}

pub(crate) async fn api_update_voice(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(req): Json<UpdateVoiceRequest>,
) -> Response {
    let voice_mgr = Arc::clone(&state.voice);
    match tokio::task::spawn_blocking(move || voice_mgr.update_voice(&id, req)).await {
        Ok(Ok(voice)) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({ "voice": voice }),
        ),
        Ok(Err(err)) => voice_op_error_response(&headers, err),
        Err(err) => json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("voice update task failed: {err}"),
        ),
    }
}

pub(crate) async fn api_delete_voice(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let voice_mgr = Arc::clone(&state.voice);
    let id_for_resp = id.clone();
    match tokio::task::spawn_blocking(move || voice_mgr.delete_voice(&id)).await {
        Ok(Ok(())) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({ "deleted": true, "id": id_for_resp }),
        ),
        Ok(Err(err)) => voice_op_error_response(&headers, err),
        Err(err) => json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("voice delete task failed: {err}"),
        ),
    }
}

pub(crate) async fn api_upsert_voice_style(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut filename = "clip.wav".to_string();
    let mut opts = StyleUploadOptions::default();

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(err) => return json_error(&headers, err.status(), err.body_text()),
        };
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name()
                    && !fname.trim().is_empty()
                {
                    filename = fname.to_string();
                }
                match field.bytes().await {
                    Ok(b) => audio_bytes = Some(b.to_vec()),
                    Err(err) => return json_error(&headers, err.status(), err.body_text()),
                }
            }
            "style_id" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        opts.style_id = Some(t.to_string());
                    }
                }
            }
            "label" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        opts.label = Some(t.to_string());
                    }
                }
            }
            "mood" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        opts.mood = Some(t.to_string());
                    }
                }
            }
            "ref_text" => {
                if let Ok(txt) = field.text().await {
                    opts.ref_text = Some(txt);
                }
            }
            "auto_transcribe" => {
                if let Ok(txt) = field.text().await {
                    opts.auto_transcribe = parse_form_bool(&txt, false);
                }
            }
            "check_asr" => {
                if let Ok(txt) = field.text().await {
                    opts.check_asr = parse_form_bool(&txt, false);
                }
            }
            "trim_silence" => {
                if let Ok(txt) = field.text().await {
                    opts.trim_silence = parse_form_bool(&txt, true);
                }
            }
            "set_default" => {
                if let Ok(txt) = field.text().await {
                    opts.set_default = parse_form_bool(&txt, false);
                }
            }
            "trim_start" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        match t.parse::<f64>() {
                            Ok(v) => opts.trim_start = Some(v),
                            Err(_) => {
                                return json_error(
                                    &headers,
                                    StatusCode::BAD_REQUEST,
                                    format!("invalid trim_start '{t}'"),
                                );
                            }
                        }
                    }
                }
            }
            "trim_end" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        match t.parse::<f64>() {
                            Ok(v) => opts.trim_end = Some(v),
                            Err(_) => {
                                return json_error(
                                    &headers,
                                    StatusCode::BAD_REQUEST,
                                    format!("invalid trim_end '{t}'"),
                                );
                            }
                        }
                    }
                }
            }
            "temperature" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        match t.parse::<f32>() {
                            Ok(v) => opts.temperature = Some(v),
                            Err(_) => {
                                return json_error(
                                    &headers,
                                    StatusCode::BAD_REQUEST,
                                    format!("invalid temperature '{t}'"),
                                );
                            }
                        }
                    }
                }
            }
            "top_p" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        match t.parse::<f32>() {
                            Ok(v) => opts.top_p = Some(v),
                            Err(_) => {
                                return json_error(
                                    &headers,
                                    StatusCode::BAD_REQUEST,
                                    format!("invalid top_p '{t}'"),
                                );
                            }
                        }
                    }
                }
            }
            "top_k" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        match t.parse::<u32>() {
                            Ok(v) => opts.top_k = Some(v),
                            Err(_) => {
                                return json_error(
                                    &headers,
                                    StatusCode::BAD_REQUEST,
                                    format!("invalid top_k '{t}'"),
                                );
                            }
                        }
                    }
                }
            }
            "repetition_penalty" => {
                if let Ok(txt) = field.text().await {
                    let t = txt.trim();
                    if !t.is_empty() {
                        match t.parse::<f32>() {
                            Ok(v) => opts.repetition_penalty = Some(v),
                            Err(_) => {
                                return json_error(
                                    &headers,
                                    StatusCode::BAD_REQUEST,
                                    format!("invalid repetition_penalty '{t}'"),
                                );
                            }
                        }
                    }
                }
            }
            _ => {}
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
        .upsert_voice_style(&id, &bytes, &filename, opts)
        .await
    {
        Ok(res) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(res).unwrap_or_default(),
        ),
        Err(err) => voice_op_error_response(&headers, err),
    }
}

pub(crate) async fn api_delete_voice_style(
    State(state): State<Arc<AppState>>,
    Path((id, style_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let voice_mgr = Arc::clone(&state.voice);
    let sid_resp = style_id.clone();
    match tokio::task::spawn_blocking(move || voice_mgr.delete_voice_style(&id, &style_id)).await {
        Ok(Ok(voice)) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "voice": voice,
                "deleted_style": sid_resp,
            }),
        ),
        Ok(Err(err)) => voice_op_error_response(&headers, err),
        Err(err) => json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("voice style delete task failed: {err}"),
        ),
    }
}

pub(crate) async fn api_serve_voice_style_audio(
    State(state): State<Arc<AppState>>,
    Path((id, style_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let voice_mgr = Arc::clone(&state.voice);
    let resolved = match tokio::task::spawn_blocking(move || {
        voice_mgr.resolve_style_audio_path(&id, &style_id)
    })
    .await
    {
        Ok(Ok(path)) => path,
        Ok(Err(err)) => return voice_op_error_response(&headers, err),
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to resolve style audio path: {err}"),
            );
        }
    };

    let mut resp = serve_file_streaming(
        &resolved,
        Some(HeaderValue::from_static("audio/wav")),
        None,
        &headers,
    )
    .await;
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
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

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(err) => return json_error(&headers, err.status(), err.body_text()),
        };
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name() {
                    filename = fname.to_string();
                }
                match field.bytes().await {
                    Ok(b) => audio_bytes = Some(b.to_vec()),
                    Err(err) => return json_error(&headers, err.status(), err.body_text()),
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
    let limit = q.limit.unwrap_or(50).clamp(1, 500);
    let modality_filter = q
        .modality
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let ledger_jobs = state
        .ledger
        .list_jobs_async(limit, modality_filter.clone())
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
    let active_jobs: Vec<_> = state
        .jobs
        .list_summaries()
        .into_iter()
        .filter(|j| crate::jobs::is_active_status(&j.status))
        .filter(|j| {
            modality_filter
                .as_deref()
                .is_none_or(|m| j.modality.eq_ignore_ascii_case(m))
        })
        .take(limit)
        .collect();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "active": active_jobs,
            "history": resolved_history,
        }),
    )
}

fn job_history_unavailable(headers: &HeaderMap) -> Response {
    MiraError::service_unavailable("Could not load job details from task history")
        .with_code("ledger_unavailable")
        .into_response_with_cors(headers)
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
    let Ok(record) = state.ledger.get_job_async(id.clone()).await else {
        return job_history_unavailable(&headers);
    };
    if let Some(rec) = record {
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
                if let Some(ref rm) = rec.request_mode {
                    map.insert(
                        "request_mode".to_string(),
                        serde_json::Value::String(rm.clone()),
                    );
                }
                if let Some(ql) = rec.queue_load_ms {
                    map.insert("queue_load_ms".to_string(), serde_json::json!(ql));
                }
                if let Some(fv) = rec.first_visible_ms {
                    map.insert("first_visible_ms".to_string(), serde_json::json!(fv));
                }
                if let Some(oc) = rec.output_chars {
                    map.insert("output_chars".to_string(), serde_json::json!(oc));
                }
            }
            obj
        })
        .await;
        return match payload {
            Ok(body) => json_with_cors(&headers, StatusCode::OK, body),
            Err(_) => job_history_unavailable(&headers),
        };
    }
    MiraError::not_found(format!("job '{id}' not found"))
        .with_code("job_not_found")
        .into_response_with_cors(&headers)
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
        crate::jobs::CancelOutcome::Finalizing => json_error(
            &headers,
            StatusCode::CONFLICT,
            "The download is finalizing and can no longer be cancelled.",
        ),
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
    invalidate_gallery_meta_cache(&id);
    spawn_pregenerate_thumbnail_from_url(
        state.outputs_dir.clone(),
        id.clone(),
        primary_url.as_deref(),
    );
    info!(job_id = %id, artifact = ?primary_url, "recovered remote job artifact via fetch retry");

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "id": id,
            "job_id": id,
            "modality": rec.modality,
            "node": rec.node,
            "model": rec.model,
            "created_at": rec.created_at,
            "finished_at": rec.finished_at,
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
    invalidate_gallery_meta_cache(&id);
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

pub(crate) fn normalize_gallery_modality(raw: Option<&str>) -> Option<String> {
    let trimmed = raw.map(str::trim).filter(|s| !s.is_empty())?;
    if trimmed.eq_ignore_ascii_case("all") {
        None
    } else {
        Some(trimmed.to_ascii_lowercase())
    }
}

pub(crate) fn build_gallery_page(
    outputs_dir: &std::path::Path,
    jobs: Vec<crate::ledger::JobRecord>,
    offset: usize,
    limit: usize,
    search_q: Option<&str>,
    compact: bool,
) -> (Vec<serde_json::Value>, usize, bool, usize) {
    let q_lower = search_q
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());

    let mut matched = Vec::new();
    for job in jobs {
        if job.status != "succeeded" {
            continue;
        }
        let cached = cached_gallery_meta(outputs_dir, &job);
        let Some(ref fname) = cached.primary_file else {
            continue;
        };
        if let Some(ref needle) = q_lower {
            let prompt_str = cached
                .metadata
                .get("prompt")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let matches_query = prompt_str.to_ascii_lowercase().contains(needle)
                || job.model.to_ascii_lowercase().contains(needle)
                || job.id.to_ascii_lowercase().contains(needle);
            if !matches_query {
                continue;
            }
        }
        matched.push((job, fname.clone(), cached));
    }

    let total = matched.len();
    let mut items = Vec::with_capacity(limit.min(total.saturating_sub(offset)));
    for (job, fname, cached) in matched.into_iter().skip(offset).take(limit) {
        let meta = cached.metadata;
        let ref_image_url = if cached.has_ref {
            Some(format!("/api/artifacts/{}/ref.png", job.id))
        } else {
            None
        };
        let media_url = format!("/api/artifacts/{}/{}", job.id, fname);
        let thumb_url = if is_thumbnailable_media_filename(&fname) {
            Some(format!("{media_url}?thumb=1"))
        } else {
            None
        };

        let mut item = serde_json::json!({
            "job_id": job.id,
            "modality": job.modality,
            "node": job.node,
            "model": job.model,
            "created_at": job.created_at,
            "duration_ms": job.duration_ms,
            "peak_vram_mb": job.peak_vram_mb,
            "avg_power_w": job.avg_power_w,
            "media_url": media_url,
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
            "lora_scale": meta.get("lora_scale"),
            "loras": meta.get("loras"),
            "compare_group": meta.get("compare_group"),
            "has_input_image": meta.get("has_input_image").and_then(|v| v.as_bool()).unwrap_or(false),
            "strength": meta.get("strength"),
            "gen_sec": meta.get("gen_sec"),
            "load_sec": meta.get("load_sec"),
            "warm_hit": meta.get("warm_hit"),
        });
        let metadata = if compact {
            // These fields are consumed by the Studio details and remix controls.
            serde_json::Value::Object(
                ["quant", "lyrics", "instrumental"]
                    .into_iter()
                    .filter_map(|key| meta.get(key).map(|value| (key.to_owned(), value.clone())))
                    .collect(),
            )
        } else {
            meta
        };
        let fields = item.as_object_mut().expect("gallery item object");
        fields.insert("metadata".to_string(), metadata);
        if let Some(tu) = thumb_url {
            fields.insert("thumb_url".to_string(), serde_json::Value::String(tu));
        }
        items.push(item);
    }

    let next_offset = offset.saturating_add(items.len());
    let has_more = next_offset < total;
    (items, total, has_more, next_offset)
}

pub(crate) async fn api_list_loras(
    State(state): State<Arc<AppState>>,
    Query(q): Query<LorasQuery>,
    headers: HeaderMap,
) -> Response {
    let target_node = q.node.as_deref().map(str::trim).filter(|s| !s.is_empty());

    // Local Mac and Colab do not currently expose a ComfyUI disk LoRA directory.
    if let Some(n) = target_node
        && (n.eq_ignore_ascii_case("mac_local") || n.eq_ignore_ascii_case("colab"))
    {
        return json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "node": n,
                "loras_dir": "",
                "loras": [],
                "cached": true,
                "offline": false,
                "supported": false,
            }),
        );
    }

    match state.wsl.list_loras_for_node(target_node, q.refresh).await {
        Ok(mut report) => {
            let total_installed = report.loras.len();
            if let Some(model_hint) = q.model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                for item in &mut report.loras {
                    item.matched = Some(crate::wsl::matches_model_scope(&item.scope, model_hint));
                }
                if q.matched_only {
                    report.loras.retain(|item| item.matched == Some(true));
                }
                report.loras.sort_by(|a, b| {
                    let am = a.matched.unwrap_or(false);
                    let bm = b.matched.unwrap_or(false);
                    bm.cmp(&am)
                        .then_with(|| {
                            a.scope
                                .to_ascii_lowercase()
                                .cmp(&b.scope.to_ascii_lowercase())
                        })
                        .then_with(|| {
                            a.title
                                .to_ascii_lowercase()
                                .cmp(&b.title.to_ascii_lowercase())
                        })
                });
            }
            let mut val = serde_json::to_value(&report).unwrap_or_else(|_| serde_json::json!({}));
            if let Some(obj) = val.as_object_mut() {
                obj.insert("supported".to_string(), serde_json::json!(true));
                obj.insert(
                    "total_installed".to_string(),
                    serde_json::json!(total_installed),
                );
                if q.matched_only {
                    obj.insert("matched_only".to_string(), serde_json::json!(true));
                }
            }
            json_with_cors(&headers, StatusCode::OK, val)
        }
        Err(err) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "node": target_node.unwrap_or("wsl_cuda"),
                "loras_dir": "",
                "loras": [],
                "cached": false,
                "offline": true,
                "supported": false,
                "error": err.to_string(),
            }),
        ),
    }
}

pub(crate) async fn api_gallery(
    State(state): State<Arc<AppState>>,
    Query(q): Query<GalleryQuery>,
    headers: HeaderMap,
) -> Response {
    let limit = q.limit.unwrap_or(24).clamp(1, 100);
    let offset = q.offset.unwrap_or(0);
    let modality_filter = normalize_gallery_modality(q.modality.as_deref());
    let Ok(jobs) = state
        .ledger
        .list_jobs_filtered_async(500, modality_filter, Some("succeeded".to_string()))
        .await
    else {
        return MiraError::service_unavailable("Could not load the gallery from task history")
            .with_code("ledger_unavailable")
            .into_response_with_cors(&headers);
    };

    let outputs_dir = state.outputs_dir.clone();
    let compact = q.compact;
    let search_q = q.q.clone();
    let (items, total, has_more, next_offset) = tokio::task::spawn_blocking(move || {
        build_gallery_page(
            &outputs_dir,
            jobs,
            offset,
            limit,
            search_q.as_deref(),
            compact,
        )
    })
    .await
    .unwrap_or_else(|_| (Vec::new(), 0, false, offset));

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "items": items,
            "total": total,
            "has_more": has_more,
            "next_offset": next_offset,
        }),
    )
}

fn terminal_event_from_active_job(job: &crate::jobs::ActiveJob) -> crate::jobs::JobEvent {
    let kind = if job.status == "succeeded" {
        "done"
    } else {
        "error"
    };
    let mut data = serde_json::json!({
        "status": job.status,
        "artifacts": job.artifacts,
    });
    if let Some(ref cs) = job.cleanup_state {
        data["cleanup_state"] = serde_json::json!(cs);
    }
    if let Some(ref ds) = job.delivery_state {
        data["delivery_state"] = serde_json::json!(ds);
    }
    if let Some(fr) = job.fetch_retryable {
        data["fetch_retryable"] = serde_json::json!(fr);
    }
    crate::jobs::JobEvent {
        job_id: job.id.clone(),
        ts: job
            .finished_at
            .clone()
            .unwrap_or_else(|| Utc::now().to_rfc3339()),
        kind: kind.to_string(),
        message: job.error.clone().unwrap_or_else(|| job.status.clone()),
        data: Some(data),
    }
}

fn job_event_to_sse(ev: crate::jobs::JobEvent) -> Event {
    let payload = serde_json::to_string(&ev).unwrap_or_default();
    Event::default().event(ev.kind).data(payload)
}

enum JobSseState {
    EmitOnceThen {
        initial: Option<crate::jobs::JobEvent>,
        live: Option<BroadcastStream<crate::jobs::JobEvent>>,
        state: Arc<AppState>,
        job_id: String,
    },
    Live {
        live: BroadcastStream<crate::jobs::JobEvent>,
        state: Arc<AppState>,
        job_id: String,
    },
    Closed,
}

pub(crate) async fn api_job_events(
    State(state): State<Arc<AppState>>,
    Extension(stop): Extension<CancellationToken>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    // Subscribe FIRST before reading current state so a job finishing concurrently
    // between snapshot inspection and subscription can never lose its terminal event.
    let mut rx_opt = state.jobs.subscribe(&id);
    let mut job_opt = state.jobs.get(&id);
    if rx_opt.is_none() && job_opt.is_some() {
        rx_opt = state.jobs.subscribe(&id);
        job_opt = state.jobs.get(&id);
    }

    if let Some(job) = job_opt {
        if crate::jobs::is_terminal_status(&job.status) {
            let terminal_ev = terminal_event_from_active_job(&job);
            let stream = futures_util::stream::once(async move {
                Ok::<Event, Infallible>(job_event_to_sse(terminal_ev))
            });
            return Sse::new(stream).into_response();
        }
        if let Some(rx) = rx_opt {
            let snapshot_ev = crate::jobs::JobEvent {
                job_id: job.id.clone(),
                ts: Utc::now().to_rfc3339(),
                kind: "status".to_string(),
                message: job.step_info.clone().unwrap_or_else(|| job.status.clone()),
                data: Some(crate::jobs::JobRegistry::status_event_payload(&job)),
            };
            let stream = futures_util::stream::unfold(
                JobSseState::EmitOnceThen {
                    initial: Some(snapshot_ev),
                    live: Some(BroadcastStream::new(rx)),
                    state: Arc::clone(&state),
                    job_id: id,
                },
                |st| async move {
                    match st {
                        JobSseState::EmitOnceThen {
                            initial: Some(ev),
                            live,
                            state,
                            job_id,
                        } => {
                            let sse = job_event_to_sse(ev);
                            let next = match live {
                                Some(stream) => JobSseState::Live {
                                    live: stream,
                                    state,
                                    job_id,
                                },
                                None => JobSseState::Closed,
                            };
                            Some((Ok::<Event, Infallible>(sse), next))
                        }
                        JobSseState::EmitOnceThen { initial: None, .. } | JobSseState::Closed => {
                            None
                        }
                        JobSseState::Live {
                            mut live,
                            state,
                            job_id,
                        } => loop {
                            match live.next().await {
                                Some(Ok(ev)) => {
                                    let is_terminal = ev.kind == "done" || ev.kind == "error";
                                    let sse = job_event_to_sse(ev);
                                    let next = if is_terminal {
                                        JobSseState::Closed
                                    } else {
                                        JobSseState::Live {
                                            live,
                                            state,
                                            job_id,
                                        }
                                    };
                                    return Some((Ok::<Event, Infallible>(sse), next));
                                }
                                Some(Err(_lagged)) => {
                                    // If subscriber lagged past the terminal event, synthesize it now and close.
                                    if let Some(cur) = state.jobs.get(&job_id)
                                        && crate::jobs::is_terminal_status(&cur.status)
                                    {
                                        let sse =
                                            job_event_to_sse(terminal_event_from_active_job(&cur));
                                        return Some((
                                            Ok::<Event, Infallible>(sse),
                                            JobSseState::Closed,
                                        ));
                                    }
                                    continue;
                                }
                                None => {
                                    // Broadcast channel closed (e.g., job removed); emit terminal frame if available.
                                    if let Some(cur) = state.jobs.get(&job_id)
                                        && crate::jobs::is_terminal_status(&cur.status)
                                    {
                                        let sse =
                                            job_event_to_sse(terminal_event_from_active_job(&cur));
                                        return Some((
                                            Ok::<Event, Infallible>(sse),
                                            JobSseState::Closed,
                                        ));
                                    }
                                    return None;
                                }
                            }
                        },
                    }
                },
            );
            return Sse::new(stream.take_until(stop.cancelled_owned()))
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
                .into_response();
        }
    }

    // Evicted from in-memory JobRegistry or post-restart: fall back to SQLite ledger.
    let Ok(record) = state.ledger.get_job_async(id.clone()).await else {
        return job_history_unavailable(&headers);
    };
    if let Some(rec) = record {
        let outputs_dir = state.outputs_dir.clone();
        let rec_for_art = rec.clone();
        let artifacts = tokio::task::spawn_blocking(move || {
            let resolved = resolve_job_artifact_readonly(&outputs_dir, &rec_for_art);
            let dir = outputs_dir.join(&rec_for_art.id);
            if !rec_for_art.id.contains("..")
                && !rec_for_art.id.contains('/')
                && !rec_for_art.id.contains('\\')
                && dir.is_dir()
            {
                let (mut collected, primary) =
                    collect_job_artifacts(&rec_for_art.id, &rec_for_art.modality, &dir);
                if primary.is_none()
                    && let Some(ref ap) = resolved.artifact_path
                    && ap.starts_with("/api/artifacts/")
                    && !resolved.artifact_missing
                    && !collected.contains(ap)
                {
                    collected.insert(0, ap.clone());
                }
                collected
            } else if let Some(ap) = resolved.artifact_path
                && ap.starts_with("/api/artifacts/")
                && !resolved.artifact_missing
            {
                vec![ap]
            } else {
                Vec::new()
            }
        })
        .await
        .unwrap_or_default();

        let kind = if rec.status == "succeeded" {
            "done"
        } else {
            "error"
        };
        let mut data = serde_json::json!({
            "status": rec.status,
            "artifacts": artifacts,
        });
        if let Some(ref ds) = rec.delivery_state {
            data["delivery_state"] = serde_json::json!(ds);
        }
        if rec.is_fetch_retryable() {
            data["fetch_retryable"] = serde_json::json!(true);
        }
        let terminal_ev = crate::jobs::JobEvent {
            job_id: rec.id,
            ts: rec.finished_at.unwrap_or(rec.created_at),
            kind: kind.to_string(),
            message: rec.error.unwrap_or(rec.status),
            data: Some(data),
        };
        let stream = futures_util::stream::once(async move {
            Ok::<Event, Infallible>(job_event_to_sse(terminal_ev))
        });
        return Sse::new(stream).into_response();
    }

    MiraError::not_found(format!("job '{id}' not found"))
        .with_code("job_not_found")
        .into_response_with_cors(&headers)
}

pub(crate) async fn api_list_workflows(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    match state.ledger.list_workflows_async(50).await {
        Ok(workflows) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({ "workflows": workflows }),
        ),
        Err(err) => json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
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
    match dispatch_image_job_with_warnings(&state, req, None).await {
        Ok((job_id, warnings)) => {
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
        Err((status, msg)) => json_error(&headers, status, msg),
    }
}

pub(crate) async fn api_generate_video(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VideoGenRequest>,
) -> Response {
    match dispatch_video_job(&state, req, None).await {
        Ok(job_id) => json_with_cors(
            &headers,
            StatusCode::ACCEPTED,
            serde_json::json!({
                "job_id": job_id,
                "status": "running",
                "events_url": format!("/api/jobs/{job_id}/events"),
            }),
        ),
        Err((status, msg)) => json_error(&headers, status, msg),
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

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn make_succeeded_job(
        id: &str,
        modality: &str,
        model: &str,
        artifact_file: &str,
    ) -> crate::ledger::JobRecord {
        crate::ledger::JobRecord {
            id: id.to_string(),
            modality: modality.to_string(),
            node: "wsl_cuda".to_string(),
            model: model.to_string(),
            status: "succeeded".to_string(),
            created_at: "2026-04-01T00:00:00Z".to_string(),
            finished_at: Some("2026-04-01T00:00:04Z".to_string()),
            duration_ms: Some(4000),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: None,
            estimated_cu: None,
            artifact_path: Some(format!("/api/artifacts/{id}/{artifact_file}")),
            summary: None,
            error: None,
            delivery_state: None,
            remote_handle: None,
            request_mode: None,
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        }
    }

    #[test]
    fn gallery_pagination_offset_search_modality_all_and_cache_invalidation() {
        assert_eq!(normalize_gallery_modality(None), None);
        assert_eq!(normalize_gallery_modality(Some("")), None);
        assert_eq!(normalize_gallery_modality(Some("all")), None);
        assert_eq!(normalize_gallery_modality(Some("ALL")), None);
        assert_eq!(
            normalize_gallery_modality(Some("Image")),
            Some("image".to_string())
        );

        let root = std::env::temp_dir().join(format!("mira-gal-page-{}", Uuid::new_v4()));
        let prefix = &Uuid::new_v4().to_string()[..8];
        let j1 = format!("img-{prefix}-1");
        let j2 = format!("vid-{prefix}-2");
        let j3 = format!("img-{prefix}-3");
        let j4 = format!("mus-{prefix}-4");

        for (id, fname, bytes, prompt) in [
            (
                &j1,
                "output.png",
                b"\x89PNG\r\n\x1a\npng-data".as_slice(),
                "Cyberpunk Neon Alley",
            ),
            (
                &j2,
                "output.mp4",
                b"\x00\x00\x00\x18ftypmp42".as_slice(),
                "Ocean Waves Sunset",
            ),
            (
                &j3,
                "output.png",
                b"\x89PNG\r\n\x1a\npng-data-3".as_slice(),
                "Neon Rain Cat",
            ),
            (
                &j4,
                "music.wav",
                b"RIFF\x24\x00\x00\x00WAVEfmt ".as_slice(),
                "Lofi Jazz Rain",
            ),
        ] {
            let dir = root.join(id);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(fname), bytes).unwrap();
            std::fs::write(
                dir.join("metadata.json"),
                serde_json::json!({ "prompt": prompt }).to_string(),
            )
            .unwrap();
        }

        let jobs = vec![
            make_succeeded_job(&j1, "image", "Tongyi-MAI/Z-Image-Turbo", "output.png"),
            make_succeeded_job(&j2, "video", "wsl/minimax-h3-video", "output.mp4"),
            make_succeeded_job(&j3, "image", "wsl/minimax-h3-image", "output.png"),
            make_succeeded_job(
                &j4,
                "music",
                "mlx-community/MiniMax-Music3-8bit",
                "music.wav",
            ),
        ];

        // Page 1: limit=2, offset=0 across all 4 items
        let (p1, total1, has_more1, next1) =
            build_gallery_page(&root, jobs.clone(), 0, 2, None, true);
        assert_eq!(total1, 4);
        assert_eq!(p1.len(), 2);
        assert!(has_more1);
        assert_eq!(next1, 2);
        assert_eq!(p1[0]["job_id"], j1);
        assert_eq!(p1[1]["job_id"], j2);

        // Page 2: limit=2, offset=2
        let (p2, total2, has_more2, next2) =
            build_gallery_page(&root, jobs.clone(), 2, 2, None, true);
        assert_eq!(total2, 4);
        assert_eq!(p2.len(), 2);
        assert!(!has_more2);
        assert_eq!(next2, 4);
        assert_eq!(p2[0]["job_id"], j3);
        assert_eq!(p2[1]["job_id"], j4);

        // Search by prompt substring (case-insensitive)
        let (q_prompt, q_total, q_more, q_next) =
            build_gallery_page(&root, jobs.clone(), 0, 10, Some("nEoN"), true);
        assert_eq!(q_total, 2);
        assert!(!q_more);
        assert_eq!(q_next, 2);
        assert_eq!(q_prompt[0]["job_id"], j1);
        assert_eq!(q_prompt[1]["job_id"], j3);

        // Search by model substring
        let (q_model, m_total, _, _) =
            build_gallery_page(&root, jobs.clone(), 0, 10, Some("music3"), true);
        assert_eq!(m_total, 1);
        assert_eq!(q_model[0]["job_id"], j4);

        // Search by job_id substring
        let (q_id, id_total, _, _) =
            build_gallery_page(&root, jobs.clone(), 0, 10, Some(&j2), true);
        assert_eq!(id_total, 1);
        assert_eq!(q_id[0]["job_id"], j2);

        // Update metadata.json on disk & verify invalidation reflects updated prompt
        std::fs::write(
            root.join(&j1).join("metadata.json"),
            r#"{"prompt":"Starlit Desert"}"#,
        )
        .unwrap();
        let (cached_hit, _, _, _) =
            build_gallery_page(&root, jobs.clone(), 0, 10, Some("starlit"), true);
        assert_eq!(
            cached_hit.len(),
            0,
            "cached entry should still hold old prompt before invalidation"
        );

        invalidate_gallery_meta_cache(&j1);
        let (after_inv, _, _, _) = build_gallery_page(&root, jobs, 0, 10, Some("starlit"), true);
        assert_eq!(after_inv.len(), 1);
        assert_eq!(after_inv[0]["job_id"], j1);

        invalidate_gallery_meta_cache(&j1);
        invalidate_gallery_meta_cache(&j2);
        invalidate_gallery_meta_cache(&j3);
        invalidate_gallery_meta_cache(&j4);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn http_character_resolution_supports_multi_char_and_blocks_path_traversal() {
        let root = std::env::temp_dir().join(format!("mira-http-char-{}", Uuid::new_v4()));
        let chars_dir = root.join("characters");
        let outputs_dir = root.join("outputs");
        let assets = root.join("assets");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::create_dir_all(&outputs_dir).unwrap();

        let make_png = |w: u32, h: u32| {
            let mut b = Vec::with_capacity(32);
            b.extend_from_slice(b"\x89PNG\r\n\x1a\n");
            b.extend_from_slice(&13u32.to_be_bytes());
            b.extend_from_slice(b"IHDR");
            b.extend_from_slice(&w.to_be_bytes());
            b.extend_from_slice(&h.to_be_bytes());
            b.extend_from_slice(&[8, 2, 0, 0, 0]);
            b
        };
        let f1 = assets.join("a.png");
        let f2 = assets.join("b.png");
        std::fs::write(&f1, make_png(1024, 1024)).unwrap();
        std::fs::write(&f2, make_png(1024, 1280)).unwrap();

        crate::characters::save_character(
            &chars_dir,
            "alice",
            crate::characters::SaveCharacterParams {
                name: Some("Alice"),
                face_source: Some(&f1),
                add_constraints: &["168 cm slim build".to_string()],
                negative: Some("blurry face"),
                ..Default::default()
            },
        )
        .unwrap();
        crate::characters::save_character(
            &chars_dir,
            "bob",
            crate::characters::SaveCharacterParams {
                name: Some("Bob"),
                face_source: Some(&f2),
                add_constraints: &["180 cm lean build".to_string()],
                negative: Some("extra hands"),
                ..Default::default()
            },
        )
        .unwrap();

        // Multi-character HTTP image request merges character + characters cleanly
        let mut req: ImageGenRequest = serde_json::from_value(serde_json::json!({
            "prompt": "two friends talking in sunlight",
            "character": "alice",
            "characters": ["bob", "alice"]
        }))
        .unwrap();
        resolve_image_request_characters(&chars_dir, &mut req)
            .await
            .unwrap();
        assert!(req.character.is_none());
        assert!(req.characters.is_empty());
        assert_eq!(req.input_images_base64.len(), 2);
        assert_eq!(
            req.input_image_base64.as_deref(),
            Some(req.input_images_base64[0].as_str())
        );
        assert_eq!(
            req.negative_prompt.as_deref(),
            Some("blurry face, extra hands")
        );
        assert!(req.prompt.contains("<Picture 1> (first reference image)"));
        assert!(req.prompt.contains("<Picture 2> (second reference image)"));
        assert!(req.prompt.contains("180 cm lean build"));

        // Path traversal / filesystem path rejected on HTTP boundary with 400
        let mut bad_req: ImageGenRequest = serde_json::from_value(serde_json::json!({
            "prompt": "attack",
            "characters": ["../secret"]
        }))
        .unwrap();
        let (status, _) = resolve_image_request_characters(&chars_dir, &mut bad_req)
            .await
            .unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let mut abs_req: VideoGenRequest = serde_json::from_value(serde_json::json!({
            "prompt": "attack",
            "character": "/tmp/alice"
        }))
        .unwrap();
        let (status_v, _) =
            resolve_video_request_characters(&chars_dir, &outputs_dir, &mut abs_req)
                .await
                .unwrap_err();
        assert_eq!(status_v, StatusCode::BAD_REQUEST);

        // Multi-character HTTP video request works too
        let mut vid_req: VideoGenRequest = serde_json::from_value(serde_json::json!({
            "prompt": "walking along the beach",
            "characters": ["alice", "bob"]
        }))
        .unwrap();
        resolve_video_request_characters(&chars_dir, &outputs_dir, &mut vid_req)
            .await
            .unwrap();
        assert_eq!(vid_req.input_images_base64.len(), 2);
        assert!(vid_req.prompt.contains("Multi-character reference mapping"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
