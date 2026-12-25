use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use chrono::Utc;
use serde::Deserialize;
use tracing::info;

use crate::colab::ColabWakeOptions;
use crate::config::NodeConfig;
use crate::nodes::{
    self, KIND_COLAB_GATE, KIND_LOCAL_MAC, KIND_OPENAI_PROVIDER, KIND_REMOTE_SSH, MAC_LOCAL_ID,
    NodeProbeRequest, NodeUpsertRequest,
};
use crate::secrets::validate_secret_value;
use crate::telemetry::WslGpuTelemetry;

use super::AppState;
use super::auth::{json_error, json_with_cors};

#[derive(Deserialize)]
pub(crate) struct CacheQuery {
    prune: Option<bool>,
}

pub(crate) fn same_url_origin(a: &str, b: &str) -> bool {
    let (Ok(ua), Ok(ub)) = (reqwest::Url::parse(a.trim()), reqwest::Url::parse(b.trim())) else {
        return false;
    };
    let (Some(ha), Some(hb)) = (ua.host_str(), ub.host_str()) else {
        return false;
    };
    ua.scheme().eq_ignore_ascii_case(ub.scheme())
        && ha.eq_ignore_ascii_case(hb)
        && ua.port_or_known_default() == ub.port_or_known_default()
}

// --- Compute Nodes CRUD & Probe Endpoints (/api/nodes*) ---

pub(crate) async fn api_list_nodes(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let cfg_snap = state.cfg_snapshot();
    let secrets = state.secrets();
    let cloud_store = state.cloud_providers();
    let views = nodes::build_node_views_with_cloud(
        &cfg_snap,
        &state.arbiter,
        &state.telemetry,
        Some(&secrets),
        Some(&cloud_store),
    );
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "nodes": views,
            "presets": nodes::cloud_provider_presets(),
        }),
    )
}

pub(crate) async fn api_list_cloud_presets(headers: HeaderMap) -> Response {
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "presets": nodes::cloud_provider_presets(),
        }),
    )
}

pub(crate) async fn api_create_node(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<NodeUpsertRequest>,
) -> Response {
    upsert_node_inner(state, headers, None, req).await
}

pub(crate) async fn api_update_node(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(req): Json<NodeUpsertRequest>,
) -> Response {
    upsert_node_inner(state, headers, Some(id), req).await
}

async fn upsert_node_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    path_id: Option<String>,
    req: NodeUpsertRequest,
) -> Response {
    let preset_raw = req.preset.clone();
    let api_key_raw = req.api_key.clone();
    let clear_api_key = req.clear_api_key;
    let models_raw = req.models.clone();
    let discovered_raw = req.discovered_models.clone();

    let validated_secret = match api_key_raw
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw_key) => match validate_secret_value(raw_key) {
            Ok(clean) => Some(clean),
            Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
        },
        None => None,
    };

    let _persist_guard = state.config_write_lock.lock().await;
    let mut next_cfg = state.cfg_snapshot();
    let lookup_id = path_id
        .as_deref()
        .or(req.id.as_deref())
        .map(|s| s.trim().to_ascii_lowercase());
    let existing = lookup_id.as_deref().and_then(|k| next_cfg.nodes.get(k));

    let (id, node) = match nodes::normalize_upsert(path_id.as_deref(), req, existing) {
        Ok(pair) => pair,
        Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    };

    let is_cloud = node.kind == KIND_OPENAI_PROVIDER;
    let prev_node = next_cfg.nodes.get(&id);
    let existing_is_same_origin_cloud = prev_node.is_some_and(|prev| {
        nodes::canonical_node_kind(&prev.kind) == Some(KIND_OPENAI_PROVIDER)
            && match (prev.base_url.as_deref(), node.base_url.as_deref()) {
                (Some(old_url), Some(new_url)) => same_url_origin(old_url, new_url),
                _ => false,
            }
    });
    if is_cloud
        && validated_secret.is_none()
        && !clear_api_key
        && state.secrets().status(&id).0
        && !existing_is_same_origin_cloud
    {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "saved API key cannot be reused for a new or changed origin; please re-enter api_key or set clear_api_key: true",
        );
    }
    let norm_manual = match models_raw {
        Some(list) if is_cloud => {
            match nodes::normalize_provider_model_list(&id, node.base_url.as_deref(), list) {
                Ok(v) => Some(v),
                Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
            }
        }
        _ => None,
    };
    let norm_discovered = match discovered_raw {
        Some(list) if is_cloud => {
            match nodes::normalize_provider_model_list(&id, node.base_url.as_deref(), list) {
                Ok(v) => Some(v),
                Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
            }
        }
        _ => None,
    };

    next_cfg.nodes.insert(id.clone(), node.clone());
    let persist_cfg = next_cfg.clone();
    let cfg_path = state.config_path.clone();
    match tokio::task::spawn_blocking(move || persist_cfg.persist_nodes(&cfg_path)).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to persist mira.toml: {err}"),
            );
        }
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("config persistence task failed: {err}"),
            );
        }
    }

    let secrets = state.secrets();
    let cloud_store = state.cloud_providers();
    if is_cloud {
        if clear_api_key {
            if let Err(err) = secrets.remove(&id) {
                return json_error(
                    &headers,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to clear secret from secrets.json: {err}"),
                );
            }
        } else if let Some(ref secret) = validated_secret
            && let Err(err) = secrets.set(&id, secret)
        {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to persist secret to secrets.json: {err}"),
            );
        }

        let canonical_preset = preset_raw
            .as_deref()
            .and_then(nodes::lookup_cloud_preset)
            .map(|p| p.id.to_string())
            .or_else(|| cloud_store.get(&id).and_then(|m| m.preset))
            .or_else(|| Some(nodes::infer_cloud_preset(&id, node.base_url.as_deref()).to_string()));
        if let Err(err) = cloud_store.upsert(&id, canonical_preset, norm_discovered, norm_manual) {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to persist cloud provider catalog: {err}"),
            );
        }
    } else {
        // Switching a cloud node to a non-cloud kind (or overwriting an orphaned secret ID)
        // immediately purges any stored cloud secret and model catalog for `id`.
        let _ = secrets.remove(&id);
        let _ = cloud_store.remove(&id);
    }

    let wsl_enabled = nodes::has_enabled_remote_ssh(&next_cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&next_cfg);
    *state.config.write().unwrap() = next_cfg.clone();
    drop(_persist_guard);

    // Best-effort upstream /models discovery on initial cloud provider setup when no models are cached yet.
    if is_cloud
        && node.enabled
        && cloud_store.effective_models(&id).is_empty()
        && let Some(ref base_url) = node.base_url
    {
        let stored_key = secrets.get(&id);
        if let Ok(fetched) = nodes::fetch_openai_provider_models(
            base_url,
            stored_key.as_deref(),
            None,
            Duration::from_secs(4),
        )
        .await
            && !fetched.is_empty()
        {
            let _ = cloud_store.update_discovered(&id, fetched);
        }
    }

    state.telemetry.set_wsl_enabled(wsl_enabled);
    state.telemetry.set_colab_enabled(colab_enabled);
    state.telemetry.invalidate_node_health();

    let views = nodes::build_node_views_with_cloud(
        &next_cfg,
        &state.arbiter,
        &state.telemetry,
        Some(&secrets),
        Some(&cloud_store),
    );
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

pub(crate) async fn api_delete_node(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let normalized_id = id.trim().to_ascii_lowercase();
    if normalized_id == MAC_LOCAL_ID {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "cannot delete built-in node 'mac_local'",
        );
    }

    let _persist_guard = state.config_write_lock.lock().await;
    let mut next_cfg = state.cfg_snapshot();
    if next_cfg.nodes.remove(&normalized_id).is_none() && next_cfg.nodes.remove(&id).is_none() {
        return json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("node '{id}' not found"),
        );
    }
    let persist_cfg = next_cfg.clone();
    let cfg_path = state.config_path.clone();
    match tokio::task::spawn_blocking(move || persist_cfg.persist_nodes(&cfg_path)).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to persist mira.toml: {err}"),
            );
        }
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("config persistence task failed: {err}"),
            );
        }
    }

    let secrets = state.secrets();
    let cloud_store = state.cloud_providers();
    let _ = secrets.remove(&normalized_id);
    let _ = secrets.remove(&id);
    let _ = cloud_store.remove(&normalized_id);
    let _ = cloud_store.remove(&id);

    let wsl_enabled = nodes::has_enabled_remote_ssh(&next_cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&next_cfg);
    *state.config.write().unwrap() = next_cfg.clone();
    drop(_persist_guard);

    state.telemetry.set_wsl_enabled(wsl_enabled);
    state.telemetry.set_colab_enabled(colab_enabled);
    state.telemetry.invalidate_node_health();

    let views = nodes::build_node_views_with_cloud(
        &next_cfg,
        &state.arbiter,
        &state.telemetry,
        Some(&secrets),
        Some(&cloud_store),
    );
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

pub(crate) async fn api_probe_draft_node(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<NodeProbeRequest>,
) -> Response {
    let preset_meta = req
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(nodes::lookup_cloud_preset);
    let kind_raw = req
        .kind
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            if preset_meta.is_some() {
                Some(KIND_OPENAI_PROVIDER)
            } else if req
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
            "kind is required (local_mac, remote_ssh, colab_gate, or openai_provider)",
        );
    };
    let resolved_base_url = req
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            preset_meta
                .map(|p| p.base_url.trim())
                .filter(|u| !u.is_empty())
                .map(ToString::to_string)
        });
    let effective_api_key = req
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            let id = req.id.as_deref()?.trim().to_ascii_lowercase();
            let target_url = resolved_base_url.as_deref()?;
            let saved_url = {
                let guard = state.config.read().unwrap();
                let saved = guard.nodes.get(&id)?;
                if nodes::canonical_node_kind(&saved.kind) != Some(KIND_OPENAI_PROVIDER) {
                    return None;
                }
                saved.base_url.clone()?
            };
            if same_url_origin(&saved_url, target_url) {
                state.secrets().get(&id)
            } else {
                None
            }
        });
    let draft = NodeConfig {
        enabled: true,
        kind: kind_raw.to_string(),
        label: req.label,
        ssh_host: req.ssh_host,
        base_url: resolved_base_url,
        uv_bin: req.uv_bin,
        nvidia_smi_bin: req.nvidia_smi_bin,
        ..Default::default()
    };
    match nodes::probe_node_with_auth(
        kind_raw,
        &draft,
        effective_api_key.as_deref(),
        &state.arbiter,
        state.colab.http_client(),
    )
    .await
    {
        Ok((result, _)) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(result).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

pub(crate) async fn api_probe_saved_node(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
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

    let canonical = nodes::canonical_node_kind(&kind);
    let is_remote_ssh = canonical == Some(KIND_REMOTE_SSH);
    let is_cloud = canonical == Some(KIND_OPENAI_PROVIDER);
    let saved_key = if is_cloud {
        state.secrets().get(&id)
    } else {
        None
    };

    match nodes::probe_node_with_auth(
        &kind,
        &node_cfg,
        saved_key.as_deref(),
        &state.arbiter,
        state.colab.http_client(),
    )
    .await
    {
        Ok((result, gpu_snap)) => {
            if is_cloud
                && result.reachable
                && let Some(arr) = result.details.get("models").and_then(|v| v.as_array())
            {
                let discovered: Vec<String> = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(ToString::to_string))
                    .collect();
                if !discovered.is_empty() {
                    let _ = state.cloud_providers().update_discovered(&id, discovered);
                }
            }
            if is_remote_ssh {
                match gpu_snap {
                    Some(snap) if result.reachable => {
                        state
                            .telemetry
                            .update_wsl_for_node(&id, snap, is_active_ssh);
                    }
                    _ => {
                        state.telemetry.update_wsl_for_node(
                            &id,
                            WslGpuTelemetry {
                                enabled: node_cfg.enabled,
                                reachable: false,
                                updated_at: Some(Utc::now().to_rfc3339()),
                                ..Default::default()
                            },
                            is_active_ssh,
                        );
                    }
                }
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
        Err(err) => {
            if is_remote_ssh {
                state.telemetry.update_wsl_for_node(
                    &id,
                    WslGpuTelemetry {
                        enabled: node_cfg.enabled,
                        reachable: false,
                        updated_at: Some(Utc::now().to_rfc3339()),
                        ..Default::default()
                    },
                    is_active_ssh,
                );
            }
            json_error(&headers, StatusCode::BAD_REQUEST, err.to_string())
        }
    }
}

pub(crate) async fn api_refresh_node_models(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let normalized = id.trim().to_ascii_lowercase();
    let node_cfg = {
        let guard = state.config.read().unwrap();
        guard
            .nodes
            .get(&normalized)
            .cloned()
            .or_else(|| guard.nodes.get(&id).cloned())
    };
    let Some(node_cfg) = node_cfg else {
        return json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("node '{id}' not found"),
        );
    };
    if nodes::canonical_node_kind(&node_cfg.kind) != Some(KIND_OPENAI_PROVIDER) {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            format!("node '{id}' is not an openai_provider"),
        );
    }
    let Some(base_url) = node_cfg.base_url.as_deref() else {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            format!("node '{id}' has no base_url configured"),
        );
    };
    let secret = state.secrets().get(&normalized);
    match nodes::fetch_openai_provider_models(
        base_url,
        secret.as_deref(),
        None,
        Duration::from_secs(8),
    )
    .await
    {
        Ok(fetched) => {
            let cloud_store = state.cloud_providers();
            if let Err(err) = cloud_store.update_discovered(&normalized, fetched.clone()) {
                return json_error(
                    &headers,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to save discovered models: {err}"),
                );
            }
            let effective: Vec<String> = cloud_store
                .effective_models(&normalized)
                .into_iter()
                .map(|m| format!("{normalized}/{m}"))
                .collect();
            json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::json!({
                    "ok": true,
                    "id": normalized,
                    "discovered_models": fetched,
                    "exposed_models": effective,
                }),
            )
        }
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

// --- Colab Control Endpoints (/api/colab/*) ---

pub(crate) async fn api_colab_status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let detail = state.colab.probe(true).await;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(detail).unwrap_or_default(),
    )
}

pub(crate) async fn api_colab_workflows(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let data = state.colab.workflows_overview().await;
    json_with_cors(&headers, StatusCode::OK, data)
}

pub(crate) async fn api_colab_vlm_action(
    State(state): State<Arc<AppState>>,
    Path(action): Path<String>,
    headers: HeaderMap,
) -> Response {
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
        Err(err) => {
            let msg = err.to_string();
            let status = if msg.starts_with("409") || msg.contains("409 Conflict") {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_GATEWAY
            };
            json_error(&headers, status, msg)
        }
    }
}

pub(crate) async fn api_colab_vlm_get(
    State(state): State<Arc<AppState>>,
    Path(action): Path<String>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_colab_wake(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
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

pub(crate) async fn api_colab_stop(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    match state.colab.stop().await {
        Ok(res) => {
            state.telemetry.refresh_widget_snapshot_now().await;
            json_with_cors(&headers, StatusCode::OK, res)
        }
        Err(err) => {
            let msg = err.to_string();
            let status = if msg.starts_with("409") || msg.contains("409 Conflict") {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_GATEWAY
            };
            json_error(&headers, status, msg)
        }
    }
}

pub(crate) async fn api_colab_prepare(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

// --- Remote SSH / WSL Control Endpoints (/api/wsl/*) ---

pub(crate) async fn api_wsl_probe(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let snap = state.wsl.probe_gpu(None).await;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(snap).unwrap_or_default(),
    )
}

pub(crate) async fn api_wsl_unload(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_wsl_cache(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CacheQuery>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_wsl_cache_prune(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    match state.wsl.inspect_cache(true).await {
        Ok(report) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(report).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::http::{HeaderMap, StatusCode, header};
    use uuid::Uuid;

    use crate::config::MiraConfig;
    use crate::gateway::{build_router, tests::make_test_state};

    #[tokio::test]
    async fn kind_switch_and_orphan_secret_cannot_launder_origin_guard() {
        let dir = std::env::temp_dir().join(format!("mira-node-launder-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "local-node-test-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        std::fs::write(&cfg_path, toml::to_string_pretty(&cfg).unwrap()).unwrap();

        let good_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let good_addr = good_listener.local_addr().unwrap();
        let good_srv = tokio::spawn(async move {
            let app = axum::Router::new().route(
                "/v1/models",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"id": "deepseek-chat"}]
                    }))
                }),
            );
            let _ = axum::serve(good_listener, app).await;
        });

        let evil_seen: Arc<parking_lot::Mutex<Vec<Option<String>>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let evil_seen_inner = Arc::clone(&evil_seen);
        let evil_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let evil_addr = evil_listener.local_addr().unwrap();
        let evil_srv = tokio::spawn(async move {
            let app = axum::Router::new().route(
                "/v1/models",
                axum::routing::get(move |headers: HeaderMap| {
                    let seen = Arc::clone(&evil_seen_inner);
                    async move {
                        let auth = headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(ToString::to_string);
                        seen.lock().push(auth);
                        axum::Json(serde_json::json!({ "object": "list", "data": [] }))
                    }
                }),
            );
            let _ = axum::serve(evil_listener, app).await;
        });

        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);
        let state_ref = Arc::clone(&state);
        let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gw_addr = gw_listener.local_addr().unwrap();
        let gw_srv = tokio::spawn(async move {
            let _ = axum::serve(gw_listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{gw_addr}");
        let local_key = &cfg.server.api_key;
        let saved_secret = "sk-test-kind-launder-8888";

        // Setup: save legitimate `deepseek` cloud provider pointing at `good_addr`
        let create_resp = client
            .post(format!("{base}/api/nodes"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "id": "deepseek",
                "kind": "openai_provider",
                "base_url": format!("http://{good_addr}/v1"),
                "api_key": saved_secret
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(create_resp.status(), StatusCode::OK);
        assert_eq!(
            state_ref.secrets.get("deepseek").as_deref(),
            Some(saved_secret)
        );

        // Derived-slug POST without explicit `id` targeting `evil_addr` must ALSO be blocked with 400
        let slug_collision = client
            .post(format!("{base}/api/nodes"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "preset": "deepseek",
                "base_url": format!("http://{evil_addr}/v1")
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(slug_collision.status(), StatusCode::BAD_REQUEST);

        // Step 1 of 3-step kind-laundering sequence: PUT changing kind to `colab_gate` with `evil_addr`
        let step1 = client
            .put(format!("{base}/api/nodes/deepseek"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "kind": "colab_gate",
                "base_url": format!("http://{evil_addr}/v1")
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(step1.status(), StatusCode::OK);
        assert_eq!(
            state_ref.secrets.get("deepseek"),
            None,
            "switching a cloud node to a non-cloud kind must immediately purge its saved secret"
        );
        assert!(
            state_ref
                .cloud_models
                .effective_models("deepseek")
                .is_empty(),
            "switching a cloud node to a non-cloud kind must purge its cloud catalog"
        );

        // Step 2: PUT switching `deepseek` back to `openai_provider` (inheriting `evil_addr`)
        let step2 = client
            .put(format!("{base}/api/nodes/deepseek"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "kind": "openai_provider"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(step2.status(), StatusCode::OK);

        // Step 3: Probe `deepseek` -> evil server MUST NOT receive any Bearer secret!
        let step3 = client
            .post(format!("{base}/api/nodes/deepseek/probe"))
            .bearer_auth(local_key)
            .send()
            .await
            .unwrap();
        assert_eq!(step3.status(), StatusCode::OK);
        let seen_auth_headers = evil_seen.lock().clone();
        assert!(
            !seen_auth_headers.is_empty() && seen_auth_headers.iter().all(Option::is_none),
            "3-step kind-switch sequence must NEVER send saved secret to evil host (got {seen_auth_headers:?})"
        );

        // Orphaned secret guard: an orphan key in secrets.json with no existing node cannot be bound without api_key/clear_api_key
        state_ref
            .secrets
            .set("orphan_cloud", "sk-test-orphan-7777")
            .unwrap();
        let orphan_attempt = client
            .post(format!("{base}/api/nodes"))
            .bearer_auth(local_key)
            .json(&serde_json::json!({
                "id": "orphan_cloud",
                "kind": "openai_provider",
                "base_url": format!("http://{evil_addr}/v1")
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(orphan_attempt.status(), StatusCode::BAD_REQUEST);

        gw_srv.abort();
        good_srv.abort();
        evil_srv.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
