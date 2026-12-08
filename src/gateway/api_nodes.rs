use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use serde::Deserialize;
use tracing::info;

use crate::colab::ColabWakeOptions;
use crate::config::NodeConfig;
use crate::nodes::{
    self, KIND_COLAB_GATE, KIND_LOCAL_MAC, KIND_REMOTE_SSH, MAC_LOCAL_ID, NodeProbeRequest,
    NodeUpsertRequest,
};

use super::AppState;
use super::auth::{check_access, json_error, json_with_cors};

#[derive(Deserialize)]
pub(crate) struct CacheQuery {
    prune: Option<bool>,
}

// --- Compute Nodes CRUD & Probe Endpoints (/api/nodes*) ---

pub(crate) async fn api_list_nodes(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    let views = nodes::build_node_views(&cfg_snap, &state.arbiter, &state.telemetry);
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({ "nodes": views }),
    )
}

pub(crate) async fn api_create_node(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<NodeUpsertRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    upsert_node_inner(state, headers, None, req).await
}

pub(crate) async fn api_update_node(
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

    next_cfg.nodes.insert(id.clone(), node);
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

    let wsl_enabled = nodes::has_enabled_remote_ssh(&next_cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&next_cfg);
    *state.config.write().unwrap() = next_cfg.clone();
    drop(_persist_guard);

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

pub(crate) async fn api_delete_node(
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

    let wsl_enabled = nodes::has_enabled_remote_ssh(&next_cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&next_cfg);
    *state.config.write().unwrap() = next_cfg.clone();
    drop(_persist_guard);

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

pub(crate) async fn api_probe_draft_node(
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

pub(crate) async fn api_probe_saved_node(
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

// --- Colab Control Endpoints (/api/colab/*) ---

pub(crate) async fn api_colab_status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_colab_workflows(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let data = state.colab.workflows_overview().await;
    json_with_cors(&headers, StatusCode::OK, data)
}

pub(crate) async fn api_colab_vlm_action(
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

pub(crate) async fn api_colab_vlm_get(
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

pub(crate) async fn api_colab_wake(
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

pub(crate) async fn api_colab_stop(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_colab_prepare(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

// --- Remote SSH / WSL Control Endpoints (/api/wsl/*) ---

pub(crate) async fn api_wsl_probe(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_wsl_unload(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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

pub(crate) async fn api_wsl_cache(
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

pub(crate) async fn api_wsl_cache_prune(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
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
