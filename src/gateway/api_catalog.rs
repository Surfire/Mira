use std::sync::Arc;

use axum::Json;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use serde::Deserialize;

use crate::catalog::{self, CatalogAddRequest, CatalogDeleteRequest, CatalogModel};
use crate::hub_search::{self, HardwareContext};

use super::AppState;
use super::auth::{check_access, json_error, json_with_cors};

#[derive(Deserialize)]
pub(crate) struct CatalogQuery {
    #[serde(default)]
    refresh_wsl: Option<bool>,
}

#[derive(Deserialize)]
pub(crate) struct CatalogSearchQuery {
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    modality: Option<String>,
    #[serde(default)]
    node: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Deserialize)]
pub(crate) struct CatalogInspectQuery {
    #[serde(default)]
    repo: Option<String>,
    #[serde(default)]
    node: Option<String>,
    #[serde(default)]
    modality: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct CatalogDeleteQuery {
    #[serde(default)]
    node: Option<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    delete_files: Option<bool>,
}

pub(crate) async fn api_catalog(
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

pub(crate) async fn api_catalog_add(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CatalogAddRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    let entry = match catalog::validate_add_request_with_config(&req, Some(&cfg_snap)) {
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
        let resolved_kind = cfg_snap
            .nodes
            .get(&saved.node)
            .and_then(|n| crate::nodes::canonical_node_kind(&n.kind));
        match saved.node.as_str() {
            "mac_local" => {
                let hf_endpoint = cfg_snap
                    .nodes
                    .get("wsl_cuda")
                    .and_then(|n| n.hf_endpoint.clone())
                    .unwrap_or_else(|| "https://hf-mirror.com".to_string());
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
            other if resolved_kind == Some(crate::nodes::KIND_REMOTE_SSH) => {
                match state
                    .wsl
                    .spawn_download_job_on_node(Some(other), saved.repo_or_url.clone())
                {
                    Ok(id) => {
                        detail = format!("Downloading on {other} (ModelScope-first)");
                        job_id = Some(id);
                    }
                    Err(err) => {
                        return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string());
                    }
                }
            }
            _ if resolved_kind == Some(crate::nodes::KIND_COLAB_GATE) => {
                match state.colab.spawn_prepare_job() {
                    Ok(id) => {
                        detail = "Triggered 0-CU Colab GDrive cache sync".to_string();
                        job_id = Some(id);
                    }
                    Err(_) => {
                        detail = "Registered for Colab. Run POST /api/colab/prepare to sync 0-CU GDrive cache.".to_string();
                    }
                }
            }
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

pub(crate) async fn api_catalog_delete_item(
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

    let cfg_snap = state.cfg_snapshot();
    let node = match catalog::normalize_catalog_node_for_config(&req.node, &cfg_snap) {
        Ok(n) => n,
        Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    };
    let id = match catalog::validate_catalog_item_id(&req.id) {
        Ok(v) => v,
        Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    };

    let removed_custom = match state.catalog.remove_custom(&node, &id) {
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
        let resolved_kind = cfg_snap
            .nodes
            .get(&node)
            .and_then(|n| crate::nodes::canonical_node_kind(&n.kind));
        match node.as_str() {
            "mac_local" => match state.catalog.delete_mac_mlx_files(&id) {
                Ok(d) => deleted_files = d,
                Err(err) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
            },
            "wsl_cuda" => match state.wsl.delete_cached_model(&id).await {
                Ok(d) => deleted_files = d,
                Err(err) => return json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string()),
            },
            "colab" => {
                deleted_files = false;
            }
            other if resolved_kind == Some(crate::nodes::KIND_REMOTE_SSH) => {
                match state
                    .wsl
                    .delete_cached_model_for_node(Some(other), &id)
                    .await
                {
                    Ok(d) => deleted_files = d,
                    Err(err) => {
                        return json_error(&headers, StatusCode::BAD_GATEWAY, err.to_string());
                    }
                }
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

fn resolve_hf_endpoint_for_node(cfg: &crate::config::MiraConfig, node: &str) -> String {
    cfg.nodes
        .get(node)
        .and_then(|n| n.hf_endpoint.clone())
        .or_else(|| {
            cfg.nodes
                .get("wsl_cuda")
                .and_then(|n| n.hf_endpoint.clone())
        })
        .unwrap_or_else(|| "https://hf-mirror.com".to_string())
}

pub(crate) async fn api_catalog_search(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CatalogSearchQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    let node = q
        .node
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("mac_local")
        .to_string();
    let is_remote_ssh = cfg_snap
        .nodes
        .get(&node)
        .and_then(|n| crate::nodes::canonical_node_kind(&n.kind))
        == Some(crate::nodes::KIND_REMOTE_SSH);
    let hf_endpoint = resolve_hf_endpoint_for_node(&cfg_snap, &node);

    let mac_snap = state
        .telemetry
        .latest_snapshot()
        .map(|s| s.mac)
        .unwrap_or_else(crate::telemetry::sample_mac_memory);
    let wsl_snap = state.telemetry.current_wsl_for_node(&node).or_else(|| {
        if node == "wsl_cuda" {
            Some(state.telemetry.current_wsl())
        } else {
            None
        }
    });
    let hw = HardwareContext {
        node: &node,
        is_remote_ssh,
        mac: Some(&mac_snap),
        wsl: wsl_snap.as_ref(),
    };

    let resp = hub_search::search_hub(
        &state.hub_cache,
        q.q.as_deref().unwrap_or(""),
        q.modality.as_deref(),
        q.limit.unwrap_or(12),
        &hf_endpoint,
        &hw,
    )
    .await;

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(resp).unwrap_or_default(),
    )
}

pub(crate) async fn api_catalog_inspect(
    State(state): State<Arc<AppState>>,
    Query(q): Query<CatalogInspectQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let repo = q.repo.as_deref().map(str::trim).unwrap_or("");
    if repo.is_empty() {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "missing required 'repo' query parameter",
        );
    }

    let cfg_snap = state.cfg_snapshot();
    let node = q
        .node
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("mac_local")
        .to_string();
    let is_remote_ssh = cfg_snap
        .nodes
        .get(&node)
        .and_then(|n| crate::nodes::canonical_node_kind(&n.kind))
        == Some(crate::nodes::KIND_REMOTE_SSH);
    let hf_endpoint = resolve_hf_endpoint_for_node(&cfg_snap, &node);

    let mac_snap = state
        .telemetry
        .latest_snapshot()
        .map(|s| s.mac)
        .unwrap_or_else(crate::telemetry::sample_mac_memory);
    let wsl_snap = state.telemetry.current_wsl_for_node(&node).or_else(|| {
        if node == "wsl_cuda" {
            Some(state.telemetry.current_wsl())
        } else {
            None
        }
    });
    let hw = HardwareContext {
        node: &node,
        is_remote_ssh,
        mac: Some(&mac_snap),
        wsl: wsl_snap.as_ref(),
    };

    match hub_search::inspect_hub(
        &state.hub_cache,
        repo,
        q.modality.as_deref(),
        &hf_endpoint,
        &hw,
    )
    .await
    {
        Ok(resp) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(resp).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}
