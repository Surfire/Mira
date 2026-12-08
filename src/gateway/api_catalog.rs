use std::sync::Arc;

use axum::Json;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use serde::Deserialize;

use crate::catalog::{self, CatalogAddRequest, CatalogDeleteRequest, CatalogModel};

use super::AppState;
use super::auth::{check_access, json_error, json_with_cors};

#[derive(Deserialize)]
pub(crate) struct CatalogQuery {
    #[serde(default)]
    refresh_wsl: Option<bool>,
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
