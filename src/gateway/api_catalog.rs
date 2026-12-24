use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use serde::Deserialize;

use crate::catalog::{
    self, CatalogAddRequest, CatalogDeleteError, CatalogDeleteExecuteRequest,
    CatalogDeletePlanRequest, CatalogDeleteRequest, CatalogImportRequest, CatalogModel,
    DownloadExecuteRequest, DownloadPreviewRequest,
};
use crate::jobs::{PauseOutcome, is_active_status};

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
    let cfg_snap = state.cfg_snapshot();
    let resp = catalog::build_unified_catalog_with_context(
        &state.catalog,
        &state.arbiter,
        &state.wsl,
        &state.colab,
        Some(&state.jobs),
        Some(&cfg_snap),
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
    let is_provider = entry.source.as_deref() == Some("provider");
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
    let mut already_installed = false;
    let mut detail = if is_provider {
        format!(
            "External OpenAI-compatible provider ({}) · query/test only",
            saved
                .endpoint_url
                .as_deref()
                .unwrap_or(saved.repo_or_url.as_str())
        )
    } else {
        "User custom model".to_string()
    };

    if req.download_now && !is_provider {
        let resolved_kind = cfg_snap
            .nodes
            .get(&saved.node)
            .and_then(|n| crate::nodes::canonical_node_kind(&n.kind));
        match saved.node.as_str() {
            "mac_local" => {
                let dl_req = DownloadExecuteRequest {
                    node: "mac_local".to_string(),
                    repo_or_url: saved.repo_or_url.clone(),
                    source: req.source.clone(),
                    revision: None,
                    files: None,
                    modality: Some(saved.modality.clone()),
                    name: Some(saved.name.clone()),
                    target_subdir: None,
                    confirm: true,
                };
                match catalog::start_catalog_download(
                    dl_req,
                    cfg_snap.clone(),
                    Arc::clone(&state.catalog),
                    Arc::clone(&state.arbiter),
                    Arc::clone(&state.wsl),
                    Arc::clone(&state.jobs),
                    Arc::clone(&state.ledger),
                )
                .await
                {
                    Ok(resp) => {
                        already_installed = resp.already_installed;
                        job_id = resp.job_id;
                        detail = if resp.already_installed {
                            format!("Already installed & verified at {}", resp.target_dir)
                        } else {
                            format!(
                                "Downloading on Mac ({}) -> {}",
                                resp.backend.as_deref().unwrap_or("unified"),
                                resp.target_dir
                            )
                        };
                    }
                    Err(unified_err) => {
                        tracing::warn!(error = %unified_err, "unified Mac download preview/start failed; falling back to legacy Mac download job");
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
                                return json_error(
                                    &headers,
                                    StatusCode::BAD_REQUEST,
                                    err.to_string(),
                                );
                            }
                        }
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
        node: saved.node.clone(),
        modality: saved.modality,
        source: if is_provider {
            "provider".to_string()
        } else {
            "custom".to_string()
        },
        repo_or_url: saved.repo_or_url,
        size_gb: None,
        status: "remote".to_string(),
        pinned: false,
        deletable: true,
        default_steps: saved.default_steps,
        default_guidance: saved.default_guidance,
        detail,
        format: saved.format,
        quantization: saved.quantization,
        install_state: Some(if already_installed {
            "installed".to_string()
        } else if job_id.is_some() {
            "downloading".to_string()
        } else {
            "remote".to_string()
        }),
        runtime_state: Some(if is_provider {
            "ready".to_string()
        } else {
            "stopped".to_string()
        }),
        can_delete_files: Some(!is_provider && saved.node != "colab"),
        delete_block_reason: if is_provider {
            Some("External provider: unregister only".to_string())
        } else if saved.node == "colab" {
            Some("Colab Drive weights are read-only; unregister only".to_string())
        } else {
            None
        },
        ..Default::default()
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

#[allow(dead_code)] // Wired into src/gateway/mod.rs on PR-B merge
pub(crate) async fn api_catalog_download_preview(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<DownloadPreviewRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    match catalog::preview_catalog_download(&req, &cfg_snap).await {
        Ok(resp) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(resp).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

#[allow(dead_code)] // Wired into src/gateway/mod.rs on PR-B merge
pub(crate) async fn api_catalog_download(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<DownloadExecuteRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if !req.confirm {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "explicit confirmation required (set confirm=true after reviewing preview)",
        );
    }
    let cfg_snap = state.cfg_snapshot();
    match catalog::start_catalog_download(
        req,
        cfg_snap,
        Arc::clone(&state.catalog),
        Arc::clone(&state.arbiter),
        Arc::clone(&state.wsl),
        Arc::clone(&state.jobs),
        Arc::clone(&state.ledger),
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

#[allow(dead_code)] // Wired into src/gateway/mod.rs on PR-B merge
pub(crate) async fn api_catalog_download_pause(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.jobs.pause_job(&job_id) {
        PauseOutcome::Updated | PauseOutcome::AlreadyInState => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "ok": true,
                "job_id": job_id,
                "status": "paused",
                "paused": true,
            }),
        ),
        PauseOutcome::NotPausable => json_error(
            &headers,
            StatusCode::CONFLICT,
            format!("job '{job_id}' does not support pause/resume"),
        ),
        PauseOutcome::AlreadyTerminal(st) => json_error(
            &headers,
            StatusCode::CONFLICT,
            format!("job '{job_id}' cannot be paused (status: {st})"),
        ),
        PauseOutcome::NotFound => json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("download job '{job_id}' not found"),
        ),
    }
}

#[allow(dead_code)] // Wired into src/gateway/mod.rs on PR-B merge
pub(crate) async fn api_catalog_download_resume(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.jobs.resume_job(&job_id) {
        PauseOutcome::Updated | PauseOutcome::AlreadyInState => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "ok": true,
                "job_id": job_id,
                "status": "running",
                "paused": false,
            }),
        ),
        PauseOutcome::NotPausable => json_error(
            &headers,
            StatusCode::CONFLICT,
            format!("job '{job_id}' does not support pause/resume"),
        ),
        PauseOutcome::AlreadyTerminal(st) => json_error(
            &headers,
            StatusCode::CONFLICT,
            format!("job '{job_id}' cannot be resumed (status: {st})"),
        ),
        PauseOutcome::NotFound => json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("download job '{job_id}' not found"),
        ),
    }
}

#[allow(dead_code)] // Wired into src/gateway/mod.rs on PR-B merge
pub(crate) async fn api_catalog_download_retry(
    State(state): State<Arc<AppState>>,
    Path(job_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if let Some(job) = state.jobs.get(&job_id)
        && is_active_status(&job.status)
    {
        return json_error(
            &headers,
            StatusCode::CONFLICT,
            format!(
                "download job '{job_id}' is still active (status: {}); cancel before retrying",
                job.status
            ),
        );
    }
    let Some(spec_val) = state.jobs.get_retry_spec(&job_id) else {
        return json_error(
            &headers,
            StatusCode::NOT_FOUND,
            format!("download job '{job_id}' not found or has no retry metadata"),
        );
    };
    let mut retry_req: DownloadExecuteRequest = match serde_json::from_value(spec_val) {
        Ok(r) => r,
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("corrupt retry metadata for '{job_id}': {err}"),
            );
        }
    };
    retry_req.confirm = true;

    let cfg_snap = state.cfg_snapshot();
    match catalog::start_catalog_download(
        retry_req,
        cfg_snap,
        Arc::clone(&state.catalog),
        Arc::clone(&state.arbiter),
        Arc::clone(&state.wsl),
        Arc::clone(&state.jobs),
        Arc::clone(&state.ledger),
    )
    .await
    {
        Ok(resp) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "ok": true,
                "retried_from": job_id,
                "already_installed": resp.already_installed,
                "target_dir": resp.target_dir,
                "files_reused": resp.files_reused,
                "job_id": resp.job_id,
                "backend": resp.backend,
                "message": resp.message,
            }),
        ),
        Err(err) => json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
    }
}

pub(crate) async fn api_catalog_import(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CatalogImportRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    let catalog_store = Arc::clone(&state.catalog);
    let import_res = tokio::task::spawn_blocking(move || {
        catalog::import_local_model(&catalog_store, &req, Some(&cfg_snap))
    })
    .await;

    let (mut model, inspection) = match import_res {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) => return json_error(&headers, StatusCode::BAD_REQUEST, err.to_string()),
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("import inspection task failed: {err}"),
            );
        }
    };

    // Register imported path into [llm].managed_roots & live Arbiter so imported external weights
    // immediately become discoverable & runnable in Splash (and survive daemon restarts).
    if let Some(ref canon_str) = inspection.canonical_path {
        let canon_path = std::path::Path::new(canon_str);
        let root_to_register = if canon_path.is_file() {
            canon_path
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| canon_str.clone())
        } else {
            canon_str.clone()
        };

        let _persist_guard = state.config_write_lock.lock().await;
        let mut next_roots = state.arbiter.managed_roots();
        if !next_roots.iter().any(|r| r == &root_to_register) {
            next_roots.push(root_to_register.clone());
        }
        let cfg_for_io = state.cfg_snapshot();
        let cfg_path = state.config_path.clone();
        let roots_for_io = next_roots.clone();
        match tokio::task::spawn_blocking(move || {
            cfg_for_io.persist_managed_roots(&cfg_path, &roots_for_io)
        })
        .await
        {
            Ok(Ok(())) => {
                state.config.write().unwrap().llm.managed_roots = next_roots;
                state.arbiter.add_managed_root(root_to_register);
            }
            Ok(Err(err)) => {
                tracing::warn!(error = %err, "failed to persist managed_roots to mira.toml; keeping live root in Arbiter");
                state.arbiter.add_managed_root(root_to_register);
            }
            Err(err) => {
                tracing::warn!(error = %err, "managed_roots persistence task failed");
                state.arbiter.add_managed_root(root_to_register);
            }
        }
        drop(_persist_guard);
    }

    let (specs, _) = state.arbiter.refresh_models_async(true).await;
    if let Some(ref canon_str) = inspection.canonical_path {
        let imported_canon = std::fs::canonicalize(canon_str).ok();
        if let Some((disc_id, _)) = specs.iter().find(|(_, spec)| {
            std::fs::canonicalize(&spec.model_dir)
                .ok()
                .is_some_and(|c| imported_canon.as_ref() == Some(&c))
        }) {
            model.id = disc_id.clone();
        }
    }

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "model": model,
            "inspection": inspection,
        }),
    )
}

pub(crate) async fn api_catalog_delete_plan(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CatalogDeletePlanRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    match catalog::build_catalog_delete_plan(
        &state.catalog,
        &state.arbiter,
        &state.wsl,
        &state.jobs,
        &cfg_snap,
        &req,
    )
    .await
    {
        Ok(plan) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(plan).unwrap_or_default(),
        ),
        Err(CatalogDeleteError::BadRequest(msg)) => {
            json_error(&headers, StatusCode::BAD_REQUEST, msg)
        }
        Err(CatalogDeleteError::Conflict {
            message,
            block_reasons,
        }) => json_with_cors(
            &headers,
            StatusCode::CONFLICT,
            serde_json::json!({
                "ok": false,
                "error": { "message": message, "type": "conflict", "code": "delete_conflict" },
                "block_reasons": block_reasons,
            }),
        ),
        Err(CatalogDeleteError::IoOrRemote(msg)) => {
            json_error(&headers, StatusCode::BAD_GATEWAY, msg)
        }
    }
}

pub(crate) async fn api_catalog_delete_execute(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CatalogDeleteExecuteRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let cfg_snap = state.cfg_snapshot();
    match catalog::execute_catalog_delete_plan(
        &state.catalog,
        &state.arbiter,
        &state.wsl,
        &state.jobs,
        &cfg_snap,
        &req,
    )
    .await
    {
        Ok(outcome) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(outcome).unwrap_or_default(),
        ),
        Err(CatalogDeleteError::BadRequest(msg)) => {
            json_error(&headers, StatusCode::BAD_REQUEST, msg)
        }
        Err(CatalogDeleteError::Conflict {
            message,
            block_reasons,
        }) => json_with_cors(
            &headers,
            StatusCode::CONFLICT,
            serde_json::json!({
                "ok": false,
                "error": { "message": message, "type": "conflict", "code": "delete_conflict" },
                "block_reasons": block_reasons,
            }),
        ),
        Err(CatalogDeleteError::IoOrRemote(msg)) => {
            json_error(&headers, StatusCode::BAD_GATEWAY, msg)
        }
    }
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

    // CRITICAL ORDER: Execute physical file deletion FIRST so I/O or SSH errors
    // NEVER leave orphan physical files with a missing models.json registration!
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
            "external" => {
                return json_error(
                    &headers,
                    StatusCode::BAD_REQUEST,
                    "External provider: unregister only (set delete_files=false)",
                );
            }
            _ if resolved_kind == Some(crate::nodes::KIND_OPENAI_PROVIDER) => {
                return json_error(
                    &headers,
                    StatusCode::BAD_REQUEST,
                    "External provider: unregister only (set delete_files=false)",
                );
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::{get, post};
    use uuid::Uuid;

    use crate::config::{MiraConfig, NodeConfig};
    use crate::discovery::ModelSpec;
    use crate::gateway::{build_router, tests::make_test_state};
    use crate::nodes::{KIND_COLAB_GATE, KIND_REMOTE_SSH};

    #[tokio::test]
    async fn two_phase_delete_handles_shared_assets_blockers_stale_token_and_atomicity() {
        let dir = std::env::temp_dir().join(format!("mira-del-api-{}", Uuid::new_v4()));
        let models_root = dir.join("models");
        let official_dir = models_root.join("meta").join("Glimmer-Official");
        let community_dir = models_root.join("community").join("Glimmer-Community");
        let draft_dir = models_root.join("meta").join("Glimmer-Draft");
        fs::create_dir_all(&official_dir).unwrap();
        fs::create_dir_all(&community_dir).unwrap();
        fs::create_dir_all(&draft_dir).unwrap();

        let official_gguf = official_dir.join("official.gguf");
        let shared_mmproj = official_dir.join("mmproj-shared.gguf");
        let community_gguf = community_dir.join("community.gguf");
        let draft_file = draft_dir.join("draft.safetensors");
        fs::write(&official_gguf, vec![1u8; 8192]).unwrap();
        fs::write(&shared_mmproj, vec![2u8; 4096]).unwrap();
        fs::write(&community_gguf, vec![3u8; 8192]).unwrap();
        fs::write(&draft_file, vec![4u8; 2048]).unwrap();

        let cfg_path = dir.join("mira.toml");
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "del-test-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = models_root.to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        cfg.llm.default_model = Some("community/glimmer".to_string());
        // Add an unreachable SSH node to test offline deletion refusal
        cfg.nodes.insert(
            "offline_ssh".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("nonexistent-offline-host.invalid".to_string()),
                ..Default::default()
            },
        );
        fs::write(&cfg_path, toml::to_string_pretty(&cfg).unwrap()).unwrap();

        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);
        let mut specs = std::collections::BTreeMap::new();
        specs.insert(
            "official/glimmer".to_string(),
            ModelSpec {
                model_id: "official/glimmer".to_string(),
                port: 18101,
                model_dir: official_gguf.to_string_lossy().into_owned(),
                mmproj_path: Some(shared_mmproj.to_string_lossy().into_owned()),
                draft_dir: Some(draft_dir.to_string_lossy().into_owned()),
                format: "gguf".to_string(),
                supports_vision: true,
                vision_status: "ready".to_string(),
                ..Default::default()
            },
        );
        specs.insert(
            "community/glimmer".to_string(),
            ModelSpec {
                model_id: "community/glimmer".to_string(),
                port: 18102,
                model_dir: community_gguf.to_string_lossy().into_owned(),
                mmproj_path: Some(shared_mmproj.to_string_lossy().into_owned()),
                draft_dir: Some(draft_dir.to_string_lossy().into_owned()),
                format: "gguf".to_string(),
                supports_vision: true,
                vision_status: "shared_mmproj".to_string(),
                ..Default::default()
            },
        );
        state.arbiter.set_test_catalog(
            specs,
            vec![
                "community/glimmer".to_string(),
                "official/glimmer".to_string(),
            ],
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let arbiter_ref = Arc::clone(&state.arbiter);
        let catalog_ref = Arc::clone(&state.catalog);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");
        let key = &cfg.server.api_key;

        // 1) Default model is blocked from deletion
        let def_plan: serde_json::Value = client
            .post(format!("{base}/api/catalog/delete-plan"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "id": "community/glimmer",
                "delete_files": true
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(def_plan["blocked"], true);
        let def_exec = client
            .post(format!("{base}/api/catalog/delete-execute"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "plan_token": def_plan["plan_token"],
                "node": "mac_local",
                "id": "community/glimmer",
                "delete_files": true,
                "confirm": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(def_exec.status(), StatusCode::CONFLICT);
        assert!(community_gguf.is_file());

        // 2) Pinned model is blocked from deletion
        assert!(arbiter_ref.set_pinned("official/glimmer", true));
        let pin_plan: serde_json::Value = client
            .post(format!("{base}/api/catalog/delete-plan"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "id": "official/glimmer",
                "delete_files": true
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(pin_plan["blocked"], true);
        assert!(arbiter_ref.set_pinned("official/glimmer", false));

        // 3) Unblocked plan succeeds, lists exclusive official.gguf & keeps shared mmproj + draft
        let plan: serde_json::Value = client
            .post(format!("{base}/api/catalog/delete-plan"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "id": "official/glimmer",
                "delete_files": true,
                "permanent": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(plan["blocked"], false);
        assert_eq!(plan["recoverable"], true);
        assert_eq!(plan["reclaimable_bytes"], 8192);
        assert_eq!(plan["files_to_delete"].as_array().unwrap().len(), 1);
        assert!(plan["shared_kept_files"].as_array().unwrap().len() >= 2);
        let token = plan["plan_token"].as_str().unwrap().to_string();

        // 4) confirm=false rejected with 400
        let no_confirm = client
            .post(format!("{base}/api/catalog/delete-execute"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "plan_token": token,
                "node": "mac_local",
                "id": "official/glimmer",
                "delete_files": true,
                "confirm": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(no_confirm.status(), StatusCode::BAD_REQUEST);

        // 5) Mutate file -> stale plan_token MUST return 409 Conflict without deleting!
        fs::write(&official_gguf, vec![9u8; 9000]).unwrap();
        let stale_res = client
            .post(format!("{base}/api/catalog/delete-execute"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "plan_token": token,
                "node": "mac_local",
                "id": "official/glimmer",
                "delete_files": true,
                "permanent": false,
                "confirm": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(stale_res.status(), StatusCode::CONFLICT);
        assert!(official_gguf.is_file());

        // 6) Regenerate plan and execute recoverable delete -> moves official.gguf to trash, keeps mmproj + draft!
        let fresh_plan: serde_json::Value = client
            .post(format!("{base}/api/catalog/delete-plan"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "id": "official/glimmer",
                "delete_files": true,
                "permanent": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let exec_ok: serde_json::Value = client
            .post(format!("{base}/api/catalog/delete-execute"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "plan_token": fresh_plan["plan_token"],
                "node": "mac_local",
                "id": "official/glimmer",
                "delete_files": true,
                "permanent": false,
                "confirm": true
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(exec_ok["ok"], true);
        assert_eq!(exec_ok["reclaimed_bytes"], 9000);
        assert!(!official_gguf.exists(), "exclusive file moved to trash");
        assert!(shared_mmproj.is_file(), "shared mmproj MUST survive");
        assert!(draft_file.is_file(), "shared draft MUST survive");
        assert!(community_gguf.is_file(), "sibling model MUST survive");
        assert!(exec_ok["trash_dir"].as_str().is_some());

        // 7) Legacy DELETE /api/catalog/item physical-delete-before-unregister atomicity:
        // Add custom entry on offline_ssh; deleting with delete_files=true MUST fail AND keep models.json entry!
        let add_ssh: serde_json::Value = client
            .post(format!("{base}/api/catalog"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "offline_ssh",
                "modality": "image",
                "repo_or_url": "acme/remote-model",
                "download_now": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(add_ssh["ok"], true);

        let offline_plan: serde_json::Value = client
            .post(format!("{base}/api/catalog/delete-plan"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "offline_ssh",
                "id": "acme/remote-model",
                "delete_files": true
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(offline_plan["blocked"], true);

        let legacy_fail = client
            .delete(format!(
                "{base}/api/catalog/item?node=offline_ssh&id=acme/remote-model&delete_files=true"
            ))
            .bearer_auth(key)
            .send()
            .await
            .unwrap();
        assert_eq!(legacy_fail.status(), StatusCode::BAD_GATEWAY);
        assert!(
            catalog_ref
                .list_custom()
                .unwrap()
                .iter()
                .any(|e| e.node == "offline_ssh" && e.id == "acme/remote-model"),
            "custom registry entry MUST remain intact when physical deletion fails"
        );

        server.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn colab_catalog_is_strictly_readonly_never_wakes_and_supports_provider_and_import() {
        let dir = std::env::temp_dir().join(format!("mira-colab-ro-{}", Uuid::new_v4()));
        let colab_state_dir = dir.join("colab-state");
        let import_dir = dir
            .join("local-weights")
            .join("my-org")
            .join("My-MLX-Model");
        fs::create_dir_all(&colab_state_dir).unwrap();
        fs::create_dir_all(&import_dir).unwrap();
        fs::write(
            import_dir.join("config.json"),
            r#"{"model_type":"flint","quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(import_dir.join("model.safetensors"), vec![7u8; 4096]).unwrap();
        fs::write(import_dir.join("tokenizer.json"), "{}").unwrap();
        fs::write(import_dir.join("tokenizer_config.json"), "{}").unwrap();

        let receipt = serde_json::json!({
            "drive": {
                "verified": ["h1", "h2", "h3"],
                "files": [
                    { "name": "s3.safetensors", "size": "40000000000", "sha256Checksum": "h1" },
                    { "name": "minimax_h3_image_pruned_int8_convrot.safetensors", "size": "20000000000", "sha256Checksum": "h2" },
                    { "name": "model-00001-of-00001.safetensors", "size": "18000000000", "sha256Checksum": "h3" }
                ]
            }
        });
        fs::write(
            colab_state_dir.join("cache-ready.json"),
            serde_json::to_string_pretty(&receipt).unwrap(),
        )
        .unwrap();

        // Mock Colab gate: track wake_calls (MUST stay 0!) and report ready with vm_cached + gpu_loaded separation
        let wake_calls = Arc::new(AtomicUsize::new(0));
        let wake_counter = Arc::clone(&wake_calls);
        let mock_gate = Router::new()
            .route(
                "/_gate/status",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "state": "ready",
                        "profile": "h3-studio",
                        "vlm": { "model": "qwen3.8-27b", "state": "unloaded", "vm_cached": true },
                        "vm_cached_files": ["minimax_h3_image_pruned_int8_convrot.safetensors"],
                        "gpu_loaded_files": ["s3.safetensors"]
                    }))
                }),
            )
            .route(
                "/_gate/profiles",
                get(|| async {
                    axum::Json(serde_json::json!({ "default": "h3-studio", "profiles": [] }))
                }),
            )
            .route(
                "/v1/models",
                get(|| async { axum::Json(serde_json::json!({ "object": "list", "data": [] })) }),
            )
            .route(
                "/_gate/wake",
                post(move || {
                    let c = Arc::clone(&wake_counter);
                    async move {
                        c.fetch_add(1, Ordering::SeqCst);
                        axum::Json(serde_json::json!({ "ok": true }))
                    }
                }),
            );
        let gate_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gate_addr = gate_listener.local_addr().unwrap();
        let gate_server = tokio::spawn(async move {
            let _ = axum::serve(gate_listener, mock_gate).await;
        });

        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "ro-test-key".to_string();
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
                model_cache_dir: Some(colab_state_dir.to_string_lossy().into_owned()),
                ..Default::default()
            },
        );
        let cfg_path = dir.join("mira.toml");
        fs::write(&cfg_path, toml::to_string_pretty(&cfg).unwrap()).unwrap();

        let state = make_test_state(&dir, cfg.clone(), cfg_path.clone(), None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");
        let key = &cfg.server.api_key;

        // 1) Register external OpenAI provider
        let prov: serde_json::Value = client
            .post(format!("{base}/api/catalog/add"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "external",
                "modality": "chat",
                "repo_or_url": "deepseek-chat",
                "source": "provider",
                "endpoint_url": "https://api.deepseek.com/v1",
                "download_now": true
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(prov["ok"], true);
        assert!(
            prov["job_id"].is_null(),
            "provider must NEVER spawn download job"
        );
        assert_eq!(prov["model"]["source"], "provider");
        assert_eq!(prov["model"]["can_delete_files"], false);

        // 2) Import local path in-place
        let imp: serde_json::Value = client
            .post(format!("{base}/api/catalog/import"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "mac_local",
                "path": import_dir.to_string_lossy(),
                "name": "My Local MLX"
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(imp["ok"], true);
        assert_eq!(imp["model"]["source"], "imported");
        assert_eq!(imp["inspection"]["format"], "mlx");

        // Bug #5 verification: imported external directory persisted to managed_roots AND immediately discoverable in Arbiter / GET /api/models!
        let reloaded_cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        let canonical_import = fs::canonicalize(&import_dir)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(
            reloaded_cfg
                .llm
                .managed_roots
                .iter()
                .any(|r| r == &canonical_import),
            "imported path must be persisted in [llm].managed_roots: {:?}",
            reloaded_cfg.llm.managed_roots
        );
        let models_resp: serde_json::Value = client
            .get(format!("{base}/api/models"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let discovered_arr = models_resp["models"].as_array().unwrap();
        assert_eq!(
            discovered_arr.len(),
            1,
            "imported external model must immediately become discoverable in Arbiter"
        );
        assert_eq!(discovered_arr[0]["is_default"], true);

        // 3) GET /api/catalog: Colab must distinguish gpu_loaded vs vm_cached & NEVER wake!
        let cat: serde_json::Value = client
            .get(format!("{base}/api/catalog"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            wake_calls.load(Ordering::SeqCst),
            0,
            "browsing catalog MUST NEVER wake Colab!"
        );
        let models = cat["models"].as_array().unwrap();
        let s3 = models
            .iter()
            .find(|m| m["id"] == "colab/s3.safetensors")
            .unwrap();
        assert_eq!(s3["status"], "gpu_loaded");
        assert_eq!(s3["runtime_state"], "loaded");
        let h3_img = models
            .iter()
            .find(|m| m["id"] == "colab/minimax_h3_image_pruned_int8_convrot.safetensors")
            .unwrap();
        assert_eq!(h3_img["status"], "vm_cached");
        assert_eq!(h3_img["runtime_state"], "ready");
        let vlm = models
            .iter()
            .find(|m| m["id"] == "colab/qwen3.8-27b")
            .unwrap();
        assert_eq!(vlm["status"], "vm_cached");

        // Bug #7 verification: imported & discovered default Mac model carries is_default: true and is not duplicated!
        let mac_models: Vec<&serde_json::Value> =
            models.iter().filter(|m| m["node"] == "mac_local").collect();
        assert_eq!(
            mac_models.len(),
            1,
            "imported model discovered by Arbiter must merge into one row"
        );
        assert_eq!(mac_models[0]["is_default"], true);

        // Provider delete-plan blocks delete_files=true, allows delete_files=false
        let prov_del_files: serde_json::Value = client
            .post(format!("{base}/api/catalog/delete-plan"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "external",
                "id": "deepseek-chat",
                "delete_files": true
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(prov_del_files["blocked"], true);

        let prov_unreg: serde_json::Value = client
            .post(format!("{base}/api/catalog/delete-plan"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "external",
                "id": "deepseek-chat",
                "delete_files": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(prov_unreg["blocked"], false);

        server.abort();
        gate_server.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn download_control_handlers_enforce_auth_confirm_pause_resume_and_retry_guards() {
        let dir = std::env::temp_dir().join(format!("mira-dl-api-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "dl-api-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("hf").to_string_lossy().into_owned();
        let cfg_path = dir.join("mira.toml");
        fs::write(&cfg_path, toml::to_string_pretty(&cfg).unwrap()).unwrap();

        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);
        let jobs_ref = Arc::clone(&state.jobs);

        let app = Router::new()
            .route(
                "/api/catalog/download-preview",
                post(super::api_catalog_download_preview),
            )
            .route("/api/catalog/download", post(super::api_catalog_download))
            .route(
                "/api/catalog/download/{job_id}/pause",
                post(super::api_catalog_download_pause),
            )
            .route(
                "/api/catalog/download/{job_id}/resume",
                post(super::api_catalog_download_resume),
            )
            .route(
                "/api/catalog/download/{job_id}/retry",
                post(super::api_catalog_download_retry),
            )
            .with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");
        let key = &cfg.server.api_key;

        // 1) Unauthorized rejected
        let unauth = client
            .post(format!("{base}/api/catalog/download"))
            .json(&serde_json::json!({ "node": "mac_local", "repo_or_url": "acme/m", "confirm": true }))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // 2) confirm=false rejected with 400
        let no_confirm = client
            .post(format!("{base}/api/catalog/download"))
            .bearer_auth(key)
            .json(&serde_json::json!({ "node": "mac_local", "repo_or_url": "acme/m", "confirm": false }))
            .send()
            .await
            .unwrap();
        assert_eq!(no_confirm.status(), StatusCode::BAD_REQUEST);

        // 3) Pause / Resume lifecycle on a pausable job
        let _cancel_rx = jobs_ref.create_job(
            "dl-ctrl-1".into(),
            "download".into(),
            "mac_local".into(),
            "acme/m".into(),
        );
        let _pause_rx = jobs_ref.set_pausable("dl-ctrl-1", true).unwrap();

        let p_resp: serde_json::Value = client
            .post(format!("{base}/api/catalog/download/dl-ctrl-1/pause"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(p_resp["ok"], true);
        assert_eq!(p_resp["status"], "paused");
        assert_eq!(p_resp["paused"], true);

        // Active (paused) job cannot be retried -> 409 Conflict
        let retry_active = client
            .post(format!("{base}/api/catalog/download/dl-ctrl-1/retry"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap();
        assert_eq!(retry_active.status(), StatusCode::CONFLICT);

        let r_resp: serde_json::Value = client
            .post(format!("{base}/api/catalog/download/dl-ctrl-1/resume"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r_resp["ok"], true);
        assert_eq!(r_resp["status"], "running");
        assert_eq!(r_resp["paused"], false);

        // 4) Unknown job returns 404
        let missing = client
            .post(format!("{base}/api/catalog/download/no-such-job/pause"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }
}
