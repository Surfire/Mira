use std::fs;
use std::io::Write;
use std::path::Path as StdPath;
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use chrono::Utc;
use serde::Deserialize;
use uuid::Uuid;

use super::AppState;
use super::auth::{check_access, json_error, json_with_cors};
use super::error::MiraError;

#[derive(Deserialize)]
struct PinBody {
    pinned: bool,
}

#[derive(Deserialize)]
struct GpuShareBody {
    gpu_share: i64,
}

#[derive(Deserialize)]
struct DefaultModelBody {
    model_id: String,
}

#[derive(Deserialize, Default)]
pub(crate) struct ModelsQuery {
    #[serde(default)]
    refresh: Option<String>,
}

fn is_truthy_query(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

pub(crate) async fn v1_models(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ModelsQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let force = is_truthy_query(q.refresh.as_deref());
    let (_, ordered_ids) = state.arbiter.refresh_models_async(force).await;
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

/// Read-only `GET /v1/models/{*id}` returning an OpenAI model object (or structured 404)
/// WITHOUT ever triggering `arbiter.acquire` cold-start.
pub(crate) async fn v1_get_model(
    State(state): State<Arc<AppState>>,
    Path(raw_id): Path<String>,
    Query(q): Query<ModelsQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let id = raw_id.trim().trim_start_matches('/');
    if id.is_empty() {
        return MiraError::not_found("model id must not be empty")
            .with_code("model_not_found")
            .into_response_with_cors(&headers);
    }
    let created = Utc::now().timestamp();
    let force = is_truthy_query(q.refresh.as_deref());

    // Check local Splash discovered models (TTL-cached coalesced async scan; ?refresh=true forces rescan)
    let _ = state.arbiter.refresh_models_async(force).await;
    if let Some(spec) = state.arbiter.lookup_spec_cached(id) {
        return json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "id": spec.model_id,
                "object": "model",
                "created": created,
                "owned_by": "splash",
            }),
        );
    }

    // Check exposed Colab VLM models (zero I/O)
    for colab_model in state.colab.exposed_vlm_models() {
        let unprefixed = colab_model
            .id
            .strip_prefix("colab/")
            .unwrap_or(&colab_model.id);
        if colab_model.id == id || unprefixed == id {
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
            return json_with_cors(&headers, StatusCode::OK, entry);
        }
    }

    // Unknown-model miss: rescan once if we haven't already forced a refresh above
    if !force && let Some(spec) = state.arbiter.resolve_spec_async(id).await {
        return json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "id": spec.model_id,
                "object": "model",
                "created": created,
                "owned_by": "splash",
            }),
        );
    }

    MiraError::not_found(format!("model '{id}' not found"))
        .with_code("model_not_found")
        .with_hint("Call GET /v1/models to list available local and Colab models")
        .into_response_with_cors(&headers)
}

pub(crate) async fn api_list_models(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ModelsQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let force = is_truthy_query(q.refresh.as_deref());
    let models = state.arbiter.model_snapshots_async(force).await;
    let cfg_snap = state.cfg_snapshot();
    let max_hot = cfg_snap.llm.max_hot;
    let default_model = cfg_snap
        .llm
        .default_model
        .filter(|m| models.iter().any(|snap| snap.model_id == *m))
        .or_else(|| state.arbiter.default_model_cached());
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "default_model": default_model,
            "max_hot": max_hot,
            "gpu_share": state.arbiter.gpu_share(),
            "models": models,
        }),
    )
}

fn persist_default_model_atomic(
    cfg_snapshot: &crate::config::MiraConfig,
    path: &StdPath,
    default_model: &str,
) -> Result<()> {
    let mut root: toml::Table = if path.exists() {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config at {}", path.display()))?;
        toml::from_str(&raw)
            .with_context(|| format!("failed to parse existing TOML at {}", path.display()))?
    } else {
        match toml::Value::try_from(cfg_snapshot).context("failed to encode config")? {
            toml::Value::Table(t) => t,
            _ => toml::Table::new(),
        }
    };

    let llm_tbl = root
        .entry("llm".to_string())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    if let toml::Value::Table(tbl) = llm_tbl {
        tbl.insert(
            "default_model".to_string(),
            toml::Value::String(default_model.to_string()),
        );
    }

    let serialized =
        toml::to_string_pretty(&root).context("failed to serialize updated mira.toml")?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create config dir {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("mira.toml");
    let tmp_path = path.with_file_name(format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        &Uuid::new_v4().to_string()[..8]
    ));
    let write_res = (|| -> Result<()> {
        let mut file = fs::File::create(&tmp_path)
            .with_context(|| format!("failed to create temp config {}", tmp_path.display()))?;
        file.write_all(serialized.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Validate that `model_id` exists and is runnable on local Splash, then atomically persist
/// `[llm].default_model` into `mira.toml` (rolling back on error; never silently falling back).
pub(crate) async fn api_set_default_model(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let parsed: DefaultModelBody = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return MiraError::bad_request(
                "invalid request body: expected JSON {\"model_id\": \"<id>\"}",
            )
            .with_code("invalid_default_model")
            .into_response_with_cors(&headers);
        }
    };
    let requested = parsed.model_id.trim();
    if requested.is_empty() {
        return MiraError::bad_request("model_id must not be empty")
            .with_code("invalid_default_model")
            .into_response_with_cors(&headers);
    }

    let Some(spec) = state.arbiter.resolve_spec_async(requested).await else {
        return MiraError::not_found(format!(
            "model '{requested}' not found among runnable local Splash models"
        ))
        .with_code("model_not_found")
        .with_hint("Call GET /api/models to list runnable local models before setting default")
        .into_response_with_cors(&headers);
    };

    if !StdPath::new(&spec.model_dir).exists() {
        return MiraError::bad_request(format!(
            "model '{}' weight path '{}' is missing on disk; refusing to set non-runnable default",
            spec.model_id, spec.model_dir
        ))
        .with_code("model_not_runnable")
        .into_response_with_cors(&headers);
    }

    let canonical_id = spec.model_id.clone();
    let _persist_guard = state.config_write_lock.lock().await;
    let prev_default = state.cfg_snapshot().llm.default_model;
    let cfg_snap = state.cfg_snapshot();
    let cfg_path = state.config_path.clone();
    let canonical_for_io = canonical_id.clone();

    let persist_res = tokio::task::spawn_blocking(move || {
        persist_default_model_atomic(&cfg_snap, &cfg_path, &canonical_for_io)
    })
    .await;

    match persist_res {
        Ok(Ok(())) => {
            state.config.write().unwrap().llm.default_model = Some(canonical_id.clone());
        }
        Ok(Err(err)) => {
            // Rollback invariant: state.config was NOT mutated on disk failure!
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to persist default_model to mira.toml (rolled back): {err}"),
            );
        }
        Err(err) => {
            return json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("default_model persistence task failed (rolled back): {err}"),
            );
        }
    }
    drop(_persist_guard);

    state.telemetry.refresh_widget_snapshot_now().await;

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "default_model": canonical_id,
            "previous_default_model": prev_default,
            "persisted": true,
        }),
    )
}

pub(crate) async fn api_model_action(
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
                if let Err(err) = state
                    .persist_pinned_models_serialized(pinned_list.clone())
                    .await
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

pub(crate) async fn api_get_gpu_share(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "gpu_share": state.arbiter.gpu_share(),
        }),
    )
}

pub(crate) async fn api_set_gpu_share(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let parsed: GpuShareBody = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return MiraError::bad_request(
                "invalid request body: expected JSON {\"gpu_share\": <50..=100>}",
            )
            .with_code("invalid_gpu_share")
            .into_response_with_cors(&headers);
        }
    };
    if !(50..=100).contains(&parsed.gpu_share) {
        return MiraError::bad_request(format!(
            "gpu_share must be between 50 and 100 (got {})",
            parsed.gpu_share
        ))
        .with_code("invalid_gpu_share")
        .into_response_with_cors(&headers);
    }
    let percent = parsed.gpu_share as u8;
    let applied = match state.arbiter.set_gpu_share(percent).await {
        Ok(res) => res,
        Err(err) => {
            return MiraError::bad_request(err.to_string())
                .with_code("invalid_gpu_share")
                .into_response_with_cors(&headers);
        }
    };
    let persisted = match state.persist_llm_gpu_share_serialized(percent).await {
        Ok(()) => true,
        Err(err) => {
            tracing::warn!(error = %err, "failed to persist llm.gpu_share to mira.toml");
            false
        }
    };
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "gpu_share": applied.gpu_share,
            "applied": applied.applied,
            "skipped": applied.skipped,
            "failed": applied.failed,
            "persisted": persisted,
        }),
    )
}

#[cfg(test)]
mod tests {
    use std::fs;

    use axum::http::StatusCode;
    use uuid::Uuid;

    use crate::config::MiraConfig;
    use crate::discovery::ModelSpec;
    use crate::gateway::{build_router, tests::make_test_state};

    #[tokio::test]
    async fn set_default_model_validates_runnability_persists_atomically_and_rolls_back_on_error() {
        let dir = std::env::temp_dir().join(format!("mira-default-model-{}", Uuid::new_v4()));
        let model_a_dir = dir.join("models").join("acme").join("Model-A");
        let model_b_dir = dir.join("models").join("acme").join("Model-B");
        fs::create_dir_all(&model_a_dir).unwrap();
        fs::create_dir_all(&model_b_dir).unwrap();
        fs::write(model_a_dir.join("config.json"), "{}").unwrap();
        fs::write(model_b_dir.join("config.json"), "{}").unwrap();

        let cfg_path = dir.join("mira.toml");
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "def-model-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        cfg.llm.default_model = Some("acme/Model-A".to_string());
        fs::write(&cfg_path, toml::to_string_pretty(&cfg).unwrap()).unwrap();

        let state = make_test_state(&dir, cfg.clone(), cfg_path.clone(), None);
        let mut specs = std::collections::BTreeMap::new();
        specs.insert(
            "acme/Model-A".to_string(),
            ModelSpec {
                model_id: "acme/Model-A".to_string(),
                port: 18201,
                model_dir: model_a_dir.to_string_lossy().into_owned(),
                ..Default::default()
            },
        );
        specs.insert(
            "acme/Model-B".to_string(),
            ModelSpec {
                model_id: "acme/Model-B".to_string(),
                port: 18202,
                model_dir: model_b_dir.to_string_lossy().into_owned(),
                ..Default::default()
            },
        );
        state.arbiter.set_test_catalog(
            specs,
            vec!["acme/Model-A".to_string(), "acme/Model-B".to_string()],
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");
        let key = &cfg.server.api_key;

        // 1) Unknown model rejected with 404 (never silently falls back!)
        let not_found = client
            .post(format!("{base}/api/models/default"))
            .bearer_auth(key)
            .json(&serde_json::json!({ "model_id": "acme/Does-Not-Exist" }))
            .send()
            .await
            .unwrap();
        assert_eq!(not_found.status(), StatusCode::NOT_FOUND);

        // 2) Valid runnable model persists atomically to mira.toml and reflects in GET /api/models
        let set_ok: serde_json::Value = client
            .post(format!("{base}/api/models/default"))
            .bearer_auth(key)
            .json(&serde_json::json!({ "model_id": "acme/Model-B" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(set_ok["ok"], true);
        assert_eq!(set_ok["default_model"], "acme/Model-B");
        assert_eq!(set_ok["previous_default_model"], "acme/Model-A");
        assert_eq!(set_ok["persisted"], true);

        let reloaded = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(reloaded.llm.default_model.as_deref(), Some("acme/Model-B"));
        assert_eq!(reloaded.server.api_key, "def-model-key");

        let list_after: serde_json::Value = client
            .get(format!("{base}/api/models"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(list_after["default_model"], "acme/Model-B");

        // 3) Broken config path (directory instead of file) fails and rolls back state.config!
        fs::remove_file(&cfg_path).unwrap();
        fs::create_dir_all(&cfg_path).unwrap();
        let err_res = client
            .post(format!("{base}/api/models/default"))
            .bearer_auth(key)
            .json(&serde_json::json!({ "model_id": "acme/Model-A" }))
            .send()
            .await
            .unwrap();
        assert_eq!(err_res.status(), StatusCode::INTERNAL_SERVER_ERROR);

        let list_rolled_back: serde_json::Value = client
            .get(format!("{base}/api/models"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            list_rolled_back["default_model"], "acme/Model-B",
            "in-memory default_model must roll back on persistence failure"
        );

        server.abort();
        let _ = fs::remove_dir_all(&dir);
    }
}
