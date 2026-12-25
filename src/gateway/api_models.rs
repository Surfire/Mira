use std::path::Path as StdPath;
use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use chrono::Utc;
use serde::Deserialize;

use crate::nodes::{self, MAC_LOCAL_ID};

use super::AppState;
use super::api_system::RefreshQuery;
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

pub(crate) async fn v1_models(
    State(state): State<Arc<AppState>>,
    Query(q): Query<RefreshQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let force = q.force();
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
    // Zero-I/O cache lookup: aggregate enabled OpenAI-compatible cloud provider models
    let cfg_snap = state.cfg_snapshot();
    let cloud_store = state.cloud_providers();
    for (provider_id, node_cfg) in nodes::enabled_openai_provider_nodes(&cfg_snap) {
        let label = node_cfg
            .label
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| provider_id.clone());
        for upstream_model in cloud_store.effective_models(&provider_id) {
            let full_id = format!("{provider_id}/{upstream_model}");
            data.push(serde_json::json!({
                "id": full_id,
                "object": "model",
                "created": created,
                "owned_by": provider_id,
                "node": provider_id,
                "source": "cloud",
                "is_cloud": true,
                "upstream_model": upstream_model,
                "provider_label": label,
            }));
        }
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
    Query(q): Query<RefreshQuery>,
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
    let force = q.force();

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

    // Check exposed cloud provider models (<provider_id>/<upstream_model_id>, zero I/O)
    if let Some((prefix, rest)) = id.split_once('/') {
        let upstream = rest.trim();
        let cfg_snap = state.cfg_snapshot();
        if !upstream.is_empty()
            && let Some((provider_id, node_cfg)) =
                nodes::openai_provider_node_by_id(&cfg_snap, prefix)
        {
            let exposed = state.cloud_providers().effective_models(&provider_id);
            if exposed.is_empty() || exposed.iter().any(|m| m == upstream) {
                let label = node_cfg
                    .label
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| provider_id.clone());
                return json_with_cors(
                    &headers,
                    StatusCode::OK,
                    serde_json::json!({
                        "id": format!("{provider_id}/{upstream}"),
                        "object": "model",
                        "created": created,
                        "owned_by": provider_id,
                        "node": provider_id,
                        "source": "cloud",
                        "is_cloud": true,
                        "upstream_model": upstream,
                        "provider_label": label,
                    }),
                );
            }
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
        .with_hint("Call GET /v1/models to list available local, Colab, and cloud models")
        .into_response_with_cors(&headers)
}

pub(crate) async fn api_list_models(
    State(state): State<Arc<AppState>>,
    Query(q): Query<RefreshQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let force = q.force();
    let snapshot = state.telemetry.display_snapshot(force).await;
    let (effective_gpu_share, gpu_share_mixed) = snapshot.gpu_share_observation();
    let cfg_snap = state.cfg_snapshot();
    let max_hot = cfg_snap.llm.max_hot;
    let default_model = state.arbiter.lookup_default_cached();

    let mut all_models: Vec<serde_json::Value> = snapshot
        .models
        .iter()
        .map(|m| {
            let mut v = serde_json::to_value(m).unwrap_or_default();
            if let Some(obj) = v.as_object_mut() {
                obj.insert("node".to_string(), serde_json::json!(MAC_LOCAL_ID));
                obj.insert("source".to_string(), serde_json::json!("local"));
                obj.insert("is_cloud".to_string(), serde_json::json!(false));
                obj.insert("owned_by".to_string(), serde_json::json!("splash"));
            }
            v
        })
        .collect();

    let cloud_store = state.cloud_providers();
    let mut cloud_models: Vec<serde_json::Value> = Vec::new();
    for (provider_id, node_cfg) in nodes::enabled_openai_provider_nodes(&cfg_snap) {
        let label = node_cfg
            .label
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| provider_id.clone());
        for upstream_model in cloud_store.effective_models(&provider_id) {
            let full_id = format!("{provider_id}/{upstream_model}");
            let entry = serde_json::json!({
                "model_id": full_id,
                "id": full_id,
                "upstream_model": upstream_model,
                "node": provider_id,
                "owned_by": provider_id,
                "provider_label": label,
                "source": "cloud",
                "is_cloud": true,
                "service": "openai_provider",
                "family": label,
                "state": "ready",
                "is_default": false,
                "pinned": false,
                "inflight": 0,
            });
            cloud_models.push(entry.clone());
            all_models.push(entry);
        }
    }

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "default_model": default_model,
            "max_hot": max_hot,
            "gpu_share": state.arbiter.gpu_share(),
            "effective_gpu_share": effective_gpu_share,
            "gpu_share_mixed": gpu_share_mixed,
            "models": all_models,
            "cloud_models": cloud_models,
            "sampled_at": snapshot.ts,
        }),
    )
}

/// Validate that `model_id` exists and is runnable on local Splash, atomically persist
/// `[llm].default_model` into `mira.toml`, and update live `Arbiter` + `AppState.config`
/// ONLY after disk persistence succeeds (rolling back on error; never silently falling back).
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
    let prev_default = state.arbiter.default_model_cached();
    let cfg_snap = state.cfg_snapshot();
    let cfg_path = state.config_path.clone();
    let arbiter_ref = Arc::clone(&state.arbiter);
    let canonical_for_io = canonical_id.clone();

    let persist_res = tokio::task::spawn_blocking(move || {
        arbiter_ref.set_default_model_persisted(&canonical_for_io, &cfg_snap, &cfg_path)
    })
    .await;

    match persist_res {
        Ok(Ok(_)) => {
            state.config.write().unwrap().llm.default_model = Some(canonical_id.clone());
        }
        Ok(Err(err)) => {
            // Rollback invariant: neither Arbiter nor state.config was mutated on disk failure!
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
    Query(q): Query<RefreshQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let snapshot = state.telemetry.display_snapshot(q.force()).await;
    let (effective_gpu_share, gpu_share_mixed) = snapshot.gpu_share_observation();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "ok": true,
            "gpu_share": state.arbiter.gpu_share(),
            "effective_gpu_share": effective_gpu_share,
            "gpu_share_mixed": gpu_share_mixed,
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
    // Serialize with any older in-flight sample before acknowledging the mutation.
    state.telemetry.collect_once().await;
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
    use std::sync::Arc;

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

        let arbiter_ref = Arc::clone(&state.arbiter);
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
        assert_eq!(
            arbiter_ref.default_model_cached().as_deref(),
            Some("acme/Model-B"),
            "Arbiter live default_model must update immediately (no split-brain)"
        );
        let models_arr = list_after["models"].as_array().unwrap();
        assert_eq!(
            models_arr
                .iter()
                .find(|m| m["model_id"] == "acme/Model-B")
                .unwrap()["is_default"],
            true
        );
        assert_eq!(
            models_arr
                .iter()
                .find(|m| m["model_id"] == "acme/Model-A")
                .unwrap()["is_default"],
            false
        );

        // 3) Broken config path (directory instead of file) fails and rolls back BOTH Arbiter & state.config!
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

        assert_eq!(
            arbiter_ref.default_model_cached().as_deref(),
            Some("acme/Model-B"),
            "Arbiter default_model must roll back on persistence failure"
        );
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
