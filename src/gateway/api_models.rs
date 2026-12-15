use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use chrono::Utc;
use serde::Deserialize;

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
    let max_hot = state.cfg_snapshot().llm.max_hot;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "default_model": state.arbiter.default_model_cached(),
            "max_hot": max_hot,
            "gpu_share": state.arbiter.gpu_share(),
            "models": models,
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
