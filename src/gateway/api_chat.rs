use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;
use chrono::Utc;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::ledger::{ChatSessionMetaPatch, ChatSessionRecord, validate_safe_job_id};

use super::auth::{json_error, json_with_cors};
use super::{AppState, MiraError};

const MAX_SESSION_TURNS_BYTES: usize = 8 * 1024 * 1024;
const MAX_IMPORT_SESSIONS: usize = 100;
const MAX_TITLE_CHARS: usize = 160;
const MAX_PREVIEW_CHARS: usize = 140;

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ChatSessionsListQuery {
    #[serde(default)]
    pub q: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatSessionUpsertRequest {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub compare_model_id: String,
    #[serde(default)]
    pub pinned: bool,
    pub turns: Vec<Value>,
    #[serde(default)]
    pub expected_updated_at_ms: Option<i64>,
    #[serde(default)]
    pub created_at_ms: Option<i64>,
    #[serde(default)]
    pub updated_at_ms: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatSessionImportItem {
    pub id: String,
    #[serde(flatten)]
    pub payload: ChatSessionUpsertRequest,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatSessionImportRequest {
    pub sessions: Vec<ChatSessionImportItem>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatSessionPatchRequest {
    #[serde(default)]
    pub expected_updated_at_ms: Option<i64>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub pinned: Option<bool>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub compare_model_id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ChatDeleteQuery {
    #[serde(default)]
    expected_updated_at_ms: Option<i64>,
}

fn truncate_chars(raw: &str, max_chars: usize) -> String {
    raw.trim().chars().take(max_chars).collect()
}

fn session_json(headers: &HeaderMap, data: Value) -> Response {
    let mut response = json_with_cors(headers, StatusCode::OK, data);
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn session_error(headers: &HeaderMap) -> Response {
    MiraError::service_unavailable("Chat history is unavailable")
        .with_code("chat_history_unavailable")
        .into_response_with_cors(headers)
}

fn write_response(
    headers: &HeaderMap,
    result: anyhow::Result<bool>,
    conditional: bool,
    data: Value,
) -> Response {
    match result {
        Ok(true) => session_json(headers, data),
        Ok(false) if conditional => MiraError::from_status(
            StatusCode::CONFLICT,
            "Session changed or was deleted. Reopen it before saving.",
        )
        .with_code("chat_session_conflict")
        .into_response_with_cors(headers),
        Ok(false) => json_error(headers, StatusCode::NOT_FOUND, "chat session not found"),
        Err(_) => session_error(headers),
    }
}

fn next_version(previous: i64) -> i64 {
    Utc::now()
        .timestamp_millis()
        .max(previous.saturating_add(1))
}

fn extract_preview_from_turns(turns: &[Value]) -> String {
    for turn in turns.iter().rev() {
        let txt = turn
            .get("text")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if !txt.is_empty() {
            let one_line: String = txt.split_whitespace().collect::<Vec<_>>().join(" ");
            return truncate_chars(&one_line, MAX_PREVIEW_CHARS);
        }
    }
    String::new()
}

fn build_session_record(
    id: String,
    req: ChatSessionUpsertRequest,
) -> Result<ChatSessionRecord, MiraError> {
    if !validate_safe_job_id(&id) {
        return Err(MiraError::bad_request("invalid session id"));
    }
    if req.turns.iter().any(|turn| {
        !matches!(
            turn.get("role").and_then(Value::as_str),
            Some("user" | "assistant")
        ) || !turn.get("text").is_some_and(Value::is_string)
            || turn.get("fullImage").is_some()
    }) {
        return Err(MiraError::bad_request("invalid chat turn"));
    }
    let turns_json = serde_json::to_string(&req.turns)
        .map_err(|_| MiraError::bad_request("invalid chat history"))?;
    if turns_json.len() > MAX_SESSION_TURNS_BYTES {
        return Err(MiraError::from_status(
            StatusCode::PAYLOAD_TOO_LARGE,
            "chat session payload exceeds 8 MiB limit",
        ));
    }
    let now_ms = Utc::now().timestamp_millis();
    let updated = req
        .updated_at_ms
        .filter(|&v| v > 0)
        .unwrap_or(now_ms)
        .min(now_ms);
    let created = req
        .created_at_ms
        .filter(|&v| v > 0)
        .unwrap_or(updated)
        .min(updated);
    let turn_count = req.turns.len() as i64;
    let preview = extract_preview_from_turns(&req.turns);

    Ok(ChatSessionRecord {
        id,
        title: truncate_chars(&req.title, MAX_TITLE_CHARS),
        model_id: truncate_chars(&req.model_id, 200),
        compare_model_id: truncate_chars(&req.compare_model_id, 200),
        pinned: req.pinned,
        turns_json,
        turn_count,
        preview,
        created_at_ms: created,
        updated_at_ms: updated,
    })
}

pub(crate) async fn api_list_chat_sessions(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ChatSessionsListQuery>,
    headers: HeaderMap,
) -> Response {
    let sessions = tokio::task::spawn_blocking(move || {
        state
            .ledger
            .list_chat_sessions(query.limit.unwrap_or(200), query.q.as_deref())
    })
    .await;
    match sessions {
        Ok(Ok(rows)) => session_json(&headers, json!({ "sessions": rows })),
        _ => session_error(&headers),
    }
}

pub(crate) async fn api_get_chat_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !validate_safe_job_id(&id) {
        return json_error(&headers, StatusCode::BAD_REQUEST, "invalid session id");
    }
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Option<Value>> {
        let Some(rec) = state.ledger.get_chat_session(&id)? else {
            return Ok(None);
        };
        // A corrupt history must not be presented as a new empty session.
        let turns: Vec<Value> = serde_json::from_str(&rec.turns_json)?;
        let mut session = serde_json::to_value(&rec)?;
        session["turns"] = Value::Array(turns);
        Ok(Some(session))
    })
    .await;
    match result {
        Ok(Ok(Some(session))) => session_json(&headers, json!({ "session": session })),
        Ok(Ok(None)) => json_error(&headers, StatusCode::NOT_FOUND, "chat session not found"),
        _ => session_error(&headers),
    }
}

pub(crate) async fn api_upsert_chat_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(req): Json<ChatSessionUpsertRequest>,
) -> Response {
    let expected = req.expected_updated_at_ms;
    let mut rec = match build_session_record(id, req) {
        Ok(r) => r,
        Err(err) => return err.into_response_with_cors(&headers),
    };
    rec.updated_at_ms = next_version(expected.unwrap_or_default());
    let data = json!({ "ok": true, "session": rec });
    write_response(
        &headers,
        state.ledger.save_chat_session(rec, expected).await,
        expected.is_some(),
        data,
    )
}

pub(crate) async fn api_patch_chat_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(req): Json<ChatSessionPatchRequest>,
) -> Response {
    if !validate_safe_job_id(&id) {
        return json_error(&headers, StatusCode::BAD_REQUEST, "invalid session id");
    }
    let conditional = req.expected_updated_at_ms.is_some();
    let updated = next_version(req.expected_updated_at_ms.unwrap_or_default());
    let patch = ChatSessionMetaPatch {
        title: req.title.map(|t| truncate_chars(&t, MAX_TITLE_CHARS)),
        pinned: req.pinned,
        model_id: req.model_id.map(|m| truncate_chars(&m, 200)),
        compare_model_id: req.compare_model_id.map(|m| truncate_chars(&m, 200)),
        expected_updated_at_ms: req.expected_updated_at_ms,
        updated_at_ms: updated,
    };
    write_response(
        &headers,
        state.ledger.patch_chat_session_meta(id, patch).await,
        conditional,
        json!({ "ok": true, "session": {"updated_at_ms": updated} }),
    )
}

pub(crate) async fn api_delete_chat_session(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(query): Query<ChatDeleteQuery>,
    headers: HeaderMap,
) -> Response {
    if !validate_safe_job_id(&id) {
        return json_error(&headers, StatusCode::BAD_REQUEST, "invalid session id");
    }
    let expected = query.expected_updated_at_ms;
    write_response(
        &headers,
        state.ledger.delete_chat_session(id, expected).await,
        expected.is_some(),
        json!({ "ok": true, "deleted": true }),
    )
}

pub(crate) async fn api_import_chat_sessions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatSessionImportRequest>,
) -> Response {
    let count = req.sessions.len();
    if count > MAX_IMPORT_SESSIONS {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "at most 100 sessions per import",
        );
    }
    let mut records = Vec::with_capacity(count);
    for item in req.sessions {
        match build_session_record(item.id, item.payload) {
            Ok(record) => records.push(record),
            Err(err) => return err.into_response_with_cors(&headers),
        }
    }
    match state.ledger.import_chat_sessions_if_missing(records).await {
        Ok(imported) => session_json(
            &headers,
            json!({"ok": true, "imported": imported, "skipped": count - imported}),
        ),
        Err(_) => session_error(&headers),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn preview_extracts_latest_non_empty_turn_collapsed() {
        let turns = vec![
            json!({"role": "user", "text": "Hello   world\nline two"}),
            json!({"role": "assistant", "text": "   "}),
        ];
        assert_eq!(extract_preview_from_turns(&turns), "Hello world line two");
    }

    #[tokio::test]
    async fn chat_sessions_protect_history_during_import_update_and_delete() -> anyhow::Result<()> {
        use crate::config::MiraConfig;
        use crate::gateway::{build_router, tests::make_test_state};

        let dir = std::env::temp_dir().join(format!("mira-chat-{}", uuid::Uuid::new_v4()));
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.display().to_string();
        cfg.storage.outputs_dir = dir.join("outputs").display().to_string();
        cfg.llm.models_root = dir.join("models").display().to_string();
        cfg.llm.hf_cache = dir.join("hf").display().to_string();
        let key = "test-session-key";
        cfg.server.api_key = key.into();
        let state = make_test_state(&dir, cfg, dir.join("mira.toml"), None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let base = format!("http://{}/api/chat/sessions", listener.local_addr()?);
        let srv = tokio::spawn(async move { axum::serve(listener, build_router(state)).await });
        let client = reqwest::Client::builder().no_proxy().build()?;
        let url = format!("{base}/s_one");
        let import = format!("{base}/import");
        let turn = json!({"role":"user","text":"Hello","thumb":null});
        let legacy = json!({"id":"s_one","turns":[turn],"updated_at_ms":1000});
        assert_eq!(
            client.get(&base).send().await?.status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            client.put(&url).json(&legacy).send().await?.status(),
            StatusCode::UNAUTHORIZED
        );

        let invalid = json!({"sessions":[legacy,{"id":"../invalid","turns":[]}]});
        assert_eq!(
            client
                .post(&import)
                .bearer_auth(key)
                .json(&invalid)
                .send()
                .await?
                .status(),
            StatusCode::BAD_REQUEST
        );
        for imported in [1, 0] {
            let result: Value = client
                .post(&import)
                .bearer_auth(key)
                .json(&json!({"sessions":[legacy]}))
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            assert_eq!(result["imported"], imported);
            assert_eq!(result["skipped"], 1 - imported);
        }
        let listed = client
            .get(&base)
            .bearer_auth(key)
            .send()
            .await?
            .error_for_status()?;
        assert_eq!(listed.headers()[header::CACHE_CONTROL], "no-store");
        let list: Value = listed.json().await?;
        let summary = &list["sessions"][0];
        assert_eq!(summary["turn_count"], 1);
        assert!(summary.get("turns_json").is_none() && summary.get("turns").is_none());

        let patch = json!({"pinned":true,"expected_updated_at_ms":1000});
        let patched: Value = client
            .patch(&url)
            .bearer_auth(key)
            .json(&patch)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let version = patched["session"]["updated_at_ms"].as_i64().unwrap();
        assert!(version > 1000);
        // Optional expected_updated_at_ms still rejects stale writes with 409 Conflict.
        let stale = json!({"turns":[],"expected_updated_at_ms":1000});
        for write in [
            client.put(&url).json(&stale),
            client.patch(&url).json(&patch),
            client.delete(format!("{url}?expected_updated_at_ms=1000")),
        ] {
            assert_eq!(
                write.bearer_auth(key).send().await?.status(),
                StatusCode::CONFLICT
            );
        }
        let detail: Value = client
            .get(&url)
            .bearer_auth(key)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        assert_eq!(detail["session"]["turns"], json!([turn]));
        assert_eq!(detail["session"]["pinned"], true);

        // Omitting expected_updated_at_ms performs clean last-write-wins PUT, PATCH, and DELETE.
        let write = json!({"title":"Updated","turns":[turn,{"role":"assistant","text":"Hi"}]});
        let saved: Value = client
            .put(&url)
            .bearer_auth(key)
            .json(&write)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let latest = saved["session"]["updated_at_ms"].as_i64().unwrap();
        assert!(latest >= version);
        assert_eq!(saved["session"]["turn_count"], 2);
        let repatched: Value = client
            .patch(&url)
            .bearer_auth(key)
            .json(&json!({"title":"Renamed"}))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        assert!(repatched["session"]["updated_at_ms"].as_i64().unwrap() >= latest);
        client
            .delete(&url)
            .bearer_auth(key)
            .send()
            .await?
            .error_for_status()?;
        assert_eq!(
            client.delete(&url).bearer_auth(key).send().await?.status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            client
                .patch(&url)
                .bearer_auth(key)
                .json(&json!({"pinned":false}))
                .send()
                .await?
                .status(),
            StatusCode::NOT_FOUND
        );
        let late = json!({"expected_updated_at_ms": latest, "turns":[turn]});
        assert_eq!(
            client
                .put(&url)
                .bearer_auth(key)
                .json(&late)
                .send()
                .await?
                .status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            client.get(&url).bearer_auth(key).send().await?.status(),
            StatusCode::NOT_FOUND
        );
        srv.abort();
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
