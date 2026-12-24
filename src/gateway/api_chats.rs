use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Deserializer};

use crate::ledger::{
    ChatMessageCreate, ChatMessagePatch, ChatMessageRecord, ChatSessionCreate, ChatSessionPatch,
    ChatSessionWithMessages, active_branch_messages, validate_safe_chat_id,
};

use super::AppState;
use super::auth::{check_access, cors_headers, json_with_cors};
use super::error::MiraError;

fn deserialize_double_option<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Deserialize::deserialize(deserializer).map(Some)
}

#[derive(Debug, Deserialize)]
pub(crate) struct ListChatsQuery {
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ExportChatQuery {
    #[serde(default = "default_export_format")]
    format: String,
}

fn default_export_format() -> String {
    "json".to_string()
}

#[derive(Debug, Deserialize)]
pub(crate) struct CreateChatMessageInput {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    parent_id: Option<String>,
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    metrics: Option<String>,
    #[serde(default)]
    compare_json: Option<String>,
    #[serde(default)]
    thumb_data: Option<String>,
    #[serde(default)]
    error_json: Option<String>,
    #[serde(default)]
    created_at: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
pub(crate) struct CreateChatRequest {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    title: String,
    #[serde(default)]
    system_prompt: String,
    #[serde(default)]
    active_leaf_id: Option<String>,
    #[serde(default)]
    model_a: Option<String>,
    #[serde(default)]
    model_b: Option<String>,
    #[serde(default)]
    pinned: bool,
    #[serde(default)]
    created_at: Option<String>,
    #[serde(default)]
    updated_at: Option<String>,
    #[serde(default)]
    messages: Vec<CreateChatMessageInput>,
}

#[derive(Debug, Deserialize, Default)]
pub(crate) struct UpdateChatRequest {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    active_leaf_id: Option<Option<String>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    model_a: Option<Option<String>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    model_b: Option<Option<String>>,
    #[serde(default)]
    pinned: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AppendMessageRequest {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    parent_id: Option<String>,
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    metrics: Option<String>,
    #[serde(default)]
    compare_json: Option<String>,
    #[serde(default)]
    thumb_data: Option<String>,
    #[serde(default)]
    error_json: Option<String>,
    #[serde(default = "default_true")]
    set_active_leaf: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize, Default)]
pub(crate) struct UpdateMessageRequest {
    #[serde(default)]
    content: Option<String>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    reasoning: Option<Option<String>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    model: Option<Option<String>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    metrics: Option<Option<String>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    compare_json: Option<Option<String>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    error_json: Option<Option<String>>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ForkChatRequest {
    node_id: String,
    #[serde(default)]
    title: Option<String>,
}

fn validate_role(role: &str) -> Result<String, MiraError> {
    let norm = role.trim().to_ascii_lowercase();
    if matches!(norm.as_str(), "user" | "assistant" | "system") {
        Ok(norm)
    } else {
        Err(MiraError::bad_request(format!(
            "invalid message role '{role}'; expected user, assistant, or system"
        )))
    }
}

fn validate_optional_id(id: Option<&str>, field: &str) -> Result<Option<String>, MiraError> {
    match id.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(v) if validate_safe_chat_id(v) => Ok(Some(v.to_string())),
        Some(_) => Err(MiraError::bad_request(format!(
            "invalid {field}: must be 1..=128 ASCII alphanumeric, '-', or '_' characters"
        ))),
    }
}

fn validate_required_id(id: &str, field: &str) -> Result<String, MiraError> {
    let trimmed = id.trim();
    if validate_safe_chat_id(trimmed) {
        Ok(trimmed.to_string())
    } else {
        Err(MiraError::bad_request(format!(
            "invalid {field}: must be 1..=128 ASCII alphanumeric, '-', or '_' characters"
        )))
    }
}

fn sanitize_filename_slug(title: &str, fallback_id: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() {
        fallback_id.to_string()
    } else {
        slug
    }
}

fn format_markdown_export(data: &ChatSessionWithMessages) -> String {
    let mut out = String::new();
    let title = if data.session.title.trim().is_empty() {
        "Untitled Chat"
    } else {
        data.session.title.trim()
    };
    out.push_str(&format!("# {title}\n\n"));
    out.push_str(&format!("- Session ID: `{}`\n", data.session.id));
    out.push_str(&format!("- Updated: {}\n", data.session.updated_at));
    if let Some(ref model_a) = data.session.model_a
        && !model_a.is_empty()
    {
        out.push_str(&format!("- Model: `{model_a}`\n"));
    }
    if !data.session.system_prompt.trim().is_empty() {
        out.push_str(&format!(
            "\n> **System Prompt**: {}\n",
            data.session.system_prompt.trim()
        ));
    }
    out.push('\n');

    let path = active_branch_messages(&data.messages, data.session.active_leaf_id.as_deref());
    for msg in path {
        let heading = match msg.role.as_str() {
            "user" => "## User".to_string(),
            "assistant" => match msg.model.as_deref().filter(|s| !s.is_empty()) {
                Some(model) => format!("## Assistant ({model})"),
                None => "## Assistant".to_string(),
            },
            other => format!("## {other}"),
        };
        out.push_str(&heading);
        out.push_str("\n\n");
        if let Some(ref reasoning) = msg.reasoning
            && !reasoning.trim().is_empty()
        {
            out.push_str("<details>\n<summary>Reasoning</summary>\n\n");
            out.push_str(reasoning.trim());
            out.push_str("\n\n</details>\n\n");
        }
        if !msg.content.is_empty() {
            out.push_str(&msg.content);
            out.push_str("\n\n");
        }
    }
    out
}

fn format_text_export(data: &ChatSessionWithMessages) -> String {
    let mut out = String::new();
    let title = if data.session.title.trim().is_empty() {
        "Untitled Chat"
    } else {
        data.session.title.trim()
    };
    out.push_str(&format!("Title: {title}\n"));
    out.push_str(&format!("Session: {}\n", data.session.id));
    out.push_str(&format!("Updated: {}\n", data.session.updated_at));
    if !data.session.system_prompt.trim().is_empty() {
        out.push_str(&format!(
            "System Prompt: {}\n",
            data.session.system_prompt.trim()
        ));
    }
    out.push_str("\n----------------------------------------\n\n");

    let path = active_branch_messages(&data.messages, data.session.active_leaf_id.as_deref());
    for msg in path {
        let label = match msg.role.as_str() {
            "user" => "User".to_string(),
            "assistant" => match msg.model.as_deref().filter(|s| !s.is_empty()) {
                Some(model) => format!("Assistant [{model}]"),
                None => "Assistant".to_string(),
            },
            other => other.to_string(),
        };
        out.push_str(&format!("[{label}]\n"));
        if let Some(ref reasoning) = msg.reasoning
            && !reasoning.trim().is_empty()
        {
            out.push_str(&format!("(Reasoning)\n{}\n\n", reasoning.trim()));
        }
        out.push_str(&msg.content);
        out.push_str("\n\n");
    }
    out
}

pub(crate) async fn api_list_chats(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<ListChatsQuery>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let limit = query.limit.unwrap_or(50).clamp(1, 200);
    let offset = query.offset.unwrap_or(0);
    match state
        .ledger
        .list_chat_tree_sessions(query.q.as_deref(), limit, offset)
    {
        Ok(list) => json_with_cors(&headers, StatusCode::OK, serde_json::json!(list)),
        Err(err) => MiraError::from_status(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to list chat sessions: {err}"),
        )
        .into_response_with_cors(&headers),
    }
}

pub(crate) async fn api_create_chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CreateChatRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let id = match validate_optional_id(req.id.as_deref(), "session id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    let active_leaf_id = match validate_optional_id(req.active_leaf_id.as_deref(), "active_leaf_id")
    {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };

    let mut messages = Vec::with_capacity(req.messages.len());
    for m in req.messages {
        let role = match validate_role(&m.role) {
            Ok(r) => r,
            Err(e) => return e.into_response_with_cors(&headers),
        };
        let msg_id = match validate_optional_id(m.id.as_deref(), "message id") {
            Ok(v) => v,
            Err(e) => return e.into_response_with_cors(&headers),
        };
        let parent_id = match validate_optional_id(m.parent_id.as_deref(), "parent_id") {
            Ok(v) => v,
            Err(e) => return e.into_response_with_cors(&headers),
        };
        messages.push(ChatMessageCreate {
            id: msg_id,
            parent_id,
            role,
            content: m.content,
            reasoning: m.reasoning,
            model: m.model,
            metrics: m.metrics,
            compare_json: m.compare_json,
            thumb_data: m.thumb_data,
            error_json: m.error_json,
            created_at: m.created_at,
        });
    }

    let create_req = ChatSessionCreate {
        id,
        title: req.title.trim().chars().take(200).collect(),
        system_prompt: req.system_prompt,
        active_leaf_id,
        model_a: req.model_a.filter(|s| !s.trim().is_empty()),
        model_b: req.model_b.filter(|s| !s.trim().is_empty()),
        pinned: req.pinned,
        created_at: req.created_at,
        updated_at: req.updated_at,
        messages,
    };

    match state.ledger.create_chat_session(create_req).await {
        Ok(created) => {
            let active_path: Vec<String> = active_branch_messages(
                &created.messages,
                created.session.active_leaf_id.as_deref(),
            )
            .into_iter()
            .map(|m| m.id.clone())
            .collect();
            json_with_cors(
                &headers,
                StatusCode::CREATED,
                serde_json::json!({
                    "session": created.session,
                    "messages": created.messages,
                    "active_path": active_path,
                }),
            )
        }
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("UNIQUE constraint failed") {
                MiraError::from_status(
                    StatusCode::CONFLICT,
                    "chat session with this ID already exists",
                )
                .into_response_with_cors(&headers)
            } else {
                MiraError::from_status(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to create chat session: {msg}"),
                )
                .into_response_with_cors(&headers)
            }
        }
    }
}

pub(crate) async fn api_get_chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let id = match validate_required_id(&id, "session id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    match state.ledger.get_chat_tree_session(&id) {
        Ok(Some(data)) => {
            let active_path: Vec<String> =
                active_branch_messages(&data.messages, data.session.active_leaf_id.as_deref())
                    .into_iter()
                    .map(|m| m.id.clone())
                    .collect();
            json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::json!({
                    "session": data.session,
                    "messages": data.messages,
                    "active_path": active_path,
                }),
            )
        }
        Ok(None) => MiraError::not_found(format!("chat session '{id}' not found"))
            .into_response_with_cors(&headers),
        Err(err) => MiraError::from_status(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to load chat session: {err}"),
        )
        .into_response_with_cors(&headers),
    }
}

pub(crate) async fn api_update_chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<UpdateChatRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let id = match validate_required_id(&id, "session id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    let active_leaf_id = match req.active_leaf_id {
        None => None,
        Some(None) => Some(None),
        Some(Some(raw)) => match validate_optional_id(Some(&raw), "active_leaf_id") {
            Ok(v) => Some(v),
            Err(e) => return e.into_response_with_cors(&headers),
        },
    };
    let patch = ChatSessionPatch {
        title: req.title.map(|t| t.trim().chars().take(200).collect()),
        system_prompt: req.system_prompt,
        active_leaf_id,
        model_a: req.model_a.map(|opt| opt.filter(|s| !s.trim().is_empty())),
        model_b: req.model_b.map(|opt| opt.filter(|s| !s.trim().is_empty())),
        pinned: req.pinned,
    };

    match state.ledger.update_chat_session(&id, patch).await {
        Ok(Some(session)) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({ "session": session }),
        ),
        Ok(None) => MiraError::not_found(format!("chat session '{id}' not found"))
            .into_response_with_cors(&headers),
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("active_leaf_id") {
                MiraError::bad_request(msg).into_response_with_cors(&headers)
            } else {
                MiraError::from_status(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to update chat session: {msg}"),
                )
                .into_response_with_cors(&headers)
            }
        }
    }
}

pub(crate) async fn api_delete_chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let id = match validate_required_id(&id, "session id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    match state.ledger.delete_chat_tree_session(&id).await {
        Ok(true) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({ "deleted": true, "id": id }),
        ),
        Ok(false) => MiraError::not_found(format!("chat session '{id}' not found"))
            .into_response_with_cors(&headers),
        Err(err) => MiraError::from_status(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to delete chat session: {err}"),
        )
        .into_response_with_cors(&headers),
    }
}

pub(crate) async fn api_append_chat_message(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<AppendMessageRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let session_id = match validate_required_id(&id, "session id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    let msg_id = match validate_optional_id(req.id.as_deref(), "message id") {
        Ok(v) => v.unwrap_or_default(),
        Err(e) => return e.into_response_with_cors(&headers),
    };
    let parent_id = match validate_optional_id(req.parent_id.as_deref(), "parent_id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    let role = match validate_role(&req.role) {
        Ok(r) => r,
        Err(e) => return e.into_response_with_cors(&headers),
    };

    let rec = ChatMessageRecord {
        id: msg_id,
        session_id,
        parent_id,
        role,
        content: req.content,
        reasoning: req.reasoning,
        model: req.model,
        metrics: req.metrics,
        compare_json: req.compare_json,
        thumb_data: req.thumb_data,
        error_json: req.error_json,
        created_at: String::new(),
    };

    match state
        .ledger
        .append_chat_message(rec, req.set_active_leaf)
        .await
    {
        Ok((message, session)) => json_with_cors(
            &headers,
            StatusCode::CREATED,
            serde_json::json!({
                "message": message,
                "session": session,
            }),
        ),
        Err(err) => {
            let msg = err.to_string();
            if msg.starts_with("session_not_found:") {
                MiraError::not_found(msg).into_response_with_cors(&headers)
            } else if msg.starts_with("invalid_parent_id:") {
                MiraError::bad_request(msg).into_response_with_cors(&headers)
            } else if msg.contains("UNIQUE constraint failed") {
                MiraError::from_status(StatusCode::CONFLICT, "duplicate message id")
                    .into_response_with_cors(&headers)
            } else {
                MiraError::from_status(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to append chat message: {msg}"),
                )
                .into_response_with_cors(&headers)
            }
        }
    }
}

pub(crate) async fn api_update_chat_message(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path((id, msg_id)): Path<(String, String)>,
    Json(req): Json<UpdateMessageRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let session_id = match validate_required_id(&id, "session id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    let message_id = match validate_required_id(&msg_id, "message id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };

    let patch = ChatMessagePatch {
        content: req.content,
        reasoning: req.reasoning,
        model: req.model,
        metrics: req.metrics,
        compare_json: req.compare_json,
        error_json: req.error_json,
    };

    match state
        .ledger
        .update_chat_message(&session_id, &message_id, patch)
        .await
    {
        Ok(Some(message)) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({ "message": message }),
        ),
        Ok(None) => MiraError::not_found(format!(
            "message '{message_id}' not found in session '{session_id}'"
        ))
        .into_response_with_cors(&headers),
        Err(err) => MiraError::from_status(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to update chat message: {err}"),
        )
        .into_response_with_cors(&headers),
    }
}

pub(crate) async fn api_fork_chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<ForkChatRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let session_id = match validate_required_id(&id, "session id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    let node_id = match validate_required_id(&req.node_id, "node_id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };

    match state
        .ledger
        .fork_chat_session(&session_id, &node_id, req.title)
        .await
    {
        Ok(Some(forked)) => {
            let active_path: Vec<String> =
                active_branch_messages(&forked.messages, forked.session.active_leaf_id.as_deref())
                    .into_iter()
                    .map(|m| m.id.clone())
                    .collect();
            json_with_cors(
                &headers,
                StatusCode::CREATED,
                serde_json::json!({
                    "session": forked.session,
                    "messages": forked.messages,
                    "active_path": active_path,
                }),
            )
        }
        Ok(None) => MiraError::not_found(format!("chat session '{session_id}' not found"))
            .into_response_with_cors(&headers),
        Err(err) => {
            let msg = err.to_string();
            if msg.starts_with("node_not_found:") {
                MiraError::not_found(msg).into_response_with_cors(&headers)
            } else {
                MiraError::from_status(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to fork chat session: {msg}"),
                )
                .into_response_with_cors(&headers)
            }
        }
    }
}

pub(crate) async fn api_export_chat(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<ExportChatQuery>,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    let session_id = match validate_required_id(&id, "session id") {
        Ok(v) => v,
        Err(e) => return e.into_response_with_cors(&headers),
    };
    let fmt = query.format.trim().to_ascii_lowercase();
    if !matches!(fmt.as_str(), "json" | "md" | "txt") {
        return MiraError::bad_request(format!(
            "unsupported export format '{}'; expected json, md, or txt",
            query.format
        ))
        .into_response_with_cors(&headers);
    }

    let data = match state.ledger.get_chat_tree_session(&session_id) {
        Ok(Some(d)) => d,
        Ok(None) => {
            return MiraError::not_found(format!("chat session '{session_id}' not found"))
                .into_response_with_cors(&headers);
        }
        Err(err) => {
            return MiraError::from_status(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to export chat session: {err}"),
            )
            .into_response_with_cors(&headers);
        }
    };

    let slug = sanitize_filename_slug(&data.session.title, &data.session.id);
    let (content_type, ext, body) = match fmt.as_str() {
        "json" => {
            let payload = serde_json::json!({
                "version": 1,
                "exported_at": Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
                "session": data.session,
                "messages": data.messages,
            });
            let body = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
            ("application/json; charset=utf-8", "json", body)
        }
        "md" => (
            "text/markdown; charset=utf-8",
            "md",
            format_markdown_export(&data),
        ),
        _ => (
            "text/plain; charset=utf-8",
            "txt",
            format_text_export(&data),
        ),
    };

    let mut resp = (StatusCode::OK, body).into_response();
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    if let Ok(cd) =
        HeaderValue::from_str(&format!("attachment; filename=\"mira-chat-{slug}.{ext}\""))
    {
        h.insert(header::CONTENT_DISPOSITION, cd);
    }
    cors_headers(&headers, h);
    resp
}

pub(crate) async fn api_export_all_chats(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return MiraError::unauthorized("unauthorized").into_response_with_cors(&headers);
    }
    match state.ledger.export_all_chat_sessions() {
        Ok(sessions) => {
            let payload = serde_json::json!({
                "version": 1,
                "exported_at": Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
                "sessions": sessions,
            });
            let body = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
            let mut resp = (StatusCode::OK, body).into_response();
            let h = resp.headers_mut();
            h.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json; charset=utf-8"),
            );
            h.insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment; filename=\"mira-chats-backup.json\""),
            );
            cors_headers(&headers, h);
            resp
        }
        Err(err) => MiraError::from_status(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to export workspace chats: {err}"),
        )
        .into_response_with_cors(&headers),
    }
}
