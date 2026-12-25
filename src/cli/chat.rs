use std::fs;
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Args;
use futures_util::StreamExt;

use super::client::{
    CliContext, CliError, DaemonClient, encode_base64, extract_sse_data, read_file_as_base64,
    read_prompt_or_stdin, take_next_sse_frame,
};

const VISION_CACHE_MAX_BYTES: usize = 8 * 1024 * 1024;

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// User prompt text (pass `-` or pipe via stdin)
    pub prompt: Vec<String>,
    /// Model ID (defaults to configured local Splash model; supports colab/<model>)
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    /// Optional system instruction
    #[arg(long)]
    pub system: Option<String>,
    /// Local image path(s) for multimodal vision input (repeatable: --image a.png --image b.png)
    #[arg(long = "image")]
    pub images: Vec<PathBuf>,
    /// Optional local video path for multimodal video input
    #[arg(long)]
    pub video: Option<PathBuf>,
    /// Local text/code file(s) to inject into the prompt (repeatable: -f src/lib.rs)
    #[arg(long = "file", short = 'f')]
    pub files: Vec<PathBuf>,
    /// Explicitly read piped stdin alongside positional prompt arguments (or pass `-`)
    #[arg(long)]
    pub stdin: bool,
    /// Structured JSON Schema (path to .json file or inline JSON string)
    #[arg(long = "json-schema")]
    pub json_schema: Option<String>,
    /// Request OpenAI-compatible JSON object response_format
    #[arg(long = "json-object")]
    pub json_object: bool,
    /// Continue the most recent chat session stored in Mira's ledger
    #[arg(short = 'c', long = "continue")]
    pub continue_session: bool,
    /// Persist and resume a specific chat session ID (also sends X-Mira-Session-Id for KV affinity)
    #[arg(long)]
    pub session: Option<String>,
    /// Sampling temperature
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Maximum output tokens
    #[arg(long)]
    pub max_tokens: Option<u32>,
    /// Reasoning effort tier (e.g. low, medium, high, xhigh; or none for Qwen)
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Disable incremental SSE token streaming and wait for the complete response
    #[arg(long)]
    pub no_stream: bool,
}

#[derive(Args, Debug)]
pub struct BatchArgs {
    /// Path to JSONL input file (omit to read from stdin)
    #[arg(long, short = 'i')]
    pub input: Option<PathBuf>,
    /// Optional shared system prompt (warmed once via POST /v1/chat/prefill)
    #[arg(long)]
    pub system: Option<String>,
    /// Model ID (defaults to configured local Splash model)
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    /// Structured JSON Schema (path to .json file or inline JSON string)
    #[arg(long = "json-schema")]
    pub json_schema: Option<String>,
    /// Request OpenAI-compatible JSON object response_format
    #[arg(long = "json-object")]
    pub json_object: bool,
    /// Sampling temperature
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Maximum output tokens per item
    #[arg(long)]
    pub max_tokens: Option<u32>,
    /// Reasoning effort tier (e.g. low, medium, high, xhigh; or none for Qwen)
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Maximum concurrent requests dispatched to /v1/chat/completions
    #[arg(short = 'j', long, default_value_t = 4)]
    pub concurrency: usize,
}

#[derive(Args, Debug)]
pub struct EnhanceArgs {
    /// Prompt text to enrich (pass `-` or pipe via stdin)
    pub prompt: Vec<String>,
    /// Target modality (image or video)
    #[arg(long, default_value = "image")]
    pub modality: String,
    /// Target generation model (e.g. wsl/minimax-h3-image, wsl/minimax-h3-video, Tongyi-MAI/Z-Image-Turbo)
    #[arg(long)]
    pub target_model: Option<String>,
    /// Optional local Splash chat model override
    #[arg(long)]
    pub chat_model: Option<String>,
    /// Preferred output language (e.g. en, zh)
    #[arg(long)]
    pub language: Option<String>,
}

#[derive(Debug, Default, Clone)]
pub struct ChatStreamSummary {
    pub content: String,
    pub model: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
}

#[derive(Debug, Default, Clone)]
pub struct ChatRequestOptions {
    pub model: Option<String>,
    pub system: Option<String>,
    pub images: Vec<PathBuf>,
    pub video: Option<PathBuf>,
    pub response_format: Option<serde_json::Value>,
    pub history_messages: Vec<serde_json::Value>,
    pub session_id: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchItem {
    pub id: String,
    pub prompt: String,
    pub system: Option<String>,
    pub model: Option<String>,
}

pub fn build_response_format(
    json_schema: Option<&str>,
    json_object: bool,
) -> Result<Option<serde_json::Value>> {
    if let Some(raw_spec) = json_schema.map(str::trim).filter(|s| !s.is_empty()) {
        let content = if Path::new(raw_spec).is_file() {
            fs::read_to_string(raw_spec)
                .with_context(|| format!("failed to read --json-schema file {raw_spec}"))?
        } else {
            raw_spec.to_string()
        };
        let parsed: serde_json::Value = serde_json::from_str(&content).map_err(|err| {
            CliError::Usage(format!(
                "invalid --json-schema JSON ({err}); pass an inline JSON object or path to a JSON file"
            ))
        })?;
        let Some(obj) = parsed.as_object() else {
            return Err(
                CliError::Usage("--json-schema must parse to a JSON object".to_string()).into(),
            );
        };
        // Accept either raw JSON Schema object or pre-wrapped { name, schema, strict? }
        let json_schema_val = if obj.contains_key("schema") && obj.get("name").is_some() {
            parsed
        } else {
            serde_json::json!({
                "name": "response",
                "strict": true,
                "schema": parsed,
            })
        };
        return Ok(Some(serde_json::json!({
            "type": "json_schema",
            "json_schema": json_schema_val,
        })));
    }
    if json_object {
        return Ok(Some(serde_json::json!({ "type": "json_object" })));
    }
    Ok(None)
}

pub fn compose_chat_user_prompt(
    args: &[String],
    files: &[PathBuf],
    has_media: bool,
    use_stdin: bool,
    stdin_is_tty: bool,
    read_stdin: impl FnOnce() -> Result<String>,
) -> Result<String> {
    let mut sections: Vec<String> = Vec::new();
    let has_dash_arg = args.iter().any(|a| a == "-");
    let explicit_stdin = use_stdin || has_dash_arg;
    let prompt_args: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .filter(|a| *a != "-")
        .collect();

    // Only read stdin when explicitly requested (--stdin or `-`), or when no positional
    // prompt arguments are provided and stdin is piped. Never block on non-tty stdin
    // when the caller already gave a positional prompt.
    let should_read_stdin = explicit_stdin || (prompt_args.is_empty() && !stdin_is_tty);
    if should_read_stdin {
        let raw_stdin = read_stdin()?;
        let trimmed = raw_stdin.trim();
        if !trimmed.is_empty() {
            if prompt_args.is_empty() {
                sections.push(trimmed.to_string());
            } else {
                sections.push(format!("<stdin>\n{trimmed}\n</stdin>"));
            }
        } else if explicit_stdin {
            return Err(CliError::Usage("prompt read from stdin was empty".to_string()).into());
        }
    }

    for path in files {
        let contents = fs::read_to_string(path)
            .with_context(|| format!("failed to read --file {}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .trim();
        sections.push(format!(
            "File: {}\n```{ext}\n{}\n```",
            path.display(),
            contents.trim_end()
        ));
    }

    if !prompt_args.is_empty() {
        let prompt_text = prompt_args.join(" ");
        if !prompt_text.trim().is_empty() {
            sections.push(prompt_text);
        }
    }

    if sections.is_empty() {
        if has_media {
            return Ok(String::new());
        }
        return Err(CliError::Usage(
            "prompt is required (pass text, `-`, `--stdin`, or attach --file/--image/--video)"
                .to_string(),
        )
        .into());
    }

    Ok(sections.join("\n\n"))
}

fn is_cacheable_image_mime(mime: &str) -> bool {
    matches!(
        mime.to_ascii_lowercase().as_str(),
        "image/jpeg" | "image/png" | "image/webp" | "image/gif"
    )
}

async fn resolve_image_url_with_cache(client: &DaemonClient, path: &Path) -> Result<String> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read image file {}", path.display()))?;
    let mime = mime_guess::from_path(path)
        .first_or_octet_stream()
        .essence_str()
        .to_string();

    if !bytes.is_empty()
        && bytes.len() <= VISION_CACHE_MAX_BYTES
        && is_cacheable_image_mime(&mime)
        && let Ok(resp) = client
            .post_bytes_json(
                "/v1/vision/cache",
                &mime,
                bytes.clone(),
                Duration::from_secs(15),
            )
            .await
        && let Some(key) = resp
            .get("key")
            .and_then(|v| v.as_str())
            .filter(|k| k.starts_with("cache://"))
    {
        return Ok(key.to_string());
    }

    let b64 = encode_base64(&bytes);
    Ok(format!("data:{mime};base64,{b64}"))
}

fn encode_video_data_url(path: &Path) -> Result<String> {
    let b64 = read_file_as_base64(path)?;
    let mime = mime_guess::from_path(path)
        .first()
        .map(|m| m.essence_str().to_string())
        .unwrap_or_else(|| "video/mp4".to_string());
    Ok(format!("data:{mime};base64,{b64}"))
}

async fn build_chat_request_body(
    client: &DaemonClient,
    text_prompt: String,
    opts: &ChatRequestOptions,
    stream: bool,
) -> Result<(serde_json::Value, Duration)> {
    let chosen_model = opts
        .model
        .clone()
        .or_else(|| client.cfg.llm.default_model.clone())
        .unwrap_or_default();

    let mut messages = Vec::new();
    if let Some(ref sys) = opts.system {
        messages.push(serde_json::json!({ "role": "system", "content": sys }));
    }
    messages.extend(opts.history_messages.iter().cloned());

    if !opts.images.is_empty() || opts.video.is_some() {
        let mut parts = Vec::new();
        if !text_prompt.is_empty() {
            parts.push(serde_json::json!({ "type": "text", "text": text_prompt }));
        }
        for img_path in &opts.images {
            let url = resolve_image_url_with_cache(client, img_path).await?;
            parts.push(serde_json::json!({
                "type": "image_url",
                "image_url": { "url": url }
            }));
        }
        if let Some(ref vid_path) = opts.video {
            let url = encode_video_data_url(vid_path)?;
            parts.push(serde_json::json!({
                "type": "video_url",
                "video_url": { "url": url }
            }));
        }
        messages.push(serde_json::json!({
            "role": "user",
            "content": parts
        }));
    } else {
        messages.push(serde_json::json!({ "role": "user", "content": text_prompt }));
    }

    let mut body = serde_json::json!({
        "model": chosen_model,
        "messages": messages,
        "stream": stream,
    });
    if stream {
        body["stream_options"] = serde_json::json!({ "include_usage": true });
    }
    if let Some(ref rf) = opts.response_format {
        body["response_format"] = rf.clone();
    }
    if let Some(t) = opts.temperature {
        body["temperature"] = serde_json::json!(t);
    }
    if let Some(mt) = opts.max_tokens {
        body["max_tokens"] = serde_json::json!(mt);
    }
    if let Some(re) = opts
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body["reasoning_effort"] = serde_json::json!(re);
    }
    let timeout_secs = if chosen_model.starts_with("colab/") {
        1200
    } else {
        300
    };
    Ok((body, Duration::from_secs(timeout_secs)))
}

pub async fn execute_chat_with_options(
    client: &DaemonClient,
    text_prompt: String,
    opts: &ChatRequestOptions,
) -> Result<serde_json::Value> {
    let (body, timeout) = build_chat_request_body(client, text_prompt, opts, false).await?;
    let mut headers = Vec::new();
    if let Some(ref sid) = opts.session_id {
        headers.push(("X-Mira-Session-Id", sid.as_str()));
    }
    client
        .post_json_with_headers("/v1/chat/completions", Some(&body), &headers, timeout)
        .await
}

fn drain_valid_utf8_prefix(pending: &mut Vec<u8>, out: &mut String) {
    if pending.is_empty() {
        return;
    }
    match std::str::from_utf8(pending) {
        Ok(valid) => {
            out.push_str(valid);
            pending.clear();
        }
        Err(err) => {
            let valid_len = err.valid_up_to();
            if valid_len > 0 {
                let valid = std::str::from_utf8(&pending[..valid_len]).expect("valid prefix");
                out.push_str(valid);
                pending.drain(..valid_len);
            }
            if let Some(invalid_len) = err.error_len() {
                out.push('\u{FFFD}');
                pending.drain(..invalid_len);
                drain_valid_utf8_prefix(pending, out);
            }
        }
    }
}

fn process_chat_sse_frame(
    frame: &str,
    summary: &mut ChatStreamSummary,
    on_delta: &mut impl FnMut(&str) -> Result<()>,
) -> Result<bool> {
    let Some(raw_data) = extract_sse_data(frame) else {
        return Ok(false);
    };
    let trimmed = raw_data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        return Ok(true);
    }
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return Ok(false);
    };
    if let Some(err_val) = parsed.get("error")
        && !err_val.is_null()
    {
        let msg = err_val
            .get("message")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| err_val.to_string());
        return Err(CliError::General(format!("chat stream error: {msg}")).into());
    }
    if summary.model.is_none()
        && let Some(m) = parsed.get("model").and_then(|v| v.as_str())
    {
        summary.model = Some(m.to_string());
    }
    if let Some(usage) = parsed.get("usage").and_then(|v| v.as_object()) {
        if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
            summary.prompt_tokens = Some(pt);
        }
        if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
            summary.completion_tokens = Some(ct);
        }
        if let Some(tt) = usage.get("total_tokens").and_then(|v| v.as_u64()) {
            summary.total_tokens = Some(tt);
        }
    }
    if let Some(delta) = parsed
        .pointer("/choices/0/delta/content")
        .and_then(|v| v.as_str())
        && !delta.is_empty()
    {
        summary.content.push_str(delta);
        on_delta(delta)?;
    }
    Ok(false)
}

pub async fn execute_chat_stream_with_options(
    client: &DaemonClient,
    text_prompt: String,
    opts: &ChatRequestOptions,
    mut on_delta: impl FnMut(&str) -> Result<()>,
) -> Result<ChatStreamSummary> {
    let (body, timeout) = build_chat_request_body(client, text_prompt, opts, true).await?;

    let mut req = client
        .http
        .post(client.url("/v1/chat/completions"))
        .bearer_auth(&client.api_key)
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(&body)
        .timeout(timeout);
    if let Some(ref sid) = opts.session_id {
        req = req.header("X-Mira-Session-Id", sid.as_str());
    }

    let retry_req = req.try_clone();
    let resp = match req.send().await {
        Ok(resp) => resp,
        Err(err) => {
            if let Some(cloned) = retry_req
                && client.try_wake_if_unreachable(&err).await
            {
                cloned.send().await.map_err(|retry_err| {
                    if retry_err.is_connect() || retry_err.is_timeout() {
                        anyhow::Error::new(CliError::Unreachable {
                            base: client.base_url.clone(),
                            detail: retry_err.to_string(),
                        })
                    } else {
                        anyhow::Error::new(CliError::General(format!(
                            "request to {} failed: {retry_err}",
                            client.base_url
                        )))
                    }
                })?
            } else if err.is_connect() || err.is_timeout() {
                return Err(anyhow::Error::new(CliError::Unreachable {
                    base: client.base_url.clone(),
                    detail: err.to_string(),
                }));
            } else {
                return Err(anyhow::Error::new(CliError::General(format!(
                    "request to {} failed: {err}",
                    client.base_url
                ))));
            }
        }
    };

    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        let text = resp.text().await.unwrap_or_default();
        return Err(CliError::AuthFailed {
            status: status.as_u16(),
            detail: text,
        }
        .into());
    }
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(CliError::General(format!("Mira API error ({status}): {text}")).into());
    }

    let is_json = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));

    let mut summary = ChatStreamSummary::default();
    if is_json {
        let text = resp.text().await.unwrap_or_default();
        let data: serde_json::Value = serde_json::from_str(&text).map_err(|err| {
            CliError::General(format!("invalid JSON from Mira daemon ({err}): {text}"))
        })?;
        summary.model = data
            .get("model")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        if let Some(usage) = data.get("usage").and_then(|v| v.as_object()) {
            summary.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_u64());
            summary.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_u64());
            summary.total_tokens = usage.get("total_tokens").and_then(|v| v.as_u64());
        }
        if let Some(content) = data
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            && !content.is_empty()
        {
            summary.content.push_str(content);
            on_delta(content)?;
        }
        return Ok(summary);
    }

    let mut stream = resp.bytes_stream();
    let mut pending_bytes = Vec::new();
    let mut sse_buffer = String::new();
    let mut done = false;

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|err| {
            anyhow::Error::new(CliError::General(format!("chat stream read failed: {err}")))
        })?;
        pending_bytes.extend_from_slice(&chunk);
        drain_valid_utf8_prefix(&mut pending_bytes, &mut sse_buffer);
        while let Some(frame) = take_next_sse_frame(&mut sse_buffer) {
            if process_chat_sse_frame(&frame, &mut summary, &mut on_delta)? {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
    }

    if !done {
        if !pending_bytes.is_empty() {
            sse_buffer.push_str(&String::from_utf8_lossy(&pending_bytes));
            pending_bytes.clear();
        }
        while let Some(frame) = take_next_sse_frame(&mut sse_buffer) {
            if process_chat_sse_frame(&frame, &mut summary, &mut on_delta)? {
                done = true;
                break;
            }
        }
        if !done && !sse_buffer.trim().is_empty() {
            let _ = process_chat_sse_frame(&sse_buffer, &mut summary, &mut on_delta)?;
        }
    }

    Ok(summary)
}

#[derive(Debug, Default)]
struct LoadedSession {
    id: String,
    title: String,
    model_id: String,
    pinned: bool,
    turns: Vec<serde_json::Value>,
    created_at_ms: Option<i64>,
}

async fn load_or_init_chat_session(
    client: &DaemonClient,
    session_arg: Option<&str>,
    continue_latest: bool,
) -> Result<Option<LoadedSession>> {
    let target_id = if let Some(explicit) = session_arg.map(str::trim).filter(|s| !s.is_empty()) {
        explicit.to_string()
    } else if continue_latest {
        let list = client
            .get_json("/api/chat/sessions?limit=1", Duration::from_secs(10))
            .await?;
        list.get("sessions")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .and_then(|s| s.get("id"))
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("cli-{}", uuid::Uuid::new_v4().simple()))
    } else {
        return Ok(None);
    };

    let path = format!("/api/chat/sessions/{target_id}");
    match client
        .get_json_optional(&path, Duration::from_secs(10))
        .await?
    {
        Some(data) => {
            let sess = data.get("session").unwrap_or(&data);
            let turns = sess
                .get("turns")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            Ok(Some(LoadedSession {
                id: target_id,
                title: sess
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                model_id: sess
                    .get("model_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                pinned: sess
                    .get("pinned")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                turns,
                created_at_ms: sess.get("created_at_ms").and_then(|v| v.as_i64()),
            }))
        }
        None => Ok(Some(LoadedSession {
            id: target_id,
            ..Default::default()
        })),
    }
}

fn turns_to_history_messages(turns: &[serde_json::Value]) -> Vec<serde_json::Value> {
    turns
        .iter()
        .filter_map(|turn| {
            let role = turn.get("role").and_then(|v| v.as_str())?;
            if !matches!(role, "user" | "assistant") {
                return None;
            }
            let text = turn.get("text").and_then(|v| v.as_str())?;
            if text.is_empty() {
                return None;
            }
            Some(serde_json::json!({ "role": role, "content": text }))
        })
        .collect()
}

async fn persist_chat_session_turn(
    client: &DaemonClient,
    session: &mut LoadedSession,
    user_text: &str,
    assistant_text: &str,
    model_id: &str,
) -> Result<()> {
    session
        .turns
        .push(serde_json::json!({ "role": "user", "text": user_text }));
    session.turns.push(serde_json::json!({
        "role": "assistant",
        "text": assistant_text,
        "model": model_id,
    }));
    if session.title.trim().is_empty() {
        let preview: String = user_text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(64)
            .collect();
        session.title = if preview.is_empty() {
            session.id.clone()
        } else {
            preview
        };
    }
    if !model_id.trim().is_empty() {
        session.model_id = model_id.to_string();
    }
    let body = serde_json::json!({
        "title": session.title,
        "model_id": session.model_id,
        "compare_model_id": "",
        "pinned": session.pinned,
        "turns": session.turns,
        "created_at_ms": session.created_at_ms,
    });
    let _ = client
        .put_json(
            &format!("/api/chat/sessions/{}", session.id),
            &body,
            Duration::from_secs(10),
        )
        .await?;
    Ok(())
}

pub async fn execute_enhance(
    client: &DaemonClient,
    prompt: String,
    modality: String,
    target_model: Option<String>,
    chat_model: Option<String>,
    language: Option<String>,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "prompt": prompt,
        "modality": modality,
        "target_model": target_model,
        "chat_model": chat_model,
        "language": language,
    });
    client
        .post_json(
            "/api/prompts/enhance",
            Some(&body),
            Duration::from_secs(120),
        )
        .await
}

pub async fn run_chat(ctx: &CliContext, args: ChatArgs) -> Result<()> {
    let has_media = !args.images.is_empty() || args.video.is_some();
    let is_tty = std::io::stdin().is_terminal();
    let text_prompt = compose_chat_user_prompt(
        &args.prompt,
        &args.files,
        has_media,
        args.stdin,
        is_tty,
        || {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .context("failed to read prompt from stdin")?;
            Ok(buf)
        },
    )?;
    let response_format = build_response_format(args.json_schema.as_deref(), args.json_object)?;
    let client = DaemonClient::from_context(ctx)?;

    let mut session =
        load_or_init_chat_session(&client, args.session.as_deref(), args.continue_session).await?;
    let history_messages = session
        .as_ref()
        .map(|s| turns_to_history_messages(&s.turns))
        .unwrap_or_default();
    let session_id = session.as_ref().map(|s| s.id.clone());
    let effective_model = args.model.clone().or_else(|| {
        session
            .as_ref()
            .map(|s| s.model_id.clone())
            .filter(|m| !m.trim().is_empty())
    });

    let opts = ChatRequestOptions {
        model: effective_model,
        system: args.system,
        images: args.images,
        video: args.video,
        response_format,
        history_messages,
        session_id: session_id.clone(),
        temperature: args.temperature,
        max_tokens: args.max_tokens,
        reasoning_effort: args.reasoning_effort,
    };

    if !ctx.json && !args.no_stream {
        let mut stdout = std::io::stdout();
        let summary = execute_chat_stream_with_options(&client, text_prompt.clone(), &opts, |d| {
            stdout.write_all(d.as_bytes())?;
            stdout.flush()?;
            Ok(())
        })
        .await?;
        if !summary.content.ends_with('\n') {
            writeln!(stdout)?;
            stdout.flush()?;
        }
        if let Some(ref mut sess) = session {
            let used_model = summary
                .model
                .as_deref()
                .or(opts.model.as_deref())
                .unwrap_or("");
            if let Err(err) =
                persist_chat_session_turn(&client, sess, &text_prompt, &summary.content, used_model)
                    .await
            {
                eprintln!(
                    "[mira:warn] failed to persist chat session '{}': {err}",
                    sess.id
                );
            } else {
                eprintln!("[mira] session={}", sess.id);
            }
        }
        if let Some(total) = summary.total_tokens {
            let pt = summary.prompt_tokens.unwrap_or(0);
            let ct = summary.completion_tokens.unwrap_or(0);
            eprintln!("[mira] tokens: prompt={pt} completion={ct} total={total}");
        } else if let Some(ct) = summary.completion_tokens {
            eprintln!("[mira] completion_tokens={ct}");
        }
        return Ok(());
    }

    let mut data = execute_chat_with_options(&client, text_prompt.clone(), &opts).await?;
    let content = data
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    if let Some(ref mut sess) = session {
        let used_model = data
            .get("model")
            .and_then(|v| v.as_str())
            .or(opts.model.as_deref())
            .unwrap_or("");
        if let Err(err) =
            persist_chat_session_turn(&client, sess, &text_prompt, &content, used_model).await
        {
            eprintln!(
                "[mira:warn] failed to persist chat session '{}': {err}",
                sess.id
            );
        } else {
            data["session_id"] = serde_json::json!(&sess.id);
        }
    }

    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
    } else {
        println!("{content}");
    }
    Ok(())
}

pub fn parse_batch_line(raw_line: &str, index: usize) -> Option<BatchItem> {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let default_id = format!("item-{}", index + 1);
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(obj) = val.as_object() {
            if let Some(prompt) = obj.get("prompt").and_then(|v| v.as_str()) {
                let id = match obj.get("id") {
                    Some(serde_json::Value::String(s)) if !s.trim().is_empty() => s.clone(),
                    Some(serde_json::Value::Number(n)) => n.to_string(),
                    _ => default_id,
                };
                let system = obj
                    .get("system")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let model = obj
                    .get("model")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                return Some(BatchItem {
                    id,
                    prompt: prompt.to_string(),
                    system,
                    model,
                });
            }
        } else if let Some(s) = val.as_str() {
            return Some(BatchItem {
                id: default_id,
                prompt: s.to_string(),
                system: None,
                model: None,
            });
        }
    }
    Some(BatchItem {
        id: default_id,
        prompt: trimmed.to_string(),
        system: None,
        model: None,
    })
}

async fn execute_batch_items_streaming(
    client: &DaemonClient,
    items: Vec<BatchItem>,
    base_opts: ChatRequestOptions,
    concurrency: usize,
    mut on_item: impl FnMut(serde_json::Value) -> Result<()>,
) -> Result<()> {
    if let Some(ref sys) = base_opts.system {
        let chosen_model = base_opts
            .model
            .clone()
            .or_else(|| client.cfg.llm.default_model.clone())
            .unwrap_or_default();
        let prefill_body = serde_json::json!({
            "model": chosen_model,
            "messages": [
                { "role": "system", "content": sys },
                { "role": "user", "content": "" }
            ]
        });
        let _ = client
            .post_json_with_headers(
                "/v1/chat/prefill",
                Some(&prefill_body),
                &[("X-Mira-Session-Id", "mira-cli-batch-prefill")],
                Duration::from_secs(30),
            )
            .await;
    }

    let limit = concurrency.max(1);
    let mut stream = futures_util::stream::iter(items)
        .map(|item| {
            let client = client.clone();
            let mut opts = base_opts.clone();
            if item.system.is_some() {
                opts.system = item.system;
            }
            if item.model.is_some() {
                opts.model = item.model;
            }
            async move {
                match execute_chat_with_options(&client, item.prompt, &opts).await {
                    Ok(data) => {
                        let content = data
                            .pointer("/choices/0/message/content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let usage = data
                            .get("usage")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null);
                        serde_json::json!({
                            "id": item.id,
                            "ok": true,
                            "content": content,
                            "usage": usage,
                            "error": serde_json::Value::Null,
                        })
                    }
                    Err(err) => serde_json::json!({
                        "id": item.id,
                        "ok": false,
                        "content": serde_json::Value::Null,
                        "usage": serde_json::Value::Null,
                        "error": err.to_string(),
                    }),
                }
            }
        })
        .buffered(limit);

    while let Some(row) = stream.next().await {
        on_item(row)?;
    }
    Ok(())
}

pub async fn run_batch(ctx: &CliContext, args: BatchArgs) -> Result<()> {
    let response_format = build_response_format(args.json_schema.as_deref(), args.json_object)?;
    let raw_lines: Vec<String> = if let Some(ref path) = args.input {
        let file = fs::File::open(path)
            .with_context(|| format!("failed to open --input file {}", path.display()))?;
        std::io::BufReader::new(file)
            .lines()
            .collect::<std::io::Result<Vec<_>>>()
            .with_context(|| format!("failed to read --input file {}", path.display()))?
    } else if !std::io::stdin().is_terminal() {
        std::io::BufReader::new(std::io::stdin())
            .lines()
            .collect::<std::io::Result<Vec<_>>>()
            .context("failed to read JSONL from stdin")?
    } else {
        return Err(CliError::Usage(
            "mira batch requires --input <file.jsonl> or piped JSONL on stdin".to_string(),
        )
        .into());
    };

    let items: Vec<BatchItem> = raw_lines
        .iter()
        .enumerate()
        .filter_map(|(idx, line)| parse_batch_line(line, idx))
        .collect();
    if items.is_empty() {
        return Err(CliError::Usage("batch input contained no non-empty items".to_string()).into());
    }

    let client = DaemonClient::from_context(ctx)?;
    let base_opts = ChatRequestOptions {
        model: args.model,
        system: args.system,
        response_format,
        temperature: args.temperature,
        max_tokens: args.max_tokens,
        reasoning_effort: args.reasoning_effort,
        ..Default::default()
    };
    let mut stdout = std::io::stdout();
    execute_batch_items_streaming(&client, items, base_opts, args.concurrency, |item| {
        writeln!(stdout, "{}", serde_json::to_string(&item)?)?;
        stdout.flush()?;
        Ok(())
    })
    .await?;
    Ok(())
}

pub async fn run_enhance(ctx: &CliContext, args: EnhanceArgs) -> Result<()> {
    let prompt = read_prompt_or_stdin(&args.prompt, "prompt")?;
    let client = DaemonClient::from_context(ctx)?;
    let data = execute_enhance(
        &client,
        prompt,
        args.modality,
        args.target_model,
        args.chat_model,
        args.language,
    )
    .await?;

    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
    } else {
        println!(
            "{}",
            data.get("enhanced_prompt")
                .and_then(|v| v.as_str())
                .unwrap_or("")
        );
        if let Some(neg) = data
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            println!("\nNegative prompt:\n{neg}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mira::config::MiraConfig;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    #[tokio::test]
    async fn streaming_chat_sends_stream_true_and_parses_incremental_sse_deltas_and_usage() {
        use axum::{
            Json, Router,
            body::Body,
            http::{HeaderValue, header},
            response::IntoResponse,
            routing::post,
        };

        let captured: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
        let cap_clone = Arc::clone(&captured);

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let cap = Arc::clone(&cap_clone);
                async move {
                    *cap.lock().unwrap() = Some(body);
                    let frame1 = format!(
                        "data: {}\n\n",
                        serde_json::json!({
                            "model": "local-qwen",
                            "choices": [{ "delta": { "content": "Hello " } }]
                        })
                    );
                    let frame2 = format!(
                        "data: {}\n\n",
                        serde_json::json!({
                            "model": "local-qwen",
                            "choices": [{ "delta": { "content": "你好!" } }]
                        })
                    );
                    let frame2_bytes = frame2.into_bytes();
                    let split_at = frame2_bytes
                        .windows(3)
                        .position(|w| w == "你".as_bytes())
                        .unwrap()
                        + 1;
                    let frame2_a = frame2_bytes[..split_at].to_vec();
                    let frame2_b = frame2_bytes[split_at..].to_vec();
                    let frame3 = format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        serde_json::json!({
                            "model": "local-qwen",
                            "choices": [],
                            "usage": { "prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17 }
                        })
                    );

                    let chunks = vec![
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(frame1)),
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(frame2_a)),
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(frame2_b)),
                        Ok::<bytes::Bytes, std::io::Error>(bytes::Bytes::from(frame3)),
                    ];
                    let mut resp =
                        Body::from_stream(futures_util::stream::iter(chunks)).into_response();
                    resp.headers_mut().insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream"),
                    );
                    resp
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let opts = ChatRequestOptions {
            model: Some("local-qwen".into()),
            temperature: Some(0.2),
            max_tokens: Some(64),
            reasoning_effort: Some("low".into()),
            ..Default::default()
        };
        let mut deltas = Vec::new();
        let summary = execute_chat_stream_with_options(&client, "say hi".into(), &opts, |d| {
            deltas.push(d.to_string());
            Ok(())
        })
        .await
        .unwrap();

        assert_eq!(deltas, vec!["Hello ".to_string(), "你好!".to_string()]);
        assert_eq!(summary.content, "Hello 你好!");
        assert_eq!(summary.model.as_deref(), Some("local-qwen"));
        assert_eq!(summary.prompt_tokens, Some(12));
        assert_eq!(summary.completion_tokens, Some(5));
        assert_eq!(summary.total_tokens, Some(17));

        let sent = captured.lock().unwrap().clone().unwrap();
        assert_eq!(sent["stream"], true);
        assert_eq!(sent["stream_options"]["include_usage"], true);
        assert_eq!(sent["model"], "local-qwen");
        assert_eq!(sent["reasoning_effort"], "low");

        server.abort();
    }

    #[tokio::test]
    async fn non_stream_chat_sends_stream_false_without_stream_options() {
        use axum::{Json, Router, routing::post};

        let captured: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
        let cap_clone = Arc::clone(&captured);

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let cap = Arc::clone(&cap_clone);
                async move {
                    *cap.lock().unwrap() = Some(body);
                    Json(serde_json::json!({
                        "choices": [{ "message": { "role": "assistant", "content": "Complete JSON reply" } }]
                    }))
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let data = execute_chat_with_options(&client, "hi".into(), &ChatRequestOptions::default())
            .await
            .unwrap();
        assert_eq!(
            data.pointer("/choices/0/message/content")
                .and_then(|v| v.as_str()),
            Some("Complete JSON reply")
        );

        let sent = captured.lock().unwrap().clone().unwrap();
        assert_eq!(sent["stream"], false);
        assert!(sent.get("stream_options").is_none());

        server.abort();
    }

    #[test]
    fn builds_response_format_from_inline_json_file_and_json_object() {
        let obj_fmt = build_response_format(None, true).unwrap().unwrap();
        assert_eq!(obj_fmt["type"], "json_object");

        let inline = build_response_format(
            Some(r#"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#),
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(inline["type"], "json_schema");
        assert_eq!(inline["json_schema"]["name"], "response");
        assert_eq!(inline["json_schema"]["strict"], true);
        assert_eq!(inline["json_schema"]["schema"]["type"], "object");

        let tmp = std::env::temp_dir().join(format!("mira-schema-{}.json", uuid::Uuid::new_v4()));
        fs::write(
            &tmp,
            r#"{"name":"audit","strict":true,"schema":{"type":"object"}}"#,
        )
        .unwrap();
        let from_file = build_response_format(Some(tmp.to_str().unwrap()), false)
            .unwrap()
            .unwrap();
        assert_eq!(from_file["json_schema"]["name"], "audit");
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn composes_piped_stdin_with_files_and_prompt() {
        let tmp = std::env::temp_dir().join(format!("mira-file-{}.rs", uuid::Uuid::new_v4()));
        fs::write(&tmp, "fn main() {}\n").unwrap();

        // Explicit --stdin combines piped stdin + --file + positional prompt
        let combined = compose_chat_user_prompt(
            &["audit".into(), "this".into()],
            std::slice::from_ref(&tmp),
            false,
            true,
            false,
            || Ok("diff --git a/x b/x".into()),
        )
        .unwrap();
        assert!(combined.contains("<stdin>\ndiff --git a/x b/x\n</stdin>"));
        assert!(combined.contains("```rs\nfn main() {}\n```"));
        assert!(combined.ends_with("audit this"));

        // Non-tty stdin MUST NOT be read when positional prompt is given without --stdin or `-`
        let positional_only =
            compose_chat_user_prompt(&["hi".into()], &[], false, false, false, || {
                panic!("stdin must not be read when positional prompt is given without --stdin/-")
            })
            .unwrap();
        assert_eq!(positional_only, "hi");

        // Dash `-` alongside positional prompt also reads stdin cleanly
        let with_dash = compose_chat_user_prompt(
            &["-".into(), "summarize".into()],
            &[],
            false,
            false,
            false,
            || Ok("piped body".into()),
        )
        .unwrap();
        assert_eq!(with_dash, "<stdin>\npiped body\n</stdin>\n\nsummarize");

        let _ = fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn session_load_creates_fresh_only_on_404_and_propagates_5xx_and_401() {
        use axum::{Json, Router, http::StatusCode, routing::get};

        let app = Router::new()
            .route(
                "/api/chat/sessions/missing",
                get(|| async {
                    (
                        StatusCode::NOT_FOUND,
                        Json(serde_json::json!({ "error": "not found" })),
                    )
                }),
            )
            .route(
                "/api/chat/sessions/server-err",
                get(|| async {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(serde_json::json!({ "error": "db busy" })),
                    )
                }),
            )
            .route(
                "/api/chat/sessions/unauth",
                get(|| async {
                    (
                        StatusCode::UNAUTHORIZED,
                        Json(serde_json::json!({ "error": "bad token" })),
                    )
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();

        let fresh = load_or_init_chat_session(&client, Some("missing"), false)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fresh.id, "missing");
        assert!(fresh.turns.is_empty());

        let err_500 = load_or_init_chat_session(&client, Some("server-err"), false)
            .await
            .unwrap_err();
        assert!(err_500.to_string().contains("500"));

        let err_401 = load_or_init_chat_session(&client, Some("unauth"), false)
            .await
            .unwrap_err();
        assert!(err_401.to_string().contains("401"));

        server.abort();
    }

    #[test]
    fn parses_batch_jsonl_objects_strings_and_raw_lines() {
        let obj = parse_batch_line(r#"{"id":"a1","prompt":"hello","model":"qwen"}"#, 0).unwrap();
        assert_eq!(obj.id, "a1");
        assert_eq!(obj.prompt, "hello");
        assert_eq!(obj.model.as_deref(), Some("qwen"));

        let quoted = parse_batch_line(r#""plain json string""#, 1).unwrap();
        assert_eq!(quoted.id, "item-2");
        assert_eq!(quoted.prompt, "plain json string");

        let raw = parse_batch_line("raw prompt line", 2).unwrap();
        assert_eq!(raw.id, "item-3");
        assert_eq!(raw.prompt, "raw prompt line");

        assert!(parse_batch_line("   ", 3).is_none());
    }

    #[tokio::test]
    async fn multi_image_uses_vision_cache_and_falls_back_cleanly_plus_video_and_session_header() {
        use axum::{
            Json, Router,
            http::{HeaderMap, StatusCode},
            routing::post,
        };

        type CapturedChatReq = Arc<Mutex<Option<(serde_json::Value, Option<String>)>>>;
        let captured: CapturedChatReq = Arc::new(Mutex::new(None));
        let cap_clone = Arc::clone(&captured);
        let cache_hits = Arc::new(AtomicUsize::new(0));
        let cache_clone = Arc::clone(&cache_hits);

        let app = Router::new()
            .route(
                "/v1/vision/cache",
                post(move || {
                    let count = cache_clone.fetch_add(1, Ordering::SeqCst);
                    async move {
                        if count == 0 {
                            (
                                StatusCode::OK,
                                Json(serde_json::json!({
                                    "key": "cache://abcdef123456",
                                    "sha256": "abcdef123456",
                                    "bytes": 8,
                                    "hit": false
                                })),
                            )
                        } else {
                            (
                                StatusCode::SERVICE_UNAVAILABLE,
                                Json(serde_json::json!({ "error": "cache full" })),
                            )
                        }
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(
                    move |headers: HeaderMap, Json(body): Json<serde_json::Value>| {
                        let cap = Arc::clone(&cap_clone);
                        async move {
                            let sid = headers
                                .get("x-mira-session-id")
                                .and_then(|v| v.to_str().ok())
                                .map(ToString::to_string);
                            *cap.lock().unwrap() = Some((body, sid));
                            Json(serde_json::json!({
                                "choices": [{ "message": { "role": "assistant", "content": "ok" } }]
                            }))
                        }
                    },
                ),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-chat-mm-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let img1 = dir.join("a.png");
        let img2 = dir.join("b.png");
        let vid = dir.join("clip.mp4");
        fs::write(&img1, b"\x89PNG\r\n\x1a\n").unwrap();
        fs::write(&img2, b"\x89PNG\r\n\x1a\n2").unwrap();
        fs::write(&vid, b"ftypmp42").unwrap();

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();
        let opts = ChatRequestOptions {
            images: vec![img1, img2],
            video: Some(vid),
            session_id: Some("sess-42".into()),
            response_format: build_response_format(None, true).unwrap(),
            ..Default::default()
        };

        let _ = execute_chat_with_options(&client, "compare".into(), &opts)
            .await
            .unwrap();

        let (sent, sid) = captured.lock().unwrap().clone().unwrap();
        assert_eq!(sid.as_deref(), Some("sess-42"));
        assert_eq!(sent["response_format"]["type"], "json_object");
        let parts = sent["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[1]["image_url"]["url"], "cache://abcdef123456");
        assert!(
            parts[2]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );
        assert!(
            parts[3]["video_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:video/mp4;base64,")
        );

        let _ = fs::remove_dir_all(&dir);
        server.abort();
    }

    #[tokio::test]
    async fn batch_warms_system_once_and_dispatches_concurrent_items() {
        use axum::{Json, Router, routing::post};

        let prefill_count = Arc::new(AtomicUsize::new(0));
        let prefill_clone = Arc::clone(&prefill_count);

        let app = Router::new()
            .route(
                "/v1/chat/prefill",
                post(move || {
                    let c = Arc::clone(&prefill_clone);
                    async move {
                        c.fetch_add(1, Ordering::SeqCst);
                        Json(serde_json::json!({ "status": "warmed" }))
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|Json(body): Json<serde_json::Value>| async move {
                    let prompt = body["messages"]
                        .as_array()
                        .and_then(|arr| arr.last())
                        .and_then(|m| m.get("content"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    Json(serde_json::json!({
                        "choices": [{ "message": { "role": "assistant", "content": format!("echo:{prompt}") } }],
                        "usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
                    }))
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();
        let items = vec![
            BatchItem {
                id: "1".into(),
                prompt: "alpha".into(),
                system: None,
                model: None,
            },
            BatchItem {
                id: "2".into(),
                prompt: "beta".into(),
                system: None,
                model: None,
            },
        ];
        let mut results = Vec::new();
        execute_batch_items_streaming(
            &client,
            items,
            ChatRequestOptions {
                model: Some("local-qwen".into()),
                system: Some("You are terse.".into()),
                ..Default::default()
            },
            4,
            |row| {
                results.push(row);
                Ok(())
            },
        )
        .await
        .unwrap();

        assert_eq!(prefill_count.load(Ordering::SeqCst), 1);
        assert_eq!(results.len(), 2);
        // buffered(4) preserves exact input order
        assert_eq!(results[0]["id"], "1");
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[0]["content"], "echo:alpha");
        assert_eq!(results[1]["id"], "2");
        assert_eq!(results[1]["content"], "echo:beta");

        server.abort();
    }
}
