use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::Args;
use futures_util::StreamExt;

use super::client::{
    CliContext, CliError, DaemonClient, extract_sse_data, read_file_as_base64,
    read_prompt_or_stdin, take_next_sse_frame,
};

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
    /// Optional local image path for multimodal vision input
    #[arg(long)]
    pub image: Option<PathBuf>,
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

#[allow(clippy::too_many_arguments)]
fn build_chat_request_body(
    client: &DaemonClient,
    text_prompt: String,
    model: Option<String>,
    system: Option<String>,
    image: Option<PathBuf>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    reasoning_effort: Option<String>,
    stream: bool,
) -> Result<(serde_json::Value, Duration)> {
    let chosen_model = model
        .or_else(|| client.cfg.llm.default_model.clone())
        .unwrap_or_default();
    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(serde_json::json!({ "role": "system", "content": sys }));
    }
    if let Some(img_path) = image {
        let b64 = read_file_as_base64(&img_path)?;
        let mime = mime_guess::from_path(&img_path)
            .first_or_octet_stream()
            .essence_str()
            .to_string();
        messages.push(serde_json::json!({
            "role": "user",
            "content": [
                { "type": "text", "text": text_prompt },
                { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }
            ]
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
    if let Some(t) = temperature {
        body["temperature"] = serde_json::json!(t);
    }
    if let Some(mt) = max_tokens {
        body["max_tokens"] = serde_json::json!(mt);
    }
    if let Some(re) = reasoning_effort
        .map(|s| s.trim().to_string())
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

#[allow(clippy::too_many_arguments)]
pub async fn execute_chat(
    client: &DaemonClient,
    text_prompt: String,
    model: Option<String>,
    system: Option<String>,
    image: Option<PathBuf>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    reasoning_effort: Option<String>,
) -> Result<serde_json::Value> {
    let (body, timeout) = build_chat_request_body(
        client,
        text_prompt,
        model,
        system,
        image,
        temperature,
        max_tokens,
        reasoning_effort,
        false,
    )?;
    client
        .post_json("/v1/chat/completions", Some(&body), timeout)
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

#[allow(clippy::too_many_arguments)]
pub async fn execute_chat_stream(
    client: &DaemonClient,
    text_prompt: String,
    model: Option<String>,
    system: Option<String>,
    image: Option<PathBuf>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    reasoning_effort: Option<String>,
    mut on_delta: impl FnMut(&str) -> Result<()>,
) -> Result<ChatStreamSummary> {
    let (body, timeout) = build_chat_request_body(
        client,
        text_prompt,
        model,
        system,
        image,
        temperature,
        max_tokens,
        reasoning_effort,
        true,
    )?;

    let resp = client
        .http
        .post(client.url("/v1/chat/completions"))
        .bearer_auth(&client.api_key)
        .header(reqwest::header::ACCEPT, "text/event-stream")
        .json(&body)
        .timeout(timeout)
        .send()
        .await
        .map_err(|err| {
            if err.is_connect() || err.is_timeout() {
                anyhow::Error::new(CliError::Unreachable {
                    base: client.base_url.clone(),
                    detail: err.to_string(),
                })
            } else {
                anyhow::Error::new(CliError::General(format!(
                    "request to {} failed: {err}",
                    client.base_url
                )))
            }
        })?;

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
    let text_prompt = read_prompt_or_stdin(&args.prompt, "prompt")?;
    let client = DaemonClient::from_context(ctx)?;

    if !ctx.json && !args.no_stream {
        let mut stdout = std::io::stdout();
        let summary = execute_chat_stream(
            &client,
            text_prompt,
            args.model,
            args.system,
            args.image,
            args.temperature,
            args.max_tokens,
            args.reasoning_effort,
            |delta| {
                stdout.write_all(delta.as_bytes())?;
                stdout.flush()?;
                Ok(())
            },
        )
        .await?;
        if !summary.content.ends_with('\n') {
            writeln!(stdout)?;
            stdout.flush()?;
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

    let data = execute_chat(
        &client,
        text_prompt,
        args.model,
        args.system,
        args.image,
        args.temperature,
        args.max_tokens,
        args.reasoning_effort,
    )
    .await?;

    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
    } else {
        let content = data
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        println!("{content}");
    }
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
                    // Split a multi-byte UTF-8 character ("你") across two TCP chunks to verify UTF-8 safety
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
                    let mut resp = Body::from_stream(futures_util::stream::iter(chunks)).into_response();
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

        let mut deltas = Vec::new();
        let summary = execute_chat_stream(
            &client,
            "say hi".into(),
            Some("local-qwen".into()),
            None,
            None,
            Some(0.2),
            Some(64),
            Some("low".into()),
            |d| {
                deltas.push(d.to_string());
                Ok(())
            },
        )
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

        let data = execute_chat(&client, "hi".into(), None, None, None, None, None, None)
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
}
