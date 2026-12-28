use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use serde_json::{Value, json};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};

use mira::characters::{
    SaveCharacterParams, delete_character, list_characters, parse_character_specs,
    resolve_character, save_character,
};
use mira::config::expand_tilde;

use super::char::{AnchorExecParams, execute_char_anchor};
use super::chat::{
    ChatRequestOptions, build_response_format, execute_chat_with_options, execute_enhance,
};
use super::client::{
    CliContext, CliError, DaemonClient, build_transcription_multipart, read_file_as_base64,
};
use super::media::{
    ImagePayloadInput, finish_async_media_job, infer_audio_export_format,
    prepare_image_request_body, prepare_video_character_inputs, save_job_primary_artifact,
};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const MAX_CONTENT_LENGTH: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    NewlineDelimited,
    ContentLength,
}

pub async fn run_mcp_stdio(ctx: &CliContext, admin: bool) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    if admin {
        serve_mcp_io_with_options(stdin, stdout, &client, true).await
    } else {
        serve_mcp_io(stdin, stdout, &client).await
    }
}

pub async fn serve_mcp_io<R, W>(reader: R, writer: W, client: &DaemonClient) -> Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    serve_mcp_io_with_options(reader, writer, client, false).await
}

pub async fn serve_mcp_io_with_options<R, W>(
    mut reader: R,
    mut writer: W,
    client: &DaemonClient,
    admin: bool,
) -> Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    while let Some((framing, raw_payload)) = read_mcp_message(&mut reader).await? {
        if raw_payload.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(&raw_payload) {
            Ok(msg) => handle_jsonrpc_message_with_options(client, msg, admin).await,
            Err(err) => Some(jsonrpc_error(
                Value::Null,
                -32700,
                format!("Parse error: {err}"),
            )),
        };
        if let Some(resp) = response {
            write_mcp_message(&mut writer, framing, &resp).await?;
        }
    }
    Ok(())
}

async fn read_mcp_message<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Option<(Framing, String)>> {
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((header_name, header_val)) = trimmed.split_once(':')
            && header_name.trim().eq_ignore_ascii_case("content-length")
        {
            let mut content_length = header_val
                .trim()
                .parse::<usize>()
                .context("invalid Content-Length header")?;
            // Consume remaining headers until empty line
            loop {
                let mut hdr = String::new();
                let hn = reader.read_line(&mut hdr).await?;
                if hn == 0 {
                    return Ok(None);
                }
                let htrim = hdr.trim();
                if htrim.is_empty() {
                    break;
                }
                if let Some((k, v)) = htrim.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_length = v.trim().parse::<usize>()?;
                }
            }
            if content_length > MAX_CONTENT_LENGTH {
                return Err(CliError::Usage(format!(
                    "MCP message Content-Length {content_length} exceeds limit"
                ))
                .into());
            }
            let mut buf = vec![0u8; content_length];
            reader.read_exact(&mut buf).await?;
            let payload = String::from_utf8(buf).context("MCP payload is not valid UTF-8")?;
            return Ok(Some((Framing::ContentLength, payload)));
        }

        return Ok(Some((Framing::NewlineDelimited, trimmed.to_string())));
    }
}

async fn write_mcp_message<W: AsyncWrite + Unpin>(
    writer: &mut W,
    framing: Framing,
    payload: &Value,
) -> Result<()> {
    let encoded = serde_json::to_string(payload)?;
    match framing {
        Framing::NewlineDelimited => {
            writer.write_all(encoded.as_bytes()).await?;
            writer.write_all(b"\n").await?;
        }
        Framing::ContentLength => {
            let header = format!("Content-Length: {}\r\n\r\n", encoded.len());
            writer.write_all(header.as_bytes()).await?;
            writer.write_all(encoded.as_bytes()).await?;
        }
    }
    writer.flush().await?;
    Ok(())
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into(),
        }
    })
}

#[cfg(test)]
async fn handle_jsonrpc_message(client: &DaemonClient, msg: Value) -> Option<Value> {
    handle_jsonrpc_message_with_options(client, msg, true).await
}

async fn handle_jsonrpc_message_with_options(
    client: &DaemonClient,
    msg: Value,
    admin: bool,
) -> Option<Value> {
    let obj = match msg.as_object() {
        Some(o) => o,
        None => {
            return Some(jsonrpc_error(
                Value::Null,
                -32600,
                "Invalid Request: expected JSON object",
            ));
        }
    };

    let id = obj.get("id").cloned();
    let method = match obj.get("method").and_then(|v| v.as_str()) {
        Some(m) => m,
        None => {
            // If it has no method and no id, ignore; otherwise invalid request.
            return id
                .map(|req_id| jsonrpc_error(req_id, -32600, "Invalid Request: missing method"));
        }
    };
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

    // JSON-RPC 2.0 notifications carry no `id` and MUST NOT produce a response.
    if id.is_none() {
        if method == "notifications/initialized" || method.starts_with("notifications/") {
            tracing::debug!(method, "received MCP notification");
        }
        return None;
    }
    let req_id = id.unwrap();

    match method {
        "initialize" => Some(jsonrpc_ok(
            req_id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {
                        "listChanged": false
                    }
                },
                "serverInfo": {
                    "name": "mira",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
        )),
        "ping" => Some(jsonrpc_ok(req_id, json!({}))),
        "tools/list" => {
            let tools = if admin {
                tool_definitions_for_mode(true)
            } else {
                tool_definitions()
            };
            Some(jsonrpc_ok(req_id, json!({ "tools": tools })))
        }
        "tools/call" => {
            let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
                return Some(jsonrpc_error(
                    req_id,
                    -32602,
                    "Invalid params: missing tool 'name'",
                ));
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !is_tool_allowed(name, admin) {
                return Some(jsonrpc_error(
                    req_id,
                    -32602,
                    format!("Unknown tool '{name}'"),
                ));
            }
            match dispatch_tool_call(client, name, &args).await {
                Ok(data) => {
                    let rendered =
                        serde_json::to_string(&data).unwrap_or_else(|_| data.to_string());
                    Some(jsonrpc_ok(
                        req_id,
                        json!({
                            "content": [{ "type": "text", "text": rendered }],
                            "isError": false,
                        }),
                    ))
                }
                Err(err) => Some(jsonrpc_ok(
                    req_id,
                    json!({
                        "content": [{ "type": "text", "text": format!("{err:#}") }],
                        "isError": true,
                    }),
                )),
            }
        }
        other => Some(jsonrpc_error(
            req_id,
            -32601,
            format!("Method not found: {other}"),
        )),
    }
}

pub fn tool_definitions() -> Vec<Value> {
    tool_definitions_for_mode(false)
}

pub fn tool_definitions_for_mode(admin: bool) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "name": "mira_status",
            "description": "Get live Mira gateway overview (Mac memory, loaded models, WSL CUDA telemetry, active jobs).",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "mira_models",
            "description": "List unified models across Mac (Splash/MLX), WSL CUDA, and Colab. Pass include_loras=true to also discover installed remote LoRAs and trigger words.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node": { "type": "string", "description": "Optional node filter: mac_local, wsl_cuda, or colab" },
                    "refresh_wsl": { "type": "boolean", "description": "Refresh remote WSL model cache (and LoRAs when include_loras=true) over SSH" },
                    "include_loras": { "type": "boolean", "description": "Also return installed LoRA adapters (id, scope, size_mb, trigger_words) from disk" },
                    "model": { "type": "string", "description": "Optional model ID hint used to prioritize matching LoRA scopes when include_loras=true" },
                    "matched_only": { "type": "boolean", "description": "When include_loras=true and model is set, return only LoRAs matching that model scope (saves context tokens)" }
                }
            }
        }),
        json!({
            "name": "mira_chat",
            "description": "Send a text, multi-image, or video prompt to Mira's local Apple Silicon Splash LLM/VLM (or colab/<model> when explicitly requested).",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string", "description": "User prompt text" },
                    "model": { "type": "string", "description": "Optional model ID override" },
                    "system": { "type": "string", "description": "Optional system instruction" },
                    "image_paths": { "type": "array", "items": { "type": "string" }, "description": "Local image paths for multimodal vision input (uses /v1/vision/cache when <=8 MiB)" },
                    "image_path": { "type": "string", "description": "Single local image path (shorthand for image_paths)" },
                    "video_path": { "type": "string", "description": "Optional local video path for multimodal video input" },
                    "json_schema": { "type": "string", "description": "Optional JSON Schema (inline JSON string or path to .json file)" },
                    "json_object": { "type": "boolean", "description": "Request OpenAI json_object response_format" },
                    "session_id": { "type": "string", "description": "Optional session ID sent via X-Mira-Session-Id for KV prefix affinity" },
                    "temperature": { "type": "number" },
                    "max_tokens": { "type": "integer" },
                    "reasoning_effort": { "type": "string", "description": "Optional reasoning effort tier (low, medium, high, xhigh; or none for Qwen)" }
                }
            }
        }),
        json!({
            "name": "mira_speak",
            "description": "Synthesize speech locally via Qwen3-TTS (supports multi-style cloned voices, CustomVoice instruct, prosody controls, and ASR verification) or list voices.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Text to synthesize (required unless list_voices=true)" },
                    "voice": { "type": "string", "description": "Voice ID or preset (default: Vivian)" },
                    "style": { "type": "string", "description": "Optional style ID for multi-style cloned voices" },
                    "language": { "type": "string", "description": "Spoken language (default: chinese)" },
                    "instruct": { "type": "string", "description": "Optional emotion/style instruction for CustomVoice presets" },
                    "temperature": { "type": "number" },
                    "top_p": { "type": "number" },
                    "top_k": { "type": "integer" },
                    "repetition_penalty": { "type": "number" },
                    "verify_asr": { "type": "boolean" },
                    "loudnorm": { "type": "boolean" },
                    "list_voices": { "type": "boolean" },
                    "out_path": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "mira_transcribe",
            "description": "Transcribe a local audio or video file via Qwen3-ASR (plain text and SRT subtitles).",
            "inputSchema": {
                "type": "object",
                "required": ["file_path"],
                "properties": {
                    "file_path": { "type": "string", "description": "Local path to audio or video file" },
                    "language": { "type": "string", "description": "Language hint (default: Chinese)" },
                    "srt": { "type": "boolean", "description": "Write SRT subtitles when out_path is provided" },
                    "out_path": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "mira_generate_image",
            "description": "Generate or edit an image using configured compute routing. Supports single & multi-character profiles (character / characters), pose_reference_path isolation, and multi-reference editing.",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string" },
                    "node": { "type": "string" },
                    "model": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "steps": { "type": "integer" },
                    "guidance": { "type": "number" },
                    "seed": { "type": "integer" },
                    "negative_prompt": { "type": "string" },
                    "character": { "type": "string", "description": "Single character profile ID (or comma-separated IDs) to inject face anchor(s) and hard constraints" },
                    "characters": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Ordered character profile IDs for single or multi-character generation (e.g. [\"alice\", \"bob\"])"
                    },
                    "pose_reference_path": { "type": "string" },
                    "reference_paths": { "type": "array", "items": { "type": "string" } },
                    "encoder": { "type": "string" },
                    "strength": { "type": "number" },
                    "lora": { "type": "string", "description": "Single LoRA id or comma-separated stacked syntax `name:scale,name2:scale2` (discover via mira_models with include_loras=true)" },
                    "lora_scale": { "type": "number" },
                    "loras": {
                        "type": "array",
                        "description": "Optional structured multi-LoRA list (up to 3 stacked LoRAs)",
                        "items": {
                            "type": "object",
                            "required": ["name"],
                            "properties": {
                                "name": { "type": "string" },
                                "scale": { "type": "number" }
                            }
                        }
                    },
                    "compare_group": { "type": "string", "description": "Optional shared tag linking A/B comparison runs in the Studio gallery" },
                    "out_path": { "type": "string" },
                    "wait": { "type": "boolean", "description": "Wait for job completion via SSE (default: true)" }
                }
            }
        }),
        json!({
            "name": "mira_generate_video",
            "description": "Generate a video with native audio on supported models. Supports I2V, Ref2V, single & multi-character profiles (character / characters), and from_last_frame continuation.",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string" },
                    "node": { "type": "string" },
                    "model": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "num_frames": { "type": "integer" },
                    "fps": { "type": "integer" },
                    "steps": { "type": "integer" },
                    "guidance": { "type": "number" },
                    "seed": { "type": "integer" },
                    "negative_prompt": { "type": "string" },
                    "character": { "type": "string", "description": "Single character profile ID (or comma-separated IDs)" },
                    "characters": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Ordered character profile IDs for single or multi-character video (e.g. Ref2V [\"alice\", \"bob\"])"
                    },
                    "reference_paths": { "type": "array", "items": { "type": "string" } },
                    "from_last_frame": { "type": "string" },
                    "ref_audio_path": { "type": "string" },
                    "encoder": { "type": "string" },
                    "lora": { "type": "string", "description": "Single LoRA id or comma-separated stacked syntax `name:scale,name2:scale2` (discover via mira_models with include_loras=true)" },
                    "lora_scale": { "type": "number" },
                    "loras": {
                        "type": "array",
                        "description": "Optional structured multi-LoRA list (up to 3 stacked LoRAs)",
                        "items": {
                            "type": "object",
                            "required": ["name"],
                            "properties": {
                                "name": { "type": "string" },
                                "scale": { "type": "number" }
                            }
                        }
                    },
                    "compare_group": { "type": "string", "description": "Optional shared tag linking A/B comparison runs in the Studio gallery" },
                    "out_path": { "type": "string" },
                    "wait": { "type": "boolean", "description": "Wait for job completion via SSE (default: true)" }
                }
            }
        }),
        json!({
            "name": "mira_generate_music",
            "description": "Generate music locally on Apple Silicon MLX (MiniMax-Music3) with optional FLAC/MP3/M4A/WAV export.",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string" },
                    "lyrics": { "type": "string" },
                    "instrumental": { "type": "boolean" },
                    "duration_sec": { "type": "integer" },
                    "steps": { "type": "integer" },
                    "seed": { "type": "integer" },
                    "format": { "type": "string", "enum": ["flac", "mp3", "m4a", "wav"] },
                    "out_path": { "type": "string" },
                    "wait": { "type": "boolean", "description": "Wait for job completion via SSE (default: true)" }
                }
            }
        }),
        json!({
            "name": "mira_job_status",
            "description": "Manage asynchronous Mira jobs: list active/recent jobs, inspect status/artifacts, wait via SSE, cancel, retry remote fetch, or save primary artifact.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "get", "wait", "cancel", "fetch", "save_artifact"],
                        "description": "Operation to perform (default: list)"
                    },
                    "job_id": { "type": "string" },
                    "modality": { "type": "string" },
                    "limit": { "type": "integer" },
                    "output_path": { "type": "string" },
                    "format": { "type": "string", "enum": ["flac", "mp3", "m4a", "wav"] }
                }
            }
        }),
        json!({
            "name": "mira_memory_release",
            "description": "Release unified memory from a loaded local Splash model (or all loaded unpinned models when model_id is omitted).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_id": { "type": "string", "description": "Optional specific local model ID to release; omit to release all loaded unpinned models" }
                }
            }
        }),
    ];

    if admin {
        tools.extend(admin_tool_definitions());
    }
    tools
}

fn admin_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "mira_model_import",
            "description": "Import existing local model weights (GGUF file or MLX/Splash directory) in-place without copying.",
            "inputSchema": {
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": { "type": "string" },
                    "node": { "type": "string" },
                    "name": { "type": "string" },
                    "modality": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "mira_model_delete_plan",
            "description": "Preview a safe two-phase model deletion plan and obtain a plan_token without deleting files.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" },
                    "node": { "type": "string" },
                    "delete_files": { "type": "boolean" },
                    "permanent": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "mira_model_delete",
            "description": "Execute a previewed model deletion using plan_token from mira_model_delete_plan and confirm=true.",
            "inputSchema": {
                "type": "object",
                "required": ["id", "plan_token", "confirm"],
                "properties": {
                    "id": { "type": "string" },
                    "plan_token": { "type": "string" },
                    "confirm": { "type": "boolean" },
                    "node": { "type": "string" },
                    "delete_files": { "type": "boolean" },
                    "permanent": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "mira_model_download_preview",
            "description": "Preview repository files, target directory, free disk space, license, and custom-code flags before downloading.",
            "inputSchema": {
                "type": "object",
                "required": ["repo_or_url"],
                "properties": {
                    "repo_or_url": { "type": "string" },
                    "node": { "type": "string" },
                    "revision": { "type": "string" },
                    "source": { "type": "string" },
                    "modality": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "mira_model_test",
            "description": "Run an end-to-end evaluation suite (quick, scenario, or standard) against a model on its node.",
            "inputSchema": {
                "type": "object",
                "required": ["model_id"],
                "properties": {
                    "model_id": { "type": "string" },
                    "node": { "type": "string" },
                    "suite": { "type": "string", "enum": ["quick", "scenario", "standard"] },
                    "scenarios": { "type": "array", "items": { "type": "string" } },
                    "reasoning_effort": { "type": "string" },
                    "allow_cloud_wake": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "mira_eval_results",
            "description": "Inspect model evaluation runs or compare runs/models side-by-side.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": { "type": "string" },
                    "model_id": { "type": "string" },
                    "limit": { "type": "integer" },
                    "compare_run_ids": { "type": "array", "items": { "type": "string" } },
                    "compare_model_ids": { "type": "array", "items": { "type": "string" } },
                    "node": { "type": "string" },
                    "suite": { "type": "string", "enum": ["quick", "standard"] }
                }
            }
        }),
        json!({
            "name": "mira_nodes",
            "description": "List configured Mira compute nodes or probe a specific node's hardware readiness.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "probe"] },
                    "node_id": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "mira_enhance",
            "description": "Enhance an image or video generation prompt using a warm local Splash LLM.",
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": { "type": "string" },
                    "modality": { "type": "string", "enum": ["image", "video"] },
                    "target_model": { "type": "string" },
                    "chat_model": { "type": "string" },
                    "language": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "mira_characters",
            "description": "Manage local character profiles and generate 1024x1024 head face anchors.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "show", "save", "anchor", "delete"] },
                    "target": { "type": "string" },
                    "name": { "type": "string" },
                    "face_path": { "type": "string" },
                    "constraints": { "type": "array", "items": { "type": "string" } },
                    "clear_constraints": { "type": "boolean" },
                    "negative": { "type": "string" },
                    "voice": { "type": "string" },
                    "force": { "type": "boolean" },
                    "from_path": { "type": "string" },
                    "crop": { "type": "string" },
                    "prompt": { "type": "string" },
                    "apply": { "type": "boolean" },
                    "node": { "type": "string" },
                    "model": { "type": "string" },
                    "seed": { "type": "integer" },
                    "encoder": { "type": "string" },
                    "out_path": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "mira_colab_control",
            "description": "Control the elastic Colab GPU gateway and remote VLM lifecycle. Only wake Colab when explicitly requested.",
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "wake", "stop", "vlm_status", "vlm_load", "vlm_sleep", "vlm_unload", "vlm_wake", "prepare"]
                    },
                    "accelerator_order": { "type": "array", "items": { "type": "string" } },
                    "fallback_timeout_secs": { "type": "integer" },
                    "idle_timeout_min": { "type": "integer" },
                    "profile": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "mira_run_workflow",
            "description": "Execute a PEP 723 Python workflow script on the ephemeral WSL CUDA runner.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string" },
                    "script_path": { "type": "string" },
                    "node": { "type": "string" },
                    "name": { "type": "string" },
                    "args": { "type": "array", "items": { "type": "string" } },
                    "input_paths": { "type": "array", "items": { "type": "string" } },
                    "timeout_secs": { "type": "integer" },
                    "wait": { "type": "boolean" }
                }
            }
        }),
    ]
}

fn is_daily_driver_tool(name: &str) -> bool {
    matches!(
        name,
        "mira_status"
            | "mira_models"
            | "mira_chat"
            | "mira_speak"
            | "mira_transcribe"
            | "mira_generate_image"
            | "mira_generate_video"
            | "mira_generate_music"
            | "mira_job_status"
            | "mira_memory_release"
    )
}

fn is_tool_allowed(name: &str, admin: bool) -> bool {
    if is_daily_driver_tool(name) {
        return true;
    }
    if !admin {
        return false;
    }
    matches!(
        name,
        "mira_model_import"
            | "mira_model_delete_plan"
            | "mira_model_delete"
            | "mira_model_download_preview"
            | "mira_model_test"
            | "mira_eval_results"
            | "mira_nodes"
            | "mira_enhance"
            | "mira_image"
            | "mira_characters"
            | "mira_video"
            | "mira_music"
            | "mira_tts"
            | "mira_asr"
            | "mira_colab_control"
            | "mira_run_workflow"
            | "mira_jobs"
    )
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| CliError::Usage(format!("missing required string parameter '{key}'")).into())
}

fn opt_str(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
}

fn opt_bool(args: &Value, key: &str, default: bool) -> bool {
    args.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn opt_str_list(args: &Value, key: &str) -> Vec<String> {
    args.get(key)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default()
}

async fn dispatch_tool_call(client: &DaemonClient, name: &str, args: &Value) -> Result<Value> {
    match name {
        "mira_status" => {
            client
                .get_json("/api/overview", Duration::from_secs(5))
                .await
        }
        "mira_models" => {
            let refresh_wsl = opt_bool(args, "refresh_wsl", false);
            let path = if refresh_wsl {
                "/api/catalog?refresh_wsl=true"
            } else {
                "/api/catalog"
            };
            let mut data = client.get_json(path, Duration::from_secs(30)).await?;
            if let Some(node_filter) = opt_str(args, "node")
                && let Some(models) = data.get_mut("models").and_then(|v| v.as_array_mut())
            {
                models.retain(|m| {
                    m.get("node")
                        .and_then(|v| v.as_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case(&node_filter))
                });
            }
            if opt_bool(args, "include_loras", false) {
                let encode_q = |raw: &str| {
                    let mut out = String::with_capacity(raw.len());
                    for b in raw.bytes() {
                        match b {
                            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                                out.push(b as char);
                            }
                            _ => {
                                use std::fmt::Write as _;
                                let _ = write!(&mut out, "%{b:02X}");
                            }
                        }
                    }
                    out
                };
                let mut qs = Vec::new();
                if let Some(n) = opt_str(args, "node")
                    && !n.trim().is_empty()
                {
                    qs.push(format!("node={}", encode_q(n.trim())));
                }
                if let Some(m) = opt_str(args, "model")
                    && !m.trim().is_empty()
                {
                    qs.push(format!("model={}", encode_q(m.trim())));
                }
                if refresh_wsl {
                    qs.push("refresh=true".to_string());
                }
                if opt_bool(args, "matched_only", false) {
                    qs.push("matched_only=true".to_string());
                }
                let lora_path = if qs.is_empty() {
                    "/api/loras".to_string()
                } else {
                    format!("/api/loras?{}", qs.join("&"))
                };
                if let Ok(lora_data) = client.get_json(&lora_path, Duration::from_secs(20)).await {
                    data["loras"] = lora_data.get("loras").cloned().unwrap_or_else(|| json!([]));
                    data["loras_dir"] = lora_data
                        .get("loras_dir")
                        .cloned()
                        .unwrap_or_else(|| json!(""));
                }
            }
            Ok(data)
        }
        "mira_model_import" => {
            let path = req_str(args, "path")?;
            let node = opt_str(args, "node").unwrap_or_else(|| "mac_local".to_string());
            let body = json!({
                "node": node,
                "path": path,
                "name": opt_str(args, "name"),
                "modality": opt_str(args, "modality"),
            });
            client
                .post_json("/api/catalog/import", Some(&body), Duration::from_secs(30))
                .await
        }
        "mira_model_delete_plan" => {
            let id = req_str(args, "id")?;
            let node = opt_str(args, "node").unwrap_or_else(|| "mac_local".to_string());
            let delete_files = opt_bool(args, "delete_files", false);
            let permanent = opt_bool(args, "permanent", false);
            let body = json!({
                "node": node,
                "id": id,
                "delete_files": delete_files,
                "permanent": permanent,
            });
            client
                .post_json(
                    "/api/catalog/delete-plan",
                    Some(&body),
                    Duration::from_secs(30),
                )
                .await
        }
        "mira_model_delete" => {
            let id = req_str(args, "id")?;
            let plan_token = req_str(args, "plan_token")?;
            if args.get("confirm").and_then(|v| v.as_bool()) != Some(true) {
                return Err(CliError::Usage(
                    "mira_model_delete requires confirm=true and a valid plan_token from mira_model_delete_plan"
                        .to_string(),
                )
                .into());
            }
            let node = opt_str(args, "node").unwrap_or_else(|| "mac_local".to_string());
            let delete_files = opt_bool(args, "delete_files", false);
            let permanent = opt_bool(args, "permanent", false);
            let body = json!({
                "plan_token": plan_token,
                "node": node,
                "id": id,
                "delete_files": delete_files,
                "permanent": permanent,
                "confirm": true,
            });
            client
                .post_json(
                    "/api/catalog/delete-execute",
                    Some(&body),
                    Duration::from_secs(60),
                )
                .await
        }
        "mira_model_download_preview" => {
            let repo_or_url = req_str(args, "repo_or_url")?;
            let node = opt_str(args, "node").unwrap_or_else(|| "mac_local".to_string());
            let body = json!({
                "repo_or_url": repo_or_url,
                "node": node,
                "revision": opt_str(args, "revision"),
                "source": opt_str(args, "source"),
                "modality": opt_str(args, "modality"),
            });
            client
                .post_json(
                    "/api/catalog/download-preview",
                    Some(&body),
                    Duration::from_secs(45),
                )
                .await
        }
        "mira_model_test" => {
            let model_id = req_str(args, "model_id")?;
            let node = opt_str(args, "node").unwrap_or_else(|| "mac_local".to_string());
            let suite = opt_str(args, "suite").unwrap_or_else(|| "quick".to_string());
            let scenarios = args
                .get("scenarios")
                .map(|value| serde_json::from_value::<Option<Vec<String>>>(value.clone()))
                .transpose()
                .map_err(|_| CliError::Usage("'scenarios' must be an array of strings".into()))?
                .flatten()
                .unwrap_or_default();
            super::nodes::run_model_eval(
                client,
                &node,
                model_id,
                &suite,
                &scenarios,
                opt_str(args, "reasoning_effort").as_deref(),
                opt_bool(args, "allow_cloud_wake", false),
            )
            .await
        }
        "mira_eval_results" => {
            if let Some(run_id) = opt_str(args, "run_id")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                return client
                    .get_json(&format!("/api/eval/runs/{run_id}"), Duration::from_secs(20))
                    .await;
            }
            let compare_run_ids = opt_str_list(args, "compare_run_ids");
            let compare_model_ids = opt_str_list(args, "compare_model_ids");
            if !compare_run_ids.is_empty() || !compare_model_ids.is_empty() {
                let mut body = serde_json::Map::new();
                if !compare_run_ids.is_empty() {
                    body.insert("run_ids".to_string(), json!(compare_run_ids));
                }
                if !compare_model_ids.is_empty() {
                    body.insert("model_ids".to_string(), json!(compare_model_ids));
                    body.insert(
                        "node".to_string(),
                        json!(opt_str(args, "node").unwrap_or_else(|| "mac_local".to_string())),
                    );
                    if let Some(suite) = opt_str(args, "suite") {
                        body.insert("suite".to_string(), json!(suite));
                    }
                }
                let payload = Value::Object(body);
                return client
                    .post_json("/api/eval/compare", Some(&payload), Duration::from_secs(60))
                    .await;
            }
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(20);
            let mut path = format!("/api/eval/runs?limit={limit}");
            if let Some(mid) = opt_str(args, "model_id")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                let encoded = mid.replace(' ', "%20").replace('/', "%2F");
                path.push_str(&format!("&model_id={encoded}"));
            }
            client.get_json(&path, Duration::from_secs(20)).await
        }
        "mira_nodes" => {
            let action = opt_str(args, "action").unwrap_or_else(|| "list".to_string());
            match action.as_str() {
                "list" => client.get_json("/api/nodes", Duration::from_secs(10)).await,
                "probe" => {
                    let id = req_str(args, "node_id")?;
                    client
                        .post_json(
                            &format!("/api/nodes/{id}/probe"),
                            None,
                            Duration::from_secs(20),
                        )
                        .await
                }
                other => Err(CliError::Usage(format!(
                    "unsupported mira_nodes action '{other}' (expected list or probe)"
                ))
                .into()),
            }
        }
        "mira_chat" => {
            let prompt = req_str(args, "prompt")?.to_string();
            let mut images: Vec<PathBuf> = opt_str_list(args, "image_paths")
                .into_iter()
                .map(PathBuf::from)
                .collect();
            if let Some(single_img) = opt_str(args, "image_path") {
                images.push(PathBuf::from(single_img));
            }
            let response_format = build_response_format(
                opt_str(args, "json_schema").as_deref(),
                opt_bool(args, "json_object", false),
            )?;
            let opts = ChatRequestOptions {
                model: opt_str(args, "model"),
                system: opt_str(args, "system"),
                images,
                video: opt_str(args, "video_path").map(PathBuf::from),
                response_format,
                history_messages: Vec::new(),
                session_id: opt_str(args, "session_id"),
                temperature: args
                    .get("temperature")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                max_tokens: args
                    .get("max_tokens")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32),
                reasoning_effort: opt_str(args, "reasoning_effort"),
            };
            execute_chat_with_options(client, prompt, &opts).await
        }
        "mira_memory_release" => {
            if let Some(model_id) = opt_str(args, "model_id")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                let res = client
                    .post_json(
                        &format!("/api/models/{model_id}/release"),
                        None,
                        Duration::from_secs(30),
                    )
                    .await?;
                return Ok(json!({
                    "ok": true,
                    "released": [model_id],
                    "detail": res,
                }));
            }
            let models_resp = client
                .get_json("/api/models", Duration::from_secs(10))
                .await?;
            let mut released = Vec::new();
            if let Some(list) = models_resp.get("models").and_then(|v| v.as_array()) {
                for m in list {
                    let state = m.get("state").and_then(|v| v.as_str()).unwrap_or("");
                    let pinned = m.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false);
                    if state == "loaded"
                        && !pinned
                        && let Some(id) = m.get("model_id").and_then(|v| v.as_str())
                    {
                        let _ = client
                            .post_json(
                                &format!("/api/models/{id}/release"),
                                None,
                                Duration::from_secs(30),
                            )
                            .await;
                        released.push(id.to_string());
                    }
                }
            }
            Ok(json!({
                "ok": true,
                "released": released,
            }))
        }
        "mira_enhance" => {
            let prompt = req_str(args, "prompt")?.to_string();
            let modality = opt_str(args, "modality").unwrap_or_else(|| "image".to_string());
            execute_enhance(
                client,
                prompt,
                modality,
                opt_str(args, "target_model"),
                opt_str(args, "chat_model"),
                opt_str(args, "language"),
            )
            .await
        }
        "mira_generate_image" | "mira_image" => {
            let prompt = req_str(args, "prompt")?.to_string();
            let refs: Vec<PathBuf> = opt_str_list(args, "reference_paths")
                .into_iter()
                .map(PathBuf::from)
                .collect();
            let characters = parse_character_specs(
                opt_str(args, "character").as_deref(),
                &opt_str_list(args, "characters"),
            );
            let pose_ref = opt_str(args, "pose_reference_path").map(PathBuf::from);
            let (body, warnings) = prepare_image_request_body(
                &client.cfg,
                ImagePayloadInput {
                    prompt,
                    node: opt_str(args, "node"),
                    model: opt_str(args, "model"),
                    width: args.get("width").and_then(|v| v.as_u64()).map(|v| v as u32),
                    height: args
                        .get("height")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as u32),
                    steps: args.get("steps").and_then(|v| v.as_u64()).map(|v| v as u32),
                    guidance: args
                        .get("guidance")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32),
                    seed: args.get("seed").and_then(|v| v.as_i64()),
                    negative: opt_str(args, "negative_prompt"),
                    references: &refs,
                    characters: &characters,
                    pose_ref: pose_ref.as_deref(),
                    encoder: opt_str(args, "encoder"),
                    strength: args
                        .get("strength")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32),
                    lora: opt_str(args, "lora"),
                    lora_scale: args
                        .get("lora_scale")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32),
                },
            )?;
            let mut body = body;
            if let Some(loras_val) = args.get("loras")
                && loras_val.is_array()
            {
                body["loras"] = loras_val.clone();
            }
            if let Some(cg) = opt_str(args, "compare_group") {
                body["compare_group"] = json!(cg);
            }
            let submitted = client
                .post_json("/api/images/generate", Some(&body), Duration::from_secs(30))
                .await?;
            let out_path = opt_str(args, "out_path").map(PathBuf::from);
            let wait = opt_bool(args, "wait", true);
            let mut result =
                finish_async_media_job(client, submitted, out_path.as_deref(), None, wait, false)
                    .await?;
            if !warnings.is_empty() {
                result["warnings"] = json!(warnings);
            }
            Ok(result)
        }
        "mira_characters" => {
            let chars_dir = expand_tilde(&client.cfg.storage.characters_dir);
            let action = opt_str(args, "action")
                .unwrap_or_else(|| "list".to_string())
                .trim()
                .to_ascii_lowercase();
            match action.as_str() {
                "list" => {
                    let chars = list_characters(&chars_dir);
                    Ok(json!({
                        "characters_dir": chars_dir.display().to_string(),
                        "characters": chars,
                    }))
                }
                "show" => {
                    let target = req_str(args, "target")?;
                    let resolved = resolve_character(&chars_dir, target)
                        .map_err(|e| CliError::Usage(e.to_string()))?;
                    Ok(serde_json::to_value(resolved)?)
                }
                "save" => {
                    let target = req_str(args, "target")?;
                    let name = opt_str(args, "name");
                    let face = opt_str(args, "face_path").map(PathBuf::from);
                    let constraints = opt_str_list(args, "constraints");
                    let clear_constraints = opt_bool(args, "clear_constraints", false);
                    let negative = opt_str(args, "negative");
                    let voice = opt_str(args, "voice");
                    let force_low_res = opt_bool(args, "force", false);
                    let saved = save_character(
                        &chars_dir,
                        target,
                        SaveCharacterParams {
                            name: name.as_deref(),
                            face_source: face.as_deref(),
                            add_constraints: &constraints,
                            clear_constraints,
                            negative: negative.as_deref(),
                            voice: voice.as_deref(),
                            force_low_res,
                        },
                    )
                    .map_err(|e| CliError::Usage(e.to_string()))?;
                    Ok(serde_json::to_value(saved)?)
                }
                "anchor" => {
                    let target = req_str(args, "target")?.to_string();
                    let from = PathBuf::from(req_str(args, "from_path")?);
                    let crop = opt_str(args, "crop").unwrap_or_else(|| "none".to_string());
                    execute_char_anchor(
                        client,
                        AnchorExecParams {
                            target,
                            from,
                            crop,
                            prompt: opt_str(args, "prompt"),
                            apply: opt_bool(args, "apply", false),
                            node: opt_str(args, "node"),
                            model: opt_str(args, "model"),
                            seed: args.get("seed").and_then(|v| v.as_i64()),
                            encoder: opt_str(args, "encoder"),
                            out: opt_str(args, "out_path").map(PathBuf::from),
                        },
                        false,
                    )
                    .await
                }
                "delete" => {
                    let target = req_str(args, "target")?;
                    let removed = delete_character(&chars_dir, target)
                        .map_err(|e| CliError::Usage(e.to_string()))?;
                    Ok(json!({
                        "ok": true,
                        "id": target,
                        "removed_dir": removed.display().to_string(),
                    }))
                }
                other => Err(CliError::Usage(format!(
                    "unsupported mira_characters action '{other}' (expected list, show, save, anchor, or delete)"
                ))
                .into()),
            }
        }
        "mira_generate_video" | "mira_video" => {
            let prompt = req_str(args, "prompt")?;
            let refs: Vec<PathBuf> = opt_str_list(args, "reference_paths")
                .into_iter()
                .map(PathBuf::from)
                .collect();
            let from_last = opt_str(args, "from_last_frame").map(PathBuf::from);
            let characters = parse_character_specs(
                opt_str(args, "character").as_deref(),
                &opt_str_list(args, "characters"),
            );
            let vid_inputs = prepare_video_character_inputs(
                &client.cfg,
                &characters,
                prompt,
                from_last.as_deref(),
                &refs,
                opt_str(args, "negative_prompt"),
            )?;
            let mut body = json!({ "prompt": vid_inputs.prompt });
            let obj = body.as_object_mut().unwrap();
            for key in [
                "node",
                "model",
                "width",
                "height",
                "num_frames",
                "fps",
                "steps",
                "guidance",
                "seed",
                "encoder",
                "lora",
                "lora_scale",
                "loras",
                "compare_group",
            ] {
                if let Some(v) = args.get(key)
                    && !v.is_null()
                {
                    obj.insert(key.to_string(), v.clone());
                }
            }
            if let Some(neg) = vid_inputs.negative_prompt {
                obj.insert("negative_prompt".into(), json!(neg));
            }
            if !vid_inputs.encoded_refs.is_empty() {
                obj.insert(
                    "input_image_base64".into(),
                    json!(vid_inputs.encoded_refs[0]),
                );
                if vid_inputs.encoded_refs.len() > 1 {
                    obj.insert("input_images_base64".into(), json!(vid_inputs.encoded_refs));
                }
            }
            if let Some(audio) = opt_str(args, "ref_audio_path") {
                obj.insert(
                    "input_audio_base64".into(),
                    json!(read_file_as_base64(Path::new(&audio))?),
                );
            }
            let submitted = client
                .post_json("/api/videos/generate", Some(&body), Duration::from_secs(30))
                .await?;
            let out_path = opt_str(args, "out_path").map(PathBuf::from);
            let wait = opt_bool(args, "wait", true);
            let mut result =
                finish_async_media_job(client, submitted, out_path.as_deref(), None, wait, false)
                    .await?;
            if !vid_inputs.warnings.is_empty() {
                result["warnings"] = json!(vid_inputs.warnings);
            }
            Ok(result)
        }
        "mira_generate_music" | "mira_music" => {
            let prompt = req_str(args, "prompt")?;
            let mut body = json!({
                "prompt": prompt,
                "instrumental": opt_bool(args, "instrumental", false),
                "duration_sec": args.get("duration_sec").and_then(|v| v.as_u64()).unwrap_or(30),
                "steps": args.get("steps").and_then(|v| v.as_u64()).unwrap_or(30),
            });
            let obj = body.as_object_mut().unwrap();
            if let Some(lyrics) = opt_str(args, "lyrics") {
                obj.insert("lyrics".into(), json!(lyrics));
            }
            if let Some(seed) = args.get("seed").and_then(|v| v.as_i64()) {
                obj.insert("seed".into(), json!(seed));
            }
            let out_path = opt_str(args, "out_path").map(PathBuf::from);
            let export_fmt = opt_str(args, "format").or_else(|| {
                out_path
                    .as_ref()
                    .and_then(|p| p.extension())
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .filter(|e| matches!(e.as_str(), "flac" | "mp3" | "m4a" | "wav"))
            });
            let submitted = client
                .post_json("/api/music/generate", Some(&body), Duration::from_secs(30))
                .await?;
            let wait = opt_bool(args, "wait", true);
            finish_async_media_job(
                client,
                submitted,
                out_path.as_deref(),
                export_fmt.as_deref(),
                wait,
                false,
            )
            .await
        }
        "mira_speak" | "mira_tts" => {
            if opt_bool(args, "list_voices", false) {
                return client
                    .get_json("/api/voices", Duration::from_secs(15))
                    .await;
            }
            let text = req_str(args, "text")?;
            let mut body = json!({
                "input": text,
                "voice": opt_str(args, "voice").unwrap_or_else(|| "Vivian".to_string()),
                "language": opt_str(args, "language").unwrap_or_else(|| "chinese".to_string()),
                "verify_asr": opt_bool(args, "verify_asr", false),
                "loudnorm": opt_bool(args, "loudnorm", true),
            });
            if let Some(style) = opt_str(args, "style")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                body["style"] = json!(style);
            }
            if let Some(inst) = opt_str(args, "instruct")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                body["instruct"] = json!(inst);
            }
            for key in ["temperature", "top_p", "top_k", "repetition_penalty"] {
                if let Some(v) = args.get(key)
                    && !v.is_null()
                {
                    body[key] = v.clone();
                }
            }
            let mut data = client
                .post_json(
                    "/api/voice/synthesize",
                    Some(&body),
                    Duration::from_secs(600),
                )
                .await?;
            if let Some(dest_str) = opt_str(args, "out_path") {
                let dest = PathBuf::from(dest_str);
                if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                let art_path = data
                    .get("artifact_path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !art_path.is_empty() && Path::new(art_path).is_file() {
                    fs::copy(art_path, &dest)?;
                } else if let Some(url) = data.get("artifact_url").and_then(|v| v.as_str()) {
                    client.download_artifact_url(url, None, &dest).await?;
                }
                data["saved_to"] = json!(dest.display().to_string());
            }
            Ok(data)
        }
        "mira_transcribe" | "mira_asr" => {
            let file_path = PathBuf::from(req_str(args, "file_path")?);
            let language = opt_str(args, "language").unwrap_or_else(|| "Chinese".to_string());
            let bytes = fs::read(&file_path)
                .with_context(|| format!("failed to read audio file {}", file_path.display()))?;
            let filename = file_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("audio.wav");
            let (content_type, body) = build_transcription_multipart(filename, &bytes, &language);
            let mut data = client
                .post_multipart_json(
                    "/api/voice/transcribe",
                    content_type,
                    body,
                    Duration::from_secs(600),
                )
                .await?;
            if let Some(dest_str) = opt_str(args, "out_path") {
                let dest = PathBuf::from(dest_str);
                if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                let rendered = if opt_bool(args, "srt", false) {
                    data.get("srt").and_then(|v| v.as_str()).unwrap_or("")
                } else {
                    data.get("text").and_then(|v| v.as_str()).unwrap_or("")
                };
                fs::write(&dest, rendered)?;
                data["saved_to"] = json!(dest.display().to_string());
            }
            Ok(data)
        }
        "mira_colab_control" => {
            let action = req_str(args, "action")?.trim().to_ascii_lowercase();
            match action.as_str() {
                "status" => {
                    client
                        .get_json("/api/colab/status", Duration::from_secs(15))
                        .await
                }
                "wake" => {
                    let mut body = serde_json::Map::new();
                    for key in [
                        "accelerator_order",
                        "fallback_timeout_secs",
                        "idle_timeout_min",
                        "profile",
                    ] {
                        if let Some(v) = args.get(key)
                            && !v.is_null()
                        {
                            body.insert(key.to_string(), v.clone());
                        }
                    }
                    let payload = Value::Object(body);
                    client
                        .post_json("/api/colab/wake", Some(&payload), Duration::from_secs(20))
                        .await
                }
                "stop" => {
                    client
                        .post_json("/api/colab/stop", None, Duration::from_secs(20))
                        .await
                }
                "prepare" => {
                    client
                        .post_json("/api/colab/prepare", None, Duration::from_secs(20))
                        .await
                }
                "vlm_status" => {
                    client
                        .get_json("/api/colab/vlm/status", Duration::from_secs(15))
                        .await
                }
                "vlm_load" | "vlm_sleep" | "vlm_unload" | "vlm_wake" => {
                    let vlm_act = action.strip_prefix("vlm_").unwrap();
                    client
                        .post_json(
                            &format!("/api/colab/vlm/{vlm_act}"),
                            None,
                            Duration::from_secs(900),
                        )
                        .await
                }
                other => Err(CliError::Usage(format!(
                    "unsupported mira_colab_control action '{other}'"
                ))
                .into()),
            }
        }
        "mira_run_workflow" => {
            let (source, default_name) = if let Some(inline) = opt_str(args, "script") {
                (inline, "workflow.py".to_string())
            } else if let Some(path_str) = opt_str(args, "script_path") {
                let path = PathBuf::from(path_str);
                let src = fs::read_to_string(&path)
                    .with_context(|| format!("failed to read script {}", path.display()))?;
                let fname = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("workflow.py")
                    .to_string();
                (src, fname)
            } else {
                return Err(CliError::Usage(
                    "mira_run_workflow requires either 'script' or 'script_path'".to_string(),
                )
                .into());
            };
            let name = opt_str(args, "name").unwrap_or(default_name);
            let script_args = opt_str_list(args, "args");
            let raw_inputs = opt_str_list(args, "input_paths");
            let mut input_files = Vec::with_capacity(raw_inputs.len());
            for p in &raw_inputs {
                input_files.push(super::media::encode_workflow_input_file(Path::new(p))?);
            }
            let timeout_secs = args
                .get("timeout_secs")
                .and_then(|v| v.as_u64())
                .unwrap_or(1800);
            let mut payload = json!({
                "name": name,
                "script": source,
                "args": script_args,
                "modality": "workflow",
                "timeout_secs": timeout_secs,
                "input_files": input_files,
            });
            if let Some(node) = opt_str(args, "node")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                payload["node"] = json!(node);
            }
            let submitted = client
                .post_json("/v1/workflows/run", Some(&payload), Duration::from_secs(30))
                .await?;
            let wait = opt_bool(args, "wait", true);
            if !wait {
                return Ok(submitted);
            }
            let job_id = submitted
                .get("job_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliError::General(format!("missing job_id: {submitted}")))?;
            let job = client.stream_job_until_done(job_id, |_| {}).await?;
            let status = job
                .get("status")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            if status != "succeeded" {
                let err_msg = job
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("workflow failed");
                return Err(
                    CliError::General(format!("workflow {job_id} {status}: {err_msg}")).into(),
                );
            }
            Ok(job)
        }
        "mira_job_status" | "mira_jobs" => {
            let action = opt_str(args, "action")
                .unwrap_or_else(|| "list".to_string())
                .trim()
                .to_ascii_lowercase();
            match action.as_str() {
                "list" => {
                    let limit = args
                        .get("limit")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                        .unwrap_or(20);
                    let modality = opt_str(args, "modality");
                    client.list_jobs(limit, modality.as_deref()).await
                }
                "get" => {
                    let job_id = req_str(args, "job_id")?;
                    client.get_job(job_id).await
                }
                "wait" => {
                    let job_id = req_str(args, "job_id")?;
                    let out_path = opt_str(args, "output_path")
                        .or_else(|| opt_str(args, "out_path"))
                        .map(PathBuf::from);
                    let export_fmt = opt_str(args, "format")
                        .or_else(|| infer_audio_export_format(out_path.as_deref()));
                    finish_async_media_job(
                        client,
                        json!({ "job_id": job_id }),
                        out_path.as_deref(),
                        export_fmt.as_deref(),
                        true,
                        false,
                    )
                    .await
                }
                "cancel" => {
                    let job_id = req_str(args, "job_id")?;
                    client.cancel_job(job_id).await
                }
                "fetch" => {
                    let job_id = req_str(args, "job_id")?;
                    let mut fetched = client.fetch_job(job_id).await?;
                    if let Some(dest_str) = opt_str(args, "output_path")
                        .or_else(|| opt_str(args, "out_path"))
                        .filter(|s| !s.trim().is_empty())
                    {
                        let dest = PathBuf::from(dest_str);
                        let export_fmt = opt_str(args, "format")
                            .or_else(|| infer_audio_export_format(Some(&dest)));
                        let saved = save_job_primary_artifact(
                            client,
                            job_id,
                            &fetched,
                            &dest,
                            export_fmt.as_deref(),
                        )
                        .await?;
                        let saved_str = saved.display().to_string();
                        fetched["local_path"] = json!(&saved_str);
                        fetched["saved_to"] = json!(&saved_str);
                    }
                    Ok(fetched)
                }
                "save_artifact" => {
                    let job_id = req_str(args, "job_id")?;
                    let dest_str = opt_str(args, "output_path")
                        .or_else(|| opt_str(args, "out_path"))
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            CliError::Usage("missing required string parameter 'output_path'".into())
                        })?;
                    let dest = PathBuf::from(dest_str);
                    let export_fmt = opt_str(args, "format")
                        .or_else(|| infer_audio_export_format(Some(&dest)));
                    let mut job = client.get_job(job_id).await?;
                    let saved = save_job_primary_artifact(
                        client,
                        job_id,
                        &job,
                        &dest,
                        export_fmt.as_deref(),
                    )
                    .await?;
                    let saved_str = saved.display().to_string();
                    job["local_path"] = json!(&saved_str);
                    job["saved_to"] = json!(&saved_str);
                    Ok(job)
                }
                other => Err(CliError::Usage(format!(
                    "unsupported mira_jobs action '{other}' (expected list, get, wait, cancel, fetch, or save_artifact)"
                ))
                .into()),
            }
        }
        other => Err(CliError::Usage(format!("unknown tool '{other}'")).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mira::config::MiraConfig;
    use std::io::Cursor;

    async fn spawn_mock_mira() -> (String, tokio::task::JoinHandle<()>) {
        use axum::{Json, Router, routing::get, routing::post};

        let app = Router::new()
            .route(
                "/api/overview",
                get(|| async { Json(json!({ "version": "0.1.0", "status": "ok" })) }),
            )
            .route(
                "/api/catalog",
                get(|| async {
                    Json(json!({
                        "models": [
                            { "id": "Qwen-Local", "node": "mac_local", "modality": "chat" },
                            { "id": "wsl/minimax-h3-image", "node": "wsl_cuda", "modality": "image" }
                        ]
                    }))
                }),
            )
            .route(
                "/api/colab/status",
                get(|| async { Json(json!({ "state": "stopped", "reachable": true })) }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "choices": [{ "message": { "role": "assistant", "content": "Hello from Mira" } }]
                    }))
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn mcp_newline_session_initialize_list_call_and_errors() {
        let (base_url, server) = spawn_mock_mira().await;
        let client = DaemonClient::new(base_url, "test-key".into(), MiraConfig::default()).unwrap();

        let input = [
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}).to_string(),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}).to_string(),
            json!({"jsonrpc":"2.0","id":2,"method":"ping"}).to_string(),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/list"}).to_string(),
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mira_status","arguments":{}}}).to_string(),
            json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mira_models","arguments":{"node":"mac_local"}}}).to_string(),
            json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mira_chat","arguments":{"prompt":"hi"}}}).to_string(),
            json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mira_nonexistent","arguments":{}}}).to_string(),
            json!({"jsonrpc":"2.0","id":8,"method":"unknown/method"}).to_string(),
            "{not-valid-json".to_string(),
            json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"mira_chat","arguments":{}}}).to_string(),
        ]
        .join("\n")
            + "\n";

        let reader = BufReader::new(Cursor::new(input.into_bytes()));
        let mut out_buf = Vec::new();
        serve_mcp_io(reader, &mut out_buf, &client).await.unwrap();

        let output_str = String::from_utf8(out_buf).unwrap();
        let responses: Vec<Value> = output_str
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("each line must be valid JSON-RPC"))
            .collect();

        // 11 input messages minus 1 notification = 10 responses
        assert_eq!(responses.len(), 10, "got responses: {responses:#?}");

        // 1. initialize
        assert_eq!(responses[0]["id"], 1);
        assert_eq!(
            responses[0]["result"]["protocolVersion"],
            MCP_PROTOCOL_VERSION
        );
        assert_eq!(responses[0]["result"]["serverInfo"]["name"], "mira");

        // 2. ping (notifications/initialized produced no response)
        assert_eq!(responses[1]["id"], 2);
        assert_eq!(responses[1]["result"], json!({}));

        // 3. tools/list defaults to the 10 lean daily-driver tools
        assert_eq!(responses[2]["id"], 3);
        let tools = responses[2]["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 10);
        let tool_names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        for expected in [
            "mira_status",
            "mira_models",
            "mira_chat",
            "mira_speak",
            "mira_transcribe",
            "mira_generate_image",
            "mira_generate_video",
            "mira_generate_music",
            "mira_job_status",
            "mira_memory_release",
        ] {
            assert!(tool_names.contains(&expected), "missing tool {expected}");
        }
        assert!(!tool_names.contains(&"mira_model_delete"));
        assert!(!tool_names.contains(&"mira_colab_control"));

        // 4. mira_status tool call returns compact JSON (no pretty newlines/spaces)
        assert_eq!(responses[3]["id"], 4);
        assert_eq!(responses[3]["result"]["isError"], false);
        let status_text = responses[3]["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(status_text.contains("\"version\":\"0.1.0\""));
        assert!(!status_text.contains('\n'));

        // 5. mira_models filtered by node
        assert_eq!(responses[4]["id"], 5);
        let models_text = responses[4]["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(models_text.contains("Qwen-Local"));
        assert!(!models_text.contains("minimax-h3-image"));

        // 6. mira_chat tool call
        assert_eq!(responses[5]["id"], 6);
        let chat_text = responses[5]["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(chat_text.contains("Hello from Mira"));

        // 7. unknown tool -> -32602
        assert_eq!(responses[6]["id"], 7);
        assert_eq!(responses[6]["error"]["code"], -32602);

        // 8. unknown method -> -32601
        assert_eq!(responses[7]["id"], 8);
        assert_eq!(responses[7]["error"]["code"], -32601);

        // 9. parse error -> -32700
        assert_eq!(responses[8]["error"]["code"], -32700);

        // 10. missing required arg -> tool isError=true
        assert_eq!(responses[9]["id"], 9);
        assert_eq!(responses[9]["result"]["isError"], true);

        server.abort();
    }

    #[tokio::test]
    async fn mcp_content_length_framing_round_trip() {
        let (base_url, server) = spawn_mock_mira().await;
        let client = DaemonClient::new(base_url, "test-key".into(), MiraConfig::default()).unwrap();

        let body1 = json!({"jsonrpc":"2.0","id":"cl-1","method":"initialize"}).to_string();
        let body2 = json!({"jsonrpc":"2.0","id":"cl-2","method":"tools/call","params":{"name":"mira_colab_control","arguments":{"action":"status"}}}).to_string();
        let framed = format!(
            "Content-Length: {}\r\n\r\n{}Content-Length: {}\r\n\r\n{}",
            body1.len(),
            body1,
            body2.len(),
            body2
        );

        let reader = BufReader::new(Cursor::new(framed.into_bytes()));
        let mut out_buf = Vec::new();
        serve_mcp_io_with_options(reader, &mut out_buf, &client, true)
            .await
            .unwrap();

        let mut resp_reader = BufReader::new(Cursor::new(out_buf));
        let (f1, p1) = read_mcp_message(&mut resp_reader).await.unwrap().unwrap();
        assert_eq!(f1, Framing::ContentLength);
        let v1: Value = serde_json::from_str(&p1).unwrap();
        assert_eq!(v1["id"], "cl-1");
        assert_eq!(v1["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);

        let (f2, p2) = read_mcp_message(&mut resp_reader).await.unwrap().unwrap();
        assert_eq!(f2, Framing::ContentLength);
        let v2: Value = serde_json::from_str(&p2).unwrap();
        assert_eq!(v2["id"], "cl-2");
        assert_eq!(v2["result"]["isError"], false);
        assert!(
            v2["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("\"state\":\"stopped\"")
        );

        server.abort();
    }

    #[tokio::test]
    async fn mcp_admin_flag_gates_admin_tools_and_exposes_memory_release() {
        let (base_url, server) = spawn_mock_mira().await;
        let client = DaemonClient::new(base_url, "test-key".into(), MiraConfig::default()).unwrap();

        // Lean mode rejects admin tool calls
        let denied = handle_jsonrpc_message_with_options(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": { "name": "mira_model_delete", "arguments": {} }
            }),
            false,
        )
        .await
        .unwrap();
        assert_eq!(denied["error"]["code"], -32602);

        // Admin mode exposes lean + admin tools
        let admin_list = handle_jsonrpc_message_with_options(
            &client,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
            true,
        )
        .await
        .unwrap();
        let names: Vec<&str> = admin_list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert!(names.contains(&"mira_memory_release"));
        assert!(names.contains(&"mira_model_delete"));
        assert!(names.contains(&"mira_colab_control"));
        assert!(names.len() >= 21);

        server.abort();
    }

    #[tokio::test]
    async fn mcp_run_workflow_sends_base64_and_node_and_flags_failed_job_as_error() {
        use axum::{Json, Router, routing::get, routing::post};
        use std::sync::{Arc, Mutex};

        let captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
        let cap_clone = Arc::clone(&captured);
        let app = Router::new()
            .route(
                "/v1/workflows/run",
                post(move |Json(body): Json<Value>| {
                    let cap = Arc::clone(&cap_clone);
                    async move {
                        *cap.lock().unwrap() = Some(body);
                        Json(json!({ "job_id": "wf-fail-1" }))
                    }
                }),
            )
            .route(
                "/api/jobs/wf-fail-1",
                get(|| async {
                    Json(json!({
                        "id": "wf-fail-1",
                        "status": "failed",
                        "error": "script crashed"
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = std::env::temp_dir().join(format!("mira-mcp-wf-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let inp = dir.join("frame.bin");
        fs::write(&inp, b"hello").unwrap();

        let client = DaemonClient::new(
            format!("http://{addr}"),
            "test-key".into(),
            MiraConfig::default(),
        )
        .unwrap();
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "mira_run_workflow",
                "arguments": {
                    "script": "print('hi')",
                    "node": "rtx_lab",
                    "input_paths": [inp.to_string_lossy()],
                    "wait": true
                }
            }
        });
        let resp = handle_jsonrpc_message(&client, msg).await.unwrap();
        assert_eq!(resp["result"]["isError"], true);
        let err_text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(err_text.contains("script crashed"), "got: {err_text}");

        let sent = captured.lock().unwrap().clone().unwrap();
        assert_eq!(sent["node"], "rtx_lab");
        assert_eq!(sent["input_files"][0]["name"], "frame.bin");
        assert_eq!(sent["input_files"][0]["content_base64"], "aGVsbG8=");

        let _ = fs::remove_dir_all(&dir);
        server.abort();
    }

    #[tokio::test]
    async fn mcp_characters_crud_and_image_with_character_and_pose_ref() {
        use axum::{Json, Router, routing::post};
        use std::sync::{Arc, Mutex};

        let captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
        let cap_clone = Arc::clone(&captured);
        let app = Router::new().route(
            "/api/images/generate",
            post(move |Json(body): Json<Value>| {
                let cap = Arc::clone(&cap_clone);
                async move {
                    *cap.lock().unwrap() = Some(body);
                    Json(json!({ "job_id": "img-char-1", "status": "running" }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let root = std::env::temp_dir().join(format!("mira-mcp-char-{}", uuid::Uuid::new_v4()));
        let chars_dir = root.join("characters");
        let assets = root.join("assets");
        fs::create_dir_all(&assets).unwrap();

        let mut png_1024 = Vec::with_capacity(32);
        png_1024.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png_1024.extend_from_slice(&13u32.to_be_bytes());
        png_1024.extend_from_slice(b"IHDR");
        png_1024.extend_from_slice(&1024u32.to_be_bytes());
        png_1024.extend_from_slice(&1024u32.to_be_bytes());
        png_1024.extend_from_slice(&[8, 2, 0, 0, 0]);
        let face_file = assets.join("face.png");
        let pose_file = assets.join("pose.png");
        fs::write(&face_file, &png_1024).unwrap();
        fs::write(&pose_file, &png_1024).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.storage.characters_dir = chars_dir.to_string_lossy().into_owned();
        let client = DaemonClient::new(format!("http://{addr}"), "test-key".into(), cfg).unwrap();

        // Save character via MCP
        let save_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {
                    "name": "mira_characters",
                    "arguments": {
                        "action": "save",
                        "target": "hero",
                        "name": "Hero",
                        "face_path": face_file.to_string_lossy(),
                        "constraints": ["approx 175 cm, lean build, short dark hair"]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(save_resp["result"]["isError"], false);

        // Call mira_image with character + pose_reference_path
        let img_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tools/call",
                "params": {
                    "name": "mira_image",
                    "arguments": {
                        "prompt": "standing on a sunlit bridge",
                        "character": "hero",
                        "pose_reference_path": pose_file.to_string_lossy(),
                        "width": 960,
                        "height": 1280,
                        "wait": false
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(img_resp["result"]["isError"], false);

        let sent = captured.lock().unwrap().clone().unwrap();
        assert_eq!(sent["explicit_size"], true);
        assert_eq!(sent["width"], 960);
        assert_eq!(sent["height"], 1280);
        assert_eq!(sent["input_images_base64"].as_array().unwrap().len(), 2);
        let p = sent["prompt"].as_str().unwrap();
        assert!(p.contains("approx 175 cm, lean build"));
        assert!(p.contains("borrow ONLY the body pose"));

        // Save second character and call mira_generate_image with `characters: ["hero", "sidekick"]`
        let save2 = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 103,
                "method": "tools/call",
                "params": {
                    "name": "mira_characters",
                    "arguments": {
                        "action": "save",
                        "target": "sidekick",
                        "name": "Sidekick",
                        "face_path": face_file.to_string_lossy(),
                        "constraints": ["approx 166 cm, slender build, wavy hair"]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(save2["result"]["isError"], false);

        let multi_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 104,
                "method": "tools/call",
                "params": {
                    "name": "mira_generate_image",
                    "arguments": {
                        "prompt": "two friends on a sunlit terrace",
                        "characters": ["hero", "sidekick"],
                        "pose_reference_path": pose_file.to_string_lossy(),
                        "width": 1600,
                        "height": 1200,
                        "wait": false
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(multi_resp["result"]["isError"], false);
        let multi_sent = captured.lock().unwrap().clone().unwrap();
        assert_eq!(
            multi_sent["input_images_base64"].as_array().unwrap().len(),
            3
        );
        let mp = multi_sent["prompt"].as_str().unwrap();
        assert!(mp.contains("<Picture 1> (first reference image)"));
        assert!(mp.contains("<Picture 2> (second reference image)"));
        assert!(mp.contains("approx 166 cm, slender build"));
        assert!(mp.contains("from <Picture 3>"));

        let _ = fs::remove_dir_all(&root);
        server.abort();
    }

    #[tokio::test]
    async fn mcp_jobs_dispatches_list_get_cancel_fetch_wait_and_save_artifact() {
        use axum::{Json, Router, extract::Query, routing::get, routing::post};
        use std::collections::HashMap;

        let app = Router::new()
            .route(
                "/api/jobs",
                get(|Query(q): Query<HashMap<String, String>>| async move {
                    Json(json!({
                        "active": [{ "id": "vid-1", "modality": "video", "status": "running" }],
                        "history": [{ "id": "img-1", "modality": q.get("modality").cloned().unwrap_or_else(|| "image".into()), "status": "succeeded" }],
                        "echo_limit": q.get("limit").cloned(),
                    }))
                }),
            )
            .route(
                "/api/jobs/img-1",
                get(|| async {
                    Json(json!({
                        "id": "img-1",
                        "modality": "image",
                        "status": "succeeded",
                        "artifacts": ["/api/artifacts/img-1/output.png"]
                    }))
                }),
            )
            .route(
                "/api/jobs/vid-1/cancel",
                post(|| async {
                    Json(json!({
                        "ok": true,
                        "id": "vid-1",
                        "job_id": "vid-1",
                        "status": "cancelling",
                        "cancelled": true
                    }))
                }),
            )
            .route(
                "/api/jobs/img-2/fetch",
                post(|| async {
                    Json(json!({
                        "ok": true,
                        "id": "img-2",
                        "job_id": "img-2",
                        "modality": "image",
                        "status": "succeeded",
                        "delivery_state": "local",
                        "artifacts": ["/api/artifacts/img-2/output.png"]
                    }))
                }),
            )
            .route(
                "/api/artifacts/img-1/output.png",
                get(|| async { b"PNG-BYTES-1".to_vec() }),
            )
            .route(
                "/api/artifacts/img-2/output.png",
                get(|| async { b"PNG-BYTES-2".to_vec() }),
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

        let dir = std::env::temp_dir().join(format!("mira-mcp-jobs-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        // 1) list
        let list_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mira_jobs",
                    "arguments": { "action": "list", "modality": "image", "limit": 7 }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(list_resp["result"]["isError"], false);
        let list_text = list_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(list_text.contains("\"echo_limit\":\"7\""));
        assert!(list_text.contains("\"vid-1\""));

        // 2) get
        let get_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mira_jobs",
                    "arguments": { "action": "get", "job_id": "img-1" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(get_resp["result"]["isError"], false);
        assert!(
            get_resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("\"status\":\"succeeded\"")
        );

        // 3) cancel
        let cancel_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mira_jobs",
                    "arguments": { "action": "cancel", "job_id": "vid-1" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(cancel_resp["result"]["isError"], false);
        assert!(
            cancel_resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("\"cancelled\":true")
        );

        // 4) fetch + output_path
        let fetch_out = dir.join("recovered.png");
        let fetch_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "mira_jobs",
                    "arguments": {
                        "action": "fetch",
                        "job_id": "img-2",
                        "output_path": fetch_out.to_string_lossy()
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(fetch_resp["result"]["isError"], false);
        assert_eq!(fs::read(&fetch_out).unwrap(), b"PNG-BYTES-2");

        // 5) save_artifact
        let save_out = dir.join("saved.png");
        let save_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "mira_jobs",
                    "arguments": {
                        "action": "save_artifact",
                        "job_id": "img-1",
                        "output_path": save_out.to_string_lossy()
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(save_resp["result"]["isError"], false);
        assert_eq!(fs::read(&save_out).unwrap(), b"PNG-BYTES-1");

        // 6) wait + output_path
        let wait_out = dir.join("waited.png");
        let wait_resp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "mira_jobs",
                    "arguments": {
                        "action": "wait",
                        "job_id": "img-1",
                        "output_path": wait_out.to_string_lossy()
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(wait_resp["result"]["isError"], false);
        assert_eq!(fs::read(&wait_out).unwrap(), b"PNG-BYTES-1");

        let _ = fs::remove_dir_all(&dir);
        server.abort();
    }

    #[tokio::test]
    async fn mcp_tts_forwards_style_instruct_and_prosody_params() {
        use axum::{Json, Router, routing::get, routing::post};
        use std::sync::{Arc, Mutex};

        let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let cap_cl = Arc::clone(&captured);
        let app = Router::new()
            .route(
                "/api/voices",
                get(|| async {
                    Json(json!({
                        "default_temperature": 0.78,
                        "voices": [{ "id": "lin_xiaowan", "mode": "clone", "styles": [{ "id": "warm" }] }],
                        "prompt_cards": []
                    }))
                }),
            )
            .route(
                "/api/voice/synthesize",
                post(move |Json(body): Json<Value>| {
                    let cap = Arc::clone(&cap_cl);
                    async move {
                        cap.lock().unwrap().push(body);
                        Json(json!({
                            "job_id": "tts-test-1",
                            "voice": "lin_xiaowan",
                            "mode": "clone",
                            "style": "warm",
                            "artifact_url": "/api/artifacts/tts-test-1/speech.wav",
                            "artifact_path": "",
                            "duration_sec": 2.0,
                            "elapsed_sec": 0.5,
                            "rtf": 0.25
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

        // Schema advertises style & instruct & prosody controls
        let tts_def = tool_definitions()
            .into_iter()
            .find(|t| t["name"] == "mira_speak")
            .unwrap();
        let props = tts_def["inputSchema"]["properties"].as_object().unwrap();
        assert!(props.contains_key("style"));
        assert!(props.contains_key("instruct"));
        assert!(props.contains_key("temperature"));
        assert!(props.contains_key("top_p"));
        assert!(props.contains_key("top_k"));
        assert!(props.contains_key("repetition_penalty"));

        // 1) Cloned multi-style call
        let resp1 = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "mira_tts",
                    "arguments": {
                        "text": "晚上好",
                        "voice": "lin_xiaowan",
                        "style": "warm",
                        "temperature": 0.75,
                        "top_p": 0.94,
                        "top_k": 50,
                        "repetition_penalty": 1.15
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(resp1["result"]["isError"], false);

        // 2) CustomVoice instruct call
        let resp2 = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "mira_tts",
                    "arguments": {
                        "text": "欢迎回来",
                        "voice": "Vivian",
                        "instruct": "热情明快的播客语气"
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(resp2["result"]["isError"], false);

        // 3) list_voices call
        let resp3 = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "mira_tts",
                    "arguments": { "list_voices": true }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(resp3["result"]["isError"], false);
        assert!(
            resp3["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("lin_xiaowan")
        );

        let sent = captured.lock().unwrap().clone();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0]["voice"], "lin_xiaowan");
        assert_eq!(sent[0]["style"], "warm");
        assert_eq!(sent[0]["temperature"], 0.75);
        assert_eq!(sent[0]["top_p"], 0.94);
        assert_eq!(sent[0]["top_k"], 50);
        assert_eq!(sent[0]["repetition_penalty"], 1.15);
        assert_eq!(sent[1]["voice"], "Vivian");
        assert_eq!(sent[1]["instruct"], "热情明快的播客语气");

        server.abort();
    }

    #[tokio::test]
    async fn mcp_model_import_and_two_phase_delete_enforce_plan_token_and_confirm() {
        use axum::{Json, Router, routing::post};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let execute_calls = Arc::new(AtomicUsize::new(0));
        let execute_calls_srv = Arc::clone(&execute_calls);

        let app = Router::new()
            .route(
                "/api/catalog/import",
                post(|Json(body): Json<Value>| async move {
                    Json(json!({
                        "ok": true,
                        "model": {
                            "id": body["name"].as_str().unwrap_or("imported-model"),
                            "node": body["node"],
                            "path": body["path"]
                        }
                    }))
                }),
            )
            .route(
                "/api/catalog/delete-plan",
                post(|Json(body): Json<Value>| async move {
                    Json(json!({
                        "ok": true,
                        "plan_token": "plan-xyz-999",
                        "node": body["node"],
                        "id": body["id"],
                        "blocked": false,
                        "block_reasons": [],
                        "files_to_delete": ["/models/test.gguf"],
                        "shared_kept_files": ["/models/shared-mmproj.gguf"],
                        "logical_size_bytes": 2_000_000_000u64,
                        "reclaimable_bytes": 1_500_000_000u64,
                        "recoverable": !body["permanent"].as_bool().unwrap_or(false),
                        "warning": ""
                    }))
                }),
            )
            .route(
                "/api/catalog/delete-execute",
                post(move |Json(body): Json<Value>| {
                    let calls = Arc::clone(&execute_calls_srv);
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        assert_eq!(body["plan_token"], "plan-xyz-999");
                        assert_eq!(body["confirm"], true);
                        Json(json!({
                            "ok": true,
                            "deleted_files": ["/models/test.gguf"],
                            "reclaimed_bytes": 1_500_000_000u64,
                            "removed_custom": true,
                            "remaining_refs": []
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

        // 1. Import works
        let imp = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mira_model_import",
                    "arguments": {
                        "path": "/tmp/models/demo.gguf",
                        "node": "mac_local",
                        "name": "demo-gguf",
                        "modality": "chat"
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(imp["result"]["isError"], false);
        assert!(
            imp["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("demo-gguf")
        );

        // 2. Delete plan returns plan_token
        let plan = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mira_model_delete_plan",
                    "arguments": {
                        "id": "demo-gguf",
                        "delete_files": true
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(plan["result"]["isError"], false);
        assert!(
            plan["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("plan-xyz-999")
        );

        // 3. Delete without confirm=true MUST fail and NEVER hit /api/catalog/delete-execute
        let rejected_confirm = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mira_model_delete",
                    "arguments": {
                        "id": "demo-gguf",
                        "plan_token": "plan-xyz-999",
                        "confirm": false,
                        "delete_files": true
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(rejected_confirm["result"]["isError"], true);
        assert_eq!(execute_calls.load(Ordering::SeqCst), 0);

        // 4. Delete without plan_token MUST fail and NEVER hit /api/catalog/delete-execute
        let rejected_token = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "mira_model_delete",
                    "arguments": {
                        "id": "demo-gguf",
                        "confirm": true,
                        "delete_files": true
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(rejected_token["result"]["isError"], true);
        assert_eq!(execute_calls.load(Ordering::SeqCst), 0);

        // 5. Delete with valid plan_token + confirm=true succeeds
        let ok = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "mira_model_delete",
                    "arguments": {
                        "id": "demo-gguf",
                        "plan_token": "plan-xyz-999",
                        "confirm": true,
                        "delete_files": true
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(ok["result"]["isError"], false);
        assert_eq!(execute_calls.load(Ordering::SeqCst), 1);

        server.abort();
    }

    #[tokio::test]
    async fn mcp_download_preview_model_test_and_eval_results_work() {
        use axum::{
            Json, Router,
            extract::Path as AxumPath,
            routing::{get, post},
        };

        let app = Router::new()
            .route(
                "/api/catalog/download-preview",
                post(|Json(body): Json<Value>| async move {
                    Json(json!({
                        "ok": true,
                        "repo_or_url": body["repo_or_url"],
                        "node": body["node"],
                        "target_dir": "/tmp/models/owner/repo",
                        "files": [{ "rfilename": "model-Q4_K.gguf", "selected_default": true }]
                    }))
                }),
            )
            .route(
                "/api/eval/run",
                post(|Json(body): Json<mira::gateway::EvalRunRequest>| async move {
                    assert_eq!(body.allow_cloud_wake, Some(false));
                    assert_eq!(body.scenarios, ["reading", "arithmetic", "logic"]);
                    Json(json!({
                        "ok": true,
                        "run_id": "run-42",
                        "job_id": "job-42",
                        "model_id": body.model_id,
                        "suite": body.suite
                    }))
                }),
            )
            .route(
                "/api/eval/runs",
                get(|| async {
                    Json(json!({
                        "ok": true,
                        "runs": [{ "id": "run-42", "model_id": "demo-model", "passed_cases": 9, "total_cases": 9 }],
                        "latest_by_model": {
                            "demo-model": { "id": "run-42", "passed_cases": 9, "total_cases": 9 }
                        }
                    }))
                }),
            )
            .route(
                "/api/eval/runs/{id}",
                get(|AxumPath(id): AxumPath<String>| async move {
                    Json(json!({
                        "ok": true,
                        "id": id,
                        "cases": [{ "name": "json_schema", "passed": true, "ttft_ms": 48.0, "decode_tok_per_sec": 180.0 }]
                    }))
                }),
            )
            .route(
                "/api/eval/compare",
                post(|Json(body): Json<Value>| async move {
                    Json(json!({
                        "ok": true,
                        "compared": body["model_ids"]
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

        // 1. mira_model_download_preview
        let prev = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {
                    "name": "mira_model_download_preview",
                    "arguments": { "repo_or_url": "owner/repo", "node": "mac_local" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(prev["result"]["isError"], false);
        assert!(
            prev["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("model-Q4_K.gguf")
        );

        // 2. mira_model_test
        let tst = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tools/call",
                "params": {
                    "name": "mira_model_test",
                    "arguments": {
                        "model_id": "demo-model",
                        "suite": "scenario",
                        "scenarios": ["reading", "arithmetic", "logic"]
                    }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(tst["result"]["isError"], false);
        assert!(
            tst["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("run-42")
        );

        // 3. mira_eval_results (list)
        let list_res = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 103,
                "method": "tools/call",
                "params": {
                    "name": "mira_eval_results",
                    "arguments": { "model_id": "demo-model" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(list_res["result"]["isError"], false);
        assert!(
            list_res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("latest_by_model")
        );

        // 4. mira_eval_results (run_id)
        let run_res = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 104,
                "method": "tools/call",
                "params": {
                    "name": "mira_eval_results",
                    "arguments": { "run_id": "run-42" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(run_res["result"]["isError"], false);
        assert!(
            run_res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("json_schema")
        );

        // 5. mira_eval_results (compare)
        let cmp_res = handle_jsonrpc_message(
            &client,
            json!({
                "jsonrpc": "2.0",
                "id": 105,
                "method": "tools/call",
                "params": {
                    "name": "mira_eval_results",
                    "arguments": { "compare_model_ids": ["m1", "m2"], "suite": "quick" }
                }
            }),
        )
        .await
        .unwrap();
        assert_eq!(cmp_res["result"]["isError"], false);
        assert!(
            cmp_res["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("compared")
        );

        server.abort();
    }
}
