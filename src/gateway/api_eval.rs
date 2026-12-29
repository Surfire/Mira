use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use chrono::Utc;
use futures_util::StreamExt;
use serde::{Deserialize, Deserializer, Serialize};
use tokio::sync::watch;
use uuid::Uuid;

use crate::arbiter::{ResidencyState, SplashInflightLease};
use crate::config::expand_tilde;
use crate::discovery::ModelSpec;
use crate::eval::{
    EVAL_SUITE_VERSION, EvalCaseResult, EvalCaseSpec, EvalParams, EvalRun, EvalSummary,
    MAX_PERSISTED_EVAL_RUNS, ToolCallEntry, build_scenario_cases, build_suite_cases,
    compare_eval_runs, compute_prompt_hash, finalize_eval_run, generate_synthetic_red_blue_png,
    generate_synthetic_sine_wav, generate_synthetic_video_mp4, latest_eval_summaries,
    list_eval_runs, load_eval_run, normalize_suite_name, save_eval_run, save_initial_eval_batch,
    truncate_preview, validate_case_response, validate_image_bytes, validate_safe_run_id,
    validate_video_bytes, validate_wav_bytes, verify_model_match,
};
use crate::jobs::{JobTaskGuard, is_active_status};
use crate::ledger::{JobRecord, Ledger};
use crate::mac_mlx::MusicGenRequest;
use crate::nodes::{
    KIND_COLAB_GATE, KIND_OPENAI_PROVIDER, KIND_REMOTE_SSH, MAC_LOCAL_ID, canonical_node_kind,
};
use crate::voice::SpeechRequest;
use crate::wsl::{ImageGenRequest, VideoGenRequest};

use super::AppState;
use super::api_media::{dispatch_image_job, dispatch_video_job, encode_base64_standard};
use super::auth::{check_access, json_error, json_with_cors};
use super::error::MiraError;

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct EvalRunRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite: Option<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_eval_scenarios",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub scenarios: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modality: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_cloud_wake: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct EvalCompareRequest {
    #[serde(default)]
    pub run_ids: Vec<String>,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub model_ids: Vec<String>,
    #[serde(default)]
    pub suite: Option<String>,
    #[serde(default, deserialize_with = "deserialize_eval_scenarios")]
    pub scenarios: Vec<String>,
    #[serde(default)]
    pub modality: Option<String>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub allow_cloud_wake: Option<bool>,
}

fn deserialize_eval_scenarios<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<String>, D::Error> {
    Ok(Option::<Vec<String>>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct EvalRunsQuery {
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone)]
enum EvalEndpoint {
    SplashLocal(Box<ModelSpec>),
    OpenAiProvider { base_url: String },
    ColabVlm,
    VoiceAsr,
    VoiceTts,
    ImageGen,
    VideoGen,
    MusicGen,
}

#[derive(Debug, Clone)]
struct ResolvedEvalTarget {
    node: String,
    model_id: String,
    modality: String,
    endpoint: EvalEndpoint,
    params: EvalParams,
    suite: String,
    cases: Vec<EvalCaseSpec>,
    prompt_hash: String,
}

fn infer_modality_from_model_id(model_id: &str) -> &'static str {
    let low = model_id.trim().to_ascii_lowercase();
    if low.contains("whisper") || low.contains("asr") || low.contains("transcrib") {
        "asr"
    } else if low.contains("tts") || low.contains("speech") || low.contains("kokoro") {
        "tts"
    } else if low.contains("ace-step") || low.contains("music") {
        "music"
    } else if low.contains("wan2")
        || low.contains("ltx")
        || low.contains("video")
        || low.contains("sulphur")
        || low.contains("ref2v")
        || low.contains("i2v")
        || low.contains("t2v")
    {
        "video"
    } else if low.contains("flux")
        || low.contains("z-image")
        || low.contains("h3-image")
        || low.contains("sdxl")
        || low.contains("image")
    {
        "image"
    } else {
        "llm"
    }
}

fn normalize_modality(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "vlm" | "vision" => "vlm",
        "asr" | "stt" => "asr",
        "tts" | "voice" | "speech" => "tts",
        "image" | "image_gen" => "image",
        "video" | "video_gen" => "video",
        "music" | "music_gen" => "music",
        _ => "llm",
    }
}

fn is_colab_target(state: &AppState, node: Option<&str>, model_id: &str) -> bool {
    if let Some(n) = node.map(str::trim).filter(|s| !s.is_empty()) {
        if canonical_node_kind(n) == Some(KIND_COLAB_GATE) {
            return true;
        }
        // An explicit node wins over a same-named model advertised by Colab.
        return state.cfg_snapshot().nodes.iter().any(|(id, cfg)| {
            id.eq_ignore_ascii_case(n) && canonical_node_kind(&cfg.kind) == Some(KIND_COLAB_GATE)
        });
    }
    let low = model_id.trim().to_ascii_lowercase();
    low.starts_with("colab/") || state.colab.matches_unprefixed_vlm_model(model_id.trim())
}

async fn resolve_eval_target(
    state: &AppState,
    req: &EvalRunRequest,
) -> Result<ResolvedEvalTarget, MiraError> {
    let raw_model_id = req.model_id.trim();
    if raw_model_id.is_empty() {
        return Err(
            MiraError::bad_request("model_id must not be empty").with_code("invalid_eval_request")
        );
    }

    let suite = normalize_suite_name(req.suite.as_deref())
        .map_err(|e| MiraError::bad_request(e.to_string()).with_code("invalid_eval_suite"))?;
    if req
        .scenarios
        .iter()
        .any(|name| name.trim().eq_ignore_ascii_case("coding"))
    {
        return Err(MiraError::bad_request(
            "The 'coding' scenario is unavailable because Mira does not execute model-generated code on the host.",
        )
        .with_code("invalid_eval_scenarios"));
    }
    let max_tokens = req.max_tokens.unwrap_or(1024).clamp(64, 4096);
    let invalid_scenarios = |e: anyhow::Error| {
        MiraError::bad_request(e.to_string()).with_code("invalid_eval_scenarios")
    };
    let requested_cases = if suite == "scenario" {
        Some(build_scenario_cases(&req.scenarios, max_tokens).map_err(invalid_scenarios)?)
    } else {
        None
    };
    let allow_cloud_wake = req.allow_cloud_wake.unwrap_or(false);
    let requested_node = req
        .node
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    // STRICT SAFETY BOUNDARY: NEVER auto-wake Colab unless `allow_cloud_wake: true` is explicitly passed!
    let colab_target = is_colab_target(state, requested_node.as_deref(), raw_model_id);
    if !colab_target && raw_model_id.to_ascii_lowercase().starts_with("colab/") {
        return Err(
            MiraError::bad_request("the colab/ model prefix requires a Colab node")
                .with_code("invalid_eval_request"),
        );
    }
    if colab_target && !allow_cloud_wake {
        let node_label = requested_node.as_deref().unwrap_or("colab");
        return Err(MiraError::from_status(
            StatusCode::FORBIDDEN,
            format!(
                "refusing to auto-wake Colab node '{node_label}' for model '{raw_model_id}'; pass allow_cloud_wake: true explicitly to run cloud evaluation"
            ),
        )
        .with_code("cloud_wake_blocked")
        .with_hint("Pass \"allow_cloud_wake\": true only when you explicitly intend to wake Colab and consume CU"));
    }

    let cfg = state.cfg_snapshot();
    let custom_entries = state.catalog.list_custom().unwrap_or_default();
    let matched_custom = custom_entries.iter().find(|e| {
        (e.id.eq_ignore_ascii_case(raw_model_id)
            || e.repo_or_url.eq_ignore_ascii_case(raw_model_id))
            && requested_node
                .as_deref()
                .is_none_or(|n| e.node.eq_ignore_ascii_case(n))
    });

    // Determine node + endpoint
    let (node, canonical_model_id, mut modality, mut supports_vision, supports_video, endpoint) =
        if colab_target {
            let n = requested_node.unwrap_or_else(|| "colab".to_string());
            let n = cfg
                .nodes
                .keys()
                .find(|id| id.eq_ignore_ascii_case(&n))
                .cloned()
                .or_else(|| crate::nodes::colab_gate_node_by_id(&cfg, &n).map(|(id, _)| id))
                .ok_or_else(|| {
                    MiraError::bad_request(format!("Colab node '{n}' is unavailable"))
                })?;
            let inferred = req
                .modality
                .as_deref()
                .map(normalize_modality)
                .unwrap_or_else(|| {
                    let m = infer_modality_from_model_id(raw_model_id);
                    if m == "llm" { "vlm" } else { m }
                });
            let ep = match inferred {
                "image" => EvalEndpoint::ImageGen,
                "video" => EvalEndpoint::VideoGen,
                "llm" | "vlm" if state.colab.is_primary_active_node(&n) => EvalEndpoint::ColabVlm,
                _ => {
                    return Err(MiraError::bad_request(format!(
                        "Colab node '{n}' does not support {inferred} evaluation. VLM requires the primary gate."
                    ))
                    .with_code("unsupported_eval_modality"));
                }
            };
            (
                n,
                raw_model_id.to_string(),
                inferred.to_string(),
                matches!(inferred, "vlm"),
                false,
                ep,
            )
        } else if let Some(ref n) = requested_node
            && let Some((node_id, ncfg)) =
                cfg.nodes.iter().find(|(id, _)| id.eq_ignore_ascii_case(n))
            && canonical_node_kind(&ncfg.kind) == Some(KIND_OPENAI_PROVIDER)
        {
            let base_url = ncfg
                .base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    MiraError::bad_request(format!(
                        "OpenAI provider node '{node_id}' is missing base_url"
                    ))
                })?
                .to_string();
            let mod_str = req
                .modality
                .as_deref()
                .map(normalize_modality)
                .unwrap_or("llm");
            (
                node_id.clone(),
                raw_model_id.to_string(),
                mod_str.to_string(),
                mod_str == "vlm",
                false,
                EvalEndpoint::OpenAiProvider { base_url },
            )
        } else if let Some(custom) = matched_custom
            && custom.source.as_deref() == Some("provider")
            && (custom.repo_or_url.starts_with("http://")
                || custom.repo_or_url.starts_with("https://"))
        {
            let mod_str = req
                .modality
                .as_deref()
                .map(normalize_modality)
                .unwrap_or_else(|| normalize_modality(&custom.modality));
            (
                custom.node.clone(),
                custom.id.clone(),
                mod_str.to_string(),
                mod_str == "vlm",
                false,
                EvalEndpoint::OpenAiProvider {
                    base_url: custom.repo_or_url.clone(),
                },
            )
        } else if requested_node
            .as_deref()
            .is_none_or(|n| n.eq_ignore_ascii_case(MAC_LOCAL_ID))
            && let Some(spec) = state.arbiter.resolve_spec_async(raw_model_id).await
        {
            let mod_str = if spec.supports_vision { "vlm" } else { "llm" };
            (
                MAC_LOCAL_ID.to_string(),
                spec.model_id.clone(),
                mod_str.to_string(),
                spec.supports_vision,
                spec.supports_video,
                EvalEndpoint::SplashLocal(Box::new(spec)),
            )
        } else {
            let inferred_mod = req
                .modality
                .as_deref()
                .map(normalize_modality)
                .or_else(|| matched_custom.map(|c| normalize_modality(&c.modality)))
                .unwrap_or_else(|| infer_modality_from_model_id(raw_model_id));
            let resolved_node = requested_node
                .or_else(|| matched_custom.map(|c| c.node.clone()))
                .unwrap_or_else(|| {
                    if raw_model_id.to_ascii_lowercase().starts_with("wsl/") {
                        "wsl_cuda".to_string()
                    } else {
                        MAC_LOCAL_ID.to_string()
                    }
                });
            // Resolve aliases once so a later routing change cannot redirect a queued evaluation.
            let resolved_node = match resolved_node.to_ascii_lowercase().as_str() {
                "mac" | "mac_mlx" | "local_mac" => MAC_LOCAL_ID.to_string(),
                "wsl" | "wsl_cuda" | "remote_ssh"
                    if !cfg
                        .nodes
                        .keys()
                        .any(|id| id.eq_ignore_ascii_case(&resolved_node)) =>
                {
                    crate::nodes::active_remote_ssh_node(&cfg)
                        .map(|(id, _)| id)
                        .unwrap_or(resolved_node)
                }
                _ => resolved_node,
            };
            let ep = match inferred_mod {
                "asr" => EvalEndpoint::VoiceAsr,
                "tts" => EvalEndpoint::VoiceTts,
                "image" => EvalEndpoint::ImageGen,
                "video" => EvalEndpoint::VideoGen,
                "music" => EvalEndpoint::MusicGen,
                _ => {
                    // Check if resolved_node is an OpenAI provider or remote SSH node
                    if let Some((_, ncfg)) = cfg
                        .nodes
                        .iter()
                        .find(|(id, _)| id.eq_ignore_ascii_case(&resolved_node))
                    {
                        if canonical_node_kind(&ncfg.kind) == Some(KIND_OPENAI_PROVIDER) {
                            let base_url = ncfg
                                .base_url
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .ok_or_else(|| {
                                    MiraError::bad_request(format!(
                                        "provider node '{resolved_node}' has no base_url"
                                    ))
                                })?
                                .to_string();
                            EvalEndpoint::OpenAiProvider { base_url }
                        } else if canonical_node_kind(&ncfg.kind) == Some(KIND_REMOTE_SSH) {
                            return Err(MiraError::bad_request(format!(
                                "remote SSH node '{resolved_node}' only supports media modalities (image/video) for eval, not LLM '{raw_model_id}'"
                            ))
                            .with_code("unsupported_eval_modality"));
                        } else {
                            return Err(MiraError::not_found(format!(
                                "model '{raw_model_id}' not found on node '{resolved_node}'"
                            ))
                            .with_code("model_not_found"));
                        }
                    } else {
                        return Err(MiraError::not_found(format!(
                            "model '{raw_model_id}' not found among runnable local models"
                        ))
                        .with_code("model_not_found")
                        .with_hint(
                            "Call GET /api/catalog or GET /api/models to inspect runnable model IDs",
                        ));
                    }
                }
            };
            (
                resolved_node,
                raw_model_id.to_string(),
                inferred_mod.to_string(),
                false,
                false,
                ep,
            )
        };

    if let Some(ref explicit_mod) = req.modality {
        let norm = normalize_modality(explicit_mod);
        modality = norm.to_string();
        if norm == "vlm" {
            supports_vision = true;
        }
    }

    let default_reasoning = match &endpoint {
        EvalEndpoint::SplashLocal(spec) => Some(spec.default_reasoning_effort().to_string()),
        _ => Some("low".to_string()),
    };
    let reasoning_effort = req
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or(default_reasoning);
    let temperature = req.temperature.unwrap_or(0.0).clamp(0.0, 2.0);
    let params = EvalParams {
        temperature,
        max_tokens,
        reasoning_effort,
        allow_cloud_wake,
    };

    let cases = match requested_cases {
        Some(cases) => cases,
        None => build_suite_cases(
            suite,
            &modality,
            supports_vision,
            supports_video,
            &[],
            max_tokens,
        )
        .map_err(invalid_scenarios)?,
    };

    if matches!(
        endpoint,
        EvalEndpoint::VoiceAsr | EvalEndpoint::VoiceTts | EvalEndpoint::MusicGen
    ) && !node.eq_ignore_ascii_case(MAC_LOCAL_ID)
    {
        return Err(MiraError::bad_request(format!(
            "{modality} evaluations run only on mac_local"
        ))
        .with_code("unsupported_eval_modality"));
    }
    if cases.iter().any(|case| match endpoint {
        EvalEndpoint::SplashLocal(_)
        | EvalEndpoint::OpenAiProvider { .. }
        | EvalEndpoint::ColabVlm => !matches!(case.modality.as_str(), "llm" | "vlm"),
        _ => case.modality != modality,
    }) {
        return Err(MiraError::bad_request(format!(
            "requested scenarios do not match the {modality} evaluation target"
        ))
        .with_code("invalid_eval_scenarios"));
    }

    let prompt_hash = compute_prompt_hash(suite, &cases);

    Ok(ResolvedEvalTarget {
        node,
        model_id: canonical_model_id,
        modality,
        endpoint,
        params,
        suite: suite.to_string(),
        cases,
        prompt_hash,
    })
}

fn data_dir_from_state(state: &AppState) -> PathBuf {
    expand_tilde(&state.cfg_snapshot().storage.data_dir)
}

/// Detect whether concurrent GPU/inference workloads are active on the target node.
pub(crate) fn detect_contention(
    state: &AppState,
    own_job_id: &str,
    node: &str,
    own_model_id: &str,
    own_inflight_held: bool,
) -> bool {
    if node.eq_ignore_ascii_case(MAC_LOCAL_ID) {
        let inflight = state.arbiter.inflight_counts();
        for (model, count) in inflight {
            if model == own_model_id {
                let threshold = if own_inflight_held { 1 } else { 0 };
                if count > threshold {
                    return true;
                }
            } else if count > 0 {
                return true;
            }
        }
    }
    for job in state.jobs.list_summaries() {
        if job.id != own_job_id
            && matches!(job.status.as_str(), "running" | "cancelling")
            && job.node.eq_ignore_ascii_case(node)
        {
            return true;
        }
    }
    false
}

fn build_initial_eval_run(
    run_id: &str,
    target: &ResolvedEvalTarget,
    initial_contended: bool,
) -> EvalRun {
    EvalRun {
        id: run_id.to_string(),
        job_id: run_id.to_string(),
        created_at: Utc::now().to_rfc3339(),
        finished_at: None,
        status: "queued".to_string(),
        suite: target.suite.clone(),
        suite_version: EVAL_SUITE_VERSION.to_string(),
        prompt_hash: target.prompt_hash.clone(),
        node: target.node.clone(),
        model_id: target.model_id.clone(),
        actual_model_returned: None,
        modality: target.modality.clone(),
        backend_version: None,
        params: target.params.clone(),
        cold_load_ms: None,
        median_ttft_ms: None,
        median_first_visible_ms: None,
        prefill_tok_per_sec: None,
        median_decode_tok_per_sec: None,
        total_duration_ms: 0,
        total_reasoning_tokens: 0,
        total_content_tokens: 0,
        peak_memory_mb: None,
        draft_acceptance_rate: None,
        contended: initial_contended,
        passed_cases: 0,
        total_cases: target.cases.len(),
        skipped_cases: 0,
        cases: Vec::new(),
        error: None,
    }
}

fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

fn extract_splash_memory_mb(raw_status: Option<&serde_json::Value>) -> Option<f64> {
    let v = raw_status?;
    for ptr in [
        "/memory/resident_mb",
        "/memory/used_mb",
        "/weights/memory_mb",
        "/memory_mb",
    ] {
        if let Some(mb) = v.pointer(ptr).and_then(|x| x.as_f64())
            && mb > 0.0
        {
            return Some((mb * 10.0).round() / 10.0);
        }
    }
    for ptr in [
        "/memory_actual/current_bytes",
        "/memory_actual/peak_bytes",
        "/memory_actual/allocated_bytes",
        "/memory_audit/device_current_allocated_bytes",
        "/weights/memory_bytes",
        "/memory/resident_bytes",
        "/memory/used_bytes",
    ] {
        if let Some(bytes) = v.pointer(ptr).and_then(|x| x.as_f64())
            && bytes > 0.0
        {
            return Some(((bytes / (1024.0 * 1024.0)) * 10.0).round() / 10.0);
        }
    }
    None
}

fn extract_splash_draft_acceptance(raw_status: Option<&serde_json::Value>) -> Option<f64> {
    let v = raw_status?;
    for ptr in [
        "/metrics/draft_acceptance_rate",
        "/speculative/acceptance_rate",
        "/draft/acceptance_rate",
        "/draft_acceptance_rate",
        "/acceptance_rate",
    ] {
        if let Some(rate) = v.pointer(ptr).and_then(|x| x.as_f64())
            && (0.0..=1.0).contains(&rate)
        {
            return Some((rate * 10000.0).round() / 10000.0);
        }
    }
    None
}

struct ChatExecutionOutput {
    actual_model: Option<String>,
    content: String,
    reasoning_chars: usize,
    tool_calls: Vec<ToolCallEntry>,
    finish_reason: Option<String>,
    duration_ms: u64,
    ttft_ms: Option<u64>,
    first_visible_ms: Option<u64>,
    prompt_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    content_tokens: Option<u64>,
    prefill_tok_per_sec: Option<f64>,
    decode_tok_per_sec: Option<f64>,
    draft_acceptance_rate: Option<f64>,
}

async fn build_chat_payload(
    model_id: &str,
    case: &EvalCaseSpec,
    params: &EvalParams,
) -> Result<Option<serde_json::Value>, String> {
    let messages = if case.name == "image_url" {
        let png = generate_synthetic_red_blue_png(64, 64);
        let b64 = encode_base64_standard(&png);
        serde_json::json!([{
            "role": "user",
            "content": [
                { "type": "text", "text": case.prompt },
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{b64}") } }
            ]
        }])
    } else if case.name == "video_url" {
        match generate_synthetic_video_mp4().await {
            Ok(Some(mp4)) => {
                let b64 = encode_base64_standard(&mp4);
                serde_json::json!([{
                    "role": "user",
                    "content": [
                        { "type": "text", "text": case.prompt },
                        { "type": "video_url", "video_url": { "url": format!("data:video/mp4;base64,{b64}") } }
                    ]
                }])
            }
            Ok(None) => return Ok(None), // Honest skip: ffmpeg not installed
            Err(err) => return Err(err.to_string()),
        }
    } else {
        serde_json::json!([{ "role": "user", "content": case.prompt }])
    };

    let mut payload = serde_json::json!({
        "model": model_id,
        "messages": messages,
        "temperature": params.temperature,
        "max_tokens": case.max_tokens.min(params.max_tokens).max(64),
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(ref effort) = params.reasoning_effort {
        payload["reasoning_effort"] = serde_json::json!(effort);
    }
    if case.expects_tool_call {
        payload["tools"] = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询天气（虚构测试工具，不会执行）",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" }
                    },
                    "required": ["city"]
                }
            }
        }]);
        payload["tool_choice"] = serde_json::json!("auto");
    }
    Ok(Some(payload))
}

async fn execute_openai_chat_request(
    http: &reqwest::Client,
    url: &str,
    payload: &serde_json::Value,
    cancel_rx: &mut watch::Receiver<bool>,
) -> Result<ChatExecutionOutput, String> {
    let started = Instant::now();
    let req_fut = http
        .post(url)
        .json(payload)
        .timeout(Duration::from_secs(240))
        .send();

    let resp = tokio::select! {
        biased;
        _ = cancel_rx.changed() => {
            if *cancel_rx.borrow() {
                return Err("cancelled by user".to_string());
            }
            return Err("cancelled".to_string());
        }
        res = req_fut => res.map_err(|e| format!("upstream request failed: {e}"))?,
    };

    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(format!(
            "upstream returned HTTP {}: {}",
            status.as_u16(),
            truncate_preview(&body, 300)
        ));
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if content_type.contains("application/json") {
        let raw_bytes = tokio::select! {
            biased;
            _ = cancel_rx.changed() => return Err("cancelled by user".to_string()),
            res = resp.bytes() => res.map_err(|e| format!("failed reading response body: {e}"))?,
        };
        let duration_ms = started.elapsed().as_millis() as u64;
        let obj: serde_json::Value = serde_json::from_slice(&raw_bytes)
            .map_err(|e| format!("invalid JSON from upstream: {e}"))?;
        return parse_non_streaming_chat_json(&obj, duration_ms);
    }

    // Parse SSE stream (also gracefully handles non-SSE JSON fallback if a server omitted content-type)
    let mut stream = resp.bytes_stream();
    let mut line_buf = Vec::<u8>::new();
    let mut raw_fallback = Vec::<u8>::new();
    let mut saw_sse_data = false;

    let mut actual_model: Option<String> = None;
    let mut content = String::new();
    let mut reasoning_chars = 0usize;
    let mut finish_reason: Option<String> = None;
    let mut tool_acc: BTreeMap<usize, ToolCallEntry> = BTreeMap::new();

    let mut first_token_ms: Option<u64> = None;
    let mut first_visible_ms: Option<u64> = None;
    let mut last_token_ms: Option<u64> = None;

    let mut prompt_tokens: Option<u64> = None;
    let mut completion_tokens: Option<u64> = None;
    let mut reasoning_tokens: Option<u64> = None;
    let mut prefill_tok_per_sec: Option<f64> = None;
    let mut decode_tok_per_sec: Option<f64> = None;
    let mut draft_acceptance_rate: Option<f64> = None;

    loop {
        let next_chunk = tokio::select! {
            biased;
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() {
                    return Err("cancelled by user".to_string());
                }
                continue;
            }
            item = stream.next() => item,
        };
        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res.map_err(|e| format!("stream error: {e}"))?;
        if !saw_sse_data && raw_fallback.len() < 128 * 1024 {
            raw_fallback.extend_from_slice(&chunk);
        }
        line_buf.extend_from_slice(&chunk);
        while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = line_buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("data:") {
                saw_sse_data = true;
                let data = rest.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                if let Ok(obj) = serde_json::from_str::<serde_json::Value>(data) {
                    let now_ms = started.elapsed().as_millis() as u64;
                    if actual_model.is_none()
                        && let Some(m) = obj
                            .get("model")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    {
                        actual_model = Some(m.to_string());
                    }
                    extract_usage_and_timings(
                        &obj,
                        &mut prompt_tokens,
                        &mut completion_tokens,
                        &mut reasoning_tokens,
                        &mut prefill_tok_per_sec,
                        &mut decode_tok_per_sec,
                        &mut draft_acceptance_rate,
                        &mut first_token_ms,
                        &mut first_visible_ms,
                    );
                    if let Some(choices) = obj.get("choices").and_then(|v| v.as_array()) {
                        for choice in choices {
                            if let Some(fr) = choice
                                .get("finish_reason")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                            {
                                finish_reason = Some(fr.to_string());
                            }
                            if let Some(delta) = choice.get("delta") {
                                let c = delta.get("content").and_then(|v| v.as_str()).unwrap_or("");
                                let r = delta
                                    .get("reasoning_content")
                                    .or_else(|| delta.get("reasoning"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("");
                                let has_tc = delta
                                    .get("tool_calls")
                                    .and_then(|v| v.as_array())
                                    .is_some_and(|a| !a.is_empty());

                                if !c.is_empty() || !r.is_empty() || has_tc {
                                    if first_token_ms.is_none() {
                                        first_token_ms = Some(now_ms);
                                    }
                                    last_token_ms = Some(now_ms);
                                }
                                if (!c.is_empty() || has_tc) && first_visible_ms.is_none() {
                                    first_visible_ms = Some(now_ms);
                                }
                                if !c.is_empty() {
                                    content.push_str(c);
                                }
                                if !r.is_empty() {
                                    reasoning_chars += r.chars().count();
                                }
                                if let Some(tcs) =
                                    delta.get("tool_calls").and_then(|v| v.as_array())
                                {
                                    for (fallback_idx, tc) in tcs.iter().enumerate() {
                                        let idx = tc
                                            .get("index")
                                            .and_then(|v| v.as_u64())
                                            .map(|v| v as usize)
                                            .unwrap_or(fallback_idx);
                                        let entry = tool_acc.entry(idx).or_default();
                                        if let Some(func) = tc.get("function") {
                                            if let Some(name) =
                                                func.get("name").and_then(|v| v.as_str())
                                            {
                                                entry.name.push_str(name);
                                            }
                                            if let Some(args) =
                                                func.get("arguments").and_then(|v| v.as_str())
                                            {
                                                entry.arguments.push_str(args);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let duration_ms = started.elapsed().as_millis() as u64;
    if !saw_sse_data && let Ok(obj) = serde_json::from_slice::<serde_json::Value>(&raw_fallback) {
        return parse_non_streaming_chat_json(&obj, duration_ms);
    }

    let (eff_reasoning_toks, eff_content_toks) = split_completion_tokens(
        completion_tokens,
        reasoning_tokens,
        reasoning_chars,
        &content,
    );

    if decode_tok_per_sec.is_none()
        && let Some(comp) = completion_tokens
        && comp > 0
    {
        let decode_ms = match (first_token_ms, last_token_ms) {
            (Some(f), Some(l)) if l > f => l - f,
            _ => duration_ms.max(1),
        };
        if decode_ms > 0 {
            let tps = (comp as f64) / (decode_ms as f64 / 1000.0);
            decode_tok_per_sec = Some((tps * 100.0).round() / 100.0);
        }
    }

    Ok(ChatExecutionOutput {
        actual_model,
        content,
        reasoning_chars,
        tool_calls: tool_acc.into_values().collect(),
        finish_reason,
        duration_ms,
        ttft_ms: first_token_ms,
        first_visible_ms,
        prompt_tokens,
        reasoning_tokens: eff_reasoning_toks,
        content_tokens: eff_content_toks,
        prefill_tok_per_sec,
        decode_tok_per_sec,
        draft_acceptance_rate,
    })
}

#[allow(clippy::too_many_arguments)]
fn extract_usage_and_timings(
    obj: &serde_json::Value,
    prompt_tokens: &mut Option<u64>,
    completion_tokens: &mut Option<u64>,
    reasoning_tokens: &mut Option<u64>,
    prefill_tok_per_sec: &mut Option<f64>,
    decode_tok_per_sec: &mut Option<f64>,
    draft_acceptance_rate: &mut Option<f64>,
    ttft_ms: &mut Option<u64>,
    first_visible_ms: &mut Option<u64>,
) {
    if let Some(usage) = obj.get("usage") {
        if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
            *prompt_tokens = Some(pt);
        }
        if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
            *completion_tokens = Some(ct);
        }
        if let Some(rt) = usage
            .pointer("/completion_tokens_details/reasoning_tokens")
            .and_then(|v| v.as_u64())
        {
            *reasoning_tokens = Some(rt);
        }
    }
    if let Some(timings) = obj.get("timings") {
        if let Some(pps) = timings.get("prompt_per_second").and_then(|v| v.as_f64())
            && pps.is_finite()
            && pps > 0.0
        {
            *prefill_tok_per_sec = Some((pps * 100.0).round() / 100.0);
        }
        if let Some(dps) = timings.get("predicted_per_second").and_then(|v| v.as_f64())
            && dps.is_finite()
            && dps > 0.0
        {
            *decode_tok_per_sec = Some((dps * 100.0).round() / 100.0);
        }
        if let Some(acc) = timings
            .get("draft_acceptance_rate")
            .or_else(|| timings.get("acceptance_rate"))
            .and_then(|v| v.as_f64())
            && (0.0..=1.0).contains(&acc)
        {
            *draft_acceptance_rate = Some((acc * 10000.0).round() / 10000.0);
        }
    }
    if let Some(telem) = obj.get("mira_telemetry") {
        if ttft_ms.is_none()
            && let Some(t) = telem.get("ttft_ms").and_then(|v| v.as_u64())
        {
            *ttft_ms = Some(t);
        }
        if first_visible_ms.is_none()
            && let Some(fv) = telem.get("first_visible_ms").and_then(|v| v.as_u64())
        {
            *first_visible_ms = Some(fv);
        }
    }
}

fn split_completion_tokens(
    completion_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    reasoning_chars: usize,
    content: &str,
) -> (Option<u64>, Option<u64>) {
    match (completion_tokens, reasoning_tokens) {
        (Some(comp), Some(rt)) => (Some(rt), Some(comp.saturating_sub(rt))),
        (Some(comp), None) => {
            if reasoning_chars > 0 {
                let c_chars = content.chars().count();
                let total_chars = reasoning_chars + c_chars;
                if total_chars > 0 {
                    let est_rt = ((comp as f64) * (reasoning_chars as f64 / total_chars as f64))
                        .round() as u64;
                    let clamped_rt = est_rt.min(comp);
                    return (Some(clamped_rt), Some(comp.saturating_sub(clamped_rt)));
                }
            }
            (Some(0), Some(comp))
        }
        (None, Some(rt)) => (Some(rt), None),
        (None, None) => (None, None),
    }
}

fn parse_non_streaming_chat_json(
    obj: &serde_json::Value,
    duration_ms: u64,
) -> Result<ChatExecutionOutput, String> {
    let actual_model = obj
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let choice = obj
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first());
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .map(ToString::to_string);
    let msg = choice.and_then(|c| c.get("message"));
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let reasoning = msg
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let reasoning_chars = reasoning.chars().count();
    let mut tool_calls = Vec::new();
    if let Some(tcs) = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(|v| v.as_array())
    {
        for tc in tcs {
            if let Some(func) = tc.get("function") {
                let name = func
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let arguments = func
                    .get("arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                tool_calls.push(ToolCallEntry { name, arguments });
            }
        }
    }

    let mut prompt_tokens = None;
    let mut completion_tokens = None;
    let mut reasoning_tokens = None;
    let mut prefill_tok_per_sec = None;
    let mut decode_tok_per_sec = None;
    let mut draft_acceptance_rate = None;
    let mut ttft_ms = Some(duration_ms);
    let mut first_visible_ms = Some(duration_ms);
    extract_usage_and_timings(
        obj,
        &mut prompt_tokens,
        &mut completion_tokens,
        &mut reasoning_tokens,
        &mut prefill_tok_per_sec,
        &mut decode_tok_per_sec,
        &mut draft_acceptance_rate,
        &mut ttft_ms,
        &mut first_visible_ms,
    );
    let (eff_r, eff_c) = split_completion_tokens(
        completion_tokens,
        reasoning_tokens,
        reasoning_chars,
        &content,
    );
    if decode_tok_per_sec.is_none()
        && let Some(comp) = completion_tokens
        && comp > 0
        && duration_ms > 0
    {
        let tps = (comp as f64) / (duration_ms as f64 / 1000.0);
        decode_tok_per_sec = Some((tps * 100.0).round() / 100.0);
    }

    Ok(ChatExecutionOutput {
        actual_model,
        content,
        reasoning_chars,
        tool_calls,
        finish_reason,
        duration_ms,
        ttft_ms,
        first_visible_ms,
        prompt_tokens,
        reasoning_tokens: eff_r,
        content_tokens: eff_c,
        prefill_tok_per_sec,
        decode_tok_per_sec,
        draft_acceptance_rate,
    })
}

async fn wait_for_subjob(
    state: &AppState,
    sub_job_id: &str,
    cancel_rx: &mut watch::Receiver<bool>,
    timeout: Duration,
) -> Result<crate::jobs::ActiveJob, String> {
    let mut rx = state.jobs.subscribe(sub_job_id);
    let deadline = Instant::now() + timeout;
    loop {
        if *cancel_rx.borrow() {
            state.jobs.cancel_job(sub_job_id);
            return Err("cancelled by user".to_string());
        }
        if let Some(job) = state.jobs.get(sub_job_id)
            && !is_active_status(&job.status)
        {
            return Ok(job);
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            state.jobs.cancel_job(sub_job_id);
            return Err(format!("timed out waiting for sub-job '{sub_job_id}'"));
        };
        if let Some(ref mut ch) = rx {
            tokio::select! {
                biased;
                _ = cancel_rx.changed() => {
                    if *cancel_rx.borrow() {
                        state.jobs.cancel_job(sub_job_id);
                        return Err("cancelled by user".to_string());
                    }
                }
                res = tokio::time::timeout(remaining.min(Duration::from_secs(2)), ch.recv()) => {
                    if let Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) = res {
                        rx = None;
                    }
                }
            }
        } else {
            tokio::select! {
                biased;
                _ = cancel_rx.changed() => {
                    if *cancel_rx.borrow() {
                        state.jobs.cancel_job(sub_job_id);
                        return Err("cancelled by user".to_string());
                    }
                }
                _ = tokio::time::sleep(Duration::from_millis(80)) => {}
            }
        }
    }
}

fn resolve_artifact_disk_path(state: &AppState, artifact_url: &str) -> Option<PathBuf> {
    // Artifact URLs look like `/api/artifacts/<job_id>/<filename>`
    let trimmed = artifact_url.trim();
    let rest = trimmed.strip_prefix("/api/artifacts/")?;
    let (job_id, filename) = rest.split_once('/')?;
    if job_id.contains("..") || filename.contains("..") || filename.contains('/') {
        return None;
    }
    let path = state.outputs_dir.join(job_id).join(filename);
    path.is_file().then_some(path)
}

async fn execute_media_case(
    state: &Arc<AppState>,
    target: &ResolvedEvalTarget,
    case: &EvalCaseSpec,
    cancel_rx: &mut watch::Receiver<bool>,
) -> EvalCaseResult {
    let started = Instant::now();
    match case.name.as_str() {
        "asr" => {
            let wav = generate_synthetic_sine_wav(1.0, 16000, 440.0);
            match state
                .voice
                .transcribe_bytes(&wav, "eval_sine_1s.wav", "auto")
                .await
            {
                Ok(res) => {
                    let ok = res.duration_sec >= 0.2;
                    EvalCaseResult {
                        name: case.name.clone(),
                        modality: "asr".to_string(),
                        passed: ok,
                        skipped: false,
                        duration_ms: started.elapsed().as_millis() as u64,
                        actual_model_returned: None,
                        error: (!ok).then(|| {
                            format!(
                                "ASR reported invalid decoded duration {:.3}s (< 0.2s)",
                                res.duration_sec
                            )
                        }),
                        preview: Some(format!(
                            "ASR connectivity only, model unknown. Decoded {:.2}s audio (rtf={:.2}, text='{}')",
                            res.duration_sec,
                            res.rtf,
                            truncate_preview(&res.text, 80)
                        )),
                        ..Default::default()
                    }
                }
                Err(err) => EvalCaseResult {
                    name: case.name.clone(),
                    modality: "asr".to_string(),
                    passed: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                    error: Some(format!("ASR connectivity check failed: {err}")),
                    ..Default::default()
                },
            }
        }
        "tts" => {
            let req = SpeechRequest {
                input: case.prompt.clone(),
                voice: "Vivian".to_string(),
                model: Some(target.model_id.clone()),
                language: "auto".to_string(),
                style: None,
                temperature: None,
                top_p: None,
                top_k: None,
                repetition_penalty: None,
                max_tokens: None,
                seed: Some(42),
                instruct: None,
                sample_rate: None,
                ddpm_steps: None,
                loudnorm: true,
                verify_asr: false,
                max_retries: 1,
                min_similarity: 0.0,
            };
            match state.voice.synthesize(req).await {
                Ok(res) => match fs::read(&res.artifact_path)
                    .map_err(|e| anyhow::anyhow!("failed to read TTS output WAV: {e}"))
                    .and_then(|bytes| validate_wav_bytes(&bytes, 0.2))
                {
                    Ok(meta) => EvalCaseResult {
                        name: case.name.clone(),
                        modality: "tts".to_string(),
                        passed: true,
                        duration_ms: started.elapsed().as_millis() as u64,
                        actual_model_returned: Some(target.model_id.clone()),
                        preview: Some(format!(
                            "valid WAV {}Hz {}ch {:.2}s (rtf={:.2})",
                            meta.sample_rate, meta.channels, meta.duration_secs, res.rtf
                        )),
                        ..Default::default()
                    },
                    Err(err) => EvalCaseResult {
                        name: case.name.clone(),
                        modality: "tts".to_string(),
                        passed: false,
                        duration_ms: started.elapsed().as_millis() as u64,
                        error: Some(format!("TTS audio verification failed: {err}")),
                        ..Default::default()
                    },
                },
                Err(err) => EvalCaseResult {
                    name: case.name.clone(),
                    modality: "tts".to_string(),
                    passed: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                    error: Some(format!("TTS synthesis failed: {err}")),
                    ..Default::default()
                },
            }
        }
        "image_gen" => {
            let req = ImageGenRequest {
                prompt: case.prompt.clone(),
                node: Some(target.node.clone()),
                negative_prompt: None,
                model: Some(target.model_id.clone()),
                width: Some(512),
                height: Some(512),
                explicit_size: Some(true),
                steps: Some(4),
                guidance: None,
                seed: Some(42),
                lora: None,
                lora_scale: 1.0,
                loras: Vec::new(),
                compare_group: None,
                character: None,
                characters: Vec::new(),
                input_image_base64: None,
                input_images_base64: Vec::new(),
                ref_artifacts: Vec::new(),
                strength: None,
                encoder: None,
                response_format: None,
                sync: None,
            };
            match dispatch_image_job(state, req, Some(&target.params)).await {
                Ok(sub_job_id) => {
                    match wait_for_subjob(state, &sub_job_id, cancel_rx, Duration::from_secs(300))
                        .await
                    {
                        Ok(job) if job.status == "succeeded" => {
                            let verified = job
                                .artifacts
                                .first()
                                .and_then(|u| resolve_artifact_disk_path(state, u))
                                .ok_or_else(|| {
                                    anyhow::anyhow!("image job succeeded without artifact on disk")
                                })
                                .and_then(|p| {
                                    let bytes = fs::read(&p)?;
                                    validate_image_bytes(&bytes)
                                });
                            match verified {
                                Ok(info) => EvalCaseResult {
                                    name: case.name.clone(),
                                    modality: "image".to_string(),
                                    passed: true,
                                    duration_ms: started.elapsed().as_millis() as u64,
                                    actual_model_returned: Some(target.model_id.clone()),
                                    preview: Some(info),
                                    ..Default::default()
                                },
                                Err(err) => EvalCaseResult {
                                    name: case.name.clone(),
                                    modality: "image".to_string(),
                                    passed: false,
                                    duration_ms: started.elapsed().as_millis() as u64,
                                    error: Some(err.to_string()),
                                    ..Default::default()
                                },
                            }
                        }
                        Ok(job) => {
                            EvalCaseResult {
                                name: case.name.clone(),
                                modality: "image".to_string(),
                                passed: false,
                                duration_ms: started.elapsed().as_millis() as u64,
                                error: Some(job.error.unwrap_or_else(|| {
                                    format!("image job ended with {}", job.status)
                                })),
                                ..Default::default()
                            }
                        }
                        Err(err) => EvalCaseResult {
                            name: case.name.clone(),
                            modality: "image".to_string(),
                            passed: false,
                            duration_ms: started.elapsed().as_millis() as u64,
                            error: Some(err),
                            ..Default::default()
                        },
                    }
                }
                Err((_, msg)) => EvalCaseResult {
                    name: case.name.clone(),
                    modality: "image".to_string(),
                    passed: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                    error: Some(msg),
                    ..Default::default()
                },
            }
        }
        "video_gen" => {
            let req = VideoGenRequest {
                prompt: case.prompt.clone(),
                node: Some(target.node.clone()),
                negative_prompt: None,
                model: Some(target.model_id.clone()),
                width: Some(512),
                height: Some(320),
                num_frames: Some(17),
                fps: Some(16),
                steps: Some(4),
                guidance: None,
                seed: Some(42),
                lora: None,
                lora_scale: None,
                loras: Vec::new(),
                compare_group: None,
                character: None,
                characters: Vec::new(),
                input_image_base64: None,
                input_images_base64: Vec::new(),
                ref_artifacts: Vec::new(),
                input_audio_base64: None,
                encoder: None,
            };
            match dispatch_video_job(state, req, Some(&target.params)).await {
                Ok(sub_job_id) => {
                    match wait_for_subjob(state, &sub_job_id, cancel_rx, Duration::from_secs(600))
                        .await
                    {
                        Ok(job) if job.status == "succeeded" => {
                            let verified = job
                                .artifacts
                                .first()
                                .and_then(|u| resolve_artifact_disk_path(state, u))
                                .ok_or_else(|| {
                                    anyhow::anyhow!("video job succeeded without artifact on disk")
                                })
                                .and_then(|p| {
                                    let bytes = fs::read(&p)?;
                                    validate_video_bytes(&bytes)
                                });
                            match verified {
                                Ok(info) => EvalCaseResult {
                                    name: case.name.clone(),
                                    modality: "video".to_string(),
                                    passed: true,
                                    duration_ms: started.elapsed().as_millis() as u64,
                                    actual_model_returned: Some(target.model_id.clone()),
                                    preview: Some(info),
                                    ..Default::default()
                                },
                                Err(err) => EvalCaseResult {
                                    name: case.name.clone(),
                                    modality: "video".to_string(),
                                    passed: false,
                                    duration_ms: started.elapsed().as_millis() as u64,
                                    error: Some(err.to_string()),
                                    ..Default::default()
                                },
                            }
                        }
                        Ok(job) => {
                            EvalCaseResult {
                                name: case.name.clone(),
                                modality: "video".to_string(),
                                passed: false,
                                duration_ms: started.elapsed().as_millis() as u64,
                                error: Some(job.error.unwrap_or_else(|| {
                                    format!("video job ended with {}", job.status)
                                })),
                                ..Default::default()
                            }
                        }
                        Err(err) => EvalCaseResult {
                            name: case.name.clone(),
                            modality: "video".to_string(),
                            passed: false,
                            duration_ms: started.elapsed().as_millis() as u64,
                            error: Some(err),
                            ..Default::default()
                        },
                    }
                }
                Err((_, msg)) => EvalCaseResult {
                    name: case.name.clone(),
                    modality: "video".to_string(),
                    passed: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                    error: Some(msg),
                    ..Default::default()
                },
            }
        }
        "music_gen" => {
            let req = MusicGenRequest {
                prompt: case.prompt.clone(),
                lyrics: None,
                instrumental: true,
                model: Some(target.model_id.clone()),
                duration_sec: 5,
                steps: 8,
                seed: Some(42),
            };
            match state.mac_mlx.spawn_music_job(req) {
                Ok(sub_job_id) => {
                    match wait_for_subjob(state, &sub_job_id, cancel_rx, Duration::from_secs(300))
                        .await
                    {
                        Ok(job) if job.status == "succeeded" => {
                            let verified = job
                                .artifacts
                                .first()
                                .and_then(|u| resolve_artifact_disk_path(state, u))
                                .ok_or_else(|| {
                                    anyhow::anyhow!("music job succeeded without artifact on disk")
                                })
                                .and_then(|p| {
                                    let bytes = fs::read(&p)?;
                                    if bytes.starts_with(b"RIFF") {
                                        let meta = validate_wav_bytes(&bytes, 0.2)?;
                                        Ok(format!(
                                            "WAV {}Hz {:.2}s ({} bytes)",
                                            meta.sample_rate,
                                            meta.duration_secs,
                                            bytes.len()
                                        ))
                                    } else if bytes.len() > 256
                                        && (bytes.starts_with(b"fLaC")
                                            || bytes.starts_with(b"ID3")
                                            || bytes.starts_with(&[0xFF, 0xFB]))
                                    {
                                        Ok(format!("decoded audio ({} bytes)", bytes.len()))
                                    } else {
                                        Err(anyhow::anyhow!(
                                            "unrecognized or empty music audio output ({} bytes)",
                                            bytes.len()
                                        ))
                                    }
                                });
                            match verified {
                                Ok(info) => EvalCaseResult {
                                    name: case.name.clone(),
                                    modality: "music".to_string(),
                                    passed: true,
                                    duration_ms: started.elapsed().as_millis() as u64,
                                    actual_model_returned: Some(target.model_id.clone()),
                                    preview: Some(info),
                                    ..Default::default()
                                },
                                Err(err) => EvalCaseResult {
                                    name: case.name.clone(),
                                    modality: "music".to_string(),
                                    passed: false,
                                    duration_ms: started.elapsed().as_millis() as u64,
                                    error: Some(err.to_string()),
                                    ..Default::default()
                                },
                            }
                        }
                        Ok(job) => {
                            EvalCaseResult {
                                name: case.name.clone(),
                                modality: "music".to_string(),
                                passed: false,
                                duration_ms: started.elapsed().as_millis() as u64,
                                error: Some(job.error.unwrap_or_else(|| {
                                    format!("music job ended with {}", job.status)
                                })),
                                ..Default::default()
                            }
                        }
                        Err(err) => EvalCaseResult {
                            name: case.name.clone(),
                            modality: "music".to_string(),
                            passed: false,
                            duration_ms: started.elapsed().as_millis() as u64,
                            error: Some(err),
                            ..Default::default()
                        },
                    }
                }
                Err(err) => EvalCaseResult {
                    name: case.name.clone(),
                    modality: "music".to_string(),
                    passed: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                    error: Some(err.to_string()),
                    ..Default::default()
                },
            }
        }
        other => EvalCaseResult {
            name: other.to_string(),
            modality: case.modality.clone(),
            passed: false,
            duration_ms: 0,
            error: Some(format!("unsupported media eval scenario '{other}'")),
            ..Default::default()
        },
    }
}

async fn run_eval_target_lifecycle(
    state: Arc<AppState>,
    run_id: String,
    target: ResolvedEvalTarget,
    mut cancel_rx: watch::Receiver<bool>,
    mut run: EvalRun,
) {
    let started = Instant::now();
    let mut guard = JobTaskGuard::new(
        Arc::clone(&state.jobs),
        Arc::clone(&state.ledger),
        run_id.clone(),
        "eval".to_string(),
        target.node.clone(),
        target.model_id.clone(),
        run.created_at.clone(),
        started,
    );

    let data_dir = data_dir_from_state(&state);
    run.status = "running".to_string();
    state.jobs.set_status(
        &run_id,
        "running",
        format!("preparing eval ({})", target.suite),
    );
    let _ = save_eval_run(&data_dir, &run);
    state.ledger.record_job(eval_job_record(&run)).await;

    // Track whether a Splash local model was already loaded or pinned BEFORE eval started
    let mut splash_was_pinned = false;
    let mut splash_was_loaded_before = false;
    let mut splash_lease: Option<SplashInflightLease> = None;
    let mut splash_port: Option<u16> = None;
    let mut _colab_lease: Option<tokio::sync::OwnedRwLockReadGuard<()>> = None;

    let mut chat_url: Option<String> = None;
    let mut fatal_error: Option<String> = None;
    let mut cancelled = *cancel_rx.borrow() || state.jobs.is_cancel_requested(&run_id);

    if !cancelled {
        run.contended |= detect_contention(&state, &run_id, &target.node, &target.model_id, false);
        match &target.endpoint {
            EvalEndpoint::SplashLocal(spec) => {
                run.backend_version = state.arbiter.splash_version().await;
                splash_was_pinned = state
                    .arbiter
                    .pinned_models()
                    .iter()
                    .any(|m| m == &spec.model_id);
                let probe_before = state.arbiter.probe_splash(spec.port, 1200).await;
                splash_was_loaded_before = probe_before.state == ResidencyState::Loaded
                    || state.arbiter.is_loaded_cached(&spec.model_id);
                if let Some(mb) = extract_splash_memory_mb(probe_before.raw_status.as_ref()) {
                    run.peak_memory_mb = Some(mb);
                }

                let load_start = Instant::now();
                state.jobs.push_log(
                    &run_id,
                    format!(
                        "acquiring local Splash model '{}' (was_loaded={}, pinned={})",
                        spec.model_id, splash_was_loaded_before, splash_was_pinned
                    ),
                );
                match state.arbiter.acquire(&spec.model_id, false).await {
                    Ok(acquired) => {
                        let elapsed_load = load_start.elapsed().as_millis() as u64;
                        if !splash_was_loaded_before {
                            run.cold_load_ms = Some(elapsed_load);
                        } else {
                            run.cold_load_ms = Some(0);
                        }
                        splash_port = Some(acquired.port);
                        splash_lease = Some(SplashInflightLease::new(
                            Arc::clone(&state.arbiter),
                            acquired.model_id.clone(),
                        ));
                        chat_url = Some(format!(
                            "http://127.0.0.1:{}/v1/chat/completions",
                            acquired.port
                        ));
                    }
                    Err(err) => {
                        fatal_error = Some(format!("failed to acquire local model: {err}"));
                    }
                }
            }
            EvalEndpoint::OpenAiProvider { base_url } => {
                run.backend_version = Some("openai_compatible".to_string());
                chat_url = Some(chat_completions_url(base_url));
            }
            EvalEndpoint::ColabVlm => {
                run.backend_version = Some("colab-vlm".to_string());
                let load_start = Instant::now();
                match state.colab.acquire_vlm_lease_for(&target.node).await {
                    Ok((base, lease)) => {
                        run.cold_load_ms = Some(load_start.elapsed().as_millis() as u64);
                        _colab_lease = Some(lease);
                        chat_url = Some(chat_completions_url(&base));
                    }
                    Err(err) => {
                        fatal_error = Some(format!("failed to acquire Colab VLM lease: {err}"));
                    }
                }
            }
            EvalEndpoint::VoiceAsr => {
                run.backend_version = Some("mira-voice-asr".to_string());
            }
            EvalEndpoint::VoiceTts => {
                run.backend_version = Some("mira-voice-tts".to_string());
            }
            EvalEndpoint::ImageGen | EvalEndpoint::VideoGen | EvalEndpoint::MusicGen => {
                run.backend_version = Some(format!("mira-{}", target.node));
            }
        }
    }

    let total_planned = target.cases.len().max(1);
    let mut draft_rates = Vec::new();

    if !cancelled && fatal_error.is_none() {
        for (idx, case) in target.cases.iter().enumerate() {
            if *cancel_rx.borrow() || state.jobs.is_cancel_requested(&run_id) {
                cancelled = true;
                break;
            }
            let pct = ((idx as f64) / (total_planned as f64)) * 100.0;
            state.jobs.set_progress(
                &run_id,
                pct,
                format!("running case {}/{}: {}", idx + 1, total_planned, case.name),
            );
            state.jobs.push_log(
                &run_id,
                format!("case [{}/{}]: {}", idx + 1, total_planned, case.name),
            );

            run.contended |= detect_contention(
                &state,
                &run_id,
                &target.node,
                &target.model_id,
                splash_lease.is_some(),
            );

            let case_result = if let Some(ref url) = chat_url {
                let req_model_for_wire = match &target.endpoint {
                    EvalEndpoint::ColabVlm => target
                        .model_id
                        .strip_prefix("colab/")
                        .unwrap_or(&target.model_id)
                        .to_string(),
                    _ => target.model_id.clone(),
                };
                match build_chat_payload(&req_model_for_wire, case, &target.params).await {
                    Ok(None) => EvalCaseResult {
                        name: case.name.clone(),
                        modality: case.modality.clone(),
                        passed: false,
                        skipped: true,
                        duration_ms: 0,
                        error: Some(
                            "ffmpeg not found on PATH; skipped synthetic video_url probe"
                                .to_string(),
                        ),
                        preview: Some("skipped (ffmpeg unavailable)".to_string()),
                        ..Default::default()
                    },
                    Err(prep_err) => EvalCaseResult {
                        name: case.name.clone(),
                        modality: case.modality.clone(),
                        passed: false,
                        skipped: false,
                        duration_ms: 0,
                        error: Some(format!("failed to prepare synthetic input: {prep_err}")),
                        ..Default::default()
                    },
                    Ok(Some(payload)) => {
                        match execute_openai_chat_request(
                            state.arbiter.http_client(),
                            url,
                            &payload,
                            &mut cancel_rx,
                        )
                        .await
                        {
                            Ok(out) => {
                                if let Some(rate) = out.draft_acceptance_rate {
                                    draft_rates.push(rate);
                                }
                                let validation = verify_model_match(
                                    &target.model_id,
                                    out.actual_model.as_deref(),
                                )
                                .and_then(|()| {
                                    validate_case_response(
                                        &case.name,
                                        &out.content,
                                        &out.tool_calls,
                                    )
                                });
                                let (passed, err_msg, detail_preview) = match validation {
                                    Ok(summary) => (true, None, Some(summary)),
                                    Err(err) => (false, Some(err.to_string()), None),
                                };
                                let raw_snippet = if !out.content.trim().is_empty() {
                                    truncate_preview(&out.content, 400)
                                } else if !out.tool_calls.is_empty() {
                                    truncate_preview(
                                        &serde_json::to_string(&out.tool_calls).unwrap_or_default(),
                                        400,
                                    )
                                } else {
                                    format!(
                                        "(empty content, reasoning_chars={})",
                                        out.reasoning_chars
                                    )
                                };
                                let preview = match detail_preview {
                                    Some(d) => Some(format!("{d} | {raw_snippet}")),
                                    None => Some(raw_snippet),
                                };
                                EvalCaseResult {
                                    name: case.name.clone(),
                                    modality: case.modality.clone(),
                                    passed,
                                    skipped: false,
                                    duration_ms: out.duration_ms,
                                    ttft_ms: out.ttft_ms,
                                    first_visible_ms: out.first_visible_ms,
                                    prefill_tok_per_sec: out.prefill_tok_per_sec,
                                    decode_tok_per_sec: out.decode_tok_per_sec,
                                    prompt_tokens: out.prompt_tokens,
                                    reasoning_tokens: out.reasoning_tokens,
                                    content_tokens: out.content_tokens,
                                    actual_model_returned: out.actual_model,
                                    finish_reason: out.finish_reason,
                                    error: err_msg,
                                    preview,
                                }
                            }
                            Err(err) => {
                                if *cancel_rx.borrow() || state.jobs.is_cancel_requested(&run_id) {
                                    cancelled = true;
                                    break;
                                }
                                EvalCaseResult {
                                    name: case.name.clone(),
                                    modality: case.modality.clone(),
                                    passed: false,
                                    skipped: false,
                                    duration_ms: 0,
                                    error: Some(err),
                                    ..Default::default()
                                }
                            }
                        }
                    }
                }
            } else {
                execute_media_case(&state, &target, case, &mut cancel_rx).await
            };

            state.jobs.push_log(
                &run_id,
                format!(
                    "case {} -> {} ({} ms){}",
                    case_result.name,
                    if case_result.skipped {
                        "SKIPPED"
                    } else if case_result.passed {
                        "PASS"
                    } else {
                        "FAIL"
                    },
                    case_result.duration_ms,
                    case_result
                        .error
                        .as_deref()
                        .map(|e| format!(" — {e}"))
                        .unwrap_or_default()
                ),
            );
            run.cases.push(case_result);
        }
    }

    // Probe peak memory & draft acceptance from Splash after run (while model is still loaded)
    if let Some(port) = splash_port {
        let probe_after = state.arbiter.probe_splash(port, 1200).await;
        if let Some(mb) = extract_splash_memory_mb(probe_after.raw_status.as_ref()) {
            run.peak_memory_mb = Some(run.peak_memory_mb.map_or(mb, |prev| prev.max(mb)));
        }
        if let Some(acc) = extract_splash_draft_acceptance(probe_after.raw_status.as_ref()) {
            draft_rates.push(acc);
        }
    }
    if run.peak_memory_mb.is_none() && target.node.eq_ignore_ascii_case(MAC_LOCAL_ID) {
        if let Some(snap) = state.telemetry.latest_snapshot()
            && snap.mac.used_gb > 0.0
        {
            run.peak_memory_mb = Some((snap.mac.used_gb * 1024.0 * 10.0).round() / 10.0);
        }
    } else if run.peak_memory_mb.is_none()
        && let Some(wsl_snap) = state.telemetry.current_wsl_for_node(&target.node)
        && wsl_snap.vram_used_mb > 0.0
    {
        run.peak_memory_mb = Some((wsl_snap.vram_used_mb * 10.0).round() / 10.0);
    }
    if !draft_rates.is_empty() {
        run.draft_acceptance_rate = crate::eval::median_f64_dp(&draft_rates, 4);
    }

    // A second batch can start during the last case, after the pre-case check.
    run.contended |= detect_contention(
        &state,
        &run_id,
        &target.node,
        &target.model_id,
        splash_lease.is_some(),
    );

    // Release our inflight lease FIRST before considering post-run weight release.
    if let Some(mut lease) = splash_lease.take() {
        lease.release_now();
    }

    // Release tested model ONLY if it was NOT pinned AND NOT previously loaded before eval!
    if let EvalEndpoint::SplashLocal(ref spec) = target.endpoint
        && !splash_was_pinned
        && !splash_was_loaded_before
        && state
            .arbiter
            .inflight_counts()
            .get(&spec.model_id)
            .copied()
            .unwrap_or(0)
            == 0
    {
        state.jobs.push_log(
            &run_id,
            format!(
                "releasing unpinned model '{}' loaded solely for eval",
                spec.model_id
            ),
        );
        let _ = state.arbiter.manual_release(&spec.model_id).await;
    }

    let total_duration_ms = started.elapsed().as_millis() as u64;
    finalize_eval_run(&mut run, total_duration_ms, cancelled, fatal_error);
    let _ = save_eval_run(&data_dir, &run);

    if let Err(err) = state.ledger.record_job_commit(eval_job_record(&run)).await {
        tracing::warn!(%err, %run_id, "failed to commit evaluation outcome");
    }
    state.jobs.finish_job(
        &run_id,
        &run.status,
        vec![format!("/api/eval/runs/{}", run.id)],
        run.error.clone(),
    );
    guard.disarm();
}

fn eval_job_record(run: &EvalRun) -> JobRecord {
    let summary_text = format!(
        "eval {} {}/{} passed{}",
        run.suite,
        run.passed_cases,
        run.total_cases,
        if run.contended { " [contended]" } else { "" }
    );
    JobRecord {
        id: run.id.clone(),
        modality: "eval".to_string(),
        node: run.node.clone(),
        model: run.model_id.clone(),
        status: run.status.clone(),
        created_at: run.created_at.clone(),
        finished_at: run.finished_at.clone(),
        duration_ms: run
            .finished_at
            .as_ref()
            .map(|_| run.total_duration_ms as i64),
        ttft_ms: run.median_ttft_ms.map(|v| v as i64),
        prompt_tokens: None,
        completion_tokens: Some((run.total_reasoning_tokens + run.total_content_tokens) as i64),
        tok_per_sec: run.median_decode_tok_per_sec,
        rtf: None,
        peak_vram_mb: run.peak_memory_mb,
        avg_power_w: None,
        gpu_seconds: None,
        estimated_cu: None,
        artifact_path: Some(format!("/api/eval/runs/{}", run.id)),
        summary: run.finished_at.as_ref().map(|_| summary_text),
        error: run.error.clone(),
        delivery_state: None,
        remote_handle: None,
        request_mode: Some(run.suite.clone()),
        queue_load_ms: run.cold_load_ms.map(|v| v as i64),
        first_visible_ms: run.median_first_visible_ms.map(|v| v as i64),
        output_chars: None,
    }
}

// A disconnected submitter must not strand a persisted batch without an owner.
// Both the single-run and comparison endpoints acknowledge only durable jobs.
async fn start_evals(
    state: Arc<AppState>,
    targets: Vec<ResolvedEvalTarget>,
    runs: Vec<EvalRun>,
    queue_message: String,
) -> anyhow::Result<()> {
    tokio::spawn(async move {
        let data_dir = data_dir_from_state(&state);
        for (i, run) in runs.iter().enumerate() {
            if let Err(err) = state.ledger.record_job_commit(eval_job_record(run)).await {
                for saved in &runs[..i] {
                    state.ledger.delete_job(&saved.id).await;
                }
                return Err(err);
            }
        }
        if let Err(err) = save_initial_eval_batch(&data_dir, &runs) {
            for saved in &runs {
                state.ledger.delete_job(&saved.id).await;
            }
            return Err(err);
        }
        let mut queued = Vec::with_capacity(runs.len());
        for (target, run) in targets.into_iter().zip(runs) {
            let cancel_rx = state.jobs.create_job(
                run.id.clone(),
                "eval".to_string(),
                target.node.clone(),
                target.model_id.clone(),
            );
            state
                .jobs
                .set_status(&run.id, "queued", queue_message.clone());
            queued.push((target, run, cancel_rx));
        }
        // Comparisons run serially within a batch, independently of other requests.
        tokio::spawn(async move {
            for (target, run, cancel_rx) in queued {
                run_eval_target_lifecycle(
                    Arc::clone(&state),
                    run.id.clone(),
                    target,
                    cancel_rx,
                    run,
                )
                .await;
            }
        });
        Ok(())
    })
    .await?
}

pub(super) async fn reconcile_eval_reports(
    ledger: &Ledger,
    data_dir: &std::path::Path,
    interrupted: Vec<JobRecord>,
) -> anyhow::Result<()> {
    for job in interrupted {
        let run = match load_eval_run(data_dir, &job.id) {
            Ok(Some(run)) => run,
            Ok(None) => continue,
            Err(err) => {
                tracing::warn!(%err, "could not read interrupted evaluation report");
                continue;
            }
        };
        // Distinct gateways may share the reports directory but not the ledger.
        if run.id != job.id
            || run.job_id != job.id
            || run.created_at != job.created_at
            || run.node != job.node
            || run.model_id != job.model
        {
            continue;
        }
        if is_active_status(&run.status) {
            let mut run = run;
            run.status = job.status;
            run.error = job.error;
            run.finished_at = job.finished_at;
            if let Err(err) = crate::eval::replace_eval_report(data_dir, &run) {
                tracing::warn!(%err, "could not update interrupted evaluation report");
            }
        } else if crate::jobs::is_terminal_status(&run.status) {
            // The process may have exited after saving the final report but before committing it.
            ledger.record_job_commit(eval_job_record(&run)).await?;
        }
    }
    Ok(())
}

// --- HTTP Handlers ---

pub(crate) async fn api_eval_run(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<EvalRunRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }

    let target = match resolve_eval_target(&state, &req).await {
        Ok(t) => t,
        Err(err) => return err.into_response_with_cors(&headers),
    };

    let run_id = format!("eval-{}", Uuid::new_v4().simple());
    let initial_contended =
        detect_contention(&state, &run_id, &target.node, &target.model_id, false);
    let initial_run = build_initial_eval_run(&run_id, &target, initial_contended);
    let resp_payload = serde_json::json!({
        "ok": true,
        "run_id": run_id,
        "job_id": run_id,
        "model_id": target.model_id,
        "node": target.node,
        "modality": target.modality,
        "suite": target.suite,
        "total_cases": target.cases.len(),
        "contended": initial_contended,
    });

    let message = format!("queued eval ({})", target.suite);
    if let Err(err) = start_evals(state, vec![target], vec![initial_run], message).await {
        return json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to persist initial eval run: {err}"),
        );
    }
    json_with_cors(&headers, StatusCode::ACCEPTED, resp_payload)
}

pub(crate) async fn api_eval_runs(
    State(state): State<Arc<AppState>>,
    Query(q): Query<EvalRunsQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let data_dir = data_dir_from_state(&state);
    let limit = q.limit.unwrap_or(50).clamp(1, MAX_PERSISTED_EVAL_RUNS);
    let model_id = q.model_id;
    let node = q.node;
    let result = tokio::task::spawn_blocking(move || {
        // Derive both indexes before applying page limits and the optional model filter.
        let mut runs = list_eval_runs(&data_dir, None, node.as_deref(), MAX_PERSISTED_EVAL_RUNS);
        let latest_by_model = latest_eval_summaries(&runs);
        let mut latest_by_node = BTreeMap::<String, BTreeMap<String, EvalSummary>>::new();
        for run in &runs {
            latest_by_node
                .entry(run.node.clone())
                .or_default()
                .entry(run.model_id.clone())
                .or_insert_with(|| EvalSummary::from(run));
        }
        if let Some(id) = model_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            runs.retain(|run| run.model_id.eq_ignore_ascii_case(id));
        }
        runs.truncate(limit);
        (runs, latest_by_model, latest_by_node)
    })
    .await;

    match result {
        Ok((runs, latest_by_model, latest_by_node)) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "ok": true,
                "runs": runs,
                "latest_by_model": latest_by_model,
                "latest_by_node": latest_by_node,
            }),
        ),
        Err(err) => json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to load eval runs: {err}"),
        ),
    }
}

pub(crate) async fn api_eval_get_run(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if let Err(err) = validate_safe_run_id(&id) {
        return MiraError::bad_request(err.to_string())
            .with_code("invalid_eval_run_id")
            .into_response_with_cors(&headers);
    }
    let data_dir = data_dir_from_state(&state);
    let run_id = id.clone();
    let loaded = tokio::task::spawn_blocking(move || load_eval_run(&data_dir, &run_id)).await;
    match loaded {
        Ok(Ok(Some(run))) => {
            let mut val = serde_json::to_value(&run).unwrap_or_default();
            if let Some(obj) = val.as_object_mut() {
                obj.insert("ok".to_string(), serde_json::json!(true));
            }
            json_with_cors(&headers, StatusCode::OK, val)
        }
        Ok(Ok(None)) => MiraError::not_found(format!("eval run '{id}' not found"))
            .with_code("eval_run_not_found")
            .into_response_with_cors(&headers),
        Ok(Err(err)) => json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to read eval run '{id}': {err}"),
        ),
        Err(err) => json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to load eval run '{id}': {err}"),
        ),
    }
}

pub(crate) async fn api_eval_compare(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<EvalCompareRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }

    // Mode 1: Instant side-by-side comparison of existing run_ids
    if !req.run_ids.is_empty() {
        if req.run_ids.len() < 2 {
            return MiraError::bad_request("provide at least 2 run_ids to compare")
                .with_code("invalid_compare_request")
                .into_response_with_cors(&headers);
        }
        for rid in &req.run_ids {
            if let Err(err) = validate_safe_run_id(rid) {
                return MiraError::bad_request(err.to_string())
                    .with_code("invalid_eval_run_id")
                    .into_response_with_cors(&headers);
            }
        }
        let data_dir = data_dir_from_state(&state);
        let ids = req.run_ids.clone();
        let loaded = tokio::task::spawn_blocking(move || {
            let mut runs = Vec::with_capacity(ids.len());
            for id in ids {
                match load_eval_run(&data_dir, &id) {
                    Ok(Some(r)) => runs.push(r),
                    Ok(None) => {
                        return Err((StatusCode::NOT_FOUND, format!("eval run '{id}' not found")));
                    }
                    Err(e) => return Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
                }
            }
            Ok(runs)
        })
        .await;

        return match loaded {
            Ok(Ok(runs)) => {
                let report = compare_eval_runs(&runs);
                json_with_cors(
                    &headers,
                    StatusCode::OK,
                    serde_json::to_value(report).unwrap_or_default(),
                )
            }
            Ok(Err((status, msg))) => json_error(&headers, status, msg),
            Err(err) => json_error(
                &headers,
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("compare task failed: {err}"),
            ),
        };
    }

    // Mode 2: Queue sequential single-node comparison batch across model_ids
    if req.model_ids.len() < 2 {
        return MiraError::bad_request(
            "provide either run_ids (>= 2) or model_ids (>= 2) to compare",
        )
        .with_code("invalid_compare_request")
        .into_response_with_cors(&headers);
    }

    let mut resolved_targets = Vec::with_capacity(req.model_ids.len());
    for model_id in &req.model_ids {
        let single_req = EvalRunRequest {
            node: req.node.clone(),
            model_id: model_id.clone(),
            suite: req.suite.clone(),
            scenarios: req.scenarios.clone(),
            modality: req.modality.clone(),
            reasoning_effort: req.reasoning_effort.clone(),
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            allow_cloud_wake: req.allow_cloud_wake,
        };
        match resolve_eval_target(&state, &single_req).await {
            Ok(t) => resolved_targets.push(t),
            Err(err) => return err.into_response_with_cors(&headers),
        }
    }

    let resp_node = resolved_targets[0].node.clone();
    let resp_suite = resolved_targets[0].suite.clone();
    if let Some(other) = resolved_targets
        .iter()
        .find(|t| !t.node.eq_ignore_ascii_case(&resp_node))
    {
        return MiraError::bad_request(format!(
            "run comparisons on one node at a time. Selected nodes: {resp_node}, {}",
            other.node
        ))
        .with_code("mixed_eval_nodes")
        .into_response_with_cors(&headers);
    }

    let batch_id = format!("cmp-{}", &Uuid::new_v4().to_string()[..8]);
    let initial_runs: Vec<_> = resolved_targets
        .iter()
        .map(|target| {
            let run_id = format!("eval-{}", Uuid::new_v4().simple());
            build_initial_eval_run(&run_id, target, false)
        })
        .collect();
    let run_ids: Vec<_> = initial_runs.iter().map(|run| run.id.clone()).collect();
    let message = format!("queued in sequential compare batch {batch_id}");
    if let Err(err) = start_evals(state, resolved_targets, initial_runs, message).await {
        return json_error(
            &headers,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to persist queued comparison: {err}"),
        );
    }

    json_with_cors(
        &headers,
        StatusCode::ACCEPTED,
        serde_json::json!({
            "ok": true,
            "mode": "queued",
            "batch_id": batch_id,
            "node": resp_node,
            "suite": resp_suite,
            "job_ids": run_ids,
            "run_ids": run_ids,
        }),
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use axum::Router;
    use axum::extract::State as AxumState;
    use axum::http::{StatusCode, header};
    use axum::response::{IntoResponse, Response};
    use axum::routing::{get, post};
    use serde_json::Value;
    use uuid::Uuid;

    use crate::arbiter::ResidencyState;
    use crate::config::{MiraConfig, NodeConfig};
    use crate::discovery::ModelSpec;
    use crate::eval::evals_dir;
    use crate::gateway::{build_router, tests::make_test_state};
    use crate::nodes::KIND_COLAB_GATE;

    #[test]
    fn eval_request_accepts_legacy_null_scenarios_and_rejects_non_strings() {
        let body = serde_json::json!({
            "model_id": "test-model",
            "model_ids": ["test-model", "second-test-model"],
            "scenarios": null
        });
        let single: super::EvalRunRequest = serde_json::from_value(body.clone()).unwrap();
        let compare: super::EvalCompareRequest = serde_json::from_value(body.clone()).unwrap();
        assert!(single.scenarios.is_empty());
        assert!(compare.scenarios.is_empty());

        let mut malformed = body;
        malformed["scenarios"] = serde_json::json!(["reading", 123]);
        assert!(serde_json::from_value::<super::EvalRunRequest>(malformed.clone()).is_err());
        assert!(serde_json::from_value::<super::EvalCompareRequest>(malformed).is_err());
    }

    #[tokio::test]
    async fn eval_cannot_change_execution_nodes() {
        use crate::gateway::api_media::resolve_route_with_health;
        use crate::router::{RouteModality, RouteTarget};

        let dir = std::env::temp_dir().join(format!("mira-eval-routing-{}", Uuid::new_v4()));
        let mut cfg = MiraConfig::default();
        cfg.storage.outputs_dir = dir.join("outputs").display().to_string();
        cfg.llm.models_root = dir.join("models").display().to_string();
        cfg.llm.hf_cache = dir.join("hf").display().to_string();
        for id in ["colab", "secondary"] {
            cfg.nodes.insert(
                id.into(),
                NodeConfig {
                    enabled: true,
                    kind: KIND_COLAB_GATE.into(),
                    base_url: Some("invalid://offline".into()),
                    ..Default::default()
                },
            );
        }
        cfg.nodes.insert(
            "gpu".into(),
            NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_REMOTE_SSH.into(),
                ssh_host: Some("offline".into()),
                fallback_node: Some("colab".into()),
                ..Default::default()
            },
        );
        let state = make_test_state(&dir, cfg, dir.join("mira.toml"), None);
        state.telemetry.record_wsl_reachability("gpu", false);
        for (requested, modality, kind, consent) in [
            ("gpu", "image", RouteModality::Image, false),
            ("wsl", "video", RouteModality::Video, true),
        ] {
            let req = super::EvalRunRequest {
                node: Some(requested.into()),
                model_id: format!("test-{modality}"),
                modality: Some(modality.into()),
                allow_cloud_wake: Some(consent),
                ..Default::default()
            };
            let target = super::resolve_eval_target(&state, &req).await.unwrap();
            assert_eq!(target.node, "gpu");
            let normal = resolve_route_with_health(&state, kind, Some("gpu"), None, None)
                .await
                .unwrap();
            assert_eq!(normal.target, RouteTarget::Colab("colab".into()));
            assert!(normal.used_fallback);

            let (_tx, mut rx) = tokio::sync::watch::channel(false);
            let result =
                super::execute_media_case(&state, &target, &target.cases[0], &mut rx).await;
            assert!(!result.passed);
            assert!(result.error.unwrap().contains("fallback"));
            assert!(state.jobs.list().is_empty());
        }
        for (node, modality) in [("gpu", "tts"), ("gpu", "music"), ("secondary", "vlm")] {
            let req = super::EvalRunRequest {
                node: Some(node.into()),
                model_id: format!("test-{modality}"),
                modality: Some(modality.into()),
                allow_cloud_wake: Some(true),
                ..Default::default()
            };
            let err = super::resolve_eval_target(&state, &req).await.unwrap_err();
            assert_eq!(err.code, "unsupported_eval_modality");
        }
        state.telemetry.record_wsl_reachability("gpu", true);
        let params = crate::eval::EvalParams::default();
        let selected = resolve_route_with_health(
            &state,
            RouteModality::Image,
            Some("gpu"),
            None,
            Some(&params),
        )
        .await
        .unwrap();
        assert_eq!(selected.target, RouteTarget::RemoteSsh("gpu".into()));
        assert!(
            resolve_route_with_health(
                &state,
                RouteModality::Image,
                Some("secondary"),
                None,
                Some(&params)
            )
            .await
            .is_err()
        );
        let primary = super::resolve_eval_target(
            &state,
            &super::EvalRunRequest {
                node: Some("colab-gate".into()),
                model_id: "test-vlm".into(),
                allow_cloud_wake: Some(true),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(primary.node, "colab");
        let lease = state.colab.gpu_lease_for(&primary.node).write_owned().await;
        let pending = state.colab.acquire_vlm_lease_for(&primary.node);
        tokio::pin!(pending);
        assert!(futures_util::poll!(&mut pending).is_pending());
        state.config.write().unwrap().nodes.remove("colab");
        drop(lease);
        assert!(
            pending
                .await
                .unwrap_err()
                .to_string()
                .contains("primary gate")
        );
        let changed = state
            .colab
            .wake_inner_for(Some("colab"), Default::default(), false)
            .await
            .unwrap_err();
        assert!(changed.to_string().contains("changed before wake"));
        assert!(state.jobs.list().is_empty());
        fs::remove_dir_all(dir).unwrap();
    }

    #[derive(Clone)]
    struct MockUpstreamState {
        return_wrong_model: Arc<AtomicBool>,
        overlap: Arc<std::sync::OnceLock<tokio::sync::Barrier>>,
        release_hits: Arc<AtomicUsize>,
    }

    async fn mock_status() -> impl IntoResponse {
        axum::Json(serde_json::json!({
            "ready": true,
            "weights": { "released": false, "restoring": false, "memory_mb": 19600.0 },
            "speculative": { "acceptance_rate": 0.245 },
            "http": { "requests": { "active": 0 } }
        }))
    }

    async fn mock_release(AxumState(st): AxumState<MockUpstreamState>) -> impl IntoResponse {
        st.release_hits.fetch_add(1, Ordering::SeqCst);
        axum::Json(serde_json::json!({ "ok": true }))
    }

    async fn mock_chat_completions(
        AxumState(st): AxumState<MockUpstreamState>,
        axum::Json(body): axum::Json<Value>,
    ) -> Response {
        if let Some(gate) = st.overlap.get() {
            gate.wait().await;
        }
        let req_model = body["model"].as_str().unwrap_or("unknown").to_string();
        let resp_model = if st.return_wrong_model.load(Ordering::SeqCst) {
            "meta-models/Base-Fallback-Model".to_string()
        } else {
            req_model
        };
        let prompt = body["messages"][0]["content"]
            .as_str()
            .or_else(|| body["messages"][0]["content"][0]["text"].as_str())
            .unwrap_or("");
        let has_tools = body.get("tools").is_some();

        let (content, tool_calls) = if has_tools {
            (
                String::new(),
                Some(serde_json::json!([{
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"武汉\"}"
                    }
                }])),
            )
        } else if prompt.contains("360") {
            ("324".to_string(), None)
        } else if prompt.contains("2027年1月4日") {
            (
                r#"{"city":"武汉","rooms":3,"date":"2027-01-04"}"#.to_string(),
                None,
            )
        } else if prompt.contains("左半边和右半边") {
            ("左半边是红色，右半边是蓝色".to_string(), None)
        } else {
            ("ok".to_string(), None)
        };

        let mut delta = serde_json::Map::new();
        if !content.is_empty() {
            delta.insert("content".to_string(), serde_json::json!(content));
        }
        if let Some(tc) = tool_calls {
            delta.insert("tool_calls".to_string(), tc);
        }

        let chunk1 = serde_json::json!({
            "id": "chatcmpl-eval-test",
            "object": "chat.completion.chunk",
            "model": resp_model,
            "choices": [{ "index": 0, "delta": { "reasoning_content": "thinking..." }, "finish_reason": null }]
        });
        let chunk2 = serde_json::json!({
            "id": "chatcmpl-eval-test",
            "object": "chat.completion.chunk",
            "model": resp_model,
            "choices": [{ "index": 0, "delta": Value::Object(delta), "finish_reason": "stop" }],
            "usage": {
                "prompt_tokens": 32,
                "completion_tokens": 24,
                "completion_tokens_details": { "reasoning_tokens": 6 }
            },
            "timings": {
                "prompt_per_second": 1850.5,
                "predicted_per_second": 152.4,
                "draft_acceptance_rate": 0.245
            }
        });

        let body_sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
        (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/event-stream")],
            body_sse,
        )
            .into_response()
    }

    async fn spawn_mock_splash(st: MockUpstreamState) -> (u16, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new()
            .route("/status", get(mock_status))
            .route("/v1/memory/release", post(mock_release))
            .route("/v1/chat/completions", post(mock_chat_completions))
            .with_state(st);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (port, handle)
    }

    async fn wait_for_eval_done(
        client: &reqwest::Client,
        base: &str,
        key: &str,
        run_id: &str,
    ) -> Value {
        for _ in 0..100 {
            let v: Value = client
                .get(format!("{base}/api/eval/runs/{run_id}"))
                .bearer_auth(key)
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            let st = v["status"].as_str().unwrap_or("");
            if matches!(st, "succeeded" | "failed" | "cancelled") {
                return v;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("eval run '{run_id}' did not finish in time");
    }

    #[tokio::test]
    async fn eval_e2e_sse_run_mismatch_detection_contention_colab_guard_and_compare() {
        let mock_state = MockUpstreamState {
            return_wrong_model: Arc::new(AtomicBool::new(false)),
            overlap: Arc::default(),
            release_hits: Arc::new(AtomicUsize::new(0)),
        };
        let (mock_port, mock_handle) = spawn_mock_splash(mock_state.clone()).await;

        let dir = std::env::temp_dir().join(format!("mira-eval-e2e-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        let mut cfg = MiraConfig::default();
        cfg.server.api_key = "eval-test-key".to_string();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("hf").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_COLAB_GATE.to_string(),
                base_url: Some("http://127.0.0.1:19999".to_string()),
                ..Default::default()
            },
        );
        fs::write(&cfg_path, toml::to_string_pretty(&cfg).unwrap()).unwrap();

        let state = make_test_state(&dir, cfg.clone(), cfg_path, None);
        let mut specs = BTreeMap::new();
        specs.insert(
            "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF".to_string(),
            ModelSpec {
                model_id: "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF".to_string(),
                port: mock_port,
                family: "muse".to_string(),
                supports_vision: true,
                ..Default::default()
            },
        );
        specs.insert(
            "incoai/Qwen4-35B-A3B-Splash".to_string(),
            ModelSpec {
                model_id: "incoai/Qwen4-35B-A3B-Splash".to_string(),
                port: mock_port,
                family: "qwen4".to_string(),
                supports_vision: true,
                ..Default::default()
            },
        );
        state.arbiter.set_test_catalog(
            specs,
            vec![
                "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF".to_string(),
                "incoai/Qwen4-35B-A3B-Splash".to_string(),
            ],
        );
        state.arbiter.set_test_model_state(
            "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
            ResidencyState::Loaded,
        );
        state
            .arbiter
            .set_test_model_state("incoai/Qwen4-35B-A3B-Splash", ResidencyState::Loaded);

        let jobs = Arc::clone(&state.jobs);
        let arbiter_ref = Arc::clone(&state.arbiter);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base = format!("http://{addr}");
        let key = &cfg.server.api_key;

        // 1) Colab wake MUST be blocked when allow_cloud_wake is omitted / false!
        let colab_blocked = client
            .post(format!("{base}/api/eval/run"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "node": "colab",
                "model_id": "colab/qwen3.8-27b-heretic",
                "suite": "quick"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(colab_blocked.status(), StatusCode::FORBIDDEN);
        let cb_json: Value = colab_blocked.json().await.unwrap();
        assert_eq!(cb_json["error"]["code"], "cloud_wake_blocked");

        // Reject the whole request before creating any job or history, including mixed batches.
        for (endpoint, request) in [
            (
                "run",
                serde_json::json!({
                    "model_id": "incoai/Qwen4-35B-A3B-Splash",
                    "suite": "scenario", "scenarios": ["coding"]
                }),
            ),
            (
                "run",
                serde_json::json!({
                    "model_id": "missing-model",
                    "suite": "standard", "scenarios": ["coding"]
                }),
            ),
            (
                "compare",
                serde_json::json!({
                    "model_ids": ["incoai/Qwen4-35B-A3B-Splash", "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF"],
                    "suite": "scenario", "scenarios": ["arithmetic", " Coding "]
                }),
            ),
        ] {
            let rejected = client
                .post(format!("{base}/api/eval/{endpoint}"))
                .bearer_auth(key)
                .json(&request)
                .send()
                .await
                .unwrap();
            assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);
            let body: Value = rejected.json().await.unwrap();
            assert_eq!(body["error"]["code"], "invalid_eval_scenarios");
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("coding")
            );
        }
        let mixed = client
            .post(format!("{base}/api/eval/compare"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "model_ids": ["incoai/Qwen4-35B-A3B-Splash", "wsl/flux-image"]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(mixed.status(), StatusCode::BAD_REQUEST);
        let mixed: Value = mixed.json().await.unwrap();
        assert_eq!(mixed["error"]["code"], "mixed_eval_nodes");
        let message = mixed["error"]["message"].as_str().unwrap();
        assert!(message.contains("mac_local") && message.contains("wsl_cuda"));

        let remote_asr = client
            .post(format!("{base}/api/eval/run"))
            .bearer_auth(key)
            .json(&serde_json::json!({"node":"wsl_cuda", "model_id":"test-asr"}))
            .send()
            .await
            .unwrap();
        assert_eq!(remote_asr.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            remote_asr.json::<Value>().await.unwrap()["error"]["code"],
            "unsupported_eval_modality"
        );
        assert!(jobs.list().is_empty());
        assert!(!evals_dir(&dir).exists());

        // 2) Full quick VLM run against mock SSE server succeeds & persists to <data_dir>/evals/
        let start_resp = client
            .post(format!("{base}/api/eval/run"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "model_id": "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
                "suite": "quick",
                "reasoning_effort": "low"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(start_resp.status(), StatusCode::ACCEPTED);
        let start_json: Value = start_resp.json().await.unwrap();
        assert_eq!(start_json["ok"], true);
        let run1_id = start_json["run_id"].as_str().unwrap().to_string();

        let run1 = wait_for_eval_done(&client, &base, key, &run1_id).await;
        assert_eq!(run1["status"], "succeeded", "run1={run1}");
        assert_eq!(run1["passed_cases"], 4);
        assert_eq!(run1["total_cases"], 4);
        assert_eq!(run1["skipped_cases"], 0);
        assert_eq!(run1["contended"], false);
        assert_eq!(run1["median_decode_tok_per_sec"], 152.4);
        assert_eq!(run1["peak_memory_mb"], 19600.0);
        assert_eq!(run1["draft_acceptance_rate"], 0.245);
        assert!(evals_dir(&dir).join(format!("{run1_id}.json")).is_file());
        // Already loaded before eval -> must NOT release!
        assert_eq!(mock_state.release_hits.load(Ordering::SeqCst), 0);

        // 3) Model mismatch / silent fallback MUST FAIL even on HTTP 200!
        mock_state.return_wrong_model.store(true, Ordering::SeqCst);
        let mismatch_start: Value = client
            .post(format!("{base}/api/eval/run"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "model_id": "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
                "suite": "scenario",
                "scenarios": ["arithmetic"]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let mismatch_id = mismatch_start["run_id"].as_str().unwrap();
        let mismatch_run = wait_for_eval_done(&client, &base, key, mismatch_id).await;
        assert_eq!(mismatch_run["status"], "failed");
        assert_eq!(mismatch_run["passed_cases"], 0);
        assert!(
            mismatch_run["cases"][0]["error"]
                .as_str()
                .unwrap()
                .contains("model mismatch")
        );
        mock_state.return_wrong_model.store(false, Ordering::SeqCst);

        // 4) A concurrent request on another model marks this run as contended.
        let _active_spec = arbiter_ref
            .acquire("incoai/Qwen4-35B-A3B-Splash", false)
            .await
            .unwrap();
        let contended_start: Value = client
            .post(format!("{base}/api/eval/run"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "model_id": "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
                "suite": "scenario",
                "scenarios": ["arithmetic"]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let run2_id = contended_start["run_id"].as_str().unwrap().to_string();
        let run2 = wait_for_eval_done(&client, &base, key, &run2_id).await;
        arbiter_ref.release_inflight("incoai/Qwen4-35B-A3B-Splash");

        assert_eq!(run2["status"], "succeeded");
        assert_eq!(run2["contended"], true);

        // 5) GET /api/eval/runs returns runs + latest_by_model
        let list_json: Value = client
            .get(format!("{base}/api/eval/runs?limit=10"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(list_json["ok"], true);
        assert_eq!(list_json["runs"].as_array().unwrap().len(), 3);
        assert!(
            list_json["latest_by_model"]
                .get("mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF")
                .is_some()
        );

        // A page limit must not hide another node's summary for the same model ID.
        let mut other = crate::eval::load_eval_run(&dir, &run1_id).unwrap().unwrap();
        other.id = "eval-other-node".into();
        other.job_id = other.id.clone();
        other.node = "second".into();
        other.created_at = "2000-01-01T00:00:00Z".into();
        crate::eval::save_eval_run(&dir, &other).unwrap();
        let first_page: Value = client
            .get(format!("{base}/api/eval/runs?limit=1"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(first_page["runs"].as_array().unwrap().len(), 1);
        let model = &other.model_id;
        assert_eq!(first_page["latest_by_model"][model]["id"], run2_id);
        assert_eq!(
            first_page["latest_by_node"]["mac_local"][model]["id"],
            run2_id
        );
        assert_eq!(
            first_page["latest_by_node"]["second"][model]["id"],
            other.id
        );
        let scoped: Value = client
            .get(format!("{base}/api/eval/runs"))
            .query(&[("node", "second"), ("model_id", model.as_str())])
            .bearer_auth(key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(scoped["runs"].as_array().unwrap().len(), 1);
        assert_eq!(scoped["runs"][0]["id"], other.id);
        assert_eq!(scoped["latest_by_model"][model]["id"], other.id);

        // 6) POST /api/eval/compare (existing run_ids) returns side-by-side comparison + warnings
        let cmp_json: Value = client
            .post(format!("{base}/api/eval/compare"))
            .bearer_auth(key)
            .json(&serde_json::json!({ "run_ids": [run1_id, run2_id, other.id] }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cmp_json["ok"], true);
        assert_eq!(cmp_json["run_count"], 3);
        assert_eq!(cmp_json["comparable"], false);
        assert!(
            cmp_json["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w.as_str().unwrap_or("").contains("contended"))
        );

        assert!(
            cmp_json["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w.as_str().unwrap().contains("node mismatch"))
        );

        // 7) POST /api/eval/compare (model_ids) queues sequential non-contending runs
        let submit_batch = || {
            client
                .post(format!("{base}/api/eval/compare"))
                .bearer_auth(key)
                .json(&serde_json::json!({
                    "model_ids": [
                        "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
                        "incoai/Qwen4-35B-A3B-Splash"
                    ],
                    "suite": "scenario",
                    "scenarios": ["arithmetic"]
                }))
                .send()
        };
        let batch_resp = submit_batch().await.unwrap();
        assert_eq!(batch_resp.status(), StatusCode::ACCEPTED);
        let batch_json: Value = batch_resp.json().await.unwrap();
        assert_eq!(batch_json["ok"], true);
        let batch_run_ids: Vec<String> = batch_json["run_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(batch_run_ids.len(), 2);
        let b1 = wait_for_eval_done(&client, &base, key, &batch_run_ids[0]).await;
        let b2 = wait_for_eval_done(&client, &base, key, &batch_run_ids[1]).await;
        assert_eq!(b1["status"], "succeeded");
        assert_eq!(b2["status"], "succeeded");
        assert_eq!(
            b1["contended"], false,
            "sequential compare run 1 must not self-contend"
        );
        assert_eq!(
            b2["contended"], false,
            "sequential compare run 2 must not self-contend"
        );

        let batch_cmp: Value = client
            .post(format!("{base}/api/eval/compare"))
            .bearer_auth(key)
            .json(&serde_json::json!({ "run_ids": batch_run_ids }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(batch_cmp["ok"], true);
        assert_eq!(
            batch_cmp["comparable"], true,
            "sequential runs with identical params must be comparable: {batch_cmp}"
        );
        assert!(batch_cmp["warnings"].as_array().unwrap().is_empty());

        // Pair requests at the engine boundary so separate batches overlap deterministically.
        mock_state
            .overlap
            .set(tokio::sync::Barrier::new(2))
            .unwrap();
        let (first, second) = tokio::join!(submit_batch(), submit_batch());
        for response in [first, second] {
            let batch: Value = response.unwrap().json().await.unwrap();
            let ids = batch["run_ids"].as_array().unwrap();
            let mut saw_contention = false;
            for id in ids {
                let run = wait_for_eval_done(&client, &base, key, id.as_str().unwrap()).await;
                assert_eq!(run["status"], "succeeded");
                saw_contention |= run["contended"] == true;
            }
            assert!(
                saw_contention,
                "overlapping batches must not both report uncontended runs"
            );
        }

        // 8) Post-run release policy: unpinned model that was NOT loaded before eval IS released afterward
        let cold_release_hits = Arc::new(AtomicUsize::new(0));
        let rel_mock_state = MockUpstreamState {
            return_wrong_model: Arc::new(AtomicBool::new(false)),
            overlap: Arc::default(),
            release_hits: Arc::clone(&cold_release_hits),
        };
        let rel_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let rel_port = rel_listener.local_addr().unwrap().port();
        let rel_app = Router::new()
            .route(
                "/status",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "ready": true,
                        "weights": { "released": true, "restoring": false },
                        "http": { "requests": { "active": 0 } }
                    }))
                }),
            )
            .route("/v1/memory/release", post(mock_release))
            .route("/v1/chat/completions", post(mock_chat_completions))
            .with_state(rel_mock_state);
        let rel_handle = tokio::spawn(async move {
            let _ = axum::serve(rel_listener, rel_app).await;
        });

        let mut specs_rel = BTreeMap::new();
        specs_rel.insert(
            "acme/Cold-Model".to_string(),
            ModelSpec {
                model_id: "acme/Cold-Model".to_string(),
                port: rel_port,
                family: "qwen4".to_string(),
                ..Default::default()
            },
        );
        arbiter_ref.set_test_catalog(specs_rel, vec!["acme/Cold-Model".to_string()]);
        arbiter_ref.set_test_model_state("acme/Cold-Model", ResidencyState::Released);

        let cold_start: Value = client
            .post(format!("{base}/api/eval/run"))
            .bearer_auth(key)
            .json(&serde_json::json!({
                "model_id": "acme/Cold-Model",
                "suite": "scenario",
                "scenarios": ["arithmetic"]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let cold_id = cold_start["run_id"].as_str().unwrap();
        let cold_run = wait_for_eval_done(&client, &base, key, cold_id).await;
        assert_eq!(cold_run["status"], "succeeded");
        assert_eq!(
            cold_release_hits.load(Ordering::SeqCst),
            1,
            "unpinned model not loaded before eval MUST be released after eval completes"
        );
        rel_handle.abort();

        server.abort();
        mock_handle.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extracts_splash_192_schema_v9_memory_actual_and_draft_acceptance() {
        let status_v9 = serde_json::json!({
            "schema_version": 9,
            "ready": true,
            "memory_actual": {
                "allocated_bytes": 19_600_000_000_u64,
                "current_bytes": 19_650_000_000_u64,
                "peak_bytes": 19_700_000_000_u64
            },
            "metrics": {
                "draft_acceptance_rate": 0.422244
            }
        });
        let mb =
            super::extract_splash_memory_mb(Some(&status_v9)).expect("memory_actual current_bytes");
        assert!((mb - 18739.7).abs() < 0.2, "got {mb}");
        let acc = super::extract_splash_draft_acceptance(Some(&status_v9))
            .expect("metrics.draft_acceptance_rate");
        assert!((acc - 0.4222).abs() < 1e-4, "got {acc}");
    }
}
