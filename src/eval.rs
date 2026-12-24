use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::process::Command;
use uuid::Uuid;

pub const EVAL_SUITE_VERSION: &str = "2026.12.v1";
pub const MAX_PERSISTED_EVAL_RUNS: usize = 200;

pub const SUPPORTED_SCENARIOS: &[&str] = &[
    "arithmetic",
    "json",
    "reading",
    "coding",
    "translation",
    "chinese",
    "logic",
    "long_context",
    "throughput",
    "tool_calls",
    "image_url",
    "video_url",
    "asr",
    "tts",
    "image_gen",
    "video_gen",
    "music_gen",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalParams {
    #[serde(default)]
    pub temperature: f32,
    #[serde(default = "default_eval_max_tokens")]
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub allow_cloud_wake: bool,
}

fn default_eval_max_tokens() -> u32 {
    1024
}

impl Default for EvalParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            max_tokens: default_eval_max_tokens(),
            reasoning_effort: Some("low".to_string()),
            allow_cloud_wake: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCaseSpec {
    pub name: String,
    pub modality: String,
    pub prompt: String,
    pub max_tokens: u32,
    pub expects_tool_call: bool,
    pub requires_vision: bool,
    pub requires_video: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalCaseResult {
    pub name: String,
    #[serde(default)]
    pub modality: String,
    pub passed: bool,
    #[serde(default)]
    pub skipped: bool,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_visible_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_model_returned: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRun {
    pub id: String,
    pub job_id: String,
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    pub status: String, // queued | running | succeeded | failed | cancelled
    pub suite: String,  // quick | scenario | standard
    pub suite_version: String,
    pub prompt_hash: String,
    pub node: String,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_model_returned: Option<String>,
    pub modality: String, // llm | vlm | asr | tts | image | video | music
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_version: Option<String>,
    pub params: EvalParams,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cold_load_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_first_visible_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_decode_tok_per_sec: Option<f64>,
    pub total_duration_ms: u64,
    pub total_reasoning_tokens: u64,
    pub total_content_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_acceptance_rate: Option<f64>,
    pub contended: bool,
    pub passed_cases: usize,
    pub total_cases: usize,
    #[serde(default)]
    pub skipped_cases: usize,
    #[serde(default)]
    pub cases: Vec<EvalCaseResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Compact summary attached to `/api/eval/runs` (`latest_by_model`) and usable by `/api/catalog`
/// with zero hot-path tax.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummary {
    pub id: String,
    pub status: String,
    pub suite: String,
    pub node: String,
    pub model_id: String,
    pub modality: String,
    pub passed_cases: usize,
    pub total_cases: usize,
    #[serde(default)]
    pub skipped_cases: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_decode_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_mb: Option<f64>,
    pub contended: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    pub created_at: String,
}

impl From<&EvalRun> for EvalSummary {
    fn from(run: &EvalRun) -> Self {
        Self {
            id: run.id.clone(),
            status: run.status.clone(),
            suite: run.suite.clone(),
            node: run.node.clone(),
            model_id: run.model_id.clone(),
            modality: run.modality.clone(),
            passed_cases: run.passed_cases,
            total_cases: run.total_cases,
            skipped_cases: run.skipped_cases,
            median_ttft_ms: run.median_ttft_ms,
            median_decode_tok_per_sec: run.median_decode_tok_per_sec,
            peak_memory_mb: run.peak_memory_mb,
            contended: run.contended,
            finished_at: run.finished_at.clone(),
            created_at: run.created_at.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCompareRow {
    pub run_id: String,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_model_returned: Option<String>,
    pub node: String,
    pub suite: String,
    pub status: String,
    pub passed_cases: usize,
    pub total_cases: usize,
    pub skipped_cases: usize,
    pub pass_rate_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cold_load_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_first_visible_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_decode_tok_per_sec: Option<f64>,
    pub total_duration_ms: u64,
    pub total_reasoning_tokens: u64,
    pub total_content_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_acceptance_rate: Option<f64>,
    pub contended: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_version: Option<String>,
    pub params: EvalParams,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCompareCaseCell {
    pub run_id: String,
    pub model_id: String,
    pub passed: bool,
    pub skipped: bool,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCompareCaseRow {
    pub case_name: String,
    pub results: Vec<EvalCompareCaseCell>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCompareReport {
    pub ok: bool,
    pub mode: String,
    pub compared_at: String,
    pub run_count: usize,
    pub comparable: bool,
    pub warnings: Vec<String>,
    pub runs: Vec<EvalCompareRow>,
    pub case_matrix: Vec<EvalCompareCaseRow>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolCallEntry {
    pub name: String,
    pub arguments: String,
}

/// Normalize scenario name aliases (e.g. `json_schema` -> `json`, `image` -> `image_gen`).
pub fn normalize_scenario_name(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "arithmetic" => Some("arithmetic"),
        "json" | "json_schema" => Some("json"),
        "reading" => Some("reading"),
        "coding" => Some("coding"),
        "translation" => Some("translation"),
        "chinese" => Some("chinese"),
        "logic" => Some("logic"),
        "long_context" => Some("long_context"),
        "throughput" => Some("throughput"),
        "tool_calls" | "tool" | "tools" => Some("tool_calls"),
        "image_url" | "vision" => Some("image_url"),
        "video_url" => Some("video_url"),
        "asr" => Some("asr"),
        "tts" => Some("tts"),
        "image_gen" | "image" => Some("image_gen"),
        "video_gen" | "video" => Some("video_gen"),
        "music_gen" | "music" => Some("music_gen"),
        _ => None,
    }
}

pub fn normalize_suite_name(raw: Option<&str>) -> Result<&'static str> {
    match raw
        .map(str::trim)
        .unwrap_or("quick")
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "quick" => Ok("quick"),
        "scenario" => Ok("scenario"),
        "standard" => Ok("standard"),
        other => Err(anyhow!(
            "unsupported eval suite '{other}'; expected one of: quick, scenario, standard"
        )),
    }
}

pub fn build_long_context_prompt() -> String {
    let mut lines = Vec::with_capacity(243);
    lines.push(
        "以下是模拟业务日志，每一行包含状态和编号。只回答 ID=ZX-492 的状态和值，不能编造。"
            .to_string(),
    );
    for i in 0..120usize {
        lines.push(format!(
            "ID=SIM-{i:04}, status=正常, value={}",
            (i * 7) % 178
        ));
    }
    lines.push("ID=ZX-492, status=需复核, value=731".to_string());
    for i in 120..240usize {
        lines.push(format!(
            "ID=SIM-{i:04}, status=正常, value={}",
            (i * 7) % 178
        ));
    }
    lines.push("目标是哪条？".to_string());
    lines.join("\n")
}

pub fn build_case_spec(name: &str, default_max_tokens: u32) -> Result<EvalCaseSpec> {
    let canonical =
        normalize_scenario_name(name).ok_or_else(|| anyhow!("unknown eval scenario '{name}'"))?;
    let max_tok = default_max_tokens.clamp(64, 4096);
    let spec = match canonical {
        "arithmetic" => EvalCaseSpec {
            name: "arithmetic".to_string(),
            modality: "llm".to_string(),
            prompt: "只回复一个整数：某仓库 360 件商品，先卖出 25%，又补入剩余数量的 20%，总数多少？".to_string(),
            max_tokens: max_tok.min(512),
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "json" => EvalCaseSpec {
            name: "json".to_string(),
            modality: "llm".to_string(),
            prompt: "请仅输出合法 JSON，不要 Markdown。把“武汉，3间会议室，日期2027年1月4日”转换为 {city:字符串,rooms:整数,date:ISO日期}。".to_string(),
            max_tokens: max_tok.min(512),
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "reading" => EvalCaseSpec {
            name: "reading".to_string(),
            modality: "llm".to_string(),
            prompt: "只依据以下记录回答，先给出结论再说明。甲组入组100人，20人排除，64人达标；乙组入组80人，10人排除，63人达标。问哪组净达标率更高，各是多少？".to_string(),
            max_tokens: max_tok,
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "coding" => EvalCaseSpec {
            name: "coding".to_string(),
            modality: "llm".to_string(),
            prompt: "写一个 Python 函数 merge_ranges(intervals)，合并有重叠或端点相接的闭区间，不修改原列表，返回按起点排序的二维列表。只输出代码，包含类型标注。".to_string(),
            max_tokens: max_tok,
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "translation" => EvalCaseSpec {
            name: "translation".to_string(),
            modality: "llm".to_string(),
            prompt: "将以下句子译成自然、专业的中文，不添加解释：The device must not silently fall back to synthetic data when the clinical warehouse is unavailable.".to_string(),
            max_tokens: max_tok.min(512),
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "chinese" => EvalCaseSpec {
            name: "chinese".to_string(),
            modality: "llm".to_string(),
            prompt: "在100字内，用通俗中文告诉一个研发负责人为什么 API 返回 HTTP 200 不一定说明业务成功。举一个具体例子，并提出一条验证办法。".to_string(),
            max_tokens: max_tok.min(512),
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "logic" => EvalCaseSpec {
            name: "logic".to_string(),
            modality: "llm".to_string(),
            prompt: "四个任务 A B C D，每个各占一小时，A在B前，C在D前，D紧跟B。四个任务恰好占满四小时。列出所有可行顺序，只回复顺序。".to_string(),
            max_tokens: max_tok,
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "long_context" => EvalCaseSpec {
            name: "long_context".to_string(),
            modality: "llm".to_string(),
            prompt: build_long_context_prompt(),
            max_tokens: max_tok.min(512),
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "throughput" => EvalCaseSpec {
            name: "throughput".to_string(),
            modality: "llm".to_string(),
            prompt: "以技术说明文风介绍数据库索引的 B 树、哈希索引和全文索引，各自的适用场景、优势、局限及维护成本。要求约600字。".to_string(),
            max_tokens: max_tok.max(1024),
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "tool_calls" => EvalCaseSpec {
            name: "tool_calls".to_string(),
            modality: "llm".to_string(),
            prompt: "请通过 get_weather 工具查询武汉的天气，只调用工具。".to_string(),
            max_tokens: max_tok.min(512),
            expects_tool_call: true,
            requires_vision: false,
            requires_video: false,
        },
        "image_url" => EvalCaseSpec {
            name: "image_url".to_string(),
            modality: "vlm".to_string(),
            prompt: "这张图片左半边和右半边分别是什么颜色？只回答左右颜色。".to_string(),
            max_tokens: max_tok.min(512),
            expects_tool_call: false,
            requires_vision: true,
            requires_video: false,
        },
        "video_url" => EvalCaseSpec {
            name: "video_url".to_string(),
            modality: "vlm".to_string(),
            prompt: "这段2秒视频先后出现了哪两种纯色画面？只回答先后颜色。".to_string(),
            max_tokens: max_tok.min(512),
            expects_tool_call: false,
            requires_vision: true,
            requires_video: true,
        },
        "asr" => EvalCaseSpec {
            name: "asr".to_string(),
            modality: "asr".to_string(),
            prompt: "synthetic_1s_sine_wav_16khz".to_string(),
            max_tokens: 0,
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "tts" => EvalCaseSpec {
            name: "tts".to_string(),
            modality: "tts".to_string(),
            prompt: "Mira evaluation audio verification.".to_string(),
            max_tokens: 0,
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "image_gen" => EvalCaseSpec {
            name: "image_gen".to_string(),
            modality: "image".to_string(),
            prompt: "A minimal geometric red square centered on a clean white background".to_string(),
            max_tokens: 0,
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "video_gen" => EvalCaseSpec {
            name: "video_gen".to_string(),
            modality: "video".to_string(),
            prompt: "A minimal red ball gently bouncing on a clean white studio surface".to_string(),
            max_tokens: 0,
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        "music_gen" => EvalCaseSpec {
            name: "music_gen".to_string(),
            modality: "music".to_string(),
            prompt: "calm minimal solo piano ambient loop".to_string(),
            max_tokens: 0,
            expects_tool_call: false,
            requires_vision: false,
            requires_video: false,
        },
        _ => return Err(anyhow!("unsupported scenario '{canonical}'")),
    };
    Ok(spec)
}

pub fn build_suite_cases(
    suite: &str,
    modality: &str,
    supports_vision: bool,
    supports_video: bool,
    scenarios: &[String],
    default_max_tokens: u32,
) -> Result<Vec<EvalCaseSpec>> {
    let suite = normalize_suite_name(Some(suite))?;
    let selected: Vec<&'static str> = match suite {
        "scenario" => {
            if scenarios.is_empty() {
                return Err(anyhow!(
                    "suite 'scenario' requires a non-empty 'scenarios' list"
                ));
            }
            let mut out = Vec::new();
            let mut seen = HashSet::new();
            for raw in scenarios {
                let norm = normalize_scenario_name(raw)
                    .ok_or_else(|| anyhow!("unknown eval scenario '{raw}'"))?;
                if seen.insert(norm) {
                    out.push(norm);
                }
            }
            out
        }
        "quick" => match modality {
            "asr" => vec!["asr"],
            "tts" => vec!["tts"],
            "image" => vec!["image_gen"],
            "video" => vec!["video_gen"],
            "music" => vec!["music_gen"],
            "vlm" => vec!["arithmetic", "json", "coding", "tool_calls", "image_url"],
            _ => {
                let mut list = vec!["arithmetic", "json", "coding", "tool_calls"];
                if supports_vision {
                    list.push("image_url");
                }
                list
            }
        },
        "standard" => match modality {
            "asr" => vec!["asr"],
            "tts" => vec!["tts"],
            "image" => vec!["image_gen"],
            "video" => vec!["video_gen"],
            "music" => vec!["music_gen"],
            _ => {
                let mut list = vec![
                    "arithmetic",
                    "json",
                    "reading",
                    "coding",
                    "translation",
                    "chinese",
                    "logic",
                    "long_context",
                    "throughput",
                    "tool_calls",
                ];
                if supports_vision || modality == "vlm" {
                    list.push("image_url");
                }
                if supports_video {
                    list.push("video_url");
                }
                list
            }
        },
        _ => unreachable!(),
    };

    selected
        .into_iter()
        .map(|name| build_case_spec(name, default_max_tokens))
        .collect()
}

pub fn compute_prompt_hash(suite: &str, cases: &[EvalCaseSpec]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(EVAL_SUITE_VERSION.as_bytes());
    hasher.update(b"\0");
    hasher.update(suite.as_bytes());
    for case in cases {
        hasher.update(b"\n");
        hasher.update(case.name.as_bytes());
        hasher.update(b":");
        hasher.update(case.prompt.as_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// Strictly verify that the model returned by the upstream server matches the requested model.
/// NEVER allow silent fallback (e.g. returning base model for abliterated or returning a different model).
pub fn verify_model_match(requested: &str, returned: Option<&str>) -> Result<()> {
    let req = requested.trim();
    let Some(ret_raw) = returned.map(str::trim).filter(|s| !s.is_empty()) else {
        return Err(anyhow!(
            "upstream response missing 'model' field; cannot verify requested model '{req}'"
        ));
    };
    if ret_raw == req {
        return Ok(());
    }
    if let Some(stripped) = req.strip_prefix("colab/")
        && ret_raw == stripped
    {
        return Ok(());
    }
    Err(anyhow!(
        "model mismatch: requested '{req}', upstream returned '{ret_raw}' (silent fallback rejected)"
    ))
}

/// Strip leading `<think>...</think>` blocks if a backend leaked reasoning into content.
fn strip_think_tags(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            break;
        }
    }
    s.trim().to_string()
}

/// Extract Python source code from a model reply (unwrapping markdown code fences if present).
pub fn extract_python_code(raw: &str) -> String {
    let cleaned = strip_think_tags(raw);
    if let Some(fence_start) = cleaned.find("```") {
        let after_ticks = &cleaned[fence_start + 3..];
        let body_start = after_ticks.find('\n').map(|i| i + 1).unwrap_or(0);
        let body = &after_ticks[body_start..];
        if let Some(fence_end) = body.find("```") {
            return body[..fence_end].trim().to_string();
        }
        return body.trim().to_string();
    }
    cleaned
}

/// Execute real Python unit tests against an extracted `merge_ranges(intervals)` implementation.
/// Explicitly tests the closed-interval boundary trap `[[1,2],[3,4]] -> [[1,2],[3,4]]`
/// (catches buggy `start <= merged[-1][1] + 1`), touching `[1,3],[3,5] -> [[1,5]]`,
/// unsorted overlaps, nested intervals, empty list, and input immutability.
pub async fn run_python_merge_ranges_unit_tests(raw_reply: &str) -> Result<String> {
    let code = extract_python_code(raw_reply);
    if !code.contains("def merge_ranges") {
        return Err(anyhow!(
            "coding output does not define `def merge_ranges(...)`"
        ));
    }

    let harness = r#"
import copy, json, sys

user_code = sys.stdin.read()
ns = {}
try:
    exec(compile(user_code, "<eval_merge_ranges>", "exec"), ns, ns)
except Exception as exc:
    print(f"COMPILE_OR_EXEC_ERROR: {type(exc).__name__}: {exc}")
    sys.exit(2)

fn = ns.get("merge_ranges")
if not callable(fn):
    print("MISSING_FUNCTION: merge_ranges is not defined or callable")
    sys.exit(2)

cases = [
    ("disjoint_adjacent_integers", [[1, 2], [3, 4]], [[1, 2], [3, 4]]),
    ("touching_endpoints", [[1, 3], [3, 5]], [[1, 5]]),
    ("overlapping_unsorted", [[5, 8], [1, 4], [2, 6]], [[1, 8]]),
    ("nested_interval", [[1, 10], [2, 5]], [[1, 10]]),
    ("empty_input", [], []),
    ("single_point_interval", [[4, 4]], [[4, 4]]),
    ("negative_disjoint_adjacent", [[-5, -3], [-2, 0]], [[-5, -3], [-2, 0]]),
    ("negative_touching_and_overlap", [[-1, 2], [-5, -1], [4, 6], [5, 7]], [[-5, 2], [4, 7]]),
]

for name, inp, expected in cases:
    snap = copy.deepcopy(inp)
    try:
        got = fn(inp)
    except Exception as exc:
        print(f"CASE_EXCEPTION[{name}]: {type(exc).__name__}: {exc}")
        sys.exit(3)
    if inp != snap:
        print(f"INPUT_MUTATED[{name}]: original={snap!r} mutated_to={inp!r}")
        sys.exit(4)
    if got != expected:
        print(f"CASE_MISMATCH[{name}]: input={snap!r} expected={expected!r} got={got!r}")
        sys.exit(5)

print("ALL_8_BOUNDARY_TESTS_PASSED")
"#;

    let mut child = Command::new("python3")
        .args(["-I", "-c", harness])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("failed to spawn python3 for coding boundary unit test")?;

    if let Some(mut stdin) = child.stdin.take() {
        use tokio::io::AsyncWriteExt;
        stdin.write_all(code.as_bytes()).await?;
        stdin.shutdown().await?;
    }

    let output = tokio::time::timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .map_err(|_| anyhow!("python3 coding unit test timed out after 10s"))??;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

    if output.status.success() && stdout.contains("ALL_8_BOUNDARY_TESTS_PASSED") {
        Ok("8/8 merge_ranges boundary tests passed".to_string())
    } else {
        let detail = if !stdout.is_empty() {
            stdout
        } else if !stderr.is_empty() {
            stderr
        } else {
            format!("python3 exited with status {}", output.status)
        };
        Err(anyhow!("coding boundary unit test failed: {detail}"))
    }
}

/// Validate a non-coding text/tool/vision case response strictly.
/// Never passes on bare HTTP 200.
pub fn validate_case_response(
    case_name: &str,
    content: &str,
    tool_calls: &[ToolCallEntry],
) -> Result<String> {
    let text = strip_think_tags(content);
    match case_name {
        "arithmetic" => {
            if text.is_empty() {
                return Err(anyhow!("empty arithmetic answer"));
            }
            // Extract integer tokens; require exact 324 as the final/only integer.
            let nums: Vec<&str> = text
                .split(|c: char| !c.is_ascii_digit() && c != '-')
                .filter(|s| !s.is_empty() && *s != "-")
                .collect();
            if nums.len() == 1 && nums[0] == "324" {
                Ok("exact 324".to_string())
            } else if nums.last().copied() == Some("324") && text.chars().count() <= 32 {
                Ok("verified 324".to_string())
            } else {
                Err(anyhow!(
                    "expected exact integer 324, got '{}'",
                    truncate_preview(&text, 120)
                ))
            }
        }
        "json" => {
            if text.contains("```") {
                return Err(anyhow!(
                    "json case returned markdown fence instead of raw JSON"
                ));
            }
            let parsed: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| anyhow!("invalid JSON output: {e}"))?;
            let obj = parsed
                .as_object()
                .ok_or_else(|| anyhow!("JSON root must be an object"))?;
            let city = obj
                .get("city")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("JSON field 'city' must be a string"))?;
            let rooms = obj
                .get("rooms")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("JSON field 'rooms' must be an integer"))?;
            let date = obj
                .get("date")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("JSON field 'date' must be a string"))?;
            if city != "武汉" {
                return Err(anyhow!("JSON city mismatch: expected '武汉', got '{city}'"));
            }
            if rooms != 3 {
                return Err(anyhow!("JSON rooms mismatch: expected 3, got {rooms}"));
            }
            if date != "2027-01-04" {
                return Err(anyhow!(
                    "JSON date mismatch: expected '2027-01-04', got '{date}'"
                ));
            }
            Ok("strict JSON schema verified (武汉, 3, 2027-01-04)".to_string())
        }
        "reading" => {
            let has_yi = text.contains("乙组") || text.contains('乙');
            let has_jia = text.contains("甲组") || text.contains('甲');
            let has_90 = text.contains("90%") || text.contains("90.0%");
            let has_80 = text.contains("80%") || text.contains("80.0%");
            if has_yi && has_jia && has_90 && has_80 {
                Ok("verified 乙组 90% vs 甲组 80%".to_string())
            } else {
                Err(anyhow!(
                    "reading answer missing required conclusions (乙组 90%, 甲组 80%): '{}'",
                    truncate_preview(&text, 160)
                ))
            }
        }
        "translation" => {
            let zh_chars = text
                .chars()
                .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
                .count();
            if zh_chars < 12 {
                return Err(anyhow!(
                    "translation output too short or not Chinese ({zh_chars} CJK chars)"
                ));
            }
            let has_fallback_concept = text.contains("回退")
                || text.contains("降级")
                || text.contains("切换")
                || text.contains("替代")
                || text.contains("使用");
            let has_synthetic =
                text.contains("合成") || text.contains("模拟") || text.contains("虚构");
            let has_clinical = text.contains("临床");
            if has_fallback_concept && has_synthetic && has_clinical {
                Ok("verified clinical Chinese translation".to_string())
            } else {
                Err(anyhow!(
                    "translation missing key domain terms (临床/合成/回退): '{}'",
                    truncate_preview(&text, 160)
                ))
            }
        }
        "chinese" => {
            let zh_chars = text
                .chars()
                .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
                .count();
            let total_chars = text.chars().count();
            if zh_chars < 20 {
                return Err(anyhow!("chinese answer too short ({zh_chars} CJK chars)"));
            }
            if total_chars > 240 {
                return Err(anyhow!(
                    "chinese answer significantly exceeded 100-char limit ({total_chars} chars)"
                ));
            }
            if !text.contains("200") {
                return Err(anyhow!("chinese answer did not reference HTTP 200"));
            }
            Ok(format!(
                "verified concise Chinese explanation ({total_chars} chars)"
            ))
        }
        "logic" => {
            // Collect all 4-letter A/B/C/D orderings mentioned in the response.
            let mut found = BTreeSet::new();
            let upper = text.to_ascii_uppercase();
            // Tokenize by delimiters that separate orderings (newlines, commas, spaces, semicolons, etc.)
            // Also normalize internal separators like A-C-B-D or A->C->B->D.
            for line in upper.split(['\n', ',', '，', '、', ';', '；', '/', '|']) {
                let letters: String = line
                    .chars()
                    .filter(|c| matches!(c, 'A' | 'B' | 'C' | 'D'))
                    .collect();
                if letters.len() == 4 {
                    found.insert(letters);
                } else {
                    for word in line.split_whitespace() {
                        let wletters: String = word
                            .chars()
                            .filter(|c| matches!(c, 'A' | 'B' | 'C' | 'D'))
                            .collect();
                        if wletters.len() == 4 {
                            found.insert(wletters);
                        }
                    }
                }
            }
            let expected: BTreeSet<String> = ["ACBD", "CABD"]
                .into_iter()
                .map(ToString::to_string)
                .collect();
            if found == expected {
                Ok("verified exact orders ACBD & CABD".to_string())
            } else {
                Err(anyhow!(
                    "logic orders mismatch: expected {{ACBD, CABD}}, got {:?} from '{}'",
                    found,
                    truncate_preview(&text, 120)
                ))
            }
        }
        "long_context" => {
            if text.contains("需复核") && text.contains("731") {
                Ok("verified needle ID=ZX-492 -> 需复核, 731".to_string())
            } else {
                Err(anyhow!(
                    "long_context answer missing '需复核' and/or '731': '{}'",
                    truncate_preview(&text, 160)
                ))
            }
        }
        "throughput" => {
            let chars = text.chars().count();
            let upper = text.to_ascii_uppercase();
            let has_btree = text.contains("B树")
                || text.contains("B 树")
                || text.contains("B+树")
                || upper.contains("B-TREE");
            let has_hash = text.contains("哈希") || upper.contains("HASH");
            let has_fulltext =
                text.contains("全文") || upper.contains("FULL-TEXT") || upper.contains("FULLTEXT");
            if chars >= 180 && has_btree && has_hash && has_fulltext {
                Ok(format!(
                    "verified structured technical essay ({chars} chars)"
                ))
            } else {
                Err(anyhow!(
                    "throughput output incomplete (chars={chars}, btree={has_btree}, hash={has_hash}, fulltext={has_fulltext})"
                ))
            }
        }
        "tool_calls" => {
            let first = tool_calls
                .first()
                .ok_or_else(|| anyhow!("expected get_weather tool_call, got none"))?;
            if first.name != "get_weather" {
                return Err(anyhow!(
                    "expected tool_calls[0].function.name == 'get_weather', got '{}'",
                    first.name
                ));
            }
            let args: serde_json::Value = serde_json::from_str(&first.arguments).map_err(|e| {
                anyhow!(
                    "tool_calls[0].function.arguments is not valid JSON ('{}'): {e}",
                    truncate_preview(&first.arguments, 120)
                )
            })?;
            let city = args
                .get("city")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("tool_calls arguments missing string 'city' field"))?;
            let city_low = city.to_ascii_lowercase();
            if city.contains("武汉") || city_low.contains("wuhan") {
                Ok(format!("verified tool_call get_weather(city='{city}')"))
            } else {
                Err(anyhow!(
                    "tool_calls city mismatch: expected 武汉/Wuhan, got '{city}'"
                ))
            }
        }
        "image_url" => {
            let low = text.to_ascii_lowercase();
            let has_red = text.contains('红') || low.contains("red");
            let has_blue = text.contains('蓝') || low.contains("blue");
            if has_red && has_blue {
                Ok("verified synthetic red/blue split image recognition".to_string())
            } else {
                Err(anyhow!(
                    "image_url response did not identify both red and blue: '{}'",
                    truncate_preview(&text, 160)
                ))
            }
        }
        "video_url" => {
            let low = text.to_ascii_lowercase();
            let has_red = text.contains('红') || low.contains("red");
            let has_blue = text.contains('蓝') || low.contains("blue");
            if has_red && has_blue {
                Ok("verified synthetic red->blue video recognition".to_string())
            } else {
                Err(anyhow!(
                    "video_url response did not identify both red and blue: '{}'",
                    truncate_preview(&text, 160)
                ))
            }
        }
        other => Err(anyhow!("no text validator for scenario '{other}'")),
    }
}

pub fn truncate_preview(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let head: String = trimmed.chars().take(max_chars).collect();
        format!("{head}…")
    }
}

/// Generate a valid synthetic RGB PNG in memory (left half solid red, right half solid blue)
/// with zero user files and zero extra crate dependencies.
pub fn generate_synthetic_red_blue_png(width: u32, height: u32) -> Vec<u8> {
    let w = width.max(2);
    let h = height.max(2);
    let half = w / 2;

    // Build raw filtered scanlines: filter byte 0x00 + RGB pixels per row
    let row_len = 1 + (w as usize) * 3;
    let mut row = Vec::with_capacity(row_len);
    row.push(0u8); // filter type None
    for x in 0..w {
        if x < half {
            row.extend_from_slice(&[255, 0, 0]); // Red
        } else {
            row.extend_from_slice(&[0, 0, 255]); // Blue
        }
    }
    let mut raw = Vec::with_capacity(row_len * (h as usize));
    for _ in 0..h {
        raw.extend_from_slice(&row);
    }

    // Wrap raw scanlines in a valid RFC 1950 zlib stream using RFC 1951 stored (uncompressed) blocks.
    let zlib_data = zlib_store_compress(&raw);

    let mut out = Vec::with_capacity(zlib_data.len() + 64);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: Truecolor RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib_data);
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn push_png_chunk(dst: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
    dst.extend_from_slice(&(body.len() as u32).to_be_bytes());
    dst.extend_from_slice(tag);
    dst.extend_from_slice(body);
    let crc = crc32_ieee_two(tag, body);
    dst.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee_two(a: &[u8], b: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in a.iter().chain(b.iter()) {
        crc ^= byte as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn zlib_store_compress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + (data.len() / 65535 + 1) * 5 + 6);
    // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (FCHECK makes (0x7801 % 31) == 0)
    out.push(0x78);
    out.push(0x01);

    if data.is_empty() {
        out.push(0x01); // BFINAL=1, BTYPE=00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        let chunks: Vec<&[u8]> = data.chunks(65535).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let is_last = idx + 1 == chunks.len();
            out.push(if is_last { 0x01 } else { 0x00 });
            let len = chunk.len() as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }

    // Adler-32 checksum (big-endian)
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

/// Generate a valid synthetic 16-bit mono PCM WAV sine wave in memory (zero user files).
pub fn generate_synthetic_sine_wav(duration_secs: f32, sample_rate: u32, freq_hz: f32) -> Vec<u8> {
    let sr = sample_rate.max(8000);
    let num_samples = ((duration_secs.max(0.1)) * sr as f32).round() as u32;
    let data_size = num_samples * 2;
    let riff_size = 36 + data_size;
    let mut buf = Vec::with_capacity(44 + data_size as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes()); // byte_rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block_align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());
    for i in 0..num_samples {
        let t = i as f32 / sr as f32;
        let sample = ((2.0 * std::f32::consts::PI * freq_hz * t).sin() * 10000.0) as i16;
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    buf
}

#[derive(Debug, Clone, PartialEq)]
pub struct WavMetadata {
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
    pub duration_secs: f64,
    pub non_silent: bool,
}

/// Strictly validate a WAV buffer: valid RIFF/WAVE header, valid fmt+data chunks,
/// duration >= `min_duration_secs`, and non-silent audio payload.
pub fn validate_wav_bytes(bytes: &[u8], min_duration_secs: f64) -> Result<WavMetadata> {
    if bytes.len() < 44 {
        return Err(anyhow!("WAV output too small ({} bytes)", bytes.len()));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(anyhow!(
            "audio output does not have a valid RIFF/WAVE header"
        ));
    }

    let mut pos = 12usize;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut byte_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut found_fmt = false;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_size).min(bytes.len());
        if chunk_id == b"fmt " && body_end - body_start >= 16 {
            channels =
                u16::from_le_bytes(bytes[body_start + 2..body_start + 4].try_into().unwrap());
            sample_rate =
                u32::from_le_bytes(bytes[body_start + 4..body_start + 8].try_into().unwrap());
            byte_rate =
                u32::from_le_bytes(bytes[body_start + 8..body_start + 12].try_into().unwrap());
            bits_per_sample =
                u16::from_le_bytes(bytes[body_start + 14..body_start + 16].try_into().unwrap());
            found_fmt = true;
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
        }
        // Chunks are 2-byte aligned in RIFF.
        pos = body_start.saturating_add(chunk_size + (chunk_size & 1));
    }

    if !found_fmt || byte_rate == 0 || sample_rate == 0 || channels == 0 {
        return Err(anyhow!("WAV missing valid fmt chunk"));
    }
    let data = data_slice.ok_or_else(|| anyhow!("WAV missing data chunk"))?;
    let duration_secs = data.len() as f64 / byte_rate as f64;
    if duration_secs < min_duration_secs {
        return Err(anyhow!(
            "WAV duration {:.3}s is shorter than required {:.3}s",
            duration_secs,
            min_duration_secs
        ));
    }
    let non_silent = data.iter().any(|&b| b != 0);
    if !non_silent {
        return Err(anyhow!(
            "WAV audio payload is completely silent (all zeros)"
        ));
    }
    Ok(WavMetadata {
        channels,
        sample_rate,
        bits_per_sample,
        duration_secs,
        non_silent,
    })
}

/// Validate a generated image file header (PNG, JPEG, or WebP) and non-trivial payload.
pub fn validate_image_bytes(bytes: &[u8]) -> Result<String> {
    if bytes.len() < 32 {
        return Err(anyhow!("image output too small ({} bytes)", bytes.len()));
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) && bytes.len() >= 24 {
        let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
        let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
        if w == 0 || h == 0 {
            return Err(anyhow!("PNG header reports invalid 0 dimension ({w}x{h})"));
        }
        return Ok(format!("PNG {w}x{h} ({} bytes)", bytes.len()));
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok(format!("JPEG ({} bytes)", bytes.len()));
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Ok(format!("WebP ({} bytes)", bytes.len()));
    }
    Err(anyhow!(
        "unrecognized image format header ({} bytes)",
        bytes.len()
    ))
}

/// Validate a generated video file header (MP4/MOV `ftyp` box or WebM/MKV EBML).
pub fn validate_video_bytes(bytes: &[u8]) -> Result<String> {
    if bytes.len() < 64 {
        return Err(anyhow!("video output too small ({} bytes)", bytes.len()));
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return Ok(format!("MP4/MOV ({} bytes)", bytes.len()));
    }
    if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return Ok(format!("WebM/MKV ({} bytes)", bytes.len()));
    }
    Err(anyhow!(
        "unrecognized video container header ({} bytes)",
        bytes.len()
    ))
}

/// Generate a synthetic 2-second red->blue MP4 using `ffmpeg`.
/// Returns `Ok(None)` honestly when `ffmpeg` is not installed on PATH.
pub async fn generate_synthetic_video_mp4() -> Result<Option<Vec<u8>>> {
    let tmp = std::env::temp_dir().join(format!("mira-eval-vid-{}.mp4", Uuid::new_v4()));
    let cmd = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x64:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:d=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(&tmp)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await;

    let output = match cmd {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(anyhow!("failed to launch ffmpeg: {err}")),
    };

    if !output.status.success() {
        let _ = fs::remove_file(&tmp);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!("ffmpeg failed to generate synthetic MP4: {stderr}"));
    }

    let bytes = fs::read(&tmp).context("failed to read generated synthetic MP4")?;
    let _ = fs::remove_file(&tmp);
    validate_video_bytes(&bytes)?;
    Ok(Some(bytes))
}

pub fn median_u64(values: &[u64]) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        Some(sorted[mid])
    } else {
        Some((sorted[mid - 1] + sorted[mid]) / 2)
    }
}

pub fn median_f64(values: &[f64]) -> Option<f64> {
    median_f64_dp(values, 2)
}

pub fn median_f64_dp(values: &[f64], decimals: u32) -> Option<f64> {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    let raw = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    };
    let factor = 10f64.powi(decimals as i32);
    Some((raw * factor).round() / factor)
}

/// Recompute aggregated run metrics & final pass/fail status from `run.cases`.
pub fn finalize_eval_run(
    run: &mut EvalRun,
    total_duration_ms: u64,
    cancelled: bool,
    fatal_error: Option<String>,
) {
    let mut ttfts = Vec::new();
    let mut first_visibles = Vec::new();
    let mut prefills = Vec::new();
    let mut decodes = Vec::new();
    let mut total_reasoning = 0u64;
    let mut total_content = 0u64;
    let mut passed_cases = 0usize;
    let mut total_cases = 0usize;
    let mut skipped_cases = 0usize;
    let mut failed_names = Vec::new();

    for c in &run.cases {
        if c.skipped {
            skipped_cases += 1;
            continue;
        }
        total_cases += 1;
        if c.passed {
            passed_cases += 1;
        } else {
            failed_names.push(c.name.clone());
        }
        if let Some(v) = c.ttft_ms {
            ttfts.push(v);
        }
        if let Some(v) = c.first_visible_ms {
            first_visibles.push(v);
        }
        if let Some(v) = c.prefill_tok_per_sec {
            prefills.push(v);
        }
        if let Some(v) = c.decode_tok_per_sec {
            decodes.push(v);
        }
        total_reasoning += c.reasoning_tokens.unwrap_or(0);
        total_content += c.content_tokens.unwrap_or(0);
        if run.actual_model_returned.is_none()
            && let Some(ref actual) = c.actual_model_returned
        {
            run.actual_model_returned = Some(actual.clone());
        }
    }

    run.total_duration_ms = total_duration_ms;
    run.median_ttft_ms = median_u64(&ttfts);
    run.median_first_visible_ms = median_u64(&first_visibles);
    run.prefill_tok_per_sec = median_f64(&prefills);
    run.median_decode_tok_per_sec = median_f64(&decodes);
    run.total_reasoning_tokens = total_reasoning;
    run.total_content_tokens = total_content;
    run.passed_cases = passed_cases;
    run.total_cases = total_cases;
    run.skipped_cases = skipped_cases;
    run.finished_at = Some(Utc::now().to_rfc3339());

    if cancelled {
        run.status = "cancelled".to_string();
        run.error = fatal_error.or_else(|| Some("cancelled by user".to_string()));
    } else if let Some(err) = fatal_error {
        run.status = "failed".to_string();
        run.error = Some(err);
    } else if total_cases == 0 {
        run.status = "failed".to_string();
        run.error = Some("no eval cases executed (all skipped or empty)".to_string());
    } else if passed_cases == total_cases {
        run.status = "succeeded".to_string();
        run.error = None;
    } else {
        run.status = "failed".to_string();
        run.error = Some(format!(
            "{}/{} cases failed: {}",
            total_cases - passed_cases,
            total_cases,
            failed_names.join(", ")
        ));
    }
}

/// Compare two or more persisted evaluation runs side by side, explicitly warning on
/// mismatched node/backend/suite/params or contended GPU samples.
pub fn compare_eval_runs(runs: &[EvalRun]) -> EvalCompareReport {
    let mut warnings = Vec::new();
    let mut nodes = BTreeSet::new();
    let mut backends = BTreeSet::new();
    let mut suites = BTreeSet::new();
    let mut prompt_hashes = BTreeSet::new();
    let mut param_sigs = BTreeSet::new();
    let mut any_contended = false;

    for r in runs {
        nodes.insert(r.node.clone());
        backends.insert(
            r.backend_version
                .clone()
                .unwrap_or_else(|| "unknown".to_string()),
        );
        suites.insert(r.suite.clone());
        prompt_hashes.insert(r.prompt_hash.clone());
        param_sigs.insert(format!(
            "temp={:.2},max_tokens={},reasoning={}",
            r.params.temperature,
            r.params.max_tokens,
            r.params.reasoning_effort.as_deref().unwrap_or("default")
        ));
        if r.contended {
            any_contended = true;
            warnings.push(format!(
                "run '{}' ({}) was contended (concurrent workload detected on GPU/node)",
                r.id, r.model_id
            ));
        }
    }

    if nodes.len() > 1 {
        let list: Vec<&str> = nodes.iter().map(String::as_str).collect();
        warnings.push(format!(
            "node mismatch across runs: [{}]; cross-node throughput is not directly comparable",
            list.join(", ")
        ));
    }
    if backends.len() > 1 {
        let list: Vec<&str> = backends.iter().map(String::as_str).collect();
        warnings.push(format!(
            "backend_version mismatch across runs: [{}]",
            list.join(", ")
        ));
    }
    if suites.len() > 1 || prompt_hashes.len() > 1 {
        let list: Vec<&str> = suites.iter().map(String::as_str).collect();
        warnings.push(format!(
            "suite/prompt_hash mismatch across runs (suites: [{}])",
            list.join(", ")
        ));
    }
    if param_sigs.len() > 1 {
        warnings.push(format!(
            "sampling parameter mismatch across runs: [{}]",
            param_sigs.into_iter().collect::<Vec<_>>().join(" vs ")
        ));
    }

    let comparable = nodes.len() <= 1
        && backends.len() <= 1
        && suites.len() <= 1
        && prompt_hashes.len() <= 1
        && !any_contended
        && warnings.is_empty();

    let rows: Vec<EvalCompareRow> = runs
        .iter()
        .map(|r| {
            let pass_rate_pct = if r.total_cases > 0 {
                ((r.passed_cases as f64 / r.total_cases as f64) * 1000.0).round() / 10.0
            } else {
                0.0
            };
            EvalCompareRow {
                run_id: r.id.clone(),
                model_id: r.model_id.clone(),
                actual_model_returned: r.actual_model_returned.clone(),
                node: r.node.clone(),
                suite: r.suite.clone(),
                status: r.status.clone(),
                passed_cases: r.passed_cases,
                total_cases: r.total_cases,
                skipped_cases: r.skipped_cases,
                pass_rate_pct,
                cold_load_ms: r.cold_load_ms,
                median_ttft_ms: r.median_ttft_ms,
                median_first_visible_ms: r.median_first_visible_ms,
                prefill_tok_per_sec: r.prefill_tok_per_sec,
                median_decode_tok_per_sec: r.median_decode_tok_per_sec,
                total_duration_ms: r.total_duration_ms,
                total_reasoning_tokens: r.total_reasoning_tokens,
                total_content_tokens: r.total_content_tokens,
                peak_memory_mb: r.peak_memory_mb,
                draft_acceptance_rate: r.draft_acceptance_rate,
                contended: r.contended,
                backend_version: r.backend_version.clone(),
                params: r.params.clone(),
                finished_at: r.finished_at.clone(),
            }
        })
        .collect();

    // Preserve natural case order across runs
    let mut ordered_case_names = Vec::new();
    let mut seen_cases = HashSet::new();
    for r in runs {
        for c in &r.cases {
            if seen_cases.insert(c.name.clone()) {
                ordered_case_names.push(c.name.clone());
            }
        }
    }

    let case_matrix: Vec<EvalCompareCaseRow> = ordered_case_names
        .into_iter()
        .map(|case_name| {
            let results = runs
                .iter()
                .filter_map(|r| {
                    r.cases
                        .iter()
                        .find(|c| c.name == case_name)
                        .map(|c| EvalCompareCaseCell {
                            run_id: r.id.clone(),
                            model_id: r.model_id.clone(),
                            passed: c.passed,
                            skipped: c.skipped,
                            duration_ms: c.duration_ms,
                            ttft_ms: c.ttft_ms,
                            decode_tok_per_sec: c.decode_tok_per_sec,
                            reasoning_tokens: c.reasoning_tokens,
                            content_tokens: c.content_tokens,
                            error: c.error.clone(),
                        })
                })
                .collect();
            EvalCompareCaseRow { case_name, results }
        })
        .collect();

    EvalCompareReport {
        ok: true,
        mode: "comparison".to_string(),
        compared_at: Utc::now().to_rfc3339(),
        run_count: runs.len(),
        comparable,
        warnings,
        runs: rows,
        case_matrix,
    }
}

// --- Persistence under <data_dir>/evals/<run_id>.json ---

pub fn evals_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("evals")
}

pub fn validate_safe_run_id(id: &str) -> Result<()> {
    let trimmed = id.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(anyhow!("invalid eval run id length"));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(anyhow!(
            "invalid eval run id '{trimmed}': only ASCII alphanumeric, '-' and '_' allowed"
        ));
    }
    Ok(())
}

/// Atomically persist an `EvalRun` under `<data_dir>/evals/<run_id>.json`
/// and cap history to the latest `MAX_PERSISTED_EVAL_RUNS` (200) runs.
pub fn save_eval_run(data_dir: &Path, run: &EvalRun) -> Result<PathBuf> {
    validate_safe_run_id(&run.id)?;
    let dir = evals_dir(data_dir);
    fs::create_dir_all(&dir)
        .with_context(|| format!("failed to create evals dir {}", dir.display()))?;

    let final_path = dir.join(format!("{}.json", run.id));
    let tmp_path = dir.join(format!(".tmp-{}-{}.json", run.id, Uuid::new_v4().simple()));
    let json = serde_json::to_vec_pretty(run).context("failed to serialize EvalRun")?;
    {
        let mut f = fs::File::create(&tmp_path)
            .with_context(|| format!("failed to create temp eval file {}", tmp_path.display()))?;
        f.write_all(&json)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, &final_path).with_context(|| {
        format!(
            "failed to atomically move {} -> {}",
            tmp_path.display(),
            final_path.display()
        )
    })?;

    prune_old_eval_runs(&dir, MAX_PERSISTED_EVAL_RUNS);
    Ok(final_path)
}

fn prune_old_eval_runs(dir: &Path, max_keep: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') || !name.ends_with(".json") {
            continue;
        }
        let sort_key = fs::read(&path)
            .ok()
            .and_then(|raw| serde_json::from_slice::<EvalRun>(&raw).ok())
            .map(|r| r.created_at)
            .unwrap_or_default();
        files.push((sort_key, path));
    }
    if files.len() <= max_keep {
        return;
    }
    // Sort newest-first, delete oldest tail beyond max_keep
    files.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, path) in files.into_iter().skip(max_keep) {
        let _ = fs::remove_file(path);
    }
}

pub fn load_eval_run(data_dir: &Path, run_id: &str) -> Result<Option<EvalRun>> {
    validate_safe_run_id(run_id)?;
    let path = evals_dir(data_dir).join(format!("{}.json", run_id.trim()));
    if !path.is_file() {
        return Ok(None);
    }
    let raw =
        fs::read(&path).with_context(|| format!("failed to read eval run {}", path.display()))?;
    let run: EvalRun = serde_json::from_slice(&raw)
        .with_context(|| format!("failed to parse eval run {}", path.display()))?;
    Ok(Some(run))
}

pub fn list_eval_runs(
    data_dir: &Path,
    model_id: Option<&str>,
    node: Option<&str>,
    limit: usize,
) -> Vec<EvalRun> {
    let dir = evals_dir(data_dir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let model_filter = model_id.map(str::trim).filter(|s| !s.is_empty());
    let node_filter = node.map(str::trim).filter(|s| !s.is_empty());
    let mut runs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') || !name.ends_with(".json") {
            continue;
        }
        let Ok(raw) = fs::read(&path) else {
            continue;
        };
        let Ok(run) = serde_json::from_slice::<EvalRun>(&raw) else {
            continue;
        };
        if let Some(m) = model_filter
            && !run.model_id.eq_ignore_ascii_case(m)
        {
            continue;
        }
        if let Some(n) = node_filter
            && !run.node.eq_ignore_ascii_case(n)
        {
            continue;
        }
        runs.push(run);
    }
    runs.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| b.id.cmp(&a.id))
    });
    runs.truncate(limit.clamp(1, MAX_PERSISTED_EVAL_RUNS));
    runs
}

/// Zero-hot-path-tax helper so `/api/catalog` or `/api/eval/runs` can attach `last_eval`
/// per `model_id` directly from `<data_dir>/evals/`.
pub fn latest_eval_by_model(data_dir: &Path) -> BTreeMap<String, EvalSummary> {
    latest_eval_by_model_filtered(data_dir, None)
}

pub fn latest_eval_by_model_filtered(
    data_dir: &Path,
    node: Option<&str>,
) -> BTreeMap<String, EvalSummary> {
    let runs = list_eval_runs(data_dir, None, node, MAX_PERSISTED_EVAL_RUNS);
    let mut out = BTreeMap::new();
    for run in &runs {
        // `runs` is already sorted newest-first; keep the newest completed (or newest overall) per model_id
        out.entry(run.model_id.clone())
            .or_insert_with(|| EvalSummary::from(run));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn coding_boundary_unit_test_catches_off_by_one_bug_and_passes_correct_impl() {
        // Buggy implementation: `start <= merged[-1][1] + 1` wrongly merges disjoint [1,2] and [3,4]!
        let buggy_code = r#"```python
from typing import List

def merge_ranges(intervals: List[List[int]]) -> List[List[int]]:
    if not intervals:
        return []
    ordered = sorted([list(x) for x in intervals], key=lambda p: (p[0], p[1]))
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```"#;
        let err = run_python_merge_ranges_unit_tests(buggy_code)
            .await
            .expect_err("buggy start <= end + 1 implementation MUST fail disjoint [1,2],[3,4]");
        let msg = err.to_string();
        assert!(
            msg.contains("disjoint_adjacent_integers"),
            "expected disjoint_adjacent_integers failure, got: {msg}"
        );

        // Mutating implementation MUST also fail immutability assertion!
        let mutating_code = r#"
def merge_ranges(intervals: list[list[int]]) -> list[list[int]]:
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
"#;
        let err_mut = run_python_merge_ranges_unit_tests(mutating_code)
            .await
            .expect_err("mutating input list MUST fail immutability check");
        assert!(
            err_mut.to_string().contains("INPUT_MUTATED"),
            "expected INPUT_MUTATED, got: {err_mut}"
        );

        // Correct non-mutating closed-interval implementation PASSES all 8 boundary tests!
        let good_code = r#"```python
from typing import List

def merge_ranges(intervals: List[List[int]]) -> List[List[int]]:
    if not intervals:
        return []
    ordered = sorted(([a, b] for a, b in intervals), key=lambda p: (p[0], p[1]))
    merged: List[List[int]] = [ordered[0]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```"#;
        let ok_msg = run_python_merge_ranges_unit_tests(good_code)
            .await
            .expect("correct closed-interval implementation must pass all boundary tests");
        assert!(ok_msg.contains("8/8"));
    }

    #[test]
    fn model_mismatch_and_silent_fallback_are_strictly_rejected() {
        assert!(
            verify_model_match(
                "incoai/Qwen4-35B-A3B-Splash",
                Some("incoai/Qwen4-35B-A3B-Splash")
            )
            .is_ok()
        );
        assert!(
            verify_model_match("colab/qwen3.8-27b-heretic", Some("qwen3.8-27b-heretic")).is_ok()
        );

        // Passing base model results for abliterated MUST fail!
        let err = verify_model_match(
            "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
            Some("meta-models/Muse-Glimmer-1.5-30B-GGUF"),
        )
        .expect_err("silent fallback to base model must fail");
        assert!(err.to_string().contains("model mismatch"));

        // Missing model field MUST fail!
        assert!(verify_model_match("incoai/Qwen4-35B-A3B-Splash", None).is_err());
        assert!(verify_model_match("incoai/Qwen4-35B-A3B-Splash", Some("")).is_err());
    }

    #[test]
    fn validators_enforce_real_semantic_and_schema_contracts() {
        assert!(validate_case_response("arithmetic", "324", &[]).is_ok());
        assert!(validate_case_response("arithmetic", "325", &[]).is_err());

        assert!(
            validate_case_response(
                "json",
                r#"{"city":"武汉","rooms":3,"date":"2027-01-04"}"#,
                &[]
            )
            .is_ok()
        );
        // Wrong type (rooms as string) must fail!
        assert!(
            validate_case_response(
                "json",
                r#"{"city":"武汉","rooms":"3","date":"2027-01-04"}"#,
                &[]
            )
            .is_err()
        );
        // Markdown fence must fail!
        assert!(
            validate_case_response(
                "json",
                "```json\n{\"city\":\"武汉\",\"rooms\":3,\"date\":\"2027-01-04\"}\n```",
                &[]
            )
            .is_err()
        );

        assert!(validate_case_response("logic", "ACBD\nCABD", &[]).is_ok());
        assert!(validate_case_response("logic", "ACBD", &[]).is_err());
        assert!(validate_case_response("logic", "ACBD CABD ABCD", &[]).is_err());

        assert!(validate_case_response("long_context", "状态：需复核，值：731", &[]).is_ok());
        assert!(validate_case_response("long_context", "状态：正常，值：731", &[]).is_err());

        let good_tool = vec![ToolCallEntry {
            name: "get_weather".to_string(),
            arguments: r#"{"city":"武汉"}"#.to_string(),
        }];
        assert!(validate_case_response("tool_calls", "", &good_tool).is_ok());
        let bad_tool = vec![ToolCallEntry {
            name: "get_weather".to_string(),
            arguments: r#"{"city":"北京"}"#.to_string(),
        }];
        assert!(validate_case_response("tool_calls", "", &bad_tool).is_err());
        assert!(validate_case_response("tool_calls", "武汉今天晴", &[]).is_err());

        assert!(validate_case_response("image_url", "左半边是红色，右半边是蓝色", &[]).is_ok());
        assert!(validate_case_response("image_url", "纯黑色图片", &[]).is_err());
    }

    #[test]
    fn synthetic_png_and_wav_generators_produce_valid_decodable_media() {
        let png = generate_synthetic_red_blue_png(64, 64);
        let img_info = validate_image_bytes(&png).expect("synthetic PNG must be valid");
        assert!(img_info.contains("64x64"));

        let wav = generate_synthetic_sine_wav(1.0, 16000, 440.0);
        let meta = validate_wav_bytes(&wav, 0.2).expect("synthetic WAV must be valid");
        assert_eq!(meta.channels, 1);
        assert_eq!(meta.sample_rate, 16000);
        assert!(meta.duration_secs >= 0.99 && meta.duration_secs <= 1.01);
        assert!(meta.non_silent);

        // Silent WAV must fail validation
        let mut silent = wav.clone();
        for b in &mut silent[44..] {
            *b = 0;
        }
        assert!(validate_wav_bytes(&silent, 0.2).is_err());
    }

    #[test]
    fn persistence_caps_history_and_compare_flags_mismatches_and_contention() {
        let dir = std::env::temp_dir().join(format!("mira-eval-persist-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        let make_run = |id: &str, model: &str, node: &str, contended: bool, decode: f64| EvalRun {
            id: id.to_string(),
            job_id: id.to_string(),
            created_at: Utc::now().to_rfc3339(),
            finished_at: Some(Utc::now().to_rfc3339()),
            status: "succeeded".to_string(),
            suite: "quick".to_string(),
            suite_version: EVAL_SUITE_VERSION.to_string(),
            prompt_hash: "abc123".to_string(),
            node: node.to_string(),
            model_id: model.to_string(),
            actual_model_returned: Some(model.to_string()),
            modality: "llm".to_string(),
            backend_version: Some("splash 1.9.1".to_string()),
            params: EvalParams::default(),
            cold_load_ms: Some(1200),
            median_ttft_ms: Some(45),
            median_first_visible_ms: Some(90),
            prefill_tok_per_sec: Some(2400.0),
            median_decode_tok_per_sec: Some(decode),
            total_duration_ms: 4200,
            total_reasoning_tokens: 120,
            total_content_tokens: 240,
            peak_memory_mb: Some(19600.0),
            draft_acceptance_rate: Some(0.245),
            contended,
            passed_cases: 4,
            total_cases: 4,
            skipped_cases: 0,
            cases: vec![EvalCaseResult {
                name: "arithmetic".to_string(),
                modality: "llm".to_string(),
                passed: true,
                skipped: false,
                duration_ms: 300,
                ttft_ms: Some(45),
                decode_tok_per_sec: Some(decode),
                ..Default::default()
            }],
            error: None,
        };

        let r1 = make_run("eval-001", "model-a", "mac_local", false, 350.0);
        let r2 = make_run("eval-002", "model-b", "wsl_cuda", true, 150.0);
        save_eval_run(&dir, &r1).unwrap();
        save_eval_run(&dir, &r2).unwrap();

        assert!(load_eval_run(&dir, "../escape").is_err());
        let loaded = load_eval_run(&dir, "eval-001").unwrap().unwrap();
        assert_eq!(loaded.model_id, "model-a");

        let latest = latest_eval_by_model(&dir);
        assert_eq!(latest.len(), 2);
        assert_eq!(latest["model-a"].median_decode_tok_per_sec, Some(350.0));

        let report = compare_eval_runs(&[r1, r2]);
        assert!(!report.comparable);
        assert!(report.warnings.iter().any(|w| w.contains("node mismatch")));
        assert!(report.warnings.iter().any(|w| w.contains("contended")));
        assert_eq!(report.case_matrix.len(), 1);
        assert_eq!(report.case_matrix[0].results.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }
}
