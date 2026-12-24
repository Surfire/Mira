use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{LlmConfig, expand_tilde};
use crate::gguf::{
    self, GgufRole, GgufScan, MmprojCandidateCheck, detect_gguf_family, expected_projector_type,
    gguf_target_stem, mmproj_precision_priority, parse_split_gguf_name,
    weight_file_incomplete_reason,
};

fn is_python_venv(dir: &Path) -> bool {
    dir.join("pyvenv.cfg").is_file()
        || dir.join("bin").join("python").exists()
        || dir.join("bin").join("python3").exists()
}

fn should_skip_root_dir(name: &str, path: &Path) -> bool {
    name.starts_with('.') || name == "huggingface" || is_python_venv(path)
}

fn default_model_format() -> String {
    "mlx".to_string()
}

fn default_vision_status() -> String {
    "ready".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_id: String,
    pub port: u16,
    pub service: String,
    pub family: String,
    /// MLX checkpoint directory or GGUF target file path (first shard for split GGUF)
    /// passed directly to `splash serve --model-dir`.
    pub model_dir: String,
    pub draft_dir: Option<String>,
    pub max_memory: String,
    pub extra_args: Vec<String>,
    pub weight_key: String,
    /// Model format: `"mlx"` or `"gguf"`.
    #[serde(default = "default_model_format")]
    pub format: String,
    /// Quantization tag (e.g. `"INT4-Q4_K"`, `"Q6_K"`, `"4bit"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    /// Optional validated GGUF vision projector (`--mmproj`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    /// True when `mmproj_path` is auto-shared (or explicitly overridden) from another directory.
    #[serde(default)]
    pub mmproj_shared: bool,
    #[serde(default)]
    pub supports_vision: bool,
    #[serde(default)]
    pub supports_video: bool,
    /// Vision availability: `"ready"`, `"shared_mmproj"`, `"missing_mmproj"`, `"mmproj_incomplete"`,
    /// `"incompatible_mmproj"`, `"text_only"`, or `"unsupported"`.
    #[serde(default = "default_vision_status")]
    pub vision_status: String,
    /// Draft checkpoint precision/kind when present (e.g. `"BF16"`, `"INT4"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_kind: Option<String>,
    /// Exact byte size of target weight file(s) (plus attached mmproj for GGUF).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_size_bytes: Option<u64>,
    /// Shard count when the model is a split GGUF (`None` for single-file GGUF or MLX).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_count: Option<u16>,
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            port: 0,
            service: String::new(),
            family: String::new(),
            model_dir: String::new(),
            draft_dir: None,
            max_memory: String::new(),
            extra_args: Vec::new(),
            weight_key: String::new(),
            format: default_model_format(),
            quantization: None,
            mmproj_path: None,
            mmproj_shared: false,
            supports_vision: false,
            supports_video: false,
            vision_status: default_vision_status(),
            draft_kind: None,
            file_size_bytes: None,
            shard_count: None,
        }
    }
}

impl ModelSpec {
    /// Official `reasoning_effort` tiers supported by this model family.
    pub fn supported_reasoning_efforts(&self) -> &'static [&'static str] {
        family_supported_reasoning_efforts(&self.family)
    }

    /// Default `reasoning_effort` injected by Mira when a caller omits it.
    /// Qwen families default to `"none"` for fast direct answers; Muse Glimmer 1.5
    /// defaults to `"low"` (its lowest official reasoning tier) instead of forcing `"none"`.
    pub fn default_reasoning_effort(&self) -> &'static str {
        family_default_reasoning_effort(&self.family)
    }

    pub fn draft_status(&self) -> &'static str {
        if self.draft_dir.is_some() {
            "ready"
        } else {
            "missing"
        }
    }
}

pub fn family_supported_reasoning_efforts(family: &str) -> &'static [&'static str] {
    match family {
        "Muse-Glimmer-1.5-30B" => &["low", "medium", "high", "xhigh"],
        _ => &["none", "low", "medium", "high"],
    }
}

pub fn family_default_reasoning_effort(family: &str) -> &'static str {
    match family {
        "Muse-Glimmer-1.5-30B" => "low",
        _ => "none",
    }
}

pub fn family_supports_vision(family: &str) -> bool {
    !matches!(family, "Flint")
}

pub fn family_supports_video(family: &str) -> bool {
    matches!(family, "Muse-Glimmer-1.5-30B")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedModel {
    pub path: String,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct DiscoveryOptions {
    /// Enable cross-directory same-family shared `mmproj` discovery (default: `true`).
    pub shared_mmproj: bool,
    /// Explicit per-model `mmproj` overrides (`model_id -> mmproj_path` or `"none"`).
    pub mmproj_overrides: BTreeMap<String, String>,
    /// Additional authorized local model roots to scan alongside `models_root`.
    pub managed_roots: Vec<PathBuf>,
}

impl Default for DiscoveryOptions {
    fn default() -> Self {
        Self {
            shared_mmproj: true,
            mmproj_overrides: BTreeMap::new(),
            managed_roots: Vec::new(),
        }
    }
}

impl DiscoveryOptions {
    pub fn from_llm_config(cfg: &LlmConfig) -> Self {
        Self {
            shared_mmproj: cfg.shared_mmproj.unwrap_or(true),
            mmproj_overrides: cfg.mmproj_overrides.clone(),
            managed_roots: cfg
                .managed_roots
                .iter()
                .map(|r| r.trim())
                .filter(|r| !r.is_empty())
                .map(expand_tilde)
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct DiscoveryResult {
    pub specs: BTreeMap<String, ModelSpec>,
    pub ordered_ids: Vec<String>,
    pub skipped: Vec<SkippedModel>,
}

struct FamilySpec {
    draft_repo_dirs: &'static [&'static str],
    max_memory: &'static str,
    extra_args: &'static [&'static str],
}

fn known_by_basename(basename: &str) -> Option<(&'static str, u16, &'static str)> {
    match basename {
        "Qwen4-35B-A3B-4bit" => Some(("incoai/Qwen4-35B-A3B-Splash", 8007, "qwen4")),
        "Qwen3.8-27B-4bit" => Some(("incoai/Qwen3.8-27B-Splash", 8001, "qwen38")),
        "Qwen3.6-35B-A3B-4bit" => Some(("incoai/Qwen3.6-35B-A3B-Splash", 8004, "qwen36")),
        _ => None,
    }
}

fn family_spec(family: &str) -> Option<FamilySpec> {
    match family {
        "Qwen4-35B-A3B" => Some(FamilySpec {
            draft_repo_dirs: &[
                "models--incoai--Qwen4-35B-A3B-DFlash2",
                "models--RadixArk--Qwen4-35B-A3B-Dflash2",
            ],
            max_memory: "52G",
            extra_args: &["--ple-memory", "off", "--weights", "auto"],
        }),
        "Qwen3.8-Flash-Next" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Qwen3.8-Flash-Next-DFlash2"],
            max_memory: "52G",
            extra_args: &["--ple-memory", "off", "--weights", "auto"],
        }),
        "Qwen3.8-27B" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Qwen3.8-27B-DFlash2"],
            max_memory: "44G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Qwen3.6-35B-A3B" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Qwen3.6-35B-A3B-DFlash2"],
            max_memory: "44G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Qwen3.5-122B-A10B" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Ornith-1.5-122B-DFlash2"],
            max_memory: "96G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Flint" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Flint-DFlash2"],
            max_memory: "44G",
            extra_args: &[],
        }),
        "Inkling-2-Mini" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Inkling-2-Mini-DFlash2"],
            max_memory: "44G",
            extra_args: &[],
        }),
        "Muse-Glimmer-1.5-30B" => Some(FamilySpec {
            draft_repo_dirs: &[
                "models--meta-models--Muse-Glimmer-1.5-30B-assistant",
                "models--meta-models--Muse-Glimmer-1.5-30B-INT4-assistant",
            ],
            max_memory: "44G",
            // Keep Glimmer free of Qwen4-only PLE / NVFP4 flags; Splash defaults stay clean.
            extra_args: &[],
        }),
        _ => None,
    }
}

pub fn detect_family(config: &serde_json::Value) -> Option<&'static str> {
    if is_draft_config(config) {
        return None;
    }
    let tc = config
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(config);
    let mtype = tc
        .get("model_type")
        .or_else(|| config.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .replace('-', "_");
    let hidden = tc.get("hidden_size").and_then(|v| v.as_u64());
    let layers = tc.get("num_hidden_layers").and_then(|v| v.as_u64());

    match mtype.as_str() {
        "qwen4_moe" | "qwen4_moe_text" if hidden == Some(2048) && layers == Some(40) => {
            Some("Qwen4-35B-A3B")
        }
        "qwen4_exp" | "qwen4_exp_text" => Some("Qwen3.8-Flash-Next"),
        "qwen3_5" | "qwen3_5_text" if hidden == Some(5120) && layers == Some(64) => {
            Some("Qwen3.8-27B")
        }
        "qwen3_5_moe" | "qwen3_5_moe_text" if hidden == Some(2048) && layers == Some(40) => {
            Some("Qwen3.6-35B-A3B")
        }
        "qwen3_5_moe" | "qwen3_5_moe_text" if hidden == Some(3072) && layers == Some(48) => {
            Some("Qwen3.5-122B-A10B")
        }
        "flint" => Some("Flint"),
        "inkling2_loop" | "inkling2" => Some("Inkling-2-Mini"),
        "muse_glimmer" | "muse_glimmer_text" if hidden == Some(6656) && layers == Some(52) => {
            Some("Muse-Glimmer-1.5-30B")
        }
        _ => None,
    }
}

pub(crate) fn is_draft_config(config: &serde_json::Value) -> bool {
    if config.get("dflash_config").is_some() {
        return true;
    }
    config
        .get("architectures")
        .and_then(|a| a.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .any(|s| s.to_ascii_lowercase().contains("dflash"))
        })
}

fn infer_draft_kind(dir: &Path, cfg: Option<&serde_json::Value>) -> String {
    if let Some(cfg) = cfg {
        if cfg.get("quantization_config").is_some() || cfg.get("quantization").is_some() {
            return "INT4".to_string();
        }
        if let Some(dtype) = cfg
            .get("dtype")
            .or_else(|| cfg.get("torch_dtype"))
            .and_then(|v| v.as_str())
        {
            let lower = dtype.to_ascii_lowercase();
            if lower.contains("bfloat16") || lower == "bf16" {
                return "BF16".to_string();
            }
            if lower.contains("float16") || lower == "fp16" || lower == "f16" {
                return "FP16".to_string();
            }
        }
    }
    let name_lower = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name_lower.contains("int4") || name_lower.contains("4bit") || name_lower.contains("q4") {
        "INT4".to_string()
    } else {
        "BF16".to_string()
    }
}

fn detect_local_draft_family(dir: &Path, cfg: &serde_json::Value) -> Option<&'static str> {
    if !is_draft_config(cfg) {
        return None;
    }
    let hidden = cfg.get("hidden_size").and_then(|v| v.as_u64());
    let target_layers = cfg.get("num_target_layers").and_then(|v| v.as_u64());
    if hidden == Some(6656) && target_layers == Some(52) {
        return Some("Muse-Glimmer-1.5-30B");
    }
    let dir_name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if dir_name.contains("muse-glimmer-1.5-30b") || dir_name.contains("muse_glimmer_1_5_30b") {
        return Some("Muse-Glimmer-1.5-30B");
    }
    if dir_name.contains("qwen4-35b-a3b") {
        return Some("Qwen4-35B-A3B");
    }
    if dir_name.contains("qwen3.8-flash-next") {
        return Some("Qwen3.8-Flash-Next");
    }
    if dir_name.contains("qwen3.8-27b") {
        return Some("Qwen3.8-27B");
    }
    if dir_name.contains("qwen3.6-35b-a3b") {
        return Some("Qwen3.6-35B-A3B");
    }
    if dir_name.contains("ornith-1.5-122b") || dir_name.contains("qwen3.5-122b") {
        return Some("Qwen3.5-122B-A10B");
    }
    if dir_name.contains("flint") {
        return Some("Flint");
    }
    if dir_name.contains("inkling-2-mini") {
        return Some("Inkling-2-Mini");
    }
    None
}

fn dir_mtime(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn is_valid_draft_dir(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    let safetensors: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
        .collect();
    if safetensors.is_empty() {
        return false;
    }
    safetensors
        .iter()
        .all(|p| weight_file_incomplete_reason(p).is_none())
}

fn find_draft_snapshot(hf_cache: &Path, repo_dir_name: &str) -> Option<(String, String)> {
    let snaps = hf_cache.join(repo_dir_name).join("snapshots");
    if !snaps.is_dir() {
        return None;
    }
    let mut candidates: Vec<PathBuf> = fs::read_dir(&snaps)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    candidates.sort_by_key(|b| std::cmp::Reverse(dir_mtime(b)));

    for snap in candidates {
        if is_valid_draft_dir(&snap) {
            let cfg = fs::read_to_string(snap.join("config.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
            let kind = infer_draft_kind(&snap, cfg.as_ref());
            return Some((snap.to_string_lossy().into_owned(), kind));
        }
    }
    None
}

fn find_draft_in_caches(
    hf_caches: &[&Path],
    local_drafts: &HashMap<String, (u8, String, String)>,
    selection_drafts: &HashMap<String, String>,
    family: &str,
    repo_dir_names: &[&str],
) -> (Option<String>, Option<String>) {
    for repo_dir_name in repo_dir_names {
        for cache in hf_caches {
            if let Some((found, kind)) = find_draft_snapshot(cache, repo_dir_name) {
                return (Some(found), Some(kind));
            }
        }
    }
    if let Some((_, path, kind)) = local_drafts.get(family) {
        return (Some(path.clone()), Some(kind.clone()));
    }
    if let Some(sel) = selection_drafts.get(family) {
        let p = Path::new(sel);
        let cfg = fs::read_to_string(p.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
        let kind = infer_draft_kind(p, cfg.as_ref());
        return (Some(sel.clone()), Some(kind));
    }
    (None, None)
}

fn first_valid_safetensors_weight(model_dir: &Path) -> Result<Option<(String, u64)>, String> {
    let Ok(entries) = fs::read_dir(model_dir) else {
        return Ok(None);
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Ok(None);
    }

    let mut total_bytes: u64 = 0;
    let mut first_real: Option<String> = None;
    for p in &paths {
        if let Some(reason) = weight_file_incomplete_reason(p) {
            return Err(reason);
        }
        if let Ok(meta) = fs::metadata(p)
            && meta.is_file()
            && meta.len() > 0
        {
            total_bytes = total_bytes.saturating_add(meta.len());
            if first_real.is_none() {
                let real = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
                first_real = Some(real.to_string_lossy().into_owned());
            }
        }
    }
    Ok(first_real.map(|k| (k, total_bytes)))
}

fn first_valid_weight(model_dir: &Path) -> Option<String> {
    if model_dir.is_file() {
        let real = fs::canonicalize(model_dir).unwrap_or_else(|_| model_dir.to_path_buf());
        return Some(real.to_string_lossy().into_owned());
    }
    let entries = fs::read_dir(model_dir).ok()?;
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();

    for ext in ["safetensors", "gguf"] {
        for p in &paths {
            if p.extension().and_then(|e| e.to_str()) != Some(ext) {
                continue;
            }
            if let Ok(meta) = fs::metadata(p)
                && meta.is_file()
                && meta.len() > 0
            {
                let real = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
                return Some(real.to_string_lossy().into_owned());
            }
        }
    }
    None
}

pub(crate) fn has_standard_tokenizer(model_dir: &Path) -> bool {
    if !model_dir.join("tokenizer.json").is_file() {
        return false;
    }
    let cfg_path = model_dir.join("tokenizer_config.json");
    if !cfg_path.is_file() {
        return false;
    }
    let Ok(raw) = fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    !val.as_object()
        .map(|obj| obj.contains_key("auto_map"))
        .unwrap_or(false)
}

pub(crate) fn infer_mlx_quantization(cfg: &serde_json::Value, basename: &str) -> Option<String> {
    if let Some(bits) = cfg
        .get("quantization")
        .or_else(|| cfg.get("quantization_config"))
        .and_then(|q| q.get("bits"))
        .and_then(|b| b.as_u64())
    {
        return Some(format!("{bits}bit"));
    }
    let lower = basename.to_ascii_lowercase();
    for tag in ["4bit", "6bit", "8bit", "bf16", "fp16", "oq4e", "mxfp4"] {
        if lower.contains(tag) {
            return Some(tag.to_string());
        }
    }
    None
}

fn sha256_prefix_u32(key: &str) -> (u32, String) {
    let digest = Sha256::digest(key.as_bytes());
    let num = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
    let hex = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    (num, hex)
}

fn deterministic_port(key: &str, used: &HashSet<u16>) -> Option<u16> {
    let (digest, _) = sha256_prefix_u32(key);
    let base = 8010u16 + (digest % 85) as u16;
    for offset in 0..85u16 {
        let port = 8010 + ((base - 8010 + offset) % 85);
        if !used.contains(&port) {
            return Some(port);
        }
    }
    None
}

fn is_valid_splash_id_segment(s: &str, max_len: usize) -> bool {
    if s.is_empty()
        || s.len() > max_len
        || s.contains("--")
        || s.contains("..")
        || s.ends_with(".git")
    {
        return false;
    }
    let bytes = s.as_bytes();
    let edge_ok = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    edge_ok(bytes[0])
        && edge_ok(bytes[bytes.len() - 1])
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn sanitize_splash_segment(raw: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    let mut prev_dash = false;
    let mut prev_dot = false;
    for ch in raw.chars() {
        let c = if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            ch
        } else {
            '-'
        };
        if c == '-' && prev_dash {
            continue;
        }
        if c == '.' && prev_dot {
            continue;
        }
        prev_dash = c == '-';
        prev_dot = c == '.';
        out.push(c);
        if out.len() >= max_len {
            break;
        }
    }
    let trimmed = out
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .to_string();
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed
    }
}

/// Construct a stable, collision-free, Splash-compatible `OWNER/REPO[:VARIANT]` ID for a GGUF target.
pub(crate) fn build_gguf_model_id(
    owner: Option<&str>,
    repo_dir: &str,
    target_stem: &str,
) -> String {
    let repo_prefix = repo_dir
        .strip_suffix("-GGUF")
        .or_else(|| repo_dir.strip_suffix("-gguf"))
        .or_else(|| repo_dir.strip_suffix("_GGUF"))
        .or_else(|| repo_dir.strip_suffix("_gguf"))
        .unwrap_or(repo_dir);

    let stripped_variant = if target_stem.len() > repo_prefix.len() + 1
        && target_stem[..repo_prefix.len()].eq_ignore_ascii_case(repo_prefix)
        && matches!(
            target_stem.as_bytes()[repo_prefix.len()],
            b'-' | b'.' | b'_'
        ) {
        Some(&target_stem[repo_prefix.len() + 1..])
    } else {
        None
    };

    if let Some(own) = owner
        && is_valid_splash_id_segment(own, 96)
        && is_valid_splash_id_segment(repo_dir, 96)
    {
        if let Some(var) = stripped_variant {
            let safe_var = sanitize_splash_segment(var, 64);
            if !safe_var.is_empty() && safe_var.as_bytes()[0].is_ascii_alphanumeric() {
                return format!("{own}/{repo_dir}:{safe_var}");
            }
        }
        let fallback_var = sanitize_splash_segment(target_stem, 64);
        if !fallback_var.is_empty() && fallback_var.as_bytes()[0].is_ascii_alphanumeric() {
            return format!("{own}/{repo_dir}:{fallback_var}");
        }
        return format!("{own}/{repo_dir}");
    }

    let safe_stem = sanitize_splash_segment(target_stem, 96);
    format!("local/{safe_stem}")
}

#[derive(Debug, Clone)]
struct CandidateDir {
    owner: Option<String>,
    basename: String,
    path: PathBuf,
}

fn scan_model_root(root: &Path, raw_candidates: &mut Vec<CandidateDir>) {
    if root.is_file() {
        if root
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            && let Some(parent) = root.parent()
            && let Some(repo_name) = parent.file_name().and_then(|n| n.to_str())
        {
            let owner = parent
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .map(ToString::to_string);
            raw_candidates.push(CandidateDir {
                owner,
                basename: repo_name.to_string(),
                path: parent.to_path_buf(),
            });
        }
        return;
    }
    if !root.is_dir() {
        return;
    }
    // Support managed_roots pointing directly at a single model directory (config.json or *.gguf).
    let root_has_top_gguf = fs::read_dir(root)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .any(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        });
    if (root.join("config.json").is_file() || root_has_top_gguf)
        && let Some(name) = root.file_name().and_then(|n| n.to_str())
    {
        let owner = root
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(ToString::to_string);
        raw_candidates.push(CandidateDir {
            owner,
            basename: name.to_string(),
            path: root.to_path_buf(),
        });
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut owners: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    owners.sort();
    for owner_dir in owners {
        if !owner_dir.is_dir() {
            continue;
        }
        let Some(name) = owner_dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if should_skip_root_dir(name, &owner_dir) {
            continue;
        }
        let has_top_gguf = fs::read_dir(&owner_dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .any(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf"));
        if owner_dir.join("config.json").is_file() || has_top_gguf {
            raw_candidates.push(CandidateDir {
                owner: None,
                basename: name.to_string(),
                path: owner_dir,
            });
            continue;
        }
        if let Ok(sub_entries) = fs::read_dir(&owner_dir) {
            let mut children: Vec<PathBuf> = sub_entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .collect();
            children.sort();
            for model_dir in children {
                if !model_dir.is_dir() || is_python_venv(&model_dir) {
                    continue;
                }
                let Some(mname) = model_dir.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !mname.starts_with('.') {
                    raw_candidates.push(CandidateDir {
                        owner: Some(name.to_string()),
                        basename: mname.to_string(),
                        path: model_dir,
                    });
                }
            }
        }
    }
}

fn scan_hf_cache(hf_cache: &Path, raw_candidates: &mut Vec<CandidateDir>) {
    if !hf_cache.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(hf_cache) else {
        return;
    };
    let mut repos: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    repos.sort();
    for repo_dir in repos {
        if !repo_dir.is_dir() {
            continue;
        }
        let Some(name) = repo_dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("models--")
            || name.contains("DFlash")
            || name.contains("Dflash")
            || name.ends_with("-assistant")
        {
            continue;
        }
        let snaps = repo_dir.join("snapshots");
        if !snaps.is_dir() {
            continue;
        }
        if let Ok(snap_entries) = fs::read_dir(&snaps) {
            let mut snap_dirs: Vec<PathBuf> = snap_entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            snap_dirs.sort_by_key(|b| std::cmp::Reverse(dir_mtime(b)));
            if let Some(latest) = snap_dirs.into_iter().next() {
                let parts: Vec<&str> = name.splitn(3, "--").collect();
                let (owner, basename) = if parts.len() == 3 {
                    (Some(parts[1].to_string()), parts[2].to_string())
                } else {
                    (None, name.to_string())
                };
                raw_candidates.push(CandidateDir {
                    owner,
                    basename,
                    path: latest,
                });
            }
        }
    }
}

fn scan_splash_native_dir(
    splash_dir: &Path,
    raw_candidates: &mut Vec<CandidateDir>,
    selection_drafts: &mut HashMap<String, String>,
) {
    if !splash_dir.is_dir() {
        return;
    }
    // 1. Direct owner/model subdirectories placed inside Splash's models directory.
    scan_model_root(splash_dir, raw_candidates);

    // 2. Splash 1.7+ `.selections/<hash>/model.json` entries pointing to prepared target & draft dirs.
    let selections = splash_dir.join(".selections");
    if !selections.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(&selections) else {
        return;
    };
    let mut sel_paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    sel_paths.sort();

    for sel_dir in sel_paths {
        let meta_path = sel_dir.join("model.json");
        if !meta_path.is_file() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&meta_path) else {
            continue;
        };
        let Ok(meta) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };

        if let Some(family) = meta.get("family").and_then(|v| v.as_str())
            && !selection_drafts.contains_key(family)
        {
            let draft_dir = meta
                .get("files")
                .and_then(|f| f.get("draft/config.json"))
                .and_then(|e| e.get("path"))
                .and_then(|p| p.as_str())
                .and_then(|p| Path::new(p).parent().map(Path::to_path_buf))
                .or_else(|| {
                    meta.get("sources")
                        .and_then(|s| s.get("draft"))
                        .and_then(|d| d.get("repo"))
                        .and_then(|r| r.as_str())
                        .map(PathBuf::from)
                });
            if let Some(dpath) = draft_dir
                && is_valid_draft_dir(&dpath)
            {
                selection_drafts.insert(family.to_string(), dpath.to_string_lossy().into_owned());
            }
        }

        let target_dir = meta
            .get("files")
            .and_then(|f| f.get("target/config.json"))
            .and_then(|e| e.get("path"))
            .and_then(|p| p.as_str())
            .and_then(|p| Path::new(p).parent().map(Path::to_path_buf))
            .or_else(|| {
                meta.get("sources")
                    .and_then(|s| s.get("target"))
                    .and_then(|t| t.get("repo"))
                    .and_then(|r| r.as_str())
                    .map(PathBuf::from)
                    .filter(|p| p.is_dir())
            });
        let Some(target_dir) = target_dir else {
            continue;
        };
        if !target_dir.is_dir() {
            continue;
        }

        let basename = meta
            .get("model")
            .and_then(|v| v.as_str())
            .and_then(|m| {
                let trimmed = m.trim_end_matches('/');
                let last = trimmed.rsplit('/').next()?;
                let base = last.split(':').next().unwrap_or(last).trim();
                (!base.is_empty()).then(|| base.to_string())
            })
            .or_else(|| {
                target_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(ToString::to_string)
            });
        if let Some(base) = basename {
            raw_candidates.push(CandidateDir {
                owner: None,
                basename: base,
                path: target_dir,
            });
        }
    }
}

struct MmprojMatch {
    path: Option<String>,
    size_bytes: u64,
    vision_status: String,
    shared: bool,
}

#[derive(Debug, Clone)]
struct SharedMmprojCandidate {
    priority: u8,
    path: String,
    size_bytes: u64,
}

fn is_same_parent_dir(a: &Path, b: &Path) -> bool {
    let (Some(pa), Some(pb)) = (a.parent(), b.parent()) else {
        return false;
    };
    let ca = fs::canonicalize(pa).unwrap_or_else(|_| pa.to_path_buf());
    let cb = fs::canonicalize(pb).unwrap_or_else(|_| pb.to_path_buf());
    ca == cb
}

fn collect_shared_mmprojs(
    scan: &mut GgufScan,
    raw_candidates: &[CandidateDir],
    all_model_roots: &[PathBuf],
) -> HashMap<String, SharedMmprojCandidate> {
    let mut dirs_to_scan: Vec<PathBuf> =
        Vec::with_capacity(raw_candidates.len() + all_model_roots.len());
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    for cand in raw_candidates {
        let canon = fs::canonicalize(&cand.path).unwrap_or_else(|_| cand.path.clone());
        if seen_dirs.insert(canon) {
            dirs_to_scan.push(cand.path.clone());
        }
    }
    for root in all_model_roots {
        if root.is_dir() {
            let canon = fs::canonicalize(root).unwrap_or_else(|_| root.clone());
            if seen_dirs.insert(canon) {
                dirs_to_scan.push(root.clone());
            }
        }
    }

    let mut per_type: HashMap<String, Vec<SharedMmprojCandidate>> = HashMap::new();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();

    for dir in dirs_to_scan {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut ggufs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        ggufs.sort();

        for path in ggufs {
            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen_files.insert(canon) {
                continue;
            }
            if weight_file_incomplete_reason(&path).is_some() {
                continue;
            }
            let Ok(hdr) = scan.header(&path) else {
                continue;
            };
            if hdr.role(fname) != GgufRole::VisionProjector {
                continue;
            }
            let Some(proj_type) = hdr.projector_type.filter(|s| !s.trim().is_empty()) else {
                continue;
            };
            let size_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            per_type
                .entry(proj_type)
                .or_default()
                .push(SharedMmprojCandidate {
                    priority: mmproj_precision_priority(fname),
                    path: path.to_string_lossy().into_owned(),
                    size_bytes,
                });
        }
    }

    let mut best: HashMap<String, SharedMmprojCandidate> = HashMap::new();
    for (proj_type, mut cands) in per_type {
        cands.sort_by(|a, b| {
            a.priority
                .cmp(&b.priority)
                .then_with(|| a.path.cmp(&b.path))
        });
        if let Some(first) = cands.into_iter().next() {
            best.insert(proj_type, first);
        }
    }
    best
}

pub(crate) fn find_compatible_mmproj_in_dir(
    dir_ggufs: &[PathBuf],
    family: &str,
) -> (Option<String>, u64, String) {
    let m = find_compatible_mmproj(&mut GgufScan::default(), dir_ggufs, family);
    (m.path, m.size_bytes, m.vision_status)
}

fn find_compatible_mmproj(scan: &mut GgufScan, dir_ggufs: &[PathBuf], family: &str) -> MmprojMatch {
    let Some(expected_proj) = expected_projector_type(family) else {
        return MmprojMatch {
            path: None,
            size_bytes: 0,
            vision_status: "unsupported".to_string(),
            shared: false,
        };
    };

    let mut saw_incomplete = false;
    let mut saw_incompatible = false;
    let mut compatible: Vec<(u8, String, u64)> = Vec::new();

    for path in dir_ggufs {
        match scan.validate_mmproj_candidate(path, expected_proj) {
            MmprojCandidateCheck::Compatible {
                size_bytes,
                priority,
                ..
            } => {
                compatible.push((priority, path.to_string_lossy().into_owned(), size_bytes));
            }
            MmprojCandidateCheck::Incomplete(_) => {
                saw_incomplete = true;
            }
            MmprojCandidateCheck::Incompatible { .. } => {
                saw_incompatible = true;
            }
            MmprojCandidateCheck::NotProjector => {}
        }
    }

    compatible.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if let Some((_, best_path, size)) = compatible.into_iter().next() {
        return MmprojMatch {
            path: Some(best_path),
            size_bytes: size,
            vision_status: "ready".to_string(),
            shared: false,
        };
    }
    if saw_incomplete {
        return MmprojMatch {
            path: None,
            size_bytes: 0,
            vision_status: "mmproj_incomplete".to_string(),
            shared: false,
        };
    }
    if saw_incompatible {
        return MmprojMatch {
            path: None,
            size_bytes: 0,
            vision_status: "incompatible_mmproj".to_string(),
            shared: false,
        };
    }
    MmprojMatch {
        path: None,
        size_bytes: 0,
        vision_status: "missing_mmproj".to_string(),
        shared: false,
    }
}

fn lookup_mmproj_override<'a>(
    overrides: &'a BTreeMap<String, String>,
    model_id: &str,
) -> Option<&'a str> {
    if let Some(v) = overrides.get(model_id) {
        return Some(v.as_str());
    }
    if let Some(short) = model_id.rsplit('/').next()
        && let Some(v) = overrides.get(short)
    {
        return Some(v.as_str());
    }
    None
}

fn resolve_gguf_mmproj(
    scan: &mut GgufScan,
    model_id: &str,
    primary_path: &Path,
    dir_ggufs: &[PathBuf],
    family: &str,
    shared_pool: &HashMap<String, SharedMmprojCandidate>,
    options: &DiscoveryOptions,
) -> MmprojMatch {
    let Some(expected_proj) = expected_projector_type(family) else {
        return MmprojMatch {
            path: None,
            size_bytes: 0,
            vision_status: "unsupported".to_string(),
            shared: false,
        };
    };

    // 1. Honor explicit per-model mmproj_overrides (`model_id -> mmproj_path` or `"none"`).
    if let Some(raw_override) = lookup_mmproj_override(&options.mmproj_overrides, model_id) {
        let trimmed = raw_override.trim();
        if trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("disabled")
        {
            return MmprojMatch {
                path: None,
                size_bytes: 0,
                vision_status: "text_only".to_string(),
                shared: false,
            };
        }
        let override_path = expand_tilde(trimmed);
        return match scan.validate_mmproj_candidate(&override_path, expected_proj) {
            MmprojCandidateCheck::Compatible { size_bytes, .. } => {
                let shared = !is_same_parent_dir(&override_path, primary_path);
                MmprojMatch {
                    path: Some(override_path.to_string_lossy().into_owned()),
                    size_bytes,
                    vision_status: if shared {
                        "shared_mmproj".to_string()
                    } else {
                        "ready".to_string()
                    },
                    shared,
                }
            }
            MmprojCandidateCheck::Incomplete(_) => MmprojMatch {
                path: None,
                size_bytes: 0,
                vision_status: "mmproj_incomplete".to_string(),
                shared: false,
            },
            MmprojCandidateCheck::Incompatible { .. } | MmprojCandidateCheck::NotProjector => {
                MmprojMatch {
                    path: None,
                    size_bytes: 0,
                    vision_status: "incompatible_mmproj".to_string(),
                    shared: false,
                }
            }
        };
    }

    // 2. Prefer compatible local mmproj in the model's own directory.
    let local = find_compatible_mmproj(scan, dir_ggufs, family);
    if local.path.is_some() {
        return local;
    }

    // 3. Auto-share a complete, verified same-family projector across scanned roots/caches unless disabled.
    if options.shared_mmproj
        && let Some(shared) = shared_pool.get(expected_proj)
    {
        return MmprojMatch {
            path: Some(shared.path.clone()),
            size_bytes: shared.size_bytes,
            vision_status: "shared_mmproj".to_string(),
            shared: true,
        };
    }

    local
}

/// Hermetic model discovery over explicit model roots, HuggingFace hub caches, and Splash native dirs.
pub fn discover_models_with_roots(
    model_roots: &[&Path],
    hf_caches: &[&Path],
    splash_models_dirs: &[&Path],
) -> DiscoveryResult {
    discover_models_with_roots_and_options(
        model_roots,
        hf_caches,
        splash_models_dirs,
        &DiscoveryOptions::default(),
    )
}

/// Hermetic model discovery with explicit `DiscoveryOptions` (shared mmproj toggle, overrides, managed roots).
pub fn discover_models_with_roots_and_options(
    model_roots: &[&Path],
    hf_caches: &[&Path],
    splash_models_dirs: &[&Path],
    options: &DiscoveryOptions,
) -> DiscoveryResult {
    let mut raw_candidates: Vec<CandidateDir> = Vec::new();
    let mut selection_drafts: HashMap<String, String> = HashMap::new();

    let mut all_model_roots: Vec<PathBuf> = model_roots.iter().map(|p| p.to_path_buf()).collect();
    for extra in &options.managed_roots {
        if !all_model_roots.iter().any(|p| p == extra) {
            all_model_roots.push(extra.clone());
        }
    }

    for root in &all_model_roots {
        scan_model_root(root, &mut raw_candidates);
    }
    for cache in hf_caches {
        scan_hf_cache(cache, &mut raw_candidates);
    }
    for splash_dir in splash_models_dirs {
        scan_splash_native_dir(splash_dir, &mut raw_candidates, &mut selection_drafts);
    }

    // Pass 1a: collect valid local DFlash2 draft directories under scanned candidate dirs
    // (prefer BF16 drafts over INT4 drafts by default, matching Splash 1.9.0/1.9.1 defaults).
    let mut local_drafts: HashMap<String, (u8, String, String)> = HashMap::new();
    for cand in &raw_candidates {
        let cfg_path = cand.path.join("config.json");
        if !cfg_path.is_file() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&cfg_path) else {
            continue;
        };
        let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(family) = detect_local_draft_family(&cand.path, &cfg) else {
            continue;
        };
        if !is_valid_draft_dir(&cand.path) {
            continue;
        }
        let kind = infer_draft_kind(&cand.path, Some(&cfg));
        let prio: u8 = if kind == "BF16" { 2 } else { 1 };
        let replace = local_drafts
            .get(family)
            .map(|(prev_prio, _, _)| prio > *prev_prio)
            .unwrap_or(true);
        if replace {
            local_drafts.insert(
                family.to_string(),
                (prio, cand.path.to_string_lossy().into_owned(), kind),
            );
        }
    }

    // Pass 1b: collect complete, verified GGUF vision projectors across all scanned roots/caches
    // indexed by exact `clip.vision.projector_type` (deterministic BF16 > F16 > Q8_0 > INT4 priority).
    let mut scan = GgufScan::default();
    let shared_mmproj_pool = if options.shared_mmproj {
        collect_shared_mmprojs(&mut scan, &raw_candidates, &all_model_roots)
    } else {
        HashMap::new()
    };

    let mut by_weight_key: HashMap<String, (u8, ModelSpec)> = HashMap::new();
    let mut skipped: Vec<SkippedModel> = Vec::new();
    let mut used_ports: HashSet<u16> = [8007, 8001, 8004].into_iter().collect();

    // Pass 2: discover MLX checkpoints and GGUF targets.
    for cand in raw_candidates {
        let model_dir = &cand.path;
        let basename = &cand.basename;
        let cfg_path = model_dir.join("config.json");

        // 2a. MLX / Safetensors checkpoint path (existing behavior, extended for Muse Glimmer + completeness)
        let mut handled_as_mlx = false;
        if cfg_path.is_file() {
            match first_valid_safetensors_weight(model_dir) {
                Err(reason) => {
                    // Check if this is actually a draft directory (incomplete drafts shouldn't appear as broken chat models).
                    let is_draft = fs::read_to_string(&cfg_path)
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .is_some_and(|v| is_draft_config(&v));
                    if !is_draft {
                        skipped.push(SkippedModel {
                            path: model_dir.to_string_lossy().into_owned(),
                            reason,
                        });
                    }
                    handled_as_mlx = true;
                }
                Ok(Some((weight_key, total_bytes))) => {
                    handled_as_mlx = true;
                    let cfg: serde_json::Value = match fs::read_to_string(&cfg_path)
                        .ok()
                        .and_then(|s| serde_json::from_str(&s).ok())
                    {
                        Some(v) => v,
                        None => {
                            skipped.push(SkippedModel {
                                path: model_dir.to_string_lossy().into_owned(),
                                reason: "invalid config.json".to_string(),
                            });
                            continue;
                        }
                    };
                    let Some(family) = detect_family(&cfg) else {
                        continue;
                    };
                    let Some(fspec) = family_spec(family) else {
                        continue;
                    };
                    if !has_standard_tokenizer(model_dir) {
                        skipped.push(SkippedModel {
                            path: model_dir.to_string_lossy().into_owned(),
                            reason: "missing standard tokenizer.json (or custom auto_map)"
                                .to_string(),
                        });
                        continue;
                    }
                    let (draft_dir, draft_kind) = find_draft_in_caches(
                        hf_caches,
                        &local_drafts,
                        &selection_drafts,
                        family,
                        fspec.draft_repo_dirs,
                    );

                    let dir_str = model_dir.to_string_lossy().into_owned();
                    let (model_id, port, service, priority) =
                        if let Some((id, port, svc)) = known_by_basename(basename) {
                            (id.to_string(), port, svc.to_string(), 2u8)
                        } else {
                            let Some(port) = deterministic_port(&dir_str, &used_ports) else {
                                skipped.push(SkippedModel {
                                    path: dir_str,
                                    reason: "no free dynamic port in 8010..8094".to_string(),
                                });
                                continue;
                            };
                            used_ports.insert(port);
                            let (_, short_hash) = sha256_prefix_u32(&dir_str);
                            (
                                format!("local/{basename}"),
                                port,
                                format!("dyn_{short_hash}"),
                                1u8,
                            )
                        };

                    let has_vision_cfg = cfg.get("vision_config").is_some();
                    let fam_vision = family_supports_vision(family);
                    let supports_vision = fam_vision
                        && (has_vision_cfg
                            || matches!(
                                family,
                                "Qwen4-35B-A3B"
                                    | "Qwen3.8-Flash-Next"
                                    | "Qwen3.8-27B"
                                    | "Qwen3.6-35B-A3B"
                                    | "Qwen3.5-122B-A10B"
                            ));
                    let supports_video = supports_vision && family_supports_video(family);
                    let vision_status = if !fam_vision {
                        "unsupported".to_string()
                    } else if supports_vision {
                        "ready".to_string()
                    } else {
                        "text_only".to_string()
                    };

                    let spec = ModelSpec {
                        model_id,
                        port,
                        service,
                        family: family.to_string(),
                        model_dir: dir_str,
                        draft_dir,
                        max_memory: fspec.max_memory.to_string(),
                        extra_args: fspec.extra_args.iter().map(|s| (*s).to_string()).collect(),
                        weight_key: weight_key.clone(),
                        format: "mlx".to_string(),
                        quantization: infer_mlx_quantization(&cfg, basename),
                        mmproj_path: None,
                        mmproj_shared: false,
                        supports_vision,
                        supports_video,
                        vision_status,
                        draft_kind,
                        file_size_bytes: Some(total_bytes),
                        shard_count: None,
                    };

                    let replace = by_weight_key
                        .get(&weight_key)
                        .map(|(prev_prio, _)| priority > *prev_prio)
                        .unwrap_or(true);
                    if replace {
                        by_weight_key.insert(weight_key, (priority, spec));
                    }
                }
                Ok(None) => {}
            }
        }

        if handled_as_mlx {
            continue;
        }

        // 2b. Native GGUF target discovery (single files and split shards; no fake config/tokenizer required)
        let Ok(dir_entries) = fs::read_dir(model_dir) else {
            continue;
        };
        let mut dir_ggufs: Vec<PathBuf> = dir_entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        dir_ggufs.sort();

        if dir_ggufs.is_empty() {
            if cfg_path.is_file() {
                skipped.push(SkippedModel {
                    path: model_dir.to_string_lossy().into_owned(),
                    reason: "no valid weights".to_string(),
                });
            }
            continue;
        }

        // Partition GGUF files into split groups and single files, excluding filename-obvious companions.
        // Key: (target_stem, is_split) -> Vec<(part_no, total_parts, PathBuf)>
        type GgufGroupMap = BTreeMap<(String, bool), Vec<(u32, u32, PathBuf)>>;
        let mut groups: GgufGroupMap = BTreeMap::new();
        for gpath in &dir_ggufs {
            let Some(fname) = gpath.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if gguf::is_projector_filename(fname)
                || gguf::is_draft_filename(fname)
                || gguf::is_other_companion_filename(fname)
            {
                continue;
            }
            if let Some((base, part, total)) = parse_split_gguf_name(fname) {
                groups
                    .entry((base, true))
                    .or_default()
                    .push((part, total, gpath.clone()));
            } else {
                let stem = gguf_target_stem(fname);
                groups
                    .entry((stem, false))
                    .or_default()
                    .push((1, 1, gpath.clone()));
            }
        }

        for ((target_stem, is_split), mut parts) in groups {
            parts.sort_by_key(|(p, _, _)| *p);
            let expected_total = parts[0].1;
            let primary_path = &parts[0].2;

            // Validate split completeness (exact 1..=N present and consistent totals).
            if is_split {
                let valid_parts = parts.len() == expected_total as usize
                    && parts.iter().enumerate().all(|(idx, (part, total, _))| {
                        *part == (idx as u32 + 1) && *total == expected_total
                    });
                if !valid_parts {
                    skipped.push(SkippedModel {
                        path: primary_path.to_string_lossy().into_owned(),
                        reason: format!(
                            "incomplete split GGUF (found {} of {} parts)",
                            parts.len(),
                            expected_total
                        ),
                    });
                    continue;
                }
            }

            // Validate every shard/file is completely downloaded (no sparse holes, no .aria2/.part markers).
            let mut incomplete_reason: Option<String> = None;
            let mut total_target_bytes: u64 = 0;
            for (_, _, p) in &parts {
                if let Some(reason) = weight_file_incomplete_reason(p) {
                    incomplete_reason = Some(reason);
                    break;
                }
                total_target_bytes = total_target_bytes
                    .saturating_add(fs::metadata(p).map(|m| m.len()).unwrap_or(0));
            }
            if let Some(reason) = incomplete_reason {
                skipped.push(SkippedModel {
                    path: primary_path.to_string_lossy().into_owned(),
                    reason,
                });
                continue;
            }

            let primary_fname = primary_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&target_stem);
            let header = match scan.header(primary_path) {
                Ok(h) => h,
                Err(err) => {
                    skipped.push(SkippedModel {
                        path: primary_path.to_string_lossy().into_owned(),
                        reason: format!("invalid GGUF header: {err}"),
                    });
                    continue;
                }
            };

            // Metadata-authoritative check: never register clip projectors or dflash drafts as chat models.
            if header.role(primary_fname) != GgufRole::TargetModel {
                continue;
            }

            // Validate GGUF split metadata if present on a single file (catches renamed single shard of a split).
            if !is_split
                && let Some(sc) = header.split_count
                && sc > 1
            {
                skipped.push(SkippedModel {
                    path: primary_path.to_string_lossy().into_owned(),
                    reason: format!("incomplete split GGUF (header declares {sc} parts)"),
                });
                continue;
            }

            let Some(family) = detect_gguf_family(&header) else {
                continue;
            };
            let Some(fspec) = family_spec(family) else {
                continue;
            };

            let model_id = build_gguf_model_id(cand.owner.as_deref(), basename, &target_stem);
            let mmproj = resolve_gguf_mmproj(
                &mut scan,
                &model_id,
                primary_path,
                &dir_ggufs,
                family,
                &shared_mmproj_pool,
                options,
            );
            let supports_vision = mmproj.path.is_some();
            let supports_video = supports_vision && family_supports_video(family);
            let (draft_dir, draft_kind) = find_draft_in_caches(
                hf_caches,
                &local_drafts,
                &selection_drafts,
                family,
                fspec.draft_repo_dirs,
            );

            let primary_str = primary_path.to_string_lossy().into_owned();
            let weight_key = fs::canonicalize(primary_path)
                .unwrap_or_else(|_| primary_path.clone())
                .to_string_lossy()
                .into_owned();

            let Some(port) = deterministic_port(&weight_key, &used_ports) else {
                skipped.push(SkippedModel {
                    path: primary_str,
                    reason: "no free dynamic port in 8010..8094".to_string(),
                });
                continue;
            };
            used_ports.insert(port);
            let (_, short_hash) = sha256_prefix_u32(&weight_key);

            let spec = ModelSpec {
                model_id,
                port,
                service: format!("dyn_{short_hash}"),
                family: family.to_string(),
                model_dir: primary_str,
                draft_dir,
                max_memory: fspec.max_memory.to_string(),
                extra_args: fspec.extra_args.iter().map(|s| (*s).to_string()).collect(),
                weight_key: weight_key.clone(),
                format: "gguf".to_string(),
                quantization: header.quantization_label(primary_fname),
                mmproj_path: mmproj.path,
                mmproj_shared: mmproj.shared,
                supports_vision,
                supports_video,
                vision_status: mmproj.vision_status,
                draft_kind,
                file_size_bytes: Some(total_target_bytes.saturating_add(mmproj.size_bytes)),
                shard_count: is_split.then_some(expected_total as u16),
            };

            let priority = 1u8;
            let replace = by_weight_key
                .get(&weight_key)
                .map(|(prev_prio, _)| priority > *prev_prio)
                .unwrap_or(true);
            if replace {
                by_weight_key.insert(weight_key, (priority, spec));
            }
        }
    }

    let mut ordered: Vec<ModelSpec> = by_weight_key.into_values().map(|(_, s)| s).collect();
    fn rank(s: &ModelSpec) -> (u8, &str) {
        if s.model_id == "incoai/Qwen4-35B-A3B-Splash" {
            (0, s.model_id.as_str())
        } else if s.family == "Qwen4-35B-A3B" {
            (1, s.model_id.as_str())
        } else {
            (2, s.model_id.as_str())
        }
    }
    ordered.sort_by(|a, b| rank(a).cmp(&rank(b)));

    let served_keys: HashSet<String> = ordered.iter().map(|s| s.weight_key.clone()).collect();
    let filtered_skipped: Vec<SkippedModel> = skipped
        .into_iter()
        .filter(|item| {
            first_valid_weight(Path::new(&item.path))
                .map(|k| !served_keys.contains(&k))
                .unwrap_or(true)
        })
        .collect();

    let ordered_ids: Vec<String> = ordered.iter().map(|s| s.model_id.clone()).collect();
    let specs: BTreeMap<String, ModelSpec> = ordered
        .into_iter()
        .map(|s| (s.model_id.clone(), s))
        .collect();

    DiscoveryResult {
        specs,
        ordered_ids,
        skipped: filtered_skipped,
    }
}

#[cfg(not(test))]
fn default_host_hf_cache(configured_hf_cache: &Path) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let default_cache = PathBuf::from(home).join(".cache/huggingface/hub");
    if !default_cache.is_dir() {
        return None;
    }
    let a =
        fs::canonicalize(configured_hf_cache).unwrap_or_else(|_| configured_hf_cache.to_path_buf());
    let b = fs::canonicalize(&default_cache).unwrap_or_else(|_| default_cache.clone());
    (a != b).then_some(default_cache)
}

#[cfg(not(test))]
fn default_host_splash_models_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join("Library/Application Support/Splash/models");
    dir.is_dir().then_some(dir)
}

/// Scan local `models_root` and `hf_cache` (plus standard host HF cache & Splash native models dir at runtime)
/// for valid Splash-runnable models. DFlash2 drafts are attached when available and optional when absent.
pub fn discover_models(models_root: &Path, hf_cache: &Path) -> DiscoveryResult {
    discover_models_with_options(models_root, hf_cache, &DiscoveryOptions::default())
}

/// Scan local `models_root` and `hf_cache` with explicit `DiscoveryOptions`
/// (shared same-family `mmproj`, per-model `mmproj_overrides`, and extra `managed_roots`).
pub fn discover_models_with_options(
    models_root: &Path,
    hf_cache: &Path,
    options: &DiscoveryOptions,
) -> DiscoveryResult {
    #[cfg(test)]
    {
        discover_models_with_roots_and_options(&[models_root], &[hf_cache], &[], options)
    }
    #[cfg(not(test))]
    {
        let extra_hf = default_host_hf_cache(hf_cache);
        let splash_dir = default_host_splash_models_dir();
        let mut hf_caches: Vec<&Path> = vec![hf_cache];
        if let Some(ref p) = extra_hf {
            hf_caches.push(p.as_path());
        }
        let mut splash_dirs: Vec<&Path> = Vec::new();
        if let Some(ref p) = splash_dir {
            splash_dirs.push(p.as_path());
        }
        discover_models_with_roots_and_options(&[models_root], &hf_caches, &splash_dirs, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::test_util::{TestGgufVal, write_test_gguf};

    #[test]
    fn discovers_valid_qwen4_and_skips_missing_tokenizer() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");

        // Valid Qwen4 model
        let m1 = models.join("mlx-community").join("Qwen4-35B-A3B-4bit");
        fs::create_dir_all(&m1).unwrap();
        fs::write(
            m1.join("config.json"),
            r#"{"text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40}}"#,
        )
        .unwrap();
        fs::write(m1.join("model.safetensors"), b"weights").unwrap();
        fs::write(m1.join("tokenizer.json"), "{}").unwrap();
        fs::write(m1.join("tokenizer_config.json"), "{}").unwrap();

        // Missing standard tokenizer (has auto_map)
        let m2 = models.join("custom").join("BadTok-Qwen4");
        fs::create_dir_all(&m2).unwrap();
        fs::write(
            m2.join("config.json"),
            r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40}"#,
        )
        .unwrap();
        fs::write(m2.join("model.safetensors"), b"weights2").unwrap();
        fs::write(m2.join("tokenizer.json"), "{}").unwrap();
        fs::write(m2.join("tokenizer_config.json"), r#"{"auto_map":{}}"#).unwrap();

        // Draft snapshot
        let draft = hf
            .join("models--RadixArk--Qwen4-35B-A3B-Dflash2")
            .join("snapshots")
            .join("snap1");
        fs::create_dir_all(&draft).unwrap();
        fs::write(draft.join("config.json"), "{}").unwrap();
        fs::write(draft.join("draft.safetensors"), b"draft").unwrap();

        let res = discover_models(&models, &hf);
        assert_eq!(res.ordered_ids, vec!["incoai/Qwen4-35B-A3B-Splash"]);
        assert_eq!(res.specs["incoai/Qwen4-35B-A3B-Splash"].port, 8007);
        assert_eq!(
            res.specs["incoai/Qwen4-35B-A3B-Splash"]
                .draft_dir
                .as_deref(),
            Some(draft.to_string_lossy().as_ref())
        );
        assert_eq!(res.skipped.len(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_models_without_local_draft_and_skips_python_venvs() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_nodraft_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let empty_hf = tmp.join("empty_hf");
        fs::create_dir_all(&empty_hf).unwrap();

        // Valid local custom Qwen3.8 model WITHOUT any DFlash2 draft snapshot
        let m1 = models.join("community").join("Custom-Qwen3.8-27B-4bit");
        fs::create_dir_all(&m1).unwrap();
        fs::write(
            m1.join("config.json"),
            r#"{"text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"num_hidden_layers":64}}"#,
        )
        .unwrap();
        fs::write(m1.join("model.safetensors"), b"weights").unwrap();
        fs::write(m1.join("tokenizer.json"), "{}").unwrap();
        fs::write(m1.join("tokenizer_config.json"), "{}").unwrap();

        // Python venv directory containing pyvenv.cfg must be skipped even if it has a nested fake model
        let venv = models.join("my-venv");
        let nested_in_venv = venv.join("FakeQwen4");
        fs::create_dir_all(&nested_in_venv).unwrap();
        fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin").unwrap();
        fs::write(
            nested_in_venv.join("config.json"),
            r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40}"#,
        )
        .unwrap();
        fs::write(nested_in_venv.join("model.safetensors"), b"fake").unwrap();
        fs::write(nested_in_venv.join("tokenizer.json"), "{}").unwrap();
        fs::write(nested_in_venv.join("tokenizer_config.json"), "{}").unwrap();

        let res = discover_models(&models, &empty_hf);
        assert_eq!(res.ordered_ids, vec!["local/Custom-Qwen3.8-27B-4bit"]);
        let spec = &res.specs["local/Custom-Qwen3.8-27B-4bit"];
        assert!(spec.draft_dir.is_none());
        assert!((8010..8095).contains(&spec.port));
        assert!(res.skipped.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_models_and_drafts_from_extra_hf_cache_and_splash_native_dir() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_extra_{}", uuid::Uuid::new_v4()));
        let empty_models = tmp.join("models");
        let primary_hf = tmp.join("primary_hf");
        let extra_hf = tmp.join("extra_hf");
        let splash_dir = tmp.join("splash_models");
        fs::create_dir_all(&empty_models).unwrap();
        fs::create_dir_all(&primary_hf).unwrap();

        // Model + draft stored only in the extra HF cache root
        let snap = extra_hf
            .join("models--mlx-community--Qwen3.6-35B-A3B-4bit")
            .join("snapshots")
            .join("abc123");
        fs::create_dir_all(&snap).unwrap();
        fs::write(
            snap.join("config.json"),
            r#"{"text_config":{"model_type":"qwen3_5_moe_text","hidden_size":2048,"num_hidden_layers":40}}"#,
        )
        .unwrap();
        fs::write(snap.join("model.safetensors"), b"qwen36-weights").unwrap();
        fs::write(snap.join("tokenizer.json"), "{}").unwrap();
        fs::write(snap.join("tokenizer_config.json"), "{}").unwrap();

        let draft = extra_hf
            .join("models--incoai--Qwen3.6-35B-A3B-DFlash2")
            .join("snapshots")
            .join("d1");
        fs::create_dir_all(&draft).unwrap();
        fs::write(draft.join("config.json"), "{}").unwrap();
        fs::write(draft.join("model.safetensors"), b"draft").unwrap();

        // Model referenced only via Splash `.selections/<hash>/model.json`
        let splash_target = tmp.join("external_store").join("Flint-4bit");
        fs::create_dir_all(&splash_target).unwrap();
        fs::write(
            splash_target.join("config.json"),
            r#"{"model_type":"flint"}"#,
        )
        .unwrap();
        fs::write(splash_target.join("model.safetensors"), b"flint-weights").unwrap();
        fs::write(splash_target.join("tokenizer.json"), "{}").unwrap();
        fs::write(splash_target.join("tokenizer_config.json"), "{}").unwrap();

        let sel = splash_dir.join(".selections").join("sel01");
        fs::create_dir_all(&sel).unwrap();
        let meta = serde_json::json!({
            "family": "Flint",
            "model": "org/Flint-4bit",
            "files": {
                "target/config.json": {
                    "path": splash_target.join("config.json").to_string_lossy()
                }
            }
        });
        fs::write(sel.join("model.json"), meta.to_string()).unwrap();

        let res = discover_models_with_roots(
            &[empty_models.as_path()],
            &[primary_hf.as_path(), extra_hf.as_path()],
            &[splash_dir.as_path()],
        );
        assert!(res.specs.contains_key("incoai/Qwen3.6-35B-A3B-Splash"));
        assert_eq!(
            res.specs["incoai/Qwen3.6-35B-A3B-Splash"]
                .draft_dir
                .as_deref(),
            Some(draft.to_string_lossy().as_ref())
        );
        assert!(res.specs.contains_key("local/Flint-4bit"));
        assert!(res.specs["local/Flint-4bit"].draft_dir.is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn qwen4_prefers_incoai_draft_over_radixark_across_caches_and_omits_forced_activations() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_qwen4_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let primary_hf = tmp.join("primary_hf");
        let extra_hf = tmp.join("extra_hf");

        let m = models.join("mlx-community").join("Qwen4-35B-A3B-4bit");
        fs::create_dir_all(&m).unwrap();
        fs::write(
            m.join("config.json"),
            r#"{"text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40}}"#,
        )
        .unwrap();
        fs::write(m.join("model.safetensors"), b"weights").unwrap();
        fs::write(m.join("tokenizer.json"), "{}").unwrap();
        fs::write(m.join("tokenizer_config.json"), "{}").unwrap();

        // Put legacy RadixArk draft in primary_hf and preferred Inco draft in extra_hf:
        // priority order MUST pick Inco draft across all HF caches before falling back to RadixArk.
        let radix_draft = primary_hf
            .join("models--RadixArk--Qwen4-35B-A3B-Dflash2")
            .join("snapshots")
            .join("old");
        fs::create_dir_all(&radix_draft).unwrap();
        fs::write(radix_draft.join("config.json"), "{}").unwrap();
        fs::write(radix_draft.join("model.safetensors"), b"radix").unwrap();

        let inco_draft = extra_hf
            .join("models--incoai--Qwen4-35B-A3B-DFlash2")
            .join("snapshots")
            .join("new");
        fs::create_dir_all(&inco_draft).unwrap();
        fs::write(inco_draft.join("config.json"), "{}").unwrap();
        fs::write(inco_draft.join("model.safetensors"), b"inco").unwrap();

        let res = discover_models_with_roots(
            &[models.as_path()],
            &[primary_hf.as_path(), extra_hf.as_path()],
            &[],
        );
        let spec = &res.specs["incoai/Qwen4-35B-A3B-Splash"];
        assert_eq!(
            spec.draft_dir.as_deref(),
            Some(inco_draft.to_string_lossy().as_ref())
        );
        assert!(
            !spec.extra_args.iter().any(|a| a == "--activations"),
            "Qwen4-35B-A3B should defer --activations default to Splash 1.8.2"
        );
        assert_eq!(
            spec.extra_args,
            vec!["--ple-memory", "off", "--weights", "auto"]
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_qwen38_flash_next_with_official_draft() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_flash_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");

        let m = models.join("org").join("Qwen3.8-Flash-Next-4bit");
        fs::create_dir_all(&m).unwrap();
        fs::write(
            m.join("config.json"),
            r#"{"text_config":{"model_type":"qwen4_exp_text","hidden_size":2048,"num_hidden_layers":48}}"#,
        )
        .unwrap();
        fs::write(m.join("model.safetensors"), b"flash-weights").unwrap();
        fs::write(m.join("tokenizer.json"), "{}").unwrap();
        fs::write(m.join("tokenizer_config.json"), "{}").unwrap();

        let draft = hf
            .join("models--incoai--Qwen3.8-Flash-Next-DFlash2")
            .join("snapshots")
            .join("d1");
        fs::create_dir_all(&draft).unwrap();
        fs::write(draft.join("config.json"), "{}").unwrap();
        fs::write(draft.join("model.safetensors"), b"draft").unwrap();

        let res = discover_models(&models, &hf);
        let spec = &res.specs["local/Qwen3.8-Flash-Next-4bit"];
        assert_eq!(spec.family, "Qwen3.8-Flash-Next");
        assert_eq!(spec.max_memory, "52G");
        assert_eq!(
            spec.extra_args,
            vec!["--ple-memory", "off", "--weights", "auto"]
        );
        assert_eq!(
            spec.draft_dir.as_deref(),
            Some(draft.to_string_lossy().as_ref())
        );

        // Also confirm flat qwen4_exp model_type is detected.
        assert_eq!(
            detect_family(&serde_json::json!({"model_type": "qwen4_exp"})),
            Some("Qwen3.8-Flash-Next")
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_muse_glimmer_official_and_community_ggufs_with_mmproj_draft_and_companions() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_glimmer_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");
        fs::create_dir_all(&hf).unwrap();

        // 1. Official GGUF repo with main weight, compatible mmproj, and companion dflash GGUF
        let official_dir = models.join("meta-models").join("Muse-Glimmer-1.5-30B-GGUF");
        fs::create_dir_all(&official_dir).unwrap();
        let official_gguf = official_dir.join("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        write_test_gguf(
            &official_gguf,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("general.file_type", TestGgufVal::U32(14)),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
            ],
        );
        let mmproj_gguf = official_dir.join("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
        write_test_gguf(
            &mmproj_gguf,
            &[
                ("general.architecture", TestGgufVal::Str("clip")),
                ("general.type", TestGgufVal::Str("mmproj")),
                (
                    "clip.vision.projector_type",
                    TestGgufVal::Str("muse-glimmer-1.5"),
                ),
            ],
        );
        let dflash_gguf = official_dir.join("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        write_test_gguf(
            &dflash_gguf,
            &[("general.architecture", TestGgufVal::Str("dflash"))],
        );

        // 2. Community abliterated GGUF repo WITHOUT mmproj (text-only available)
        let comm_dir = models
            .join("mrfakename")
            .join("Muse-Glimmer-1.5-30B-abliterated-GGUF");
        fs::create_dir_all(&comm_dir).unwrap();
        let comm_gguf = comm_dir.join("Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf");
        write_test_gguf(
            &comm_gguf,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("general.file_type", TestGgufVal::U32(14)),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
            ],
        );

        // 3. Official BF16 DFlash2 draft directory inside models_root
        let draft_dir = models
            .join("meta-models")
            .join("Muse-Glimmer-1.5-30B-assistant");
        fs::create_dir_all(&draft_dir).unwrap();
        fs::write(
            draft_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656,"num_hidden_layers":5,"num_target_layers":52,"dtype":"bfloat16","dflash_config":{"block_size":16}}"#,
        )
        .unwrap();
        fs::write(draft_dir.join("model.safetensors"), b"bf16-draft").unwrap();

        let res = discover_models(&models, &hf);
        assert_eq!(
            res.specs.len(),
            2,
            "only the 2 main GGUFs must be registered (never mmproj/dflash/assistant)"
        );

        let official = res
            .specs
            .get("meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K")
            .expect("official ID");
        assert_eq!(official.family, "Muse-Glimmer-1.5-30B");
        assert_eq!(official.format, "gguf");
        assert_eq!(official.quantization.as_deref(), Some("INT4-Q4_K"));
        assert_eq!(official.model_dir, official_gguf.to_string_lossy().as_ref());
        assert_eq!(
            official.mmproj_path.as_deref(),
            Some(mmproj_gguf.to_string_lossy().as_ref())
        );
        assert!(official.supports_vision);
        assert!(official.supports_video);
        assert!(!official.mmproj_shared);
        assert_eq!(official.vision_status, "ready");
        assert_eq!(
            official.draft_dir.as_deref(),
            Some(draft_dir.to_string_lossy().as_ref())
        );
        assert_eq!(official.draft_kind.as_deref(), Some("BF16"));
        assert_eq!(official.default_reasoning_effort(), "low");
        assert_eq!(
            official.supported_reasoning_efforts(),
            &["low", "medium", "high", "xhigh"]
        );
        assert!(official.extra_args.is_empty());

        // Community abliterated Glimmer auto-mounts the official same-family mmproj by default!
        let comm = res
            .specs
            .get("mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K")
            .expect("community ID");
        assert_eq!(comm.family, "Muse-Glimmer-1.5-30B");
        assert_eq!(comm.format, "gguf");
        assert_eq!(
            comm.mmproj_path.as_deref(),
            Some(mmproj_gguf.to_string_lossy().as_ref())
        );
        assert!(comm.mmproj_shared);
        assert!(comm.supports_vision);
        assert!(comm.supports_video);
        assert_eq!(comm.vision_status, "shared_mmproj");
        assert_eq!(
            comm.draft_dir.as_deref(),
            Some(draft_dir.to_string_lossy().as_ref())
        );
        assert_ne!(official.port, comm.port);

        // Opting out via shared_mmproj = false keeps community model text-only.
        let opt_out = discover_models_with_options(
            &models,
            &hf,
            &DiscoveryOptions {
                shared_mmproj: false,
                ..Default::default()
            },
        );
        let comm_opt_out =
            &opt_out.specs["mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K"];
        assert!(comm_opt_out.mmproj_path.is_none());
        assert!(!comm_opt_out.mmproj_shared);
        assert!(!comm_opt_out.supports_vision);
        assert!(!comm_opt_out.supports_video);
        assert_eq!(comm_opt_out.vision_status, "missing_mmproj");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn shared_mmproj_priority_overrides_and_incompatible_projector_rejection() {
        let tmp =
            std::env::temp_dir().join(format!("mira_disc_mmproj_prio_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");
        let extra_root = tmp.join("imported_root");
        fs::create_dir_all(&hf).unwrap();

        // Community Glimmer GGUF placed in a managed_root (no local mmproj)
        let comm_dir = extra_root
            .join("mrfakename")
            .join("Muse-Glimmer-1.5-30B-abliterated-GGUF");
        fs::create_dir_all(&comm_dir).unwrap();
        let comm_gguf = comm_dir.join("Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf");
        write_test_gguf(
            &comm_gguf,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("general.file_type", TestGgufVal::U32(14)),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
            ],
        );

        // Incompatible projector (qwen3vl_merger) in another dir MUST NEVER be mounted on Glimmer!
        let qwen_proj_dir = models.join("other").join("Qwen-GGUF");
        fs::create_dir_all(&qwen_proj_dir).unwrap();
        let wrong_mmproj = qwen_proj_dir.join("mmproj-Qwen4-BF16.gguf");
        write_test_gguf(
            &wrong_mmproj,
            &[
                ("general.architecture", TestGgufVal::Str("clip")),
                ("general.type", TestGgufVal::Str("mmproj")),
                (
                    "clip.vision.projector_type",
                    TestGgufVal::Str("qwen3vl_merger"),
                ),
            ],
        );

        let comm_id = "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K";
        let res_wrong = discover_models_with_options(
            &models,
            &hf,
            &DiscoveryOptions {
                shared_mmproj: true,
                mmproj_overrides: BTreeMap::new(),
                managed_roots: vec![extra_root.clone()],
            },
        );
        let c1 = &res_wrong.specs[comm_id];
        assert!(c1.mmproj_path.is_none());
        assert!(!c1.mmproj_shared);
        assert!(!c1.supports_vision);
        assert_eq!(c1.vision_status, "missing_mmproj");

        // Explicit override pointing to incompatible projector must be rejected cleanly.
        let mut bad_ov = BTreeMap::new();
        bad_ov.insert(
            comm_id.to_string(),
            wrong_mmproj.to_string_lossy().into_owned(),
        );
        let res_bad_ov = discover_models_with_options(
            &models,
            &hf,
            &DiscoveryOptions {
                shared_mmproj: true,
                mmproj_overrides: bad_ov,
                managed_roots: vec![extra_root.clone()],
            },
        );
        assert!(res_bad_ov.specs[comm_id].mmproj_path.is_none());
        assert_eq!(
            res_bad_ov.specs[comm_id].vision_status,
            "incompatible_mmproj"
        );

        // Add INT4, Q8_0, F16, and BF16 compatible projectors across roots:
        // deterministic priority MUST pick BF16 > F16 > Q8_0 > INT4!
        let proj_dir = models.join("meta-models").join("Muse-Glimmer-1.5-30B-GGUF");
        fs::create_dir_all(&proj_dir).unwrap();
        let mm_int4 = proj_dir.join("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
        let mm_q8 = proj_dir.join("mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf");
        let mm_f16 = proj_dir.join("mmproj-Muse-Glimmer-1.5-30B-F16.gguf");
        let mm_bf16 = proj_dir.join("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf");
        for p in [&mm_int4, &mm_q8, &mm_f16, &mm_bf16] {
            write_test_gguf(
                p,
                &[
                    ("general.architecture", TestGgufVal::Str("clip")),
                    ("general.type", TestGgufVal::Str("mmproj")),
                    (
                        "clip.vision.projector_type",
                        TestGgufVal::Str("muse-glimmer-1.5"),
                    ),
                ],
            );
        }

        let res_prio = discover_models_with_options(
            &models,
            &hf,
            &DiscoveryOptions {
                shared_mmproj: true,
                mmproj_overrides: BTreeMap::new(),
                managed_roots: vec![extra_root.clone()],
            },
        );
        assert_eq!(
            res_prio.specs[comm_id].mmproj_path.as_deref(),
            Some(mm_bf16.to_string_lossy().as_ref())
        );
        assert!(res_prio.specs[comm_id].mmproj_shared);
        assert_eq!(res_prio.specs[comm_id].vision_status, "shared_mmproj");

        // Explicit override "none" forces text-only even when compatible projectors exist.
        let mut none_ov = BTreeMap::new();
        none_ov.insert(comm_id.to_string(), "none".to_string());
        let res_none = discover_models_with_options(
            &models,
            &hf,
            &DiscoveryOptions {
                shared_mmproj: true,
                mmproj_overrides: none_ov,
                managed_roots: vec![extra_root.clone()],
            },
        );
        assert!(res_none.specs[comm_id].mmproj_path.is_none());
        assert!(!res_none.specs[comm_id].supports_vision);
        assert_eq!(res_none.specs[comm_id].vision_status, "text_only");

        // Explicit override to INT4 overrides BF16 priority.
        let mut int4_ov = BTreeMap::new();
        int4_ov.insert(comm_id.to_string(), mm_int4.to_string_lossy().into_owned());
        let res_int4 = discover_models_with_options(
            &models,
            &hf,
            &DiscoveryOptions {
                shared_mmproj: false,
                mmproj_overrides: int4_ov,
                managed_roots: vec![extra_root],
            },
        );
        assert_eq!(
            res_int4.specs[comm_id].mmproj_path.as_deref(),
            Some(mm_int4.to_string_lossy().as_ref())
        );
        assert!(res_int4.specs[comm_id].mmproj_shared);
        assert_eq!(res_int4.specs[comm_id].vision_status, "shared_mmproj");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn skips_incomplete_gguf_split_and_handles_missing_draft_and_mlx_glimmer() {
        let tmp =
            std::env::temp_dir().join(format!("mira_disc_glimmer_edge_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");
        fs::create_dir_all(&hf).unwrap();

        // 1. Incomplete split GGUF (only part 1 of 2 present)
        let split_dir = models.join("org").join("Muse-Glimmer-1.5-30B-Split-GGUF");
        fs::create_dir_all(&split_dir).unwrap();
        let part1 = split_dir.join("Muse-Glimmer-1.5-30B-Q6_K-00001-of-00002.gguf");
        write_test_gguf(
            &part1,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
            ],
        );

        // 2. Preallocated sparse GGUF (downloading)
        #[cfg(unix)]
        {
            let dl_dir = models.join("org").join("Muse-Glimmer-Downloading-GGUF");
            fs::create_dir_all(&dl_dir).unwrap();
            let dl_file = dl_dir.join("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
            write_test_gguf(
                &dl_file,
                &[
                    ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                    ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                    ("muse-glimmer.block_count", TestGgufVal::U64(52)),
                ],
            );
            let f = fs::OpenOptions::new().write(true).open(&dl_file).unwrap();
            f.set_len(2 * 1024 * 1024).unwrap();
        }

        // 3. Compatible MLX Muse Glimmer checkpoint WITHOUT any local draft
        let mlx_dir = models
            .join("mlx-community")
            .join("Muse-Glimmer-1.5-30B-4bit");
        fs::create_dir_all(&mlx_dir).unwrap();
        fs::write(
            mlx_dir.join("config.json"),
            r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","hidden_size":6656,"num_hidden_layers":52},"vision_config":{"model_type":"muse_glimmer_vision"},"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(mlx_dir.join("model.safetensors"), b"mlx-glimmer").unwrap();
        fs::write(mlx_dir.join("tokenizer.json"), "{}").unwrap();
        fs::write(mlx_dir.join("tokenizer_config.json"), "{}").unwrap();

        let res = discover_models(&models, &hf);
        assert_eq!(res.ordered_ids, vec!["local/Muse-Glimmer-1.5-30B-4bit"]);
        let mlx = &res.specs["local/Muse-Glimmer-1.5-30B-4bit"];
        assert_eq!(mlx.family, "Muse-Glimmer-1.5-30B");
        assert_eq!(mlx.format, "mlx");
        assert_eq!(mlx.quantization.as_deref(), Some("4bit"));
        assert!(mlx.supports_vision);
        assert!(mlx.supports_video);
        assert!(mlx.draft_dir.is_none());
        assert_eq!(mlx.draft_status(), "missing");
        assert!(
            res.skipped
                .iter()
                .any(|s| s.reason.contains("incomplete split GGUF")),
            "incomplete split GGUF must be reported in skipped"
        );
        #[cfg(unix)]
        assert!(
            res.skipped
                .iter()
                .any(|s| s.reason.contains("incomplete download")),
            "sparse downloading GGUF must be reported in skipped"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
