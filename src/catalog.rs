use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};

const COLAB_OVERVIEW_CACHE_TTL: Duration = Duration::from_secs(15);

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use uuid::Uuid;

use crate::arbiter::{Arbiter, ResidencyState};
use crate::colab::ColabClient;
use crate::config::{MiraConfig, expand_tilde};
use crate::discovery::ModelSpec;
use crate::gguf::{
    GgufRole, detect_gguf_family, parse_split_gguf_name, read_gguf_header,
    weight_file_incomplete_reason,
};
use crate::jobs::{JobRegistry, is_active_status};
use crate::ledger::{JobRecord, Ledger};
use crate::wsl::{WslCacheReport, WslRunner};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColabAssetStage {
    DriveVerified,
    VmCached,
    GpuLoaded,
    Sleeping,
    Unavailable,
}

impl ColabAssetStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DriveVerified => "drive_verified",
            Self::VmCached => "vm_cached",
            Self::GpuLoaded => "gpu_loaded",
            Self::Sleeping => "sleeping",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ColabReadOnlyState {
    pub reachable: bool,
    pub gate_state: String,
    pub vlm_loaded: bool,
    pub vlm_vm_cached: bool,
    pub vlm_model: Option<String>,
    pub vm_cached_files: HashSet<String>,
    pub gpu_loaded_files: HashSet<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteDeleteTarget {
    pub path: String,
    pub canonical_path: String,
    pub size_bytes: u64,
    pub mtime: i64,
    pub is_symlink: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteDeletePreview {
    pub node: String,
    pub cache_dir: String,
    pub targets: Vec<RemoteDeleteTarget>,
    pub total_bytes: u64,
    pub recoverable: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RemoteDeleteOutcome {
    pub deleted_files: Vec<String>,
    pub reclaimed_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trash_dir: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RemoteNodeCacheSnapshot {
    pub report: Option<WslCacheReport>,
    pub last_updated: Option<String>,
    pub offline: bool,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub node: String, // mac_local | wsl_cuda | <ssh_node> | colab | external | <provider_node>
    pub modality: String, // chat | image | video | music | voice
    pub source: String, // discovered | cached | custom | colab_profile | builtin | imported | provider
    pub repo_or_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_gb: Option<f64>,
    pub status: String, // loaded | released | cached | drive_verified | vm_cached | gpu_loaded | sleeping | unavailable | offline | remote | stopped
    pub pinned: bool,
    pub deletable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_guidance: Option<f32>,
    pub detail: String,
    // --- Additive PR-A fields (100% backward compatible) ---
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_size_gb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reclaimable_gb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_vision: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supports_video: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_shared: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub can_delete_files: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delete_block_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offline: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assets: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LargestModelItem {
    pub id: String,
    pub size_gb: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct NodeStorageSummary {
    pub node: String,
    pub used_gb: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_gb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_gb: Option<f64>,
    pub model_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub largest_models: Vec<LargestModelItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offline: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CatalogSummary {
    pub mac_count: usize,
    pub wsl_count: usize,
    pub colab_count: usize,
    pub custom_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub node_storage: Vec<NodeStorageSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogResponse {
    pub models: Vec<CatalogModel>,
    pub summary: CatalogSummary,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CatalogAddRequest {
    pub node: String,
    pub modality: String,
    pub repo_or_url: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub default_steps: Option<u32>,
    #[serde(default)]
    pub default_guidance: Option<f32>,
    #[serde(default)]
    pub download_now: bool,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub endpoint_url: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CatalogDeleteRequest {
    pub node: String,
    pub id: String,
    #[serde(default)]
    pub delete_files: bool,
}

fn default_mac_local_node() -> String {
    "mac_local".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct CatalogImportRequest {
    #[serde(default = "default_mac_local_node")]
    pub node: String,
    pub path: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub modality: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportInspection {
    pub path: String,
    pub canonical_path: String,
    pub format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    pub logical_size_bytes: u64,
    pub supports_vision: bool,
    pub supports_video: bool,
    pub vision_status: String,
    pub assets: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CatalogDeletePlanRequest {
    pub node: String,
    pub id: String,
    #[serde(default)]
    pub delete_files: bool,
    #[serde(default)]
    pub permanent: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CatalogDeleteFileEntry {
    pub path: String,
    pub canonical_path: String,
    pub role: String,
    pub size_bytes: u64,
    pub is_symlink: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_by: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogDeletePlanResponse {
    pub ok: bool,
    pub plan_token: String,
    pub node: String,
    pub id: String,
    pub delete_files: bool,
    pub permanent: bool,
    pub blocked: bool,
    pub block_reasons: Vec<String>,
    pub files_to_delete: Vec<CatalogDeleteFileEntry>,
    pub shared_kept_files: Vec<CatalogDeleteFileEntry>,
    pub logical_size_bytes: u64,
    pub reclaimable_bytes: u64,
    pub recoverable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CatalogDeleteExecuteRequest {
    pub plan_token: String,
    pub node: String,
    pub id: String,
    #[serde(default)]
    pub delete_files: bool,
    #[serde(default)]
    pub permanent: bool,
    #[serde(default)]
    pub confirm: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogDeleteExecuteResponse {
    pub ok: bool,
    pub node: String,
    pub id: String,
    pub deleted_files: Vec<String>,
    pub reclaimed_bytes: u64,
    pub removed_custom: bool,
    pub remaining_refs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trash_dir: Option<String>,
}

#[derive(Debug)]
pub enum CatalogDeleteError {
    BadRequest(String),
    Conflict {
        message: String,
        block_reasons: Vec<String>,
    },
    IoOrRemote(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CustomModelEntry {
    pub id: String,
    pub name: String,
    pub node: String,
    pub modality: String,
    pub repo_or_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_guidance: Option<f32>,
    pub added_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub managed_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CustomModelsFile {
    #[serde(default)]
    models: Vec<CustomModelEntry>,
}

pub fn default_custom_models_path() -> PathBuf {
    expand_tilde("~/.config/mira/models.json")
}

pub fn default_mac_mlx_cache_dir() -> PathBuf {
    expand_tilde("~/.cache/mira/mac-mlx")
}

pub fn normalize_catalog_node(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "mac" | "mac_local" | "mac_mlx" | "local_mac" => Ok("mac_local".to_string()),
        "wsl" | "wsl_cuda" | "remote_ssh" => Ok("wsl_cuda".to_string()),
        "colab" | "colab_gate" | "colab-gate" => Ok("colab".to_string()),
        "external" | "provider" | "openai" | "openai_provider" | "openai-provider"
        | "openai_compatible" | "openai-compatible" => Ok("external".to_string()),
        _ => crate::nodes::validate_node_id(trimmed).map_err(|_| {
            anyhow!(
                "unsupported catalog node '{trimmed}'; expected mac_local, wsl_cuda, colab, external, or a valid configured node ID"
            )
        }),
    }
}

pub fn normalize_catalog_node_for_config(
    raw: &str,
    cfg: &crate::config::MiraConfig,
) -> Result<String> {
    let trimmed = raw.trim();
    if let Some((exact_id, _)) = cfg
        .nodes
        .iter()
        .find(|(id, _)| id.eq_ignore_ascii_case(trimmed))
    {
        return Ok(exact_id.clone());
    }
    normalize_catalog_node(trimmed)
}

pub fn normalize_catalog_modality(raw: &str) -> Result<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "chat" | "llm" | "vlm" => Ok("chat"),
        "image" => Ok("image"),
        "video" => Ok("video"),
        "music" => Ok("music"),
        "voice" | "tts" | "asr" => Ok("voice"),
        other => Err(anyhow!(
            "unsupported modality '{other}'; expected chat, image, video, music, or voice"
        )),
    }
}

/// Strictly validate a HuggingFace/ModelScope `owner/repo` or `https://` URL.
/// Prevents path traversal (`..`), null bytes, whitespace, and shell metacharacters.
pub fn validate_repo_or_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 256 {
        return Err(anyhow!("repo_or_url must be 1..=256 characters"));
    }
    if trimmed.contains("..")
        || trimmed.contains('\0')
        || trimmed.contains('\\')
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(anyhow!(
            "repo_or_url contains forbidden whitespace, control, or traversal characters"
        ));
    }
    const SHELL_FORBIDDEN: &[char] = &[
        ';', '&', '|', '$', '`', '(', ')', '<', '>', '\'', '"', '*', '?', '[', ']', '{', '}', '!',
        '~',
    ];
    if trimmed.chars().any(|c| SHELL_FORBIDDEN.contains(&c)) {
        return Err(anyhow!(
            "repo_or_url contains forbidden shell metacharacters"
        ));
    }

    if let Some(rest) = trimmed.strip_prefix("https://") {
        let host = rest.split('/').next().unwrap_or("");
        if host.is_empty()
            || !host.contains('.')
            || host.starts_with('.')
            || host.ends_with('.')
            || !host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == ':')
        {
            return Err(anyhow!("invalid https URL host in repo_or_url"));
        }
        return Ok(trimmed.to_string());
    }

    if trimmed.contains("://") {
        return Err(anyhow!(
            "only https:// URLs or owner/repo identifiers are allowed"
        ));
    }

    let body = trimmed
        .strip_prefix("modelscope:")
        .or_else(|| trimmed.strip_prefix("hf:"))
        .unwrap_or(trimmed);
    let parts: Vec<&str> = body.split('/').collect();
    if parts.len() != 2 {
        return Err(anyhow!(
            "repo_or_url must be 'owner/repo' (optionally prefixed with modelscope: or hf:) or an https:// URL"
        ));
    }
    for seg in &parts {
        if seg.is_empty()
            || seg.len() > 128
            || seg.starts_with('.')
            || seg.starts_with('-')
            || !seg
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        {
            return Err(anyhow!("invalid repository segment '{seg}'"));
        }
    }

    Ok(trimmed.to_string())
}

pub fn validate_catalog_item_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 256 {
        return Err(anyhow!("model id must be 1..=256 characters"));
    }
    if trimmed.contains("..")
        || trimmed.contains('\0')
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains('\\')
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(anyhow!("invalid model id '{raw}'"));
    }
    const FORBIDDEN: &[char] = &[
        ';', '&', '|', '$', '`', '(', ')', '<', '>', '\'', '"', '*', '?', '[', ']', '{', '}', '!',
        '~',
    ];
    if trimmed.chars().any(|c| FORBIDDEN.contains(&c)) {
        return Err(anyhow!("model id contains forbidden characters"));
    }
    Ok(trimmed.to_string())
}

fn derive_display_name(repo_or_url: &str) -> String {
    let stripped = repo_or_url
        .strip_prefix("modelscope:")
        .or_else(|| repo_or_url.strip_prefix("hf:"))
        .unwrap_or(repo_or_url);
    stripped
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(stripped)
        .to_string()
}

fn canonical_custom_id(repo_or_url: &str) -> String {
    if repo_or_url.starts_with("https://") {
        let tail = derive_display_name(repo_or_url);
        format!("custom/{tail}")
    } else {
        repo_or_url
            .strip_prefix("modelscope:")
            .or_else(|| repo_or_url.strip_prefix("hf:"))
            .unwrap_or(repo_or_url)
            .to_string()
    }
}

pub fn validate_add_request(req: &CatalogAddRequest) -> Result<CustomModelEntry> {
    validate_add_request_with_config(req, None)
}

pub fn validate_add_request_with_config(
    req: &CatalogAddRequest,
    cfg: Option<&crate::config::MiraConfig>,
) -> Result<CustomModelEntry> {
    let node = match cfg {
        Some(c) => normalize_catalog_node_for_config(&req.node, c)?,
        None => normalize_catalog_node(&req.node)?,
    };
    let modality = normalize_catalog_modality(&req.modality)?.to_string();

    if let Some(steps) = req.default_steps
        && !(1..=200).contains(&steps)
    {
        return Err(anyhow!("default_steps must be between 1 and 200"));
    }
    if let Some(guidance) = req.default_guidance
        && (!guidance.is_finite() || !(0.0..=30.0).contains(&guidance))
    {
        return Err(anyhow!(
            "default_guidance must be finite and between 0.0 and 30.0"
        ));
    }

    let is_provider_node = node == "external"
        || cfg
            .and_then(|c| c.nodes.get(&node))
            .and_then(|n| crate::nodes::canonical_node_kind(&n.kind))
            == Some(crate::nodes::KIND_OPENAI_PROVIDER);
    let is_provider = is_provider_node
        || req
            .source
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| s.eq_ignore_ascii_case("provider"))
        || req
            .endpoint_url
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        || req
            .base_url
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());

    if is_provider {
        let explicit_url = req
            .endpoint_url
            .as_deref()
            .or(req.base_url.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let cfg_url = cfg
            .and_then(|c| c.nodes.get(&node))
            .and_then(|n| n.base_url.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let repo_trimmed = req.repo_or_url.trim();
        let raw_endpoint = explicit_url
            .or(cfg_url)
            .or_else(|| {
                (repo_trimmed.starts_with("http://") || repo_trimmed.starts_with("https://"))
                    .then_some(repo_trimmed)
            })
            .ok_or_else(|| {
                anyhow!(
                    "external provider registration requires an http(s) endpoint_url / base_url"
                )
            })?;
        let endpoint_url = crate::nodes::validate_base_url(raw_endpoint)?;

        let id = if let Some(mid) = req
            .model_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            validate_catalog_item_id(mid)?
        } else if !repo_trimmed.is_empty()
            && !repo_trimmed.starts_with("http://")
            && !repo_trimmed.starts_with("https://")
        {
            validate_catalog_item_id(repo_trimmed)?
        } else if let Some(n) = req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let slug = crate::nodes::slugify_node_id(n, crate::nodes::KIND_OPENAI_PROVIDER);
            format!("provider/{slug}")
        } else {
            let host = reqwest::Url::parse(&endpoint_url)
                .ok()
                .and_then(|u| u.host_str().map(ToString::to_string))
                .unwrap_or_else(|| "endpoint".to_string());
            format!("provider/{host}")
        };

        let name = match req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(n) => {
                if n.len() > 120 || n.chars().any(|c| c.is_control()) {
                    return Err(anyhow!("name must be <= 120 printable characters"));
                }
                n.to_string()
            }
            None => derive_display_name(&id),
        };

        let effective_node = if node == "mac_local" || node == "wsl_cuda" || node == "colab" {
            "external".to_string()
        } else {
            node
        };

        return Ok(CustomModelEntry {
            id,
            name,
            node: effective_node,
            modality,
            repo_or_url: endpoint_url.clone(),
            default_steps: req.default_steps,
            default_guidance: req.default_guidance,
            added_at: Utc::now().to_rfc3339(),
            source: Some("provider".to_string()),
            managed_path: None,
            endpoint_url: Some(endpoint_url),
            format: Some("openai_api".to_string()),
            quantization: None,
        });
    }

    let repo_or_url = validate_repo_or_url(&req.repo_or_url)?;

    let name = match req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(n) => {
            if n.len() > 120 || n.chars().any(|c| c.is_control()) {
                return Err(anyhow!("name must be <= 120 printable characters"));
            }
            n.to_string()
        }
        None => derive_display_name(&repo_or_url),
    };

    Ok(CustomModelEntry {
        id: canonical_custom_id(&repo_or_url),
        name,
        node,
        modality,
        repo_or_url,
        default_steps: req.default_steps,
        default_guidance: req.default_guidance,
        added_at: Utc::now().to_rfc3339(),
        source: Some("custom".to_string()),
        managed_path: None,
        endpoint_url: None,
        format: None,
        quantization: None,
    })
}

pub struct CatalogStore {
    path: PathBuf,
    mac_mlx_cache_dir: PathBuf,
    lock: Mutex<()>,
    colab_overview_cache: Mutex<Option<(String, Instant, serde_json::Value)>>,
}

impl CatalogStore {
    pub fn new(path: PathBuf, mac_mlx_cache_dir: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            path,
            mac_mlx_cache_dir,
            lock: Mutex::new(()),
            colab_overview_cache: Mutex::new(None),
        })
    }

    pub fn cached_colab_overview(&self, base_url: &str) -> Option<serde_json::Value> {
        let guard = self.colab_overview_cache.lock().unwrap();
        if let Some((cached_url, fetched_at, val)) = guard.as_ref()
            && cached_url == base_url
            && fetched_at.elapsed() < COLAB_OVERVIEW_CACHE_TTL
        {
            return Some(val.clone());
        }
        None
    }

    pub fn set_cached_colab_overview(&self, base_url: String, val: serde_json::Value) {
        let mut guard = self.colab_overview_cache.lock().unwrap();
        *guard = Some((base_url, Instant::now(), val));
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn mac_mlx_cache_dir(&self) -> &Path {
        &self.mac_mlx_cache_dir
    }

    pub fn list_custom(&self) -> Result<Vec<CustomModelEntry>> {
        let _guard = self.lock.lock().unwrap();
        self.read_unlocked()
    }

    fn read_unlocked(&self) -> Result<Vec<CustomModelEntry>> {
        if !self.path.is_file() {
            return Ok(Vec::new());
        }
        let raw = fs::read_to_string(&self.path)
            .with_context(|| format!("failed to read {}", self.path.display()))?;
        if raw.trim().is_empty() {
            return Ok(Vec::new());
        }
        let parsed: CustomModelsFile = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", self.path.display()))?;
        Ok(parsed.models)
    }

    fn write_unlocked(&self, models: &[CustomModelEntry]) -> Result<()> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let payload = serde_json::to_string_pretty(&CustomModelsFile {
            models: models.to_vec(),
        })?;
        let fname = self
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("models.json");
        let tmp = self.path.with_file_name(format!(
            ".{fname}.tmp.{}.{}",
            std::process::id(),
            &Uuid::new_v4().to_string()[..8]
        ));
        let res = (|| -> Result<()> {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(payload.as_bytes())?;
            f.write_all(b"\n")?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp, &self.path)?;
            Ok(())
        })();
        if res.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        res
    }

    pub fn upsert_custom(&self, entry: CustomModelEntry) -> Result<CustomModelEntry> {
        let _guard = self.lock.lock().unwrap();
        let mut models = self.read_unlocked()?;
        if let Some(existing) = models.iter_mut().find(|m| {
            m.node == entry.node && (m.id == entry.id || m.repo_or_url == entry.repo_or_url)
        }) {
            *existing = entry.clone();
        } else {
            models.push(entry.clone());
        }
        self.write_unlocked(&models)?;
        Ok(entry)
    }

    pub fn remove_custom(&self, node: &str, id: &str) -> Result<bool> {
        let _guard = self.lock.lock().unwrap();
        let mut models = self.read_unlocked()?;
        let before = models.len();
        models.retain(|m| {
            !(m.node == node
                && (m.id == id
                    || m.repo_or_url == id
                    || normalize_cache_key_to_repo(id).as_deref() == Some(m.id.as_str())))
        });
        let removed = models.len() != before;
        if removed {
            self.write_unlocked(&models)?;
        }
        Ok(removed)
    }

    pub fn delete_mac_mlx_files(&self, id: &str) -> Result<bool> {
        delete_mac_mlx_cached_model(&self.mac_mlx_cache_dir, id)
    }
}

pub fn infer_modality_from_name(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.contains("music") || lower.contains("ace-step") || lower.contains("song") {
        "music"
    } else if lower.contains("tts")
        || lower.contains("asr")
        || lower.contains("whisper")
        || lower.contains("voice")
        || lower.contains("speech")
    {
        "voice"
    } else if lower.contains("wan")
        || lower.contains("ltx")
        || lower.contains("video")
        || lower.contains("t2v")
        || lower.contains("i2v")
        || lower.contains("fl2v")
        || lower.contains("ref2v")
        || lower.contains("sulphur")
        || lower.contains("seedvr")
        || lower == "s3.safetensors"
    {
        "video"
    } else if lower.contains("image")
        || lower.contains("flux")
        || lower.contains("sdxl")
        || lower.contains("sd3")
        || lower.contains("kontext")
        || lower.contains("z-image")
        || lower.contains("kolors")
    {
        "image"
    } else {
        "chat"
    }
}

pub fn normalize_cache_key_to_repo(raw: &str) -> Option<String> {
    if let Some(rest) = raw.strip_prefix("modelscope/") {
        return Some(rest.to_string());
    }
    if let Some(rest) = raw.strip_prefix("models--") {
        let (owner, repo) = rest.split_once("--")?;
        if !owner.is_empty() && !repo.is_empty() {
            return Some(format!("{owner}/{repo}"));
        }
    }
    if raw.contains('/') && !raw.starts_with("http") {
        return Some(raw.to_string());
    }
    None
}

fn dir_size_bytes(root: &Path, max_depth: usize) -> u64 {
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    let mut total: u64 = 0;
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                if depth < max_depth {
                    stack.push((path, depth + 1));
                }
            } else if meta.is_file() {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    let key = (meta.dev(), meta.ino());
                    if !seen.insert(key) {
                        continue;
                    }
                }
                #[cfg(not(unix))]
                let _ = &mut seen;
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Scan local Mac MLX cache dirs (`~/.cache/mira/mac-mlx/modelscope/models/*/*` & `hf/hub/models--*`).
pub fn scan_mac_mlx_cache(cache_root: &Path) -> Vec<CatalogModel> {
    let mut out = Vec::new();
    let mut seen_repos: HashSet<String> = HashSet::new();

    let ms_models = cache_root.join("modelscope").join("models");
    if ms_models.is_dir()
        && let Ok(owners) = fs::read_dir(&ms_models)
    {
        for owner_ent in owners.flatten() {
            let owner_path = owner_ent.path();
            if !owner_path.is_dir() {
                continue;
            }
            let owner_name = owner_ent.file_name().to_string_lossy().to_string();
            if owner_name.starts_with('.') || owner_name.contains("--") {
                continue;
            }
            if let Ok(repos) = fs::read_dir(&owner_path) {
                for repo_ent in repos.flatten() {
                    let repo_path = repo_ent.path();
                    if !repo_path.is_dir() {
                        continue;
                    }
                    let repo_name = repo_ent.file_name().to_string_lossy().to_string();
                    if repo_name.starts_with('.') {
                        continue;
                    }
                    let repo_id = format!("{owner_name}/{repo_name}");
                    let bytes = dir_size_bytes(&repo_path, 4);
                    let size_gb = round2(bytes as f64 / (1024.0 * 1024.0 * 1024.0));
                    seen_repos.insert(repo_id.clone());
                    out.push(CatalogModel {
                        id: repo_id.clone(),
                        name: repo_name,
                        node: "mac_local".to_string(),
                        modality: infer_modality_from_name(&repo_id).to_string(),
                        source: "cached".to_string(),
                        repo_or_url: repo_id,
                        size_gb: Some(size_gb),
                        status: "cached".to_string(),
                        pinned: false,
                        deletable: true,
                        default_steps: None,
                        default_guidance: None,
                        detail: "Mac MLX cache (ModelScope)".to_string(),
                        logical_size_gb: Some(size_gb),
                        reclaimable_gb: Some(size_gb),
                        install_state: Some("installed".to_string()),
                        runtime_state: Some("ready".to_string()),
                        can_delete_files: Some(true),
                        ..Default::default()
                    });
                }
            }
        }
    }

    let hf_hub = cache_root.join("hf").join("hub");
    if hf_hub.is_dir()
        && let Ok(entries) = fs::read_dir(&hf_hub)
    {
        for ent in entries.flatten() {
            let path = ent.path();
            if !path.is_dir() {
                continue;
            }
            let dir_name = ent.file_name().to_string_lossy().to_string();
            if !dir_name.starts_with("models--") {
                continue;
            }
            let repo_id =
                normalize_cache_key_to_repo(&dir_name).unwrap_or_else(|| dir_name.clone());
            if seen_repos.contains(&repo_id) {
                continue;
            }
            let bytes = dir_size_bytes(&path, 5);
            let size_gb = round2(bytes as f64 / (1024.0 * 1024.0 * 1024.0));
            let short_name = derive_display_name(&repo_id);
            out.push(CatalogModel {
                id: repo_id.clone(),
                name: short_name,
                node: "mac_local".to_string(),
                modality: infer_modality_from_name(&repo_id).to_string(),
                source: "cached".to_string(),
                repo_or_url: repo_id,
                size_gb: Some(size_gb),
                status: "cached".to_string(),
                pinned: false,
                deletable: true,
                default_steps: None,
                default_guidance: None,
                detail: "Mac MLX cache (HuggingFace)".to_string(),
                logical_size_gb: Some(size_gb),
                reclaimable_gb: Some(size_gb),
                install_state: Some("installed".to_string()),
                runtime_state: Some("ready".to_string()),
                can_delete_files: Some(true),
                ..Default::default()
            });
        }
    }

    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

/// Strictly delete ONLY a validated model directory anchored inside `cache_root` (`~/.cache/mira/mac-mlx`).
/// Uses canonicalized path checks so symlink or `..` traversal outside the cache root is impossible.
pub fn delete_mac_mlx_cached_model(cache_root: &Path, id: &str) -> Result<bool> {
    let clean = validate_catalog_item_id(id)?;
    if !cache_root.is_dir() {
        return Ok(false);
    }
    let canonical_root = fs::canonicalize(cache_root)
        .with_context(|| format!("failed to canonicalize {}", cache_root.display()))?;
    let ms_models = cache_root.join("modelscope").join("models");
    let hf_hub = cache_root.join("hf").join("hub");
    let canonical_ms = fs::canonicalize(&ms_models).ok();
    let canonical_hf = fs::canonicalize(&hf_hub).ok();

    let mut candidates: Vec<PathBuf> = Vec::new();
    if clean.starts_with("models--") {
        candidates.push(hf_hub.join(&clean));
    } else if let Some(repo) = normalize_cache_key_to_repo(&clean) {
        let parts: Vec<&str> = repo.split('/').collect();
        if parts.len() == 2
            && !parts[0].is_empty()
            && !parts[1].is_empty()
            && !parts[0].contains("..")
            && !parts[1].contains("..")
        {
            candidates.push(ms_models.join(parts[0]).join(parts[1]));
            candidates.push(ms_models.join(format!("{}--{}", parts[0], parts[1])));
            candidates.push(hf_hub.join(format!("models--{}--{}", parts[0], parts[1])));
        }
    }

    let mut deleted = false;
    for cand in candidates {
        if !cand.exists() {
            continue;
        }
        // Reject symlinks pointing outside the cache root by canonicalizing first.
        let resolved = fs::canonicalize(&cand)
            .with_context(|| format!("failed to resolve candidate {}", cand.display()))?;
        if !resolved.starts_with(&canonical_root) || resolved == canonical_root {
            return Err(anyhow!(
                "refusing to delete path outside Mac MLX cache root"
            ));
        }
        if canonical_ms.as_deref() == Some(resolved.as_path())
            || canonical_hf.as_deref() == Some(resolved.as_path())
        {
            return Err(anyhow!("refusing to delete top-level cache container"));
        }
        // Remove the symlink itself if cand is a symlink, otherwise remove directory recursively.
        let meta = fs::symlink_metadata(&cand)?;
        if meta.file_type().is_symlink() {
            fs::remove_file(&cand)?;
        } else {
            fs::remove_dir_all(&resolved)?;
        }
        deleted = true;
    }

    Ok(deleted)
}

#[derive(Debug, Deserialize)]
struct DriveCacheReceipt {
    #[serde(default)]
    drive: DriveReceiptSection,
}

#[derive(Debug, Default, Deserialize)]
struct DriveReceiptSection {
    #[serde(default)]
    verified: Vec<String>,
    #[serde(default)]
    files: Vec<DriveFileEntry>,
}

#[derive(Debug, Deserialize)]
struct DriveFileEntry {
    name: String,
    #[serde(default)]
    size: String,
    #[serde(default, rename = "sha256Checksum")]
    sha256_checksum: String,
}

fn colab_checkpoint_meta(filename: &str) -> (&'static str, &'static str, &'static str) {
    match filename {
        "s3.safetensors" => (
            "Sulphur-3 (Community Video DiT)",
            "video",
            "Community H3 video checkpoint",
        ),
        "minimax_h3_image_pruned_int8_convrot.safetensors" => (
            "MiniMax-H3-Image DiT (INT8)",
            "image",
            "MiniMax H3 6-step T2I / Image Edit",
        ),
        "minimax_h3_image_vae_fp16.safetensors" => {
            ("MiniMax-H3 Image VAE (FP16)", "image", "Image decoder VAE")
        }
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors" => (
            "MiniMax-H3-Video FL2VA DiT (INT8)",
            "video",
            "Synchronized audio+video T2V / I2V",
        ),
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors" => (
            "MiniMax-H3-Video Ref2VA DiT (INT8)",
            "video",
            "Reference-to-video audio+video",
        ),
        "minimax_h3_video_vae_int8_convrot.safetensors" => {
            ("MiniMax-H3 Video VAE (INT8)", "video", "Default video VAE")
        }
        "minimax_h3_video_vae_fp16.safetensors" => (
            "MiniMax-H3 Video VAE (FP16)",
            "video",
            "High-precision video VAE",
        ),
        "minimax_h3_audio_vae_fp32.safetensors" => (
            "MiniMax-H3 Audio VAE (FP32)",
            "video",
            "Synchronized stereo audio VAE",
        ),
        "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" => (
            "MiniMax-H3 Turbo 8-Step LoRA",
            "video",
            "Fast 8-step video acceleration LoRA",
        ),
        "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors" => (
            "MiniMax-H3 Ref2V 4-Step LoRA",
            "video",
            "Fast 4-step reference video LoRA",
        ),
        "h3-realism-people-t2v-i2v-r2v.safetensors" => (
            "H3 Realism People LoRA",
            "video",
            "Portrait/people realism LoRA",
        ),
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" => (
            "Qwen3-VL-32B H3 Conditioner (NVFP4)",
            "video",
            "Blackwell G4 text/vision conditioner",
        ),
        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors" => (
            "Qwen3-VL-32B H3 Conditioner (INT8)",
            "video",
            "A100/H100 compatible conditioner",
        ),
        "qwen3.5_9b_w4a8_gptq.safetensors" => (
            "Qwen3.5-9B Prompt Expander (W4A8)",
            "chat",
            "ComfyUI built-in caption expander",
        ),
        "seedvr2_ema_7b_fp16.safetensors" => (
            "SeedVR2 7B Video Upscaler",
            "video",
            "Detail video super-resolution",
        ),
        "wan.safetensors" => (
            "RelayVSR 4x Upscaler",
            "video",
            "Fast video super-resolution",
        ),
        "flash.safetensors" => ("RelayVSR Flash Adapter", "video", "Fast upscaler adapter"),
        "ema_vae_fp16.safetensors" => ("SeedVR2 EMA VAE (FP16)", "video", "Upscaler VAE"),
        _ => (
            "",
            infer_modality_from_name(filename),
            "Colab Drive checkpoint",
        ),
    }
}

/// Pure 4-state Colab classifier: strictly separates Drive-verified 0-CU cache,
/// VM-downloaded assets, loaded GPU runtime, and sleeping/unavailable states.
pub fn classify_colab_asset_state(
    drive_verified: bool,
    vm_cached: bool,
    gpu_loaded: bool,
    gate_reachable: bool,
    gate_state: &str,
) -> (ColabAssetStage, &'static str, &'static str) {
    if gpu_loaded && gate_reachable && gate_state == "ready" {
        let install = if drive_verified {
            "drive_verified"
        } else {
            "installed"
        };
        return (ColabAssetStage::GpuLoaded, install, "loaded");
    }
    if vm_cached && gate_reachable && gate_state == "ready" {
        let install = if drive_verified {
            "drive_verified"
        } else {
            "installed"
        };
        return (ColabAssetStage::VmCached, install, "ready");
    }
    if drive_verified {
        let runtime = match gate_state {
            "ready" if gate_reachable => "ready",
            "sleeping" => "sleeping",
            _ => "stopped",
        };
        return (ColabAssetStage::DriveVerified, "drive_verified", runtime);
    }
    if !gate_reachable || gate_state == "offline" || gate_state == "disabled" {
        return (ColabAssetStage::Unavailable, "unavailable", "stopped");
    }
    if gate_state == "sleeping" {
        return (ColabAssetStage::Sleeping, "remote", "sleeping");
    }
    (ColabAssetStage::Unavailable, "remote", "stopped")
}

/// Read-only Colab Drive total bytes from `cache-ready.json` (0-CU, local disk only).
pub fn colab_drive_used_gb(state_dir: &Path) -> f64 {
    let receipt_path = state_dir.join("cache-ready.json");
    let Ok(raw) = fs::read_to_string(&receipt_path) else {
        return 0.0;
    };
    let Ok(receipt) = serde_json::from_str::<DriveCacheReceipt>(&raw) else {
        return 0.0;
    };
    let total_bytes: u64 = receipt
        .drive
        .files
        .iter()
        .map(|f| f.size.parse::<u64>().unwrap_or(0))
        .sum();
    round2(total_bytes as f64 / 1_000_000_000.0)
}

/// Build Colab catalog items from local Drive receipt (`cache-ready.json`) and `/_gate/profiles`.
/// Preserves legacy signature while delegating to honest 4-state separation.
pub fn build_colab_catalog_items(
    state_dir: &Path,
    workflows_overview: Option<&serde_json::Value>,
    vlm_ready: bool,
) -> Vec<CatalogModel> {
    let reachable = workflows_overview
        .and_then(|o| o.get("reachable"))
        .and_then(|v| v.as_bool())
        .unwrap_or(vlm_ready);
    let gate_state = workflows_overview
        .and_then(|o| o.get("state"))
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            if vlm_ready {
                "ready".to_string()
            } else {
                "sleeping".to_string()
            }
        });
    let mut vm_cached_files = HashSet::new();
    let mut gpu_loaded_files = HashSet::new();
    if let Some(ov) = workflows_overview {
        for ptr in [
            "/vm_cached_files",
            "/cached_files",
            "/vm/cached_files",
            "/comfy/cached_models",
        ] {
            if let Some(arr) = ov.pointer(ptr).and_then(|v| v.as_array()) {
                for item in arr.iter().filter_map(|v| v.as_str()) {
                    vm_cached_files.insert(item.to_string());
                }
            }
        }
        if reachable && gate_state == "ready" {
            for ptr in [
                "/gpu_loaded_files",
                "/loaded_models",
                "/comfy/loaded_models",
            ] {
                if let Some(arr) = ov.pointer(ptr).and_then(|v| v.as_array()) {
                    for item in arr.iter().filter_map(|v| v.as_str()) {
                        gpu_loaded_files.insert(item.to_string());
                    }
                }
            }
        }
    }
    let vlm_state = workflows_overview
        .and_then(|o| o.pointer("/vlm/state"))
        .and_then(|v| v.as_str());
    let vlm_vm_cached = reachable
        && gate_state == "ready"
        && (workflows_overview
            .and_then(|o| o.pointer("/vlm/vm_cached"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            || matches!(
                vlm_state,
                Some("cached" | "unloaded" | "sleeping" | "standby" | "ready")
            ));
    let state = ColabReadOnlyState {
        reachable: reachable || vlm_ready,
        gate_state,
        vlm_loaded: vlm_ready,
        vlm_vm_cached,
        vlm_model: workflows_overview
            .and_then(|o| o.pointer("/vlm/model"))
            .and_then(|v| v.as_str())
            .map(ToString::to_string),
        vm_cached_files,
        gpu_loaded_files,
    };
    build_colab_catalog_items_with_state(state_dir, workflows_overview, &state)
}

/// Build Colab catalog items with explicit 4-state read-only separation (`drive_verified`,
/// `vm_cached`, `gpu_loaded`, `sleeping`/`unavailable`). Never wakes Colab or consumes CU.
pub fn build_colab_catalog_items_with_state(
    state_dir: &Path,
    workflows_overview: Option<&serde_json::Value>,
    colab_state: &ColabReadOnlyState,
) -> Vec<CatalogModel> {
    let mut items = Vec::new();
    let receipt_path = state_dir.join("cache-ready.json");
    let mut saw_vlm_shards = false;
    let mut vlm_bytes: u64 = 0;
    let mut vlm_all_verified = true;
    const COLAB_DELETE_REASON: &str =
        "Colab Drive weights are read-only in Mira; unregister custom entries only";

    if let Ok(raw) = fs::read_to_string(&receipt_path)
        && let Ok(receipt) = serde_json::from_str::<DriveCacheReceipt>(&raw)
    {
        let verified_set: HashSet<&str> =
            receipt.drive.verified.iter().map(|s| s.as_str()).collect();

        for file in &receipt.drive.files {
            if !file.name.ends_with(".safetensors") {
                continue;
            }
            let bytes = file.size.parse::<u64>().unwrap_or(0);
            let verified = !file.sha256_checksum.is_empty()
                && verified_set.contains(file.sha256_checksum.as_str());

            // Group sharded Colab VLM checkpoints into one clean catalog model
            if file.name.starts_with("model-0000") || file.name == "model-mtp-extra.safetensors" {
                saw_vlm_shards = true;
                vlm_bytes = vlm_bytes.saturating_add(bytes);
                if !verified {
                    vlm_all_verified = false;
                }
                continue;
            }

            let (label, modality, role) = colab_checkpoint_meta(&file.name);
            let display_name = if label.is_empty() {
                file.name.clone()
            } else {
                label.to_string()
            };
            let size_gb = round2(bytes as f64 / 1_000_000_000.0);
            let vm_cached = colab_state.vm_cached_files.contains(&file.name);
            let gpu_loaded = colab_state.gpu_loaded_files.contains(&file.name);
            let (stage, install_state, runtime_state) = classify_colab_asset_state(
                verified,
                vm_cached,
                gpu_loaded,
                colab_state.reachable,
                &colab_state.gate_state,
            );
            let detail = match stage {
                ColabAssetStage::GpuLoaded => format!("{role} · GPU runtime loaded"),
                ColabAssetStage::VmCached => format!("{role} · Cached on Colab VM (GPU idle)"),
                ColabAssetStage::DriveVerified => {
                    format!(
                        "{role} · SHA256 Drive verified (0-CU, runtime {})",
                        runtime_state
                    )
                }
                ColabAssetStage::Sleeping => format!("{role} · Colab sleeping (0-CU)"),
                ColabAssetStage::Unavailable => format!("{role} · Colab unavailable"),
            };

            let (default_steps, default_guidance) = match file.name.as_str() {
                "minimax_h3_image_pruned_int8_convrot.safetensors" => (Some(6), Some(0.0)),
                "minimax_h3_fl2va_pruned_int8_convrot.safetensors" | "s3.safetensors" => {
                    (Some(8), Some(0.0))
                }
                _ => (None, None),
            };

            items.push(CatalogModel {
                id: format!("colab/{}", file.name),
                name: display_name,
                node: "colab".to_string(),
                modality: modality.to_string(),
                source: "colab_profile".to_string(),
                repo_or_url: file.name.clone(),
                size_gb: Some(size_gb),
                status: stage.as_str().to_string(),
                pinned: false,
                deletable: false,
                default_steps,
                default_guidance,
                detail,
                format: Some("safetensors".to_string()),
                logical_size_gb: Some(size_gb),
                reclaimable_gb: Some(0.0),
                install_state: Some(install_state.to_string()),
                runtime_state: Some(runtime_state.to_string()),
                can_delete_files: Some(false),
                delete_block_reason: Some(COLAB_DELETE_REASON.to_string()),
                offline: (!colab_state.reachable).then_some(true),
                ..Default::default()
            });
        }
    }

    // Surface the remote Colab VLM cleanly using the gate-reported model name when available
    let vlm_model_name = colab_state
        .vlm_model
        .as_deref()
        .or_else(|| {
            workflows_overview
                .and_then(|v| v.get("vlm"))
                .and_then(|v| v.get("model"))
                .and_then(|v| v.as_str())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("remote-vlm");
    let vlm_display_name = if vlm_model_name == "remote-vlm" {
        "Colab Remote VLM (128K)".to_string()
    } else {
        format!("{vlm_model_name} (VLM · 128K)")
    };
    let vlm_drive_verified = saw_vlm_shards && vlm_all_verified;
    let (vlm_stage, vlm_install_state, vlm_runtime_state) = classify_colab_asset_state(
        vlm_drive_verified,
        colab_state.vlm_vm_cached,
        colab_state.vlm_loaded,
        colab_state.reachable,
        &colab_state.gate_state,
    );
    // Keep legacy "loaded" status when GPU VLM is actively ready for backward compatibility.
    let vlm_status = match vlm_stage {
        ColabAssetStage::GpuLoaded => "loaded",
        other => other.as_str(),
    };
    let vlm_size_gb = if saw_vlm_shards {
        Some(round2(vlm_bytes as f64 / 1_000_000_000.0))
    } else {
        None
    };
    let vlm_detail = match vlm_stage {
        ColabAssetStage::GpuLoaded => "Remote VLM · GPU runtime loaded".to_string(),
        ColabAssetStage::VmCached => "Remote VLM · Cached on Colab VM (GPU idle)".to_string(),
        ColabAssetStage::DriveVerified => {
            format!(
                "On-demand Remote VLM · SHA256 Drive verified (0-CU, runtime {})",
                vlm_runtime_state
            )
        }
        ColabAssetStage::Sleeping => "On-demand Remote VLM · Colab sleeping (0-CU)".to_string(),
        ColabAssetStage::Unavailable => "On-demand Remote VLM · Colab unavailable".to_string(),
    };
    items.push(CatalogModel {
        id: format!("colab/{vlm_model_name}"),
        name: vlm_display_name,
        node: "colab".to_string(),
        modality: "chat".to_string(),
        source: "colab_profile".to_string(),
        repo_or_url: vlm_model_name.to_string(),
        size_gb: vlm_size_gb,
        status: vlm_status.to_string(),
        pinned: false,
        deletable: false,
        default_steps: None,
        default_guidance: None,
        detail: vlm_detail,
        logical_size_gb: vlm_size_gb,
        reclaimable_gb: Some(0.0),
        supports_vision: Some(true),
        vision_status: Some("ready".to_string()),
        install_state: Some(vlm_install_state.to_string()),
        runtime_state: Some(vlm_runtime_state.to_string()),
        can_delete_files: Some(false),
        delete_block_reason: Some(COLAB_DELETE_REASON.to_string()),
        offline: (!colab_state.reachable).then_some(true),
        ..Default::default()
    });

    // If cache-ready.json was absent, surface workflows from /_gate/profiles so Colab catalog is never empty
    if items.len() <= 1
        && let Some(wfs) = workflows_overview
            .and_then(|v| v.get("workflows"))
            .and_then(|v| v.as_array())
    {
        for wf in wfs {
            let Some(id) = wf.get("id").and_then(|v| v.as_str()) else {
                continue;
            };
            let title = wf
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or(id)
                .to_string();
            let size_gb = wf.get("size_gb").and_then(|v| v.as_f64()).map(round2);
            let modality = if id.starts_with("image") {
                "image"
            } else if id.starts_with("video") {
                "video"
            } else {
                "chat"
            };
            let (wf_stage, wf_install, wf_runtime) = classify_colab_asset_state(
                false,
                colab_state.vm_cached_files.contains(id),
                colab_state.gpu_loaded_files.contains(id),
                colab_state.reachable,
                &colab_state.gate_state,
            );
            items.push(CatalogModel {
                id: format!("colab/{id}"),
                name: title,
                node: "colab".to_string(),
                modality: modality.to_string(),
                source: "colab_profile".to_string(),
                repo_or_url: id.to_string(),
                size_gb,
                status: wf_stage.as_str().to_string(),
                pinned: false,
                deletable: false,
                default_steps: None,
                default_guidance: None,
                detail: format!("Colab profile workflow ({})", wf_stage.as_str()),
                logical_size_gb: size_gb,
                reclaimable_gb: Some(0.0),
                install_state: Some(wf_install.to_string()),
                runtime_state: Some(wf_runtime.to_string()),
                can_delete_files: Some(false),
                delete_block_reason: Some(COLAB_DELETE_REASON.to_string()),
                offline: (!colab_state.reachable).then_some(true),
                ..Default::default()
            });
        }
    }

    items
}

fn wsl_report_to_catalog_for_node(
    node_id: &str,
    report: &WslCacheReport,
    offline: bool,
    last_updated: Option<&str>,
    last_error: Option<&str>,
) -> Vec<CatalogModel> {
    report
        .entries
        .iter()
        .map(|entry| {
            let repo =
                normalize_cache_key_to_repo(&entry.name).unwrap_or_else(|| entry.name.clone());
            let short_name = derive_display_name(&repo);
            let modality = infer_modality_from_name(&repo);
            let base_source = if entry.name.starts_with("modelscope/") {
                format!("{node_id} cache (ModelScope)")
            } else {
                format!("{node_id} cache (HuggingFace)")
            };
            let detail = if offline {
                match last_updated {
                    Some(ts) => format!("{base_source} · offline (cached {ts})"),
                    None => format!("{base_source} · offline (cached inventory)"),
                }
            } else {
                base_source
            };
            let size_gb = entry
                .size_bytes
                .map(|b| round2(b as f64 / (1024.0 * 1024.0 * 1024.0)))
                .unwrap_or_else(|| round2(entry.size_mb / 1024.0));
            let assets = entry.path.as_ref().map(|p| {
                vec![serde_json::json!({
                    "role": "target",
                    "path": p,
                    "canonical_path": p,
                    "size_bytes": entry.size_bytes.unwrap_or((entry.size_mb * 1024.0 * 1024.0) as u64),
                    "is_symlink": false,
                    "shared_by": [],
                })]
            });
            CatalogModel {
                id: repo.clone(),
                name: short_name,
                node: node_id.to_string(),
                modality: modality.to_string(),
                source: "cached".to_string(),
                repo_or_url: repo,
                size_gb: Some(size_gb),
                status: if offline {
                    "offline".to_string()
                } else {
                    "cached".to_string()
                },
                pinned: false,
                deletable: !offline,
                default_steps: None,
                default_guidance: None,
                detail,
                logical_size_gb: Some(size_gb),
                reclaimable_gb: Some(size_gb),
                install_state: Some(if offline {
                    "unavailable".to_string()
                } else {
                    "installed".to_string()
                }),
                runtime_state: Some(if offline {
                    "stopped".to_string()
                } else {
                    "ready".to_string()
                }),
                can_delete_files: Some(!offline),
                delete_block_reason: offline
                    .then(|| format!("Remote node '{node_id}' is offline; cannot delete files")),
                last_error: offline.then(|| last_error.map(ToString::to_string)).flatten(),
                offline: offline.then_some(true),
                last_updated: last_updated.map(ToString::to_string),
                assets,
                ..Default::default()
            }
        })
        .collect()
}

/// Query filesystem `(free_gb, total_gb)` for `path` (or nearest existing ancestor) via `statvfs`.
pub fn disk_usage_for_path(path: &Path) -> Option<(f64, f64)> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let mut probe = path.to_path_buf();
        while !probe.exists() {
            if !probe.pop() {
                return None;
            }
        }
        let c_path = CString::new(probe.as_os_str().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut st) };
        if rc != 0 {
            return None;
        }
        let frsize = if st.f_frsize > 0 {
            st.f_frsize as f64
        } else {
            st.f_bsize as f64
        };
        let total_gb = round2((st.f_blocks as f64 * frsize) / (1024.0 * 1024.0 * 1024.0));
        let free_gb = round2((st.f_bavail as f64 * frsize) / (1024.0 * 1024.0 * 1024.0));
        Some((free_gb, total_gb))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum InodeKey {
    #[cfg(unix)]
    DevIno(u64, u64),
    #[cfg(not(unix))]
    Path(String),
}

fn inode_key_for(path: &Path, meta: &fs::Metadata) -> InodeKey {
    #[cfg(unix)]
    {
        let _ = path;
        use std::os::unix::fs::MetadataExt;
        InodeKey::DevIno(meta.dev(), meta.ino())
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        InodeKey::Path(
            fs::canonicalize(path)
                .unwrap_or_else(|_| path.to_path_buf())
                .to_string_lossy()
                .into_owned(),
        )
    }
}

fn file_mtime_nanos(meta: &fs::Metadata) -> i128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
struct RawAssetItem {
    role: String,
    path: PathBuf,
    canonical_path: PathBuf,
    inode: Option<InodeKey>,
    size_bytes: u64,
    mtime_nanos: i128,
    is_symlink: bool,
    /// True if deleting this model should unlink the symlink itself rather than delete the target file.
    unlink_only: bool,
    /// True if this component belongs to a shared/companion resource (e.g. external mmproj or family draft dir).
    force_shared: bool,
}

#[derive(Debug, Clone, Default)]
struct MacModelAssetInfo {
    logical_size_bytes: u64,
    reclaimable_bytes: u64,
    assets_json: Vec<serde_json::Value>,
    files_to_delete: Vec<(CatalogDeleteFileEntry, i128)>,
    shared_kept_files: Vec<CatalogDeleteFileEntry>,
    mmproj_shared: bool,
    all_delete_targets_in_authorized_roots: bool,
    outside_paths: Vec<String>,
}

fn collect_gguf_target_files(target_path: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let Some(name) = target_path.file_name().and_then(|n| n.to_str()) else {
        if target_path.exists() {
            files.push(target_path.to_path_buf());
        }
        return files;
    };
    if let Some((split_stem, _, split_total)) = parse_split_gguf_name(name)
        && let Some(parent) = target_path.parent()
        && let Ok(entries) = fs::read_dir(parent)
    {
        for ent in entries.flatten() {
            let fname = ent.file_name().to_string_lossy().into_owned();
            if let Some((other_stem, _, other_total)) = parse_split_gguf_name(&fname)
                && other_stem == split_stem
                && other_total == split_total
            {
                files.push(ent.path());
            }
        }
        files.sort();
    }
    if files.is_empty() && (target_path.exists() || fs::symlink_metadata(target_path).is_ok()) {
        files.push(target_path.to_path_buf());
    }
    files
}

fn classify_dir_file_role(file_name: &str) -> &'static str {
    let lower = file_name.to_ascii_lowercase();
    if lower.contains("lora") || lower.contains("adapter") {
        "lora"
    } else if lower.contains("tokenizer")
        || lower == "vocab.json"
        || lower == "merges.txt"
        || lower == "special_tokens_map.json"
    {
        "tokenizer"
    } else if lower.contains("mmproj") {
        "mmproj"
    } else {
        "target"
    }
}

fn collect_dir_assets(
    dir: &Path,
    role_override: Option<&str>,
    force_shared: bool,
    max_depth: usize,
    out: &mut Vec<RawAssetItem>,
) {
    let Ok(root_sym) = fs::symlink_metadata(dir) else {
        return;
    };
    let root_is_symlink = root_sym.file_type().is_symlink();
    let canonical_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    if root_is_symlink {
        out.push(RawAssetItem {
            role: "wrapper_link".to_string(),
            path: dir.to_path_buf(),
            canonical_path: canonical_dir.clone(),
            inode: None,
            size_bytes: 0,
            mtime_nanos: file_mtime_nanos(&root_sym),
            is_symlink: true,
            unlink_only: true,
            force_shared: false,
        });
    }

    let mut stack: Vec<(PathBuf, usize)> = vec![(dir.to_path_buf(), 0)];
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    while let Some((cur, depth)) = stack.pop() {
        let canon_cur = fs::canonicalize(&cur).unwrap_or_else(|_| cur.clone());
        if !visited_dirs.insert(canon_cur) {
            continue;
        }
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for ent in entries.flatten() {
            let p = ent.path();
            let Ok(sym_meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            let is_symlink = sym_meta.file_type().is_symlink();
            let resolved_meta = if is_symlink {
                fs::metadata(&p).ok()
            } else {
                Some(sym_meta.clone())
            };
            let Some(real_meta) = resolved_meta else {
                continue;
            };
            if real_meta.is_dir() {
                if depth < max_depth {
                    stack.push((p, depth + 1));
                }
                continue;
            }
            if !real_meta.is_file() {
                continue;
            }
            let fname = ent.file_name().to_string_lossy().into_owned();
            let role = role_override
                .unwrap_or_else(|| classify_dir_file_role(&fname))
                .to_string();
            let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            let inode = Some(inode_key_for(&canon, &real_meta));
            // If either the directory itself is a symlink OR this file is a symlink pointing
            // to a target file outside the model dir, never delete the target file directly via
            // symlink traversal — only unlink the wrapper symlink if appropriate.
            let target_outside_dir = !canon.starts_with(&canonical_dir);
            let unlink_only = is_symlink && target_outside_dir;
            out.push(RawAssetItem {
                role,
                path: p,
                canonical_path: canon,
                inode,
                size_bytes: real_meta.len(),
                mtime_nanos: file_mtime_nanos(&real_meta),
                is_symlink: is_symlink || root_is_symlink,
                unlink_only,
                force_shared: force_shared || root_is_symlink,
            });
        }
    }
}

fn collect_single_file_asset(
    path: &Path,
    role: &str,
    force_shared: bool,
    out: &mut Vec<RawAssetItem>,
) {
    let Ok(sym_meta) = fs::symlink_metadata(path) else {
        return;
    };
    let is_symlink = sym_meta.file_type().is_symlink();
    let Ok(real_meta) = fs::metadata(path) else {
        return;
    };
    if !real_meta.is_file() {
        return;
    }
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    out.push(RawAssetItem {
        role: role.to_string(),
        path: path.to_path_buf(),
        canonical_path: canon.clone(),
        inode: Some(inode_key_for(&canon, &real_meta)),
        size_bytes: real_meta.len(),
        mtime_nanos: file_mtime_nanos(&real_meta),
        is_symlink,
        unlink_only: is_symlink,
        force_shared,
    });
}

fn collect_model_raw_assets_from_spec(spec: &ModelSpec) -> Vec<RawAssetItem> {
    let mut items = Vec::new();
    let model_path = PathBuf::from(&spec.model_dir);
    let model_parent = model_path.parent().and_then(|p| fs::canonicalize(p).ok());

    if spec.format.eq_ignore_ascii_case("gguf") || model_path.is_file() {
        for f in collect_gguf_target_files(&model_path) {
            collect_single_file_asset(&f, "target", false, &mut items);
        }
    } else if model_path.exists() || fs::symlink_metadata(&model_path).is_ok() {
        collect_dir_assets(&model_path, None, false, 4, &mut items);
    }

    if let Some(ref mmproj) = spec.mmproj_path {
        let mm_path = PathBuf::from(mmproj);
        let mm_parent = mm_path.parent().and_then(|p| fs::canonicalize(p).ok());
        let is_external = spec.vision_status == "shared_mmproj"
            || (model_parent.is_some() && mm_parent.is_some() && model_parent != mm_parent);
        collect_single_file_asset(&mm_path, "mmproj", is_external, &mut items);
    }

    if let Some(ref draft) = spec.draft_dir {
        let d_path = PathBuf::from(draft);
        // Draft checkpoints (like Muse-Glimmer-1.5-30B-assistant) live in a separate directory
        // shared by the family; always mark force_shared so deleting a main model keeps draft intact.
        collect_dir_assets(&d_path, Some("draft"), true, 3, &mut items);
    }

    items
}

fn is_path_within_authorized_roots(path: &Path, authorized_roots: &[PathBuf]) -> bool {
    if authorized_roots.is_empty() {
        return false;
    }
    // For symlinks, check the symlink's parent directory (never follow a malicious symlink outside).
    let check_path = match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => path
            .parent()
            .and_then(|p| fs::canonicalize(p).ok())
            .map(|parent| path.file_name().map(|n| parent.join(n)).unwrap_or(parent)),
        _ => fs::canonicalize(path).ok(),
    };
    let Some(resolved) = check_path else {
        return false;
    };
    authorized_roots
        .iter()
        .any(|root| resolved.starts_with(root) && resolved != *root && resolved != Path::new("/"))
}

fn inspect_mac_asset_graph(
    specs: &BTreeMap<String, ModelSpec>,
    mac_mlx_cache_dir: &Path,
    custom_entries: &[CustomModelEntry],
    authorized_roots: &[PathBuf],
) -> HashMap<String, MacModelAssetInfo> {
    let mut raw_by_model: BTreeMap<String, Vec<RawAssetItem>> = BTreeMap::new();

    for (id, spec) in specs {
        raw_by_model.insert(id.clone(), collect_model_raw_assets_from_spec(spec));
    }

    // Include Mac MLX cached models in the same inode reference graph
    let ms_models = mac_mlx_cache_dir.join("modelscope").join("models");
    if ms_models.is_dir()
        && let Ok(owners) = fs::read_dir(&ms_models)
    {
        for owner_ent in owners.flatten() {
            let owner_path = owner_ent.path();
            if !owner_path.is_dir() {
                continue;
            }
            let owner_name = owner_ent.file_name().to_string_lossy().to_string();
            if owner_name.starts_with('.') || owner_name.contains("--") {
                continue;
            }
            if let Ok(repos) = fs::read_dir(&owner_path) {
                for repo_ent in repos.flatten() {
                    let repo_path = repo_ent.path();
                    if !repo_path.is_dir() {
                        continue;
                    }
                    let repo_name = repo_ent.file_name().to_string_lossy().to_string();
                    if repo_name.starts_with('.') {
                        continue;
                    }
                    let id = format!("{owner_name}/{repo_name}");
                    if raw_by_model.contains_key(&id) {
                        continue;
                    }
                    let mut items = Vec::new();
                    collect_dir_assets(&repo_path, None, false, 4, &mut items);
                    let mirror = ms_models.join(format!("{owner_name}--{repo_name}"));
                    if mirror.is_dir() {
                        collect_dir_assets(&mirror, None, false, 4, &mut items);
                    }
                    raw_by_model.insert(id, items);
                }
            }
        }
    }
    let hf_hub = mac_mlx_cache_dir.join("hf").join("hub");
    if hf_hub.is_dir()
        && let Ok(entries) = fs::read_dir(&hf_hub)
    {
        for ent in entries.flatten() {
            let path = ent.path();
            if !path.is_dir() {
                continue;
            }
            let dir_name = ent.file_name().to_string_lossy().to_string();
            if !dir_name.starts_with("models--") {
                continue;
            }
            let id = normalize_cache_key_to_repo(&dir_name).unwrap_or(dir_name);
            if raw_by_model.contains_key(&id) {
                continue;
            }
            let mut items = Vec::new();
            collect_dir_assets(&path, None, false, 5, &mut items);
            raw_by_model.insert(id, items);
        }
    }

    // Include locally imported managed paths
    for entry in custom_entries {
        if entry.node != "mac_local" {
            continue;
        }
        let Some(ref managed) = entry.managed_path else {
            continue;
        };
        if raw_by_model.contains_key(&entry.id) {
            continue;
        }
        let p = PathBuf::from(managed);
        let mut items = Vec::new();
        if p.is_file() {
            for f in collect_gguf_target_files(&p) {
                collect_single_file_asset(&f, "target", false, &mut items);
            }
        } else if p.exists() || fs::symlink_metadata(&p).is_ok() {
            collect_dir_assets(&p, None, false, 4, &mut items);
        }
        if !items.is_empty() {
            raw_by_model.insert(entry.id.clone(), items);
        }
    }

    // Count global inode references across all Mac models
    let mut inode_owners: HashMap<InodeKey, Vec<String>> = HashMap::new();
    for (model_id, items) in &raw_by_model {
        let mut seen_for_model: HashSet<InodeKey> = HashSet::new();
        for item in items {
            if let Some(ref key) = item.inode
                && seen_for_model.insert(key.clone())
            {
                inode_owners
                    .entry(key.clone())
                    .or_default()
                    .push(model_id.clone());
            }
        }
    }

    let mut result = HashMap::new();
    for (model_id, items) in &raw_by_model {
        let mut logical_seen: HashSet<InodeKey> = HashSet::new();
        let mut logical_size_bytes: u64 = 0;
        let mut reclaim_seen: HashSet<InodeKey> = HashSet::new();
        let mut reclaimable_bytes: u64 = 0;
        let mut assets_json = Vec::new();
        let mut files_to_delete = Vec::new();
        let mut shared_kept_files = Vec::new();
        let mut mmproj_shared = false;
        let mut outside_paths = Vec::new();

        for item in items {
            let shared_by: Vec<String> = item
                .inode
                .as_ref()
                .and_then(|k| inode_owners.get(k))
                .map(|owners| owners.iter().filter(|o| *o != model_id).cloned().collect())
                .unwrap_or_default();

            let is_shared = !shared_by.is_empty() || item.force_shared;
            if item.role == "mmproj" && is_shared {
                mmproj_shared = true;
            }

            // Logical size: deduplicated target + mmproj + tokenizer + lora (excludes separate shared draft dir)
            if item.role != "draft"
                && item.role != "wrapper_link"
                && let Some(ref key) = item.inode
                && logical_seen.insert(key.clone())
            {
                logical_size_bytes = logical_size_bytes.saturating_add(item.size_bytes);
            }

            let path_str = item.path.to_string_lossy().into_owned();
            let canon_str = item.canonical_path.to_string_lossy().into_owned();

            assets_json.push(serde_json::json!({
                "role": item.role,
                "path": path_str,
                "canonical_path": canon_str,
                "size_bytes": item.size_bytes,
                "is_symlink": item.is_symlink,
                "shared_by": shared_by,
            }));

            let file_entry = CatalogDeleteFileEntry {
                path: path_str.clone(),
                canonical_path: canon_str.clone(),
                role: item.role.clone(),
                size_bytes: if item.unlink_only { 0 } else { item.size_bytes },
                is_symlink: item.is_symlink,
                shared_by: shared_by.clone(),
            };

            if item.unlink_only {
                // Wrapper symlink (dir symlink or symlink to external weights):
                // Deleting the wrapper unlinks ONLY the symlink (0 reclaimed bytes) and keeps the target!
                if !is_path_within_authorized_roots(&item.path, authorized_roots) {
                    outside_paths.push(path_str.clone());
                } else {
                    files_to_delete.push((file_entry, item.mtime_nanos));
                }
                if item.role != "wrapper_link" {
                    shared_kept_files.push(CatalogDeleteFileEntry {
                        path: canon_str.clone(),
                        canonical_path: canon_str,
                        role: item.role.clone(),
                        size_bytes: item.size_bytes,
                        is_symlink: false,
                        shared_by,
                    });
                }
            } else if is_shared {
                shared_kept_files.push(file_entry);
            } else {
                if !is_path_within_authorized_roots(&item.path, authorized_roots) {
                    outside_paths.push(path_str.clone());
                } else {
                    if let Some(ref key) = item.inode
                        && reclaim_seen.insert(key.clone())
                    {
                        reclaimable_bytes = reclaimable_bytes.saturating_add(item.size_bytes);
                    }
                    files_to_delete.push((file_entry, item.mtime_nanos));
                }
            }
        }

        // Deduplicate shared_kept_files by canonical_path
        let mut seen_kept: HashSet<String> = HashSet::new();
        shared_kept_files.retain(|f| seen_kept.insert(f.canonical_path.clone()));

        files_to_delete.sort_by(|a, b| a.0.path.cmp(&b.0.path));
        shared_kept_files.sort_by(|a, b| a.canonical_path.cmp(&b.canonical_path));

        result.insert(
            model_id.clone(),
            MacModelAssetInfo {
                logical_size_bytes,
                reclaimable_bytes,
                assets_json,
                files_to_delete,
                shared_kept_files,
                mmproj_shared,
                all_delete_targets_in_authorized_roots: outside_paths.is_empty(),
                outside_paths,
            },
        );
    }

    result
}

fn collect_authorized_mac_roots(
    store: &CatalogStore,
    cfg: Option<&MiraConfig>,
    extra_managed_path: Option<&str>,
) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_root = |p: PathBuf| {
        if let Ok(c) = fs::canonicalize(&p)
            && c != Path::new("/")
            && !roots.contains(&c)
        {
            roots.push(c);
        }
    };
    if let Some(c) = cfg {
        push_root(expand_tilde(&c.llm.models_root));
        push_root(expand_tilde(&c.llm.hf_cache));
    } else {
        push_root(expand_tilde("~/models"));
        push_root(expand_tilde("~/dev/models"));
        push_root(expand_tilde("~/.cache/huggingface/hub"));
    }
    push_root(store.mac_mlx_cache_dir().to_path_buf());
    if let Some(managed) = extra_managed_path {
        let mp = PathBuf::from(managed);
        if let Some(parent) = mp.parent()
            && let Ok(c) = fs::canonicalize(parent)
            && c != Path::new("/")
            && Some(c.as_path()) != std::env::var_os("HOME").map(PathBuf::from).as_deref()
            && !roots.contains(&c)
        {
            roots.push(c);
        }
    }
    roots
}

/// Build the unified live model inventory across `mac_local`, all enabled `remote_ssh` nodes,
/// `colab` (4-state read-only, 0-CU), external OpenAI-compatible providers, and user `custom`/`imported` models.
pub async fn build_unified_catalog(
    store: &CatalogStore,
    arbiter: &Arbiter,
    wsl: &WslRunner,
    colab: &ColabClient,
    refresh_wsl: bool,
) -> CatalogResponse {
    build_unified_catalog_with_context(store, arbiter, wsl, colab, None, None, refresh_wsl).await
}

pub async fn build_unified_catalog_with_context(
    store: &CatalogStore,
    arbiter: &Arbiter,
    wsl: &WslRunner,
    colab: &ColabClient,
    jobs: Option<&JobRegistry>,
    cfg: Option<&MiraConfig>,
    refresh_wsl: bool,
) -> CatalogResponse {
    let custom_entries = store.list_custom().unwrap_or_default();
    let mac_cache_dir = store.mac_mlx_cache_dir().to_path_buf();
    let default_model_id = cfg
        .and_then(|c| c.llm.default_model.clone())
        .or_else(|| arbiter.default_model_cached());
    let authorized_mac_roots = collect_authorized_mac_roots(store, cfg, None);
    let mac_models_root = cfg
        .map(|c| expand_tilde(&c.llm.models_root))
        .unwrap_or_else(|| expand_tilde("~/models"));

    let active_jobs = jobs.map(|j| j.list_summaries()).unwrap_or_default();
    let active_jobs_mac = active_jobs.clone();
    let custom_for_mac = custom_entries.clone();

    let mac_fut = async move {
        let splash_snaps = arbiter.model_snapshots(false).await;
        let (specs_map, _) = arbiter.current_specs();
        tokio::task::spawn_blocking(move || {
            let asset_graph = inspect_mac_asset_graph(
                &specs_map,
                &mac_cache_dir,
                &custom_for_mac,
                &authorized_mac_roots,
            );
            let mut local_models: Vec<CatalogModel> = Vec::with_capacity(splash_snaps.len() + 8);
            for snap in splash_snaps {
                let asset_info = asset_graph.get(&snap.model_id);
                let logical_bytes = asset_info
                    .map(|a| a.logical_size_bytes)
                    .filter(|&b| b > 0)
                    .or(snap.size_bytes);
                let logical_gb = logical_bytes
                    .filter(|&b| b > 0)
                    .map(|b| round2(b as f64 / (1024.0 * 1024.0 * 1024.0)));
                let reclaimable_gb = asset_info
                    .map(|a| round2(a.reclaimable_bytes as f64 / (1024.0 * 1024.0 * 1024.0)));
                let size_gb = logical_gb.or_else(|| {
                    let dir_path = PathBuf::from(&snap.model_dir);
                    if dir_path.is_dir() {
                        let bytes = dir_size_bytes(&dir_path, 2);
                        (bytes > 0).then(|| round2(bytes as f64 / (1024.0 * 1024.0 * 1024.0)))
                    } else if let Ok(meta) = fs::metadata(&dir_path)
                        && meta.is_file()
                        && meta.len() > 0
                    {
                        Some(round2(meta.len() as f64 / (1024.0 * 1024.0 * 1024.0)))
                    } else {
                        None
                    }
                });

                let mmproj_shared = snap.vision_status == "shared_mmproj"
                    || asset_info.is_some_and(|a| a.mmproj_shared);
                let is_default = default_model_id.as_deref() == Some(snap.model_id.as_str());
                let has_active_job = active_jobs_mac.iter().any(|j| {
                    is_active_status(&j.status) && j.node == "mac_local" && j.model == snap.model_id
                });
                let in_roots = asset_info.is_some_and(|a| a.all_delete_targets_in_authorized_roots);

                let delete_block_reason = if is_default {
                    Some("Default model: switch default model before deleting".to_string())
                } else if snap.pinned {
                    Some("Pinned model: unpin before deleting".to_string())
                } else if snap.inflight > 0 {
                    Some("Model has active in-flight requests".to_string())
                } else if has_active_job {
                    Some("Model has an active job running".to_string())
                } else if snap.state == ResidencyState::Loaded {
                    Some("Model is loaded in memory: release before deleting files".to_string())
                } else if !in_roots {
                    Some("Model files are outside authorized roots".to_string())
                } else {
                    None
                };
                let can_delete_files = delete_block_reason.is_none();

                let backend = snap.backend_version.as_deref().unwrap_or("Splash");
                let fmt_quant = match snap.quantization.as_deref() {
                    Some(q) => format!("{} {}", snap.format.to_ascii_uppercase(), q),
                    None => snap.format.to_ascii_uppercase(),
                };
                let cap_str = if snap.supports_vision && snap.supports_video {
                    if mmproj_shared {
                        "Vision+Video (Shared mmproj)"
                    } else {
                        "Vision+Video"
                    }
                } else if snap.supports_vision {
                    if mmproj_shared {
                        "Vision (Shared mmproj)"
                    } else {
                        "Vision"
                    }
                } else {
                    match snap.vision_status.as_str() {
                        "missing_mmproj" => "Text only (no mmproj)",
                        "mmproj_incomplete" => "Text only (mmproj incomplete)",
                        "incompatible_mmproj" => "Text only (incompatible mmproj)",
                        _ => "Text only",
                    }
                };
                let draft_str = if snap.draft_status == "ready" {
                    match snap.draft_kind.as_deref() {
                        Some(k) => format!("Draft {k}"),
                        None => "Draft ready".to_string(),
                    }
                } else {
                    "No draft".to_string()
                };
                let runtime_state = match snap.state {
                    ResidencyState::Loaded => "loaded",
                    ResidencyState::Released => "released",
                    ResidencyState::Stopped => "stopped",
                    _ => snap.state.as_str(),
                };
                local_models.push(CatalogModel {
                    id: snap.model_id.clone(),
                    name: snap.model_id.clone(),
                    node: "mac_local".to_string(),
                    modality: "chat".to_string(),
                    source: "discovered".to_string(),
                    repo_or_url: snap.model_dir,
                    size_gb,
                    status: snap.state.as_str().to_string(),
                    pinned: snap.pinned,
                    deletable: can_delete_files,
                    default_steps: None,
                    default_guidance: None,
                    detail: format!(
                        "{backend} · {} · {fmt_quant} · {cap_str} · {draft_str} · max {}",
                        snap.family, snap.max_memory
                    ),
                    format: Some(snap.format),
                    quantization: snap.quantization,
                    backend_version: snap.backend_version,
                    logical_size_gb: logical_gb,
                    reclaimable_gb,
                    supports_vision: Some(snap.supports_vision),
                    supports_video: Some(snap.supports_video),
                    vision_status: Some(if mmproj_shared && snap.supports_vision {
                        "shared_mmproj".to_string()
                    } else {
                        snap.vision_status
                    }),
                    mmproj_shared: Some(mmproj_shared),
                    draft_status: Some(snap.draft_status),
                    draft_kind: snap.draft_kind,
                    install_state: Some("installed".to_string()),
                    runtime_state: Some(runtime_state.to_string()),
                    can_delete_files: Some(can_delete_files),
                    delete_block_reason,
                    assets: asset_info
                        .filter(|a| !a.assets_json.is_empty())
                        .map(|a| a.assets_json.clone()),
                    ..Default::default()
                });
            }
            local_models.extend(scan_mac_mlx_cache(&mac_cache_dir));
            let mac_disk = disk_usage_for_path(&mac_models_root)
                .or_else(|| disk_usage_for_path(&mac_cache_dir));
            (local_models, mac_disk)
        })
        .await
        .unwrap_or_default()
    };

    let ssh_nodes = wsl.enabled_ssh_nodes();
    let ssh_fut = async move {
        let mut all_ssh_models: Vec<CatalogModel> = Vec::new();
        let mut ssh_node_meta: Vec<(String, Option<WslCacheReport>, bool, Option<String>)> =
            Vec::new();

        let primary_ssh_id = ssh_nodes
            .iter()
            .find(|(id, _)| id == "wsl_cuda")
            .or_else(|| ssh_nodes.first())
            .map(|(id, _)| id.clone());

        let futs = ssh_nodes.iter().map(|(node_id, _)| {
            let nid = node_id.clone();
            let is_primary = primary_ssh_id.as_deref() == Some(node_id.as_str());
            async move {
                if refresh_wsl {
                    match wsl.inspect_cache_for_node(Some(&nid), false).await {
                        Ok(report) => {
                            let ts = report.last_updated.clone();
                            (nid, Some(report), false, ts, None)
                        }
                        Err(err) => {
                            let cached = wsl.cached_report_for_node(&nid);
                            let (rep, ts) = match cached {
                                Some(snap) => (snap.report, snap.last_updated),
                                None if is_primary => {
                                    let r = wsl.cached_cache_report();
                                    let t = r.as_ref().and_then(|x| x.last_updated.clone());
                                    (r, t)
                                }
                                None => (None, None),
                            };
                            (nid, rep, true, ts, Some(err.to_string()))
                        }
                    }
                } else {
                    match wsl.cached_report_for_node(&nid) {
                        Some(snap) => (
                            nid,
                            snap.report,
                            snap.offline,
                            snap.last_updated,
                            snap.last_error,
                        ),
                        None if is_primary => {
                            let rep = wsl.cached_cache_report();
                            let ts = rep.as_ref().and_then(|x| x.last_updated.clone());
                            let offline = rep.as_ref().and_then(|x| x.offline).unwrap_or(false);
                            (nid, rep, offline, ts, None)
                        }
                        None => (nid, None, false, None, None),
                    }
                }
            }
        });

        let results = futures_util::future::join_all(futs).await;
        for (node_id, report_opt, offline, last_updated, last_err) in results {
            if let Some(ref report) = report_opt {
                all_ssh_models.extend(wsl_report_to_catalog_for_node(
                    &node_id,
                    report,
                    offline,
                    last_updated.as_deref(),
                    last_err.as_deref(),
                ));
            }
            if primary_ssh_id.as_deref() == Some(node_id.as_str()) {
                for (id, name, modality, size_gb, steps, detail) in [
                    (
                        "wsl/minimax-h3-image",
                        "MiniMax-H3-Image Q4_K_M (WSL)",
                        "image",
                        10.78,
                        6,
                        "WSL RTX GGUF · 6步 · 参考人像编辑推荐",
                    ),
                    (
                        "wsl/minimax-h3-video",
                        "MiniMax-H3-Video Q4_K (WSL)",
                        "video",
                        10.64,
                        8,
                        "WSL RTX GGUF · 8步 Turbo 音画同步 (T2V/I2V)",
                    ),
                    (
                        "wsl/minimax-h3-ref2v",
                        "MiniMax-H3-Ref2VA Q4_K (WSL)",
                        "video",
                        10.64,
                        4,
                        "WSL RTX GGUF · 4步 Turbo 多参考图角色一致有声视频",
                    ),
                    (
                        "wsl/sulphur-3",
                        "Sulphur-3 Q4_K_M (WSL)",
                        "video",
                        10.77,
                        8,
                        "WSL RTX GGUF · 8步 Turbo 社区音画同步视频 (T2V/I2V)",
                    ),
                ] {
                    if !all_ssh_models
                        .iter()
                        .any(|m| m.node == node_id && m.id == id)
                    {
                        all_ssh_models.push(CatalogModel {
                            id: id.to_string(),
                            name: name.to_string(),
                            node: node_id.clone(),
                            modality: modality.to_string(),
                            source: "builtin".to_string(),
                            repo_or_url: id.to_string(),
                            size_gb: Some(size_gb),
                            status: if offline {
                                "offline".to_string()
                            } else {
                                "available".to_string()
                            },
                            pinned: false,
                            deletable: false,
                            default_steps: Some(steps),
                            default_guidance: Some(1.0),
                            detail: detail.to_string(),
                            logical_size_gb: Some(size_gb),
                            reclaimable_gb: Some(0.0),
                            install_state: Some(if offline {
                                "unavailable".to_string()
                            } else {
                                "remote".to_string()
                            }),
                            runtime_state: Some(if offline {
                                "stopped".to_string()
                            } else {
                                "ready".to_string()
                            }),
                            can_delete_files: Some(false),
                            delete_block_reason: Some(
                                "Built-in workflow model; cannot delete files directly".to_string(),
                            ),
                            offline: offline.then_some(true),
                            last_updated: last_updated.clone(),
                            ..Default::default()
                        });
                    }
                }
            }
            ssh_node_meta.push((node_id, report_opt, offline, last_updated));
        }

        (all_ssh_models, ssh_node_meta)
    };

    let colab_enabled = colab.is_enabled();
    let colab_fut = async move {
        if !colab_enabled {
            return (Vec::new(), 0.0);
        }
        let base_url = colab.base_url().unwrap_or_default();
        let overview = if !base_url.is_empty()
            && let Some(cached) = store.cached_colab_overview(&base_url)
        {
            cached
        } else {
            let fresh = colab.workflows_overview().await;
            if !base_url.is_empty() {
                store.set_cached_colab_overview(base_url, fresh.clone());
            }
            fresh
        };
        let colab_state = colab.read_only_state_snapshot(Some(&overview));
        let state_dir = colab.state_dir();
        tokio::task::spawn_blocking(move || {
            let items =
                build_colab_catalog_items_with_state(&state_dir, Some(&overview), &colab_state);
            let used_gb = colab_drive_used_gb(&state_dir);
            (items, used_gb)
        })
        .await
        .unwrap_or_default()
    };

    let ((mac_models, mac_disk), (ssh_models, ssh_node_meta), (colab_models, colab_used_gb)) =
        tokio::join!(mac_fut, ssh_fut, colab_fut);

    let mut models: Vec<CatalogModel> =
        Vec::with_capacity(mac_models.len() + ssh_models.len() + colab_models.len());
    models.extend(mac_models);
    models.extend(ssh_models);
    models.extend(colab_models);

    // Merge user-added custom / imported / external provider models from ~/.config/mira/models.json
    let mut index_by_key: HashMap<(String, String), usize> = HashMap::new();
    for (idx, m) in models.iter().enumerate() {
        index_by_key.insert((m.node.clone(), m.id.clone()), idx);
        index_by_key.insert((m.node.clone(), m.repo_or_url.clone()), idx);
    }

    let mut custom_count = 0usize;
    let ssh_node_ids: HashSet<String> = ssh_node_meta
        .iter()
        .map(|(id, _, _, _)| id.clone())
        .collect();

    for entry in custom_entries {
        custom_count += 1;
        let entry_source = entry.source.as_deref().unwrap_or("custom");
        let is_provider = entry_source == "provider"
            || entry.node == "external"
            || entry.endpoint_url.is_some()
            || cfg
                .and_then(|c| c.nodes.get(&entry.node))
                .and_then(|n| crate::nodes::canonical_node_kind(&n.kind))
                == Some(crate::nodes::KIND_OPENAI_PROVIDER);

        if let Some(&idx) = index_by_key
            .get(&(entry.node.clone(), entry.id.clone()))
            .or_else(|| index_by_key.get(&(entry.node.clone(), entry.repo_or_url.clone())))
        {
            let existing = &mut models[idx];
            if is_provider {
                existing.source = "provider".to_string();
                existing.can_delete_files = Some(false);
                existing.delete_block_reason =
                    Some("External provider: unregister only".to_string());
            } else if entry_source == "imported" {
                existing.source = "imported".to_string();
            } else {
                existing.source = "custom".to_string();
            }
            existing.name = entry.name;
            existing.modality = entry.modality;
            existing.deletable = true;
            existing.default_steps = entry.default_steps;
            existing.default_guidance = entry.default_guidance;
        } else if is_provider {
            let ep = entry
                .endpoint_url
                .clone()
                .unwrap_or_else(|| entry.repo_or_url.clone());
            models.push(CatalogModel {
                id: entry.id,
                name: entry.name,
                node: entry.node,
                modality: entry.modality,
                source: "provider".to_string(),
                repo_or_url: ep.clone(),
                size_gb: None,
                status: "remote".to_string(),
                pinned: false,
                deletable: true,
                default_steps: entry.default_steps,
                default_guidance: entry.default_guidance,
                detail: format!("External OpenAI-compatible provider ({ep}) · query/test only"),
                format: entry.format.or_else(|| Some("openai_api".to_string())),
                quantization: entry.quantization,
                install_state: Some("remote".to_string()),
                runtime_state: Some("ready".to_string()),
                can_delete_files: Some(false),
                delete_block_reason: Some("External provider: unregister only".to_string()),
                ..Default::default()
            });
        } else if entry_source == "imported" && entry.managed_path.is_some() {
            let mpath = entry.managed_path.clone().unwrap_or_default();
            let inspection = inspect_local_import_path(Path::new(&mpath)).ok();
            let (size_gb, install_state, last_error, assets) = match inspection {
                Some(ref insp) => {
                    let gb = round2(insp.logical_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
                    (
                        Some(gb),
                        "installed".to_string(),
                        None,
                        Some(insp.assets.clone()),
                    )
                }
                None => (
                    None,
                    "unavailable".to_string(),
                    Some(format!("Imported path unavailable: {mpath}")),
                    None,
                ),
            };
            let is_present = install_state == "installed";
            models.push(CatalogModel {
                id: entry.id,
                name: entry.name,
                node: entry.node,
                modality: entry.modality,
                source: "imported".to_string(),
                repo_or_url: mpath,
                size_gb,
                status: if is_present {
                    "stopped".to_string()
                } else {
                    "unavailable".to_string()
                },
                pinned: false,
                deletable: true,
                default_steps: entry.default_steps,
                default_guidance: entry.default_guidance,
                detail: if is_present {
                    "Imported local weights (in-place managed)".to_string()
                } else {
                    "Imported local weights (path missing or incomplete)".to_string()
                },
                format: entry
                    .format
                    .or_else(|| inspection.as_ref().map(|i| i.format.clone())),
                quantization: entry
                    .quantization
                    .or_else(|| inspection.as_ref().and_then(|i| i.quantization.clone())),
                logical_size_gb: size_gb,
                reclaimable_gb: size_gb,
                supports_vision: inspection.as_ref().map(|i| i.supports_vision),
                supports_video: inspection.as_ref().map(|i| i.supports_video),
                vision_status: inspection.as_ref().map(|i| i.vision_status.clone()),
                install_state: Some(install_state),
                runtime_state: Some("stopped".to_string()),
                can_delete_files: Some(is_present),
                delete_block_reason: (!is_present)
                    .then(|| "Imported path is missing on disk; unregister only".to_string()),
                last_error,
                assets,
                ..Default::default()
            });
        } else {
            let can_del_files = entry.node != "colab";
            models.push(CatalogModel {
                id: entry.id,
                name: entry.name,
                node: entry.node,
                modality: entry.modality,
                source: "custom".to_string(),
                repo_or_url: entry.repo_or_url,
                size_gb: None,
                status: "remote".to_string(),
                pinned: false,
                deletable: true,
                default_steps: entry.default_steps,
                default_guidance: entry.default_guidance,
                detail: "User custom model".to_string(),
                format: entry.format,
                quantization: entry.quantization,
                install_state: Some("remote".to_string()),
                runtime_state: Some("stopped".to_string()),
                can_delete_files: Some(can_del_files),
                delete_block_reason: (!can_del_files)
                    .then(|| "Colab Drive weights are read-only; unregister only".to_string()),
                ..Default::default()
            });
        }
    }

    // Reflect active download/generation jobs accurately in install_state & delete blockers
    for job in &active_jobs {
        if !is_active_status(&job.status) {
            continue;
        }
        for m in &mut models {
            let matches_model = m.node == job.node
                && (m.id == job.model
                    || m.repo_or_url == job.model
                    || normalize_cache_key_to_repo(&job.model).as_deref() == Some(m.id.as_str()));
            if matches_model {
                if job.modality == "download" {
                    m.install_state = Some("downloading".to_string());
                }
                m.can_delete_files = Some(false);
                m.delete_block_reason =
                    Some(format!("Active job '{}' is currently running", job.id));
            }
        }
    }

    // Build summary counts & per-node disk storage summaries
    let mut summary = CatalogSummary {
        custom_count,
        ..Default::default()
    };
    let mut models_by_node: BTreeMap<String, Vec<&CatalogModel>> = BTreeMap::new();
    for m in &models {
        match m.node.as_str() {
            "mac_local" => summary.mac_count += 1,
            "wsl_cuda" => summary.wsl_count += 1,
            "colab" => summary.colab_count += 1,
            other if ssh_node_ids.contains(other) => summary.wsl_count += 1,
            _ => {}
        }
        models_by_node.entry(m.node.clone()).or_default().push(m);
    }

    let build_largest = |items: &[&CatalogModel]| -> Vec<LargestModelItem> {
        let mut ranked: Vec<LargestModelItem> = items
            .iter()
            .filter_map(|m| {
                let sz = m.logical_size_gb.or(m.size_gb)?;
                (sz > 0.0).then(|| LargestModelItem {
                    id: m.id.clone(),
                    size_gb: sz,
                })
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.size_gb
                .partial_cmp(&a.size_gb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });
        ranked.truncate(5);
        ranked
    };

    // 1) Mac local storage summary
    {
        let mac_list = models_by_node
            .get("mac_local")
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let used_gb = round2(
            mac_list
                .iter()
                .filter_map(|m| m.reclaimable_gb.or(m.logical_size_gb).or(m.size_gb))
                .sum(),
        );
        summary.node_storage.push(NodeStorageSummary {
            node: "mac_local".to_string(),
            used_gb,
            free_gb: mac_disk.map(|(f, _)| f),
            total_gb: mac_disk.map(|(_, t)| t),
            model_count: mac_list.len(),
            largest_models: build_largest(mac_list),
            offline: None,
            last_updated: None,
        });
    }

    // 2) Every enabled remote SSH node storage summary
    for (node_id, report_opt, offline, last_updated) in &ssh_node_meta {
        let list = models_by_node
            .get(node_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let used_gb = report_opt.as_ref().map(|r| r.total_gb).unwrap_or_else(|| {
            round2(
                list.iter()
                    .filter(|m| m.source == "cached")
                    .filter_map(|m| m.size_gb)
                    .sum(),
            )
        });
        summary.node_storage.push(NodeStorageSummary {
            node: node_id.clone(),
            used_gb,
            free_gb: report_opt.as_ref().and_then(|r| r.disk_free_gb),
            total_gb: report_opt.as_ref().and_then(|r| r.disk_total_gb),
            model_count: list.len(),
            largest_models: build_largest(list),
            offline: (*offline).then_some(true),
            last_updated: last_updated.clone(),
        });
    }

    // 3) Colab Drive storage summary (0-CU)
    if colab_enabled {
        let colab_list = models_by_node
            .get("colab")
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        summary.node_storage.push(NodeStorageSummary {
            node: "colab".to_string(),
            used_gb: colab_used_gb,
            free_gb: None,
            total_gb: None,
            model_count: colab_list.len(),
            largest_models: build_largest(colab_list),
            offline: None,
            last_updated: None,
        });
    }

    // 4) Any external/provider nodes present in catalog
    for (node_id, list) in &models_by_node {
        if node_id == "mac_local" || node_id == "colab" || ssh_node_ids.contains(node_id) {
            continue;
        }
        summary.node_storage.push(NodeStorageSummary {
            node: node_id.clone(),
            used_gb: 0.0,
            free_gb: None,
            total_gb: None,
            model_count: list.len(),
            largest_models: Vec::new(),
            offline: None,
            last_updated: None,
        });
    }

    CatalogResponse { models, summary }
}

/// Inspect an existing local file or directory in-place without copying or downloading.
/// Validates readability, weight completeness (`weight_file_incomplete_reason`), and GGUF/MLX structure.
pub fn inspect_local_import_path(raw_path: &Path) -> Result<ImportInspection> {
    let expanded = expand_tilde(&raw_path.to_string_lossy());
    if !expanded.exists() {
        return Err(anyhow!(
            "local import path does not exist: {}",
            expanded.display()
        ));
    }
    let canonical = fs::canonicalize(&expanded)
        .with_context(|| format!("failed to canonicalize import path {}", expanded.display()))?;
    if canonical == Path::new("/") {
        return Err(anyhow!("refusing to import filesystem root '/'"));
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from)
        && let Ok(canon_home) = fs::canonicalize(&home)
        && canonical == canon_home
    {
        return Err(anyhow!("refusing to import home directory directly"));
    }

    if canonical.is_file() {
        let is_gguf = canonical
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            return Err(anyhow!(
                "single-file import requires a .gguf weight file (got {})",
                canonical.display()
            ));
        }
        if let Some(reason) = weight_file_incomplete_reason(&canonical) {
            return Err(anyhow!("GGUF weight file is incomplete: {reason}"));
        }
        let fname = canonical.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let header = read_gguf_header(&canonical)
            .map_err(|e| anyhow!("invalid or unreadable GGUF header: {e}"))?;
        match header.role(fname) {
            GgufRole::TargetModel => {}
            GgufRole::VisionProjector => {
                return Err(anyhow!(
                    "file is a vision projector (mmproj), not a primary model weight"
                ));
            }
            GgufRole::CompanionDraft => {
                return Err(anyhow!(
                    "file is a speculative draft weight, not a primary model weight"
                ));
            }
            GgufRole::CompanionOther => {
                return Err(anyhow!(
                    "file is a companion GGUF asset, not a primary model weight"
                ));
            }
        }
        let family = detect_gguf_family(&header).map(ToString::to_string);
        let quantization = header.quantization_label(fname);
        let shards = collect_gguf_target_files(&canonical);
        let mut total_bytes = 0u64;
        let mut assets = Vec::new();
        for shard in &shards {
            if let Some(reason) = weight_file_incomplete_reason(shard) {
                return Err(anyhow!(
                    "split GGUF shard '{}' is incomplete: {reason}",
                    shard.display()
                ));
            }
            let meta = fs::metadata(shard)?;
            total_bytes = total_bytes.saturating_add(meta.len());
            let shard_canon = fs::canonicalize(shard).unwrap_or_else(|_| shard.clone());
            assets.push(serde_json::json!({
                "role": "target",
                "path": shard.to_string_lossy(),
                "canonical_path": shard_canon.to_string_lossy(),
                "size_bytes": meta.len(),
                "is_symlink": fs::symlink_metadata(shard).is_ok_and(|m| m.file_type().is_symlink()),
                "shared_by": [],
            }));
        }
        return Ok(ImportInspection {
            path: expanded.to_string_lossy().into_owned(),
            canonical_path: canonical.to_string_lossy().into_owned(),
            format: "gguf".to_string(),
            quantization,
            family,
            logical_size_bytes: total_bytes,
            supports_vision: false,
            supports_video: false,
            vision_status: "text_only".to_string(),
            assets,
        });
    }

    if !canonical.is_dir() {
        return Err(anyhow!(
            "import path must be a model directory or .gguf file"
        ));
    }

    let entries: Vec<fs::DirEntry> = fs::read_dir(&canonical)
        .with_context(|| format!("directory is not readable: {}", canonical.display()))?
        .filter_map(|e| e.ok())
        .collect();

    let mut safetensors_files = Vec::new();
    let mut gguf_files = Vec::new();
    let mut has_config_json = false;
    for ent in &entries {
        let name = ent.file_name().to_string_lossy().into_owned();
        let lower = name.to_ascii_lowercase();
        let path = ent.path();
        if lower == "config.json" && path.is_file() {
            has_config_json = true;
        } else if lower.ends_with(".safetensors") && path.is_file() {
            safetensors_files.push(path);
        } else if lower.ends_with(".gguf") && path.is_file() {
            gguf_files.push(path);
        }
    }

    if !safetensors_files.is_empty() {
        if !has_config_json {
            return Err(anyhow!(
                "MLX/safetensors directory is missing config.json: {}",
                canonical.display()
            ));
        }
        for sf in &safetensors_files {
            if let Some(reason) = weight_file_incomplete_reason(sf) {
                return Err(anyhow!(
                    "weight file '{}' is incomplete: {reason}",
                    sf.display()
                ));
            }
        }
        let cfg_raw = fs::read_to_string(canonical.join("config.json")).unwrap_or_default();
        let cfg_json: serde_json::Value = serde_json::from_str(&cfg_raw).unwrap_or_default();
        let family = cfg_json
            .get("model_type")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let quantization = cfg_json
            .pointer("/quantization/bits")
            .and_then(|v| v.as_u64())
            .map(|b| format!("{b}bit"));
        let supports_vision = cfg_json.get("vision_config").is_some();

        let mut raw_assets = Vec::new();
        collect_dir_assets(&expanded, None, false, 3, &mut raw_assets);
        let mut seen = HashSet::new();
        let mut total_bytes = 0u64;
        let mut assets = Vec::new();
        for item in &raw_assets {
            if item.role != "wrapper_link"
                && let Some(ref key) = item.inode
                && seen.insert(key.clone())
            {
                total_bytes = total_bytes.saturating_add(item.size_bytes);
            }
            assets.push(serde_json::json!({
                "role": item.role,
                "path": item.path.to_string_lossy(),
                "canonical_path": item.canonical_path.to_string_lossy(),
                "size_bytes": item.size_bytes,
                "is_symlink": item.is_symlink,
                "shared_by": [],
            }));
        }
        return Ok(ImportInspection {
            path: expanded.to_string_lossy().into_owned(),
            canonical_path: canonical.to_string_lossy().into_owned(),
            format: "mlx".to_string(),
            quantization,
            family,
            logical_size_bytes: total_bytes,
            supports_vision,
            supports_video: false,
            vision_status: if supports_vision {
                "ready".to_string()
            } else {
                "text_only".to_string()
            },
            assets,
        });
    }

    if !gguf_files.is_empty() {
        gguf_files.sort();
        for gf in &gguf_files {
            let fname = gf.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if let Ok(header) = read_gguf_header(gf)
                && header.role(fname) == GgufRole::TargetModel
            {
                return inspect_local_import_path(gf);
            }
        }
        return Err(anyhow!(
            "directory contains only companion .gguf files (mmproj/draft) and no primary target weight"
        ));
    }

    Err(anyhow!(
        "no complete model weights (.gguf or .safetensors) found at {}",
        canonical.display()
    ))
}

/// Import an existing local model path in-place into `models.json` without copying or downloading.
pub fn import_local_model(
    store: &CatalogStore,
    req: &CatalogImportRequest,
    cfg: Option<&MiraConfig>,
) -> Result<(CatalogModel, ImportInspection)> {
    let node = match cfg {
        Some(c) => normalize_catalog_node_for_config(&req.node, c)?,
        None => normalize_catalog_node(&req.node)?,
    };
    if node != "mac_local" {
        return Err(anyhow!(
            "in-place local path import is only supported for node 'mac_local' (got '{node}')"
        ));
    }
    let inspection = inspect_local_import_path(Path::new(req.path.trim()))?;
    let canon = Path::new(&inspection.canonical_path);
    let derived_id = {
        let leaf = canon
            .file_stem()
            .or_else(|| canon.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("imported-model");
        let parent = canon
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && !s.starts_with('.'));
        let raw_id = match parent {
            Some(p) => format!("{p}/{leaf}"),
            None => format!("local/{leaf}"),
        };
        validate_catalog_item_id(&raw_id).unwrap_or_else(|_| {
            format!(
                "local/{}",
                crate::nodes::slugify_node_id(leaf, crate::nodes::KIND_LOCAL_MAC)
            )
        })
    };
    let name = match req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(n) => {
            if n.len() > 120 || n.chars().any(|c| c.is_control()) {
                return Err(anyhow!("name must be <= 120 printable characters"));
            }
            n.to_string()
        }
        None => derive_display_name(&derived_id),
    };
    let modality = match req
        .modality
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(m) => normalize_catalog_modality(m)?.to_string(),
        None => {
            if inspection.format == "gguf" || inspection.format == "mlx" {
                "chat".to_string()
            } else {
                infer_modality_from_name(&name).to_string()
            }
        }
    };

    let entry = CustomModelEntry {
        id: derived_id.clone(),
        name: name.clone(),
        node: node.clone(),
        modality: modality.clone(),
        repo_or_url: inspection.canonical_path.clone(),
        default_steps: None,
        default_guidance: None,
        added_at: Utc::now().to_rfc3339(),
        source: Some("imported".to_string()),
        managed_path: Some(inspection.canonical_path.clone()),
        endpoint_url: None,
        format: Some(inspection.format.clone()),
        quantization: inspection.quantization.clone(),
    };
    store.upsert_custom(entry)?;

    let size_gb = round2(inspection.logical_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
    let model = CatalogModel {
        id: derived_id,
        name,
        node,
        modality,
        source: "imported".to_string(),
        repo_or_url: inspection.canonical_path.clone(),
        size_gb: Some(size_gb),
        status: "stopped".to_string(),
        pinned: false,
        deletable: true,
        default_steps: None,
        default_guidance: None,
        detail: format!(
            "Imported in-place ({}) · {}",
            inspection.format.to_ascii_uppercase(),
            inspection.family.as_deref().unwrap_or("local weights")
        ),
        format: Some(inspection.format.clone()),
        quantization: inspection.quantization.clone(),
        logical_size_gb: Some(size_gb),
        reclaimable_gb: Some(size_gb),
        supports_vision: Some(inspection.supports_vision),
        supports_video: Some(inspection.supports_video),
        vision_status: Some(inspection.vision_status.clone()),
        install_state: Some("installed".to_string()),
        runtime_state: Some("stopped".to_string()),
        can_delete_files: Some(true),
        assets: Some(inspection.assets.clone()),
        ..Default::default()
    };

    Ok((model, inspection))
}

#[allow(clippy::too_many_arguments)]
fn compute_delete_plan_token(
    node: &str,
    id: &str,
    delete_files: bool,
    permanent: bool,
    blocked: bool,
    block_reasons: &[String],
    files_to_delete: &[(CatalogDeleteFileEntry, i128)],
    shared_kept_files: &[CatalogDeleteFileEntry],
    reclaimable_bytes: u64,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!(
        "v1|node={node}|id={id}|df={delete_files}|perm={permanent}|blk={blocked}|reclaim={reclaimable_bytes}\n"
    ));
    let mut sorted_reasons = block_reasons.to_vec();
    sorted_reasons.sort();
    for r in &sorted_reasons {
        hasher.update(format!("R:{r}\n"));
    }
    for (f, mtime) in files_to_delete {
        hasher.update(format!(
            "D:{}|{}|{}|{}|{}\n",
            f.path, f.canonical_path, f.size_bytes, mtime, f.is_symlink
        ));
    }
    for f in shared_kept_files {
        hasher.update(format!(
            "K:{}|{}|{}\n",
            f.canonical_path,
            f.size_bytes,
            f.shared_by.join(",")
        ));
    }
    let digest = hasher.finalize();
    let hex: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
    format!("dp-{hex}")
}

/// Phase 1 of two-phase safe deletion: compute exact files to remove, shared files kept intact,
/// blockers (pinned / default / inflight / loaded / active jobs / offline / unauthorized path),
/// and deterministic `plan_token` for TOCTOU re-validation on execute.
pub async fn build_catalog_delete_plan(
    store: &CatalogStore,
    arbiter: &Arbiter,
    wsl: &WslRunner,
    jobs: &JobRegistry,
    cfg: &MiraConfig,
    req: &CatalogDeletePlanRequest,
) -> std::result::Result<CatalogDeletePlanResponse, CatalogDeleteError> {
    let node = normalize_catalog_node_for_config(&req.node, cfg)
        .map_err(|e| CatalogDeleteError::BadRequest(e.to_string()))?;
    let id = validate_catalog_item_id(&req.id)
        .map_err(|e| CatalogDeleteError::BadRequest(e.to_string()))?;

    let mut block_reasons: Vec<String> = Vec::new();
    let mut files_to_delete_timed: Vec<(CatalogDeleteFileEntry, i128)> = Vec::new();
    let mut shared_kept_files: Vec<CatalogDeleteFileEntry> = Vec::new();
    let mut logical_size_bytes: u64 = 0;
    let mut reclaimable_bytes: u64 = 0;
    let mut recoverable = !req.permanent;
    let mut warning: Option<String> = None;

    // Check active jobs referencing this model on this node
    for job in jobs.list_summaries() {
        if is_active_status(&job.status)
            && job.node == node
            && (job.model == id
                || normalize_cache_key_to_repo(&job.model).as_deref() == Some(id.as_str()))
        {
            block_reasons.push(format!(
                "Active job '{}' is currently using this model",
                job.id
            ));
        }
    }

    let custom_entries = store.list_custom().unwrap_or_default();
    let custom_match = custom_entries.iter().find(|e| {
        e.node == node
            && (e.id == id
                || e.repo_or_url == id
                || normalize_cache_key_to_repo(&id).as_deref() == Some(e.id.as_str()))
    });

    let resolved_kind = cfg
        .nodes
        .get(&node)
        .and_then(|n| crate::nodes::canonical_node_kind(&n.kind));

    let is_provider = node == "external"
        || resolved_kind == Some(crate::nodes::KIND_OPENAI_PROVIDER)
        || custom_match.and_then(|e| e.source.as_deref()) == Some("provider");

    if is_provider {
        if req.delete_files {
            block_reasons
                .push("External provider: unregister only (set delete_files=false)".to_string());
            recoverable = false;
        }
        let plan_token = compute_delete_plan_token(
            &node,
            &id,
            req.delete_files,
            req.permanent,
            !block_reasons.is_empty(),
            &block_reasons,
            &files_to_delete_timed,
            &shared_kept_files,
            0,
        );
        return Ok(CatalogDeletePlanResponse {
            ok: true,
            plan_token,
            node,
            id,
            delete_files: req.delete_files,
            permanent: req.permanent,
            blocked: !block_reasons.is_empty(),
            block_reasons,
            files_to_delete: Vec::new(),
            shared_kept_files,
            logical_size_bytes: 0,
            reclaimable_bytes: 0,
            recoverable,
            warning,
        });
    }

    if node == "colab" || resolved_kind == Some(crate::nodes::KIND_COLAB_GATE) {
        if req.delete_files {
            block_reasons.push(
                "Colab Drive weights cannot be deleted from Mira; unregister custom entry only (set delete_files=false)".to_string(),
            );
            recoverable = false;
        } else if custom_match.is_none() {
            warning = Some(
                "No custom registration entry found for this Colab item; built-in Drive receipts are read-only."
                    .to_string(),
            );
        }
        let plan_token = compute_delete_plan_token(
            &node,
            &id,
            req.delete_files,
            req.permanent,
            !block_reasons.is_empty(),
            &block_reasons,
            &files_to_delete_timed,
            &shared_kept_files,
            0,
        );
        return Ok(CatalogDeletePlanResponse {
            ok: true,
            plan_token,
            node,
            id,
            delete_files: req.delete_files,
            permanent: req.permanent,
            blocked: !block_reasons.is_empty(),
            block_reasons,
            files_to_delete: Vec::new(),
            shared_kept_files,
            logical_size_bytes: 0,
            reclaimable_bytes: 0,
            recoverable,
            warning,
        });
    }

    if node == "mac_local" {
        let splash_snaps = arbiter.model_snapshots_async(false).await;
        let (specs_map, _) = arbiter.current_specs();
        let default_model = cfg
            .llm
            .default_model
            .clone()
            .or_else(|| arbiter.default_model_cached());

        if let Some(snap) = splash_snaps.iter().find(|s| s.model_id == id) {
            if default_model.as_deref() == Some(id.as_str()) {
                block_reasons.push(
                    "Model is the active default model; switch default model first".to_string(),
                );
            }
            if snap.pinned {
                block_reasons.push("Model is pinned; unpin it before deleting".to_string());
            }
            if snap.inflight > 0 {
                block_reasons.push(format!(
                    "Model has {} in-flight request(s); wait for completion first",
                    snap.inflight
                ));
            }
            if req.delete_files && snap.state == ResidencyState::Loaded {
                block_reasons.push(
                    "Model is currently loaded in memory; release it before deleting files"
                        .to_string(),
                );
            }
        } else if default_model.as_deref() == Some(id.as_str()) {
            block_reasons
                .push("Model is the active default model; switch default model first".to_string());
        }

        let extra_managed = custom_match.and_then(|e| e.managed_path.as_deref());
        let authorized_roots = collect_authorized_mac_roots(store, Some(cfg), extra_managed);
        let mac_cache_dir = store.mac_mlx_cache_dir().to_path_buf();
        let custom_clone = custom_entries.clone();
        let id_clone = id.clone();

        let asset_info = tokio::task::spawn_blocking(move || {
            let mut graph = inspect_mac_asset_graph(
                &specs_map,
                &mac_cache_dir,
                &custom_clone,
                &authorized_roots,
            );
            graph.remove(&id_clone)
        })
        .await
        .ok()
        .flatten();

        if let Some(info) = asset_info {
            logical_size_bytes = info.logical_size_bytes;
            shared_kept_files = info.shared_kept_files;
            if req.delete_files {
                if !info.all_delete_targets_in_authorized_roots {
                    block_reasons.push(format!(
                        "Refusing to delete unmanaged path(s) outside authorized model roots: {}",
                        info.outside_paths.join(", ")
                    ));
                } else {
                    reclaimable_bytes = info.reclaimable_bytes;
                    files_to_delete_timed = info.files_to_delete;
                }
                if !shared_kept_files.is_empty() {
                    warning = Some(format!(
                        "{} shared dependency file(s) will be kept intact for other models.",
                        shared_kept_files.len()
                    ));
                }
            } else if custom_match.is_none() {
                warning = Some(
                    "Auto-discovered on-disk model has no custom registry entry; enable delete_files to remove weights."
                        .to_string(),
                );
            }
        } else if req.delete_files {
            // Check if a raw Mac MLX cache entry exists even if empty
            warning = Some("No physical model files found on Mac for this ID.".to_string());
        }

        if req.delete_files && req.permanent {
            let perm_msg = "Permanent deletion cannot be recovered. Verify file list carefully before confirming.";
            warning = Some(match warning {
                Some(w) => format!("{w} {perm_msg}"),
                None => perm_msg.to_string(),
            });
        }
    } else if node == "wsl_cuda" || resolved_kind == Some(crate::nodes::KIND_REMOTE_SSH) {
        if req.delete_files {
            match wsl
                .plan_remote_delete_for_node(&node, &id, req.permanent)
                .await
            {
                Ok(preview) => {
                    logical_size_bytes = preview.total_bytes;
                    reclaimable_bytes = preview.total_bytes;
                    recoverable = preview.recoverable;
                    for t in preview.targets {
                        files_to_delete_timed.push((
                            CatalogDeleteFileEntry {
                                path: t.path,
                                canonical_path: t.canonical_path,
                                role: "target".to_string(),
                                size_bytes: t.size_bytes,
                                is_symlink: t.is_symlink,
                                shared_by: Vec::new(),
                            },
                            i128::from(t.mtime),
                        ));
                    }
                    files_to_delete_timed.sort_by(|a, b| a.0.path.cmp(&b.0.path));
                    if files_to_delete_timed.is_empty() {
                        warning = Some(format!(
                            "No cached files found under authorized model_cache_dir on '{node}'."
                        ));
                    } else if !req.permanent {
                        warning = Some(format!(
                            "Matched cache directory will be quarantined under {}/.mira-trash/ for safe recovery.",
                            preview.cache_dir
                        ));
                    } else {
                        warning = Some(
                            "Permanent deletion on remote SSH node cannot be recovered."
                                .to_string(),
                        );
                    }
                }
                Err(err) => {
                    block_reasons.push(format!(
                        "Remote SSH node '{node}' is offline or unreachable; refusing offline deletion ({err})"
                    ));
                }
            }
        }
    } else {
        block_reasons.push(format!("Unsupported node '{node}' for delete-plan"));
    }

    let blocked = !block_reasons.is_empty();
    let plan_token = compute_delete_plan_token(
        &node,
        &id,
        req.delete_files,
        req.permanent,
        blocked,
        &block_reasons,
        &files_to_delete_timed,
        &shared_kept_files,
        reclaimable_bytes,
    );
    let files_to_delete = files_to_delete_timed.into_iter().map(|(f, _)| f).collect();

    Ok(CatalogDeletePlanResponse {
        ok: true,
        plan_token,
        node,
        id,
        delete_files: req.delete_files,
        permanent: req.permanent,
        blocked,
        block_reasons,
        files_to_delete,
        shared_kept_files,
        logical_size_bytes,
        reclaimable_bytes,
        recoverable,
        warning,
    })
}

fn move_to_quarantine(src: &Path, trash_root: &Path, root_hint: Option<&Path>) -> Result<PathBuf> {
    let rel = root_hint
        .and_then(|r| src.strip_prefix(r).ok())
        .or_else(|| src.file_name().map(Path::new))
        .unwrap_or_else(|| Path::new("item"));
    let dest = trash_root.join(rel);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    if fs::rename(src, &dest).is_ok() {
        return Ok(dest);
    }
    // Cross-device fallback: preserve symlink as symlink without touching target; otherwise copy+remove
    let sym_meta = fs::symlink_metadata(src)?;
    if sym_meta.file_type().is_symlink() {
        #[cfg(unix)]
        {
            let target = fs::read_link(src)?;
            std::os::unix::fs::symlink(&target, &dest)?;
            fs::remove_file(src)?;
            return Ok(dest);
        }
    }
    fs::copy(src, &dest)?;
    fs::remove_file(src)?;
    Ok(dest)
}

fn prune_empty_ancestors(start_dir: &Path, authorized_roots: &[PathBuf]) {
    let mut cur = start_dir.to_path_buf();
    for _ in 0..4 {
        let Ok(canon) = fs::canonicalize(&cur) else {
            break;
        };
        if authorized_roots.contains(&canon)
            || !authorized_roots.iter().any(|r| canon.starts_with(r))
        {
            break;
        }
        // Never remove modelscope/models or hf/hub top-level containers
        if canon.ends_with("modelscope/models") || canon.ends_with("hf/hub") {
            break;
        }
        let is_empty = fs::read_dir(&canon)
            .map(|mut it| it.next().is_none())
            .unwrap_or(false);
        if !is_empty {
            break;
        }
        if fs::remove_dir(&canon).is_err() {
            break;
        }
        if !cur.pop() {
            break;
        }
    }
}

/// Phase 2 of two-phase safe deletion:
/// 1) Require `confirm == true`.
/// 2) Re-validate plan fresh right before execution; return `Conflict` (409) if blocked or stale token.
/// 3) Execute physical file removal FIRST; ONLY remove custom registration if physical removal succeeds!
pub async fn execute_catalog_delete_plan(
    store: &CatalogStore,
    arbiter: &Arbiter,
    wsl: &WslRunner,
    jobs: &JobRegistry,
    cfg: &MiraConfig,
    req: &CatalogDeleteExecuteRequest,
) -> std::result::Result<CatalogDeleteExecuteResponse, CatalogDeleteError> {
    if !req.confirm {
        return Err(CatalogDeleteError::BadRequest(
            "confirm must be true to execute deletion".to_string(),
        ));
    }
    if req.plan_token.trim().is_empty() {
        return Err(CatalogDeleteError::BadRequest(
            "plan_token is required; call POST /api/catalog/delete-plan first".to_string(),
        ));
    }

    let fresh_plan = build_catalog_delete_plan(
        store,
        arbiter,
        wsl,
        jobs,
        cfg,
        &CatalogDeletePlanRequest {
            node: req.node.clone(),
            id: req.id.clone(),
            delete_files: req.delete_files,
            permanent: req.permanent,
        },
    )
    .await?;

    if fresh_plan.blocked {
        return Err(CatalogDeleteError::Conflict {
            message: format!("deletion blocked: {}", fresh_plan.block_reasons.join("; ")),
            block_reasons: fresh_plan.block_reasons,
        });
    }
    if fresh_plan.plan_token != req.plan_token.trim() {
        return Err(CatalogDeleteError::Conflict {
            message:
                "delete plan is stale or target files changed since preview; regenerate delete-plan"
                    .to_string(),
            block_reasons: vec!["stale_plan_token".to_string()],
        });
    }

    let node = fresh_plan.node.clone();
    let id = fresh_plan.id.clone();
    let resolved_kind = cfg
        .nodes
        .get(&node)
        .and_then(|n| crate::nodes::canonical_node_kind(&n.kind));

    let mut deleted_files: Vec<String> = Vec::new();
    let mut reclaimed_bytes: u64 = 0;
    let mut trash_dir_out: Option<String> = None;

    // CRITICAL ORDER: execute physical deletion BEFORE removing custom registry entry!
    if req.delete_files {
        if node == "mac_local" {
            let custom_entries = store.list_custom().unwrap_or_default();
            let extra_managed = custom_entries
                .iter()
                .find(|e| e.node == "mac_local" && e.id == id)
                .and_then(|e| e.managed_path.as_deref());
            let authorized_roots = collect_authorized_mac_roots(store, Some(cfg), extra_managed);
            let files_plan = fresh_plan.files_to_delete.clone();
            let permanent = req.permanent;
            let data_dir = expand_tilde(&cfg.storage.data_dir);

            let (del_list, reclaimed, tdir) = tokio::task::spawn_blocking(
                move || -> Result<(Vec<String>, u64, Option<String>)> {
                    let trash_root = if !permanent && !files_plan.is_empty() {
                        let tag = format!(
                            "{}-{}",
                            Utc::now().format("%Y%m%d-%H%M%S"),
                            &Uuid::new_v4().to_string()[..8]
                        );
                        let dir = data_dir.join("trash").join(tag);
                        fs::create_dir_all(&dir)?;
                        Some(dir)
                    } else {
                        None
                    };

                    let mut deleted = Vec::new();
                    let mut reclaimed_total: u64 = 0;
                    let mut parent_dirs_to_prune: Vec<PathBuf> = Vec::new();

                    for entry in &files_plan {
                        let p = PathBuf::from(&entry.path);
                        if !is_path_within_authorized_roots(&p, &authorized_roots) {
                            return Err(anyhow!(
                                "refusing to delete path outside authorized roots: {}",
                                p.display()
                            ));
                        }
                        let Ok(sym_meta) = fs::symlink_metadata(&p) else {
                            continue;
                        };
                        if let Some(parent) = p.parent() {
                            parent_dirs_to_prune.push(parent.to_path_buf());
                        }
                        if permanent {
                            if sym_meta.is_dir() && !sym_meta.file_type().is_symlink() {
                                fs::remove_dir_all(&p)?;
                            } else {
                                fs::remove_file(&p)?;
                            }
                        } else if let Some(ref tr) = trash_root {
                            let root_hint = authorized_roots
                                .iter()
                                .find(|r| {
                                    fs::canonicalize(&p).ok().is_some_and(|c| c.starts_with(r))
                                        || p.parent()
                                            .and_then(|par| fs::canonicalize(par).ok())
                                            .is_some_and(|c| c.starts_with(r))
                                })
                                .map(PathBuf::as_path);
                            move_to_quarantine(&p, tr, root_hint)?;
                        }
                        deleted.push(entry.path.clone());
                        reclaimed_total = reclaimed_total.saturating_add(entry.size_bytes);
                    }

                    for parent in parent_dirs_to_prune {
                        prune_empty_ancestors(&parent, &authorized_roots);
                    }

                    Ok((
                        deleted,
                        reclaimed_total,
                        trash_root.map(|d| d.to_string_lossy().into_owned()),
                    ))
                },
            )
            .await
            .map_err(|e| CatalogDeleteError::IoOrRemote(format!("delete worker panicked: {e}")))?
            .map_err(|e| CatalogDeleteError::IoOrRemote(e.to_string()))?;

            deleted_files = del_list;
            reclaimed_bytes = reclaimed;
            trash_dir_out = tdir;
        } else if node == "wsl_cuda" || resolved_kind == Some(crate::nodes::KIND_REMOTE_SSH) {
            let outcome = wsl
                .delete_cached_model_for_node_with_mode(Some(&node), &id, req.permanent)
                .await
                .map_err(|e| CatalogDeleteError::IoOrRemote(e.to_string()))?;
            deleted_files = outcome.deleted_files;
            reclaimed_bytes = outcome.reclaimed_bytes;
            trash_dir_out = outcome.trash_dir;
        }
    }

    // Only remove custom catalog registration AFTER physical deletion succeeded!
    let removed_custom = store.remove_custom(&node, &id).map_err(|e| {
        CatalogDeleteError::IoOrRemote(format!("failed to update models.json: {e}"))
    })?;

    // Re-scan after deletion so runtime discovery reflects real disk state
    if node == "mac_local" {
        let _ = arbiter.refresh_models_async(true).await;
    }

    let remaining_refs: Vec<String> = fresh_plan
        .shared_kept_files
        .iter()
        .map(|f| f.canonical_path.clone())
        .collect();

    Ok(CatalogDeleteExecuteResponse {
        ok: true,
        node,
        id,
        deleted_files,
        reclaimed_bytes,
        removed_custom,
        remaining_refs,
        trash_dir: trash_dir_out,
    })
}

/// Spawn a tracked background model download job on the local Mac (`~/.cache/mira/mac-mlx`),
/// prioritizing domestic ModelScope CDN with `hf-mirror.com` fallback.
pub fn spawn_mac_download_job(
    cache_root: PathBuf,
    hf_endpoint: String,
    repo_or_url: String,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
) -> Result<String> {
    let repo_or_url = validate_repo_or_url(&repo_or_url)?;
    let job_id = format!("dl-{}", &Uuid::new_v4().to_string()[..8]);
    let mut cancel_rx = jobs.create_job(
        job_id.clone(),
        "download".to_string(),
        "mac_local".to_string(),
        repo_or_url.clone(),
    );
    let job_id_bg = job_id.clone();

    tokio::spawn(async move {
        let created_at = Utc::now().to_rfc3339();
        let started = Instant::now();
        let mut guard = crate::jobs::JobTaskGuard::new(
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            job_id_bg.clone(),
            "download".to_string(),
            "mac_local".to_string(),
            repo_or_url.clone(),
            created_at.clone(),
            started,
        );
        if *cancel_rx.borrow() {
            let err = Some("cancelled by user".to_string());
            if let Err(commit_err) = ledger
                .record_job_commit(JobRecord {
                    id: job_id_bg.clone(),
                    modality: "download".to_string(),
                    node: "mac_local".to_string(),
                    model: repo_or_url.clone(),
                    status: "cancelled".to_string(),
                    created_at,
                    finished_at: Some(Utc::now().to_rfc3339()),
                    duration_ms: Some(started.elapsed().as_millis() as i64),
                    ttft_ms: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    tok_per_sec: None,
                    rtf: None,
                    peak_vram_mb: None,
                    avg_power_w: None,
                    gpu_seconds: None,
                    estimated_cu: None,
                    artifact_path: None,
                    summary: Some("mac-download".to_string()),
                    error: err.clone(),
                    delivery_state: None,
                    remote_handle: None,
                    request_mode: None,
                    queue_load_ms: None,
                    first_visible_ms: None,
                    output_chars: None,
                })
                .await
            {
                tracing::warn!(job_id = %job_id_bg, %commit_err, "failed to commit cancelled Mac download job");
            }
            jobs.finish_job_with_cleanup(&job_id_bg, "cancelled", Vec::new(), err, true);
            guard.disarm();
            return;
        }
        jobs.set_progress(
            &job_id_bg,
            5.0,
            format!("downloading {repo_or_url} on Mac (ModelScope-first)"),
        );

        let payload = serde_json::json!({
            "repo": repo_or_url,
            "cache_dir": cache_root.to_string_lossy(),
            "hf_endpoint": hf_endpoint,
        })
        .to_string();

        let script = r#"import json, os, sys, urllib.request
from pathlib import Path
from urllib.parse import urlparse

req = json.loads(sys.stdin.read())
raw = req["repo"].strip()
root = Path(os.path.expanduser(req["cache_dir"]))
ms_cache = root / "modelscope"
hf_cache = root / "hf"
ms_cache.mkdir(parents=True, exist_ok=True)
hf_cache.mkdir(parents=True, exist_ok=True)
os.environ["MODELSCOPE_CACHE"] = str(ms_cache)
os.environ["HF_HOME"] = str(hf_cache)
os.environ["HF_ENDPOINT"] = req.get("hf_endpoint") or "https://hf-mirror.com"

def progress(pct, phase):
    print(f"MIRA_PROGRESS {json.dumps({'step': int(pct), 'total': 100, 'pct': pct, 'phase': phase}, ensure_ascii=False)}", flush=True)

if raw.startswith("https://"):
    parsed = urlparse(raw)
    fname = Path(parsed.path).name or "model.safetensors"
    dest_dir = ms_cache / "models" / "custom" / Path(fname).stem
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / fname
    progress(20, f"downloading {fname}")
    urllib.request.urlretrieve(raw, dest)
    progress(100, "completed")
    print(f"[mira-dl] saved {dest}", flush=True)
    sys.exit(0)

repo_id = raw.removeprefix("modelscope:").removeprefix("hf:")
explicit_hf = raw.startswith("hf:")
used_ms = False
if not explicit_hf and "/" in repo_id:
    try:
        probe = urllib.request.Request(f"https://www.modelscope.cn/api/v1/models/{repo_id}", headers={"User-Agent": "Mira/0.1"})
        with urllib.request.urlopen(probe, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8", errors="ignore"))
            if data.get("Code") == 200:
                from modelscope import snapshot_download
                progress(20, f"downloading {repo_id} via ModelScope")
                print(f"[mira-dl] downloading {repo_id} via ModelScope...", flush=True)
                p = snapshot_download(repo_id, cache_dir=str(ms_cache))
                progress(100, "completed")
                print(f"[mira-dl] ModelScope ready -> {p}", flush=True)
                used_ms = True
    except Exception as exc:
        print(f"[mira-dl] ModelScope fallback to HF mirror: {exc}", flush=True)

if not used_ms:
    from huggingface_hub import snapshot_download
    progress(25, f"downloading {repo_id} via {os.environ['HF_ENDPOINT']}")
    print(f"[mira-dl] downloading {repo_id} via {os.environ['HF_ENDPOINT']}...", flush=True)
    p = snapshot_download(repo_id, cache_dir=str(hf_cache / "hub"))
    progress(100, "completed")
    print(f"[mira-dl] HF ready -> {p}", flush=True)
"#;

        let uv_bin = ["/opt/homebrew/bin/uv", "/usr/local/bin/uv"]
            .into_iter()
            .find(|p| Path::new(p).is_file())
            .unwrap_or("uv");
        let mut cmd = if Path::new(uv_bin).is_file() || uv_bin == "uv" {
            let mut c = Command::new(uv_bin);
            c.args([
                "run",
                "--with",
                "modelscope",
                "--with",
                "huggingface_hub",
                "python3",
                "-c",
                script,
            ]);
            c
        } else {
            let mut c = Command::new("python3");
            c.args(["-c", script]);
            c
        };

        #[cfg(unix)]
        {
            cmd.process_group(0);
        }

        let child_res = cmd
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn();

        let mut child = match child_res {
            Ok(c) => c,
            Err(err) => {
                let msg = format!("failed to launch local download process: {err}");
                if let Err(commit_err) = ledger
                    .record_job_commit(JobRecord {
                        id: job_id_bg.clone(),
                        modality: "download".to_string(),
                        node: "mac_local".to_string(),
                        model: repo_or_url.clone(),
                        status: "failed".to_string(),
                        created_at,
                        finished_at: Some(Utc::now().to_rfc3339()),
                        duration_ms: Some(started.elapsed().as_millis() as i64),
                        ttft_ms: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        tok_per_sec: None,
                        rtf: None,
                        peak_vram_mb: None,
                        avg_power_w: None,
                        gpu_seconds: None,
                        estimated_cu: None,
                        artifact_path: None,
                        summary: Some("mac-download".to_string()),
                        error: Some(msg.clone()),
                        delivery_state: None,
                        remote_handle: None,
                        request_mode: None,
                        queue_load_ms: None,
                        first_visible_ms: None,
                        output_chars: None,
                    })
                    .await
                {
                    tracing::warn!(job_id = %job_id_bg, %commit_err, "failed to commit Mac download spawn failure");
                }
                jobs.finish_job_with_cleanup(&job_id_bg, "failed", Vec::new(), Some(msg), true);
                guard.disarm();
                return;
            }
        };

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let j_out = Arc::clone(&jobs);
        let id_out = job_id_bg.clone();
        let t_out = tokio::spawn(async move {
            if let Some(s) = stdout {
                let mut lines = BufReader::new(s).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(rest) = line.strip_prefix("MIRA_PROGRESS ")
                        && let Ok(val) = serde_json::from_str::<serde_json::Value>(rest)
                    {
                        let pct = val.get("pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let phase = val
                            .get("phase")
                            .and_then(|v| v.as_str())
                            .unwrap_or("downloading")
                            .to_string();
                        j_out.set_progress(&id_out, pct, phase);
                    }
                    j_out.push_log(&id_out, line);
                }
            }
        });
        let j_err = Arc::clone(&jobs);
        let id_err = job_id_bg.clone();
        let t_err = tokio::spawn(async move {
            if let Some(s) = stderr {
                let mut lines = BufReader::new(s).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    j_err.push_log(&id_err, line);
                }
            }
        });

        let mut cancelled = false;
        let mut cleanup_ok = true;
        let exit_ok = tokio::select! {
            st = child.wait() => st.map(|s| s.success()).unwrap_or(false),
            _ = cancel_rx.changed() => {
                cancelled = true;
                crate::arbiter::terminate_process_group(&mut child).await;
                cleanup_ok = matches!(child.try_wait(), Ok(Some(_)));
                false
            }
        };
        let _ = t_out.await;
        let _ = t_err.await;
        if !cancelled && *cancel_rx.borrow() {
            cancelled = true;
        }

        let (status, err) = if cancelled {
            (
                "cancelled".to_string(),
                Some("cancelled by user".to_string()),
            )
        } else if exit_ok {
            ("succeeded".to_string(), None)
        } else {
            (
                "failed".to_string(),
                Some("local Mac model download failed".to_string()),
            )
        };
        if let Err(commit_err) = ledger
            .record_job_commit(JobRecord {
                id: job_id_bg.clone(),
                modality: "download".to_string(),
                node: "mac_local".to_string(),
                model: repo_or_url,
                status: status.clone(),
                created_at,
                finished_at: Some(Utc::now().to_rfc3339()),
                duration_ms: Some(started.elapsed().as_millis() as i64),
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tok_per_sec: None,
                rtf: None,
                peak_vram_mb: None,
                avg_power_w: None,
                gpu_seconds: None,
                estimated_cu: None,
                artifact_path: None,
                summary: Some("mac-download".to_string()),
                error: err.clone(),
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
        {
            tracing::warn!(job_id = %job_id_bg, %commit_err, "failed to commit Mac download job record");
        }
        jobs.finish_job_with_cleanup(&job_id_bg, &status, Vec::new(), err, cleanup_ok);
        guard.disarm();
    });

    Ok(job_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_repo_or_url_and_blocks_injection_and_traversal() {
        assert_eq!(
            validate_repo_or_url("Tongyi-MAI/Z-Image-Turbo").unwrap(),
            "Tongyi-MAI/Z-Image-Turbo"
        );
        assert_eq!(
            validate_repo_or_url("modelscope:mlx-community/MiniMax-Music3-8bit").unwrap(),
            "modelscope:mlx-community/MiniMax-Music3-8bit"
        );
        assert_eq!(
            validate_repo_or_url(
                "https://huggingface.co/owner/repo/resolve/main/model.safetensors"
            )
            .unwrap(),
            "https://huggingface.co/owner/repo/resolve/main/model.safetensors"
        );

        // Path traversal & shell injection must be rejected
        assert!(validate_repo_or_url("../etc/passwd").is_err());
        assert!(validate_repo_or_url("owner/repo; rm -rf /").is_err());
        assert!(validate_repo_or_url("owner/$(whoami)").is_err());
        assert!(validate_repo_or_url("owner/`id`").is_err());
        assert!(validate_repo_or_url("http://insecure.example.com/a").is_err());
        assert!(validate_repo_or_url("single_segment").is_err());
        assert!(validate_repo_or_url("-bad/repo").is_err());
    }

    #[test]
    fn custom_catalog_store_add_list_delete_atomically() {
        let dir = std::env::temp_dir().join(format!("mira-catalog-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let store = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));

        let req = CatalogAddRequest {
            node: "wsl_cuda".to_string(),
            modality: "image".to_string(),
            repo_or_url: "black-forest-labs/FLUX.1-schnell".to_string(),
            name: Some("FLUX.1 Schnell".to_string()),
            default_steps: Some(4),
            default_guidance: Some(0.0),
            download_now: false,
            ..Default::default()
        };
        let entry = validate_add_request(&req).unwrap();
        store.upsert_custom(entry.clone()).unwrap();

        let listed = store.list_custom().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "black-forest-labs/FLUX.1-schnell");
        assert_eq!(listed[0].default_steps, Some(4));

        // Upsert updates existing entry rather than duplicating
        let mut updated = entry.clone();
        updated.default_steps = Some(6);
        store.upsert_custom(updated).unwrap();
        let listed2 = store.list_custom().unwrap();
        assert_eq!(listed2.len(), 1);
        assert_eq!(listed2[0].default_steps, Some(6));

        // Remove succeeds and leaves empty list
        assert!(
            store
                .remove_custom("wsl_cuda", "black-forest-labs/FLUX.1-schnell")
                .unwrap()
        );
        assert!(store.list_custom().unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mac_mlx_cache_scan_and_bounded_delete_enforces_root_boundary() {
        let dir = std::env::temp_dir().join(format!("mira-mlx-del-test-{}", Uuid::new_v4()));
        let cache_root = dir.join("mac-mlx");
        let outside_dir = dir.join("outside-secret");
        let ms_repo = cache_root.join("modelscope/models/mlx-community/Test-Model");
        let ms_mirror = cache_root.join("modelscope/models/mlx-community--Test-Model");
        fs::create_dir_all(&ms_repo).unwrap();
        fs::create_dir_all(&ms_mirror).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        fs::write(ms_repo.join("weights.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(outside_dir.join("keep.txt"), b"must stay").unwrap();

        let scanned = scan_mac_mlx_cache(&cache_root);
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].id, "mlx-community/Test-Model");
        assert!(scanned[0].deletable);

        // Traversal attempt must fail and preserve outside files
        assert!(delete_mac_mlx_cached_model(&cache_root, "../../outside-secret").is_err());
        assert!(outside_dir.join("keep.txt").is_file());

        // Symlink escape inside cache dir must be refused
        #[cfg(unix)]
        {
            let link_parent = cache_root.join("modelscope/models/evil");
            fs::create_dir_all(&link_parent).unwrap();
            std::os::unix::fs::symlink(&outside_dir, link_parent.join("escape")).unwrap();
            assert!(delete_mac_mlx_cached_model(&cache_root, "evil/escape").is_err());
            assert!(outside_dir.join("keep.txt").is_file());
        }

        // Legitimate delete removes both owner/repo and owner--repo cleanly
        assert!(delete_mac_mlx_cached_model(&cache_root, "mlx-community/Test-Model").unwrap());
        assert!(!ms_repo.exists());
        assert!(!ms_mirror.exists());
        assert!(outside_dir.join("keep.txt").is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn colab_drive_receipt_parses_verified_checkpoints_and_vlm_shards() {
        let dir = std::env::temp_dir().join(format!("mira-drive-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let receipt = serde_json::json!({
            "drive": {
                "verified": ["aaa", "bbb", "ccc", "ddd"],
                "files": [
                    { "name": "s3.safetensors", "size": "40225724328", "sha256Checksum": "aaa" },
                    { "name": "minimax_h3_image_pruned_int8_convrot.safetensors", "size": "20979314802", "sha256Checksum": "bbb" },
                    { "name": "model-00001-of-00002.safetensors", "size": "9955843688", "sha256Checksum": "ccc" },
                    { "name": "model-00002-of-00002.safetensors", "size": "9754037760", "sha256Checksum": "ddd" },
                    { "name": "config.json", "size": "5200", "sha256Checksum": "zzz" }
                ]
            }
        });
        fs::write(
            dir.join("cache-ready.json"),
            serde_json::to_string_pretty(&receipt).unwrap(),
        )
        .unwrap();

        let items = build_colab_catalog_items(&dir, None, false);
        assert!(items.iter().any(|m| m.id == "colab/s3.safetensors"
            && m.status == "drive_verified"
            && m.size_gb == Some(40.23)));
        assert!(items.iter().any(|m| m.id == "colab/remote-vlm"
            && m.status == "drive_verified"
            && m.size_gb == Some(19.71)));
        // When gate reports an explicit VLM model, surface that model ID cleanly
        let overview = serde_json::json!({ "vlm": { "model": "qwen3.8-27b-vlm" } });
        let items_with_overview = build_colab_catalog_items(&dir, Some(&overview), true);
        assert!(
            items_with_overview
                .iter()
                .any(|m| m.id == "colab/qwen3.8-27b-vlm"
                    && m.status == "loaded"
                    && m.size_gb == Some(19.71))
        );
        // Non-safetensors metadata files are filtered out
        assert!(!items.iter().any(|m| m.repo_or_url == "config.json"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalize_catalog_node_preserves_custom_configured_ids_and_aliases() {
        assert_eq!(normalize_catalog_node("mac").unwrap(), "mac_local");
        assert_eq!(normalize_catalog_node("wsl").unwrap(), "wsl_cuda");
        assert_eq!(normalize_catalog_node("colab_gate").unwrap(), "colab");
        assert_eq!(normalize_catalog_node("rtx_lab").unwrap(), "rtx_lab");
        assert_eq!(normalize_catalog_node("colab_g4").unwrap(), "colab_g4");
        assert!(normalize_catalog_node("../bad").is_err());
        assert!(normalize_catalog_node("bad/node").is_err());

        let mut cfg = crate::config::MiraConfig::default();
        cfg.nodes.insert(
            "rtx_lab".to_string(),
            crate::config::NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("lab-host".to_string()),
                ..Default::default()
            },
        );
        assert_eq!(
            normalize_catalog_node_for_config("RTX_LAB", &cfg).unwrap(),
            "rtx_lab"
        );
        assert_eq!(
            normalize_catalog_node_for_config("wsl", &cfg).unwrap(),
            "wsl_cuda"
        );
        assert_eq!(normalize_catalog_node("provider").unwrap(), "external");
    }

    #[test]
    fn colab_four_state_classifier_never_conflates_drive_vm_gpu_or_sleeping() {
        // 1) Drive verified while sleeping -> drive_verified + runtime sleeping (0-CU)
        assert_eq!(
            classify_colab_asset_state(true, false, false, true, "sleeping"),
            (ColabAssetStage::DriveVerified, "drive_verified", "sleeping")
        );
        // 2) Downloaded to VM while ready but not loaded in GPU -> vm_cached + runtime ready
        assert_eq!(
            classify_colab_asset_state(true, true, false, true, "ready"),
            (ColabAssetStage::VmCached, "drive_verified", "ready")
        );
        // 3) GPU runtime loaded -> gpu_loaded + runtime loaded
        assert_eq!(
            classify_colab_asset_state(true, true, true, true, "ready"),
            (ColabAssetStage::GpuLoaded, "drive_verified", "loaded")
        );
        // 4) Unverified + sleeping -> sleeping
        assert_eq!(
            classify_colab_asset_state(false, false, false, true, "sleeping"),
            (ColabAssetStage::Sleeping, "remote", "sleeping")
        );
        // 5) Unverified + unreachable -> unavailable
        assert_eq!(
            classify_colab_asset_state(false, false, false, false, "offline"),
            (ColabAssetStage::Unavailable, "unavailable", "stopped")
        );
        // Never report gpu_loaded if gate is sleeping even if stale flag was true
        assert_eq!(
            classify_colab_asset_state(true, true, true, true, "sleeping"),
            (ColabAssetStage::DriveVerified, "drive_verified", "sleeping")
        );
    }

    #[test]
    fn external_openai_provider_registration_validates_and_disables_file_delete() {
        let req = CatalogAddRequest {
            node: "external".to_string(),
            modality: "chat".to_string(),
            repo_or_url: "gpt-4o-mini".to_string(),
            name: Some("OpenAI GPT-4o Mini".to_string()),
            source: Some("provider".to_string()),
            endpoint_url: Some("https://api.example.com/v1".to_string()),
            download_now: true,
            ..Default::default()
        };
        let entry = validate_add_request(&req).unwrap();
        assert_eq!(entry.id, "gpt-4o-mini");
        assert_eq!(entry.node, "external");
        assert_eq!(entry.source.as_deref(), Some("provider"));
        assert_eq!(
            entry.endpoint_url.as_deref(),
            Some("https://api.example.com/v1")
        );

        // SSRF metadata endpoint rejected
        let bad = CatalogAddRequest {
            node: "external".to_string(),
            modality: "chat".to_string(),
            repo_or_url: "gpt-4o-mini".to_string(),
            source: Some("provider".to_string()),
            endpoint_url: Some("http://169.254.169.254/latest/meta-data".to_string()),
            ..Default::default()
        };
        assert!(validate_add_request(&bad).is_err());
    }

    #[test]
    fn local_import_validates_complete_mlx_and_rejects_incomplete_or_empty_paths() {
        let dir = std::env::temp_dir().join(format!("mira-import-test-{}", Uuid::new_v4()));
        let valid_mlx = dir.join("owner").join("Tiny-MLX-4bit");
        fs::create_dir_all(&valid_mlx).unwrap();
        fs::write(
            valid_mlx.join("config.json"),
            r#"{"model_type":"qwen3","quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(valid_mlx.join("model.safetensors"), vec![1u8; 4096]).unwrap();

        let store = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));
        let (model, insp) = import_local_model(
            &store,
            &CatalogImportRequest {
                node: "mac_local".to_string(),
                path: valid_mlx.to_string_lossy().into_owned(),
                name: Some("Tiny MLX".to_string()),
                modality: None,
            },
            None,
        )
        .unwrap();
        assert_eq!(model.source, "imported");
        assert_eq!(model.format.as_deref(), Some("mlx"));
        assert_eq!(model.quantization.as_deref(), Some("4bit"));
        assert!(insp.logical_size_bytes >= 4096);
        let saved = store.list_custom().unwrap();
        assert_eq!(saved.len(), 1);
        assert_eq!(
            saved[0].managed_path.as_deref(),
            Some(insp.canonical_path.as_str())
        );

        // Reject directory with config.json only (no weights)
        let empty_dir = dir.join("empty-model");
        fs::create_dir_all(&empty_dir).unwrap();
        fs::write(empty_dir.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        assert!(inspect_local_import_path(&empty_dir).is_err());

        // Reject incomplete download with .aria2 sidecar
        let incomplete = dir.join("incomplete-model");
        fs::create_dir_all(&incomplete).unwrap();
        fs::write(incomplete.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        fs::write(incomplete.join("model.safetensors"), vec![0u8; 1024]).unwrap();
        fs::write(incomplete.join("model.safetensors.aria2"), b"part").unwrap();
        assert!(inspect_local_import_path(&incomplete).is_err());

        // Reject non-existent path
        assert!(inspect_local_import_path(&dir.join("does-not-exist")).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mac_asset_graph_deduplicates_shared_mmproj_draft_and_wrapper_symlinks() {
        let dir = std::env::temp_dir().join(format!("mira-asset-graph-{}", Uuid::new_v4()));
        let models_root = dir.join("models");
        let official_dir = models_root.join("meta-models").join("Glimmer-GGUF");
        let community_dir = models_root.join("community").join("Glimmer-Abliterated");
        let draft_dir = models_root.join("meta-models").join("Glimmer-Draft");
        let real_mlx = models_root.join("dsif2012").join("Qwen4-Real");
        let wrapper_mlx = models_root.join("splash-wrappers").join("Qwen4-Wrapper");
        fs::create_dir_all(&official_dir).unwrap();
        fs::create_dir_all(&community_dir).unwrap();
        fs::create_dir_all(&draft_dir).unwrap();
        fs::create_dir_all(&real_mlx).unwrap();
        fs::create_dir_all(&wrapper_mlx).unwrap();

        let official_gguf = official_dir.join("glimmer-official.gguf");
        let shared_mmproj = official_dir.join("mmproj-glimmer.gguf");
        let community_gguf = community_dir.join("glimmer-community.gguf");
        let draft_weights = draft_dir.join("draft.safetensors");
        let real_weights = real_mlx.join("model.safetensors");
        fs::write(&official_gguf, vec![1u8; 10_000]).unwrap();
        fs::write(&shared_mmproj, vec![2u8; 4_000]).unwrap();
        fs::write(&community_gguf, vec![3u8; 12_000]).unwrap();
        fs::write(&draft_weights, vec![4u8; 2_000]).unwrap();
        fs::write(&real_weights, vec![5u8; 20_000]).unwrap();
        fs::write(wrapper_mlx.join("config.json"), b"{}").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real_weights, wrapper_mlx.join("model.safetensors")).unwrap();

        let mut specs = BTreeMap::new();
        specs.insert(
            "official/glimmer".to_string(),
            ModelSpec {
                model_id: "official/glimmer".to_string(),
                model_dir: official_gguf.to_string_lossy().into_owned(),
                mmproj_path: Some(shared_mmproj.to_string_lossy().into_owned()),
                draft_dir: Some(draft_dir.to_string_lossy().into_owned()),
                format: "gguf".to_string(),
                supports_vision: true,
                vision_status: "ready".to_string(),
                ..Default::default()
            },
        );
        specs.insert(
            "community/glimmer".to_string(),
            ModelSpec {
                model_id: "community/glimmer".to_string(),
                model_dir: community_gguf.to_string_lossy().into_owned(),
                mmproj_path: Some(shared_mmproj.to_string_lossy().into_owned()),
                draft_dir: Some(draft_dir.to_string_lossy().into_owned()),
                format: "gguf".to_string(),
                supports_vision: true,
                vision_status: "shared_mmproj".to_string(),
                ..Default::default()
            },
        );
        specs.insert(
            "wrapper/qwen4".to_string(),
            ModelSpec {
                model_id: "wrapper/qwen4".to_string(),
                model_dir: wrapper_mlx.to_string_lossy().into_owned(),
                format: "mlx".to_string(),
                ..Default::default()
            },
        );

        let auth_roots = vec![fs::canonicalize(&models_root).unwrap()];
        let graph = inspect_mac_asset_graph(&specs, &dir.join("mac-mlx"), &[], &auth_roots);

        let off = &graph["official/glimmer"];
        assert_eq!(off.logical_size_bytes, 14_000); // 10k target + 4k mmproj
        assert_eq!(off.reclaimable_bytes, 10_000); // shared mmproj & draft excluded!
        assert!(off.mmproj_shared);
        assert!(
            off.shared_kept_files
                .iter()
                .any(|f| f.canonical_path.ends_with("mmproj-glimmer.gguf"))
        );
        assert!(
            off.shared_kept_files
                .iter()
                .any(|f| f.canonical_path.ends_with("draft.safetensors"))
        );
        assert_eq!(off.files_to_delete.len(), 1);
        assert!(
            off.files_to_delete[0]
                .0
                .path
                .ends_with("glimmer-official.gguf")
        );

        #[cfg(unix)]
        {
            let wrap = &graph["wrapper/qwen4"];
            assert_eq!(wrap.logical_size_bytes, 20_002); // 20k symlinked weight + 2b config.json
            assert_eq!(wrap.reclaimable_bytes, 2); // only config.json reclaimed, real weight kept!
            assert!(
                wrap.shared_kept_files
                    .iter()
                    .any(|f| f.canonical_path.ends_with("model.safetensors"))
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn multi_ssh_catalog_reports_per_node_inventory_and_offline_honesty() {
        let dir = std::env::temp_dir().join(format!("mira-multi-ssh-cat-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("hf").to_string_lossy().into_owned();
        fs::create_dir_all(&cfg.llm.models_root).unwrap();

        cfg.nodes.insert(
            "wsl_cuda".to_string(),
            crate::config::NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("wsl-box".to_string()),
                ..Default::default()
            },
        );
        cfg.nodes.insert(
            "rtx_lab".to_string(),
            crate::config::NodeConfig {
                enabled: true,
                kind: crate::nodes::KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("rtx-lab-box".to_string()),
                ..Default::default()
            },
        );

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let telemetry = crate::telemetry::TelemetryHub::new(
            Arc::clone(&arbiter),
            Arc::clone(&ledger),
            true,
            false,
        );
        let jobs = JobRegistry::new();
        let live_cfg = Arc::new(std::sync::RwLock::new(cfg.clone()));
        let wsl = WslRunner::new(
            Arc::clone(&live_cfg),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            Arc::clone(&telemetry),
        );
        let colab = ColabClient::new(
            Arc::clone(&live_cfg),
            Arc::clone(&telemetry),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            dir.join("outputs"),
        );
        let store = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));

        // Seed online cache for wsl_cuda and offline stale cache for rtx_lab
        wsl.seed_node_cache_report(
            "wsl_cuda",
            WslCacheReport {
                cache_dir: "/srv/mira/cache/models".to_string(),
                max_gb: 80,
                total_gb: 12.5,
                entries: vec![crate::wsl::WslCacheEntry {
                    name: "modelscope/Tongyi-MAI/Z-Image-Turbo".to_string(),
                    size_mb: 12_800.0,
                    mtime: 1_700_000_000,
                    path: Some(
                        "/srv/mira/cache/models/modelscope/models/Tongyi-MAI/Z-Image-Turbo"
                            .to_string(),
                    ),
                    size_bytes: Some(13_421_772_800),
                }],
                pruned: vec![],
                disk_free_gb: Some(140.0),
                disk_total_gb: Some(500.0),
                last_updated: Some("2026-12-24T10:00:00Z".to_string()),
                offline: Some(false),
            },
            Some("2026-12-24T10:00:00Z".to_string()),
            false,
            None,
        );
        wsl.seed_node_cache_report(
            "rtx_lab",
            WslCacheReport {
                cache_dir: "/data/mira-models".to_string(),
                max_gb: 120,
                total_gb: 24.0,
                entries: vec![crate::wsl::WslCacheEntry {
                    name: "models--Wan-AI--Wan2.2-TI2V-5B-Diffusers".to_string(),
                    size_mb: 24_576.0,
                    mtime: 1_700_000_100,
                    path: Some(
                        "/data/mira-models/hf/hub/models--Wan-AI--Wan2.2-TI2V-5B-Diffusers"
                            .to_string(),
                    ),
                    size_bytes: Some(25_769_803_776),
                }],
                pruned: vec![],
                disk_free_gb: Some(88.5),
                disk_total_gb: Some(1000.0),
                last_updated: Some("2026-12-24T09:30:00Z".to_string()),
                offline: Some(true),
            },
            Some("2026-12-24T09:30:00Z".to_string()),
            true,
            Some("ssh connection timed out".to_string()),
        );

        let resp = build_unified_catalog_with_context(
            &store,
            &arbiter,
            &wsl,
            &colab,
            Some(&jobs),
            Some(&cfg),
            false,
        )
        .await;

        let wsl_item = resp
            .models
            .iter()
            .find(|m| m.node == "wsl_cuda" && m.id == "Tongyi-MAI/Z-Image-Turbo")
            .expect("wsl_cuda cached entry present");
        assert_eq!(wsl_item.status, "cached");
        assert_eq!(wsl_item.offline, None);
        assert_eq!(wsl_item.can_delete_files, Some(true));

        let lab_item = resp
            .models
            .iter()
            .find(|m| m.node == "rtx_lab" && m.id == "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
            .expect("rtx_lab cached entry present with exact node_id");
        assert_eq!(lab_item.status, "offline");
        assert_eq!(lab_item.offline, Some(true));
        assert_eq!(
            lab_item.last_updated.as_deref(),
            Some("2026-12-24T09:30:00Z")
        );
        assert_eq!(lab_item.install_state.as_deref(), Some("unavailable"));
        assert_eq!(lab_item.can_delete_files, Some(false));

        // Verify summary.node_storage has Mac + wsl_cuda + rtx_lab
        assert!(
            resp.summary
                .node_storage
                .iter()
                .any(|s| s.node == "mac_local" && s.total_gb.is_some())
        );
        let wsl_storage = resp
            .summary
            .node_storage
            .iter()
            .find(|s| s.node == "wsl_cuda")
            .unwrap();
        assert_eq!(wsl_storage.free_gb, Some(140.0));
        let lab_storage = resp
            .summary
            .node_storage
            .iter()
            .find(|s| s.node == "rtx_lab")
            .unwrap();
        assert_eq!(lab_storage.offline, Some(true));
        assert_eq!(
            lab_storage.last_updated.as_deref(),
            Some("2026-12-24T09:30:00Z")
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
