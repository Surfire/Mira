use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::watch;
use tracing::{info, warn};
use uuid::Uuid;

use crate::arbiter::Arbiter;
use crate::catalog::{
    CatalogStore, CustomModelEntry, infer_modality_from_name, inspect_local_import_path,
    normalize_catalog_modality, normalize_catalog_node_for_config, validate_repo_or_url,
};
use crate::config::{MiraConfig, NodeConfig, expand_tilde};
use crate::gguf::{
    check_weight_file, extract_quant_from_filename, gguf_target_stem, is_draft_filename,
    is_other_companion_filename, is_projector_filename, mmproj_precision_priority,
};
use crate::jobs::{DownloadProgressUpdate, JobRegistry, JobTaskGuard};
use crate::ledger::{JobRecord, Ledger};
use crate::wsl::WslRunner;

const DEFAULT_HF_PRIMARY: &str = "https://huggingface.co";
const DEFAULT_HF_MIRROR: &str = "https://hf-mirror.com";
const DEFAULT_MODELSCOPE_BASE: &str = "https://www.modelscope.cn";
const DEFAULT_RAYBURST_PORT: u16 = 29100;
const PREVIEW_HASH_MAX_BYTES: u64 = 64 * 1024 * 1024;
const USER_AGENT: &str = "Mira/0.2";

/// Secret wrapper that NEVER leaks its inner value via `Debug`, `Display`, or serialization.
#[derive(Clone)]
pub struct RedactedSecret(String);

impl RedactedSecret {
    pub fn new(raw: impl Into<String>) -> Self {
        Self(raw.into())
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for RedactedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

fn default_mac_node() -> String {
    "mac_local".to_string()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DownloadPreviewRequest {
    #[serde(default)]
    pub source: Option<String>, // "auto" | "hf" | "modelscope" | "url"
    pub repo_or_url: String,
    #[serde(default = "default_mac_node")]
    pub node: String,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub modality: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DownloadPreviewFile {
    pub rfilename: String,
    pub size_bytes: Option<u64>,
    pub sha256: Option<String>,
    #[serde(skip)]
    git_blob: Option<String>,
    pub role: String, // "target" | "mmproj" | "draft" | "config" | "tokenizer" | "other"
    pub quant_tag: Option<String>,
    pub selected_default: bool,
    pub already_present: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadPreviewResponse {
    pub ok: bool,
    pub source: String, // "hf" | "modelscope" | "url"
    pub repo_or_url: String,
    pub revision: String,
    pub node: String,
    pub target_dir: String,
    pub disk_free_bytes: Option<u64>,
    pub estimated_total_bytes: u64,
    pub license: Option<String>,
    pub gated: bool,
    pub requires_custom_code: bool,
    pub custom_code_files: Vec<String>,
    pub recommended_files: Vec<String>,
    pub manifest_digest: String,
    pub files: Vec<DownloadPreviewFile>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DownloadExecuteRequest {
    #[serde(default = "default_mac_node")]
    pub node: String,
    pub repo_or_url: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub files: Option<Vec<String>>,
    #[serde(default)]
    pub modality: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub target_subdir: Option<String>,
    #[serde(default)]
    pub default_steps: Option<u32>,
    #[serde(default)]
    pub default_guidance: Option<f32>,
    #[serde(default)]
    pub confirm: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_digest: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadExecuteResponse {
    pub ok: bool,
    pub already_installed: bool,
    pub target_dir: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files_reused: Vec<String>,
    pub job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PreviewConfig {
    pub hf_endpoints: Vec<String>,
    pub modelscope_base: String,
    pub hf_token: Option<RedactedSecret>,
    pub timeout: Duration,
    /// Only enabled in unit tests targeting local mock HTTP servers.
    pub allow_http_urls: bool,
    /// Disable proxy env vars for loopback unit test servers.
    pub no_proxy: bool,
}

impl PreviewConfig {
    pub fn from_mira_config(cfg: &MiraConfig) -> Self {
        let mut endpoints = Vec::new();
        if let Ok(env_ep) = std::env::var("HF_ENDPOINT") {
            let trimmed = env_ep.trim().trim_end_matches('/');
            if !trimmed.is_empty() {
                endpoints.push(trimmed.to_string());
            }
        }
        if !endpoints.iter().any(|e| e == DEFAULT_HF_PRIMARY) {
            endpoints.push(DEFAULT_HF_PRIMARY.to_string());
        }
        if let Some(node_ep) = cfg
            .nodes
            .get("wsl_cuda")
            .and_then(|n| n.hf_endpoint.as_deref())
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
            && !endpoints.iter().any(|e| e == node_ep)
        {
            endpoints.push(node_ep.to_string());
        }
        if !endpoints.iter().any(|e| e == DEFAULT_HF_MIRROR) {
            endpoints.push(DEFAULT_HF_MIRROR.to_string());
        }
        let hf_token = std::env::var("HF_TOKEN")
            .ok()
            .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(RedactedSecret::new);
        Self {
            hf_endpoints: endpoints,
            modelscope_base: DEFAULT_MODELSCOPE_BASE.to_string(),
            hf_token,
            timeout: Duration::from_secs(20),
            allow_http_urls: false,
            no_proxy: false,
        }
    }

    fn download_get(
        &self,
        client: &reqwest::Client,
        source: &str,
        url: &str,
    ) -> reqwest::RequestBuilder {
        let request = client.get(url);
        if source == "hf"
            && let Some(token) = &self.hf_token
            && reqwest::Url::parse(url).is_ok_and(|u| {
                u.origin().ascii_serialization() == DEFAULT_HF_PRIMARY
                    && u.username().is_empty()
                    && u.password().is_none()
            })
        {
            return request.bearer_auth(token.expose());
        }
        request
    }

    fn build_http_client(&self) -> Result<reqwest::Client> {
        let mut b = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(10))
            .redirect(download_redirects())
            .timeout(self.timeout);
        if self.no_proxy {
            b = b.no_proxy();
        }
        b.build().context("failed to build HTTP client")
    }
}

// reqwest strips Authorization across hosts/ports. Also reject a protocol
// downgrade on the same host and port, including through intermediate redirects.
fn download_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        if attempt
            .previous()
            .last()
            .is_some_and(|url| url.scheme() == "https")
            && attempt.url().scheme() != "https"
        {
            attempt.stop()
        } else {
            reqwest::redirect::Policy::limited(10).redirect(attempt)
        }
    })
}

#[derive(Debug, Clone)]
pub struct RayburstConfig {
    pub rpc_url: String,
    pub secret: Option<RedactedSecret>,
    pub poll_interval: Duration,
    pub probe_timeout: Duration,
}

impl RayburstConfig {
    pub fn default_config_path() -> PathBuf {
        expand_tilde("~/Library/Application Support/dev.aninsomniacy.rayburst/config.json")
    }

    pub fn detect_default() -> Option<Self> {
        Self::from_config_path(&Self::default_config_path())
    }

    /// Read Rayburst's local JSON-RPC endpoint and `rpcSecret` in memory only.
    /// NEVER logs, prints, or serializes `rpcSecret`.
    pub fn from_config_path(path: &Path) -> Option<Self> {
        let raw = fs::read_to_string(path).ok()?;
        let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
        let prefs = val.get("preferences").unwrap_or(&val);
        let port = prefs
            .get("rpcListenPort")
            .or_else(|| val.get("rpcListenPort"))
            .and_then(|v| v.as_u64())
            .and_then(|p| u16::try_from(p).ok())
            .filter(|&p| p > 0)
            .unwrap_or(DEFAULT_RAYBURST_PORT);
        let secret = prefs
            .get("rpcSecret")
            .or_else(|| val.get("rpcSecret"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(RedactedSecret::new);
        Some(Self {
            rpc_url: format!("http://127.0.0.1:{port}/jsonrpc"),
            secret,
            poll_interval: Duration::from_millis(350),
            probe_timeout: Duration::from_millis(1500),
        })
    }

    pub fn direct(rpc_url: impl Into<String>, secret: Option<String>) -> Self {
        Self {
            rpc_url: rpc_url.into(),
            secret: secret.filter(|s| !s.is_empty()).map(RedactedSecret::new),
            poll_interval: Duration::from_millis(50),
            probe_timeout: Duration::from_millis(1500),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DownloadRuntimeConfig {
    pub preview: PreviewConfig,
    pub rayburst: Option<RayburstConfig>,
    pub allow_http_urls: bool,
    pub no_proxy_downloads: bool,
}

impl DownloadRuntimeConfig {
    pub fn from_mira_config(cfg: &MiraConfig) -> Self {
        Self {
            preview: PreviewConfig::from_mira_config(cfg),
            rayburst: RayburstConfig::detect_default().or_else(|| {
                Some(RayburstConfig {
                    rpc_url: format!("http://127.0.0.1:{DEFAULT_RAYBURST_PORT}/jsonrpc"),
                    secret: None,
                    poll_interval: Duration::from_millis(350),
                    probe_timeout: Duration::from_millis(1200),
                })
            }),
            allow_http_urls: false,
            no_proxy_downloads: false,
        }
    }
}

/// Sanitize a string so the Rayburst RPC secret can NEVER appear in logs, errors, or job snapshots.
fn sanitize_secret_text(input: &str, secret: Option<&RedactedSecret>) -> String {
    let Some(sec) = secret else {
        return input.to_string();
    };
    if sec.is_empty() {
        return input.to_string();
    }
    input.replace(sec.expose(), "<redacted>")
}

pub fn validate_revision(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(anyhow!("revision must be 1..=128 characters"));
    }
    if trimmed.contains("..")
        || trimmed.starts_with('/')
        || trimmed.starts_with('-')
        || trimmed.contains('\\')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
    {
        return Err(anyhow!("invalid revision '{trimmed}'"));
    }
    Ok(trimmed.to_string())
}

pub fn validate_relative_rfilename(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 512 {
        return Err(anyhow!("filename must be 1..=512 characters"));
    }
    if trimmed.starts_with('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.chars().any(|c| c.is_control())
    {
        return Err(anyhow!("invalid relative filename '{trimmed}'"));
    }
    let path = Path::new(trimmed);
    let mut normalized = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg
                    .to_str()
                    .ok_or_else(|| anyhow!("non-UTF8 filename segment"))?;
                if s.is_empty() || s == "." || s == ".." {
                    return Err(anyhow!("invalid path segment in '{trimmed}'"));
                }
                normalized.push(s);
            }
            _ => {
                return Err(anyhow!(
                    "filename '{trimmed}' contains forbidden path traversal or root component"
                ));
            }
        }
    }
    if normalized.is_empty() {
        return Err(anyhow!("empty filename '{trimmed}'"));
    }
    Ok(normalized.join("/"))
}

pub fn validate_target_subdir(raw: &str) -> Result<PathBuf> {
    let cleaned = validate_relative_rfilename(raw)?;
    Ok(PathBuf::from(cleaned))
}

fn validate_repo_or_url_for_config(raw: &str, allow_http_urls: bool) -> Result<String> {
    let trimmed = raw.trim();
    if allow_http_urls && trimmed.starts_with("http://") {
        if trimmed.contains("..")
            || trimmed.contains('\0')
            || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
        {
            return Err(anyhow!("invalid http URL"));
        }
        return Ok(trimmed.to_string());
    }
    validate_repo_or_url(trimmed)
}

fn normalize_source_hint(raw: Option<&str>, repo_or_url: &str) -> Result<&'static str> {
    let explicit = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    match explicit.as_deref() {
        None | Some("auto") => {
            if repo_or_url.starts_with("https://") || repo_or_url.starts_with("http://") {
                Ok("url")
            } else if repo_or_url.starts_with("hf:") {
                Ok("hf")
            } else if repo_or_url.starts_with("modelscope:") {
                Ok("modelscope")
            } else {
                Ok("auto")
            }
        }
        Some("hf") | Some("huggingface") => Ok("hf"),
        Some("modelscope") | Some("ms") => Ok("modelscope"),
        Some("url") | Some("http") | Some("https") => Ok("url"),
        Some(other) => Err(anyhow!(
            "unsupported download source '{other}'; expected auto, hf, modelscope, or url"
        )),
    }
}

fn strip_repo_prefix(repo_or_url: &str) -> &str {
    repo_or_url
        .strip_prefix("hf:")
        .or_else(|| repo_or_url.strip_prefix("modelscope:"))
        .unwrap_or(repo_or_url)
}

fn filename_from_url(url: &str) -> String {
    if let Ok(parsed) = reqwest::Url::parse(url)
        && let Some(seg) = parsed
            .path_segments()
            .and_then(|mut s| s.rfind(|p| !p.is_empty()))
    {
        let decoded = percent_decode_simple(seg);
        if validate_relative_rfilename(&decoded).is_ok() {
            return decoded;
        }
    }
    "model.gguf".to_string()
}

fn percent_decode_simple(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Resolve the canonical Mac download target directory under `models_root`:
/// - `owner/repo` (or `hf:owner/repo`, `modelscope:owner/repo`) -> `<models_root>/<owner>/<repo>`
/// - HF resolve URL `https://<host>/<owner>/<repo>/resolve/...` -> `<models_root>/<owner>/<repo>`
/// - Generic direct URL -> `<models_root>/downloads/<stem>`
/// - Explicit `target_subdir` -> `<models_root>/<target_subdir>`
pub fn resolve_mac_target_dir(
    models_root: &Path,
    repo_or_url: &str,
    target_subdir: Option<&str>,
) -> Result<PathBuf> {
    if let Some(sub) = target_subdir.map(str::trim).filter(|s| !s.is_empty()) {
        let rel = validate_target_subdir(sub)?;
        return Ok(models_root.join(rel));
    }

    if repo_or_url.starts_with("https://") || repo_or_url.starts_with("http://") {
        if let Ok(parsed) = reqwest::Url::parse(repo_or_url) {
            let segs: Vec<&str> = parsed
                .path_segments()
                .map(|s| s.filter(|p| !p.is_empty()).collect())
                .unwrap_or_default();
            // Recognize HF-style `<owner>/<repo>/resolve/<rev>/...`
            if segs.len() >= 4
                && segs[2] == "resolve"
                && validate_relative_rfilename(segs[0]).is_ok()
                && validate_relative_rfilename(segs[1]).is_ok()
            {
                return Ok(models_root.join(segs[0]).join(segs[1]));
            }
        }
        let fname = filename_from_url(repo_or_url);
        let stem = gguf_target_stem(&fname);
        let safe_stem = stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect::<String>();
        let leaf = if safe_stem.is_empty() {
            "model".to_string()
        } else {
            safe_stem
        };
        return Ok(models_root.join("downloads").join(leaf));
    }

    let body = strip_repo_prefix(repo_or_url);
    let parts: Vec<&str> = body.split('/').collect();
    if parts.len() == 2 {
        let owner = validate_relative_rfilename(parts[0])?;
        let repo = validate_relative_rfilename(parts[1])?;
        return Ok(models_root.join(owner).join(repo));
    }
    Err(anyhow!(
        "cannot derive target directory from '{repo_or_url}'"
    ))
}

/// Query exact free disk bytes for `path` (or nearest existing ancestor) via `statvfs`.
pub fn disk_free_bytes_for_path(path: &Path) -> Option<u64> {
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
            st.f_frsize as u128
        } else {
            st.f_bsize as u128
        };
        let free = (st.f_bavail as u128).saturating_mul(frsize);
        Some(u64::try_from(free).unwrap_or(u64::MAX))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn compute_file_sha256(path: &Path) -> Result<String> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    std::io::copy(
        &mut std::io::BufReader::with_capacity(1024 * 1024, file),
        &mut hasher,
    )?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// Strict file completeness & integrity proof:
/// 1. File exists and passes `weight_file_incomplete_reason` (no `.aria2`/`.part` markers,
///    non-zero size, OS `SEEK_HOLE` sparse hole check, safetensors header/tensor bounds).
/// 2. Matches `expected_size` when provided.
/// 3. Matches `expected_sha256` when provided (unless `skip_hash` is set for fast preview on huge files).
pub fn verify_file_complete(
    path: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
    skip_hash: bool,
) -> Result<(), String> {
    verify_download_file(
        path,
        expected_size,
        expected_sha256.filter(|_| !skip_hash),
        false,
    )
}

fn verify_download_file(
    path: &Path,
    expected_size: Option<u64>,
    expected_hash: Option<&str>,
    staged: bool,
) -> Result<(), String> {
    if let Some(reason) = check_weight_file(path, staged) {
        return Err(reason);
    }
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat file: {e}"))?;
    let actual_size = meta.len();
    if let Some(exp) = expected_size
        && actual_size != exp
    {
        return Err(format!(
            "size mismatch (expected {exp} bytes, got {actual_size} bytes)"
        ));
    }
    if let Some(exp_hash) = expected_hash {
        let actual_hash = if exp_hash.len() == 40 {
            let mut file = File::open(path).map_err(|e| e.to_string())?;
            let mut git = sha1::Sha1::new();
            git.update(format!("blob {actual_size}\0"));
            std::io::copy(&mut file, &mut git).map_err(|e| e.to_string())?;
            format!("{:x}", git.finalize())
        } else {
            compute_file_sha256(path).map_err(|e| format!("sha256 verification error: {e}"))?
        };
        if !actual_hash.eq_ignore_ascii_case(exp_hash) {
            return Err(format!(
                "file digest mismatch (expected {}, got {})",
                exp_hash.to_ascii_lowercase(),
                actual_hash
            ));
        }
    }
    Ok(())
}

fn check_preview_already_present(
    path: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> bool {
    let skip_hash = expected_size.is_some_and(|s| s > PREVIEW_HASH_MAX_BYTES)
        || fs::metadata(path)
            .map(|m| m.len() > PREVIEW_HASH_MAX_BYTES)
            .unwrap_or(false);
    expected_sha256.is_some()
        && verify_file_complete(path, expected_size, expected_sha256, skip_hash).is_ok()
}

/// Classify a repository file into `"target" | "mmproj" | "draft" | "config" | "tokenizer" | "other"`.
pub fn classify_file_role(rfilename: &str) -> &'static str {
    let lower_full = rfilename.to_ascii_lowercase();
    let fname = Path::new(rfilename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rfilename);
    let lower = fname.to_ascii_lowercase();

    if lower.ends_with(".py")
        || lower.ends_with(".md")
        || lower.starts_with("readme")
        || lower.starts_with("license")
        || lower == ".gitattributes"
        || lower == ".gitignore"
        || lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".webp")
        || lower.ends_with(".gif")
        || lower.ends_with(".svg")
    {
        return "other";
    }

    if lower.ends_with(".gguf") {
        if is_projector_filename(fname) {
            return "mmproj";
        }
        if is_draft_filename(fname)
            || lower_full.contains("/draft")
            || lower_full.contains("assistant")
        {
            return "draft";
        }
        if is_other_companion_filename(fname) {
            return "other";
        }
        return "target";
    }

    if matches!(
        lower.as_str(),
        "tokenizer.json"
            | "tokenizer_config.json"
            | "tokenizer.model"
            | "special_tokens_map.json"
            | "added_tokens.json"
            | "vocab.json"
            | "vocab.txt"
            | "merges.txt"
            | "sentencepiece.bpe.model"
            | "tiktoken.model"
            | "spiece.model"
    ) {
        return "tokenizer";
    }

    if matches!(
        lower.as_str(),
        "config.json"
            | "generation_config.json"
            | "preprocessor_config.json"
            | "video_preprocessor_config.json"
            | "chat_template.jinja"
            | "chat_template.json"
            | "model.safetensors.index.json"
            | "model_index.json"
            | "params.json"
            | "adapter_config.json"
    ) || lower.ends_with(".index.json")
    {
        return "config";
    }

    if lower.ends_with(".safetensors")
        || lower.ends_with(".npz")
        || lower.ends_with(".ckpt")
        || lower.ends_with(".onnx")
        || lower.ends_with(".pt")
        || lower.ends_with(".pth")
        || (lower.ends_with(".bin")
            && (lower.contains("model") || lower.contains("weight") || lower.contains("pytorch")))
    {
        if lower_full.contains("draft") || lower_full.contains("dflash") {
            return "draft";
        }
        return "target";
    }

    "other"
}

fn extract_quant_tag(rfilename: &str, role: &str) -> Option<String> {
    let fname = Path::new(rfilename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rfilename);
    if role == "mmproj" {
        let upper = fname.to_ascii_uppercase();
        for tag in ["BF16", "F16", "FP16", "Q8_0", "INT4", "Q4_K", "F32"] {
            if upper.contains(tag) {
                return Some(tag.to_string());
            }
        }
    }
    if let Some(q) = extract_quant_from_filename(fname) {
        return Some(q);
    }
    // Check parent directory segment (e.g. `Q4_K_M/model-00001-of-00003.gguf`)
    if let Some(parent) = Path::new(rfilename)
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
    {
        let probe = format!("model-{parent}.gguf");
        if let Some(q) = extract_quant_from_filename(&probe) {
            return Some(q);
        }
    }
    None
}

/// Deterministic preference rank for selecting a single recommended GGUF quant in multi-quant repos.
/// Lower score = higher priority. Balances quality and memory footprint (`Q4_K_M`/`Q4_K` first).
fn gguf_quant_preference_rank(quant: Option<&str>) -> u8 {
    let Some(q) = quant else {
        return 90;
    };
    let u = q.to_ascii_uppercase();
    match u.as_str() {
        "Q4_K_M" | "UD-Q4_K_XL" | "UD-Q4_K_M" | "INT4-Q4_K_M" => 0,
        "INT4-Q4_K" | "Q4_K" => 1,
        "Q4_K_S" | "INT4-Q4_K_S" | "UD-Q4_K_S" | "IQ4_XS" | "UD-IQ4_XS" | "IQ4_NL" => 2,
        "Q5_K_M" | "UD-Q5_K_XL" | "Q5_K_S" => 3,
        "Q6_K" | "UD-Q6_K_XL" => 4,
        "Q8_0" | "UD-Q8_K_XL" => 5,
        "Q4_0" | "Q4_1" | "INT4" | "MXFP4" | "NVFP4" => 6,
        "Q3_K_M" | "Q3_K_L" | "Q3_K_S" | "UD-Q3_K_XL" => 7,
        "BF16" | "F16" | "FP16" => 8,
        "Q2_K" | "UD-Q2_K_XL" | "IQ3_M" | "IQ3_S" | "IQ3_XS" | "IQ3_XXS" | "UD-IQ3_XXS" => 9,
        _ => 15,
    }
}

#[derive(Debug, Clone)]
struct RawRemoteFile {
    rfilename: String,
    size_bytes: Option<u64>,
    sha256: Option<String>,
    git_blob: Option<String>,
}

/// Apply role classification, quant extraction, smart multi-quant selection, and local presence check.
fn finalize_preview_files(
    raw_files: Vec<RawRemoteFile>,
    local_target_dir: Option<&Path>,
) -> (Vec<DownloadPreviewFile>, Vec<String>, Vec<String>, u64) {
    let mut custom_code_files: Vec<String> = Vec::new();
    let mut files: Vec<DownloadPreviewFile> = Vec::with_capacity(raw_files.len());

    for rf in raw_files {
        let Ok(clean_name) = validate_relative_rfilename(&rf.rfilename) else {
            continue;
        };
        if clean_name.to_ascii_lowercase().ends_with(".py") {
            custom_code_files.push(clean_name.clone());
        }
        let role = classify_file_role(&clean_name).to_string();
        let quant_tag = extract_quant_tag(&clean_name, &role);
        let already_present = local_target_dir.is_some_and(|dir| {
            check_preview_already_present(
                &dir.join(&clean_name),
                rf.size_bytes,
                rf.sha256.as_deref().or(rf.git_blob.as_deref()),
            )
        });
        files.push(DownloadPreviewFile {
            rfilename: clean_name,
            size_bytes: rf.size_bytes,
            sha256: rf.sha256,
            git_blob: rf.git_blob,
            role,
            quant_tag,
            selected_default: false,
            already_present,
        });
    }
    custom_code_files.sort();
    custom_code_files.dedup();

    // Group GGUF targets by logical variant `(parent_dir, stem_without_shard_suffix)`
    let mut gguf_variants: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    let mut non_gguf_targets: Vec<usize> = Vec::new();
    let mut mmproj_indices: Vec<usize> = Vec::new();

    for (idx, f) in files.iter().enumerate() {
        match f.role.as_str() {
            "target" => {
                if f.rfilename.to_ascii_lowercase().ends_with(".gguf") {
                    let parent = Path::new(&f.rfilename)
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let fname = Path::new(&f.rfilename)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&f.rfilename);
                    let stem = gguf_target_stem(fname);
                    gguf_variants.entry((parent, stem)).or_default().push(idx);
                } else {
                    non_gguf_targets.push(idx);
                }
            }
            "mmproj" => mmproj_indices.push(idx),
            _ => {}
        }
    }

    if !gguf_variants.is_empty() {
        // Multi-quant or single-quant GGUF repo: ALWAYS pick ONLY the single best GGUF variant!
        let best_variant_indices = gguf_variants
            .iter()
            .min_by_key(|(key, idxs)| {
                let quant = idxs.iter().find_map(|&i| files[i].quant_tag.as_deref());
                let rank = gguf_quant_preference_rank(quant);
                let total_bytes: u64 = idxs.iter().filter_map(|&i| files[i].size_bytes).sum();
                (rank, total_bytes, key.0.clone(), key.1.clone())
            })
            .map(|(_, idxs)| idxs.clone())
            .unwrap_or_default();
        for idx in best_variant_indices {
            files[idx].selected_default = true;
        }
    } else if !non_gguf_targets.is_empty() {
        // Safetensors / MLX repo: select all target weight shards
        for idx in non_gguf_targets {
            files[idx].selected_default = true;
        }
    } else if files.len() == 1 && !files[0].rfilename.to_ascii_lowercase().ends_with(".py") {
        // Single-file direct URL download
        files[0].selected_default = true;
    }

    // Pick at most ONE best compatible mmproj (highest precision priority: BF16 > F16 > Q8_0 > INT4)
    if let Some(&best_mmproj) = mmproj_indices.iter().min_by_key(|&&idx| {
        let fname = Path::new(&files[idx].rfilename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&files[idx].rfilename);
        (
            mmproj_precision_priority(fname),
            files[idx].size_bytes.unwrap_or(u64::MAX),
            files[idx].rfilename.clone(),
        )
    }) {
        files[best_mmproj].selected_default = true;
    }

    // Select essential small config & tokenizer metadata files
    for f in &mut files {
        if matches!(f.role.as_str(), "config" | "tokenizer") {
            f.selected_default = true;
        }
    }

    let recommended_files: Vec<String> = files
        .iter()
        .filter(|f| f.selected_default)
        .map(|f| f.rfilename.clone())
        .collect();

    let estimated_total_bytes: u64 = files
        .iter()
        .filter(|f| f.selected_default)
        .filter_map(|f| f.size_bytes)
        .sum();

    (
        files,
        recommended_files,
        custom_code_files,
        estimated_total_bytes,
    )
}

struct FetchedRepoMetadata {
    source: String,
    revision: String,
    license: Option<String>,
    gated: bool,
    has_auto_map: bool,
    files: Vec<RawRemoteFile>,
}

async fn fetch_hf_metadata(
    client: &reqwest::Client,
    cfg: &PreviewConfig,
    repo: &str,
    revision: Option<&str>,
) -> Result<FetchedRepoMetadata> {
    let mut last_err: Option<anyhow::Error> = None;
    for endpoint in &cfg.hf_endpoints {
        let base = endpoint.trim_end_matches('/');
        let url = match revision.filter(|r| !r.is_empty() && *r != "main") {
            Some(rev) => format!("{base}/api/models/{repo}/revision/{rev}?blobs=true"),
            None => format!("{base}/api/models/{repo}?blobs=true"),
        };
        match cfg.download_get(client, "hf", &url).send().await {
            Ok(resp) if resp.status().is_success() => {
                let val: serde_json::Value = resp
                    .json()
                    .await
                    .with_context(|| format!("invalid JSON from HF API ({base})"))?;
                let resolved_rev = val
                    .get("sha")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .or_else(|| revision.map(ToString::to_string))
                    .unwrap_or_else(|| "main".to_string());
                let gated = match val.get("gated") {
                    Some(serde_json::Value::Bool(b)) => *b,
                    Some(serde_json::Value::String(s)) => {
                        !s.trim().is_empty() && !s.eq_ignore_ascii_case("false")
                    }
                    _ => false,
                };
                let license = val
                    .get("cardData")
                    .and_then(|c| c.get("license"))
                    .and_then(|l| match l {
                        serde_json::Value::String(s) if !s.trim().is_empty() => {
                            Some(s.trim().to_string())
                        }
                        serde_json::Value::Array(arr) => arr
                            .iter()
                            .filter_map(|v| v.as_str())
                            .find(|s| !s.trim().is_empty())
                            .map(|s| s.trim().to_string()),
                        _ => None,
                    })
                    .or_else(|| {
                        val.get("tags").and_then(|t| t.as_array()).and_then(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str())
                                .find_map(|t| t.strip_prefix("license:"))
                                .map(ToString::to_string)
                        })
                    });
                let has_auto_map = val
                    .get("config")
                    .and_then(|c| c.get("auto_map"))
                    .and_then(|m| m.as_object())
                    .is_some_and(|m| !m.is_empty());

                let mut files = Vec::new();
                if let Some(siblings) = val.get("siblings").and_then(|v| v.as_array()) {
                    for s in siblings {
                        let Some(rfilename) = s.get("rfilename").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let lfs = s.get("lfs").filter(|value| !value.is_null());
                        let size_bytes = lfs
                            .and_then(|l| l.get("size"))
                            .and_then(|v| v.as_u64())
                            .or_else(|| s.get("size").and_then(|v| v.as_u64()));
                        let sha256 = lfs
                            .and_then(|l| l.get("sha256"))
                            .and_then(|v| v.as_str())
                            .or_else(|| s.get("sha256").and_then(|v| v.as_str()))
                            .filter(|h| is_valid_sha256_hex(h))
                            .map(|h| h.to_ascii_lowercase());
                        // LFS blob IDs identify the pointer, not the downloaded bytes.
                        let git_blob = s
                            .get("blobId")
                            .and_then(|v| v.as_str())
                            .filter(|h| {
                                lfs.is_none()
                                    && h.len() == 40
                                    && h.bytes().all(|b| b.is_ascii_hexdigit())
                            })
                            .map(str::to_ascii_lowercase);
                        files.push(RawRemoteFile {
                            rfilename: rfilename.to_string(),
                            git_blob,
                            size_bytes,
                            sha256,
                        });
                    }
                }
                return Ok(FetchedRepoMetadata {
                    source: "hf".to_string(),
                    revision: resolved_rev,
                    license,
                    gated,
                    has_auto_map,
                    files,
                });
            }
            Ok(resp) => {
                let code = resp.status();
                last_err = Some(anyhow!("HF API {base} returned HTTP {code} for {repo}"));
            }
            Err(err) => {
                last_err = Some(anyhow!("HF API {base} request failed: {err}"));
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("no HuggingFace endpoints configured")))
}

async fn fetch_modelscope_metadata(
    client: &reqwest::Client,
    cfg: &PreviewConfig,
    repo: &str,
    revision: Option<&str>,
) -> Result<FetchedRepoMetadata> {
    let base = cfg.modelscope_base.trim_end_matches('/');
    let info_url = format!("{base}/api/v1/models/{repo}");
    let info_resp = client
        .get(&info_url)
        .send()
        .await
        .with_context(|| format!("ModelScope metadata request failed for {repo}"))?;
    if !info_resp.status().is_success() {
        return Err(anyhow!(
            "ModelScope API returned HTTP {} for {repo}",
            info_resp.status()
        ));
    }
    let info_json: serde_json::Value = info_resp
        .json()
        .await
        .context("invalid JSON from ModelScope metadata API")?;
    if info_json.get("Code").and_then(|v| v.as_i64()) != Some(200) {
        let msg = info_json
            .get("Message")
            .and_then(|v| v.as_str())
            .unwrap_or("repository not found");
        return Err(anyhow!("ModelScope error for {repo}: {msg}"));
    }
    let data = info_json.get("Data").unwrap_or(&info_json);
    let license = data
        .get("License")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let resolved_rev = revision
        .filter(|r| !r.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            data.get("Revision")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
        })
        .unwrap_or_else(|| "master".to_string());

    let files_url =
        format!("{base}/api/v1/models/{repo}/repo/files?Revision={resolved_rev}&Recursive=True");
    let files_resp = client
        .get(&files_url)
        .send()
        .await
        .with_context(|| format!("ModelScope file listing request failed for {repo}"))?;
    if !files_resp.status().is_success() {
        return Err(anyhow!(
            "ModelScope file listing returned HTTP {} for {repo}",
            files_resp.status()
        ));
    }
    let files_json: serde_json::Value = files_resp
        .json()
        .await
        .context("invalid JSON from ModelScope file listing")?;
    let mut files = Vec::new();
    if let Some(arr) = files_json
        .get("Data")
        .and_then(|d| d.get("Files"))
        .and_then(|v| v.as_array())
    {
        for item in arr {
            let item_type = item.get("Type").and_then(|v| v.as_str()).unwrap_or("blob");
            if item_type != "blob" {
                continue;
            }
            let Some(path) = item
                .get("Path")
                .or_else(|| item.get("Name"))
                .and_then(|v| v.as_str())
            else {
                continue;
            };
            let size_bytes = item.get("Size").and_then(|v| v.as_u64());
            let sha256 = item
                .get("Sha256")
                .and_then(|v| v.as_str())
                .filter(|h| is_valid_sha256_hex(h))
                .map(|h| h.to_ascii_lowercase());
            files.push(RawRemoteFile {
                rfilename: path.to_string(),
                git_blob: None,
                size_bytes,
                sha256,
            });
        }
    }

    Ok(FetchedRepoMetadata {
        source: "modelscope".to_string(),
        revision: resolved_rev,
        license,
        gated: false,
        has_auto_map: false,
        files,
    })
}

async fn fetch_url_head_metadata(
    client: &reqwest::Client,
    url: &str,
) -> Result<FetchedRepoMetadata> {
    let head_resp = client
        .head(url)
        .send()
        .await
        .with_context(|| format!("HEAD request failed for {url}"))?;

    let (status, headers) = if head_resp.status() == reqwest::StatusCode::METHOD_NOT_ALLOWED {
        // Fallback: read at most 1 byte via Range header so we NEVER download weights during preview.
        let r = client
            .get(url)
            .header(reqwest::header::RANGE, "bytes=0-0")
            .send()
            .await
            .with_context(|| format!("Range probe failed for {url}"))?;
        (r.status(), r.headers().clone())
    } else {
        (head_resp.status(), head_resp.headers().clone())
    };

    if !status.is_success() && status != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(anyhow!("URL preview returned HTTP {status} for {url}"));
    }

    let size_bytes = headers
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|cr| cr.rsplit('/').next())
        .and_then(|n| n.trim().parse::<u64>().ok())
        .or_else(|| {
            headers
                .get(reqwest::header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|n| n.trim().parse::<u64>().ok())
        });

    let sha256 = headers
        .get("x-linked-etag")
        .or_else(|| headers.get(reqwest::header::ETAG))
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            s.trim()
                .trim_matches('"')
                .trim_start_matches("W/")
                .trim_matches('"')
        })
        .filter(|h| is_valid_sha256_hex(h))
        .map(|h| h.to_ascii_lowercase());

    let fname = headers
        .get(reqwest::header::CONTENT_DISPOSITION)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_content_disposition_filename)
        .filter(|n| validate_relative_rfilename(n).is_ok())
        .unwrap_or_else(|| filename_from_url(url));

    Ok(FetchedRepoMetadata {
        source: "url".to_string(),
        revision: "direct".to_string(),
        license: None,
        gated: false,
        has_auto_map: false,
        files: vec![RawRemoteFile {
            rfilename: fname,
            git_blob: None,
            size_bytes,
            sha256,
        }],
    })
}

fn parse_content_disposition_filename(header: &str) -> Option<String> {
    for part in header.split(';') {
        let trimmed = part.trim();
        if let Some(rest) = trimmed.strip_prefix("filename=") {
            let cleaned = rest.trim().trim_matches('"');
            if !cleaned.is_empty() {
                return Some(cleaned.to_string());
            }
        }
    }
    None
}

/// Perform a strictly read-only download preview (metadata inspection only — NEVER downloads weights).
pub async fn preview_download(
    req: &DownloadPreviewRequest,
    cfg: &MiraConfig,
) -> Result<DownloadPreviewResponse> {
    let preview_cfg = PreviewConfig::from_mira_config(cfg);
    preview_download_with_config(req, cfg, &preview_cfg).await
}

pub async fn preview_download_with_config(
    req: &DownloadPreviewRequest,
    cfg: &MiraConfig,
    preview_cfg: &PreviewConfig,
) -> Result<DownloadPreviewResponse> {
    let node = normalize_catalog_node_for_config(&req.node, cfg)?;
    let repo_or_url =
        validate_repo_or_url_for_config(&req.repo_or_url, preview_cfg.allow_http_urls)?;
    let source_hint = normalize_source_hint(req.source.as_deref(), &repo_or_url)?;
    let revision = match req
        .revision
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(rev) => Some(validate_revision(rev)?),
        None => None,
    };

    let client = preview_cfg.build_http_client()?;
    let fetched = match source_hint {
        "url" => fetch_url_head_metadata(&client, &repo_or_url).await?,
        "hf" => {
            let repo = strip_repo_prefix(&repo_or_url);
            fetch_hf_metadata(&client, preview_cfg, repo, revision.as_deref()).await?
        }
        "modelscope" => {
            let repo = strip_repo_prefix(&repo_or_url);
            fetch_modelscope_metadata(&client, preview_cfg, repo, revision.as_deref()).await?
        }
        _ => {
            let repo = strip_repo_prefix(&repo_or_url);
            match fetch_hf_metadata(&client, preview_cfg, repo, revision.as_deref()).await {
                Ok(meta) => meta,
                Err(hf_err) => fetch_modelscope_metadata(&client, preview_cfg, repo, revision.as_deref())
                    .await
                    .map_err(|ms_err| {
                        anyhow!(
                            "failed to inspect '{repo}' on both HuggingFace ({hf_err}) and ModelScope ({ms_err})"
                        )
                    })?,
            }
        }
    };

    let (target_dir_str, local_dir_opt, disk_free_bytes) = if node == "mac_local" {
        let models_root = expand_tilde(&cfg.llm.models_root);
        let td = resolve_mac_target_dir(&models_root, &repo_or_url, None)?;
        let free = disk_free_bytes_for_path(&td);
        (td.to_string_lossy().into_owned(), Some(td), free)
    } else {
        let cache = cfg
            .nodes
            .get(&node)
            .and_then(|n| n.model_cache_dir.as_deref())
            .unwrap_or("~/.cache/mira/models")
            .trim_end_matches('/');
        let repo = strip_repo_prefix(&repo_or_url);
        let target = match fetched.source.as_str() {
            "url" => {
                let name = &fetched.files[0].rfilename;
                let stem = Path::new(name)
                    .file_stem()
                    .and_then(|v| v.to_str())
                    .filter(|s| !s.starts_with('.') && !name.contains('/'))
                    .ok_or_else(|| anyhow!("invalid remote download filename"))?;
                format!("{cache}/modelscope/models/custom/{stem}")
            }
            "hf" => format!("{cache}/hf/hub/models--{}", repo.replace('/', "--")),
            _ => format!("{cache}/modelscope/models/{repo}"),
        };
        (target, None, None)
    };

    let (files, recommended_files, custom_code_files, estimated_total_bytes) =
        tokio::task::spawn_blocking(move || {
            finalize_preview_files(fetched.files, local_dir_opt.as_deref())
        })
        .await
        .context("preview file analysis task failed")?;

    let requires_custom_code = fetched.has_auto_map || !custom_code_files.is_empty();

    // Keep file order, local presence and free space out of the identity.
    let identities: BTreeMap<_, _> = files
        .iter()
        .map(|f| (&f.rfilename, (f.size_bytes, &f.sha256, &f.git_blob)))
        .collect();
    let manifest_digest = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(
            &node,
            &target_dir_str,
            &fetched.source,
            &repo_or_url,
            &fetched.revision,
            identities
        ))?)
    );

    Ok(DownloadPreviewResponse {
        ok: true,
        source: fetched.source,
        repo_or_url,
        revision: fetched.revision,
        node,
        target_dir: target_dir_str,
        disk_free_bytes,
        estimated_total_bytes,
        license: fetched.license,
        gated: fetched.gated,
        requires_custom_code,
        custom_code_files,
        recommended_files,
        manifest_digest,
        files,
    })
}

// ============================================================================
// Rayburst / aria2 JSON-RPC Client (Zero Secret Leakage)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Aria2TaskStatus {
    pub gid: String,
    pub status: String, // active | waiting | paused | complete | error | removed
    pub total_length: u64,
    pub completed_length: u64,
    pub download_speed: u64,
    pub error_message: Option<String>,
    pub file_paths: Vec<String>,
}

pub struct RayburstClient {
    cfg: RayburstConfig,
    client: reqwest::Client,
}

impl RayburstClient {
    pub fn new(cfg: RayburstConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(cfg.probe_timeout)
            .timeout(Duration::from_secs(10))
            .build()
            .context("failed to build Rayburst RPC client")?;
        Ok(Self { cfg, client })
    }

    fn token_param(&self) -> Option<serde_json::Value> {
        self.cfg
            .secret
            .as_ref()
            .filter(|s| !s.is_empty())
            .map(|s| serde_json::Value::String(format!("token:{}", s.expose())))
    }

    async fn call(
        &self,
        method: &str,
        mut args: Vec<serde_json::Value>,
        timeout: Option<Duration>,
    ) -> Result<serde_json::Value> {
        let mut params = Vec::with_capacity(args.len() + 1);
        if let Some(tok) = self.token_param() {
            params.push(tok);
        }
        params.append(&mut args);

        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": format!("mira-{}", &Uuid::new_v4().to_string()[..8]),
            "method": method,
            "params": params,
        });
        let mut req = self.client.post(&self.cfg.rpc_url).json(&body);
        if let Some(t) = timeout {
            req = req.timeout(t);
        }
        let resp = req.send().await.map_err(|e| {
            anyhow!(
                "Rayburst RPC {} failed: {}",
                method,
                sanitize_secret_text(&e.to_string(), self.cfg.secret.as_ref())
            )
        })?;
        if !resp.status().is_success() {
            return Err(anyhow!(
                "Rayburst RPC {} returned HTTP {}",
                method,
                resp.status()
            ));
        }
        let val: serde_json::Value = resp.json().await.map_err(|e| {
            anyhow!(
                "Rayburst RPC {} invalid JSON: {}",
                method,
                sanitize_secret_text(&e.to_string(), self.cfg.secret.as_ref())
            )
        })?;
        if let Some(err) = val.get("error") {
            let msg = err
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown RPC error");
            return Err(anyhow!(
                "Rayburst RPC {} error: {}",
                method,
                sanitize_secret_text(msg, self.cfg.secret.as_ref())
            ));
        }
        val.get("result")
            .cloned()
            .ok_or_else(|| anyhow!("Rayburst RPC {method} missing result field"))
    }

    pub async fn probe_version(&self) -> Result<String> {
        let res = self
            .call("aria2.getVersion", Vec::new(), Some(self.cfg.probe_timeout))
            .await?;
        let ver = res
            .get("version")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Rayburst RPC getVersion missing version"))?;
        Ok(ver.to_string())
    }

    pub async fn add_uri(&self, urls: &[String], dir: &Path, out: &str) -> Result<String> {
        let opts = serde_json::json!({
            "dir": dir.to_string_lossy(),
            "out": out,
            "continue": "true",
            "allow-overwrite": "false",
            "auto-file-renaming": "false",
            "split": "16",
            "max-connection-per-server": "16",
        });
        let res = self
            .call("aria2.addUri", vec![serde_json::json!(urls), opts], None)
            .await?;
        res.as_str()
            .map(ToString::to_string)
            .ok_or_else(|| anyhow!("Rayburst addUri did not return a GID string"))
    }

    fn parse_task_status(val: &serde_json::Value) -> Aria2TaskStatus {
        let parse_u64 = |key: &str| {
            val.get(key)
                .and_then(|v| {
                    v.as_u64()
                        .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
                })
                .unwrap_or(0)
        };
        let file_paths = val
            .get("files")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|f| {
                        f.get("path")
                            .and_then(|p| p.as_str())
                            .map(ToString::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default();
        Aria2TaskStatus {
            gid: val
                .get("gid")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            status: val
                .get("status")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string(),
            total_length: parse_u64("totalLength"),
            completed_length: parse_u64("completedLength"),
            download_speed: parse_u64("downloadSpeed"),
            error_message: val
                .get("errorMessage")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string),
            file_paths,
        }
    }

    pub async fn tell_status(&self, gid: &str) -> Result<Aria2TaskStatus> {
        let keys = serde_json::json!([
            "gid",
            "status",
            "totalLength",
            "completedLength",
            "downloadSpeed",
            "errorCode",
            "errorMessage",
            "files"
        ]);
        let res = self
            .call("aria2.tellStatus", vec![serde_json::json!(gid), keys], None)
            .await?;
        Ok(Self::parse_task_status(&res))
    }

    pub async fn has_active_or_waiting_task_for_path(&self, dest: &Path) -> Result<bool> {
        let target = dest.to_string_lossy();
        for (method, extra_args) in [
            ("aria2.tellActive", vec![]),
            (
                "aria2.tellWaiting",
                vec![serde_json::json!(0), serde_json::json!(200)],
            ),
        ] {
            let res = self.call(method, extra_args, None).await?;
            if let Some(arr) = res.as_array() {
                for item in arr {
                    let st = Self::parse_task_status(item);
                    if st.file_paths.iter().any(|p| p == target.as_ref()) {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    pub async fn pause(&self, gid: &str) -> Result<()> {
        if self
            .call("aria2.pause", vec![serde_json::json!(gid)], None)
            .await
            .is_err()
        {
            let _ = self
                .call("aria2.forcePause", vec![serde_json::json!(gid)], None)
                .await?;
        }
        Ok(())
    }

    pub async fn unpause(&self, gid: &str) -> Result<()> {
        let _ = self
            .call("aria2.unpause", vec![serde_json::json!(gid)], None)
            .await?;
        Ok(())
    }

    async fn stop_transfer(&self, gid: &str) -> bool {
        if let Err(err) = self.force_remove(gid).await {
            warn!(%gid, %err, "Rayburst removal request failed");
        }
        match self.tell_status(gid).await {
            Ok(status) => matches!(status.status.as_str(), "removed" | "complete" | "error"),
            Err(err) => err.to_string().to_lowercase().contains("not found"),
        }
    }

    pub async fn force_remove(&self, gid: &str) -> Result<()> {
        let _ = self
            .call("aria2.forceRemove", vec![serde_json::json!(gid)], None)
            .await?;
        Ok(())
    }
}

// ============================================================================
// Unified Download Execution Engine (Mac Local + Remote SSH/WSL)
// ============================================================================

#[derive(Debug, Clone)]
struct PlannedDownloadFile {
    source: String,
    rfilename: String,
    dest_path: PathBuf,
    urls: Vec<String>,
    expected_size: Option<u64>,
    expected_hash: Option<String>,
}

impl PlannedDownloadFile {
    // The URLs include the source repo and resolved revision. Never mix HTTP's
    // contiguous prefix with aria2's potentially sparse pieces.
    fn partial_identity(&self, rayburst: bool) -> Result<String> {
        let key = serde_json::to_vec(&(
            &self.source,
            &self.urls,
            &self.rfilename,
            self.expected_size,
            &self.expected_hash,
            rayburst,
        ))?;
        Ok(format!("{:x}", Sha256::digest(key)))
    }
}

fn build_file_urls(
    source: &str,
    repo_or_url: &str,
    revision: &str,
    rfilename: &str,
    preview_cfg: &PreviewConfig,
) -> Vec<String> {
    if source == "url" {
        return vec![repo_or_url.to_string()];
    }
    let repo = strip_repo_prefix(repo_or_url);
    if source == "modelscope" {
        let base = preview_cfg.modelscope_base.trim_end_matches('/');
        return vec![format!(
            "{base}/models/{repo}/resolve/{revision}/{rfilename}"
        )];
    }
    // HuggingFace: provide configured endpoints (primary + mirror) so aria2/HTTP can use them
    preview_cfg
        .hf_endpoints
        .iter()
        .map(|ep| {
            format!(
                "{}/{repo}/resolve/{revision}/{rfilename}",
                ep.trim_end_matches('/')
            )
        })
        .collect()
}

/// Start a unified download across `mac_local` or remote SSH/WSL nodes.
/// Requires `req.confirm == true`. Enforces idempotent reuse on `mac_local` before spawning any job.
#[allow(clippy::too_many_arguments)]
pub async fn start_unified_download(
    req: DownloadExecuteRequest,
    cfg: MiraConfig,
    catalog: Arc<CatalogStore>,
    arbiter: Arc<Arbiter>,
    wsl: Arc<WslRunner>,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
) -> Result<DownloadExecuteResponse> {
    let runtime = DownloadRuntimeConfig::from_mira_config(&cfg);
    start_unified_download_with_runtime(req, cfg, runtime, catalog, arbiter, wsl, jobs, ledger)
        .await
}

#[allow(clippy::too_many_arguments)]
pub async fn start_unified_download_with_runtime(
    req: DownloadExecuteRequest,
    cfg: MiraConfig,
    runtime: DownloadRuntimeConfig,
    catalog: Arc<CatalogStore>,
    arbiter: Arc<Arbiter>,
    wsl: Arc<WslRunner>,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
) -> Result<DownloadExecuteResponse> {
    if !req.confirm {
        return Err(anyhow!(
            "explicit confirmation required (set confirm=true after reviewing download preview)"
        ));
    }

    let node = normalize_catalog_node_for_config(&req.node, &cfg)?;
    let repo_or_url = validate_repo_or_url_for_config(&req.repo_or_url, runtime.allow_http_urls)?;
    let modality = match req
        .modality
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(m) => normalize_catalog_modality(m)?.to_string(),
        None => infer_modality_from_name(&repo_or_url).to_string(),
    };
    crate::catalog::validate_generation_defaults(req.default_steps, req.default_guidance)?;
    if req.files.as_ref().is_some_and(Vec::is_empty) {
        return Err(anyhow!(
            "select at least one file; omit files to use the recommendations"
        ));
    }

    let resolved_kind = cfg
        .nodes
        .get(&node)
        .and_then(|n| crate::nodes::canonical_node_kind(&n.kind));

    if node == "external" || resolved_kind == Some(crate::nodes::KIND_OPENAI_PROVIDER) {
        return Err(anyhow!(
            "external OpenAI-compatible providers cannot be downloaded; register via POST /api/catalog/add"
        ));
    }

    if node == "colab" || resolved_kind == Some(crate::nodes::KIND_COLAB_GATE) {
        return Err(anyhow!(
            "Colab Drive models use POST /api/colab/prepare for explicit 0-CU Drive sync"
        ));
    }

    if node != "mac_local"
        && node != "wsl_cuda"
        && resolved_kind != Some(crate::nodes::KIND_REMOTE_SSH)
    {
        return Err(anyhow!("unsupported download target node '{node}'"));
    }
    if node != "mac_local" && !cfg.nodes.get(&node).is_some_and(|n| n.enabled) {
        return Err(anyhow!(
            "remote SSH node '{node}' is disabled or not configured"
        ));
    }

    let _operation = catalog.reserve_model(&jobs, &node, &repo_or_url)?;

    // Resolve the exact same manifest for local and SSH transfers. A stale or empty
    // selection must never turn into an unfiltered repository download.
    let preview = preview_download_with_config(
        &DownloadPreviewRequest {
            source: req.source.clone(),
            repo_or_url: repo_or_url.clone(),
            node: node.clone(),
            revision: req.revision.clone(),
            modality: Some(modality.clone()),
        },
        &cfg,
        &runtime.preview,
    )
    .await?;
    if req
        .manifest_digest
        .as_ref()
        .is_some_and(|d| d != &preview.manifest_digest)
    {
        return Err(anyhow!(
            "download manifest changed since preview; preview again"
        ));
    }
    let mut selected = req.files.unwrap_or(preview.recommended_files);
    if selected.is_empty() {
        return Err(anyhow!(
            "preview found no downloadable files for '{repo_or_url}'"
        ));
    }
    let mut seen = HashSet::new();
    selected.retain(|name| seen.insert(name.clone()));
    let manifest: BTreeMap<_, _> = preview
        .files
        .into_iter()
        .map(|file| (file.rfilename.clone(), file))
        .collect();
    let files = selected
        .iter()
        .map(|name| {
            manifest.get(name).cloned().ok_or_else(|| {
                anyhow!("file '{name}' is absent from the current preview; preview again")
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let req = DownloadExecuteRequest {
        manifest_digest: Some(preview.manifest_digest),
        node,
        repo_or_url,
        modality: Some(modality),
        files: Some(selected),
        revision: Some(preview.revision),
        source: Some(preview.source),
        ..req
    };
    if req.node != "mac_local" {
        return start_remote_ssh_download(
            req,
            files,
            preview.target_dir,
            cfg,
            catalog,
            wsl,
            jobs,
            ledger,
        );
    }
    start_mac_local_download(req, files, cfg, runtime, catalog, arbiter, jobs, ledger).await
}

#[allow(clippy::too_many_arguments)]
async fn start_mac_local_download(
    req: DownloadExecuteRequest,
    files: Vec<DownloadPreviewFile>,
    cfg: MiraConfig,
    runtime: DownloadRuntimeConfig,
    catalog: Arc<CatalogStore>,
    arbiter: Arc<Arbiter>,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
) -> Result<DownloadExecuteResponse> {
    let repo_or_url = &req.repo_or_url;
    let models_root = expand_tilde(&cfg.llm.models_root);
    let target_dir =
        resolve_mac_target_dir(&models_root, repo_or_url, req.target_subdir.as_deref())?;
    let target_dir_str = target_dir.to_string_lossy().into_owned();
    let mut planned = Vec::with_capacity(files.len());
    for meta in files {
        let urls = build_file_urls(
            req.source.as_deref().expect("resolved source"),
            repo_or_url,
            req.revision.as_deref().expect("resolved revision"),
            &meta.rfilename,
            &runtime.preview,
        );
        if urls.is_empty() {
            return Err(anyhow!("no download source for '{}'", meta.rfilename));
        }
        planned.push(PlannedDownloadFile {
            source: req.source.clone().expect("resolved source"),
            dest_path: target_dir.join(&meta.rfilename),
            rfilename: meta.rfilename,
            urls,
            expected_size: meta.size_bytes,
            expected_hash: meta.sha256.or(meta.git_blob),
        });
    }

    // A matching name and size cannot prove that an existing file is ours.
    let (reused_files, pending_files, reused_bytes): (Vec<String>, Vec<PlannedDownloadFile>, u64) =
        tokio::task::spawn_blocking(move || {
            let mut reused = Vec::new();
            let mut pending = Vec::new();
            let mut reused_bytes = 0u64;
            for item in planned {
                if !item.dest_path.try_exists()? && !item.dest_path.is_symlink()
                    && !item.dest_path.with_added_extension("aria2").try_exists()? {
                    pending.push(item);
                    continue;
                }
                if item.expected_hash.is_none() || verify_file_complete(
                    &item.dest_path, item.expected_size, item.expected_hash.as_deref(), false,
                ).is_err() {
                    return Err(anyhow!(
                        "cannot verify existing '{}'; choose a different target_subdir to keep the original",
                        item.rfilename
                    ));
                }
                reused_bytes = reused_bytes.saturating_add(fs::metadata(&item.dest_path)?.len());
                reused.push(item.rfilename);
            }
            Ok((reused, pending, reused_bytes))
        })
        .await
        .context("idempotent verification task failed")??;

    if pending_files.is_empty() {
        register_completed_mac_download(&catalog, &arbiter, &req, &target_dir).await;
        return Ok(DownloadExecuteResponse {
            ok: true,
            already_installed: true,
            target_dir: target_dir_str,
            files_reused: reused_files,
            job_id: None,
            backend: Some("reused".to_string()),
            message: Some(
                "All requested files are already complete and verified on disk".to_string(),
            ),
        });
    }

    // A disconnected caller can abort this probe. Do not expose a running
    // job until we can spawn its owner without another await.
    let rayburst = match runtime
        .rayburst
        .clone()
        .and_then(|cfg| RayburstClient::new(cfg).ok())
    {
        Some(client) => {
            let version = client.probe_version().await;
            Some((client, version))
        }
        None => None,
    };

    // Create tracked pausable download job & save sanitized retry payload
    let job_id = format!("dl-{}", &Uuid::new_v4().to_string()[..8]);
    let mut cancel_rx = jobs.create_job(
        job_id.clone(),
        "download".to_string(),
        "mac_local".to_string(),
        repo_or_url.clone(),
    );
    if let Ok(val) = serde_json::to_value(&req) {
        jobs.set_retry_spec(&job_id, val);
    }

    let total_expected_bytes: u64 = reused_bytes.saturating_add(
        pending_files
            .iter()
            .filter_map(|f| f.expected_size)
            .sum::<u64>(),
    );
    jobs.set_download_progress(
        &job_id,
        DownloadProgressUpdate {
            progress_pct: Some(if total_expected_bytes > 0 {
                (reused_bytes as f64 / total_expected_bytes as f64) * 100.0
            } else {
                0.0
            }),
            bytes_done: Some(reused_bytes),
            bytes_total: (total_expected_bytes > 0).then_some(total_expected_bytes),
            speed_bps: Some(0),
            eta_secs: None,
            phase: Some("queued".to_string()),
            step_info: Some(format!(
                "preparing {} file(s) for {repo_or_url}",
                pending_files.len()
            )),
        },
    );

    let rayburst_client = match rayburst {
        Some((client, Ok(ver))) => {
            info!(job_id = %job_id, aria2_version = %ver, "Rayburst RPC detected for Mac download");
            jobs.push_log(
                &job_id,
                format!("[mira-dl] using Rayburst aria2 RPC (v{ver}) -> {target_dir_str}"),
            );
            Some(Arc::new(client))
        }
        Some((_, Err(_))) => {
            jobs.push_log(
                &job_id,
                format!("[mira-dl] Rayburst RPC offline; falling back to native HTTP resume -> {target_dir_str}"),
            );
            None
        }
        None => None,
    };
    let backend_label = if rayburst_client.is_some() {
        "rayburst"
    } else {
        "http"
    };

    let job_id_bg = job_id.clone();
    let repo_bg = repo_or_url.clone();
    let target_dir_bg = target_dir.clone();
    let reused_files_out = reused_files.clone();

    tokio::spawn(async move {
        let created_at = Utc::now().to_rfc3339();
        let started = Instant::now();
        let mut guard = JobTaskGuard::new(
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            job_id_bg.clone(),
            "download".to_string(),
            "mac_local".to_string(),
            repo_bg.clone(),
            created_at.clone(),
            started,
        );

        let result = run_mac_download_batch(
            &job_id_bg,
            &target_dir_bg,
            pending_files,
            reused_bytes,
            total_expected_bytes,
            rayburst_client,
            &runtime,
            &jobs,
            &mut cancel_rx,
        )
        .await;

        let cleanup_ok = !matches!(&result, Ok(BatchOutcome::CleanupPending(_)));
        let cancelled = !jobs.begin_download_commit(&job_id_bg);
        let (status, artifacts, error) = match (result, cancelled) {
            (Ok(BatchOutcome::CleanupPending(msg)), _) => (
                if cancelled { "cancelled" } else { "failed" }.to_string(),
                Vec::new(),
                Some(msg),
            ),
            (_, true) | (Ok(BatchOutcome::Cancelled), _) => (
                "cancelled".to_string(),
                Vec::new(),
                Some("cancelled by user".to_string()),
            ),
            (Ok(BatchOutcome::Completed(paths)), false) => {
                register_completed_mac_download(&catalog, &arbiter, &req, &target_dir_bg).await;
                ("succeeded".to_string(), paths, None)
            }
            (Err(err), false) => ("failed".to_string(), Vec::new(), Some(err.to_string())),
        };

        if let Err(commit_err) = ledger
            .record_job_commit(JobRecord {
                id: job_id_bg.clone(),
                modality: "download".to_string(),
                node: "mac_local".to_string(),
                model: repo_bg,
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
                artifact_path: Some(target_dir_bg.to_string_lossy().into_owned()),
                summary: Some(format!("mac-download-{backend_label}")),
                error: error.clone(),
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await
        {
            warn!(job_id = %job_id_bg, %commit_err, "failed to commit Mac unified download job record");
        }
        jobs.finish_job_with_cleanup(&job_id_bg, &status, artifacts, error, cleanup_ok);
        guard.disarm();
    });

    Ok(DownloadExecuteResponse {
        ok: true,
        already_installed: false,
        target_dir: target_dir_str,
        files_reused: reused_files_out,
        job_id: Some(job_id),
        backend: Some(backend_label.to_string()),
        message: Some(format!("Started Mac local download via {backend_label}")),
    })
}

enum BatchOutcome {
    CleanupPending(String),
    Completed(Vec<String>),
    Cancelled,
}

#[allow(clippy::too_many_arguments)]
async fn run_mac_download_batch(
    job_id: &str,
    target_dir: &Path,
    pending_files: Vec<PlannedDownloadFile>,
    reused_bytes: u64,
    mut total_expected_bytes: u64,
    rayburst: Option<Arc<RayburstClient>>,
    runtime: &DownloadRuntimeConfig,
    jobs: &Arc<JobRegistry>,
    cancel_rx: &mut watch::Receiver<bool>,
) -> Result<BatchOutcome> {
    fs::create_dir_all(target_dir)
        .with_context(|| format!("failed to create target directory {}", target_dir.display()))?;

    let mut completed_prior_bytes = reused_bytes;
    let mut completed_paths: Vec<String> = Vec::with_capacity(pending_files.len());
    let total_files = pending_files.len();

    for (idx, mut file) in pending_files.into_iter().enumerate() {
        if *cancel_rx.borrow() {
            return Ok(BatchOutcome::Cancelled);
        }
        if let Some(parent) = file.dest_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create subdirectory {}", parent.display()))?;
        }

        jobs.push_log(
            job_id,
            format!(
                "[mira-dl] ({}/{}) downloading {}",
                idx + 1,
                total_files,
                file.rfilename
            ),
        );

        let final_path = file.dest_path.clone();
        file.dest_path = final_path.with_added_extension("part");
        let marker = file.dest_path.with_added_extension("mira");
        let control = file.dest_path.with_added_extension("aria2");
        if file.dest_path.is_symlink() || marker.is_symlink() || control.is_symlink() {
            return Err(anyhow!(
                "refusing symlink at partial download for '{}'",
                file.rfilename
            ));
        }
        let identity = file.partial_identity(rayburst.is_some())?;
        let saved = if marker.try_exists()? {
            let text = fs::read_to_string(&marker)?;
            if !is_valid_sha256_hex(&text) {
                return Err(anyhow!(
                    "unrecognized download marker for '{}'",
                    file.rfilename
                ));
            }
            Some(text)
        } else {
            None
        };
        if file.expected_hash.is_none() || saved.as_ref() != Some(&identity) {
            if control.try_exists()? {
                let Some(rb) = &rayburst else {
                    return Err(anyhow!(
                        "check the existing Rayburst download for '{}'",
                        file.rfilename
                    ));
                };
                if rb
                    .has_active_or_waiting_task_for_path(&file.dest_path)
                    .await?
                {
                    return Err(anyhow!(
                        "Rayburst is already downloading '{}'",
                        file.rfilename
                    ));
                }
                fs::remove_file(&control)?;
            }
            if file.dest_path.try_exists()? {
                fs::remove_file(&file.dest_path)?;
            }
            if saved.is_some() {
                fs::remove_file(&marker)?;
            }
            File::create_new(&marker)?.write_all(identity.as_bytes())?;
        }
        let file_outcome = if let Some(ref rb) = rayburst {
            download_file_via_rayburst(
                job_id,
                rb,
                &file,
                completed_prior_bytes,
                &mut total_expected_bytes,
                jobs,
                cancel_rx,
            )
            .await
        } else {
            download_file_via_http(
                job_id,
                &file,
                completed_prior_bytes,
                &mut total_expected_bytes,
                runtime,
                jobs,
                cancel_rx,
            )
            .await
        }?;

        match file_outcome {
            FileTransferOutcome::CleanupPending(msg) => {
                return Ok(BatchOutcome::CleanupPending(msg));
            }
            FileTransferOutcome::Cancelled => return Ok(BatchOutcome::Cancelled),
            FileTransferOutcome::Finished(actual_bytes) => {
                // Phase: verifying (SEEK_HOLE + expected size + SHA256 when provided)
                jobs.set_download_progress(
                    job_id,
                    DownloadProgressUpdate {
                        bytes_done: Some(completed_prior_bytes.saturating_add(actual_bytes)),
                        bytes_total: (total_expected_bytes > 0).then_some(total_expected_bytes),
                        speed_bps: Some(0),
                        eta_secs: Some(0),
                        phase: Some("verifying".to_string()),
                        step_info: Some(format!("verifying {}", file.rfilename)),
                        progress_pct: None,
                    },
                );
                let dest_verify = file.dest_path.clone();
                let exp_size = file.expected_size;
                let expected_hash = file.expected_hash;
                let verify_res = tokio::task::spawn_blocking(move || {
                    verify_download_file(&dest_verify, exp_size, expected_hash.as_deref(), true)
                })
                .await
                .context("file verification task panicked")?;
                if *cancel_rx.borrow() {
                    return Ok(BatchOutcome::Cancelled);
                }
                if let Err(reason) = verify_res {
                    // A complete but corrupt prefix cannot be used on the next retry.
                    let _ = fs::remove_file(&marker);
                    return Err(anyhow!(
                        "integrity verification failed for '{}': {reason}",
                        file.rfilename
                    ));
                }
                // Publish only verified data. hard_link, unlike rename, never replaces
                // an existing file if a user installed it while this transfer ran.
                fs::hard_link(&file.dest_path, &final_path).with_context(|| {
                    format!(
                        "cannot install '{}' without overwriting an existing file",
                        file.rfilename
                    )
                })?;
                fs::remove_file(&file.dest_path)?;
                let _ = fs::remove_file(marker);
                completed_prior_bytes = completed_prior_bytes.saturating_add(actual_bytes);
                completed_paths.push(final_path.to_string_lossy().into_owned());
                jobs.push_log(job_id, format!("[mira-dl] verified {}", file.rfilename));
            }
        }
    }

    Ok(BatchOutcome::Completed(completed_paths))
}

enum FileTransferOutcome {
    CleanupPending(String),
    Finished(u64),
    Cancelled,
}

#[allow(clippy::too_many_arguments)]
async fn download_file_via_rayburst(
    job_id: &str,
    rb: &Arc<RayburstClient>,
    file: &PlannedDownloadFile,
    completed_prior_bytes: u64,
    total_expected_bytes: &mut u64,
    jobs: &Arc<JobRegistry>,
    cancel_rx: &mut watch::Receiver<bool>,
) -> Result<FileTransferOutcome> {
    let dir = file
        .dest_path
        .parent()
        .ok_or_else(|| anyhow!("missing parent dir for {}", file.rfilename))?;
    let out_name = file
        .dest_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("invalid output filename for {}", file.rfilename))?;

    // Multiple mirrors may only contribute pieces when we can verify their content.
    let urls = if file.expected_hash.is_some() {
        &file.urls[..]
    } else {
        &file.urls[..1]
    };
    let gid = rb.add_uri(urls, dir, out_name).await?;
    jobs.push_log(
        job_id,
        format!("[mira-dl] Rayburst queued gid={gid} -> {out_name}"),
    );

    let mut pause_rx = jobs.enable_download_control(job_id);
    let poll_interval = rb.cfg.poll_interval;
    loop {
        if *cancel_rx.borrow() {
            return Ok(if rb.stop_transfer(&gid).await {
                FileTransferOutcome::Cancelled
            } else {
                FileTransferOutcome::CleanupPending(format!(
                    "Could not confirm Rayburst stopped gid={gid}. Check Rayburst before retrying."
                ))
            });
        }

        match rb.tell_status(&gid).await {
            Ok(st) => {
                let file_total = st.total_length.max(file.expected_size.unwrap_or(0));
                if *total_expected_bytes < completed_prior_bytes.saturating_add(file_total) {
                    *total_expected_bytes = completed_prior_bytes.saturating_add(file_total);
                }
                let agg_done = completed_prior_bytes.saturating_add(st.completed_length);
                let remaining = total_expected_bytes.saturating_sub(agg_done);
                let speed = if st.status == "paused" {
                    0
                } else {
                    st.download_speed
                };
                let eta_secs = (speed > 0).then(|| remaining / speed);
                let phase = match st.status.as_str() {
                    "paused" => "paused",
                    "active" | "waiting" | "complete" => "downloading",
                    _ => "unknown",
                };

                jobs.set_download_progress(
                    job_id,
                    DownloadProgressUpdate {
                        bytes_done: Some(agg_done),
                        bytes_total: (*total_expected_bytes > 0).then_some(*total_expected_bytes),
                        speed_bps: Some(speed),
                        eta_secs,
                        phase: Some(phase.to_string()),
                        step_info: Some(format!("{} ({})", file.rfilename, st.status)),
                        progress_pct: None,
                    },
                );

                match st.status.as_str() {
                    "complete" => {
                        let actual_size = fs::metadata(&file.dest_path)
                            .map(|m| m.len())
                            .unwrap_or(st.completed_length);
                        return Ok(FileTransferOutcome::Finished(actual_size));
                    }
                    "error" => {
                        let msg = st
                            .error_message
                            .unwrap_or_else(|| "Rayburst download failed".to_string());
                        return Err(anyhow!(
                            "Rayburst error for '{}': {}",
                            file.rfilename,
                            sanitize_secret_text(&msg, rb.cfg.secret.as_ref())
                        ));
                    }
                    "removed" => {
                        if *cancel_rx.borrow() {
                            return Ok(FileTransferOutcome::Cancelled);
                        }
                        return Err(anyhow!(
                            "Rayburst task for '{}' was removed externally",
                            file.rfilename
                        ));
                    }
                    _ => {}
                }
            }
            Err(err) => {
                let msg = err.to_string();
                if msg.to_ascii_lowercase().contains("not found") {
                    // Rayburst may auto-purge completed tasks; ONLY accept if no active/waiting task targets dest AND file passes strict proof!
                    let still_active = rb
                        .has_active_or_waiting_task_for_path(&file.dest_path)
                        .await
                        .unwrap_or(true);
                    if !still_active && file.dest_path.is_file() {
                        let actual_size =
                            fs::metadata(&file.dest_path).map(|m| m.len()).unwrap_or(0);
                        return Ok(FileTransferOutcome::Finished(actual_size));
                    }
                }
                if !rb.stop_transfer(&gid).await {
                    return Ok(FileTransferOutcome::CleanupPending(format!(
                        "{err}. Check Rayburst gid={gid} before retrying."
                    )));
                }
                return Err(err);
            }
        }

        tokio::select! {
            biased;
            _ = cancel_rx.changed() => {}
            res = pause_rx.changed() => {
                if res.is_ok() {
                    let paused = *pause_rx.borrow_and_update();
                    let result = if paused { rb.pause(&gid).await } else { rb.unpause(&gid).await };
                    if let Err(err) = result {
                        jobs.fail_download_control(job_id, format!("{err}. Check Rayburst and retry."));
                    }
                    // Even an accepted RPC must be confirmed by the next tellStatus.
                }
            }
            _ = tokio::time::sleep(poll_interval) => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn download_file_via_http(
    job_id: &str,
    file: &PlannedDownloadFile,
    completed_prior_bytes: u64,
    total_expected_bytes: &mut u64,
    runtime: &DownloadRuntimeConfig,
    jobs: &Arc<JobRegistry>,
    cancel_rx: &mut watch::Receiver<bool>,
) -> Result<FileTransferOutcome> {
    let mut b = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .redirect(download_redirects())
        .connect_timeout(Duration::from_secs(15));
    if runtime.no_proxy_downloads || runtime.preview.no_proxy {
        b = b.no_proxy();
    }
    let client = b
        .build()
        .context("failed to build native HTTP download client")?;

    let part_path = &file.dest_path;

    let mut url_idx = 0usize;
    loop {
        if *cancel_rx.borrow() {
            return Ok(FileTransferOutcome::Cancelled);
        }
        let current_url = file
            .urls
            .get(url_idx)
            .ok_or_else(|| anyhow!("all download URLs failed for '{}'", file.rfilename))?;

        let existing_len = if file.expected_hash.is_some() {
            fs::metadata(part_path).map(|m| m.len()).unwrap_or(0)
        } else {
            0
        };
        if existing_len > 0 && file.expected_size == Some(existing_len) {
            return Ok(FileTransferOutcome::Finished(existing_len));
        }

        let mut req = runtime
            .preview
            .download_get(&client, &file.source, current_url);
        if existing_len > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
        }

        let response = tokio::select! {
            _ = cancel_rx.changed() => return Ok(FileTransferOutcome::Cancelled),
            response = req.send() => response,
        };
        let resp = match response {
            Ok(r) => r,
            Err(err) => {
                if url_idx + 1 < file.urls.len() {
                    url_idx += 1;
                    continue;
                }
                return Err(anyhow!(
                    "HTTP request failed for '{}': {err}",
                    file.rfilename
                ));
            }
        };

        let status = resp.status();
        if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
            fs::remove_file(part_path)?;
            continue;
        }
        let (start_offset, resp_total) = match status {
            reqwest::StatusCode::OK => (0, resp.content_length().or(file.expected_size)),
            reqwest::StatusCode::PARTIAL_CONTENT if existing_len > 0 => {
                let total = resp
                    .headers()
                    .get(reqwest::header::CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|value| {
                        let (range, total) = value.strip_prefix("bytes ")?.split_once('/')?;
                        let (start, end) = range.split_once('-')?;
                        let total = total.parse::<u64>().ok()?;
                        (start.parse::<u64>().ok()? == existing_len
                            && end.parse::<u64>().ok()?.checked_add(1)? == total
                            && total > existing_len
                            && resp
                                .content_length()
                                .is_none_or(|len| len == total - existing_len))
                        .then_some(total)
                    })
                    .context("invalid Content-Range for requested download offset")?;
                (existing_len, Some(total))
            }
            _ if url_idx + 1 < file.urls.len() => {
                url_idx += 1;
                continue;
            }
            _ => {
                return Err(anyhow!(
                    "HTTP download for '{}' returned unexpected status {status}",
                    file.rfilename
                ));
            }
        };
        if let (Some(actual), Some(expected)) = (resp_total, file.expected_size)
            && actual != expected
        {
            return Err(anyhow!(
                "download size changed since preview for '{}'",
                file.rfilename
            ));
        }
        let resp_total = resp_total.unwrap_or(0);
        if *total_expected_bytes < completed_prior_bytes.saturating_add(resp_total) {
            *total_expected_bytes = completed_prior_bytes.saturating_add(resp_total);
        }

        let mut out_file = tokio::fs::OpenOptions::new()
            .create(start_offset == 0)
            .write(true)
            .truncate(start_offset == 0)
            .append(start_offset > 0)
            .open(part_path)
            .await
            .with_context(|| format!("failed to open {}", part_path.display()))?;

        let mut written = start_offset;
        let mut window_bytes: u64 = 0;
        let mut window_start = Instant::now();
        let mut stream = resp.bytes_stream();
        let mut pause_rx = jobs.enable_download_control(job_id);
        jobs.set_download_progress(
            job_id,
            DownloadProgressUpdate {
                phase: Some("downloading".into()),
                bytes_done: Some(completed_prior_bytes.saturating_add(written)),
                bytes_total: (*total_expected_bytes > 0).then_some(*total_expected_bytes),
                speed_bps: Some(0),
                step_info: Some(format!("downloading {}", file.rfilename)),
                ..Default::default()
            },
        );
        let mut paused_mid_stream = false;

        loop {
            tokio::select! {
                chunk_opt = stream.next() => {
                    match chunk_opt {
                        Some(Ok(chunk)) => {
                            if resp_total > 0 && written.saturating_add(chunk.len() as u64) > resp_total {
                                return Err(anyhow!("response exceeds the expected size for '{}'", file.rfilename));
                            }
                            out_file.write_all(&chunk).await.with_context(|| {
                                format!("write failed for {}", part_path.display())
                            })?;
                            let n = chunk.len() as u64;
                            written = written.saturating_add(n);
                            window_bytes = window_bytes.saturating_add(n);
                            let elapsed = window_start.elapsed();
                            if elapsed >= Duration::from_millis(200) || (resp_total > 0 && written >= resp_total) {
                                let secs = elapsed.as_secs_f64().max(0.001);
                                let speed_bps = (window_bytes as f64 / secs) as u64;
                                let agg_done = completed_prior_bytes.saturating_add(written);
                                let rem = total_expected_bytes.saturating_sub(agg_done);
                                let eta = (speed_bps > 0).then(|| rem / speed_bps);
                                jobs.set_download_progress(
                                    job_id,
                                    DownloadProgressUpdate {
                                        bytes_done: Some(agg_done),
                                        bytes_total: (*total_expected_bytes > 0).then_some(*total_expected_bytes),
                                        speed_bps: Some(speed_bps),
                                        eta_secs: eta,
                                        phase: Some("downloading".to_string()),
                                        step_info: Some(format!("downloading {}", file.rfilename)),
                                        progress_pct: None,
                                    },
                                );
                                window_bytes = 0;
                                window_start = Instant::now();
                            }
                        }
                        Some(Err(err)) => {
                            let _ = out_file.flush().await;
                            return Err(anyhow!("stream error while downloading '{}': {err}", file.rfilename));
                        }
                        None => {
                            out_file.flush().await?;
                            out_file.sync_all().await?;
                            break;
                        }
                    }
                }
                res = cancel_rx.changed() => {
                    if res.is_ok() && *cancel_rx.borrow() {
                        let _ = out_file.flush().await;
                        return Ok(FileTransferOutcome::Cancelled);
                    }
                }
                res = pause_rx.changed() => {
                    if res.is_ok() && *pause_rx.borrow() {
                        out_file.flush().await?;
                        paused_mid_stream = true;
                        break;
                    }
                }
            }
        }

        if paused_mid_stream {
            drop(stream);
            drop(out_file);
            jobs.set_download_progress(
                job_id,
                DownloadProgressUpdate {
                    phase: Some("paused".into()),
                    bytes_done: Some(completed_prior_bytes.saturating_add(written)),
                    speed_bps: Some(0),
                    step_info: Some(file.rfilename.clone()),
                    ..Default::default()
                },
            );
            tokio::select! {
                _ = cancel_rx.changed() => return Ok(FileTransferOutcome::Cancelled),
                _ = pause_rx.changed() => continue,
            }
        }

        drop(out_file);
        if resp_total > 0 && written != resp_total {
            return Err(anyhow!(
                "downloaded byte count does not match the response for '{}'",
                file.rfilename
            ));
        }
        return Ok(FileTransferOutcome::Finished(written));
    }
}

async fn register_completed_mac_download(
    catalog: &Arc<CatalogStore>,
    arbiter: &Arc<Arbiter>,
    req: &DownloadExecuteRequest,
    target_dir: &Path,
) {
    let repo_or_url = &req.repo_or_url;
    let target_clone = target_dir.to_path_buf();
    let inspection = tokio::task::spawn_blocking(move || inspect_local_import_path(&target_clone))
        .await
        .ok()
        .and_then(|r| r.ok());

    let id = strip_repo_prefix(repo_or_url).to_string();
    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            id.rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or(&id)
                .to_string()
        });
    let entry = CustomModelEntry {
        id,
        name,
        node: "mac_local".to_string(),
        modality: req.modality.clone().expect("resolved modality"),
        repo_or_url: repo_or_url.to_string(),
        default_steps: req.default_steps,
        default_guidance: req.default_guidance,
        added_at: Utc::now().to_rfc3339(),
        source: Some("custom".to_string()),
        managed_path: Some(target_dir.to_string_lossy().into_owned()),
        endpoint_url: None,
        format: inspection.as_ref().map(|i| i.format.clone()),
        quantization: inspection.and_then(|i| i.quantization),
    };
    if let Err(err) = catalog.upsert_custom(entry) {
        warn!(error = %err, "failed to register completed Mac download in catalog");
    }
    let _ = arbiter.refresh_models_async(true).await;
}

/// Route WSL / remote SSH downloads cleanly using existing node config (`ssh_host`, `model_cache_dir`, `hf_endpoint`, `uv_bin`)
/// without reinstalling downloaders or overriding proxy.
#[allow(clippy::too_many_arguments)]
fn start_remote_ssh_download(
    req: DownloadExecuteRequest,
    files: Vec<DownloadPreviewFile>,
    target_dir: String,
    cfg: MiraConfig,
    catalog: Arc<CatalogStore>,
    wsl: Arc<WslRunner>,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
) -> Result<DownloadExecuteResponse> {
    let node = &req.node;
    let repo_or_url = &req.repo_or_url;
    let node_cfg = &cfg.nodes[node];
    let source = req.source.as_deref().expect("resolved source");
    // Remote SDKs interpret allow_patterns as globs, not literal filenames.
    if source != "url" && files.iter().any(|f| f.rfilename.contains(['*', '?', '['])) {
        return Err(anyhow!(
            "remote download does not support wildcard characters in filenames"
        ));
    }
    let payload = serde_json::json!({
        "source": source,
        "repo": strip_repo_prefix(repo_or_url),
        "revision": req.revision,
        "files": files,
        "target_dir": target_dir,
        "cache_dir": node_cfg.model_cache_dir.as_deref().unwrap_or("~/.cache/mira/models"),
        "hf_endpoint": node_cfg.hf_endpoint.as_deref().unwrap_or(DEFAULT_HF_MIRROR),
    });
    let job_id = spawn_filtered_remote_ssh_download(
        node.clone(),
        node_cfg.clone(),
        repo_or_url.clone(),
        payload,
        wsl,
        Arc::clone(&jobs),
        ledger,
    )?;

    // Upsert catalog registration for remote node
    let id = strip_repo_prefix(repo_or_url).to_string();
    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| id.rsplit('/').next().unwrap_or(&id).to_string());
    let _ = catalog.upsert_custom(CustomModelEntry {
        id,
        name,
        node: node.clone(),
        modality: req.modality.clone().expect("resolved modality"),
        repo_or_url: repo_or_url.clone(),
        default_steps: req.default_steps,
        default_guidance: req.default_guidance,
        added_at: Utc::now().to_rfc3339(),
        source: Some("custom".to_string()),
        managed_path: None,
        endpoint_url: None,
        format: None,
        quantization: None,
    });

    if let Ok(val) = serde_json::to_value(&req) {
        jobs.set_retry_spec(&job_id, val);
    }

    Ok(DownloadExecuteResponse {
        ok: true,
        already_installed: false,
        target_dir,
        files_reused: Vec::new(),
        job_id: Some(job_id),
        backend: Some("remote_ssh".to_string()),
        message: Some(format!("Started download on remote node '{node}'")),
    })
}

#[allow(clippy::too_many_arguments)]
fn spawn_filtered_remote_ssh_download(
    node_id: String,
    node_cfg: NodeConfig,
    repo_or_url: String,
    payload: serde_json::Value,
    wsl: Arc<WslRunner>,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
) -> Result<String> {
    let host = node_cfg
        .ssh_host
        .clone()
        .filter(|h| !h.trim().is_empty())
        .ok_or_else(|| anyhow!("remote node '{node_id}' missing ssh_host"))?;
    let job_id = format!("dl-{}", &Uuid::new_v4().to_string()[..8]);
    let mut cancel_rx = jobs.create_job(
        job_id.clone(),
        "download".to_string(),
        node_id.clone(),
        repo_or_url.clone(),
    );
    let job_id_bg = job_id.clone();

    tokio::spawn(async move {
        let created_at = Utc::now().to_rfc3339();
        let started = Instant::now();
        let mut guard = JobTaskGuard::new(
            Arc::clone(&jobs),
            Arc::clone(&ledger),
            job_id_bg.clone(),
            "download".to_string(),
            node_id.clone(),
            repo_or_url.clone(),
            created_at.clone(),
            started,
        );

        tokio::select! {
            _ = wsl.wait_for_cache_maintenance(&node_id) => {}
            _ = cancel_rx.changed() => {}
        }
        let direct = payload["source"] == "url";
        if direct && !*cancel_rx.borrow() {
            wsl.ensure_remote_disk_space(
                &node_id,
                &job_id_bg,
                &node_cfg,
                &host,
                crate::wsl::WSL_MIN_FREE_DISK_GB,
            )
            .await;
        }
        jobs.set_download_progress(
            &job_id_bg,
            DownloadProgressUpdate {
                progress_pct: Some(5.0),
                phase: Some("downloading".to_string()),
                step_info: Some(format!(
                    "downloading {} file(s) on {node_id}",
                    payload["files"].as_array().map_or(0, Vec::len)
                )),
                ..Default::default()
            },
        );
        let payload = payload.to_string();
        let script = include_str!("wsl/download.py");
        let remote_pid = format!("/tmp/mira-dl-{job_id_bg}.pgid");
        let uv_bin = node_cfg
            .uv_bin
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("uv");
        let deps = if direct {
            ""
        } else {
            "--with huggingface_hub --with modelscope"
        };
        let remote_cmd = format!(
            "UV_BIN=$(command -v {uv} 2>/dev/null || echo ''); \
             if [ -n \"$UV_BIN\" ]; then \
               setsid -w bash -c 'echo $$ > {remote_pid}; exec \"$@\"' _ \"$UV_BIN\" run {deps} python3 -c {py}; \
             else \
               setsid -w bash -c 'echo $$ > {remote_pid}; exec \"$@\"' _ python3 -c {py}; \
             fi; \
             rc=$?; rm -f {remote_pid}; exit $rc",
            uv = crate::wsl::shell_quote(uv_bin),
            py = crate::wsl::shell_quote(script),
        );

        let mut cmd = tokio::process::Command::new("ssh");
        cmd.args(crate::wsl::ssh_base_args(&host, 10));
        cmd.arg(&remote_cmd);
        let mut cancelled = *cancel_rx.borrow();
        let mut cleanup_ok = true;
        let transfer: Result<()> = async {
            if cancelled {
                return Ok(());
            }
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .context("failed to launch remote SSH download")?;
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

            let exit_ok = tokio::select! {
                st = child.wait() => st.map(|s| s.success()).unwrap_or(false),
                _ = cancel_rx.changed() => {
                    cancelled = true;
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    cleanup_ok = WslRunner::stop_remote_download(&host, &remote_pid).await;
                        false
                }
            };
            let _ = t_out.await;
            let _ = t_err.await;
            if !exit_ok {
                return Err(anyhow!("remote SSH model download failed"));
            }
            Ok(())
        }
        .await;
        cancelled |= !jobs.begin_download_commit(&job_id_bg);

        let (status, err) = if cancelled {
            (
                "cancelled".to_string(),
                Some(
                    if cleanup_ok {
                        "cancelled by user"
                    } else {
                        "Remote download shutdown unconfirmed. Check the SSH node before retrying."
                    }
                    .to_string(),
                ),
            )
        } else if let Err(err) = transfer {
            ("failed".to_string(), Some(format!("{err:#}")))
        } else {
            let _ = wsl.inspect_cache_for_node(Some(&node_id), false).await;
            ("succeeded".to_string(), None)
        };

        let _ = ledger
            .record_job_commit(JobRecord {
                id: job_id_bg.clone(),
                modality: "download".to_string(),
                node: node_id,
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
                summary: Some("remote-download".to_string()),
                error: err.clone(),
                delivery_state: None,
                remote_handle: None,
                request_mode: None,
                queue_load_ms: None,
                first_visible_ms: None,
                output_chars: None,
            })
            .await;
        jobs.finish_job_with_cleanup(&job_id_bg, &status, Vec::new(), err, cleanup_ok);
        guard.disarm();
    });

    Ok(job_id)
}

/// Helper to create a sparse preallocated file in tests (matching ftruncate/aria2 preallocation).
#[cfg(test)]
fn write_sparse_preallocated_file(path: &Path, total_bytes: u64) {
    use std::io::Write;
    let mut f = File::create(path).unwrap();
    f.write_all(&[0x47, 0x47, 0x55, 0x46]).unwrap(); // "GGUF" magic at offset 0
    f.flush().unwrap();
    f.set_len(total_bytes).unwrap();
    f.sync_all().unwrap();
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use axum::Router;
    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::Response;
    use axum::routing::{get, post};
    use parking_lot::Mutex;

    use super::*;
    use crate::jobs::PauseOutcome;

    fn make_test_wsl(
        cfg: &MiraConfig,
        arbiter: &Arc<Arbiter>,
        jobs: &Arc<JobRegistry>,
        ledger: &Arc<Ledger>,
    ) -> Arc<WslRunner> {
        let live_cfg = Arc::new(std::sync::RwLock::new(cfg.clone()));
        let telemetry = crate::telemetry::TelemetryHub::new(
            Arc::clone(arbiter),
            Arc::clone(ledger),
            false,
            false,
        );
        WslRunner::new(live_cfg, Arc::clone(jobs), Arc::clone(ledger), telemetry)
    }

    fn make_test_cfg(dir: &Path) -> MiraConfig {
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("hf").to_string_lossy().into_owned();
        cfg
    }

    #[tokio::test]
    async fn only_official_hf_requests_get_credentials_and_redirects_strip_them() {
        let cfg = PreviewConfig {
            hf_endpoints: vec![],
            modelscope_base: String::new(),
            hf_token: Some(RedactedSecret::new("test-only")),
            timeout: Duration::from_secs(5),
            allow_http_urls: true,
            no_proxy: true,
        };
        let client = cfg.build_http_client().unwrap();
        for (source, url, authorized) in [
            ("hf", "https://huggingface.co/api/models/a/b", true),
            (
                "hf",
                "https://huggingface.co:443/a/b/resolve/main/file",
                true,
            ),
            ("hf", DEFAULT_HF_MIRROR, false),
            ("hf", "https://huggingface.co.example.org", false),
            ("hf", "https://huggingface.co:9443", false),
            ("hf", "http://huggingface.co", false),
            ("modelscope", DEFAULT_MODELSCOPE_BASE, false),
            ("url", DEFAULT_HF_PRIMARY, false),
        ] {
            let request = cfg.download_get(&client, source, url).build().unwrap();
            assert_eq!(
                request.headers().contains_key("authorization"),
                authorized,
                "{source} {url}"
            );
        }

        // Exercise the actual redirect client with a synthetic bearer, entirely on loopback.
        let sink = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let target = format!("http://{}/file", sink.local_addr().unwrap());
        let start = format!("http://{}/file", origin.local_addr().unwrap());
        let sink_app = Router::new().route(
            "/file",
            get(|headers: HeaderMap| async move {
                if headers.contains_key("authorization") {
                    StatusCode::FORBIDDEN
                } else {
                    StatusCode::OK
                }
            }),
        );
        let origin_app = Router::new().route(
            "/file",
            get(move |headers: HeaderMap| async move {
                assert_eq!(headers["authorization"], "Bearer test-only");
                axum::response::Redirect::temporary(&target)
            }),
        );
        let sink_task = tokio::spawn(async move { axum::serve(sink, sink_app).await.unwrap() });
        let origin_task =
            tokio::spawn(async move { axum::serve(origin, origin_app).await.unwrap() });
        let response = client
            .get(start)
            .bearer_auth("test-only")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.url().path(), "/file");
        origin_task.abort();
        sink_task.abort();
    }

    #[tokio::test]
    async fn preview_multi_quant_hf_repo_selects_single_quant_detects_custom_code_and_never_downloads_weights()
     {
        let dir = std::env::temp_dir().join(format!("mira-dl-prev-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg = make_test_cfg(&dir);

        let weight_download_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&weight_download_hits);

        let mock_hf = Router::new()
            .route(
                "/api/models/acme/MultiQuant-GGUF",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "id": "acme/MultiQuant-GGUF",
                        "sha": "deadbeef1234567890",
                        "gated": false,
                        "cardData": { "license": "apache-2.0" },
                        "config": { "auto_map": { "AutoModel": "modeling_custom.CustomModel" } },
                        "siblings": [
                            { "rfilename": "README.md", "size": 1024 },
                            { "rfilename": "modeling_custom.py", "size": 2048 },
                            { "rfilename": "config.json", "size": 512 },
                            { "rfilename": "tokenizer.json", "size": 4096 },
                            { "rfilename": "Model-Q2_K.gguf", "lfs": { "size": 8_000_000_000u64, "sha256": "1111111111111111111111111111111111111111111111111111111111111111" } },
                            { "rfilename": "Model-Q4_K_M.gguf", "lfs": { "size": 16_000_000_000u64, "sha256": "2222222222222222222222222222222222222222222222222222222222222222" } },
                            { "rfilename": "Model-Q6_K.gguf", "lfs": { "size": 22_000_000_000u64, "sha256": "3333333333333333333333333333333333333333333333333333333333333333" } },
                            { "rfilename": "Model-Q8_0.gguf", "lfs": { "size": 30_000_000_000u64, "sha256": "4444444444444444444444444444444444444444444444444444444444444444" } },
                            { "rfilename": "mmproj-Model-BF16.gguf", "lfs": { "size": 900_000_000u64 } },
                            { "rfilename": "mmproj-Model-INT4.gguf", "lfs": { "size": 300_000_000u64 } }
                        ]
                    }))
                }),
            )
            .route(
                "/acme/MultiQuant-GGUF/resolve/{*rest}",
                get(move || {
                    let c = Arc::clone(&hits_clone);
                    async move {
                        c.fetch_add(1, Ordering::SeqCst);
                        StatusCode::INTERNAL_SERVER_ERROR
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_hf).await;
        });

        let preview_cfg = PreviewConfig {
            hf_endpoints: vec![format!("http://{addr}")],
            modelscope_base: format!("http://{addr}"),
            hf_token: None,
            timeout: Duration::from_secs(5),
            allow_http_urls: true,
            no_proxy: true,
        };
        let req = DownloadPreviewRequest {
            source: Some("hf".to_string()),
            repo_or_url: "acme/MultiQuant-GGUF".to_string(),
            node: "mac_local".to_string(),
            revision: None,
            modality: Some("chat".to_string()),
        };

        let resp = preview_download_with_config(&req, &cfg, &preview_cfg)
            .await
            .unwrap();
        assert!(resp.ok);
        assert_eq!(resp.source, "hf");
        assert_eq!(resp.revision, "deadbeef1234567890");
        assert_eq!(resp.license.as_deref(), Some("apache-2.0"));
        assert!(!resp.gated);
        assert!(resp.requires_custom_code);
        assert_eq!(resp.custom_code_files, vec!["modeling_custom.py"]);
        assert!(resp.target_dir.ends_with("/models/acme/MultiQuant-GGUF"));
        assert!(resp.disk_free_bytes.unwrap_or(0) > 0);
        assert_eq!(
            weight_download_hits.load(Ordering::SeqCst),
            0,
            "preview must NEVER download weights"
        );

        let selected_targets: Vec<&str> = resp
            .files
            .iter()
            .filter(|f| f.role == "target" && f.selected_default)
            .map(|f| f.rfilename.as_str())
            .collect();
        assert_eq!(
            selected_targets,
            vec!["Model-Q4_K_M.gguf"],
            "multi-quant repo must select ONLY the single recommended quant"
        );
        let selected_mmproj: Vec<&str> = resp
            .files
            .iter()
            .filter(|f| f.role == "mmproj" && f.selected_default)
            .map(|f| f.rfilename.as_str())
            .collect();
        assert_eq!(
            selected_mmproj,
            vec!["mmproj-Model-BF16.gguf"],
            "mmproj selection should pick highest-priority BF16 projector"
        );
        // .py custom code must NOT be selected by default
        assert!(
            !resp
                .files
                .iter()
                .find(|f| f.rfilename == "modeling_custom.py")
                .unwrap()
                .selected_default
        );

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn idempotent_download_reuses_verified_complete_files_and_rejects_sparse_preallocated() {
        let dir = std::env::temp_dir().join(format!("mira-dl-idem-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg = make_test_cfg(&dir);
        let target_dir = PathBuf::from(&cfg.llm.models_root)
            .join("acme")
            .join("Tiny-GGUF");
        fs::create_dir_all(&target_dir).unwrap();

        let payload = vec![0x42u8; 256 * 1024]; // 256 KiB dense file
        let expected_sha = format!("{:x}", Sha256::digest(&payload));
        let dest = target_dir.join("Tiny-Q4_K_M.gguf");
        fs::write(&dest, &payload).unwrap();

        let config = target_dir.join("config.json");
        fs::write(&config, b"{}\n").unwrap();
        let expected_sha_srv = expected_sha.clone();
        let payload_len = payload.len() as u64;
        let download_hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&download_hits);

        let mock_hf = Router::new()
            .route(
                "/api/models/acme/Tiny-GGUF",
                get(move || {
                    let sha = expected_sha_srv.clone();
                    async move {
                        axum::Json(serde_json::json!({
                            "id": "acme/Tiny-GGUF",
                            "sha": "rev001",
                            "siblings": [
                                { "rfilename": "Tiny-Q4_K_M.gguf", "lfs": { "size": payload_len, "sha256": sha } },
                                { "rfilename": "config.json", "size": 3, "blobId": "0967ef424bce6791893e9a57bb952f80fd536e93" }
                            ]
                        }))
                    }
                }),
            )
            .route(
                "/acme/Tiny-GGUF/resolve/{*rest}",
                get(move || {
                    let c = Arc::clone(&hits_clone);
                    async move {
                        c.fetch_add(1, Ordering::SeqCst);
                        StatusCode::INTERNAL_SERVER_ERROR
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_hf).await;
        });

        let runtime = DownloadRuntimeConfig {
            preview: PreviewConfig {
                hf_endpoints: vec![format!("http://{addr}")],
                modelscope_base: format!("http://{addr}"),
                hf_token: None,
                timeout: Duration::from_secs(5),
                allow_http_urls: true,
                no_proxy: true,
            },
            rayburst: None,
            allow_http_urls: true,
            no_proxy_downloads: true,
        };
        let catalog = Arc::new(CatalogStore::new(dir.join("models.json"), dir.join("mlx")));
        let arbiter = Arbiter::new(cfg.llm.clone());
        let jobs = JobRegistry::new();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let wsl = make_test_wsl(&cfg, &arbiter, &jobs, &ledger);

        for files in [vec![], vec!["missing.gguf".to_string()]] {
            let result = start_unified_download_with_runtime(
                DownloadExecuteRequest {
                    node: "mac_local".into(),
                    repo_or_url: "acme/Tiny-GGUF".into(),
                    source: Some("hf".into()),
                    confirm: true,
                    files: Some(files),
                    ..Default::default()
                },
                cfg.clone(),
                runtime.clone(),
                Arc::clone(&catalog),
                Arc::clone(&arbiter),
                Arc::clone(&wsl),
                Arc::clone(&jobs),
                Arc::clone(&ledger),
            )
            .await;
            assert!(result.is_err());
            assert!(jobs.list_summaries().is_empty());
            assert!(catalog.list_custom().unwrap().is_empty());
        }

        // 1) Complete file with matching size + SHA256 -> reused immediately without job or HTTP download!
        let res = start_unified_download_with_runtime(
            DownloadExecuteRequest {
                node: "mac_local".to_string(),
                repo_or_url: "acme/Tiny-GGUF".to_string(),
                source: Some("hf".to_string()),
                default_steps: Some(12),
                default_guidance: Some(2.5),
                confirm: true,
                ..Default::default()
            },
            cfg.clone(),
            runtime.clone(),
            Arc::clone(&catalog),
            Arc::clone(&arbiter),
            Arc::clone(&wsl),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        )
        .await
        .unwrap();
        assert!(res.ok);
        assert!(res.already_installed);
        let entry = catalog.list_custom().unwrap().pop().unwrap();
        assert_eq!(entry.default_steps, Some(12));
        assert_eq!(entry.default_guidance, Some(2.5));
        assert!(res.job_id.is_none());
        assert_eq!(res.files_reused, vec!["Tiny-Q4_K_M.gguf", "config.json"]);
        fs::write(&config, b"[]\n").unwrap();
        let changed = start_unified_download_with_runtime(
            DownloadExecuteRequest {
                node: "mac_local".into(),
                repo_or_url: "acme/Tiny-GGUF".into(),
                source: Some("hf".into()),
                confirm: true,
                ..Default::default()
            },
            cfg.clone(),
            runtime.clone(),
            Arc::clone(&catalog),
            Arc::clone(&arbiter),
            Arc::clone(&wsl),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        )
        .await
        .unwrap_err();
        assert!(
            changed
                .to_string()
                .contains("cannot verify existing 'config.json'")
        );
        assert_eq!(fs::read(&config).unwrap(), b"[]\n");
        assert!(jobs.list_summaries().is_empty());
        assert_eq!(download_hits.load(Ordering::SeqCst), 0);

        // 2) Replace file with a sparse preallocated file of the EXACT same logical size!
        //    SEEK_HOLE MUST reject it as incomplete (never treat preallocated size as valid!).
        let sparse_path = dir.join("sparse-prealloc.gguf");
        write_sparse_preallocated_file(&sparse_path, 4 * 1024 * 1024);
        let sparse_res = verify_file_complete(&sparse_path, Some(4 * 1024 * 1024), None, true);
        if cfg!(unix) {
            assert!(
                sparse_res.is_err(),
                "sparse preallocated file MUST be rejected even when logical size matches: {:?}",
                sparse_res
            );
        }

        ledger.shutdown().await;
        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mock_rayburst_rpc_e2e_progress_pause_resume_complete_verify_and_no_secret_leak() {
        let dir = std::env::temp_dir().join(format!("mira-dl-rb-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg = make_test_cfg(&dir);
        let secret_str = "super-secret-rayburst-token-xyz-999";

        // Write a Rayburst config.json matching the real macOS preferences schema
        let rb_cfg_path = dir.join("rayburst-config.json");
        let file_bytes = vec![0x5Au8; 128 * 1024]; // 128 KiB
        let file_sha = format!("{:x}", Sha256::digest(&file_bytes));
        let file_len = file_bytes.len() as u64;

        #[derive(Clone)]
        struct MockAria2State {
            expected_token: String,
            file_bytes: Vec<u8>,
            tasks: Arc<Mutex<HashMap<String, MockTask>>>,
            reject_control: Arc<AtomicBool>,
            saw_pause: Arc<AtomicBool>,
            saw_unpause: Arc<AtomicBool>,
        }
        struct MockTask {
            dest: PathBuf,
            status: String,
            completed: u64,
            polls: usize,
        }

        let aria_state = MockAria2State {
            expected_token: format!("token:{secret_str}"),
            file_bytes: file_bytes.clone(),
            tasks: Arc::new(Mutex::new(HashMap::new())),
            reject_control: Arc::new(AtomicBool::new(true)),
            saw_pause: Arc::new(AtomicBool::new(false)),
            saw_unpause: Arc::new(AtomicBool::new(false)),
        };

        let file_sha_hf = file_sha.clone();
        let mock_app = Router::new()
            .route(
                "/api/models/acme/Ray-GGUF",
                get(move || {
                    let sha = file_sha_hf.clone();
                    async move {
                        axum::Json(serde_json::json!({
                            "id": "acme/Ray-GGUF",
                            "sha": "rev-ray-1",
                            "siblings": [
                                { "rfilename": "Ray-Q4_K_M.gguf", "lfs": { "size": file_len, "sha256": sha } }
                            ]
                        }))
                    }
                }),
            )
            .route(
                "/jsonrpc",
                post(|State(st): State<MockAria2State>, axum::Json(body): axum::Json<serde_json::Value>| async move {
                    let id = body["id"].clone();
                    let method = body["method"].as_str().unwrap_or("");
                    let params = body["params"].as_array().cloned().unwrap_or_default();
                    if params.first().and_then(|v| v.as_str()) != Some(st.expected_token.as_str()) {
                        return axum::Json(serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": 1, "message": "Unauthorized" }
                        }));
                    }
                    match method {
                        "aria2.getVersion" => axum::Json(serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "version": "1.37.0" }
                        })),
                        "aria2.addUri" => {
                            let opts = &params[2];
                            let d = opts["dir"].as_str().unwrap();
                            let out = opts["out"].as_str().unwrap();
                            let gid = "gid-0001".to_string();
                            st.tasks.lock().insert(
                                gid.clone(),
                                MockTask {
                                    dest: PathBuf::from(d).join(out),
                                    status: "active".to_string(),
                                    completed: 0,
                                    polls: 0,
                                },
                            );
                            axum::Json(serde_json::json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": gid
                            }))
                        }
                        "aria2.pause" | "aria2.forcePause" | "aria2.unpause" if st.reject_control.load(Ordering::SeqCst) => {
                            axum::Json(serde_json::json!({"jsonrpc": "2.0", "id": id,
                                "error": {"code":1, "message":"transfer control unavailable"}}))
                        }
                        "aria2.pause" | "aria2.forcePause" => {
                            let gid = params[1].as_str().unwrap();
                            st.saw_pause.store(true, Ordering::SeqCst);
                            if let Some(t) = st.tasks.lock().get_mut(gid) {
                                t.status = "paused".to_string();
                            }
                            axum::Json(serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": gid }))
                        }
                        "aria2.unpause" => {
                            let gid = params[1].as_str().unwrap();
                            st.saw_unpause.store(true, Ordering::SeqCst);
                            if let Some(t) = st.tasks.lock().get_mut(gid) {
                                t.status = "active".to_string();
                            }
                            axum::Json(serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": gid }))
                        }
                        "aria2.tellStatus" => {
                            let gid = params[1].as_str().unwrap();
                            let mut map = st.tasks.lock();
                            let t = map.get_mut(gid).unwrap();
                            t.polls += 1;
                            if t.status == "active" {
                                if !st.saw_unpause.load(Ordering::SeqCst) {
                                    // Stay active at 50% until test exercises pause -> resume
                                    t.completed = (st.file_bytes.len() / 2) as u64;
                                } else {
                                    fs::create_dir_all(t.dest.parent().unwrap()).unwrap();
                                    fs::write(&t.dest, &st.file_bytes).unwrap();
                                    t.completed = st.file_bytes.len() as u64;
                                    t.status = "complete".to_string();
                                }
                            }
                            axum::Json(serde_json::json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "gid": gid,
                                    "status": t.status,
                                    "totalLength": st.file_bytes.len().to_string(),
                                    "completedLength": t.completed.to_string(),
                                    "downloadSpeed": if t.status == "active" { "65536" } else { "0" },
                                    "files": [{ "path": t.dest.to_string_lossy() }]
                                }
                            }))
                        }
                        "aria2.forceRemove" => {
                            let gid = params[1].as_str().unwrap();
                            if let Some(t) = st.tasks.lock().get_mut(gid) {
                                t.status = "removed".to_string();
                            }
                            axum::Json(serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": gid }))
                        }
                        _ => axum::Json(serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32601, "message": "Method not found" }
                        })),
                    }
                }),
            )
            .with_state(aria_state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        fs::write(
            &rb_cfg_path,
            serde_json::json!({
                "preferences": {
                    "rpcListenPort": addr.port(),
                    "rpcSecret": secret_str
                }
            })
            .to_string(),
        )
        .unwrap();
        let mut rb_cfg = RayburstConfig::from_config_path(&rb_cfg_path).unwrap();
        rb_cfg.poll_interval = Duration::from_millis(25);
        // Debug representation must NEVER expose secret
        let debug_str = format!("{rb_cfg:?}");
        assert!(
            !debug_str.contains(secret_str),
            "RayburstConfig Debug must redact secret!"
        );

        let runtime = DownloadRuntimeConfig {
            preview: PreviewConfig {
                hf_endpoints: vec![format!("http://{addr}")],
                modelscope_base: format!("http://{addr}"),
                hf_token: None,
                timeout: Duration::from_secs(5),
                allow_http_urls: true,
                no_proxy: true,
            },
            rayburst: Some(rb_cfg),
            allow_http_urls: true,
            no_proxy_downloads: true,
        };
        let catalog = Arc::new(CatalogStore::new(dir.join("models.json"), dir.join("mlx")));
        let arbiter = Arbiter::new(cfg.llm.clone());
        let jobs = JobRegistry::new();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let wsl = make_test_wsl(&cfg, &arbiter, &jobs, &ledger);

        let started = start_unified_download_with_runtime(
            DownloadExecuteRequest {
                node: "mac_local".to_string(),
                repo_or_url: "acme/Ray-GGUF".to_string(),
                source: Some("hf".to_string()),
                confirm: true,
                ..Default::default()
            },
            cfg.clone(),
            runtime,
            Arc::clone(&catalog),
            Arc::clone(&arbiter),
            Arc::clone(&wsl),
            Arc::clone(&jobs),
            Arc::clone(&ledger),
        )
        .await
        .unwrap();
        assert_eq!(started.backend.as_deref(), Some("rayburst"));
        let job_id = started.job_id.expect("job_id must be present");

        // Wait for progress update (~50%)
        for _ in 0..80 {
            if let Some(j) = jobs.get(&job_id)
                && j.bytes_done.unwrap_or(0) > 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(jobs.get(&job_id).unwrap().bytes_done.unwrap_or(0) > 0);

        assert!(matches!(
            jobs.set_download_paused(&job_id, true).await,
            PauseOutcome::Failed(_)
        ));
        assert_eq!(jobs.get(&job_id).unwrap().status, "running");
        aria_state.reject_control.store(false, Ordering::SeqCst);
        // Exercise pause -> verify aria2.pause called -> resume -> verify aria2.unpause called
        assert_eq!(
            jobs.set_download_paused(&job_id, true).await,
            PauseOutcome::Updated
        );
        for _ in 0..80 {
            if aria_state.saw_pause.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(aria_state.saw_pause.load(Ordering::SeqCst));
        assert!(jobs.get(&job_id).unwrap().paused);

        aria_state.reject_control.store(true, Ordering::SeqCst);
        assert!(matches!(
            jobs.set_download_paused(&job_id, false).await,
            PauseOutcome::Failed(_)
        ));
        assert_eq!(jobs.get(&job_id).unwrap().status, "paused");
        let mut events = jobs.subscribe(&job_id).unwrap();
        aria_state.reject_control.store(false, Ordering::SeqCst);
        assert_eq!(
            jobs.set_download_paused(&job_id, false).await,
            PauseOutcome::Updated
        );
        // On this single-threaded runtime the worker next yields during catalog
        // registration. A late cancel must not reverse the verified installation.
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let event = events.recv().await.unwrap();
                if event.kind == "log" && event.message.starts_with("[mira-dl] verified ") {
                    assert!(!jobs.cancel_job(&job_id));
                    break;
                }
                assert_ne!(event.kind, "error", "{}", event.message);
            }
            loop {
                let event = events.recv().await.unwrap();
                assert_ne!(event.kind, "error", "{}", event.message);
                if event.kind == "done" {
                    break;
                }
            }
        })
        .await
        .unwrap();

        let done = jobs.get(&job_id).unwrap();
        assert_eq!(done.status, "succeeded", "error: {:?}", done.error);
        assert_eq!(done.phase.as_deref(), Some("installed"));
        assert_eq!(
            ledger.get_job(&job_id).unwrap().unwrap().status,
            done.status
        );
        assert!(aria_state.saw_unpause.load(Ordering::SeqCst));

        // Verify secret NEVER leaked into job JSON snapshot or retry spec!
        let snap_json = serde_json::to_string(&done).unwrap();
        assert!(
            !snap_json.contains(secret_str),
            "rpcSecret MUST NEVER appear in job logs or snapshot"
        );
        let retry_json = serde_json::to_string(&jobs.get_retry_spec(&job_id)).unwrap();
        assert!(!retry_json.contains(secret_str));

        // Verify file is installed under models_root/<owner>/<repo>
        let dest_file = PathBuf::from(&cfg.llm.models_root)
            .join("acme")
            .join("Ray-GGUF")
            .join("Ray-Q4_K_M.gguf");
        assert!(dest_file.is_file());
        assert_eq!(fs::read(&dest_file).unwrap(), file_bytes);

        ledger.shutdown().await;
        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn http_download_stops_bytes_resumes_with_range_and_cancels() {
        exercise_download_controls(None).await;
    }

    #[tokio::test]
    #[ignore = "set MIRA_TEST_ARIA2C to a Rayburst aria2 executable for isolated integration testing"]
    async fn rayburst_download_controls_real_engine() {
        exercise_download_controls(Some(std::env::var_os("MIRA_TEST_ARIA2C").unwrap())).await;
    }

    async fn exercise_download_controls(aria_bin: Option<std::ffi::OsString>) {
        use tokio::time::{sleep, timeout};
        const LEN: usize = 8 * 1024 * 1024;
        let dir = std::env::temp_dir().join(format!("mira-control-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut engine = None;
        let mut rayburst = None;
        if let Some(bin) = aria_bin {
            let port = std::net::TcpListener::bind("127.0.0.1:0")
                .unwrap()
                .local_addr()
                .unwrap()
                .port();
            let secret = Uuid::new_v4().to_string();
            let mut child = tokio::process::Command::new(bin)
                .current_dir(&dir)
                .env_clear()
                .env("HOME", &dir)
                .args([
                    "--no-conf=true",
                    "--enable-rpc=true",
                    "--rpc-listen-all=false",
                    "--enable-dht=false",
                    "--enable-dht6=false",
                    "--file-allocation=none",
                ])
                .arg(format!("--rpc-listen-port={port}"))
                .arg(format!("--rpc-secret={secret}"))
                .stdout(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let client = Arc::new(
                RayburstClient::new(RayburstConfig {
                    rpc_url: format!("http://127.0.0.1:{port}/jsonrpc"),
                    secret: Some(RedactedSecret::new(secret)),
                    poll_interval: Duration::from_millis(40),
                    probe_timeout: Duration::from_secs(1),
                })
                .unwrap(),
            );
            timeout(Duration::from_secs(5), async {
                while client.probe_version().await.is_err() {
                    assert!(child.try_wait().unwrap().is_none());
                    sleep(Duration::from_millis(30)).await;
                }
            })
            .await
            .unwrap();
            engine = Some(child);
            rayburst = Some(client);
        }
        let offsets = Arc::new(Mutex::new(Vec::new()));
        let ranges = Arc::clone(&offsets);
        let app = Router::new().route(
            "/file",
            get(move |headers: HeaderMap| {
                let offsets = Arc::clone(&ranges);
                async move {
                    let range = headers.get("range").map(|v| {
                        v.to_str()
                            .unwrap()
                            .strip_prefix("bytes=")
                            .unwrap()
                            .split_once('-')
                            .unwrap()
                    });
                    let start = range.map(|(s, _)| s.parse().unwrap()).unwrap_or(0usize);
                    let end = range
                        .and_then(|(_, s)| s.parse::<usize>().ok())
                        .unwrap_or(LEN - 1)
                        .min(LEN - 1);
                    offsets.lock().push(start);
                    let mut response = Response::builder()
                        .header("accept-ranges", "bytes")
                        .header("content-length", end + 1 - start);
                    if range.is_some() {
                        response = response
                            .status(206)
                            .header("content-range", format!("bytes {start}-{end}/{LEN}"));
                    }
                    let stream = futures_util::stream::unfold(start, move |pos| async move {
                        if pos > end {
                            return None;
                        }
                        sleep(Duration::from_millis(12)).await;
                        let n = (end + 1 - pos).min(32768);
                        Some((Ok::<_, std::io::Error>(vec![7u8; n]), pos + n))
                    });
                    response.body(Body::from_stream(stream)).unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let runtime = DownloadRuntimeConfig {
            preview: PreviewConfig {
                hf_endpoints: vec![],
                modelscope_base: String::new(),
                hf_token: None,
                timeout: Duration::from_secs(5),
                allow_http_urls: true,
                no_proxy: true,
            },
            rayburst: None,
            allow_http_urls: true,
            no_proxy_downloads: true,
        };
        let file = PlannedDownloadFile {
            source: "url".into(),
            rfilename: "file".into(),
            dest_path: dir.join("file"),
            urls: vec![format!("http://{addr}/file")],
            expected_size: Some(LEN as u64),
            expected_hash: Some(format!("{:x}", Sha256::digest(vec![7u8; LEN]))),
        };
        let jobs = JobRegistry::new();
        let mut cancel = jobs.create_job(
            "dl".into(),
            "download".into(),
            "mac_local".into(),
            "test".into(),
        );
        let mut events = jobs.subscribe("dl").unwrap();
        let transfer = run_mac_download_batch(
            "dl",
            &dir,
            vec![file],
            0,
            LEN as u64,
            rayburst.clone(),
            &runtime,
            &jobs,
            &mut cancel,
        );
        let controls = async {
            let mut last_bytes = 0;
            for attempt in 0..2 {
                while jobs.get("dl").unwrap().bytes_done.unwrap_or(0) <= last_bytes {
                    events.recv().await.unwrap();
                }
                assert_eq!(
                    jobs.set_download_paused("dl", true).await,
                    PauseOutcome::Updated
                );
                let paused = jobs.list_summaries().pop().unwrap();
                assert_eq!(paused.status, "paused");
                assert_eq!(paused.speed_bps, Some(0));
                last_bytes = paused.bytes_done.unwrap();
                sleep(Duration::from_millis(120)).await;
                assert_eq!(jobs.get("dl").unwrap().bytes_done, Some(last_bytes));
                if rayburst.is_none() {
                    assert_eq!(
                        fs::metadata(dir.join("file.part")).unwrap().len(),
                        last_bytes
                    );
                }
                if attempt == 0 {
                    assert_eq!(
                        jobs.set_download_paused("dl", false).await,
                        PauseOutcome::Updated
                    );
                    if rayburst.is_none() {
                        assert_eq!(offsets.lock().last().copied(), Some(last_bytes as usize));
                    }
                }
            }
            assert!(jobs.cancel_job("dl"));
        };
        let (result, ()) = timeout(Duration::from_secs(15), async {
            tokio::join!(transfer, controls)
        })
        .await
        .unwrap();
        assert!(matches!(result.unwrap(), BatchOutcome::Cancelled));
        if let Some(client) = rayburst {
            assert!(
                !client
                    .has_active_or_waiting_task_for_path(&dir.join("file.part"))
                    .await
                    .unwrap()
            );
        }
        if let Some(mut child) = engine {
            child.kill().await.unwrap();
            assert!(child.try_wait().unwrap().is_some());
        }
        server.abort();
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn falls_back_to_native_http_range_resume_when_rayburst_unreachable() {
        let dir = std::env::temp_dir().join(format!("mira-dl-http-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg = make_test_cfg(&dir);

        let full_payload: Vec<u8> = (0..(192 * 1024)).map(|i| (i % 251) as u8).collect();
        let full_sha = format!("{:x}", Sha256::digest(&full_payload));
        let full_len = full_payload.len() as u64;

        // Pre-seed a 64 KiB .part file so we prove byte-level Range resume works!
        let target_dir = PathBuf::from(&cfg.llm.models_root)
            .join("acme")
            .join("Fallback-GGUF");
        fs::create_dir_all(&target_dir).unwrap();
        let part_path = target_dir.join("Fallback-Q4_K_M.gguf.part");
        fs::write(&part_path, &full_payload[..65536]).unwrap();

        let changed = Arc::new(AtomicBool::new(false));
        let manifest_changed = Arc::clone(&changed);
        let saw_range_header = Arc::new(AtomicUsize::new(0));
        let range_flag = Arc::clone(&saw_range_header);
        let payload_srv = full_payload.clone();
        let sha_srv = full_sha.clone();

        let mock_hf = Router::new()
            .route(
                "/api/models/acme/{*repo}",
                get(move || {
                    let sha = if manifest_changed.load(Ordering::SeqCst) {
                        "1".repeat(64)
                    } else {
                        sha_srv.clone()
                    };
                    async move {
                        axum::Json(serde_json::json!({
                            "id": "acme/Fallback-GGUF",
                            "sha": "rev-http-1",
                            "siblings": [
                                { "rfilename": "Fallback-Q4_K_M.gguf", "lfs": { "size": full_len, "sha256": sha } }
                            ]
                        }))
                    }
                }),
            )
            .route(
                "/acme/Fallback-GGUF/resolve/rev-http-1/Fallback-Q4_K_M.gguf",
                get(move |headers: HeaderMap| {
                    let data = payload_srv.clone();
                    let flag = Arc::clone(&range_flag);
                    async move {
                        assert!(!headers.contains_key("authorization"));
                        if let Some(r) = headers.get("range").and_then(|v| v.to_str().ok())
                            && let Some(start_str) = r
                                .strip_prefix("bytes=")
                                .and_then(|s| s.strip_suffix('-'))
                            && let Ok(start) = start_str.parse::<usize>()
                            && start < data.len()
                        {
                            let reported = if flag.fetch_add(1, Ordering::SeqCst) == 0 {0} else {start};
                            let slice = data[start..].to_vec();
                            let total = data.len();
                            return Response::builder()
                                .status(StatusCode::PARTIAL_CONTENT)
                                .header("content-range", format!("bytes {reported}-{}/{total}", total - 1))
                                .header("content-length", slice.len().to_string())
                                .body(Body::from(slice))
                                .unwrap();
                        }
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-length", data.len().to_string())
                            .body(Body::from(data))
                            .unwrap()
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_hf).await;
        });

        // Point Rayburst at a closed port (127.0.0.1:1) to trigger automatic fallback
        let dead_rb = RayburstConfig {
            rpc_url: "http://127.0.0.1:1/jsonrpc".to_string(),
            secret: None,
            poll_interval: Duration::from_millis(20),
            probe_timeout: Duration::from_millis(200),
        };
        let runtime = DownloadRuntimeConfig {
            preview: PreviewConfig {
                hf_endpoints: vec![format!("http://{addr}")],
                modelscope_base: format!("http://{addr}"),
                hf_token: Some(RedactedSecret::new("test-only")),
                timeout: Duration::from_secs(5),
                allow_http_urls: true,
                no_proxy: true,
            },
            rayburst: Some(dead_rb),
            allow_http_urls: true,
            no_proxy_downloads: true,
        };
        let catalog = Arc::new(CatalogStore::new(dir.join("models.json"), dir.join("mlx")));
        let arbiter = Arbiter::new(cfg.llm.clone());
        let jobs = JobRegistry::new();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let wsl = make_test_wsl(&cfg, &arbiter, &jobs, &ledger);

        let staged = PlannedDownloadFile {
            source: "hf".into(),
            rfilename: "Fallback-Q4_K_M.gguf".into(),
            dest_path: part_path.clone(),
            urls: vec![format!(
                "http://{addr}/acme/Fallback-GGUF/resolve/rev-http-1/Fallback-Q4_K_M.gguf"
            )],
            expected_size: Some(full_len),
            expected_hash: Some(full_sha),
        };
        // A different URL or a missing digest invalidates a same-size partial.
        let marker = part_path.with_added_extension("mira");
        for (job_id, hash) in [
            ("changed", staged.expected_hash.clone()),
            ("unverified", None),
        ] {
            let mut new_file = staged.clone();
            new_file.dest_path = target_dir.join(job_id);
            new_file.expected_hash = hash;
            let part = new_file.dest_path.with_added_extension("part");
            fs::write(&part, vec![0u8; full_len as usize]).unwrap();
            let mut previous = new_file.clone();
            if job_id == "changed" {
                previous.urls = vec!["https://previous.invalid/file".into()];
            }
            fs::write(
                part.with_added_extension("mira"),
                previous.partial_identity(false).unwrap(),
            )
            .unwrap();
            let isolated = JobRegistry::new();
            let mut cancel = isolated.create_job(
                job_id.into(),
                "download".into(),
                "mac_local".into(),
                "test".into(),
            );
            let result = run_mac_download_batch(
                job_id,
                &target_dir,
                vec![new_file],
                0,
                full_len,
                None,
                &runtime,
                &isolated,
                &mut cancel,
            )
            .await
            .unwrap();
            assert!(matches!(result, BatchOutcome::Completed(_)));
            assert_eq!(fs::read(target_dir.join(job_id)).unwrap(), full_payload);
        }
        assert_eq!(saw_range_header.load(Ordering::SeqCst), 0);
        fs::write(&marker, staged.partial_identity(false).unwrap()).unwrap();
        let start = |req| {
            start_unified_download_with_runtime(
                req,
                cfg.clone(),
                runtime.clone(),
                Arc::clone(&catalog),
                Arc::clone(&arbiter),
                Arc::clone(&wsl),
                Arc::clone(&jobs),
                Arc::clone(&ledger),
            )
        };
        let first = start(DownloadExecuteRequest {
            node: "mac_local".to_string(),
            repo_or_url: "acme/Fallback-GGUF".to_string(),
            source: Some("hf".to_string()),
            confirm: true,
            ..Default::default()
        })
        .await
        .unwrap();
        let failed_id = first.job_id.unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            while !crate::jobs::is_terminal_status(&jobs.get(&failed_id).unwrap().status) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let failed = jobs.get(&failed_id).unwrap();
        assert_eq!(failed.status, "failed");
        assert!(failed.error.unwrap().contains("Content-Range"));
        assert_eq!(fs::read(&part_path).unwrap(), &full_payload[..65536]);
        let retry: DownloadExecuteRequest =
            serde_json::from_value(jobs.get_retry_spec(&failed_id).unwrap()).unwrap();
        changed.store(true, Ordering::SeqCst);
        assert!(
            start(retry.clone())
                .await
                .unwrap_err()
                .to_string()
                .contains("manifest changed")
        );
        assert_eq!(jobs.list_summaries().len(), 1);
        changed.store(false, Ordering::SeqCst);
        let started = start(retry).await.unwrap();
        assert_eq!(started.backend.as_deref(), Some("http"));
        let job_id = started.job_id.unwrap();

        for _ in 0..120 {
            if let Some(j) = jobs.get(&job_id)
                && crate::jobs::is_terminal_status(&j.status)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let done = jobs.get(&job_id).unwrap();
        assert_eq!(done.status, "succeeded", "error: {:?}", done.error);
        assert_eq!(done.phase.as_deref(), Some("installed"));
        assert_eq!(saw_range_header.load(Ordering::SeqCst), 2);
        assert!(!marker.exists());
        let final_file = target_dir.join("Fallback-Q4_K_M.gguf");
        assert!(final_file.is_file());
        assert!(!part_path.exists());
        assert_eq!(fs::read(&final_file).unwrap(), full_payload);

        ledger.shutdown().await;
        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn preview_supports_direct_url_head_modelscope_and_rejects_path_traversal() {
        let dir = std::env::temp_dir().join(format!("mira-dl-ms-url-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg = make_test_cfg(&dir);

        let get_body_hits = Arc::new(AtomicUsize::new(0));
        let get_hits_srv = Arc::clone(&get_body_hits);

        let mock_srv = Router::new()
            .route(
                "/artifact",
                get(|| async {
                    Response::builder()
                        .header("content-disposition", "attachment; filename=preview.gguf")
                        .header("etag", format!("{:x}", Sha256::digest(b"weights")))
                        .body(Body::from("weights"))
                        .unwrap()
                }),
            )
            .route(
                "/weights/Sample-Q4_K_M.gguf",
                axum::routing::head(|| async {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-length", "12345678")
                        .body(Body::empty())
                        .unwrap()
                })
                .get(move || {
                    let c = Arc::clone(&get_hits_srv);
                    async move {
                        c.fetch_add(1, Ordering::SeqCst);
                        StatusCode::INTERNAL_SERVER_ERROR
                    }
                }),
            )
            .route(
                "/api/v1/models/acme/MsModel",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "Code": 200,
                        "Data": { "License": "MIT", "Revision": "v1.0" }
                    }))
                }),
            )
            .route(
                "/api/v1/models/acme/MsModel/repo/files",
                get(|| async {
                    axum::Json(serde_json::json!({
                        "Code": 200,
                        "Data": {
                            "Files": [
                                { "Type": "blob", "Path": "config.json", "Size": 256 },
                                { "Type": "blob", "Path": "model.safetensors", "Size": 4096 }
                            ]
                        }
                    }))
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_srv).await;
        });

        let preview_cfg = PreviewConfig {
            hf_endpoints: vec![format!("http://{addr}")],
            modelscope_base: format!("http://{addr}"),
            hf_token: None,
            timeout: Duration::from_secs(5),
            allow_http_urls: true,
            no_proxy: true,
        };

        // 1) Direct URL HEAD preview (NEVER hits GET!)
        let url_prev = preview_download_with_config(
            &DownloadPreviewRequest {
                source: Some("url".to_string()),
                repo_or_url: format!("http://{addr}/weights/Sample-Q4_K_M.gguf"),
                node: "mac_local".to_string(),
                revision: None,
                modality: None,
            },
            &cfg,
            &preview_cfg,
        )
        .await
        .unwrap();
        assert_eq!(url_prev.source, "url");
        assert_eq!(url_prev.files.len(), 1);
        assert_eq!(url_prev.files[0].rfilename, "Sample-Q4_K_M.gguf");
        assert_eq!(url_prev.files[0].size_bytes, Some(12_345_678));
        assert_eq!(get_body_hits.load(Ordering::SeqCst), 0);

        // Run the actual remote script against loopback, including a name different from the URL.
        let url = format!("http://{addr}/artifact");
        let mut remote = cfg.clone();
        remote
            .nodes
            .entry("wsl_cuda".into())
            .or_default()
            .model_cache_dir = Some(dir.to_string_lossy().into_owned());
        let plan = preview_download_with_config(
            &DownloadPreviewRequest {
                source: Some("url".into()),
                repo_or_url: url.clone(),
                node: "wsl_cuda".into(),
                revision: None,
                modality: None,
            },
            &remote,
            &preview_cfg,
        )
        .await
        .unwrap();
        assert_eq!(
            Path::new(&plan.target_dir),
            dir.join("modelscope/models/custom/preview")
        );
        let file = Path::new(&plan.target_dir).join("preview.gguf");
        let run = |files: Vec<DownloadPreviewFile>| {
            let payload = serde_json::json!({
                "source": "url", "repo": url, "files": files,
                "cache_dir": dir, "target_dir": plan.target_dir
            });
            async move {
                let mut child = tokio::process::Command::new("python3")
                    .args(["-I", "-c", include_str!("wsl/download.py")])
                    .env("NO_PROXY", "127.0.0.1")
                    .stdin(Stdio::piped())
                    .stderr(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
                    .unwrap();
                child
                    .stdin
                    .take()
                    .unwrap()
                    .write_all(payload.to_string().as_bytes())
                    .await
                    .unwrap();
                child.wait_with_output().await.unwrap()
            }
        };
        let mut stale = plan.files.clone();
        stale[0].sha256 = Some("0".repeat(64));
        assert!(!run(stale).await.status.success());
        assert!(!file.exists());
        let result = run(plan.files.clone()).await;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(fs::read(&file).unwrap(), b"weights");
        fs::write(&file, b"user").unwrap();
        assert!(!run(plan.files).await.status.success());
        assert_eq!(fs::read(&file).unwrap(), b"user");

        // 2) ModelScope preview
        let ms_prev = preview_download_with_config(
            &DownloadPreviewRequest {
                source: Some("modelscope".to_string()),
                repo_or_url: "acme/MsModel".to_string(),
                node: "mac_local".to_string(),
                revision: None,
                modality: None,
            },
            &cfg,
            &preview_cfg,
        )
        .await
        .unwrap();
        assert_eq!(ms_prev.source, "modelscope");
        assert_eq!(ms_prev.license.as_deref(), Some("MIT"));
        assert_eq!(ms_prev.revision, "v1.0");
        assert_eq!(ms_prev.recommended_files.len(), 2);

        // 3) Path traversal rejection
        assert!(validate_relative_rfilename("../evil.gguf").is_err());
        assert!(validate_relative_rfilename("/etc/passwd").is_err());
        assert!(validate_target_subdir("../../escape").is_err());
        assert!(validate_revision("main;rm -rf /").is_err());

        // 4) SHA256 mismatch fails verification
        let bad_file = dir.join("bad-hash.gguf");
        fs::write(&bad_file, vec![1u8; 4096]).unwrap();
        let bad_sha = "0".repeat(64);
        assert!(verify_file_complete(&bad_file, Some(4096), Some(&bad_sha), false).is_err());

        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn rayburst_sparse_preallocated_complete_is_rejected_and_cancel_calls_force_remove() {
        let dir = std::env::temp_dir().join(format!("mira-dl-rb-guard-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg = make_test_cfg(&dir);
        let sparse_len = 2 * 1024 * 1024u64;

        let saw_force_remove = Arc::new(AtomicBool::new(false));
        let force_rm_srv = Arc::clone(&saw_force_remove);
        let dest_map: Arc<Mutex<HashMap<String, PathBuf>>> = Arc::new(Mutex::new(HashMap::new()));
        let dest_map_srv = Arc::clone(&dest_map);

        let mock_app = Router::new()
            .route(
                "/api/models/acme/Sparse-GGUF",
                get(move || async move {
                    axum::Json(serde_json::json!({
                        "id": "acme/Sparse-GGUF",
                        "sha": "rev-sparse",
                        "siblings": [
                            { "rfilename": "Sparse-Q4_K_M.gguf", "lfs": { "size": sparse_len } }
                        ]
                    }))
                }),
            )
            .route(
                "/api/models/acme/Cancel-GGUF",
                get(move || async move {
                    axum::Json(serde_json::json!({
                        "id": "acme/Cancel-GGUF",
                        "sha": "rev-cancel",
                        "siblings": [
                            { "rfilename": "Cancel-Q4_K_M.gguf", "lfs": { "size": sparse_len } }
                        ]
                    }))
                }),
            )
            .route(
                "/jsonrpc",
                post(move |axum::Json(body): axum::Json<serde_json::Value>| {
                    let frm = Arc::clone(&force_rm_srv);
                    let dm = Arc::clone(&dest_map_srv);
                    async move {
                        let id = body["id"].clone();
                        let method = body["method"].as_str().unwrap_or("");
                        let params = body["params"].as_array().cloned().unwrap_or_default();
                        match method {
                            "aria2.getVersion" => axum::Json(serde_json::json!({
                                "jsonrpc": "2.0", "id": id, "result": { "version": "1.37.0" }
                            })),
                            "aria2.addUri" => {
                                let opts = &params[1];
                                let out = opts["out"].as_str().unwrap();
                                let d = opts["dir"].as_str().unwrap();
                                let gid = if out.contains("Sparse") { "gid-sparse" } else { "gid-cancel" };
                                dm.lock().insert(gid.to_string(), PathBuf::from(d).join(out));
                                axum::Json(serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": gid }))
                            }
                            "aria2.tellStatus" => {
                                let gid = params[0].as_str().unwrap();
                                let dest = dm.lock().get(gid).cloned().unwrap();
                                if gid == "gid-sparse" {
                                    // Write a SPARSE preallocated file of exact logical size and falsely claim "complete"!
                                    fs::create_dir_all(dest.parent().unwrap()).unwrap();
                                    write_sparse_preallocated_file(&dest, sparse_len);
                                    axum::Json(serde_json::json!({
                                        "jsonrpc": "2.0", "id": id,
                                        "result": {
                                            "gid": gid, "status": "complete",
                                            "totalLength": sparse_len.to_string(),
                                            "completedLength": sparse_len.to_string(),
                                            "downloadSpeed": "0",
                                            "files": [{ "path": dest.to_string_lossy() }]
                                        }
                                    }))
                                } else {
                                    axum::Json(serde_json::json!({
                                        "jsonrpc": "2.0", "id": id,
                                        "result": {
                                            "gid": gid, "status": "active",
                                            "totalLength": sparse_len.to_string(),
                                            "completedLength": "1024",
                                            "downloadSpeed": "1024",
                                            "files": [{ "path": dest.to_string_lossy() }]
                                        }
                                    }))
                                }
                            }
                            "aria2.forceRemove" => {
                                frm.store(true, Ordering::SeqCst);
                                let gid = params[0].as_str().unwrap();
                                axum::Json(serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": gid }))
                            }
                            _ => axum::Json(serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": "ok" })),
                        }
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let runtime = DownloadRuntimeConfig {
            preview: PreviewConfig {
                hf_endpoints: vec![format!("http://{addr}")],
                modelscope_base: format!("http://{addr}"),
                hf_token: None,
                timeout: Duration::from_secs(5),
                allow_http_urls: true,
                no_proxy: true,
            },
            rayburst: Some(RayburstConfig {
                rpc_url: format!("http://{addr}/jsonrpc"),
                secret: None,
                poll_interval: Duration::from_millis(20),
                probe_timeout: Duration::from_millis(500),
            }),
            allow_http_urls: true,
            no_proxy_downloads: true,
        };
        let catalog = Arc::new(CatalogStore::new(dir.join("models.json"), dir.join("mlx")));
        let arbiter = Arbiter::new(cfg.llm.clone());
        let jobs = JobRegistry::new();
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let wsl = make_test_wsl(&cfg, &arbiter, &jobs, &ledger);

        // 1) Sparse preallocated file reported "complete" by aria2 MUST fail completion proof on Unix!
        #[cfg(unix)]
        {
            let res = start_unified_download_with_runtime(
                DownloadExecuteRequest {
                    node: "mac_local".to_string(),
                    repo_or_url: "acme/Sparse-GGUF".to_string(),
                    source: Some("hf".to_string()),
                    confirm: true,
                    ..Default::default()
                },
                cfg.clone(),
                runtime.clone(),
                Arc::clone(&catalog),
                Arc::clone(&arbiter),
                Arc::clone(&wsl),
                Arc::clone(&jobs),
                Arc::clone(&ledger),
            )
            .await
            .unwrap();
            let jid = res.job_id.unwrap();
            for _ in 0..100 {
                if let Some(j) = jobs.get(&jid)
                    && crate::jobs::is_terminal_status(&j.status)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let snap = jobs.get(&jid).unwrap();
            assert_eq!(
                snap.status, "failed",
                "sparse preallocated file MUST fail integrity verification"
            );
            assert!(
                snap.error
                    .as_deref()
                    .unwrap_or("")
                    .contains("integrity verification failed")
            );
        }

        // 2) Cancelling an active Rayburst download MUST invoke aria2.forceRemove and finish cancelled!
        let start = || {
            start_unified_download_with_runtime(
                DownloadExecuteRequest {
                    node: "mac_local".to_string(),
                    repo_or_url: "acme/Cancel-GGUF".to_string(),
                    source: Some("hf".to_string()),
                    confirm: true,
                    ..Default::default()
                },
                cfg.clone(),
                runtime.clone(),
                Arc::clone(&catalog),
                Arc::clone(&arbiter),
                Arc::clone(&wsl),
                Arc::clone(&jobs),
                Arc::clone(&ledger),
            )
        };
        let (res2, duplicate) = tokio::join!(biased; start(), start());
        assert!(duplicate.unwrap_err().is::<crate::catalog::ModelBusy>());
        let res2 = res2.unwrap();
        let jid2 = res2.job_id.unwrap();
        for _ in 0..80 {
            if let Some(j) = jobs.get(&jid2)
                && j.bytes_done.unwrap_or(0) > 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(jobs.cancel_job(&jid2));
        for _ in 0..100 {
            if let Some(j) = jobs.get(&jid2)
                && crate::jobs::is_terminal_status(&j.status)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let cancelled = jobs.get(&jid2).unwrap();
        assert_eq!(cancelled.status, "cancelled");
        // This RPC fixture acknowledges forceRemove but keeps reporting an active task.
        assert_eq!(cancelled.cleanup_state.as_deref(), Some("pending_confirm"));
        assert_eq!(
            ledger.get_job(&jid2).unwrap().unwrap().status,
            cancelled.status
        );
        assert!(start().await.unwrap_err().is::<crate::catalog::ModelBusy>());
        assert!(
            saw_force_remove.load(Ordering::SeqCst),
            "cancelling Rayburst job must invoke aria2.forceRemove"
        );

        ledger.shutdown().await;
        srv.abort();
        let _ = fs::remove_dir_all(&dir);
    }
}
