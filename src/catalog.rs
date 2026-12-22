use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

const COLAB_OVERVIEW_CACHE_TTL: Duration = Duration::from_secs(15);
const DIR_SIZE_CACHE_MAX_ENTRIES: usize = 512;

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use uuid::Uuid;

use crate::arbiter::Arbiter;
use crate::colab::ColabClient;
use crate::config::expand_tilde;
use crate::jobs::JobRegistry;
use crate::ledger::{JobRecord, Ledger};
use crate::wsl::{WslCacheReport, WslRunner};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub node: String,     // mac_local | wsl_cuda | colab
    pub modality: String, // chat | image | video | music | voice
    pub source: String,   // discovered | cached | custom | colab_profile
    pub repo_or_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_gb: Option<f64>,
    pub status: String, // loaded | released | cached | drive_verified | remote | stopped
    pub pinned: bool,
    pub deletable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_guidance: Option<f32>,
    pub detail: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CatalogSummary {
    pub mac_count: usize,
    pub wsl_count: usize,
    pub colab_count: usize,
    pub custom_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogResponse {
    pub models: Vec<CatalogModel>,
    pub summary: CatalogSummary,
}

#[derive(Debug, Clone, Deserialize)]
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
}

#[derive(Debug, Clone, Deserialize)]
pub struct CatalogDeleteRequest {
    pub node: String,
    pub id: String,
    #[serde(default)]
    pub delete_files: bool,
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
        _ => crate::nodes::validate_node_id(trimmed).map_err(|_| {
            anyhow!(
                "unsupported catalog node '{trimmed}'; expected mac_local, wsl_cuda, colab, or a valid configured node ID"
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
    let repo_or_url = validate_repo_or_url(&req.repo_or_url)?;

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
    })
}

#[derive(Debug, Clone, Copy)]
struct DirSizeCacheEntry {
    mtime: SystemTime,
    bytes: u64,
    last_used: Instant,
}

#[derive(Debug)]
struct DirSizeCache {
    max_entries: usize,
    entries: Mutex<HashMap<(PathBuf, usize), DirSizeCacheEntry>>,
    #[cfg(test)]
    walk_count: AtomicU64,
}

impl Default for DirSizeCache {
    fn default() -> Self {
        Self::with_capacity(DIR_SIZE_CACHE_MAX_ENTRIES)
    }
}

impl DirSizeCache {
    fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Mutex::new(HashMap::new()),
            #[cfg(test)]
            walk_count: AtomicU64::new(0),
        }
    }

    fn compute_and_count(&self, canonical: &Path, max_depth: usize) -> u64 {
        #[cfg(test)]
        self.walk_count.fetch_add(1, Ordering::Relaxed);
        dir_size_bytes(canonical, max_depth)
    }

    fn dir_size_bytes(&self, root: &Path, max_depth: usize) -> u64 {
        let Ok(canonical) = fs::canonicalize(root) else {
            return 0;
        };
        let Ok(mtime) = fs::metadata(&canonical).and_then(|m| m.modified()) else {
            return self.compute_and_count(&canonical, max_depth);
        };
        let key = (canonical.clone(), max_depth);
        {
            let mut guard = self.entries.lock().unwrap();
            if let Some(entry) = guard.get_mut(&key)
                && entry.mtime == mtime
            {
                entry.last_used = Instant::now();
                return entry.bytes;
            }
        }
        let bytes = self.compute_and_count(&canonical, max_depth);
        {
            let mut guard = self.entries.lock().unwrap();
            if !guard.contains_key(&key)
                && guard.len() >= self.max_entries
                && let Some(oldest_key) = guard
                    .iter()
                    .min_by_key(|(_, v)| v.last_used)
                    .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
            guard.insert(
                key,
                DirSizeCacheEntry {
                    mtime,
                    bytes,
                    last_used: Instant::now(),
                },
            );
        }
        bytes
    }

    fn invalidate_paths(&self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        let mut guard = self.entries.lock().unwrap();
        guard.retain(|(cached_path, _), _| {
            !paths
                .iter()
                .any(|p| cached_path == p || cached_path.starts_with(p))
        });
    }

    fn invalidate_under(&self, root: &Path) {
        let canonical = fs::canonicalize(root).ok();
        let mut guard = self.entries.lock().unwrap();
        guard.retain(|(cached_path, _), _| {
            if let Some(ref canon) = canonical
                && (cached_path == canon || cached_path.starts_with(canon))
            {
                return false;
            }
            !(cached_path == root || cached_path.starts_with(root))
        });
    }

    #[cfg(test)]
    fn walk_count(&self) -> u64 {
        self.walk_count.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }
}

pub struct CatalogStore {
    path: PathBuf,
    mac_mlx_cache_dir: PathBuf,
    lock: Mutex<()>,
    colab_overview_cache: Mutex<Option<(String, Instant, serde_json::Value)>>,
    dir_size_cache: Arc<DirSizeCache>,
}

impl CatalogStore {
    pub fn new(path: PathBuf, mac_mlx_cache_dir: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            path,
            mac_mlx_cache_dir,
            lock: Mutex::new(()),
            colab_overview_cache: Mutex::new(None),
            dir_size_cache: Arc::new(DirSizeCache::default()),
        })
    }

    pub fn dir_size_bytes(&self, root: &Path, max_depth: usize) -> u64 {
        self.dir_size_cache.dir_size_bytes(root, max_depth)
    }

    pub fn scan_mac_mlx_cache_cached(&self) -> Vec<CatalogModel> {
        scan_mac_mlx_cache_with_cache(&self.mac_mlx_cache_dir, Some(&self.dir_size_cache))
    }

    pub fn invalidate_dir_size_cache_under(&self, root: &Path) {
        self.dir_size_cache.invalidate_under(root);
    }

    #[cfg(test)]
    pub(crate) fn dir_size_walk_count(&self) -> u64 {
        self.dir_size_cache.walk_count()
    }

    #[cfg(test)]
    pub(crate) fn dir_size_cache_len(&self) -> usize {
        self.dir_size_cache.len()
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
        let (deleted, deleted_paths) =
            delete_mac_mlx_cached_model_with_paths(&self.mac_mlx_cache_dir, id)?;
        if !deleted_paths.is_empty() {
            self.dir_size_cache.invalidate_paths(&deleted_paths);
        }
        Ok(deleted)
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
    scan_mac_mlx_cache_with_cache(cache_root, None)
}

fn scan_mac_mlx_cache_with_cache(
    cache_root: &Path,
    cache: Option<&DirSizeCache>,
) -> Vec<CatalogModel> {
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
                    let bytes = match cache {
                        Some(c) => c.dir_size_bytes(&repo_path, 4),
                        None => dir_size_bytes(&repo_path, 4),
                    };
                    seen_repos.insert(repo_id.clone());
                    out.push(CatalogModel {
                        id: repo_id.clone(),
                        name: repo_name,
                        node: "mac_local".to_string(),
                        modality: infer_modality_from_name(&repo_id).to_string(),
                        source: "cached".to_string(),
                        repo_or_url: repo_id,
                        size_gb: Some(round2(bytes as f64 / (1024.0 * 1024.0 * 1024.0))),
                        status: "cached".to_string(),
                        pinned: false,
                        deletable: true,
                        default_steps: None,
                        default_guidance: None,
                        detail: "Mac MLX cache (ModelScope)".to_string(),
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
            let bytes = match cache {
                Some(c) => c.dir_size_bytes(&path, 5),
                None => dir_size_bytes(&path, 5),
            };
            let short_name = derive_display_name(&repo_id);
            out.push(CatalogModel {
                id: repo_id.clone(),
                name: short_name,
                node: "mac_local".to_string(),
                modality: infer_modality_from_name(&repo_id).to_string(),
                source: "cached".to_string(),
                repo_or_url: repo_id,
                size_gb: Some(round2(bytes as f64 / (1024.0 * 1024.0 * 1024.0))),
                status: "cached".to_string(),
                pinned: false,
                deletable: true,
                default_steps: None,
                default_guidance: None,
                detail: "Mac MLX cache (HuggingFace)".to_string(),
            });
        }
    }

    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

/// Strictly delete ONLY a validated model directory anchored inside `cache_root` (`~/.cache/mira/mac-mlx`).
/// Uses canonicalized path checks so symlink or `..` traversal outside the cache root is impossible.
pub fn delete_mac_mlx_cached_model(cache_root: &Path, id: &str) -> Result<bool> {
    let (deleted, _) = delete_mac_mlx_cached_model_with_paths(cache_root, id)?;
    Ok(deleted)
}

fn delete_mac_mlx_cached_model_with_paths(
    cache_root: &Path,
    id: &str,
) -> Result<(bool, Vec<PathBuf>)> {
    let clean = validate_catalog_item_id(id)?;
    if !cache_root.is_dir() {
        return Ok((false, Vec::new()));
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
    let mut deleted_paths = Vec::new();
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
        deleted_paths.push(resolved);
        deleted = true;
    }

    Ok((deleted, deleted_paths))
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

/// Build Colab catalog items from local Drive receipt (`cache-ready.json`) and `/_gate/profiles`.
pub fn build_colab_catalog_items(
    state_dir: &Path,
    workflows_overview: Option<&serde_json::Value>,
    vlm_ready: bool,
) -> Vec<CatalogModel> {
    let mut items = Vec::new();
    let receipt_path = state_dir.join("cache-ready.json");
    let mut saw_vlm_shards = false;
    let mut vlm_bytes: u64 = 0;
    let mut vlm_all_verified = true;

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
            let status = if verified { "drive_verified" } else { "remote" };
            let detail = if verified {
                format!("{role} · SHA256 Drive verified")
            } else {
                role.to_string()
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
                status: status.to_string(),
                pinned: false,
                deletable: false,
                default_steps,
                default_guidance,
                detail,
            });
        }
    }

    // Surface the remote Colab VLM cleanly using the gate-reported model name when available
    let vlm_model_name = workflows_overview
        .and_then(|v| v.get("vlm"))
        .and_then(|v| v.get("model"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("remote-vlm");
    let vlm_display_name = if vlm_model_name == "remote-vlm" {
        "Colab Remote VLM (128K)".to_string()
    } else {
        format!("{vlm_model_name} (VLM · 128K)")
    };
    let vlm_status = if vlm_ready {
        "loaded"
    } else if saw_vlm_shards && vlm_all_verified {
        "drive_verified"
    } else {
        "remote"
    };
    let vlm_size_gb = if saw_vlm_shards {
        Some(round2(vlm_bytes as f64 / 1_000_000_000.0))
    } else {
        None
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
        detail: if saw_vlm_shards && vlm_all_verified {
            "On-demand Remote VLM · SHA256 Drive verified".to_string()
        } else {
            "On-demand Remote VLM via Colab gate".to_string()
        },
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
            items.push(CatalogModel {
                id: format!("colab/{id}"),
                name: title,
                node: "colab".to_string(),
                modality: modality.to_string(),
                source: "colab_profile".to_string(),
                repo_or_url: id.to_string(),
                size_gb,
                status: "remote".to_string(),
                pinned: false,
                deletable: false,
                default_steps: None,
                default_guidance: None,
                detail: "Colab profile workflow".to_string(),
            });
        }
    }

    items
}

fn wsl_report_to_catalog(report: &WslCacheReport) -> Vec<CatalogModel> {
    report
        .entries
        .iter()
        .map(|entry| {
            let repo =
                normalize_cache_key_to_repo(&entry.name).unwrap_or_else(|| entry.name.clone());
            let short_name = derive_display_name(&repo);
            let modality = infer_modality_from_name(&repo);
            let source_label = if entry.name.starts_with("modelscope/") {
                "WSL cache (ModelScope)"
            } else {
                "WSL cache (HuggingFace)"
            };
            CatalogModel {
                id: repo.clone(),
                name: short_name,
                node: "wsl_cuda".to_string(),
                modality: modality.to_string(),
                source: "cached".to_string(),
                repo_or_url: repo,
                size_gb: Some(round2(entry.size_mb / 1024.0)),
                status: "cached".to_string(),
                pinned: false,
                deletable: true,
                default_steps: None,
                default_guidance: None,
                detail: source_label.to_string(),
            }
        })
        .collect()
}

/// Build the unified live model inventory across `mac_local`, `wsl_cuda`, `colab`, and user `custom` models.
/// Multi-node collection runs concurrently via `tokio::join!` with brief TTL caching for Colab overview.
pub async fn build_unified_catalog(
    store: &CatalogStore,
    arbiter: &Arbiter,
    wsl: &WslRunner,
    colab: &ColabClient,
    refresh_wsl: bool,
) -> CatalogResponse {
    let mac_cache_dir = store.mac_mlx_cache_dir().to_path_buf();
    let dir_size_cache = Arc::clone(&store.dir_size_cache);
    let mac_fut = async move {
        let splash_snaps = arbiter.model_snapshots(false).await;
        tokio::task::spawn_blocking(move || {
            let mut local_models: Vec<CatalogModel> = Vec::with_capacity(splash_snaps.len() + 8);
            for snap in splash_snaps {
                let dir_path = PathBuf::from(&snap.model_dir);
                let size_gb = if dir_path.is_dir() {
                    let bytes = dir_size_cache.dir_size_bytes(&dir_path, 2);
                    if bytes > 0 {
                        Some(round2(bytes as f64 / (1024.0 * 1024.0 * 1024.0)))
                    } else {
                        None
                    }
                } else {
                    None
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
                    deletable: false,
                    default_steps: None,
                    default_guidance: None,
                    detail: format!("Splash · {} · max {}", snap.family, snap.max_memory),
                });
            }
            local_models.extend(scan_mac_mlx_cache_with_cache(
                &mac_cache_dir,
                Some(&dir_size_cache),
            ));
            local_models
        })
        .await
        .unwrap_or_default()
    };

    let wsl_enabled = wsl.is_enabled();
    let wsl_fut = async move {
        let report = if refresh_wsl && wsl_enabled {
            wsl.inspect_cache(false)
                .await
                .ok()
                .or_else(|| wsl.cached_cache_report())
        } else {
            wsl.cached_cache_report()
        };
        let mut wsl_models: Vec<CatalogModel> = report
            .as_ref()
            .map(wsl_report_to_catalog)
            .unwrap_or_default();
        if wsl_enabled {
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
                if !wsl_models
                    .iter()
                    .any(|m| m.node == "wsl_cuda" && m.id == id)
                {
                    wsl_models.push(CatalogModel {
                        id: id.to_string(),
                        name: name.to_string(),
                        node: "wsl_cuda".to_string(),
                        modality: modality.to_string(),
                        source: "builtin".to_string(),
                        repo_or_url: id.to_string(),
                        size_gb: Some(size_gb),
                        status: "available".to_string(),
                        pinned: false,
                        deletable: false,
                        default_steps: Some(steps),
                        default_guidance: Some(1.0),
                        detail: detail.to_string(),
                    });
                }
            }
        }
        wsl_models
    };

    let colab_fut = async move {
        if !colab.is_enabled() {
            return Vec::new();
        }
        let rt = colab.runtime_snapshot();
        let vlm_ready = rt.state == "ready" && rt.vlm_state.as_deref() == Some("ready");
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
        let state_dir = colab.state_dir();
        tokio::task::spawn_blocking(move || {
            build_colab_catalog_items(&state_dir, Some(&overview), vlm_ready)
        })
        .await
        .unwrap_or_default()
    };

    let (mac_models, wsl_models, colab_models) = tokio::join!(mac_fut, wsl_fut, colab_fut);

    let mut models: Vec<CatalogModel> =
        Vec::with_capacity(mac_models.len() + wsl_models.len() + colab_models.len());
    models.extend(mac_models);
    models.extend(wsl_models);
    models.extend(colab_models);

    // Merge user-added custom models from ~/.config/mira/models.json
    let custom_entries = store.list_custom().unwrap_or_default();
    let mut index_by_key: HashMap<(String, String), usize> = HashMap::new();
    for (idx, m) in models.iter().enumerate() {
        index_by_key.insert((m.node.clone(), m.id.clone()), idx);
        index_by_key.insert((m.node.clone(), m.repo_or_url.clone()), idx);
    }

    let mut custom_count = 0usize;
    for entry in custom_entries {
        custom_count += 1;
        if let Some(&idx) = index_by_key
            .get(&(entry.node.clone(), entry.id.clone()))
            .or_else(|| index_by_key.get(&(entry.node.clone(), entry.repo_or_url.clone())))
        {
            let existing = &mut models[idx];
            existing.source = "custom".to_string();
            existing.name = entry.name;
            existing.modality = entry.modality;
            existing.deletable = true;
            existing.default_steps = entry.default_steps;
            existing.default_guidance = entry.default_guidance;
        } else {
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
            });
        }
    }

    let mut summary = CatalogSummary {
        custom_count,
        ..Default::default()
    };
    for m in &models {
        match m.node.as_str() {
            "mac_local" => summary.mac_count += 1,
            "wsl_cuda" => summary.wsl_count += 1,
            "colab" => summary.colab_count += 1,
            _ => {}
        }
    }

    CatalogResponse { models, summary }
}

/// Spawn a tracked background model download job on the local Mac (`~/.cache/mira/mac-mlx`),
/// prioritizing domestic ModelScope CDN with `hf-mirror.com` fallback.
pub fn spawn_mac_download_job(
    catalog: Arc<CatalogStore>,
    hf_endpoint: String,
    repo_or_url: String,
    jobs: Arc<JobRegistry>,
    ledger: Arc<Ledger>,
) -> Result<String> {
    let cache_root = catalog.mac_mlx_cache_dir().to_path_buf();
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
        catalog.invalidate_dir_size_cache_under(&cache_root);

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
    }

    #[tokio::test]
    async fn dir_size_cache_reuses_entries_when_mtime_unchanged_and_recomputes_on_changes() {
        let dir = std::env::temp_dir().join(format!("mira-dir-cache-test-{}", Uuid::new_v4()));
        let cache_root = dir.join("mac-mlx");
        let ms_repo = cache_root.join("modelscope/models/mlx-community/Cached-MS");
        let hf_repo = cache_root.join("hf/hub/models--mlx-community--Cached-HF");
        fs::create_dir_all(&ms_repo).unwrap();
        fs::create_dir_all(&hf_repo).unwrap();
        fs::write(ms_repo.join("shard-1.bin"), vec![1u8; 4096]).unwrap();
        fs::write(hf_repo.join("shard-1.bin"), vec![2u8; 8192]).unwrap();

        let store = CatalogStore::new(dir.join("models.json"), cache_root.clone());

        // 1. Cold scan walks both ModelScope and HuggingFace repo directories once.
        let first_scan = store.scan_mac_mlx_cache_cached();
        assert_eq!(first_scan.len(), 2);
        assert_eq!(store.dir_size_walk_count(), 2);
        assert_eq!(store.dir_size_bytes(&ms_repo, 4), 4096);
        assert_eq!(store.dir_size_bytes(&hf_repo, 5), 8192);
        assert_eq!(
            store.dir_size_walk_count(),
            2,
            "unchanged mtime must hit dir_size_cache without extra walks"
        );

        // 2. Repeated scan_mac_mlx_cache_cached executes zero recursive walks.
        let second_scan = store.scan_mac_mlx_cache_cached();
        assert_eq!(second_scan.len(), 2);
        assert_eq!(
            store.dir_size_walk_count(),
            2,
            "warm scan_mac_mlx_cache_cached must reuse cached sizes"
        );

        // 3. Repeated build_unified_catalog executes zero recursive walks when mtime is unchanged.
        let mut cfg = crate::config::MiraConfig::default();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();
        for n in cfg.nodes.values_mut() {
            n.enabled = false;
        }
        let live_cfg = Arc::new(std::sync::RwLock::new(cfg.clone()));
        let arbiter = Arbiter::new(cfg.llm.clone());
        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let telemetry = crate::telemetry::TelemetryHub::new(
            Arc::clone(&arbiter),
            Arc::clone(&ledger),
            false,
            false,
        );
        let jobs = JobRegistry::new();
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

        let cat1 = build_unified_catalog(&store, &arbiter, &wsl, &colab, false).await;
        let cat2 = build_unified_catalog(&store, &arbiter, &wsl, &colab, false).await;
        assert_eq!(cat1.models.len(), 2);
        assert_eq!(cat2.models.len(), 2);
        assert_eq!(
            store.dir_size_walk_count(),
            2,
            "warm build_unified_catalog calls must not perform recursive walks"
        );

        // 4. Adding a file updates directory mtime -> cache miss -> recomputes new byte total.
        std::thread::sleep(Duration::from_millis(25));
        fs::write(ms_repo.join("shard-2.bin"), vec![3u8; 2048]).unwrap();
        assert_eq!(store.dir_size_bytes(&ms_repo, 4), 4096 + 2048);
        assert_eq!(store.dir_size_walk_count(), 3);
        // Subsequent read is warm again.
        assert_eq!(store.dir_size_bytes(&ms_repo, 4), 4096 + 2048);
        assert_eq!(store.dir_size_walk_count(), 3);

        // 5. Replacing/modifying a file (atomic temp + rename updates dir mtime) -> recomputes.
        std::thread::sleep(Duration::from_millis(25));
        let tmp_file = ms_repo.join(".shard-2.tmp");
        fs::write(&tmp_file, vec![4u8; 10240]).unwrap();
        fs::rename(&tmp_file, ms_repo.join("shard-2.bin")).unwrap();
        assert_eq!(store.dir_size_bytes(&ms_repo, 4), 4096 + 10240);
        assert_eq!(store.dir_size_walk_count(), 4);

        // 6. Deleting a file updates directory mtime -> recomputes smaller size.
        std::thread::sleep(Duration::from_millis(25));
        fs::remove_file(ms_repo.join("shard-2.bin")).unwrap();
        assert_eq!(store.dir_size_bytes(&ms_repo, 4), 4096);
        assert_eq!(store.dir_size_walk_count(), 5);

        // 7. delete_mac_mlx_files invalidates deleted model's cache entry while keeping HF cached.
        assert!(
            store
                .delete_mac_mlx_files("mlx-community/Cached-MS")
                .unwrap()
        );
        assert_eq!(store.dir_size_cache_len(), 1);
        let after_del = store.scan_mac_mlx_cache_cached();
        assert_eq!(after_del.len(), 1);
        assert_eq!(after_del[0].id, "mlx-community/Cached-HF");
        assert_eq!(
            store.dir_size_walk_count(),
            5,
            "untouched HF model should remain cached after deleting MS model"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_size_cache_enforces_max_entries_cap() {
        let dir = std::env::temp_dir().join(format!("mira-dir-cap-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cache = DirSizeCache::with_capacity(3);
        for i in 0..5usize {
            let sub = dir.join(format!("model-{i}"));
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("weights.bin"), vec![0u8; 512]).unwrap();
            assert_eq!(cache.dir_size_bytes(&sub, 2), 512);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            cache.len(),
            3,
            "DirSizeCache must stay bounded by max_entries"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
