use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use uuid::Uuid;

use crate::arbiter::{Arbiter, ResidencyState};
use crate::config::{MiraConfig, NodeConfig, parse_duration_secs};
use crate::secrets::SecretsStore;
use crate::telemetry::{TelemetryHub, WslGpuTelemetry, sample_mac_memory};
use crate::wsl::{WslRunner, parse_nvidia_smi_csv};

pub const MAC_LOCAL_ID: &str = "mac_local";
pub const KIND_LOCAL_MAC: &str = "local_mac";
pub const KIND_REMOTE_SSH: &str = "remote_ssh";
pub const KIND_COLAB_GATE: &str = "colab_gate";
pub const KIND_OPENAI_PROVIDER: &str = "openai_provider";
pub const DEFAULT_COLAB_FALLBACK_TIMEOUT_SECS: u64 = 60;
pub const DEFAULT_COLAB_IDLE_TIMEOUT_MIN: u32 = 10;

pub fn default_colab_accelerator_order() -> Vec<String> {
    vec!["G4".to_string(), "H100".to_string(), "A100".to_string()]
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ImageCapabilities {
    pub max_reference_images: usize,
    pub supports_lora: bool,
    pub supports_negative_prompt: bool,
    pub supports_encoder: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct VideoCapabilities {
    pub max_reference_images: usize,
    pub supports_input_audio: bool,
    pub supports_lora: bool,
    pub supports_negative_prompt: bool,
    pub supports_encoder: bool,
    pub supports_custom_fps: bool,
    pub supports_custom_guidance: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct NodeMediaCapabilities {
    pub image: ImageCapabilities,
    pub video: VideoCapabilities,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_h3: Option<VideoCapabilities>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_h3_ref2v: Option<VideoCapabilities>,
}

pub fn image_capabilities_for_kind(kind: &str) -> ImageCapabilities {
    match kind {
        KIND_LOCAL_MAC => ImageCapabilities {
            max_reference_images: 0,
            supports_lora: false,
            supports_negative_prompt: false,
            supports_encoder: false,
        },
        KIND_COLAB_GATE => ImageCapabilities {
            max_reference_images: 1,
            supports_lora: false,
            supports_negative_prompt: false,
            supports_encoder: false,
        },
        _ => ImageCapabilities {
            max_reference_images: 9,
            supports_lora: true,
            supports_negative_prompt: true,
            supports_encoder: true,
        },
    }
}

pub fn video_capabilities_for_target(kind: &str, model: &str) -> VideoCapabilities {
    match kind {
        KIND_LOCAL_MAC => VideoCapabilities {
            max_reference_images: 0,
            supports_input_audio: false,
            supports_lora: false,
            supports_negative_prompt: false,
            supports_encoder: false,
            supports_custom_fps: false,
            supports_custom_guidance: false,
        },
        KIND_COLAB_GATE => VideoCapabilities {
            max_reference_images: 1,
            supports_input_audio: false,
            supports_lora: true,
            supports_negative_prompt: false,
            supports_encoder: false,
            supports_custom_fps: true,
            supports_custom_guidance: false,
        },
        KIND_REMOTE_SSH => {
            if crate::wsl::is_wsl_h3_model(model) {
                let ref2v = crate::wsl::is_ref2v_model(model);
                VideoCapabilities {
                    max_reference_images: if ref2v { 9 } else { 1 },
                    supports_input_audio: ref2v,
                    supports_lora: true,
                    supports_negative_prompt: false,
                    supports_encoder: true,
                    supports_custom_fps: true,
                    supports_custom_guidance: false,
                }
            } else {
                VideoCapabilities {
                    max_reference_images: 1,
                    supports_input_audio: false,
                    supports_lora: true,
                    supports_negative_prompt: true,
                    supports_encoder: false,
                    supports_custom_fps: true,
                    supports_custom_guidance: true,
                }
            }
        }
        _ => VideoCapabilities {
            max_reference_images: 0,
            supports_input_audio: false,
            supports_lora: false,
            supports_negative_prompt: false,
            supports_encoder: false,
            supports_custom_fps: false,
            supports_custom_guidance: false,
        },
    }
}

pub fn media_capabilities_for_kind(kind: &str) -> Option<NodeMediaCapabilities> {
    match kind {
        KIND_LOCAL_MAC => Some(NodeMediaCapabilities {
            image: image_capabilities_for_kind(KIND_LOCAL_MAC),
            video: video_capabilities_for_target(KIND_LOCAL_MAC, ""),
            video_h3: None,
            video_h3_ref2v: None,
        }),
        KIND_COLAB_GATE => Some(NodeMediaCapabilities {
            image: image_capabilities_for_kind(KIND_COLAB_GATE),
            video: video_capabilities_for_target(KIND_COLAB_GATE, "colab/minimax-h3-video"),
            video_h3: None,
            video_h3_ref2v: None,
        }),
        KIND_REMOTE_SSH => Some(NodeMediaCapabilities {
            image: image_capabilities_for_kind(KIND_REMOTE_SSH),
            video: video_capabilities_for_target(
                KIND_REMOTE_SSH,
                "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            ),
            video_h3: Some(video_capabilities_for_target(
                KIND_REMOTE_SSH,
                "wsl/minimax-h3-video",
            )),
            video_h3_ref2v: Some(video_capabilities_for_target(
                KIND_REMOTE_SSH,
                "wsl/minimax-h3-ref2v",
            )),
        }),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CloudProviderPreset {
    pub id: &'static str,
    pub default_slug: &'static str,
    pub label: &'static str,
    pub base_url: &'static str,
    pub requires_api_key: bool,
    pub suggested_models: &'static [&'static str],
}

pub const PRESET_OPENAI: &str = "openai";
pub const PRESET_DEEPSEEK: &str = "deepseek";
pub const PRESET_GEMINI: &str = "gemini";
pub const PRESET_OPENROUTER: &str = "openrouter";
pub const PRESET_CUSTOM: &str = "custom";

const CLOUD_PRESETS: &[CloudProviderPreset] = &[
    CloudProviderPreset {
        id: PRESET_OPENAI,
        default_slug: "openai",
        label: "OpenAI",
        base_url: "https://api.openai.com/v1",
        requires_api_key: true,
        suggested_models: &["gpt-4.1", "gpt-4.1-mini", "o4-mini", "gpt-4o"],
    },
    CloudProviderPreset {
        id: PRESET_DEEPSEEK,
        default_slug: "deepseek",
        label: "DeepSeek",
        base_url: "https://api.deepseek.com/v1",
        requires_api_key: true,
        suggested_models: &["deepseek-chat", "deepseek-reasoner"],
    },
    CloudProviderPreset {
        id: PRESET_GEMINI,
        default_slug: "gemini",
        label: "Google AI Studio",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        requires_api_key: true,
        suggested_models: &["gemini-2.5-pro", "gemini-2.5-flash"],
    },
    CloudProviderPreset {
        id: PRESET_OPENROUTER,
        default_slug: "openrouter",
        label: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        requires_api_key: true,
        suggested_models: &[
            "openai/gpt-4.1-mini",
            "deepseek/deepseek-r1",
            "google/gemini-2.5-pro",
        ],
    },
    CloudProviderPreset {
        id: PRESET_CUSTOM,
        default_slug: "custom_cloud",
        label: "Custom OpenAI Provider",
        base_url: "",
        requires_api_key: false,
        suggested_models: &[],
    },
];

pub fn cloud_provider_presets() -> &'static [CloudProviderPreset] {
    CLOUD_PRESETS
}

pub fn lookup_cloud_preset(raw: &str) -> Option<&'static CloudProviderPreset> {
    let key = raw.trim().to_ascii_lowercase();
    match key.as_str() {
        "openai" => CLOUD_PRESETS.iter().find(|p| p.id == PRESET_OPENAI),
        "deepseek" => CLOUD_PRESETS.iter().find(|p| p.id == PRESET_DEEPSEEK),
        "gemini" | "google" | "google_ai_studio" | "aistudio" => {
            CLOUD_PRESETS.iter().find(|p| p.id == PRESET_GEMINI)
        }
        "openrouter" => CLOUD_PRESETS.iter().find(|p| p.id == PRESET_OPENROUTER),
        "custom" => CLOUD_PRESETS.iter().find(|p| p.id == PRESET_CUSTOM),
        _ => None,
    }
}

pub fn infer_cloud_preset(node_id: &str, base_url: Option<&str>) -> &'static str {
    if let Some(url) = base_url {
        let low = url.trim().trim_end_matches('/').to_ascii_lowercase();
        if low.starts_with("https://api.openai.com") {
            return PRESET_OPENAI;
        }
        if low.starts_with("https://api.deepseek.com") {
            return PRESET_DEEPSEEK;
        }
        if low.contains("generativelanguage.googleapis.com") {
            return PRESET_GEMINI;
        }
        if low.contains("openrouter.ai") {
            return PRESET_OPENROUTER;
        }
    }
    match lookup_cloud_preset(node_id) {
        Some(p) if p.id != PRESET_CUSTOM && base_url.is_none() => p.id,
        _ => PRESET_CUSTOM,
    }
}

/// Resolve an OpenAI-compatible sub-endpoint (`"models"`, `"chat/completions"`, etc.)
/// against a validated `base_url`:
/// - When `base_url` already carries a non-root path (`/v1`, `/api/v1`, `/v1beta/openai`, etc.),
///   appends `/<suffix>` directly (`https://generativelanguage.googleapis.com/v1beta/openai/models`).
/// - When `base_url` is a bare host (`https://api.openai.com` or `http://127.0.0.1:9000`),
///   appends `/v1/<suffix>`.
pub fn resolve_openai_endpoint_url(base_url: &str, suffix: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let clean_suffix = suffix.trim_start_matches('/');
    let clean_suffix = clean_suffix.strip_prefix("v1/").unwrap_or(clean_suffix);
    let has_path = reqwest::Url::parse(trimmed)
        .ok()
        .is_some_and(|u| !u.path().trim_matches('/').is_empty());
    if has_path {
        format!("{trimmed}/{clean_suffix}")
    } else {
        format!("{trimmed}/v1/{clean_suffix}")
    }
}

pub fn is_loopback_base_url(base_url: &str) -> bool {
    reqwest::Url::parse(base_url.trim())
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
        .is_some_and(|h| matches!(h.as_str(), "127.0.0.1" | "localhost" | "[::1]" | "::1"))
}

pub fn shared_openai_provider_client(base_url: &str) -> &'static reqwest::Client {
    static EXTERNAL_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    static LOOPBACK_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if is_loopback_base_url(base_url) {
        LOOPBACK_CLIENT.get_or_init(|| {
            reqwest::Client::builder()
                .no_proxy()
                .tcp_nodelay(true)
                .connect_timeout(Duration::from_secs(10))
                .user_agent(concat!("mira/", env!("CARGO_PKG_VERSION")))
                .build()
                .expect("failed to build loopback OpenAI provider HTTP client")
        })
    } else {
        EXTERNAL_CLIENT.get_or_init(|| {
            reqwest::Client::builder()
                .tcp_nodelay(true)
                .connect_timeout(Duration::from_secs(15))
                .user_agent(concat!("mira/", env!("CARGO_PKG_VERSION")))
                .build()
                .expect("failed to build external OpenAI provider HTTP client")
        })
    }
}

fn normalize_upstream_model_id(
    provider_id: Option<&str>,
    base_url: Option<&str>,
    raw: &str,
) -> Option<String> {
    let mut s = raw.trim();
    if s.is_empty() || s.len() > 200 || s.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return None;
    }
    // Strip Google AI Studio's leading `models/` prefix so `gemini/<id>` maps cleanly to `gemini-2.5-pro`.
    if base_url.is_some_and(|u| {
        u.to_ascii_lowercase()
            .contains("generativelanguage.googleapis.com")
    }) && let Some(stripped) = s.strip_prefix("models/")
    {
        s = stripped.trim();
    }
    if let Some(pid) = provider_id {
        let prefix = format!("{}/", pid.trim());
        if s.len() > prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(&prefix) {
            s = s[prefix.len()..].trim();
        }
    }
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

pub fn normalize_provider_model_list(
    provider_id: &str,
    base_url: Option<&str>,
    raw: Vec<String>,
) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for entry in raw {
        for part in entry.split([',', '\n', '\r']) {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let norm = normalize_upstream_model_id(Some(provider_id), base_url, trimmed)
                .ok_or_else(|| anyhow!("invalid model id '{trimmed}'"))?;
            if !out.contains(&norm) {
                out.push(norm);
            }
        }
    }
    Ok(out)
}

/// Fetch upstream `/models` from an OpenAI-compatible provider using optional Bearer auth.
pub async fn fetch_openai_provider_models(
    base_url: &str,
    api_key: Option<&str>,
    http: Option<&reqwest::Client>,
    timeout: Duration,
) -> Result<Vec<String>> {
    let base = validate_base_url(base_url)?;
    let models_url = resolve_openai_endpoint_url(&base, "models");
    let client = http.unwrap_or_else(|| shared_openai_provider_client(&base));
    let mut req = client.get(&models_url).timeout(timeout);
    if let Some(secret) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(secret);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to connect to {models_url}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(anyhow!("upstream {models_url} returned HTTP {status}"));
    }
    let body: serde_json::Value = resp
        .json()
        .await
        .with_context(|| format!("invalid JSON from {models_url}"))?;
    let arr = body
        .get("data")
        .and_then(|v| v.as_array())
        .or_else(|| body.as_array())
        .ok_or_else(|| anyhow!("expected 'data' array from {models_url}"))?;
    let mut models = Vec::with_capacity(arr.len());
    for item in arr {
        let raw_id = item
            .get("id")
            .and_then(|v| v.as_str())
            .or_else(|| item.as_str());
        if let Some(id_str) = raw_id
            && let Some(clean) = normalize_upstream_model_id(None, Some(&base), id_str)
            && !models.contains(&clean)
        {
            models.push(clean);
        }
    }
    Ok(models)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CloudProviderMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discovered_models: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub manual_models: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

impl CloudProviderMeta {
    pub fn effective_models(&self) -> &[String] {
        if !self.manual_models.is_empty() {
            &self.manual_models
        } else {
            &self.discovered_models
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
struct CloudModelsFileV1 {
    #[serde(default = "default_cloud_models_version")]
    version: u32,
    #[serde(default)]
    providers: HashMap<String, CloudProviderMeta>,
}

fn default_cloud_models_version() -> u32 {
    1
}

/// In-memory cache + `<config_dir>/cloud_models.json` persistence for cloud provider
/// discovered models and optional manual allowlists (keeps `mira.toml` clean and hot paths 0-I/O).
#[derive(Clone)]
pub struct CloudProviderStore {
    path: PathBuf,
    cache: Arc<RwLock<HashMap<String, CloudProviderMeta>>>,
    write_lock: Arc<Mutex<()>>,
}

impl CloudProviderStore {
    pub fn path_for_config(config_path: &Path) -> PathBuf {
        config_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.join("cloud_models.json"))
            .unwrap_or_else(|| {
                let home = std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("."));
                home.join(".config").join("mira").join("cloud_models.json")
            })
    }

    pub fn load_for_config(config_path: &Path) -> Result<Arc<Self>> {
        Self::load(Self::path_for_config(config_path))
    }

    pub fn load_or_empty_for_config(config_path: &Path) -> Arc<Self> {
        let path = Self::path_for_config(config_path);
        match Self::load(path.clone()) {
            Ok(store) => store,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to load cloud_models.json; starting with empty cloud catalog"
                );
                Arc::new(Self {
                    path,
                    cache: Arc::new(RwLock::new(HashMap::new())),
                    write_lock: Arc::new(Mutex::new(())),
                })
            }
        }
    }

    pub fn load(path: PathBuf) -> Result<Arc<Self>> {
        let mut map = HashMap::new();
        if path.exists() {
            let raw = fs::read_to_string(&path).with_context(|| {
                format!("failed to read cloud_models.json at {}", path.display())
            })?;
            if !raw.trim().is_empty() {
                let parsed: CloudModelsFileV1 = serde_json::from_str(&raw).with_context(|| {
                    format!("failed to parse cloud_models.json at {}", path.display())
                })?;
                for (k, meta) in parsed.providers {
                    let id = k.trim().to_ascii_lowercase();
                    if !id.is_empty() {
                        map.insert(id, meta);
                    }
                }
            }
        }
        Ok(Arc::new(Self {
            path,
            cache: Arc::new(RwLock::new(map)),
            write_lock: Arc::new(Mutex::new(())),
        }))
    }

    #[inline]
    pub fn get(&self, provider_id: &str) -> Option<CloudProviderMeta> {
        let key = provider_id.trim().to_ascii_lowercase();
        self.cache.read().get(&key).cloned()
    }

    #[inline]
    pub fn effective_models(&self, provider_id: &str) -> Vec<String> {
        let key = provider_id.trim().to_ascii_lowercase();
        self.cache
            .read()
            .get(&key)
            .map(|m| m.effective_models().to_vec())
            .unwrap_or_default()
    }

    pub fn upsert(
        &self,
        provider_id: &str,
        preset: Option<String>,
        discovered_models: Option<Vec<String>>,
        manual_models: Option<Vec<String>>,
    ) -> Result<CloudProviderMeta> {
        let key = validate_node_id(provider_id)?;
        let _guard = self.write_lock.lock();
        let mut next = self.cache.read().clone();
        let existing = next.get(&key).cloned().unwrap_or_default();
        let merged = CloudProviderMeta {
            preset: preset.or(existing.preset),
            discovered_models: discovered_models.unwrap_or(existing.discovered_models),
            manual_models: manual_models.unwrap_or(existing.manual_models),
            updated_at: Some(Utc::now().to_rfc3339()),
        };
        next.insert(key, merged.clone());
        Self::write_atomic(&self.path, &next)?;
        *self.cache.write() = next;
        Ok(merged)
    }

    pub fn update_discovered(&self, provider_id: &str, discovered: Vec<String>) -> Result<()> {
        let _ = self.upsert(provider_id, None, Some(discovered), None)?;
        Ok(())
    }

    pub fn remove(&self, provider_id: &str) -> Result<bool> {
        let key = provider_id.trim().to_ascii_lowercase();
        if key.is_empty() {
            return Ok(false);
        }
        let _guard = self.write_lock.lock();
        let mut next = self.cache.read().clone();
        let removed = next.remove(&key).is_some();
        if removed && (self.path.exists() || !next.is_empty()) {
            Self::write_atomic(&self.path, &next)?;
        }
        *self.cache.write() = next;
        Ok(removed)
    }

    fn write_atomic(path: &Path, providers: &HashMap<String, CloudProviderMeta>) -> Result<()> {
        let payload = CloudModelsFileV1 {
            version: 1,
            providers: providers.clone(),
        };
        let mut serialized =
            serde_json::to_vec_pretty(&payload).context("failed to encode cloud_models.json")?;
        serialized.push(b'\n');

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create cloud_models dir {}", parent.display())
            })?;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("cloud_models.json");
        let tmp_name = format!(
            ".{file_name}.tmp.{}.{}",
            std::process::id(),
            &Uuid::new_v4().to_string()[..8]
        );
        let tmp_path = path.with_file_name(tmp_name);

        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp_path).with_context(|| {
            format!(
                "failed to create temp cloud_models file {}",
                tmp_path.display()
            )
        })?;

        let res = (|| -> Result<()> {
            file.write_all(&serialized)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp_path, path)?;
            Ok(())
        })();
        if res.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        res
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct NodeView {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub enabled: bool,
    pub ssh_host: Option<String>,
    pub base_url: Option<String>,
    pub idle_ttl: Option<u64>,
    pub model_cache_dir: Option<String>,
    pub model_cache_max_gb: Option<u64>,
    pub default_image_model: Option<String>,
    pub default_video_model: Option<String>,
    pub hf_endpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_node: Option<String>,
    pub accelerator_order: Option<Vec<String>>,
    pub fallback_timeout_secs: Option<u64>,
    pub idle_timeout_min: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    #[serde(default)]
    pub has_api_key: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub masked_api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovered_models_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposed_models: Option<Vec<String>>,
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_capabilities: Option<NodeMediaCapabilities>,
    pub status: String,
    pub detail: Option<String>,
    pub builtin: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct NodeUpsertRequest {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub ssh_host: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub clear_api_key: bool,
    #[serde(default, deserialize_with = "deserialize_opt_model_vec_flexible")]
    pub models: Option<Vec<String>>,
    #[serde(default, deserialize_with = "deserialize_opt_model_vec_flexible")]
    pub discovered_models: Option<Vec<String>>,
    #[serde(default, deserialize_with = "deserialize_opt_duration_string")]
    pub idle_ttl: Option<String>,
    #[serde(default)]
    pub model_cache_dir: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_u64_flexible")]
    pub model_cache_max_gb: Option<u64>,
    #[serde(default)]
    pub default_image_model: Option<String>,
    #[serde(default)]
    pub default_video_model: Option<String>,
    #[serde(default)]
    pub hf_endpoint: Option<String>,
    #[serde(default)]
    pub fallback_node: Option<String>,
    #[serde(default)]
    pub uv_bin: Option<String>,
    #[serde(default)]
    pub nvidia_smi_bin: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_string_vec_flexible")]
    pub accelerator_order: Option<Vec<String>>,
    #[serde(default, deserialize_with = "deserialize_opt_u64_flexible")]
    pub fallback_timeout_secs: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_opt_u32_flexible")]
    pub idle_timeout_min: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct NodeProbeRequest {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub ssh_host: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub uv_bin: Option<String>,
    #[serde(default)]
    pub nvidia_smi_bin: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NodeProbeResult {
    pub ok: bool,
    pub reachable: bool,
    pub summary: String,
    pub latency_ms: u64,
    pub details: serde_json::Value,
}

fn default_true() -> bool {
    true
}

fn deserialize_opt_duration_string<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val: Option<serde_json::Value> = Option::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(s.trim().to_string())),
        Some(serde_json::Value::Number(n)) => {
            if let Some(secs) = n.as_u64() {
                Ok(Some(format!("{secs}s")))
            } else if let Some(f) = n.as_f64()
                && f >= 0.0
            {
                Ok(Some(format!("{}s", f.round() as u64)))
            } else {
                Err(serde::de::Error::custom(
                    "idle_ttl must be a non-negative duration",
                ))
            }
        }
        Some(_) => Err(serde::de::Error::custom(
            "idle_ttl must be a string or number",
        )),
    }
}

pub(crate) fn deserialize_opt_u64_flexible<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val: Option<serde_json::Value> = Option::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                Ok(Some(u))
            } else if let Some(f) = n.as_f64()
                && f >= 0.0
            {
                Ok(Some(f.round() as u64))
            } else {
                Err(serde::de::Error::custom("expected non-negative number"))
            }
        }
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else if let Ok(u) = trimmed.parse::<u64>() {
                Ok(Some(u))
            } else if let Ok(f) = trimmed.parse::<f64>()
                && f >= 0.0
            {
                Ok(Some(f.round() as u64))
            } else {
                Err(serde::de::Error::custom("invalid numeric string"))
            }
        }
        Some(_) => Err(serde::de::Error::custom(
            "expected number or numeric string",
        )),
    }
}

pub(crate) fn deserialize_opt_u32_flexible<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match deserialize_opt_u64_flexible(deserializer)? {
        None => Ok(None),
        Some(v) => u32::try_from(v)
            .map(Some)
            .map_err(|_| serde::de::Error::custom("number out of u32 range")),
    }
}

pub(crate) fn deserialize_opt_string_vec_flexible<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val: Option<serde_json::Value> = Option::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => {
            let parts: Vec<String> = s
                .split(',')
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty())
                .collect();
            Ok(Some(parts))
        }
        Some(serde_json::Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(serde::de::Error::custom(
                        "accelerator_order array elements must be strings",
                    ));
                };
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
            }
            Ok(Some(out))
        }
        Some(_) => Err(serde::de::Error::custom(
            "expected string array or comma-separated string",
        )),
    }
}

pub(crate) fn deserialize_opt_model_vec_flexible<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val: Option<serde_json::Value> = Option::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => {
            let parts: Vec<String> = s
                .split([',', '\n', '\r'])
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty())
                .collect();
            Ok(Some(parts))
        }
        Some(serde_json::Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(serde::de::Error::custom(
                        "models array elements must be strings",
                    ));
                };
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
            }
            Ok(Some(out))
        }
        Some(_) => Err(serde::de::Error::custom(
            "expected string array or comma/newline-separated string",
        )),
    }
}

pub fn normalize_accelerator_order(raw: Option<Vec<String>>) -> Result<Option<Vec<String>>> {
    let Some(items) = raw else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for item in items {
        for part in item.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.len() > 32
                || !trimmed
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(anyhow!(
                    "invalid accelerator name '{trimmed}'; use letters, digits, '-' or '_'"
                ));
            }
            let normalized = if trimmed.eq_ignore_ascii_case("none") {
                "none".to_string()
            } else {
                trimmed.to_ascii_uppercase()
            };
            if !out.contains(&normalized) {
                out.push(normalized);
            }
        }
    }
    if out.is_empty() {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

fn parse_opt_ttl_secs(raw: Option<&str>) -> Option<u64> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| parse_duration_secs(s, 180))
}

fn clean_opt(raw: Option<String>) -> Option<String> {
    raw.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Merge an optional string field on node upsert:
/// - `None` (omitted) preserves `existing`
/// - `Some("")` (whitespace/empty) explicitly clears the field to `None`
/// - `Some(non_empty)` updates to the trimmed value
fn merge_opt_string(req_val: Option<String>, existing_val: Option<&String>) -> Option<String> {
    match req_val {
        None => existing_val.cloned(),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
    }
}

/// Normalize legacy and canonical node kinds into the 4 first-class kinds:
/// `local_mac`, `remote_ssh`, `colab_gate`, or `openai_provider`.
pub fn canonical_node_kind(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "local_mac" | "local-mac" | "mac_local" | "mac-local" | "apple_silicon" => {
            Some(KIND_LOCAL_MAC)
        }
        "remote_ssh" | "remote-ssh" | "ssh-ephemeral-cuda" | "ssh_ephemeral_cuda" | "ssh-cuda"
        | "wsl_cuda" | "wsl-cuda" => Some(KIND_REMOTE_SSH),
        "colab_gate" | "colab-gate" | "colab" => Some(KIND_COLAB_GATE),
        "openai_provider" | "openai-provider" | "openai" | "openai_compatible"
        | "openai-compatible" | "provider" | "external" => Some(KIND_OPENAI_PROVIDER),
        _ => None,
    }
}

pub fn validate_node_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err(anyhow!(
            "node id must be 1..=64 ASCII characters ([a-z0-9_-])"
        ));
    }
    if trimmed == "probe" {
        return Err(anyhow!("node id 'probe' is reserved"));
    }
    let mut chars = trimmed.chars();
    let first = chars.next().unwrap_or('_');
    if !first.is_ascii_alphanumeric()
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(anyhow!(
            "node id '{trimmed}' must start with [a-z0-9] and contain only [a-z0-9_-]"
        ));
    }
    Ok(trimmed)
}

pub fn slugify_node_id(label: &str, canonical_kind: &str) -> String {
    let mut slug = String::new();
    let mut prev_sep = false;
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let trimmed = slug.trim_matches(|c| c == '_' || c == '-').to_string();
    if !trimmed.is_empty() && trimmed != "probe" && trimmed != MAC_LOCAL_ID {
        return trimmed;
    }
    let prefix = match canonical_kind {
        KIND_REMOTE_SSH => "ssh",
        KIND_COLAB_GATE => "colab",
        KIND_OPENAI_PROVIDER => "provider",
        _ => "node",
    };
    format!("{prefix}_{}", &Uuid::new_v4().to_string()[..6])
}

/// Strictly validate an SSH host / alias before passing it to `ssh`.
/// Rejects leading `-` (SSH option injection) and any whitespace or shell metacharacters.
pub fn validate_ssh_host(raw: &str) -> Result<String> {
    let host = raw.trim();
    if host.is_empty() || host.len() > 255 {
        return Err(anyhow!("ssh_host must be non-empty (<= 255 chars)"));
    }
    if host.starts_with('-') {
        return Err(anyhow!("ssh_host must not start with '-'"));
    }
    let valid = host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '@' | ':' | '[' | ']'));
    if !valid {
        return Err(anyhow!(
            "ssh_host contains forbidden characters; allowed: [A-Za-z0-9._-@:[]]"
        ));
    }
    Ok(host.to_string())
}

/// Strictly validate a remote POSIX binary name or directory path before passing over SSH.
/// Rejects whitespace, leading `-`, `..` traversal, and any shell metacharacters.
pub fn validate_remote_path_or_bin(field: &str, raw: &str) -> Result<String> {
    let val = raw.trim();
    if val.is_empty() || val.len() > 512 {
        return Err(anyhow!("{field} must be non-empty (<= 512 chars)"));
    }
    if val.starts_with('-') {
        return Err(anyhow!("{field} must not start with '-'"));
    }
    if val.contains("..") {
        return Err(anyhow!("{field} must not contain '..'"));
    }
    let valid = val.chars().all(|c| {
        c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | '~' | ':' | '@' | '+')
    });
    if !valid {
        return Err(anyhow!(
            "{field} contains forbidden characters; allowed: [A-Za-z0-9/._~:@+-]"
        ));
    }
    Ok(val.to_string())
}

/// Strictly validate an HTTP(S) gateway base URL (rejects non-HTTP schemes and cloud metadata endpoints).
pub fn validate_base_url(raw: &str) -> Result<String> {
    let url = raw.trim().trim_end_matches('/');
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(|| anyhow!("base_url must start with http:// or https://"))?;
    if rest.is_empty() || rest.starts_with('/') {
        return Err(anyhow!("base_url must include a valid host"));
    }
    if url
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '"' | '\'' | '<' | '>'))
    {
        return Err(anyhow!("base_url contains forbidden characters"));
    }
    let parsed = reqwest::Url::parse(url).map_err(|e| anyhow!("invalid base_url: {e}"))?;
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow!("base_url must include a valid host"))?
        .to_ascii_lowercase();
    if host == "169.254.169.254"
        || host == "metadata.google.internal"
        || host == "[fd00:ec2::254]"
        || host.starts_with("169.254.")
    {
        return Err(anyhow!(
            "base_url must not target link-local or cloud metadata endpoints"
        ));
    }
    Ok(url.to_string())
}

pub fn remote_ssh_node_by_id(cfg: &MiraConfig, node_id: &str) -> Option<(String, NodeConfig)> {
    let trimmed = node_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(n) = cfg.nodes.get(trimmed)
        && n.enabled
        && canonical_node_kind(&n.kind) == Some(KIND_REMOTE_SSH)
    {
        return Some((trimmed.to_string(), n.clone()));
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some((id, n)) = cfg.nodes.iter().find(|(id, n)| {
        id.eq_ignore_ascii_case(&lower)
            && n.enabled
            && canonical_node_kind(&n.kind) == Some(KIND_REMOTE_SSH)
    }) {
        return Some((id.clone(), n.clone()));
    }
    if matches!(lower.as_str(), "wsl" | "wsl_cuda" | "remote_ssh") {
        return active_remote_ssh_node(cfg);
    }
    None
}

pub fn enabled_remote_ssh_nodes(cfg: &MiraConfig) -> Vec<(String, NodeConfig)> {
    cfg.nodes
        .iter()
        .filter(|(_, n)| n.enabled && canonical_node_kind(&n.kind) == Some(KIND_REMOTE_SSH))
        .map(|(id, n)| (id.clone(), n.clone()))
        .collect()
}

pub fn active_remote_ssh_node(cfg: &MiraConfig) -> Option<(String, NodeConfig)> {
    if let Some(n) = cfg.nodes.get("wsl_cuda")
        && n.enabled
        && canonical_node_kind(&n.kind) == Some(KIND_REMOTE_SSH)
    {
        return Some(("wsl_cuda".to_string(), n.clone()));
    }
    cfg.nodes
        .iter()
        .find(|(_, n)| n.enabled && canonical_node_kind(&n.kind) == Some(KIND_REMOTE_SSH))
        .map(|(id, n)| (id.clone(), n.clone()))
}

pub fn colab_gate_node_by_id(cfg: &MiraConfig, node_id: &str) -> Option<(String, NodeConfig)> {
    let trimmed = node_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(n) = cfg.nodes.get(trimmed)
        && n.enabled
        && canonical_node_kind(&n.kind) == Some(KIND_COLAB_GATE)
    {
        return Some((trimmed.to_string(), n.clone()));
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some((id, n)) = cfg.nodes.iter().find(|(id, n)| {
        id.eq_ignore_ascii_case(&lower)
            && n.enabled
            && canonical_node_kind(&n.kind) == Some(KIND_COLAB_GATE)
    }) {
        return Some((id.clone(), n.clone()));
    }
    if matches!(lower.as_str(), "colab" | "colab_gate" | "colab-gate") {
        return active_colab_gate_node(cfg);
    }
    None
}

pub fn active_colab_gate_node(cfg: &MiraConfig) -> Option<(String, NodeConfig)> {
    if let Some(n) = cfg.nodes.get("colab")
        && n.enabled
        && canonical_node_kind(&n.kind) == Some(KIND_COLAB_GATE)
    {
        return Some(("colab".to_string(), n.clone()));
    }
    cfg.nodes
        .iter()
        .find(|(_, n)| n.enabled && canonical_node_kind(&n.kind) == Some(KIND_COLAB_GATE))
        .map(|(id, n)| (id.clone(), n.clone()))
}

pub fn has_enabled_remote_ssh(cfg: &MiraConfig) -> bool {
    active_remote_ssh_node(cfg).is_some()
}

pub fn has_enabled_colab_gate(cfg: &MiraConfig) -> bool {
    active_colab_gate_node(cfg).is_some()
}

pub fn enabled_openai_provider_nodes(cfg: &MiraConfig) -> Vec<(String, NodeConfig)> {
    cfg.nodes
        .iter()
        .filter(|(_, n)| n.enabled && canonical_node_kind(&n.kind) == Some(KIND_OPENAI_PROVIDER))
        .map(|(id, n)| (id.clone(), n.clone()))
        .collect()
}

pub fn openai_provider_node_by_id(cfg: &MiraConfig, node_id: &str) -> Option<(String, NodeConfig)> {
    let trimmed = node_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(n) = cfg.nodes.get(trimmed)
        && n.enabled
        && canonical_node_kind(&n.kind) == Some(KIND_OPENAI_PROVIDER)
    {
        return Some((trimmed.to_string(), n.clone()));
    }
    cfg.nodes
        .iter()
        .find(|(id, n)| {
            id.eq_ignore_ascii_case(trimmed)
                && n.enabled
                && canonical_node_kind(&n.kind) == Some(KIND_OPENAI_PROVIDER)
        })
        .map(|(id, n)| (id.clone(), n.clone()))
}

fn default_label_for(id: &str, kind: &str) -> String {
    match kind {
        KIND_LOCAL_MAC => "Apple Silicon (Local Mac)".to_string(),
        KIND_REMOTE_SSH if id == "wsl_cuda" => "WSL CUDA GPU".to_string(),
        KIND_REMOTE_SSH => format!("Remote SSH ({id})"),
        KIND_COLAB_GATE if id == "colab" => "Elastic Colab Gate".to_string(),
        KIND_COLAB_GATE => format!("Colab Gate ({id})"),
        KIND_OPENAI_PROVIDER => format!("OpenAI Provider ({id})"),
        _ => id.to_string(),
    }
}

fn capabilities_for(kind: &str, cfg: &MiraConfig) -> Vec<String> {
    match kind {
        KIND_LOCAL_MAC => {
            let mut caps = vec![
                "llm".to_string(),
                "vlm".to_string(),
                "mlx_image".to_string(),
                "mlx_music".to_string(),
            ];
            if cfg.voice.tts.enabled {
                caps.push("tts".to_string());
            }
            if cfg.voice.asr.enabled {
                caps.push("asr".to_string());
            }
            caps
        }
        KIND_REMOTE_SSH => vec![
            "cuda_image".to_string(),
            "cuda_video".to_string(),
            "pep723_workflow".to_string(),
        ],
        KIND_COLAB_GATE => vec![
            "colab_image".to_string(),
            "colab_video".to_string(),
            "colab_vlm".to_string(),
            "sulphur3".to_string(),
        ],
        KIND_OPENAI_PROVIDER => vec!["openai_compatible".to_string(), "chat".to_string()],
        _ => Vec::new(),
    }
}

pub fn normalize_upsert(
    path_id: Option<&str>,
    req: NodeUpsertRequest,
    existing: Option<&NodeConfig>,
) -> Result<(String, NodeConfig)> {
    let resolved_preset = match req.preset.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => Some(lookup_cloud_preset(p).ok_or_else(|| {
            anyhow!(
                "unknown cloud provider preset '{p}'; expected openai, deepseek, gemini, openrouter, or custom"
            )
        })?),
        None => None,
    };

    let raw_kind = if req.kind.trim().is_empty() && resolved_preset.is_some() {
        KIND_OPENAI_PROVIDER
    } else {
        req.kind.as_str()
    };

    let canonical_kind = canonical_node_kind(raw_kind).ok_or_else(|| {
        anyhow!(
            "unsupported node kind '{}'; expected local_mac, remote_ssh, colab_gate, or openai_provider",
            req.kind
        )
    })?;

    if resolved_preset.is_some() && canonical_kind != KIND_OPENAI_PROVIDER {
        return Err(anyhow!(
            "cloud provider preset is only valid with kind 'openai_provider'"
        ));
    }

    let id = if let Some(pid) = path_id {
        validate_node_id(pid)?
    } else if let Some(req_id) = clean_opt(req.id) {
        validate_node_id(&req_id)?
    } else if let Some(preset) = resolved_preset
        && preset.id != PRESET_CUSTOM
    {
        validate_node_id(preset.default_slug)?
    } else {
        let lbl = req
            .label
            .as_deref()
            .or_else(|| resolved_preset.map(|p| p.label))
            .unwrap_or("");
        slugify_node_id(lbl, canonical_kind)
    };

    if id == MAC_LOCAL_ID && canonical_kind != KIND_LOCAL_MAC {
        return Err(anyhow!(
            "built-in node 'mac_local' must keep kind 'local_mac'"
        ));
    }

    let ssh_host = match canonical_kind {
        KIND_REMOTE_SSH => {
            let raw = merge_opt_string(req.ssh_host, existing.and_then(|e| e.ssh_host.as_ref()))
                .ok_or_else(|| anyhow!("remote_ssh node requires ssh_host"))?;
            Some(validate_ssh_host(&raw)?)
        }
        _ => merge_opt_string(req.ssh_host, existing.and_then(|e| e.ssh_host.as_ref())),
    };

    let base_url = match canonical_kind {
        KIND_COLAB_GATE => {
            let raw = merge_opt_string(req.base_url, existing.and_then(|e| e.base_url.as_ref()))
                .unwrap_or_else(|| "http://127.0.0.1:18788".to_string());
            Some(validate_base_url(&raw)?)
        }
        KIND_OPENAI_PROVIDER => {
            let raw = merge_opt_string(req.base_url, existing.and_then(|e| e.base_url.as_ref()))
                .or_else(|| {
                    resolved_preset
                        .map(|p| p.base_url.trim())
                        .filter(|u| !u.is_empty())
                        .map(ToString::to_string)
                })
                .ok_or_else(|| anyhow!("openai_provider node requires base_url"))?;
            Some(validate_base_url(&raw)?)
        }
        _ => match merge_opt_string(req.base_url, existing.and_then(|e| e.base_url.as_ref())) {
            Some(u) => Some(validate_base_url(&u)?),
            None => None,
        },
    };

    let accelerator_order = match req.accelerator_order {
        None => existing.and_then(|e| e.accelerator_order.clone()),
        Some(items) => normalize_accelerator_order(Some(items))?,
    };

    if let Some(secs) = req.fallback_timeout_secs
        && (secs == 0 || secs > 3600)
    {
        return Err(anyhow!("fallback_timeout_secs must be between 1 and 3600"));
    }
    if let Some(mins) = req.idle_timeout_min
        && mins > 1440
    {
        return Err(anyhow!("idle_timeout_min must be between 0 and 1440"));
    }

    let model_cache_dir = match req.model_cache_dir {
        None => existing
            .and_then(|e| e.model_cache_dir.clone())
            .or_else(|| {
                if canonical_kind == KIND_REMOTE_SSH && existing.is_none() {
                    Some("~/.cache/mira/models".to_string())
                } else {
                    None
                }
            }),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(validate_remote_path_or_bin("model_cache_dir", trimmed)?)
            }
        }
    };
    let uv_bin = match merge_opt_string(req.uv_bin, existing.and_then(|e| e.uv_bin.as_ref())) {
        Some(raw) => Some(validate_remote_path_or_bin("uv_bin", &raw)?),
        None => None,
    };
    let nvidia_smi_bin = match merge_opt_string(
        req.nvidia_smi_bin,
        existing.and_then(|e| e.nvidia_smi_bin.as_ref()),
    ) {
        Some(raw) => Some(validate_remote_path_or_bin("nvidia_smi_bin", &raw)?),
        None => None,
    };
    let hf_endpoint = match merge_opt_string(
        req.hf_endpoint,
        existing.and_then(|e| e.hf_endpoint.as_ref()),
    ) {
        Some(raw) => Some(validate_base_url(&raw)?),
        None => None,
    };
    let idle_ttl = match req.idle_ttl {
        None => existing.and_then(|e| e.idle_ttl.clone()).or_else(|| {
            if canonical_kind == KIND_REMOTE_SSH && existing.is_none() {
                Some("3m".to_string())
            } else {
                None
            }
        }),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
    };

    let merged_label = merge_opt_string(req.label, existing.and_then(|e| e.label.as_ref()))
        .or_else(|| {
            resolved_preset
                .filter(|p| p.id != PRESET_CUSTOM)
                .map(|p| p.label.to_string())
        });

    let node = NodeConfig {
        enabled: if id == MAC_LOCAL_ID {
            true
        } else {
            req.enabled
        },
        kind: canonical_kind.to_string(),
        label: merged_label,
        ssh_host,
        base_url,
        model_cache_dir,
        model_cache_max_gb: req
            .model_cache_max_gb
            .or_else(|| existing.and_then(|e| e.model_cache_max_gb))
            .or(if canonical_kind == KIND_REMOTE_SSH && existing.is_none() {
                Some(80)
            } else {
                None
            }),
        idle_ttl,
        hf_endpoint,
        fallback_node: merge_opt_string(
            req.fallback_node,
            existing.and_then(|e| e.fallback_node.as_ref()),
        ),
        uv_bin,
        nvidia_smi_bin,
        default_image_model: merge_opt_string(
            req.default_image_model,
            existing.and_then(|e| e.default_image_model.as_ref()),
        ),
        default_video_model: merge_opt_string(
            req.default_video_model,
            existing.and_then(|e| e.default_video_model.as_ref()),
        ),
        accelerator_order,
        fallback_timeout_secs: req
            .fallback_timeout_secs
            .or_else(|| existing.and_then(|e| e.fallback_timeout_secs))
            .or(if canonical_kind == KIND_COLAB_GATE && existing.is_none() {
                Some(DEFAULT_COLAB_FALLBACK_TIMEOUT_SECS)
            } else {
                None
            }),
        idle_timeout_min: req
            .idle_timeout_min
            .or_else(|| existing.and_then(|e| e.idle_timeout_min))
            .or(if canonical_kind == KIND_COLAB_GATE && existing.is_none() {
                Some(DEFAULT_COLAB_IDLE_TIMEOUT_MIN)
            } else {
                None
            }),
    };

    Ok((id, node))
}

pub fn build_node_views(
    cfg: &MiraConfig,
    arbiter: &Arbiter,
    telemetry: &TelemetryHub,
) -> Vec<NodeView> {
    build_node_views_with_cloud(cfg, arbiter, telemetry, None, None)
}

pub fn build_node_views_with_cloud(
    cfg: &MiraConfig,
    arbiter: &Arbiter,
    telemetry: &TelemetryHub,
    secrets: Option<&SecretsStore>,
    cloud_store: Option<&CloudProviderStore>,
) -> Vec<NodeView> {
    let latest = telemetry.latest_snapshot();
    let wsl_snap = telemetry.current_wsl();
    let colab_snap = telemetry.current_colab();
    let active_ssh_id = active_remote_ssh_node(cfg).map(|(id, _)| id);
    let active_colab_id = active_colab_gate_node(cfg).map(|(id, _)| id);

    let (_, model_ids) = arbiter.current_specs();
    let mac_detail = if let Some(snap) = latest.as_ref() {
        let hot = snap
            .models
            .iter()
            .filter(|m| m.state == ResidencyState::Loaded)
            .count();
        Some(format!(
            "{:.1}/{:.1} GB · {} hot / {} models",
            snap.mac.used_gb,
            snap.mac.total_gb,
            hot,
            model_ids.len()
        ))
    } else {
        Some(format!("{} local models discovered", model_ids.len()))
    };

    let mac_override = cfg.nodes.get(MAC_LOCAL_ID);
    let mut views = vec![NodeView {
        id: MAC_LOCAL_ID.to_string(),
        kind: KIND_LOCAL_MAC.to_string(),
        label: mac_override
            .and_then(|n| n.label.clone())
            .unwrap_or_else(|| default_label_for(MAC_LOCAL_ID, KIND_LOCAL_MAC)),
        enabled: true,
        ssh_host: None,
        base_url: Some(format!("http://{}:{}", cfg.server.host, cfg.server.port)),
        idle_ttl: parse_opt_ttl_secs(Some(&cfg.llm.idle_release)),
        model_cache_dir: Some(cfg.llm.models_root.clone()),
        model_cache_max_gb: None,
        default_image_model: mac_override.and_then(|n| n.default_image_model.clone()),
        default_video_model: mac_override.and_then(|n| n.default_video_model.clone()),
        hf_endpoint: mac_override.and_then(|n| n.hf_endpoint.clone()),
        fallback_node: mac_override.and_then(|n| n.fallback_node.clone()),
        accelerator_order: None,
        fallback_timeout_secs: None,
        idle_timeout_min: None,
        preset: None,
        has_api_key: false,
        masked_api_key: None,
        models: None,
        discovered_models_count: None,
        exposed_models: None,
        capabilities: capabilities_for(KIND_LOCAL_MAC, cfg),
        media_capabilities: media_capabilities_for_kind(KIND_LOCAL_MAC),
        status: "online".to_string(),
        detail: mac_detail,
        builtin: true,
    }];

    let mut ssh_views = Vec::new();
    let mut colab_views = Vec::new();
    let mut other_views = Vec::new();

    for (id, node) in &cfg.nodes {
        if id == MAC_LOCAL_ID {
            continue;
        }
        let kind = canonical_node_kind(&node.kind)
            .unwrap_or(node.kind.as_str())
            .to_string();
        let label = node
            .label
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if kind == KIND_OPENAI_PROVIDER {
                    let inferred = infer_cloud_preset(id, node.base_url.as_deref());
                    if let Some(p) = lookup_cloud_preset(inferred)
                        && p.id != PRESET_CUSTOM
                    {
                        return p.label.to_string();
                    }
                }
                default_label_for(id, &kind)
            });

        let is_cloud = kind == KIND_OPENAI_PROVIDER;
        let (has_api_key, masked_api_key) = if is_cloud {
            secrets.map(|s| s.status(id)).unwrap_or((false, None))
        } else {
            (false, None)
        };
        let cloud_meta = if is_cloud {
            cloud_store.and_then(|cs| cs.get(id))
        } else {
            None
        };
        let preset = if is_cloud {
            Some(
                cloud_meta
                    .as_ref()
                    .and_then(|m| m.preset.clone())
                    .unwrap_or_else(|| {
                        infer_cloud_preset(id, node.base_url.as_deref()).to_string()
                    }),
            )
        } else {
            None
        };
        let effective_cloud_models = if is_cloud {
            cloud_meta
                .as_ref()
                .map(|m| m.effective_models().to_vec())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let exposed_models = if is_cloud {
            Some(
                effective_cloud_models
                    .iter()
                    .map(|m| format!("{id}/{m}"))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let manual_models = if is_cloud {
            cloud_meta
                .as_ref()
                .map(|m| m.manual_models.clone())
                .filter(|v| !v.is_empty())
        } else {
            None
        };
        let discovered_models_count = if is_cloud {
            Some(cloud_meta.as_ref().map_or(0, |m| m.discovered_models.len()))
        } else {
            None
        };

        let (status, detail) = match kind.as_str() {
            KIND_REMOTE_SSH => {
                if !node.enabled {
                    ("disabled".to_string(), node.ssh_host.clone())
                } else if let Some(node_snap) = telemetry.current_wsl_for_node(id) {
                    if node_snap.reachable {
                        let d = match &node_snap.gpu_name {
                            Some(gpu) => format!(
                                "{} · {:.0}/{:.0} MiB",
                                gpu, node_snap.vram_used_mb, node_snap.vram_total_mb
                            ),
                            None => node.ssh_host.clone().unwrap_or_default(),
                        };
                        ("online".to_string(), Some(d))
                    } else if node_snap.updated_at.is_some() {
                        ("offline".to_string(), node.ssh_host.clone())
                    } else {
                        ("idle".to_string(), node.ssh_host.clone())
                    }
                } else if active_ssh_id.as_deref() == Some(id.as_str()) {
                    if wsl_snap.reachable {
                        let d = match &wsl_snap.gpu_name {
                            Some(gpu) => format!(
                                "{} · {:.0}/{:.0} MiB",
                                gpu, wsl_snap.vram_used_mb, wsl_snap.vram_total_mb
                            ),
                            None => node.ssh_host.clone().unwrap_or_default(),
                        };
                        ("online".to_string(), Some(d))
                    } else if wsl_snap.updated_at.is_some() {
                        ("offline".to_string(), node.ssh_host.clone())
                    } else {
                        ("idle".to_string(), node.ssh_host.clone())
                    }
                } else {
                    ("idle".to_string(), node.ssh_host.clone())
                }
            }
            KIND_COLAB_GATE => {
                if !node.enabled {
                    ("disabled".to_string(), node.base_url.clone())
                } else if active_colab_id.as_deref() == Some(id.as_str()) {
                    let mut parts = Vec::new();
                    if let Some(gpu) = &colab_snap.gpu_model {
                        parts.push(gpu.clone());
                    }
                    if let Some(cu) = colab_snap.cu_balance {
                        parts.push(format!("{cu:.1} CU"));
                    }
                    let d = if parts.is_empty() {
                        node.base_url.clone()
                    } else {
                        Some(parts.join(" · "))
                    };
                    (colab_snap.state.clone(), d)
                } else {
                    ("idle".to_string(), node.base_url.clone())
                }
            }
            KIND_OPENAI_PROVIDER => {
                if !node.enabled {
                    ("disabled".to_string(), node.base_url.clone())
                } else {
                    let requires_key = preset
                        .as_deref()
                        .and_then(lookup_cloud_preset)
                        .is_some_and(|p| p.requires_api_key);
                    let st = if requires_key && !has_api_key {
                        "idle".to_string()
                    } else {
                        "online".to_string()
                    };
                    let mut parts = Vec::new();
                    if let Some(ref masked) = masked_api_key {
                        parts.push(masked.clone());
                    }
                    if !effective_cloud_models.is_empty() {
                        parts.push(format!("{} models", effective_cloud_models.len()));
                    }
                    let d = if parts.is_empty() {
                        node.base_url.clone()
                    } else {
                        Some(parts.join(" · "))
                    };
                    (st, d)
                }
            }
            _ => (
                if node.enabled {
                    "online".to_string()
                } else {
                    "disabled".to_string()
                },
                node.base_url.clone().or_else(|| node.ssh_host.clone()),
            ),
        };

        let (accelerator_order, fallback_timeout_secs, idle_timeout_min) =
            if kind == KIND_COLAB_GATE {
                (
                    node.accelerator_order
                        .clone()
                        .filter(|v| !v.is_empty())
                        .or_else(|| Some(default_colab_accelerator_order())),
                    Some(
                        node.fallback_timeout_secs
                            .unwrap_or(DEFAULT_COLAB_FALLBACK_TIMEOUT_SECS),
                    ),
                    Some(
                        node.idle_timeout_min
                            .unwrap_or(DEFAULT_COLAB_IDLE_TIMEOUT_MIN),
                    ),
                )
            } else {
                (
                    node.accelerator_order.clone(),
                    node.fallback_timeout_secs,
                    node.idle_timeout_min,
                )
            };

        let view = NodeView {
            id: id.clone(),
            kind: kind.clone(),
            label,
            enabled: node.enabled,
            ssh_host: node.ssh_host.clone(),
            base_url: node.base_url.clone(),
            idle_ttl: parse_opt_ttl_secs(node.idle_ttl.as_deref()),
            model_cache_dir: node.model_cache_dir.clone(),
            model_cache_max_gb: node.model_cache_max_gb,
            default_image_model: node.default_image_model.clone(),
            default_video_model: node.default_video_model.clone(),
            hf_endpoint: node.hf_endpoint.clone(),
            fallback_node: node.fallback_node.clone(),
            accelerator_order,
            fallback_timeout_secs,
            idle_timeout_min,
            preset,
            has_api_key,
            masked_api_key,
            models: manual_models,
            discovered_models_count,
            exposed_models,
            capabilities: capabilities_for(&kind, cfg),
            media_capabilities: media_capabilities_for_kind(&kind),
            status,
            detail,
            builtin: false,
        };

        match kind.as_str() {
            KIND_REMOTE_SSH => ssh_views.push(view),
            KIND_COLAB_GATE => colab_views.push(view),
            _ => other_views.push(view),
        }
    }

    views.extend(ssh_views);
    views.extend(colab_views);
    views.extend(other_views);
    views
}

/// Perform a real connectivity probe for a saved or draft node configuration.
pub async fn probe_node(
    kind_raw: &str,
    node: &NodeConfig,
    arbiter: &Arbiter,
    http: &reqwest::Client,
) -> Result<(NodeProbeResult, Option<WslGpuTelemetry>)> {
    probe_node_with_auth(kind_raw, node, None, arbiter, http).await
}

pub async fn probe_node_with_auth(
    kind_raw: &str,
    node: &NodeConfig,
    api_key: Option<&str>,
    arbiter: &Arbiter,
    http: &reqwest::Client,
) -> Result<(NodeProbeResult, Option<WslGpuTelemetry>)> {
    let kind = canonical_node_kind(kind_raw).ok_or_else(|| {
        anyhow!(
            "unsupported node kind '{kind_raw}'; expected local_mac, remote_ssh, colab_gate, or openai_provider"
        )
    })?;
    let started = Instant::now();

    match kind {
        KIND_LOCAL_MAC => {
            let mem = sample_mac_memory();
            let snapshots = arbiter.model_snapshots(false).await;
            let hot = snapshots
                .iter()
                .filter(|m| m.state == ResidencyState::Loaded)
                .count();
            let latency_ms = started.elapsed().as_millis() as u64;
            let summary = format!(
                "Apple Silicon · {:.1}/{:.1} GB · {} hot / {} Splash models",
                mem.used_gb,
                mem.total_gb,
                hot,
                snapshots.len()
            );
            Ok((
                NodeProbeResult {
                    ok: true,
                    reachable: true,
                    summary,
                    latency_ms,
                    details: serde_json::json!({
                        "kind": KIND_LOCAL_MAC,
                        "memory": mem,
                        "models_discovered": snapshots.len(),
                        "models_hot": hot,
                    }),
                },
                None,
            ))
        }
        KIND_REMOTE_SSH => {
            let raw_host = node
                .ssh_host
                .as_deref()
                .ok_or_else(|| anyhow!("ssh_host is required for remote_ssh probe"))?;
            let host = validate_ssh_host(raw_host)?;
            if let Some(ref custom) = node.nvidia_smi_bin {
                validate_remote_path_or_bin("nvidia_smi_bin", custom)?;
            }
            if let Some(ref custom) = node.uv_bin {
                validate_remote_path_or_bin("uv_bin", custom)?;
            }
            let nvsmi = WslRunner::nvidia_smi_expr(node);
            let uv = WslRunner::uv_bin_expr(node);
            let remote_cmd = format!(
                "NVSMI=$({nvsmi}); \
                 if [ -n \"$NVSMI\" ]; then GPU=$(\"$NVSMI\" --query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits | head -n 1); else GPU=''; fi; \
                 UVBIN=$({uv}); \
                 if [ -n \"$UVBIN\" ]; then UVVER=$(\"$UVBIN\" --version 2>/dev/null | head -n 1); else UVVER=''; fi; \
                 printf 'GPU=%s\\nUV=%s\\n' \"$GPU\" \"$UVVER\""
            );

            let out = tokio::time::timeout(
                Duration::from_secs(10),
                Command::new("ssh")
                    .args(crate::wsl::ssh_base_args(&host, 5))
                    .arg(&remote_cmd)
                    .output(),
            )
            .await;

            let latency_ms = started.elapsed().as_millis() as u64;
            match out {
                Ok(Ok(o)) if o.status.success() => {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    let mut gpu_csv = String::new();
                    let mut uv_ver = String::new();
                    for line in stdout.lines() {
                        if let Some(rest) = line.strip_prefix("GPU=") {
                            gpu_csv = rest.trim().to_string();
                        } else if let Some(rest) = line.strip_prefix("UV=") {
                            uv_ver = rest.trim().to_string();
                        }
                    }
                    let gpu_snap = if !gpu_csv.is_empty() {
                        Some(parse_nvidia_smi_csv(&gpu_csv, None))
                    } else {
                        None
                    };
                    let mut parts = Vec::new();
                    if let Some(ref g) = gpu_snap
                        && g.reachable
                        && let Some(ref name) = g.gpu_name
                    {
                        parts.push(format!(
                            "{name} ({:.0}/{:.0} MiB)",
                            g.vram_used_mb, g.vram_total_mb
                        ));
                    } else {
                        parts.push("SSH connected (nvidia-smi unavailable)".to_string());
                    }
                    if !uv_ver.is_empty() {
                        parts.push(uv_ver.clone());
                    } else {
                        parts.push("uv not found".to_string());
                    }
                    let summary = parts.join(" · ");
                    Ok((
                        NodeProbeResult {
                            ok: true,
                            reachable: true,
                            summary,
                            latency_ms,
                            details: serde_json::json!({
                                "kind": KIND_REMOTE_SSH,
                                "ssh_host": host,
                                "gpu": gpu_snap,
                                "uv_version": if uv_ver.is_empty() { serde_json::Value::Null } else { serde_json::Value::String(uv_ver) },
                            }),
                        },
                        gpu_snap,
                    ))
                }
                Ok(Ok(o)) => {
                    let stderr = String::from_utf8_lossy(&o.stderr).trim().to_string();
                    let summary = if stderr.is_empty() {
                        format!("SSH exited with status {}", o.status)
                    } else {
                        format!("SSH failed: {}", stderr.lines().next().unwrap_or(&stderr))
                    };
                    Ok((
                        NodeProbeResult {
                            ok: true,
                            reachable: false,
                            summary,
                            latency_ms,
                            details: serde_json::json!({
                                "kind": KIND_REMOTE_SSH,
                                "ssh_host": host,
                                "stderr": stderr,
                            }),
                        },
                        None,
                    ))
                }
                Ok(Err(err)) => Ok((
                    NodeProbeResult {
                        ok: true,
                        reachable: false,
                        summary: format!("failed to spawn ssh: {err}"),
                        latency_ms,
                        details: serde_json::json!({
                            "kind": KIND_REMOTE_SSH,
                            "ssh_host": host,
                            "error": err.to_string(),
                        }),
                    },
                    None,
                )),
                Err(_) => Ok((
                    NodeProbeResult {
                        ok: true,
                        reachable: false,
                        summary: format!("SSH probe timed out after 10s ({host})"),
                        latency_ms,
                        details: serde_json::json!({
                            "kind": KIND_REMOTE_SSH,
                            "ssh_host": host,
                            "timeout": true,
                        }),
                    },
                    None,
                )),
            }
        }
        KIND_COLAB_GATE => {
            let raw_url = node.base_url.as_deref().unwrap_or("http://127.0.0.1:18788");
            let base = validate_base_url(raw_url)?;
            let status_fut = http
                .get(format!("{base}/_gate/status"))
                .timeout(Duration::from_secs(4))
                .send();
            let profiles_fut = http
                .get(format!("{base}/_gate/profiles"))
                .timeout(Duration::from_secs(4))
                .send();
            let (status_res, profiles_res) = tokio::join!(status_fut, profiles_fut);
            let latency_ms = started.elapsed().as_millis() as u64;

            let Ok(sr) = status_res else {
                return Ok((
                    NodeProbeResult {
                        ok: true,
                        reachable: false,
                        summary: format!("Colab gate unreachable at {base}"),
                        latency_ms,
                        details: serde_json::json!({
                            "kind": KIND_COLAB_GATE,
                            "base_url": base,
                        }),
                    },
                    None,
                ));
            };
            if !sr.status().is_success() {
                return Ok((
                    NodeProbeResult {
                        ok: true,
                        reachable: false,
                        summary: format!("Colab gate returned HTTP {}", sr.status()),
                        latency_ms,
                        details: serde_json::json!({
                            "kind": KIND_COLAB_GATE,
                            "base_url": base,
                            "http_status": sr.status().as_u16(),
                        }),
                    },
                    None,
                ));
            }
            let status_json = sr.json::<serde_json::Value>().await.unwrap_or_default();
            let profiles_json = match profiles_res {
                Ok(pr) if pr.status().is_success() => {
                    pr.json::<serde_json::Value>().await.unwrap_or_default()
                }
                _ => serde_json::Value::Null,
            };

            let state_str = status_json
                .get("state")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let accel = status_json
                .get("accelerator")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let candidates: Vec<String> = status_json
                .get("accelerator_candidates")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let workflows_count: usize = profiles_json
                .get("profiles")
                .and_then(|v| v.as_array())
                .map(|profs| {
                    profs
                        .iter()
                        .map(|p| {
                            p.get("workflows")
                                .and_then(|w| w.as_array())
                                .map_or(0, Vec::len)
                        })
                        .sum()
                })
                .unwrap_or(0);
            let vlm_model = status_json
                .pointer("/vlm/model")
                .and_then(|v| v.as_str())
                .map(ToString::to_string);

            let mut parts = vec![format!("state={state_str}")];
            if !candidates.is_empty() {
                parts.push(candidates.join(" → "));
            } else if !accel.is_empty() {
                parts.push(accel.to_string());
            }
            if workflows_count > 0 {
                parts.push(format!("{workflows_count} workflows"));
            }
            if let Some(ref vm) = vlm_model {
                parts.push(format!("VLM {vm}"));
            }

            Ok((
                NodeProbeResult {
                    ok: true,
                    reachable: true,
                    summary: parts.join(" · "),
                    latency_ms,
                    details: serde_json::json!({
                        "kind": KIND_COLAB_GATE,
                        "base_url": base,
                        "state": state_str,
                        "accelerator": status_json.get("accelerator"),
                        "accelerator_candidates": candidates,
                        "workflows_count": workflows_count,
                        "vlm": status_json.get("vlm"),
                        "cu": status_json.get("cu"),
                    }),
                },
                None,
            ))
        }
        KIND_OPENAI_PROVIDER => {
            let raw_url = node
                .base_url
                .as_deref()
                .ok_or_else(|| anyhow!("base_url is required for openai_provider probe"))?;
            let base = validate_base_url(raw_url)?;
            let models_url = resolve_openai_endpoint_url(&base, "models");
            let client = shared_openai_provider_client(&base);
            let mut req = client.get(&models_url).timeout(Duration::from_secs(6));
            if let Some(secret) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
                req = req.bearer_auth(secret);
            }
            let resp = req.send().await;
            let latency_ms = started.elapsed().as_millis() as u64;
            match resp {
                Ok(r) if r.status().is_success() => {
                    let body = r.json::<serde_json::Value>().await.unwrap_or_default();
                    let mut models = Vec::new();
                    if let Some(arr) = body
                        .get("data")
                        .and_then(|v| v.as_array())
                        .or_else(|| body.as_array())
                    {
                        for item in arr {
                            let raw_id = item
                                .get("id")
                                .and_then(|v| v.as_str())
                                .or_else(|| item.as_str());
                            if let Some(id_str) = raw_id
                                && let Some(clean) =
                                    normalize_upstream_model_id(None, Some(&base), id_str)
                                && !models.contains(&clean)
                            {
                                models.push(clean);
                            }
                        }
                    }
                    let count = models.len();
                    let summary = if count > 0 {
                        format!("OpenAI-compatible endpoint reachable · {count} models")
                    } else {
                        "OpenAI-compatible endpoint reachable · 0 models listed".to_string()
                    };
                    Ok((
                        NodeProbeResult {
                            ok: true,
                            reachable: true,
                            summary,
                            latency_ms,
                            details: serde_json::json!({
                                "kind": KIND_OPENAI_PROVIDER,
                                "base_url": base,
                                "models_url": models_url,
                                "models_count": count,
                                "models": models,
                            }),
                        },
                        None,
                    ))
                }
                Ok(r) if matches!(r.status().as_u16(), 404 | 405 | 501) => Ok((
                    NodeProbeResult {
                        ok: true,
                        reachable: true,
                        summary: format!(
                            "Endpoint reachable (HTTP {} on /models — enter manual model IDs)",
                            r.status()
                        ),
                        latency_ms,
                        details: serde_json::json!({
                            "kind": KIND_OPENAI_PROVIDER,
                            "base_url": base,
                            "models_url": models_url,
                            "http_status": r.status().as_u16(),
                            "models_unsupported": true,
                            "models_count": 0,
                            "models": [],
                        }),
                    },
                    None,
                )),
                Ok(r) => Ok((
                    NodeProbeResult {
                        ok: true,
                        reachable: false,
                        summary: format!("OpenAI provider returned HTTP {}", r.status()),
                        latency_ms,
                        details: serde_json::json!({
                            "kind": KIND_OPENAI_PROVIDER,
                            "base_url": base,
                            "http_status": r.status().as_u16(),
                        }),
                    },
                    None,
                )),
                Err(err) => Ok((
                    NodeProbeResult {
                        ok: true,
                        reachable: false,
                        summary: format!("OpenAI provider unreachable at {base}: {err}"),
                        latency_ms,
                        details: serde_json::json!({
                            "kind": KIND_OPENAI_PROVIDER,
                            "base_url": base,
                        }),
                    },
                    None,
                )),
            }
        }
        _ => Err(anyhow!("unsupported node kind '{kind}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn canonicalizes_legacy_and_new_node_kinds() {
        assert_eq!(
            canonical_node_kind("ssh-ephemeral-cuda"),
            Some(KIND_REMOTE_SSH)
        );
        assert_eq!(canonical_node_kind("remote_ssh"), Some(KIND_REMOTE_SSH));
        assert_eq!(canonical_node_kind("colab-gate"), Some(KIND_COLAB_GATE));
        assert_eq!(canonical_node_kind("colab_gate"), Some(KIND_COLAB_GATE));
        assert_eq!(canonical_node_kind("local_mac"), Some(KIND_LOCAL_MAC));
        assert_eq!(canonical_node_kind("invalid"), None);
    }

    #[test]
    fn validates_node_ids_and_hosts_strictly() {
        assert_eq!(validate_node_id("wsl_cuda").unwrap(), "wsl_cuda");
        assert_eq!(validate_node_id("gpu-box-01").unwrap(), "gpu-box-01");
        assert!(validate_node_id("probe").is_err());
        assert!(validate_node_id("../etc").is_err());
        assert!(validate_node_id("").is_err());

        assert_eq!(validate_ssh_host("my-wsl-gpu").unwrap(), "my-wsl-gpu");
        assert_eq!(validate_ssh_host("user@10.0.0.5").unwrap(), "user@10.0.0.5");
        assert!(validate_ssh_host("-oProxyCommand=id").is_err());
        assert!(validate_ssh_host("host; rm -rf /").is_err());
        assert!(validate_ssh_host("host $(whoami)").is_err());

        assert_eq!(
            validate_base_url("http://127.0.0.1:18788/").unwrap(),
            "http://127.0.0.1:18788"
        );
        assert!(validate_base_url("file:///etc/passwd").is_err());
        assert!(validate_base_url("http://").is_err());
    }

    #[test]
    fn normalizes_upsert_and_persists_preserving_other_sections() {
        let dir = std::env::temp_dir().join(format!("mira-nodes-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        fs::write(&cfg_path, include_str!("../mira.example.toml")).unwrap();

        let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        let (id, node) = normalize_upsert(
            None,
            NodeUpsertRequest {
                id: Some("gpu_studio".to_string()),
                kind: "remote_ssh".to_string(),
                label: Some("RTX Studio".to_string()),
                enabled: true,
                ssh_host: Some("my-gpu-box".to_string()),
                base_url: None,
                idle_ttl: Some("5m".to_string()),
                model_cache_dir: Some("~/.cache/mira/models".to_string()),
                model_cache_max_gb: Some(120),
                default_image_model: Some("Tongyi-MAI/Z-Image-Turbo".to_string()),
                default_video_model: None,
                hf_endpoint: Some("https://hf-mirror.com".to_string()),
                fallback_node: None,
                uv_bin: None,
                nvidia_smi_bin: None,
                accelerator_order: None,
                fallback_timeout_secs: None,
                idle_timeout_min: None,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(id, "gpu_studio");
        assert_eq!(node.kind, KIND_REMOTE_SSH);
        cfg.nodes.insert(id, node);
        cfg.persist_nodes(&cfg_path).unwrap();

        let reloaded = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(reloaded.server.port, 8003);
        assert_eq!(reloaded.server.api_key, "change-me-local-token");
        assert_eq!(reloaded.llm.max_hot, 2);
        assert!(!reloaded.voice.tts.enabled);
        assert_eq!(reloaded.voice.tts.idle_unload, "10m");
        assert!(reloaded.nodes.contains_key("gpu_studio"));
        assert_eq!(
            reloaded.nodes["gpu_studio"].ssh_host.as_deref(),
            Some("my-gpu-box")
        );
        assert_eq!(
            reloaded.nodes["gpu_studio"].label.as_deref(),
            Some("RTX Studio")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_changing_mac_local_kind() {
        let err = normalize_upsert(
            Some("mac_local"),
            NodeUpsertRequest {
                id: None,
                kind: "remote_ssh".to_string(),
                label: None,
                enabled: true,
                ssh_host: Some("example-host".to_string()),
                base_url: None,
                idle_ttl: None,
                model_cache_dir: None,
                model_cache_max_gb: None,
                default_image_model: None,
                default_video_model: None,
                hf_endpoint: None,
                fallback_node: None,
                uv_bin: None,
                nvidia_smi_bin: None,
                accelerator_order: None,
                fallback_timeout_secs: None,
                idle_timeout_min: None,
                ..Default::default()
            },
            None,
        );
        assert!(err.is_err());
    }

    #[test]
    fn normalizes_and_persists_colab_priority_and_timeouts() {
        let dir = std::env::temp_dir().join(format!("mira-colab-node-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        fs::write(&cfg_path, include_str!("../mira.example.toml")).unwrap();

        let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        let req: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "kind": "colab_gate",
            "label": "Colab Elastic",
            "enabled": true,
            "base_url": "http://127.0.0.1:18788",
            "accelerator_order": "g4, a100, g4",
            "fallback_timeout_secs": "45",
            "idle_timeout_min": 10
        }))
        .unwrap();

        let (id, node) = normalize_upsert(Some("colab"), req, cfg.nodes.get("colab")).unwrap();
        assert_eq!(id, "colab");
        assert_eq!(
            node.accelerator_order.as_deref(),
            Some(&["G4".to_string(), "A100".to_string()][..])
        );
        assert_eq!(node.fallback_timeout_secs, Some(45));
        assert_eq!(node.idle_timeout_min, Some(10));

        cfg.nodes.insert(id, node);
        cfg.persist_nodes(&cfg_path).unwrap();
        let reloaded = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(
            reloaded.nodes["colab"].accelerator_order.as_deref(),
            Some(&["G4".to_string(), "A100".to_string()][..])
        );
        assert_eq!(reloaded.nodes["colab"].fallback_timeout_secs, Some(45));
        assert_eq!(reloaded.nodes["colab"].idle_timeout_min, Some(10));

        let bad_req: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "kind": "colab_gate",
            "accelerator_order": ["G4; rm -rf /"]
        }))
        .unwrap();
        assert!(normalize_upsert(Some("colab"), bad_req, None).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_ssh_shell_injection_and_metadata_ssrf() {
        assert!(validate_remote_path_or_bin("uv_bin", "~/.local/bin/uv").is_ok());
        assert!(
            validate_remote_path_or_bin("nvidia_smi_bin", "/usr/lib/wsl/lib/nvidia-smi").is_ok()
        );
        assert!(validate_remote_path_or_bin("uv_bin", "$(id)").is_err());
        assert!(validate_remote_path_or_bin("uv_bin", "uv; rm -rf /").is_err());
        assert!(validate_remote_path_or_bin("model_cache_dir", "'/tmp/x';id").is_err());
        assert!(validate_remote_path_or_bin("model_cache_dir", "~/../etc").is_err());
        assert!(validate_remote_path_or_bin("uv_bin", "-oProxyCommand=id").is_err());

        assert!(validate_base_url("http://127.0.0.1:18788").is_ok());
        assert!(validate_base_url("http://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_base_url("http://metadata.google.internal/computeMetadata").is_err());
    }

    #[test]
    fn partial_update_preserves_optional_fields_and_explicit_empty_clears() {
        let existing = NodeConfig {
            enabled: true,
            kind: KIND_REMOTE_SSH.to_string(),
            label: Some("RTX Box".to_string()),
            ssh_host: Some("rtx-host".to_string()),
            base_url: None,
            model_cache_dir: Some("/data/mira-models".to_string()),
            model_cache_max_gb: Some(120),
            idle_ttl: Some("7m".to_string()),
            hf_endpoint: Some("https://hf-mirror.com".to_string()),
            fallback_node: Some("colab".to_string()),
            uv_bin: Some("~/.local/bin/uv".to_string()),
            nvidia_smi_bin: Some("/usr/lib/wsl/lib/nvidia-smi".to_string()),
            default_image_model: Some("wsl/minimax-h3-image".to_string()),
            default_video_model: Some("wsl/minimax-h3-video".to_string()),
            accelerator_order: None,
            fallback_timeout_secs: None,
            idle_timeout_min: None,
        };

        // Omitting optional fields must preserve all existing values (including idle_ttl).
        let partial_req: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "kind": "remote_ssh",
            "enabled": true,
            "ssh_host": "rtx-host-2"
        }))
        .unwrap();
        let (_, updated) =
            normalize_upsert(Some("wsl_cuda"), partial_req, Some(&existing)).unwrap();
        assert_eq!(updated.ssh_host.as_deref(), Some("rtx-host-2"));
        assert_eq!(updated.idle_ttl.as_deref(), Some("7m"));
        assert_eq!(
            updated.model_cache_dir.as_deref(),
            Some("/data/mira-models")
        );
        assert_eq!(updated.model_cache_max_gb, Some(120));
        assert_eq!(
            updated.hf_endpoint.as_deref(),
            Some("https://hf-mirror.com")
        );
        assert_eq!(updated.fallback_node.as_deref(), Some("colab"));
        assert_eq!(
            updated.default_image_model.as_deref(),
            Some("wsl/minimax-h3-image")
        );
        assert_eq!(
            updated.default_video_model.as_deref(),
            Some("wsl/minimax-h3-video")
        );

        // Passing explicit empty strings clears those optional fields to None.
        let clear_req: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "kind": "remote_ssh",
            "enabled": true,
            "idle_ttl": "",
            "model_cache_dir": "",
            "hf_endpoint": "",
            "fallback_node": "",
            "default_image_model": "",
            "default_video_model": ""
        }))
        .unwrap();
        let (_, cleared) = normalize_upsert(Some("wsl_cuda"), clear_req, Some(&updated)).unwrap();
        assert_eq!(cleared.ssh_host.as_deref(), Some("rtx-host-2"));
        assert_eq!(cleared.idle_ttl, None);
        assert_eq!(cleared.model_cache_dir, None);
        assert_eq!(cleared.hf_endpoint, None);
        assert_eq!(cleared.fallback_node, None);
        assert_eq!(cleared.default_image_model, None);
        assert_eq!(cleared.default_video_model, None);

        // Colab accelerator_order preserves on None and clears on explicit empty string or [].
        let colab_existing = NodeConfig {
            enabled: true,
            kind: KIND_COLAB_GATE.to_string(),
            base_url: Some("http://127.0.0.1:18788".to_string()),
            accelerator_order: Some(vec!["G4".to_string(), "A100".to_string()]),
            fallback_node: Some("wsl_cuda".to_string()),
            ..Default::default()
        };
        let keep_colab: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "kind": "colab_gate",
            "enabled": true
        }))
        .unwrap();
        let (_, kept) = normalize_upsert(Some("colab"), keep_colab, Some(&colab_existing)).unwrap();
        assert_eq!(
            kept.accelerator_order.as_deref(),
            Some(&["G4".to_string(), "A100".to_string()][..])
        );
        assert_eq!(kept.fallback_node.as_deref(), Some("wsl_cuda"));

        let clear_colab: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "kind": "colab_gate",
            "enabled": true,
            "accelerator_order": [],
            "fallback_node": ""
        }))
        .unwrap();
        let (_, cleared_colab) =
            normalize_upsert(Some("colab"), clear_colab, Some(&colab_existing)).unwrap();
        assert_eq!(cleared_colab.accelerator_order, None);
        assert_eq!(cleared_colab.fallback_node, None);
    }

    #[test]
    fn openai_provider_node_validates_base_url_and_capabilities() {
        assert_eq!(
            canonical_node_kind("openai_provider"),
            Some(KIND_OPENAI_PROVIDER)
        );
        assert_eq!(canonical_node_kind("provider"), Some(KIND_OPENAI_PROVIDER));
        assert_eq!(canonical_node_kind("external"), Some(KIND_OPENAI_PROVIDER));

        let missing_url: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "id": "openrouter",
            "kind": "openai_provider",
            "label": "OpenRouter"
        }))
        .unwrap();
        assert!(normalize_upsert(None, missing_url, None).is_err());

        let ssrf_url: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "id": "bad_provider",
            "kind": "openai_provider",
            "base_url": "http://169.254.169.254/latest"
        }))
        .unwrap();
        assert!(normalize_upsert(None, ssrf_url, None).is_err());

        let ok_req: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "id": "openai_lab",
            "kind": "provider",
            "label": "External OpenAI",
            "base_url": "https://api.example.com/v1/"
        }))
        .unwrap();
        let (id, node) = normalize_upsert(None, ok_req, None).unwrap();
        assert_eq!(id, "openai_lab");
        assert_eq!(node.kind, KIND_OPENAI_PROVIDER);
        assert_eq!(node.base_url.as_deref(), Some("https://api.example.com/v1"));
    }

    #[test]
    fn cloud_presets_resolve_endpoints_and_store_models_cleanly() {
        let presets = cloud_provider_presets();
        assert_eq!(presets.len(), 5);
        assert_eq!(
            lookup_cloud_preset("openai").unwrap().base_url,
            "https://api.openai.com/v1"
        );
        assert_eq!(
            lookup_cloud_preset("deepseek").unwrap().base_url,
            "https://api.deepseek.com/v1"
        );
        assert_eq!(
            lookup_cloud_preset("gemini").unwrap().base_url,
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );
        assert_eq!(
            lookup_cloud_preset("openrouter").unwrap().base_url,
            "https://openrouter.ai/api/v1"
        );
        assert_eq!(lookup_cloud_preset("custom").unwrap().base_url, "");

        assert_eq!(
            resolve_openai_endpoint_url(
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "/v1/chat/completions"
            ),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        assert_eq!(
            resolve_openai_endpoint_url("https://openrouter.ai/api/v1/", "models"),
            "https://openrouter.ai/api/v1/models"
        );
        assert_eq!(
            resolve_openai_endpoint_url("http://127.0.0.1:9000", "chat/completions"),
            "http://127.0.0.1:9000/v1/chat/completions"
        );

        // Preset auto-fills id, label, kind, and base_url
        let preset_req: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "preset": "gemini"
        }))
        .unwrap();
        let (gid, gnode) = normalize_upsert(None, preset_req, None).unwrap();
        assert_eq!(gid, "gemini");
        assert_eq!(gnode.kind, KIND_OPENAI_PROVIDER);
        assert_eq!(gnode.label.as_deref(), Some("Google AI Studio"));
        assert_eq!(
            gnode.base_url.as_deref(),
            Some("https://generativelanguage.googleapis.com/v1beta/openai")
        );

        // Custom preset still enforces SSRF-safe base_url
        let bad_custom: NodeUpsertRequest = serde_json::from_value(serde_json::json!({
            "preset": "custom",
            "base_url": "http://169.254.169.254/v1"
        }))
        .unwrap();
        assert!(normalize_upsert(None, bad_custom, None).is_err());

        // Model normalization strips duplicate provider prefix and Google models/ prefix
        let norm = normalize_provider_model_list(
            "gemini",
            Some("https://generativelanguage.googleapis.com/v1beta/openai"),
            vec![
                "models/gemini-2.5-pro, gemini/gemini-2.5-flash".to_string(),
                "gemini-2.5-pro".to_string(),
            ],
        )
        .unwrap();
        assert_eq!(norm, vec!["gemini-2.5-pro", "gemini-2.5-flash"]);

        let dir = std::env::temp_dir().join(format!("mira-cloud-store-{}", Uuid::new_v4()));
        let cfg_path = dir.join("mira.toml");
        let store = CloudProviderStore::load_for_config(&cfg_path).unwrap();
        store
            .upsert(
                "deepseek",
                Some("deepseek".to_string()),
                Some(vec![
                    "deepseek-chat".to_string(),
                    "deepseek-reasoner".to_string(),
                ]),
                None,
            )
            .unwrap();
        assert_eq!(
            store.effective_models("deepseek"),
            vec!["deepseek-chat", "deepseek-reasoner"]
        );
        // Allowlist overrides discovered models
        store
            .upsert(
                "deepseek",
                None,
                None,
                Some(vec!["deepseek-chat".to_string()]),
            )
            .unwrap();
        assert_eq!(store.effective_models("deepseek"), vec!["deepseek-chat"]);
        let reloaded = CloudProviderStore::load_for_config(&cfg_path).unwrap();
        assert_eq!(reloaded.effective_models("deepseek"), vec!["deepseek-chat"]);
        let _ = fs::remove_dir_all(&dir);
    }
}
