use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MiraConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub storage: StorageConfig,
    #[serde(default)]
    pub llm: LlmConfig,
    #[serde(default)]
    pub voice: VoiceConfig,
    #[serde(default)]
    pub nodes: BTreeMap<String, NodeConfig>,
    #[serde(default)]
    pub routing: RoutingConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_api_key")]
    pub api_key: String,
    #[serde(default = "default_locale")]
    pub default_locale: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageConfig {
    #[serde(default = "default_data_dir")]
    pub data_dir: String,
    #[serde(default = "default_outputs_dir")]
    pub outputs_dir: String,
    #[serde(default = "default_voices_dir")]
    pub voices_dir: String,
    #[serde(default = "default_characters_dir")]
    pub characters_dir: String,
    #[serde(default = "default_ledger_db")]
    pub ledger_db: String,
    #[serde(default)]
    pub workers_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    #[serde(default = "default_engine")]
    pub engine: String,
    #[serde(default = "default_splash_bin")]
    pub splash_bin: String,
    #[serde(default = "default_models_root")]
    pub models_root: String,
    #[serde(default = "default_hf_cache")]
    pub hf_cache: String,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default = "default_max_hot")]
    pub max_hot: usize,
    #[serde(default = "default_idle_release")]
    pub idle_release: String,
    #[serde(default)]
    pub pinned_models: Vec<String>,
    #[serde(default = "default_scan_ttl_secs")]
    pub scan_ttl_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_share: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_concurrent_requests: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_memory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context: Option<String>,
    /// Keep Splash's SSD prefix cache across restarts (`--persistent-cache`).
    /// Defaults to enabled (`None` or `Some(true)`). Set `Some(false)` for ephemeral-only
    /// session caching (avoids writing unencrypted `splash-replies` / token caches to SSD).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistent_cache: Option<bool>,
    /// Automatically share a compatible same-family GGUF vision projector (`--mmproj`)
    /// across scanned model roots when a GGUF model's own directory has none.
    /// Defaults to enabled (`None` or `Some(true)`). Set `Some(false)` to disable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_mmproj: Option<bool>,
    /// Explicit per-model `mmproj` overrides (`model_id -> mmproj_path` or `"none"` to force text-only).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mmproj_overrides: BTreeMap<String, String>,
    /// Additional authorized local model roots scanned and eligible for in-place import / safe delete.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub managed_roots: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VoiceConfig {
    #[serde(default)]
    pub tts: TtsConfig,
    #[serde(default)]
    pub asr: AsrConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub python_bin: String,
    #[serde(default)]
    pub clone_model_dir: String,
    #[serde(default)]
    pub custom_voice_model_dir: String,
    #[serde(default)]
    pub moss_model_dir: String,
    #[serde(default)]
    pub moss_default_ref_audio: String,
    #[serde(default)]
    pub voxcpm2_model_dir: String,
    #[serde(default = "default_tts_model")]
    pub default_model: String,
    #[serde(default = "default_idle_release")]
    pub idle_unload: String,
    #[serde(default = "default_tts_temperature")]
    pub default_temperature: f32,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            python_bin: String::new(),
            clone_model_dir: String::new(),
            custom_voice_model_dir: String::new(),
            moss_model_dir: String::new(),
            moss_default_ref_audio: String::new(),
            voxcpm2_model_dir: String::new(),
            default_model: default_tts_model(),
            idle_unload: default_idle_release(),
            default_temperature: default_tts_temperature(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub python_bin: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default = "default_idle_release")]
    pub idle_unload: String,
    #[serde(
        default = "default_asr_streaming_backend",
        deserialize_with = "deserialize_asr_streaming_backend"
    )]
    pub streaming_backend: String,
    #[serde(default)]
    pub streaming_model_dir: String,
    #[serde(
        default = "default_asr_streaming_threads",
        deserialize_with = "deserialize_asr_streaming_threads"
    )]
    pub streaming_threads: usize,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            python_bin: String::new(),
            model_id: String::new(),
            idle_unload: default_idle_release(),
            streaming_backend: default_asr_streaming_backend(),
            streaming_model_dir: String::new(),
            streaming_threads: default_asr_streaming_threads(),
        }
    }
}

impl AsrConfig {
    pub fn normalized_streaming_backend(&self) -> &'static str {
        normalize_asr_streaming_backend(&self.streaming_backend).unwrap_or("auto")
    }

    pub fn clamped_streaming_threads(&self) -> usize {
        self.streaming_threads.clamp(1, 16)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NodeConfig {
    #[serde(default)]
    pub enabled: bool,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh_host: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_cache_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_cache_max_gb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_ttl: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_node: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uv_bin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nvidia_smi_bin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_image_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_video_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accelerator_order: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout_min: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoutingConfig {
    #[serde(default)]
    pub image_default: Vec<String>,
    #[serde(default)]
    pub video_default: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_image_node: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_video_node: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_workflow_node: Option<String>,
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    8003
}

fn default_api_key() -> String {
    "mira".to_string()
}

fn default_locale() -> String {
    "zh-CN".to_string()
}

fn default_data_dir() -> String {
    "~/.local/share/mira".to_string()
}

fn default_outputs_dir() -> String {
    "~/.local/share/mira/outputs".to_string()
}

fn default_voices_dir() -> String {
    "~/.local/share/mira/voices".to_string()
}

fn default_characters_dir() -> String {
    "~/.local/share/mira/characters".to_string()
}

fn default_ledger_db() -> String {
    "~/.local/share/mira/mira.db".to_string()
}

fn default_engine() -> String {
    "splash".to_string()
}

fn default_splash_bin() -> String {
    "splash".to_string()
}

fn default_models_root() -> String {
    "~/models".to_string()
}

fn default_hf_cache() -> String {
    "~/.cache/huggingface/hub".to_string()
}

fn default_max_hot() -> usize {
    2
}

fn default_idle_release() -> String {
    "10m".to_string()
}

fn default_scan_ttl_secs() -> u64 {
    5
}

fn default_tts_temperature() -> f32 {
    0.78
}

fn default_tts_model() -> String {
    "qwen3-tts".to_string()
}

fn default_asr_streaming_backend() -> String {
    "auto".to_string()
}

fn default_asr_streaming_threads() -> usize {
    4
}

pub fn normalize_asr_streaming_backend(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Some("auto"),
        "sherpa-onnx" | "sherpa" | "sensevoice" | "sense-voice" => Some("sherpa-onnx"),
        "qwen3-asr" | "mlx" => Some("qwen3-asr"),
        _ => None,
    }
}

fn deserialize_asr_streaming_backend<'de, D>(
    deserializer: D,
) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    match normalize_asr_streaming_backend(&raw) {
        Some(norm) => Ok(norm.to_string()),
        None => Err(serde::de::Error::custom(format!(
            "invalid [voice.asr].streaming_backend '{raw}'; expected 'auto', 'sherpa-onnx', or 'qwen3-asr'"
        ))),
    }
}

fn deserialize_asr_streaming_threads<'de, D>(
    deserializer: D,
) -> std::result::Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = usize::deserialize(deserializer)?;
    Ok(raw.clamp(1, 16))
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            api_key: default_api_key(),
            default_locale: default_locale(),
        }
    }
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            data_dir: default_data_dir(),
            outputs_dir: default_outputs_dir(),
            voices_dir: default_voices_dir(),
            characters_dir: default_characters_dir(),
            ledger_db: default_ledger_db(),
            workers_dir: None,
        }
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            engine: default_engine(),
            splash_bin: default_splash_bin(),
            models_root: default_models_root(),
            hf_cache: default_hf_cache(),
            default_model: None,
            max_hot: default_max_hot(),
            idle_release: default_idle_release(),
            pinned_models: Vec::new(),
            scan_ttl_secs: default_scan_ttl_secs(),
            kv_format: None,
            activations: None,
            gpu_share: None,
            max_concurrent_requests: None,
            max_memory: None,
            max_context: None,
            persistent_cache: None,
            shared_mmproj: None,
            mmproj_overrides: BTreeMap::new(),
            managed_roots: Vec::new(),
        }
    }
}

/// Generate a random local Bearer API key (`mira-<24 hex chars>`).
pub fn generate_local_api_key() -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("mira-{}", &hex[..24])
}

/// Render a newcomer-ready starter `mira.toml` with the provided local API key.
pub fn render_init_config(api_key: &str) -> String {
    let template = include_str!("../mira.example.toml");
    template.replacen(
        "api_key = \"change-me-local-token\"",
        &format!("api_key = \"{api_key}\""),
        1,
    )
}

fn has_bundled_workers(dir: &Path) -> bool {
    dir.is_dir() && dir.join("tts_worker.py").is_file()
}

pub fn default_config_path() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".config").join("mira").join("mira.toml")
}

pub fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~"
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home);
    }
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
}

/// Parse compact human duration strings like "30s", "3m", "10m", "1h", or plain seconds.
pub fn parse_duration_secs(raw: &str, fallback_secs: u64) -> u64 {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return fallback_secs;
    }
    if let Some(s) = trimmed.strip_suffix('s') {
        return s.trim().parse().unwrap_or(fallback_secs);
    }
    if let Some(m) = trimmed.strip_suffix('m') {
        return m
            .trim()
            .parse::<u64>()
            .map(|v| v.saturating_mul(60))
            .unwrap_or(fallback_secs);
    }
    if let Some(h) = trimmed.strip_suffix('h') {
        return h
            .trim()
            .parse::<u64>()
            .map(|v| v.saturating_mul(3600))
            .unwrap_or(fallback_secs);
    }
    trimmed.parse().unwrap_or(fallback_secs)
}

pub fn parse_duration(raw: &str, fallback_secs: u64) -> Duration {
    Duration::from_secs(parse_duration_secs(raw, fallback_secs))
}

impl MiraConfig {
    pub fn from_toml_str(src: &str) -> Result<Self> {
        toml::from_str(src).context("failed to parse mira.toml")
    }

    pub fn load_or_default(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config at {}", path.display()))?;
        Self::from_toml_str(&raw)
    }

    pub fn resolve_workers_dir(&self) -> PathBuf {
        let exe = std::env::current_exe().ok();
        let cwd = std::env::current_dir().ok();
        self.resolve_workers_dir_with(exe.as_deref(), cwd.as_deref())
    }

    pub(crate) fn resolve_workers_dir_with(
        &self,
        exe: Option<&Path>,
        cwd: Option<&Path>,
    ) -> PathBuf {
        if let Some(custom) = &self.storage.workers_dir {
            let trimmed = custom.trim();
            if !trimmed.is_empty() {
                let path = expand_tilde(trimmed);
                if path.is_dir() {
                    return path;
                }
            }
        }
        if let Ok(env_dir) = std::env::var("MIRA_WORKERS_DIR") {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                let path = expand_tilde(trimmed);
                if has_bundled_workers(&path) {
                    return path;
                }
            }
        }
        if let Some(exe) = exe {
            // 1) Bundled macOS app layout: Contents/Helpers/mira -> Contents/Resources/workers
            if let Some(contents_dir) = exe.parent().and_then(|p| p.parent()) {
                let resources_candidate = contents_dir.join("Resources").join("workers");
                if has_bundled_workers(&resources_candidate) {
                    return resources_candidate;
                }
            }
            // 2) Cargo dev checkout only: exe under target/{debug,release}/mira with Cargo.toml at repo root
            for ancestor in exe.ancestors().skip(1).take(4) {
                let candidate = ancestor.join("workers");
                if ancestor.join("Cargo.toml").is_file() && has_bundled_workers(&candidate) {
                    return candidate;
                }
            }
        }
        // 3) Cargo dev checkout via explicit cwd root only (never walk arbitrary untrusted cwd ancestors)
        if let Some(cwd) = cwd
            && cwd.join("Cargo.toml").is_file()
            && has_bundled_workers(&cwd.join("workers"))
        {
            return cwd.join("workers");
        }
        let target = expand_tilde(&self.storage.data_dir).join("workers");
        if let Err(err) = crate::workers_embed::ensure_embedded_workers(&target) {
            tracing::warn!(
                target = %target.display(),
                error = %err,
                "failed to materialize embedded Python workers"
            );
        }
        target
    }

    pub fn ensure_storage_dirs(&self) -> Result<()> {
        for raw in [
            &self.storage.data_dir,
            &self.storage.outputs_dir,
            &self.storage.voices_dir,
            &self.storage.characters_dir,
        ] {
            fs::create_dir_all(expand_tilde(raw))?;
        }
        if let Some(parent) = expand_tilde(&self.storage.ledger_db).parent() {
            fs::create_dir_all(parent)?;
        }
        let workers_target = expand_tilde(&self.storage.data_dir).join("workers");
        crate::workers_embed::ensure_embedded_workers(&workers_target)?;
        Ok(())
    }

    fn load_or_encode_toml_table(&self, path: &Path) -> Result<toml::Table> {
        if path.exists() {
            let raw = fs::read_to_string(path)
                .with_context(|| format!("failed to read config at {}", path.display()))?;
            toml::from_str(&raw)
                .with_context(|| format!("failed to parse existing TOML at {}", path.display()))
        } else {
            match toml::Value::try_from(self).context("failed to encode default config")? {
                toml::Value::Table(t) => Ok(t),
                _ => Ok(toml::Table::new()),
            }
        }
    }

    fn write_toml_table_atomic(path: &Path, root: &toml::Table) -> Result<()> {
        let serialized =
            toml::to_string_pretty(root).context("failed to serialize updated mira.toml")?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create config dir {}", parent.display()))?;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("mira.toml");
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
        let mut file = options
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp config file {}", tmp_path.display()))?;

        let write_result = (|| -> Result<()> {
            file.write_all(serialized.as_bytes())
                .context("failed to write temp config file")?;
            file.sync_all().context("failed to sync temp config file")?;
            drop(file);
            fs::rename(&tmp_path, path).with_context(|| {
                format!(
                    "failed to rename {} to {}",
                    tmp_path.display(),
                    path.display()
                )
            })?;
            Ok(())
        })();

        if write_result.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        write_result
    }

    /// Atomically persist only the `[nodes]` table into `path`, preserving all other config sections.
    pub fn persist_nodes(&self, path: &Path) -> Result<()> {
        let mut root = self.load_or_encode_toml_table(path)?;

        let mut nodes_tbl = toml::Table::new();
        for (id, node) in &self.nodes {
            let val = toml::Value::try_from(node)
                .with_context(|| format!("failed to encode node '{id}'"))?;
            nodes_tbl.insert(id.clone(), val);
        }
        root.insert("nodes".to_string(), toml::Value::Table(nodes_tbl));

        Self::write_toml_table_atomic(path, &root)
    }

    /// Atomically persist only `[llm].pinned_models` into `path`, preserving all other config sections.
    pub fn persist_pinned_models(&self, path: &Path, pinned: &[String]) -> Result<()> {
        let mut root = self.load_or_encode_toml_table(path)?;

        let llm_tbl = root
            .entry("llm".to_string())
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        if let toml::Value::Table(tbl) = llm_tbl {
            let arr = pinned
                .iter()
                .map(|m| toml::Value::String(m.clone()))
                .collect();
            tbl.insert("pinned_models".to_string(), toml::Value::Array(arr));
        }

        Self::write_toml_table_atomic(path, &root)
    }

    /// Atomically persist only `[llm].gpu_share` into `path`, preserving all other config sections.
    pub fn persist_llm_gpu_share(&self, path: &Path, gpu_share: u8) -> Result<()> {
        if !(50..=100).contains(&gpu_share) {
            anyhow::bail!("gpu_share must be between 50 and 100 (got {gpu_share})");
        }
        let mut root = self.load_or_encode_toml_table(path)?;

        let llm_tbl = root
            .entry("llm".to_string())
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        if let toml::Value::Table(tbl) = llm_tbl {
            tbl.insert(
                "gpu_share".to_string(),
                toml::Value::Integer(i64::from(gpu_share)),
            );
        }

        Self::write_toml_table_atomic(path, &root)
    }

    /// Atomically persist only `[llm].default_model` into `path`, preserving all other config sections.
    pub fn persist_default_model(&self, path: &Path, model_id: &str) -> Result<()> {
        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            anyhow::bail!("default_model must not be empty");
        }
        let mut root = self.load_or_encode_toml_table(path)?;

        let llm_tbl = root
            .entry("llm".to_string())
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        if let toml::Value::Table(tbl) = llm_tbl {
            tbl.insert(
                "default_model".to_string(),
                toml::Value::String(trimmed.to_string()),
            );
        }

        Self::write_toml_table_atomic(path, &root)
    }

    /// Atomically persist only `[llm].managed_roots` into `path`, preserving all other config sections.
    pub fn persist_managed_roots(&self, path: &Path, roots: &[String]) -> Result<()> {
        let mut root = self.load_or_encode_toml_table(path)?;

        let llm_tbl = root
            .entry("llm".to_string())
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        if let toml::Value::Table(tbl) = llm_tbl {
            let arr = roots
                .iter()
                .map(|r| toml::Value::String(r.clone()))
                .collect();
            tbl.insert("managed_roots".to_string(), toml::Value::Array(arr));
        }

        Self::write_toml_table_atomic(path, &root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_config_cleanly() {
        let example = include_str!("../mira.example.toml");
        assert!(!example.contains("voice-transcribe-runtime"));
        assert!(!example.contains("tts-venv"));
        let cfg = MiraConfig::from_toml_str(example).expect("example config must parse");
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert_eq!(cfg.server.port, 8003);
        assert_eq!(cfg.llm.models_root, "~/models");
        assert_eq!(cfg.llm.hf_cache, "~/.cache/huggingface/hub");
        assert_eq!(cfg.llm.max_hot, 2);
        assert!(!cfg.voice.tts.enabled);
        assert!(!cfg.voice.asr.enabled);
        assert!(cfg.nodes.contains_key("wsl_cuda"));
        assert!(cfg.nodes.contains_key("colab"));
    }

    #[test]
    fn default_config_binds_loopback() {
        let cfg = MiraConfig::default();
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert_eq!(cfg.server.port, 8003);
        assert_eq!(cfg.llm.engine, "splash");
        assert_eq!(cfg.llm.hf_cache, "~/.cache/huggingface/hub");
        assert!((cfg.voice.tts.default_temperature - 0.78).abs() < 1e-6);
        assert_eq!(cfg.voice.tts.default_model, "qwen3-tts");
        assert!(cfg.voice.tts.moss_model_dir.is_empty());
        assert!(cfg.voice.tts.moss_default_ref_audio.is_empty());
        assert!(cfg.voice.tts.voxcpm2_model_dir.is_empty());
    }

    #[test]
    fn generates_random_local_api_key_and_init_config() {
        let k1 = generate_local_api_key();
        let k2 = generate_local_api_key();
        assert_ne!(k1, k2);
        for key in [&k1, &k2] {
            assert!(key.starts_with("mira-"), "unexpected prefix: {key}");
            let suffix = key.strip_prefix("mira-").unwrap();
            assert_eq!(suffix.len(), 24, "expected 24 hex chars: {key}");
            assert!(
                suffix
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "expected lowercase hex: {key}"
            );
        }

        let rendered = render_init_config(&k1);
        assert!(!rendered.contains("change-me-local-token"));
        assert!(!rendered.contains("voice-transcribe-runtime"));
        assert!(!rendered.contains("tts-venv"));
        let cfg = MiraConfig::from_toml_str(&rendered).expect("rendered init-config must parse");
        assert_eq!(cfg.server.api_key, k1);
        assert!(!cfg.voice.tts.enabled);
        assert!(!cfg.voice.asr.enabled);
        assert_eq!(cfg.llm.models_root, "~/models");
        assert_eq!(cfg.llm.hf_cache, "~/.cache/huggingface/hub");
    }

    #[test]
    fn resolve_workers_dir_extracts_embedded_workers_in_isolated_dir() {
        let root = std::env::temp_dir().join(format!("mira-cfg-workers-{}", Uuid::new_v4()));
        let fake_bin = root.join("bin").join("mira");
        let fake_cwd = root.join("workdir");
        let data_dir = root.join("data");
        fs::create_dir_all(fake_bin.parent().unwrap()).unwrap();
        fs::create_dir_all(&fake_cwd).unwrap();

        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = data_dir.to_string_lossy().into_owned();

        // 1) Isolated standalone binary with no sibling workers -> extracts embedded workers into data_dir/workers.
        let resolved = cfg.resolve_workers_dir_with(Some(&fake_bin), Some(&fake_cwd));
        assert_eq!(resolved, data_dir.join("workers"));
        assert!(resolved.join("tts_worker.py").is_file());
        assert!(resolved.join("asr_worker.py").is_file());
        assert!(resolved.join("mac_mlx_runner.py").is_file());
        assert!(resolved.join("wsl_comfy_h3.py").is_file());
        assert!(resolved.join("wsl_cuda_runner.py").is_file());

        // 2) Bundled macOS app layout (Contents/Helpers/mira -> Contents/Resources/workers).
        let app_helpers_bin = root
            .join("Mira.app")
            .join("Contents")
            .join("Helpers")
            .join("mira");
        let app_resources_workers = root
            .join("Mira.app")
            .join("Contents")
            .join("Resources")
            .join("workers");
        fs::create_dir_all(app_helpers_bin.parent().unwrap()).unwrap();
        fs::create_dir_all(&app_resources_workers).unwrap();
        fs::write(app_resources_workers.join("tts_worker.py"), "# bundled\n").unwrap();

        let from_bundle = cfg.resolve_workers_dir_with(Some(&app_helpers_bin), Some(&fake_cwd));
        assert_eq!(from_bundle, app_resources_workers);

        // 3) Untrusted cwd ancestor containing workers/ (without Cargo.toml) MUST NOT hijack embedded workers.
        let untrusted_workers = root.join("workers");
        fs::create_dir_all(&untrusted_workers).unwrap();
        fs::write(untrusted_workers.join("tts_worker.py"), "# hijacked\n").unwrap();
        let nested_cwd = root.join("nested").join("workdir");
        fs::create_dir_all(&nested_cwd).unwrap();
        let isolated_against_hijack =
            cfg.resolve_workers_dir_with(Some(&fake_bin), Some(&nested_cwd));
        assert_eq!(isolated_against_hijack, data_dir.join("workers"));

        // 4) Explicit [storage].workers_dir takes highest precedence when it exists.
        let custom_dir = root.join("custom-workers");
        fs::create_dir_all(&custom_dir).unwrap();
        cfg.storage.workers_dir = Some(custom_dir.to_string_lossy().into_owned());
        let from_custom = cfg.resolve_workers_dir_with(Some(&app_helpers_bin), Some(&fake_cwd));
        assert_eq!(from_custom, custom_dir);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parses_human_durations() {
        assert_eq!(parse_duration_secs("10m", 60), 600);
        assert_eq!(parse_duration_secs("3m", 60), 180);
        assert_eq!(parse_duration_secs("45s", 60), 45);
        assert_eq!(parse_duration_secs("2h", 60), 7200);
        assert_eq!(parse_duration_secs("0", 60), 0);
        assert_eq!(parse_duration_secs("bad", 99), 99);
    }

    #[test]
    fn ignores_removed_legacy_toml_keys_cleanly() {
        let legacy = r#"
[server]
host = "127.0.0.1"
port = 8003
api_key = "legacy-key"
max_concurrent_wsl_jobs = 2

[nodes.colab]
enabled = false
kind = "colab-gate"
base_url = "http://127.0.0.1:18788"
idle_unload_secs = 600
"#;
        let cfg = MiraConfig::from_toml_str(legacy)
            .expect("legacy mira.toml with removed ghost keys must still parse");
        assert_eq!(cfg.server.api_key, "legacy-key");
        assert!(cfg.nodes.contains_key("colab"));
    }

    #[test]
    fn parses_optional_splash_182_llm_fields_and_persists_gpu_share_preserving_other_sections() {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("mira-cfg-gpu-share-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");

        let initial = r#"
[server]
host = "127.0.0.1"
port = 8003
api_key = "test-preserve-key"

[llm]
max_hot = 2
pinned_models = ["incoai/Qwen4-35B-A3B-Splash"]
kv_format = "nvfp4"
activations = "bf16"

[nodes.wsl_cuda]
enabled = true
kind = "ssh-ephemeral-cuda"
ssh_host = "my-gpu"
"#;
        fs::write(&cfg_path, initial).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&cfg_path, fs::Permissions::from_mode(0o600)).unwrap();

        let cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(cfg.llm.kv_format.as_deref(), Some("nvfp4"));
        assert_eq!(cfg.llm.activations.as_deref(), Some("bf16"));
        assert_eq!(cfg.llm.gpu_share, None);

        // Out-of-range gpu_share must fail cleanly without modifying disk.
        assert!(cfg.persist_llm_gpu_share(&cfg_path, 49).is_err());
        assert!(cfg.persist_llm_gpu_share(&cfg_path, 101).is_err());

        // Valid gpu_share persists atomically and preserves every other key & section.
        cfg.persist_llm_gpu_share(&cfg_path, 75).unwrap();
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o077,
            0
        );
        let reloaded = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(reloaded.llm.gpu_share, Some(75));
        assert_eq!(reloaded.llm.kv_format.as_deref(), Some("nvfp4"));
        assert_eq!(reloaded.llm.activations.as_deref(), Some("bf16"));
        assert_eq!(
            reloaded.llm.pinned_models,
            vec!["incoai/Qwen4-35B-A3B-Splash".to_string()]
        );
        assert_eq!(reloaded.server.api_key, "test-preserve-key");
        assert!(reloaded.nodes.contains_key("wsl_cuda"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_optional_asr_streaming_fields_with_defaults_clamping_and_validation() {
        let default_cfg = MiraConfig::from_toml_str(
            r#"
[voice.asr]
enabled = true
python_bin = "/usr/bin/python3"
model_id = "~/models/Qwen3-ASR-1.7B-4bit"
"#,
        )
        .expect("existing [voice.asr] without streaming fields must parse cleanly");
        assert_eq!(default_cfg.voice.asr.streaming_backend, "auto");
        assert_eq!(default_cfg.voice.asr.streaming_model_dir, "");
        assert_eq!(default_cfg.voice.asr.streaming_threads, 4);

        let sherpa_low = MiraConfig::from_toml_str(
            r#"
[voice.asr]
enabled = true
streaming_backend = "sherpa-onnx"
streaming_model_dir = "~/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
streaming_threads = 0
"#,
        )
        .expect("sherpa-onnx streaming config must parse");
        assert_eq!(sherpa_low.voice.asr.streaming_backend, "sherpa-onnx");
        assert_eq!(
            sherpa_low.voice.asr.streaming_model_dir,
            "~/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
        );
        assert_eq!(sherpa_low.voice.asr.streaming_threads, 1);

        let qwen_high = MiraConfig::from_toml_str(
            r#"
[voice.asr]
streaming_backend = "qwen3-asr"
streaming_threads = 64
"#,
        )
        .expect("qwen3-asr streaming config must parse");
        assert_eq!(qwen_high.voice.asr.streaming_backend, "qwen3-asr");
        assert_eq!(qwen_high.voice.asr.streaming_threads, 16);

        let bad = MiraConfig::from_toml_str(
            r#"
[voice.asr]
streaming_backend = "unsupported-cloud"
"#,
        );
        assert!(bad.is_err(), "unknown streaming_backend must be rejected");
    }

    #[test]
    fn parses_optional_model_center_llm_fields_and_persists_default_model() {
        let dir = std::env::temp_dir().join(format!("mira-cfg-mmproj-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");

        let raw = r#"
[server]
api_key = "keep-me"

[llm]
shared_mmproj = false
managed_roots = ["~/extra-models"]

[llm.mmproj_overrides]
"mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K" = "none"
"#;
        fs::write(&cfg_path, raw).unwrap();
        let cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(cfg.llm.shared_mmproj, Some(false));
        assert_eq!(cfg.llm.managed_roots, vec!["~/extra-models".to_string()]);
        assert_eq!(
            cfg.llm
                .mmproj_overrides
                .get("mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K")
                .map(String::as_str),
            Some("none")
        );

        assert!(cfg.persist_default_model(&cfg_path, "   ").is_err());
        cfg.persist_default_model(
            &cfg_path,
            "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K",
        )
        .unwrap();
        let reloaded = MiraConfig::load_or_default(&cfg_path).unwrap();
        assert_eq!(
            reloaded.llm.default_model.as_deref(),
            Some("mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K")
        );
        assert_eq!(reloaded.server.api_key, "keep-me");
        assert_eq!(reloaded.llm.shared_mmproj, Some(false));

        let _ = fs::remove_dir_all(&dir);
    }
}
