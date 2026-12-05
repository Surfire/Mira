use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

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
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            python_bin: String::new(),
            model_id: String::new(),
            idle_unload: default_idle_release(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    #[serde(default)]
    pub enabled: bool,
    pub kind: String,
    #[serde(default)]
    pub ssh_host: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model_cache_dir: Option<String>,
    #[serde(default)]
    pub model_cache_max_gb: Option<u64>,
    #[serde(default)]
    pub idle_ttl: Option<String>,
    #[serde(default)]
    pub hf_endpoint: Option<String>,
    #[serde(default)]
    pub fallback_node: Option<String>,
    #[serde(default)]
    pub uv_bin: Option<String>,
    #[serde(default)]
    pub nvidia_smi_bin: Option<String>,
    #[serde(default)]
    pub default_image_model: Option<String>,
    #[serde(default)]
    pub default_video_model: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoutingConfig {
    #[serde(default)]
    pub image_default: Vec<String>,
    #[serde(default)]
    pub video_default: Vec<String>,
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
    "~/models/huggingface/hub".to_string()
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
    0.55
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
        }
    }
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
        if let Some(custom) = &self.storage.workers_dir {
            return expand_tilde(custom);
        }
        if let Ok(exe) = std::env::current_exe() {
            for ancestor in exe.ancestors().skip(1) {
                let candidate = ancestor.join("workers");
                if candidate.is_dir() {
                    return candidate;
                }
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            let candidate = cwd.join("workers");
            if candidate.is_dir() {
                return candidate;
            }
        }
        expand_tilde(&self.storage.data_dir).join("workers")
    }

    pub fn ensure_storage_dirs(&self) -> Result<()> {
        for raw in [
            &self.storage.data_dir,
            &self.storage.outputs_dir,
            &self.storage.voices_dir,
        ] {
            fs::create_dir_all(expand_tilde(raw))?;
        }
        if let Some(parent) = expand_tilde(&self.storage.ledger_db).parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_config_cleanly() {
        let example = include_str!("../mira.example.toml");
        let cfg = MiraConfig::from_toml_str(example).expect("example config must parse");
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert_eq!(cfg.server.port, 8003);
        assert_eq!(cfg.llm.max_hot, 2);
        assert!(cfg.nodes.contains_key("wsl_cuda"));
        assert!(cfg.nodes.contains_key("colab"));
    }

    #[test]
    fn default_config_binds_loopback() {
        let cfg = MiraConfig::default();
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert_eq!(cfg.server.port, 8003);
        assert_eq!(cfg.llm.engine, "splash");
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
}
