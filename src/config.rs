use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    #[serde(default = "default_engine")]
    pub engine: String,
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
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VoiceConfig {
    #[serde(default)]
    pub tts: TtsConfig,
    #[serde(default)]
    pub asr: AsrConfig,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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
        }
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            engine: default_engine(),
            models_root: default_models_root(),
            hf_cache: default_hf_cache(),
            default_model: None,
            max_hot: default_max_hot(),
            idle_release: default_idle_release(),
            pinned_models: Vec::new(),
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
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_config_parses_cleanly() {
        let raw = include_str!("../mira.example.toml");
        let cfg = MiraConfig::from_toml_str(raw).expect("example config must parse");
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert_eq!(cfg.server.port, 8003);
        assert_eq!(cfg.llm.max_hot, 2);
        assert!(cfg.nodes.contains_key("wsl_cuda"));
        assert!(cfg.nodes.contains_key("colab"));
    }

    #[test]
    fn default_config_uses_loopback_and_max_hot_two() {
        let cfg = MiraConfig::default();
        assert_eq!(cfg.server.host, "127.0.0.1");
        assert_eq!(cfg.llm.max_hot, 2);
    }
}
