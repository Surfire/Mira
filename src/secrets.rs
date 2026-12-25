use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Default, Serialize, Deserialize)]
struct SecretsFileV1 {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    providers: HashMap<String, String>,
}

fn default_version() -> u32 {
    1
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SecretsFileCompat {
    Versioned(SecretsFileV1),
    Flat(HashMap<String, String>),
}

/// Dedicated local secrets store (`~/.config/mira/secrets.json` or `<config_dir>/secrets.json`).
///
/// Security & hot-path invariants:
/// - Cloud API keys are NEVER written to `mira.toml`, NEVER logged, and NEVER returned unmasked.
/// - Disk persistence uses atomic temp-file write + `sync_all` + rename with strict `0o600` Unix permissions.
/// - All proxy and HTTP read paths consult the in-memory `RwLock<HashMap<String, String>>` cache with **0 disk I/O**.
#[derive(Clone)]
pub struct SecretsStore {
    path: PathBuf,
    cache: Arc<RwLock<HashMap<String, String>>>,
    write_lock: Arc<Mutex<()>>,
}

impl fmt::Debug for SecretsStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<String> = self.cache.read().keys().cloned().collect();
        f.debug_struct("SecretsStore")
            .field("path", &self.path)
            .field("configured_providers", &keys)
            .finish()
    }
}

pub fn default_secrets_path() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".config").join("mira").join("secrets.json")
}

/// Mask an API key for UI/API display (`sk-...xxxx`), never exposing raw secret material.
pub fn mask_api_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = trimmed.chars().collect();
    let len = chars.len();
    if len <= 6 {
        return "••••".to_string();
    }
    if len <= 10 {
        let suffix: String = chars[len - 2..].iter().collect();
        return format!("•••{suffix}");
    }
    let last4: String = chars[len - 4..].iter().collect();
    if trimmed.starts_with("sk-") {
        format!("sk-...{last4}")
    } else {
        let first3: String = chars[..3].iter().collect();
        format!("{first3}...{last4}")
    }
}

fn normalize_provider_key(provider_id: &str) -> Result<String> {
    let id = provider_id.trim().to_ascii_lowercase();
    if id.is_empty() || id.len() > 64 {
        return Err(anyhow!("provider id must be 1..=64 ASCII characters"));
    }
    if !id
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
    {
        return Err(anyhow!("provider id contains invalid characters"));
    }
    Ok(id)
}

pub fn validate_secret_value(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("API key must not be empty"));
    }
    if trimmed.len() > 4096 {
        return Err(anyhow!("API key exceeds maximum length"));
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err(anyhow!("API key must not contain control characters"));
    }
    Ok(trimmed.to_string())
}

impl SecretsStore {
    pub fn path_for_config(config_path: &Path) -> PathBuf {
        config_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.join("secrets.json"))
            .unwrap_or_else(default_secrets_path)
    }

    pub fn load_for_config(config_path: &Path) -> Result<Arc<Self>> {
        Self::load(Self::path_for_config(config_path))
    }

    pub fn empty(path: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            path,
            cache: Arc::new(RwLock::new(HashMap::new())),
            write_lock: Arc::new(Mutex::new(())),
        })
    }

    /// Load secrets for `config_path`; if `secrets.json` is malformed or unreadable,
    /// log a warning (without exposing content) and start with an empty secrets cache
    /// so local inference boot is never blocked by cloud config corruption.
    pub fn load_or_empty_for_config(config_path: &Path) -> Arc<Self> {
        let path = Self::path_for_config(config_path);
        match Self::load(path.clone()) {
            Ok(store) => store,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to load secrets.json; starting with empty cloud secrets cache"
                );
                Self::empty(path)
            }
        }
    }

    pub fn load(path: PathBuf) -> Result<Arc<Self>> {
        let mut map = HashMap::new();
        if path.exists() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = fs::metadata(&path)
                    && (meta.permissions().mode() & 0o077) != 0
                {
                    let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
                }
            }
            let raw = fs::read_to_string(&path)
                .with_context(|| format!("failed to read secrets store at {}", path.display()))?;
            if !raw.trim().is_empty() {
                let parsed: SecretsFileCompat = serde_json::from_str(&raw).with_context(|| {
                    format!("failed to parse secrets JSON at {}", path.display())
                })?;
                let entries = match parsed {
                    SecretsFileCompat::Versioned(v1) => v1.providers,
                    SecretsFileCompat::Flat(flat) => flat,
                };
                for (k, v) in entries {
                    let clean_k = k.trim().to_ascii_lowercase();
                    let clean_v = v.trim().to_string();
                    if !clean_k.is_empty()
                        && !clean_v.is_empty()
                        && !clean_v.chars().any(|c| c.is_control())
                    {
                        map.insert(clean_k, clean_v);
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

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Zero-I/O in-memory lookup for proxy forwarding.
    #[inline]
    pub fn get(&self, provider_id: &str) -> Option<String> {
        let key = provider_id.trim().to_ascii_lowercase();
        if key.is_empty() {
            return None;
        }
        self.cache.read().get(&key).cloned()
    }

    /// Zero-I/O check returning `(has_api_key, masked_api_key)`.
    #[inline]
    pub fn status(&self, provider_id: &str) -> (bool, Option<String>) {
        match self.get(provider_id) {
            Some(secret) if !secret.is_empty() => (true, Some(mask_api_key(&secret))),
            _ => (false, None),
        }
    }

    pub fn set(&self, provider_id: &str, api_key: &str) -> Result<()> {
        let id = normalize_provider_key(provider_id)?;
        let secret = validate_secret_value(api_key)?;

        let _guard = self.write_lock.lock();
        let mut next = self.cache.read().clone();
        next.insert(id, secret);
        Self::write_atomic(&self.path, &next)?;
        *self.cache.write() = next;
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

    fn write_atomic(path: &Path, providers: &HashMap<String, String>) -> Result<()> {
        let payload = SecretsFileV1 {
            version: 1,
            providers: providers.clone(),
        };
        let mut serialized =
            serde_json::to_vec_pretty(&payload).context("failed to encode secrets.json")?;
        serialized.push(b'\n');

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create secrets dir {}", parent.display()))?;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("secrets.json");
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
            format!("failed to create temp secrets file {}", tmp_path.display())
        })?;

        let res = (|| -> Result<()> {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))
                    .context("failed to enforce 0600 permissions on secrets temp file")?;
            }
            file.write_all(&serialized)
                .context("failed to write temp secrets file")?;
            file.sync_all()
                .context("failed to sync temp secrets file")?;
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

        if res.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_api_keys_without_exposing_raw_secrets() {
        assert_eq!(mask_api_key(""), "");
        assert_eq!(mask_api_key("short"), "••••");
        assert_eq!(mask_api_key("123456"), "••••");
        assert_eq!(mask_api_key("123456789"), "•••89");
        assert_eq!(mask_api_key("sk-test-1234567890abcd"), "sk-...abcd");
        assert_eq!(mask_api_key("gsk_test_abcdefghijk9876"), "gsk...9876");
    }

    #[test]
    fn secrets_store_enforces_0600_atomic_persistence_isolation_and_redacted_debug() {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;

        let dir_a = std::env::temp_dir().join(format!("mira-secrets-a-{}", Uuid::new_v4()));
        let dir_b = std::env::temp_dir().join(format!("mira-secrets-b-{}", Uuid::new_v4()));
        let cfg_a = dir_a.join("mira.toml");
        let cfg_b = dir_b.join("mira.toml");

        let store_a = SecretsStore::load_for_config(&cfg_a).unwrap();
        let store_b = SecretsStore::load_for_config(&cfg_b).unwrap();
        assert_eq!(store_a.path(), dir_a.join("secrets.json").as_path());
        assert_eq!(store_b.path(), dir_b.join("secrets.json").as_path());

        assert_eq!(store_a.status("deepseek"), (false, None));
        assert!(store_a.set("deepseek", "   ").is_err());
        assert!(store_a.set("deepseek", "sk-bad\r\ninject: 1").is_err());

        let raw_secret = "sk-test-deepseek-secret-9988";
        store_a.set("DeepSeek", raw_secret).unwrap();
        assert_eq!(store_a.get("deepseek").as_deref(), Some(raw_secret));
        assert_eq!(
            store_a.status("DEEPSEEK"),
            (true, Some("sk-...9988".to_string()))
        );
        // Complete isolation across config directories
        assert_eq!(store_b.get("deepseek"), None);

        // Debug output must never leak the raw secret
        let dbg = format!("{store_a:?}");
        assert!(!dbg.contains(raw_secret));
        assert!(dbg.contains("deepseek"));

        #[cfg(unix)]
        {
            let mode = fs::metadata(store_a.path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "secrets.json must enforce strict 0600 mode");
        }

        // Reload from disk preserves secret cleanly
        let reloaded = SecretsStore::load_for_config(&cfg_a).unwrap();
        assert_eq!(reloaded.get("deepseek").as_deref(), Some(raw_secret));

        // Removal persists atomically
        assert!(reloaded.remove("deepseek").unwrap());
        assert_eq!(reloaded.get("deepseek"), None);
        let after_rm = SecretsStore::load_for_config(&cfg_a).unwrap();
        assert_eq!(after_rm.get("deepseek"), None);

        // Malformed secrets.json degrades gracefully in load_or_empty_for_config without crashing boot
        fs::write(dir_a.join("secrets.json"), "{ invalid json").unwrap();
        assert!(SecretsStore::load_for_config(&cfg_a).is_err());
        let degraded = SecretsStore::load_or_empty_for_config(&cfg_a);
        assert_eq!(degraded.get("deepseek"), None);

        let _ = fs::remove_dir_all(&dir_a);
        let _ = fs::remove_dir_all(&dir_b);
    }
}
