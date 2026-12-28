use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tracing::warn;

use super::runner::WslRunner;
use super::ssh::{shell_quote, ssh_command};

pub const MAX_CUSTOM_LORAS: usize = 3;
const LORA_CACHE_TTL: Duration = Duration::from_secs(60);
const DEFAULT_COMFY_LORAS_DIR: &str = "~/.cache/mira/comfyui-h3/ComfyUI/models/loras";

fn default_lora_scale() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoraSpec {
    pub name: String,
    #[serde(default = "default_lora_scale")]
    pub scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteLoraEntry {
    pub id: String,
    pub filename: String,
    pub scope: String,
    pub title: String,
    pub size_bytes: u64,
    pub size_mb: f64,
    pub mtime: i64,
    #[serde(default)]
    pub trigger_words: Vec<String>,
    #[serde(default = "default_lora_scale")]
    pub recommended_scale: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteLoraReport {
    pub node: String,
    pub loras_dir: String,
    pub loras: Vec<RemoteLoraEntry>,
    pub cached: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated: Option<String>,
    pub offline: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

type LoraCacheMap = HashMap<(usize, String), (Instant, RemoteLoraReport)>;

fn lora_cache_store() -> &'static RwLock<LoraCacheMap> {
    static STORE: OnceLock<RwLock<LoraCacheMap>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HashMap::new()))
}

const REMOTE_SCAN_LORAS_PY: &str = r#"import json, os, stat, sys
from pathlib import Path

root = Path(os.path.expanduser(sys.argv[1]))
INTERNAL_PREFIXES = (
    "minimax_h3_fl2v_turbo_",
    "minimax_h3_ref2v_turbo_",
)

items = []
if root.is_dir():
    def walk(cur):
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.name.startswith("."):
                        continue
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISLNK(info.st_mode):
                        continue
                    p = Path(entry.path)
                    if stat.S_ISDIR(info.st_mode):
                        walk(p)
                    elif stat.S_ISREG(info.st_mode) and entry.name.lower().endswith(".safetensors"):
                        low_name = entry.name.lower()
                        if any(low_name.startswith(pref) for pref in INTERNAL_PREFIXES):
                            continue
                        rel = p.relative_to(root).as_posix()
                        parts = rel.split("/")
                        scope = parts[0] if len(parts) > 1 else "general"
                        title = p.stem
                        triggers = []
                        rec_scale = 1.0
                        source_repo = None
                        meta_path = p.with_suffix(".meta.json")
                        if meta_path.is_file():
                            try:
                                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                                if isinstance(meta, dict):
                                    if isinstance(meta.get("title"), str) and meta["title"].strip():
                                        title = meta["title"].strip()
                                    if isinstance(meta.get("scope"), str) and meta["scope"].strip():
                                        scope = meta["scope"].strip()
                                    tw = meta.get("trigger_words")
                                    if isinstance(tw, list):
                                        triggers = [str(x).strip() for x in tw if str(x).strip()]
                                    rs = meta.get("recommended_scale")
                                    if isinstance(rs, (int, float)):
                                        rec_scale = max(-2.0, min(2.0, float(rs)))
                                    sr = meta.get("source_repo")
                                    if isinstance(sr, str) and sr.strip():
                                        source_repo = sr.strip()
                            except Exception:
                                pass
                        items.append({
                            "id": rel,
                            "filename": entry.name,
                            "scope": scope,
                            "title": title,
                            "size_bytes": info.st_size,
                            "size_mb": round(info.st_size / (1024 * 1024), 1),
                            "mtime": int(info.st_mtime),
                            "trigger_words": triggers,
                            "recommended_scale": rec_scale,
                            "source_repo": source_repo,
                        })
        except OSError:
            pass
    walk(root)

items.sort(key=lambda x: (x["scope"].lower(), x["title"].lower(), x["filename"].lower()))
print(json.dumps({"loras_dir": str(root), "loras": items}, ensure_ascii=False))
"#;

pub fn validate_lora_name(raw: &str) -> Result<String> {
    let cleaned = raw.trim().replace('\\', "/");
    if cleaned.is_empty() {
        return Err(anyhow!("LoRA name cannot be empty"));
    }
    if cleaned.contains('\0') {
        return Err(anyhow!("invalid LoRA name: null byte is not allowed"));
    }
    if cleaned.starts_with('/') || cleaned.starts_with('~') {
        return Err(anyhow!(
            "invalid LoRA name '{raw}': absolute paths are not allowed"
        ));
    }
    let parts: Vec<&str> = cleaned.split('/').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() || parts.iter().any(|&p| p == "." || p == "..") {
        return Err(anyhow!(
            "invalid LoRA name '{raw}': path traversal is not allowed"
        ));
    }
    Ok(parts.join("/"))
}

/// Normalize structured `loras` array or legacy `lora` string (`a.safetensors:0.8,b.safetensors:1.0`).
/// Validates every path component and clamps scales to `[-2.0, 2.0]` at the API boundary.
pub fn normalize_requested_loras(
    legacy_lora: Option<&str>,
    legacy_scale: f32,
    structured: &[LoraSpec],
) -> Result<Vec<LoraSpec>> {
    let default_scale = if legacy_scale.is_finite() {
        legacy_scale.clamp(-2.0, 2.0)
    } else {
        1.0
    };

    let mut out: Vec<LoraSpec> = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    fn push_one(
        out: &mut Vec<LoraSpec>,
        seen: &mut Vec<String>,
        raw_name: &str,
        raw_scale: f32,
    ) -> Result<()> {
        let name = validate_lora_name(raw_name)?;
        if out.len() >= MAX_CUSTOM_LORAS {
            return Err(anyhow!(
                "at most {MAX_CUSTOM_LORAS} LoRAs can be stacked in a single request"
            ));
        }
        let low = name.to_ascii_lowercase();
        if seen.contains(&low) {
            return Ok(());
        }
        if !raw_scale.is_finite() {
            return Err(anyhow!("invalid LoRA scale for '{name}': must be finite"));
        }
        seen.push(low);
        out.push(LoraSpec {
            name,
            scale: (raw_scale.clamp(-2.0, 2.0) * 1000.0).round() / 1000.0,
        });
        Ok(())
    }

    if !structured.is_empty() {
        for item in structured {
            if item.name.trim().is_empty() {
                continue;
            }
            push_one(&mut out, &mut seen, &item.name, item.scale)?;
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }

    let Some(raw) = legacy_lora.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    for part in raw.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let (name_part, scale_val) = if let Some((head, tail)) = token.rsplit_once(':') {
            if let Ok(parsed) = tail.trim().parse::<f32>() {
                (head.trim(), parsed)
            } else {
                (token, default_scale)
            }
        } else {
            (token, default_scale)
        };
        push_one(&mut out, &mut seen, name_part, scale_val)?;
    }
    Ok(out)
}

pub fn format_lora_summary(loras: &[LoraSpec]) -> String {
    match loras {
        [] => String::new(),
        [only] => only.name.clone(),
        many => many
            .iter()
            .map(|item| format!("{}:{}", item.name, item.scale))
            .collect::<Vec<_>>()
            .join(", "),
    }
}

/// Neutral scope matching between a model ID and a disk subfolder (`h3-image`, `h3-video`, `h3-ref2v`, `sulphur-3`, etc.).
/// Used only for default ordering/highlighting — never restricts the user from selecting any LoRA.
pub fn matches_model_scope(scope: &str, model_hint: &str) -> bool {
    let sc = scope.trim().to_ascii_lowercase();
    let m = model_hint.trim().to_ascii_lowercase();
    if m.is_empty() || sc.is_empty() || sc == "general" || sc == "shared" {
        return true;
    }
    if m.contains("noctq")
        || m.contains("noct-q")
        || m.contains("qwen-image-2.1")
        || m.contains("qwen_image_2.1")
    {
        return sc == "qwen-image-2.1" || sc == "noctq" || sc == "image";
    }
    if m.contains("minimax-h3-image") || m.contains("h3-image") {
        return sc == "h3-image" || sc == "image";
    }
    if m.contains("ref2v") || m.contains("r2v") {
        return sc == "h3-ref2v" || sc == "ref2v" || sc == "h3-video";
    }
    if m.contains("sulphur") {
        return sc == "sulphur-3" || sc == "sulphur" || sc == "h3-video";
    }
    if m.contains("minimax-h3") || m.contains("h3-video") {
        return sc == "h3-video" || sc == "video";
    }
    // Generic subfolder matching for future models (e.g. `qwen-image-2.1`, `wan2.2`, `z-image`)
    let norm_m = Path::new(&m)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&m);
    norm_m.contains(&sc) || sc.contains(norm_m)
}

#[derive(Deserialize)]
struct RawScanPayload {
    loras_dir: String,
    loras: Vec<RemoteLoraEntry>,
}

impl WslRunner {
    fn lora_cache_key(&self, node_id: &str) -> (usize, String) {
        (Arc::as_ptr(&self.config) as usize, node_id.to_string())
    }

    pub async fn list_loras_for_node(
        &self,
        node_id: Option<&str>,
        refresh: bool,
    ) -> Result<RemoteLoraReport> {
        let (resolved_id, _cfg, host) = self.require_cfg_for(node_id)?;
        let cache_key = self.lora_cache_key(&resolved_id);

        if !refresh
            && let Some((ts, cached)) = lora_cache_store().read().unwrap().get(&cache_key).cloned()
            && ts.elapsed() < LORA_CACHE_TTL
        {
            let mut hit = cached;
            hit.cached = true;
            return Ok(hit);
        }

        let remote_cmd = format!(
            "python3 -c {} {}",
            shell_quote(REMOTE_SCAN_LORAS_PY),
            shell_quote(DEFAULT_COMFY_LORAS_DIR),
        );
        let output = ssh_command(&host, 10, &remote_cmd)
            .output()
            .await
            .with_context(|| format!("SSH LoRA scan failed on node '{resolved_id}'"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            warn!(node = %resolved_id, %stderr, "remote LoRA directory scan failed");
            if let Some((_, mut stale)) =
                lora_cache_store().read().unwrap().get(&cache_key).cloned()
            {
                stale.cached = true;
                stale.offline = true;
                stale.error = Some(stderr);
                return Ok(stale);
            }
            return Ok(RemoteLoraReport {
                node: resolved_id,
                loras_dir: DEFAULT_COMFY_LORAS_DIR.to_string(),
                loras: Vec::new(),
                cached: false,
                last_updated: None,
                offline: true,
                error: Some(if stderr.is_empty() {
                    "remote SSH node unreachable".to_string()
                } else {
                    stderr
                }),
            });
        }

        let parsed: RawScanPayload = serde_json::from_slice(&output.stdout)
            .context("failed to parse remote LoRA scan JSON")?;
        let report = RemoteLoraReport {
            node: resolved_id,
            loras_dir: parsed.loras_dir,
            loras: parsed.loras,
            cached: false,
            last_updated: Some(Utc::now().to_rfc3339()),
            offline: false,
            error: None,
        };
        lora_cache_store()
            .write()
            .unwrap()
            .insert(cache_key, (Instant::now(), report.clone()));
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noctq_v4_lora_scope_isolates_from_h3_loras() {
        assert!(matches_model_scope("qwen-image-2.1", "wsl/noctq-v4"));
        assert!(matches_model_scope("noctq", "wsl/noctq-v4"));
        assert!(matches_model_scope("image", "wsl/noctq-v4"));
        assert!(!matches_model_scope("h3-image", "wsl/noctq-v4"));
        assert!(!matches_model_scope("h3-video", "wsl/noctq-v4"));
        assert!(!matches_model_scope(
            "qwen-image-2.1",
            "wsl/minimax-h3-image"
        ));
    }

    #[test]
    fn normalizes_single_and_stacked_lora_strings() {
        let single = normalize_requested_loras(
            Some("h3-image/H3_Image_Fidelity_E10.safetensors"),
            0.85,
            &[],
        )
        .unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].name, "h3-image/H3_Image_Fidelity_E10.safetensors");
        assert!((single[0].scale - 0.85).abs() < 1e-4);

        let stacked = normalize_requested_loras(
            Some("h3-video/M3_Unlocked_V3.2_B.safetensors:0.9, h3-video/minimax-jav-voice-v2.safetensors:0.7"),
            1.0,
            &[],
        )
        .unwrap();
        assert_eq!(stacked.len(), 2);
        assert_eq!(stacked[0].name, "h3-video/M3_Unlocked_V3.2_B.safetensors");
        assert!((stacked[0].scale - 0.9).abs() < 1e-4);
        assert_eq!(stacked[1].name, "h3-video/minimax-jav-voice-v2.safetensors");
        assert!((stacked[1].scale - 0.7).abs() < 1e-4);
    }

    #[test]
    fn rejects_path_traversal_and_overflow() {
        assert!(normalize_requested_loras(Some("../secret.safetensors"), 1.0, &[]).is_err());
        assert!(normalize_requested_loras(Some("/etc/passwd"), 1.0, &[]).is_err());
        assert!(normalize_requested_loras(Some("a,b,c,d"), 1.0, &[]).is_err());
    }

    #[test]
    fn matches_model_scopes_neutrally() {
        assert!(matches_model_scope("h3-image", "wsl/minimax-h3-image"));
        assert!(!matches_model_scope("h3-video", "wsl/minimax-h3-image"));
        assert!(matches_model_scope("h3-ref2v", "wsl/minimax-h3-ref2v"));
        assert!(matches_model_scope("h3-video", "wsl/minimax-h3-video"));
        assert!(matches_model_scope("general", "wsl/minimax-h3-image"));
    }
}
