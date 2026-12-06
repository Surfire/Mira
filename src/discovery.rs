use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const SKIP_ROOT_DIRS: &[&str] = &[
    "huggingface",
    "omlx-cache",
    "omlx-logs",
    "omlx-serving",
    "synapse-omlx",
    "tts-bench-output",
    "tts-mlx-audio-venv",
    "type4me",
];

const SKIP_PREFIXES: &[&str] = &["omlx-splash-bench", "splash-eval"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_id: String,
    pub port: u16,
    pub service: String,
    pub family: String,
    pub model_dir: String,
    pub draft_dir: String,
    pub max_memory: String,
    pub extra_args: Vec<String>,
    pub weight_key: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedModel {
    pub path: String,
    pub reason: String,
}

#[derive(Debug, Clone, Default)]
pub struct DiscoveryResult {
    pub specs: BTreeMap<String, ModelSpec>,
    pub ordered_ids: Vec<String>,
    pub skipped: Vec<SkippedModel>,
}

struct FamilySpec {
    draft_repo_dir: &'static str,
    max_memory: &'static str,
    extra_args: &'static [&'static str],
}

fn known_by_basename(basename: &str) -> Option<(&'static str, u16, &'static str)> {
    match basename {
        "Qwen4-35B-A3B-4bit" => Some(("incoai/Qwen4-35B-A3B-Splash", 8007, "qwen4")),
        "Qwen4-35B-A3B-Uncensored-oQ4e-splash" => Some((
            "local/Qwen4-35B-A3B-Uncensored-Splash",
            8006,
            "qwen4uncensored",
        )),
        "Qwen3.8-27B-OS-Software-Heretic-v3-MLX-4bit-g64-affine" => {
            Some(("local/Qwen3.8-27B-Heretic-v3", 8005, "qwen38heretic"))
        }
        "Qwen3.8-27B-4bit" => Some(("incoai/Qwen3.8-27B-Splash", 8001, "qwen38")),
        "Qwen3.6-35B-A3B-4bit" => Some(("incoai/Qwen3.6-35B-A3B-Splash", 8004, "qwen36")),
        _ => None,
    }
}

fn family_spec(family: &str) -> Option<FamilySpec> {
    match family {
        "Qwen4-35B-A3B" => Some(FamilySpec {
            draft_repo_dir: "models--RadixArk--Qwen4-35B-A3B-Dflash2",
            max_memory: "52G",
            extra_args: &[
                "--ple-memory",
                "off",
                "--activations",
                "auto",
                "--weights",
                "auto",
            ],
        }),
        "Qwen3.8-27B" => Some(FamilySpec {
            draft_repo_dir: "models--incoai--Qwen3.8-27B-DFlash2",
            max_memory: "44G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Qwen3.6-35B-A3B" => Some(FamilySpec {
            draft_repo_dir: "models--incoai--Qwen3.6-35B-A3B-DFlash2",
            max_memory: "44G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Qwen3.5-122B-A10B" => Some(FamilySpec {
            draft_repo_dir: "models--incoai--Ornith-1.5-122B-DFlash2",
            max_memory: "96G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Flint" => Some(FamilySpec {
            draft_repo_dir: "models--incoai--Flint-DFlash2",
            max_memory: "44G",
            extra_args: &[],
        }),
        "Inkling-2-Mini" => Some(FamilySpec {
            draft_repo_dir: "models--incoai--Inkling-2-Mini-DFlash2",
            max_memory: "44G",
            extra_args: &[],
        }),
        _ => None,
    }
}

fn detect_family(config: &serde_json::Value) -> Option<&'static str> {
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
        _ => None,
    }
}

fn dir_mtime(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn find_draft_snapshot(hf_cache: &Path, repo_dir_name: &str) -> Option<String> {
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
        if !snap.join("config.json").is_file() {
            continue;
        }
        let has_weights = fs::read_dir(&snap)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .any(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors"));
        if has_weights {
            return Some(snap.to_string_lossy().into_owned());
        }
    }
    None
}

fn first_valid_weight(model_dir: &Path) -> Option<String> {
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

fn has_standard_tokenizer(model_dir: &Path) -> bool {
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

/// Scan local `models_root` and `hf_cache` for valid Splash-runnable models with matching DFlash2 drafts.
pub fn discover_models(models_root: &Path, hf_cache: &Path) -> DiscoveryResult {
    let mut raw_candidates: Vec<(String, PathBuf)> = Vec::new();

    if models_root.is_dir()
        && let Ok(entries) = fs::read_dir(models_root)
    {
        let mut owners: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        owners.sort();
        for owner_dir in owners {
            if !owner_dir.is_dir() {
                continue;
            }
            let Some(name) = owner_dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.')
                || SKIP_ROOT_DIRS.contains(&name)
                || SKIP_PREFIXES.iter().any(|p| name.starts_with(p))
            {
                continue;
            }
            if owner_dir.join("config.json").is_file() {
                raw_candidates.push((name.to_string(), owner_dir));
                continue;
            }
            if let Ok(sub_entries) = fs::read_dir(&owner_dir) {
                let mut children: Vec<PathBuf> = sub_entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .collect();
                children.sort();
                for model_dir in children {
                    if !model_dir.is_dir() {
                        continue;
                    }
                    let Some(mname) = model_dir.file_name().and_then(|n| n.to_str()) else {
                        continue;
                    };
                    if !mname.starts_with('.') {
                        raw_candidates.push((mname.to_string(), model_dir));
                    }
                }
            }
        }
    }

    if hf_cache.is_dir()
        && let Ok(entries) = fs::read_dir(hf_cache)
    {
        let mut repos: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        repos.sort();
        for repo_dir in repos {
            if !repo_dir.is_dir() {
                continue;
            }
            let Some(name) = repo_dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.starts_with("models--") || name.contains("DFlash") || name.contains("Dflash") {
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
                    let basename = if parts.len() == 3 { parts[2] } else { name };
                    raw_candidates.push((basename.to_string(), latest));
                }
            }
        }
    }

    let mut by_weight_key: HashMap<String, (u8, ModelSpec)> = HashMap::new();
    let mut skipped: Vec<SkippedModel> = Vec::new();
    let mut used_ports: HashSet<u16> = [8007, 8006, 8005, 8001, 8004].into_iter().collect();

    for (basename, model_dir) in raw_candidates {
        let cfg_path = model_dir.join("config.json");
        if !cfg_path.is_file() {
            continue;
        }
        let Some(weight_key) = first_valid_weight(&model_dir) else {
            skipped.push(SkippedModel {
                path: model_dir.to_string_lossy().into_owned(),
                reason: "no valid weights".to_string(),
            });
            continue;
        };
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
        let Some(draft_dir) = find_draft_snapshot(hf_cache, fspec.draft_repo_dir) else {
            skipped.push(SkippedModel {
                path: model_dir.to_string_lossy().into_owned(),
                reason: format!("missing DFlash2 draft ({})", fspec.draft_repo_dir),
            });
            continue;
        };
        if !has_standard_tokenizer(&model_dir) {
            skipped.push(SkippedModel {
                path: model_dir.to_string_lossy().into_owned(),
                reason: "missing standard tokenizer.json (or custom auto_map)".to_string(),
            });
            continue;
        }

        let dir_str = model_dir.to_string_lossy().into_owned();
        let (model_id, port, service, priority) =
            if let Some((id, port, svc)) = known_by_basename(&basename) {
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
        };

        let replace = by_weight_key
            .get(&weight_key)
            .map(|(prev_prio, _)| priority > *prev_prio)
            .unwrap_or(true);
        if replace {
            by_weight_key.insert(weight_key, (priority, spec));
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(res.skipped.len(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }
}
