use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

fn is_python_venv(dir: &Path) -> bool {
    dir.join("pyvenv.cfg").is_file()
        || dir.join("bin").join("python").exists()
        || dir.join("bin").join("python3").exists()
}

fn should_skip_root_dir(name: &str, path: &Path) -> bool {
    name.starts_with('.') || name == "huggingface" || is_python_venv(path)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_id: String,
    pub port: u16,
    pub service: String,
    pub family: String,
    pub model_dir: String,
    pub draft_dir: Option<String>,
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
    draft_repo_dirs: &'static [&'static str],
    max_memory: &'static str,
    extra_args: &'static [&'static str],
}

fn known_by_basename(basename: &str) -> Option<(&'static str, u16, &'static str)> {
    match basename {
        "Qwen4-35B-A3B-4bit" => Some(("incoai/Qwen4-35B-A3B-Splash", 8007, "qwen4")),
        "Qwen3.8-27B-4bit" => Some(("incoai/Qwen3.8-27B-Splash", 8001, "qwen38")),
        "Qwen3.6-35B-A3B-4bit" => Some(("incoai/Qwen3.6-35B-A3B-Splash", 8004, "qwen36")),
        _ => None,
    }
}

fn family_spec(family: &str) -> Option<FamilySpec> {
    match family {
        "Qwen4-35B-A3B" => Some(FamilySpec {
            draft_repo_dirs: &[
                "models--incoai--Qwen4-35B-A3B-DFlash2",
                "models--RadixArk--Qwen4-35B-A3B-Dflash2",
            ],
            max_memory: "52G",
            extra_args: &["--ple-memory", "off", "--weights", "auto"],
        }),
        "Qwen3.8-Flash-Next" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Qwen3.8-Flash-Next-DFlash2"],
            max_memory: "52G",
            extra_args: &["--ple-memory", "off", "--weights", "auto"],
        }),
        "Qwen3.8-27B" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Qwen3.8-27B-DFlash2"],
            max_memory: "44G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Qwen3.6-35B-A3B" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Qwen3.6-35B-A3B-DFlash2"],
            max_memory: "44G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Qwen3.5-122B-A10B" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Ornith-1.5-122B-DFlash2"],
            max_memory: "96G",
            extra_args: &["--activations", "auto", "--weights", "auto"],
        }),
        "Flint" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Flint-DFlash2"],
            max_memory: "44G",
            extra_args: &[],
        }),
        "Inkling-2-Mini" => Some(FamilySpec {
            draft_repo_dirs: &["models--incoai--Inkling-2-Mini-DFlash2"],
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
        "qwen4_exp" | "qwen4_exp_text" => Some("Qwen3.8-Flash-Next"),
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

fn is_valid_draft_dir(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .any(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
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
        if is_valid_draft_dir(&snap) {
            return Some(snap.to_string_lossy().into_owned());
        }
    }
    None
}

fn find_draft_in_caches(
    hf_caches: &[&Path],
    selection_drafts: &HashMap<String, String>,
    family: &str,
    repo_dir_names: &[&str],
) -> Option<String> {
    for repo_dir_name in repo_dir_names {
        for cache in hf_caches {
            if let Some(found) = find_draft_snapshot(cache, repo_dir_name) {
                return Some(found);
            }
        }
    }
    selection_drafts.get(family).cloned()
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

fn scan_model_root(root: &Path, raw_candidates: &mut Vec<(String, PathBuf)>) {
    if !root.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut owners: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    owners.sort();
    for owner_dir in owners {
        if !owner_dir.is_dir() {
            continue;
        }
        let Some(name) = owner_dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if should_skip_root_dir(name, &owner_dir) {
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
                if !model_dir.is_dir() || is_python_venv(&model_dir) {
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

fn scan_hf_cache(hf_cache: &Path, raw_candidates: &mut Vec<(String, PathBuf)>) {
    if !hf_cache.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(hf_cache) else {
        return;
    };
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

fn scan_splash_native_dir(
    splash_dir: &Path,
    raw_candidates: &mut Vec<(String, PathBuf)>,
    selection_drafts: &mut HashMap<String, String>,
) {
    if !splash_dir.is_dir() {
        return;
    }
    // 1. Direct owner/model subdirectories placed inside Splash's models directory.
    scan_model_root(splash_dir, raw_candidates);

    // 2. Splash 1.7+ `.selections/<hash>/model.json` entries pointing to prepared target & draft dirs.
    let selections = splash_dir.join(".selections");
    if !selections.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(&selections) else {
        return;
    };
    let mut sel_paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    sel_paths.sort();

    for sel_dir in sel_paths {
        let meta_path = sel_dir.join("model.json");
        if !meta_path.is_file() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&meta_path) else {
            continue;
        };
        let Ok(meta) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };

        if let Some(family) = meta.get("family").and_then(|v| v.as_str())
            && !selection_drafts.contains_key(family)
        {
            let draft_dir = meta
                .get("files")
                .and_then(|f| f.get("draft/config.json"))
                .and_then(|e| e.get("path"))
                .and_then(|p| p.as_str())
                .and_then(|p| Path::new(p).parent().map(Path::to_path_buf))
                .or_else(|| {
                    meta.get("sources")
                        .and_then(|s| s.get("draft"))
                        .and_then(|d| d.get("repo"))
                        .and_then(|r| r.as_str())
                        .map(PathBuf::from)
                });
            if let Some(dpath) = draft_dir
                && is_valid_draft_dir(&dpath)
            {
                selection_drafts.insert(family.to_string(), dpath.to_string_lossy().into_owned());
            }
        }

        let target_dir = meta
            .get("files")
            .and_then(|f| f.get("target/config.json"))
            .and_then(|e| e.get("path"))
            .and_then(|p| p.as_str())
            .and_then(|p| Path::new(p).parent().map(Path::to_path_buf))
            .or_else(|| {
                meta.get("sources")
                    .and_then(|s| s.get("target"))
                    .and_then(|t| t.get("repo"))
                    .and_then(|r| r.as_str())
                    .map(PathBuf::from)
                    .filter(|p| p.is_dir())
            });
        let Some(target_dir) = target_dir else {
            continue;
        };
        if !target_dir.is_dir() {
            continue;
        }

        let basename = meta
            .get("model")
            .and_then(|v| v.as_str())
            .and_then(|m| {
                let trimmed = m.trim_end_matches('/');
                let last = trimmed.rsplit('/').next()?;
                let base = last.split(':').next().unwrap_or(last).trim();
                (!base.is_empty()).then(|| base.to_string())
            })
            .or_else(|| {
                target_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(ToString::to_string)
            });
        if let Some(base) = basename {
            raw_candidates.push((base, target_dir));
        }
    }
}

/// Hermetic model discovery over explicit model roots, HuggingFace hub caches, and Splash native dirs.
pub fn discover_models_with_roots(
    model_roots: &[&Path],
    hf_caches: &[&Path],
    splash_models_dirs: &[&Path],
) -> DiscoveryResult {
    let mut raw_candidates: Vec<(String, PathBuf)> = Vec::new();
    let mut selection_drafts: HashMap<String, String> = HashMap::new();

    for root in model_roots {
        scan_model_root(root, &mut raw_candidates);
    }
    for cache in hf_caches {
        scan_hf_cache(cache, &mut raw_candidates);
    }
    for splash_dir in splash_models_dirs {
        scan_splash_native_dir(splash_dir, &mut raw_candidates, &mut selection_drafts);
    }

    let mut by_weight_key: HashMap<String, (u8, ModelSpec)> = HashMap::new();
    let mut skipped: Vec<SkippedModel> = Vec::new();
    let mut used_ports: HashSet<u16> = [8007, 8001, 8004].into_iter().collect();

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
        if !has_standard_tokenizer(&model_dir) {
            skipped.push(SkippedModel {
                path: model_dir.to_string_lossy().into_owned(),
                reason: "missing standard tokenizer.json (or custom auto_map)".to_string(),
            });
            continue;
        }
        let draft_dir =
            find_draft_in_caches(hf_caches, &selection_drafts, family, fspec.draft_repo_dirs);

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

#[cfg(not(test))]
fn default_host_hf_cache(configured_hf_cache: &Path) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let default_cache = PathBuf::from(home).join(".cache/huggingface/hub");
    if !default_cache.is_dir() {
        return None;
    }
    let a =
        fs::canonicalize(configured_hf_cache).unwrap_or_else(|_| configured_hf_cache.to_path_buf());
    let b = fs::canonicalize(&default_cache).unwrap_or_else(|_| default_cache.clone());
    (a != b).then_some(default_cache)
}

#[cfg(not(test))]
fn default_host_splash_models_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join("Library/Application Support/Splash/models");
    dir.is_dir().then_some(dir)
}

/// Scan local `models_root` and `hf_cache` (plus standard host HF cache & Splash native models dir at runtime)
/// for valid Splash-runnable models. DFlash2 drafts are attached when available and optional when absent.
pub fn discover_models(models_root: &Path, hf_cache: &Path) -> DiscoveryResult {
    #[cfg(test)]
    {
        discover_models_with_roots(&[models_root], &[hf_cache], &[])
    }
    #[cfg(not(test))]
    {
        let extra_hf = default_host_hf_cache(hf_cache);
        let splash_dir = default_host_splash_models_dir();
        let mut hf_caches: Vec<&Path> = vec![hf_cache];
        if let Some(ref p) = extra_hf {
            hf_caches.push(p.as_path());
        }
        let mut splash_dirs: Vec<&Path> = Vec::new();
        if let Some(ref p) = splash_dir {
            splash_dirs.push(p.as_path());
        }
        discover_models_with_roots(&[models_root], &hf_caches, &splash_dirs)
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
        assert_eq!(
            res.specs["incoai/Qwen4-35B-A3B-Splash"]
                .draft_dir
                .as_deref(),
            Some(draft.to_string_lossy().as_ref())
        );
        assert_eq!(res.skipped.len(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_models_without_local_draft_and_skips_python_venvs() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_nodraft_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let empty_hf = tmp.join("empty_hf");
        fs::create_dir_all(&empty_hf).unwrap();

        // Valid local custom Qwen3.8 model WITHOUT any DFlash2 draft snapshot
        let m1 = models.join("community").join("Custom-Qwen3.8-27B-4bit");
        fs::create_dir_all(&m1).unwrap();
        fs::write(
            m1.join("config.json"),
            r#"{"text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"num_hidden_layers":64}}"#,
        )
        .unwrap();
        fs::write(m1.join("model.safetensors"), b"weights").unwrap();
        fs::write(m1.join("tokenizer.json"), "{}").unwrap();
        fs::write(m1.join("tokenizer_config.json"), "{}").unwrap();

        // Python venv directory containing pyvenv.cfg must be skipped even if it has a nested fake model
        let venv = models.join("my-venv");
        let nested_in_venv = venv.join("FakeQwen4");
        fs::create_dir_all(&nested_in_venv).unwrap();
        fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin").unwrap();
        fs::write(
            nested_in_venv.join("config.json"),
            r#"{"model_type":"qwen4_moe","hidden_size":2048,"num_hidden_layers":40}"#,
        )
        .unwrap();
        fs::write(nested_in_venv.join("model.safetensors"), b"fake").unwrap();
        fs::write(nested_in_venv.join("tokenizer.json"), "{}").unwrap();
        fs::write(nested_in_venv.join("tokenizer_config.json"), "{}").unwrap();

        let res = discover_models(&models, &empty_hf);
        assert_eq!(res.ordered_ids, vec!["local/Custom-Qwen3.8-27B-4bit"]);
        let spec = &res.specs["local/Custom-Qwen3.8-27B-4bit"];
        assert!(spec.draft_dir.is_none());
        assert!((8010..8095).contains(&spec.port));
        assert!(res.skipped.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_models_and_drafts_from_extra_hf_cache_and_splash_native_dir() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_extra_{}", uuid::Uuid::new_v4()));
        let empty_models = tmp.join("models");
        let primary_hf = tmp.join("primary_hf");
        let extra_hf = tmp.join("extra_hf");
        let splash_dir = tmp.join("splash_models");
        fs::create_dir_all(&empty_models).unwrap();
        fs::create_dir_all(&primary_hf).unwrap();

        // Model + draft stored only in the extra HF cache root
        let snap = extra_hf
            .join("models--mlx-community--Qwen3.6-35B-A3B-4bit")
            .join("snapshots")
            .join("abc123");
        fs::create_dir_all(&snap).unwrap();
        fs::write(
            snap.join("config.json"),
            r#"{"text_config":{"model_type":"qwen3_5_moe_text","hidden_size":2048,"num_hidden_layers":40}}"#,
        )
        .unwrap();
        fs::write(snap.join("model.safetensors"), b"qwen36-weights").unwrap();
        fs::write(snap.join("tokenizer.json"), "{}").unwrap();
        fs::write(snap.join("tokenizer_config.json"), "{}").unwrap();

        let draft = extra_hf
            .join("models--incoai--Qwen3.6-35B-A3B-DFlash2")
            .join("snapshots")
            .join("d1");
        fs::create_dir_all(&draft).unwrap();
        fs::write(draft.join("config.json"), "{}").unwrap();
        fs::write(draft.join("model.safetensors"), b"draft").unwrap();

        // Model referenced only via Splash `.selections/<hash>/model.json`
        let splash_target = tmp.join("external_store").join("Flint-4bit");
        fs::create_dir_all(&splash_target).unwrap();
        fs::write(
            splash_target.join("config.json"),
            r#"{"model_type":"flint"}"#,
        )
        .unwrap();
        fs::write(splash_target.join("model.safetensors"), b"flint-weights").unwrap();
        fs::write(splash_target.join("tokenizer.json"), "{}").unwrap();
        fs::write(splash_target.join("tokenizer_config.json"), "{}").unwrap();

        let sel = splash_dir.join(".selections").join("sel01");
        fs::create_dir_all(&sel).unwrap();
        let meta = serde_json::json!({
            "family": "Flint",
            "model": "org/Flint-4bit",
            "files": {
                "target/config.json": {
                    "path": splash_target.join("config.json").to_string_lossy()
                }
            }
        });
        fs::write(sel.join("model.json"), meta.to_string()).unwrap();

        let res = discover_models_with_roots(
            &[empty_models.as_path()],
            &[primary_hf.as_path(), extra_hf.as_path()],
            &[splash_dir.as_path()],
        );
        assert!(res.specs.contains_key("incoai/Qwen3.6-35B-A3B-Splash"));
        assert_eq!(
            res.specs["incoai/Qwen3.6-35B-A3B-Splash"]
                .draft_dir
                .as_deref(),
            Some(draft.to_string_lossy().as_ref())
        );
        assert!(res.specs.contains_key("local/Flint-4bit"));
        assert!(res.specs["local/Flint-4bit"].draft_dir.is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn qwen4_prefers_incoai_draft_over_radixark_across_caches_and_omits_forced_activations() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_qwen4_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let primary_hf = tmp.join("primary_hf");
        let extra_hf = tmp.join("extra_hf");

        let m = models.join("mlx-community").join("Qwen4-35B-A3B-4bit");
        fs::create_dir_all(&m).unwrap();
        fs::write(
            m.join("config.json"),
            r#"{"text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40}}"#,
        )
        .unwrap();
        fs::write(m.join("model.safetensors"), b"weights").unwrap();
        fs::write(m.join("tokenizer.json"), "{}").unwrap();
        fs::write(m.join("tokenizer_config.json"), "{}").unwrap();

        // Put legacy RadixArk draft in primary_hf and preferred Inco draft in extra_hf:
        // priority order MUST pick Inco draft across all HF caches before falling back to RadixArk.
        let radix_draft = primary_hf
            .join("models--RadixArk--Qwen4-35B-A3B-Dflash2")
            .join("snapshots")
            .join("old");
        fs::create_dir_all(&radix_draft).unwrap();
        fs::write(radix_draft.join("config.json"), "{}").unwrap();
        fs::write(radix_draft.join("model.safetensors"), b"radix").unwrap();

        let inco_draft = extra_hf
            .join("models--incoai--Qwen4-35B-A3B-DFlash2")
            .join("snapshots")
            .join("new");
        fs::create_dir_all(&inco_draft).unwrap();
        fs::write(inco_draft.join("config.json"), "{}").unwrap();
        fs::write(inco_draft.join("model.safetensors"), b"inco").unwrap();

        let res = discover_models_with_roots(
            &[models.as_path()],
            &[primary_hf.as_path(), extra_hf.as_path()],
            &[],
        );
        let spec = &res.specs["incoai/Qwen4-35B-A3B-Splash"];
        assert_eq!(
            spec.draft_dir.as_deref(),
            Some(inco_draft.to_string_lossy().as_ref())
        );
        assert!(
            !spec.extra_args.iter().any(|a| a == "--activations"),
            "Qwen4-35B-A3B should defer --activations default to Splash 1.8.2"
        );
        assert_eq!(
            spec.extra_args,
            vec!["--ple-memory", "off", "--weights", "auto"]
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_qwen38_flash_next_with_official_draft() {
        let tmp = std::env::temp_dir().join(format!("mira_disc_flash_{}", uuid::Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");

        let m = models.join("org").join("Qwen3.8-Flash-Next-4bit");
        fs::create_dir_all(&m).unwrap();
        fs::write(
            m.join("config.json"),
            r#"{"text_config":{"model_type":"qwen4_exp_text","hidden_size":2048,"num_hidden_layers":48}}"#,
        )
        .unwrap();
        fs::write(m.join("model.safetensors"), b"flash-weights").unwrap();
        fs::write(m.join("tokenizer.json"), "{}").unwrap();
        fs::write(m.join("tokenizer_config.json"), "{}").unwrap();

        let draft = hf
            .join("models--incoai--Qwen3.8-Flash-Next-DFlash2")
            .join("snapshots")
            .join("d1");
        fs::create_dir_all(&draft).unwrap();
        fs::write(draft.join("config.json"), "{}").unwrap();
        fs::write(draft.join("model.safetensors"), b"draft").unwrap();

        let res = discover_models(&models, &hf);
        let spec = &res.specs["local/Qwen3.8-Flash-Next-4bit"];
        assert_eq!(spec.family, "Qwen3.8-Flash-Next");
        assert_eq!(spec.max_memory, "52G");
        assert_eq!(
            spec.extra_args,
            vec!["--ple-memory", "off", "--weights", "auto"]
        );
        assert_eq!(
            spec.draft_dir.as_deref(),
            Some(draft.to_string_lossy().as_ref())
        );

        // Also confirm flat qwen4_exp model_type is detected.
        assert_eq!(
            detect_family(&serde_json::json!({"model_type": "qwen4_exp"})),
            Some("Qwen3.8-Flash-Next")
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
