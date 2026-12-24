use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::UNIX_EPOCH;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::discovery::{
    ModelSpec, build_gguf_model_id, detect_family, family_supports_video, family_supports_vision,
    find_compatible_mmproj_in_dir, has_standard_tokenizer, infer_mlx_quantization, is_draft_config,
};
use crate::gguf::{
    self, GgufRole, detect_gguf_family, expected_projector_type, gguf_target_stem,
    parse_split_gguf_name, read_gguf_header, weight_file_incomplete_reason,
};

/// Single physical or symlinked component attached to a discovered/managed model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelAssetEntry {
    /// Component role: `"target" | "mmproj" | "draft" | "tokenizer" | "lora" | "wrapper_link"`.
    pub role: String,
    /// Path as seen by the model (may be a symlink).
    pub path: String,
    /// Canonical resolved target path on disk.
    pub canonical_path: String,
    /// Logical byte size of the target file (follows symlinks; 0 for directory wrapper links).
    pub size_bytes: u64,
    /// True if `path` (or its parent model directory) is a symlink.
    pub is_symlink: bool,
    /// Sorted list of model IDs sharing this underlying physical inode.
    #[serde(default)]
    pub shared_by: Vec<String>,
}

/// Aggregated 3-layer asset manifest & inode-deduplicated byte accounting for one Mac model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelAssetSummary {
    pub model_id: String,
    /// Full logical size of model target weights + attached mmproj (deduplicated by inode within the model).
    pub logical_size_bytes: u64,
    /// Exact reclaimable bytes for physical inodes owned exclusively by this model
    /// (never counting shared mmproj, shared draft, wrapper targets, HF blobs, or files referenced by another model).
    pub exclusive_reclaimable_bytes: u64,
    /// Resolved backing directory/file target when `model_dir` is a symlink or symlink wrapper.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symlink_target: Option<String>,
    /// Detailed component manifest (`target`, `mmproj`, `draft`, `tokenizer`, `lora`, `wrapper_link`).
    #[serde(default)]
    pub assets: Vec<ModelAssetEntry>,
}

/// One file/symlink entry in a two-phase delete preview (`files_to_delete` or `shared_kept_files`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletePlanFile {
    pub path: String,
    pub canonical_path: String,
    pub role: String,
    pub size_bytes: u64,
    pub is_symlink: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_by: Vec<String>,
}

/// Phase-1 safe deletion preview with deterministic integrity token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeletePlan {
    pub plan_token: String,
    pub node: String,
    pub id: String,
    pub blocked: bool,
    pub block_reasons: Vec<String>,
    pub files_to_delete: Vec<DeletePlanFile>,
    pub shared_kept_files: Vec<DeletePlanFile>,
    pub logical_size_bytes: u64,
    pub reclaimable_bytes: u64,
    pub recoverable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Phase-2 safe deletion execution result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeleteExecuteOutcome {
    pub deleted_files: Vec<String>,
    pub reclaimed_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trash_dir: Option<String>,
    pub remaining_refs: Vec<String>,
}

/// Structured errors returned by `execute_mac_delete_plan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeleteExecuteError {
    NotConfirmed,
    PlanBlocked(Vec<String>),
    StalePlanToken { expected: String, actual: String },
    Io(String),
}

impl fmt::Display for DeleteExecuteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotConfirmed => write!(f, "delete execution requires explicit confirm=true"),
            Self::PlanBlocked(reasons) => {
                write!(f, "delete plan is blocked: {}", reasons.join("; "))
            }
            Self::StalePlanToken { .. } => {
                write!(
                    f,
                    "stale or mutated delete plan_token; re-run delete-plan to preview current state"
                )
            }
            Self::Io(msg) => write!(f, "delete I/O error: {msg}"),
        }
    }
}

impl std::error::Error for DeleteExecuteError {}

/// Runtime policy & root-boundary context for Mac two-phase safe deletion.
#[derive(Debug, Clone, Default)]
pub struct MacDeleteContext {
    /// Authorized roots within which physical deletions are permitted
    /// (`models_root`, `hf_cache`, `mac_mlx_cache_dir`, `managed_roots`).
    pub authorized_roots: Vec<PathBuf>,
    /// An in-place import can share its directory with unrelated user files.
    pub imported_in_place: bool,
    /// Mira data directory used for controlled quarantine trash (`<data_dir>/trash/<ts>-<id>/`).
    pub data_dir: PathBuf,
    /// Current default LLM model ID (blocks deletion when matched).
    pub default_model: Option<String>,
    /// Currently pinned model IDs (blocks deletion when matched).
    pub pinned_models: HashSet<String>,
    /// Active in-flight request count per model ID (blocks deletion when > 0).
    pub inflight_counts: HashMap<String, usize>,
    /// Currently loaded model IDs in memory (blocks physical deletion until released).
    pub loaded_models: HashSet<String>,
    /// Model IDs referenced by active jobs or jobs whose cleanup is unconfirmed.
    pub active_job_models: HashSet<String>,
}

/// Result of read-only in-place local path inspection (`inspect_import_path`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportInspection {
    pub valid: bool,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_path: Option<String>,
    /// `"gguf"` | `"mlx"` | `"unknown"`.
    pub format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_model_id: Option<String>,
    pub modality: String,
    pub complete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete_reason: Option<String>,
    pub logical_size_bytes: u64,
    pub supports_vision: bool,
    pub supports_video: bool,
    pub vision_status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    pub draft_compatible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_count: Option<u16>,
    #[serde(default)]
    pub assets: Vec<ModelAssetEntry>,
    #[serde(default)]
    pub errors: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum PhysicalAssetKey {
    #[cfg(unix)]
    Inode { dev: u64, ino: u64 },
    #[cfg(not(unix))]
    CanonicalPath(String),
}

#[derive(Debug, Clone)]
struct RawAsset {
    role: String,
    path: PathBuf,
    canonical_path: PathBuf,
    size_bytes: u64,
    is_symlink: bool,
    /// True if backing inode lies outside the model's owned directory (wrapper target, dir symlink, or HF blob).
    external_target: bool,
    /// References to shared companions or unrecognized weights do not confer ownership.
    preserve: bool,
    /// True if this entry contributes to `logical_size_bytes` (target + attached mmproj + tokenizer + lora).
    counts_toward_logical: bool,
    phys_key: Option<PhysicalAssetKey>,
}

fn physical_key_for(path: &Path, canonical: &Path) -> Option<PhysicalAssetKey> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = fs::metadata(path)
            .or_else(|_| fs::metadata(canonical))
            .ok()?;
        Some(PhysicalAssetKey::Inode {
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Some(PhysicalAssetKey::CanonicalPath(
            canonical.to_string_lossy().into_owned(),
        ))
    }
}

fn is_symlink_path(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn is_hf_blob_path(canonical: &Path) -> bool {
    let mut saw_models_prefix = false;
    for comp in canonical.components() {
        let s = comp.as_os_str().to_string_lossy();
        if s.starts_with("models--") {
            saw_models_prefix = true;
        } else if saw_models_prefix && s == "blobs" {
            return true;
        }
    }
    false
}

fn classify_mlx_file_role(path: &Path) -> &'static str {
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let parent_name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname == "adapter_config.json"
        || fname.contains("lora")
        || fname.contains("adapter")
        || parent_name.contains("lora")
        || parent_name.contains("adapter")
    {
        return "lora";
    }
    if matches!(
        fname.as_str(),
        "tokenizer.json"
            | "tokenizer_config.json"
            | "tokenizer.model"
            | "vocab.json"
            | "merges.txt"
            | "special_tokens_map.json"
            | "added_tokens.json"
            | "chat_template.jinja"
            | "chat_template.json"
    ) {
        return "tokenizer";
    }
    "target"
}

fn is_weight_filename(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "safetensors" | "gguf" | "bin" | "npz" | "pt" | "pth"
            )
        })
}

fn collect_dir_files_bounded(dir: &Path, max_depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for p in paths {
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let Ok(sym_meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if sym_meta.file_type().is_symlink() {
            // Only the link itself can be a model asset. Never recurse into a linked directory.
            if p.is_file() {
                out.push(p);
            }
        } else if sym_meta.is_file() {
            out.push(p);
        } else if sym_meta.is_dir() && max_depth > 0 {
            collect_dir_files_bounded(&p, max_depth - 1, out);
        }
    }
}

// MLX discovery reads a flat checkpoint. Its parent directory can also hold
// adapters, datasets, notes and other models that do not belong to this checkpoint.
fn is_mlx_checkpoint_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    matches!(
        name,
        "model.safetensors"
            | "weights.safetensors"
            | "model.safetensors.index.json"
            | "config.json"
            | "generation_config.json"
            | "preprocessor_config.json"
            | "video_preprocessor_config.json"
            | "vocab.txt"
            | "sentencepiece.bpe.model"
            | "tiktoken.model"
            | "spiece.model"
    ) || classify_mlx_file_role(Path::new(name)) == "tokenizer"
        || name
            .strip_prefix("model-")
            .and_then(|s| s.strip_suffix(".safetensors"))
            .and_then(|s| s.split_once("-of-"))
            .is_some_and(|(part, count)| {
                [part, count]
                    .iter()
                    .all(|s| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()))
            })
}

fn collect_gguf_target_paths(primary_path: &Path, shard_count: Option<u16>) -> Vec<PathBuf> {
    let Some(fname) = primary_path.file_name().and_then(|n| n.to_str()) else {
        return vec![primary_path.to_path_buf()];
    };
    if let Some((base, _, total)) = parse_split_gguf_name(fname)
        && (total > 1 || shard_count.unwrap_or(1) > 1)
        && let Some(parent) = primary_path.parent()
    {
        let mut shards = Vec::new();
        for part in 1..=total {
            let candidate = parent.join(format!("{base}-{part:05}-of-{total:05}.gguf"));
            if candidate.exists() || fs::symlink_metadata(&candidate).is_ok() {
                shards.push(candidate);
            }
        }
        if !shards.is_empty() {
            return shards;
        }
    }
    vec![primary_path.to_path_buf()]
}

fn collect_raw_assets_for_spec(spec: &ModelSpec) -> (Vec<RawAsset>, Option<String>, bool) {
    let mut raw: Vec<RawAsset> = Vec::new();
    let mut symlink_target: Option<String> = None;
    let model_path = Path::new(&spec.model_dir);
    let model_dir_is_symlink = is_symlink_path(model_path);

    if model_dir_is_symlink {
        let canon = fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
        let canon_str = canon.to_string_lossy().into_owned();
        symlink_target = Some(canon_str);
        raw.push(RawAsset {
            role: "wrapper_link".to_string(),
            path: model_path.to_path_buf(),
            canonical_path: canon,
            size_bytes: 0,
            is_symlink: true,
            external_target: true,
            preserve: false,
            counts_toward_logical: false,
            phys_key: None,
        });
    }

    if spec.format.eq_ignore_ascii_case("gguf") || model_path.is_file() {
        let parent_canon = model_path.parent().and_then(|p| fs::canonicalize(p).ok());
        for shard in collect_gguf_target_paths(model_path, spec.shard_count) {
            let is_link = model_dir_is_symlink || is_symlink_path(&shard);
            let canon = fs::canonicalize(&shard).unwrap_or_else(|_| shard.clone());
            let size_bytes = fs::metadata(&shard).map(|m| m.len()).unwrap_or(0);
            let outside_parent = parent_canon
                .as_ref()
                .is_some_and(|pc| !canon.starts_with(pc));
            let external =
                model_dir_is_symlink || (is_link && outside_parent) || is_hf_blob_path(&canon);
            if is_link && external && symlink_target.is_none() {
                symlink_target = Some(canon.to_string_lossy().into_owned());
            }
            let phys_key = physical_key_for(&shard, &canon);
            raw.push(RawAsset {
                role: "target".to_string(),
                path: shard,
                canonical_path: canon,
                size_bytes,
                is_symlink: is_link,
                external_target: external,
                preserve: false,
                counts_toward_logical: true,
                phys_key,
            });
        }
    } else if model_path.is_dir() {
        let canon_model_dir =
            fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
        let mut files = Vec::new();
        collect_dir_files_bounded(model_path, 0, &mut files);
        let mut wrapper_target_dir: Option<PathBuf> = None;

        for f in files {
            // Discovery can reference a nonstandard .safetensors name. Keep it
            // in the inode graph so another checkpoint cannot delete its target.
            let owned = is_mlx_checkpoint_file(&f);
            if !owned && f.extension().is_none_or(|ext| ext != "safetensors") {
                continue;
            }
            let file_is_link = is_symlink_path(&f);
            let is_link = model_dir_is_symlink || file_is_link;
            let canon = fs::canonicalize(&f).unwrap_or_else(|_| f.clone());
            let size_bytes = fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
            let points_outside = file_is_link && !canon.starts_with(&canon_model_dir);
            let external = model_dir_is_symlink || points_outside || is_hf_blob_path(&canon);
            if points_outside && is_weight_filename(&f) && wrapper_target_dir.is_none() {
                wrapper_target_dir = canon.parent().map(Path::to_path_buf);
            }
            let phys_key = physical_key_for(&f, &canon);
            raw.push(RawAsset {
                role: classify_mlx_file_role(&f).to_string(),
                path: f,
                canonical_path: canon,
                size_bytes,
                is_symlink: is_link,
                external_target: external,
                preserve: !owned,
                counts_toward_logical: true,
                phys_key,
            });
        }

        if let Some(target_dir) = wrapper_target_dir {
            if symlink_target.is_none() {
                symlink_target = Some(target_dir.to_string_lossy().into_owned());
            }
            if !model_dir_is_symlink {
                raw.push(RawAsset {
                    role: "wrapper_link".to_string(),
                    path: model_path.to_path_buf(),
                    canonical_path: target_dir,
                    size_bytes: 0,
                    is_symlink: true,
                    external_target: true,
                    preserve: false,
                    counts_toward_logical: false,
                    phys_key: None,
                });
            }
        }
    }

    // Attached GGUF vision projector (--mmproj)
    if let Some(ref mmproj) = spec.mmproj_path {
        let p = PathBuf::from(mmproj);
        if p.exists() || fs::symlink_metadata(&p).is_ok() {
            let is_link = is_symlink_path(&p);
            let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            let size_bytes = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            let external = is_hf_blob_path(&canon)
                || (is_link
                    && p.parent()
                        .and_then(|par| fs::canonicalize(par).ok())
                        .is_some_and(|pc| !canon.starts_with(&pc)));
            let phys_key = physical_key_for(&p, &canon);
            raw.push(RawAsset {
                role: "mmproj".to_string(),
                path: p,
                canonical_path: canon,
                size_bytes,
                is_symlink: is_link,
                external_target: external,
                preserve: spec.mmproj_shared,
                counts_toward_logical: true,
                phys_key,
            });
        }
    }

    // Attached companion draft directory (--draft-model): tracked for manifest & ref counting,
    // never counted in logical target weight size or exclusive reclaimable bytes.
    if let Some(ref draft) = spec.draft_dir {
        let draft_path = Path::new(draft);
        if draft_path.is_dir() {
            let mut draft_files = Vec::new();
            collect_dir_files_bounded(draft_path, 1, &mut draft_files);
            for f in draft_files {
                let is_link = is_symlink_path(&f);
                let canon = fs::canonicalize(&f).unwrap_or_else(|_| f.clone());
                let size_bytes = fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
                let phys_key = physical_key_for(&f, &canon);
                raw.push(RawAsset {
                    role: "draft".to_string(),
                    path: f,
                    canonical_path: canon,
                    size_bytes,
                    is_symlink: is_link,
                    external_target: true,
                    preserve: true,
                    counts_toward_logical: false,
                    phys_key,
                });
            }
        }
    }

    (raw, symlink_target, model_dir_is_symlink)
}

/// Compute unified asset manifests, cross-model inode reference counts, logical sizes
/// (following symlinks & deduplicating by inode), and exclusive reclaimable bytes for all Mac models.
pub fn compute_mac_asset_graph(
    specs: &BTreeMap<String, ModelSpec>,
) -> HashMap<String, ModelAssetSummary> {
    let mut collected: BTreeMap<String, (Vec<RawAsset>, Option<String>, bool)> = BTreeMap::new();
    let mut inode_refs: HashMap<PhysicalAssetKey, BTreeSet<String>> = HashMap::new();

    for (model_id, spec) in specs {
        let (raw_assets, sym_target, dir_is_sym) = collect_raw_assets_for_spec(spec);
        for item in &raw_assets {
            if let Some(ref key) = item.phys_key {
                inode_refs
                    .entry(key.clone())
                    .or_default()
                    .insert(model_id.clone());
            }
        }
        collected.insert(model_id.clone(), (raw_assets, sym_target, dir_is_sym));
    }

    let mut out = HashMap::with_capacity(collected.len());
    for (model_id, (raw_assets, symlink_target, _dir_is_sym)) in collected {
        let mut logical_seen: HashSet<PhysicalAssetKey> = HashSet::new();
        let mut exclusive_seen: HashSet<PhysicalAssetKey> = HashSet::new();
        let mut logical_size_bytes: u64 = 0;
        let mut exclusive_reclaimable_bytes: u64 = 0;
        let mut entries: Vec<ModelAssetEntry> = Vec::with_capacity(raw_assets.len());

        for item in raw_assets {
            let shared_by: Vec<String> = item
                .phys_key
                .as_ref()
                .and_then(|k| inode_refs.get(k))
                .map(|set| set.iter().cloned().collect())
                .unwrap_or_else(|| vec![model_id.clone()]);

            if item.counts_toward_logical {
                let first_in_model = match &item.phys_key {
                    Some(k) => logical_seen.insert(k.clone()),
                    None => true,
                };
                if first_in_model {
                    logical_size_bytes = logical_size_bytes.saturating_add(item.size_bytes);
                }
            }

            let is_exclusive = item.role != "draft"
                && item.role != "wrapper_link"
                && !item.external_target
                && !item.preserve
                && shared_by.len() == 1;
            if is_exclusive {
                let first_excl = match &item.phys_key {
                    Some(k) => exclusive_seen.insert(k.clone()),
                    None => true,
                };
                if first_excl {
                    exclusive_reclaimable_bytes =
                        exclusive_reclaimable_bytes.saturating_add(item.size_bytes);
                }
            }

            entries.push(ModelAssetEntry {
                role: item.role,
                path: item.path.to_string_lossy().into_owned(),
                canonical_path: item.canonical_path.to_string_lossy().into_owned(),
                size_bytes: item.size_bytes,
                is_symlink: item.is_symlink,
                shared_by,
            });
        }

        out.insert(
            model_id.clone(),
            ModelAssetSummary {
                model_id,
                logical_size_bytes,
                exclusive_reclaimable_bytes,
                symlink_target,
                assets: entries,
            },
        );
    }

    out
}

fn has_parent_dir_traversal(path: &Path) -> bool {
    path.components().any(|c| matches!(c, Component::ParentDir))
}

fn canonicalize_authorized_roots(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for root in roots {
        if let Ok(canon) = fs::canonicalize(root)
            && canon.is_dir()
            && seen.insert(canon.clone())
        {
            out.push(canon);
        }
    }
    out
}

/// Verify that `path` stays strictly inside one of `canon_roots` (never equal to a root itself,
/// never containing `..` traversal). For symlinks, verifies the symlink's parent directory is
/// strictly inside `canon_roots` (so unlinking a wrapper symlink never escapes authorized roots).
fn verify_within_authorized_roots(
    path: &Path,
    is_symlink_unlink: bool,
    canon_roots: &[PathBuf],
) -> Result<(PathBuf, PathBuf), String> {
    if has_parent_dir_traversal(path) {
        return Err(format!(
            "path '{}' contains parent traversal ('..')",
            path.display()
        ));
    }
    if canon_roots.is_empty() {
        return Err("no authorized model roots exist".to_string());
    }

    if is_symlink_unlink {
        let parent = path
            .parent()
            .ok_or_else(|| format!("symlink '{}' has no parent directory", path.display()))?;
        let fname = path
            .file_name()
            .ok_or_else(|| format!("symlink '{}' has no file name", path.display()))?;
        let canon_parent = fs::canonicalize(parent).map_err(|e| {
            format!(
                "cannot resolve parent directory of '{}': {e}",
                path.display()
            )
        })?;
        let resolved_link = canon_parent.join(fname);
        for root in canon_roots {
            if resolved_link.starts_with(root) && resolved_link != *root {
                return Ok((resolved_link, root.clone()));
            }
        }
        return Err(format!(
            "symlink '{}' is outside authorized model roots",
            path.display()
        ));
    }

    let canon = fs::canonicalize(path)
        .map_err(|e| format!("cannot canonicalize '{}': {e}", path.display()))?;
    for root in canon_roots {
        if canon.starts_with(root) && canon != *root {
            return Ok((canon, root.clone()));
        }
    }
    Err(format!(
        "path '{}' (resolved '{}') is outside authorized model roots",
        path.display(),
        canon.display()
    ))
}

fn file_mtime_nanos(path: &Path, is_symlink: bool) -> u128 {
    let meta = if is_symlink {
        fs::symlink_metadata(path)
    } else {
        fs::metadata(path)
    };
    meta.ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn compute_delete_plan_token(
    node: &str,
    id: &str,
    permanent: bool,
    blocked: bool,
    block_reasons: &[String],
    files_to_delete: &[DeletePlanFile],
    shared_kept_files: &[DeletePlanFile],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"mira-delete-plan-v1\0");
    hasher.update(node.as_bytes());
    hasher.update(b"\0");
    hasher.update(id.as_bytes());
    hasher.update(b"\0");
    hasher.update(if permanent {
        b"permanent".as_slice()
    } else {
        b"recoverable".as_slice()
    });
    hasher.update(b"\0");
    hasher.update(if blocked {
        b"blocked".as_slice()
    } else {
        b"allowed".as_slice()
    });
    hasher.update(b"\0");

    let mut reasons = block_reasons.to_vec();
    reasons.sort();
    for r in reasons {
        hasher.update(b"B:");
        hasher.update(r.as_bytes());
        hasher.update(b"\0");
    }

    let mut del_sorted: Vec<&DeletePlanFile> = files_to_delete.iter().collect();
    del_sorted.sort_by(|a, b| {
        a.canonical_path
            .cmp(&b.canonical_path)
            .then_with(|| a.path.cmp(&b.path))
    });
    for f in del_sorted {
        let mtime = file_mtime_nanos(Path::new(&f.path), f.is_symlink);
        hasher.update(b"D:");
        hasher.update(f.path.as_bytes());
        hasher.update(b"|");
        hasher.update(f.canonical_path.as_bytes());
        hasher.update(b"|");
        hasher.update(f.size_bytes.to_le_bytes());
        hasher.update(mtime.to_le_bytes());
        hasher.update((f.shared_by.len() as u64).to_le_bytes());
        hasher.update([u8::from(f.is_symlink)]);
        hasher.update(b"\0");
    }

    let mut kept_sorted: Vec<&DeletePlanFile> = shared_kept_files.iter().collect();
    kept_sorted.sort_by(|a, b| {
        a.canonical_path
            .cmp(&b.canonical_path)
            .then_with(|| a.path.cmp(&b.path))
    });
    for f in kept_sorted {
        let mtime = file_mtime_nanos(Path::new(&f.canonical_path), false);
        hasher.update(b"K:");
        hasher.update(f.canonical_path.as_bytes());
        hasher.update(b"|");
        hasher.update(f.size_bytes.to_le_bytes());
        hasher.update(mtime.to_le_bytes());
        hasher.update((f.shared_by.len() as u64).to_le_bytes());
        hasher.update(b"\0");
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Phase-1 safe Mac delete preview.
///
/// Validates authorized root boundaries, blocks deletion for default/pinned/inflight/active-job
/// models, separates exclusive deletable files/symlinks from shared kept dependencies
/// (shared `mmproj`, shared `draft`, HF blobs, wrapper targets), and emits a deterministic
/// `plan_token` bound to current canonical paths, sizes, mtimes, ref counts, and `permanent` mode.
pub fn build_mac_delete_plan(
    id: &str,
    specs: &BTreeMap<String, ModelSpec>,
    extra_target_path: Option<&Path>,
    ctx: &MacDeleteContext,
    permanent: bool,
) -> DeletePlan {
    let mut block_reasons: Vec<String> = Vec::new();
    let mut files_to_delete: Vec<DeletePlanFile> = Vec::new();
    let mut shared_kept_files: Vec<DeletePlanFile> = Vec::new();
    let mut logical_size_bytes: u64 = 0;
    let mut reclaimable_bytes: u64 = 0;
    let mut warnings: Vec<String> = Vec::new();

    if ctx.default_model.as_deref() == Some(id) {
        block_reasons.push(
            "model is currently set as default_model; switch default model before deleting"
                .to_string(),
        );
    }
    if ctx.pinned_models.contains(id) {
        block_reasons.push("model is pinned; unpin it before deleting".to_string());
    }
    if ctx.inflight_counts.get(id).copied().unwrap_or(0) > 0 {
        block_reasons.push("model has active in-flight inference requests".to_string());
    }
    if ctx.loaded_models.contains(id) {
        block_reasons.push(
            "model is currently loaded in memory; release it before deleting files".to_string(),
        );
    }
    if ctx.active_job_models.contains(id) {
        block_reasons.push("model has an active job or unconfirmed job cleanup".to_string());
    }

    let canon_roots = canonicalize_authorized_roots(&ctx.authorized_roots);
    if canon_roots.is_empty() {
        block_reasons.push("no authorized local model roots exist on disk".to_string());
    }

    // Build global cross-model inode ref map across all discovered specs.
    let mut all_inode_refs: HashMap<PhysicalAssetKey, BTreeSet<String>> = HashMap::new();
    for (mid, spec) in specs {
        let (raw, _, _) = collect_raw_assets_for_spec(spec);
        for item in raw {
            if let Some(k) = item.phys_key {
                all_inode_refs.entry(k).or_default().insert(mid.clone());
            }
        }
    }

    if let Some(spec) = specs.get(id) {
        let (raw_assets, symlink_target, model_dir_is_symlink) = collect_raw_assets_for_spec(spec);
        let mut logical_seen: HashSet<PhysicalAssetKey> = HashSet::new();
        let mut reclaim_seen: HashSet<PhysicalAssetKey> = HashSet::new();
        let mut kept_seen: HashSet<String> = HashSet::new();

        for item in &raw_assets {
            if item.counts_toward_logical {
                let first = match &item.phys_key {
                    Some(k) => logical_seen.insert(k.clone()),
                    None => true,
                };
                if first {
                    logical_size_bytes = logical_size_bytes.saturating_add(item.size_bytes);
                }
            }
        }

        if model_dir_is_symlink {
            let model_path = Path::new(&spec.model_dir);
            let target_str = symlink_target
                .clone()
                .unwrap_or_else(|| spec.model_dir.clone());
            match verify_within_authorized_roots(model_path, true, &canon_roots) {
                Ok(_) => {
                    files_to_delete.push(DeletePlanFile {
                        path: spec.model_dir.clone(),
                        canonical_path: target_str.clone(),
                        role: "wrapper_link".to_string(),
                        size_bytes: 0,
                        is_symlink: true,
                        reason: Some(
                            "removes directory symlink only; backing target preserved".to_string(),
                        ),
                        shared_by: vec![id.to_string()],
                    });
                }
                Err(err) => {
                    block_reasons.push(format!("unmanaged or invalid symlink path: {err}"));
                }
            }
            shared_kept_files.push(DeletePlanFile {
                path: target_str.clone(),
                canonical_path: target_str.clone(),
                role: "target".to_string(),
                size_bytes: logical_size_bytes,
                is_symlink: false,
                reason: Some(
                    "backing symlink target directory preserved (not deleted)".to_string(),
                ),
                shared_by: vec![id.to_string()],
            });
            warnings.push(format!(
                "Model path is a symlink to '{target_str}'. Deleting removes only the symlink (0 B reclaimed) and preserves the target directory."
            ));
            // Also report attached shared mmproj/draft as kept.
            for item in &raw_assets {
                if matches!(item.role.as_str(), "mmproj" | "draft") {
                    let cstr = item.canonical_path.to_string_lossy().into_owned();
                    if kept_seen.insert(cstr.clone()) {
                        let shared_by = item
                            .phys_key
                            .as_ref()
                            .and_then(|k| all_inode_refs.get(k))
                            .map(|s| s.iter().cloned().collect())
                            .unwrap_or_else(|| vec![id.to_string()]);
                        shared_kept_files.push(DeletePlanFile {
                            path: item.path.to_string_lossy().into_owned(),
                            canonical_path: cstr,
                            role: item.role.clone(),
                            size_bytes: item.size_bytes,
                            is_symlink: item.is_symlink,
                            reason: Some(format!("shared {} preserved", item.role)),
                            shared_by,
                        });
                    }
                }
            }
        } else {
            let mut saw_wrapper_external = false;
            for item in raw_assets {
                if item.role == "wrapper_link" {
                    continue;
                }
                let shared_by: Vec<String> = item
                    .phys_key
                    .as_ref()
                    .and_then(|k| all_inode_refs.get(k))
                    .map(|s| s.iter().cloned().collect())
                    .unwrap_or_else(|| vec![id.to_string()]);
                let path_str = item.path.to_string_lossy().into_owned();
                let canon_str = item.canonical_path.to_string_lossy().into_owned();

                if item.role == "draft" {
                    if kept_seen.insert(canon_str.clone()) {
                        shared_kept_files.push(DeletePlanFile {
                            path: path_str,
                            canonical_path: canon_str,
                            role: item.role,
                            size_bytes: item.size_bytes,
                            is_symlink: item.is_symlink,
                            reason: Some("companion draft preserved".to_string()),
                            shared_by,
                        });
                    }
                    continue;
                }

                if item.preserve || (item.role == "mmproj" && shared_by.len() > 1) {
                    if kept_seen.insert(canon_str.clone()) {
                        shared_kept_files.push(DeletePlanFile {
                            path: path_str,
                            canonical_path: canon_str,
                            role: item.role.clone(),
                            size_bytes: item.size_bytes,
                            is_symlink: item.is_symlink,
                            reason: Some(
                                if item.role == "mmproj" {
                                    "shared vision projector preserved"
                                } else {
                                    "weight ownership unknown"
                                }
                                .to_string(),
                            ),
                            shared_by,
                        });
                    }
                    continue;
                }

                if item.external_target {
                    saw_wrapper_external = true;
                    // For a symlink inside an authorized wrapper dir pointing to an external weight/HF blob:
                    // unlink the symlink itself (0 B reclaimed) and keep the external backing file intact.
                    if item.is_symlink {
                        match verify_within_authorized_roots(&item.path, true, &canon_roots) {
                            Ok(_) => {
                                files_to_delete.push(DeletePlanFile {
                                    path: path_str,
                                    canonical_path: canon_str.clone(),
                                    role: item.role.clone(),
                                    size_bytes: 0,
                                    is_symlink: true,
                                    reason: Some(
                                        "wrapper symlink removed; backing target preserved"
                                            .to_string(),
                                    ),
                                    shared_by: shared_by.clone(),
                                });
                            }
                            Err(err) => {
                                block_reasons.push(format!("outside authorized roots: {err}"));
                            }
                        }
                    }
                    if kept_seen.insert(canon_str.clone()) {
                        shared_kept_files.push(DeletePlanFile {
                            path: canon_str.clone(),
                            canonical_path: canon_str,
                            role: item.role,
                            size_bytes: item.size_bytes,
                            is_symlink: false,
                            reason: Some(
                                "external wrapper target or shared HF blob preserved".to_string(),
                            ),
                            shared_by,
                        });
                    }
                    continue;
                }

                if shared_by.len() > 1 {
                    if kept_seen.insert(canon_str.clone()) {
                        shared_kept_files.push(DeletePlanFile {
                            path: path_str,
                            canonical_path: canon_str,
                            role: item.role,
                            size_bytes: item.size_bytes,
                            is_symlink: item.is_symlink,
                            reason: Some("physical file shared by multiple models".to_string()),
                            shared_by,
                        });
                    }
                    continue;
                }

                // Exclusive file owned by this model: enforce authorized root boundary before listing.
                match verify_within_authorized_roots(&item.path, item.is_symlink, &canon_roots) {
                    Ok(_) => {
                        let first_excl = match &item.phys_key {
                            Some(k) => reclaim_seen.insert(k.clone()),
                            None => true,
                        };
                        let excl_bytes = if item.is_symlink || !first_excl {
                            0
                        } else {
                            item.size_bytes
                        };
                        reclaimable_bytes = reclaimable_bytes.saturating_add(excl_bytes);
                        files_to_delete.push(DeletePlanFile {
                            path: path_str,
                            canonical_path: canon_str,
                            role: item.role,
                            size_bytes: excl_bytes,
                            is_symlink: item.is_symlink,
                            reason: None,
                            shared_by,
                        });
                    }
                    Err(err) => {
                        block_reasons.push(format!(
                            "unmanaged path cannot be deleted physically (unregister only): {err}"
                        ));
                    }
                }
            }

            if saw_wrapper_external {
                warnings.push(
                    "Wrapper symlinks or HF blobs point to external backing weights; those backing weights are preserved."
                        .to_string(),
                );
            }
        }
    } else if let Some(target_path) = extra_target_path {
        // Standalone managed file or directory (e.g. Mac MLX cache entry not in Splash Arbiter specs).
        let target_is_link = is_symlink_path(target_path);
        match verify_within_authorized_roots(target_path, target_is_link, &canon_roots) {
            Err(err) => {
                block_reasons.push(format!(
                    "target path is outside authorized roots (unregister only): {err}"
                ));
            }
            Ok((resolved, _)) => {
                if target_is_link {
                    let canon = fs::canonicalize(target_path).unwrap_or(resolved);
                    let canon_str = canon.to_string_lossy().into_owned();
                    files_to_delete.push(DeletePlanFile {
                        path: target_path.to_string_lossy().into_owned(),
                        canonical_path: canon_str.clone(),
                        role: "wrapper_link".to_string(),
                        size_bytes: 0,
                        is_symlink: true,
                        reason: Some("removes symlink only; backing target preserved".to_string()),
                        shared_by: vec![id.to_string()],
                    });
                    shared_kept_files.push(DeletePlanFile {
                        path: canon_str.clone(),
                        canonical_path: canon_str,
                        role: "target".to_string(),
                        size_bytes: 0,
                        is_symlink: false,
                        reason: Some("symlink target preserved".to_string()),
                        shared_by: vec![id.to_string()],
                    });
                } else if target_path.is_file() {
                    let size = fs::metadata(target_path).map(|m| m.len()).unwrap_or(0);
                    let phys = physical_key_for(target_path, &resolved);
                    let refs: Vec<String> = phys
                        .as_ref()
                        .and_then(|k| all_inode_refs.get(k))
                        .map(|s| s.iter().cloned().collect())
                        .unwrap_or_default();
                    logical_size_bytes = size;
                    if !refs.is_empty() {
                        shared_kept_files.push(DeletePlanFile {
                            path: target_path.to_string_lossy().into_owned(),
                            canonical_path: resolved.to_string_lossy().into_owned(),
                            role: "target".to_string(),
                            size_bytes: size,
                            is_symlink: false,
                            reason: Some(
                                "file is referenced by another discovered model".to_string(),
                            ),
                            shared_by: refs,
                        });
                    } else {
                        reclaimable_bytes = size;
                        files_to_delete.push(DeletePlanFile {
                            path: target_path.to_string_lossy().into_owned(),
                            canonical_path: resolved.to_string_lossy().into_owned(),
                            role: "target".to_string(),
                            size_bytes: size,
                            is_symlink: false,
                            reason: None,
                            shared_by: vec![id.to_string()],
                        });
                    }
                } else if target_path.is_dir() {
                    let mut files = Vec::new();
                    if ctx.imported_in_place {
                        collect_dir_files_bounded(target_path, 0, &mut files);
                        files.retain(|f| is_mlx_checkpoint_file(f));
                    } else {
                        collect_dir_files_bounded(target_path, 4, &mut files);
                    }
                    let mut seen_inodes: HashSet<PhysicalAssetKey> = HashSet::new();
                    for f in files {
                        let is_link = is_symlink_path(&f);
                        let canon = fs::canonicalize(&f).unwrap_or_else(|_| f.clone());
                        let size = fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
                        let phys = physical_key_for(&f, &canon);
                        let other_refs: Vec<String> = phys
                            .as_ref()
                            .and_then(|k| all_inode_refs.get(k))
                            .map(|s| s.iter().cloned().collect())
                            .unwrap_or_default();
                        let first = phys
                            .as_ref()
                            .map(|k| seen_inodes.insert(k.clone()))
                            .unwrap_or(true);
                        if first {
                            logical_size_bytes = logical_size_bytes.saturating_add(size);
                        }
                        let external =
                            (is_link && !canon.starts_with(&resolved)) || is_hf_blob_path(&canon);
                        if external {
                            if is_link
                                && verify_within_authorized_roots(&f, true, &canon_roots).is_ok()
                            {
                                files_to_delete.push(DeletePlanFile {
                                    path: f.to_string_lossy().into_owned(),
                                    canonical_path: canon.to_string_lossy().into_owned(),
                                    role: classify_mlx_file_role(&f).to_string(),
                                    size_bytes: 0,
                                    is_symlink: true,
                                    reason: Some(
                                        "external symlink removed; target preserved".to_string(),
                                    ),
                                    shared_by: vec![id.to_string()],
                                });
                            }
                            shared_kept_files.push(DeletePlanFile {
                                path: canon.to_string_lossy().into_owned(),
                                canonical_path: canon.to_string_lossy().into_owned(),
                                role: classify_mlx_file_role(&f).to_string(),
                                size_bytes: size,
                                is_symlink: false,
                                reason: Some("external target preserved".to_string()),
                                shared_by: other_refs,
                            });
                        } else if !other_refs.is_empty() {
                            shared_kept_files.push(DeletePlanFile {
                                path: f.to_string_lossy().into_owned(),
                                canonical_path: canon.to_string_lossy().into_owned(),
                                role: classify_mlx_file_role(&f).to_string(),
                                size_bytes: size,
                                is_symlink: is_link,
                                reason: Some("referenced by another discovered model".to_string()),
                                shared_by: other_refs,
                            });
                        } else if verify_within_authorized_roots(&f, is_link, &canon_roots).is_ok()
                        {
                            let bytes = if is_link || !first { 0 } else { size };
                            reclaimable_bytes = reclaimable_bytes.saturating_add(bytes);
                            files_to_delete.push(DeletePlanFile {
                                path: f.to_string_lossy().into_owned(),
                                canonical_path: canon.to_string_lossy().into_owned(),
                                role: classify_mlx_file_role(&f).to_string(),
                                size_bytes: bytes,
                                is_symlink: is_link,
                                reason: None,
                                shared_by: vec![id.to_string()],
                            });
                        } else {
                            block_reasons
                                .push(format!("file '{}' escaped authorized roots", f.display()));
                        }
                    }
                } else {
                    block_reasons.push(format!(
                        "target path '{}' does not exist",
                        target_path.display()
                    ));
                }
            }
        }
    } else {
        block_reasons.push(format!("model '{id}' not found on mac_local"));
    }

    if permanent {
        warnings.push(
            "Permanent delete enabled: exclusive files will be permanently unlinked and cannot be recovered from trash."
                .to_string(),
        );
    }

    let blocked = !block_reasons.is_empty();
    let plan_token = compute_delete_plan_token(
        "mac_local",
        id,
        permanent,
        blocked,
        &block_reasons,
        &files_to_delete,
        &shared_kept_files,
    );

    DeletePlan {
        plan_token,
        node: "mac_local".to_string(),
        id: id.to_string(),
        blocked,
        block_reasons,
        files_to_delete,
        shared_kept_files,
        logical_size_bytes,
        reclaimable_bytes,
        recoverable: !permanent,
        warning: (!warnings.is_empty()).then(|| warnings.join(" ")),
    }
}

fn create_quarantine_dir(data_dir: &Path) -> Result<PathBuf, String> {
    let ts = Utc::now().format("%Y%m%d-%H%M%S");
    let short_id = &Uuid::new_v4().simple().to_string()[..8];
    let folder_name = format!("{ts}-{short_id}");

    let primary = data_dir.join("trash").join(&folder_name);
    if fs::create_dir_all(&primary).is_ok() {
        return Ok(primary);
    }

    if let Some(home) = std::env::var_os("HOME") {
        let fallback = PathBuf::from(home)
            .join(".Trash")
            .join(format!("mira-{folder_name}"));
        fs::create_dir_all(&fallback).map_err(|e| {
            format!(
                "failed to create quarantine dir '{}': {e}",
                fallback.display()
            )
        })?;
        return Ok(fallback);
    }

    Err(format!(
        "failed to create quarantine dir '{}'",
        primary.display()
    ))
}

fn move_file_or_symlink(src: &Path, dst: &Path, is_symlink: bool) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed to create quarantine parent '{}': {e}",
                parent.display()
            )
        })?;
    }
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            if is_symlink {
                let link_target = fs::read_link(src).map_err(|e| {
                    format!(
                        "failed to move symlink '{}' ({rename_err}) and read_link failed: {e}",
                        src.display()
                    )
                })?;
                #[cfg(unix)]
                {
                    std::os::unix::fs::symlink(&link_target, dst).map_err(|e| {
                        format!(
                            "failed to recreate symlink '{}' -> '{}': {e}",
                            dst.display(),
                            link_target.display()
                        )
                    })?;
                    fs::remove_file(src).map_err(|e| {
                        format!("failed to unlink original symlink '{}': {e}", src.display())
                    })?;
                    Ok(())
                }
                #[cfg(not(unix))]
                {
                    let _ = link_target;
                    Err(format!(
                        "failed to move symlink '{}': {rename_err}",
                        src.display()
                    ))
                }
            } else {
                // Cross-filesystem fallback for regular files: copy, sync, verify size, then unlink.
                let expected_len = fs::metadata(src)
                    .map(|m| m.len())
                    .map_err(|e| format!("cannot stat '{}': {e}", src.display()))?;
                let copied = fs::copy(src, dst).map_err(|e| {
                    format!(
                        "failed to move '{}' to '{}' ({rename_err}; copy fallback failed: {e})",
                        src.display(),
                        dst.display()
                    )
                })?;
                if copied != expected_len {
                    let _ = fs::remove_file(dst);
                    return Err(format!(
                        "quarantine copy size mismatch for '{}' (copied {copied}, expected {expected_len})",
                        src.display()
                    ));
                }
                if let Ok(f) = fs::File::open(dst) {
                    let _ = f.sync_all();
                }
                fs::remove_file(src).map_err(|e| {
                    format!(
                        "quarantined copy succeeded at '{}' but failed to remove original '{}': {e}",
                        dst.display(),
                        src.display()
                    )
                })
            }
        }
    }
}

/// Phase-2 safe Mac delete execution.
///
/// Re-computes the delete plan immediately before touching disk and rejects any stale/mutated
/// `plan_token` or newly blocked state. Never performs blind recursive `rm -rf`; moves exclusive
/// files into controlled quarantine by default (`permanent == false`) or unlinks them explicitly
/// when `permanent == true && confirm == true`.
pub fn execute_mac_delete_plan(
    expected_plan_token: &str,
    id: &str,
    specs: &BTreeMap<String, ModelSpec>,
    extra_target_path: Option<&Path>,
    ctx: &MacDeleteContext,
    permanent: bool,
    confirm: bool,
) -> Result<DeleteExecuteOutcome, DeleteExecuteError> {
    if !confirm {
        return Err(DeleteExecuteError::NotConfirmed);
    }

    let fresh = build_mac_delete_plan(id, specs, extra_target_path, ctx, permanent);
    if fresh.blocked {
        return Err(DeleteExecuteError::PlanBlocked(fresh.block_reasons));
    }
    if fresh.plan_token != expected_plan_token {
        return Err(DeleteExecuteError::StalePlanToken {
            expected: expected_plan_token.to_string(),
            actual: fresh.plan_token,
        });
    }

    let canon_roots = canonicalize_authorized_roots(&ctx.authorized_roots);
    let trash_dir_path = if !permanent && !fresh.files_to_delete.is_empty() {
        Some(create_quarantine_dir(&ctx.data_dir).map_err(DeleteExecuteError::Io)?)
    } else {
        None
    };

    let mut deleted_files: Vec<String> = Vec::with_capacity(fresh.files_to_delete.len());
    let mut reclaimed_bytes: u64 = 0;
    let mut candidate_empty_dirs: BTreeSet<PathBuf> = BTreeSet::new();

    for entry in &fresh.files_to_delete {
        let src = Path::new(&entry.path);
        let (resolved, matched_root) =
            verify_within_authorized_roots(src, entry.is_symlink, &canon_roots)
                .map_err(DeleteExecuteError::Io)?;

        if entry.role != "wrapper_link"
            && let Some(parent) = src.parent()
        {
            candidate_empty_dirs.insert(parent.to_path_buf());
        }

        if let Some(ref trash_root) = trash_dir_path {
            let rel = resolved.strip_prefix(&matched_root).unwrap_or_else(|_| {
                src.file_name()
                    .map(Path::new)
                    .unwrap_or_else(|| Path::new("file"))
            });
            let dst = trash_root.join(rel);
            move_file_or_symlink(src, &dst, entry.is_symlink).map_err(DeleteExecuteError::Io)?;
        } else {
            fs::remove_file(src).map_err(|e| {
                DeleteExecuteError::Io(format!("failed to delete '{}': {e}", src.display()))
            })?;
        }

        deleted_files.push(entry.path.clone());
        if !entry.is_symlink {
            reclaimed_bytes = reclaimed_bytes.saturating_add(entry.size_bytes);
        }
    }

    // Best-effort cleanup of now-empty model directories ONLY (non-recursive `remove_dir`,
    // never touching authorized roots or directories that still contain shared/sibling files).
    for dir in candidate_empty_dirs.into_iter().rev() {
        if let Ok(canon_dir) = fs::canonicalize(&dir)
            && canon_roots
                .iter()
                .any(|r| canon_dir.starts_with(r) && canon_dir != *r)
        {
            let _ = fs::remove_dir(&dir);
        }
    }

    let mut remaining_refs: Vec<String> = fresh
        .shared_kept_files
        .iter()
        .filter(|f| Path::new(&f.canonical_path).exists())
        .map(|f| f.canonical_path.clone())
        .collect();
    remaining_refs.sort();
    remaining_refs.dedup();

    Ok(DeleteExecuteOutcome {
        deleted_files,
        reclaimed_bytes,
        trash_dir: trash_dir_path.map(|p| p.to_string_lossy().into_owned()),
        remaining_refs,
    })
}

/// Inspect an existing local GGUF file/dir or MLX checkpoint directory in-place without copying
/// or modifying any weights. Validates file completeness, architecture, format, quantization,
/// tokenizer, and vision/draft compatibility.
pub fn inspect_import_path(path: &Path) -> ImportInspection {
    let raw_path = path.to_string_lossy().into_owned();
    let mut insp = ImportInspection {
        valid: false,
        path: raw_path,
        canonical_path: None,
        format: "unknown".to_string(),
        architecture: None,
        family: None,
        quantization: None,
        suggested_model_id: None,
        modality: "chat".to_string(),
        complete: false,
        incomplete_reason: None,
        logical_size_bytes: 0,
        supports_vision: false,
        supports_video: false,
        vision_status: "unsupported".to_string(),
        mmproj_path: None,
        draft_compatible: false,
        shard_count: None,
        assets: Vec::new(),
        errors: Vec::new(),
        warnings: Vec::new(),
    };

    if !path.exists() {
        insp.errors
            .push(format!("path '{}' does not exist", path.display()));
        return insp;
    }

    let canon = match fs::canonicalize(path) {
        Ok(c) => c,
        Err(e) => {
            insp.errors
                .push(format!("cannot resolve path '{}': {e}", path.display()));
            return insp;
        }
    };
    insp.canonical_path = Some(canon.to_string_lossy().into_owned());

    if path.is_file() {
        inspect_single_gguf_file(path, &mut insp);
        return insp;
    }

    if path.is_dir() {
        // Check MLX checkpoint (config.json + safetensors) first.
        let cfg_path = path.join("config.json");
        let has_safetensors = fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .any(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"));
        if cfg_path.is_file() && has_safetensors {
            inspect_mlx_dir(path, &mut insp);
            return insp;
        }

        // Otherwise check for GGUF targets inside the directory.
        let mut dir_ggufs: Vec<PathBuf> = fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        dir_ggufs.sort();

        if !dir_ggufs.is_empty() {
            let mut target_files: Vec<PathBuf> = Vec::new();
            let mut seen_splits: HashSet<String> = HashSet::new();
            for g in &dir_ggufs {
                let Some(fname) = g.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if gguf::is_projector_filename(fname)
                    || gguf::is_draft_filename(fname)
                    || gguf::is_other_companion_filename(fname)
                {
                    continue;
                }
                if let Some((base, _, _)) = parse_split_gguf_name(fname) {
                    if seen_splits.insert(base) {
                        target_files.push(g.clone());
                    }
                } else {
                    target_files.push(g.clone());
                }
            }
            if target_files.is_empty() {
                insp.format = "gguf".to_string();
                insp.errors.push(
                    "directory contains only companion GGUF files (mmproj/dflash), not a primary target model"
                        .to_string(),
                );
                return insp;
            }
            if target_files.len() > 1 {
                insp.warnings.push(format!(
                    "directory contains {} target GGUF variants; inspected '{}'. Specify an exact .gguf file to import a specific variant.",
                    target_files.len(),
                    target_files[0].display()
                ));
            }
            inspect_single_gguf_file(&target_files[0], &mut insp);
            return insp;
        }

        insp.errors.push(
            "directory contains neither a valid MLX safetensors checkpoint nor target GGUF weights"
                .to_string(),
        );
        return insp;
    }

    insp.errors
        .push(format!("unsupported path type at '{}'", path.display()));
    insp
}

fn inspect_single_gguf_file(path: &Path, insp: &mut ImportInspection) {
    let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
        insp.errors.push("invalid GGUF file name".to_string());
        return;
    };
    if !fname.to_ascii_lowercase().ends_with(".gguf") {
        insp.errors
            .push(format!("file '{fname}' is not a .gguf model file"));
        return;
    }
    insp.format = "gguf".to_string();

    let (target_stem, expected_shards, shards) =
        if let Some((base, _, total)) = parse_split_gguf_name(fname) {
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let mut found = Vec::new();
            for part in 1..=total {
                let shard = parent.join(format!("{base}-{part:05}-of-{total:05}.gguf"));
                if shard.exists() {
                    found.push(shard);
                }
            }
            (base, Some(total), found)
        } else {
            (gguf_target_stem(fname), None, vec![path.to_path_buf()])
        };

    if let Some(total) = expected_shards {
        insp.shard_count = Some(total as u16);
        if shards.len() != total as usize {
            let msg = format!(
                "incomplete split GGUF (found {} of {total} parts)",
                shards.len()
            );
            insp.incomplete_reason = Some(msg.clone());
            insp.errors.push(msg);
            return;
        }
    }

    let mut total_bytes: u64 = 0;
    let mut seen_inodes: HashSet<PhysicalAssetKey> = HashSet::new();
    for shard in &shards {
        if let Some(reason) = weight_file_incomplete_reason(shard) {
            insp.incomplete_reason = Some(reason.clone());
            insp.errors.push(reason);
            return;
        }
        let canon = fs::canonicalize(shard).unwrap_or_else(|_| shard.clone());
        let sz = fs::metadata(shard).map(|m| m.len()).unwrap_or(0);
        if physical_key_for(shard, &canon)
            .map(|k| seen_inodes.insert(k))
            .unwrap_or(true)
        {
            total_bytes = total_bytes.saturating_add(sz);
        }
        insp.assets.push(ModelAssetEntry {
            role: "target".to_string(),
            path: shard.to_string_lossy().into_owned(),
            canonical_path: canon.to_string_lossy().into_owned(),
            size_bytes: sz,
            is_symlink: is_symlink_path(shard),
            shared_by: Vec::new(),
        });
    }

    let primary = &shards[0];
    let primary_fname = primary
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(fname);
    let hdr = match read_gguf_header(primary) {
        Ok(h) => h,
        Err(err) => {
            insp.incomplete_reason = Some(err.clone());
            insp.errors.push(format!("invalid GGUF header: {err}"));
            return;
        }
    };

    if hdr.role(primary_fname) != GgufRole::TargetModel {
        insp.errors.push(format!(
            "GGUF file '{primary_fname}' is a companion asset ({:?}), not a primary target model",
            hdr.role(primary_fname)
        ));
        return;
    }

    if expected_shards.is_none()
        && let Some(sc) = hdr.split_count
        && sc > 1
    {
        let msg = format!("incomplete split GGUF (header declares {sc} parts)");
        insp.incomplete_reason = Some(msg.clone());
        insp.errors.push(msg);
        return;
    }

    insp.complete = true;
    insp.architecture = hdr.architecture.clone();
    insp.quantization = hdr.quantization_label(primary_fname);

    let parent_name = primary
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("local");
    let owner = primary
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str());
    insp.suggested_model_id = Some(build_gguf_model_id(owner, parent_name, &target_stem));

    let family = detect_gguf_family(&hdr);
    insp.family = family.map(ToString::to_string);
    insp.draft_compatible = family.is_some();

    if let Some(fam) = family {
        let dir_ggufs: Vec<PathBuf> = primary
            .parent()
            .and_then(|d| fs::read_dir(d).ok())
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        let (mm_path, mm_size, mm_status) = find_compatible_mmproj_in_dir(&dir_ggufs, fam);
        if let Some(ref mp) = mm_path {
            let mp_path = Path::new(mp);
            let canon = fs::canonicalize(mp_path).unwrap_or_else(|_| mp_path.to_path_buf());
            if physical_key_for(mp_path, &canon)
                .map(|k| seen_inodes.insert(k))
                .unwrap_or(true)
            {
                total_bytes = total_bytes.saturating_add(mm_size);
            }
            insp.assets.push(ModelAssetEntry {
                role: "mmproj".to_string(),
                path: mp.clone(),
                canonical_path: canon.to_string_lossy().into_owned(),
                size_bytes: mm_size,
                is_symlink: is_symlink_path(mp_path),
                shared_by: Vec::new(),
            });
        } else if expected_projector_type(fam).is_some() {
            insp.warnings.push(
                "No local mmproj found in this directory; Mira will auto-share a compatible same-family projector if one is installed."
                    .to_string(),
            );
        }
        insp.supports_vision = mm_path.is_some();
        insp.supports_video = insp.supports_vision && family_supports_video(fam);
        insp.mmproj_path = mm_path;
        insp.vision_status = mm_status;
    } else {
        insp.warnings.push(format!(
            "GGUF architecture '{}' is not in Splash native family registry; importable as unmanaged/custom entry",
            hdr.architecture.as_deref().unwrap_or("unknown")
        ));
    }

    insp.logical_size_bytes = total_bytes;
    insp.valid = insp.errors.is_empty();
}

fn inspect_mlx_dir(dir: &Path, insp: &mut ImportInspection) {
    insp.format = "mlx".to_string();
    let cfg_path = dir.join("config.json");
    let cfg: serde_json::Value = match fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
    {
        Some(v) => v,
        None => {
            insp.errors
                .push("invalid or unreadable config.json".to_string());
            return;
        }
    };

    if is_draft_config(&cfg) {
        insp.errors.push(
            "directory is a DFlash2 companion draft checkpoint, not a primary target model"
                .to_string(),
        );
        return;
    }

    let mut files = Vec::new();
    collect_dir_files_bounded(dir, 2, &mut files);
    let safetensors: Vec<&PathBuf> = files
        .iter()
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
        .collect();
    if safetensors.is_empty() {
        insp.errors
            .push("no .safetensors weight files found in checkpoint directory".to_string());
        return;
    }

    for st in &safetensors {
        if let Some(reason) = weight_file_incomplete_reason(st) {
            insp.incomplete_reason = Some(reason.clone());
            insp.errors.push(reason);
            return;
        }
    }

    let mut seen_inodes: HashSet<PhysicalAssetKey> = HashSet::new();
    let mut total_bytes: u64 = 0;
    for f in &files {
        let canon = fs::canonicalize(f).unwrap_or_else(|_| f.clone());
        let sz = fs::metadata(f).map(|m| m.len()).unwrap_or(0);
        if physical_key_for(f, &canon)
            .map(|k| seen_inodes.insert(k))
            .unwrap_or(true)
        {
            total_bytes = total_bytes.saturating_add(sz);
        }
        insp.assets.push(ModelAssetEntry {
            role: classify_mlx_file_role(f).to_string(),
            path: f.to_string_lossy().into_owned(),
            canonical_path: canon.to_string_lossy().into_owned(),
            size_bytes: sz,
            is_symlink: is_symlink_path(f) || is_symlink_path(dir),
            shared_by: Vec::new(),
        });
    }

    let tc = cfg
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(&cfg);
    insp.architecture = tc
        .get("model_type")
        .or_else(|| cfg.get("model_type"))
        .and_then(|v| v.as_str())
        .map(ToString::to_string);

    let basename = dir.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    insp.quantization = infer_mlx_quantization(&cfg, basename);
    insp.suggested_model_id = Some(format!("local/{basename}"));

    if !has_standard_tokenizer(dir) {
        insp.warnings.push(
            "missing standard tokenizer.json or custom auto_map present in tokenizer_config.json"
                .to_string(),
        );
    }

    let family = detect_family(&cfg);
    insp.family = family.map(ToString::to_string);
    insp.draft_compatible = family.is_some();

    if let Some(fam) = family {
        let fam_vision = family_supports_vision(fam);
        let has_vision_cfg = cfg.get("vision_config").is_some();
        insp.supports_vision = fam_vision
            && (has_vision_cfg
                || matches!(
                    fam,
                    "Qwen4-35B-A3B"
                        | "Qwen3.8-Flash-Next"
                        | "Qwen3.8-27B"
                        | "Qwen3.6-35B-A3B"
                        | "Qwen3.5-122B-A10B"
                ));
        insp.supports_video = insp.supports_vision && family_supports_video(fam);
        insp.vision_status = if !fam_vision {
            "unsupported".to_string()
        } else if insp.supports_vision {
            "ready".to_string()
        } else {
            "text_only".to_string()
        };
    } else {
        insp.vision_status = if cfg.get("vision_config").is_some() {
            "ready".to_string()
        } else {
            "text_only".to_string()
        };
    }

    insp.complete = true;
    insp.logical_size_bytes = total_bytes;
    insp.valid = insp.errors.is_empty();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{DiscoveryOptions, discover_models_with_options};
    use crate::gguf::test_util::{TestGgufVal, write_test_gguf};

    #[test]
    fn mlx_delete_preserves_unrelated_files_and_linked_directories() {
        for discovered in [true, false] {
            let root = std::env::temp_dir().join(format!("mira-delete-{}", Uuid::new_v4()));
            let model = root.join("checkpoint");
            let sibling = root.join("sibling");
            fs::create_dir_all(model.join("experiments")).unwrap();
            fs::create_dir_all(&sibling).unwrap();
            let own = [
                "model-00001-of-00001.safetensors",
                "config.json",
                "tokenizer.json",
            ];
            for name in own {
                fs::write(model.join(name), b"{}").unwrap();
            }
            let unrelated = [
                model.join("notes.txt"),
                model.join("sample.json"),
                model.join("adapter.safetensors"),
                model.join("experiments/model.safetensors"),
                sibling.join("model.safetensors"),
            ];
            for path in &unrelated {
                fs::write(path, b"keep").unwrap();
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(&sibling, model.join("linked")).unwrap();
            let id = "local/checkpoint";
            let mut specs = BTreeMap::new();
            if discovered {
                specs.insert(
                    id.to_string(),
                    ModelSpec {
                        model_id: id.to_string(),
                        model_dir: model.to_string_lossy().into_owned(),
                        format: "mlx".to_string(),
                        ..Default::default()
                    },
                );
            }
            let ctx = MacDeleteContext {
                authorized_roots: vec![root.clone()],
                imported_in_place: true,
                data_dir: root.join("data"),
                ..Default::default()
            };
            let plan = build_mac_delete_plan(id, &specs, Some(&model), &ctx, true);
            assert!(!plan.blocked, "{:?}", plan.block_reasons);
            assert_eq!(
                plan.files_to_delete.len(),
                own.len(),
                "{:?}",
                plan.files_to_delete
            );
            execute_mac_delete_plan(&plan.plan_token, id, &specs, Some(&model), &ctx, true, true)
                .unwrap();
            for path in &unrelated {
                assert_eq!(fs::read(path).unwrap(), b"keep");
            }
            for name in own {
                assert!(!model.join(name).exists());
            }
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn wrapper_symlinks_and_dir_symlinks_compute_accurate_logical_vs_exclusive_bytes() {
        use std::os::unix::fs::symlink;

        let tmp = std::env::temp_dir().join(format!("mira_assets_wrap_{}", Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");
        fs::create_dir_all(&hf).unwrap();

        // 1. Real backing directory (not discovered directly because of custom auto_map tokenizer)
        let backing = models
            .join("dsif2012")
            .join("Qwen4-35B-A3B-Uncensored-oQ4e-mtp");
        fs::create_dir_all(&backing).unwrap();
        let weight_bytes = vec![7u8; 4096];
        fs::write(
            backing.join("model-00001-of-00001.safetensors"),
            &weight_bytes,
        )
        .unwrap();
        fs::write(
            backing.join("config.json"),
            r#"{"text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40}}"#,
        )
        .unwrap();
        fs::write(backing.join("tokenizer.json"), "{}").unwrap();
        fs::write(backing.join("tokenizer_config.json"), r#"{"auto_map":{}}"#).unwrap();

        // Wrapper dir with real local tokenizer + symlinked safetensors/config -> backing
        let wrapper = models
            .join("splash-wrappers")
            .join("Qwen4-35B-A3B-Uncensored-oQ4e-splash");
        fs::create_dir_all(&wrapper).unwrap();
        symlink(
            backing.join("model-00001-of-00001.safetensors"),
            wrapper.join("model-00001-of-00001.safetensors"),
        )
        .unwrap();
        symlink(backing.join("config.json"), wrapper.join("config.json")).unwrap();
        let tok_bytes = b"{\"version\":\"1.0\"}";
        let tok_cfg_bytes = b"{}";
        fs::write(wrapper.join("tokenizer.json"), tok_bytes).unwrap();
        fs::write(wrapper.join("tokenizer_config.json"), tok_cfg_bytes).unwrap();

        // 2. Directory symlink (mlx-community/Qwen3.8-27B-Heretic-v3-4bit -> strangecreator/...)
        let heretic_real = models
            .join("strangecreator")
            .join("Qwen3.8-27B-OS-Software-Heretic-v3-MLX-4bit-g64-affine");
        fs::create_dir_all(&heretic_real).unwrap();
        fs::write(
            heretic_real.join("config.json"),
            r#"{"text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"num_hidden_layers":64}}"#,
        )
        .unwrap();
        let heretic_weights = vec![9u8; 8192];
        fs::write(heretic_real.join("model.safetensors"), &heretic_weights).unwrap();
        fs::write(heretic_real.join("tokenizer.json"), "{}").unwrap();
        fs::write(heretic_real.join("tokenizer_config.json"), "{}").unwrap();

        let mlx_comm = models.join("mlx-community");
        fs::create_dir_all(&mlx_comm).unwrap();
        let heretic_link = mlx_comm.join("Qwen3.8-27B-Heretic-v3-4bit");
        symlink(&heretic_real, &heretic_link).unwrap();

        let disc = discover_models_with_options(&models, &hf, &DiscoveryOptions::default());
        let graph = compute_mac_asset_graph(&disc.specs);

        // Wrapper model: logical includes 4096B symlinked weights + local tokenizer;
        // exclusive includes ONLY local real files (tokenizer.json + tokenizer_config.json), NOT backing weights!
        let wrap_summary = graph
            .get("local/Qwen4-35B-A3B-Uncensored-oQ4e-splash")
            .expect("wrapper model summary");
        assert!(
            wrap_summary.logical_size_bytes
                >= 4096 + (tok_bytes.len() + tok_cfg_bytes.len()) as u64,
            "wrapper logical_size_bytes must follow symlinks (got {})",
            wrap_summary.logical_size_bytes
        );
        assert_eq!(
            wrap_summary.exclusive_reclaimable_bytes,
            (tok_bytes.len() + tok_cfg_bytes.len()) as u64,
            "wrapper exclusive_reclaimable_bytes must NOT include external backing target weights"
        );
        assert_eq!(
            wrap_summary.symlink_target.as_deref(),
            Some(
                fs::canonicalize(&backing)
                    .unwrap()
                    .to_string_lossy()
                    .as_ref()
            )
        );
        assert!(wrap_summary.assets.iter().any(|a| a.role == "wrapper_link"));

        // Directory symlink model: logical >= 8192B, exclusive == 0B!
        let heretic_summary = graph
            .get("local/Qwen3.8-27B-Heretic-v3-4bit")
            .expect("heretic dir-symlink summary");
        assert!(heretic_summary.logical_size_bytes >= 8192);
        assert_eq!(
            heretic_summary.exclusive_reclaimable_bytes, 0,
            "directory symlink must report 0 exclusive reclaimable bytes so target dir is never blindly deleted"
        );
        assert_eq!(
            heretic_summary.symlink_target.as_deref(),
            Some(
                fs::canonicalize(&heretic_real)
                    .unwrap()
                    .to_string_lossy()
                    .as_ref()
            )
        );

        // Execute safe delete on BOTH the file-symlink wrapper and the directory symlink:
        // neither may EVER delete or traverse into the external backing directories (`dsif2012/...`, `strangecreator/...`)!
        let data_dir = tmp.join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let ctx = MacDeleteContext {
            authorized_roots: vec![models.clone(), hf.clone()],
            data_dir,
            ..Default::default()
        };

        // (a) File-symlink wrapper delete
        let wrap_id = "local/Qwen4-35B-A3B-Uncensored-oQ4e-splash";
        let wrap_plan = build_mac_delete_plan(wrap_id, &disc.specs, None, &ctx, false);
        assert!(!wrap_plan.blocked, "{:?}", wrap_plan.block_reasons);
        let expected_wrap_reclaim = (tok_bytes.len() + tok_cfg_bytes.len()) as u64;
        assert_eq!(wrap_plan.reclaimable_bytes, expected_wrap_reclaim);
        let sum_del_wrap: u64 = wrap_plan.files_to_delete.iter().map(|f| f.size_bytes).sum();
        assert_eq!(sum_del_wrap, wrap_plan.reclaimable_bytes);
        let backing_weight_canon =
            fs::canonicalize(backing.join("model-00001-of-00001.safetensors"))
                .unwrap()
                .to_string_lossy()
                .into_owned();
        assert!(
            wrap_plan
                .shared_kept_files
                .iter()
                .any(|f| f.canonical_path == backing_weight_canon),
            "backing dsif2012 weight must be listed in shared_kept_files"
        );
        let wrap_out = execute_mac_delete_plan(
            &wrap_plan.plan_token,
            wrap_id,
            &disc.specs,
            None,
            &ctx,
            false,
            true,
        )
        .expect("wrapper delete must succeed");
        assert_eq!(wrap_out.reclaimed_bytes, expected_wrap_reclaim);
        assert!(
            backing.join("model-00001-of-00001.safetensors").exists(),
            "backing dsif2012 weights MUST survive wrapper deletion"
        );

        // (b) Directory-symlink delete (must check symlink_metadata BEFORE read_dir, never touch strangecreator/...)
        let heretic_id = "local/Qwen3.8-27B-Heretic-v3-4bit";
        let heretic_plan = build_mac_delete_plan(heretic_id, &disc.specs, None, &ctx, false);
        assert!(!heretic_plan.blocked, "{:?}", heretic_plan.block_reasons);
        assert_eq!(heretic_plan.reclaimable_bytes, 0);
        assert_eq!(heretic_plan.files_to_delete.len(), 1);
        assert!(heretic_plan.files_to_delete[0].is_symlink);
        assert_eq!(heretic_plan.files_to_delete[0].size_bytes, 0);
        let heretic_out = execute_mac_delete_plan(
            &heretic_plan.plan_token,
            heretic_id,
            &disc.specs,
            None,
            &ctx,
            false,
            true,
        )
        .expect("dir symlink delete must succeed");
        assert_eq!(heretic_out.reclaimed_bytes, 0);
        assert!(
            fs::symlink_metadata(&heretic_link).is_err(),
            "dir symlink itself should be removed/moved"
        );
        assert!(
            heretic_real.join("model.safetensors").exists(),
            "strangecreator backing directory and weights MUST survive symlink removal"
        );
        assert!(
            mlx_comm.is_dir(),
            "parent owner directory mlx-community must remain intact"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn deleting_official_glimmer_preserves_shared_mmproj_and_draft_and_rejects_stale_token() {
        let tmp = std::env::temp_dir().join(format!("mira_assets_del_{}", Uuid::new_v4()));
        let models = tmp.join("models");
        let hf = tmp.join("hf");
        let data_dir = tmp.join("data");
        fs::create_dir_all(&hf).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let official_dir = models.join("meta-models").join("Muse-Glimmer-1.5-30B-GGUF");
        fs::create_dir_all(&official_dir).unwrap();
        let official_gguf = official_dir.join("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        write_test_gguf(
            &official_gguf,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("general.file_type", TestGgufVal::U32(14)),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
            ],
        );
        let mmproj_gguf = official_dir.join("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
        write_test_gguf(
            &mmproj_gguf,
            &[
                ("general.architecture", TestGgufVal::Str("clip")),
                ("general.type", TestGgufVal::Str("mmproj")),
                (
                    "clip.vision.projector_type",
                    TestGgufVal::Str("muse-glimmer-1.5"),
                ),
            ],
        );
        let co_dflash_gguf = official_dir.join("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        write_test_gguf(
            &co_dflash_gguf,
            &[("general.architecture", TestGgufVal::Str("dflash"))],
        );

        let comm_dir = models
            .join("mrfakename")
            .join("Muse-Glimmer-1.5-30B-abliterated-GGUF");
        fs::create_dir_all(&comm_dir).unwrap();
        let comm_gguf = comm_dir.join("Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf");
        write_test_gguf(
            &comm_gguf,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("general.file_type", TestGgufVal::U32(14)),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
            ],
        );

        let draft_dir = models
            .join("meta-models")
            .join("Muse-Glimmer-1.5-30B-assistant");
        fs::create_dir_all(&draft_dir).unwrap();
        fs::write(
            draft_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","hidden_size":6656,"num_hidden_layers":5,"num_target_layers":52,"dtype":"bfloat16","dflash_config":{"block_size":16}}"#,
        )
        .unwrap();
        fs::write(draft_dir.join("model.safetensors"), b"bf16-draft-weights").unwrap();

        let disc = discover_models_with_options(&models, &hf, &DiscoveryOptions::default());
        let official_id = "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K";
        let comm_id = "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF:INT4-Q4_K";

        // Verify community model auto-mounted shared mmproj
        assert!(disc.specs[comm_id].mmproj_shared);
        assert_eq!(disc.specs[comm_id].vision_status, "shared_mmproj");

        let ctx = MacDeleteContext {
            authorized_roots: vec![models.clone(), hf.clone()],
            data_dir: data_dir.clone(),
            ..Default::default()
        };

        let official_size = fs::metadata(&official_gguf).unwrap().len();
        let plan = build_mac_delete_plan(official_id, &disc.specs, None, &ctx, false);
        assert!(
            !plan.blocked,
            "unblocked delete plan expected: {:?}",
            plan.block_reasons
        );
        assert!(plan.recoverable);
        assert_eq!(plan.reclaimable_bytes, official_size);
        assert_eq!(plan.files_to_delete.len(), 1);
        assert_eq!(
            plan.files_to_delete[0].path,
            official_gguf.to_string_lossy().as_ref()
        );
        // Both shared mmproj and draft files must be in shared_kept_files!
        let mmproj_canon = fs::canonicalize(&mmproj_gguf)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let draft_canon = fs::canonicalize(draft_dir.join("model.safetensors"))
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(
            plan.shared_kept_files
                .iter()
                .any(|f| f.canonical_path == mmproj_canon),
            "shared mmproj must be kept"
        );
        assert!(
            plan.shared_kept_files
                .iter()
                .any(|f| f.canonical_path == draft_canon),
            "shared draft must be kept"
        );

        // Stale plan_token must be rejected!
        let stale_err = execute_mac_delete_plan(
            "deadbeef",
            official_id,
            &disc.specs,
            None,
            &ctx,
            false,
            true,
        )
        .unwrap_err();
        assert!(matches!(
            stale_err,
            DeleteExecuteError::StalePlanToken { .. }
        ));

        // confirm=false must be rejected!
        let unconfirmed = execute_mac_delete_plan(
            &plan.plan_token,
            official_id,
            &disc.specs,
            None,
            &ctx,
            false,
            false,
        )
        .unwrap_err();
        assert_eq!(unconfirmed, DeleteExecuteError::NotConfirmed);

        // Execute recoverable delete!
        let outcome = execute_mac_delete_plan(
            &plan.plan_token,
            official_id,
            &disc.specs,
            None,
            &ctx,
            false,
            true,
        )
        .expect("recoverable delete must succeed");
        assert_eq!(outcome.reclaimed_bytes, official_size);
        assert_eq!(outcome.deleted_files.len(), 1);
        let trash_dir = outcome
            .trash_dir
            .expect("recoverable delete must populate trash_dir");
        assert!(Path::new(&trash_dir).is_dir());
        assert!(
            !official_gguf.exists(),
            "official main GGUF should be moved to trash"
        );
        assert!(mmproj_gguf.exists(), "shared mmproj MUST survive deletion");
        assert!(
            co_dflash_gguf.exists(),
            "co-located companion dflash GGUF MUST survive deletion"
        );
        assert!(
            draft_dir.join("model.safetensors").exists(),
            "shared draft MUST survive deletion"
        );
        assert!(outcome.remaining_refs.contains(&mmproj_canon));

        // Re-scan after deletion: community abliterated Glimmer STILL auto-mounts official shared mmproj + BF16 draft!
        let post_disc = discover_models_with_options(&models, &hf, &DiscoveryOptions::default());
        assert_eq!(post_disc.specs.len(), 1);
        let post_comm = &post_disc.specs[comm_id];
        assert!(post_comm.mmproj_shared);
        assert!(post_comm.supports_vision);
        assert!(post_comm.supports_video);
        assert_eq!(post_comm.vision_status, "shared_mmproj");
        assert_eq!(
            post_comm.mmproj_path.as_deref(),
            Some(mmproj_gguf.to_string_lossy().as_ref())
        );
        assert_eq!(
            post_comm.draft_dir.as_deref(),
            Some(draft_dir.to_string_lossy().as_ref())
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn delete_plan_blocks_pinned_default_inflight_active_job_and_path_traversal() {
        let tmp = std::env::temp_dir().join(format!("mira_assets_blk_{}", Uuid::new_v4()));
        let auth_root = tmp.join("authorized");
        let outside_dir = tmp.join("outside");
        let data_dir = tmp.join("data");
        fs::create_dir_all(&auth_root).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let outside_file = outside_dir.join("secret.gguf");
        fs::write(&outside_file, b"do-not-delete").unwrap();

        let m_dir = auth_root.join("org").join("Test-Glimmer-GGUF");
        fs::create_dir_all(&m_dir).unwrap();
        let m_file = m_dir.join("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        write_test_gguf(
            &m_file,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
            ],
        );

        let disc =
            discover_models_with_options(&auth_root, &tmp.join("hf"), &DiscoveryOptions::default());
        let model_id = disc.ordered_ids[0].clone();

        // 1. Default + pinned + inflight + active job all block!
        let mut pinned = HashSet::new();
        pinned.insert(model_id.clone());
        let mut inflight = HashMap::new();
        inflight.insert(model_id.clone(), 2);
        let mut active_jobs = HashSet::new();
        active_jobs.insert(model_id.clone());

        let blocked_ctx = MacDeleteContext {
            authorized_roots: vec![auth_root.clone()],
            imported_in_place: false,
            data_dir: data_dir.clone(),
            default_model: Some(model_id.clone()),
            pinned_models: pinned,
            inflight_counts: inflight,
            loaded_models: HashSet::new(),
            active_job_models: active_jobs,
        };
        let plan = build_mac_delete_plan(&model_id, &disc.specs, None, &blocked_ctx, false);
        assert!(plan.blocked);
        assert_eq!(plan.block_reasons.len(), 4);
        let exec_err = execute_mac_delete_plan(
            &plan.plan_token,
            &model_id,
            &disc.specs,
            None,
            &blocked_ctx,
            false,
            true,
        )
        .unwrap_err();
        assert!(matches!(exec_err, DeleteExecuteError::PlanBlocked(_)));

        // 2. Path traversal and unmanaged outside-root path refused!
        let clean_ctx = MacDeleteContext {
            authorized_roots: vec![auth_root.clone()],
            data_dir: data_dir.clone(),
            ..Default::default()
        };
        let traversal = auth_root.join("..").join("outside").join("secret.gguf");
        let trav_plan = build_mac_delete_plan(
            "custom/escape",
            &disc.specs,
            Some(&traversal),
            &clean_ctx,
            true,
        );
        assert!(trav_plan.blocked);
        assert!(trav_plan.files_to_delete.is_empty());

        let outside_plan = build_mac_delete_plan(
            "custom/outside",
            &disc.specs,
            Some(&outside_file),
            &clean_ctx,
            true,
        );
        assert!(outside_plan.blocked);
        assert!(outside_plan.files_to_delete.is_empty());
        assert!(outside_file.exists());

        // 3. Permanent delete works when unblocked and confirmed!
        let perm_plan = build_mac_delete_plan(&model_id, &disc.specs, None, &clean_ctx, true);
        assert!(!perm_plan.blocked);
        assert!(!perm_plan.recoverable);
        let perm_out = execute_mac_delete_plan(
            &perm_plan.plan_token,
            &model_id,
            &disc.specs,
            None,
            &clean_ctx,
            true,
            true,
        )
        .unwrap();
        assert!(perm_out.trash_dir.is_none());
        assert!(!m_file.exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn inspect_import_path_validates_gguf_mlx_and_rejects_incomplete_or_companion() {
        let tmp = std::env::temp_dir().join(format!("mira_assets_imp_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        // 1. Valid GGUF with local mmproj
        let gdir = tmp.join("meta-models").join("Muse-Glimmer-1.5-30B-GGUF");
        fs::create_dir_all(&gdir).unwrap();
        let gfile = gdir.join("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        write_test_gguf(
            &gfile,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("general.file_type", TestGgufVal::U32(14)),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
            ],
        );
        let mmfile = gdir.join("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
        write_test_gguf(
            &mmfile,
            &[
                ("general.architecture", TestGgufVal::Str("clip")),
                ("general.type", TestGgufVal::Str("mmproj")),
                (
                    "clip.vision.projector_type",
                    TestGgufVal::Str("muse-glimmer-1.5"),
                ),
            ],
        );

        let g_insp = inspect_import_path(&gfile);
        assert!(g_insp.valid, "errors: {:?}", g_insp.errors);
        assert_eq!(g_insp.format, "gguf");
        assert_eq!(g_insp.family.as_deref(), Some("Muse-Glimmer-1.5-30B"));
        assert_eq!(g_insp.quantization.as_deref(), Some("INT4-Q4_K"));
        assert!(g_insp.supports_vision);
        assert!(g_insp.supports_video);
        assert!(g_insp.draft_compatible);
        assert_eq!(g_insp.vision_status, "ready");

        // 2. Reject importing standalone mmproj as primary model
        let mm_insp = inspect_import_path(&mmfile);
        assert!(!mm_insp.valid);
        assert!(mm_insp.errors.iter().any(|e| e.contains("companion")));

        // 3. Reject incomplete download with .aria2 sidecar
        fs::write(
            gdir.join("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf.aria2"),
            b"dl",
        )
        .unwrap();
        let inc_insp = inspect_import_path(&gfile);
        assert!(!inc_insp.valid);
        assert!(!inc_insp.complete);
        assert!(inc_insp.incomplete_reason.is_some());

        // 4. Valid MLX checkpoint directory
        let mlx_dir = tmp.join("mlx-community").join("Qwen4-35B-A3B-4bit");
        fs::create_dir_all(&mlx_dir).unwrap();
        fs::write(
            mlx_dir.join("config.json"),
            r#"{"text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40},"quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(mlx_dir.join("model.safetensors"), b"weights1234").unwrap();
        fs::write(mlx_dir.join("tokenizer.json"), "{}").unwrap();
        fs::write(mlx_dir.join("tokenizer_config.json"), "{}").unwrap();

        let mlx_insp = inspect_import_path(&mlx_dir);
        assert!(mlx_insp.valid, "errors: {:?}", mlx_insp.errors);
        assert_eq!(mlx_insp.format, "mlx");
        assert_eq!(mlx_insp.family.as_deref(), Some("Qwen4-35B-A3B"));
        assert_eq!(mlx_insp.quantization.as_deref(), Some("4bit"));
        assert!(mlx_insp.supports_vision);
        assert!(mlx_insp.draft_compatible);

        // 5. Reject DFlash2 draft directory
        let draft_dir = tmp.join("Muse-Glimmer-1.5-30B-assistant");
        fs::create_dir_all(&draft_dir).unwrap();
        fs::write(
            draft_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"dflash_config":{"block_size":16}}"#,
        )
        .unwrap();
        fs::write(draft_dir.join("model.safetensors"), b"draft").unwrap();
        let draft_insp = inspect_import_path(&draft_dir);
        assert!(!draft_insp.valid);

        let _ = fs::remove_dir_all(&tmp);
    }
}
