use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Minimum recommended short edge (px) for a face reference anchor.
pub const MIN_RECOMMENDED_REF_SHORT_EDGE: u32 = 768;

/// Recommended canvas short edge floor (px) when auto-sizing from a single reference image.
pub const AUTO_SINGLE_REF_MIN_SHORT_EDGE: u32 = 1024;

/// Maximum recommended step count for distilled few-step image models (e.g. 6-step H3, 8-step Z-Image-Turbo).
pub const DISTILLED_IMAGE_WARN_STEPS: u32 = 12;

/// Maximum reference images accepted by multi-reference image/video backends (including characters and pose refs).
pub const MAX_REFERENCE_IMAGES: usize = 9;

/// Stored character profile (`~/.local/share/mira/characters/<id>/profile.json` or project dir).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterProfile {
    pub id: String,
    pub name: String,
    /// Relative filename inside the character directory (e.g. `face.png`) or absolute path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_image: Option<String>,
    /// Quantitative hard constraints injected into prompts (height, build, hair, explicit exclusions).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<String>,
    /// Optional default negative prompt exclusions for this character.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative: Option<String>,
    /// Optional linked voice ID for `mira tts` / multi-modal consistency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
}

/// Resolved on-disk character record with validated face image path & dimensions.
#[derive(Debug, Clone, Serialize)]
pub struct ResolvedCharacter {
    pub profile: CharacterProfile,
    pub dir: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_dimensions: Option<(u32, u32)>,
}

/// Parse pixel `(width, height)` from raw PNG, JPEG, WebP, or GIF bytes with zero external crates.
pub fn inspect_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    // 1. PNG: 8-byte signature + length(4) + "IHDR"(4) + width(4 BE) + height(4 BE)
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }

    // 2. GIF: "GIF87a" or "GIF89a" + width(2 LE) + height(2 LE)
    if bytes.len() >= 10 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        let w = u16::from_le_bytes([bytes[6], bytes[7]]) as u32;
        let h = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }

    // 3. WebP: "RIFF" + size(4) + "WEBP" + chunk header ("VP8 ", "VP8L", "VP8X")
    if bytes.len() >= 30 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let chunk = &bytes[12..16];
        if chunk == b"VP8X" && bytes.len() >= 30 {
            let w = 1 + (bytes[24] as u32 | ((bytes[25] as u32) << 8) | ((bytes[26] as u32) << 16));
            let h = 1 + (bytes[27] as u32 | ((bytes[28] as u32) << 8) | ((bytes[29] as u32) << 16));
            if w > 0 && h > 0 {
                return Some((w, h));
            }
        } else if chunk == b"VP8 " && bytes.len() >= 30 && bytes[23..26] == [0x9D, 0x01, 0x2A] {
            let w = (u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF) as u32;
            let h = (u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF) as u32;
            if w > 0 && h > 0 {
                return Some((w, h));
            }
        } else if chunk == b"VP8L" && bytes.len() >= 25 && bytes[20] == 0x2F {
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let w = (bits & 0x3FFF) + 1;
            let h = ((bits >> 14) & 0x3FFF) + 1;
            if w > 0 && h > 0 {
                return Some((w, h));
            }
        }
    }

    // 4. JPEG: 0xFF 0xD8 followed by marker segments until SOF0..SOF3/SOF5..SOF7/SOF9..SOF11/SOF13..SOF15
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 3 < bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < bytes.len() && bytes[i] == 0xFF {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                // EOI or SOS (scan data)
                break;
            }
            if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
                continue;
            }
            if i + 1 >= bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > bytes.len() {
                break;
            }
            let is_sof = matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            );
            if is_sof && seg_len >= 7 {
                let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
                let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
            i += seg_len;
        }
    }

    None
}

/// Inspect dimensions of a base64-encoded (or `data:image/...;base64,...`) image payload.
pub fn inspect_base64_image_dimensions(raw: &str) -> Option<(u32, u32)> {
    let payload = raw.trim();
    let b64 = if payload.starts_with("data:") {
        payload.split_once(',').map(|(_, rest)| rest)?
    } else {
        payload
    };
    let decoded = decode_base64_prefix(b64, 65_536)?;
    inspect_image_dimensions(&decoded)
}

/// Decode at most `max_bytes` from standard base64 so JPEG headers with EXIF blocks can be scanned
/// without decoding multi-megabyte image bodies on the control plane.
fn decode_base64_prefix(input: &str, max_bytes: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(max_bytes.min(4096));
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                if count == 2 {
                    out.push((buf[0] << 2) | (buf[1] >> 4));
                } else if count == 3 {
                    out.push((buf[0] << 2) | (buf[1] >> 4));
                    out.push((buf[1] << 4) | (buf[2] >> 2));
                }
                break;
            }
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        buf[count] = val;
        count += 1;
        if count == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            out.push((buf[1] << 4) | (buf[2] >> 2));
            out.push((buf[2] << 6) | buf[3]);
            count = 0;
            if out.len() >= max_bytes {
                break;
            }
        }
    }
    Some(out)
}

/// Compute an aspect-preserving canvas `(w, h)` from a single reference image when the caller did
/// not specify explicit dimensions, guaranteeing a minimum short edge (default 1024px) so low-res
/// references never collapse the generated canvas into tiny unreadable portraits.
pub fn resolve_auto_single_ref_canvas(
    ref_w: u32,
    ref_h: u32,
    min_short_edge: u32,
    max_edge: u32,
) -> (u32, u32) {
    if ref_w == 0 || ref_h == 0 {
        return (min_short_edge, min_short_edge);
    }
    let short = ref_w.min(ref_h) as f64;
    let long = ref_w.max(ref_h) as f64;
    let mut scale = if short < min_short_edge as f64 {
        min_short_edge as f64 / short
    } else {
        1.0
    };
    if long * scale > max_edge as f64 {
        scale = max_edge as f64 / long;
    }
    let align32 = |v: f64| -> u32 {
        let clamped = (v.round() as u32).clamp(512, max_edge);
        (((clamped + 16) / 32) * 32).clamp(512, max_edge)
    };
    (align32(ref_w as f64 * scale), align32(ref_h as f64 * scale))
}

/// Return the recommended step count if `model` is a known few-step distilled image model.
pub fn distilled_image_model_recommended_steps(model: &str) -> Option<u32> {
    let low = model.trim().to_ascii_lowercase();
    if low.contains("minimax-h3-image") || low.contains("h3-image") {
        Some(6)
    } else if low.contains("z-image-turbo") {
        Some(8)
    } else {
        None
    }
}

/// Return a warning string when `steps` is excessively high for a few-step distilled image model.
pub fn check_distilled_image_steps_warning(model: &str, steps: u32) -> Option<String> {
    let rec = distilled_image_model_recommended_steps(model)?;
    if steps > DISTILLED_IMAGE_WARN_STEPS {
        Some(format!(
            "model '{model}' is a {rec}-step distilled model; steps={steps} degrades face/detail sharpness. Use default {rec} steps and increase canvas width/height instead (e.g. 960x1280 or 1280x1280)."
        ))
    } else {
        None
    }
}

/// Return a warning string when a reference image has a short edge below 768px.
pub fn check_ref_resolution_warning(label: &str, dims: (u32, u32)) -> Option<String> {
    let (w, h) = dims;
    let short = w.min(h);
    if short < MIN_RECOMMENDED_REF_SHORT_EDGE {
        Some(format!(
            "{label} is {w}x{h} (short edge {short}px < {MIN_RECOMMENDED_REF_SHORT_EDGE}px): face likeness may degrade on full-body shots. Consider generating a 1024x1024 face anchor first via `mira char anchor`."
        ))
    } else {
        None
    }
}

/// Validate a global character slug (`[A-Za-z0-9_-]`, 1..=64 chars, no leading dot/dash).
pub fn validate_character_id(id: &str) -> Result<String> {
    let trimmed = id.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err(anyhow!("character id must be 1..=64 characters"));
    }
    if trimmed.starts_with('.') || trimmed.starts_with('-') {
        return Err(anyhow!("character id must not start with '.' or '-'"));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(anyhow!(
            "character id '{trimmed}' may only contain ASCII letters, digits, '_' and '-'"
        ));
    }
    Ok(trimmed.to_string())
}

/// Check whether a `--char` argument refers to a filesystem path rather than a global character ID.
pub fn is_character_path_arg(raw: &str) -> bool {
    let s = raw.trim();
    s.starts_with('.')
        || s.starts_with('/')
        || s.starts_with('~')
        || s.contains('/')
        || s.contains('\\')
        || s.ends_with(".json")
}

/// Discover all saved characters under `characters_dir`.
pub fn list_characters(characters_dir: &Path) -> Vec<ResolvedCharacter> {
    let mut out = Vec::new();
    if !characters_dir.is_dir() {
        return out;
    }
    let Ok(entries) = fs::read_dir(characters_dir) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if let Ok(resolved) = load_character_from_dir(&dir) {
            out.push(resolved);
        }
    }
    out
}

/// Resolve a saved character strictly by global slug under `characters_dir` (rejects filesystem paths).
/// Use this on HTTP/API trust boundaries so callers cannot traverse outside `characters_dir`.
pub fn resolve_character_by_id(characters_dir: &Path, id: &str) -> Result<ResolvedCharacter> {
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("character id must not be empty"));
    }
    let valid = validate_character_id(trimmed)?;
    let dir = characters_dir.join(&valid);
    if !dir.is_dir() {
        return Err(anyhow!(
            "character '{valid}' not found in {} (create one with `mira char save {valid} --face <img.png>`)",
            characters_dir.display()
        ));
    }
    load_character_from_dir(&dir)
}

/// Normalize single + repeated/comma-separated character specs while preserving order and deduplicating.
pub fn parse_character_specs(single: Option<&str>, list: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_raw = |raw: &str| {
        for part in raw.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() && !out.iter().any(|existing: &String| existing == trimmed) {
                out.push(trimmed.to_string());
            }
        }
    };
    if let Some(s) = single {
        push_raw(s);
    }
    for item in list {
        push_raw(item);
    }
    out
}

/// Resolve a character by global slug (under `characters_dir`) OR by direct local project path
/// (either a directory containing `profile.json` / `face.png` or a direct path to `profile.json`).
pub fn resolve_character(characters_dir: &Path, id_or_path: &str) -> Result<ResolvedCharacter> {
    let trimmed = id_or_path.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("character id or path must not be empty"));
    }
    if is_character_path_arg(trimmed) {
        let expanded = crate::config::expand_tilde(trimmed);
        if expanded.is_file() {
            return load_character_from_profile_file(&expanded);
        }
        if expanded.is_dir() {
            return load_character_from_dir(&expanded);
        }
        return Err(anyhow!("character path not found: {}", expanded.display()));
    }

    resolve_character_by_id(characters_dir, trimmed)
}

fn find_default_face_in_dir(dir: &Path) -> Option<PathBuf> {
    for name in ["face.png", "face.jpg", "face.jpeg", "face.webp"] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn load_character_from_profile_file(profile_path: &Path) -> Result<ResolvedCharacter> {
    let dir = profile_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let raw = fs::read_to_string(profile_path)
        .with_context(|| format!("failed to read {}", profile_path.display()))?;
    let mut profile: CharacterProfile = serde_json::from_str(&raw)
        .with_context(|| format!("invalid character JSON in {}", profile_path.display()))?;
    if profile.id.trim().is_empty() {
        profile.id = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("character")
            .to_string();
    }
    if profile.name.trim().is_empty() {
        profile.name = profile.id.clone();
    }
    resolve_face_for_profile(dir, profile)
}

pub fn load_character_from_dir(dir: &Path) -> Result<ResolvedCharacter> {
    let profile_path = dir.join("profile.json");
    if profile_path.is_file() {
        return load_character_from_profile_file(&profile_path);
    }
    let id = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("character")
        .to_string();
    let face = find_default_face_in_dir(dir).ok_or_else(|| {
        anyhow!(
            "directory {} contains neither profile.json nor face.{{png,jpg,webp}}",
            dir.display()
        )
    })?;
    let face_name = face
        .file_name()
        .and_then(|n| n.to_str())
        .map(ToString::to_string);
    let profile = CharacterProfile {
        id: id.clone(),
        name: id,
        face_image: face_name,
        constraints: Vec::new(),
        negative: None,
        voice: None,
    };
    resolve_face_for_profile(dir.to_path_buf(), profile)
}

fn resolve_face_for_profile(dir: PathBuf, profile: CharacterProfile) -> Result<ResolvedCharacter> {
    let face_path = match profile
        .face_image
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => {
            let p = crate::config::expand_tilde(raw);
            let resolved = if p.is_absolute() { p } else { dir.join(p) };
            if resolved.is_file() {
                Some(resolved)
            } else {
                None
            }
        }
        None => find_default_face_in_dir(&dir),
    };

    let face_dimensions = face_path
        .as_deref()
        .and_then(|p| fs::read(p).ok())
        .and_then(|bytes| inspect_image_dimensions(&bytes));

    Ok(ResolvedCharacter {
        profile,
        dir,
        face_path,
        face_dimensions,
    })
}

/// Parameters for creating or updating a character profile.
#[derive(Debug, Default)]
pub struct SaveCharacterParams<'a> {
    pub name: Option<&'a str>,
    pub face_source: Option<&'a Path>,
    pub add_constraints: &'a [String],
    pub clear_constraints: bool,
    pub negative: Option<&'a str>,
    pub voice: Option<&'a str>,
    pub force_low_res: bool,
}

/// Atomically create or update a character profile under `characters_dir/<id>/` (or an explicit dir).
/// Enforces a single primary face anchor and checks face resolution (`>= 768px` short edge unless `force_low_res`).
pub fn save_character(
    characters_dir: &Path,
    id_or_path: &str,
    params: SaveCharacterParams<'_>,
) -> Result<ResolvedCharacter> {
    let (dir, default_id) = if is_character_path_arg(id_or_path) {
        let p = crate::config::expand_tilde(id_or_path);
        let target_dir = if p.extension().and_then(|e| e.to_str()) == Some("json") {
            p.parent()
                .filter(|x| !x.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        } else {
            p
        };
        let fallback_id = target_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("character")
            .to_string();
        (target_dir, fallback_id)
    } else {
        let id = validate_character_id(id_or_path)?;
        (characters_dir.join(&id), id)
    };

    fs::create_dir_all(&dir)
        .with_context(|| format!("failed to create character dir {}", dir.display()))?;

    let profile_path = dir.join("profile.json");
    let mut profile = if profile_path.is_file() {
        let raw = fs::read_to_string(&profile_path)?;
        serde_json::from_str::<CharacterProfile>(&raw).unwrap_or(CharacterProfile {
            id: default_id.clone(),
            name: default_id.clone(),
            face_image: None,
            constraints: Vec::new(),
            negative: None,
            voice: None,
        })
    } else {
        CharacterProfile {
            id: default_id.clone(),
            name: default_id.clone(),
            face_image: None,
            constraints: Vec::new(),
            negative: None,
            voice: None,
        }
    };

    if let Some(n) = params.name.map(str::trim).filter(|s| !s.is_empty()) {
        profile.name = n.to_string();
    }
    if params.clear_constraints {
        profile.constraints.clear();
    }
    for c in params.add_constraints {
        let trimmed = c.trim();
        if !trimmed.is_empty() && !profile.constraints.iter().any(|x| x == trimmed) {
            profile.constraints.push(trimmed.to_string());
        }
    }
    if let Some(neg) = params.negative {
        let trimmed = neg.trim();
        profile.negative = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
    if let Some(v) = params.voice {
        let trimmed = v.trim();
        profile.voice = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }

    if let Some(src) = params.face_source {
        let bytes = fs::read(src)
            .with_context(|| format!("failed to read face anchor image {}", src.display()))?;
        let dims = inspect_image_dimensions(&bytes).ok_or_else(|| {
            anyhow!(
                "unsupported or corrupted image file {} (expected PNG, JPEG, WebP, or GIF)",
                src.display()
            )
        })?;
        let short = dims.0.min(dims.1);
        if short < MIN_RECOMMENDED_REF_SHORT_EDGE && !params.force_low_res {
            return Err(anyhow!(
                "face anchor {} is {}x{} (short edge {}px < {}px). Low-resolution face anchors degrade likeness on full-body shots. Run `mira char anchor {} --from {} --apply` to generate a crisp 1024x1024 face anchor first, or pass --force to save anyway.",
                src.display(),
                dims.0,
                dims.1,
                short,
                MIN_RECOMMENDED_REF_SHORT_EDGE,
                default_id,
                src.display()
            ));
        }

        let ext = src
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .filter(|e| matches!(e.as_str(), "png" | "jpg" | "jpeg" | "webp"))
            .unwrap_or_else(|| "png".to_string());
        let target_name = format!("face.{ext}");
        let target_path = dir.join(&target_name);

        // Enforce single primary face anchor by cleaning stale face.<other_ext> files.
        for stale in ["face.png", "face.jpg", "face.jpeg", "face.webp"] {
            if stale != target_name {
                let p = dir.join(stale);
                if p.is_file() {
                    let _ = fs::remove_file(p);
                }
            }
        }
        atomic_write_bytes(&target_path, &bytes)?;
        profile.face_image = Some(target_name);
    }

    let serialized = serde_json::to_string_pretty(&profile)?;
    atomic_write_bytes(&profile_path, format!("{serialized}\n").as_bytes())?;
    resolve_face_for_profile(dir, profile)
}

/// Delete a global saved character directory strictly anchored inside `characters_dir`.
pub fn delete_character(characters_dir: &Path, id: &str) -> Result<PathBuf> {
    let valid = validate_character_id(id)?;
    let target = characters_dir.join(&valid);
    if !target.is_dir() {
        return Err(anyhow!(
            "character '{valid}' not found in {}",
            characters_dir.display()
        ));
    }
    fs::remove_dir_all(&target)
        .with_context(|| format!("failed to remove character directory {}", target.display()))?;
    Ok(target)
}

fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<()> {
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let tmp = path.with_file_name(format!(
        ".{fname}.tmp.{}.{}",
        std::process::id(),
        &Uuid::new_v4().to_string()[..8]
    ));
    let res = (|| -> Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

fn ordinal_reference_label(slot: usize) -> String {
    match slot {
        1 => "first reference image".to_string(),
        2 => "second reference image".to_string(),
        3 => "third reference image".to_string(),
        4 => "fourth reference image".to_string(),
        5 => "fifth reference image".to_string(),
        6 => "sixth reference image".to_string(),
        7 => "seventh reference image".to_string(),
        8 => "eighth reference image".to_string(),
        9 => "ninth reference image".to_string(),
        n => format!("reference image #{n}"),
    }
}

/// Compose the final prompt for an image/video request when one or more character profiles
/// and/or an explicit `--pose-ref` is active.
///
/// Design invariants:
/// - Characters occupy ordered slots `<Picture start_picture_index> .. <Picture start_picture_index + N - 1>`
///   (with `start_picture_index = 1` for images and standard videos, or `2` when an opening frame precedes characters).
/// - Single-character prompts starting at `<Picture 1>` preserve the compact single-anchor wording.
/// - Multi-character prompts bind both `<Picture k>` (MiniMax-H3) and natural ordinals (`first/second/third reference image`,
///   Qwen-Image-2.1 / NoctQ V4) plus explicit anti-blending instructions so distinct identities never merge.
/// - When `pose_picture_index` is set, explicit identity-isolation wording points to the exact pose slot
///   while protecting all character identity slots.
pub fn compose_multi_character_prompt(
    user_prompt: &str,
    characters: &[&CharacterProfile],
    start_picture_index: usize,
    pose_picture_index: Option<usize>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    let base = user_prompt.trim();
    if !base.is_empty() {
        parts.push(base.to_string());
    }

    let start = start_picture_index.max(1);
    if characters.len() == 1 && start == 1 {
        let ch = characters[0];
        if !base.contains("<Picture 1>") {
            parts.push(
                "Subject identity strictly matches the person in <Picture 1> (keep exact face, facial structure, eyes, and hair)."
                    .to_string(),
            );
        }
        if !ch.constraints.is_empty() {
            parts.push(format!(
                "Strict physical constraints for <Picture 1>: {}.",
                ch.constraints.join("; ")
            ));
        }
    } else if characters.len() == 1 {
        let ch = characters[0];
        let tag = format!("<Picture {start}>");
        let ord = ordinal_reference_label(start);
        if !base.contains(&tag) {
            parts.push(format!(
                "Subject identity strictly matches the person in {tag} ({ord}) (keep exact face, facial structure, eyes, and hair)."
            ));
        }
        if !ch.constraints.is_empty() {
            parts.push(format!(
                "Strict physical constraints for {tag}: {}.",
                ch.constraints.join("; ")
            ));
        }
    } else if characters.len() >= 2 {
        let mut lines = Vec::with_capacity(characters.len() + 1);
        lines.push(
            "Multi-character reference mapping (keep each subject's facial identity, hair, and build strictly distinct with zero face blending across subjects):"
                .to_string(),
        );
        for (offset, ch) in characters.iter().enumerate() {
            let slot = start + offset;
            let ord = ordinal_reference_label(slot);
            let display_name = ch.name.trim();
            let label = if display_name.is_empty() || display_name.eq_ignore_ascii_case(&ch.id) {
                ch.id.clone()
            } else {
                format!("{display_name} ({})", ch.id)
            };
            let mut line = format!(
                "- Character {} [{label}] = <Picture {slot}> ({ord}): strictly match the exact face, facial structure, eyes, and hair of <Picture {slot}>.",
                offset + 1
            );
            if !ch.constraints.is_empty() {
                line.push_str(&format!(
                    " Strict physical constraints: {}.",
                    ch.constraints.join("; ")
                ));
            }
            lines.push(line);
        }
        parts.push(lines.join("\n"));
    }

    if let Some(pose_idx) = pose_picture_index {
        let pose_idx = pose_idx.max(2);
        if characters.len() <= 1 && start == 1 {
            parts.push(format!(
                "Pose and framing rule: borrow ONLY the body pose, limb placement, camera angle, and framing from <Picture {pose_idx}>. Strictly preserve ONLY the face, hair, and identity from <Picture 1>, completely ignoring the face, hair, and identity of any person in <Picture {pose_idx}>."
            ));
        } else {
            let end_slot = start + characters.len().saturating_sub(1);
            let subject_slots = if start == end_slot {
                format!("<Picture {start}>")
            } else {
                format!("<Picture {start}> through <Picture {end_slot}>")
            };
            parts.push(format!(
                "Pose and framing rule: borrow ONLY the body pose, limb placement, camera angle, and framing from <Picture {pose_idx}>. Strictly preserve ONLY the faces, hair, and identities from {subject_slots}, completely ignoring the face, hair, and identity of any person in <Picture {pose_idx}>."
            ));
        }
    }

    parts.join("\n")
}

/// Merge default negative prompts from one or more character profiles when the caller did not
/// supply an explicit negative prompt override.
pub fn merge_character_negatives(
    explicit_negative: Option<String>,
    characters: &[&CharacterProfile],
) -> Option<String> {
    if let Some(explicit) = explicit_negative.filter(|s| !s.trim().is_empty()) {
        return Some(explicit);
    }
    let mut seen = std::collections::HashSet::new();
    let mut clauses = Vec::new();
    for ch in characters {
        if let Some(raw) = ch.negative.as_deref() {
            for part in raw.split(',') {
                let trimmed = part.trim();
                if !trimmed.is_empty() && seen.insert(trimmed.to_ascii_lowercase()) {
                    clauses.push(trimmed.to_string());
                }
            }
        }
    }
    if clauses.is_empty() {
        None
    } else {
        Some(clauses.join(", "))
    }
}

/// Backwards-compatible single-character prompt composition wrapper.
pub fn compose_consistency_prompt(
    user_prompt: &str,
    character: Option<&CharacterProfile>,
    has_pose_ref: bool,
) -> String {
    let chars: Vec<&CharacterProfile> = character.into_iter().collect();
    compose_multi_character_prompt(user_prompt, &chars, 1, has_pose_ref.then_some(2))
}

/// Build the studio close-up portrait prompt used by `mira char anchor` (two-pass workflow step 1).
pub fn build_head_anchor_prompt(
    character: Option<&CharacterProfile>,
    extra_prompt: Option<&str>,
) -> String {
    let mut parts = vec![
        "1024x1024 ultra-sharp editorial studio head-and-shoulders close-up portrait of the exact person in <Picture 1>, front-facing natural relaxed expression, clear eyes and crisp skin texture, soft even diffused studio lighting, clean neutral light-gray backdrop, 85mm portrait lens, high facial fidelity, centered head and shoulders."
            .to_string(),
    ];
    if let Some(ch) = character
        && !ch.constraints.is_empty()
    {
        parts.push(format!(
            "Preserve these exact subject traits: {}.",
            ch.constraints.join("; ")
        ));
    }
    if let Some(extra) = extra_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(extra.to_string());
    }
    parts.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_png_bytes(w: u32, h: u32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32);
        bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        bytes.extend_from_slice(&13u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&w.to_be_bytes());
        bytes.extend_from_slice(&h.to_be_bytes());
        bytes.extend_from_slice(&[8, 2, 0, 0, 0]);
        bytes
    }

    fn fake_jpeg_bytes(w: u16, h: u16) -> Vec<u8> {
        let mut bytes = vec![0xFF, 0xD8];
        // APP0 segment (length 6)
        bytes.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F']);
        // SOF0 segment (length 11): precision=8, height, width, components=3
        bytes.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        bytes.extend_from_slice(&h.to_be_bytes());
        bytes.extend_from_slice(&w.to_be_bytes());
        bytes.extend_from_slice(&[0x03, 0x01, 0x11, 0x00]);
        bytes.extend_from_slice(&[0xFF, 0xD9]);
        bytes
    }

    #[test]
    fn parses_png_jpeg_gif_and_webp_headers() {
        assert_eq!(
            inspect_image_dimensions(&fake_png_bytes(1024, 768)),
            Some((1024, 768))
        );
        assert_eq!(
            inspect_image_dimensions(&fake_jpeg_bytes(381, 500)),
            Some((381, 500))
        );

        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&640u16.to_le_bytes());
        gif.extend_from_slice(&480u16.to_le_bytes());
        assert_eq!(inspect_image_dimensions(&gif), Some((640, 480)));

        // VP8X WebP: width = 1024 (1023 stored LE24), height = 1280 (1279 stored LE24)
        let mut webp = b"RIFF\x20\x00\x00\x00WEBPVP8X\x0A\x00\x00\x00\x00\x00\x00\x00".to_vec();
        let wm1 = 1023u32;
        let hm1 = 1279u32;
        webp.extend_from_slice(&[
            (wm1 & 0xFF) as u8,
            ((wm1 >> 8) & 0xFF) as u8,
            ((wm1 >> 16) & 0xFF) as u8,
        ]);
        webp.extend_from_slice(&[
            (hm1 & 0xFF) as u8,
            ((hm1 >> 8) & 0xFF) as u8,
            ((hm1 >> 16) & 0xFF) as u8,
        ]);
        assert_eq!(inspect_image_dimensions(&webp), Some((1024, 1280)));
    }

    #[test]
    fn auto_single_ref_canvas_upscales_small_refs_to_1024_short_edge() {
        // 381x500 -> short edge 381 scaled to 1024 -> 1024x1344
        assert_eq!(
            resolve_auto_single_ref_canvas(381, 500, 1024, 2048),
            (1024, 1344)
        );
        // 1024x1024 stays 1024x1024
        assert_eq!(
            resolve_auto_single_ref_canvas(1024, 1024, 1024, 2048),
            (1024, 1024)
        );
        // Oversized 4000x3000 capped to max_edge=2048 -> 2048x1536
        assert_eq!(
            resolve_auto_single_ref_canvas(4000, 3000, 1024, 2048),
            (2048, 1536)
        );
    }

    #[test]
    fn warns_on_distilled_high_steps_and_low_res_refs() {
        assert!(check_distilled_image_steps_warning("wsl/minimax-h3-image", 6).is_none());
        assert!(check_distilled_image_steps_warning("wsl/minimax-h3-image", 40).is_some());
        assert!(check_distilled_image_steps_warning("wsl/noctq-v4", 25).is_none());
        assert!(check_distilled_image_steps_warning("Tongyi-MAI/Z-Image-Turbo", 25).is_some());
        assert!(check_distilled_image_steps_warning("stabilityai/sdxl-base", 40).is_none());

        assert!(check_ref_resolution_warning("ref #1", (381, 500)).is_some());
        assert!(check_ref_resolution_warning("ref #1", (1024, 1024)).is_none());
    }

    #[test]
    fn saves_resolves_and_enforces_face_anchor_resolution_and_single_anchor() {
        let root = std::env::temp_dir().join(format!("mira-chars-test-{}", Uuid::new_v4()));
        let chars_dir = root.join("characters");
        let inputs = root.join("inputs");
        fs::create_dir_all(&inputs).unwrap();

        let small_jpg = inputs.join("small.jpg");
        fs::write(&small_jpg, fake_jpeg_bytes(381, 500)).unwrap();
        let hd_png = inputs.join("hd.png");
        fs::write(&hd_png, fake_png_bytes(1024, 1024)).unwrap();

        // Low-res face anchor rejected by default
        let err = save_character(
            &chars_dir,
            "alice",
            SaveCharacterParams {
                face_source: Some(&small_jpg),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("381x500"));

        // Forced save works, then replacing with hd.png removes stale face.jpg
        save_character(
            &chars_dir,
            "alice",
            SaveCharacterParams {
                face_source: Some(&small_jpg),
                force_low_res: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(chars_dir.join("alice").join("face.jpg").is_file());

        let saved = save_character(
            &chars_dir,
            "alice",
            SaveCharacterParams {
                name: Some("Alice"),
                face_source: Some(&hd_png),
                add_constraints: &[
                    "slim athletic build about 168 cm".to_string(),
                    "shoulder-length straight black hair".to_string(),
                ],
                negative: Some("blurry face, distorted anatomy"),
                voice: Some("Vivian"),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(saved.face_dimensions, Some((1024, 1024)));
        assert!(!chars_dir.join("alice").join("face.jpg").exists());
        assert!(chars_dir.join("alice").join("face.png").is_file());

        // Resolve by global slug AND by direct project directory path
        let by_id = resolve_character(&chars_dir, "alice").unwrap();
        assert_eq!(by_id.profile.constraints.len(), 2);
        let by_path =
            resolve_character(&chars_dir, chars_dir.join("alice").to_str().unwrap()).unwrap();
        assert_eq!(by_path.profile.name, "Alice");

        // List & delete
        assert_eq!(list_characters(&chars_dir).len(), 1);
        delete_character(&chars_dir, "alice").unwrap();
        assert!(list_characters(&chars_dir).is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn composes_character_constraints_and_pose_isolation_cleanly() {
        let ch = CharacterProfile {
            id: "alice".to_string(),
            name: "Alice".to_string(),
            face_image: Some("face.png".to_string()),
            constraints: vec!["approx 168 cm tall, slim athletic build".to_string()],
            negative: None,
            voice: None,
        };
        let prompt =
            compose_consistency_prompt("walking through a sunlit bookstore", Some(&ch), true);
        assert!(prompt.contains("walking through a sunlit bookstore"));
        assert!(prompt.contains("<Picture 1>"));
        assert!(prompt.contains("approx 168 cm tall, slim athletic build"));
        assert!(prompt.contains("borrow ONLY the body pose"));
        assert!(prompt.contains("<Picture 2>"));
    }

    #[test]
    fn parses_dedupes_and_composes_multi_character_prompt_and_negatives() {
        assert_eq!(
            parse_character_specs(
                Some("alice, bob"),
                &[
                    "bob".to_string(),
                    "carol, alice".to_string(),
                    " ".to_string()
                ]
            ),
            vec!["alice", "bob", "carol"]
        );

        let alice = CharacterProfile {
            id: "alice".to_string(),
            name: "Alice".to_string(),
            face_image: Some("face.png".to_string()),
            constraints: vec!["165 cm slim build, straight black hair".to_string()],
            negative: Some("blurry face, plastic skin".to_string()),
            voice: None,
        };
        let bob = CharacterProfile {
            id: "bob".to_string(),
            name: "Bob".to_string(),
            face_image: Some("face.png".to_string()),
            constraints: vec!["178 cm lean build, short brown hair".to_string()],
            negative: Some("Plastic Skin, extra fingers".to_string()),
            voice: None,
        };
        let carol = CharacterProfile {
            id: "carol".to_string(),
            name: "Carol".to_string(),
            face_image: Some("face.png".to_string()),
            constraints: vec!["162 cm slender build, chin-length bob".to_string()],
            negative: None,
            voice: None,
        };

        let chars = [&alice, &bob, &carol];
        let prompt = compose_multi_character_prompt(
            "three friends laughing in a sunlit cafe",
            &chars,
            1,
            Some(4),
        );
        assert!(prompt.contains("Multi-character reference mapping"));
        assert!(prompt.contains("zero face blending"));
        assert!(prompt.contains("<Picture 1> (first reference image)"));
        assert!(prompt.contains("<Picture 2> (second reference image)"));
        assert!(prompt.contains("<Picture 3> (third reference image)"));
        assert!(prompt.contains("165 cm slim build"));
        assert!(prompt.contains("178 cm lean build"));
        assert!(prompt.contains("162 cm slender build"));
        assert!(prompt.contains("from <Picture 4>"));
        assert!(prompt.contains("<Picture 1> through <Picture 3>"));

        // Video continuation with opening frame at <Picture 1> shifts single char to <Picture 2>
        let shifted = compose_multi_character_prompt("continues walking", &[&alice], 2, None);
        assert!(shifted.contains("<Picture 2> (second reference image)"));
        assert!(shifted.contains("Strict physical constraints for <Picture 2>"));

        // Negative prompt deduplication + explicit override
        assert_eq!(
            merge_character_negatives(None, &chars).as_deref(),
            Some("blurry face, plastic skin, extra fingers")
        );
        assert_eq!(
            merge_character_negatives(Some("custom neg".into()), &chars).as_deref(),
            Some("custom neg")
        );

        // Strict ID resolver rejects path traversal
        let tmp = std::env::temp_dir().join(format!("mira-strict-char-{}", Uuid::new_v4()));
        assert!(resolve_character_by_id(&tmp, "../secret").is_err());
        assert!(resolve_character_by_id(&tmp, "/tmp/alice").is_err());
    }
}
