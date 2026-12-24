use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Subcommand;
use mira::characters::{
    MIN_RECOMMENDED_REF_SHORT_EDGE, SaveCharacterParams, build_head_anchor_prompt,
    delete_character, inspect_image_dimensions, list_characters, resolve_character, save_character,
};
use mira::config::expand_tilde;
use serde_json::{Value, json};

use super::client::{CliContext, CliError, DaemonClient, encode_base64};
use super::media::finish_async_media_job;

#[derive(Subcommand, Debug)]
pub enum CharAction {
    /// List saved character profiles in ~/.local/share/mira/characters/
    List,
    /// Show details, face anchor dimensions, and hard constraints for a character
    Show {
        /// Character ID (global) or local project directory / profile.json path
        target: String,
    },
    /// Create or update a character profile with a single primary face anchor and hard constraints
    Save {
        /// Character ID (e.g. alice) or local project directory path (e.g. ./characters/alice)
        target: String,
        /// Optional display name
        #[arg(long)]
        name: Option<String>,
        /// Primary face anchor image (short edge >= 768px recommended; replaces any previous anchor)
        #[arg(long)]
        face: Option<PathBuf>,
        /// Add quantitative hard constraint(s) (repeatable: --constraint "approx 168 cm, slim athletic build")
        #[arg(long = "constraint")]
        constraints: Vec<String>,
        /// Clear existing hard constraints before adding new ones
        #[arg(long)]
        clear_constraints: bool,
        /// Optional default negative prompt exclusions for this character
        #[arg(long)]
        negative: Option<String>,
        /// Optional linked voice ID for mira tts
        #[arg(long)]
        voice: Option<String>,
        /// Allow saving a face anchor with short edge < 768px
        #[arg(long)]
        force: bool,
    },
    /// Generate a crisp 1024x1024 close-up head-and-shoulders face anchor from a source photo (two-pass workflow)
    Anchor {
        /// Character ID or local project directory path
        target: String,
        /// Source photo to derive the 1024x1024 head anchor from
        #[arg(long = "from")]
        from: PathBuf,
        /// Optional pre-crop before generation: none (default), upper (top portrait square), or x,y,w,h
        #[arg(long, default_value = "none")]
        crop: String,
        /// Optional extra guidance appended to the studio portrait anchor prompt
        #[arg(long)]
        prompt: Option<String>,
        /// Immediately lock the generated 1024x1024 portrait as this character's unique face anchor
        #[arg(long)]
        apply: bool,
        /// Target compute node (omit to use configured image routing)
        #[arg(long)]
        node: Option<String>,
        /// Image model ID (omit to use the target node default)
        #[arg(long)]
        model: Option<String>,
        /// Deterministic random seed
        #[arg(long)]
        seed: Option<i64>,
        /// Text encoder mode for WSL MiniMax-H3 (auto, fast, 32b)
        #[arg(long)]
        encoder: Option<String>,
        /// Save generated preview image to this local path
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
    },
    /// Delete a saved global character profile
    Delete {
        /// Global character ID to delete
        id: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorCropSpec {
    None,
    Upper,
    Rect { x: u32, y: u32, w: u32, h: u32 },
}

pub fn parse_crop_spec(raw: &str) -> Result<AnchorCropSpec> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "none" {
        return Ok(AnchorCropSpec::None);
    }
    if trimmed == "upper" || trimmed == "top" || trimmed == "head" {
        return Ok(AnchorCropSpec::Upper);
    }
    let parts: Vec<&str> = trimmed.split(',').collect();
    if parts.len() == 4 {
        let vals: Result<Vec<u32>, _> = parts.iter().map(|p| p.trim().parse::<u32>()).collect();
        if let Ok(v) = vals
            && v[2] > 0
            && v[3] > 0
        {
            return Ok(AnchorCropSpec::Rect {
                x: v[0],
                y: v[1],
                w: v[2],
                h: v[3],
            });
        }
    }
    Err(CliError::Usage(format!(
        "invalid --crop '{raw}'; expected 'none', 'upper', or 'x,y,w,h' (positive w,h)"
    ))
    .into())
}

/// Compute crop rectangle `(x, y, w, h)` for a source image of size `(src_w, src_h)`.
pub fn compute_crop_rect(
    spec: AnchorCropSpec,
    src_w: u32,
    src_h: u32,
) -> Result<Option<(u32, u32, u32, u32)>> {
    match spec {
        AnchorCropSpec::None => Ok(None),
        AnchorCropSpec::Upper => {
            if src_w == 0 || src_h == 0 {
                return Err(CliError::Usage("source image has zero dimensions".to_string()).into());
            }
            let target_h = ((src_h as f64) * 0.60).round() as u32;
            let side = src_w.min(target_h).max(64).min(src_w).min(src_h);
            let x = (src_w.saturating_sub(side)) / 2;
            Ok(Some((x, 0, side, side)))
        }
        AnchorCropSpec::Rect { x, y, w, h } => {
            if x >= src_w
                || y >= src_h
                || x.saturating_add(w) > src_w
                || y.saturating_add(h) > src_h
            {
                return Err(CliError::Usage(format!(
                    "crop rectangle {x},{y},{w},{h} exceeds source image bounds {src_w}x{src_h}"
                ))
                .into());
            }
            Ok(Some((x, y, w, h)))
        }
    }
}

fn resolve_ffmpeg_bin() -> &'static str {
    for candidate in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
        if Path::new(candidate).is_file() {
            return candidate;
        }
    }
    "ffmpeg"
}

fn crop_image_to_png_bytes(src: &Path, rect: (u32, u32, u32, u32)) -> Result<Vec<u8>> {
    let (x, y, w, h) = rect;
    let filter = format!("crop={w}:{h}:{x}:{y}");
    let output = std::process::Command::new(resolve_ffmpeg_bin())
        .args([
            "-v",
            "error",
            "-i",
            &src.to_string_lossy(),
            "-vf",
            &filter,
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ])
        .output()
        .context("failed to execute ffmpeg for --crop (ensure ffmpeg is installed)")?;
    if !output.status.success() || output.stdout.is_empty() {
        return Err(CliError::General(format!(
            "ffmpeg failed cropping {}: {}",
            src.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ))
        .into());
    }
    Ok(output.stdout)
}

#[derive(Debug, Clone)]
pub struct AnchorExecParams {
    pub target: String,
    pub from: PathBuf,
    pub crop: String,
    pub prompt: Option<String>,
    pub apply: bool,
    pub node: Option<String>,
    pub model: Option<String>,
    pub seed: Option<i64>,
    pub encoder: Option<String>,
    pub out: Option<PathBuf>,
}

/// Shared execution for `mira char anchor` (CLI) and `mira_characters(action="anchor")` (MCP).
pub async fn execute_char_anchor(
    client: &DaemonClient,
    params: AnchorExecParams,
    emit_progress: bool,
) -> Result<Value> {
    if !params.from.is_file() {
        return Err(
            CliError::Usage(format!("source image not found: {}", params.from.display())).into(),
        );
    }
    let crop_spec = parse_crop_spec(&params.crop)?;
    let raw_bytes = fs::read(&params.from)
        .with_context(|| format!("failed to read source photo {}", params.from.display()))?;
    let src_dims = inspect_image_dimensions(&raw_bytes);

    let (encoded_b64, applied_crop) = if let Some((sw, sh)) = src_dims {
        if let Some(rect) = compute_crop_rect(crop_spec, sw, sh)? {
            let cropped = crop_image_to_png_bytes(&params.from, rect)?;
            if emit_progress {
                eprintln!(
                    "[mira:char] cropped source {sw}x{sh} -> {}x{} (x={}, y={}) before generating 1024x1024 face anchor",
                    rect.2, rect.3, rect.0, rect.1
                );
            }
            (encode_base64(&cropped), Some(rect))
        } else {
            (encode_base64(&raw_bytes), None)
        }
    } else if crop_spec != AnchorCropSpec::None {
        return Err(CliError::Usage(format!(
            "could not read dimensions of {} to apply --crop {}",
            params.from.display(),
            params.crop
        ))
        .into());
    } else {
        (encode_base64(&raw_bytes), None)
    };

    let chars_dir = expand_tilde(&client.cfg.storage.characters_dir);
    let existing = resolve_character(&chars_dir, &params.target).ok();
    let anchor_prompt = build_head_anchor_prompt(
        existing.as_ref().map(|r| &r.profile),
        params.prompt.as_deref(),
    );

    let mut body = json!({
        "prompt": anchor_prompt,
        "width": 1024,
        "height": 1024,
        "explicit_size": true,
        "input_image_base64": encoded_b64,
    });
    let obj = body.as_object_mut().unwrap();
    if let Some(ref v) = params.node {
        obj.insert("node".into(), json!(v));
    }
    if let Some(ref v) = params.model {
        obj.insert("model".into(), json!(v));
    }
    if let Some(v) = params.seed {
        obj.insert("seed".into(), json!(v));
    }
    if let Some(ref v) = params.encoder {
        obj.insert("encoder".into(), json!(v));
    }
    if let Some(ref neg) = existing.as_ref().and_then(|r| r.profile.negative.clone()) {
        obj.insert("negative_prompt".into(), json!(neg));
    }

    let submitted = client
        .post_json("/api/images/generate", Some(&body), Duration::from_secs(30))
        .await?;
    let mut final_job = finish_async_media_job(
        client,
        submitted,
        params.out.as_deref(),
        None,
        true,
        emit_progress,
    )
    .await?;

    let generated_path = final_job
        .get("local_path")
        .and_then(|v| v.as_str())
        .map(PathBuf::from)
        .filter(|p| p.is_file());

    let mut applied_profile: Option<Value> = None;
    if params.apply {
        let Some(ref gen_path) = generated_path else {
            return Err(CliError::General(
                "anchor generation succeeded, but local artifact file was not found to --apply"
                    .to_string(),
            )
            .into());
        };
        let saved = save_character(
            &chars_dir,
            &params.target,
            SaveCharacterParams {
                face_source: Some(gen_path),
                ..Default::default()
            },
        )?;
        applied_profile = Some(serde_json::to_value(&saved)?);
    }

    if let Some(rect) = applied_crop {
        final_job["crop_rect"] = json!({ "x": rect.0, "y": rect.1, "w": rect.2, "h": rect.3 });
    }
    final_job["applied"] = json!(params.apply);
    if let Some(prof) = applied_profile {
        final_job["character"] = prof;
    }
    Ok(final_job)
}

pub async fn run_char(ctx: &CliContext, action: Option<CharAction>) -> Result<()> {
    let cfg = ctx.load_config()?;
    let chars_dir = expand_tilde(&cfg.storage.characters_dir);

    match action.unwrap_or(CharAction::List) {
        CharAction::List => {
            let chars = list_characters(&chars_dir);
            if ctx.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "characters_dir": chars_dir.display().to_string(),
                        "characters": chars,
                    }))?
                );
            } else if chars.is_empty() {
                println!("No characters saved in {}.", chars_dir.display());
                println!("Tip: mira char save <id> --face <1024x1024.png> --constraint \"...\"");
            } else {
                println!(
                    "{:<18} {:<14} {:<12} {:<12} NAME",
                    "ID", "FACE", "CONSTRAINTS", "VOICE"
                );
                for c in chars {
                    let face_str = match c.face_dimensions {
                        Some((w, h)) => {
                            if w.min(h) < MIN_RECOMMENDED_REF_SHORT_EDGE {
                                format!("{w}x{h} (!)")
                            } else {
                                format!("{w}x{h}")
                            }
                        }
                        None => {
                            if c.face_path.is_some() {
                                "present".to_string()
                            } else {
                                "-".to_string()
                            }
                        }
                    };
                    println!(
                        "{:<18} {:<14} {:<12} {:<12} {}",
                        c.profile.id,
                        face_str,
                        c.profile.constraints.len(),
                        c.profile.voice.as_deref().unwrap_or("-"),
                        c.profile.name
                    );
                }
            }
        }
        CharAction::Show { target } => {
            let resolved = resolve_character(&chars_dir, &target)
                .map_err(|e| CliError::Usage(e.to_string()))?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&resolved)?);
            } else {
                println!("ID:          {}", resolved.profile.id);
                println!("Name:        {}", resolved.profile.name);
                println!("Directory:   {}", resolved.dir.display());
                match (&resolved.face_path, resolved.face_dimensions) {
                    (Some(p), Some((w, h))) => {
                        let flag = if w.min(h) < MIN_RECOMMENDED_REF_SHORT_EDGE {
                            " [WARNING: short edge < 768px]"
                        } else {
                            ""
                        };
                        println!("Face anchor: {} ({w}x{h}){flag}", p.display());
                    }
                    (Some(p), None) => println!("Face anchor: {}", p.display()),
                    (None, _) => println!("Face anchor: (none)"),
                }
                if let Some(ref v) = resolved.profile.voice {
                    println!("Voice:       {v}");
                }
                if let Some(ref n) = resolved.profile.negative {
                    println!("Negative:    {n}");
                }
                if resolved.profile.constraints.is_empty() {
                    println!("Constraints: (none)");
                } else {
                    println!("Constraints:");
                    for c in &resolved.profile.constraints {
                        println!("  - {c}");
                    }
                }
            }
        }
        CharAction::Save {
            target,
            name,
            face,
            constraints,
            clear_constraints,
            negative,
            voice,
            force,
        } => {
            let saved = save_character(
                &chars_dir,
                &target,
                SaveCharacterParams {
                    name: name.as_deref(),
                    face_source: face.as_deref(),
                    add_constraints: &constraints,
                    clear_constraints,
                    negative: negative.as_deref(),
                    voice: voice.as_deref(),
                    force_low_res: force,
                },
            )
            .map_err(|e| CliError::Usage(e.to_string()))?;

            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&saved)?);
            } else {
                println!(
                    "Saved character '{}' at {}",
                    saved.profile.id,
                    saved.dir.display()
                );
                if let Some((w, h)) = saved.face_dimensions {
                    println!("  face anchor: {w}x{h}");
                    if w.min(h) < MIN_RECOMMENDED_REF_SHORT_EDGE {
                        eprintln!(
                            "[mira:warn] saved low-res face anchor ({w}x{h}); consider upgrading via `mira char anchor {} --from <photo> --apply`",
                            saved.profile.id
                        );
                    }
                }
                if !saved.profile.constraints.is_empty() {
                    println!("  constraints: {}", saved.profile.constraints.len());
                }
            }
        }
        CharAction::Anchor {
            target,
            from,
            crop,
            prompt,
            apply,
            node,
            model,
            seed,
            encoder,
            out,
        } => {
            let client = DaemonClient::from_context(ctx)?;
            let target_display = target.clone();
            let result = execute_char_anchor(
                &client,
                AnchorExecParams {
                    target,
                    from,
                    crop,
                    prompt,
                    apply,
                    node,
                    model,
                    seed,
                    encoder,
                    out,
                },
                true,
            )
            .await?;

            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                let local_path = result
                    .get("local_path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if apply {
                    if let Some(face) = result
                        .pointer("/character/face_path")
                        .and_then(|v| v.as_str())
                    {
                        eprintln!(
                            "Applied 1024x1024 face anchor to character '{target_display}': {face}"
                        );
                    }
                } else if !local_path.is_empty() {
                    eprintln!(
                        "Preview generated. Inspect it, then lock as unique anchor with:\n  mira char save {target_display} --face {local_path}"
                    );
                }
                if !local_path.is_empty() {
                    println!("{local_path}");
                }
            }
        }
        CharAction::Delete { id } => {
            let removed =
                delete_character(&chars_dir, &id).map_err(|e| CliError::Usage(e.to_string()))?;
            if ctx.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "id": id,
                        "removed_dir": removed.display().to_string(),
                    }))?
                );
            } else {
                println!("Deleted character '{id}' ({})", removed.display());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_crop_specs_and_computes_bounds() {
        assert_eq!(parse_crop_spec("none").unwrap(), AnchorCropSpec::None);
        assert_eq!(parse_crop_spec("upper").unwrap(), AnchorCropSpec::Upper);
        assert_eq!(
            parse_crop_spec("10,20,300,300").unwrap(),
            AnchorCropSpec::Rect {
                x: 10,
                y: 20,
                w: 300,
                h: 300
            }
        );
        assert!(parse_crop_spec("bad").is_err());
        assert!(parse_crop_spec("0,0,0,100").is_err());

        // Upper crop on 1000x1500 full-body portrait -> centered 900x900 top square
        assert_eq!(
            compute_crop_rect(AnchorCropSpec::Upper, 1000, 1500).unwrap(),
            Some((50, 0, 900, 900))
        );
        // Out-of-bounds rect rejected cleanly
        assert!(
            compute_crop_rect(
                AnchorCropSpec::Rect {
                    x: 900,
                    y: 0,
                    w: 200,
                    h: 200
                },
                1000,
                1000
            )
            .is_err()
        );
    }
}
