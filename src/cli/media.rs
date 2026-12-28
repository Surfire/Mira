use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use mira::characters::{
    MAX_REFERENCE_IMAGES, check_distilled_image_steps_warning, check_ref_resolution_warning,
    compose_multi_character_prompt, inspect_image_dimensions, merge_character_negatives,
    parse_character_specs, resolve_character,
};
use mira::config::{MiraConfig, expand_tilde};

use super::client::{
    CliContext, CliError, DaemonClient, JobStreamUpdate, build_transcription_multipart,
    encode_base64, extract_last_frame_as_base64, pick_primary_artifact, read_file_as_base64,
    read_prompt_or_stdin,
};

#[derive(Args, Debug)]
pub struct ImageArgs {
    /// Prompt describing the image to generate or edit
    #[arg(required = true)]
    pub prompt: Vec<String>,
    /// Target compute node (omit to use configured routing; explicitly request Colab to wake it)
    #[arg(long)]
    pub node: Option<String>,
    /// Image model ID (omit to use the target node default)
    #[arg(long)]
    pub model: Option<String>,
    /// Image width in pixels
    #[arg(long)]
    pub width: Option<u32>,
    /// Image height in pixels
    #[arg(long)]
    pub height: Option<u32>,
    /// Diffusion steps
    #[arg(long)]
    pub steps: Option<u32>,
    /// Guidance scale
    #[arg(long)]
    pub guidance: Option<f32>,
    /// Deterministic random seed
    #[arg(long)]
    pub seed: Option<i64>,
    /// Optional negative prompt
    #[arg(long)]
    pub negative: Option<String>,
    /// Optional reference image file(s) for editing/multi-ref (repeatable: --ref a.png --ref b.png)
    #[arg(long = "ref")]
    pub reference: Vec<PathBuf>,
    /// Character profile ID(s) (in ~/.local/share/mira/characters/) or local directory path(s). Repeatable or comma-separated (e.g. `--char alice` or `--char alice --char bob` / `--char alice,bob`); injects ordered face anchors (<Picture 1..N>) and hard constraints
    #[arg(long = "char", value_delimiter = ',')]
    pub characters: Vec<String>,
    /// Optional pose/composition reference image (<Picture N+1>); explicitly instructs the model to borrow ONLY pose/framing and never the face
    #[arg(long = "pose-ref")]
    pub pose_ref: Option<PathBuf>,
    /// Text encoder mode for WSL MiniMax-H3 (auto, fast, 32b)
    #[arg(long)]
    pub encoder: Option<String>,
    /// Image-to-image denoise strength (0.0-1.0)
    #[arg(long)]
    pub strength: Option<f32>,
    /// Optional LoRA name or path
    #[arg(long)]
    pub lora: Option<String>,
    /// LoRA weight scale
    #[arg(long)]
    pub lora_scale: Option<f32>,
    /// Save generated image to this local path
    #[arg(long, short = 'o')]
    pub out: Option<PathBuf>,
    /// Return immediately after submitting job without waiting
    #[arg(long)]
    pub no_wait: bool,
}

#[derive(Args, Debug)]
pub struct VideoArgs {
    /// Prompt describing the video and ambient audio to generate
    #[arg(required = true)]
    pub prompt: Vec<String>,
    /// Target compute node (omit to use configured routing; explicitly request Colab to wake it)
    #[arg(long)]
    pub node: Option<String>,
    /// Video model ID (omit to use the target node default)
    #[arg(long)]
    pub model: Option<String>,
    /// Video width in pixels
    #[arg(long)]
    pub width: Option<u32>,
    /// Video height in pixels
    #[arg(long)]
    pub height: Option<u32>,
    /// Number of frames
    #[arg(long)]
    pub frames: Option<u32>,
    /// Frames per second
    #[arg(long)]
    pub fps: Option<u32>,
    /// Diffusion steps
    #[arg(long)]
    pub steps: Option<u32>,
    /// Guidance scale
    #[arg(long)]
    pub guidance: Option<f32>,
    /// Deterministic random seed
    #[arg(long)]
    pub seed: Option<i64>,
    /// Optional negative prompt
    #[arg(long)]
    pub negative: Option<String>,
    /// Optional opening frame or reference image(s) (repeatable for Ref2V: --ref a.png --ref b.png)
    #[arg(long = "ref")]
    pub reference: Vec<PathBuf>,
    /// Character profile ID(s) or local directory path(s). Repeatable or comma-separated (`--char alice` or `--char alice,bob`); injects ordered face anchors and hard constraints
    #[arg(long = "char", value_delimiter = ',')]
    pub characters: Vec<String>,
    /// Extract the last frame from an existing video file and use it as the I2V opening frame
    #[arg(long = "from-last-frame")]
    pub from_last_frame: Option<PathBuf>,
    /// Optional reference voice/audio WAV for Ref2V (<Audio 1>)
    #[arg(long = "ref-audio")]
    pub ref_audio: Option<PathBuf>,
    /// Text encoder mode for WSL MiniMax-H3 (auto, fast, 32b)
    #[arg(long)]
    pub encoder: Option<String>,
    /// Optional LoRA name or path
    #[arg(long)]
    pub lora: Option<String>,
    /// LoRA weight scale
    #[arg(long)]
    pub lora_scale: Option<f32>,
    /// Save generated video to this local path
    #[arg(long, short = 'o')]
    pub out: Option<PathBuf>,
    /// Return immediately after submitting job without waiting
    #[arg(long)]
    pub no_wait: bool,
}

#[derive(Args, Debug)]
pub struct MusicArgs {
    /// Style, mood, and instrumentation description
    #[arg(required = true)]
    pub prompt: Vec<String>,
    /// Optional structured lyrics ([Intro]/[Verse]/[Chorus]...)
    #[arg(long)]
    pub lyrics: Option<String>,
    /// Read structured lyrics from a UTF-8 file
    #[arg(long)]
    pub lyrics_file: Option<PathBuf>,
    /// Generate instrumental track without vocals
    #[arg(long)]
    pub instrumental: bool,
    /// Track duration in seconds (default: 30)
    #[arg(long, default_value_t = 30)]
    pub duration: u32,
    /// Inference steps (default: 30)
    #[arg(long, default_value_t = 30)]
    pub steps: u32,
    /// Deterministic random seed
    #[arg(long)]
    pub seed: Option<i64>,
    /// Export format when saving with --out (flac, mp3, m4a, wav)
    #[arg(long)]
    pub format: Option<String>,
    /// Save generated audio to this local path
    #[arg(long, short = 'o')]
    pub out: Option<PathBuf>,
    /// Return immediately after submitting job without waiting
    #[arg(long)]
    pub no_wait: bool,
}

#[derive(Args, Debug)]
pub struct TtsArgs {
    /// Text to synthesize (pass `-`, pipe via stdin, or omit when using --list-voices)
    pub text: Vec<String>,
    /// Voice name (cloned voice or CustomVoice preset, default: Vivian)
    #[arg(long, default_value = "Vivian")]
    pub voice: String,
    /// Optional style ID for multi-style cloned voices (e.g. natural, warm, enthusiastic)
    #[arg(long)]
    pub style: Option<String>,
    /// Spoken language (default: chinese)
    #[arg(long, default_value = "chinese")]
    pub language: String,
    /// Optional style/emotion instruction for CustomVoice presets
    #[arg(long)]
    pub instruct: Option<String>,
    /// Optional sampling temperature override (default: style or config default)
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Automatically verify synthesized speech with Qwen3-ASR
    #[arg(long)]
    pub verify_asr: bool,
    /// Disable EBU R128 loudness normalization
    #[arg(long)]
    pub no_loudnorm: bool,
    /// List available cloned and preset voices instead of synthesizing
    #[arg(long)]
    pub list_voices: bool,
    /// Play synthesized audio immediately after generation (macOS via /usr/bin/afplay)
    #[arg(long)]
    pub play: bool,
    /// Copy generated WAV to this local path
    #[arg(long, short = 'o')]
    pub out: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct AsrArgs {
    /// Path to audio or video file
    pub file: PathBuf,
    /// Spoken language hint (default: Chinese)
    #[arg(long, default_value = "Chinese")]
    pub language: String,
    /// Output SRT subtitles instead of plain text
    #[arg(long)]
    pub srt: bool,
    /// Save transcription or SRT to this local file
    #[arg(long, short = 'o')]
    pub out: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct RunArgs {
    /// Target remote SSH compute node ID (default: wsl; supports custom remote_ssh node IDs)
    #[arg(long, default_value = "wsl")]
    pub node: String,
    /// Optional input file(s) to upload into the remote job directory
    #[arg(long = "input")]
    pub inputs: Vec<PathBuf>,
    /// Job timeout in seconds
    #[arg(long, default_value_t = 1800)]
    pub timeout: u64,
    /// Path to the local Python workflow script
    pub script: PathBuf,
    /// Arguments forwarded to the Python script
    #[arg(last = true)]
    pub args: Vec<String>,
}

#[derive(Subcommand, Debug)]
pub enum JobsAction {
    /// List active and recent jobs from the daemon and ledger
    List {
        /// Optional modality filter (image, video, music, workflow, tts, asr, chat)
        #[arg(long)]
        modality: Option<String>,
        /// Maximum number of history jobs to return (default: 20)
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Inspect a single job's live status, progress, artifacts, or ledger record
    Get {
        /// Job ID
        job_id: String,
    },
    /// Wait for a job to finish via SSE and optionally download its primary artifact
    Wait {
        /// Job ID
        job_id: String,
        /// Optional destination path to save the primary artifact
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
        /// Optional audio export format when saving with --out (flac, mp3, m4a, wav)
        #[arg(long)]
        format: Option<String>,
    },
    /// Request cancellation of an active job
    Cancel {
        /// Job ID
        job_id: String,
    },
    /// Retry fetching remote artifacts for a fetch_failed job and optionally save locally
    Fetch {
        /// Job ID
        job_id: String,
        /// Optional destination path to save the recovered primary artifact
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
        /// Optional audio export format when saving with --out (flac, mp3, m4a, wav)
        #[arg(long)]
        format: Option<String>,
    },
}

pub struct ImagePayloadInput<'a> {
    pub prompt: String,
    pub node: Option<String>,
    pub model: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    pub seed: Option<i64>,
    pub negative: Option<String>,
    pub references: &'a [PathBuf],
    pub characters: &'a [String],
    pub pose_ref: Option<&'a Path>,
    pub encoder: Option<String>,
    pub strength: Option<f32>,
    pub lora: Option<String>,
    pub lora_scale: Option<f32>,
}

fn read_and_inspect_ref(path: &Path, label: &str, warnings: &mut Vec<String>) -> Result<String> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read reference image {}", path.display()))?;
    if let Some(dims) = inspect_image_dimensions(&bytes)
        && let Some(w) = check_ref_resolution_warning(label, dims)
    {
        warnings.push(w);
    }
    Ok(encode_base64(&bytes))
}

/// Shared request builder for both `mira image` CLI and `mira_generate_image` MCP tool.
/// Supports single and multi-character profiles (`--char a` or `--char a --char b` / `--char a,b`),
/// ordered face anchors (`<Picture 1..N>`), pose-only isolation (`<Picture N+1>`), quantitative
/// constraint injection, explicit_size propagation, and consistency warnings.
pub fn prepare_image_request_body(
    cfg: &MiraConfig,
    input: ImagePayloadInput<'_>,
) -> Result<(serde_json::Value, Vec<String>)> {
    let mut warnings = Vec::new();
    let chars_dir = expand_tilde(&cfg.storage.characters_dir);
    let char_specs = parse_character_specs(None, input.characters);

    let mut resolved_chars = Vec::with_capacity(char_specs.len());
    for target in &char_specs {
        let ch =
            resolve_character(&chars_dir, target).map_err(|e| CliError::Usage(e.to_string()))?;
        if ch.face_path.is_none() {
            return Err(CliError::Usage(format!(
                "character '{}' has no face anchor image yet; run `mira char anchor {} --from <photo> --apply` or `mira char save {} --face <1024x1024.png>`",
                ch.profile.id, ch.profile.id, ch.profile.id
            ))
            .into());
        }
        resolved_chars.push(ch);
    }

    if input.pose_ref.is_some() && resolved_chars.is_empty() && input.references.is_empty() {
        return Err(CliError::Usage(
            "--pose-ref requires an identity anchor via --char <role> or --ref <face.png>"
                .to_string(),
        )
        .into());
    }

    // Build ordered reference list:
    // <Picture 1..N> = character face anchor(s) (or first --ref when no --char)
    // <Picture N+1>  = --pose-ref when provided
    // <Picture ...>  = any remaining --ref images
    let mut encoded_refs: Vec<String> = Vec::new();
    let mut pose_picture_index: Option<usize> = None;

    if !resolved_chars.is_empty() {
        for (idx, ch) in resolved_chars.iter().enumerate() {
            let slot = idx + 1;
            let face_path = ch.face_path.as_ref().expect("checked above");
            encoded_refs.push(read_and_inspect_ref(
                face_path,
                &format!(
                    "character '{}' face anchor (<Picture {slot}>)",
                    ch.profile.id
                ),
                &mut warnings,
            )?);
        }
        if let Some(pose_path) = input.pose_ref {
            let pose_bytes = fs::read(pose_path).with_context(|| {
                format!("failed to read pose reference {}", pose_path.display())
            })?;
            encoded_refs.push(encode_base64(&pose_bytes));
            pose_picture_index = Some(encoded_refs.len());
        }
        if !input.references.is_empty() {
            if resolved_chars.len() == 1 {
                warnings.push(format!(
                    "character '{}' already supplies the unique face anchor (<Picture 1>); adding {} extra --ref image(s) may cause face drift if they contain faces. For pose/framing transfer, prefer --pose-ref.",
                    resolved_chars[0].profile.id,
                    input.references.len()
                ));
            } else {
                let ids: Vec<&str> = resolved_chars
                    .iter()
                    .map(|c| c.profile.id.as_str())
                    .collect();
                warnings.push(format!(
                    "characters [{}] already supply face anchors (<Picture 1>..<Picture {}>); adding {} extra --ref image(s) may cause face drift if they contain faces. For pose/framing transfer, prefer --pose-ref.",
                    ids.join(", "),
                    resolved_chars.len(),
                    input.references.len()
                ));
            }
            for (idx, p) in input.references.iter().enumerate() {
                let pic_num = encoded_refs.len() + 1;
                encoded_refs.push(read_and_inspect_ref(
                    p,
                    &format!("extra --ref #{} (<Picture {pic_num}>)", idx + 1),
                    &mut warnings,
                )?);
            }
        }
    } else if let Some(pose_path) = input.pose_ref {
        encoded_refs.push(read_and_inspect_ref(
            &input.references[0],
            "identity anchor --ref #1 (<Picture 1>)",
            &mut warnings,
        )?);
        let pose_bytes = fs::read(pose_path)
            .with_context(|| format!("failed to read pose reference {}", pose_path.display()))?;
        encoded_refs.push(encode_base64(&pose_bytes));
        pose_picture_index = Some(2);
        if input.references.len() > 1 {
            warnings.push(
                "multiple --ref images passed alongside --pose-ref; a single strong face anchor (<Picture 1>) preserves likeness better than multiple face refs."
                    .to_string(),
            );
            for (idx, p) in input.references.iter().skip(1).enumerate() {
                let pic_num = encoded_refs.len() + 1;
                encoded_refs.push(read_and_inspect_ref(
                    p,
                    &format!("extra --ref #{} (<Picture {pic_num}>)", idx + 2),
                    &mut warnings,
                )?);
            }
        }
    } else {
        for (idx, p) in input.references.iter().enumerate() {
            encoded_refs.push(read_and_inspect_ref(
                p,
                &format!("--ref #{} (<Picture {}>)", idx + 1, idx + 1),
                &mut warnings,
            )?);
        }
    }

    if encoded_refs.len() > MAX_REFERENCE_IMAGES {
        return Err(CliError::Usage(format!(
            "at most {MAX_REFERENCE_IMAGES} reference images are supported in total (got {} across --char, --pose-ref, and --ref)",
            encoded_refs.len()
        ))
        .into());
    }

    let char_profiles: Vec<&mira::characters::CharacterProfile> =
        resolved_chars.iter().map(|c| &c.profile).collect();
    let final_prompt = if !char_profiles.is_empty() || pose_picture_index.is_some() {
        compose_multi_character_prompt(&input.prompt, &char_profiles, 1, pose_picture_index)
    } else {
        input.prompt
    };

    let effective_model = input
        .model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            cfg.nodes
                .get("wsl_cuda")
                .and_then(|n| n.default_image_model.as_deref())
        })
        .unwrap_or("wsl/minimax-h3-image");
    if let Some(steps) = input.steps
        && let Some(w) = check_distilled_image_steps_warning(effective_model, steps)
    {
        warnings.push(w);
    }

    let effective_negative = merge_character_negatives(input.negative, &char_profiles);

    let mut body = serde_json::json!({
        "prompt": final_prompt,
    });
    let obj = body.as_object_mut().unwrap();
    if let Some(v) = input.node {
        obj.insert("node".into(), serde_json::json!(v));
    }
    if let Some(v) = input.model {
        obj.insert("model".into(), serde_json::json!(v));
    }
    if let Some(v) = input.width {
        obj.insert("width".into(), serde_json::json!(v));
    }
    if let Some(v) = input.height {
        obj.insert("height".into(), serde_json::json!(v));
    }
    if input.width.is_some() || input.height.is_some() {
        obj.insert("explicit_size".into(), serde_json::json!(true));
    }
    if let Some(v) = input.steps {
        obj.insert("steps".into(), serde_json::json!(v));
    }
    if let Some(v) = input.guidance {
        obj.insert("guidance".into(), serde_json::json!(v));
    }
    if let Some(v) = input.seed {
        obj.insert("seed".into(), serde_json::json!(v));
    }
    if let Some(v) = effective_negative {
        obj.insert("negative_prompt".into(), serde_json::json!(v));
    }
    if !encoded_refs.is_empty() {
        obj.insert(
            "input_image_base64".into(),
            serde_json::json!(encoded_refs[0]),
        );
        if encoded_refs.len() > 1 {
            obj.insert(
                "input_images_base64".into(),
                serde_json::json!(encoded_refs),
            );
        }
    }
    if let Some(v) = input.encoder {
        obj.insert("encoder".into(), serde_json::json!(v));
    }
    if let Some(v) = input.strength {
        obj.insert("strength".into(), serde_json::json!(v));
    }
    if let Some(v) = input.lora {
        obj.insert("lora".into(), serde_json::json!(v));
    }
    if let Some(v) = input.lora_scale {
        obj.insert("lora_scale".into(), serde_json::json!(v));
    }

    Ok((body, warnings))
}

pub struct VideoCharacterInputs {
    pub prompt: String,
    pub encoded_refs: Vec<String>,
    pub negative_prompt: Option<String>,
    pub warnings: Vec<String>,
}

/// Shared single & multi-character resolver for `mira video --char` (CLI) and `mira_generate_video` (MCP).
pub fn prepare_video_character_inputs(
    cfg: &MiraConfig,
    characters: &[String],
    prompt: &str,
    from_last_frame: Option<&Path>,
    references: &[PathBuf],
    negative: Option<String>,
) -> Result<VideoCharacterInputs> {
    let mut warnings = Vec::new();
    let chars_dir = expand_tilde(&cfg.storage.characters_dir);
    let mut encoded_refs = Vec::new();
    let mut final_prompt = prompt.to_string();

    if let Some(vid_path) = from_last_frame {
        encoded_refs.push(extract_last_frame_as_base64(vid_path)?);
    }

    let char_specs = parse_character_specs(None, characters);
    let char_start_slot = encoded_refs.len() + 1;
    let mut resolved_chars = Vec::with_capacity(char_specs.len());
    for target in &char_specs {
        let ch =
            resolve_character(&chars_dir, target).map_err(|e| CliError::Usage(e.to_string()))?;
        let Some(ref face_path) = ch.face_path else {
            return Err(CliError::Usage(format!(
                "character '{}' has no face anchor image yet; run `mira char anchor {} --from <photo> --apply`",
                ch.profile.id, ch.profile.id
            ))
            .into());
        };
        let pic_num = encoded_refs.len() + 1;
        encoded_refs.push(read_and_inspect_ref(
            face_path,
            &format!(
                "character '{}' face anchor (<Picture {pic_num}>)",
                ch.profile.id
            ),
            &mut warnings,
        )?);
        resolved_chars.push(ch);
    }

    let char_profiles: Vec<&mira::characters::CharacterProfile> =
        resolved_chars.iter().map(|c| &c.profile).collect();
    if !char_profiles.is_empty() {
        final_prompt =
            compose_multi_character_prompt(prompt, &char_profiles, char_start_slot, None);
    }
    let effective_negative = merge_character_negatives(negative, &char_profiles);

    for (idx, ref_path) in references.iter().enumerate() {
        let pic_num = encoded_refs.len() + 1;
        encoded_refs.push(read_and_inspect_ref(
            ref_path,
            &format!("--ref #{} (<Picture {pic_num}>)", idx + 1),
            &mut warnings,
        )?);
    }

    if encoded_refs.len() > MAX_REFERENCE_IMAGES {
        return Err(CliError::Usage(format!(
            "at most {MAX_REFERENCE_IMAGES} reference images are supported in total (got {} across --from-last-frame, --char, and --ref)",
            encoded_refs.len()
        ))
        .into());
    }

    Ok(VideoCharacterInputs {
        prompt: final_prompt,
        encoded_refs,
        negative_prompt: effective_negative,
        warnings,
    })
}

pub async fn run_image(ctx: &CliContext, args: ImageArgs) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let (body, warnings) = prepare_image_request_body(
        &client.cfg,
        ImagePayloadInput {
            prompt: args.prompt.join(" "),
            node: args.node,
            model: args.model,
            width: args.width,
            height: args.height,
            steps: args.steps,
            guidance: args.guidance,
            seed: args.seed,
            negative: args.negative,
            references: &args.reference,
            characters: &args.characters,
            pose_ref: args.pose_ref.as_deref(),
            encoder: args.encoder,
            strength: args.strength,
            lora: args.lora,
            lora_scale: args.lora_scale,
        },
    )?;
    for w in &warnings {
        eprintln!("[mira:warn] {w}");
    }

    let submitted = client
        .post_json("/api/images/generate", Some(&body), Duration::from_secs(30))
        .await?;

    handle_async_media_job(
        &client,
        submitted,
        args.out.as_deref(),
        None,
        args.no_wait,
        ctx.json,
    )
    .await
}

pub async fn run_video(ctx: &CliContext, args: VideoArgs) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let vid_inputs = prepare_video_character_inputs(
        &client.cfg,
        &args.characters,
        &args.prompt.join(" "),
        args.from_last_frame.as_deref(),
        &args.reference,
        args.negative,
    )?;
    for w in &vid_inputs.warnings {
        eprintln!("[mira:warn] {w}");
    }

    let mut body = serde_json::json!({
        "prompt": vid_inputs.prompt,
    });
    let obj = body.as_object_mut().unwrap();
    if let Some(v) = args.node {
        obj.insert("node".into(), serde_json::json!(v));
    }
    if let Some(v) = args.model {
        obj.insert("model".into(), serde_json::json!(v));
    }
    if let Some(v) = args.width {
        obj.insert("width".into(), serde_json::json!(v));
    }
    if let Some(v) = args.height {
        obj.insert("height".into(), serde_json::json!(v));
    }
    if let Some(v) = args.frames {
        obj.insert("num_frames".into(), serde_json::json!(v));
    }
    if let Some(v) = args.fps {
        obj.insert("fps".into(), serde_json::json!(v));
    }
    if let Some(v) = args.steps {
        obj.insert("steps".into(), serde_json::json!(v));
    }
    if let Some(v) = args.guidance {
        obj.insert("guidance".into(), serde_json::json!(v));
    }
    if let Some(v) = args.seed {
        obj.insert("seed".into(), serde_json::json!(v));
    }
    if let Some(v) = vid_inputs.negative_prompt {
        obj.insert("negative_prompt".into(), serde_json::json!(v));
    }
    if !vid_inputs.encoded_refs.is_empty() {
        obj.insert(
            "input_image_base64".into(),
            serde_json::json!(vid_inputs.encoded_refs[0]),
        );
        if vid_inputs.encoded_refs.len() > 1 {
            obj.insert(
                "input_images_base64".into(),
                serde_json::json!(vid_inputs.encoded_refs),
            );
        }
    }
    if let Some(ref audio_path) = args.ref_audio {
        let b64 = read_file_as_base64(audio_path)?;
        obj.insert("input_audio_base64".into(), serde_json::json!(b64));
    }
    if let Some(v) = args.encoder {
        obj.insert("encoder".into(), serde_json::json!(v));
    }
    if let Some(v) = args.lora {
        obj.insert("lora".into(), serde_json::json!(v));
    }
    if let Some(v) = args.lora_scale {
        obj.insert("lora_scale".into(), serde_json::json!(v));
    }

    let submitted = client
        .post_json("/api/videos/generate", Some(&body), Duration::from_secs(30))
        .await?;

    handle_async_media_job(
        &client,
        submitted,
        args.out.as_deref(),
        None,
        args.no_wait,
        ctx.json,
    )
    .await
}

pub async fn run_music(ctx: &CliContext, args: MusicArgs) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let resolved_lyrics = match (args.lyrics, args.lyrics_file) {
        (Some(l), _) => Some(l),
        (None, Some(path)) => Some(
            fs::read_to_string(&path)
                .with_context(|| format!("failed to read lyrics file {}", path.display()))?,
        ),
        (None, None) => None,
    };
    let mut body = serde_json::json!({
        "prompt": args.prompt.join(" "),
        "instrumental": args.instrumental,
        "duration_sec": args.duration,
        "steps": args.steps,
    });
    let obj = body.as_object_mut().unwrap();
    if let Some(l) = resolved_lyrics {
        obj.insert("lyrics".into(), serde_json::json!(l));
    }
    if let Some(s) = args.seed {
        obj.insert("seed".into(), serde_json::json!(s));
    }

    let export_fmt = args.format.or_else(|| {
        args.out
            .as_ref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .filter(|e| matches!(e.as_str(), "flac" | "mp3" | "m4a" | "wav"))
    });

    let submitted = client
        .post_json("/api/music/generate", Some(&body), Duration::from_secs(30))
        .await?;

    handle_async_media_job(
        &client,
        submitted,
        args.out.as_deref(),
        export_fmt.as_deref(),
        args.no_wait,
        ctx.json,
    )
    .await
}

pub fn format_voice_list_line(v: &serde_json::Value) -> String {
    let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("-");
    let mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or("-");
    let lang = v.get("language").and_then(|x| x.as_str()).unwrap_or("");
    let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("");
    let styles: Vec<&str> = v
        .get("styles")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|s| s.get("id").and_then(|x| x.as_str()))
                .collect()
        })
        .unwrap_or_default();
    let suffix = if !styles.is_empty() {
        format!("  [styles: {}]", styles.join(", "))
    } else if v.get("ready").and_then(|x| x.as_bool()) == Some(false) {
        "  [no styles yet]".to_string()
    } else {
        String::new()
    };
    format!("{id:<20} {mode:<10} {lang:<10} {name}{suffix}")
}

pub fn build_tts_request_body(args: &TtsArgs, input_text: String) -> serde_json::Value {
    let mut body = serde_json::json!({
        "input": input_text,
        "voice": args.voice,
        "language": args.language,
        "verify_asr": args.verify_asr,
        "loudnorm": !args.no_loudnorm,
    });
    if let Some(ref style) = args.style {
        let trimmed = style.trim();
        if !trimmed.is_empty() {
            body["style"] = serde_json::json!(trimmed);
        }
    }
    if let Some(ref inst) = args.instruct {
        let trimmed = inst.trim();
        if !trimmed.is_empty() {
            body["instruct"] = serde_json::json!(trimmed);
        }
    }
    if let Some(temp) = args.temperature {
        body["temperature"] = serde_json::json!(temp);
    }
    body
}

fn play_audio_file(path: &str) -> Result<()> {
    if path.trim().is_empty() || !Path::new(path).is_file() {
        return Err(CliError::General(format!(
            "cannot play audio: output file not found at '{path}'"
        ))
        .into());
    }
    #[cfg(target_os = "macos")]
    {
        let status = std::process::Command::new("/usr/bin/afplay")
            .arg(path)
            .status()
            .context("failed to execute /usr/bin/afplay")?;
        if !status.success() {
            return Err(
                CliError::General(format!("/usr/bin/afplay exited with status {status}")).into(),
            );
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        eprintln!(
            "[mira] --play is only supported on macOS via /usr/bin/afplay; audio saved at {path}"
        );
        Ok(())
    }
}

pub async fn run_tts(ctx: &CliContext, args: TtsArgs) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    if args.list_voices {
        let data = client
            .get_json("/api/voices", Duration::from_secs(15))
            .await?;
        if ctx.json {
            println!("{}", serde_json::to_string_pretty(&data)?);
        } else if let Some(voices) = data.get("voices").and_then(|v| v.as_array()) {
            for v in voices {
                println!("{}", format_voice_list_line(v));
            }
        }
        return Ok(());
    }

    let input_text = read_prompt_or_stdin(&args.text, "text")?;
    let body = build_tts_request_body(&args, input_text);
    let mut data = client
        .post_json(
            "/api/voice/synthesize",
            Some(&body),
            Duration::from_secs(600),
        )
        .await?;

    let mut final_path = data
        .get("artifact_path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if let Some(dest) = args.out {
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        if !final_path.is_empty() && Path::new(&final_path).is_file() {
            fs::copy(&final_path, &dest)?;
        } else if let Some(url) = data.get("artifact_url").and_then(|v| v.as_str()) {
            client.download_artifact_url(url, None, &dest).await?;
        }
        final_path = dest.display().to_string();
        data["saved_to"] = serde_json::json!(&final_path);
    }
    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
    } else {
        if let Some(v) = data.get("verification") {
            eprintln!(
                "ASR verify: passed={} similarity={:.1}%",
                v.get("passed").and_then(|x| x.as_bool()).unwrap_or(false),
                v.get("similarity").and_then(|x| x.as_f64()).unwrap_or(0.0) * 100.0
            );
        }
        println!("{final_path}");
    }
    if args.play {
        play_audio_file(&final_path)?;
    }
    Ok(())
}

pub async fn run_asr(ctx: &CliContext, args: AsrArgs) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let bytes = fs::read(&args.file)
        .with_context(|| format!("failed to read audio file {}", args.file.display()))?;
    let filename = args
        .file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("audio.wav");
    let (content_type, body) = build_transcription_multipart(filename, &bytes, &args.language);
    let data = client
        .post_multipart_json(
            "/api/voice/transcribe",
            content_type,
            body,
            Duration::from_secs(600),
        )
        .await?;

    let rendered = if args.srt {
        data.get("srt").and_then(|v| v.as_str()).unwrap_or("")
    } else {
        data.get("text").and_then(|v| v.as_str()).unwrap_or("")
    };
    if let Some(dest) = args.out {
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(&dest, rendered)?;
    }
    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
    } else {
        println!("{rendered}");
    }
    Ok(())
}

pub fn encode_workflow_input_file(path: &Path) -> Result<serde_json::Value> {
    let content_base64 = read_file_as_base64(path)?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("input.bin");
    Ok(serde_json::json!({
        "name": name,
        "content_base64": content_base64,
    }))
}

pub async fn run_workflow_cmd(ctx: &CliContext, args: RunArgs) -> Result<()> {
    let node = args.node.trim();
    if node.is_empty() {
        return Err(CliError::Usage("node must not be empty".to_string()).into());
    }
    let client = DaemonClient::from_context(ctx)?;
    let source = fs::read_to_string(&args.script)
        .with_context(|| format!("failed to read script {}", args.script.display()))?;
    let name = args
        .script
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workflow.py")
        .to_string();
    let mut input_files = Vec::with_capacity(args.inputs.len());
    for p in &args.inputs {
        input_files.push(encode_workflow_input_file(p)?);
    }

    let payload = serde_json::json!({
        "name": name,
        "script": source,
        "node": node,
        "args": args.args,
        "modality": "workflow",
        "timeout_secs": args.timeout,
        "input_files": input_files,
    });

    let body = client
        .post_json("/v1/workflows/run", Some(&payload), Duration::from_secs(30))
        .await?;
    let job_id = body
        .get("job_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| CliError::General(format!("missing job_id in response: {body}")))?
        .to_string();

    if ctx.json {
        eprintln!("Submitted workflow job {job_id} on node={}", args.node);
    } else {
        println!("Submitted workflow job {job_id} on node={}", args.node);
    }

    let json_mode = ctx.json;
    let job = client
        .stream_job_until_done(&job_id, |update| match update {
            JobStreamUpdate::Log(line) => {
                if json_mode {
                    eprintln!("{line}");
                } else {
                    println!("{line}");
                }
            }
            JobStreamUpdate::Progress {
                status,
                pct,
                step_info,
            } => {
                let pct_str = pct
                    .map(|p| format!("{p:.0}%"))
                    .unwrap_or_else(|| "-".to_string());
                eprintln!("[mira:{job_id}] {status} ({pct_str}) {step_info}");
            }
        })
        .await?;

    let status = job
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&job)?);
    } else {
        println!("Job {job_id} finished: status={status}");
        if let Some(arts) = job.get("artifacts").and_then(|v| v.as_array())
            && !arts.is_empty()
        {
            println!("Artifacts:");
            for a in arts {
                if let Some(u) = a.as_str() {
                    println!("  {}", client.url(u));
                }
            }
        }
    }

    if status != "succeeded" {
        let err = job
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("failed");
        return Err(CliError::General(format!("workflow {job_id} {status}: {err}")).into());
    }

    Ok(())
}

pub fn infer_audio_export_format(out: Option<&Path>) -> Option<String> {
    out.and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .filter(|e| matches!(e.as_str(), "flac" | "mp3" | "m4a" | "wav"))
}

pub async fn save_job_primary_artifact(
    client: &DaemonClient,
    job_id: &str,
    job: &serde_json::Value,
    dest: &Path,
    export_format: Option<&str>,
) -> Result<PathBuf> {
    let Some(art_url) = pick_primary_artifact(job) else {
        return Err(CliError::General(format!(
            "job {job_id} has no downloadable primary media artifact"
        ))
        .into());
    };
    let api_url = if art_url.starts_with("/api/artifacts/") {
        art_url
    } else {
        format!("/api/artifacts/{job_id}/{art_url}")
    };
    client
        .download_artifact_url(&api_url, export_format, dest)
        .await?;
    Ok(dest.to_path_buf())
}

pub async fn run_jobs(ctx: &CliContext, action: Option<JobsAction>) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let act = action.unwrap_or(JobsAction::List {
        modality: None,
        limit: 20,
    });
    match act {
        JobsAction::List { modality, limit } => {
            let data = client.list_jobs(limit, modality.as_deref()).await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let active = data
                    .get("active")
                    .and_then(|v| v.as_array())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let history = data
                    .get("history")
                    .and_then(|v| v.as_array())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if !active.is_empty() {
                    println!("Active jobs ({}):", active.len());
                    for j in active {
                        let id = j.get("id").and_then(|v| v.as_str()).unwrap_or("-");
                        let mod_str = j.get("modality").and_then(|v| v.as_str()).unwrap_or("-");
                        let status = j.get("status").and_then(|v| v.as_str()).unwrap_or("-");
                        let pct = j
                            .get("progress_pct")
                            .and_then(|v| v.as_f64())
                            .map(|p| format!("{p:.0}%"))
                            .unwrap_or_else(|| "-".into());
                        let step = j.get("step_info").and_then(|v| v.as_str()).unwrap_or("");
                        println!("  {id:<22} {mod_str:<10} {status:<12} {pct:>4}  {step}");
                    }
                }
                if history.is_empty() {
                    if active.is_empty() {
                        println!("No jobs found.");
                    }
                } else {
                    if !active.is_empty() {
                        println!();
                    }
                    println!("Recent jobs ({}):", history.len());
                    for j in history {
                        let id = j.get("id").and_then(|v| v.as_str()).unwrap_or("-");
                        let mod_str = j.get("modality").and_then(|v| v.as_str()).unwrap_or("-");
                        let status = j.get("status").and_then(|v| v.as_str()).unwrap_or("-");
                        let model = j.get("model").and_then(|v| v.as_str()).unwrap_or("-");
                        let retryable = if j
                            .get("fetch_retryable")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false)
                        {
                            " [fetch_retryable]"
                        } else {
                            ""
                        };
                        println!("  {id:<22} {mod_str:<10} {status:<12} {model}{retryable}");
                    }
                }
            }
            Ok(())
        }
        JobsAction::Get { job_id } => {
            let data = client.get_job(&job_id).await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let id = data
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or(job_id.as_str());
                let modality = data.get("modality").and_then(|v| v.as_str()).unwrap_or("-");
                let status = data.get("status").and_then(|v| v.as_str()).unwrap_or("-");
                println!("Job:      {id}");
                println!("Modality: {modality}");
                println!("Status:   {status}");
                if let Some(model) = data.get("model").and_then(|v| v.as_str()) {
                    println!("Model:    {model}");
                }
                if let Some(ds) = data.get("delivery_state").and_then(|v| v.as_str()) {
                    println!("Delivery: {ds}");
                }
                if data
                    .get("fetch_retryable")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    println!("Recovery: run `mira jobs fetch {id}` to retry remote artifact fetch");
                }
                if let Some(err) = data
                    .get("error")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    println!("Error:    {err}");
                }
                if let Some(primary) = pick_primary_artifact(&data) {
                    let local = client.resolve_local_artifact_path(id, &primary);
                    println!("Artifact: {}", local.display());
                }
            }
            Ok(())
        }
        JobsAction::Wait {
            job_id,
            out,
            format,
        } => {
            let export_fmt = format.or_else(|| infer_audio_export_format(out.as_deref()));
            let submitted = serde_json::json!({ "job_id": job_id });
            let final_job = finish_async_media_job(
                &client,
                submitted,
                out.as_deref(),
                export_fmt.as_deref(),
                true,
                true,
            )
            .await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&final_job)?);
            } else if let Some(p) = final_job.get("local_path").and_then(|v| v.as_str()) {
                println!("{p}");
            } else {
                println!("{job_id}");
            }
            Ok(())
        }
        JobsAction::Cancel { job_id } => {
            let data = client.cancel_job(&job_id).await?;
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else {
                let status = data.get("status").and_then(|v| v.as_str()).unwrap_or("-");
                let cancelled = data
                    .get("cancelled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if cancelled {
                    println!("Cancellation requested for {job_id} (status: {status})");
                } else {
                    println!("Job {job_id} already terminal (status: {status})");
                }
            }
            Ok(())
        }
        JobsAction::Fetch {
            job_id,
            out,
            format,
        } => {
            let mut data = client.fetch_job(&job_id).await?;
            let export_fmt = format.or_else(|| infer_audio_export_format(out.as_deref()));
            if let Some(ref dest) = out {
                let saved =
                    save_job_primary_artifact(&client, &job_id, &data, dest, export_fmt.as_deref())
                        .await?;
                let saved_str = saved.display().to_string();
                data["local_path"] = serde_json::json!(&saved_str);
                data["saved_to"] = serde_json::json!(&saved_str);
            } else if let Some(primary) = pick_primary_artifact(&data) {
                let local = client.resolve_local_artifact_path(&job_id, &primary);
                data["local_path"] = serde_json::json!(local.display().to_string());
            }
            if ctx.json {
                println!("{}", serde_json::to_string_pretty(&data)?);
            } else if let Some(p) = data.get("local_path").and_then(|v| v.as_str()) {
                println!("{p}");
            } else {
                println!("Fetched job {job_id}");
            }
            Ok(())
        }
    }
}

pub async fn finish_async_media_job(
    client: &DaemonClient,
    submitted: serde_json::Value,
    out: Option<&Path>,
    export_format: Option<&str>,
    wait: bool,
    emit_progress_to_stderr: bool,
) -> Result<serde_json::Value> {
    let job_id = submitted
        .get("job_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| CliError::General(format!("missing job_id in response: {submitted}")))?
        .to_string();

    if !wait {
        return Ok(submitted);
    }

    let mut final_job = client
        .stream_job_until_done(&job_id, |update| {
            if !emit_progress_to_stderr {
                return;
            }
            match update {
                JobStreamUpdate::Progress {
                    status,
                    pct,
                    step_info,
                } => {
                    let pct_str = pct
                        .map(|p| format!("{p:.0}%"))
                        .unwrap_or_else(|| "-".to_string());
                    eprintln!("[mira:{job_id}] {status} ({pct_str}) {step_info}");
                }
                JobStreamUpdate::Log(line) => {
                    eprintln!("[mira:{job_id}] {line}");
                }
            }
        })
        .await?;

    let status = final_job
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    if status != "succeeded" {
        let err_msg = final_job
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("job failed");
        return Err(CliError::General(format!("job {job_id} {status}: {err_msg}")).into());
    }

    let primary_artifact = pick_primary_artifact(&final_job);
    let mut local_path: Option<PathBuf> = primary_artifact
        .as_deref()
        .map(|art| client.resolve_local_artifact_path(&job_id, art));

    if let Some(dest) = out {
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        if let Some(art_url) = primary_artifact.as_deref() {
            let api_url = if art_url.starts_with("/api/artifacts/") {
                art_url.to_string()
            } else {
                format!("/api/artifacts/{job_id}/{art_url}")
            };
            client
                .download_artifact_url(&api_url, export_format, dest)
                .await?;
            local_path = Some(dest.to_path_buf());
        }
    }

    if let Some(ref p) = local_path {
        final_job["local_path"] = serde_json::json!(p.display().to_string());
    }
    Ok(final_job)
}

async fn handle_async_media_job(
    client: &DaemonClient,
    submitted: serde_json::Value,
    out: Option<&Path>,
    export_format: Option<&str>,
    no_wait: bool,
    json: bool,
) -> Result<()> {
    let job_id = submitted
        .get("job_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| CliError::General(format!("missing job_id in response: {submitted}")))?
        .to_string();

    if no_wait {
        if json {
            println!("{}", serde_json::to_string_pretty(&submitted)?);
        } else {
            println!("{job_id}");
        }
        return Ok(());
    }

    let final_job =
        finish_async_media_job(client, submitted, out, export_format, true, true).await?;

    if json {
        println!("{}", serde_json::to_string_pretty(&final_job)?);
    } else if let Some(p) = final_job.get("local_path").and_then(|v| v.as_str()) {
        println!("{p}");
    } else {
        println!("{job_id}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_workflow_input_file_encodes_outside_sandbox_file_as_base64() {
        let dir = std::env::temp_dir().join(format!("mira-cli-wf-in-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let sample = dir.join("sample.txt");
        fs::write(&sample, b"Hello Mira").unwrap();

        let encoded = encode_workflow_input_file(&sample).unwrap();
        assert_eq!(encoded["name"], "sample.txt");
        assert_eq!(encoded["content_base64"], "SGVsbG8gTWlyYQ==");
        assert!(encoded.get("path").is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    fn sample_png(w: u32, h: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(32);
        b.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        b.extend_from_slice(&13u32.to_be_bytes());
        b.extend_from_slice(b"IHDR");
        b.extend_from_slice(&w.to_be_bytes());
        b.extend_from_slice(&h.to_be_bytes());
        b.extend_from_slice(&[8, 2, 0, 0, 0]);
        b
    }

    #[test]
    fn prepare_image_request_handles_char_pose_ref_explicit_size_and_warnings() {
        let root = std::env::temp_dir().join(format!("mira-media-char-{}", uuid::Uuid::new_v4()));
        let chars_dir = root.join("characters");
        let assets = root.join("assets");
        fs::create_dir_all(&assets).unwrap();

        let face_src = assets.join("face_hd.png");
        fs::write(&face_src, sample_png(1024, 1024)).unwrap();
        let pose_src = assets.join("pose.png");
        fs::write(&pose_src, sample_png(960, 1280)).unwrap();
        let tiny_src = assets.join("tiny.png");
        fs::write(&tiny_src, sample_png(381, 500)).unwrap();

        mira::characters::save_character(
            &chars_dir,
            "alice",
            mira::characters::SaveCharacterParams {
                name: Some("Alice"),
                face_source: Some(&face_src),
                add_constraints: &["approx 168 cm, slim athletic build".to_string()],
                negative: Some("distorted hands"),
                ..Default::default()
            },
        )
        .unwrap();

        let mut cfg = MiraConfig::default();
        cfg.storage.characters_dir = chars_dir.to_string_lossy().into_owned();

        // --pose-ref without identity anchor fails cleanly
        let err = prepare_image_request_body(
            &cfg,
            ImagePayloadInput {
                prompt: "street walk".into(),
                node: None,
                model: None,
                width: None,
                height: None,
                steps: None,
                guidance: None,
                seed: None,
                negative: None,
                references: &[],
                characters: &[],
                pose_ref: Some(&pose_src),
                encoder: None,
                strength: None,
                lora: None,
                lora_scale: None,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("--pose-ref requires"));

        // --char + --pose-ref + explicit 1024x1024 + steps=40
        let (body, warnings) = prepare_image_request_body(
            &cfg,
            ImagePayloadInput {
                prompt: "walking in morning sunlight".into(),
                node: None,
                model: Some("wsl/minimax-h3-image".into()),
                width: Some(1024),
                height: Some(1024),
                steps: Some(40),
                guidance: None,
                seed: None,
                negative: None,
                references: std::slice::from_ref(&tiny_src),
                characters: &["alice".to_string()],
                pose_ref: Some(&pose_src),
                encoder: None,
                strength: None,
                lora: None,
                lora_scale: None,
            },
        )
        .unwrap();

        assert_eq!(body["explicit_size"], true);
        assert_eq!(body["negative_prompt"], "distorted hands");
        let refs = body["input_images_base64"].as_array().unwrap();
        assert_eq!(refs.len(), 3);
        let p = body["prompt"].as_str().unwrap();
        assert!(p.contains("approx 168 cm, slim athletic build"));
        assert!(p.contains("borrow ONLY the body pose"));
        assert!(warnings.iter().any(|w| w.contains("6-step distilled")));
        assert!(warnings.iter().any(|w| w.contains("381x500")));
        assert!(warnings.iter().any(|w| w.contains("extra --ref")));

        // Multi-character (--char alice,bob + --pose-ref at <Picture 3>) + video multi-char
        let face_bob = assets.join("face_bob.png");
        fs::write(&face_bob, sample_png(1024, 1280)).unwrap();
        mira::characters::save_character(
            &chars_dir,
            "bob",
            mira::characters::SaveCharacterParams {
                name: Some("Bob"),
                face_source: Some(&face_bob),
                add_constraints: &["approx 178 cm, lean build".to_string()],
                negative: Some("distorted hands, extra limbs"),
                ..Default::default()
            },
        )
        .unwrap();

        let (multi_body, multi_warnings) = prepare_image_request_body(
            &cfg,
            ImagePayloadInput {
                prompt: "two friends in a sunlit cafe".into(),
                node: None,
                model: Some("wsl/noctq-v4".into()),
                width: Some(1600),
                height: Some(1200),
                steps: Some(25),
                guidance: Some(3.0),
                seed: Some(7),
                negative: None,
                references: &[],
                characters: &["alice,bob".to_string(), "alice".to_string()],
                pose_ref: Some(&pose_src),
                encoder: None,
                strength: None,
                lora: None,
                lora_scale: None,
            },
        )
        .unwrap();

        assert!(
            multi_warnings.is_empty(),
            "unexpected multi-char warnings: {multi_warnings:?}"
        );
        assert_eq!(
            multi_body["negative_prompt"],
            "distorted hands, extra limbs"
        );
        let multi_refs = multi_body["input_images_base64"].as_array().unwrap();
        assert_eq!(multi_refs.len(), 3);
        let mp = multi_body["prompt"].as_str().unwrap();
        assert!(mp.contains("<Picture 1> (first reference image)"));
        assert!(mp.contains("<Picture 2> (second reference image)"));
        assert!(mp.contains("approx 178 cm, lean build"));
        assert!(mp.contains("from <Picture 3>"));
        assert!(mp.contains("<Picture 1> through <Picture 2>"));

        let vid_multi = prepare_video_character_inputs(
            &cfg,
            &["alice".to_string(), "bob".to_string()],
            "walking along riverside",
            None,
            &[],
            None,
        )
        .unwrap();
        assert_eq!(vid_multi.encoded_refs.len(), 2);
        assert_eq!(
            vid_multi.negative_prompt.as_deref(),
            Some("distorted hands, extra limbs")
        );
        assert!(
            vid_multi
                .prompt
                .contains("Multi-character reference mapping")
        );

        // Verify clap parses both repeated `--char` and comma-separated `--char` without eating prompt
        use clap::Parser;
        #[derive(Parser)]
        struct TestCli {
            #[command(flatten)]
            image: ImageArgs,
        }
        let parsed_comma =
            TestCli::try_parse_from(["mira", "--char", "alice,bob", "two friends smiling"])
                .unwrap();
        assert_eq!(parsed_comma.image.characters, vec!["alice", "bob"]);
        assert_eq!(parsed_comma.image.prompt, vec!["two friends smiling"]);

        let parsed_repeat = TestCli::try_parse_from([
            "mira",
            "two friends smiling",
            "--char",
            "alice",
            "--char",
            "bob",
        ])
        .unwrap();
        assert_eq!(parsed_repeat.image.characters, vec!["alice", "bob"]);
        assert_eq!(parsed_repeat.image.prompt, vec!["two friends smiling"]);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tts_request_body_includes_style_instruct_and_formats_voice_styles() {
        let args = TtsArgs {
            text: vec!["你好".into()],
            voice: "lin_xiaowan".into(),
            style: Some("enthusiastic".into()),
            language: "chinese".into(),
            instruct: Some("开心一点".into()),
            temperature: Some(0.84),
            verify_asr: true,
            no_loudnorm: false,
            list_voices: false,
            play: false,
            out: None,
        };
        let body = build_tts_request_body(&args, "你好世界".into());
        assert_eq!(body["input"], "你好世界");
        assert_eq!(body["voice"], "lin_xiaowan");
        assert_eq!(body["style"], "enthusiastic");
        assert_eq!(body["instruct"], "开心一点");
        assert!((body["temperature"].as_f64().unwrap() - 0.84).abs() < 1e-4);
        assert_eq!(body["verify_asr"], true);
        assert_eq!(body["loudnorm"], true);

        let line_with_styles = format_voice_list_line(&serde_json::json!({
            "id": "lin_xiaowan",
            "mode": "clone",
            "language": "chinese",
            "name": "林小晚",
            "ready": true,
            "styles": [{ "id": "natural" }, { "id": "warm" }]
        }));
        assert!(line_with_styles.contains("[styles: natural, warm]"));

        let line_unready = format_voice_list_line(&serde_json::json!({
            "id": "draft_voice",
            "mode": "clone",
            "language": "chinese",
            "name": "Draft",
            "ready": false,
            "styles": []
        }));
        assert!(line_unready.contains("[no styles yet]"));
    }
}
