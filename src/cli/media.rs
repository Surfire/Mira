use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Args;

use super::client::{
    CliContext, CliError, DaemonClient, JobStreamUpdate, build_transcription_multipart,
    extract_last_frame_as_base64, pick_primary_artifact, read_file_as_base64, read_prompt_or_stdin,
};

#[derive(Args, Debug)]
pub struct ImageArgs {
    /// Prompt describing the image to generate or edit
    #[arg(required = true)]
    pub prompt: Vec<String>,
    /// Target compute node (default: wsl_cuda; pass colab only when explicitly requesting Colab)
    #[arg(long)]
    pub node: Option<String>,
    /// Model ID (default: wsl/minimax-h3-image; also Tongyi-MAI/Z-Image-Turbo or colab/minimax-h3-image)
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
    /// Target compute node (default: wsl_cuda; pass colab only when explicitly requesting Colab)
    #[arg(long)]
    pub node: Option<String>,
    /// Model ID (default: wsl/minimax-h3-video; also Wan-AI/Wan2.2-TI2V-5B-Diffusers or colab/minimax-h3-video)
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
    /// Spoken language (default: chinese)
    #[arg(long, default_value = "chinese")]
    pub language: String,
    /// Optional style/emotion instruction for CustomVoice presets
    #[arg(long)]
    pub instruct: Option<String>,
    /// Automatically verify synthesized speech with Qwen3-ASR
    #[arg(long)]
    pub verify_asr: bool,
    /// Disable EBU R128 loudness normalization
    #[arg(long)]
    pub no_loudnorm: bool,
    /// List available cloned and preset voices instead of synthesizing
    #[arg(long)]
    pub list_voices: bool,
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

pub async fn run_image(ctx: &CliContext, args: ImageArgs) -> Result<()> {
    let client = DaemonClient::from_context(ctx)?;
    let mut body = serde_json::json!({
        "prompt": args.prompt.join(" "),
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
    if let Some(v) = args.steps {
        obj.insert("steps".into(), serde_json::json!(v));
    }
    if let Some(v) = args.guidance {
        obj.insert("guidance".into(), serde_json::json!(v));
    }
    if let Some(v) = args.seed {
        obj.insert("seed".into(), serde_json::json!(v));
    }
    if let Some(v) = args.negative {
        obj.insert("negative_prompt".into(), serde_json::json!(v));
    }
    if !args.reference.is_empty() {
        let mut encoded = Vec::with_capacity(args.reference.len());
        for ref_path in &args.reference {
            encoded.push(read_file_as_base64(ref_path)?);
        }
        obj.insert("input_image_base64".into(), serde_json::json!(encoded[0]));
        if encoded.len() > 1 {
            obj.insert("input_images_base64".into(), serde_json::json!(encoded));
        }
    }
    if let Some(v) = args.encoder {
        obj.insert("encoder".into(), serde_json::json!(v));
    }
    if let Some(v) = args.strength {
        obj.insert("strength".into(), serde_json::json!(v));
    }
    if let Some(v) = args.lora {
        obj.insert("lora".into(), serde_json::json!(v));
    }
    if let Some(v) = args.lora_scale {
        obj.insert("lora_scale".into(), serde_json::json!(v));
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
    let mut body = serde_json::json!({
        "prompt": args.prompt.join(" "),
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
    if let Some(v) = args.negative {
        obj.insert("negative_prompt".into(), serde_json::json!(v));
    }
    let mut encoded_refs = Vec::new();
    if let Some(ref vid_path) = args.from_last_frame {
        encoded_refs.push(extract_last_frame_as_base64(vid_path)?);
    }
    for ref_path in &args.reference {
        encoded_refs.push(read_file_as_base64(ref_path)?);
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
                println!(
                    "{:<20} {:<10} {:<10} {}",
                    v.get("id").and_then(|x| x.as_str()).unwrap_or("-"),
                    v.get("mode").and_then(|x| x.as_str()).unwrap_or("-"),
                    v.get("language").and_then(|x| x.as_str()).unwrap_or(""),
                    v.get("name").and_then(|x| x.as_str()).unwrap_or("")
                );
            }
        }
        return Ok(());
    }

    let input_text = read_prompt_or_stdin(&args.text, "text")?;
    let mut body = serde_json::json!({
        "input": input_text,
        "voice": args.voice,
        "language": args.language,
        "verify_asr": args.verify_asr,
        "loudnorm": !args.no_loudnorm,
    });
    if let Some(inst) = args.instruct {
        body["instruct"] = serde_json::json!(inst);
    }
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
}
