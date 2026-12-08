use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::Args;

use super::client::{CliContext, DaemonClient, read_file_as_base64, read_prompt_or_stdin};

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// User prompt text (pass `-` or pipe via stdin)
    pub prompt: Vec<String>,
    /// Model ID (defaults to configured local Splash model; supports colab/<model>)
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    /// Optional system instruction
    #[arg(long)]
    pub system: Option<String>,
    /// Optional local image path for multimodal vision input
    #[arg(long)]
    pub image: Option<PathBuf>,
    /// Sampling temperature
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Maximum output tokens
    #[arg(long)]
    pub max_tokens: Option<u32>,
}

#[derive(Args, Debug)]
pub struct EnhanceArgs {
    /// Prompt text to enrich (pass `-` or pipe via stdin)
    pub prompt: Vec<String>,
    /// Target modality (image or video)
    #[arg(long, default_value = "image")]
    pub modality: String,
    /// Target generation model (e.g. wsl/minimax-h3-image, wsl/minimax-h3-video, Tongyi-MAI/Z-Image-Turbo)
    #[arg(long)]
    pub target_model: Option<String>,
    /// Optional local Splash chat model override
    #[arg(long)]
    pub chat_model: Option<String>,
    /// Preferred output language (e.g. en, zh)
    #[arg(long)]
    pub language: Option<String>,
}

pub async fn execute_chat(
    client: &DaemonClient,
    text_prompt: String,
    model: Option<String>,
    system: Option<String>,
    image: Option<PathBuf>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
) -> Result<serde_json::Value> {
    let chosen_model = model
        .or_else(|| client.cfg.llm.default_model.clone())
        .unwrap_or_default();
    let mut messages = Vec::new();
    if let Some(sys) = system {
        messages.push(serde_json::json!({ "role": "system", "content": sys }));
    }
    if let Some(img_path) = image {
        let b64 = read_file_as_base64(&img_path)?;
        let mime = mime_guess::from_path(&img_path)
            .first_or_octet_stream()
            .essence_str()
            .to_string();
        messages.push(serde_json::json!({
            "role": "user",
            "content": [
                { "type": "text", "text": text_prompt },
                { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }
            ]
        }));
    } else {
        messages.push(serde_json::json!({ "role": "user", "content": text_prompt }));
    }
    let mut body = serde_json::json!({
        "model": chosen_model,
        "messages": messages,
        "stream": false,
    });
    if let Some(t) = temperature {
        body["temperature"] = serde_json::json!(t);
    }
    if let Some(mt) = max_tokens {
        body["max_tokens"] = serde_json::json!(mt);
    }
    let timeout_secs = if chosen_model.starts_with("colab/") {
        1200
    } else {
        300
    };
    client
        .post_json(
            "/v1/chat/completions",
            Some(&body),
            Duration::from_secs(timeout_secs),
        )
        .await
}

pub async fn execute_enhance(
    client: &DaemonClient,
    prompt: String,
    modality: String,
    target_model: Option<String>,
    chat_model: Option<String>,
    language: Option<String>,
) -> Result<serde_json::Value> {
    let body = serde_json::json!({
        "prompt": prompt,
        "modality": modality,
        "target_model": target_model,
        "chat_model": chat_model,
        "language": language,
    });
    client
        .post_json(
            "/api/prompts/enhance",
            Some(&body),
            Duration::from_secs(120),
        )
        .await
}

pub async fn run_chat(ctx: &CliContext, args: ChatArgs) -> Result<()> {
    let text_prompt = read_prompt_or_stdin(&args.prompt, "prompt")?;
    let client = DaemonClient::from_context(ctx)?;
    let data = execute_chat(
        &client,
        text_prompt,
        args.model,
        args.system,
        args.image,
        args.temperature,
        args.max_tokens,
    )
    .await?;

    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
    } else {
        let content = data
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        println!("{content}");
    }
    Ok(())
}

pub async fn run_enhance(ctx: &CliContext, args: EnhanceArgs) -> Result<()> {
    let prompt = read_prompt_or_stdin(&args.prompt, "prompt")?;
    let client = DaemonClient::from_context(ctx)?;
    let data = execute_enhance(
        &client,
        prompt,
        args.modality,
        args.target_model,
        args.chat_model,
        args.language,
    )
    .await?;

    if ctx.json {
        println!("{}", serde_json::to_string_pretty(&data)?);
    } else {
        println!(
            "{}",
            data.get("enhanced_prompt")
                .and_then(|v| v.as_str())
                .unwrap_or("")
        );
        if let Some(neg) = data
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            println!("\nNegative prompt:\n{neg}");
        }
    }
    Ok(())
}
