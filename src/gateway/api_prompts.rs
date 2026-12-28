use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde::Deserialize;

use crate::arbiter::{ResidencyState, SplashInflightLease};

use super::AppState;
use super::auth::{check_access, json_error, json_with_cors};
use super::error::MiraError;

#[derive(Debug, Deserialize)]
pub(crate) struct PromptEnhanceRequest {
    prompt: String,
    #[serde(default = "default_enhance_modality")]
    modality: String,
    #[serde(default)]
    target_model: Option<String>,
    #[serde(default)]
    chat_model: Option<String>,
    #[serde(default)]
    has_reference_image: bool,
    #[serde(default)]
    language: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct MusicPromptRequest {
    #[serde(default)]
    idea: String,
    #[serde(default)]
    genre: Option<String>,
    #[serde(default)]
    mood: Option<String>,
    #[serde(default)]
    vocal: Option<String>,
    #[serde(default)]
    tempo: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    chat_model: Option<String>,
}

fn default_enhance_modality() -> String {
    "image".to_string()
}

async fn select_local_splash_model(
    state: &AppState,
    explicit_model: Option<&str>,
    purpose: &str,
) -> Result<String, MiraError> {
    if let Some(explicit) = explicit_model
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        if state.arbiter.resolve_spec(explicit).is_none() {
            return Err(MiraError::not_found(format!(
                "unknown local Splash model '{explicit}'"
            )));
        }
        return Ok(explicit.to_string());
    }
    let snaps = state.arbiter.model_snapshots(false).await;
    if let Some(hot) = snaps
        .into_iter()
        .find(|m| m.state == ResidencyState::Loaded)
    {
        Ok(hot.model_id)
    } else if let Some(def) = state.arbiter.default_model() {
        Ok(def)
    } else {
        Err(MiraError::service_unavailable(format!(
            "no local Splash models available for {purpose}"
        )))
    }
}

/// Shared helper executing a single non-streaming local Splash prompt engineering call
/// (used by both `/api/prompts/enhance` and `/api/prompts/music`).
async fn invoke_local_splash_prompt(
    state: &AppState,
    explicit_model: Option<&str>,
    purpose: &str,
    system_prompt: String,
    user_msg: String,
    temperature: f32,
    max_tokens: u32,
) -> Result<(String, String, u64), MiraError> {
    let chosen_model = select_local_splash_model(state, explicit_model, purpose).await?;

    let started = Instant::now();
    let spec = state
        .arbiter
        .acquire(&chosen_model, false)
        .await
        .map_err(|err| {
            MiraError::service_unavailable(format!(
                "failed to load local Splash model '{chosen_model}': {err}"
            ))
        })?;
    let _release_lease =
        SplashInflightLease::new(Arc::clone(&state.arbiter), spec.model_id.clone());

    let url = format!("http://127.0.0.1:{}/v1/chat/completions", spec.port);
    let payload = serde_json::json!({
        "model": chosen_model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_msg }
        ],
        "reasoning_effort": "none",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": false,
    });

    let resp = state
        .arbiter
        .http_client()
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(120))
        .send()
        .await
        .map_err(|err| MiraError::bad_gateway(format!("Splash {purpose} request failed: {err}")))?;

    let status = resp.status();
    let body_json: serde_json::Value = resp
        .json()
        .await
        .map_err(|err| MiraError::bad_gateway(format!("invalid JSON from Splash: {err}")))?;
    if !status.is_success() {
        let msg = body_json
            .pointer("/error/message")
            .and_then(|v| v.as_str())
            .unwrap_or("Splash returned error");
        return Err(MiraError::bad_gateway(msg));
    }

    let content = body_json
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let duration_ms = started.elapsed().as_millis() as u64;
    Ok((content, chosen_model, duration_ms))
}

/// Shared cleaner stripping `<think>...</think>` blocks and optional ```json fences.
fn strip_think_and_fences(raw: &str) -> &str {
    let stripped = if let Some(end) = raw.find("</think>") {
        &raw[end + "</think>".len()..]
    } else {
        raw
    };
    let mut cleaned = stripped.trim();
    if let Some(rest) = cleaned.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        cleaned = rest.trim();
        if let Some(inner) = cleaned.strip_suffix("```") {
            cleaned = inner.trim();
        }
    }
    cleaned
}

fn parse_embedded_json(cleaned: &str) -> Option<serde_json::Value> {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(cleaned) {
        return Some(val);
    }
    if let (Some(start), Some(end)) = (cleaned.find('{'), cleaned.rfind('}'))
        && start < end
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&cleaned[start..=end])
    {
        return Some(val);
    }
    None
}

pub(crate) async fn api_enhance_prompt(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PromptEnhanceRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let raw_prompt = req.prompt.trim();
    if raw_prompt.is_empty() {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "prompt must not be empty",
        );
    }
    let modality = req.modality.trim().to_ascii_lowercase();
    if modality != "image" && modality != "video" {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "modality must be 'image' or 'video'",
        );
    }

    let system_prompt = build_prompt_enhancer_system(
        &modality,
        req.target_model.as_deref(),
        req.has_reference_image,
        req.language.as_deref(),
    );
    let user_msg =
        format!("Rewrite and enrich the following {modality} generation prompt:\n\n{raw_prompt}");

    let (content, chosen_model, duration_ms) = match invoke_local_splash_prompt(
        &state,
        req.chat_model.as_deref(),
        "prompt enhancement",
        system_prompt,
        user_msg,
        0.6,
        512,
    )
    .await
    {
        Ok(res) => res,
        Err(err) => return err.into_response_with_cors(&headers),
    };

    let (enhanced_prompt, negative_prompt) = parse_enhanced_prompt_response(&content, raw_prompt);

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "enhanced_prompt": enhanced_prompt,
            "negative_prompt": negative_prompt,
            "chat_model": chosen_model,
            "duration_ms": duration_ms,
        }),
    )
}

pub(crate) async fn api_music_prompt(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MusicPromptRequest>,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let idea = req.idea.trim();
    let genre = req
        .genre
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mood = req.mood.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let vocal = req
        .vocal
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let tempo = req
        .tempo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let language = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if idea.is_empty() && genre.is_none() && mood.is_none() && vocal.is_none() && tempo.is_none() {
        return json_error(
            &headers,
            StatusCode::BAD_REQUEST,
            "idea or at least one style attribute (genre/mood/vocal/tempo) must be provided",
        );
    }

    let instrumental_hint = is_instrumental_hint(vocal, idea);
    let system_prompt = build_music_songwriter_system(language, instrumental_hint);
    let mut brief_parts = Vec::new();
    if !idea.is_empty() {
        brief_parts.push(format!("Idea / Theme: {idea}"));
    }
    if let Some(g) = genre {
        brief_parts.push(format!("Genre: {g}"));
    }
    if let Some(m) = mood {
        brief_parts.push(format!("Mood: {m}"));
    }
    if let Some(v) = vocal {
        brief_parts.push(format!("Vocal style: {v}"));
    }
    if let Some(t) = tempo {
        brief_parts.push(format!("Tempo: {t}"));
    }
    if let Some(l) = language {
        brief_parts.push(format!("Preferred language: {l}"));
    }
    let user_msg = format!(
        "Compose a cohesive music production prompt and song structure from this brief:\n{}",
        brief_parts.join("\n")
    );
    let fallback_style = brief_parts.join(", ");

    let (content, chosen_model, duration_ms) = match invoke_local_splash_prompt(
        &state,
        req.chat_model.as_deref(),
        "music songwriting",
        system_prompt,
        user_msg,
        0.75,
        768,
    )
    .await
    {
        Ok(res) => res,
        Err(err) => return err.into_response_with_cors(&headers),
    };

    let (prompt, lyrics, duration_sec, instrumental) =
        parse_music_prompt_response(&content, &fallback_style, instrumental_hint);

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "prompt": prompt,
            "lyrics": lyrics,
            "duration_sec": duration_sec,
            "instrumental": instrumental,
            "chat_model": chosen_model,
            "duration_ms": duration_ms,
        }),
    )
}

pub(crate) fn build_prompt_enhancer_system(
    modality: &str,
    target_model: Option<&str>,
    has_reference_image: bool,
    language: Option<&str>,
) -> String {
    let target_low = target_model.unwrap_or("").to_ascii_lowercase();
    let is_minimax_or_s3 = target_low.contains("minimax")
        || target_low.contains("sulphur")
        || target_low.contains("h3")
        || target_low.contains("s3");
    let is_qwen_image21 = target_low.contains("noctq")
        || target_low.contains("noct-q")
        || target_low.contains("qwen-image-2.1")
        || target_low.contains("qwen_image_2.1");
    let is_z_image_turbo = target_low.contains("z-image") || target_low.contains("turbo");

    let model_guidance = if modality == "video" && is_minimax_or_s3 {
        "Target model: MiniMax-H3 / Sulphur-3 (synchronized audio+visual cinematic video). \
         Craft a cohesive audiovisual prompt detailing subject action, camera movement (dolly, tracking, pan, lens feel), \
         lighting/color mood, AND synchronized ambient soundscape, Foley effects, or vocal/musical atmosphere. \
         Provide a concise negative_prompt avoiding flicker, distorted anatomy, garbled audio, and text watermarks."
    } else if modality == "video" {
        "Target model: Wan2.2 720P 24fps cinematic video diffusion. \
         Describe continuous subject motion, camera trajectory, lighting evolution, atmospheric dynamics, and depth of field \
         in natural prose. Provide a concise negative_prompt preventing temporal flicker, morphing artifacts, extra limbs, \
         blurriness, and watermarks."
    } else if is_qwen_image21 {
        "Target model: NoctQ V4 / Qwen-Image-2.1 (25-step Qwen3-VL-8B photorealistic image diffusion with full negative_prompt and reference image support). \
         Write vivid, cohesive natural-language photography sentences describing adult subjects (use explicit adult age descriptors), wardrobe, framing/lens, lighting direction, authentic skin/fabric textures, and atmosphere. \
         NEVER stack Booru tags or cliché tag-spam ('1girl, masterpiece, 8k, best quality, absurdres'). \
         CRITICAL: preserve EVERY quantitative physical constraint and explicit exclusion verbatim. \
         Provide a targeted negative_prompt preventing artifacts, blurry faces, plastic skin, extra fingers, and watermarks."
    } else if is_minimax_or_s3 {
        "Target model: MiniMax-H3-Image (6-step high-fidelity image generation and <Picture 1..9> reference editing). \
         Write crisp, concrete visual prose covering subject, wardrobe, framing/camera angle, lighting, textures, and scene atmosphere. \
         Avoid cliché tag-spam ('masterpiece, 8k, best quality'). \
         CRITICAL: preserve EVERY quantitative physical constraint and explicit exclusion verbatim (such as heights, weights, build numbers, \
         hairstyle specifics, and 'NOT ...' clauses) — never dilute quantitative constraints into vague words like 'slim'. \
         Keep negative_prompt concise or empty unless explicit exclusion helps."
    } else if is_z_image_turbo {
        "Target model: Z-Image-Turbo (fast photorealistic/editorial image diffusion). \
         Write crisp, concrete visual prose covering subject details, composition/framing, lighting direction, material textures, \
         color palette, and lens depth. Avoid cliché tag-spam ('masterpiece, 8k, trending on artstation'). \
         Keep negative_prompt as an empty string \"\" unless explicit exclusion is needed."
    } else {
        "Target model: High-fidelity image diffusion. \
         Write vivid, concrete visual prose covering subject, composition, lighting, textures, color grading, and atmosphere. \
         Avoid cliché tag-spam. Include a brief negative_prompt for unwanted visual artifacts."
    };

    let ref_guidance = if has_reference_image {
        if modality == "video" {
            "A reference first-frame image is provided: focus on smooth motion, camera movement, lighting change, and sound/action \
             evolving naturally from that reference frame without contradicting its identity or layout."
        } else {
            "Reference image(s) are provided: preserve all <Picture 1>, <Picture 2>, ... tags and subject identity accurately. \
             Keep face/identity anchored strictly to the primary portrait reference (<Picture 1>); if a secondary reference is used for pose or \
             composition, explicitly state to borrow ONLY pose/framing and ignore any face or identity in that secondary image. \
             Preserve all quantitative physical constraints and explicit 'NOT ...' exclusions verbatim."
        }
    } else {
        ""
    };

    let lang_guidance = match language.map(|l| l.trim().to_ascii_lowercase()) {
        Some(ref l) if l.starts_with("zh") => {
            "Write enhanced_prompt in the same language as the user's input (Chinese if input is Chinese, English if input is English)."
        }
        Some(ref l) if l.starts_with("en") => "Write enhanced_prompt in natural, vivid English.",
        _ => "Match the language of the user's input prompt.",
    };

    format!(
        "You are an expert generative media prompt engineer.\n\
         {model_guidance}\n\
         {ref_guidance}\n\
         {lang_guidance}\n\
         Keep enhanced_prompt concise (60-140 words or equivalent Chinese characters) and faithful to the user's intent.\n\
         Output STRICTLY a single JSON object with keys \"enhanced_prompt\" and \"negative_prompt\" (strings), with no markdown fences or extra commentary."
    )
}

pub(crate) fn parse_enhanced_prompt_response(raw: &str, fallback_prompt: &str) -> (String, String) {
    let cleaned = strip_think_and_fences(raw);

    if let Some(val) = parse_embedded_json(cleaned)
        && let Some(enhanced) = val
            .get("enhanced_prompt")
            .or_else(|| val.get("prompt"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let negative = val
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        return (enhanced.to_string(), negative);
    }

    let plain = cleaned.trim_matches('"').trim();
    if plain.is_empty() {
        (fallback_prompt.to_string(), String::new())
    } else {
        (plain.to_string(), String::new())
    }
}

pub(crate) fn is_instrumental_hint(vocal: Option<&str>, idea: &str) -> bool {
    let matches_kw = |s: &str| {
        let low = s.to_ascii_lowercase();
        low.contains("instrumental")
            || low.contains("no vocal")
            || low.contains("no vocals")
            || s.contains("纯音乐")
            || s.contains("无人声")
            || s.contains("器乐")
    };
    if let Some(v) = vocal {
        return matches_kw(v);
    }
    matches_kw(idea)
}

pub(crate) fn build_music_songwriter_system(
    language: Option<&str>,
    instrumental_hint: bool,
) -> String {
    let lang_rule = match language.map(|l| l.trim().to_ascii_lowercase()) {
        Some(ref l) if l.starts_with("zh") => {
            "Write `prompt` as a cohesive, vivid music-production style description (English or concise bilingual studio tags covering genre, instruments, rhythm/BPM feel, vocal timbre, and mix atmosphere). Write `lyrics` in natural, singable Mandarin Chinese (or Cantonese if requested in vocal/idea)."
        }
        Some(ref l) if l.starts_with("en") => {
            "Write `prompt` as a cohesive English music-production style description covering genre, instrumentation, tempo/BPM feel, vocal tone, and production texture. Write `lyrics` in natural, singable English."
        }
        _ => {
            "Write `prompt` as a cohesive music-production style description covering genre, instrumentation, tempo/BPM feel, vocal tone, and mix texture. Match `lyrics` language to the user's idea (Chinese if Chinese, English if English)."
        }
    };
    let structure_rule = if instrumental_hint {
        "This track is INSTRUMENTAL: set \"instrumental\": true and \"lyrics\": \"\", focusing `prompt` on rich instrumental arrangement, melody lead, rhythm, dynamics, and sonic space."
    } else {
        "Set \"instrumental\": false and craft complete, singable structured `lyrics` using section markers `[Intro]`, `[Verse]`, `[Chorus]`, `[Bridge]`, and `[Outro]` with natural phrasing and rhythm."
    };

    format!(
        "You are an expert AI music producer and songwriter crafting inputs for neural music generation.\n\
         {lang_rule}\n\
         {structure_rule}\n\
         Choose \"duration_sec\" as either 30 or 60 (prefer 60 for full multi-section songs with lyrics, 30 for short instrumental loops).\n\
         Output STRICTLY a single JSON object with keys \"prompt\" (string), \"lyrics\" (string), \"duration_sec\" (30 or 60), and \"instrumental\" (boolean), with no markdown fences or extra commentary."
    )
}

pub(crate) fn parse_music_prompt_response(
    raw: &str,
    fallback_style: &str,
    instrumental_hint: bool,
) -> (String, String, u32, bool) {
    let cleaned = strip_think_and_fences(raw);

    let normalize_duration = |raw_dur: Option<u64>, instrumental: bool, has_lyrics: bool| -> u32 {
        match raw_dur {
            Some(d) if d <= 45 => 30,
            Some(_) => 60,
            None => {
                if !instrumental && has_lyrics {
                    60
                } else {
                    30
                }
            }
        }
    };

    if let Some(val) = parse_embedded_json(cleaned)
        && let Some(prompt) = val
            .get("prompt")
            .or_else(|| val.get("style"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let raw_lyrics = val
            .get("lyrics")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let instrumental = val
            .get("instrumental")
            .and_then(|v| v.as_bool())
            .unwrap_or(instrumental_hint || raw_lyrics.is_empty());
        let lyrics = if instrumental {
            String::new()
        } else {
            raw_lyrics
        };
        let raw_dur = val
            .get("duration_sec")
            .or_else(|| val.get("duration"))
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.round() as u64)));
        let duration_sec = normalize_duration(raw_dur, instrumental, !lyrics.is_empty());
        return (prompt.to_string(), lyrics, duration_sec, instrumental);
    }

    let plain = cleaned.trim_matches('"').trim();
    if instrumental_hint {
        let style = if plain.is_empty() {
            fallback_style.to_string()
        } else {
            plain.to_string()
        };
        (style, String::new(), 30, true)
    } else if plain.contains("[Verse") || plain.contains("[Chorus") {
        (fallback_style.to_string(), plain.to_string(), 60, false)
    } else {
        let style = if plain.is_empty() {
            fallback_style.to_string()
        } else {
            plain.to_string()
        };
        (style, String::new(), 30, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noctq_v4_enhancer_uses_natural_prose_and_negative_prompt() {
        let sys = build_prompt_enhancer_system("image", Some("wsl/noctq-v4"), true, Some("en"));
        assert!(sys.contains("NoctQ V4"));
        assert!(sys.contains("Qwen-Image-2.1"));
        assert!(sys.contains("Booru"));
        assert!(sys.contains("negative_prompt"));
    }

    #[test]
    fn h3_image_enhancer_preserves_quantitative_constraints_and_pose_isolation() {
        let sys =
            build_prompt_enhancer_system("image", Some("wsl/minimax-h3-image"), true, Some("en"));
        assert!(sys.contains("MiniMax-H3-Image"));
        assert!(sys.contains("quantitative physical constraint"));
        assert!(sys.contains("borrow ONLY pose/framing"));
        assert!(sys.contains("<Picture 1>"));
    }
}
