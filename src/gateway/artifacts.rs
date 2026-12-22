use std::collections::{BTreeMap, HashMap};
use std::io::SeekFrom;
use std::path::{Path as StdPath, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::process::Command;
use tokio_util::io::ReaderStream;
use uuid::Uuid;

use super::AppState;
use super::auth::{check_access, cors_headers, json_error};

#[derive(Deserialize)]
pub(crate) struct ArtifactQuery {
    format: Option<String>,
    thumb: Option<String>,
}

const MAX_REF_IMAGE_BYTES: u64 = 32 * 1024 * 1024;

fn is_truthy_param(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

pub(crate) fn is_thumbnailable_media_filename(filename: &str) -> bool {
    let Some(ext) = filename_ext_lower(filename) else {
        return false;
    };
    matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "mp4" | "webm" | "mov" | "mkv"
    )
}

fn sanitize_thumb_stem(filename: &str) -> String {
    let stem = StdPath::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("artifact");
    let safe: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = safe.trim_matches('_');
    if trimmed.is_empty() {
        "artifact".to_string()
    } else {
        trimmed.to_string()
    }
}

async fn is_nonempty_jpeg(path: &StdPath) -> bool {
    let Ok(mut file) = tokio::fs::File::open(path).await else {
        return false;
    };
    let mut head = [0u8; 3];
    file.read_exact(&mut head).await.is_ok() && has_valid_media_magic("jpg", &head)
}

async fn generate_image_thumb(canon_src: &StdPath, tmp: &StdPath) -> Result<(), String> {
    if StdPath::new("/usr/bin/sips").is_file() {
        let out = Command::new("/usr/bin/sips")
            .args([
                "-s",
                "format",
                "jpeg",
                "-s",
                "formatOptions",
                "78",
                "-Z",
                "512",
            ])
            .arg(canon_src)
            .arg("--out")
            .arg(tmp)
            .output()
            .await;
        if let Ok(o) = out
            && o.status.success()
            && is_nonempty_jpeg(tmp).await
        {
            return Ok(());
        }
        let _ = tokio::fs::remove_file(tmp).await;
    }

    let out = Command::new(resolve_ffmpeg_bin())
        .args(["-y", "-v", "error", "-i"])
        .arg(canon_src)
        .args([
            "-frames:v",
            "1",
            "-vf",
            "scale='min(512,iw)':'min(512,ih)':force_original_aspect_ratio=decrease",
            "-q:v",
            "4",
        ])
        .arg(tmp)
        .output()
        .await
        .map_err(|err| format!("failed to spawn ffmpeg for image thumbnail: {err}"))?;
    if out.status.success() && is_nonempty_jpeg(tmp).await {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let _ = tokio::fs::remove_file(tmp).await;
    Err(format!("ffmpeg image thumbnail failed: {stderr}"))
}

async fn generate_video_thumb(canon_src: &StdPath, tmp: &StdPath) -> Result<(), String> {
    let ffmpeg = resolve_ffmpeg_bin();
    for seek in ["0.2", "0"] {
        let out = Command::new(ffmpeg)
            .args(["-y", "-v", "error", "-ss", seek, "-i"])
            .arg(canon_src)
            .args([
                "-frames:v",
                "1",
                "-vf",
                "scale='min(512,iw)':-2",
                "-q:v",
                "4",
            ])
            .arg(tmp)
            .output()
            .await;
        match out {
            Ok(o) if o.status.success() && is_nonempty_jpeg(tmp).await => {
                return Ok(());
            }
            Ok(_) | Err(_) => {
                let _ = tokio::fs::remove_file(tmp).await;
            }
        }
    }
    Err("ffmpeg video poster thumbnail failed".to_string())
}

/// Lazily generate and cache a dot-prefixed `.thumb-{safe_stem}.jpg` thumbnail inside `job_dir`,
/// protected by singleflight lock in `AppState::transcode_locks`.
async fn ensure_artifact_thumbnail(
    state: &AppState,
    job_id: &str,
    filename: &str,
    canon_src: &StdPath,
    job_dir: &StdPath,
) -> Result<PathBuf, String> {
    let src_ext = canon_src
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let is_image = matches!(src_ext.as_str(), "png" | "jpg" | "jpeg" | "webp");
    let is_video = matches!(src_ext.as_str(), "mp4" | "webm" | "mov" | "mkv");
    if !is_image && !is_video {
        return Err(format!("thumbnails unsupported for '.{src_ext}'"));
    }

    let safe_stem = sanitize_thumb_stem(filename);
    let cached = job_dir.join(format!(".thumb-{safe_stem}.jpg"));
    if is_nonempty_jpeg(&cached).await {
        return Ok(cached);
    }

    let lock = {
        let mut locks = state.transcode_locks.lock();
        locks.retain(|_, v| Arc::strong_count(v) > 1);
        Arc::clone(
            locks
                .entry((job_id.to_string(), filename.to_string(), "thumb"))
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
        )
    };
    let _flight_guard = lock.lock().await;
    if is_nonempty_jpeg(&cached).await {
        return Ok(cached);
    }

    let tmp = job_dir.join(format!(
        ".tmp-thumb-{}.jpg",
        &Uuid::new_v4().to_string()[..8]
    ));
    let gen_res = if is_image {
        generate_image_thumb(canon_src, &tmp).await
    } else {
        generate_video_thumb(canon_src, &tmp).await
    };
    if let Err(err) = gen_res {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(err);
    }
    if let Err(err) = tokio::fs::rename(&tmp, &cached).await {
        let _ = tokio::fs::remove_file(&tmp).await;
        if !is_nonempty_jpeg(&cached).await {
            return Err(format!("failed to commit thumbnail cache: {err}"));
        }
    }
    Ok(cached)
}

enum ByteRangeParse {
    None,
    Valid(u64, u64),
    Unsatisfiable,
}

fn parse_single_byte_range(headers: &HeaderMap, total_len: u64) -> ByteRangeParse {
    let Some(raw) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) else {
        return ByteRangeParse::None;
    };
    let trimmed = raw.trim();
    let Some(spec) = trimmed
        .strip_prefix("bytes=")
        .or_else(|| trimmed.strip_prefix("BYTES="))
    else {
        return ByteRangeParse::None;
    };
    if spec.contains(',') {
        return ByteRangeParse::None;
    }
    let Some((start_s, end_s)) = spec.trim().split_once('-') else {
        return ByteRangeParse::Unsatisfiable;
    };
    if total_len == 0 {
        return ByteRangeParse::Unsatisfiable;
    }
    let start_s = start_s.trim();
    let end_s = end_s.trim();
    if start_s.is_empty() {
        let Ok(suffix) = end_s.parse::<u64>() else {
            return ByteRangeParse::Unsatisfiable;
        };
        if suffix == 0 {
            return ByteRangeParse::Unsatisfiable;
        }
        let start = total_len.saturating_sub(suffix);
        return ByteRangeParse::Valid(start, total_len - 1);
    }
    let Ok(start) = start_s.parse::<u64>() else {
        return ByteRangeParse::Unsatisfiable;
    };
    if start >= total_len {
        return ByteRangeParse::Unsatisfiable;
    }
    let end = if end_s.is_empty() {
        total_len - 1
    } else {
        let Ok(e) = end_s.parse::<u64>() else {
            return ByteRangeParse::Unsatisfiable;
        };
        if e < start {
            return ByteRangeParse::Unsatisfiable;
        }
        e.min(total_len - 1)
    };
    ByteRangeParse::Valid(start, end)
}

pub(crate) async fn serve_file_streaming(
    path: &StdPath,
    content_type: Option<HeaderValue>,
    content_disposition: Option<HeaderValue>,
    req_headers: &HeaderMap,
) -> Response {
    let Ok(mut file) = tokio::fs::File::open(path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(meta) = file.metadata().await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let total_len = meta.len();

    match parse_single_byte_range(req_headers, total_len) {
        ByteRangeParse::Unsatisfiable => {
            let mut resp = StatusCode::RANGE_NOT_SATISFIABLE.into_response();
            if let Ok(hv) = HeaderValue::from_str(&format!("bytes */{total_len}")) {
                resp.headers_mut().insert(header::CONTENT_RANGE, hv);
            }
            resp.headers_mut()
                .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            cors_headers(req_headers, resp.headers_mut());
            resp
        }
        ByteRangeParse::Valid(start, end) => {
            if file.seek(SeekFrom::Start(start)).await.is_err() {
                return StatusCode::INTERNAL_SERVER_ERROR.into_response();
            }
            let chunk_len = end - start + 1;
            let stream = ReaderStream::with_capacity(file.take(chunk_len), 64 * 1024);
            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
            if let Some(ct) = content_type {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            if let Some(cd) = content_disposition {
                resp.headers_mut().insert(header::CONTENT_DISPOSITION, cd);
            }
            resp.headers_mut()
                .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            if let Ok(hv) = HeaderValue::from_str(&format!("bytes {start}-{end}/{total_len}")) {
                resp.headers_mut().insert(header::CONTENT_RANGE, hv);
            }
            if let Ok(hv) = HeaderValue::from_str(&chunk_len.to_string()) {
                resp.headers_mut().insert(header::CONTENT_LENGTH, hv);
            }
            cors_headers(req_headers, resp.headers_mut());
            resp
        }
        ByteRangeParse::None => {
            let stream = ReaderStream::with_capacity(file, 64 * 1024);
            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = StatusCode::OK;
            if let Some(ct) = content_type {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            if let Some(cd) = content_disposition {
                resp.headers_mut().insert(header::CONTENT_DISPOSITION, cd);
            }
            resp.headers_mut()
                .insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            if let Ok(hv) = HeaderValue::from_str(&total_len.to_string()) {
                resp.headers_mut().insert(header::CONTENT_LENGTH, hv);
            }
            cors_headers(req_headers, resp.headers_mut());
            resp
        }
    }
}

/// Transcode an audio file in-place into a cached sibling with the requested `AudioExportFormat`,
/// protected by singleflight lock on `(cache_scope, stem, ext)`.
pub(crate) async fn ensure_transcoded_audio(
    state: &AppState,
    cache_scope: &str,
    canon_src: &StdPath,
    target_dir: &StdPath,
    fmt: AudioExportFormat,
) -> Result<PathBuf, String> {
    let src_ext = canon_src
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if src_ext == fmt.ext() {
        return Ok(canon_src.to_path_buf());
    }
    let stem = canon_src
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("audio");
    let cached = target_dir.join(format!("{stem}.{}", fmt.ext()));
    if tokio::fs::try_exists(&cached).await.unwrap_or(false) {
        return Ok(cached);
    }

    let lock = {
        let mut locks = state.transcode_locks.lock();
        locks.retain(|_, v| Arc::strong_count(v) > 1);
        Arc::clone(
            locks
                .entry((cache_scope.to_string(), stem.to_string(), fmt.ext()))
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
        )
    };
    let _flight_guard = lock.lock().await;
    if tokio::fs::try_exists(&cached).await.unwrap_or(false) {
        return Ok(cached);
    }

    let tmp = target_dir.join(format!(
        ".transcode-{}.{}",
        &Uuid::new_v4().to_string()[..8],
        fmt.ext()
    ));
    let mut cmd = Command::new(resolve_ffmpeg_bin());
    cmd.args(["-y", "-v", "error", "-i"])
        .arg(canon_src)
        .args(fmt.ffmpeg_codec_args())
        .arg(&tmp);
    let out = match cmd.output().await {
        Ok(o) => o,
        Err(err) => {
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(format!("failed to spawn ffmpeg: {err}"));
        }
    };
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(format!("ffmpeg transcode failed: {stderr}"));
    }
    if let Err(err) = tokio::fs::rename(&tmp, &cached).await {
        let _ = tokio::fs::remove_file(&tmp).await;
        if !tokio::fs::try_exists(&cached).await.unwrap_or(false) {
            return Err(format!("failed to commit transcoded audio: {err}"));
        }
    }
    Ok(cached)
}

pub(crate) async fn api_serve_artifact(
    State(state): State<Arc<AppState>>,
    Path((job_id, filename)): Path<(String, String)>,
    Query(q): Query<ArtifactQuery>,
    headers: HeaderMap,
) -> Response {
    if !check_access(&state, &headers) {
        return json_error(&headers, StatusCode::UNAUTHORIZED, "unauthorized");
    }
    if job_id.is_empty()
        || filename.is_empty()
        || job_id.contains("..")
        || job_id.contains('/')
        || job_id.contains('\\')
        || filename.contains("..")
        || filename.contains('/')
        || filename.contains('\\')
    {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let job_dir = state.outputs_dir.join(&job_id);
    let src_path = job_dir.join(&filename);
    let Ok(canon_root) = tokio::fs::canonicalize(&state.outputs_dir).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(canon_src) = tokio::fs::canonicalize(&src_path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let is_regular_file = tokio::fs::metadata(&canon_src)
        .await
        .map(|m| m.is_file())
        .unwrap_or(false);
    if !canon_src.starts_with(&canon_root) || !is_regular_file {
        return StatusCode::FORBIDDEN.into_response();
    }

    if let Some(raw_fmt) = q.format.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let Some(fmt) = AudioExportFormat::parse(raw_fmt) else {
            return json_error(
                &headers,
                StatusCode::BAD_REQUEST,
                format!("unsupported format '{raw_fmt}'; allowed: flac, mp3, m4a, wav"),
            );
        };
        let src_ext = canon_src
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if !matches!(
            src_ext.as_str(),
            "wav" | "flac" | "mp3" | "m4a" | "ogg" | "aac"
        ) {
            return json_error(
                &headers,
                StatusCode::BAD_REQUEST,
                "audio format transcode is only supported for audio artifacts",
            );
        }

        let target_path =
            match ensure_transcoded_audio(&state, &job_id, &canon_src, &job_dir, fmt).await {
                Ok(p) => p,
                Err(msg) => return json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, msg),
            };

        let safe_stem: String = job_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        let dl_name = if safe_stem.is_empty() {
            format!("audio.{}", fmt.ext())
        } else {
            format!("{safe_stem}.{}", fmt.ext())
        };
        let disposition =
            HeaderValue::from_str(&format!("attachment; filename=\"{dl_name}\"")).ok();
        return serve_file_streaming(
            &target_path,
            Some(HeaderValue::from_static(fmt.mime())),
            disposition,
            &headers,
        )
        .await;
    }

    if is_truthy_param(q.thumb.as_deref()) {
        match ensure_artifact_thumbnail(&state, &job_id, &filename, &canon_src, &job_dir).await {
            Ok(thumb_path) => {
                let mut resp = serve_file_streaming(
                    &thumb_path,
                    Some(HeaderValue::from_static("image/jpeg")),
                    None,
                    &headers,
                )
                .await;
                if resp.status().is_success() || resp.status() == StatusCode::PARTIAL_CONTENT {
                    resp.headers_mut().insert(
                        header::CACHE_CONTROL,
                        HeaderValue::from_static("private, max-age=86400"),
                    );
                }
                return resp;
            }
            Err(err) => {
                tracing::debug!(
                    job_id = %job_id,
                    filename = %filename,
                    error = %err,
                    "thumbnail unavailable; falling back to original artifact"
                );
            }
        }
    }

    let mime = mime_guess::from_path(&canon_src).first_or_octet_stream();
    serve_file_streaming(
        &canon_src,
        HeaderValue::from_str(mime.as_ref()).ok(),
        None,
        &headers,
    )
    .await
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AudioExportFormat {
    Wav,
    Flac,
    Mp3,
    M4a,
}

impl AudioExportFormat {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wav" => Some(Self::Wav),
            "flac" => Some(Self::Flac),
            "mp3" => Some(Self::Mp3),
            "m4a" => Some(Self::M4a),
            _ => None,
        }
    }

    pub(crate) fn ext(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
            Self::M4a => "m4a",
        }
    }

    pub(crate) fn mime(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Flac => "audio/flac",
            Self::Mp3 => "audio/mpeg",
            Self::M4a => "audio/mp4",
        }
    }

    pub(crate) fn ffmpeg_codec_args(self) -> &'static [&'static str] {
        match self {
            Self::Flac => &["-c:a", "flac", "-compression_level", "5"],
            Self::Mp3 => &["-c:a", "libmp3lame", "-b:a", "320k"],
            Self::M4a => &["-c:a", "aac", "-b:a", "256k"],
            Self::Wav => &["-c:a", "pcm_s16le"],
        }
    }
}

pub(crate) fn resolve_ffmpeg_bin() -> &'static str {
    for candidate in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
        if StdPath::new(candidate).is_file() {
            return candidate;
        }
    }
    "ffmpeg"
}

/// Extract the final filename component from a filename, path, or URL (stripping query/fragment).
fn artifact_basename(raw: &str) -> &str {
    let without_frag = raw.split('#').next().unwrap_or(raw);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    without_query
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(without_query)
}

/// Returns true for hidden/temp files, reference/input images, previews, thumbnails, metadata, and scripts
/// that must never be selected as a job's primary media artifact.
pub(crate) fn is_excluded_artifact_filename(name: &str) -> bool {
    let base = artifact_basename(name);
    if base.is_empty() || base.starts_with('.') {
        return true;
    }
    let low = base.to_ascii_lowercase();
    if matches!(low.as_str(), "metadata.json" | "workflow.py") {
        return true;
    }
    const EXCLUDED_PREFIXES: &[&str] = &[
        "ref.",
        "ref_",
        "first_frame.",
        "first_frame_",
        "last_frame.",
        "last_frame_",
        "pose.",
        "pose_",
        "char_",
        "preview.",
        "preview_",
        "thumb.",
        "thumb_",
        "poster.",
        "poster_",
    ];
    EXCLUDED_PREFIXES.iter().any(|p| low.starts_with(p))
}

fn video_ext_rank(ext: &str) -> Option<u8> {
    match ext {
        "mp4" | "webm" => Some(0),
        "mov" | "mkv" => Some(1),
        _ => None,
    }
}

fn image_ext_rank(ext: &str) -> Option<u8> {
    match ext {
        "png" | "jpg" | "jpeg" | "webp" => Some(0),
        "gif" => Some(1),
        _ => None,
    }
}

fn audio_ext_rank(ext: &str) -> Option<u8> {
    match ext {
        "wav" => Some(0),
        "flac" => Some(1),
        "m4a" => Some(2),
        "mp3" | "ogg" | "aac" => Some(3),
        _ => None,
    }
}

fn filename_ext_lower(name: &str) -> Option<String> {
    let base = artifact_basename(name);
    StdPath::new(base)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
}

/// Returns true when the filename has a recognized video, image, or audio media extension.
pub(crate) fn is_recognized_media_filename(filename: &str) -> bool {
    let Some(ext) = filename_ext_lower(filename) else {
        return false;
    };
    video_ext_rank(&ext).is_some()
        || image_ext_rank(&ext).is_some()
        || audio_ext_rank(&ext).is_some()
}

/// Compute modality-aware primary media rank (lower is better), or `None` if ineligible.
///
/// - `video`: ONLY video (`.mp4/.webm` > `.mov/.mkv`).
/// - `image`: ONLY image (`.png/.jpg/.jpeg/.webp` > `.gif`).
/// - `music` | `tts` | `voice`: ONLY audio (`.wav` > `.flac` > `.m4a` > `.mp3/.ogg/.aac`);
///   never picks a sibling `cover.png`.
/// - `chat` | `vision` | `asr` | `sync` | `download`: no primary media (`None`).
/// - `workflow` / empty / unknown: video > image > `.wav` > `.flac` > `.m4a` > `.mp3/.ogg/.aac`.
pub(crate) fn media_rank_for_modality(modality: &str, filename: &str) -> Option<u8> {
    if is_excluded_artifact_filename(filename) {
        return None;
    }
    let ext = filename_ext_lower(filename)?;
    match modality.trim().to_ascii_lowercase().as_str() {
        "video" => video_ext_rank(&ext),
        "image" => image_ext_rank(&ext),
        "music" | "tts" | "voice" => audio_ext_rank(&ext),
        "chat" | "vision" | "asr" | "sync" | "download" => None,
        _ => video_ext_rank(&ext)
            .or_else(|| image_ext_rank(&ext).map(|r| r + 2))
            .or_else(|| audio_ext_rank(&ext).map(|r| r + 4)),
    }
}

/// Deterministically select a single primary media filename for `modality` from a list of entries.
/// Never falls back to `metadata.json`, `workflow.py`, reference/preview files, or `entries.first()`.
pub(crate) fn pick_primary_media_file_for_modality(
    modality: &str,
    entries: &[String],
) -> Option<String> {
    let mut best: Option<(u8, &String)> = None;
    for name in entries {
        let Some(rank) = media_rank_for_modality(modality, name) else {
            continue;
        };
        match best {
            None => best = Some((rank, name)),
            Some((cur_rank, cur_name))
                if rank < cur_rank || (rank == cur_rank && name < cur_name) =>
            {
                best = Some((rank, name));
            }
            _ => {}
        }
    }
    best.map(|(_, n)| n.clone())
}

/// Backwards-compatible wrapper selecting primary media using generic modality ranking.
#[allow(dead_code)]
pub(crate) fn pick_primary_media_file(entries: &[String]) -> Option<String> {
    pick_primary_media_file_for_modality("", entries)
}

/// Deterministically select the primary media URL from a list of artifact URLs/paths for `modality`.
/// Never falls back to `urls.first()` or `metadata.json`.
pub(crate) fn pick_primary_media_url(modality: &str, urls: &[String]) -> Option<String> {
    let mut best: Option<(u8, &str, &String)> = None;
    for url in urls {
        let base = artifact_basename(url);
        let Some(rank) = media_rank_for_modality(modality, base) else {
            continue;
        };
        match best {
            None => best = Some((rank, base, url)),
            Some((cur_rank, cur_base, cur_url))
                if rank < cur_rank
                    || (rank == cur_rank
                        && (base < cur_base || (base == cur_base && url < cur_url))) =>
            {
                best = Some((rank, base, url));
            }
            _ => {}
        }
    }
    best.map(|(_, _, u)| u.clone())
}

fn has_valid_media_magic(ext: &str, header: &[u8]) -> bool {
    if header.is_empty() {
        return false;
    }
    match ext {
        "png" => header.len() >= 8 && &header[..8] == b"\x89PNG\r\n\x1a\n",
        "jpg" | "jpeg" => header.len() >= 3 && header[..3] == [0xFF, 0xD8, 0xFF],
        "webp" => header.len() >= 12 && &header[..4] == b"RIFF" && &header[8..12] == b"WEBP",
        "gif" => header.len() >= 6 && (&header[..6] == b"GIF87a" || &header[..6] == b"GIF89a"),
        "wav" => {
            header.len() >= 12
                && (&header[..4] == b"RIFF" || &header[..4] == b"RF64")
                && &header[8..12] == b"WAVE"
        }
        "flac" => header.len() >= 4 && &header[..4] == b"fLaC",
        "mp4" | "mov" | "m4a" => {
            header.len() >= 8
                && matches!(
                    &header[4..8],
                    b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free"
                )
        }
        "webm" | "mkv" => header.len() >= 4 && header[..4] == [0x1A, 0x45, 0xDF, 0xA3],
        "mp3" => {
            (header.len() >= 3 && &header[..3] == b"ID3")
                || (header.len() >= 2 && header[0] == 0xFF && (header[1] & 0xE0) == 0xE0)
        }
        "ogg" => header.len() >= 4 && &header[..4] == b"OggS",
        "aac" => {
            (header.len() >= 2 && header[0] == 0xFF && (header[1] & 0xF0) == 0xF0)
                || (header.len() >= 3 && &header[..3] == b"ID3")
                || (header.len() >= 8 && &header[4..8] == b"ftyp")
        }
        _ => true,
    }
}

/// Lightweight in-memory media byte sanity check (non-empty + magic header match for known formats).
pub(crate) fn is_valid_media_bytes(filename: &str, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let Some(ext) = filename_ext_lower(filename) else {
        return true;
    };
    let head = &bytes[..bytes.len().min(16)];
    has_valid_media_magic(&ext, head)
}

/// Lightweight file sanity check: exists, regular file, size > 0, and magic-byte header validation
/// for PNG/JPEG/WEBP/GIF/WAV/FLAC/MP4/MOV/M4A/WEBM/MKV/MP3/OGG/AAC.
/// Returns the observed `(mtime, len)` signature when valid.
fn validate_media_file_sig(path: &StdPath) -> Option<(Option<SystemTime>, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    let sig = (meta.modified().ok(), meta.len());
    let Some(ext) = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
    else {
        return Some(sig);
    };
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = [0u8; 16];
    let mut read_total = 0usize;
    while read_total < buf.len() {
        match std::io::Read::read(&mut file, &mut buf[read_total..]) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(_) => return None,
        }
    }
    if has_valid_media_magic(&ext, &buf[..read_total]) {
        Some(sig)
    } else {
        None
    }
}

/// Lightweight file sanity check: exists, regular file, size > 0, and magic-byte header validation
/// for PNG/JPEG/WEBP/GIF/WAV/FLAC/MP4/MOV/M4A/WEBM/MKV/MP3/OGG/AAC.
pub(crate) fn is_valid_media_file(path: &StdPath) -> bool {
    validate_media_file_sig(path).is_some()
}

/// Inspect `dir` read-only and select the highest-ranked valid primary media file for `modality`,
/// returning its filename together with the observed `(mtime, len)` signature.
/// Rejects 0-byte, truncated, or header-corrupted media files.
fn pick_valid_primary_media_file_with_sig(
    modality: &str,
    dir: &StdPath,
) -> Option<(String, Option<SystemTime>, u64)> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut candidates: Vec<(u8, String)> = Vec::new();
    for entry in entries.flatten() {
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(ToString::to_string) else {
            continue;
        };
        if let Some(rank) = media_rank_for_modality(modality, &name) {
            candidates.push((rank, name));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    candidates.into_iter().find_map(|(_, name)| {
        let (mtime, len) = validate_media_file_sig(&dir.join(&name))?;
        Some((name, mtime, len))
    })
}

/// Inspect `dir` read-only and select the highest-ranked valid primary media file for `modality`.
/// Rejects 0-byte, truncated, or header-corrupted media files.
pub(crate) fn pick_valid_primary_media_file(modality: &str, dir: &StdPath) -> Option<String> {
    pick_valid_primary_media_file_with_sig(modality, dir).map(|(name, _, _)| name)
}

/// Collect ordered `/api/artifacts/{job_id}/{file}` URLs and the single primary media URL (if any)
/// from `dir`. Places the valid primary media URL at index 0, followed by remaining non-hidden
/// outputs (omitting `workflow.py`, hidden temp files, and corrupt/empty media files).
pub(crate) fn collect_job_artifacts(
    job_id: &str,
    modality: &str,
    dir: &StdPath,
) -> (Vec<String>, Option<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (Vec::new(), None);
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
        .filter_map(|e| e.file_name().to_str().map(ToString::to_string))
        .filter(|n| !n.starts_with('.') && !n.eq_ignore_ascii_case("workflow.py"))
        .filter(|n| {
            // Drop corrupt/0-byte recognized media files so they are never published as valid outputs.
            if is_recognized_media_filename(n) {
                is_valid_media_file(&dir.join(n))
            } else {
                true
            }
        })
        .collect();
    names.sort();

    let primary_name = pick_primary_media_file_for_modality(modality, &names);
    let primary_url = primary_name
        .as_ref()
        .map(|n| format!("/api/artifacts/{job_id}/{n}"));

    let mut urls = Vec::with_capacity(names.len());
    if let Some(ref p_url) = primary_url {
        urls.push(p_url.clone());
    }
    for name in names {
        if primary_name.as_deref() == Some(name.as_str()) {
            continue;
        }
        urls.push(format!("/api/artifacts/{job_id}/{name}"));
    }
    (urls, primary_url)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedLegacyArtifact {
    pub artifact_path: Option<String>,
    pub primary_filename: Option<String>,
    pub artifact_missing: bool,
}

fn is_strict_media_modality(modality: &str) -> bool {
    matches!(
        modality.trim().to_ascii_lowercase().as_str(),
        "image" | "video" | "music" | "tts" | "voice"
    )
}

fn is_non_media_modality(modality: &str) -> bool {
    matches!(
        modality.trim().to_ascii_lowercase().as_str(),
        "chat" | "vision" | "asr" | "sync" | "download"
    )
}

fn is_safe_path_segment(s: &str) -> bool {
    !s.is_empty() && !s.contains("..") && !s.contains('/') && !s.contains('\\')
}

/// Strictly resolve an original artifact inside `outputs_dir/{job_id}` for cross-modal chaining.
/// Rejects path traversal (`..`, `/`, `\`), dot-prefixed derived files (`.thumb-*`), symlinks
/// escaping `outputs_dir`, wrong-modality files, and corrupt/empty files. Never substitutes `.thumb-*`.
pub(crate) async fn resolve_artifact_file_strict(
    outputs_dir: &StdPath,
    job_id: &str,
    filename_opt: Option<&str>,
    expected_role: &str,
) -> Result<PathBuf, (StatusCode, String)> {
    if !is_safe_path_segment(job_id) || job_id.starts_with('.') || job_id.contains('\0') {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("invalid artifact job_id '{job_id}'"),
        ));
    }
    let role_trimmed = expected_role.trim().to_ascii_lowercase();
    let role = if role_trimmed.is_empty() {
        "image"
    } else {
        role_trimmed.as_str()
    };
    if !matches!(role, "image" | "last_frame") {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "unsupported ref_artifact role '{expected_role}'; expected 'image' or 'last_frame'"
            ),
        ));
    }

    let explicit_filename = filename_opt.map(str::trim).filter(|s| !s.is_empty());
    if let Some(fname) = explicit_filename {
        if !is_safe_path_segment(fname) || fname.contains('\0') {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("invalid artifact filename '{fname}'"),
            ));
        }
        if fname.starts_with('.') {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "hidden or thumbnail artifact '{fname}' cannot be used as a reference source"
                ),
            ));
        }
    }

    let canon_root = tokio::fs::canonicalize(outputs_dir).await.map_err(|_| {
        (
            StatusCode::NOT_FOUND,
            format!("artifact job '{job_id}' not found"),
        )
    })?;
    let canon_job_dir = tokio::fs::canonicalize(outputs_dir.join(job_id))
        .await
        .map_err(|_| {
            (
                StatusCode::NOT_FOUND,
                format!("artifact job '{job_id}' not found"),
            )
        })?;
    if !canon_job_dir.starts_with(&canon_root) || canon_job_dir == canon_root {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("artifact job '{job_id}' escapes outputs directory"),
        ));
    }
    if !tokio::fs::metadata(&canon_job_dir)
        .await
        .map(|m| m.is_dir())
        .unwrap_or(false)
    {
        return Err((
            StatusCode::NOT_FOUND,
            format!("artifact job '{job_id}' directory not found"),
        ));
    }

    if let Some(fname) = explicit_filename {
        let canon_src = tokio::fs::canonicalize(canon_job_dir.join(fname))
            .await
            .map_err(|_| {
                (
                    StatusCode::NOT_FOUND,
                    format!("artifact '{job_id}/{fname}' not found"),
                )
            })?;
        if !canon_src.starts_with(&canon_job_dir) {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("artifact '{job_id}/{fname}' escapes job directory"),
            ));
        }
        if !tokio::fs::metadata(&canon_src)
            .await
            .map(|m| m.is_file())
            .unwrap_or(false)
        {
            return Err((
                StatusCode::NOT_FOUND,
                format!("artifact '{job_id}/{fname}' is not a regular file"),
            ));
        }
        let ext = filename_ext_lower(fname).unwrap_or_default();
        if role == "last_frame" {
            if video_ext_rank(&ext).is_none() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("role 'last_frame' requires a video artifact, got '{fname}'"),
                ));
            }
        } else if image_ext_rank(&ext).is_none() {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("role 'image' requires an image artifact, got '{fname}'"),
            ));
        }
        let check_path = canon_src.clone();
        let valid = tokio::task::spawn_blocking(move || is_valid_media_file(&check_path))
            .await
            .unwrap_or(false);
        if !valid {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("artifact '{job_id}/{fname}' is empty or corrupted"),
            ));
        }
        return Ok(canon_src);
    }

    let modality = if role == "last_frame" {
        "video"
    } else {
        "image"
    };
    let dir_scan = canon_job_dir.clone();
    let picked = tokio::task::spawn_blocking(move || {
        if let Some(valid) = pick_valid_primary_media_file(modality, &dir_scan) {
            return Ok(valid);
        }
        let has_corrupt_original = std::fs::read_dir(&dir_scan)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
            .filter_map(|e| e.file_name().to_str().map(ToString::to_string))
            .any(|name| media_rank_for_modality(modality, &name).is_some());
        Err(has_corrupt_original)
    })
    .await
    .map_err(|err| (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()))?;

    let fname = match picked {
        Ok(name) => name,
        Err(true) => {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("original {modality} artifact for job '{job_id}' is empty or corrupted"),
            ));
        }
        Err(false) => {
            return Err((
                StatusCode::NOT_FOUND,
                format!("original {modality} artifact for job '{job_id}' not found"),
            ));
        }
    };

    let canon_src = tokio::fs::canonicalize(canon_job_dir.join(&fname))
        .await
        .map_err(|_| {
            (
                StatusCode::NOT_FOUND,
                format!("artifact '{job_id}/{fname}' not found"),
            )
        })?;
    if !canon_src.starts_with(&canon_job_dir) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("artifact '{job_id}/{fname}' escapes job directory"),
        ));
    }
    Ok(canon_src)
}

/// Extract the final frame of a video artifact as a base64-encoded PNG using `ffmpeg`.
pub(crate) async fn extract_video_last_frame_png_base64(
    video_path: &StdPath,
) -> Result<String, String> {
    let ffmpeg = resolve_ffmpeg_bin();
    let mut last_err = String::new();
    for seek_args in [["-sseof", "-0.15"], ["-ss", "0"]] {
        let out = Command::new(ffmpeg)
            .args(["-v", "error"])
            .args(seek_args)
            .arg("-i")
            .arg(video_path)
            .args([
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "pipe:1",
            ])
            .output()
            .await
            .map_err(|err| format!("failed to execute ffmpeg for last_frame extraction: {err}"))?;
        if out.status.success() && is_valid_media_bytes("frame.png", &out.stdout) {
            return Ok(super::api_media::encode_base64_standard(&out.stdout));
        }
        last_err = String::from_utf8_lossy(&out.stderr).trim().to_string();
    }
    if last_err.is_empty() {
        Err(format!(
            "ffmpeg failed extracting last frame from {}",
            video_path.display()
        ))
    } else {
        Err(format!(
            "ffmpeg failed extracting last frame from {}: {last_err}",
            video_path.display()
        ))
    }
}

/// Read an original image artifact (capped at 32 MB) and encode as standard base64.
pub(crate) async fn encode_image_file_as_base64(path: &StdPath) -> Result<String, String> {
    let meta = tokio::fs::metadata(path)
        .await
        .map_err(|err| format!("failed to stat reference image: {err}"))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err("reference image file is empty or invalid".to_string());
    }
    if meta.len() > MAX_REF_IMAGE_BYTES {
        return Err(format!(
            "reference image exceeds {} MB size limit",
            MAX_REF_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|err| format!("failed to read reference image: {err}"))?;
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image.png");
    if !is_valid_media_bytes(fname, &bytes) {
        return Err(format!(
            "reference image '{fname}' has invalid or corrupt header"
        ));
    }
    Ok(super::api_media::encode_base64_standard(&bytes))
}

pub const DEFAULT_ARTIFACT_CACHE_CAPACITY: usize = 2048;

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ArtifactCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FileSig {
    Absent,
    Present { mtime: SystemTime, len: u64 },
}

fn stat_file_sig(path: &StdPath) -> Option<FileSig> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() => {
            let mtime = meta.modified().ok()?;
            Some(FileSig::Present {
                mtime,
                len: meta.len(),
            })
        }
        Ok(_) => Some(FileSig::Absent),
        Err(_) => Some(FileSig::Absent),
    }
}

fn stat_dir_mtime(path: &StdPath) -> Option<Option<SystemTime>> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_dir() => Some(Some(meta.modified().ok()?)),
        _ => Some(None),
    }
}

#[derive(Debug, Clone)]
enum CachedArtifactProbe {
    /// Stored `artifact_path` resolved directly to a valid media file on disk.
    FoundDirect {
        path: PathBuf,
        mtime: SystemTime,
        len: u64,
    },
    /// Stored `artifact_path` was missing/invalid/legacy; fallback directory scan found a valid media file.
    FoundFallback {
        path: PathBuf,
        mtime: SystemTime,
        len: u64,
        job_dir: PathBuf,
        dir_mtime: SystemTime,
        stored_media: Option<(PathBuf, FileSig)>,
    },
    /// No valid media artifact was found on disk.
    Missing {
        job_dir: Option<(PathBuf, Option<SystemTime>)>,
        stored_media: Option<(PathBuf, FileSig)>,
    },
}

impl CachedArtifactProbe {
    fn is_still_valid(&self) -> bool {
        match self {
            Self::FoundDirect { path, mtime, len } => match std::fs::metadata(path) {
                Ok(meta) => {
                    meta.is_file()
                        && meta.len() == *len
                        && meta.len() > 0
                        && meta.modified().ok() == Some(*mtime)
                }
                Err(_) => false,
            },
            Self::FoundFallback {
                path,
                mtime,
                len,
                job_dir,
                dir_mtime,
                stored_media,
            } => {
                let file_ok = match std::fs::metadata(path) {
                    Ok(meta) => {
                        meta.is_file()
                            && meta.len() == *len
                            && meta.len() > 0
                            && meta.modified().ok() == Some(*mtime)
                    }
                    Err(_) => false,
                };
                if !file_ok {
                    return false;
                }
                let dir_ok = match std::fs::metadata(job_dir) {
                    Ok(meta) => meta.is_dir() && meta.modified().ok() == Some(*dir_mtime),
                    Err(_) => false,
                };
                if !dir_ok {
                    return false;
                }
                if let Some((stored_path, expected_sig)) = stored_media
                    && stat_file_sig(stored_path).as_ref() != Some(expected_sig)
                {
                    return false;
                }
                true
            }
            Self::Missing {
                job_dir,
                stored_media,
            } => {
                if let Some((dir, expected_dir_mtime)) = job_dir
                    && stat_dir_mtime(dir) != Some(*expected_dir_mtime)
                {
                    return false;
                }
                if let Some((stored_path, expected_sig)) = stored_media
                    && stat_file_sig(stored_path).as_ref() != Some(expected_sig)
                {
                    return false;
                }
                true
            }
        }
    }
}

#[derive(Debug, Clone)]
struct CachedArtifactEntry {
    modality: String,
    stored_artifact_path: Option<String>,
    probe: CachedArtifactProbe,
    resolved: ResolvedLegacyArtifact,
    seq: u64,
}

#[derive(Default)]
struct ArtifactCacheInner {
    entries: HashMap<String, CachedArtifactEntry>,
    order: BTreeMap<(u64, String), ()>,
    next_seq: u64,
}

impl ArtifactCacheInner {
    fn alloc_seq(&mut self) -> u64 {
        self.next_seq = self.next_seq.wrapping_add(1);
        self.next_seq
    }

    fn remove_key(&mut self, job_id: &str) {
        if let Some(removed) = self.entries.remove(job_id) {
            self.order.remove(&(removed.seq, job_id.to_string()));
        }
    }
}

/// Bounded in-memory cache of validated `ResolvedLegacyArtifact` results verified against
/// filesystem `mtime` and byte size so warm job/gallery polls skip file opens, 16-byte
/// magic-header reads, and directory scans.
pub struct ArtifactResolutionCache {
    max_entries: usize,
    inner: parking_lot::RwLock<ArtifactCacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Default for ArtifactResolutionCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ArtifactResolutionCache {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_ARTIFACT_CACHE_CAPACITY)
    }

    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries,
            inner: parking_lot::RwLock::new(ArtifactCacheInner::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Immediately evict any cached artifact resolution entry for `job_id`.
    pub fn invalidate(&self, job_id: &str) {
        self.inner.write().remove_key(job_id);
    }

    fn get_matching(
        &self,
        job_id: &str,
        modality: &str,
        stored_artifact_path: Option<&str>,
    ) -> Option<CachedArtifactEntry> {
        let guard = self.inner.read();
        let entry = guard.entries.get(job_id)?;
        if entry.modality == modality
            && entry.stored_artifact_path.as_deref() == stored_artifact_path
        {
            Some(entry.clone())
        } else {
            None
        }
    }

    fn insert(&self, job_id: String, mut entry: CachedArtifactEntry) {
        if self.max_entries == 0 {
            return;
        }
        let mut guard = self.inner.write();
        guard.remove_key(&job_id);
        let seq = guard.alloc_seq();
        entry.seq = seq;
        guard.order.insert((seq, job_id.clone()), ());
        guard.entries.insert(job_id, entry);
        while guard.entries.len() > self.max_entries {
            let Some((oldest_seq, oldest_id)) = guard.order.keys().next().cloned() else {
                break;
            };
            guard.order.remove(&(oldest_seq, oldest_id.clone()));
            guard.entries.remove(&oldest_id);
        }
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> ArtifactCacheStats {
        ArtifactCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            entries: self.inner.read().entries.len(),
        }
    }
}

/// Core uncached resolver shared by `resolve_job_artifact_readonly` and
/// `resolve_job_artifact_cached`, returning both the resolved artifact and an optional
/// metadata probe suitable for caching.
fn resolve_job_artifact_uncached(
    outputs_dir: &StdPath,
    job: &crate::ledger::JobRecord,
) -> (ResolvedLegacyArtifact, Option<CachedArtifactProbe>) {
    if job.status != "succeeded" || is_non_media_modality(&job.modality) {
        return (
            ResolvedLegacyArtifact {
                artifact_path: job.artifact_path.clone(),
                primary_filename: None,
                artifact_missing: false,
            },
            None,
        );
    }

    let mut stored_pointed_to_media = false;
    let mut stored_media_path: Option<PathBuf> = None;
    if let Some(raw) = job
        .artifact_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(rel) = raw.strip_prefix("/api/artifacts/") {
            let rel_clean = rel.split(['?', '#']).next().unwrap_or(rel);
            if let Some((path_job_id, fname)) = rel_clean.split_once('/')
                && is_safe_path_segment(path_job_id)
                && is_safe_path_segment(fname)
                && media_rank_for_modality(&job.modality, fname).is_some()
            {
                stored_pointed_to_media = true;
                let candidate = outputs_dir.join(path_job_id).join(fname);
                if let Some((mtime_opt, len)) = validate_media_file_sig(&candidate) {
                    let probe = mtime_opt.map(|mtime| CachedArtifactProbe::FoundDirect {
                        path: candidate,
                        mtime,
                        len,
                    });
                    return (
                        ResolvedLegacyArtifact {
                            artifact_path: Some(raw.to_string()),
                            primary_filename: Some(fname.to_string()),
                            artifact_missing: false,
                        },
                        probe,
                    );
                }
                stored_media_path = Some(candidate);
            }
        } else {
            let local_p = StdPath::new(raw);
            if let Some(fname) = local_p.file_name().and_then(|s| s.to_str())
                && media_rank_for_modality(&job.modality, fname).is_some()
            {
                stored_pointed_to_media = true;
                if let Some((mtime_opt, len)) = validate_media_file_sig(local_p) {
                    let probe = mtime_opt.map(|mtime| CachedArtifactProbe::FoundDirect {
                        path: local_p.to_path_buf(),
                        mtime,
                        len,
                    });
                    return (
                        ResolvedLegacyArtifact {
                            artifact_path: Some(raw.to_string()),
                            primary_filename: Some(fname.to_string()),
                            artifact_missing: false,
                        },
                        probe,
                    );
                }
                stored_media_path = Some(local_p.to_path_buf());
            }
        }
    }

    let stored_media_sig = stored_media_path
        .as_ref()
        .and_then(|p| stat_file_sig(p).map(|sig| (p.clone(), sig)));
    let stored_media_cacheable = stored_media_path.is_none() || stored_media_sig.is_some();

    let mut job_dir_probe: Option<(PathBuf, Option<SystemTime>)> = None;
    let mut job_dir_cacheable = true;
    if is_safe_path_segment(&job.id) {
        let job_dir = outputs_dir.join(&job.id);
        match stat_dir_mtime(&job_dir) {
            Some(Some(dir_mtime)) => {
                if let Some((fname, mtime_opt, len)) =
                    pick_valid_primary_media_file_with_sig(&job.modality, &job_dir)
                {
                    let probe = if stored_media_cacheable {
                        mtime_opt.map(|mtime| CachedArtifactProbe::FoundFallback {
                            path: job_dir.join(&fname),
                            mtime,
                            len,
                            job_dir,
                            dir_mtime,
                            stored_media: stored_media_sig,
                        })
                    } else {
                        None
                    };
                    return (
                        ResolvedLegacyArtifact {
                            artifact_path: Some(format!("/api/artifacts/{}/{}", job.id, fname)),
                            primary_filename: Some(fname),
                            artifact_missing: false,
                        },
                        probe,
                    );
                }
                job_dir_probe = Some((job_dir, Some(dir_mtime)));
            }
            Some(None) => {
                job_dir_probe = Some((job_dir, None));
            }
            None => {
                job_dir_cacheable = false;
            }
        }
    }

    let artifact_missing = is_strict_media_modality(&job.modality) || stored_pointed_to_media;
    let probe = if stored_media_cacheable && job_dir_cacheable {
        Some(CachedArtifactProbe::Missing {
            job_dir: job_dir_probe,
            stored_media: stored_media_sig,
        })
    } else {
        None
    };
    (
        ResolvedLegacyArtifact {
            artifact_path: job.artifact_path.clone(),
            primary_filename: None,
            artifact_missing,
        },
        probe,
    )
}

/// Read-only compatibility resolver for historical SQLite `JobRecord` rows.
/// Never mutates SQLite rows and never fabricates files on disk.
///
/// When a succeeded media job's stored `artifact_path` points to `.json`, a raw directory,
/// a wrong-modality file, or a non-existent `/api/artifacts/...` file, inspects `outputs_dir/{id}`
/// read-only with `pick_valid_primary_media_file`. If found, exposes the valid
/// `/api/artifacts/{id}/{file}` URL; if truly missing on disk, keeps the stored record intact
/// and sets `artifact_missing = true`.
#[cfg(test)]
pub(crate) fn resolve_job_artifact_readonly(
    outputs_dir: &StdPath,
    job: &crate::ledger::JobRecord,
) -> ResolvedLegacyArtifact {
    resolve_job_artifact_uncached(outputs_dir, job).0
}

/// Cached variant of `resolve_job_artifact_readonly` backed by `ArtifactResolutionCache`.
/// On warm hits where the cached file's `mtime` and byte size (or directory `mtime` for
/// missing artifacts) still match `std::fs::metadata`, returns immediately without opening
/// files, reading 16 magic bytes, or scanning the job directory.
pub(crate) fn resolve_job_artifact_cached(
    cache: &ArtifactResolutionCache,
    outputs_dir: &StdPath,
    job: &crate::ledger::JobRecord,
) -> ResolvedLegacyArtifact {
    if job.status != "succeeded" || is_non_media_modality(&job.modality) {
        return ResolvedLegacyArtifact {
            artifact_path: job.artifact_path.clone(),
            primary_filename: None,
            artifact_missing: false,
        };
    }

    if let Some(entry) = cache.get_matching(&job.id, &job.modality, job.artifact_path.as_deref())
        && entry.probe.is_still_valid()
    {
        cache.hits.fetch_add(1, Ordering::Relaxed);
        return entry.resolved;
    }

    cache.misses.fetch_add(1, Ordering::Relaxed);
    let (resolved, probe_opt) = resolve_job_artifact_uncached(outputs_dir, job);
    if let Some(probe) = probe_opt {
        cache.insert(
            job.id.clone(),
            CachedArtifactEntry {
                modality: job.modality.clone(),
                stored_artifact_path: job.artifact_path.clone(),
                probe,
                resolved: resolved.clone(),
                seq: 0,
            },
        );
    }
    resolved
}
