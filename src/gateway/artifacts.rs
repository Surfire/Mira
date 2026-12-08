use std::io::SeekFrom;
use std::path::{Path as StdPath, PathBuf};
use std::sync::Arc;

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

async fn serve_file_streaming(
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

fn resolve_ffmpeg_bin() -> &'static str {
    for candidate in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
        if StdPath::new(candidate).is_file() {
            return candidate;
        }
    }
    "ffmpeg"
}

/// Deterministically select a single primary media artifact from a job output directory.
/// Skips reference images (`ref.*`), hidden/temp files, and prefers primary `.wav` / `.flac`
/// over lazily transcoded sibling files so gallery never shows duplicate or wrong variants.
pub(crate) fn pick_primary_media_file(entries: &[String]) -> Option<String> {
    let mut best: Option<(u8, &String)> = None;
    for name in entries {
        if name.starts_with('.') {
            continue;
        }
        let low = name.to_ascii_lowercase();
        if low == "ref.png" || low.starts_with("ref.") {
            continue;
        }
        let rank = if low.ends_with(".mp4") || low.ends_with(".webm") {
            0
        } else if low.ends_with(".png")
            || low.ends_with(".jpg")
            || low.ends_with(".jpeg")
            || low.ends_with(".webp")
        {
            1
        } else if low.ends_with(".wav") {
            2
        } else if low.ends_with(".flac") {
            3
        } else if low.ends_with(".m4a") {
            4
        } else if low.ends_with(".mp3") {
            5
        } else {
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
