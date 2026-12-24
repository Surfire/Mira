use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use bytes::Bytes;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::AppState;
use super::api_media::encode_base64_standard;
use super::auth::json_with_cors;
use super::error::MiraError;

pub const DEFAULT_VISION_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
pub const DEFAULT_VISION_CACHE_MAX_ITEM_BYTES: usize = 8 * 1024 * 1024;
pub const DEFAULT_VISION_CACHE_TTL: Duration = Duration::from_secs(30 * 60);

/// Exact byte length of `data:<canonical_mime>;base64,<rfc4648_padded_b64>`.
#[inline]
pub(crate) const fn encoded_data_uri_len(canonical_mime: &str, raw_len: usize) -> usize {
    5usize
        .saturating_add(canonical_mime.len())
        .saturating_add(8)
        .saturating_add(raw_len.div_ceil(3).saturating_mul(4))
}

struct VisionCacheEntry {
    data_uri: Arc<str>,
    stored_bytes: usize,
    last_accessed: Instant,
    last_seq: u64,
}

#[derive(Default)]
struct VisionCacheInner {
    entries: HashMap<String, VisionCacheEntry>,
    lru: BTreeMap<(u64, String), ()>,
    total_stored_bytes: usize,
    next_seq: u64,
}

impl VisionCacheInner {
    fn alloc_seq(&mut self) -> u64 {
        self.next_seq = self.next_seq.wrapping_add(1);
        self.next_seq
    }

    fn is_expired(last_accessed: Instant, now: Instant, ttl: Duration) -> bool {
        now.saturating_duration_since(last_accessed) >= ttl
    }

    fn remove_key(&mut self, sha: &str) {
        if let Some(removed) = self.entries.remove(sha) {
            self.lru.remove(&(removed.last_seq, sha.to_string()));
            self.total_stored_bytes = self.total_stored_bytes.saturating_sub(removed.stored_bytes);
        }
    }

    fn purge_expired(&mut self, now: Instant, ttl: Duration) {
        let expired: Vec<String> = self
            .entries
            .iter()
            .filter_map(|(k, entry)| {
                if Self::is_expired(entry.last_accessed, now, ttl) {
                    Some(k.clone())
                } else {
                    None
                }
            })
            .collect();
        for k in expired {
            self.remove_key(&k);
        }
    }
}

pub struct VisionByteCache {
    max_bytes: usize,
    max_item_bytes: usize,
    ttl: Duration,
    inner: parking_lot::Mutex<VisionCacheInner>,
}

impl Default for VisionByteCache {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VisionCachePutOutcome {
    pub(crate) key: String,
    pub(crate) sha256: String,
    pub(crate) bytes: usize,
    pub(crate) hit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VisionCacheInsertError {
    Empty,
    PayloadTooLarge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VisionRewriteOutcome {
    pub(crate) rewritten: Option<String>,
    pub(crate) hits: usize,
}

impl VisionByteCache {
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_VISION_CACHE_MAX_BYTES,
            DEFAULT_VISION_CACHE_MAX_ITEM_BYTES,
            DEFAULT_VISION_CACHE_TTL,
        )
    }

    pub fn with_limits(max_bytes: usize, max_item_bytes: usize, ttl: Duration) -> Self {
        Self {
            max_bytes,
            max_item_bytes,
            ttl,
            inner: parking_lot::Mutex::new(VisionCacheInner::default()),
        }
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn max_item_bytes(&self) -> usize {
        self.max_item_bytes
    }

    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    #[cfg(test)]
    pub(crate) fn total_stored_bytes(&self) -> usize {
        self.inner.lock().total_stored_bytes
    }

    #[cfg(test)]
    pub(crate) fn entry_count(&self) -> usize {
        self.inner.lock().entries.len()
    }

    pub(crate) fn put_validated(
        &self,
        canonical_mime: &str,
        raw: &[u8],
    ) -> Result<VisionCachePutOutcome, VisionCacheInsertError> {
        if raw.is_empty() {
            return Err(VisionCacheInsertError::Empty);
        }
        let raw_len = raw.len();
        let predicted_stored_bytes = encoded_data_uri_len(canonical_mime, raw_len);
        if raw_len > self.max_item_bytes || predicted_stored_bytes > self.max_bytes {
            return Err(VisionCacheInsertError::PayloadTooLarge);
        }

        let sha256 = sha256_hex(raw);
        let key = format!("cache://{sha256}");

        // Fast hit check before base64 encoding.
        {
            let mut inner = self.inner.lock();
            let now = Instant::now();
            if let Some(existing_seq) = inner.entries.get(&sha256).and_then(|e| {
                if VisionCacheInner::is_expired(e.last_accessed, now, self.ttl) {
                    None
                } else {
                    Some(e.last_seq)
                }
            }) {
                let new_seq = inner.alloc_seq();
                inner.lru.remove(&(existing_seq, sha256.clone()));
                inner.lru.insert((new_seq, sha256.clone()), ());
                if let Some(entry) = inner.entries.get_mut(&sha256) {
                    entry.last_seq = new_seq;
                    entry.last_accessed = now;
                }
                return Ok(VisionCachePutOutcome {
                    key,
                    sha256,
                    bytes: raw_len,
                    hit: true,
                });
            }
        }

        // Encode canonical data URI outside the mutex lock.
        let b64 = encode_base64_standard(raw);
        let mut uri = String::with_capacity(predicted_stored_bytes);
        uri.push_str("data:");
        uri.push_str(canonical_mime);
        uri.push_str(";base64,");
        uri.push_str(&b64);
        let data_uri: Arc<str> = Arc::from(uri);
        let stored_bytes = data_uri.len();
        debug_assert_eq!(stored_bytes, predicted_stored_bytes);
        if stored_bytes > self.max_bytes {
            return Err(VisionCacheInsertError::PayloadTooLarge);
        }

        let mut inner = self.inner.lock();
        let now = Instant::now();

        if let Some(existing_seq) = inner.entries.get(&sha256).map(|e| {
            (
                e.last_seq,
                VisionCacheInner::is_expired(e.last_accessed, now, self.ttl),
            )
        }) {
            if !existing_seq.1 {
                let new_seq = inner.alloc_seq();
                inner.lru.remove(&(existing_seq.0, sha256.clone()));
                inner.lru.insert((new_seq, sha256.clone()), ());
                if let Some(entry) = inner.entries.get_mut(&sha256) {
                    entry.last_seq = new_seq;
                    entry.last_accessed = now;
                }
                return Ok(VisionCachePutOutcome {
                    key,
                    sha256,
                    bytes: raw_len,
                    hit: true,
                });
            }
            inner.remove_key(&sha256);
        }

        if inner.total_stored_bytes.saturating_add(stored_bytes) > self.max_bytes {
            inner.purge_expired(now, self.ttl);
            while inner.total_stored_bytes.saturating_add(stored_bytes) > self.max_bytes {
                let Some(((_seq, oldest_sha), ())) = inner.lru.pop_first() else {
                    break;
                };
                if let Some(removed) = inner.entries.remove(&oldest_sha) {
                    inner.total_stored_bytes = inner
                        .total_stored_bytes
                        .saturating_sub(removed.stored_bytes);
                }
            }
        }

        let seq = inner.alloc_seq();
        inner.entries.insert(
            sha256.clone(),
            VisionCacheEntry {
                data_uri,
                stored_bytes,
                last_accessed: now,
                last_seq: seq,
            },
        );
        inner.lru.insert((seq, sha256.clone()), ());
        inner.total_stored_bytes = inner.total_stored_bytes.saturating_add(stored_bytes);

        Ok(VisionCachePutOutcome {
            key,
            sha256,
            bytes: raw_len,
            hit: false,
        })
    }

    pub(crate) fn get_data_uri(&self, sha256: &str) -> Option<Arc<str>> {
        let mut inner = self.inner.lock();
        let now = Instant::now();
        let (old_seq, expired, uri) = {
            let entry = inner.entries.get(sha256)?;
            (
                entry.last_seq,
                VisionCacheInner::is_expired(entry.last_accessed, now, self.ttl),
                Arc::clone(&entry.data_uri),
            )
        };
        if expired {
            inner.remove_key(sha256);
            return None;
        }
        let new_seq = inner.alloc_seq();
        let key_owned = sha256.to_string();
        inner.lru.remove(&(old_seq, key_owned.clone()));
        inner.lru.insert((new_seq, key_owned), ());
        if let Some(entry) = inner.entries.get_mut(sha256) {
            entry.last_seq = new_seq;
            entry.last_accessed = now;
        }
        Some(uri)
    }
}

pub(crate) fn sha256_hex(input: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(input);
    let mut out = String::with_capacity(64);
    for &b in digest.as_slice() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Strict RFC 4648 standard base64 decoder (`A-Z`, `a-z`, `0-9`, `+`, `/`, canonical `=` padding).
pub(crate) fn decode_base64_standard(input: &str) -> Result<Vec<u8>, &'static str> {
    const fn build_decode_table() -> [u8; 256] {
        let mut table = [0xFFu8; 256];
        let mut i = 0u8;
        while i < 26 {
            table[(b'A' + i) as usize] = i;
            table[(b'a' + i) as usize] = 26 + i;
            i += 1;
        }
        let mut d = 0u8;
        while d < 10 {
            table[(b'0' + d) as usize] = 52 + d;
            d += 1;
        }
        table[b'+' as usize] = 62;
        table[b'/' as usize] = 63;
        table
    }
    const DECODE: [u8; 256] = build_decode_table();

    let trimmed = input.trim_ascii();
    if trimmed.is_empty() {
        return Err("base64 payload must not be empty");
    }
    let bytes = trimmed.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err("invalid base64 length (must be a multiple of 4)");
    }

    let num_chunks = bytes.len() / 4;
    let pad = if bytes[bytes.len() - 2] == b'=' && bytes[bytes.len() - 1] == b'=' {
        2
    } else if bytes[bytes.len() - 1] == b'=' {
        1
    } else {
        0
    };
    let mut out = Vec::with_capacity(num_chunks * 3 - pad);

    for (idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = idx + 1 == num_chunks;
        let v0 = DECODE[chunk[0] as usize];
        let v1 = DECODE[chunk[1] as usize];
        if v0 == 0xFF || v1 == 0xFF {
            return Err("invalid base64 character");
        }
        match (chunk[2], chunk[3]) {
            (b'=', b'=') => {
                if !is_last {
                    return Err("unexpected base64 padding before end of input");
                }
                if (v1 & 0x0F) != 0 {
                    return Err("non-canonical base64 trailing bits");
                }
                out.push((v0 << 2) | (v1 >> 4));
            }
            (b'=', _) => {
                return Err("malformed base64 padding");
            }
            (c2, b'=') => {
                if !is_last {
                    return Err("unexpected base64 padding before end of input");
                }
                let v2 = DECODE[c2 as usize];
                if v2 == 0xFF {
                    return Err("invalid base64 character");
                }
                if (v2 & 0x03) != 0 {
                    return Err("non-canonical base64 trailing bits");
                }
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
            }
            (c2, c3) => {
                let v2 = DECODE[c2 as usize];
                let v3 = DECODE[c3 as usize];
                if v2 == 0xFF || v3 == 0xFF {
                    return Err("invalid base64 character");
                }
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
                out.push((v2 << 6) | v3);
            }
        }
    }

    Ok(out)
}

pub(crate) fn normalize_allowed_mime(raw: &str) -> Option<&'static str> {
    let essence = raw.split(';').next().unwrap_or(raw).trim();
    if essence.eq_ignore_ascii_case("image/jpeg") || essence.eq_ignore_ascii_case("image/jpg") {
        Some("image/jpeg")
    } else if essence.eq_ignore_ascii_case("image/png") {
        Some("image/png")
    } else if essence.eq_ignore_ascii_case("image/webp") {
        Some("image/webp")
    } else if essence.eq_ignore_ascii_case("image/gif") {
        Some("image/gif")
    } else {
        None
    }
}

pub(crate) fn infer_mime_from_magic(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 3 && bytes[..3] == [0xFF, 0xD8, 0xFF] {
        Some("image/jpeg")
    } else if bytes.len() >= 4 && &bytes[..4] == b"\x89PNG" {
        Some("image/png")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.len() >= 4 && &bytes[..4] == b"GIF8" {
        Some("image/gif")
    } else {
        None
    }
}

fn split_optional_data_uri_prefix(raw: &str) -> Result<(Option<&str>, &str), &'static str> {
    let trimmed = raw.trim_ascii();
    if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
        let rest = &trimmed[5..];
        let marker = b";base64,";
        if let Some(pos) = rest
            .as_bytes()
            .windows(marker.len())
            .position(|w| w.eq_ignore_ascii_case(marker))
        {
            let mime_part = rest[..pos].trim_ascii();
            let b64_part = &rest[pos + marker.len()..];
            let opt_mime = if mime_part.is_empty() {
                None
            } else {
                Some(mime_part)
            };
            return Ok((opt_mime, b64_part));
        }
        return Err("malformed data URI prefix (expected 'data:<mime>;base64,<payload>')");
    }
    Ok((None, trimmed))
}

#[derive(Deserialize)]
struct VisionCacheJsonRequest {
    data_b64: String,
    #[serde(default)]
    mime: Option<String>,
}

pub(crate) async fn v1_vision_cache(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ct_raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let ct_essence = ct_raw.split(';').next().unwrap_or("").trim();

    let is_json = ct_essence.eq_ignore_ascii_case("application/json")
        || (ct_essence.is_empty()
            && body
                .iter()
                .copied()
                .find(|b| !b.is_ascii_whitespace())
                .is_some_and(|b| b == b'{'));

    let (declared_mime, raw_cow): (Option<&'static str>, Cow<'_, [u8]>) = if is_json {
        let req: VisionCacheJsonRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(err) => {
                return MiraError::bad_request(format!("invalid JSON body: {err}"))
                    .into_response_with_cors(&headers);
            }
        };

        let explicit_mime = match req.mime.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(m) => match normalize_allowed_mime(m) {
                Some(norm) => Some(norm),
                None => {
                    return MiraError::bad_request(format!(
                        "unsupported image MIME type '{m}'; allowed: image/jpeg, image/png, image/webp, image/gif"
                    ))
                    .into_response_with_cors(&headers);
                }
            },
            None => None,
        };

        let (prefix_mime_raw, b64_str) = match split_optional_data_uri_prefix(&req.data_b64) {
            Ok(pair) => pair,
            Err(msg) => {
                return MiraError::bad_request(msg).into_response_with_cors(&headers);
            }
        };

        let prefix_mime = match prefix_mime_raw {
            Some(pm) => match normalize_allowed_mime(pm) {
                Some(norm) => Some(norm),
                None => {
                    return MiraError::bad_request(format!(
                        "unsupported data URI MIME type '{pm}'; allowed: image/jpeg, image/png, image/webp, image/gif"
                    ))
                    .into_response_with_cors(&headers);
                }
            },
            None => None,
        };

        if let (Some(em), Some(pm)) = (explicit_mime, prefix_mime)
            && em != pm
        {
            return MiraError::bad_request(format!(
                "conflicting MIME types between 'mime' ('{em}') and data URI prefix ('{pm}')"
            ))
            .into_response_with_cors(&headers);
        }

        let decoded = match decode_base64_standard(b64_str) {
            Ok(bytes) => bytes,
            Err(msg) => {
                return MiraError::bad_request(msg).into_response_with_cors(&headers);
            }
        };

        (explicit_mime.or(prefix_mime), Cow::Owned(decoded))
    } else if !ct_essence.is_empty() {
        let Some(norm_ct) = normalize_allowed_mime(ct_essence) else {
            return MiraError::bad_request(format!(
                "unsupported Content-Type '{ct_essence}'; expected application/json or image/jpeg, image/png, image/webp, image/gif"
            ))
            .into_response_with_cors(&headers);
        };
        (Some(norm_ct), Cow::Borrowed(body.as_ref()))
    } else if body.is_empty() {
        return MiraError::bad_request("vision cache upload body must not be empty")
            .into_response_with_cors(&headers);
    } else {
        return MiraError::bad_request(
            "missing Content-Type header; expected application/json or image/jpeg, image/png, image/webp, image/gif",
        )
        .into_response_with_cors(&headers);
    };

    if raw_cow.is_empty() {
        return MiraError::bad_request("decoded image bytes must not be empty")
            .into_response_with_cors(&headers);
    }
    if raw_cow.len() > state.vision_cache.max_item_bytes() {
        return MiraError::from_status(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "image size ({} bytes) exceeds maximum allowed per-image limit ({} bytes)",
                raw_cow.len(),
                state.vision_cache.max_item_bytes()
            ),
        )
        .into_response_with_cors(&headers);
    }
    if raw_cow.len() > state.vision_cache.max_bytes() {
        return MiraError::from_status(
            StatusCode::PAYLOAD_TOO_LARGE,
            "image exceeds vision cache size limit",
        )
        .into_response_with_cors(&headers);
    }

    let Some(magic_mime) = infer_mime_from_magic(&raw_cow) else {
        return MiraError::bad_request(
            "image bytes do not match any supported format magic header (jpeg, png, webp, gif)",
        )
        .into_response_with_cors(&headers);
    };

    if let Some(dm) = declared_mime
        && dm != magic_mime
    {
        return MiraError::bad_request(format!(
            "declared MIME '{dm}' does not match detected image format '{magic_mime}'"
        ))
        .into_response_with_cors(&headers);
    }

    match state.vision_cache.put_validated(magic_mime, &raw_cow) {
        Ok(outcome) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::json!({
                "key": outcome.key,
                "sha256": outcome.sha256,
                "bytes": outcome.bytes,
                "hit": outcome.hit,
            }),
        ),
        Err(VisionCacheInsertError::Empty) => {
            MiraError::bad_request("decoded image bytes must not be empty")
                .into_response_with_cors(&headers)
        }
        Err(VisionCacheInsertError::PayloadTooLarge) => MiraError::from_status(
            StatusCode::PAYLOAD_TOO_LARGE,
            "image exceeds vision cache size limit",
        )
        .into_response_with_cors(&headers),
    }
}

pub(crate) fn vision_cache_miss_response(
    req_headers: &HeaderMap,
    missing_keys: Vec<String>,
) -> Response {
    json_with_cors(
        req_headers,
        StatusCode::CONFLICT,
        serde_json::json!({
            "error": {
                "message": "one or more vision cache keys are missing",
                "type": "conflict_error",
                "code": "VISION_CACHE_MISS",
                "retryable": true,
                "hint": "Upload missing images via POST /v1/vision/cache and retry",
                "missing_keys": missing_keys,
            }
        }),
    )
}

struct JsonSpanCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonSpanCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_string_span(&mut self) -> Option<(usize, usize, Cow<'a, str>)> {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() != Some(b'"') {
            return None;
        }
        let start = self.pos;
        self.pos += 1;
        let mut has_escape = false;
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b'\\' => {
                    has_escape = true;
                    self.pos += 2;
                }
                b'"' => {
                    self.pos += 1;
                    let end = self.pos;
                    let val = if has_escape {
                        Cow::Owned(serde_json::from_str::<String>(&self.src[start..end]).ok()?)
                    } else {
                        Cow::Borrowed(&self.src[start + 1..end - 1])
                    };
                    return Some((start, end, val));
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        None
    }

    fn skip_string_fast(&mut self) -> Option<()> {
        if self.bytes.get(self.pos).copied() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b'\\' => self.pos += 2,
                b'"' => {
                    self.pos += 1;
                    return Some(());
                }
                _ => self.pos += 1,
            }
        }
        None
    }

    fn skip_value(&mut self) -> Option<()> {
        self.skip_ws();
        let first = *self.bytes.get(self.pos)?;
        match first {
            b'"' => self.skip_string_fast(),
            b'{' | b'[' => {
                let mut depth = 0usize;
                while let Some(&b) = self.bytes.get(self.pos) {
                    match b {
                        b'"' => self.skip_string_fast()?,
                        b'{' | b'[' => {
                            depth += 1;
                            self.pos += 1;
                        }
                        b'}' | b']' => {
                            depth = depth.checked_sub(1)?;
                            self.pos += 1;
                            if depth == 0 {
                                return Some(());
                            }
                        }
                        _ => self.pos += 1,
                    }
                }
                None
            }
            _ => {
                let start = self.pos;
                while let Some(&b) = self.bytes.get(self.pos) {
                    if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}') {
                        break;
                    }
                    self.pos += 1;
                }
                if self.pos > start { Some(()) } else { None }
            }
        }
    }

    fn parse_image_url_object_span(&mut self) -> Option<Option<(usize, usize, Cow<'a, str>)>> {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() != Some(b'{') {
            return None;
        }
        self.pos += 1;
        let mut found_url: Option<(usize, usize, Cow<'a, str>)> = None;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(None);
        }
        loop {
            let (_, _, key) = self.parse_string_span()?;
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            if key == "url" && self.peek() == Some(b'"') {
                found_url = Some(self.parse_string_span()?);
            } else {
                self.skip_value()?;
            }
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(found_url);
                }
                _ => return None,
            }
        }
    }

    fn scan_content_part(&mut self, refs: &mut Vec<(usize, usize, String)>) -> Option<()> {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() != Some(b'{') {
            return self.skip_value();
        }
        self.pos += 1;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(());
        }

        let mut part_type: Option<Cow<'a, str>> = None;
        let mut candidate_url: Option<(usize, usize, Cow<'a, str>)> = None;

        loop {
            let (_, _, key) = self.parse_string_span()?;
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            if key == "type" && self.peek() == Some(b'"') {
                let (_, _, tval) = self.parse_string_span()?;
                part_type = Some(tval);
            } else if key == "image_url" {
                match self.peek()? {
                    b'"' => {
                        candidate_url = Some(self.parse_string_span()?);
                    }
                    b'{' => {
                        candidate_url = self.parse_image_url_object_span()?;
                    }
                    _ => {
                        self.skip_value()?;
                    }
                }
            } else {
                self.skip_value()?;
            }

            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                _ => return None,
            }
        }

        if matches!(
            part_type.as_deref(),
            Some("image_url" | "input_image" | "image")
        ) && let Some((start, end, url_val)) = candidate_url
            && url_val.starts_with("cache://")
        {
            refs.push((start, end, url_val.into_owned()));
        }
        Some(())
    }

    fn scan_content_array(&mut self, refs: &mut Vec<(usize, usize, String)>) -> Option<()> {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() != Some(b'[') {
            return self.skip_value();
        }
        self.pos += 1;
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(());
        }
        loop {
            self.scan_content_part(refs)?;
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        }
    }

    fn scan_message_object(&mut self, refs: &mut Vec<(usize, usize, String)>) -> Option<()> {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() != Some(b'{') {
            return self.skip_value();
        }
        self.pos += 1;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(());
        }
        loop {
            let (_, _, key) = self.parse_string_span()?;
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            if key == "content" && self.peek() == Some(b'[') {
                self.scan_content_array(refs)?;
            } else {
                self.skip_value()?;
            }
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        }
    }

    fn scan_messages_array(&mut self) -> Option<Vec<(usize, usize, String)>> {
        let mut refs = Vec::new();
        if self.peek() != Some(b'[') {
            return None;
        }
        self.pos += 1;
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(refs);
        }
        loop {
            self.scan_message_object(&mut refs)?;
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(refs);
                }
                _ => return None,
            }
        }
    }
}

/// Zero-hot-path-tax JSON-aware surgical span rewriter for `messages[*].content[*]`.
///
/// - Fast path: if `!messages_raw.contains("cache://")`, returns immediately with 0 allocations.
/// - Slow path: walks the JSON AST byte structure of `messages` and locates string literal spans
///   strictly inside image reference fields (`image_url.url` or string `image_url` on image parts),
///   never touching `"type": "text"` or string `content`.
/// - Collects all missing `cache://...` keys (deduplicated, preserving first-seen order).
/// - On all hits, splices only those exact string literal spans with `serde_json::to_string(&data_uri)`
///   so every surrounding byte (key order, whitespace) is 100% byte-for-byte preserved.
pub(crate) fn rewrite_messages_vision_cache(
    cache: &VisionByteCache,
    messages_raw: &str,
) -> Result<VisionRewriteOutcome, Vec<String>> {
    if !messages_raw.contains("cache://") {
        return Ok(VisionRewriteOutcome {
            rewritten: None,
            hits: 0,
        });
    }

    let mut cursor = JsonSpanCursor::new(messages_raw);
    let Some(refs) = cursor.scan_messages_array() else {
        return Ok(VisionRewriteOutcome {
            rewritten: None,
            hits: 0,
        });
    };
    if refs.is_empty() {
        return Ok(VisionRewriteOutcome {
            rewritten: None,
            hits: 0,
        });
    }

    let mut missing_keys: Vec<String> = Vec::new();
    let mut resolved: Vec<(usize, usize, Arc<str>)> = Vec::with_capacity(refs.len());

    for (start, end, full_key) in refs {
        let sha = &full_key["cache://".len()..];
        match cache.get_data_uri(sha) {
            Some(data_uri) => {
                resolved.push((start, end, data_uri));
            }
            None => {
                if !missing_keys.iter().any(|k| k == &full_key) {
                    missing_keys.push(full_key);
                }
            }
        }
    }

    if !missing_keys.is_empty() {
        return Err(missing_keys);
    }

    let extra_bytes: usize = resolved
        .iter()
        .map(|(s, e, uri)| (uri.len() + 2).saturating_sub(e.saturating_sub(*s)))
        .sum();
    let mut out = String::with_capacity(messages_raw.len() + extra_bytes + 16);
    let mut last_pos = 0usize;

    for (start, end, data_uri) in &resolved {
        out.push_str(&messages_raw[last_pos..*start]);
        let quoted =
            serde_json::to_string(data_uri.as_ref()).expect("data URI serializes to valid JSON");
        out.push_str(&quoted);
        last_pos = *end;
    }
    out.push_str(&messages_raw[last_pos..]);

    Ok(VisionRewriteOutcome {
        rewritten: Some(out),
        hits: resolved.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_last_accessed(cache: &VisionByteCache, sha256: &str, last_accessed: Instant) {
        cache
            .inner
            .lock()
            .entries
            .get_mut(sha256)
            .expect("entry should still be cached")
            .last_accessed = last_accessed;
    }

    fn sample_png_bytes(tag: u8, len: usize) -> Vec<u8> {
        let mut v = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, tag];
        if v.len() < len {
            v.resize(len, tag);
        }
        v
    }

    fn sample_jpeg_bytes(tag: u8, len: usize) -> Vec<u8> {
        let mut v = vec![0xFF, 0xD8, 0xFF, 0xE0, tag, 0xFF, 0xD9];
        if v.len() < len {
            v.resize(len, tag);
        }
        v
    }

    fn sample_webp_bytes(tag: u8) -> Vec<u8> {
        vec![
            b'R', b'I', b'F', b'F', 12, 0, 0, 0, b'W', b'E', b'B', b'P', tag,
        ]
    }

    fn sample_gif_bytes(tag: u8) -> Vec<u8> {
        vec![b'G', b'I', b'F', b'8', b'9', b'a', tag, 0]
    }

    #[test]
    fn base64_roundtrip_and_strict_rfc4648_validation() {
        for len in 1..=65 {
            let raw: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let encoded = encode_base64_standard(&raw);
            let decoded = decode_base64_standard(&encoded).expect("valid base64");
            assert_eq!(decoded, raw);
        }

        assert!(decode_base64_standard("").is_err());
        assert!(decode_base64_standard("   ").is_err());
        assert!(decode_base64_standard("ABC").is_err());
        assert!(decode_base64_standard("AB=C").is_err());
        assert!(decode_base64_standard("=ABC").is_err());
        assert!(decode_base64_standard("AA==AAAA").is_err());
        assert!(decode_base64_standard("AB-_").is_err());
        // Non-canonical trailing bits: 'AB==' has v1 = 1 (0b000001 != 0 in low 4 bits)
        assert!(decode_base64_standard("AB==").is_err());
        assert_eq!(decode_base64_standard("AQ==").unwrap(), vec![1u8]);
    }

    #[test]
    fn mime_normalization_and_magic_inference() {
        assert_eq!(normalize_allowed_mime("image/jpg"), Some("image/jpeg"));
        assert_eq!(
            normalize_allowed_mime("IMAGE/JPEG; charset=binary"),
            Some("image/jpeg")
        );
        assert_eq!(normalize_allowed_mime("image/png"), Some("image/png"));
        assert_eq!(normalize_allowed_mime("image/webp"), Some("image/webp"));
        assert_eq!(normalize_allowed_mime("image/gif"), Some("image/gif"));
        assert_eq!(normalize_allowed_mime("image/svg+xml"), None);
        assert_eq!(normalize_allowed_mime("text/plain"), None);

        assert_eq!(
            infer_mime_from_magic(&sample_jpeg_bytes(1, 16)),
            Some("image/jpeg")
        );
        assert_eq!(
            infer_mime_from_magic(&sample_png_bytes(1, 16)),
            Some("image/png")
        );
        assert_eq!(
            infer_mime_from_magic(&sample_webp_bytes(1)),
            Some("image/webp")
        );
        assert_eq!(
            infer_mime_from_magic(&sample_gif_bytes(1)),
            Some("image/gif")
        );
        assert_eq!(infer_mime_from_magic(b"not an image"), None);
    }

    #[test]
    fn exact_lru_eviction_and_ttl_expiry_preserve_byte_bounds() {
        // 120 raw PNG bytes encode to `data:image/png;base64,` (22B) + 160B Base64 = 182 stored bytes.
        let expected_stored = encoded_data_uri_len("image/png", 120);
        assert_eq!(expected_stored, 182);
        // Budget 400B holds 2 entries (364B) and evicts on the 3rd (546B > 400B).
        let cache = VisionByteCache::with_limits(400, 150, Duration::from_secs(60));
        let img1 = sample_png_bytes(1, 120);
        let img2 = sample_png_bytes(2, 120);
        let img3 = sample_png_bytes(3, 120);

        let r1 = cache.put_validated("image/png", &img1).unwrap();
        assert!(!r1.hit);
        assert_eq!(r1.bytes, 120);
        assert_eq!(cache.total_stored_bytes(), expected_stored);

        // Duplicate upload hits and does not double-count bytes.
        let r1_dup = cache.put_validated("image/png", &img1).unwrap();
        assert!(r1_dup.hit);
        assert_eq!(r1_dup.bytes, 120);
        assert_eq!(cache.total_stored_bytes(), expected_stored);

        let r2 = cache.put_validated("image/png", &img2).unwrap();
        assert!(!r2.hit);
        assert_eq!(cache.total_stored_bytes(), expected_stored * 2);

        // Touch img1 so img2 becomes the least-recently-used item.
        let uri1 = cache.get_data_uri(&r1.sha256).expect("img1 resident");
        assert_eq!(uri1.len(), expected_stored);

        // Inserting img3 (182B stored) exceeds 400B -> must evict img2 (LRU) and keep img1 + img3 (364B).
        let r3 = cache.put_validated("image/png", &img3).unwrap();
        assert!(!r3.hit);
        assert_eq!(cache.total_stored_bytes(), expected_stored * 2);
        assert_eq!(cache.entry_count(), 2);
        assert!(cache.get_data_uri(&r1.sha256).is_some());
        assert!(cache.get_data_uri(&r2.sha256).is_none());
        assert!(cache.get_data_uri(&r3.sha256).is_some());

        let expired_at = Instant::now() - cache.ttl();
        set_last_accessed(&cache, &r1.sha256, expired_at);
        set_last_accessed(&cache, &r3.sha256, expired_at);
        assert!(cache.get_data_uri(&r1.sha256).is_none());
        assert!(cache.get_data_uri(&r3.sha256).is_none());
        assert_eq!(cache.total_stored_bytes(), 0);

        // Oversized item (> 150B raw per-item cap) rejected cleanly without mutating cache.
        let oversized = sample_png_bytes(9, 151);
        assert_eq!(
            cache.put_validated("image/png", &oversized),
            Err(VisionCacheInsertError::PayloadTooLarge)
        );
        assert_eq!(cache.total_stored_bytes(), 0);
    }

    #[test]
    fn base64_data_uri_expansion_is_strictly_bounded_by_max_bytes() {
        // 1) Item whose raw size fits both max_item_bytes and max_bytes (160 <= 200),
        //    but whose Base64 data_uri expands to 238B (> 200B max_bytes), MUST be rejected.
        let tight_cache = VisionByteCache::with_limits(200, 200, Duration::from_secs(60));
        let raw_160 = sample_png_bytes(42, 160);
        assert_eq!(encoded_data_uri_len("image/png", 160), 238);
        assert_eq!(
            tight_cache.put_validated("image/png", &raw_160),
            Err(VisionCacheInsertError::PayloadTooLarge)
        );
        assert_eq!(tight_cache.total_stored_bytes(), 0);
        assert_eq!(tight_cache.entry_count(), 0);

        // 2) Five 200B raw PNGs total 1000B raw (<= 1024B max_bytes), yet each data_uri is 290B
        //    (5 * 290 = 1450B > 1024B). Stored-byte accounting must cap residency at 3 items (870B).
        let cache = VisionByteCache::with_limits(1024, 512, Duration::from_secs(60));
        let per_item_stored = encoded_data_uri_len("image/png", 200);
        assert_eq!(per_item_stored, 290);

        let mut shas = Vec::new();
        for tag in 1..=5u8 {
            let raw = sample_png_bytes(tag, 200);
            let out = cache.put_validated("image/png", &raw).unwrap();
            assert_eq!(out.bytes, 200);
            assert!(
                cache.total_stored_bytes() <= cache.max_bytes(),
                "total_stored_bytes ({}) exceeded max_bytes ({})",
                cache.total_stored_bytes(),
                cache.max_bytes()
            );
            shas.push(out.sha256);
        }

        assert_eq!(cache.entry_count(), 3);
        assert_eq!(cache.total_stored_bytes(), 3 * per_item_stored);
        assert!(cache.get_data_uri(&shas[0]).is_none());
        assert!(cache.get_data_uri(&shas[1]).is_none());
        let mut actual_uri_bytes = 0usize;
        for sha in &shas[2..] {
            let uri = cache.get_data_uri(sha).expect("recent entry must reside");
            actual_uri_bytes += uri.len();
        }
        assert_eq!(actual_uri_bytes, cache.total_stored_bytes());
    }

    #[test]
    fn sliding_ttl_refreshes_on_get_data_uri_hit_and_expires_after_idle() {
        let ttl = Duration::from_secs(60);
        let cache = VisionByteCache::with_limits(4096, 1024, ttl);
        let img = sample_png_bytes(77, 120);
        let put = cache.put_validated("image/png", &img).unwrap();

        let before_hit = Instant::now();
        set_last_accessed(&cache, &put.sha256, before_hit - ttl / 2);
        assert!(cache.get_data_uri(&put.sha256).is_some());
        let refreshed_at = cache.inner.lock().entries[&put.sha256].last_accessed;
        assert!(refreshed_at >= before_hit);

        // Half a TTL later, the old timestamp would expire but the refreshed one stays live.
        set_last_accessed(&cache, &put.sha256, refreshed_at - ttl / 2);
        assert!(cache.get_data_uri(&put.sha256).is_some());

        set_last_accessed(&cache, &put.sha256, Instant::now() - ttl);
        assert!(cache.get_data_uri(&put.sha256).is_none());
        assert_eq!(cache.total_stored_bytes(), 0);
    }

    #[test]
    fn lazy_expiry_purges_stale_entries_before_evicting_live_entries() {
        // Each 120B PNG takes 182 stored bytes; 400B budget fits 2 items (364B), not 3 (546B).
        let cache = VisionByteCache::with_limits(400, 150, Duration::from_secs(60));
        let img_a = sample_png_bytes(10, 120);
        let img_b = sample_png_bytes(11, 120);
        let img_c = sample_png_bytes(12, 120);

        let ra = cache.put_validated("image/png", &img_a).unwrap();
        let rb = cache.put_validated("image/png", &img_b).unwrap();

        // A passes its expiry boundary while recently accessed B stays live.
        assert!(cache.get_data_uri(&rb.sha256).is_some());
        set_last_accessed(&cache, &ra.sha256, Instant::now() - cache.ttl());
        let rc = cache.put_validated("image/png", &img_c).unwrap();

        // Lazy expiry before LRU eviction purges expired A and preserves live B + C.
        assert!(cache.get_data_uri(&ra.sha256).is_none());
        assert!(cache.get_data_uri(&rb.sha256).is_some());
        assert!(cache.get_data_uri(&rc.sha256).is_some());
        assert_eq!(cache.total_stored_bytes(), 182 * 2);
    }

    #[test]
    fn surgical_span_rewriter_preserves_bytes_ignores_text_and_dedups_missing() {
        let cache = VisionByteCache::new();
        let png = sample_png_bytes(7, 32);
        let jpg = sample_jpeg_bytes(8, 32);

        let put_png = cache.put_validated("image/png", &png).unwrap();
        let put_jpg = cache.put_validated("image/jpeg", &jpg).unwrap();

        let png_uri = format!("data:image/png;base64,{}", encode_base64_standard(&png));
        let jpg_uri = format!("data:image/jpeg;base64,{}", encode_base64_standard(&jpg));

        // Fast path: no "cache://" -> 0 hits, None rewritten.
        let plain = r#"[{"role":"user","content":"hello world"}]"#;
        let fast = rewrite_messages_vision_cache(&cache, plain).unwrap();
        assert_eq!(fast.hits, 0);
        assert!(fast.rewritten.is_none());

        // Text mentioning cache:// (both plain string content and type="text" content part, even with
        // image_url-like JSON text inside!) MUST NEVER be touched.
        let tricky_text = format!(
            r#"[
  {{"role": "system", "content": "Never expand cache://deadbeef in plain text"}},
  {{
    "content": [
      {{"text": "Literal cache://{} and fake {{\"type\":\"image_url\",\"image_url\":{{\"url\":\"cache://fake\"}}}}", "type": "text"}},
      {{"image_url": {{"detail": "high", "url": "{}"}}, "type": "image_url"}},
      {{"type": "input_image", "image_url": "{}"}}
    ],
    "role": "user"
  }}
]"#,
            put_png.sha256, put_png.key, put_jpg.key
        );

        let expected_direct = format!(
            r#"[
  {{"role": "system", "content": "Never expand cache://deadbeef in plain text"}},
  {{
    "content": [
      {{"text": "Literal cache://{} and fake {{\"type\":\"image_url\",\"image_url\":{{\"url\":\"cache://fake\"}}}}", "type": "text"}},
      {{"image_url": {{"detail": "high", "url": "{}"}}, "type": "image_url"}},
      {{"type": "input_image", "image_url": "{}"}}
    ],
    "role": "user"
  }}
]"#,
            put_png.sha256, png_uri, jpg_uri
        );

        let rewritten = rewrite_messages_vision_cache(&cache, &tricky_text).unwrap();
        assert_eq!(rewritten.hits, 2);
        assert_eq!(
            rewritten.rewritten.as_deref(),
            Some(expected_direct.as_str())
        );

        // Missing keys: deduplicated in first-seen order across multiple turns.
        let with_missing = format!(
            r#"[
                {{"role":"user","content":[
                    {{"type":"image_url","image_url":{{"url":"cache://miss_b"}}}},
                    {{"type":"image_url","image_url":{{"url":"{}"}}}},
                    {{"type":"image_url","image_url":"cache://miss_a"}},
                    {{"type":"input_image","image_url":"cache://miss_b"}}
                ]}}
            ]"#,
            put_png.key
        );
        let err = rewrite_messages_vision_cache(&cache, &with_missing).unwrap_err();
        assert_eq!(
            err,
            vec!["cache://miss_b".to_string(), "cache://miss_a".to_string()]
        );
    }
}
