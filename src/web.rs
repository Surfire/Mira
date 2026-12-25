use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use rust_embed::{Embed, EmbeddedFile};
use sha2::{Digest, Sha256};

use crate::gateway::{AppState, SESSION_COOKIE_NAME, is_loopback_host};

const WEB_CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; font-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'self'";
const ARTIFACT_SANDBOX_CSP: &str = "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; media-src data: blob:; font-src data:; connect-src 'none'; object-src 'none'; frame-ancestors 'self'; base-uri 'none'; form-action 'none'";
const STATIC_CACHE_CONTROL: &str = "public, max-age=0, must-revalidate";

const ARTIFACT_SANDBOX_HTML: &str = r#"<!doctype html>
<html>
<head><meta charset="utf-8"><title>Mira Artifact Sandbox</title></head>
<body>
<script>
var miraNonce = (new URLSearchParams(location.search)).get("r") || "";
window.addEventListener("message", function onArtifact(ev) {
  var d = ev && ev.data;
  if (!d || d.type !== "mira-artifact-render" || typeof d.html !== "string") return;
  if (miraNonce && d.nonce && String(d.nonce) !== miraNonce) return;
  window.removeEventListener("message", onArtifact);
  document.open();
  document.write(d.html);
  document.close();
});
parent.postMessage({ type: "mira-artifact-ready", nonce: miraNonce }, "*");
</script>
</body>
</html>"#;

#[derive(Embed)]
#[folder = "web/"]
struct WebAssets;

#[derive(Embed)]
#[folder = "locales/"]
struct LocaleAssets;

/// Deterministic 8-char SHA-256 hex digest over all embedded `WebAssets` filenames and hashes.
/// Computed once via `OnceLock` so `/api/version` incurs zero per-request hashing cost.
pub fn web_assets_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST
        .get_or_init(|| {
            let mut paths: Vec<String> = WebAssets::iter().map(|p| p.into_owned()).collect();
            paths.sort();
            let mut hasher = Sha256::new();
            for path in paths {
                hasher.update(path.as_bytes());
                hasher.update(b"\0");
                if let Some(file) = WebAssets::get(&path) {
                    hasher.update(file.metadata.sha256_hash());
                }
                hasher.update(b"\n");
            }
            let digest = hasher.finalize();
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut out = String::with_capacity(8);
            for &b in &digest[..4] {
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            out
        })
        .as_str()
}

fn apply_security_headers(headers: &mut HeaderMap) {
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(WEB_CSP),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        HeaderName::from_static("referrer-policy"),
        HeaderValue::from_static("no-referrer"),
    );
}

fn strong_etag(sha256: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(66);
    out.push('"');
    for &b in sha256 {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out.push('"');
    out
}

fn if_none_match_hits(req_headers: &HeaderMap, etag: &str) -> bool {
    for raw in req_headers.get_all(header::IF_NONE_MATCH) {
        let Ok(val) = raw.to_str() else {
            continue;
        };
        let trimmed = val.trim();
        if trimmed == "*" {
            return true;
        }
        for candidate in trimmed.split(',') {
            let tag = candidate.trim();
            let normalized = tag.strip_prefix("W/").unwrap_or(tag);
            if normalized == etag {
                return true;
            }
        }
    }
    false
}

fn serve_embedded(
    content: EmbeddedFile,
    content_type: Option<HeaderValue>,
    req_headers: &HeaderMap,
) -> Response {
    let etag = strong_etag(&content.metadata.sha256_hash());
    let etag_hv = HeaderValue::from_str(&etag).ok();

    if if_none_match_hits(req_headers, &etag) {
        let mut resp = StatusCode::NOT_MODIFIED.into_response();
        if let Some(hv) = etag_hv {
            resp.headers_mut().insert(header::ETAG, hv);
        }
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static(STATIC_CACHE_CONTROL),
        );
        apply_security_headers(resp.headers_mut());
        return resp;
    }

    let body = match content.data {
        Cow::Borrowed(slice) => Body::from(Bytes::from_static(slice)),
        Cow::Owned(vec) => Body::from(vec),
    };
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::OK;
    if let Some(ct) = content_type {
        resp.headers_mut().insert(header::CONTENT_TYPE, ct);
    }
    if let Some(hv) = etag_hv {
        resp.headers_mut().insert(header::ETAG, hv);
    }
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(STATIC_CACHE_CONTROL),
    );
    apply_security_headers(resp.headers_mut());
    resp
}

pub async fn serve_index(State(state): State<Arc<AppState>>, req_headers: HeaderMap) -> Response {
    let mut resp = serve_web_file("index.html", &req_headers);
    let mut host_headers = req_headers.get_all(header::HOST).iter();
    let host_ok = match (host_headers.next(), host_headers.next()) {
        (None, _) => true,
        (Some(v), None) => v.to_str().ok().is_some_and(is_loopback_host),
        (Some(_), Some(_)) => false,
    };
    if host_ok {
        let cookie = format!(
            "{SESSION_COOKIE_NAME}={}; Path=/; HttpOnly; SameSite=Strict",
            state.session_token
        );
        if let Ok(hv) = HeaderValue::from_str(&cookie) {
            resp.headers_mut().insert(header::SET_COOKIE, hv);
        }
    }
    resp
}

pub async fn serve_artifact_sandbox() -> Response {
    let mut resp = Response::new(Body::from(Bytes::from_static(
        ARTIFACT_SANDBOX_HTML.as_bytes(),
    )));
    *resp.status_mut() = StatusCode::OK;
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(ARTIFACT_SANDBOX_CSP),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        HeaderName::from_static("referrer-policy"),
        HeaderValue::from_static("no-referrer"),
    );
    resp
}

pub async fn serve_asset(Path(path): Path<String>, req_headers: HeaderMap) -> Response {
    let clean = path.trim_start_matches('/');
    if clean.is_empty() || clean.contains("..") {
        return StatusCode::BAD_REQUEST.into_response();
    }
    serve_web_file(clean, &req_headers)
}

pub async fn serve_locale(Path(locale): Path<String>, req_headers: HeaderMap) -> Response {
    let file = match locale.as_str() {
        "zh-CN" | "zh" => "zh-CN.json",
        "en-US" | "en" => "en-US.json",
        _ => "zh-CN.json",
    };
    match LocaleAssets::get(file) {
        Some(content) => serve_embedded(
            content,
            Some(HeaderValue::from_static("application/json; charset=utf-8")),
            &req_headers,
        ),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

fn serve_web_file(path: &str, req_headers: &HeaderMap) -> Response {
    match WebAssets::get(path) {
        Some(content) => {
            let mime = mime_guess::from_path(path).first_or_octet_stream();
            serve_embedded(
                content,
                HeaderValue::from_str(mime.as_ref()).ok(),
                req_headers,
            )
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn web_asset_emits_strong_etag_and_returns_304_on_match() {
        let resp = serve_web_file("index.html", &HeaderMap::new());
        assert_eq!(resp.status(), StatusCode::OK);
        let etag = resp
            .headers()
            .get(header::ETAG)
            .and_then(|v| v.to_str().ok())
            .expect("ETag header must be present")
            .to_string();
        assert!(etag.starts_with('"') && etag.ends_with('"'));
        assert_eq!(
            etag.len(),
            66,
            "strong SHA-256 ETag should be 64 hex chars + quotes"
        );
        assert_eq!(
            resp.headers()
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some(STATIC_CACHE_CONTROL)
        );
        assert!(resp.headers().contains_key(header::CONTENT_SECURITY_POLICY));

        // Exact If-None-Match -> 304 Not Modified with empty body
        let mut cond = HeaderMap::new();
        cond.insert(header::IF_NONE_MATCH, HeaderValue::from_str(&etag).unwrap());
        let resp_304 = serve_web_file("index.html", &cond);
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(
            resp_304
                .headers()
                .get(header::ETAG)
                .and_then(|v| v.to_str().ok()),
            Some(etag.as_str())
        );
        assert!(
            resp_304
                .headers()
                .contains_key(header::CONTENT_SECURITY_POLICY)
        );
        let body_bytes = axum::body::to_bytes(resp_304.into_body(), 1024)
            .await
            .unwrap();
        assert!(body_bytes.is_empty());

        // Weak / multi-tag If-None-Match also hits 304
        let mut weak = HeaderMap::new();
        weak.insert(
            header::IF_NONE_MATCH,
            HeaderValue::from_str(&format!("\"deadbeef\", W/{etag}")).unwrap(),
        );
        let resp_weak = serve_web_file("index.html", &weak);
        assert_eq!(resp_weak.status(), StatusCode::NOT_MODIFIED);

        // Mismatched If-None-Match returns 200 OK
        let mut miss = HeaderMap::new();
        miss.insert(header::IF_NONE_MATCH, HeaderValue::from_static("\"0000\""));
        let resp_miss = serve_web_file("index.html", &miss);
        assert_eq!(resp_miss.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn locale_asset_supports_etag_304() {
        let resp = serve_locale(Path("en-US".to_string()), HeaderMap::new()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let etag = resp
            .headers()
            .get(header::ETAG)
            .and_then(|v| v.to_str().ok())
            .expect("locale ETag must be present")
            .to_string();

        let mut cond = HeaderMap::new();
        cond.insert(header::IF_NONE_MATCH, HeaderValue::from_str(&etag).unwrap());
        let resp_304 = serve_locale(Path("en-US".to_string()), cond).await;
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);
    }

    #[test]
    fn web_assets_digest_is_deterministic_8_hex_chars() {
        let h1 = web_assets_digest();
        let h2 = web_assets_digest();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 8);
        assert!(
            h1.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
    }

    #[tokio::test]
    async fn artifact_sandbox_enforces_isolated_script_csp_and_no_cookie() {
        let resp = serve_artifact_sandbox().await;
        assert_eq!(resp.status(), StatusCode::OK);
        let csp = resp
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok())
            .expect("sandbox CSP must be present");
        assert!(csp.contains("sandbox allow-scripts"));
        assert!(csp.contains("default-src 'none'"));
        assert!(csp.contains("script-src 'unsafe-inline'"));
        assert!(csp.contains("connect-src 'none'"));
        assert!(csp.contains("frame-ancestors 'self'"));
        assert!(!csp.contains("allow-same-origin"));
        assert!(!resp.headers().contains_key(header::SET_COOKIE));
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        assert!(
            std::str::from_utf8(&body)
                .unwrap()
                .contains("mira-artifact-render")
        );
    }
}
