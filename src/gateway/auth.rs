use axum::Json;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};

use super::AppState;
use super::error::MiraError;

pub const SESSION_COOKIE_NAME: &str = "mira_session";

pub fn is_loopback_host(raw: &str) -> bool {
    let host = raw.trim().to_ascii_lowercase();
    if host.is_empty() || host.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    if let Some(rest) = host.strip_prefix("[::1]") {
        return rest.is_empty()
            || rest
                .strip_prefix(':')
                .is_some_and(|p| p.parse::<u16>().is_ok_and(|n| n > 0));
    }
    let (name, port_opt) = match host.rsplit_once(':') {
        Some((n, p)) if !n.contains(':') => (n, Some(p)),
        _ => (host.as_str(), None),
    };
    if let Some(p) = port_opt
        && !p.parse::<u16>().is_ok_and(|n| n > 0)
    {
        return false;
    }
    matches!(name, "127.0.0.1" | "localhost")
}

pub fn is_valid_loopback_origin(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    let Ok(parsed) = reqwest::Url::parse(trimmed) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || parsed.path() != "/"
    {
        return false;
    }
    matches!(
        parsed.host_str().map(|h| h.to_ascii_lowercase()).as_deref(),
        Some("127.0.0.1" | "localhost" | "[::1]")
    )
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn has_valid_session_cookie(headers: &HeaderMap, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    for cookie_hdr in headers.get_all(header::COOKIE) {
        let Ok(raw) = cookie_hdr.to_str() else {
            continue;
        };
        for pair in raw.split(';') {
            let trimmed = pair.trim();
            if let Some((name, val)) = trimmed.split_once('=')
                && name.trim() == SESSION_COOKIE_NAME
                && constant_time_eq(val.trim().as_bytes(), expected.as_bytes())
            {
                return true;
            }
        }
    }
    false
}

pub(crate) fn cors_headers(req_headers: &HeaderMap, resp_headers: &mut HeaderMap) {
    if let Some(origin) = req_headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        && is_valid_loopback_origin(origin)
        && let Ok(hv) = HeaderValue::from_str(origin.trim())
    {
        resp_headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, hv);
        resp_headers.insert(
            header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
            HeaderValue::from_static("true"),
        );
        resp_headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"),
        );
        resp_headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("authorization, content-type"),
        );
        resp_headers.insert(
            header::ACCESS_CONTROL_MAX_AGE,
            HeaderValue::from_static("86400"),
        );
    }
    resp_headers.insert(header::VARY, HeaderValue::from_static("Origin"));
}

pub(crate) async fn cors_preflight(headers: HeaderMap) -> Response {
    let mut resp = StatusCode::NO_CONTENT.into_response();
    cors_headers(&headers, resp.headers_mut());
    resp
}

pub(crate) fn json_with_cors(
    req_headers: &HeaderMap,
    status: StatusCode,
    body: serde_json::Value,
) -> Response {
    let mut resp = (status, Json(body)).into_response();
    cors_headers(req_headers, resp.headers_mut());
    resp
}

pub(crate) fn json_error(
    req_headers: &HeaderMap,
    status: StatusCode,
    msg: impl Into<String>,
) -> Response {
    MiraError::from_status(status, msg).into_response_with_cors(req_headers)
}

fn check_bearer(headers: &HeaderMap, expected_key: &str) -> bool {
    if expected_key.is_empty() {
        return false;
    }
    let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    auth.strip_prefix("Bearer ")
        .is_some_and(|token| constant_time_eq(token.as_bytes(), expected_key.as_bytes()))
}

/// Zero-trust local access guard for `/api/*` and `/v1/*`:
/// Allows either a valid `Authorization: Bearer <api_key>` token OR an `HttpOnly; SameSite=Strict`
/// session cookie issued on a validated loopback `Host` with strictly parsed loopback `Origin`.
pub(crate) fn check_access(state: &AppState, headers: &HeaderMap) -> bool {
    let expected_key = state.api_key();
    if check_bearer(headers, &expected_key) {
        return true;
    }
    let host_ok = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .is_none_or(is_loopback_host);
    if !host_ok {
        return false;
    }
    let origin_ok = headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .is_none_or(is_valid_loopback_origin);
    if !origin_ok {
        return false;
    }
    has_valid_session_cookie(headers, &state.session_token)
}
