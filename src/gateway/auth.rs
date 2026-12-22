use std::sync::Arc;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use super::AppState;
use super::error::MiraError;

pub const SESSION_COOKIE_NAME: &str = "mira_session";

fn parse_loopback_host(raw: &str) -> Option<(String, Option<u16>)> {
    let host = raw.trim().to_ascii_lowercase();
    if host.is_empty() || host.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return None;
    }
    if let Some(rest) = host.strip_prefix("[::1]") {
        if rest.is_empty() {
            return Some(("[::1]".to_string(), None));
        }
        let port = rest
            .strip_prefix(':')?
            .parse::<u16>()
            .ok()
            .filter(|&n| n > 0)?;
        return Some(("[::1]".to_string(), Some(port)));
    }
    let (name, port_opt) = match host.rsplit_once(':') {
        Some((n, p)) if !n.contains(':') => (n, Some(p)),
        _ => (host.as_str(), None),
    };
    let port = match port_opt {
        Some(p) => Some(p.parse::<u16>().ok().filter(|&n| n > 0)?),
        None => None,
    };
    if matches!(name, "127.0.0.1" | "localhost") {
        Some((name.to_string(), port))
    } else {
        None
    }
}

pub fn is_loopback_host(raw: &str) -> bool {
    parse_loopback_host(raw).is_some()
}

fn parse_loopback_origin(raw: &str) -> Option<(&'static str, String, u16)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return None;
    }
    let parsed = reqwest::Url::parse(trimmed).ok()?;
    let scheme = match parsed.scheme() {
        "http" => "http",
        "https" => "https",
        _ => return None,
    };
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || parsed.path() != "/"
    {
        return None;
    }
    let host = parsed.host_str()?.to_ascii_lowercase();
    if !matches!(host.as_str(), "127.0.0.1" | "localhost" | "[::1]") {
        return None;
    }
    let port = parsed.port_or_known_default().filter(|&p| p > 0)?;
    Some((scheme, host, port))
}

pub fn is_valid_loopback_origin(raw: &str) -> bool {
    parse_loopback_origin(raw).is_some()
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

/// Emit loopback CORS headers for Bearer-authenticated local dev tools.
/// Intentionally NEVER emits `Access-Control-Allow-Credentials: true` so cross-port
/// loopback origins cannot read responses using browser cookies (same-origin requests
/// do not require CORS credentials).
pub(crate) fn cors_headers(req_headers: &HeaderMap, resp_headers: &mut HeaderMap) {
    let mut origins = req_headers.get_all(header::ORIGIN).iter();
    if let (Some(raw), None) = (origins.next(), origins.next())
        && let Ok(origin) = raw.to_str()
        && is_valid_loopback_origin(origin)
        && let Ok(hv) = HeaderValue::from_str(origin.trim())
    {
        resp_headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, hv);
        resp_headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, PUT, PATCH, DELETE, OPTIONS"),
        );
        resp_headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static(
                "authorization, x-api-key, content-type, x-mira-session-id, x-mira-priority",
            ),
        );
        resp_headers.insert(
            header::ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static(
                "X-Mira-Upstream-Ms, X-Mira-TTFT-Ms, X-Mira-Vision-Cache-Hits, X-Mira-Cached-Tokens, X-Mira-Queue-Load-Ms",
            ),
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
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        && auth
            .strip_prefix("Bearer ")
            .is_some_and(|token| constant_time_eq(token.as_bytes(), expected_key.as_bytes()))
    {
        return true;
    }
    // Also accept Anthropic-style `x-api-key: <api_key>` header for `/v1/messages` SDK compatibility.
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|token| constant_time_eq(token.trim().as_bytes(), expected_key.as_bytes()))
}

/// Zero-trust local access guard for `/api/*` and `/v1/*`:
/// Allows either:
/// 1) a valid `Authorization: Bearer <api_key>` token (including from cross-port loopback tools), OR
/// 2) an `HttpOnly; SameSite=Strict` session cookie on a validated loopback `Host` with either
///    no `Origin` header or an `Origin` whose `(host, normalized_port)` strictly matches `Host`.
///
/// Any non-UTF-8 or duplicate `Host` / `Origin` header fails closed.
pub(crate) fn check_access(state: &AppState, headers: &HeaderMap) -> bool {
    let expected_key = state.api_key();
    if check_bearer(headers, &expected_key) {
        return true;
    }

    let mut host_headers = headers.get_all(header::HOST).iter();
    let parsed_host = match (host_headers.next(), host_headers.next()) {
        (None, _) => None,
        (Some(v), None) => match v.to_str().ok().and_then(parse_loopback_host) {
            Some(parsed) => Some(parsed),
            None => return false,
        },
        (Some(_), Some(_)) => return false,
    };

    let mut origin_headers = headers.get_all(header::ORIGIN).iter();
    let origin_ok = match (origin_headers.next(), origin_headers.next()) {
        (None, _) => true,
        (Some(v), None) => {
            let Some((origin_scheme, origin_host, origin_port)) =
                v.to_str().ok().and_then(parse_loopback_origin)
            else {
                return false;
            };
            let Some((req_host, req_port_opt)) = parsed_host else {
                return false;
            };
            let default_port = if origin_scheme == "https" { 443 } else { 80 };
            let req_port = req_port_opt.unwrap_or(default_port);
            origin_host == req_host && origin_port == req_port
        }
        (Some(_), Some(_)) => false,
    };
    if !origin_ok {
        return false;
    }

    has_valid_session_cookie(headers, &state.session_token)
}

/// Unified CORS preflight + zero-trust auth middleware for nested `/api/*` routes.
/// Keeps `/api/i18n/{locale}` public for static Web Studio localization bundles.
pub(crate) async fn api_cors_auth_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        return cors_preflight(req.headers().clone()).await;
    }
    if req.uri().path().starts_with("/i18n/") {
        return next.run(req).await;
    }
    if !check_access(&state, req.headers()) {
        return json_error(req.headers(), StatusCode::UNAUTHORIZED, "unauthorized");
    }
    next.run(req).await
}

/// Unified CORS preflight + zero-trust auth middleware for nested `/v1*` routes.
pub(crate) async fn v1_cors_auth_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        return cors_preflight(req.headers().clone()).await;
    }
    if !check_access(&state, req.headers()) {
        return json_error(req.headers(), StatusCode::UNAUTHORIZED, "invalid API key");
    }
    next.run(req).await
}
