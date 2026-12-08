use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use rust_embed::Embed;

use crate::gateway::{AppState, SESSION_COOKIE_NAME, is_loopback_host};

const WEB_CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; font-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'self'";

#[derive(Embed)]
#[folder = "web/"]
struct WebAssets;

#[derive(Embed)]
#[folder = "locales/"]
struct LocaleAssets;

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

pub async fn serve_index(State(state): State<Arc<AppState>>, req_headers: HeaderMap) -> Response {
    let mut resp = serve_web_file("index.html");
    let host_ok = req_headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .is_none_or(is_loopback_host);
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

pub async fn serve_asset(Path(path): Path<String>) -> Response {
    let clean = path.trim_start_matches('/');
    if clean.is_empty() || clean.contains("..") {
        return StatusCode::BAD_REQUEST.into_response();
    }
    serve_web_file(clean)
}

pub async fn serve_locale(Path(locale): Path<String>) -> Response {
    let file = match locale.as_str() {
        "zh-CN" | "zh" => "zh-CN.json",
        "en-US" | "en" => "en-US.json",
        _ => "zh-CN.json",
    };
    match LocaleAssets::get(file) {
        Some(content) => {
            let mut resp = (
                StatusCode::OK,
                [
                    (
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("application/json; charset=utf-8"),
                    ),
                    (
                        header::CACHE_CONTROL,
                        HeaderValue::from_static("no-store, no-cache, must-revalidate"),
                    ),
                ],
                content.data.into_owned(),
            )
                .into_response();
            apply_security_headers(resp.headers_mut());
            resp
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

fn serve_web_file(path: &str) -> Response {
    match WebAssets::get(path) {
        Some(content) => {
            let mime = mime_guess::from_path(path).first_or_octet_stream();
            let mut resp = (StatusCode::OK, content.data.into_owned()).into_response();
            if let Ok(hv) = HeaderValue::from_str(mime.as_ref()) {
                resp.headers_mut().insert(header::CONTENT_TYPE, hv);
            }
            resp.headers_mut().insert(
                header::CACHE_CONTROL,
                HeaderValue::from_static("no-store, no-cache, must-revalidate"),
            );
            apply_security_headers(resp.headers_mut());
            resp
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}
