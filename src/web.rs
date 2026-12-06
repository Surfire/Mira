use axum::extract::Path;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use rust_embed::Embed;

#[derive(Embed)]
#[folder = "web/"]
struct WebAssets;

#[derive(Embed)]
#[folder = "locales/"]
struct LocaleAssets;

pub async fn serve_index() -> Response {
    serve_web_file("index.html")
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
        Some(content) => (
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
            .into_response(),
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
            resp
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}
