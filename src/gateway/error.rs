use axum::Json;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};

use super::auth::cors_headers;

/// Structured, OpenAI-compatible gateway error envelope:
/// `{"error": {"message": ..., "type": ..., "code": ..., "retryable": bool, "hint": ...}}`
/// Always preserves `error.message` for 100% backward compatibility with WebUI & Swift clients.
#[derive(Debug, Clone)]
pub struct MiraError {
    pub status: StatusCode,
    pub message: String,
    pub error_type: &'static str,
    pub code: &'static str,
    pub retryable: bool,
    pub hint: Option<String>,
}

impl MiraError {
    pub fn from_status(status: StatusCode, message: impl Into<String>) -> Self {
        let (error_type, code, retryable, default_hint) = match status {
            StatusCode::BAD_REQUEST => (
                "invalid_request_error",
                "bad_request",
                false,
                Some("Verify request parameters and JSON schema"),
            ),
            StatusCode::UNAUTHORIZED => (
                "authentication_error",
                "unauthorized",
                false,
                Some(
                    "Provide a valid Authorization: Bearer <api_key> header or loopback session cookie",
                ),
            ),
            StatusCode::FORBIDDEN => (
                "permission_error",
                "forbidden",
                false,
                Some("Target resource is outside permitted Mira boundaries"),
            ),
            StatusCode::NOT_FOUND => (
                "not_found_error",
                "not_found",
                false,
                Some("Check the requested resource ID or endpoint path"),
            ),
            StatusCode::METHOD_NOT_ALLOWED => (
                "invalid_request_error",
                "method_not_allowed",
                false,
                Some("Use the HTTP method documented for this endpoint"),
            ),
            StatusCode::CONFLICT => (
                "conflict_error",
                "conflict",
                false,
                Some("Resolve active resource state before retrying"),
            ),
            StatusCode::PAYLOAD_TOO_LARGE => (
                "invalid_request_error",
                "payload_too_large",
                false,
                Some("Reduce request body size or number of inline reference attachments"),
            ),
            StatusCode::UNSUPPORTED_MEDIA_TYPE => (
                "invalid_request_error",
                "unsupported_media_type",
                false,
                Some("Upload a supported PDF, DOCX, or UTF-8 text/code file"),
            ),
            StatusCode::BAD_GATEWAY => (
                "upstream_error",
                "bad_gateway",
                true,
                Some("Upstream inference engine failed; inspect engine logs or retry"),
            ),
            StatusCode::SERVICE_UNAVAILABLE => (
                "service_unavailable",
                "service_unavailable",
                true,
                Some("Ensure the target compute node or local engine is enabled and ready"),
            ),
            StatusCode::GATEWAY_TIMEOUT => (
                "timeout_error",
                "gateway_timeout",
                true,
                Some("Upstream execution timed out; retry or increase job timeout"),
            ),
            _ if status.is_client_error() => ("invalid_request_error", "client_error", false, None),
            _ => (
                "internal_error",
                "internal_error",
                true,
                Some("Inspect Mira daemon logs for diagnostic details"),
            ),
        };
        Self {
            status,
            message: message.into(),
            error_type,
            code,
            retryable,
            hint: default_hint.map(ToString::to_string),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::BAD_REQUEST, message)
    }

    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::UNAUTHORIZED, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::NOT_FOUND, message)
    }

    pub fn method_not_allowed(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::METHOD_NOT_ALLOWED, message)
    }

    pub fn service_unavailable(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::SERVICE_UNAVAILABLE, message)
    }

    pub fn bad_gateway(message: impl Into<String>) -> Self {
        Self::from_status(StatusCode::BAD_GATEWAY, message)
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = code;
        self
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    #[allow(dead_code)]
    pub fn with_retryable(mut self, retryable: bool) -> Self {
        self.retryable = retryable;
        self
    }

    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "error": {
                "message": self.message,
                "type": self.error_type,
                "code": self.code,
                "retryable": self.retryable,
                "hint": self.hint,
            }
        })
    }

    pub fn into_response_with_cors(self, req_headers: &HeaderMap) -> Response {
        let mut resp = (self.status, Json(self.to_json_value())).into_response();
        cors_headers(req_headers, resp.headers_mut());
        resp
    }
}
