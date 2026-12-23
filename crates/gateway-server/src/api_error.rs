//! Mapping of [`GatewayError`] to OpenAI-style error responses (spec §6).

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use gateway_core::GatewayError;
use serde_json::{json, Value};

/// Newtype so `IntoResponse` can be implemented for a core error type.
#[derive(Debug)]
pub struct ApiError(pub GatewayError);

impl From<GatewayError> for ApiError {
    fn from(err: GatewayError) -> Self {
        Self(err)
    }
}

/// Pure description of an error response, separated for unit testing.
#[derive(Debug, PartialEq)]
pub struct ErrorParts {
    pub status: StatusCode,
    pub error_type: &'static str,
    pub message: String,
    /// Seconds for the `Retry-After` header, when applicable.
    pub retry_after_secs: Option<u64>,
}

/// Maps a gateway error to its HTTP status, `error.type` and client message.
///
/// Internal details are withheld from clients; they are in the server logs.
pub fn error_parts(err: &GatewayError) -> ErrorParts {
    let (status, error_type, message, retry_after_secs) = match err {
        GatewayError::Unauthorized => (
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Missing or invalid API key.".to_owned(),
            None,
        ),
        GatewayError::RateLimited { retry_after } => (
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "Rate limit exceeded.".to_owned(),
            // Round up so clients never retry too early.
            Some(retry_after.as_secs() + u64::from(retry_after.subsec_nanos() > 0)),
        ),
        GatewayError::BadRequest(msg) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            msg.clone(),
            None,
        ),
        GatewayError::NoProviderForModel(model) => (
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!("No provider is configured for model `{model}`."),
            None,
        ),
        GatewayError::AllProvidersFailed(errors) => (
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            upstream_message(errors),
            None,
        ),
        GatewayError::ProviderRejected(err) => rejection_parts(err),
        GatewayError::ModelNotAllowed { model } => (
            StatusCode::FORBIDDEN,
            "permission_error",
            format!("This API key is not allowed to use the model `{model}`."),
            None,
        ),
        GatewayError::Timeout => (
            StatusCode::GATEWAY_TIMEOUT,
            "timeout_error",
            "The request timed out.".to_owned(),
            None,
        ),
        GatewayError::PayloadTooLarge { limit_bytes } => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            format!("Request body is larger than the {limit_bytes}-byte limit."),
            None,
        ),
        GatewayError::Internal(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "Internal server error.".to_owned(),
            None,
        ),
    };
    ErrorParts {
        status,
        error_type,
        message,
        retry_after_secs,
    }
}

/// Passes a provider's refusal through, keeping the client's own mistakes
/// distinct from the gateway's.
///
/// * 400 / 422: the client's request is invalid -> 400, with the provider's message.
/// * 404: the provider does not know the model -> 404 `model_not_found`.
/// * Anything else (notably 401/403, which mean the *gateway's* credentials
///   were refused, not the client's) -> 502, so clients are not told their own
///   key is wrong.
fn rejection_parts(
    err: &gateway_core::ProviderError,
) -> (StatusCode, &'static str, String, Option<u64>) {
    let message = format!("{}: {}", err.provider, err.message);
    match err.status {
        Some(400 | 422) => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
        ),
        Some(404) => (StatusCode::NOT_FOUND, "model_not_found", message, None),
        _ => (
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            err.to_string(),
            None,
        ),
    }
}

fn upstream_message(errors: &[gateway_core::ProviderError]) -> String {
    let details: Vec<String> = errors.iter().map(ToString::to_string).collect();
    if details.is_empty() {
        "Upstream provider error.".to_owned()
    } else {
        details.join("; ")
    }
}

/// The OpenAI error envelope: `{"error": {"message", "type", "param", "code"}}`.
pub fn error_body(error_type: &str, message: &str) -> Value {
    json!({ "error": { "message": message, "type": error_type, "param": null, "code": null } })
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let parts = error_parts(&self.0);
        let mut response = (
            parts.status,
            Json(error_body(parts.error_type, &parts.message)),
        )
            .into_response();
        if let Some(secs) = parts.retry_after_secs {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from(secs));
        }
        response
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use gateway_core::ProviderError;

    use super::*;

    #[test]
    fn maps_each_variant_to_spec_status_and_type() {
        let cases = [
            (GatewayError::Unauthorized, 401, "authentication_error"),
            (
                GatewayError::RateLimited {
                    retry_after: Duration::from_millis(1500),
                },
                429,
                "rate_limit_error",
            ),
            (
                GatewayError::BadRequest("x".into()),
                400,
                "invalid_request_error",
            ),
            (
                GatewayError::NoProviderForModel("m".into()),
                404,
                "model_not_found",
            ),
            (
                GatewayError::AllProvidersFailed(vec![]),
                502,
                "upstream_error",
            ),
            (GatewayError::Internal("boom".into()), 500, "internal_error"),
            (GatewayError::Timeout, 504, "timeout_error"),
            (
                GatewayError::ModelNotAllowed { model: "m".into() },
                403,
                "permission_error",
            ),
            (
                GatewayError::PayloadTooLarge { limit_bytes: 10 },
                413,
                "invalid_request_error",
            ),
        ];
        for (err, status, error_type) in cases {
            let parts = error_parts(&err);
            assert_eq!(parts.status.as_u16(), status, "{err:?}");
            assert_eq!(parts.error_type, error_type, "{err:?}");
        }
    }

    #[test]
    fn provider_rejections_are_passed_through_by_status() {
        let rejected = |status: Option<u16>| {
            error_parts(&GatewayError::ProviderRejected(ProviderError {
                retry_after: None,
                provider: "openai".into(),
                status,
                message: "temperature too high".into(),
                retryable: false,
                detail: None,
            }))
        };
        for status in [400, 422] {
            let parts = rejected(Some(status));
            assert_eq!(parts.status.as_u16(), 400);
            assert_eq!(parts.error_type, "invalid_request_error");
            assert_eq!(parts.message, "openai: temperature too high");
        }
        let missing = rejected(Some(404));
        assert_eq!(
            (missing.status.as_u16(), missing.error_type),
            (404, "model_not_found")
        );
        // The gateway's own credentials failing must not read as the client's fault.
        for status in [Some(401), Some(403), Some(418), None] {
            let parts = rejected(status);
            assert_eq!(parts.status.as_u16(), 502, "{status:?}");
            assert_eq!(parts.error_type, "upstream_error");
        }
    }

    #[test]
    fn rate_limit_retry_after_rounds_up() {
        let parts = error_parts(&GatewayError::RateLimited {
            retry_after: Duration::from_millis(1500),
        });
        assert_eq!(parts.retry_after_secs, Some(2));
    }

    #[test]
    fn internal_errors_do_not_leak_details() {
        let parts = error_parts(&GatewayError::Internal("db password".into()));
        assert!(!parts.message.contains("password"));
    }

    #[test]
    fn upstream_message_lists_provider_failures() {
        let err = GatewayError::AllProvidersFailed(vec![ProviderError {
            retry_after: None,
            provider: "openai".into(),
            status: Some(503),
            message: "overloaded".into(),
            retryable: true,
            detail: None,
        }]);
        assert!(error_parts(&err).message.contains("overloaded"));
    }

    #[test]
    fn body_has_openai_shape() {
        let body = error_body("authentication_error", "nope");
        assert_eq!(body["error"]["type"], "authentication_error");
        assert_eq!(body["error"]["message"], "nope");
    }
}
