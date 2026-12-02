//! Helpers shared by HTTP-based provider adapters.

use std::time::Duration;

use gateway_core::ProviderError;

/// Longest upstream error body quoted in a [`ProviderError`] message.
const MAX_BODY_CHARS: usize = 300;

/// Sends a prepared request and returns the response only if it succeeded.
///
/// `timeout` bounds the wait for the response headers. With
/// `whole_call_timeout` it also bounds the entire call including the body,
/// which suits complete responses but not streams (they may run longer).
///
/// # Errors
/// A retryable [`ProviderError`] on timeout or transport failure, and one
/// built by [`from_status`] for a non-success status.
pub async fn send_checked(
    provider: &str,
    mut request: reqwest::RequestBuilder,
    timeout: Duration,
    whole_call_timeout: bool,
) -> Result<reqwest::Response, ProviderError> {
    if whole_call_timeout {
        request = request.timeout(timeout);
    }
    let response = tokio::time::timeout(timeout, request.send())
        .await
        .map_err(|_| ProviderError {
            provider: provider.to_owned(),
            status: None,
            message: format!("timed out after {timeout:?} waiting for upstream"),
            retryable: true,
        })?
        .map_err(|e| from_transport_error(provider, &e))?;

    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response
        .text()
        .await
        .unwrap_or_else(|e| format!("<unreadable body: {e}>"));
    Err(from_status(provider, status.as_u16(), &body))
}

/// JSON number for an `f32` setting such as `temperature`.
///
/// `json!(0.2_f32)` widens to `f64` and yields `0.20000000298023224`, which
/// would then be sent upstream. Going through the shortest decimal form of the
/// `f32` keeps the value the client actually wrote.
pub fn f32_to_json(value: f32) -> serde_json::Value {
    value
        .to_string()
        .parse::<f64>()
        .ok()
        .and_then(serde_json::Number::from_f64)
        .map_or(serde_json::Value::Null, serde_json::Value::Number)
}

/// Builds a non-retryable error for a malformed upstream payload.
pub fn invalid_response(provider: &str, detail: impl std::fmt::Display) -> ProviderError {
    ProviderError {
        provider: provider.to_owned(),
        status: None,
        message: format!("invalid upstream response: {detail}"),
        retryable: false,
    }
}

/// Whether an upstream status is worth retrying on another provider:
/// 429 and 5xx are transient; other 4xx are the caller's fault.
pub fn is_retryable_status(status: u16) -> bool {
    status == 429 || (500..600).contains(&status)
}

/// Converts a transport-level failure (connect error, timeout, broken body).
/// All are treated as retryable: the request may succeed elsewhere.
pub fn from_transport_error(provider: &str, err: &reqwest::Error) -> ProviderError {
    ProviderError {
        provider: provider.to_owned(),
        status: None,
        message: err.to_string(),
        retryable: true,
    }
}

/// Converts a non-success upstream response into a [`ProviderError`],
/// preferring the OpenAI-style `error.message` over the raw body.
pub fn from_status(provider: &str, status: u16, body: &str) -> ProviderError {
    ProviderError {
        provider: provider.to_owned(),
        status: Some(status),
        message: extract_error_message(body),
        retryable: is_retryable_status(status),
    }
}

fn extract_error_message(body: &str) -> String {
    let parsed = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_owned));
    let message = parsed.unwrap_or_else(|| body.trim().to_owned());
    if message.is_empty() {
        return "empty error body".to_owned();
    }
    message.chars().take(MAX_BODY_CHARS).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_settings_keep_their_written_value() {
        for (value, expected) in [(0.2_f32, 0.2_f64), (0.7, 0.7), (1.0, 1.0), (0.0, 0.0)] {
            assert_eq!(f32_to_json(value), serde_json::json!(expected), "{value}");
        }
    }

    #[test]
    fn retryable_statuses() {
        for s in [429, 500, 502, 503, 504] {
            assert!(is_retryable_status(s), "{s} should be retryable");
        }
        for s in [400, 401, 403, 404, 422] {
            assert!(!is_retryable_status(s), "{s} should not be retryable");
        }
    }

    #[test]
    fn extracts_openai_error_message() {
        let err = from_status("openai", 401, r#"{"error":{"message":"bad key"}}"#);
        assert_eq!(err.message, "bad key");
        assert_eq!(err.status, Some(401));
        assert!(!err.retryable);
    }

    #[test]
    fn falls_back_to_truncated_raw_body() {
        let err = from_status("openai", 502, &"x".repeat(1000));
        assert_eq!(err.message.len(), MAX_BODY_CHARS);
        assert!(err.retryable);
        assert_eq!(from_status("p", 500, "  ").message, "empty error body");
    }
}
