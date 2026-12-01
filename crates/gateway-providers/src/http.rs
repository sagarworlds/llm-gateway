//! Helpers shared by HTTP-based provider adapters.

use gateway_core::ProviderError;

/// Longest upstream error body quoted in a [`ProviderError`] message.
const MAX_BODY_CHARS: usize = 300;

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
