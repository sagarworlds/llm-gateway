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
            retry_after: None,
            provider: provider.to_owned(),
            status: None,
            message: format!("timed out after {timeout:?} waiting for upstream"),
            retryable: true,
            detail: None,
        })?
        .map_err(|e| from_transport_error(provider, &e))?;

    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let retry_after = parse_retry_after(response.headers());
    let mut err = match response.text().await {
        Ok(body) => from_status(provider, status.as_u16(), &body),
        Err(e) => {
            // The read error names the upstream URL: keep it out of the
            // client-visible message and in the log detail.
            let mut err = from_status(provider, status.as_u16(), "<unreadable body>");
            err.detail = Some(transport_detail(&e));
            err
        }
    };
    err.retry_after = retry_after;
    Err(err)
}

/// Reads a `Retry-After` header given as whole seconds.
///
/// The HTTP-date form is not interpreted (it needs a clock and is rare for
/// LLM APIs); such a header counts as absent, which only means the caller
/// falls back to its own backoff.
pub fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let seconds: u64 = headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse()
        .ok()?;
    Some(Duration::from_secs(seconds))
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
        retry_after: None,
        provider: provider.to_owned(),
        status: None,
        message: format!("invalid upstream response: {detail}"),
        retryable: false,
        detail: None,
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
        retry_after: None,
        provider: provider.to_owned(),
        status: None,
        message: transport_summary(err).to_owned(),
        retryable: true,
        detail: Some(transport_detail(err)),
    }
}

/// Client-safe description of a transport failure, chosen by error kind.
///
/// `reqwest::Error`'s own text includes the full request URL (host, path and
/// query), which is internal topology and may carry a token from `base_url`.
pub fn transport_summary(err: &reqwest::Error) -> &'static str {
    if err.is_timeout() {
        "timed out waiting for upstream"
    } else if err.is_connect() {
        "could not connect to upstream"
    } else if err.is_body() || err.is_decode() {
        "upstream connection failed while reading the response"
    } else {
        "upstream request failed"
    }
}

/// Full text of a transport failure, URL and causes included, for the server
/// logs only.
pub fn transport_detail(err: &reqwest::Error) -> String {
    let mut text = err.to_string();
    let mut source = std::error::Error::source(err);
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

/// Converts a non-success upstream response into a [`ProviderError`],
/// preferring the OpenAI-style `error.message` over the raw body.
pub fn from_status(provider: &str, status: u16, body: &str) -> ProviderError {
    ProviderError {
        retry_after: None,
        provider: provider.to_owned(),
        status: Some(status),
        message: extract_error_message(body),
        retryable: is_retryable_status(status),
        detail: None,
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

    #[tokio::test]
    async fn transport_errors_hide_the_upstream_url_from_the_message() {
        // Nothing listens on port 1, so the connect fails immediately.
        let url = "http://127.0.0.1:1/internal-path?token=abc123";
        let err = reqwest::Client::new().get(url).send().await.unwrap_err();
        let converted = from_transport_error("oa", &err);

        assert_eq!(converted.message, "could not connect to upstream");
        assert!(converted.retryable);
        for secret in ["127.0.0.1", "internal-path", "abc123"] {
            assert!(!converted.message.contains(secret), "{}", converted.message);
            assert!(!converted.to_string().contains(secret));
        }
        // The server log keeps the full detail.
        let detail = converted.detail.expect("detail for the logs");
        assert!(detail.contains("internal-path?token=abc123"), "{detail}");
    }

    fn headers_with(value: &str) -> reqwest::header::HeaderMap {
        let mut h = reqwest::header::HeaderMap::new();
        h.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_str(value).unwrap(),
        );
        h
    }

    #[test]
    fn retry_after_is_read_as_whole_seconds() {
        assert_eq!(
            parse_retry_after(&headers_with("3")),
            Some(Duration::from_secs(3))
        );
        assert_eq!(
            parse_retry_after(&headers_with(" 0 ")),
            Some(Duration::ZERO)
        );
    }

    #[test]
    fn unusable_retry_after_values_count_as_absent() {
        for bad in [
            "",
            "soon",
            "-1",
            "1.5",
            "Wed, 21 Oct 2026 07:28:00 GMT",
            "99999999999999999999999",
        ] {
            assert_eq!(parse_retry_after(&headers_with(bad)), None, "{bad:?}");
        }
        assert_eq!(parse_retry_after(&reqwest::header::HeaderMap::new()), None);
    }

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
