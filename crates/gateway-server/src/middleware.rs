//! Cross-cutting HTTP concerns: request ids, per-request logging span,
//! access log and the overall request timeout.

use std::time::{Duration, Instant};

use axum::extract::{MatchedPath, Request, State};
use axum::http::{HeaderName, HeaderValue};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use gateway_core::GatewayError;
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt as _;

use crate::api_error::ApiError;

/// Header carrying the request id, accepted from clients and echoed back.
pub const REQUEST_ID_HEADER: HeaderName = HeaderName::from_static("x-request-id");

/// Longest client-supplied request id that is kept.
const MAX_REQUEST_ID_LEN: usize = 64;

/// Limits applied to HTTP traffic.
#[derive(Debug, Clone, Copy)]
pub struct HttpSettings {
    /// Largest accepted request body, in bytes.
    pub max_body_bytes: usize,
    /// Bound on handling a request up to its first response byte. A streamed
    /// body that is already flowing is not cut off by this.
    pub request_timeout: Duration,
    /// A stream that sends nothing for this long is cut off.
    pub stream_idle_timeout: Duration,
}

/// Identifies one request in logs and responses.
#[derive(Debug, Clone)]
pub struct RequestId(pub String);

/// Probes and scrapes: polled constantly, so logged at debug and never traced.
fn is_probe_path(path: &str) -> bool {
    matches!(path, "/health" | "/ready" | "/metrics")
}

/// Gives every request an id and a logging span, and writes the access log.
///
/// Everything logged while the request is handled inherits the span, so each
/// JSON log line carries `request_id` (and `client`, once known) without every
/// call site having to repeat it. The id is taken from a sane `X-Request-Id`
/// header or generated, and is returned in the response.
///
/// `latency_ms` is the time until the response *starts*; for streams the body
/// keeps flowing afterwards.
pub async fn request_context(mut req: Request, next: Next) -> Response {
    let id = req
        .headers()
        .get(&REQUEST_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|v| is_valid_request_id(v))
        .map_or_else(|| uuid::Uuid::new_v4().to_string(), str::to_owned);
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    req.extensions_mut().insert(RequestId(id.clone()));

    // The route template (not the raw path) names the trace, so traces group
    // by endpoint whatever callers request.
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map_or("unmatched", MatchedPath::as_str)
        .to_owned();
    let is_probe = is_probe_path(&path);
    let parent = crate::telemetry::extract_parent_context(req.headers());

    // `client` is filled in by the chat handler once the caller is known. Probes
    // get a debug-level span: still in the logs when asked for, but never
    // exported as traces, where polling would drown out real requests.
    // The `otel.*` and `http.*` fields are OpenTelemetry attributes; they are
    // inert unless trace export is configured.
    macro_rules! request_span {
        ($level:expr) => {
            tracing::span!(
                $level,
                "request",
                request_id = %id,
                client = tracing::field::Empty,
                otel.name = tracing::field::Empty,
                otel.kind = "server",
                otel.status_code = tracing::field::Empty,
                http.request.method = %method,
                http.route = %route,
                http.response.status_code = tracing::field::Empty,
            )
        };
    }
    let span = if is_probe {
        request_span!(tracing::Level::DEBUG)
    } else {
        request_span!(tracing::Level::INFO)
    };
    // Continue the caller's trace if it sent a `traceparent`; a no-op when no
    // trace context arrived or export is off.
    let _ = span.set_parent(parent);
    span.record("otel.name", format!("{method} {route}"));

    let started = Instant::now();
    let mut response = next.run(req).instrument(span.clone()).await;

    if let Ok(value) = HeaderValue::from_str(&id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    let status = response.status().as_u16();
    span.record("http.response.status_code", status);
    if status >= 500 {
        span.record("otel.status_code", "ERROR");
    }
    let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if is_probe {
        // Probes and scrapers poll constantly; keep them out of the normal log.
        tracing::debug!(parent: &span, %method, %path, status, latency_ms, "request completed");
    } else {
        tracing::info!(parent: &span, %method, %path, status, latency_ms, "request completed");
    }
    response
}

/// A client-supplied id is only trusted if it is short and made of safe
/// characters, so it cannot smuggle odd bytes into logs or headers.
fn is_valid_request_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_REQUEST_ID_LEN
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Fails requests that take longer than the overall limit with a `504`.
///
/// This covers reading the body, authentication, cache, every provider
/// attempt (including fallbacks) and the wait for the first stream chunk.
/// Dropping the timed-out future also drops any upstream call in flight.
pub async fn enforce_timeout(
    State(settings): State<HttpSettings>,
    req: Request,
    next: Next,
) -> Response {
    match tokio::time::timeout(settings.request_timeout, next.run(req)).await {
        Ok(response) => response,
        Err(_) => {
            tracing::warn!(
                timeout_secs = settings.request_timeout.as_secs(),
                "request timed out"
            );
            ApiError(GatewayError::Timeout).into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_only_short_safe_request_ids() {
        for ok in ["abc", "req-123_x.y", "A", &"a".repeat(64)] {
            assert!(is_valid_request_id(ok), "{ok}");
        }
        for bad in [
            "",
            "has space",
            "new\nline",
            "quo\"te",
            "ünï",
            &"a".repeat(65),
        ] {
            assert!(!is_valid_request_id(bad), "{bad:?}");
        }
    }
}
