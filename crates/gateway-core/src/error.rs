//! Error types. Each stage has its own narrow error that converts into
//! [`GatewayError`], which the server maps to an OpenAI-style error response.

use std::time::Duration;

use thiserror::Error;

/// A failure reported by an upstream provider adapter.
#[derive(Debug, Clone, Error)]
#[error("provider `{provider}` failed{}: {message}", status_suffix(*.status))]
pub struct ProviderError {
    pub provider: String,
    /// Upstream HTTP status, when the failure came from a response.
    pub status: Option<u16>,
    /// Client-safe summary: it is sent to API clients, so it must not contain
    /// internal addresses (upstream URLs, hosts, query strings).
    pub message: String,
    /// Internal detail for the server logs only (for example the transport
    /// error including the upstream URL); never sent to clients.
    pub detail: Option<String>,
    /// Whether trying another provider could succeed (timeouts, 429, 5xx).
    pub retryable: bool,
    /// How long the upstream asked callers to wait before retrying (its
    /// `Retry-After` header), when it sent one.
    pub retry_after: Option<std::time::Duration>,
}

fn status_suffix(status: Option<u16>) -> String {
    status.map(|s| format!(" (HTTP {s})")).unwrap_or_default()
}

/// Authentication failure; deliberately carries no detail for the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum AuthError {
    #[error("missing or invalid gateway API key")]
    InvalidKey,
}

/// A client exceeded its rate limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("rate limit exceeded, retry after {retry_after:?}")]
pub struct RateLimited {
    /// How long until the client's next request would be admitted.
    pub retry_after: Duration,
}

/// Failure to store or read usage data.
///
/// Storage failures never fail a user's request (they are logged at `warn`);
/// read failures surface as [`GatewayError::Internal`].
#[derive(Debug, Clone, Error)]
pub enum UsageError {
    #[error("usage storage failure: {0}")]
    Storage(String),
}

/// Top-level error returned by the gateway pipeline.
#[derive(Debug, Clone, Error)]
pub enum GatewayError {
    #[error("unauthorized")]
    Unauthorized,
    #[error("rate limited, retry after {retry_after:?}")]
    RateLimited { retry_after: Duration },
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("no provider configured for model `{0}`")]
    NoProviderForModel(String),
    #[error("all providers failed")]
    AllProvidersFailed(Vec<ProviderError>),
    /// The preferred provider refused the request itself (a non-retryable
    /// error such as HTTP 400) and no fallback was attempted. Extends the
    /// spec §6 table so the client sees the provider's actual complaint.
    #[error("request rejected by provider: {0}")]
    ProviderRejected(ProviderError),
    /// The authenticated client may not use the requested model.
    #[error("model `{model}` is not allowed for this client")]
    ModelNotAllowed { model: String },
    /// The request took longer than the gateway's overall limit.
    #[error("request timed out")]
    Timeout,
    /// The request body exceeded the configured size limit.
    #[error("request body exceeds {limit_bytes} bytes")]
    PayloadTooLarge { limit_bytes: usize },
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<AuthError> for GatewayError {
    fn from(_: AuthError) -> Self {
        GatewayError::Unauthorized
    }
}

impl From<RateLimited> for GatewayError {
    fn from(err: RateLimited) -> Self {
        GatewayError::RateLimited {
            retry_after: err.retry_after,
        }
    }
}

impl From<UsageError> for GatewayError {
    fn from(err: UsageError) -> Self {
        GatewayError::Internal(err.to_string())
    }
}

impl From<ProviderError> for GatewayError {
    fn from(err: ProviderError) -> Self {
        GatewayError::AllProvidersFailed(vec![err])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_error_display_includes_status() {
        let err = ProviderError {
            retry_after: None,
            provider: "openai".into(),
            status: Some(503),
            message: "overloaded".into(),
            retryable: true,
            detail: None,
        };
        assert_eq!(
            err.to_string(),
            "provider `openai` failed (HTTP 503): overloaded"
        );
    }

    #[test]
    fn auth_error_becomes_unauthorized() {
        assert!(matches!(
            GatewayError::from(AuthError::InvalidKey),
            GatewayError::Unauthorized
        ));
    }
}
