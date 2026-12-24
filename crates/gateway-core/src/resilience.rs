//! Provider health tracking and retry behaviour.
//!
//! Both are optional stages the pipeline consults while walking its candidate
//! providers (see `Gateway::with_provider_health` and `with_retry_policy`).

use async_trait::async_trait;

use crate::error::ProviderError;

/// Decides whether a failed provider call is worth repeating, and waits.
#[async_trait]
pub trait RetryPolicy: Send + Sync {
    /// Called after a retryable failure of the last candidate (there is no
    /// fallback left to move on to). `retries_so_far` counts retries already
    /// made for this request (0 for the first failure).
    ///
    /// Waits as appropriate (backoff, the upstream's `Retry-After`) and
    /// returns `true` if the call should be repeated, or `false` to give up
    /// at once, for example when the upstream asked for a wait that is too long.
    async fn backoff(&self, retries_so_far: u32, err: &ProviderError) -> bool;
}

/// Remembers which providers are failing so that a dead one is not tried on
/// every request while a healthy alternative exists (a circuit breaker).
pub trait ProviderHealth: Send + Sync {
    /// Asks permission to call `provider`. `false` means it is known to be
    /// down; the caller should use another provider if it has one.
    ///
    /// May hand out a single trial call to a provider whose cool-down has
    /// ended, so call it only when about to make that call, and report the
    /// outcome with [`record_success`](Self::record_success) or
    /// [`record_failure`](Self::record_failure).
    fn try_acquire(&self, provider: &str) -> bool;

    /// The provider answered (including with a client error, which says the
    /// provider is up).
    fn record_success(&self, provider: &str);

    /// The provider failed in a way that suggests it is unhealthy: a timeout,
    /// connection failure, `429` or `5xx`.
    fn record_failure(&self, provider: &str);
}
