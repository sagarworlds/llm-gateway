//! Events the pipeline reports so that they can be counted and graphed.
//!
//! Core knows nothing about any metrics system: it calls a
//! [`GatewayObserver`], and the composition root decides what listens
//! (Prometheus, in `gateway-server`). Every method has an empty default, so an
//! observer implements only what it cares about, and a gateway without one
//! pays nothing.

use std::time::Duration;

use crate::types::{ClientId, Usage};

/// How one provider call ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptOutcome {
    /// The provider answered.
    Success,
    /// A transient failure: timeout, connection error, `429` or `5xx`.
    Transient,
    /// The provider refused the request itself (`4xx`).
    Rejected,
}

/// What the response cache did for one request. Not reported when the cache
/// is switched off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheResult {
    /// Answered from the cache.
    Hit,
    /// Answered by an identical request that was already being fetched.
    Coalesced,
    /// Not cached: a provider was called (and the answer stored).
    Miss,
    /// Never eligible for the cache (streaming, or not cacheable).
    Bypass,
}

impl CacheResult {
    /// Stable lowercase name, shared by metrics labels and trace attributes.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Coalesced => "coalesced",
            Self::Miss => "miss",
            Self::Bypass => "bypass",
        }
    }
}

impl AttemptOutcome {
    /// Stable lowercase name, shared by metrics labels and trace attributes.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Transient => "transient",
            Self::Rejected => "rejected",
        }
    }
}

/// Receives notable pipeline events. Implementations must be cheap and must
/// not block: they run on the request path.
pub trait GatewayObserver: Send + Sync {
    /// A request carried a missing or unknown gateway key.
    fn auth_failed(&self) {}

    /// `client` was refused for exceeding its rate limit.
    fn rate_limited(&self, _client: &ClientId) {}

    /// What the cache did for a request from `client`.
    fn cache_result(&self, _client: &ClientId, _result: CacheResult) {}

    /// One call to `provider` finished. For a stream this covers opening the
    /// stream up to its first item. `elapsed` is the time that took.
    fn provider_attempt(&self, _provider: &str, _outcome: AttemptOutcome, _elapsed: Duration) {}

    /// `provider` was passed over because its circuit is open.
    fn provider_skipped(&self, _provider: &str) {}

    /// `provider` is being called again after a transient failure.
    fn provider_retried(&self, _provider: &str) {}

    /// A request's token usage and cost were recorded (`cache_hit` requests
    /// cost nothing but still report their tokens).
    fn usage_recorded(
        &self,
        _client: &ClientId,
        _provider: &str,
        _usage: &Usage,
        _cost_usd: f64,
        _cache_hit: bool,
    ) {
    }
}
