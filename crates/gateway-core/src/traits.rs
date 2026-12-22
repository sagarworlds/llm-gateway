//! Narrow, object-safe traits for every pipeline stage. All are used as
//! `Arc<dyn Trait>`; add behaviour by adding an implementation.

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::{AuthError, ProviderError, RateLimited, UsageError};
use crate::types::{
    CacheKey, CachePreference, ChatRequest, ChatResponse, ChatStream, ClientId, RedactionMap,
    Usage, UsageQuery, UsageRecord, UsageTotals,
};

/// An upstream LLM backend.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Stable provider name, as used in config and logs.
    fn name(&self) -> &str;

    /// Whether this provider can serve `model`.
    fn supports_model(&self, model: &str) -> bool;

    /// Performs a non-streaming completion.
    ///
    /// # Errors
    /// Returns a [`ProviderError`] on transport or upstream failure.
    async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError>;

    /// Starts a streaming completion. Dropping the returned stream cancels the
    /// upstream request.
    ///
    /// # Errors
    /// Returns a [`ProviderError`] if the stream could not be started.
    async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError>;
}

/// Chooses which providers may serve a request.
pub trait RoutingPolicy: Send + Sync {
    /// Ordered list: first is preferred, the rest are fallbacks.
    fn candidates(&self, req: &ChatRequest) -> Vec<Arc<dyn LlmProvider>>;
}

/// Maps a presented gateway API key to a client identity.
pub trait Authenticator: Send + Sync {
    /// Authenticates the bearer token taken from the `Authorization` header.
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidKey`] if the token is absent or unknown.
    fn authenticate(&self, bearer_token: Option<&str>) -> Result<ClientId, AuthError>;
}

/// Converts token usage into a dollar cost.
pub trait PricingTable: Send + Sync {
    /// Cost in USD of `usage` on `provider`/`model`; 0.0 if the model is unpriced.
    fn cost_usd(&self, provider: &str, model: &str, usage: &Usage) -> f64;
}

/// Persists usage records (write side).
#[async_trait]
pub trait UsageSink: Send + Sync {
    /// Stores one record.
    ///
    /// # Errors
    /// Returns [`UsageError`] if the record could not be stored.
    async fn record(&self, rec: UsageRecord) -> Result<(), UsageError>;
}

/// Reports aggregated usage (read side). Split from [`UsageSink`] so a sink
/// that only writes (e.g. a log shipper) need not implement reporting.
#[async_trait]
pub trait UsageReader: Send + Sync {
    /// Totals grouped by client, provider and model, ordered by that key.
    ///
    /// # Errors
    /// Returns [`UsageError`] if the store cannot be queried.
    async fn totals(&self, query: &UsageQuery) -> Result<Vec<UsageTotals>, UsageError>;
}

/// Stores complete responses by [`CacheKey`].
#[async_trait]
pub trait ResponseCache: Send + Sync {
    /// Returns the cached response, if present and not expired.
    async fn get(&self, key: &CacheKey) -> Option<ChatResponse>;

    /// Stores a response. Implementations may evict at any time.
    async fn put(&self, key: CacheKey, resp: ChatResponse);
}

/// Decides whether a request is cacheable and derives its key.
pub trait CacheKeyStrategy: Send + Sync {
    /// `None` means the request must not be cached or served from cache.
    ///
    /// `preference` carries the per-request `X-Gateway-Cache` override, which
    /// is why this takes one more argument than a bare `(req, client)` pair.
    fn key_for(
        &self,
        req: &ChatRequest,
        client: &ClientId,
        preference: CachePreference,
    ) -> Option<CacheKey>;
}

/// Admits or rejects a request from a client, based on its recent traffic.
pub trait RateLimiter: Send + Sync {
    /// Consumes one request's worth of the client's allowance.
    ///
    /// # Errors
    /// Returns [`RateLimited`], with the time to wait, if the client is over
    /// its limit. Clients with no configured limit are always admitted.
    fn check(&self, client: &ClientId) -> Result<(), RateLimited>;
}

/// Masks sensitive values before a request leaves the gateway and puts them
/// back in the response.
///
/// Unlike a per-text `redact(text) -> Redacted`, redaction writes into one
/// [`RedactionMap`] shared by every message of a request. That is what makes
/// numbering per request and "same value, same placeholder" hold across
/// messages (two messages would otherwise each produce `<EMAIL_1>`).
pub trait Redactor: Send + Sync {
    /// Returns `text` with sensitive values replaced by placeholders, each
    /// obtained from [`RedactionMap::placeholder_for`].
    fn redact(&self, text: &str, map: &mut RedactionMap) -> String;

    /// Replaces placeholders issued into `map` with their original values.
    fn restore(&self, text: &str, map: &RedactionMap) -> String;
}

/// Decides which models a client may request.
pub trait ModelPolicy: Send + Sync {
    /// Whether `client` may use `model`, as named in the request (an alias
    /// or a concrete name, before any routing).
    fn allows(&self, client: &ClientId, model: &str) -> bool;
}
