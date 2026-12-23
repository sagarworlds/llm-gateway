//! Narrow, object-safe traits for every pipeline stage. All are used as
//! `Arc<dyn Trait>`; add behaviour by adding an implementation.

use std::borrow::Cow;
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

/// A provider chosen to serve a request, and the model name to ask it for.
///
/// Routing can map the model a client asked for (an alias like `fast`, or a
/// name another provider uses) to the name this provider actually serves.
#[derive(Clone)]
pub struct Candidate {
    pub provider: Arc<dyn LlmProvider>,
    /// Model name to send to this provider instead of the requested one.
    pub model: Option<String>,
}

impl Candidate {
    /// A provider that is sent the model name exactly as requested.
    pub fn new(provider: Arc<dyn LlmProvider>) -> Self {
        Self {
            provider,
            model: None,
        }
    }

    /// A provider that is sent `model` whatever the client asked for.
    pub fn with_model(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: Some(model.into()),
        }
    }

    /// The model name this candidate is asked for, given what was requested.
    pub fn upstream_model<'a>(&'a self, requested: &'a str) -> &'a str {
        self.model.as_deref().unwrap_or(requested)
    }

    /// The request to send to this candidate: `req` itself when no model is
    /// overridden (no copy), otherwise a copy with the model replaced.
    pub fn request_for<'a>(&self, req: &'a ChatRequest) -> Cow<'a, ChatRequest> {
        match &self.model {
            Some(model) if *model != req.model => {
                let mut copy = req.clone();
                copy.model.clone_from(model);
                Cow::Owned(copy)
            }
            _ => Cow::Borrowed(req),
        }
    }
}

/// Chooses which providers may serve a request.
pub trait RoutingPolicy: Send + Sync {
    /// Ordered list: first is preferred, the rest are fallbacks.
    fn candidates(&self, req: &ChatRequest) -> Vec<Candidate>;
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

    /// Stores several records. The default stores them one by one; a sink
    /// that can write them together (a single transaction) should override it.
    ///
    /// # Errors
    /// Returns [`UsageError`] if the records could not be stored.
    async fn record_batch(&self, recs: Vec<UsageRecord>) -> Result<(), UsageError> {
        for rec in recs {
            self.record(rec).await?;
        }
        Ok(())
    }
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

#[cfg(test)]
mod candidate_tests {
    use async_trait::async_trait;

    use super::*;
    use crate::types::Message;

    struct Dummy;
    #[async_trait]
    impl LlmProvider for Dummy {
        fn name(&self) -> &str {
            "dummy"
        }
        fn supports_model(&self, _: &str) -> bool {
            true
        }
        async fn complete(&self, _: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            unreachable!("not called")
        }
        async fn stream(&self, _: &ChatRequest) -> Result<ChatStream, ProviderError> {
            unreachable!("not called")
        }
    }

    fn request(model: &str) -> ChatRequest {
        ChatRequest {
            model: model.into(),
            messages: vec![Message {
                role: crate::types::Role::User,
                content: "hi".into(),
            }],
            temperature: None,
            max_tokens: None,
            stream: false,
            extra: Default::default(),
        }
    }

    #[test]
    fn a_plain_candidate_sends_the_requested_model_without_copying() {
        let c = Candidate::new(Arc::new(Dummy));
        let req = request("fast");
        assert_eq!(c.upstream_model(&req.model), "fast");
        assert!(matches!(c.request_for(&req), Cow::Borrowed(_)));
    }

    #[test]
    fn an_override_replaces_only_the_model() {
        let c = Candidate::with_model(Arc::new(Dummy), "gpt-4o-mini");
        let mut req = request("fast");
        req.temperature = Some(0.0);
        assert_eq!(c.upstream_model(&req.model), "gpt-4o-mini");
        let sent = c.request_for(&req);
        assert!(matches!(sent, Cow::Owned(_)));
        assert_eq!(sent.model, "gpt-4o-mini");
        assert_eq!(sent.messages, req.messages);
        assert_eq!(sent.temperature, Some(0.0));
        assert_eq!(req.model, "fast", "the original request is untouched");
    }

    #[test]
    fn an_override_equal_to_the_request_needs_no_copy() {
        let c = Candidate::with_model(Arc::new(Dummy), "gpt-4o");
        assert!(matches!(
            c.request_for(&request("gpt-4o")),
            Cow::Borrowed(_)
        ));
    }
}
