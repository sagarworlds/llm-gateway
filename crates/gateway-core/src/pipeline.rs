//! The request flow. Contains no HTTP code.
//!
//! Stages: authenticate → rate limit → cache lookup → route → provider → cache store →
//! usage metering. Optional stages are `Option`al trait objects on [`Gateway`]
//! added with `with_*` methods, so new stages never change existing callers.

use std::sync::Arc;
use std::time::Instant;

use futures::StreamExt;

use crate::caching::{CacheLookup, ResponseCaching};
use crate::error::{GatewayError, ProviderError};
use crate::metering::{request_stream_usage, StreamCall, UsageMeter};
use crate::traits::{Authenticator, LlmProvider, RateLimiter, RoutingPolicy};
use crate::types::{CachePreference, CacheStatus, ChatRequest, ChatResponse, ChatStream, ClientId};

/// Per-request identity used for log context.
#[derive(Debug, Clone)]
pub struct RequestContext {
    pub request_id: String,
    pub client: ClientId,
    /// Per-request cache override; set by the HTTP layer from a header.
    pub cache_preference: CachePreference,
}

/// Result of running a request through the pipeline.
pub enum GatewayOutput {
    Complete(ChatResponse),
    Stream(ChatStream),
}

/// A pipeline result plus what the HTTP layer needs to describe it.
pub struct GatewayReply {
    pub output: GatewayOutput,
    /// `None` when the cache stage is disabled.
    pub cache: Option<CacheStatus>,
}

/// Orchestrates the pipeline stages, each held behind a trait.
pub struct Gateway {
    auth: Arc<dyn Authenticator>,
    router: Arc<dyn RoutingPolicy>,
    /// `None` disables rate limiting.
    limiter: Option<Arc<dyn RateLimiter>>,
    /// `None` disables usage metering.
    meter: Option<Arc<UsageMeter>>,
    /// `None` disables response caching.
    caching: Option<ResponseCaching>,
}

impl Gateway {
    /// Builds a gateway from its stages.
    pub fn new(auth: Arc<dyn Authenticator>, router: Arc<dyn RoutingPolicy>) -> Self {
        Self {
            auth,
            router,
            limiter: None,
            meter: None,
            caching: None,
        }
    }

    /// Enables per-client rate limiting.
    pub fn with_rate_limiter(mut self, limiter: Arc<dyn RateLimiter>) -> Self {
        self.limiter = Some(limiter);
        self
    }

    /// Enables response caching (non-streaming requests only).
    pub fn with_caching(mut self, caching: ResponseCaching) -> Self {
        self.caching = Some(caching);
        self
    }

    /// Enables usage metering (Phase 2). Stages are added this way, rather
    /// than through `new`, so existing callers keep working.
    pub fn with_usage_meter(mut self, meter: Arc<UsageMeter>) -> Self {
        self.meter = Some(meter);
        self
    }

    /// Authenticates a request, then charges it against the client's rate
    /// limit, and builds its [`RequestContext`].
    ///
    /// Rate limiting happens here, straight after authentication and before
    /// any parsing, caching or provider work, so over-limit requests cost the
    /// gateway almost nothing. Requests that fail authentication consume no
    /// client's allowance.
    ///
    /// # Errors
    /// * [`GatewayError::Unauthorized`] if the token is missing or unknown.
    /// * [`GatewayError::RateLimited`] if the client is over its limit.
    pub fn authenticate(
        &self,
        request_id: &str,
        bearer_token: Option<&str>,
    ) -> Result<RequestContext, GatewayError> {
        let client = match self.auth.authenticate(bearer_token) {
            Ok(client) => client,
            Err(err) => {
                // Logged here, where it is converted; no client identity exists yet.
                tracing::warn!(request_id, error = %err, "authentication failed");
                return Err(err.into());
            }
        };
        if let Some(limiter) = &self.limiter {
            if let Err(err) = limiter.check(&client) {
                tracing::warn!(
                    request_id,
                    client = %client.0,
                    retry_after_ms = u64::try_from(err.retry_after.as_millis()).unwrap_or(u64::MAX),
                    "rate limit exceeded"
                );
                return Err(err.into());
            }
        }
        Ok(RequestContext {
            request_id: request_id.to_owned(),
            client,
            cache_preference: CachePreference::Default,
        })
    }

    /// Runs an authenticated request: streaming if `req.stream`, otherwise a
    /// full completion (served from cache when possible).
    ///
    /// # Errors
    /// * [`GatewayError::BadRequest`] for an empty model or message list.
    /// * [`GatewayError::NoProviderForModel`] if no provider serves the model.
    /// * [`GatewayError::AllProvidersFailed`] if the provider call fails.
    pub async fn handle(
        &self,
        ctx: &RequestContext,
        req: &ChatRequest,
    ) -> Result<GatewayReply, GatewayError> {
        validate(req).inspect_err(|err| log_gateway_error(ctx, &req.model, err))?;
        let started = Instant::now();

        // Streams are never cached in this version (spec §9).
        let mut store_key = None;
        if let (Some(caching), false) = (&self.caching, req.stream) {
            match caching.lookup(ctx, req).await {
                CacheLookup::Hit(resp) => {
                    if let (Some(meter), Some(usage)) = (&self.meter, resp.usage) {
                        meter
                            .record_cache_hit(ctx, &resp.provider, &req.model, usage, started)
                            .await;
                    }
                    return Ok(GatewayReply {
                        output: GatewayOutput::Complete(resp),
                        cache: Some(CacheStatus::Hit),
                    });
                }
                CacheLookup::Miss(key) => store_key = key,
            }
        }

        // No fallback yet: only the preferred candidate is tried.
        let Some(provider) = self.router.candidates(req).into_iter().next() else {
            let err = GatewayError::NoProviderForModel(req.model.clone());
            log_gateway_error(ctx, &req.model, &err);
            return Err(err);
        };

        let output = if req.stream {
            self.handle_stream(ctx, req, provider, started).await?
        } else {
            let resp = self.handle_complete(ctx, req, provider, started).await?;
            if let (Some(caching), Some(key)) = (&self.caching, store_key) {
                caching.store(key, &resp).await;
            }
            GatewayOutput::Complete(resp)
        };
        Ok(GatewayReply {
            output,
            cache: self.caching.as_ref().map(|_| CacheStatus::Miss),
        })
    }

    async fn handle_complete(
        &self,
        ctx: &RequestContext,
        req: &ChatRequest,
        provider: Arc<dyn LlmProvider>,
        started: Instant,
    ) -> Result<ChatResponse, GatewayError> {
        let resp = provider
            .complete(req)
            .await
            .map_err(|err| convert_provider_error(ctx, &req.model, err))?;
        if let Some(meter) = &self.meter {
            match resp.usage {
                Some(usage) => {
                    meter
                        .record(ctx, provider.name(), &req.model, usage, started)
                        .await;
                }
                None => tracing::warn!(
                    request_id = %ctx.request_id,
                    client = %ctx.client.0,
                    provider = provider.name(),
                    model = %req.model,
                    "provider response has no usage; nothing recorded"
                ),
            }
        }
        Ok(resp)
    }

    async fn handle_stream(
        &self,
        ctx: &RequestContext,
        req: &ChatRequest,
        provider: Arc<dyn LlmProvider>,
        started: Instant,
    ) -> Result<GatewayOutput, GatewayError> {
        // With metering on, ask the upstream to report usage in the final chunk.
        let (upstream_req, client_wants_usage) = match &self.meter {
            Some(_) => request_stream_usage(req),
            None => (req.clone(), true),
        };
        let mut stream = provider
            .stream(&upstream_req)
            .await
            .map_err(|err| convert_provider_error(ctx, &req.model, err))?;
        if let Some(meter) = &self.meter {
            let call = StreamCall {
                ctx: ctx.clone(),
                provider: provider.name().to_owned(),
                model: req.model.clone(),
                started,
            };
            stream = meter.clone().wrap_stream(stream, call, client_wants_usage);
        }
        Ok(GatewayOutput::Stream(log_stream_errors(
            ctx.clone(),
            req.model.clone(),
            stream,
        )))
    }
}

/// Rejects requests that no provider could meaningfully serve.
fn validate(req: &ChatRequest) -> Result<(), GatewayError> {
    if req.model.trim().is_empty() {
        return Err(GatewayError::BadRequest("`model` must not be empty".into()));
    }
    if req.messages.is_empty() {
        return Err(GatewayError::BadRequest(
            "`messages` must contain at least one message".into(),
        ));
    }
    Ok(())
}

fn convert_provider_error(ctx: &RequestContext, model: &str, err: ProviderError) -> GatewayError {
    tracing::warn!(
        request_id = %ctx.request_id,
        client = %ctx.client.0,
        provider = %err.provider,
        model,
        status = ?err.status,
        retryable = err.retryable,
        error = %err.message,
        "provider call failed"
    );
    err.into()
}

fn log_gateway_error(ctx: &RequestContext, model: &str, err: &GatewayError) {
    tracing::warn!(
        request_id = %ctx.request_id,
        client = %ctx.client.0,
        model,
        error = %err,
        "request rejected"
    );
}

/// Logs a mid-stream provider error once, as it passes through, so the server
/// layer can forward it to the client without logging again.
fn log_stream_errors(ctx: RequestContext, model: String, stream: ChatStream) -> ChatStream {
    Box::pin(stream.inspect(move |item| {
        if let Err(err) = item {
            tracing::warn!(
                request_id = %ctx.request_id,
                client = %ctx.client.0,
                provider = %err.provider,
                model = %model,
                error = %err.message,
                "provider stream failed"
            );
        }
    }))
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;

    use super::*;
    use crate::error::AuthError;
    use crate::traits::LlmProvider;
    use crate::types::{ChatChunk, Message, Role};

    struct FixedAuth;
    impl Authenticator for FixedAuth {
        fn authenticate(&self, token: Option<&str>) -> Result<ClientId, AuthError> {
            match token {
                Some("good") => Ok(ClientId("c1".into())),
                _ => Err(AuthError::InvalidKey),
            }
        }
    }

    struct EchoProvider;
    #[async_trait]
    impl LlmProvider for EchoProvider {
        fn name(&self) -> &str {
            "echo"
        }
        fn supports_model(&self, _: &str) -> bool {
            true
        }
        async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            Ok(ChatResponse {
                id: "1".into(),
                model: req.model.clone(),
                provider: "echo".into(),
                content: req.messages[0].content.clone(),
                finish_reason: Some("stop".into()),
                usage: None,
            })
        }
        async fn stream(&self, _: &ChatRequest) -> Result<ChatStream, ProviderError> {
            let items: Vec<Result<ChatChunk, ProviderError>> = vec![Ok(ChatChunk::default())];
            Ok(Box::pin(futures::stream::iter(items)))
        }
    }

    struct Routes(Vec<Arc<dyn LlmProvider>>);
    impl RoutingPolicy for Routes {
        fn candidates(&self, _: &ChatRequest) -> Vec<Arc<dyn LlmProvider>> {
            self.0.clone()
        }
    }

    fn gateway(providers: Vec<Arc<dyn LlmProvider>>) -> Gateway {
        Gateway::new(Arc::new(FixedAuth), Arc::new(Routes(providers)))
    }

    fn request(stream: bool) -> ChatRequest {
        ChatRequest {
            model: "m".into(),
            messages: vec![Message {
                role: Role::User,
                content: "hello".into(),
            }],
            temperature: None,
            max_tokens: None,
            stream,
            extra: Default::default(),
        }
    }

    #[test]
    fn authenticate_rejects_unknown_key() {
        let gw = gateway(vec![]);
        assert!(matches!(
            gw.authenticate("r", Some("bad")),
            Err(GatewayError::Unauthorized)
        ));
        assert!(gw.authenticate("r", Some("good")).is_ok());
    }

    #[tokio::test]
    async fn handle_routes_to_first_candidate() {
        let gw = gateway(vec![Arc::new(EchoProvider)]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        let reply = gw.handle(&ctx, &request(false)).await.unwrap();
        assert!(reply.cache.is_none());
        match reply.output {
            GatewayOutput::Complete(resp) => assert_eq!(resp.content, "hello"),
            GatewayOutput::Stream(_) => panic!("expected a complete response"),
        }
        assert!(matches!(
            gw.handle(&ctx, &request(true)).await.unwrap().output,
            GatewayOutput::Stream(_)
        ));
    }

    #[tokio::test]
    async fn handle_without_candidates_is_model_not_found() {
        let gw = gateway(vec![]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        assert!(matches!(
            gw.handle(&ctx, &request(false)).await,
            Err(GatewayError::NoProviderForModel(m)) if m == "m"
        ));
    }

    #[tokio::test]
    async fn handle_rejects_empty_messages() {
        let gw = gateway(vec![Arc::new(EchoProvider)]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        let mut req = request(false);
        req.messages.clear();
        assert!(matches!(
            gw.handle(&ctx, &req).await,
            Err(GatewayError::BadRequest(_))
        ));
    }

    // ---- caching ----

    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use crate::traits::{CacheKeyStrategy, ResponseCache};
    use crate::types::{CacheKey, CachePreference, CacheStatus};

    #[derive(Default)]
    struct CountingProvider {
        calls: AtomicUsize,
    }
    #[async_trait]
    impl LlmProvider for CountingProvider {
        fn name(&self) -> &str {
            "counting"
        }
        fn supports_model(&self, _: &str) -> bool {
            true
        }
        async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(ChatResponse {
                id: "1".into(),
                model: req.model.clone(),
                provider: "counting".into(),
                content: "answer".into(),
                finish_reason: Some("stop".into()),
                usage: None,
            })
        }
        async fn stream(&self, _: &ChatRequest) -> Result<ChatStream, ProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Box::pin(futures::stream::empty()))
        }
    }

    #[derive(Default)]
    struct MapCache(Mutex<HashMap<CacheKey, ChatResponse>>);
    #[async_trait]
    impl ResponseCache for MapCache {
        async fn get(&self, key: &CacheKey) -> Option<ChatResponse> {
            self.0.lock().unwrap().get(key).cloned()
        }
        async fn put(&self, key: CacheKey, resp: ChatResponse) {
            self.0.lock().unwrap().insert(key, resp);
        }
    }

    /// Everything shares one key, unless the client opted out.
    struct OneKey;
    impl CacheKeyStrategy for OneKey {
        fn key_for(
            &self,
            req: &ChatRequest,
            _: &ClientId,
            pref: CachePreference,
        ) -> Option<CacheKey> {
            (!req.stream && pref != CachePreference::Off).then_some(CacheKey([1; 32]))
        }
    }

    fn cached_gateway(provider: Arc<CountingProvider>) -> Gateway {
        gateway(vec![provider]).with_caching(ResponseCaching::new(
            Arc::new(MapCache::default()),
            Arc::new(OneKey),
        ))
    }

    #[tokio::test]
    async fn second_identical_request_is_a_hit_without_a_provider_call() {
        let provider = Arc::new(CountingProvider::default());
        let gw = cached_gateway(provider.clone());
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        let first = gw.handle(&ctx, &request(false)).await.unwrap();
        assert_eq!(first.cache, Some(CacheStatus::Miss));
        let second = gw.handle(&ctx, &request(false)).await.unwrap();
        assert_eq!(second.cache, Some(CacheStatus::Hit));
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn opted_out_requests_always_reach_the_provider() {
        let provider = Arc::new(CountingProvider::default());
        let gw = cached_gateway(provider.clone());
        let mut ctx = gw.authenticate("r", Some("good")).unwrap();
        ctx.cache_preference = CachePreference::Off;

        for _ in 0..2 {
            let reply = gw.handle(&ctx, &request(false)).await.unwrap();
            assert_eq!(reply.cache, Some(CacheStatus::Miss));
        }
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn streams_bypass_the_cache() {
        let provider = Arc::new(CountingProvider::default());
        let gw = cached_gateway(provider.clone());
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        // Warm the cache with a non-streaming call, then stream the same request.
        gw.handle(&ctx, &request(false)).await.unwrap();
        let reply = gw.handle(&ctx, &request(true)).await.unwrap();
        assert!(matches!(reply.output, GatewayOutput::Stream(_)));
        assert_eq!(reply.cache, Some(CacheStatus::Miss));
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
    }

    // ---- rate limiting ----

    use std::time::Duration;

    use crate::error::RateLimited;

    /// Admits `allowed` requests, then rejects.
    struct Allowance(AtomicUsize);
    impl RateLimiter for Allowance {
        fn check(&self, _: &ClientId) -> Result<(), RateLimited> {
            self.0
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .map(|_| ())
                .map_err(|_| RateLimited {
                    retry_after: Duration::from_secs(7),
                })
        }
    }

    #[test]
    fn over_limit_requests_are_rejected_with_retry_after() {
        let gw = gateway(vec![]).with_rate_limiter(Arc::new(Allowance(AtomicUsize::new(2))));
        assert!(gw.authenticate("r", Some("good")).is_ok());
        assert!(gw.authenticate("r", Some("good")).is_ok());
        match gw.authenticate("r", Some("good")) {
            Err(GatewayError::RateLimited { retry_after }) => {
                assert_eq!(retry_after, Duration::from_secs(7));
            }
            other => panic!("expected RateLimited, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn failed_authentication_does_not_consume_allowance() {
        let gw = gateway(vec![]).with_rate_limiter(Arc::new(Allowance(AtomicUsize::new(1))));
        for _ in 0..5 {
            assert!(matches!(
                gw.authenticate("r", Some("bad")),
                Err(GatewayError::Unauthorized)
            ));
        }
        assert!(gw.authenticate("r", Some("good")).is_ok());
    }
}
