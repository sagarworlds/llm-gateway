//! The request flow. Contains no HTTP code.
//!
//! Stages: authenticate → rate limit → model access → redact → cache lookup → route →
//! provider → cache store → restore → usage metering. Optional stages are `Option`al trait objects on [`Gateway`]
//! added with `with_*` methods, so new stages never change existing callers.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;

use futures::future::BoxFuture;
use futures::StreamExt;
use tracing::Instrument;

use crate::caching::{CacheLookup, ResponseCaching};
use crate::error::{GatewayError, ProviderError};
use crate::fallback::{final_error, open_stream};
use crate::metering::{
    client_wants_usage, hide_usage, request_stream_usage, StreamCall, UsageMeter,
};
use crate::observe::{AttemptOutcome, CacheResult, GatewayObserver};
use crate::redaction::RedactionStage;
use crate::resilience::{ProviderHealth, RetryPolicy};
use crate::traits::{Authenticator, Candidate, ModelPolicy, RateLimiter, Redactor, RoutingPolicy};
use crate::types::{
    CachePreference, CacheStatus, ChatRequest, ChatResponse, ChatStream, ClientId, RedactionMap,
};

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
    /// Name of the provider that produced the response (for a cache hit, the
    /// provider that originally produced it).
    pub provider: String,
    /// `None` when the cache stage is disabled.
    pub cache: Option<CacheStatus>,
}

/// Orchestrates the pipeline stages, each held behind a trait.
pub struct Gateway {
    auth: Arc<dyn Authenticator>,
    router: Arc<dyn RoutingPolicy>,
    /// `None` disables rate limiting.
    limiter: Option<Arc<dyn RateLimiter>>,
    /// `None` lets every client use every model.
    models: Option<Arc<dyn ModelPolicy>>,
    /// `None` disables usage metering.
    meter: Option<Arc<UsageMeter>>,
    /// `None` disables response caching.
    caching: Option<ResponseCaching>,
    /// `None` means providers are always tried in order (no circuit breaker).
    health: Option<Arc<dyn ProviderHealth>>,
    /// `None` means a failed last-resort provider is not retried.
    retry: Option<Arc<dyn RetryPolicy>>,
    /// `None` reports nothing (no metrics).
    observer: Option<Arc<dyn GatewayObserver>>,
    /// `None` disables PII redaction.
    redaction: Option<RedactionStage>,
}

impl Gateway {
    /// Builds a gateway from its stages.
    pub fn new(auth: Arc<dyn Authenticator>, router: Arc<dyn RoutingPolicy>) -> Self {
        Self {
            auth,
            router,
            limiter: None,
            models: None,
            meter: None,
            caching: None,
            health: None,
            retry: None,
            observer: None,
            redaction: None,
        }
    }

    /// Restricts which models each client may request.
    pub fn with_model_policy(mut self, policy: Arc<dyn ModelPolicy>) -> Self {
        self.models = Some(policy);
        self
    }

    /// Whether `client` may request `model` (always true without a policy).
    /// Used to show each client only the models it can actually use.
    pub fn is_model_allowed(&self, client: &ClientId, model: &str) -> bool {
        self.models
            .as_ref()
            .is_none_or(|policy| policy.allows(client, model))
    }

    /// Enables a circuit breaker: providers that keep failing are skipped
    /// while an alternative exists.
    pub fn with_provider_health(mut self, health: Arc<dyn ProviderHealth>) -> Self {
        self.health = Some(health);
        self
    }

    /// Enables retrying the last-resort provider on transient failures.
    pub fn with_retry_policy(mut self, retry: Arc<dyn RetryPolicy>) -> Self {
        self.retry = Some(retry);
        self
    }

    /// Reports notable events (failed logins, cache results, provider calls,
    /// usage) to `observer`, for metrics.
    pub fn with_observer(mut self, observer: Arc<dyn GatewayObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Tells the observer, if there is one, about an event.
    fn observe(&self, event: impl FnOnce(&dyn GatewayObserver)) {
        if let Some(observer) = &self.observer {
            event(observer.as_ref());
        }
    }

    /// Enables per-client rate limiting.
    pub fn with_rate_limiter(mut self, limiter: Arc<dyn RateLimiter>) -> Self {
        self.limiter = Some(limiter);
        self
    }

    /// Enables PII redaction: requests are masked before the cache and the
    /// provider see them, and responses are restored on the way back.
    pub fn with_redactor(mut self, redactor: Arc<dyn Redactor>) -> Self {
        self.redaction = Some(RedactionStage::new(redactor));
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
                self.observe(|o| o.auth_failed());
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
                self.observe(|o| o.rate_limited(&client));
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
        // Before redaction, the cache and routing, so a cached answer or an
        // unrouted alias can never be a way around a client's restrictions.
        if let Some(policy) = &self.models {
            if !policy.allows(&ctx.client, &req.model) {
                let err = GatewayError::ModelNotAllowed {
                    model: req.model.clone(),
                };
                log_gateway_error(ctx, &req.model, &err);
                return Err(err);
            }
        }
        let started = Instant::now();

        // Mask before anything else sees the request: cache keys, providers
        // and logs only ever handle the masked copy. The cache therefore
        // holds masked responses (no PII at rest) and each response is
        // restored with *this* request's map.
        let (masked, map) = self.redact(ctx, req);
        let req: &ChatRequest = &masked;

        // Streams are never cached in this version (spec §9).
        let mut store_key = None;
        // Held while this request is the one fetching a response that others
        // asked for too; dropping it (any early return below) frees them.
        let mut flight = None;
        match (&self.caching, req.stream) {
            (Some(caching), false) => {
                // Its duration is the time spent waiting on the cache, which for a
                // coalesced request includes waiting for the leader's fetch.
                let span = tracing::info_span!("cache.lookup", result = tracing::field::Empty);
                let lookup = caching.lookup(ctx, req).instrument(span.clone()).await;
                let result = match &lookup {
                    CacheLookup::Hit(_) => CacheResult::Hit,
                    CacheLookup::Coalesced(_) => CacheResult::Coalesced,
                    CacheLookup::Lead(_) | CacheLookup::Miss(Some(_)) => CacheResult::Miss,
                    CacheLookup::Miss(None) => CacheResult::Bypass,
                };
                span.record("result", result.as_str());
                match lookup {
                    CacheLookup::Hit(resp) | CacheLookup::Coalesced(resp) => {
                        return Ok(self
                            .serve_cached(ctx, req, resp, &map, started, result)
                            .await);
                    }
                    CacheLookup::Lead(lead) => {
                        flight = Some(lead);
                        self.observe(|o| o.cache_result(&ctx.client, result));
                    }
                    CacheLookup::Miss(key) => {
                        store_key = key;
                        self.observe(|o| o.cache_result(&ctx.client, result));
                    }
                }
            }
            // The cache is on but streams never use it.
            (Some(_), true) => {
                self.observe(|o| o.cache_result(&ctx.client, CacheResult::Bypass));
            }
            (None, _) => {}
        }

        let candidates = self.router.candidates(req);
        if candidates.is_empty() {
            let err = GatewayError::NoProviderForModel(req.model.clone());
            log_gateway_error(ctx, &req.model, &err);
            return Err(err);
        }

        let (output, provider) = if req.stream {
            let (stream, provider) = self
                .stream_with_fallback(ctx, req, &candidates, started, map)
                .await?;
            (GatewayOutput::Stream(stream), provider)
        } else {
            let resp = self
                .complete_with_fallback(ctx, req, &candidates, started)
                .await?;
            if let Some(caching) = &self.caching {
                match (flight, store_key) {
                    (Some(flight), _) => caching.complete(flight, &resp).await,
                    (None, Some(key)) => caching.store(key, &resp).await,
                    (None, None) => {}
                }
            }
            let provider = resp.provider.clone();
            (GatewayOutput::Complete(self.restore(resp, &map)), provider)
        };
        Ok(GatewayReply {
            output,
            provider,
            cache: self.caching.as_ref().map(|_| CacheStatus::Miss),
        })
    }

    /// Builds the reply for a request answered without calling a provider,
    /// from a cache hit or from an identical request's fetch.
    async fn serve_cached(
        &self,
        ctx: &RequestContext,
        req: &ChatRequest,
        resp: ChatResponse,
        map: &RedactionMap,
        started: Instant,
        result: CacheResult,
    ) -> GatewayReply {
        let resp = self.restore(resp, map);
        self.observe(|o| o.cache_result(&ctx.client, result));
        if let (Some(meter), Some(usage)) = (&self.meter, resp.usage) {
            // Under the name the provider was asked for, so a hit lands in the
            // same usage row group as the miss did.
            let model = self.upstream_model_for(req, &resp.provider);
            meter
                .record_cache_hit(ctx, &resp.provider, &model, usage, started)
                .await;
        }
        GatewayReply {
            provider: resp.provider.clone(),
            output: GatewayOutput::Complete(resp),
            cache: Some(CacheStatus::Hit),
        }
    }

    /// Masks `req`, returning the masked request and its restore map. With no
    /// redactor configured the request is borrowed unchanged.
    fn redact<'r>(
        &self,
        ctx: &RequestContext,
        req: &'r ChatRequest,
    ) -> (Cow<'r, ChatRequest>, Arc<RedactionMap>) {
        let Some(stage) = &self.redaction else {
            return (Cow::Borrowed(req), Arc::new(RedactionMap::default()));
        };
        let (masked, map) = stage.redact_request(req);
        if !map.is_empty() {
            // Counts only: the values themselves must never be logged.
            tracing::debug!(
                request_id = %ctx.request_id,
                client = %ctx.client.0,
                redactions = map.len(),
                "masked sensitive values in request"
            );
        }
        (Cow::Owned(masked), Arc::new(map))
    }

    fn restore(&self, resp: ChatResponse, map: &RedactionMap) -> ChatResponse {
        match &self.redaction {
            Some(stage) if !map.is_empty() => stage.restore_response(resp, map),
            _ => resp,
        }
    }

    /// The model name `provider` is asked for when routing `req`: the rule's
    /// override if there is one, otherwise the requested name.
    fn upstream_model_for(&self, req: &ChatRequest, provider: &str) -> String {
        self.router
            .candidates(req)
            .iter()
            .find(|c| c.provider.name() == provider)
            .map_or_else(
                || req.model.clone(),
                |c| c.upstream_model(&req.model).to_owned(),
            )
    }

    /// Walks `candidates` in order until `attempt` succeeds, applying fallback,
    /// the circuit breaker and retry. Shared by complete and streaming calls so
    /// the two cannot drift apart.
    ///
    /// * Only retryable failures move on to the next candidate; anything else
    ///   ends the chain (see [`final_error`] for what is reported).
    /// * A candidate the circuit breaker reports as down is skipped, unless it
    ///   is the last one: the final candidate is always tried, so a wrong
    ///   breaker can never turn into a total outage.
    /// * Only the last candidate is retried (after backoff), because with a
    ///   fallback available moving on beats hammering a failing provider.
    ///
    /// Returns the successful value and the candidate that produced it.
    async fn run_chain<'a, T>(
        &'a self,
        ctx: &RequestContext,
        model: &str,
        candidates: &'a [Candidate],
        attempt: impl Fn(&'a Candidate) -> BoxFuture<'a, Result<T, ProviderError>>,
    ) -> Result<(T, &'a Candidate), GatewayError> {
        let mut failures = Vec::new();
        let last = candidates.len().saturating_sub(1);
        for (index, candidate) in candidates.iter().enumerate() {
            let name = candidate.provider.name();
            if let Some(health) = &self.health {
                if !health.try_acquire(name) && index != last {
                    tracing::debug!(
                        request_id = %ctx.request_id,
                        provider = name,
                        "skipping provider: circuit open"
                    );
                    self.observe(|o| o.provider_skipped(name));
                    continue;
                }
            }

            let mut retries = 0;
            loop {
                let attempt_started = Instant::now();
                // One span per call, so retries and fallbacks show up as separate
                // children of the request. Only the failure *kind* is recorded:
                // provider error messages can quote parts of the request.
                let span = tracing::info_span!(
                    "provider.call",
                    provider = name,
                    model,
                    attempt = retries + 1,
                    otel.kind = "client",
                    outcome = tracing::field::Empty,
                    otel.status_code = tracing::field::Empty,
                );
                match attempt(candidate).instrument(span.clone()).await {
                    Ok(value) => {
                        span.record("outcome", AttemptOutcome::Success.as_str());
                        self.observe(|o| {
                            o.provider_attempt(
                                name,
                                AttemptOutcome::Success,
                                attempt_started.elapsed(),
                            );
                        });
                        if let Some(health) = &self.health {
                            health.record_success(name);
                        }
                        return Ok((value, candidate));
                    }
                    Err(err) => {
                        log_provider_failure(ctx, model, &err);
                        let outcome = if err.retryable {
                            AttemptOutcome::Transient
                        } else {
                            AttemptOutcome::Rejected
                        };
                        span.record("outcome", outcome.as_str());
                        span.record("otel.status_code", "ERROR");
                        self.observe(|o| {
                            o.provider_attempt(name, outcome, attempt_started.elapsed());
                        });
                        if let Some(health) = &self.health {
                            // Only transient failures say the provider is
                            // unwell; a client error shows it is answering.
                            if err.retryable {
                                health.record_failure(name);
                            } else {
                                health.record_success(name);
                            }
                        }
                        if err.retryable && index == last {
                            if let Some(retry) = &self.retry {
                                if retry.backoff(retries, &err).await {
                                    retries += 1;
                                    self.observe(|o| o.provider_retried(name));
                                    continue;
                                }
                            }
                        }
                        let retryable = err.retryable;
                        failures.push(err);
                        if !retryable {
                            return Err(final_error(failures));
                        }
                        break;
                    }
                }
            }
        }
        Err(final_error(failures))
    }

    /// Completes a request through the candidate chain (see [`Self::run_chain`]).
    async fn complete_with_fallback<'a>(
        &'a self,
        ctx: &RequestContext,
        req: &'a ChatRequest,
        candidates: &'a [Candidate],
        started: Instant,
    ) -> Result<ChatResponse, GatewayError> {
        let ((resp, model), _) = self
            .run_chain(ctx, &req.model, candidates, |candidate| {
                Box::pin(async move {
                    // Each provider is asked for the model name it serves.
                    let upstream = candidate.request_for(req);
                    let resp = candidate.provider.complete(&upstream).await?;
                    Ok((resp, upstream.model.clone()))
                })
            })
            .await?;
        self.record_usage(ctx, &model, &resp, started).await;
        Ok(resp)
    }

    /// Records usage for a provider-served complete response.
    async fn record_usage(
        &self,
        ctx: &RequestContext,
        model: &str,
        resp: &ChatResponse,
        started: Instant,
    ) {
        let Some(meter) = &self.meter else {
            return;
        };
        match resp.usage {
            Some(usage) => {
                meter
                    .record(ctx, &resp.provider, model, usage, started)
                    .await;
            }
            None => tracing::warn!(
                request_id = %ctx.request_id,
                client = %ctx.client.0,
                provider = %resp.provider,
                model,
                "provider response has no usage; nothing recorded"
            ),
        }
    }

    /// Like [`Self::complete_with_fallback`] for streams. Fallback is only
    /// possible until the first chunk is committed, so a stream is accepted
    /// once its first item has arrived intact; failures after that are
    /// delivered to the client as stream errors.
    async fn stream_with_fallback<'a>(
        &'a self,
        ctx: &RequestContext,
        req: &'a ChatRequest,
        candidates: &'a [Candidate],
        started: Instant,
        map: Arc<RedactionMap>,
    ) -> Result<(ChatStream, String), GatewayError> {
        // With metering on, ask the upstream to report usage in the final chunk.
        let (upstream_req, client_wants_usage) = match &self.meter {
            Some(_) => request_stream_usage(req),
            None => (req.clone(), client_wants_usage(req)),
        };

        let upstream_req = &upstream_req;
        let ((mut stream, sent_model), candidate) = self
            .run_chain(ctx, &req.model, candidates, |candidate| {
                Box::pin(async move {
                    let sent = candidate.request_for(upstream_req);
                    let stream = open_stream(candidate.provider.as_ref(), &sent).await?;
                    Ok((stream, sent.model.clone()))
                })
            })
            .await?;
        let provider = &candidate.provider;

        // Restore innermost so metering and logging see the final text flow.
        if let Some(stage) = &self.redaction {
            stream = stage.restore_stream(stream, map);
        }
        if let Some(meter) = &self.meter {
            let call = StreamCall {
                ctx: ctx.clone(),
                provider: provider.name().to_owned(),
                // The name the provider was asked for, which is what prices
                // and usage reports are keyed by.
                model: sent_model,
                started,
            };
            stream = meter.clone().wrap_stream(stream, call, client_wants_usage);
        } else if !client_wants_usage {
            // No meter to strip it, but some adapters always report usage.
            stream = hide_usage(stream);
        }
        let stream = log_stream_errors(ctx.clone(), req.model.clone(), stream);
        Ok((stream, provider.name().to_owned()))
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
    reject_tool_calling(req)?;
    // The canonical response holds a single choice, so `n > 1` would either
    // drop the extra choices (non-streaming) or interleave them into one
    // garbled message (streaming). Reject it up front instead.
    if let Some(n) = req.extra.get("n") {
        if !n.is_null() && n.as_f64() != Some(1.0) {
            return Err(GatewayError::BadRequest(
                "`n` must be 1: the gateway returns a single choice per request".into(),
            ));
        }
    }
    Ok(())
}

/// Refuses tool/function calling, which the gateway does not translate.
///
/// Without this a `tools` request would reach an OpenAI upstream, whose reply
/// carries `tool_calls` instead of text; the canonical response has nowhere
/// to put them, so the client would get an empty message that looks like a
/// success. A clear error is better than a silently wrong answer.
/// Harmless "off" values (`tool_choice: "none"`, empty `tools`) are allowed.
fn reject_tool_calling(req: &ChatRequest) -> Result<(), GatewayError> {
    let in_use = |key: &str, off_value: Option<&str>| match req.extra.get(key) {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Array(items)) => !items.is_empty(),
        Some(serde_json::Value::String(s)) => Some(s.as_str()) != off_value,
        Some(_) => true,
    };
    let used: Vec<&str> = [
        ("tools", None),
        ("functions", None),
        ("tool_choice", Some("none")),
        ("function_call", Some("none")),
    ]
    .into_iter()
    .filter(|(key, off)| in_use(key, *off))
    .map(|(key, _)| key)
    .collect();
    if used.is_empty() {
        return Ok(());
    }
    Err(GatewayError::BadRequest(format!(
        "tool calling is not supported by this gateway; remove {}",
        used.iter()
            .map(|k| format!("`{k}`"))
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

/// Logs one failed provider attempt, once, where it happens.
fn log_provider_failure(ctx: &RequestContext, model: &str, err: &ProviderError) {
    tracing::warn!(
        request_id = %ctx.request_id,
        client = %ctx.client.0,
        provider = %err.provider,
        model,
        status = ?err.status,
        retryable = err.retryable,
        error = %err.message,
        detail = err.detail.as_deref(),
        "provider call failed"
    );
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
                detail = err.detail.as_deref(),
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

    struct Routes(Vec<Candidate>);
    impl RoutingPolicy for Routes {
        fn candidates(&self, _: &ChatRequest) -> Vec<Candidate> {
            self.0.clone()
        }
    }

    fn gateway(providers: Vec<Arc<dyn LlmProvider>>) -> Gateway {
        Gateway::new(
            Arc::new(FixedAuth),
            Arc::new(Routes(providers.into_iter().map(Candidate::new).collect())),
        )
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
    async fn tool_calling_is_rejected_but_off_values_are_fine() {
        let gw = gateway(vec![Arc::new(EchoProvider)]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        for (key, value) in [
            ("tools", serde_json::json!([{ "type": "function" }])),
            ("functions", serde_json::json!([{ "name": "f" }])),
            ("tool_choice", serde_json::json!("auto")),
            ("tool_choice", serde_json::json!({ "type": "function" })),
            ("function_call", serde_json::json!("auto")),
        ] {
            let mut req = request(false);
            req.extra.insert(key.into(), value);
            match gw.handle(&ctx, &req).await {
                Err(GatewayError::BadRequest(msg)) => {
                    assert!(msg.contains(&format!("`{key}`")), "{key}: {msg}");
                }
                other => panic!("{key}: expected BadRequest, got {:?}", other.map(|_| ())),
            }
        }

        for (key, value) in [
            ("tools", serde_json::json!([])),
            ("tools", serde_json::Value::Null),
            ("tool_choice", serde_json::json!("none")),
            ("function_call", serde_json::json!("none")),
        ] {
            let mut req = request(false);
            req.extra.insert(key.into(), value);
            assert!(gw.handle(&ctx, &req).await.is_ok(), "{key} off value");
        }
    }

    /// Allows only the model named "ok".
    struct OnlyOk;
    impl ModelPolicy for OnlyOk {
        fn allows(&self, _: &ClientId, model: &str) -> bool {
            model == "ok"
        }
    }

    #[tokio::test]
    async fn disallowed_models_are_refused_before_any_provider_is_called() {
        let provider = Arc::new(CountingProvider::default());
        let gw = gateway(vec![provider.clone()]).with_model_policy(Arc::new(OnlyOk));
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        let mut denied = request(false);
        denied.model = "secret-model".into();
        assert!(matches!(
            gw.handle(&ctx, &denied).await,
            Err(GatewayError::ModelNotAllowed { model }) if model == "secret-model"
        ));
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);

        let mut allowed = request(false);
        allowed.model = "ok".into();
        assert!(gw.handle(&ctx, &allowed).await.is_ok());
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

    use serde_json::json;

    #[tokio::test]
    async fn handle_rejects_more_than_one_choice() {
        let gw = gateway(vec![Arc::new(EchoProvider)]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        for n in [json!(2), json!(0), json!(-1), json!(1.5), json!("2")] {
            let mut req = request(false);
            req.extra.insert("n".into(), n.clone());
            match gw.handle(&ctx, &req).await {
                Err(GatewayError::BadRequest(msg)) => assert!(msg.contains("`n`"), "{msg}"),
                _ => panic!("n = {n} must be rejected"),
            }
        }
    }

    #[tokio::test]
    async fn handle_accepts_a_single_choice() {
        let gw = gateway(vec![Arc::new(EchoProvider)]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        for n in [json!(1), json!(1.0), json!(null)] {
            let mut req = request(false);
            req.extra.insert("n".into(), n.clone());
            assert!(gw.handle(&ctx, &req).await.is_ok(), "n = {n}");
        }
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

    // ---- redaction ----

    struct SecretRedactor;
    impl Redactor for SecretRedactor {
        fn redact(&self, text: &str, map: &mut RedactionMap) -> String {
            if text.contains("secret@x.com") {
                text.replace(
                    "secret@x.com",
                    &map.placeholder_for("EMAIL", "secret@x.com"),
                )
            } else {
                text.to_owned()
            }
        }
        fn restore(&self, text: &str, map: &RedactionMap) -> String {
            map.restore(text)
        }
    }

    /// Echoes the last message; records what the provider actually received.
    #[derive(Default)]
    struct SpyEcho {
        seen: Mutex<Vec<String>>,
    }
    #[async_trait]
    impl LlmProvider for SpyEcho {
        fn name(&self) -> &str {
            "spy"
        }
        fn supports_model(&self, _: &str) -> bool {
            true
        }
        async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            let text = req.messages.last().unwrap().content.clone();
            self.seen.lock().unwrap().push(text.clone());
            Ok(ChatResponse {
                id: "1".into(),
                model: "m".into(),
                provider: "spy".into(),
                content: format!("echo: {text}"),
                finish_reason: Some("stop".into()),
                usage: None,
            })
        }
        async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError> {
            let text = format!("echo: {}", req.messages.last().unwrap().content);
            self.seen.lock().unwrap().push(text.clone());
            // Three characters per chunk guarantees the placeholder is split.
            let chars: Vec<char> = text.chars().collect();
            let items: Vec<Result<ChatChunk, ProviderError>> = chars
                .chunks(3)
                .map(|c| {
                    Ok(ChatChunk {
                        content: Some(c.iter().collect()),
                        ..Default::default()
                    })
                })
                .collect();
            Ok(Box::pin(futures::stream::iter(items)))
        }
    }

    fn secret_request(stream: bool) -> ChatRequest {
        let mut req = request(stream);
        req.messages[0].content = "mail secret@x.com now".into();
        req
    }

    #[tokio::test]
    async fn provider_sees_only_masked_text_and_client_gets_originals() {
        let spy = Arc::new(SpyEcho::default());
        let gw = gateway(vec![spy.clone()]).with_redactor(Arc::new(SecretRedactor));
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        let reply = gw.handle(&ctx, &secret_request(false)).await.unwrap();
        let GatewayOutput::Complete(resp) = reply.output else {
            panic!("expected a complete response");
        };
        assert_eq!(resp.content, "echo: mail secret@x.com now");
        assert_eq!(spy.seen.lock().unwrap().as_slice(), ["mail <EMAIL_1> now"]);
    }

    #[tokio::test]
    async fn streamed_responses_are_restored_even_when_chunks_split_placeholders() {
        let spy = Arc::new(SpyEcho::default());
        let gw = gateway(vec![spy.clone()]).with_redactor(Arc::new(SecretRedactor));
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        let reply = gw.handle(&ctx, &secret_request(true)).await.unwrap();
        let GatewayOutput::Stream(stream) = reply.output else {
            panic!("expected a stream");
        };
        let text: String = stream
            .map(|c| c.unwrap().content.unwrap_or_default())
            .collect::<Vec<_>>()
            .await
            .concat();
        assert_eq!(text, "echo: mail secret@x.com now");
        assert_eq!(
            spy.seen.lock().unwrap().as_slice(),
            ["echo: mail <EMAIL_1> now"]
        );
    }

    #[tokio::test]
    async fn cache_holds_masked_responses_and_restores_per_request() {
        // Two requests that differ only in the sensitive value mask to the
        // same text, so the second is a cache hit, restored with its own value.
        struct AnyEmail;
        impl Redactor for AnyEmail {
            fn redact(&self, text: &str, map: &mut RedactionMap) -> String {
                let mut out = text.to_owned();
                for value in ["a@x.com", "b@y.org"] {
                    // Register only values actually present, as a real
                    // redactor does, so numbering restarts per request.
                    if out.contains(value) {
                        out = out.replace(value, &map.placeholder_for("EMAIL", value));
                    }
                }
                out
            }
            fn restore(&self, text: &str, map: &RedactionMap) -> String {
                map.restore(text)
            }
        }
        /// Keys on the (masked) message text, like the real strategy.
        struct ContentKey;
        impl CacheKeyStrategy for ContentKey {
            fn key_for(
                &self,
                req: &ChatRequest,
                _: &ClientId,
                _: CachePreference,
            ) -> Option<CacheKey> {
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                req.messages
                    .iter()
                    .for_each(|m| m.content.hash(&mut hasher));
                let mut key = [0u8; 32];
                key[..8].copy_from_slice(&hasher.finish().to_be_bytes());
                Some(CacheKey(key))
            }
        }
        let spy = Arc::new(SpyEcho::default());
        let gw = gateway(vec![spy.clone()])
            .with_redactor(Arc::new(AnyEmail))
            .with_caching(ResponseCaching::new(
                Arc::new(MapCache::default()),
                Arc::new(ContentKey),
            ));
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        let content = |reply: GatewayReply| match reply.output {
            GatewayOutput::Complete(r) => r.content,
            GatewayOutput::Stream(_) => panic!("expected complete"),
        };
        let mut first = request(false);
        first.messages[0].content = "to a@x.com".into();
        let mut second = request(false);
        second.messages[0].content = "to b@y.org".into();

        let first = gw.handle(&ctx, &first).await.unwrap();
        assert_eq!(first.cache, Some(CacheStatus::Miss));
        assert_eq!(content(first), "echo: to a@x.com");
        let second = gw.handle(&ctx, &second).await.unwrap();
        assert_eq!(second.cache, Some(CacheStatus::Hit));
        assert_eq!(content(second), "echo: to b@y.org");
        assert_eq!(spy.seen.lock().unwrap().len(), 1);
    }

    // ---- fallback ----

    /// How a scripted provider fails (or not) for complete and stream calls.
    #[derive(Clone, Copy)]
    enum Script {
        Succeed,
        /// Fails the call itself (before any stream exists).
        Fail {
            retryable: bool,
        },
        /// The stream starts, but its first item is an error.
        StreamFirstItemFails {
            retryable: bool,
        },
        /// The stream delivers one chunk, then fails.
        StreamFailsAfterFirstChunk,
    }

    struct Scripted {
        name: &'static str,
        script: Script,
        calls: AtomicUsize,
    }

    impl Scripted {
        fn new(name: &'static str, script: Script) -> Arc<Self> {
            Arc::new(Self {
                name,
                script,
                calls: AtomicUsize::new(0),
            })
        }
        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
        fn error(&self, retryable: bool) -> ProviderError {
            ProviderError {
                retry_after: None,
                provider: self.name.into(),
                status: Some(if retryable { 503 } else { 400 }),
                message: format!("{} failed", self.name),
                retryable,
                detail: None,
            }
        }
    }

    #[async_trait]
    impl LlmProvider for Scripted {
        fn name(&self) -> &str {
            self.name
        }
        fn supports_model(&self, _: &str) -> bool {
            true
        }
        async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match self.script {
                Script::Fail { retryable } => Err(self.error(retryable)),
                _ => Ok(ChatResponse {
                    id: "1".into(),
                    model: req.model.clone(),
                    provider: self.name.into(),
                    content: format!("from {}", self.name),
                    finish_reason: Some("stop".into()),
                    usage: None,
                }),
            }
        }
        async fn stream(&self, _: &ChatRequest) -> Result<ChatStream, ProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let text = |t: &str| {
                Ok(ChatChunk {
                    content: Some(t.to_owned()),
                    ..Default::default()
                })
            };
            let items: Vec<Result<ChatChunk, ProviderError>> = match self.script {
                Script::Fail { retryable } => return Err(self.error(retryable)),
                Script::StreamFirstItemFails { retryable } => vec![Err(self.error(retryable))],
                Script::StreamFailsAfterFirstChunk => {
                    vec![text(self.name), Err(self.error(true))]
                }
                Script::Succeed => vec![text(self.name), text(" done")],
            };
            Ok(Box::pin(futures::stream::iter(items)))
        }
    }

    async fn run_complete(providers: Vec<Arc<Scripted>>) -> Result<GatewayReply, GatewayError> {
        let list: Vec<Arc<dyn LlmProvider>> = providers
            .into_iter()
            .map(|p| p as Arc<dyn LlmProvider>)
            .collect();
        let gw = gateway(list);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        gw.handle(&ctx, &request(false)).await
    }

    async fn run_stream(
        providers: Vec<Arc<Scripted>>,
    ) -> Result<(String, Vec<Result<ChatChunk, ProviderError>>), GatewayError> {
        let list: Vec<Arc<dyn LlmProvider>> = providers
            .into_iter()
            .map(|p| p as Arc<dyn LlmProvider>)
            .collect();
        let gw = gateway(list);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        let reply = gw.handle(&ctx, &request(true)).await?;
        let GatewayOutput::Stream(stream) = reply.output else {
            panic!("expected a stream");
        };
        Ok((reply.provider, stream.collect().await))
    }

    fn stream_text(items: &[Result<ChatChunk, ProviderError>]) -> String {
        items
            .iter()
            .filter_map(|i| i.as_ref().ok()?.content.clone())
            .collect()
    }

    #[tokio::test]
    async fn a_retryable_failure_falls_back_to_the_next_provider() {
        let primary = Scripted::new("primary", Script::Fail { retryable: true });
        let secondary = Scripted::new("secondary", Script::Succeed);
        let reply = run_complete(vec![primary.clone(), secondary.clone()])
            .await
            .unwrap();
        assert_eq!(reply.provider, "secondary");
        assert!(
            matches!(reply.output, GatewayOutput::Complete(r) if r.content == "from secondary")
        );
        assert_eq!((primary.calls(), secondary.calls()), (1, 1));
    }

    #[tokio::test]
    async fn a_non_retryable_failure_stops_the_chain_and_is_passed_through() {
        let primary = Scripted::new("primary", Script::Fail { retryable: false });
        let secondary = Scripted::new("secondary", Script::Succeed);
        let err = run_complete(vec![primary.clone(), secondary.clone()])
            .await
            .err()
            .unwrap();
        assert!(matches!(err, GatewayError::ProviderRejected(e) if e.provider == "primary"));
        assert_eq!(secondary.calls(), 0, "no fallback after a rejection");
    }

    #[tokio::test]
    async fn exhausting_every_candidate_lists_all_failures() {
        let a = Scripted::new("a", Script::Fail { retryable: true });
        let b = Scripted::new("b", Script::Fail { retryable: true });
        match run_complete(vec![a, b]).await.err().unwrap() {
            GatewayError::AllProvidersFailed(errors) => {
                let names: Vec<_> = errors.iter().map(|e| e.provider.as_str()).collect();
                assert_eq!(names, ["a", "b"]);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn streams_fall_back_when_they_cannot_start() {
        let primary = Scripted::new("primary", Script::Fail { retryable: true });
        let secondary = Scripted::new("secondary", Script::Succeed);
        let (provider, items) = run_stream(vec![primary, secondary]).await.unwrap();
        assert_eq!(provider, "secondary");
        assert_eq!(stream_text(&items), "secondary done");
    }

    #[tokio::test]
    async fn streams_fall_back_when_the_first_item_is_a_retryable_error() {
        let primary = Scripted::new("primary", Script::StreamFirstItemFails { retryable: true });
        let secondary = Scripted::new("secondary", Script::Succeed);
        let (provider, items) = run_stream(vec![primary, secondary.clone()]).await.unwrap();
        assert_eq!(provider, "secondary");
        assert_eq!(stream_text(&items), "secondary done");
        assert_eq!(secondary.calls(), 1);
    }

    #[tokio::test]
    async fn a_non_retryable_first_item_error_is_not_retried_elsewhere() {
        let primary = Scripted::new("primary", Script::StreamFirstItemFails { retryable: false });
        let secondary = Scripted::new("secondary", Script::Succeed);
        let err = run_stream(vec![primary, secondary.clone()])
            .await
            .err()
            .unwrap();
        assert!(matches!(err, GatewayError::ProviderRejected(_)));
        assert_eq!(secondary.calls(), 0);
    }

    #[tokio::test]
    async fn failures_after_the_first_chunk_reach_the_client_without_fallback() {
        let primary = Scripted::new("primary", Script::StreamFailsAfterFirstChunk);
        let secondary = Scripted::new("secondary", Script::Succeed);
        let (provider, items) = run_stream(vec![primary, secondary.clone()]).await.unwrap();
        assert_eq!(provider, "primary");
        assert_eq!(stream_text(&items), "primary");
        assert!(
            items.last().unwrap().is_err(),
            "the error is delivered in-stream"
        );
        assert_eq!(secondary.calls(), 0);
    }

    // ---- per-candidate model names ----

    /// Records the model name each call asked it for, then answers or fails.
    struct ModelSpy {
        name: &'static str,
        fail: bool,
        seen: Mutex<Vec<String>>,
    }

    impl ModelSpy {
        fn new(name: &'static str, fail: bool) -> Arc<Self> {
            Arc::new(Self {
                name,
                fail,
                seen: Mutex::new(Vec::new()),
            })
        }
        fn seen(&self) -> Vec<String> {
            self.seen.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl LlmProvider for ModelSpy {
        fn name(&self) -> &str {
            self.name
        }
        fn supports_model(&self, _: &str) -> bool {
            true
        }
        async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            self.seen.lock().unwrap().push(req.model.clone());
            if self.fail {
                return Err(ProviderError {
                    retry_after: None,
                    provider: self.name.into(),
                    status: Some(503),
                    message: "down".into(),
                    detail: None,
                    retryable: true,
                });
            }
            Ok(ChatResponse {
                id: "1".into(),
                model: req.model.clone(),
                provider: self.name.into(),
                content: "ok".into(),
                finish_reason: Some("stop".into()),
                usage: None,
            })
        }
        async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError> {
            self.seen.lock().unwrap().push(req.model.clone());
            if self.fail {
                return Err(ProviderError {
                    retry_after: None,
                    provider: self.name.into(),
                    status: Some(503),
                    message: "down".into(),
                    detail: None,
                    retryable: true,
                });
            }
            Ok(Box::pin(futures::stream::iter(vec![Ok(ChatChunk {
                content: Some("ok".into()),
                ..Default::default()
            })])))
        }
    }

    fn gateway_with_candidates(candidates: Vec<Candidate>) -> Gateway {
        Gateway::new(Arc::new(FixedAuth), Arc::new(Routes(candidates)))
    }

    #[tokio::test]
    async fn each_candidate_is_asked_for_its_own_model_name() {
        let primary = ModelSpy::new("primary", true);
        let backup = ModelSpy::new("backup", false);
        let gw = gateway_with_candidates(vec![
            Candidate::with_model(primary.clone(), "gpt-4o"),
            Candidate::with_model(backup.clone(), "llama3.1"),
        ]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        let mut req = request(false);
        req.model = "fast".into();
        let reply = gw.handle(&ctx, &req).await.unwrap();

        assert_eq!(reply.provider, "backup");
        assert_eq!(primary.seen(), ["gpt-4o"]);
        assert_eq!(backup.seen(), ["llama3.1"]);
        assert_eq!(req.model, "fast", "the caller's request is not modified");
    }

    #[tokio::test]
    async fn streams_also_use_the_candidates_model_name() {
        let primary = ModelSpy::new("primary", true);
        let backup = ModelSpy::new("backup", false);
        let gw = gateway_with_candidates(vec![
            Candidate::with_model(primary.clone(), "big"),
            Candidate::new(backup.clone()),
        ]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();

        let mut req = request(true);
        req.model = "requested".into();
        let reply = gw.handle(&ctx, &req).await.unwrap();

        assert_eq!(reply.provider, "backup");
        assert_eq!(primary.seen(), ["big"]);
        assert_eq!(
            backup.seen(),
            ["requested"],
            "no override: sent as requested"
        );
    }

    #[tokio::test]
    async fn the_same_provider_can_be_tried_twice_with_different_models() {
        // "Fall back to a cheaper model on the same provider."
        let provider = ModelSpy::new("openai", false);
        let gw = gateway_with_candidates(vec![
            Candidate::with_model(provider.clone(), "gpt-4o"),
            Candidate::with_model(provider.clone(), "gpt-4o-mini"),
        ]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        assert!(gw.handle(&ctx, &request(false)).await.is_ok());
        // The first candidate answered, so the second is never tried.
        assert_eq!(provider.seen(), ["gpt-4o"]);
    }

    // ---- retry and circuit breaker ----

    use std::collections::VecDeque;

    /// Plays back a fixed list of outcomes, one per call, then repeats the last.
    struct Sequenced {
        name: &'static str,
        outcomes: Mutex<VecDeque<Result<(), bool>>>, // Ok = answer, Err(retryable)
        calls: AtomicUsize,
    }

    impl Sequenced {
        fn new(name: &'static str, outcomes: Vec<Result<(), bool>>) -> Arc<Self> {
            Arc::new(Self {
                name,
                outcomes: Mutex::new(outcomes.into()),
                calls: AtomicUsize::new(0),
            })
        }
        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
        fn next(&self) -> Result<(), ProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut queue = self.outcomes.lock().unwrap();
            let outcome = if queue.len() > 1 {
                queue.pop_front().unwrap()
            } else {
                queue.front().cloned().unwrap_or(Ok(()))
            };
            outcome.map_err(|retryable| ProviderError {
                provider: self.name.into(),
                status: Some(if retryable { 503 } else { 400 }),
                message: "failed".into(),
                detail: None,
                retryable,
                retry_after: None,
            })
        }
    }

    #[async_trait]
    impl LlmProvider for Sequenced {
        fn name(&self) -> &str {
            self.name
        }
        fn supports_model(&self, _: &str) -> bool {
            true
        }
        async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            self.next()?;
            Ok(ChatResponse {
                id: "1".into(),
                model: req.model.clone(),
                provider: self.name.into(),
                content: "ok".into(),
                finish_reason: Some("stop".into()),
                usage: None,
            })
        }
        async fn stream(&self, _: &ChatRequest) -> Result<ChatStream, ProviderError> {
            self.next()?;
            Ok(Box::pin(futures::stream::iter(vec![Ok(ChatChunk {
                content: Some("ok".into()),
                ..Default::default()
            })])))
        }
    }

    /// Retries up to `max` times, without waiting.
    struct Retries {
        max: u32,
        asked: AtomicUsize,
    }
    impl Retries {
        fn new(max: u32) -> Arc<Self> {
            Arc::new(Self {
                max,
                asked: AtomicUsize::new(0),
            })
        }
    }
    #[async_trait]
    impl RetryPolicy for Retries {
        async fn backoff(&self, retries_so_far: u32, _: &ProviderError) -> bool {
            self.asked.fetch_add(1, Ordering::SeqCst);
            retries_so_far < self.max
        }
    }

    /// A health record where chosen providers are "down".
    #[derive(Default)]
    struct FakeHealth {
        down: Vec<&'static str>,
        events: Mutex<Vec<String>>,
    }
    impl ProviderHealth for FakeHealth {
        fn try_acquire(&self, provider: &str) -> bool {
            !self.down.contains(&provider)
        }
        fn record_success(&self, provider: &str) {
            self.events.lock().unwrap().push(format!("ok:{provider}"));
        }
        fn record_failure(&self, provider: &str) {
            self.events.lock().unwrap().push(format!("fail:{provider}"));
        }
    }

    fn chain(providers: Vec<Arc<Sequenced>>) -> Gateway {
        gateway_with_candidates(
            providers
                .into_iter()
                .map(|p| Candidate::new(p as Arc<dyn LlmProvider>))
                .collect(),
        )
    }

    async fn call(gw: &Gateway, stream: bool) -> Result<GatewayReply, GatewayError> {
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        gw.handle(&ctx, &request(stream)).await
    }

    #[tokio::test]
    async fn only_the_last_candidate_is_retried() {
        let first = Sequenced::new("first", vec![Err(true)]);
        let last = Sequenced::new("last", vec![Err(true), Ok(())]);
        let gw = chain(vec![first.clone(), last.clone()]).with_retry_policy(Retries::new(1));

        let reply = call(&gw, false).await.unwrap();

        assert_eq!(reply.provider, "last");
        // Falling back beats retrying: the first provider is tried once.
        assert_eq!((first.calls(), last.calls()), (1, 2));
    }

    #[tokio::test]
    async fn a_lone_provider_is_retried_until_the_policy_gives_up() {
        let only = Sequenced::new("only", vec![Err(true)]);
        let policy = Retries::new(2);
        let gw = chain(vec![only.clone()]).with_retry_policy(policy.clone());

        match call(&gw, false).await.err().unwrap() {
            GatewayError::AllProvidersFailed(errors) => assert_eq!(errors.len(), 1),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(only.calls(), 3, "1 try + 2 retries");
        assert_eq!(
            policy.asked.load(Ordering::SeqCst),
            3,
            "asked again after the last retry"
        );
    }

    #[tokio::test]
    async fn rejections_and_unconfigured_retry_are_never_retried() {
        let rejecting = Sequenced::new("rejecting", vec![Err(false)]);
        let gw = chain(vec![rejecting.clone()]).with_retry_policy(Retries::new(5));
        assert!(matches!(
            call(&gw, false).await,
            Err(GatewayError::ProviderRejected(_))
        ));
        assert_eq!(rejecting.calls(), 1);

        let flaky = Sequenced::new("flaky", vec![Err(true)]);
        let no_policy = chain(vec![flaky.clone()]);
        assert!(call(&no_policy, false).await.is_err());
        assert_eq!(flaky.calls(), 1, "no retry policy, no retry");
    }

    #[tokio::test]
    async fn streams_are_retried_when_they_cannot_start() {
        let only = Sequenced::new("only", vec![Err(true), Ok(())]);
        let gw = chain(vec![only.clone()]).with_retry_policy(Retries::new(1));
        let reply = call(&gw, true).await.unwrap();
        assert!(matches!(reply.output, GatewayOutput::Stream(_)));
        assert_eq!(only.calls(), 2);
    }

    #[tokio::test]
    async fn a_provider_the_breaker_reports_down_is_skipped_when_an_alternative_exists() {
        let down = Sequenced::new("down", vec![Ok(())]);
        let up = Sequenced::new("up", vec![Ok(())]);
        let health = Arc::new(FakeHealth {
            down: vec!["down"],
            ..Default::default()
        });
        let gw = chain(vec![down.clone(), up.clone()]).with_provider_health(health);

        let reply = call(&gw, false).await.unwrap();

        assert_eq!(reply.provider, "up");
        assert_eq!(down.calls(), 0, "never contacted while its circuit is open");
    }

    #[tokio::test]
    async fn the_last_candidate_is_tried_even_if_its_circuit_is_open() {
        // Fail open: with nothing else to use, trying beats a guaranteed error.
        let only = Sequenced::new("only", vec![Ok(())]);
        let health = Arc::new(FakeHealth {
            down: vec!["only"],
            ..Default::default()
        });
        let gw = chain(vec![only.clone()]).with_provider_health(health);
        assert!(call(&gw, false).await.is_ok());
        assert_eq!(only.calls(), 1);

        // Same when an earlier candidate is skipped and the last is also "down".
        let a = Sequenced::new("a", vec![Ok(())]);
        let b = Sequenced::new("b", vec![Ok(())]);
        let health = Arc::new(FakeHealth {
            down: vec!["a", "b"],
            ..Default::default()
        });
        let gw = chain(vec![a.clone(), b.clone()]).with_provider_health(health);
        assert_eq!(call(&gw, false).await.unwrap().provider, "b");
        assert_eq!(a.calls(), 0);
    }

    #[tokio::test]
    async fn outcomes_are_reported_to_the_health_record() {
        let health = Arc::new(FakeHealth::default());
        let flaky = Sequenced::new("flaky", vec![Err(true)]);
        let fine = Sequenced::new("fine", vec![Ok(())]);
        let gw = chain(vec![flaky, fine]).with_provider_health(health.clone());
        call(&gw, false).await.unwrap();
        assert_eq!(*health.events.lock().unwrap(), ["fail:flaky", "ok:fine"]);

        // A client error shows the provider is answering, so it counts as healthy.
        let health = Arc::new(FakeHealth::default());
        let strict = Sequenced::new("strict", vec![Err(false)]);
        let gw = chain(vec![strict]).with_provider_health(health.clone());
        assert!(call(&gw, false).await.is_err());
        assert_eq!(*health.events.lock().unwrap(), ["ok:strict"]);
    }

    // ---- single-flight caching ----

    /// Waits before delegating, so concurrent requests overlap in time.
    struct Delayed {
        inner: Arc<dyn LlmProvider>,
        delay: std::time::Duration,
    }
    #[async_trait]
    impl LlmProvider for Delayed {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn supports_model(&self, model: &str) -> bool {
            self.inner.supports_model(model)
        }
        async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
            tokio::time::sleep(self.delay).await;
            self.inner.complete(req).await
        }
        async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError> {
            self.inner.stream(req).await
        }
    }

    fn delayed_cached_gateway(inner: Arc<dyn LlmProvider>) -> Gateway {
        let slow = Arc::new(Delayed {
            inner,
            delay: std::time::Duration::from_millis(60),
        });
        gateway(vec![slow]).with_caching(ResponseCaching::new(
            Arc::new(MapCache::default()),
            Arc::new(OneKey),
        ))
    }

    #[tokio::test]
    async fn a_burst_of_identical_requests_makes_one_provider_call() {
        let provider = Arc::new(CountingProvider::default());
        let gw = delayed_cached_gateway(provider.clone());
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        let req = request(false);

        let replies = futures::future::join_all((0..6).map(|_| gw.handle(&ctx, &req))).await;

        assert_eq!(
            provider.calls.load(Ordering::SeqCst),
            1,
            "one fetch for six requests"
        );
        let mut misses = 0;
        for reply in replies {
            let reply = reply.unwrap();
            if reply.cache == Some(CacheStatus::Miss) {
                misses += 1;
            }
            let GatewayOutput::Complete(resp) = reply.output else {
                panic!("expected a complete response");
            };
            assert_eq!(resp.content, "answer", "everyone gets the same answer");
        }
        assert_eq!(
            misses, 1,
            "only the leader is a miss; the rest were served from its result"
        );
    }

    #[tokio::test]
    async fn waiters_are_not_stranded_when_the_leader_fails() {
        // The first call fails; every later one succeeds.
        let flaky = Sequenced::new("flaky", vec![Err(true), Ok(())]);
        let gw = delayed_cached_gateway(flaky.clone());
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        let req = request(false);

        let replies = futures::future::join_all((0..3).map(|_| gw.handle(&ctx, &req))).await;

        let failed = replies.iter().filter(|r| r.is_err()).count();
        assert_eq!(failed, 1, "only the leader saw the failure");
        // The two released waiters fetched for themselves and succeeded.
        assert_eq!(replies.iter().filter(|r| r.is_ok()).count(), 2);
        assert_eq!(flaky.calls(), 3);
    }

    #[tokio::test]
    async fn opted_out_requests_are_not_coalesced() {
        // `X-Gateway-Cache: off` bypasses the cache stage entirely, so such
        // requests are never held up behind (or merged into) another fetch.
        let provider = Arc::new(CountingProvider::default());
        let gw = delayed_cached_gateway(provider.clone());
        let mut ctx = gw.authenticate("r", Some("good")).unwrap();
        let req = request(false);
        ctx.cache_preference = CachePreference::Off;

        let replies = futures::future::join_all((0..3).map(|_| gw.handle(&ctx, &req))).await;

        assert!(replies.iter().all(|r| r.is_ok()));
        assert_eq!(
            provider.calls.load(Ordering::SeqCst),
            3,
            "opted out: no coalescing"
        );
    }

    // ---- observer events ----

    /// Writes every event it hears as a short string.
    #[derive(Default)]
    struct Recorder {
        events: Mutex<Vec<String>>,
    }
    impl Recorder {
        fn push(&self, event: String) {
            self.events.lock().unwrap().push(event);
        }
        fn events(&self) -> Vec<String> {
            self.events.lock().unwrap().clone()
        }
        fn count(&self, event: &str) -> usize {
            self.events().iter().filter(|e| e.as_str() == event).count()
        }
    }
    impl GatewayObserver for Recorder {
        fn auth_failed(&self) {
            self.push("auth_failed".into());
        }
        fn rate_limited(&self, client: &ClientId) {
            self.push(format!("rate_limited:{}", client.0));
        }
        fn cache_result(&self, _: &ClientId, result: CacheResult) {
            self.push(format!("cache:{result:?}"));
        }
        fn provider_attempt(
            &self,
            provider: &str,
            outcome: AttemptOutcome,
            _: std::time::Duration,
        ) {
            self.push(format!("attempt:{provider}:{outcome:?}"));
        }
        fn provider_skipped(&self, provider: &str) {
            self.push(format!("skipped:{provider}"));
        }
        fn provider_retried(&self, provider: &str) {
            self.push(format!("retried:{provider}"));
        }
    }

    #[test]
    fn failed_logins_and_rate_limits_are_reported() {
        let recorder = Arc::new(Recorder::default());
        let gw = gateway(vec![])
            .with_rate_limiter(Arc::new(Allowance(AtomicUsize::new(1))))
            .with_observer(recorder.clone());

        assert!(gw.authenticate("r", Some("bad")).is_err());
        assert!(gw.authenticate("r", None).is_err());
        assert!(gw.authenticate("r", Some("good")).is_ok());
        assert!(
            gw.authenticate("r", Some("good")).is_err(),
            "over the limit"
        );

        assert_eq!(recorder.count("auth_failed"), 2);
        assert_eq!(recorder.count("rate_limited:c1"), 1);
    }

    #[tokio::test]
    async fn every_cache_outcome_is_reported() {
        let recorder = Arc::new(Recorder::default());
        let provider = Arc::new(CountingProvider::default());
        let gw = cached_gateway(provider).with_observer(recorder.clone());
        let mut ctx = gw.authenticate("r", Some("good")).unwrap();

        gw.handle(&ctx, &request(false)).await.unwrap(); // miss
        gw.handle(&ctx, &request(false)).await.unwrap(); // hit
        gw.handle(&ctx, &request(true)).await.unwrap(); // streams never use the cache
        ctx.cache_preference = CachePreference::Off;
        gw.handle(&ctx, &request(false)).await.unwrap(); // opted out

        let cache: Vec<_> = recorder
            .events()
            .into_iter()
            .filter(|e| e.starts_with("cache:"))
            .collect();
        assert_eq!(
            cache,
            ["cache:Miss", "cache:Hit", "cache:Bypass", "cache:Bypass"]
        );
    }

    #[tokio::test]
    async fn a_coalesced_burst_reports_one_miss_and_the_rest_coalesced() {
        let recorder = Arc::new(Recorder::default());
        let gw = delayed_cached_gateway(Arc::new(CountingProvider::default()))
            .with_observer(recorder.clone());
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        let req = request(false);

        futures::future::join_all((0..5).map(|_| gw.handle(&ctx, &req))).await;

        assert_eq!(recorder.count("cache:Miss"), 1);
        assert_eq!(recorder.count("cache:Coalesced"), 4);
    }

    #[tokio::test]
    async fn no_cache_events_when_the_cache_is_off() {
        let recorder = Arc::new(Recorder::default());
        let gw =
            gateway(vec![Arc::new(CountingProvider::default())]).with_observer(recorder.clone());
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        gw.handle(&ctx, &request(false)).await.unwrap();
        assert!(recorder.events().iter().all(|e| !e.starts_with("cache:")));
    }

    #[tokio::test]
    async fn provider_calls_are_reported_with_their_outcome() {
        let recorder = Arc::new(Recorder::default());
        let gw = chain(vec![
            Sequenced::new("flaky", vec![Err(true)]),
            Sequenced::new("fine", vec![Ok(())]),
        ])
        .with_observer(recorder.clone());
        call(&gw, false).await.unwrap();
        assert_eq!(
            recorder.events(),
            ["attempt:flaky:Transient", "attempt:fine:Success"]
        );

        let recorder = Arc::new(Recorder::default());
        let gw =
            chain(vec![Sequenced::new("strict", vec![Err(false)])]).with_observer(recorder.clone());
        assert!(call(&gw, false).await.is_err());
        assert_eq!(recorder.events(), ["attempt:strict:Rejected"]);
    }

    #[tokio::test]
    async fn skips_and_retries_are_reported() {
        let recorder = Arc::new(Recorder::default());
        let health = Arc::new(FakeHealth {
            down: vec!["down"],
            ..Default::default()
        });
        let gw = chain(vec![
            Sequenced::new("down", vec![Ok(())]),
            Sequenced::new("last", vec![Err(true), Ok(())]),
        ])
        .with_provider_health(health)
        .with_retry_policy(Retries::new(1))
        .with_observer(recorder.clone());

        call(&gw, false).await.unwrap();

        assert_eq!(
            recorder.events(),
            [
                "skipped:down",
                "attempt:last:Transient",
                "retried:last",
                "attempt:last:Success",
            ]
        );
    }

    // ---- trace spans ----

    type FieldMap = std::collections::BTreeMap<String, String>;

    /// A span as it was when it closed.
    struct Finished {
        thread: std::thread::ThreadId,
        name: String,
        fields: FieldMap,
    }

    /// Records every span that closes, process-wide. It is installed as the
    /// *global* subscriber on purpose: with per-test (thread-local) subscribers,
    /// `tracing` can cache a span callsite as disabled after a thread with no
    /// subscriber registers it first, and tests running in parallel then lose
    /// their spans at random. Each test reads back only its own thread's spans.
    #[derive(Default)]
    struct SpanStore {
        open: Mutex<std::collections::HashMap<u64, Finished>>,
        done: Mutex<Vec<Finished>>,
    }

    struct Fields<'a>(&'a mut FieldMap);
    impl tracing::field::Visit for Fields<'_> {
        fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
            self.0.insert(
                f.name().to_owned(),
                format!("{v:?}").trim_matches('"').to_owned(),
            );
        }
    }

    struct StoreLayer(&'static SpanStore);
    impl<S> tracing_subscriber::Layer<S> for StoreLayer
    where
        S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            id: &tracing::Id,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            let mut fields = FieldMap::new();
            attrs.record(&mut Fields(&mut fields));
            self.0.open.lock().unwrap().insert(
                id.into_u64(),
                Finished {
                    thread: std::thread::current().id(),
                    name: attrs.metadata().name().to_owned(),
                    fields,
                },
            );
        }
        fn on_record(
            &self,
            id: &tracing::Id,
            values: &tracing::span::Record<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if let Some(span) = self.0.open.lock().unwrap().get_mut(&id.into_u64()) {
                values.record(&mut Fields(&mut span.fields));
            }
        }
        fn on_close(&self, id: tracing::Id, _: tracing_subscriber::layer::Context<'_, S>) {
            if let Some(span) = self.0.open.lock().unwrap().remove(&id.into_u64()) {
                self.0.done.lock().unwrap().push(span);
            }
        }
    }

    /// The spans closed on the calling test's thread.
    struct SpanLog {
        thread: std::thread::ThreadId,
        store: &'static SpanStore,
    }

    impl Default for SpanLog {
        fn default() -> Self {
            use tracing_subscriber::layer::SubscriberExt;
            static STORE: std::sync::OnceLock<&'static SpanStore> = std::sync::OnceLock::new();
            let store = *STORE.get_or_init(|| {
                let store: &'static SpanStore = Box::leak(Box::default());
                tracing::subscriber::set_global_default(
                    tracing_subscriber::registry().with(StoreLayer(store)),
                )
                .expect("no other global subscriber in the core test binary");
                store
            });
            Self {
                thread: std::thread::current().id(),
                store,
            }
        }
    }

    impl SpanLog {
        /// Closed spans with this name, in the order they closed.
        fn named(&self, name: &str) -> Vec<FieldMap> {
            self.store
                .done
                .lock()
                .unwrap()
                .iter()
                .filter(|s| s.thread == self.thread && s.name == name)
                .map(|s| s.fields.clone())
                .collect()
        }
    }

    #[tokio::test]
    async fn each_provider_attempt_gets_a_span_with_its_outcome() {
        let log = SpanLog::default();
        let gw = chain(vec![
            Sequenced::new("flaky", vec![Err(true)]),
            Sequenced::new("fine", vec![Ok(())]),
        ]);

        call(&gw, false).await.unwrap();

        let spans = log.named("provider.call");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0]["provider"], "flaky");
        assert_eq!(spans[0]["outcome"], "transient");
        assert_eq!(spans[0]["otel.status_code"], "ERROR");
        assert_eq!(spans[1]["provider"], "fine");
        assert_eq!(spans[1]["outcome"], "success");
        assert!(
            !spans[1].contains_key("otel.status_code"),
            "success is not an error"
        );
        assert!(spans.iter().all(|s| s["otel.kind"] == "client"));
    }

    #[tokio::test]
    async fn retries_are_separate_numbered_spans() {
        let log = SpanLog::default();
        let gw = chain(vec![Sequenced::new("only", vec![Err(true), Ok(())])])
            .with_retry_policy(Retries::new(1));

        call(&gw, false).await.unwrap();

        let attempts: Vec<_> = log
            .named("provider.call")
            .into_iter()
            .map(|s| (s["attempt"].clone(), s["outcome"].clone()))
            .collect();
        assert_eq!(
            attempts,
            [
                ("1".into(), "transient".into()),
                ("2".into(), "success".into())
            ]
        );
    }

    #[tokio::test]
    async fn a_rejection_is_marked_rejected_and_carries_no_error_text() {
        let log = SpanLog::default();
        let gw = chain(vec![Sequenced::new("strict", vec![Err(false)])]);

        assert!(call(&gw, false).await.is_err());

        let span = &log.named("provider.call")[0];
        assert_eq!(span["outcome"], "rejected");
        // Provider error text can quote the request, so only the kind is kept.
        assert!(
            span.keys()
                .all(|k| !k.contains("error") && !k.contains("message")),
            "{span:?}"
        );
    }

    #[tokio::test]
    async fn cache_lookups_record_their_result() {
        let log = SpanLog::default();
        let gw = cached_gateway(Arc::new(CountingProvider::default()));
        let mut ctx = gw.authenticate("r", Some("good")).unwrap();

        gw.handle(&ctx, &request(false)).await.unwrap(); // miss
        gw.handle(&ctx, &request(false)).await.unwrap(); // hit
        ctx.cache_preference = CachePreference::Off;
        gw.handle(&ctx, &request(false)).await.unwrap(); // opted out

        let results: Vec<_> = log
            .named("cache.lookup")
            .into_iter()
            .map(|s| s["result"].clone())
            .collect();
        assert_eq!(results, ["miss", "hit", "bypass"]);
        // Only the miss and the opted-out request reached a provider.
        assert_eq!(log.named("provider.call").len(), 2);
    }

    #[tokio::test]
    async fn no_cache_span_when_the_cache_is_off() {
        let log = SpanLog::default();
        let gw = gateway(vec![Arc::new(CountingProvider::default())]);
        let ctx = gw.authenticate("r", Some("good")).unwrap();
        gw.handle(&ctx, &request(false)).await.unwrap();
        assert!(log.named("cache.lookup").is_empty());
        assert_eq!(log.named("provider.call").len(), 1);
    }
}
