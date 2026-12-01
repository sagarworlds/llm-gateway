//! The request flow. Contains no HTTP code.
//!
//! Phase 1 stages: authenticate → route → provider. Later phases add stages
//! as new optional trait objects on [`Gateway`].

use std::sync::Arc;
use std::time::Instant;

use futures::StreamExt;

use crate::error::{GatewayError, ProviderError};
use crate::metering::{request_stream_usage, StreamCall, UsageMeter};
use crate::traits::{Authenticator, LlmProvider, RoutingPolicy};
use crate::types::{ChatRequest, ChatResponse, ChatStream, ClientId};

/// Per-request identity used for log context.
#[derive(Debug, Clone)]
pub struct RequestContext {
    pub request_id: String,
    pub client: ClientId,
}

/// Result of running a request through the pipeline.
pub enum GatewayOutput {
    Complete(ChatResponse),
    Stream(ChatStream),
}

/// Orchestrates the pipeline stages, each held behind a trait.
pub struct Gateway {
    auth: Arc<dyn Authenticator>,
    router: Arc<dyn RoutingPolicy>,
    /// `None` disables usage metering.
    meter: Option<Arc<UsageMeter>>,
}

impl Gateway {
    /// Builds a gateway from its stages.
    pub fn new(auth: Arc<dyn Authenticator>, router: Arc<dyn RoutingPolicy>) -> Self {
        Self {
            auth,
            router,
            meter: None,
        }
    }

    /// Enables usage metering (Phase 2). Stages are added this way, rather
    /// than through `new`, so existing callers keep working.
    pub fn with_usage_meter(mut self, meter: Arc<UsageMeter>) -> Self {
        self.meter = Some(meter);
        self
    }

    /// Authenticates a request and builds its [`RequestContext`].
    ///
    /// # Errors
    /// [`GatewayError::Unauthorized`] if the token is missing or unknown.
    pub fn authenticate(
        &self,
        request_id: &str,
        bearer_token: Option<&str>,
    ) -> Result<RequestContext, GatewayError> {
        match self.auth.authenticate(bearer_token) {
            Ok(client) => Ok(RequestContext {
                request_id: request_id.to_owned(),
                client,
            }),
            Err(err) => {
                // Logged here, where it is converted; no client identity exists yet.
                tracing::warn!(request_id, error = %err, "authentication failed");
                Err(err.into())
            }
        }
    }

    /// Runs an authenticated request: streaming if `req.stream`, otherwise a
    /// full completion.
    ///
    /// # Errors
    /// * [`GatewayError::BadRequest`] for an empty model or message list.
    /// * [`GatewayError::NoProviderForModel`] if no provider serves the model.
    /// * [`GatewayError::AllProvidersFailed`] if the provider call fails.
    pub async fn handle(
        &self,
        ctx: &RequestContext,
        req: &ChatRequest,
    ) -> Result<GatewayOutput, GatewayError> {
        validate(req).inspect_err(|err| log_gateway_error(ctx, &req.model, err))?;

        // Phase 1 has no fallback: only the preferred candidate is tried.
        let Some(provider) = self.router.candidates(req).into_iter().next() else {
            let err = GatewayError::NoProviderForModel(req.model.clone());
            log_gateway_error(ctx, &req.model, &err);
            return Err(err);
        };

        let started = Instant::now();
        if req.stream {
            self.handle_stream(ctx, req, provider, started).await
        } else {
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
            Ok(GatewayOutput::Complete(resp))
        }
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
        match gw.handle(&ctx, &request(false)).await.unwrap() {
            GatewayOutput::Complete(resp) => assert_eq!(resp.content, "hello"),
            GatewayOutput::Stream(_) => panic!("expected a complete response"),
        }
        assert!(matches!(
            gw.handle(&ctx, &request(true)).await.unwrap(),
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
}
