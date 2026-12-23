//! Usage metering: prices and records token usage without ever failing the
//! user's request.

use std::sync::Arc;
use std::time::Instant;

use futures::StreamExt;
use serde_json::{json, Value};

use crate::observe::GatewayObserver;
use crate::pipeline::RequestContext;
use crate::traits::{PricingTable, UsageSink};
use crate::types::{ChatRequest, ChatStream, Usage, UsageRecord};

/// Prices usage and hands it to a [`UsageSink`].
pub struct UsageMeter {
    pricing: Arc<dyn PricingTable>,
    sink: Arc<dyn UsageSink>,
    observer: Option<Arc<dyn GatewayObserver>>,
}

impl UsageMeter {
    /// Creates a meter from its pricing table and sink.
    pub fn new(pricing: Arc<dyn PricingTable>, sink: Arc<dyn UsageSink>) -> Self {
        Self {
            pricing,
            sink,
            observer: None,
        }
    }

    /// Also reports each recorded request to `observer` (for metrics), whether
    /// or not the sink manages to store it.
    pub fn with_observer(mut self, observer: Arc<dyn GatewayObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Records one provider-served request's usage, priced from the table.
    ///
    /// A failing sink is logged at `warn` and otherwise ignored: losing a
    /// usage row is preferable to failing a response the user already paid
    /// the provider for (documented decision, spec §6).
    pub async fn record(
        &self,
        ctx: &RequestContext,
        provider: &str,
        model: &str,
        usage: Usage,
        started: Instant,
    ) {
        let cost_usd = self.pricing.cost_usd(provider, model, &usage);
        self.store(ctx, provider, model, usage, cost_usd, false, started)
            .await;
    }

    /// Records a request served from the cache: cost is always 0 because no
    /// provider was billed. Token counts are those of the cached response, so
    /// reports show how much was served; `cache_hit` tells them apart.
    pub async fn record_cache_hit(
        &self,
        ctx: &RequestContext,
        provider: &str,
        model: &str,
        usage: Usage,
        started: Instant,
    ) {
        self.store(ctx, provider, model, usage, 0.0, true, started)
            .await;
    }

    #[allow(clippy::too_many_arguments)]
    async fn store(
        &self,
        ctx: &RequestContext,
        provider: &str,
        model: &str,
        usage: Usage,
        cost_usd: f64,
        cache_hit: bool,
        started: Instant,
    ) {
        if let Some(observer) = &self.observer {
            observer.usage_recorded(&ctx.client, provider, &usage, cost_usd, cache_hit);
        }
        let record = UsageRecord {
            client: ctx.client.clone(),
            provider: provider.to_owned(),
            model: model.to_owned(),
            usage,
            cost_usd,
            cache_hit,
            latency_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            at: chrono::Utc::now(),
        };
        if let Err(err) = self.sink.record(record).await {
            tracing::warn!(
                request_id = %ctx.request_id,
                client = %ctx.client.0,
                provider,
                model,
                error = %err,
                "failed to record usage"
            );
        }
    }

    /// Wraps a provider stream so its final usage is recorded when it ends.
    ///
    /// If the client did not ask for usage (`client_wants_usage == false`)
    /// the gateway requested it on its own, so it is stripped from what the
    /// client sees: a usage-only chunk has an empty `choices` array, which
    /// naive clients index into. Usage is recorded only on clean completion;
    /// a client that disconnects early drops the stream before the usage
    /// chunk arrives, and nothing is recorded.
    pub fn wrap_stream(
        self: Arc<Self>,
        stream: ChatStream,
        call: StreamCall,
        client_wants_usage: bool,
    ) -> ChatStream {
        let state = MeterState {
            inner: stream,
            meter: self,
            call,
            client_wants_usage,
            usage: None,
        };
        Box::pin(futures::stream::unfold(state, next_metered).fuse())
    }
}

/// Identifies a streaming call for its usage record.
pub struct StreamCall {
    pub ctx: RequestContext,
    pub provider: String,
    pub model: String,
    pub started: Instant,
}

struct MeterState {
    inner: ChatStream,
    meter: Arc<UsageMeter>,
    call: StreamCall,
    client_wants_usage: bool,
    usage: Option<Usage>,
}

async fn next_metered(
    mut st: MeterState,
) -> Option<(
    Result<crate::types::ChatChunk, crate::error::ProviderError>,
    MeterState,
)> {
    loop {
        match st.inner.next().await {
            Some(Ok(mut chunk)) => {
                if let Some(usage) = chunk.usage {
                    st.usage = Some(usage);
                    if !st.client_wants_usage && !strip_usage(&mut chunk) {
                        continue;
                    }
                }
                return Some((Ok(chunk), st));
            }
            Some(Err(err)) => return Some((Err(err), st)),
            None => {
                if let Some(usage) = st.usage.take() {
                    let call = &st.call;
                    st.meter
                        .record(&call.ctx, &call.provider, &call.model, usage, call.started)
                        .await;
                }
                return None;
            }
        }
    }
}

/// Removes the usage from `chunk`. Returns whether anything is left to send:
/// a usage-only chunk has an empty `choices` array, which naive clients index
/// into, so the caller must drop it entirely.
fn strip_usage(chunk: &mut crate::types::ChatChunk) -> bool {
    chunk.usage = None;
    chunk.role.is_some() || chunk.content.is_some() || chunk.finish_reason.is_some()
}

/// Hides usage from a stream the client did not ask usage for.
///
/// Used when there is no [`UsageMeter`] to do it: some adapters (Anthropic,
/// Ollama) always report usage as a final usage-only chunk, whatever the
/// client asked, so without this stage clients that did not set
/// `stream_options.include_usage` would receive an unexpected `choices: []`
/// chunk.
pub fn hide_usage(stream: ChatStream) -> ChatStream {
    Box::pin(stream.filter_map(|item| async move {
        match item {
            Ok(mut chunk) if chunk.usage.is_some() => strip_usage(&mut chunk).then_some(Ok(chunk)),
            other => Some(other),
        }
    }))
}

/// Whether the client itself set `stream_options.include_usage`.
pub fn client_wants_usage(req: &ChatRequest) -> bool {
    req.extra
        .get("stream_options")
        .is_some_and(|options| options["include_usage"] == Value::Bool(true))
}

/// Returns a copy of `req` that asks the upstream for stream usage, and
/// whether the client had already asked for it itself.
///
/// Any other `stream_options` the client set are preserved.
pub fn request_stream_usage(req: &ChatRequest) -> (ChatRequest, bool) {
    let mut req = req.clone();
    let options = req
        .extra
        .entry("stream_options")
        .or_insert_with(|| json!({}));
    if !options.is_object() {
        // A malformed value would be rejected upstream; replace it.
        *options = json!({});
    }
    let wanted = options["include_usage"] == Value::Bool(true);
    options["include_usage"] = Value::Bool(true);
    (req, wanted)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;

    use super::*;
    use crate::error::{ProviderError, UsageError};
    use crate::types::{ChatChunk, ClientId, Message, Role};

    struct FlatPrice;
    impl PricingTable for FlatPrice {
        fn cost_usd(&self, _: &str, _: &str, u: &Usage) -> f64 {
            f64::from(u.prompt_tokens + u.completion_tokens)
        }
    }

    #[derive(Default)]
    struct MemorySink {
        records: Mutex<Vec<UsageRecord>>,
        fail: bool,
    }
    #[async_trait]
    impl UsageSink for MemorySink {
        async fn record(&self, rec: UsageRecord) -> Result<(), UsageError> {
            if self.fail {
                return Err(UsageError::Storage("disk full".into()));
            }
            self.records.lock().unwrap().push(rec);
            Ok(())
        }
    }

    fn ctx() -> RequestContext {
        RequestContext {
            request_id: "r".into(),
            client: ClientId("c".into()),
            cache_preference: Default::default(),
        }
    }

    fn call() -> StreamCall {
        StreamCall {
            ctx: ctx(),
            provider: "p".into(),
            model: "m".into(),
            started: Instant::now(),
        }
    }

    fn usage() -> Usage {
        Usage {
            prompt_tokens: 5,
            completion_tokens: 2,
        }
    }

    fn chunks() -> ChatStream {
        let items: Vec<Result<ChatChunk, ProviderError>> = vec![
            Ok(ChatChunk {
                content: Some("hi".into()),
                ..Default::default()
            }),
            Ok(ChatChunk {
                usage: Some(usage()),
                ..Default::default()
            }),
        ];
        Box::pin(futures::stream::iter(items))
    }

    #[tokio::test]
    async fn record_prices_and_stores() {
        let sink = Arc::new(MemorySink::default());
        let meter = UsageMeter::new(Arc::new(FlatPrice), sink.clone());
        meter
            .record(&ctx(), "p", "m", usage(), Instant::now())
            .await;
        let records = sink.records.lock().unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].cost_usd, 7.0);
        assert!(!records[0].cache_hit);
    }

    #[tokio::test]
    async fn cache_hit_is_free_and_flagged() {
        let sink = Arc::new(MemorySink::default());
        let meter = UsageMeter::new(Arc::new(FlatPrice), sink.clone());
        meter
            .record_cache_hit(&ctx(), "p", "m", usage(), Instant::now())
            .await;
        let records = sink.records.lock().unwrap();
        assert_eq!(records[0].cost_usd, 0.0);
        assert!(records[0].cache_hit);
        assert_eq!(records[0].usage, usage());
    }

    #[tokio::test]
    async fn sink_failure_is_swallowed() {
        let sink = Arc::new(MemorySink {
            fail: true,
            ..Default::default()
        });
        let meter = UsageMeter::new(Arc::new(FlatPrice), sink);
        // Must not panic or return an error.
        meter
            .record(&ctx(), "p", "m", usage(), Instant::now())
            .await;
    }

    #[tokio::test]
    async fn stream_usage_is_recorded_and_hidden_when_not_requested() {
        let sink = Arc::new(MemorySink::default());
        let meter = Arc::new(UsageMeter::new(Arc::new(FlatPrice), sink.clone()));
        let out: Vec<_> = meter.wrap_stream(chunks(), call(), false).collect().await;
        assert_eq!(out.len(), 1, "usage-only chunk must be dropped");
        assert_eq!(sink.records.lock().unwrap()[0].usage, usage());
    }

    #[tokio::test]
    async fn hide_usage_drops_usage_only_chunks_and_strips_the_rest() {
        let items: Vec<Result<ChatChunk, ProviderError>> = vec![
            Ok(ChatChunk {
                content: Some("hi".into()),
                ..Default::default()
            }),
            Ok(ChatChunk {
                finish_reason: Some("stop".into()),
                usage: Some(usage()),
                ..Default::default()
            }),
            Ok(ChatChunk {
                usage: Some(usage()),
                ..Default::default()
            }),
        ];
        let stream: ChatStream = Box::pin(futures::stream::iter(items));
        let out: Vec<_> = hide_usage(stream).collect().await;
        assert_eq!(out.len(), 2, "usage-only chunk must be dropped");
        assert!(out.iter().all(|c| c.as_ref().unwrap().usage.is_none()));
        assert_eq!(
            out[1].as_ref().unwrap().finish_reason.as_deref(),
            Some("stop")
        );
    }

    #[test]
    fn client_wants_usage_reads_stream_options() {
        assert!(!client_wants_usage(&request(json!({}))));
        assert!(!client_wants_usage(&request(
            json!({ "stream_options": { "include_usage": false } })
        )));
        assert!(client_wants_usage(&request(
            json!({ "stream_options": { "include_usage": true } })
        )));
    }

    #[tokio::test]
    async fn stream_usage_is_forwarded_when_requested() {
        let sink = Arc::new(MemorySink::default());
        let meter = Arc::new(UsageMeter::new(Arc::new(FlatPrice), sink.clone()));
        let out: Vec<_> = meter.wrap_stream(chunks(), call(), true).collect().await;
        assert_eq!(out.len(), 2);
        assert_eq!(sink.records.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn stream_without_usage_records_nothing() {
        let sink = Arc::new(MemorySink::default());
        let meter = Arc::new(UsageMeter::new(Arc::new(FlatPrice), sink.clone()));
        let items: Vec<Result<ChatChunk, ProviderError>> = vec![Ok(ChatChunk::default())];
        let stream: ChatStream = Box::pin(futures::stream::iter(items));
        let _: Vec<_> = meter.wrap_stream(stream, call(), false).collect().await;
        assert!(sink.records.lock().unwrap().is_empty());
    }

    fn request(extra: Value) -> ChatRequest {
        ChatRequest {
            model: "m".into(),
            messages: vec![Message {
                role: Role::User,
                content: "x".into(),
            }],
            temperature: None,
            max_tokens: None,
            stream: true,
            extra: extra.as_object().cloned().unwrap_or_default(),
        }
    }

    #[test]
    fn injects_include_usage_and_keeps_other_options() {
        let (req, wanted) = request_stream_usage(&request(json!({})));
        assert!(!wanted);
        assert_eq!(req.extra["stream_options"]["include_usage"], true);

        let (req, wanted) = request_stream_usage(&request(
            json!({"stream_options": {"include_usage": true, "x": 1}}),
        ));
        assert!(wanted);
        assert_eq!(req.extra["stream_options"]["x"], 1);

        let (req, wanted) = request_stream_usage(&request(
            json!({"stream_options": {"include_usage": false}}),
        ));
        assert!(!wanted);
        assert_eq!(req.extra["stream_options"]["include_usage"], true);
    }

    /// (client, provider, prompt tokens, cost, cache hit) as heard by the observer.
    type UsageEvent = (String, String, u32, f64, bool);

    #[derive(Default)]
    struct Heard(Mutex<Vec<UsageEvent>>);
    impl GatewayObserver for Heard {
        fn usage_recorded(
            &self,
            client: &ClientId,
            provider: &str,
            usage: &Usage,
            cost_usd: f64,
            cache_hit: bool,
        ) {
            self.0.lock().unwrap().push((
                client.0.clone(),
                provider.to_owned(),
                usage.prompt_tokens,
                cost_usd,
                cache_hit,
            ));
        }
    }

    #[tokio::test]
    async fn the_observer_hears_priced_usage_and_free_cache_hits() {
        let heard = Arc::new(Heard::default());
        let sink = Arc::new(MemorySink::default());
        let meter = UsageMeter::new(Arc::new(FlatPrice), sink).with_observer(heard.clone());

        meter
            .record(&ctx(), "p", "m", usage(), Instant::now())
            .await;
        meter
            .record_cache_hit(&ctx(), "p", "m", usage(), Instant::now())
            .await;

        let events = heard.0.lock().unwrap().clone();
        assert_eq!(
            events,
            [
                ("c".into(), "p".into(), 5, 7.0, false),
                ("c".into(), "p".into(), 5, 0.0, true),
            ]
        );
    }

    #[tokio::test]
    async fn the_observer_still_hears_usage_when_the_sink_fails() {
        let heard = Arc::new(Heard::default());
        let sink = Arc::new(MemorySink {
            fail: true,
            ..Default::default()
        });
        let meter = UsageMeter::new(Arc::new(FlatPrice), sink).with_observer(heard.clone());
        meter
            .record(&ctx(), "p", "m", usage(), Instant::now())
            .await;
        assert_eq!(
            heard.0.lock().unwrap().len(),
            1,
            "metrics do not depend on the database"
        );
    }
}
