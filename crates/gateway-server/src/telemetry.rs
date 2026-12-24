//! Process-wide logging and OpenTelemetry trace export.
//!
//! One place builds the `tracing` subscriber so that logs and traces stay
//! consistent: the same spans that give every log line its `request_id` are
//! exported as a trace when `[tracing]` is configured.

use std::collections::HashMap;
use std::time::Duration;

use opentelemetry::global;
use opentelemetry::propagation::Extractor;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_otlp::{SpanExporter, WithExportConfig, WithHttpConfig};
use opentelemetry_sdk::propagation::TraceContextPropagator;
use opentelemetry_sdk::trace::{Sampler, SdkTracerProvider};
use opentelemetry_sdk::Resource;
use tracing_subscriber::filter::{filter_fn, EnvFilter, FilterExt as _, LevelFilter, Targets};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{Layer, Registry};

use crate::config::{LogFormat, ResolvedTracing};

/// Longest shutdown waits for buffered spans to be sent, so an unreachable
/// collector can never hold up a deploy.
const FLUSH_TIMEOUT: Duration = Duration::from_secs(5);

/// A boxed layer over the registry.
type BoxedLayer = Box<dyn Layer<Registry> + Send + Sync + 'static>;

/// Keeps trace export alive; call [`Telemetry::shutdown`] before exiting to
/// send whatever is still buffered.
pub struct Telemetry {
    provider: Option<SdkTracerProvider>,
}

/// Installs the global subscriber: logs always, traces when `tracing` is set.
///
/// Log output is JSON lines by default (text for development), filtered by
/// `RUST_LOG` (default `info`). Exported spans come only from the gateway's own
/// crates and are *not* affected by `RUST_LOG`, so raising the log level does
/// not remove traces (and exporter internals can never feed back into them).
///
/// # Errors
/// Returns a description if the exporter cannot be built.
pub async fn init(
    format: LogFormat,
    tracing: Option<ResolvedTracing>,
) -> Result<Telemetry, String> {
    // The OTLP exporter uses a blocking HTTP client, which must not be created
    // on an async worker thread.
    tokio::task::spawn_blocking(move || init_blocking(format, tracing.as_ref()))
        .await
        .map_err(|e| format!("telemetry setup failed: {e}"))?
}

fn init_blocking(
    format: LogFormat,
    tracing: Option<&ResolvedTracing>,
) -> Result<Telemetry, String> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    // Event fields sit at the top level next to `message`; the enclosing
    // request span (with `request_id` and `client`) is added as `span`.
    let fmt: BoxedLayer = match format {
        LogFormat::Json => tracing_subscriber::fmt::layer()
            .json()
            .flatten_event(true)
            .with_filter(filter)
            .boxed(),
        LogFormat::Text => tracing_subscriber::fmt::layer().with_filter(filter).boxed(),
    };

    // A Vec of same-typed boxed layers is itself one layer, which avoids
    // stacking differently-typed layers on top of each other.
    let mut layers = vec![fmt];
    let provider = match tracing {
        Some(settings) => {
            let (layer, provider) = build_trace_layer(settings)?;
            layers.push(layer);
            Some(provider)
        }
        None => None,
    };

    tracing_subscriber::registry()
        .with(layers)
        .try_init()
        .map_err(|e| format!("cannot install logging: {e}"))?;
    Ok(Telemetry { provider })
}

fn build_trace_layer(
    settings: &ResolvedTracing,
) -> Result<(BoxedLayer, SdkTracerProvider), String> {
    let headers: HashMap<String, String> = settings.headers.iter().cloned().collect();
    let exporter = SpanExporter::builder()
        .with_http()
        .with_endpoint(settings.traces_url.clone())
        .with_headers(headers)
        .build()
        .map_err(|e| format!("cannot set up trace export: {e}"))?;

    // ParentBased: honour the caller's sampling decision when a `traceparent`
    // arrives, and sample `sample_ratio` of traces that start here.
    let sampler = Sampler::ParentBased(Box::new(Sampler::TraceIdRatioBased(settings.sample_ratio)));
    let provider = SdkTracerProvider::builder()
        .with_batch_exporter(exporter)
        .with_sampler(sampler)
        .with_resource(
            Resource::builder()
                .with_service_name(settings.service_name.clone())
                .build(),
        )
        .build();

    global::set_text_map_propagator(TraceContextPropagator::new());
    let tracer = provider.tracer("llm-gateway");

    // Only the gateway's own spans are exported, regardless of `RUST_LOG`.
    // Log *events* are not exported at all: the tracing layer would turn them
    // into span events carrying their fields, and the warnings include provider
    // error text, which can quote the user's prompt. Logs stay on the operator's
    // own infrastructure; traces usually go to a third party. Failures are still
    // visible in the traces through span status and the `outcome` attribute.
    let spans_only = filter_fn(|metadata| metadata.is_span());
    let only_ours = Targets::new()
        .with_target("gateway_core", LevelFilter::INFO)
        .with_target("gateway_server", LevelFilter::INFO)
        .with_target("gateway_policies", LevelFilter::INFO)
        .with_target("gateway_providers", LevelFilter::INFO)
        .and(spans_only);
    let layer = tracing_opentelemetry::layer()
        .with_tracer(tracer)
        .with_filter(only_ours)
        .boxed();
    Ok((layer, provider))
}

impl Telemetry {
    /// Sends buffered spans (bounded by a timeout) and stops the exporter.
    pub async fn shutdown(self) {
        let Some(provider) = self.provider else {
            return;
        };
        // Blocking client again: shut down off the async threads.
        let flush = tokio::task::spawn_blocking(move || provider.shutdown());
        match tokio::time::timeout(FLUSH_TIMEOUT, flush).await {
            Ok(Ok(Ok(()))) => tracing::info!("trace exporter flushed"),
            Ok(Ok(Err(e))) => tracing::warn!(error = %e, "trace exporter did not flush cleanly"),
            Ok(Err(e)) => tracing::warn!(error = %e, "trace exporter shutdown task failed"),
            Err(_) => tracing::warn!(
                timeout_secs = FLUSH_TIMEOUT.as_secs(),
                "trace exporter flush timed out; some spans were dropped"
            ),
        }
    }
}

/// Reads W3C trace-context headers (`traceparent`, `tracestate`) off a request.
struct HeaderExtractor<'a>(&'a axum::http::HeaderMap);

impl Extractor for HeaderExtractor<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(|v| v.to_str().ok())
    }

    fn keys(&self) -> Vec<&str> {
        self.0.keys().map(axum::http::HeaderName::as_str).collect()
    }
}

/// The trace context a caller sent, or an empty context if none (or if
/// tracing is not enabled, when the global propagator does nothing).
pub fn extract_parent_context(headers: &axum::http::HeaderMap) -> opentelemetry::Context {
    global::get_text_map_propagator(|propagator| propagator.extract(&HeaderExtractor(headers)))
}
