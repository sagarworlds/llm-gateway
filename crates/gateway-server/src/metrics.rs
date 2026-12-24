//! Prometheus metrics and the `/metrics` endpoint.
//!
//! Labels are limited to values the operator controls (client ids, provider
//! names, route templates, status codes). The requested model name is
//! deliberately not a label: clients choose it, and an unbounded set of label
//! values would grow the series count without limit.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::extract::{MatchedPath, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use gateway_core::{
    AttemptOutcome, Authenticator, CacheResult, ClientId, GatewayError, GatewayObserver, Usage,
};
use prometheus::{
    CounterVec, Encoder, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGauge,
    IntGaugeVec, Opts, Registry, TextEncoder,
};

use crate::api_error::ApiError;
use crate::routes::bearer_token;

/// Histogram buckets, in seconds, spanning fast cache hits to slow LLM calls.
const LATENCY_BUCKETS: [f64; 14] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];

/// Label for requests that matched no route (so scanners cannot create series).
const UNMATCHED_ROUTE: &str = "unmatched";

type Source<T> = Box<dyn Fn() -> T + Send + Sync>;

/// `(provider name, circuit is open)` for every configured provider.
type CircuitStates = Vec<(String, bool)>;

/// All gateway metrics, plus the registry they are served from.
pub struct PrometheusMetrics {
    registry: Registry,
    http_requests: IntCounterVec,
    http_duration: HistogramVec,
    http_in_flight: IntGauge,
    auth_failures: IntCounter,
    rate_limited: IntCounterVec,
    cache_results: IntCounterVec,
    provider_attempts: IntCounterVec,
    provider_duration: HistogramVec,
    provider_skipped: IntCounterVec,
    provider_retries: IntCounterVec,
    circuit_open: IntGaugeVec,
    tokens: IntCounterVec,
    cost_usd: CounterVec,
    usage_dropped: IntCounter,
    uptime_seconds: IntGauge,
    started: Instant,
    /// Reads, at scrape time, which providers' circuits are open.
    circuit_source: Mutex<Option<Source<CircuitStates>>>,
    /// Reads, at scrape time, how many usage records were dropped so far.
    usage_dropped_source: Mutex<Option<Source<u64>>>,
    usage_dropped_seen: AtomicU64,
}

impl PrometheusMetrics {
    /// Creates the metrics and registers them.
    ///
    /// # Errors
    /// Returns the registry's error if a metric cannot be registered.
    pub fn new() -> Result<Self, prometheus::Error> {
        let registry = Registry::new();
        let counter =
            |name: &str, help: &str, labels: &[&str]| -> Result<IntCounterVec, prometheus::Error> {
                let c = IntCounterVec::new(Opts::new(name, help), labels)?;
                registry.register(Box::new(c.clone()))?;
                Ok(c)
            };
        let histogram =
            |name: &str, help: &str, labels: &[&str]| -> Result<HistogramVec, prometheus::Error> {
                let h = HistogramVec::new(
                    HistogramOpts::new(name, help).buckets(LATENCY_BUCKETS.to_vec()),
                    labels,
                )?;
                registry.register(Box::new(h.clone()))?;
                Ok(h)
            };

        let http_in_flight = IntGauge::new(
            "gateway_http_requests_in_flight",
            "Requests being handled, until their response starts (a stream keeps flowing after that).",
        )?;
        let auth_failures = IntCounter::new(
            "gateway_auth_failures_total",
            "Requests rejected for a missing or unknown gateway API key.",
        )?;
        let circuit_open = IntGaugeVec::new(
            Opts::new(
                "gateway_provider_circuit_open",
                "1 while a provider's circuit breaker is open or on trial, else 0.",
            ),
            &["provider"],
        )?;
        let cost_usd = CounterVec::new(
            Opts::new(
                "gateway_cost_usd_total",
                "Cost of provider calls in USD, as priced by [pricing] (cache hits cost 0).",
            ),
            &["client", "provider"],
        )?;
        let usage_dropped = IntCounter::new(
            "gateway_usage_records_dropped_total",
            "Usage records lost because the background write queue was full.",
        )?;
        let uptime_seconds = IntGauge::new(
            "gateway_uptime_seconds",
            "Seconds since the gateway started.",
        )?;
        let build_info = IntGaugeVec::new(
            Opts::new("gateway_build_info", "Gateway version (always 1)."),
            &["version"],
        )?;
        build_info
            .with_label_values(&[env!("CARGO_PKG_VERSION")])
            .set(1);

        for collector in [
            Box::new(http_in_flight.clone()) as Box<dyn prometheus::core::Collector>,
            Box::new(auth_failures.clone()),
            Box::new(circuit_open.clone()),
            Box::new(cost_usd.clone()),
            Box::new(usage_dropped.clone()),
            Box::new(uptime_seconds.clone()),
            Box::new(build_info),
        ] {
            registry.register(collector)?;
        }

        Ok(Self {
            http_requests: counter(
                "gateway_http_requests_total",
                "HTTP requests handled, by route template, method and status code.",
                &["route", "method", "status"],
            )?,
            http_duration: histogram(
                "gateway_http_request_duration_seconds",
                "Time from receiving a request to starting its response (for streams, the first byte).",
                &["route"],
            )?,
            rate_limited: counter(
                "gateway_rate_limited_total",
                "Requests refused for exceeding a client's rate limit.",
                &["client"],
            )?,
            cache_results: counter(
                "gateway_cache_requests_total",
                "Response cache outcomes: hit, coalesced (shared an identical in-flight fetch), miss, bypass.",
                &["client", "result"],
            )?,
            provider_attempts: counter(
                "gateway_provider_attempts_total",
                "Calls to providers, by outcome: success, transient (timeout, 429, 5xx) or rejected (4xx).",
                &["provider", "outcome"],
            )?,
            provider_duration: histogram(
                "gateway_provider_attempt_duration_seconds",
                "Duration of provider calls (for streams, until the first chunk).",
                &["provider"],
            )?,
            provider_skipped: counter(
                "gateway_provider_skipped_total",
                "Times a provider was passed over because its circuit was open.",
                &["provider"],
            )?,
            provider_retries: counter(
                "gateway_provider_retries_total",
                "Times a provider was called again after a transient failure.",
                &["provider"],
            )?,
            tokens: counter(
                "gateway_tokens_total",
                "Tokens used, by direction (prompt or completion).",
                &["client", "provider", "direction"],
            )?,
            http_in_flight,
            auth_failures,
            circuit_open,
            cost_usd,
            usage_dropped,
            uptime_seconds,
            registry,
            started: Instant::now(),
            circuit_source: Mutex::new(None),
            usage_dropped_source: Mutex::new(None),
            usage_dropped_seen: AtomicU64::new(0),
        })
    }

    /// Supplies, for scrape time, which providers' circuits are open.
    pub fn set_circuit_source(&self, source: Source<CircuitStates>) {
        *self
            .circuit_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(source);
    }

    /// Supplies, for scrape time, the number of usage records dropped so far.
    pub fn set_usage_dropped_source(&self, source: Source<u64>) {
        *self
            .usage_dropped_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(source);
    }

    /// Renders every metric in the Prometheus text exposition format.
    pub fn render(&self) -> String {
        self.refresh_scrape_time_values();
        let mut out = Vec::new();
        // Encoding into a Vec only fails on invalid metric families, which the
        // registry's own checks rule out; an empty body would show it.
        if let Err(e) = TextEncoder::new().encode(&self.registry.gather(), &mut out) {
            tracing::error!(error = %e, "could not encode metrics");
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Updates the values that are read when scraped rather than pushed.
    fn refresh_scrape_time_values(&self) {
        self.uptime_seconds
            .set(i64::try_from(self.started.elapsed().as_secs()).unwrap_or(i64::MAX));

        if let Some(source) = &*self
            .circuit_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
        {
            for (provider, open) in source() {
                self.circuit_open
                    .with_label_values(&[&provider])
                    .set(i64::from(open));
            }
        }
        if let Some(source) = &*self
            .usage_dropped_source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
        {
            // The source reports a running total; a Prometheus counter only
            // moves forward, so add the difference since the last scrape.
            let total = source();
            let seen = self.usage_dropped_seen.swap(total, Ordering::Relaxed);
            self.usage_dropped.inc_by(total.saturating_sub(seen));
        }
    }

    /// Notes that a request has started; the guard notes when it ends.
    pub fn request_started(self: &Arc<Self>) -> InFlightGuard {
        self.http_in_flight.inc();
        InFlightGuard(self.clone())
    }

    /// Records a finished HTTP exchange.
    pub fn record_http(&self, route: &str, method: &Method, status: u16, elapsed: Duration) {
        self.http_requests
            .with_label_values(&[route, method_label(method), &status.to_string()])
            .inc();
        self.http_duration
            .with_label_values(&[route])
            .observe(elapsed.as_secs_f64());
    }
}

/// Decrements the in-flight gauge when dropped.
pub struct InFlightGuard(Arc<PrometheusMetrics>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.http_in_flight.dec();
    }
}

/// Collapses unusual HTTP methods into one label value.
fn method_label(method: &Method) -> &'static str {
    match *method {
        Method::GET => "GET",
        Method::POST => "POST",
        Method::HEAD => "HEAD",
        Method::OPTIONS => "OPTIONS",
        _ => "OTHER",
    }
}

impl GatewayObserver for PrometheusMetrics {
    fn auth_failed(&self) {
        self.auth_failures.inc();
    }

    fn rate_limited(&self, client: &ClientId) {
        self.rate_limited.with_label_values(&[&client.0]).inc();
    }

    fn cache_result(&self, client: &ClientId, result: CacheResult) {
        let label = match result {
            CacheResult::Hit => "hit",
            CacheResult::Coalesced => "coalesced",
            CacheResult::Miss => "miss",
            CacheResult::Bypass => "bypass",
        };
        self.cache_results
            .with_label_values(&[&client.0, label])
            .inc();
    }

    fn provider_attempt(&self, provider: &str, outcome: AttemptOutcome, elapsed: Duration) {
        let label = match outcome {
            AttemptOutcome::Success => "success",
            AttemptOutcome::Transient => "transient",
            AttemptOutcome::Rejected => "rejected",
        };
        self.provider_attempts
            .with_label_values(&[provider, label])
            .inc();
        self.provider_duration
            .with_label_values(&[provider])
            .observe(elapsed.as_secs_f64());
    }

    fn provider_skipped(&self, provider: &str) {
        self.provider_skipped.with_label_values(&[provider]).inc();
    }

    fn provider_retried(&self, provider: &str) {
        self.provider_retries.with_label_values(&[provider]).inc();
    }

    fn usage_recorded(
        &self,
        client: &ClientId,
        provider: &str,
        usage: &Usage,
        cost_usd: f64,
        _cache_hit: bool,
    ) {
        for (direction, tokens) in [
            ("prompt", usage.prompt_tokens),
            ("completion", usage.completion_tokens),
        ] {
            self.tokens
                .with_label_values(&[&client.0, provider, direction])
                .inc_by(u64::from(tokens));
        }
        if cost_usd > 0.0 {
            self.cost_usd
                .with_label_values(&[&client.0, provider])
                .inc_by(cost_usd);
        }
    }
}

/// Records every request's route, status and duration, and tracks in-flight
/// requests. Meant to be the outermost layer so it sees final status codes,
/// including timeouts.
pub async fn http_metrics(
    State(metrics): State<Arc<PrometheusMetrics>>,
    req: Request,
    next: Next,
) -> Response {
    // The matched route template ("/v1/chat/completions"), never the raw path,
    // so the label set stays small whatever clients request.
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map_or(UNMATCHED_ROUTE, MatchedPath::as_str)
        .to_owned();
    let method = req.method().clone();
    let _in_flight = metrics.request_started();
    let started = Instant::now();
    let response = next.run(req).await;
    metrics.record_http(
        &route,
        &method,
        response.status().as_u16(),
        started.elapsed(),
    );
    response
}

/// What the `/metrics` route needs.
#[derive(Clone)]
pub struct MetricsState {
    pub metrics: Arc<PrometheusMetrics>,
    /// `None` leaves the endpoint open (rely on network controls instead).
    pub auth: Option<Arc<dyn Authenticator>>,
}

/// Builds the `/metrics` route.
pub fn routes(state: MetricsState) -> Router {
    Router::new()
        .route("/metrics", get(scrape))
        .with_state(state)
}

async fn scrape(
    State(state): State<MetricsState>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if let Some(auth) = &state.auth {
        auth.authenticate(bearer_token(&headers)).map_err(|err| {
            tracing::warn!(error = %err, "metrics authentication failed");
            GatewayError::from(err)
        })?;
    }
    let mut response = state.metrics.render().into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metrics() -> PrometheusMetrics {
        PrometheusMetrics::new().expect("metrics register")
    }

    fn client(id: &str) -> ClientId {
        ClientId(id.into())
    }

    /// The value of the sample line starting with `series` (name and labels).
    fn sample(text: &str, series: &str) -> Option<f64> {
        text.lines()
            .find(|l| l.starts_with(series) && l[series.len()..].starts_with(' '))
            .and_then(|l| l.rsplit(' ').next())
            .and_then(|v| v.parse().ok())
    }

    #[test]
    fn output_is_valid_exposition_text() {
        let m = metrics();
        m.cache_result(&client("a"), CacheResult::Hit);
        m.provider_attempt("p", AttemptOutcome::Success, Duration::from_millis(20));
        let text = m.render();
        for line in text.lines() {
            if line.starts_with('#') {
                assert!(
                    line.starts_with("# HELP ") || line.starts_with("# TYPE "),
                    "{line}"
                );
                continue;
            }
            // `name{labels} value` or `name value`
            let (series, value) = line.rsplit_once(' ').expect(line);
            assert!(!series.is_empty() && value.parse::<f64>().is_ok(), "{line}");
        }
        assert!(text.contains("# TYPE gateway_provider_attempt_duration_seconds histogram"));
    }

    #[test]
    fn pipeline_events_become_labelled_counters() {
        let m = metrics();
        m.auth_failed();
        m.auth_failed();
        m.rate_limited(&client("a"));
        m.cache_result(&client("a"), CacheResult::Hit);
        m.cache_result(&client("a"), CacheResult::Coalesced);
        m.cache_result(&client("a"), CacheResult::Miss);
        m.cache_result(&client("a"), CacheResult::Bypass);
        m.provider_attempt("openai", AttemptOutcome::Success, Duration::from_millis(5));
        m.provider_attempt(
            "openai",
            AttemptOutcome::Transient,
            Duration::from_millis(5),
        );
        m.provider_attempt("openai", AttemptOutcome::Rejected, Duration::from_millis(5));
        m.provider_skipped("openai");
        m.provider_retried("openai");
        let t = m.render();

        assert_eq!(sample(&t, "gateway_auth_failures_total"), Some(2.0));
        assert_eq!(
            sample(&t, "gateway_rate_limited_total{client=\"a\"}"),
            Some(1.0)
        );
        for result in ["hit", "coalesced", "miss", "bypass"] {
            let series =
                format!("gateway_cache_requests_total{{client=\"a\",result=\"{result}\"}}");
            assert_eq!(sample(&t, &series), Some(1.0), "{series}");
        }
        for outcome in ["success", "transient", "rejected"] {
            let series = format!(
                "gateway_provider_attempts_total{{outcome=\"{outcome}\",provider=\"openai\"}}"
            );
            assert_eq!(sample(&t, &series), Some(1.0), "{series}");
        }
        assert_eq!(
            sample(&t, "gateway_provider_skipped_total{provider=\"openai\"}"),
            Some(1.0)
        );
        assert_eq!(
            sample(&t, "gateway_provider_retries_total{provider=\"openai\"}"),
            Some(1.0)
        );
        assert_eq!(
            sample(
                &t,
                "gateway_provider_attempt_duration_seconds_count{provider=\"openai\"}"
            ),
            Some(3.0)
        );
    }

    #[test]
    fn usage_becomes_token_and_cost_counters() {
        let m = metrics();
        let usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 4,
        };
        m.usage_recorded(&client("a"), "p", &usage, 0.5, false);
        m.usage_recorded(&client("a"), "p", &usage, 0.0, true); // a cache hit costs nothing
        let t = m.render();
        assert_eq!(
            sample(
                &t,
                "gateway_tokens_total{client=\"a\",direction=\"prompt\",provider=\"p\"}"
            ),
            Some(20.0)
        );
        assert_eq!(
            sample(
                &t,
                "gateway_tokens_total{client=\"a\",direction=\"completion\",provider=\"p\"}"
            ),
            Some(8.0)
        );
        assert_eq!(
            sample(&t, "gateway_cost_usd_total{client=\"a\",provider=\"p\"}"),
            Some(0.5)
        );
    }

    #[test]
    fn http_requests_use_bounded_labels_and_track_in_flight() {
        let m = Arc::new(metrics());
        let guard = m.request_started();
        assert_eq!(
            sample(&m.render(), "gateway_http_requests_in_flight"),
            Some(1.0)
        );
        drop(guard);
        assert_eq!(
            sample(&m.render(), "gateway_http_requests_in_flight"),
            Some(0.0)
        );

        m.record_http(
            "/v1/chat/completions",
            &Method::POST,
            200,
            Duration::from_millis(40),
        );
        m.record_http(
            "/v1/chat/completions",
            &Method::from_bytes(b"PROPFIND").unwrap(),
            405,
            Duration::ZERO,
        );
        let t = m.render();
        assert_eq!(
            sample(&t, "gateway_http_requests_total{method=\"POST\",route=\"/v1/chat/completions\",status=\"200\"}"),
            Some(1.0)
        );
        // An odd method cannot mint new label values.
        assert_eq!(
            sample(&t, "gateway_http_requests_total{method=\"OTHER\",route=\"/v1/chat/completions\",status=\"405\"}"),
            Some(1.0)
        );
        assert_eq!(
            sample(
                &t,
                "gateway_http_request_duration_seconds_count{route=\"/v1/chat/completions\"}"
            ),
            Some(2.0)
        );
    }

    #[test]
    fn scrape_time_sources_are_read_when_rendering() {
        let m = metrics();
        let dropped = Arc::new(AtomicU64::new(3));
        let open = Arc::new(AtomicU64::new(1));
        {
            let dropped = dropped.clone();
            m.set_usage_dropped_source(Box::new(move || dropped.load(Ordering::Relaxed)));
            let open = open.clone();
            m.set_circuit_source(Box::new(move || {
                vec![
                    ("a".to_owned(), open.load(Ordering::Relaxed) == 1),
                    ("b".to_owned(), false),
                ]
            }));
        }
        let t = m.render();
        assert_eq!(sample(&t, "gateway_usage_records_dropped_total"), Some(3.0));
        assert_eq!(
            sample(&t, "gateway_provider_circuit_open{provider=\"a\"}"),
            Some(1.0)
        );
        assert_eq!(
            sample(&t, "gateway_provider_circuit_open{provider=\"b\"}"),
            Some(0.0)
        );

        // A running total becomes counter increments, not a re-added total.
        dropped.store(5, Ordering::Relaxed);
        open.store(0, Ordering::Relaxed);
        let t = m.render();
        assert_eq!(sample(&t, "gateway_usage_records_dropped_total"), Some(5.0));
        assert_eq!(
            sample(&t, "gateway_provider_circuit_open{provider=\"a\"}"),
            Some(0.0)
        );
        let t = m.render();
        assert_eq!(
            sample(&t, "gateway_usage_records_dropped_total"),
            Some(5.0),
            "idempotent"
        );
    }

    #[test]
    fn build_info_and_uptime_are_present() {
        let t = metrics().render();
        assert_eq!(
            sample(
                &t,
                &format!(
                    "gateway_build_info{{version=\"{}\"}}",
                    env!("CARGO_PKG_VERSION")
                )
            ),
            Some(1.0)
        );
        assert!(sample(&t, "gateway_uptime_seconds").is_some());
    }
}
