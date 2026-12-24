//! Composition root: the only place concrete pipeline stages are constructed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use gateway_core::{
    Candidate, ClientId, Gateway, LlmProvider, ResponseCaching, RoutingPolicy, UsageMeter,
    UsageReader, UsageSink,
};
use gateway_policies::{
    spawn_retention_pruner, BufferedUsageSink, CacheCapacity, ClientLimit, ClientModelAllowlist,
    ConfigPricingTable, ConsecutiveFailureBreaker, CustomPattern, ExponentialBackoff,
    FirstMatchRouting, FlushBeforeRead, GovernorRateLimiter, MokaResponseCache, PriceEntry,
    RegexRedactor, RoutingRule, RuleRouting, Sha256KeyStrategy, SqliteUsageStore,
    StaticKeyAuthenticator,
};
use gateway_providers::{
    AnthropicProvider, AnthropicSettings, OllamaProvider, OllamaSettings, OpenAiProvider,
    OpenAiSettings,
};
use gateway_server::config::{self, LogFormat, ProviderKind, ResolvedCapacity, ResolvedConfig};
use gateway_server::{
    AdminState, HttpSettings, MetricsState, ModelCatalog, PrometheusMetrics, Readiness,
    ReadinessCheck, RouterParts,
};
use tracing_subscriber::EnvFilter;

/// Connect timeout for upstream connections; per-call timeouts are per provider.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            // Startup failures go to stderr as a single readable line.
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), String> {
    let path = config_path();
    let config = config::load(&path, &|var| std::env::var(var).ok()).map_err(|e| e.to_string())?;
    // After config loading, because the log format is configured; config
    // errors above go to stderr as plain text.
    init_logging(config.log_format);

    let Built {
        gateway,
        admin,
        usage_writer,
        metrics,
        readiness_checks,
    } = build_gateway(&config).await?;
    let readiness = Readiness::new(readiness_checks);
    let settings = HttpSettings {
        max_body_bytes: config.max_body_bytes,
        request_timeout: config.request_timeout,
        stream_idle_timeout: config.stream_idle_timeout,
    };
    let catalog = ModelCatalog::build(
        config
            .providers
            .iter()
            .map(|p| (p.name.as_str(), p.models.as_slice())),
        config.routing_rules.iter().map(|r| r.model.as_str()),
    );
    let app = gateway_server::router(RouterParts {
        gateway: Arc::new(gateway),
        admin,
        settings,
        catalog,
        metrics,
        readiness: readiness.clone(),
    });

    let listener = tokio::net::TcpListener::bind(&config.listen)
        .await
        .map_err(|e| format!("cannot listen on {}: {e}", config.listen))?;
    tracing::info!(listen = %config.listen, config = %path.display(), "gateway started");

    let served = serve_until_shutdown(listener, app, config.shutdown_timeout, readiness).await;

    // Requests have finished (or been cut off): write out any queued usage
    // before exiting, so a clean shutdown loses no records.
    if let Some(writer) = usage_writer {
        writer.close().await;
        tracing::info!(dropped = writer.dropped(), "usage writer closed");
    }
    served
}

/// Installs the global logger: JSON lines by default, text for development.
/// `RUST_LOG` overrides the level (default `info`).
fn init_logging(format: LogFormat) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into());
    match format {
        // Event fields sit at the top level next to `message`; the enclosing
        // request span (with `request_id` and `client`) is added as `span`.
        LogFormat::Json => tracing_subscriber::fmt()
            .json()
            .flatten_event(true)
            .with_env_filter(filter)
            .init(),
        LogFormat::Text => tracing_subscriber::fmt().with_env_filter(filter).init(),
    }
}

/// Serves until SIGINT/SIGTERM, then shuts down gracefully: no new
/// connections are accepted and in-flight requests (streams included) get
/// `grace` to finish. Whatever is still running after that is dropped, so a
/// stuck request can never block a deploy.
async fn serve_until_shutdown(
    listener: tokio::net::TcpListener,
    app: axum::Router,
    grace: Duration,
    readiness: Readiness,
) -> Result<(), String> {
    let (signalled_tx, mut drain_rx) = tokio::sync::watch::channel(false);
    let mut grace_rx = signalled_tx.subscribe();
    tokio::spawn(async move {
        shutdown_signal().await;
        tracing::info!(
            grace_secs = grace.as_secs(),
            "shutdown signal received; draining in-flight requests"
        );
        // Report not-ready first, so probes arriving on kept-alive connections
        // steer traffic away while in-flight requests finish.
        readiness.begin_shutdown();
        // Nobody listening just means the server already stopped.
        let _ = signalled_tx.send(true);
    });

    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        let _ = drain_rx.wait_for(|signalled| *signalled).await;
    });
    let grace_expired = async move {
        let _ = grace_rx.wait_for(|signalled| *signalled).await;
        tokio::time::sleep(grace).await;
    };

    tokio::select! {
        result = std::future::IntoFuture::into_future(server) => {
            result.map_err(|e| format!("server error: {e}"))?;
            tracing::info!("shutdown complete");
        }
        () = grace_expired => {
            tracing::warn!(
                grace_secs = grace.as_secs(),
                "grace period elapsed with requests still running; closing them"
            );
        }
    }
    Ok(())
}

/// Resolves on Ctrl-C or, on Unix, SIGTERM (what container runtimes send).
async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %e, "cannot listen for Ctrl-C");
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(e) => {
                tracing::error!(error = %e, "cannot listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}

/// Config path: first CLI argument, else `GATEWAY_CONFIG`, else `config.toml`.
fn config_path() -> PathBuf {
    std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("GATEWAY_CONFIG").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("config.toml"))
}

/// Builds the adapter for one configured provider.
fn build_provider(
    p: &config::ResolvedProvider,
    http: &reqwest::Client,
) -> Result<Arc<dyn LlmProvider>, String> {
    let missing_key = || format!("provider `{}` needs an API key", p.name);
    Ok(match p.kind {
        ProviderKind::Openai => Arc::new(OpenAiProvider::new(
            OpenAiSettings {
                name: p.name.clone(),
                base_url: p.base_url.clone(),
                api_key: p.api_key.clone().ok_or_else(missing_key)?,
                models: p.models.clone(),
                timeout: p.timeout,
            },
            http.clone(),
        )),
        ProviderKind::Anthropic => Arc::new(AnthropicProvider::new(
            AnthropicSettings {
                name: p.name.clone(),
                base_url: p.base_url.clone(),
                api_key: p.api_key.clone().ok_or_else(missing_key)?,
                models: p.models.clone(),
                timeout: p.timeout,
            },
            http.clone(),
        )),
        ProviderKind::Ollama => Arc::new(OllamaProvider::new(
            OllamaSettings {
                name: p.name.clone(),
                base_url: p.base_url.clone(),
                api_key: p.api_key.clone(),
                models: p.models.clone(),
                timeout: p.timeout,
            },
            http.clone(),
        )),
    })
}

/// The composed gateway and the optional pieces that sit around it.
struct Built {
    gateway: Gateway,
    admin: Option<AdminState>,
    /// Queued usage that must be written out on shutdown.
    usage_writer: Option<Arc<BufferedUsageSink>>,
    metrics: Option<MetricsState>,
    /// What `/ready` consults besides the shutdown flag.
    readiness_checks: Vec<Arc<dyn ReadinessCheck>>,
}

/// Readiness check for the usage database: can it take a write right now?
struct UsageDatabaseCheck(Arc<SqliteUsageStore>);

#[async_trait::async_trait]
impl ReadinessCheck for UsageDatabaseCheck {
    fn name(&self) -> &str {
        "usage_database"
    }

    async fn check(&self) -> Result<(), String> {
        self.0.ping().await.map_err(|e| e.to_string())
    }
}

/// Wires config into concrete stages.
async fn build_gateway(config: &ResolvedConfig) -> Result<Built, String> {
    let metrics = config
        .metrics
        .as_ref()
        .map(|_| PrometheusMetrics::new().map(Arc::new))
        .transpose()
        .map_err(|e| format!("cannot set up metrics: {e}"))?;

    let http = reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .build()
        .map_err(|e| format!("cannot build HTTP client: {e}"))?;

    let providers: Vec<(String, Arc<dyn LlmProvider>)> = config
        .providers
        .iter()
        .map(|p| Ok((p.name.clone(), build_provider(p, &http)?)))
        .collect::<Result<_, String>>()?;
    let by_name: HashMap<&str, Arc<dyn LlmProvider>> = providers
        .iter()
        .map(|(name, provider)| (name.as_str(), provider.clone()))
        .collect();

    // Without rules, every provider that lists the model is a candidate, in
    // config order (first = preferred, rest = fallbacks). Rules, when given,
    // take precedence for the models they match.
    let default_routing: Arc<dyn RoutingPolicy> = Arc::new(FirstMatchRouting::new(
        providers.iter().map(|(_, p)| p.clone()).collect(),
    ));
    let routing: Arc<dyn RoutingPolicy> = if config.routing_rules.is_empty() {
        default_routing
    } else {
        let rules = config
            .routing_rules
            .iter()
            .map(|rule| {
                let chain =
                    rule.targets
                        .iter()
                        .map(|target| {
                            // Config validation guarantees every name exists.
                            let provider = by_name
                                .get(target.provider.as_str())
                                .cloned()
                                .ok_or_else(|| {
                                    format!(
                                        "routing rule `{}` names unknown provider `{}`",
                                        rule.model, target.provider
                                    )
                                })?;
                            Ok(match &target.model {
                                Some(model) => Candidate::with_model(provider, model.clone()),
                                None => Candidate::new(provider),
                            })
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                Ok(RoutingRule {
                    model_pattern: rule.model.clone(),
                    targets: chain,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Arc::new(RuleRouting::new(rules, default_routing))
    };

    let keys = config
        .clients
        .iter()
        .map(|c| (c.api_key.clone(), ClientId(c.id.clone())))
        .collect();

    let mut gateway = Gateway::new(Arc::new(StaticKeyAuthenticator::new(keys)), routing);
    if let Some(metrics) = &metrics {
        gateway = gateway.with_observer(metrics.clone());
    }

    let limits: Vec<(String, ClientLimit)> = config
        .clients
        .iter()
        .filter_map(|c| {
            let limit = c.rate_limit?;
            // Config validation guarantees non-zero values.
            Some((
                c.id.clone(),
                ClientLimit::new(limit.requests_per_minute, limit.burst)?,
            ))
        })
        .collect();
    if !limits.is_empty() {
        gateway = gateway.with_rate_limiter(Arc::new(GovernorRateLimiter::new(limits)));
    }

    if let Some(resilience) = &config.resilience {
        if resilience.retries > 0 {
            gateway = gateway.with_retry_policy(Arc::new(ExponentialBackoff::new(
                resilience.retries,
                resilience.retry_backoff,
                resilience.max_retry_wait,
            )));
        }
        if let Some(breaker) = &resilience.breaker {
            let breaker = Arc::new(ConsecutiveFailureBreaker::new(
                breaker.failure_threshold,
                breaker.cooldown,
            ));
            gateway = gateway.with_provider_health(breaker.clone());
            if let Some(metrics) = &metrics {
                let providers: Vec<String> =
                    config.providers.iter().map(|p| p.name.clone()).collect();
                metrics.set_circuit_source(Box::new(move || {
                    providers
                        .iter()
                        .map(|name| (name.clone(), breaker.is_open(name)))
                        .collect()
                }));
            }
        }
    }

    let allowlists: Vec<(String, Vec<String>)> = config
        .clients
        .iter()
        .filter_map(|c| Some((c.id.clone(), c.allowed_models.clone()?)))
        .collect();
    if !allowlists.is_empty() {
        gateway = gateway.with_model_policy(Arc::new(ClientModelAllowlist::new(allowlists)));
    }

    if let Some(redaction) = &config.redaction {
        let custom: Vec<CustomPattern> = redaction
            .custom
            .iter()
            .map(|c| CustomPattern {
                name: c.name.clone(),
                regex: c.regex.clone(),
            })
            .collect();
        let redactor = RegexRedactor::new(&redaction.patterns, &custom)
            .map_err(|e| format!("invalid [redaction] config: {e}"))?;
        gateway = gateway.with_redactor(Arc::new(redactor));
    }

    if let Some(cache) = &config.cache {
        gateway = gateway.with_caching(ResponseCaching::new(
            Arc::new(MokaResponseCache::new(
                match cache.capacity {
                    ResolvedCapacity::Entries(n) => CacheCapacity::Entries(n),
                    ResolvedCapacity::Bytes(n) => CacheCapacity::Bytes(n),
                },
                cache.ttl,
            )),
            Arc::new(Sha256KeyStrategy::new(cache.only_deterministic)),
        ));
    }

    let mut admin = None;
    let mut usage_writer = None;
    let mut readiness_checks: Vec<Arc<dyn ReadinessCheck>> = Vec::new();
    if let Some(db_path) = &config.usage_sqlite_path {
        let store = Arc::new(
            SqliteUsageStore::connect(Path::new(db_path))
                .await
                .map_err(|e| format!("cannot open usage database `{db_path}`: {e}"))?,
        );
        let pricing = ConfigPricingTable::new(
            config
                .pricing
                .iter()
                .map(|p| PriceEntry {
                    pattern: p.pattern.clone(),
                    input_per_million: p.input_per_million,
                    output_per_million: p.output_per_million,
                })
                .collect(),
        );

        readiness_checks.push(Arc::new(UsageDatabaseCheck(store.clone())));

        // Writes go through a background queue (so requests never wait for the
        // database) unless the buffer is set to 0; reports flush it first so
        // they always include everything recorded so far.
        let (sink, reader): (Arc<dyn UsageSink>, Arc<dyn UsageReader>) =
            if config.usage_write_buffer > 0 {
                let buffered = BufferedUsageSink::spawn(store.clone(), config.usage_write_buffer);
                usage_writer = Some(buffered.clone());
                let reader = FlushBeforeRead::new(buffered.clone(), store.clone());
                (buffered, Arc::new(reader))
            } else {
                (store.clone(), store.clone())
            };
        let mut meter = UsageMeter::new(Arc::new(pricing), sink);
        if let Some(metrics) = &metrics {
            meter = meter.with_observer(metrics.clone());
            if let Some(writer) = &usage_writer {
                let writer = writer.clone();
                metrics.set_usage_dropped_source(Box::new(move || writer.dropped()));
            }
        }
        gateway = gateway.with_usage_meter(Arc::new(meter));

        if let Some(retention) = config.usage_retention {
            spawn_retention_pruner(store.clone(), retention);
        }

        if let Some(admin_key) = &config.admin_api_key {
            admin = Some(AdminState {
                auth: Arc::new(StaticKeyAuthenticator::new(vec![(
                    admin_key.clone(),
                    ClientId("admin".into()),
                )])),
                usage: reader,
            });
        }
    }

    let metrics = match (metrics, &config.metrics) {
        (Some(metrics), Some(settings)) => {
            if settings.api_key.is_none() {
                tracing::warn!(
                    "the /metrics endpoint has no api_key_env and is open to anyone who can reach \
                     the gateway; it reveals per-client traffic and spend"
                );
            }
            Some(MetricsState {
                metrics,
                auth: settings.api_key.as_ref().map(|key| {
                    Arc::new(StaticKeyAuthenticator::new(vec![(
                        key.clone(),
                        ClientId("metrics".into()),
                    )])) as Arc<dyn gateway_core::Authenticator>
                }),
            })
        }
        _ => None,
    };

    Ok(Built {
        gateway,
        admin,
        usage_writer,
        metrics,
        readiness_checks,
    })
}
