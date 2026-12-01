//! Composition root: the only place concrete pipeline stages are constructed.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use gateway_core::{ClientId, Gateway, LlmProvider, ResponseCaching, UsageMeter, UsageReader};
use gateway_policies::{
    ClientLimit, ConfigPricingTable, CustomPattern, FirstMatchRouting, GovernorRateLimiter,
    MokaResponseCache, PriceEntry, RegexRedactor, Sha256KeyStrategy, SqliteUsageStore,
    StaticKeyAuthenticator,
};
use gateway_providers::{OpenAiProvider, OpenAiSettings};
use gateway_server::config::{self, ProviderKind, ResolvedConfig};
use gateway_server::AdminState;
use tracing_subscriber::EnvFilter;

/// Connect timeout for upstream connections; per-call timeouts are per provider.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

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

    let (gateway, admin) = build_gateway(&config).await?;
    let app = gateway_server::router(Arc::new(gateway), admin);

    let listener = tokio::net::TcpListener::bind(&config.listen)
        .await
        .map_err(|e| format!("cannot listen on {}: {e}", config.listen))?;
    tracing::info!(listen = %config.listen, config = %path.display(), "gateway started");

    axum::serve(listener, app)
        .await
        .map_err(|e| format!("server error: {e}"))
}

/// Config path: first CLI argument, else `GATEWAY_CONFIG`, else `config.toml`.
fn config_path() -> PathBuf {
    std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("GATEWAY_CONFIG").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("config.toml"))
}

/// Wires config into concrete stages. Returns the admin API state too when
/// the admin endpoint is configured.
async fn build_gateway(config: &ResolvedConfig) -> Result<(Gateway, Option<AdminState>), String> {
    let http = reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .build()
        .map_err(|e| format!("cannot build HTTP client: {e}"))?;

    let providers: Vec<Arc<dyn LlmProvider>> = config
        .providers
        .iter()
        .map(|p| match p.kind {
            ProviderKind::Openai => Arc::new(OpenAiProvider::new(
                OpenAiSettings {
                    name: p.name.clone(),
                    base_url: p.base_url.clone(),
                    api_key: p.api_key.clone(),
                    models: p.models.clone(),
                    timeout: p.timeout,
                },
                http.clone(),
            )) as Arc<dyn LlmProvider>,
        })
        .collect();

    let keys = config
        .clients
        .iter()
        .map(|c| (c.api_key.clone(), ClientId(c.id.clone())))
        .collect();

    let mut gateway = Gateway::new(
        Arc::new(StaticKeyAuthenticator::new(keys)),
        Arc::new(FirstMatchRouting::new(providers)),
    );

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
            Arc::new(MokaResponseCache::new(cache.max_entries, cache.ttl)),
            Arc::new(Sha256KeyStrategy::new(cache.only_deterministic)),
        ));
    }

    let mut admin = None;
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
        gateway =
            gateway.with_usage_meter(Arc::new(UsageMeter::new(Arc::new(pricing), store.clone())));

        if let Some(admin_key) = &config.admin_api_key {
            admin = Some(AdminState {
                auth: Arc::new(StaticKeyAuthenticator::new(vec![(
                    admin_key.clone(),
                    ClientId("admin".into()),
                )])),
                usage: store as Arc<dyn UsageReader>,
            });
        }
    }
    Ok((gateway, admin))
}
