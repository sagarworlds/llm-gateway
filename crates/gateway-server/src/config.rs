//! TOML configuration: parsing, validation and secret resolution.
//!
//! Secrets are never read from the file; it only names the environment
//! variables that hold them (`api_key_env`).

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Duration;

use serde::Deserialize;
use thiserror::Error;

/// Default upstream timeout when `timeout_secs` is omitted.
const DEFAULT_TIMEOUT_SECS: u64 = 60;

/// Reasons configuration loading can fail. Every variant is shown to the
/// operator at startup, so messages name the offending setting.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("cannot read config file `{path}`: {source}")]
    Read {
        path: String,
        source: std::io::Error,
    },
    #[error("invalid config file `{path}`: {source}")]
    Parse {
        path: String,
        source: toml::de::Error,
    },
    #[error("invalid config: {0}")]
    Invalid(String),
    #[error("environment variable `{var}` (used by {used_by}) is not set or empty")]
    MissingEnv { var: String, used_by: String },
}

/// Raw, as-written configuration file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub server: ServerConfig,
    pub clients: Vec<ClientConfig>,
    pub providers: Vec<ProviderConfig>,
    /// Absent = usage metering (and the admin endpoint) disabled.
    pub usage: Option<UsageConfig>,
    /// Credentials for `/admin/*`; requires `[usage]`.
    pub admin: Option<AdminConfig>,
    /// Absent (or `enabled = false`) = no `/metrics` endpoint.
    pub metrics: Option<MetricsConfig>,
    /// Absent (or `enabled = false`) = no trace export.
    pub tracing: Option<TracingConfig>,
    /// Absent = route by each provider's `models` list, in config order.
    pub routing: Option<RoutingConfig>,
    /// Absent = no retries and no circuit breaker (providers are simply tried
    /// in order). Present = on, with the defaults below.
    pub resilience: Option<ResilienceConfig>,
    /// Absent (or `enabled = false`) = response caching disabled.
    pub cache: Option<CacheConfig>,
    /// Absent (or `enabled = false`) = PII redaction disabled.
    pub redaction: Option<RedactionConfig>,
    /// `"provider/model"` (globs allowed) → USD per 1M tokens.
    #[serde(default)]
    pub pricing: BTreeMap<String, PriceConfig>,
}

/// `[tracing]` section: OpenTelemetry trace export over OTLP/HTTP.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TracingConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Collector base URL, e.g. `http://localhost:4318`. `/v1/traces` is added.
    pub otlp_endpoint: String,
    /// The `service.name` traces are reported under.
    #[serde(default = "default_service_name")]
    pub service_name: String,
    /// Fraction of new traces to record, `0.0..=1.0`. A request that arrives
    /// with a sampled `traceparent` is always recorded.
    #[serde(default = "default_sample_ratio")]
    pub sample_ratio: f64,
    /// Environment variable holding extra export headers as `name=value,...`
    /// (for example an API key for a hosted backend).
    pub headers_env: Option<String>,
}

fn default_service_name() -> String {
    "llm-gateway".to_owned()
}

fn default_sample_ratio() -> f64 {
    1.0
}

/// `[metrics]` section: the Prometheus `/metrics` endpoint.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Environment variable holding a bearer token Prometheus must present.
    /// Without it the endpoint is open: protect it by network instead.
    pub api_key_env: Option<String>,
}

/// `[resilience]` section: retry and circuit-breaker behaviour.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResilienceConfig {
    /// Extra attempts on the last-resort provider after a transient failure
    /// (0 = none). Earlier providers fall back to the next one immediately.
    #[serde(default = "default_retries")]
    pub retries: u32,
    /// First pause before a retry; later pauses double.
    #[serde(default = "default_retry_backoff_ms")]
    pub retry_backoff_ms: u64,
    /// Longest pause, and the longest upstream `Retry-After` that is obeyed;
    /// a request asking for more is not retried.
    #[serde(default = "default_max_retry_wait_secs")]
    pub max_retry_wait_secs: u64,
    /// Consecutive failures that open a provider's circuit (0 = no breaker).
    #[serde(default = "default_breaker_failure_threshold")]
    pub breaker_failure_threshold: u32,
    /// How long an open circuit refuses calls before one trial call.
    #[serde(default = "default_breaker_cooldown_secs")]
    pub breaker_cooldown_secs: u64,
}

/// Most retries that make sense inside one request's time budget.
const MAX_RETRIES: u32 = 10;

fn default_retries() -> u32 {
    1
}

fn default_retry_backoff_ms() -> u64 {
    200
}

fn default_max_retry_wait_secs() -> u64 {
    5
}

fn default_breaker_failure_threshold() -> u32 {
    5
}

fn default_breaker_cooldown_secs() -> u64 {
    30
}

/// `[routing]` section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingConfig {
    /// Checked in order; the first rule whose `model` glob matches wins.
    pub rules: Vec<RoutingRuleConfig>,
}

/// One routing rule: `{ model = "gpt-*", providers = ["openai", "ollama"] }`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingRuleConfig {
    /// Glob over the requested model name. A name without wildcards works as
    /// an alias (`fast`).
    pub model: String,
    /// Targets, first = preferred, the rest = fallbacks.
    pub providers: Vec<RoutingTargetConfig>,
}

/// A routing target: a provider name, or a provider plus the model name to
/// ask it for (`{ provider = "ollama", model = "llama3.1" }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutingTargetConfig {
    pub provider: String,
    /// Sent to the provider instead of the requested model name.
    pub model: Option<String>,
}

/// The table form of a target.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetWithModel {
    provider: String,
    model: String,
}

impl<'de> Deserialize<'de> for RoutingTargetConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::{Error, MapAccess, Visitor};

        const EXPECTED: &str = "a provider name, or { provider = \"...\", model = \"...\" }";

        struct TargetVisitor;
        impl<'de> Visitor<'de> for TargetVisitor {
            type Value = RoutingTargetConfig;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(EXPECTED)
            }

            fn visit_str<E: Error>(self, name: &str) -> Result<Self::Value, E> {
                Ok(RoutingTargetConfig {
                    provider: name.to_owned(),
                    model: None,
                })
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                // Reuses the struct's field checking, so a typo such as
                // `modle = ...` is named in the error.
                let target = TargetWithModel::deserialize(
                    serde::de::value::MapAccessDeserializer::new(map),
                )?;
                Ok(RoutingTargetConfig {
                    provider: target.provider,
                    model: Some(target.model),
                })
            }
        }

        deserializer.deserialize_any(TargetVisitor)
    }
}

/// `[redaction]` section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedactionConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Built-in pattern names; all of them when omitted.
    #[serde(default = "default_redaction_patterns")]
    pub patterns: Vec<String>,
    #[serde(default)]
    pub custom: Vec<CustomRedactionConfig>,
}

/// One `custom = [{ name, regex }]` entry.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomRedactionConfig {
    pub name: String,
    pub regex: String,
}

fn default_redaction_patterns() -> Vec<String> {
    ["email", "phone_in", "phone_intl", "credit_card", "pan_in"]
        .map(str::to_owned)
        .to_vec()
}

/// `[cache]` section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Bound the cache by number of responses (default 10 000). Set either
    /// this or `max_bytes`, not both.
    pub max_entries: Option<u64>,
    /// Bound the cache by approximate memory use instead.
    pub max_bytes: Option<u64>,
    #[serde(default = "default_ttl_secs")]
    pub ttl_secs: u64,
    /// Cache only when `temperature == 0` or the client sends
    /// `X-Gateway-Cache: on`.
    #[serde(default = "default_true")]
    pub only_deterministic: bool,
}

fn default_true() -> bool {
    true
}

/// Cache size when neither `max_entries` nor `max_bytes` is given.
const DEFAULT_MAX_ENTRIES: u64 = 10_000;

fn default_ttl_secs() -> u64 {
    3600
}

/// `[usage]` section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageConfig {
    pub sqlite_path: String,
    /// How many usage records may wait to be written (they are stored in the
    /// background so requests never wait for the database). 0 = write each
    /// record before the response is sent.
    #[serde(default = "default_write_buffer")]
    pub write_buffer: usize,
    /// Delete usage older than this many days (checked hourly). Absent = keep
    /// everything.
    pub retention_days: Option<u64>,
}

/// Default queue size for background usage writes.
fn default_write_buffer() -> usize {
    10_000
}

/// Largest accepted `usage.write_buffer`.
const MAX_WRITE_BUFFER: usize = 1_000_000;

/// Largest accepted `usage.retention_days` (100 years).
const MAX_RETENTION_DAYS: u64 = 36_500;

/// `[admin]` section. A separate key from the client keys: usage reports
/// cover every client, so no client key may read them.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminConfig {
    pub api_key_env: String,
}

/// One `[pricing]` entry, USD per 1M tokens.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceConfig {
    pub input: f64,
    pub output: f64,
}

/// `[server]` section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub listen: String,
    /// Largest accepted request body, in bytes.
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    /// Bound on handling a request up to its first response byte.
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
    /// A stream that sends nothing for this long is cut off.
    #[serde(default = "default_stream_idle_timeout_secs")]
    pub stream_idle_timeout_secs: u64,
    /// How long shutdown waits for in-flight requests before closing them.
    #[serde(default = "default_shutdown_timeout_secs")]
    pub shutdown_timeout_secs: u64,
    #[serde(default)]
    pub log_format: LogFormat,
}

/// Format of log lines on stdout.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    /// One JSON object per line (default; for log pipelines).
    #[default]
    Json,
    /// Human-readable lines, for local development.
    Text,
}

fn default_max_body_bytes() -> usize {
    4 * 1024 * 1024
}

fn default_request_timeout_secs() -> u64 {
    120
}

fn default_stream_idle_timeout_secs() -> u64 {
    60
}

fn default_shutdown_timeout_secs() -> u64 {
    30
}

/// A `[[clients]]` entry: an application allowed to call the gateway.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientConfig {
    pub id: String,
    pub api_key_env: String,
    /// Absent = this client is not rate limited.
    pub rate_limit: Option<RateLimitConfig>,
    /// Globs of model names (as requested) this client may use. Absent = any.
    pub allowed_models: Option<Vec<String>>,
}

/// A client's `rate_limit = { requests_per_minute, burst }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateLimitConfig {
    /// Steady refill rate of the token bucket.
    pub requests_per_minute: u32,
    /// Bucket size: requests admitted back-to-back before throttling starts.
    pub burst: u32,
}

/// Supported upstream provider kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    Openai,
    Anthropic,
    Ollama,
}

impl ProviderKind {
    /// Whether the provider cannot be used without an API key. Ollama is
    /// normally unauthenticated.
    fn requires_api_key(self) -> bool {
        !matches!(self, ProviderKind::Ollama)
    }
}

/// A `[[providers]]` entry.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    /// Required for `openai` and `anthropic`; optional for `ollama`.
    pub api_key_env: Option<String>,
    pub models: Vec<String>,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

fn default_timeout_secs() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

/// A client with its API key resolved from the environment.
#[derive(Debug)]
pub struct ResolvedClient {
    pub id: String,
    pub api_key: String,
    pub rate_limit: Option<RateLimitConfig>,
    pub allowed_models: Option<Vec<String>>,
}

/// A provider with its API key resolved from the environment.
#[derive(Debug)]
pub struct ResolvedProvider {
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    /// `None` only for kinds that need no key.
    pub api_key: Option<String>,
    pub models: Vec<String>,
    pub timeout: Duration,
}

/// Validated trace-export settings.
#[derive(Debug, PartialEq)]
pub struct ResolvedTracing {
    /// Full URL traces are posted to (ends in `/v1/traces`).
    pub traces_url: String,
    pub service_name: String,
    pub sample_ratio: f64,
    /// Extra headers sent with every export. Values may be secrets.
    pub headers: Vec<(String, String)>,
}

/// Validated `/metrics` settings.
#[derive(Debug, PartialEq, Eq)]
pub struct ResolvedMetrics {
    /// The bearer token scrapers must present; `None` leaves the endpoint open.
    pub api_key: Option<String>,
}

/// Validated retry and circuit-breaker settings.
#[derive(Debug, PartialEq, Eq)]
pub struct ResolvedResilience {
    pub retries: u32,
    pub retry_backoff: Duration,
    pub max_retry_wait: Duration,
    /// `None` when the breaker is switched off.
    pub breaker: Option<ResolvedBreaker>,
}

/// Validated circuit-breaker settings.
#[derive(Debug, PartialEq, Eq)]
pub struct ResolvedBreaker {
    pub failure_threshold: u32,
    pub cooldown: Duration,
}

/// A validated routing rule.
#[derive(Debug, PartialEq, Eq)]
pub struct ResolvedRoutingRule {
    pub model: String,
    pub targets: Vec<RoutingTargetConfig>,
}

/// A custom redaction pattern, as configured.
#[derive(Debug, PartialEq, Eq)]
pub struct ResolvedCustomPattern {
    pub name: String,
    pub regex: String,
}

/// Redaction settings. Pattern names and regexes are checked when the
/// redactor is built at startup (a bad one stops the gateway with a clear
/// message), which keeps that knowledge in one place.
#[derive(Debug, PartialEq, Eq)]
pub struct ResolvedRedaction {
    pub patterns: Vec<String>,
    pub custom: Vec<ResolvedCustomPattern>,
}

/// What bounds the response cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedCapacity {
    /// Number of cached responses.
    Entries(u64),
    /// Approximate bytes of cached responses.
    Bytes(u64),
}

/// Validated cache settings.
#[derive(Debug, PartialEq, Eq)]
pub struct ResolvedCache {
    pub capacity: ResolvedCapacity,
    pub ttl: Duration,
    pub only_deterministic: bool,
}

/// A validated price entry.
#[derive(Debug, PartialEq)]
pub struct ResolvedPrice {
    pub pattern: String,
    pub input_per_million: f64,
    pub output_per_million: f64,
}

/// Fully validated configuration, ready to build the gateway from.
#[derive(Debug)]
pub struct ResolvedConfig {
    pub listen: String,
    pub max_body_bytes: usize,
    pub request_timeout: Duration,
    pub stream_idle_timeout: Duration,
    pub shutdown_timeout: Duration,
    pub log_format: LogFormat,
    pub clients: Vec<ResolvedClient>,
    pub providers: Vec<ResolvedProvider>,
    /// Empty when no `[routing]` section is configured.
    pub routing_rules: Vec<ResolvedRoutingRule>,
    /// `None` when there is no `[resilience]` section.
    pub resilience: Option<ResolvedResilience>,
    /// `None` when `/metrics` is not enabled.
    pub metrics: Option<ResolvedMetrics>,
    /// `None` when trace export is not enabled.
    pub tracing: Option<ResolvedTracing>,
    /// SQLite path, when metering is enabled.
    pub usage_sqlite_path: Option<String>,
    /// Queue size for background usage writes (0 = synchronous writes).
    pub usage_write_buffer: usize,
    /// How long usage is kept; `None` keeps it forever.
    pub usage_retention: Option<Duration>,
    /// Admin API key, when the admin endpoint is enabled.
    pub admin_api_key: Option<String>,
    pub pricing: Vec<ResolvedPrice>,
    /// `None` when caching is absent or disabled.
    pub cache: Option<ResolvedCache>,
    /// `None` when redaction is absent or disabled.
    pub redaction: Option<ResolvedRedaction>,
}

/// Reads, parses, validates and resolves the config file at `path`.
///
/// `env` looks up an environment variable (injected so tests need not touch
/// the process environment).
///
/// # Errors
/// Returns a [`ConfigError`] describing the first problem found.
pub fn load(
    path: &Path,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<ResolvedConfig, ConfigError> {
    let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
        path: path.display().to_string(),
        source,
    })?;
    parse(&text, &path.display().to_string(), env)
}

/// Parses config text; `origin` names the source in error messages.
///
/// # Errors
/// Returns a [`ConfigError`] describing the first problem found.
pub fn parse(
    text: &str,
    origin: &str,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<ResolvedConfig, ConfigError> {
    let config: Config = toml::from_str(text).map_err(|source| ConfigError::Parse {
        path: origin.to_owned(),
        source,
    })?;
    config.resolve(env)
}

impl Config {
    /// Validates structure, then resolves API keys from the environment.
    ///
    /// # Errors
    /// Returns a [`ConfigError`] describing the first problem found.
    pub fn resolve(
        self,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ResolvedConfig, ConfigError> {
        self.validate()?;

        let clients = self
            .clients
            .into_iter()
            .map(|c| {
                let api_key = require_env(env, &c.api_key_env, &format!("client `{}`", c.id))?;
                Ok(ResolvedClient {
                    id: c.id,
                    api_key,
                    rate_limit: c.rate_limit,
                    allowed_models: c.allowed_models,
                })
            })
            .collect::<Result<Vec<_>, ConfigError>>()?;
        reject_duplicate_keys(&clients)?;

        let providers = self
            .providers
            .into_iter()
            .map(|p| {
                let api_key = p
                    .api_key_env
                    .as_deref()
                    .map(|var| require_env(env, var, &format!("provider `{}`", p.name)))
                    .transpose()?;
                Ok(ResolvedProvider {
                    name: p.name,
                    kind: p.kind,
                    base_url: p.base_url,
                    api_key,
                    models: p.models,
                    timeout: Duration::from_secs(p.timeout_secs),
                })
            })
            .collect::<Result<Vec<_>, ConfigError>>()?;

        let admin_api_key = self
            .admin
            .map(|a| require_env(env, &a.api_key_env, "[admin]"))
            .transpose()?;
        if let Some(key) = &admin_api_key {
            if clients.iter().any(|c| &c.api_key == key) {
                return Err(ConfigError::Invalid(
                    "the [admin] API key must differ from every client key".into(),
                ));
            }
        }

        let metrics = match self.metrics.filter(|m| m.enabled) {
            Some(m) => {
                let api_key = m
                    .api_key_env
                    .as_deref()
                    .map(|var| require_env(env, var, "[metrics]"))
                    .transpose()?;
                // The metrics reveal every client's traffic and spend, so no
                // client key may double as the metrics key.
                if api_key
                    .as_ref()
                    .is_some_and(|key| clients.iter().any(|c| &c.api_key == key))
                {
                    return Err(ConfigError::Invalid(
                        "the [metrics] API key must differ from every client key".into(),
                    ));
                }
                Some(ResolvedMetrics { api_key })
            }
            None => None,
        };

        let tracing = self
            .tracing
            .filter(|t| t.enabled)
            .map(|t| resolve_tracing(t, env))
            .transpose()?;

        let pricing = self
            .pricing
            .into_iter()
            .map(|(pattern, p)| ResolvedPrice {
                pattern,
                input_per_million: p.input,
                output_per_million: p.output,
            })
            .collect();

        Ok(ResolvedConfig {
            listen: self.server.listen,
            max_body_bytes: self.server.max_body_bytes,
            request_timeout: Duration::from_secs(self.server.request_timeout_secs),
            stream_idle_timeout: Duration::from_secs(self.server.stream_idle_timeout_secs),
            shutdown_timeout: Duration::from_secs(self.server.shutdown_timeout_secs),
            log_format: self.server.log_format,
            clients,
            providers,
            metrics,
            tracing,
            resilience: self.resilience.map(|r| ResolvedResilience {
                retries: r.retries,
                retry_backoff: Duration::from_millis(r.retry_backoff_ms),
                max_retry_wait: Duration::from_secs(r.max_retry_wait_secs),
                breaker: (r.breaker_failure_threshold > 0).then(|| ResolvedBreaker {
                    failure_threshold: r.breaker_failure_threshold,
                    cooldown: Duration::from_secs(r.breaker_cooldown_secs),
                }),
            }),
            routing_rules: self
                .routing
                .map(|r| {
                    r.rules
                        .into_iter()
                        .map(|rule| ResolvedRoutingRule {
                            model: rule.model,
                            targets: rule.providers,
                        })
                        .collect()
                })
                .unwrap_or_default(),
            usage_sqlite_path: self.usage.as_ref().map(|u| u.sqlite_path.clone()),
            usage_write_buffer: self
                .usage
                .as_ref()
                .map_or_else(default_write_buffer, |u| u.write_buffer),
            usage_retention: self
                .usage
                .as_ref()
                .and_then(|u| u.retention_days)
                .map(|days| Duration::from_secs(days * 24 * 60 * 60)),
            admin_api_key,
            pricing,
            redaction: self
                .redaction
                .filter(|r| r.enabled)
                .map(|r| ResolvedRedaction {
                    patterns: r.patterns,
                    custom: r
                        .custom
                        .into_iter()
                        .map(|c| ResolvedCustomPattern {
                            name: c.name,
                            regex: c.regex,
                        })
                        .collect(),
                }),
            cache: self.cache.filter(|c| c.enabled).map(|c| ResolvedCache {
                capacity: match c.max_bytes {
                    Some(bytes) => ResolvedCapacity::Bytes(bytes),
                    None => ResolvedCapacity::Entries(c.max_entries.unwrap_or(DEFAULT_MAX_ENTRIES)),
                },
                ttl: Duration::from_secs(c.ttl_secs),
                only_deterministic: c.only_deterministic,
            }),
        })
    }

    fn validate(&self) -> Result<(), ConfigError> {
        let invalid = |msg: String| Err(ConfigError::Invalid(msg));

        if self.server.listen.parse::<std::net::SocketAddr>().is_err() {
            return invalid(format!(
                "server.listen `{}` is not a valid host:port address",
                self.server.listen
            ));
        }
        let server = &self.server;
        for (name, value) in [
            ("max_body_bytes", server.max_body_bytes as u64),
            ("request_timeout_secs", server.request_timeout_secs),
            ("stream_idle_timeout_secs", server.stream_idle_timeout_secs),
            ("shutdown_timeout_secs", server.shutdown_timeout_secs),
        ] {
            if value == 0 {
                return invalid(format!("server.{name} must be > 0"));
            }
        }
        if self.clients.is_empty() {
            return invalid("at least one [[clients]] entry is required".into());
        }
        if self.providers.is_empty() {
            return invalid("at least one [[providers]] entry is required".into());
        }

        let mut seen = HashSet::new();
        for c in &self.clients {
            if c.id.trim().is_empty() {
                return invalid("a client has an empty `id`".into());
            }
            if !seen.insert(c.id.as_str()) {
                return invalid(format!("duplicate client id `{}`", c.id));
            }
            if let Some(models) = &c.allowed_models {
                // An empty list would silently lock the client out of everything;
                // leave the key out for "no restriction".
                if models.is_empty() || models.iter().any(|m| m.trim().is_empty()) {
                    return invalid(format!(
                        "client `{}`: allowed_models must list at least one non-empty model name \
                         (omit it to allow every model)",
                        c.id
                    ));
                }
            }
            if let Some(limit) = &c.rate_limit {
                if limit.requests_per_minute == 0 || limit.burst == 0 {
                    return invalid(format!(
                        "client `{}`: rate_limit.requests_per_minute and burst must be > 0",
                        c.id
                    ));
                }
            }
        }

        let mut seen = HashSet::new();
        for p in &self.providers {
            if p.name.trim().is_empty() {
                return invalid("a provider has an empty `name`".into());
            }
            if !seen.insert(p.name.as_str()) {
                return invalid(format!("duplicate provider name `{}`", p.name));
            }
            if reqwest::Url::parse(&p.base_url).is_err() {
                return invalid(format!(
                    "provider `{}`: base_url `{}` is not a valid URL",
                    p.name, p.base_url
                ));
            }
            if p.models.is_empty() {
                return invalid(format!("provider `{}`: `models` must not be empty", p.name));
            }
            if p.kind.requires_api_key() && p.api_key_env.is_none() {
                return invalid(format!(
                    "provider `{}`: `api_key_env` is required for kind {:?}",
                    p.name, p.kind
                ));
            }
            if p.timeout_secs == 0 {
                return invalid(format!("provider `{}`: timeout_secs must be > 0", p.name));
            }
        }
        self.validate_routing()?;
        self.validate_resilience()?;
        self.validate_metering()
    }

    fn validate_resilience(&self) -> Result<(), ConfigError> {
        let Some(r) = &self.resilience else {
            return Ok(());
        };
        let invalid = |msg: String| Err(ConfigError::Invalid(msg));
        if r.retries > MAX_RETRIES {
            return invalid(format!(
                "resilience.retries must be at most {MAX_RETRIES}, got {}",
                r.retries
            ));
        }
        if r.retries > 0 && r.retry_backoff_ms == 0 {
            return invalid("resilience.retry_backoff_ms must be > 0 when retries are on".into());
        }
        if r.max_retry_wait_secs == 0 {
            return invalid("resilience.max_retry_wait_secs must be > 0".into());
        }
        if r.breaker_failure_threshold > 0 && r.breaker_cooldown_secs == 0 {
            return invalid(
                "resilience.breaker_cooldown_secs must be > 0 when the breaker is on \
                 (set breaker_failure_threshold = 0 to turn it off)"
                    .into(),
            );
        }
        Ok(())
    }

    /// Every rule needs a model pattern and at least one known, distinct provider.
    fn validate_routing(&self) -> Result<(), ConfigError> {
        let Some(routing) = &self.routing else {
            return Ok(());
        };
        let known: HashSet<&str> = self.providers.iter().map(|p| p.name.as_str()).collect();
        for (index, rule) in routing.rules.iter().enumerate() {
            let at = format!("routing.rules[{index}]");
            if rule.model.trim().is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "{at}: `model` must not be empty"
                )));
            }
            if rule.providers.is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "{at} (`{}`): `providers` must not be empty",
                    rule.model
                )));
            }
            // The same provider may appear again only with a different model
            // (for example a cheaper one as a fallback); an identical target
            // twice could never behave differently.
            let mut seen = HashSet::new();
            for target in &rule.providers {
                let name = &target.provider;
                if !known.contains(name.as_str()) {
                    return Err(ConfigError::Invalid(format!(
                        "{at} (`{}`) names unknown provider `{name}`",
                        rule.model
                    )));
                }
                if target.model.as_deref().is_some_and(|m| m.trim().is_empty()) {
                    return Err(ConfigError::Invalid(format!(
                        "{at} (`{}`): the model for provider `{name}` must not be empty",
                        rule.model
                    )));
                }
                if !seen.insert((name.as_str(), target.model.as_deref())) {
                    return Err(ConfigError::Invalid(format!(
                        "{at} (`{}`) lists provider `{name}` twice with the same model",
                        rule.model
                    )));
                }
            }
        }
        Ok(())
    }

    fn validate_metering(&self) -> Result<(), ConfigError> {
        let invalid = |msg: String| Err(ConfigError::Invalid(msg));

        if let Some(usage) = &self.usage {
            if usage.sqlite_path.trim().is_empty() {
                return invalid("usage.sqlite_path must not be empty".into());
            }
            if usage.write_buffer > MAX_WRITE_BUFFER {
                return invalid(format!(
                    "usage.write_buffer must be at most {MAX_WRITE_BUFFER} (0 writes synchronously)"
                ));
            }
            if let Some(days) = usage.retention_days {
                if days == 0 || days > MAX_RETENTION_DAYS {
                    return invalid(format!(
                        "usage.retention_days must be between 1 and {MAX_RETENTION_DAYS}"
                    ));
                }
            }
        }
        if let Some(cache) = &self.cache {
            if cache.max_entries.is_some() && cache.max_bytes.is_some() {
                return invalid("set either cache.max_entries or cache.max_bytes, not both".into());
            }
            if cache.max_entries == Some(0) {
                return invalid("cache.max_entries must be > 0".into());
            }
            if cache.max_bytes == Some(0) {
                return invalid("cache.max_bytes must be > 0".into());
            }
            if cache.ttl_secs == 0 {
                return invalid("cache.ttl_secs must be > 0".into());
            }
            // The cache library panics on absurdly long TTLs; report it as a
            // config error instead of crashing at startup.
            if cache.ttl_secs > gateway_policies::MAX_TTL.as_secs() {
                return invalid(format!(
                    "cache.ttl_secs must be at most {} (10 years)",
                    gateway_policies::MAX_TTL.as_secs()
                ));
            }
        }
        if self.admin.is_some() && self.usage.is_none() {
            return invalid("[admin] requires a [usage] section (nothing to report)".into());
        }
        for (pattern, price) in &self.pricing {
            if !pattern.contains('/') {
                return invalid(format!(
                    "pricing key `{pattern}` must look like `provider/model`"
                ));
            }
            for (field, value) in [("input", price.input), ("output", price.output)] {
                if !value.is_finite() || value < 0.0 {
                    return invalid(format!(
                        "pricing `{pattern}`: {field} must be a non-negative number"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Validates `[tracing]` and reads its header secrets from the environment.
fn resolve_tracing(
    t: TracingConfig,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<ResolvedTracing, ConfigError> {
    let invalid = |msg: String| ConfigError::Invalid(format!("[tracing] {msg}"));

    let endpoint = t.otlp_endpoint.trim().trim_end_matches('/');
    let url = reqwest::Url::parse(endpoint)
        .ok()
        .filter(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some())
        .ok_or_else(|| {
            invalid(format!(
                "otlp_endpoint `{}` must be an http:// or https:// URL",
                t.otlp_endpoint
            ))
        })?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(invalid(
            "otlp_endpoint must not have a query or fragment".into(),
        ));
    }
    if t.service_name.trim().is_empty() {
        return Err(invalid("service_name must not be empty".into()));
    }
    if !(0.0..=1.0).contains(&t.sample_ratio) {
        // The range check also rejects NaN.
        return Err(invalid(format!(
            "sample_ratio must be between 0.0 and 1.0, got {}",
            t.sample_ratio
        )));
    }
    let headers = match t.headers_env.as_deref() {
        Some(var) => parse_export_headers(&require_env(env, var, "[tracing]")?)
            .map_err(|e| invalid(format!("`{var}`: {e}")))?,
        None => Vec::new(),
    };

    // Collectors expect OTLP/HTTP traces at this path; accept a URL that
    // already ends with it.
    let traces_url = if endpoint.ends_with("/v1/traces") {
        endpoint.to_owned()
    } else {
        format!("{endpoint}/v1/traces")
    };
    Ok(ResolvedTracing {
        traces_url,
        service_name: t.service_name.trim().to_owned(),
        sample_ratio: t.sample_ratio,
        headers,
    })
}

/// Parses `name=value,name2=value2`. Errors never echo a value, because values
/// are usually secrets.
fn parse_export_headers(raw: &str) -> Result<Vec<(String, String)>, String> {
    raw.split(',')
        .map(str::trim)
        .filter(|pair| !pair.is_empty())
        .enumerate()
        .map(|(i, pair)| {
            let (name, value) = pair
                .split_once('=')
                .ok_or_else(|| format!("entry {} is not `name=value`", i + 1))?;
            let name = name.trim();
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            {
                return Err(format!("entry {} has an invalid header name", i + 1));
            }
            Ok((name.to_owned(), value.trim().to_owned()))
        })
        .collect()
}

fn require_env(
    env: &dyn Fn(&str) -> Option<String>,
    var: &str,
    used_by: &str,
) -> Result<String, ConfigError> {
    // Trim: values from Kubernetes secrets or `.env` files often end in a
    // newline, and bearer tokens are compared trimmed, so an untrimmed key
    // could never match a client and could not be sent as a header.
    match env(var).map(|value| value.trim().to_owned()) {
        Some(value) if !value.is_empty() => Ok(value),
        _ => Err(ConfigError::MissingEnv {
            var: var.to_owned(),
            used_by: used_by.to_owned(),
        }),
    }
}

/// Two clients sharing a key would make authentication ambiguous.
fn reject_duplicate_keys(clients: &[ResolvedClient]) -> Result<(), ConfigError> {
    let mut seen = HashSet::new();
    for c in clients {
        if !seen.insert(c.api_key.as_str()) {
            return Err(ConfigError::Invalid(format!(
                "client `{}` has the same API key as another client",
                c.id
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &str = r#"
        [server]
        listen = "127.0.0.1:8080"

        [[clients]]
        id = "app"
        api_key_env = "GW_KEY_APP"

        [[providers]]
        name = "openai"
        kind = "openai"
        base_url = "https://api.openai.com/v1"
        api_key_env = "OPENAI_API_KEY"
        models = ["gpt-*"]
    "#;

    fn env(var: &str) -> Option<String> {
        match var {
            "GW_KEY_APP" => Some("gw-secret".into()),
            "OPENAI_API_KEY" => Some("sk-upstream".into()),
            _ => None,
        }
    }

    fn parse_str(text: &str) -> Result<ResolvedConfig, ConfigError> {
        parse(text, "test.toml", &env)
    }

    fn invalid_message(text: &str) -> String {
        match parse_str(text) {
            Err(ConfigError::Invalid(msg)) => msg,
            other => panic!("expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn parses_valid_config_and_resolves_keys() {
        let cfg = parse_str(VALID).unwrap();
        assert_eq!(cfg.listen, "127.0.0.1:8080");
        assert_eq!(cfg.clients[0].api_key, "gw-secret");
        assert_eq!(cfg.providers[0].api_key.as_deref(), Some("sk-upstream"));
        assert_eq!(cfg.providers[0].timeout, Duration::from_secs(60));
    }

    #[test]
    fn missing_env_var_is_reported_by_name() {
        let text = VALID.replace("GW_KEY_APP", "GW_KEY_NOPE");
        match parse_str(&text) {
            Err(ConfigError::MissingEnv { var, used_by }) => {
                assert_eq!(var, "GW_KEY_NOPE");
                assert!(used_by.contains("app"));
            }
            other => panic!("expected MissingEnv, got {other:?}"),
        }
    }

    #[test]
    fn keys_read_from_the_environment_are_trimmed() {
        // Regression: a trailing newline (Kubernetes secret, `.env` file) was
        // accepted at startup but then never matched or built a valid header.
        let padded = |var: &str| env(var).map(|v| format!(" {v}\n"));
        let text = format!(
            "{VALID}\n[usage]\nsqlite_path = \"u.db\"\n[admin]\napi_key_env = \"GW_KEY_ADMIN\"\n"
        );
        let padded_env = |var: &str| match var {
            "GW_KEY_ADMIN" => Some("admin-secret\r\n".to_owned()),
            other => padded(other),
        };
        let cfg = parse(&text, "test.toml", &padded_env).unwrap();
        assert_eq!(cfg.clients[0].api_key, "gw-secret");
        assert_eq!(cfg.providers[0].api_key.as_deref(), Some("sk-upstream"));
        assert_eq!(cfg.admin_api_key.as_deref(), Some("admin-secret"));
    }

    #[test]
    fn whitespace_only_env_var_is_still_missing() {
        let blank = |_: &str| Some(" \n".to_owned());
        assert!(matches!(
            parse(VALID, "test.toml", &blank),
            Err(ConfigError::MissingEnv { .. })
        ));
    }

    #[test]
    fn rejects_unknown_fields_and_sections() {
        let with_unknown_section = format!("{VALID}\n[bogus]\nrules = []\n");
        assert!(matches!(
            parse_str(&with_unknown_section),
            Err(ConfigError::Parse { .. })
        ));
        let with_unknown_field = format!("{VALID}\n[cache]\nbogus = 1\n");
        assert!(matches!(
            parse_str(&with_unknown_field),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn rejects_unsupported_provider_kind() {
        let text = VALID.replace("kind = \"openai\"", "kind = \"gemini\"");
        assert!(matches!(parse_str(&text), Err(ConfigError::Parse { .. })));
    }

    #[test]
    fn rejects_bad_listen_address() {
        let msg = invalid_message(&VALID.replace("127.0.0.1:8080", "nonsense"));
        assert!(msg.contains("server.listen"));
    }

    #[test]
    fn rejects_bad_base_url_and_empty_models() {
        let msg = invalid_message(&VALID.replace("https://api.openai.com/v1", "not a url"));
        assert!(msg.contains("base_url"));
        let msg = invalid_message(&VALID.replace("[\"gpt-*\"]", "[]"));
        assert!(msg.contains("models"));
    }

    #[test]
    fn rejects_duplicate_client_ids() {
        let text =
            format!("{VALID}\n[[clients]]\nid = \"app\"\napi_key_env = \"OPENAI_API_KEY\"\n");
        assert!(invalid_message(&text).contains("duplicate client id"));
    }

    #[test]
    fn rejects_clients_sharing_a_key() {
        let text = format!("{VALID}\n[[clients]]\nid = \"other\"\napi_key_env = \"GW_KEY_APP\"\n");
        assert!(invalid_message(&text).contains("same API key"));
    }

    const METERED: &str = r#"
        [usage]
        sqlite_path = "gateway.db"

        [admin]
        api_key_env = "GW_ADMIN_KEY"

        [pricing]
        "openai/gpt-4o-mini" = { input = 0.15, output = 0.60 }
        "ollama/*" = { input = 0.0, output = 0.0 }
    "#;

    fn env_with_admin(var: &str) -> Option<String> {
        match var {
            "GW_ADMIN_KEY" => Some("admin-secret".into()),
            other => env(other),
        }
    }

    #[test]
    fn usage_write_buffer_and_retention_settings() {
        let defaults = parse(&format!("{VALID}{METERED}"), "t", &env_with_admin).unwrap();
        assert_eq!(defaults.usage_write_buffer, 10_000);
        assert_eq!(defaults.usage_retention, None);

        let tuned = METERED.replace(
            "sqlite_path = \"gateway.db\"",
            "sqlite_path = \"gateway.db\"\nwrite_buffer = 0\nretention_days = 90",
        );
        let cfg = parse(&format!("{VALID}{tuned}"), "t", &env_with_admin).unwrap();
        assert_eq!(cfg.usage_write_buffer, 0);
        assert_eq!(
            cfg.usage_retention,
            Some(Duration::from_secs(90 * 24 * 60 * 60))
        );

        for bad in [
            "retention_days = 0",
            "retention_days = 99999",
            "write_buffer = 5000000",
        ] {
            let text = METERED.replace(
                "sqlite_path = \"gateway.db\"",
                &format!("sqlite_path = \"gateway.db\"\n{bad}"),
            );
            assert!(
                matches!(
                    parse(&format!("{VALID}{text}"), "t", &env_with_admin),
                    Err(ConfigError::Invalid(_))
                ),
                "{bad}"
            );
        }
    }

    #[test]
    fn parses_usage_admin_and_pricing() {
        let cfg = parse(&format!("{VALID}{METERED}"), "t", &env_with_admin).unwrap();
        assert_eq!(cfg.usage_sqlite_path.as_deref(), Some("gateway.db"));
        assert_eq!(cfg.admin_api_key.as_deref(), Some("admin-secret"));
        assert_eq!(cfg.pricing.len(), 2);
        assert!(cfg.pricing.iter().any(|p| p.pattern == "openai/gpt-4o-mini"
            && p.input_per_million == 0.15
            && p.output_per_million == 0.60));
    }

    #[test]
    fn metering_is_optional() {
        let cfg = parse_str(VALID).unwrap();
        assert!(cfg.usage_sqlite_path.is_none());
        assert!(cfg.admin_api_key.is_none());
        assert!(cfg.pricing.is_empty());
    }

    #[test]
    fn admin_requires_usage() {
        let text = format!("{VALID}\n[admin]\napi_key_env = \"GW_ADMIN_KEY\"\n");
        match parse(&text, "t", &env_with_admin) {
            Err(ConfigError::Invalid(msg)) => assert!(msg.contains("[usage]"), "{msg}"),
            other => panic!("expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn admin_key_must_differ_from_client_keys() {
        let text = format!("{VALID}{}", METERED.replace("GW_ADMIN_KEY", "GW_KEY_APP"));
        match parse(&text, "t", &env_with_admin) {
            Err(ConfigError::Invalid(msg)) => assert!(msg.contains("differ"), "{msg}"),
            other => panic!("expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn rejects_bad_pricing() {
        for bad in [
            "\"gpt-4o\" = { input = 1.0, output = 1.0 }",
            "\"openai/gpt-4o\" = { input = -1.0, output = 1.0 }",
        ] {
            let text = format!("{VALID}\n[pricing]\n{bad}\n");
            assert!(
                matches!(parse_str(&text), Err(ConfigError::Invalid(_))),
                "{bad}"
            );
        }
    }

    #[test]
    fn cache_defaults_and_overrides() {
        let defaults = parse_str(&format!("{VALID}\n[cache]\n")).unwrap();
        assert_eq!(
            defaults.cache,
            Some(ResolvedCache {
                capacity: ResolvedCapacity::Entries(10_000),
                ttl: Duration::from_secs(3600),
                only_deterministic: true,
            })
        );
        let custom = parse_str(&format!(
            "{VALID}\n[cache]\nmax_entries = 5\nttl_secs = 9\nonly_deterministic = false\n"
        ))
        .unwrap();
        assert_eq!(
            custom.cache,
            Some(ResolvedCache {
                capacity: ResolvedCapacity::Entries(5),
                ttl: Duration::from_secs(9),
                only_deterministic: false,
            })
        );
    }

    #[test]
    fn the_cache_can_be_bounded_by_bytes_but_not_both_ways() {
        let by_bytes = parse_str(&format!("{VALID}\n[cache]\nmax_bytes = 1048576\n")).unwrap();
        assert_eq!(
            by_bytes.cache.unwrap().capacity,
            ResolvedCapacity::Bytes(1_048_576)
        );

        let both = format!("{VALID}\n[cache]\nmax_entries = 10\nmax_bytes = 1000\n");
        match parse_str(&both) {
            Err(ConfigError::Invalid(msg)) => assert!(msg.contains("not both"), "{msg}"),
            other => panic!("expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn cache_is_off_when_absent_or_disabled() {
        assert!(parse_str(VALID).unwrap().cache.is_none());
        let disabled = parse_str(&format!("{VALID}\n[cache]\nenabled = false\n")).unwrap();
        assert!(disabled.cache.is_none());
    }

    #[test]
    fn rejects_zero_cache_limits() {
        for bad in ["max_entries = 0", "max_bytes = 0", "ttl_secs = 0"] {
            let text = format!("{VALID}\n[cache]\n{bad}\n");
            assert!(
                matches!(parse_str(&text), Err(ConfigError::Invalid(_))),
                "{bad}"
            );
        }
    }

    #[test]
    fn rejects_a_cache_ttl_above_the_maximum() {
        // Regression: 99999999999999 reached moka and panicked at startup.
        let max = gateway_policies::MAX_TTL.as_secs();
        for ttl in [max + 1, 99_999_999_999_999, i64::MAX as u64] {
            let text = format!("{VALID}\n[cache]\nttl_secs = {ttl}\n");
            let msg = invalid_message(&text);
            assert!(msg.contains("cache.ttl_secs"), "{msg}");
        }
        let at_max = format!("{VALID}\n[cache]\nttl_secs = {max}\n");
        assert!(parse_str(&at_max).is_ok());
    }

    #[test]
    fn parses_client_rate_limits() {
        let text = VALID.replace(
            "api_key_env = \"GW_KEY_APP\"",
            "api_key_env = \"GW_KEY_APP\"\nrate_limit = { requests_per_minute = 60, burst = 10 }",
        );
        let cfg = parse_str(&text).unwrap();
        assert_eq!(
            cfg.clients[0].rate_limit,
            Some(RateLimitConfig {
                requests_per_minute: 60,
                burst: 10
            })
        );
        assert_eq!(parse_str(VALID).unwrap().clients[0].rate_limit, None);
    }

    #[test]
    fn rejects_zero_or_unknown_rate_limit_fields() {
        for bad in [
            "{ requests_per_minute = 0, burst = 10 }",
            "{ requests_per_minute = 60, burst = 0 }",
            "{ requests_per_minute = 60, burst = 10, extra = 1 }",
        ] {
            let text = VALID.replace(
                "api_key_env = \"GW_KEY_APP\"",
                &format!("api_key_env = \"GW_KEY_APP\"\nrate_limit = {bad}"),
            );
            assert!(parse_str(&text).is_err(), "{bad}");
        }
    }

    #[test]
    fn redaction_defaults_to_all_builtin_patterns() {
        let cfg = parse_str(&format!("{VALID}\n[redaction]\n")).unwrap();
        let redaction = cfg.redaction.expect("enabled by default");
        assert_eq!(
            redaction.patterns,
            ["email", "phone_in", "phone_intl", "credit_card", "pan_in"]
        );
        assert!(redaction.custom.is_empty());
    }

    #[test]
    fn parses_redaction_patterns_and_custom_entries() {
        let text = format!(
            "{VALID}\n[redaction]\npatterns = [\"email\"]\n\
             custom = [{{ name = \"EMPLOYEE_ID\", regex = \"EMP-\\\\d{{6}}\" }}]\n"
        );
        let redaction = parse_str(&text).unwrap().redaction.unwrap();
        assert_eq!(redaction.patterns, ["email"]);
        assert_eq!(
            redaction.custom,
            [ResolvedCustomPattern {
                name: "EMPLOYEE_ID".into(),
                regex: "EMP-\\d{6}".into()
            }]
        );
    }

    #[test]
    fn redaction_is_off_when_absent_or_disabled() {
        assert!(parse_str(VALID).unwrap().redaction.is_none());
        let disabled = parse_str(&format!("{VALID}\n[redaction]\nenabled = false\n")).unwrap();
        assert!(disabled.redaction.is_none());
    }

    #[test]
    fn rejects_unknown_redaction_fields() {
        let text = format!("{VALID}\n[redaction]\nbogus = 1\n");
        assert!(matches!(parse_str(&text), Err(ConfigError::Parse { .. })));
    }

    const THREE_PROVIDERS: &str = r#"
        [[providers]]
        name = "anthropic"
        kind = "anthropic"
        base_url = "https://api.anthropic.com"
        api_key_env = "ANTHROPIC_API_KEY"
        models = ["claude-*"]

        [[providers]]
        name = "ollama"
        kind = "ollama"
        base_url = "http://localhost:11434"
        models = ["llama*"]
    "#;

    fn env_all(var: &str) -> Option<String> {
        match var {
            "ANTHROPIC_API_KEY" => Some("sk-ant".into()),
            other => env(other),
        }
    }

    #[test]
    fn parses_anthropic_and_ollama_providers() {
        let cfg = parse(&format!("{VALID}{THREE_PROVIDERS}"), "t", &env_all).unwrap();
        assert_eq!(cfg.providers.len(), 3);
        assert_eq!(cfg.providers[1].kind, ProviderKind::Anthropic);
        assert_eq!(cfg.providers[1].api_key.as_deref(), Some("sk-ant"));
        // Ollama needs no key.
        assert_eq!(cfg.providers[2].kind, ProviderKind::Ollama);
        assert_eq!(cfg.providers[2].api_key, None);
        assert!(cfg.routing_rules.is_empty());
    }

    #[test]
    fn api_key_is_required_except_for_ollama() {
        let text = format!(
            "{VALID}{}",
            THREE_PROVIDERS.replace("api_key_env = \"ANTHROPIC_API_KEY\"\n", "")
        );
        match parse(&text, "t", &env_all) {
            Err(ConfigError::Invalid(msg)) => {
                assert!(
                    msg.contains("anthropic") && msg.contains("api_key_env"),
                    "{msg}"
                );
            }
            other => panic!("expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn an_ollama_key_is_optional_but_must_resolve_when_given() {
        let text = format!(
            "{VALID}{}",
            THREE_PROVIDERS.replace(
                "base_url = \"http://localhost:11434\"",
                "base_url = \"http://localhost:11434\"\napi_key_env = \"OLLAMA_KEY\""
            )
        );
        assert!(matches!(
            parse(&text, "t", &env_all),
            Err(ConfigError::MissingEnv { var, .. }) if var == "OLLAMA_KEY"
        ));
    }

    fn target(provider: &str, model: Option<&str>) -> RoutingTargetConfig {
        RoutingTargetConfig {
            provider: provider.into(),
            model: model.map(str::to_owned),
        }
    }

    #[test]
    fn routing_targets_may_name_a_model_for_that_provider() {
        let text = format!(
            "{VALID}{THREE_PROVIDERS}\n[routing]\nrules = [\n\
             {{ model = \"fast\", providers = [\"openai\", {{ provider = \"ollama\", model = \"llama3.1\" }}] }},\n]\n"
        );
        let cfg = parse(&text, "t", &env_all).unwrap();
        assert_eq!(
            cfg.routing_rules[0].targets,
            [target("openai", None), target("ollama", Some("llama3.1"))]
        );
    }

    #[test]
    fn the_same_provider_may_repeat_with_different_models() {
        let text = format!(
            "{VALID}\n[routing]\nrules = [{{ model = \"smart\", providers = [\
             {{ provider = \"openai\", model = \"gpt-4o\" }}, \
             {{ provider = \"openai\", model = \"gpt-4o-mini\" }}] }}]\n"
        );
        assert!(parse_str(&text).is_ok());
    }

    #[test]
    fn malformed_routing_targets_are_named_in_the_error() {
        for (target, expected) in [
            // A typo in a field name.
            ("{ provider = \"openai\", modle = \"x\" }", "modle"),
            // Missing model in the table form.
            ("{ provider = \"openai\" }", "model"),
            // Neither a string nor a table.
            ("5", "a provider name, or"),
        ] {
            let text = format!(
                "{VALID}\n[routing]\nrules = [{{ model = \"x\", providers = [{target}] }}]\n"
            );
            match parse_str(&text) {
                Err(ConfigError::Parse { source, .. }) => {
                    assert!(source.to_string().contains(expected), "{target}: {source}");
                }
                other => panic!("expected a parse error for {target}, got {other:?}"),
            }
        }
    }

    #[test]
    fn parses_routing_rules_in_order() {
        let text = format!(
            "{VALID}{THREE_PROVIDERS}\n[routing]\nrules = [\n\
             {{ model = \"claude-*\", providers = [\"anthropic\"] }},\n\
             {{ model = \"gpt-*\", providers = [\"openai\", \"ollama\"] }},\n]\n"
        );
        let cfg = parse(&text, "t", &env_all).unwrap();
        assert_eq!(
            cfg.routing_rules,
            [
                ResolvedRoutingRule {
                    model: "claude-*".into(),
                    targets: vec![target("anthropic", None)]
                },
                ResolvedRoutingRule {
                    model: "gpt-*".into(),
                    targets: vec![target("openai", None), target("ollama", None)]
                },
            ]
        );
    }

    #[test]
    fn rejects_bad_routing_rules() {
        for (rule, expected) in [
            (
                "{ model = \"gpt-*\", providers = [\"nope\"] }",
                "unknown provider `nope`",
            ),
            ("{ model = \"gpt-*\", providers = [] }", "must not be empty"),
            (
                "{ model = \" \", providers = [\"openai\"] }",
                "`model` must not be empty",
            ),
            (
                "{ model = \"x\", providers = [{ provider = \"openai\", model = \" \" }] }",
                "model for provider `openai` must not be empty",
            ),
            (
                "{ model = \"x\", providers = [{ provider = \"openai\", model = \"m\" }, { provider = \"openai\", model = \"m\" }] }",
                "twice with the same model",
            ),
            (
                "{ model = \"gpt-*\", providers = [\"openai\", \"openai\"] }",
                "twice",
            ),
        ] {
            let text = format!("{VALID}\n[routing]\nrules = [{rule}]\n");
            match parse_str(&text) {
                Err(ConfigError::Invalid(msg)) => assert!(msg.contains(expected), "{msg}"),
                other => panic!("expected Invalid for {rule}, got {other:?}"),
            }
        }
        let unknown_field = format!("{VALID}\n[routing]\nrules = []\nextra = 1\n");
        assert!(matches!(
            parse_str(&unknown_field),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn server_limits_have_defaults() {
        let cfg = parse_str(VALID).unwrap();
        assert_eq!(cfg.max_body_bytes, 4 * 1024 * 1024);
        assert_eq!(cfg.request_timeout, Duration::from_secs(120));
        assert_eq!(cfg.stream_idle_timeout, Duration::from_secs(60));
        assert_eq!(cfg.shutdown_timeout, Duration::from_secs(30));
        assert_eq!(cfg.log_format, LogFormat::Json);
    }

    #[test]
    fn server_limits_can_be_overridden() {
        let text = VALID.replace(
            "listen = \"127.0.0.1:8080\"",
            "listen = \"127.0.0.1:8080\"\nmax_body_bytes = 1024\nrequest_timeout_secs = 5\n\
             stream_idle_timeout_secs = 6\nshutdown_timeout_secs = 7\nlog_format = \"text\"",
        );
        let cfg = parse_str(&text).unwrap();
        assert_eq!(cfg.max_body_bytes, 1024);
        assert_eq!(cfg.request_timeout, Duration::from_secs(5));
        assert_eq!(cfg.stream_idle_timeout, Duration::from_secs(6));
        assert_eq!(cfg.shutdown_timeout, Duration::from_secs(7));
        assert_eq!(cfg.log_format, LogFormat::Text);
    }

    #[test]
    fn rejects_zero_limits_and_unknown_log_formats() {
        for bad in [
            "max_body_bytes = 0",
            "request_timeout_secs = 0",
            "stream_idle_timeout_secs = 0",
            "shutdown_timeout_secs = 0",
            "log_format = \"xml\"",
        ] {
            let text = VALID.replace(
                "listen = \"127.0.0.1:8080\"",
                &format!("listen = \"127.0.0.1:8080\"\n{bad}"),
            );
            assert!(parse_str(&text).is_err(), "{bad}");
        }
    }

    #[test]
    fn parses_and_validates_allowed_models() {
        let text = VALID.replace(
            "api_key_env = \"GW_KEY_APP\"",
            "api_key_env = \"GW_KEY_APP\"\nallowed_models = [\"gpt-*\", \"fast\"]",
        );
        let cfg = parse_str(&text).unwrap();
        assert_eq!(
            cfg.clients[0].allowed_models.as_deref(),
            Some(&["gpt-*".to_owned(), "fast".to_owned()][..])
        );
        assert_eq!(parse_str(VALID).unwrap().clients[0].allowed_models, None);

        for bad in ["[]", "[\"\"]", "[\"  \"]"] {
            let text = VALID.replace(
                "api_key_env = \"GW_KEY_APP\"",
                &format!("api_key_env = \"GW_KEY_APP\"\nallowed_models = {bad}"),
            );
            assert!(
                matches!(parse_str(&text), Err(ConfigError::Invalid(_))),
                "{bad}"
            );
        }
    }

    fn tracing_config(body: &str) -> Result<ResolvedConfig, ConfigError> {
        let env_tracing = |var: &str| match var {
            "GW_OTLP_HEADERS" => Some("api-key=s3cret, x-team = core".to_owned()),
            "GW_BAD_HEADERS" => Some("no-equals-sign".to_owned()),
            other => env(other),
        };
        parse(&format!("{VALID}\n[tracing]\n{body}"), "t", &env_tracing)
    }

    #[test]
    fn tracing_is_off_unless_enabled() {
        assert!(parse_str(VALID).unwrap().tracing.is_none());
        let off = tracing_config("enabled = false\notlp_endpoint = \"http://c:4318\"").unwrap();
        assert!(off.tracing.is_none());
    }

    #[test]
    fn tracing_defaults_and_endpoint_normalisation() {
        let t = tracing_config("otlp_endpoint = \"http://collector:4318/\"")
            .unwrap()
            .tracing
            .unwrap();
        assert_eq!(t.traces_url, "http://collector:4318/v1/traces");
        assert_eq!(t.service_name, "llm-gateway");
        assert_eq!(t.sample_ratio, 1.0);
        assert!(t.headers.is_empty());

        // A URL that already names the signal path is not doubled.
        let full = tracing_config("otlp_endpoint = \"https://h.example/otlp/v1/traces\"")
            .unwrap()
            .tracing
            .unwrap();
        assert_eq!(full.traces_url, "https://h.example/otlp/v1/traces");
    }

    #[test]
    fn tracing_reads_headers_from_the_environment() {
        let t = tracing_config(
            "otlp_endpoint = \"http://c:4318\"\nheaders_env = \"GW_OTLP_HEADERS\"\nservice_name = \"gw-prod\"\nsample_ratio = 0.25",
        )
        .unwrap()
        .tracing
        .unwrap();
        assert_eq!(
            t.headers,
            [
                ("api-key".to_owned(), "s3cret".to_owned()),
                ("x-team".to_owned(), "core".to_owned())
            ]
        );
        assert_eq!(t.service_name, "gw-prod");
        assert_eq!(t.sample_ratio, 0.25);
    }

    #[test]
    fn tracing_rejects_bad_settings_without_echoing_secrets() {
        for (body, needle) in [
            ("otlp_endpoint = \"collector:4318\"", "http:// or https://"),
            ("otlp_endpoint = \"ftp://c/\"", "http:// or https://"),
            ("otlp_endpoint = \"http://c:4318?x=1\"", "query"),
            (
                "otlp_endpoint = \"http://c:4318\"\nsample_ratio = 1.5",
                "sample_ratio",
            ),
            (
                "otlp_endpoint = \"http://c:4318\"\nsample_ratio = -0.1",
                "sample_ratio",
            ),
            (
                "otlp_endpoint = \"http://c:4318\"\nsample_ratio = nan",
                "sample_ratio",
            ),
            (
                "otlp_endpoint = \"http://c:4318\"\nservice_name = \"  \"",
                "service_name",
            ),
            (
                "otlp_endpoint = \"http://c:4318\"\nheaders_env = \"GW_BAD_HEADERS\"",
                "name=value",
            ),
        ] {
            match tracing_config(body) {
                Err(ConfigError::Invalid(msg)) => {
                    assert!(msg.contains(needle), "{body}: {msg}");
                    assert!(
                        !msg.contains("no-equals-sign"),
                        "echoed a header value: {msg}"
                    );
                }
                other => panic!("{body}: expected Invalid, got {other:?}"),
            }
        }
        // A missing variable and an unknown key are caught too.
        assert!(matches!(
            tracing_config("otlp_endpoint = \"http://c:4318\"\nheaders_env = \"NOPE\""),
            Err(ConfigError::MissingEnv { .. })
        ));
        assert!(matches!(
            tracing_config("otlp_endpoint = \"http://c:4318\"\nbogus = 1"),
            Err(ConfigError::Parse { .. })
        ));
        // The endpoint is required.
        assert!(matches!(
            tracing_config("enabled = true"),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn metrics_are_off_unless_enabled() {
        assert!(parse_str(VALID).unwrap().metrics.is_none());
        let off = parse_str(&format!("{VALID}\n[metrics]\nenabled = false\n")).unwrap();
        assert!(off.metrics.is_none());
    }

    #[test]
    fn metrics_can_be_open_or_protected_by_a_key() {
        let open = parse_str(&format!("{VALID}\n[metrics]\n")).unwrap();
        assert_eq!(open.metrics, Some(ResolvedMetrics { api_key: None }));

        let env_metrics = |var: &str| match var {
            "GW_METRICS_KEY" => Some("scrape-secret".to_owned()),
            other => env(other),
        };
        let text = format!("{VALID}\n[metrics]\napi_key_env = \"GW_METRICS_KEY\"\n");
        let keyed = parse(&text, "t", &env_metrics).unwrap();
        assert_eq!(
            keyed.metrics,
            Some(ResolvedMetrics {
                api_key: Some("scrape-secret".into())
            })
        );

        // A missing variable and a key shared with a client are both refused.
        assert!(matches!(
            parse_str(&text),
            Err(ConfigError::MissingEnv { var, .. }) if var == "GW_METRICS_KEY"
        ));
        let shared = format!("{VALID}\n[metrics]\napi_key_env = \"GW_KEY_APP\"\n");
        match parse_str(&shared) {
            Err(ConfigError::Invalid(msg)) => assert!(msg.contains("differ"), "{msg}"),
            other => panic!("expected Invalid, got {other:?}"),
        }
        let unknown = format!("{VALID}\n[metrics]\nbogus = 1\n");
        assert!(matches!(
            parse_str(&unknown),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn resilience_is_off_unless_the_section_exists() {
        assert!(parse_str(VALID).unwrap().resilience.is_none());
    }

    #[test]
    fn resilience_defaults_when_the_section_is_empty() {
        let cfg = parse_str(&format!("{VALID}\n[resilience]\n")).unwrap();
        assert_eq!(
            cfg.resilience,
            Some(ResolvedResilience {
                retries: 1,
                retry_backoff: Duration::from_millis(200),
                max_retry_wait: Duration::from_secs(5),
                breaker: Some(ResolvedBreaker {
                    failure_threshold: 5,
                    cooldown: Duration::from_secs(30),
                }),
            })
        );
    }

    #[test]
    fn resilience_can_be_tuned_and_the_breaker_switched_off() {
        let text = format!(
            "{VALID}\n[resilience]\nretries = 3\nretry_backoff_ms = 50\nmax_retry_wait_secs = 2\n\
             breaker_failure_threshold = 0\n"
        );
        let r = parse_str(&text).unwrap().resilience.unwrap();
        assert_eq!(r.retries, 3);
        assert_eq!(r.retry_backoff, Duration::from_millis(50));
        assert_eq!(r.max_retry_wait, Duration::from_secs(2));
        assert_eq!(r.breaker, None);
    }

    #[test]
    fn rejects_unusable_resilience_settings() {
        for (bad, expected) in [
            ("retries = 11", "at most 10"),
            ("retry_backoff_ms = 0", "retry_backoff_ms"),
            ("max_retry_wait_secs = 0", "max_retry_wait_secs"),
            ("breaker_cooldown_secs = 0", "breaker_cooldown_secs"),
        ] {
            let text = format!("{VALID}\n[resilience]\n{bad}\n");
            match parse_str(&text) {
                Err(ConfigError::Invalid(msg)) => assert!(msg.contains(expected), "{bad}: {msg}"),
                other => panic!("expected Invalid for {bad}, got {other:?}"),
            }
        }
        // With retries off, a zero backoff is meaningless but harmless.
        let ok = format!("{VALID}\n[resilience]\nretries = 0\nretry_backoff_ms = 0\n");
        assert!(parse_str(&ok).is_ok());
        let unknown = format!("{VALID}\n[resilience]\nbogus = 1\n");
        assert!(matches!(
            parse_str(&unknown),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn load_reports_unreadable_file() {
        let err = load(Path::new("/nonexistent/gateway.toml"), &env).unwrap_err();
        assert!(matches!(err, ConfigError::Read { .. }));
    }
}
