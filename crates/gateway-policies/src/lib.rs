//! Policy-stage implementations (authentication, routing, pricing, usage
//! storage, and later rate limiting, redaction and caching).

pub mod auth;
pub mod cache;
pub mod cache_key;
pub mod model_access;
pub mod pricing;
pub mod rate_limit;
pub mod redact;
pub mod resilience;
pub mod routing;
pub mod usage_buffer;
pub mod usage_sqlite;

pub use auth::StaticKeyAuthenticator;
pub use cache::{CacheCapacity, MokaResponseCache, MAX_TTL};
pub use cache_key::Sha256KeyStrategy;
pub use model_access::ClientModelAllowlist;
pub use pricing::{ConfigPricingTable, PriceEntry};
pub use rate_limit::{ClientLimit, GovernorRateLimiter};
pub use redact::{CustomPattern, RedactorError, RegexRedactor, BUILTIN_PATTERNS};
pub use resilience::{ConsecutiveFailureBreaker, ExponentialBackoff};
pub use routing::{FirstMatchRouting, RoutingRule, RuleRouting};
pub use usage_buffer::{BufferedUsageSink, FlushBeforeRead};
pub use usage_sqlite::{spawn_retention_pruner, SqliteUsageStore};
