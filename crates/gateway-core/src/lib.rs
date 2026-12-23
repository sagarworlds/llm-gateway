//! Domain types, traits and the request pipeline of the LLM gateway.
//!
//! This crate performs no I/O: it must not depend on `axum`, `reqwest`,
//! `sqlx` or similar. Concrete implementations live in sibling crates and are
//! wired together in `gateway-server`'s `main.rs`.

pub mod caching;
pub mod error;
pub mod fallback;
pub mod glob;
pub mod metering;
pub mod observe;
pub mod pipeline;
pub mod redaction;
pub mod resilience;
pub mod traits;
pub mod types;

pub use caching::{CacheLookup, ResponseCaching};
pub use error::{AuthError, GatewayError, ProviderError, RateLimited, UsageError};
pub use metering::{StreamCall, UsageMeter};
pub use observe::{AttemptOutcome, CacheResult, GatewayObserver};
pub use pipeline::{Gateway, GatewayOutput, GatewayReply, RequestContext};
pub use redaction::{RedactionStage, StreamRestorer};
pub use resilience::{ProviderHealth, RetryPolicy};
pub use traits::{
    Authenticator, CacheKeyStrategy, Candidate, LlmProvider, ModelPolicy, PricingTable,
    RateLimiter, Redactor, ResponseCache, RoutingPolicy, UsageReader, UsageSink,
};
pub use types::{
    CacheKey, CachePreference, CacheStatus, ChatChunk, ChatRequest, ChatResponse, ChatStream,
    ClientId, Message, RedactionMap, Role, Usage, UsageQuery, UsageRecord, UsageTotals,
};
