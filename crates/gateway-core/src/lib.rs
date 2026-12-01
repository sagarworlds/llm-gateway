//! Domain types, traits and the request pipeline of the LLM gateway.
//!
//! This crate performs no I/O: it must not depend on `axum`, `reqwest`,
//! `sqlx` or similar. Concrete implementations live in sibling crates and are
//! wired together in `gateway-server`'s `main.rs`.

pub mod error;
pub mod glob;
pub mod metering;
pub mod pipeline;
pub mod traits;
pub mod types;

pub use error::{AuthError, GatewayError, ProviderError, UsageError};
pub use metering::{StreamCall, UsageMeter};
pub use pipeline::{Gateway, GatewayOutput, RequestContext};
pub use traits::{Authenticator, LlmProvider, PricingTable, RoutingPolicy, UsageReader, UsageSink};
pub use types::{
    ChatChunk, ChatRequest, ChatResponse, ChatStream, ClientId, Message, Role, Usage, UsageQuery,
    UsageRecord, UsageTotals,
};
