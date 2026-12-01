//! Domain types, traits and the request pipeline of the LLM gateway.
//!
//! This crate performs no I/O: it must not depend on `axum`, `reqwest`,
//! `sqlx` or similar. Concrete implementations live in sibling crates and are
//! wired together in `gateway-server`'s `main.rs`.

pub mod error;
pub mod pipeline;
pub mod traits;
pub mod types;

pub use error::{AuthError, GatewayError, ProviderError};
pub use pipeline::{Gateway, GatewayOutput, RequestContext};
pub use traits::{Authenticator, LlmProvider, RoutingPolicy};
pub use types::{ChatChunk, ChatRequest, ChatResponse, ChatStream, ClientId, Message, Role, Usage};
