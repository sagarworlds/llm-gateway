//! Canonical, provider-neutral request/response shapes.
//!
//! The OpenAI wire format is the external contract; adapters translate to and
//! from these types.

use std::pin::Pin;

use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::error::ProviderError;

/// Identity of an authenticated gateway client (from config).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClientId(pub String);

/// Author of a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

/// A single chat message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

/// A chat completion request in canonical form.
///
/// Serialises back to the OpenAI request shape, so adapters for
/// OpenAI-compatible upstreams can send it as-is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stream: bool,
    /// Unknown fields, passed through untouched (e.g. `stream_options`, `top_p`).
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Token accounting reported by a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// SHA-256 digest identifying a cacheable request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(pub [u8; 32]);

/// Per-request override of the cache policy (`X-Gateway-Cache: on|off`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CachePreference {
    /// Follow the configured policy.
    #[default]
    Default,
    /// Cache this request even if the policy would not (e.g. temperature > 0).
    On,
    /// Neither read from nor write to the cache.
    Off,
}

/// Whether a response came from the cache; reported as `X-Gateway-Cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheStatus {
    Hit,
    /// Served by a provider (including requests that are not cacheable).
    Miss,
}

/// One metered request, as written to the usage store.
#[derive(Debug, Clone, PartialEq)]
pub struct UsageRecord {
    pub client: ClientId,
    pub provider: String,
    pub model: String,
    pub usage: Usage,
    pub cost_usd: f64,
    pub cache_hit: bool,
    pub latency_ms: u64,
    pub at: chrono::DateTime<chrono::Utc>,
}

/// Filter for usage reports; `None` means unfiltered.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageQuery {
    pub client: Option<String>,
    /// Inclusive lower bound.
    pub from: Option<chrono::DateTime<chrono::Utc>>,
    /// Exclusive upper bound.
    pub to: Option<chrono::DateTime<chrono::Utc>>,
}

/// Aggregated usage for one client/provider/model combination.
#[derive(Debug, Clone, PartialEq)]
pub struct UsageTotals {
    pub client: String,
    pub provider: String,
    pub model: String,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: f64,
    pub cache_hits: u64,
}

/// A complete (non-streaming) chat response.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatResponse {
    pub id: String,
    pub model: String,
    /// Name of the provider that served the request.
    pub provider: String,
    pub content: String,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

/// One incremental piece of a streamed response.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatChunk {
    pub id: String,
    pub model: String,
    /// Set on the first chunk of a stream only.
    pub role: Option<Role>,
    pub content: Option<String>,
    pub finish_reason: Option<String>,
    /// Present on the final chunk when the upstream was asked to report usage.
    pub usage: Option<Usage>,
}

/// Stream of response chunks. Dropping it cancels the upstream request.
pub type ChatStream = Pin<Box<dyn Stream<Item = Result<ChatChunk, ProviderError>> + Send>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_keeps_unknown_fields_in_extra() {
        let json = r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],
            "top_p":0.5,"stream_options":{"include_usage":true}}"#;
        let req: ChatRequest = serde_json::from_str(json).unwrap();
        assert!(!req.stream);
        assert_eq!(req.extra["top_p"], 0.5);

        let back = serde_json::to_value(&req).unwrap();
        assert_eq!(back["stream_options"]["include_usage"], true);
        assert!(back.get("temperature").is_none());
    }
}
