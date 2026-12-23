//! Canonical, provider-neutral request/response shapes.
//!
//! The OpenAI wire format is the external contract; adapters translate to and
//! from these types.

use std::collections::{HashMap, HashSet};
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
    /// Also accepts `developer`, the name newer OpenAI clients use for the
    /// system prompt; it is sent upstream as `system`.
    #[serde(alias = "developer")]
    System,
    User,
    Assistant,
}

/// A single chat message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    /// Plain text. Accepts either a string or an array of `text` parts, which
    /// is what many SDKs send even for text-only messages.
    #[serde(deserialize_with = "deserialize_content")]
    pub content: String,
}

/// Separator between the text parts of a multi-part `content` array.
const PART_SEPARATOR: &str = "\n";

/// Reads message `content` as a string, or joins an array of `text` parts.
///
/// Anything else (images, audio, files, `null` as sent next to tool calls) is
/// refused with a message saying what is supported, because translating it
/// silently would change what the model sees.
fn deserialize_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;

    match serde_json::Value::deserialize(deserializer)? {
        serde_json::Value::String(text) => Ok(text),
        serde_json::Value::Array(parts) => {
            let mut texts = Vec::with_capacity(parts.len());
            for part in &parts {
                match (part["type"].as_str(), part["text"].as_str()) {
                    (Some("text"), Some(text)) => texts.push(text),
                    (Some(other), _) if other != "text" => {
                        return Err(D::Error::custom(format!(
                            "unsupported content part type `{other}`: only text content is supported"
                        )));
                    }
                    _ => {
                        return Err(D::Error::custom(
                            "each content part must look like {\"type\": \"text\", \"text\": \"...\"}",
                        ));
                    }
                }
            }
            Ok(texts.join(PART_SEPARATOR))
        }
        _ => Err(D::Error::custom(
            "`content` must be a string or an array of text parts (tool calls are not supported)",
        )),
    }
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

/// Placeholder ↔ original-value table for ONE request.
///
/// Redaction registers every masked value here; restore reads it back. It is
/// built per request (never shared) so numbering restarts at 1 for each
/// request and one request can never restore another's values.
#[derive(Debug, Default, Clone)]
pub struct RedactionMap {
    /// `<EMAIL_1>` → the original text.
    originals: HashMap<String, String>,
    /// The original text → its placeholder, so equal values share one.
    placeholders: HashMap<String, String>,
    /// Next number to hand out, per label (`EMAIL`, `PHONE`, ...).
    counters: HashMap<String, u32>,
    /// Placeholder-shaped text the user wrote themselves. Never issued, so a
    /// literal `<EMAIL_1>` in the request cannot be mistaken for ours.
    reserved: HashSet<String>,
}

impl RedactionMap {
    /// Returns the placeholder for `original`, creating `<LABEL_n>` on first
    /// sight. The same value always yields the same placeholder within this
    /// map, whichever label found it, so the model sees consistent references.
    pub fn placeholder_for(&mut self, label: &str, original: &str) -> String {
        if let Some(existing) = self.placeholders.get(original) {
            return existing.clone();
        }
        let counter = self.counters.entry(label.to_owned()).or_insert(0);
        let placeholder = loop {
            *counter += 1;
            let candidate = format!("<{label}_{counter}>");
            // Skip numbers the user's own text already uses.
            if !self.reserved.contains(&candidate) {
                break candidate;
            }
        };
        self.originals
            .insert(placeholder.clone(), original.to_owned());
        self.placeholders
            .insert(original.to_owned(), placeholder.clone());
        placeholder
    }

    /// Marks every placeholder-shaped token (`<` + `A-Z0-9_` + `>`) in the
    /// user's own `text` as taken, so [`placeholder_for`](Self::placeholder_for)
    /// never issues it. Without this, restoring the response would rewrite the
    /// user's literal text into an unrelated redacted value.
    ///
    /// Call it for the whole request before redacting any part of it.
    pub fn reserve(&mut self, text: &str) {
        let mut rest = text;
        while let Some(open) = rest.find('<') {
            let tail = &rest[open + 1..];
            let body_len = tail
                .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                .unwrap_or(tail.len());
            if body_len > 0 && tail[body_len..].starts_with('>') {
                self.reserved.insert(format!("<{}>", &tail[..body_len]));
            }
            // Rescan right after this `<` so overlapping text like `<<A_1>`
            // is still seen.
            rest = tail;
        }
    }

    /// Whether nothing was redacted.
    pub fn is_empty(&self) -> bool {
        self.originals.is_empty()
    }

    /// Number of distinct values redacted.
    pub fn len(&self) -> usize {
        self.originals.len()
    }

    /// All placeholders issued so far.
    pub fn placeholders(&self) -> impl Iterator<Item = &str> {
        self.originals.keys().map(String::as_str)
    }

    /// Replaces every known placeholder in `text` with its original value.
    /// Text that merely looks like a placeholder, but was never issued, is
    /// left untouched.
    pub fn restore(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(open) = rest.find('<') {
            out.push_str(&rest[..open]);
            let tail = &rest[open..];
            let Some(close) = tail.find('>') else {
                // No closing bracket anywhere ahead: nothing more to restore.
                out.push_str(tail);
                return out;
            };
            match self.originals.get(&tail[..=close]) {
                Some(original) => {
                    out.push_str(original);
                    rest = &tail[close + 1..];
                }
                None => {
                    // Not ours; keep the `<` and rescan after it so that
                    // `<<EMAIL_1>` still restores the inner placeholder.
                    out.push('<');
                    rest = &tail[1..];
                }
            }
        }
        out.push_str(rest);
        out
    }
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

    fn message(json: &str) -> Result<Message, serde_json::Error> {
        serde_json::from_str(json)
    }

    #[test]
    fn developer_is_accepted_as_the_system_role() {
        let m = message(r#"{"role":"developer","content":"Be brief."}"#).unwrap();
        assert_eq!(m.role, Role::System);
        // Upstream sees the canonical name.
        assert_eq!(serde_json::to_value(&m).unwrap()["role"], "system");
    }

    #[test]
    fn content_may_be_a_string_or_text_parts() {
        let plain = message(r#"{"role":"user","content":"hello"}"#).unwrap();
        assert_eq!(plain.content, "hello");

        let parts = message(
            r#"{"role":"user","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]}"#,
        )
        .unwrap();
        assert_eq!(parts.content, "one\ntwo");
        // Always goes upstream as a plain string.
        assert_eq!(serde_json::to_value(&parts).unwrap()["content"], "one\ntwo");
        assert_eq!(
            message(r#"{"role":"user","content":[]}"#).unwrap().content,
            ""
        );
    }

    #[test]
    fn unsupported_content_is_refused_with_a_clear_message() {
        let image = message(
            r#"{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://x"}}]}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(
            image.contains("image_url") && image.contains("only text"),
            "{image}"
        );

        for (bad, needle) in [
            (
                r#"{"role":"assistant","content":null}"#,
                "string or an array",
            ),
            (r#"{"role":"user","content":5}"#, "string or an array"),
            (
                r#"{"role":"user","content":[{"type":"text"}]}"#,
                "each content part",
            ),
            (r#"{"role":"user","content":["bare"]}"#, "each content part"),
        ] {
            let err = message(bad).unwrap_err().to_string();
            assert!(err.contains(needle), "{bad}: {err}");
        }
    }

    #[test]
    fn placeholders_are_numbered_per_label_and_stable_per_value() {
        let mut map = RedactionMap::default();
        assert_eq!(map.placeholder_for("EMAIL", "a@x.com"), "<EMAIL_1>");
        assert_eq!(map.placeholder_for("EMAIL", "b@x.com"), "<EMAIL_2>");
        assert_eq!(map.placeholder_for("PHONE", "9876543210"), "<PHONE_1>");
        // Same value again, even under another label, keeps its placeholder.
        assert_eq!(map.placeholder_for("EMAIL", "a@x.com"), "<EMAIL_1>");
        assert_eq!(map.placeholder_for("OTHER", "a@x.com"), "<EMAIL_1>");
        assert_eq!(map.len(), 3);
    }

    #[test]
    fn issued_placeholders_skip_reserved_literal_text() {
        let mut map = RedactionMap::default();
        map.reserve("template <EMAIL_1> and <EMAIL_2>, <PHONE_9>, <b>, <EMAIL_x>");
        assert_eq!(map.placeholder_for("EMAIL", "a@x.com"), "<EMAIL_3>");
        assert_eq!(map.placeholder_for("PHONE", "9876543210"), "<PHONE_1>");
        // The user's own text is never rewritten.
        assert_eq!(
            map.restore("<EMAIL_1> <EMAIL_2> <EMAIL_3>"),
            "<EMAIL_1> <EMAIL_2> a@x.com"
        );
    }

    #[test]
    fn restore_replaces_only_issued_placeholders() {
        let mut map = RedactionMap::default();
        map.placeholder_for("EMAIL", "a@x.com");
        assert_eq!(
            map.restore("mail <EMAIL_1>, <EMAIL_2>, <b> and <EMAIL_1> <<EMAIL_1>"),
            "mail a@x.com, <EMAIL_2>, <b> and a@x.com <a@x.com"
        );
        assert_eq!(map.restore("no brackets"), "no brackets");
        assert_eq!(map.restore("dangling <EMAIL"), "dangling <EMAIL");
    }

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
