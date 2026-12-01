//! Adapter for OpenAI (and OpenAI-compatible) chat completion APIs.

use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use gateway_core::glob::glob_match;
use gateway_core::{
    ChatChunk, ChatRequest, ChatResponse, ChatStream, LlmProvider, ProviderError, Role, Usage,
};
use serde::Deserialize;

use crate::http::{invalid_response, send_checked};
use crate::sse::SseDecoder;
use crate::stream::{chat_stream, FrameError, FrameParser, ParsedFrame};

/// Construction parameters for [`OpenAiProvider`].
pub struct OpenAiSettings {
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    /// Glob patterns of model names this provider serves.
    pub models: Vec<String>,
    /// Applies to a whole non-streaming call, and to receiving the response
    /// headers of a streaming call (streams may legitimately run longer).
    pub timeout: Duration,
}

/// OpenAI chat completions adapter.
pub struct OpenAiProvider {
    name: String,
    endpoint: String,
    api_key: String,
    models: Vec<String>,
    timeout: Duration,
    client: reqwest::Client,
}

impl OpenAiProvider {
    /// Creates the adapter; `client` is injected so connection pools are shared.
    pub fn new(settings: OpenAiSettings, client: reqwest::Client) -> Self {
        Self {
            endpoint: format!(
                "{}/chat/completions",
                settings.base_url.trim_end_matches('/')
            ),
            name: settings.name,
            api_key: settings.api_key,
            models: settings.models,
            timeout: settings.timeout,
            client,
        }
    }

    async fn send(
        &self,
        req: &ChatRequest,
        whole_call_timeout: bool,
    ) -> Result<reqwest::Response, ProviderError> {
        let request = self
            .client
            .post(&self.endpoint)
            .bearer_auth(&self.api_key)
            .json(req);
        send_checked(&self.name, request, self.timeout, whole_call_timeout).await
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn supports_model(&self, model: &str) -> bool {
        self.models.iter().any(|p| glob_match(p, model))
    }

    async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let resp = self.send(req, true).await?;
        let wire: WireResponse = resp
            .json()
            .await
            .map_err(|e| invalid_response(&self.name, e))?;
        wire.into_response(&self.name)
            .ok_or_else(|| invalid_response(&self.name, "no choices"))
    }

    async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError> {
        let resp = self.send(req, false).await?;
        Ok(chat_stream(
            self.name.clone(),
            resp.bytes_stream().boxed(),
            Box::<SseDecoder>::default(),
            Box::new(OpenAiFrames),
        ))
    }
}

/// OpenAI streams `data: {chunk}` events and ends with `data: [DONE]`.
struct OpenAiFrames;

impl FrameParser for OpenAiFrames {
    fn parse(&mut self, frame: &str) -> Result<ParsedFrame, FrameError> {
        if frame.trim() == "[DONE]" {
            return Ok(ParsedFrame {
                chunks: vec![],
                done: true,
            });
        }
        let chunk = parse_chunk(frame).map_err(|e| FrameError {
            message: format!("invalid upstream stream chunk: {e}"),
            retryable: false,
        })?;
        Ok(ParsedFrame {
            chunks: vec![chunk],
            done: false,
        })
    }
}

#[derive(Deserialize)]
struct WireResponse {
    #[serde(default)]
    id: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    choices: Vec<WireChoice>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct WireChoice {
    message: WireMessage,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct WireMessage {
    // `null` when the model answered with tool calls, which are not translated.
    content: Option<String>,
}

impl WireResponse {
    fn into_response(self, provider: &str) -> Option<ChatResponse> {
        let choice = self.choices.into_iter().next()?;
        Some(ChatResponse {
            id: self.id,
            model: self.model,
            provider: provider.to_owned(),
            content: choice.message.content.unwrap_or_default(),
            finish_reason: choice.finish_reason,
            usage: self.usage,
        })
    }
}

#[derive(Deserialize)]
struct WireChunk {
    #[serde(default)]
    id: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    choices: Vec<WireChunkChoice>,
    usage: Option<Usage>,
    /// Present when the upstream reports a failure in-band.
    error: Option<WireError>,
}

#[derive(Deserialize)]
struct WireError {
    message: Option<String>,
}

#[derive(Deserialize)]
struct WireChunkChoice {
    #[serde(default)]
    delta: WireDelta,
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
struct WireDelta {
    role: Option<String>,
    content: Option<String>,
}

/// Parses one `data:` payload of an OpenAI stream into a [`ChatChunk`].
///
/// The final usage chunk has an empty `choices` array, which maps to a chunk
/// with only `usage` set. An in-band `{"error": ...}` payload is an error,
/// not an empty chunk.
fn parse_chunk(data: &str) -> Result<ChatChunk, serde_json::Error> {
    use serde::de::Error;

    let wire: WireChunk = serde_json::from_str(data)?;
    if let Some(error) = wire.error {
        return Err(serde_json::Error::custom(format!(
            "upstream reported an error: {}",
            error.message.unwrap_or_else(|| "unknown error".to_owned())
        )));
    }
    let choice = wire.choices.into_iter().next();
    let (delta, finish_reason) = match choice {
        Some(c) => (c.delta, c.finish_reason),
        None => (WireDelta::default(), None),
    };
    Ok(ChatChunk {
        id: wire.id,
        model: wire.model,
        role: delta.role.as_deref().and_then(parse_role),
        content: delta.content,
        finish_reason,
        usage: wire.usage,
    })
}

fn parse_role(role: &str) -> Option<Role> {
    match role {
        "assistant" => Some(Role::Assistant),
        "user" => Some(Role::User),
        "system" => Some(Role::System),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_content_chunk() {
        let chunk = parse_chunk(
            r#"{"id":"c1","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        assert_eq!(chunk.content.as_deref(), Some("Hi"));
        assert_eq!(chunk.role, None);
        assert_eq!(chunk.finish_reason, None);
    }

    #[test]
    fn parses_role_and_finish_chunks() {
        let first = parse_chunk(
            r#"{"id":"c1","model":"m","choices":[{"delta":{"role":"assistant","content":""}}]}"#,
        )
        .unwrap();
        assert_eq!(first.role, Some(Role::Assistant));

        let last = parse_chunk(
            r#"{"id":"c1","model":"m","choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        assert_eq!(last.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn parses_usage_only_chunk() {
        let chunk = parse_chunk(
            r#"{"id":"c1","model":"m","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}"#,
        )
        .unwrap();
        assert_eq!(
            chunk.usage,
            Some(Usage {
                prompt_tokens: 3,
                completion_tokens: 4
            })
        );
        assert_eq!(chunk.content, None);
    }

    #[test]
    fn rejects_malformed_chunk() {
        assert!(parse_chunk("not json").is_err());
    }

    #[test]
    fn in_band_errors_are_errors_not_empty_chunks() {
        let err =
            parse_chunk(r#"{"error":{"message":"The server had an error","type":"server_error"}}"#)
                .unwrap_err();
        assert!(err.to_string().contains("The server had an error"), "{err}");
    }

    #[test]
    fn frame_parser_ends_on_done_marker() {
        let mut parser = OpenAiFrames;
        assert!(parser.parse("[DONE]").unwrap().done);
        let parsed = parser
            .parse(r#"{"id":"c","model":"m","choices":[{"delta":{"content":"x"}}]}"#)
            .unwrap();
        assert!(!parsed.done);
        assert_eq!(parsed.chunks.len(), 1);
        assert!(!parser.parse("{ nope").unwrap_err().retryable);
    }

    #[test]
    fn response_without_choices_is_none() {
        let wire: WireResponse = serde_json::from_str(r#"{"id":"x","choices":[]}"#).unwrap();
        assert!(wire.into_response("openai").is_none());
    }

    #[test]
    fn supports_model_uses_globs() {
        let provider = OpenAiProvider::new(
            OpenAiSettings {
                name: "openai".into(),
                base_url: "http://localhost/v1/".into(),
                api_key: "k".into(),
                models: vec!["gpt-*".into()],
                timeout: Duration::from_secs(1),
            },
            reqwest::Client::new(),
        );
        assert!(provider.supports_model("gpt-4o"));
        assert!(!provider.supports_model("claude-3"));
        assert_eq!(provider.endpoint, "http://localhost/v1/chat/completions");
    }
}
