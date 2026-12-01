//! Adapter for OpenAI (and OpenAI-compatible) chat completion APIs.

use std::collections::VecDeque;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use futures::StreamExt;
use gateway_core::glob::glob_match;
use gateway_core::{
    ChatChunk, ChatRequest, ChatResponse, ChatStream, LlmProvider, ProviderError, Role, Usage,
};
use serde::Deserialize;

use crate::http::{from_status, from_transport_error};
use crate::sse::SseDecoder;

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

    fn error(&self, status: Option<u16>, message: impl Into<String>) -> ProviderError {
        ProviderError {
            provider: self.name.clone(),
            status,
            message: message.into(),
            retryable: false,
        }
    }

    /// Sends the request and returns the response only if it is a success.
    async fn send(
        &self,
        req: &ChatRequest,
        whole_call_timeout: bool,
    ) -> Result<reqwest::Response, ProviderError> {
        let mut builder = self
            .client
            .post(&self.endpoint)
            .bearer_auth(&self.api_key)
            .json(req);
        if whole_call_timeout {
            builder = builder.timeout(self.timeout);
        }
        let resp = tokio::time::timeout(self.timeout, builder.send())
            .await
            .map_err(|_| ProviderError {
                provider: self.name.clone(),
                status: None,
                message: format!("timed out after {:?} waiting for upstream", self.timeout),
                retryable: true,
            })?
            .map_err(|e| from_transport_error(&self.name, &e))?;

        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        let body = resp
            .text()
            .await
            .unwrap_or_else(|e| format!("<unreadable body: {e}>"));
        Err(from_status(&self.name, status.as_u16(), &body))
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
            .map_err(|e| self.error(None, format!("invalid upstream response: {e}")))?;
        wire.into_response(&self.name)
            .ok_or_else(|| self.error(None, "upstream response contained no choices"))
    }

    async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError> {
        let resp = self.send(req, false).await?;
        let state = StreamState {
            provider: self.name.clone(),
            bytes: resp.bytes_stream().boxed(),
            decoder: SseDecoder::default(),
            pending: VecDeque::new(),
            finished: false,
        };
        Ok(Box::pin(futures::stream::unfold(state, next_item)))
    }
}

/// Mutable state of an in-flight upstream SSE stream.
struct StreamState {
    provider: String,
    bytes: BoxStream<'static, Result<Bytes, reqwest::Error>>,
    decoder: SseDecoder,
    /// Items decoded from the latest network chunk, not yet yielded.
    pending: VecDeque<Result<ChatChunk, ProviderError>>,
    /// Set after `[DONE]` or an error; nothing more is read from upstream.
    finished: bool,
}

impl StreamState {
    fn fail(&mut self, retryable: bool, message: String) {
        self.finished = true;
        self.pending.push_back(Err(ProviderError {
            provider: self.provider.clone(),
            status: None,
            message,
            retryable,
        }));
    }

    /// Converts decoded SSE payloads into chunks, stopping at `[DONE]`.
    fn accept_events(&mut self, events: Vec<String>) {
        for data in events {
            if data.trim() == "[DONE]" {
                self.finished = true;
                return;
            }
            match parse_chunk(&data) {
                Ok(chunk) => self.pending.push_back(Ok(chunk)),
                Err(e) => {
                    self.fail(false, format!("invalid upstream stream chunk: {e}"));
                    return;
                }
            }
        }
    }
}

async fn next_item(mut st: StreamState) -> Option<(Result<ChatChunk, ProviderError>, StreamState)> {
    loop {
        if let Some(item) = st.pending.pop_front() {
            return Some((item, st));
        }
        if st.finished {
            return None;
        }
        match st.bytes.next().await {
            Some(Ok(bytes)) => match st.decoder.push(&bytes) {
                Ok(events) => st.accept_events(events),
                Err(e) => st.fail(false, format!("upstream sent invalid UTF-8: {e}")),
            },
            Some(Err(e)) => {
                let message = format!("upstream stream interrupted: {e}");
                st.fail(true, message);
            }
            None => {
                // A clean OpenAI stream always ends with `[DONE]`; ending
                // without it means the response was truncated.
                match st.decoder.finish() {
                    Ok(events) => st.accept_events(events),
                    Err(e) => st.fail(false, format!("upstream sent invalid UTF-8: {e}")),
                }
                if !st.finished {
                    st.fail(true, "upstream stream ended before [DONE]".to_owned());
                }
            }
        }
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
    // `null` when the model answered with tool calls, which v1 does not translate.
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
/// with only `usage` set.
fn parse_chunk(data: &str) -> Result<ChatChunk, serde_json::Error> {
    let wire: WireChunk = serde_json::from_str(data)?;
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
