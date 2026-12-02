//! Adapter for the Anthropic Messages API.
//!
//! Differences from the OpenAI shape that this module translates:
//! the system prompt is a top-level field, `max_tokens` is mandatory, stop
//! sequences are `stop_sequences`, usage is `input_tokens`/`output_tokens`,
//! and streaming uses typed events rather than OpenAI-style chunks.
//! Tool calling is not translated (spec non-goal).

use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use gateway_core::glob::glob_match;
use gateway_core::{
    ChatChunk, ChatRequest, ChatResponse, ChatStream, LlmProvider, ProviderError, Role, Usage,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::http::{f32_to_json, invalid_response, send_checked};
use crate::sse::SseDecoder;
use crate::stream::{chat_stream, FrameError, FrameParser, ParsedFrame};

/// Value of the required `anthropic-version` header.
const API_VERSION: &str = "2023-06-01";

/// `max_tokens` is mandatory for Anthropic but optional for OpenAI clients,
/// so requests that omit it get this ceiling.
pub const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Construction parameters for [`AnthropicProvider`].
pub struct AnthropicSettings {
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    /// Glob patterns of model names this provider serves.
    pub models: Vec<String>,
    /// Bounds a whole non-streaming call, or the wait for stream headers.
    pub timeout: Duration,
}

/// Anthropic Messages API adapter.
pub struct AnthropicProvider {
    name: String,
    endpoint: String,
    api_key: String,
    models: Vec<String>,
    timeout: Duration,
    client: reqwest::Client,
}

impl AnthropicProvider {
    /// Creates the adapter; `client` is injected so connection pools are shared.
    pub fn new(settings: AnthropicSettings, client: reqwest::Client) -> Self {
        Self {
            endpoint: format!("{}/v1/messages", settings.base_url.trim_end_matches('/')),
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
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", API_VERSION)
            .json(&to_wire_request(req));
        send_checked(&self.name, request, self.timeout, whole_call_timeout).await
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn supports_model(&self, model: &str) -> bool {
        self.models.iter().any(|p| glob_match(p, model))
    }

    async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let resp = self.send(req, true).await?;
        let wire: WireMessage = resp
            .json()
            .await
            .map_err(|e| invalid_response(&self.name, e))?;
        Ok(wire.into_response(&self.name))
    }

    async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError> {
        let resp = self.send(req, false).await?;
        Ok(chat_stream(
            self.name.clone(),
            resp.bytes_stream().boxed(),
            Box::<SseDecoder>::default(),
            Box::new(AnthropicFrames::default()),
        ))
    }
}

/// Translates a canonical request into the Messages API body.
///
/// OpenAI-only options with no equivalent (e.g. `stream_options`, `user`,
/// `n`) are dropped rather than forwarded, because Anthropic rejects unknown
/// fields.
pub fn to_wire_request(req: &ChatRequest) -> Value {
    let system: Vec<&str> = req
        .messages
        .iter()
        .filter(|m| m.role == Role::System)
        .map(|m| m.content.as_str())
        .collect();
    let messages: Vec<Value> = req
        .messages
        .iter()
        .filter(|m| m.role != Role::System)
        .map(|m| {
            let role = if m.role == Role::Assistant {
                "assistant"
            } else {
                "user"
            };
            json!({ "role": role, "content": m.content })
        })
        .collect();

    let mut body = json!({
        "model": req.model,
        "max_tokens": req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        "messages": messages,
        "stream": req.stream,
    });
    if !system.is_empty() {
        body["system"] = json!(system.join("\n\n"));
    }
    if let Some(temperature) = req.temperature {
        body["temperature"] = f32_to_json(temperature);
    }
    if let Some(top_p) = req.extra.get("top_p") {
        body["top_p"] = top_p.clone();
    }
    if let Some(stop) = stop_sequences(req.extra.get("stop")) {
        body["stop_sequences"] = json!(stop);
    }
    body
}

/// OpenAI's `stop` is a string or an array of strings; Anthropic wants an array.
fn stop_sequences(stop: Option<&Value>) -> Option<Vec<String>> {
    match stop? {
        Value::String(s) => Some(vec![s.clone()]),
        Value::Array(items) => Some(
            items
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
        ),
        _ => None,
    }
}

/// Maps Anthropic's `stop_reason` to an OpenAI `finish_reason`.
fn finish_reason(stop_reason: &str) -> String {
    match stop_reason {
        "end_turn" | "stop_sequence" => "stop",
        "max_tokens" => "length",
        "tool_use" => "tool_calls",
        other => other,
    }
    .to_owned()
}

#[derive(Deserialize)]
struct WireMessage {
    #[serde(default)]
    id: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    content: Vec<WireBlock>,
    stop_reason: Option<String>,
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct WireBlock {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
}

#[derive(Deserialize, Default, Clone, Copy)]
struct WireUsage {
    #[serde(default)]
    input_tokens: u32,
    #[serde(default)]
    output_tokens: u32,
}

impl WireMessage {
    fn into_response(self, provider: &str) -> ChatResponse {
        // Only text blocks are translated; tool-use blocks have no OpenAI
        // equivalent here.
        let content = self
            .content
            .iter()
            .filter(|b| b.kind == "text")
            .filter_map(|b| b.text.as_deref())
            .collect();
        ChatResponse {
            id: self.id,
            model: self.model,
            provider: provider.to_owned(),
            content,
            finish_reason: self.stop_reason.as_deref().map(finish_reason),
            usage: self.usage.map(|u| Usage {
                prompt_tokens: u.input_tokens,
                completion_tokens: u.output_tokens,
            }),
        }
    }
}

/// Parses Anthropic's typed streaming events into chunks.
///
/// `message_start` announces the id, model and input tokens; text arrives in
/// `content_block_delta`; `message_delta` carries the stop reason and the
/// final output-token count; `message_stop` ends the stream. Unknown event
/// types are ignored so new ones do not break streaming.
#[derive(Default)]
struct AnthropicFrames {
    id: String,
    model: String,
    input_tokens: u32,
}

impl AnthropicFrames {
    fn chunk(&self) -> ChatChunk {
        ChatChunk {
            id: self.id.clone(),
            model: self.model.clone(),
            ..Default::default()
        }
    }
}

impl FrameParser for AnthropicFrames {
    fn parse(&mut self, frame: &str) -> Result<ParsedFrame, FrameError> {
        let event: Value = serde_json::from_str(frame).map_err(|e| FrameError {
            message: format!("invalid upstream stream event: {e}"),
            retryable: false,
        })?;
        let mut parsed = ParsedFrame::default();
        match event["type"].as_str().unwrap_or_default() {
            "message_start" => {
                let message = &event["message"];
                self.id = message["id"].as_str().unwrap_or_default().to_owned();
                self.model = message["model"].as_str().unwrap_or_default().to_owned();
                self.input_tokens = message["usage"]["input_tokens"]
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .unwrap_or(0);
                parsed.chunks.push(ChatChunk {
                    role: Some(Role::Assistant),
                    content: Some(String::new()),
                    ..self.chunk()
                });
            }
            "content_block_delta" => {
                let delta = &event["delta"];
                if delta["type"] == "text_delta" {
                    if let Some(text) = delta["text"].as_str() {
                        parsed.chunks.push(ChatChunk {
                            content: Some(text.to_owned()),
                            ..self.chunk()
                        });
                    }
                }
            }
            "message_delta" => {
                if let Some(reason) = event["delta"]["stop_reason"].as_str() {
                    parsed.chunks.push(ChatChunk {
                        finish_reason: Some(finish_reason(reason)),
                        ..self.chunk()
                    });
                }
                if let Some(output) = event["usage"]["output_tokens"].as_u64() {
                    // A separate usage-only chunk mirrors OpenAI's final chunk.
                    parsed.chunks.push(ChatChunk {
                        usage: Some(Usage {
                            prompt_tokens: self.input_tokens,
                            completion_tokens: u32::try_from(output).unwrap_or(u32::MAX),
                        }),
                        ..self.chunk()
                    });
                }
            }
            "message_stop" => parsed.done = true,
            "error" => {
                let error = &event["error"];
                let kind = error["type"].as_str().unwrap_or("error");
                return Err(FrameError {
                    message: format!(
                        "upstream error `{kind}`: {}",
                        error["message"].as_str().unwrap_or("unknown")
                    ),
                    // Overload and rate limits are transient; the rest are not.
                    retryable: matches!(
                        kind,
                        "overloaded_error" | "api_error" | "rate_limit_error"
                    ),
                });
            }
            _ => {}
        }
        Ok(parsed)
    }
}

#[cfg(test)]
mod tests {
    use gateway_core::Message;

    use super::*;

    fn msg(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.into(),
        }
    }

    fn request(messages: Vec<Message>) -> ChatRequest {
        ChatRequest {
            model: "claude-3-5-haiku".into(),
            messages,
            temperature: None,
            max_tokens: None,
            stream: false,
            extra: Default::default(),
        }
    }

    #[test]
    fn system_messages_become_the_top_level_system_field() {
        let body = to_wire_request(&request(vec![
            msg(Role::System, "Be brief."),
            msg(Role::User, "Hi"),
            msg(Role::System, "Use English."),
            msg(Role::Assistant, "Hello"),
            msg(Role::User, "Bye"),
        ]));
        assert_eq!(body["system"], "Be brief.\n\nUse English.");
        let roles: Vec<_> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "assistant", "user"]);
    }

    #[test]
    fn no_system_field_without_system_messages() {
        let body = to_wire_request(&request(vec![msg(Role::User, "Hi")]));
        assert!(body.get("system").is_none());
    }

    #[test]
    fn max_tokens_defaults_because_anthropic_requires_it() {
        let mut req = request(vec![msg(Role::User, "Hi")]);
        assert_eq!(to_wire_request(&req)["max_tokens"], DEFAULT_MAX_TOKENS);
        req.max_tokens = Some(50);
        assert_eq!(to_wire_request(&req)["max_tokens"], 50);
    }

    #[test]
    fn translates_sampling_options_and_drops_openai_only_ones() {
        let mut req = request(vec![msg(Role::User, "Hi")]);
        req.temperature = Some(0.2);
        req.stream = true;
        for (k, v) in [
            ("top_p", json!(0.9)),
            ("stop", json!("END")),
            ("stream_options", json!({ "include_usage": true })),
            ("user", json!("u1")),
            ("n", json!(2)),
        ] {
            req.extra.insert(k.into(), v);
        }
        let body = to_wire_request(&req);
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(body["top_p"], 0.9);
        assert_eq!(body["stop_sequences"], json!(["END"]));
        assert_eq!(body["stream"], true);
        for dropped in ["stream_options", "user", "n", "stop"] {
            assert!(
                body.get(dropped).is_none(),
                "{dropped} must not be forwarded"
            );
        }
    }

    #[test]
    fn stop_arrays_are_kept() {
        assert_eq!(
            stop_sequences(Some(&json!(["a", "b"]))),
            Some(vec!["a".to_owned(), "b".to_owned()])
        );
        assert_eq!(stop_sequences(Some(&json!(7))), None);
        assert_eq!(stop_sequences(None), None);
    }

    #[test]
    fn maps_stop_reasons() {
        assert_eq!(finish_reason("end_turn"), "stop");
        assert_eq!(finish_reason("stop_sequence"), "stop");
        assert_eq!(finish_reason("max_tokens"), "length");
        assert_eq!(finish_reason("tool_use"), "tool_calls");
        assert_eq!(finish_reason("refusal"), "refusal");
    }

    #[test]
    fn translates_a_complete_response() {
        let wire: WireMessage = serde_json::from_str(
            r#"{"id":"msg_1","type":"message","role":"assistant","model":"claude-3-5-haiku",
                "content":[{"type":"text","text":"Hello "},{"type":"tool_use","id":"t"},
                           {"type":"text","text":"world"}],
                "stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5}}"#,
        )
        .unwrap();
        let resp = wire.into_response("anthropic");
        assert_eq!(resp.content, "Hello world");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert_eq!(
            resp.usage,
            Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 5
            })
        );
        assert_eq!(resp.provider, "anthropic");
    }

    fn feed(parser: &mut AnthropicFrames, json: &str) -> ParsedFrame {
        parser.parse(json).unwrap()
    }

    #[test]
    fn streams_text_then_finish_then_usage() {
        let mut p = AnthropicFrames::default();
        let start = feed(
            &mut p,
            r#"{"type":"message_start","message":{"id":"msg_1","model":"claude-x","usage":{"input_tokens":12,"output_tokens":1}}}"#,
        );
        assert_eq!(start.chunks[0].role, Some(Role::Assistant));
        assert_eq!(start.chunks[0].id, "msg_1");

        for ignored in [
            r#"{"type":"ping"}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"some_future_event"}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}"#,
        ] {
            let parsed = feed(&mut p, ignored);
            assert!(parsed.chunks.is_empty() && !parsed.done, "{ignored}");
        }

        let text = feed(
            &mut p,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}"#,
        );
        assert_eq!(text.chunks[0].content.as_deref(), Some("Hi"));
        assert_eq!(text.chunks[0].model, "claude-x");

        let end = feed(
            &mut p,
            r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":6}}"#,
        );
        assert_eq!(end.chunks[0].finish_reason.as_deref(), Some("length"));
        assert_eq!(
            end.chunks[1].usage,
            Some(Usage {
                prompt_tokens: 12,
                completion_tokens: 6
            })
        );
        assert!(feed(&mut p, r#"{"type":"message_stop"}"#).done);
    }

    #[test]
    fn in_band_errors_carry_their_retryability() {
        let mut p = AnthropicFrames::default();
        let overloaded = p
            .parse(r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#)
            .unwrap_err();
        assert!(overloaded.retryable);
        assert!(overloaded.message.contains("Overloaded"));
        let invalid = p
            .parse(r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}"#)
            .unwrap_err();
        assert!(!invalid.retryable);
        assert!(!p.parse("not json").unwrap_err().retryable);
    }

    #[test]
    fn endpoint_and_model_matching() {
        let provider = AnthropicProvider::new(
            AnthropicSettings {
                name: "anthropic".into(),
                base_url: "https://api.anthropic.com/".into(),
                api_key: "k".into(),
                models: vec!["claude-*".into()],
                timeout: Duration::from_secs(1),
            },
            reqwest::Client::new(),
        );
        assert_eq!(provider.endpoint, "https://api.anthropic.com/v1/messages");
        assert!(provider.supports_model("claude-3-5-haiku"));
        assert!(!provider.supports_model("gpt-4o"));
    }
}
