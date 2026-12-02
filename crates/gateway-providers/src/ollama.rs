//! Adapter for the Ollama chat API (`POST /api/chat`).
//!
//! Ollama takes sampling settings under `options` (`num_predict` is its
//! `max_tokens`), reports token counts as `prompt_eval_count`/`eval_count`,
//! and streams newline-delimited JSON rather than SSE.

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
use crate::sse::NdjsonDecoder;
use crate::stream::{chat_stream, FrameError, FrameParser, ParsedFrame};

/// Construction parameters for [`OllamaProvider`].
pub struct OllamaSettings {
    pub name: String,
    pub base_url: String,
    /// Ollama needs no key by default; set one only behind an authenticating proxy.
    pub api_key: Option<String>,
    /// Glob patterns of model names this provider serves.
    pub models: Vec<String>,
    /// Bounds a whole non-streaming call, or the wait for stream headers.
    pub timeout: Duration,
}

/// Ollama chat adapter.
pub struct OllamaProvider {
    name: String,
    endpoint: String,
    api_key: Option<String>,
    models: Vec<String>,
    timeout: Duration,
    client: reqwest::Client,
}

impl OllamaProvider {
    /// Creates the adapter; `client` is injected so connection pools are shared.
    pub fn new(settings: OllamaSettings, client: reqwest::Client) -> Self {
        Self {
            endpoint: format!("{}/api/chat", settings.base_url.trim_end_matches('/')),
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
        let mut request = self.client.post(&self.endpoint).json(&to_wire_request(req));
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        send_checked(&self.name, request, self.timeout, whole_call_timeout).await
    }
}

#[async_trait]
impl LlmProvider for OllamaProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn supports_model(&self, model: &str) -> bool {
        self.models.iter().any(|p| glob_match(p, model))
    }

    async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, ProviderError> {
        let resp = self.send(req, true).await?;
        let wire: WireChat = resp
            .json()
            .await
            .map_err(|e| invalid_response(&self.name, e))?;
        if let Some(error) = &wire.error {
            return Err(invalid_response(&self.name, error));
        }
        Ok(wire.into_response(&self.name))
    }

    async fn stream(&self, req: &ChatRequest) -> Result<ChatStream, ProviderError> {
        let resp = self.send(req, false).await?;
        Ok(chat_stream(
            self.name.clone(),
            resp.bytes_stream().boxed(),
            Box::<NdjsonDecoder>::default(),
            Box::new(OllamaFrames::default()),
        ))
    }
}

/// Translates a canonical request into Ollama's `/api/chat` body.
///
/// Options with no Ollama equivalent are dropped.
pub fn to_wire_request(req: &ChatRequest) -> Value {
    let messages: Vec<Value> = req
        .messages
        .iter()
        .map(|m| {
            let role = match m.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
            };
            json!({ "role": role, "content": m.content })
        })
        .collect();

    let mut options = serde_json::Map::new();
    if let Some(temperature) = req.temperature {
        options.insert("temperature".into(), f32_to_json(temperature));
    }
    if let Some(max_tokens) = req.max_tokens {
        options.insert("num_predict".into(), json!(max_tokens));
    }
    for key in ["top_p", "seed"] {
        if let Some(value) = req.extra.get(key) {
            options.insert(key.into(), value.clone());
        }
    }
    match req.extra.get("stop") {
        Some(Value::String(s)) => {
            options.insert("stop".into(), json!([s]));
        }
        Some(stop @ Value::Array(_)) => {
            options.insert("stop".into(), stop.clone());
        }
        _ => {}
    }

    let mut body = json!({ "model": req.model, "messages": messages, "stream": req.stream });
    if !options.is_empty() {
        body["options"] = Value::Object(options);
    }
    body
}

/// Maps Ollama's `done_reason` to an OpenAI `finish_reason`. Older Ollama
/// versions omit it for a normal end, which means "stop".
fn finish_reason(done_reason: Option<&str>) -> String {
    done_reason.unwrap_or("stop").to_owned()
}

fn usage(prompt: Option<u32>, completion: Option<u32>) -> Option<Usage> {
    if prompt.is_none() && completion.is_none() {
        return None;
    }
    Some(Usage {
        prompt_tokens: prompt.unwrap_or(0),
        completion_tokens: completion.unwrap_or(0),
    })
}

/// Ollama has no response ids, so derive a stable-looking one.
fn response_id(created_at: &str) -> String {
    format!("ollama-{created_at}")
}

#[derive(Deserialize)]
struct WireChat {
    #[serde(default)]
    model: String,
    #[serde(default)]
    created_at: String,
    message: Option<WireMessage>,
    done_reason: Option<String>,
    prompt_eval_count: Option<u32>,
    eval_count: Option<u32>,
    #[serde(default)]
    done: bool,
    /// Reported in-band, mid-stream or in a 200 body.
    error: Option<String>,
}

#[derive(Deserialize)]
struct WireMessage {
    #[serde(default)]
    content: String,
}

impl WireChat {
    fn into_response(self, provider: &str) -> ChatResponse {
        ChatResponse {
            id: response_id(&self.created_at),
            model: self.model,
            provider: provider.to_owned(),
            content: self.message.map(|m| m.content).unwrap_or_default(),
            finish_reason: Some(finish_reason(self.done_reason.as_deref())),
            usage: usage(self.prompt_eval_count, self.eval_count),
        }
    }
}

/// Parses Ollama's NDJSON stream: content lines, then a final `done: true`
/// line carrying the stop reason and token counts.
#[derive(Default)]
struct OllamaFrames {
    started: bool,
    /// Id taken from the first line. Ollama timestamps every line afresh, but
    /// OpenAI clients treat all chunks of one completion as sharing one id.
    id: Option<String>,
}

impl FrameParser for OllamaFrames {
    fn parse(&mut self, frame: &str) -> Result<ParsedFrame, FrameError> {
        let line: WireChat = serde_json::from_str(frame).map_err(|e| FrameError {
            message: format!("invalid upstream stream line: {e}"),
            retryable: false,
        })?;
        if let Some(error) = line.error {
            return Err(FrameError {
                message: format!("upstream error: {error}"),
                retryable: false,
            });
        }

        let id = self
            .id
            .get_or_insert_with(|| response_id(&line.created_at))
            .clone();
        let base = ChatChunk {
            id,
            model: line.model.clone(),
            ..Default::default()
        };
        let mut parsed = ParsedFrame::default();
        let content = line.message.map(|m| m.content).filter(|c| !c.is_empty());
        if content.is_some() || !self.started {
            // The first chunk announces the assistant role, as OpenAI does.
            parsed.chunks.push(ChatChunk {
                role: (!self.started).then_some(Role::Assistant),
                content: Some(content.unwrap_or_default()),
                ..base.clone()
            });
            self.started = true;
        }
        if line.done {
            parsed.chunks.push(ChatChunk {
                finish_reason: Some(finish_reason(line.done_reason.as_deref())),
                ..base.clone()
            });
            if let Some(usage) = usage(line.prompt_eval_count, line.eval_count) {
                parsed.chunks.push(ChatChunk {
                    usage: Some(usage),
                    ..base
                });
            }
            parsed.done = true;
        }
        Ok(parsed)
    }
}

#[cfg(test)]
mod tests {
    use gateway_core::Message;

    use super::*;

    fn request() -> ChatRequest {
        ChatRequest {
            model: "llama3.1".into(),
            messages: vec![
                Message {
                    role: Role::System,
                    content: "Be brief.".into(),
                },
                Message {
                    role: Role::User,
                    content: "Hi".into(),
                },
            ],
            temperature: None,
            max_tokens: None,
            stream: false,
            extra: Default::default(),
        }
    }

    #[test]
    fn keeps_roles_and_omits_options_when_unset() {
        let body = to_wire_request(&request());
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["content"], "Hi");
        assert_eq!(body["stream"], false);
        assert!(body.get("options").is_none());
    }

    #[test]
    fn sampling_settings_move_under_options() {
        let mut req = request();
        req.temperature = Some(0.2);
        req.max_tokens = Some(64);
        req.stream = true;
        req.extra.insert("top_p".into(), json!(0.9));
        req.extra.insert("seed".into(), json!(7));
        req.extra.insert("stop".into(), json!("END"));
        req.extra
            .insert("stream_options".into(), json!({ "include_usage": true }));
        let body = to_wire_request(&req);
        assert_eq!(body["options"]["temperature"], 0.2);
        assert_eq!(body["options"]["num_predict"], 64);
        assert_eq!(body["options"]["top_p"], 0.9);
        assert_eq!(body["options"]["seed"], 7);
        assert_eq!(body["options"]["stop"], json!(["END"]));
        assert_eq!(body["stream"], true);
        assert!(body.get("stream_options").is_none());
    }

    #[test]
    fn translates_a_complete_response() {
        let wire: WireChat = serde_json::from_str(
            r#"{"model":"llama3.1","created_at":"2026-01-01T00:00:00Z",
                "message":{"role":"assistant","content":"Hello"},
                "done_reason":"length","done":true,"prompt_eval_count":8,"eval_count":4}"#,
        )
        .unwrap();
        let resp = wire.into_response("ollama");
        assert_eq!(resp.content, "Hello");
        assert_eq!(resp.finish_reason.as_deref(), Some("length"));
        assert_eq!(resp.id, "ollama-2026-01-01T00:00:00Z");
        assert_eq!(
            resp.usage,
            Some(Usage {
                prompt_tokens: 8,
                completion_tokens: 4
            })
        );
    }

    #[test]
    fn missing_counts_mean_no_usage_and_missing_reason_means_stop() {
        let wire: WireChat =
            serde_json::from_str(r#"{"message":{"content":"x"},"done":true}"#).unwrap();
        let resp = wire.into_response("ollama");
        assert_eq!(resp.usage, None);
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn streams_content_then_finish_then_usage() {
        let mut p = OllamaFrames::default();
        let first = p
            .parse(r#"{"model":"m","created_at":"t","message":{"role":"assistant","content":"Hel"},"done":false}"#)
            .unwrap();
        assert_eq!(first.chunks.len(), 1);
        assert_eq!(first.chunks[0].role, Some(Role::Assistant));
        assert_eq!(first.chunks[0].content.as_deref(), Some("Hel"));

        let second = p
            .parse(r#"{"model":"m","created_at":"t","message":{"role":"assistant","content":"lo"},"done":false}"#)
            .unwrap();
        assert_eq!(second.chunks[0].role, None);

        let last = p
            .parse(r#"{"model":"m","created_at":"t","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":8,"eval_count":4}"#)
            .unwrap();
        assert!(last.done);
        assert_eq!(last.chunks.len(), 2, "no empty content chunk before finish");
        assert_eq!(last.chunks[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(
            last.chunks[1].usage,
            Some(Usage {
                prompt_tokens: 8,
                completion_tokens: 4
            })
        );
    }

    #[test]
    fn every_chunk_of_a_stream_shares_the_first_lines_id() {
        // Real Ollama stamps each line with a new `created_at`.
        let mut p = OllamaFrames::default();
        let mut ids = Vec::new();
        for line in [
            r#"{"model":"m","created_at":"t1","message":{"content":"a"},"done":false}"#,
            r#"{"model":"m","created_at":"t2","message":{"content":"b"},"done":false}"#,
            r#"{"model":"m","created_at":"t3","message":{"content":""},"done":true,"prompt_eval_count":1,"eval_count":1}"#,
        ] {
            ids.extend(p.parse(line).unwrap().chunks.into_iter().map(|c| c.id));
        }
        // Two content chunks, then finish and usage.
        assert_eq!(ids.len(), 4);
        assert!(ids.iter().all(|id| id == "ollama-t1"), "{ids:?}");
    }

    #[test]
    fn a_stream_with_only_a_done_line_still_announces_the_role() {
        let mut p = OllamaFrames::default();
        let parsed = p
            .parse(r#"{"model":"m","message":{"content":""},"done":true}"#)
            .unwrap();
        assert_eq!(parsed.chunks[0].role, Some(Role::Assistant));
        assert!(parsed.done);
    }

    #[test]
    fn in_band_errors_and_garbage_are_errors() {
        let mut p = OllamaFrames::default();
        let err = p
            .parse(r#"{"error":"model requires more memory"}"#)
            .unwrap_err();
        assert!(err.message.contains("more memory"));
        assert!(p.parse("{ nope").is_err());
    }

    #[test]
    fn endpoint_and_model_matching() {
        let provider = OllamaProvider::new(
            OllamaSettings {
                name: "ollama".into(),
                base_url: "http://localhost:11434/".into(),
                api_key: None,
                models: vec!["llama*".into(), "qwen*".into()],
                timeout: Duration::from_secs(1),
            },
            reqwest::Client::new(),
        );
        assert_eq!(provider.endpoint, "http://localhost:11434/api/chat");
        assert!(provider.supports_model("llama3.1"));
        assert!(provider.supports_model("qwen2"));
        assert!(!provider.supports_model("gpt-4o"));
    }
}
