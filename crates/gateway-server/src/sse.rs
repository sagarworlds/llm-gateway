//! OpenAI-format wire encoding for responses and SSE chunks.

use std::convert::Infallible;
use std::time::Duration;

use axum::response::sse::Event;
use futures::{Stream, StreamExt};
use gateway_core::{ChatChunk, ChatResponse, ChatStream, Role, Usage};
use serde_json::{json, Map, Value};

use crate::api_error::error_body;

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

fn usage_json(usage: &Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
    })
}

/// Encodes a full response as an OpenAI `chat.completion` object.
pub fn response_to_json(resp: &ChatResponse, created: u64) -> Value {
    let mut body = json!({
        "id": resp.id,
        "object": "chat.completion",
        "created": created,
        "model": resp.model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": resp.content },
            "finish_reason": resp.finish_reason,
        }],
    });
    if let Some(usage) = &resp.usage {
        body["usage"] = usage_json(usage);
    }
    body
}

/// Encodes a chunk as an OpenAI `chat.completion.chunk` object.
///
/// A chunk carrying only usage has an empty `choices` array, as OpenAI sends
/// when `stream_options.include_usage` is set.
pub fn chunk_to_json(chunk: &ChatChunk, created: u64) -> Value {
    let has_choice =
        chunk.role.is_some() || chunk.content.is_some() || chunk.finish_reason.is_some();
    let choices = if has_choice || chunk.usage.is_none() {
        let mut delta = Map::new();
        if let Some(role) = chunk.role {
            delta.insert("role".into(), json!(role_name(role)));
        }
        if let Some(content) = &chunk.content {
            delta.insert("content".into(), json!(content));
        }
        json!([{ "index": 0, "delta": delta, "finish_reason": chunk.finish_reason }])
    } else {
        json!([])
    };

    let mut body = json!({
        "id": chunk.id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": chunk.model,
        "choices": choices,
    });
    if let Some(usage) = &chunk.usage {
        body["usage"] = usage_json(usage);
    }
    body
}

/// Turns a provider stream into SSE events: one per chunk, then `[DONE]`.
///
/// Errors after the first byte cannot change the HTTP status, so they are
/// sent as an error event and the stream is closed (no `[DONE]`, so clients
/// can tell the response was cut short). Provider errors are already logged by
/// the pipeline.
///
/// A stream that produces nothing for `options.idle_timeout` is treated as
/// stalled: it is dropped (which cancels the upstream request) and ends with
/// an error event, so a hung provider cannot hold a connection open forever.
pub fn to_sse_events(
    stream: ChatStream,
    options: SseOptions,
) -> impl Stream<Item = Result<Event, Infallible>> {
    // State is `None` once the terminating event has been emitted.
    futures::stream::unfold(Some(stream), move |state| {
        let options = options.clone();
        async move {
            let mut stream = state?;
            let (data, next) = match tokio::time::timeout(options.idle_timeout, stream.next()).await
            {
                Ok(Some(Ok(chunk))) => (
                    chunk_to_json(&chunk, options.created).to_string(),
                    Some(stream),
                ),
                Ok(Some(Err(err))) => {
                    let message = format!("Upstream stream failed: {}", err.message);
                    (error_body("upstream_error", &message).to_string(), None)
                }
                Ok(None) => ("[DONE]".to_owned(), None),
                Err(_) => {
                    tracing::warn!(
                        request_id = %options.request_id,
                        idle_timeout_secs = options.idle_timeout.as_secs_f64(),
                        "stream stalled; closing it"
                    );
                    let message = "Upstream stream stalled and was closed.";
                    (error_body("timeout_error", message).to_string(), None)
                }
            };
            Some((Ok(Event::default().data(data)), next))
        }
    })
}

/// Settings for [`to_sse_events`].
#[derive(Debug, Clone)]
pub struct SseOptions {
    /// `created` timestamp stamped on every chunk.
    pub created: u64,
    /// Longest silence tolerated between chunks.
    pub idle_timeout: Duration,
    /// For the log line written when a stream stalls.
    pub request_id: String,
}

#[cfg(test)]
mod tests {
    use gateway_core::ProviderError;

    use super::*;

    fn options() -> SseOptions {
        SseOptions {
            created: 1,
            idle_timeout: Duration::from_secs(5),
            request_id: "r".into(),
        }
    }

    fn usage() -> Usage {
        Usage {
            prompt_tokens: 3,
            completion_tokens: 4,
        }
    }

    #[test]
    fn response_json_matches_openai_shape() {
        let resp = ChatResponse {
            id: "id1".into(),
            model: "gpt-4o".into(),
            provider: "openai".into(),
            content: "Hello".into(),
            finish_reason: Some("stop".into()),
            usage: Some(usage()),
        };
        let v = response_to_json(&resp, 123);
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["content"], "Hello");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["total_tokens"], 7);
    }

    #[test]
    fn content_chunk_has_delta() {
        let chunk = ChatChunk {
            id: "c".into(),
            model: "m".into(),
            content: Some("Hi".into()),
            ..Default::default()
        };
        let v = chunk_to_json(&chunk, 1);
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["choices"][0]["delta"]["content"], "Hi");
        assert!(v["choices"][0]["finish_reason"].is_null());
        assert!(v.get("usage").is_none());
    }

    #[test]
    fn usage_only_chunk_has_empty_choices() {
        let chunk = ChatChunk {
            usage: Some(usage()),
            ..Default::default()
        };
        let v = chunk_to_json(&chunk, 1);
        assert_eq!(v["choices"].as_array().map(Vec::len), Some(0));
        assert_eq!(v["usage"]["completion_tokens"], 4);
    }

    #[tokio::test]
    async fn clean_stream_ends_with_done() {
        let items: Vec<Result<ChatChunk, ProviderError>> = vec![Ok(ChatChunk::default())];
        let stream: ChatStream = Box::pin(futures::stream::iter(items));
        let events: Vec<_> = to_sse_events(stream, options()).collect().await;
        assert_eq!(events.len(), 2);
    }

    #[tokio::test]
    async fn a_stalled_stream_ends_with_a_timeout_error_and_no_done() {
        // One chunk, then silence forever.
        let stream: ChatStream = Box::pin(
            futures::stream::iter(vec![Ok(ChatChunk::default())]).chain(futures::stream::pending()),
        );
        let options = SseOptions {
            idle_timeout: Duration::from_millis(50),
            ..options()
        };
        let events: Vec<_> = tokio::time::timeout(
            Duration::from_secs(5),
            to_sse_events(stream, options).collect::<Vec<_>>(),
        )
        .await
        .expect("the stall must end the stream");
        // The chunk, then the error event; no `[DONE]`.
        assert_eq!(events.len(), 2);
    }

    #[tokio::test]
    async fn failed_stream_ends_with_error_and_no_done() {
        let items: Vec<Result<ChatChunk, ProviderError>> = vec![
            Ok(ChatChunk::default()),
            Err(ProviderError {
                retry_after: None,
                provider: "p".into(),
                status: None,
                message: "cut".into(),
                retryable: true,
                detail: None,
            }),
            Ok(ChatChunk::default()),
        ];
        let stream: ChatStream = Box::pin(futures::stream::iter(items));
        let events: Vec<_> = to_sse_events(stream, options()).collect().await;
        // chunk + error event; nothing after the failure, no [DONE].
        assert_eq!(events.len(), 2);
    }
}
