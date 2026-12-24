//! PII redaction stage: mask the request, restore the response (whole or
//! streamed).

use std::collections::VecDeque;
use std::sync::Arc;

use futures::StreamExt;

use crate::error::ProviderError;
use crate::traits::Redactor;
use crate::types::{ChatChunk, ChatRequest, ChatResponse, ChatStream, RedactionMap};

/// Applies a [`Redactor`] around the provider call.
pub struct RedactionStage {
    redactor: Arc<dyn Redactor>,
}

impl RedactionStage {
    /// Creates the stage around a redactor.
    pub fn new(redactor: Arc<dyn Redactor>) -> Self {
        Self { redactor }
    }

    /// Returns a masked copy of `req` and the map needed to undo the masking.
    ///
    /// Every message is masked through one shared map (see [`Redactor`]).
    pub fn redact_request(&self, req: &ChatRequest) -> (ChatRequest, RedactionMap) {
        let mut map = RedactionMap::default();
        let mut masked = req.clone();
        // Reserve before masking anything: a literal `<EMAIL_1>` in a later
        // message must not collide with a placeholder issued for an earlier one.
        for message in &masked.messages {
            map.reserve(&message.content);
        }
        for message in &mut masked.messages {
            message.content = self.redactor.redact(&message.content, &mut map);
        }
        (masked, map)
    }

    /// Restores original values in a complete response.
    pub fn restore_response(&self, mut resp: ChatResponse, map: &RedactionMap) -> ChatResponse {
        resp.content = self.redactor.restore(&resp.content, map);
        resp
    }

    /// Restores original values in a stream, even when a placeholder is split
    /// across chunks. A stream with nothing redacted is returned untouched.
    pub fn restore_stream(&self, stream: ChatStream, map: Arc<RedactionMap>) -> ChatStream {
        if map.is_empty() {
            return stream;
        }
        let state = RestoreState {
            inner: stream,
            restorer: StreamRestorer::new(self.redactor.clone(), map),
            queue: VecDeque::new(),
            last_id: String::new(),
            last_model: String::new(),
            done: false,
        };
        Box::pin(futures::stream::unfold(state, next_restored).fuse())
    }
}

/// Restores placeholders in text that arrives in arbitrary pieces.
///
/// A placeholder such as `<EMAIL_1>` may be cut anywhere between chunks.
/// Trailing text that could still become one of the issued placeholders is
/// held back until the next chunk settles it. Only suffixes that are a proper
/// prefix of an issued placeholder are held, so unrelated `<` characters
/// (HTML, code) are not delayed.
pub struct StreamRestorer {
    redactor: Arc<dyn Redactor>,
    map: Arc<RedactionMap>,
    placeholders: Vec<String>,
    /// Held-back text: a proper prefix of some placeholder.
    pending: String,
}

impl StreamRestorer {
    /// Creates a restorer for one stream.
    pub fn new(redactor: Arc<dyn Redactor>, map: Arc<RedactionMap>) -> Self {
        let placeholders = map.placeholders().map(str::to_owned).collect();
        Self {
            redactor,
            map,
            placeholders,
            pending: String::new(),
        }
    }

    /// Feeds the next piece of text; returns what is safe to emit now.
    pub fn push(&mut self, text: &str) -> String {
        let mut buffer = std::mem::take(&mut self.pending);
        buffer.push_str(text);
        let held = self.held_back_len(&buffer);
        let split = buffer.len() - held;
        self.pending = buffer[split..].to_owned();
        self.redactor.restore(&buffer[..split], &self.map)
    }

    /// Ends the stream (or reaches a point where nothing more can complete a
    /// placeholder): releases held text as-is, since it never became one.
    pub fn finish(&mut self) -> String {
        let rest = std::mem::take(&mut self.pending);
        self.redactor.restore(&rest, &self.map)
    }

    /// Length of the suffix of `buffer` that must wait for more text.
    fn held_back_len(&self, buffer: &str) -> usize {
        // Placeholders contain exactly one `<`, so only the last `<` can
        // start an incomplete one.
        let Some(open) = buffer.rfind('<') else {
            return 0;
        };
        let suffix = &buffer[open..];
        if suffix.contains('>') {
            return 0;
        }
        let could_complete = self
            .placeholders
            .iter()
            .any(|p| p.len() > suffix.len() && p.starts_with(suffix));
        if could_complete {
            suffix.len()
        } else {
            0
        }
    }
}

struct RestoreState {
    inner: ChatStream,
    restorer: StreamRestorer,
    /// Output waiting to be yielded.
    queue: VecDeque<Result<ChatChunk, ProviderError>>,
    /// Identity of the stream, for chunks synthesized when flushing.
    last_id: String,
    last_model: String,
    done: bool,
}

impl RestoreState {
    fn accept(&mut self, mut chunk: ChatChunk) {
        self.last_id.clone_from(&chunk.id);
        self.last_model.clone_from(&chunk.model);

        let mut text = chunk
            .content
            .take()
            .map(|c| self.restorer.push(&c))
            .unwrap_or_default();
        if chunk.finish_reason.is_some() {
            // Nothing can follow the finish marker, so held text can only be
            // literal: release it in the same chunk, before the stream ends.
            text.push_str(&self.restorer.finish());
        }
        chunk.content = (!text.is_empty()).then_some(text);

        let carries_something = chunk.role.is_some()
            || chunk.content.is_some()
            || chunk.finish_reason.is_some()
            || chunk.usage.is_some();
        if carries_something {
            self.queue.push_back(Ok(chunk));
        }
    }

    /// Releases held text as a content-only chunk.
    fn flush(&mut self) {
        let rest = self.restorer.finish();
        if !rest.is_empty() {
            self.queue.push_back(Ok(ChatChunk {
                id: self.last_id.clone(),
                model: self.last_model.clone(),
                content: Some(rest),
                ..Default::default()
            }));
        }
    }
}

async fn next_restored(
    mut st: RestoreState,
) -> Option<(Result<ChatChunk, ProviderError>, RestoreState)> {
    loop {
        if let Some(item) = st.queue.pop_front() {
            return Some((item, st));
        }
        if st.done {
            return None;
        }
        match st.inner.next().await {
            Some(Ok(chunk)) => st.accept(chunk),
            Some(Err(err)) => {
                // Deliver what was received before reporting the failure.
                st.flush();
                st.queue.push_back(Err(err));
                st.done = true;
            }
            None => {
                st.flush();
                st.done = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Message, Role};

    /// Masks every occurrence of "secret@x.com" and "555-0100".
    struct FakeRedactor;
    impl Redactor for FakeRedactor {
        fn redact(&self, text: &str, map: &mut RedactionMap) -> String {
            let mut out = text.to_owned();
            for (label, value) in [("EMAIL", "secret@x.com"), ("PHONE", "555-0100")] {
                if out.contains(value) {
                    out = out.replace(value, &map.placeholder_for(label, value));
                }
            }
            out
        }
        fn restore(&self, text: &str, map: &RedactionMap) -> String {
            map.restore(text)
        }
    }

    fn stage() -> RedactionStage {
        RedactionStage::new(Arc::new(FakeRedactor))
    }

    fn request(contents: &[&str]) -> ChatRequest {
        ChatRequest {
            model: "m".into(),
            messages: contents
                .iter()
                .map(|c| Message {
                    role: Role::User,
                    content: (*c).into(),
                })
                .collect(),
            temperature: None,
            max_tokens: None,
            stream: false,
            extra: Default::default(),
        }
    }

    fn restorer() -> StreamRestorer {
        let (_, map) = stage().redact_request(&request(&["secret@x.com 555-0100"]));
        StreamRestorer::new(Arc::new(FakeRedactor), Arc::new(map))
    }

    fn feed(pieces: &[&str]) -> String {
        let mut r = restorer();
        let mut out: String = pieces.iter().map(|p| r.push(p)).collect();
        out.push_str(&r.finish());
        out
    }

    #[test]
    fn literal_placeholder_text_is_not_confused_with_issued_ones() {
        // The literal `<EMAIL_1>` sits in a LATER message than the secret, so
        // reserving must look at the whole request before masking anything.
        let (masked, map) = stage().redact_request(&request(&["secret@x.com", "keep <EMAIL_1>"]));
        assert_eq!(masked.messages[0].content, "<EMAIL_2>");
        assert_eq!(masked.messages[1].content, "keep <EMAIL_1>");
        assert_eq!(
            map.restore("<EMAIL_1> and <EMAIL_2>"),
            "<EMAIL_1> and secret@x.com"
        );
    }

    #[test]
    fn request_is_masked_with_one_map_across_messages() {
        let (masked, map) =
            stage().redact_request(&request(&["a secret@x.com", "again secret@x.com 555-0100"]));
        assert_eq!(masked.messages[0].content, "a <EMAIL_1>");
        assert_eq!(masked.messages[1].content, "again <EMAIL_1> <PHONE_1>");
        assert_eq!(map.len(), 2);
    }

    #[test]
    fn response_is_restored() {
        let (_, map) = stage().redact_request(&request(&["secret@x.com"]));
        let resp = ChatResponse {
            id: "1".into(),
            model: "m".into(),
            provider: "p".into(),
            content: "mail <EMAIL_1>".into(),
            finish_reason: None,
            usage: None,
        };
        assert_eq!(
            stage().restore_response(resp, &map).content,
            "mail secret@x.com"
        );
    }

    #[test]
    fn restores_a_placeholder_split_at_every_position() {
        let text = "write to <EMAIL_1> or call <PHONE_1>.";
        let expected = "write to secret@x.com or call 555-0100.";
        for cut in 0..=text.len() {
            let (a, b) = text.split_at(cut);
            assert_eq!(feed(&[a, b]), expected, "cut at {cut}");
        }
        // One character at a time is the worst case.
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
        assert_eq!(feed(&pieces), expected);
    }

    #[test]
    fn only_possible_placeholder_prefixes_are_held_back() {
        let mut r = restorer();
        assert_eq!(r.push("x <b>bold</b> y <"), "x <b>bold</b> y ");
        assert_eq!(r.push("EMAIL_"), "");
        assert_eq!(r.push("1> done"), "secret@x.com done");
        // `<EMAIL_2>` was never issued, so its prefix is not held at all.
        assert_eq!(r.push("<EMAIL_2"), "<EMAIL_2");
        assert_eq!(r.finish(), "");
    }

    #[test]
    fn held_text_that_never_completes_is_released_on_finish() {
        let mut r = restorer();
        assert_eq!(r.push("ends with <EMA"), "ends with ");
        assert_eq!(r.finish(), "<EMA");
    }

    fn chunk(content: Option<&str>, finish: Option<&str>) -> ChatChunk {
        ChatChunk {
            id: "s".into(),
            model: "m".into(),
            content: content.map(str::to_owned),
            finish_reason: finish.map(str::to_owned),
            ..Default::default()
        }
    }

    async fn run(
        items: Vec<Result<ChatChunk, ProviderError>>,
    ) -> Vec<Result<ChatChunk, ProviderError>> {
        let (_, map) = stage().redact_request(&request(&["secret@x.com"]));
        let stream: ChatStream = Box::pin(futures::stream::iter(items));
        stage()
            .restore_stream(stream, Arc::new(map))
            .collect()
            .await
    }

    fn text(out: &[Result<ChatChunk, ProviderError>]) -> String {
        out.iter()
            .filter_map(|r| r.as_ref().ok()?.content.clone())
            .collect()
    }

    #[tokio::test]
    async fn stream_is_restored_across_chunks() {
        let out = run(vec![
            Ok(chunk(Some("hi <EM"), None)),
            Ok(chunk(Some("AIL_1>!"), None)),
            Ok(chunk(None, Some("stop"))),
        ])
        .await;
        assert_eq!(text(&out), "hi secret@x.com!");
        assert_eq!(
            out.last()
                .unwrap()
                .as_ref()
                .unwrap()
                .finish_reason
                .as_deref(),
            Some("stop")
        );
    }

    #[tokio::test]
    async fn held_text_is_released_before_the_finish_marker() {
        let out = run(vec![
            Ok(chunk(Some("tail <EMA"), None)),
            Ok(chunk(None, Some("stop"))),
        ])
        .await;
        assert_eq!(text(&out), "tail <EMA");
        // The finish chunk is last and carries the released text.
        let last = out.last().unwrap().as_ref().unwrap();
        assert_eq!(last.finish_reason.as_deref(), Some("stop"));
        assert_eq!(last.content.as_deref(), Some("<EMA"));
    }

    #[tokio::test]
    async fn held_text_is_flushed_at_stream_end_and_before_errors() {
        let ended = run(vec![Ok(chunk(Some("tail <EMA"), None))]).await;
        assert_eq!(text(&ended), "tail <EMA");

        let failed = run(vec![
            Ok(chunk(Some("tail <EMA"), None)),
            Err(ProviderError {
                retry_after: None,
                provider: "p".into(),
                status: None,
                message: "cut".into(),
                retryable: true,
                detail: None,
            }),
        ])
        .await;
        assert_eq!(text(&failed), "tail <EMA");
        assert!(failed.last().unwrap().is_err());
    }

    #[tokio::test]
    async fn usage_and_role_chunks_pass_through() {
        use crate::types::Usage;
        let mut first = chunk(Some(""), None);
        first.role = Some(Role::Assistant);
        let mut usage = chunk(None, None);
        usage.usage = Some(Usage {
            prompt_tokens: 1,
            completion_tokens: 2,
        });
        let out = run(vec![Ok(first), Ok(usage)]).await;
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].as_ref().unwrap().role, Some(Role::Assistant));
        assert!(out[1].as_ref().unwrap().usage.is_some());
    }
}
