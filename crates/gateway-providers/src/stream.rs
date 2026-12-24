//! Provider-independent engine that turns a framed HTTP body into a
//! [`ChatStream`]. Each provider supplies only a [`Framer`] (how bytes split
//! into frames) and a [`FrameParser`] (what a frame means).

use std::collections::VecDeque;

use bytes::Bytes;
use futures::stream::BoxStream;
use futures::StreamExt;
use gateway_core::{ChatChunk, ChatStream, ProviderError};

use crate::http;
use crate::sse::Framer;

/// What one upstream frame contributes to the output stream.
#[derive(Debug, Default)]
pub struct ParsedFrame {
    pub chunks: Vec<ChatChunk>,
    /// The upstream has said it is finished; nothing further is read.
    pub done: bool,
}

/// A frame that cannot be turned into chunks.
#[derive(Debug)]
pub struct FrameError {
    pub message: String,
    /// Whether another provider might do better (overload, rate limit).
    pub retryable: bool,
}

/// Interprets frames of one provider's streaming protocol. May keep state
/// across frames (ids, token counts announced early in the stream).
pub trait FrameParser: Send {
    /// Parses one frame.
    ///
    /// # Errors
    /// A [`FrameError`] for malformed frames or an error reported in-band.
    fn parse(&mut self, frame: &str) -> Result<ParsedFrame, FrameError>;
}

/// Builds the chunk stream for an HTTP response body.
///
/// The stream ends cleanly only when the parser reports `done`; a body that
/// ends earlier is a truncated response and yields a retryable error, so a
/// cut-off answer is never mistaken for a complete one. Dropping the stream
/// drops the body, cancelling the upstream request.
pub fn chat_stream(
    provider: String,
    bytes: BoxStream<'static, Result<Bytes, reqwest::Error>>,
    framer: Box<dyn Framer>,
    parser: Box<dyn FrameParser>,
) -> ChatStream {
    let state = StreamState {
        provider,
        bytes,
        framer,
        parser,
        pending: VecDeque::new(),
        finished: false,
    };
    Box::pin(futures::stream::unfold(state, next_item))
}

struct StreamState {
    provider: String,
    bytes: BoxStream<'static, Result<Bytes, reqwest::Error>>,
    framer: Box<dyn Framer>,
    parser: Box<dyn FrameParser>,
    /// Items decoded from the latest network chunk, not yet yielded.
    pending: VecDeque<Result<ChatChunk, ProviderError>>,
    /// Set after completion or an error; nothing more is read from upstream.
    finished: bool,
}

impl StreamState {
    fn fail(&mut self, retryable: bool, message: String) {
        self.fail_with_detail(retryable, message, None);
    }

    /// Like [`Self::fail`], with log-only detail that clients never see.
    fn fail_with_detail(&mut self, retryable: bool, message: String, detail: Option<String>) {
        self.finished = true;
        self.pending.push_back(Err(ProviderError {
            retry_after: None,
            provider: self.provider.clone(),
            status: None,
            message,
            retryable,
            detail,
        }));
    }

    fn accept_frames(&mut self, frames: Vec<String>) {
        for frame in frames {
            match self.parser.parse(&frame) {
                Ok(parsed) => {
                    self.pending.extend(parsed.chunks.into_iter().map(Ok));
                    if parsed.done {
                        self.finished = true;
                        return;
                    }
                }
                Err(e) => {
                    self.fail(e.retryable, e.message);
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
            Some(Ok(bytes)) => match st.framer.push(&bytes) {
                Ok(frames) => st.accept_frames(frames),
                Err(e) => st.fail(false, format!("upstream sent invalid UTF-8: {e}")),
            },
            Some(Err(e)) => {
                // The error text names the upstream URL; only the log gets it.
                let message = format!(
                    "upstream stream interrupted: {}",
                    http::transport_summary(&e)
                );
                st.fail_with_detail(true, message, Some(http::transport_detail(&e)));
            }
            None => {
                match st.framer.finish() {
                    Ok(frames) => st.accept_frames(frames),
                    Err(e) => st.fail(false, format!("upstream sent invalid UTF-8: {e}")),
                }
                if !st.finished {
                    st.fail(true, "upstream stream ended before it completed".to_owned());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sse::NdjsonDecoder;

    /// Treats each line as content; `END` finishes the stream; `BAD` fails.
    struct LineParser;
    impl FrameParser for LineParser {
        fn parse(&mut self, frame: &str) -> Result<ParsedFrame, FrameError> {
            match frame {
                "END" => Ok(ParsedFrame {
                    chunks: vec![],
                    done: true,
                }),
                "BAD" => Err(FrameError {
                    message: "bad frame".into(),
                    retryable: false,
                }),
                text => Ok(ParsedFrame {
                    chunks: vec![ChatChunk {
                        content: Some(text.to_owned()),
                        ..Default::default()
                    }],
                    done: false,
                }),
            }
        }
    }

    fn body(parts: &[&'static str]) -> BoxStream<'static, Result<Bytes, reqwest::Error>> {
        futures::stream::iter(
            parts
                .iter()
                .map(|p| Ok(Bytes::from_static(p.as_bytes())))
                .collect::<Vec<_>>(),
        )
        .boxed()
    }

    async fn run(parts: &[&'static str]) -> Vec<Result<ChatChunk, ProviderError>> {
        chat_stream(
            "p".into(),
            body(parts),
            Box::<NdjsonDecoder>::default(),
            Box::new(LineParser),
        )
        .collect()
        .await
    }

    #[tokio::test]
    async fn yields_chunks_until_the_parser_says_done() {
        let out = run(&["a\nb", "\nEND\nignored\n"]).await;
        let texts: Vec<_> = out
            .iter()
            .map(|r| r.as_ref().unwrap().content.clone().unwrap())
            .collect();
        assert_eq!(texts, ["a", "b"]);
    }

    #[tokio::test]
    async fn a_body_that_ends_early_is_a_retryable_error() {
        let out = run(&["a\n"]).await;
        assert!(out[0].is_ok());
        let err = out[1].as_ref().unwrap_err();
        assert!(err.retryable);
        assert!(err.message.contains("ended before it completed"));
    }

    #[tokio::test]
    async fn parser_errors_end_the_stream_with_their_retryability() {
        let out = run(&["a\nBAD\nb\nEND\n"]).await;
        assert_eq!(out.len(), 2);
        let err = out[1].as_ref().unwrap_err();
        assert!(!err.retryable);
        assert_eq!(err.message, "bad frame");
    }

    #[tokio::test]
    async fn an_unterminated_final_frame_is_still_parsed() {
        let out = run(&["a\nEND"]).await;
        assert_eq!(out.len(), 1);
        assert!(out[0].is_ok());
    }
}
