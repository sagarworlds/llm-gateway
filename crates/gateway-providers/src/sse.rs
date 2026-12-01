//! Incremental decoder for Server-Sent Events as sent by OpenAI-style APIs.

use std::str::Utf8Error;

/// Splits a byte stream into complete frames (one payload string each).
///
/// Implemented for SSE and newline-delimited JSON, so one streaming engine
/// serves every provider regardless of wire framing.
pub trait Framer: Send {
    /// Feeds bytes and returns the frames they completed.
    ///
    /// # Errors
    /// [`Utf8Error`] if a completed frame is not valid UTF-8.
    fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, Utf8Error>;

    /// Flushes a frame left incomplete by the end of the stream.
    ///
    /// # Errors
    /// [`Utf8Error`] if the trailing bytes are not valid UTF-8.
    fn finish(&mut self) -> Result<Vec<String>, Utf8Error>;
}

/// Reassembles SSE events from arbitrarily split byte chunks.
///
/// Only `data:` fields are kept; comments and other fields are ignored.
/// Lines are split on raw bytes so a multi-byte UTF-8 character straddling two
/// network chunks is never decoded half-way.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buf: Vec<u8>,
    data_lines: Vec<String>,
}

impl SseDecoder {
    /// Feeds bytes and returns the payload of every event completed by them.
    ///
    /// # Errors
    /// Returns [`Utf8Error`] if a completed line is not valid UTF-8.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, Utf8Error> {
        self.buf.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some(newline) = self.buf.iter().position(|b| *b == b'\n') {
            let raw: Vec<u8> = self.buf.drain(..=newline).collect();
            let line = std::str::from_utf8(&raw[..raw.len() - 1])?;
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() {
                // A blank line dispatches the event accumulated so far.
                if !self.data_lines.is_empty() {
                    events.push(self.data_lines.join("\n"));
                    self.data_lines.clear();
                }
            } else if let Some(value) = line.strip_prefix("data:") {
                self.data_lines
                    .push(value.strip_prefix(' ').unwrap_or(value).to_owned());
            }
        }
        Ok(events)
    }

    /// Flushes an event left incomplete by the end of the stream.
    ///
    /// # Errors
    /// Returns [`Utf8Error`] if the trailing partial line is not valid UTF-8.
    pub fn finish(&mut self) -> Result<Vec<String>, Utf8Error> {
        // Terminating the pending line and event reuses the normal path.
        self.push(b"\n\n")
    }
}

impl Framer for SseDecoder {
    fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, Utf8Error> {
        SseDecoder::push(self, bytes)
    }

    fn finish(&mut self) -> Result<Vec<String>, Utf8Error> {
        SseDecoder::finish(self)
    }
}

/// Splits newline-delimited JSON (one object per line), as Ollama streams.
/// Blank lines are skipped; a final line without a newline is still delivered.
#[derive(Debug, Default)]
pub struct NdjsonDecoder {
    buf: Vec<u8>,
}

impl Framer for NdjsonDecoder {
    fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, Utf8Error> {
        self.buf.extend_from_slice(bytes);
        let mut lines = Vec::new();
        while let Some(newline) = self.buf.iter().position(|b| *b == b'\n') {
            let raw: Vec<u8> = self.buf.drain(..=newline).collect();
            let line = std::str::from_utf8(&raw[..raw.len() - 1])?.trim();
            if !line.is_empty() {
                lines.push(line.to_owned());
            }
        }
        Ok(lines)
    }

    fn finish(&mut self) -> Result<Vec<String>, Utf8Error> {
        self.push(b"\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_events_split_across_chunks() {
        let mut d = SseDecoder::default();
        assert!(d.push(b"data: {\"a\"").unwrap().is_empty());
        let events = d.push(b":1}\n\ndata: [DONE]\n\n").unwrap();
        assert_eq!(events, vec!["{\"a\":1}", "[DONE]"]);
    }

    #[test]
    fn handles_crlf_comments_and_other_fields() {
        let mut d = SseDecoder::default();
        let events = d
            .push(b": keep-alive\r\nevent: message\r\ndata: one\r\n\r\n")
            .unwrap();
        assert_eq!(events, vec!["one"]);
    }

    #[test]
    fn joins_multiple_data_lines() {
        let mut d = SseDecoder::default();
        assert_eq!(d.push(b"data: a\ndata: b\n\n").unwrap(), vec!["a\nb"]);
    }

    #[test]
    fn keeps_multibyte_characters_split_across_chunks() {
        let bytes = "data: héllo\n\n".as_bytes();
        let split = bytes.iter().position(|b| *b == 0xC3).unwrap() + 1;
        let mut d = SseDecoder::default();
        assert!(d.push(&bytes[..split]).unwrap().is_empty());
        assert_eq!(d.push(&bytes[split..]).unwrap(), vec!["héllo"]);
    }

    #[test]
    fn finish_flushes_unterminated_event() {
        let mut d = SseDecoder::default();
        assert!(d.push(b"data: tail").unwrap().is_empty());
        assert_eq!(d.finish().unwrap(), vec!["tail"]);
    }

    #[test]
    fn ndjson_splits_lines_across_chunks_and_skips_blanks() {
        let mut d = NdjsonDecoder::default();
        assert!(d.push(b"{\"a\":").unwrap().is_empty());
        assert_eq!(
            d.push(b"1}\r\n\n{\"b\":2}\n{\"c\"").unwrap(),
            vec!["{\"a\":1}", "{\"b\":2}"]
        );
        assert_eq!(d.finish().unwrap(), vec!["{\"c\""]);
    }

    #[test]
    fn rejects_invalid_utf8() {
        let mut d = SseDecoder::default();
        assert!(d.push(b"data: \xFF\n").is_err());
    }
}
