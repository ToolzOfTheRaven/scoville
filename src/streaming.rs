//! SSE streaming primitives shared by built-in streaming providers.

use crate::{Result, types::StreamEvent};
use bytes::Bytes;
use futures_core::Stream;
use futures_util::StreamExt;
use std::pin::Pin;

/// Boxed stream of unified stream events.
pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent>> + Send + 'static>>;

/// A single Server-Sent Event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    /// SSE `event:` field, if present.
    pub event: Option<String>,
    /// Joined `data:` lines.
    pub data: String,
}

/// Incremental decoder for SSE byte chunks.
///
/// Handles `\n` and `\r\n` line endings, multi-line `data:` fields, comments,
/// and arbitrary chunk boundaries.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buffer: String,
    event_name: Option<String>,
    data_lines: Vec<String>,
}

impl SseDecoder {
    /// Feed a chunk of UTF-8 text and return all completed SSE events.
    pub fn push(&mut self, chunk: &str) -> Vec<SseEvent> {
        self.buffer.push_str(chunk);
        let mut events = Vec::new();

        while let Some(pos) = self.find_line_break() {
            let (line, delimiter_len) = pos;
            let line = self.buffer[..line].to_owned();
            self.buffer.drain(..line.len() + delimiter_len);
            if let Some(event) = self.process_line(&line) {
                events.push(event);
            }
        }

        events
    }

    /// Flush any event left in the buffer when the stream closes.
    pub fn finish(mut self) -> Option<SseEvent> {
        if !self.buffer.is_empty() {
            let line = self.buffer.trim_end_matches('\r').to_owned();
            if let Some(event) = self.process_line(&line) {
                return Some(event);
            }
        }
        self.flush_event()
    }

    fn find_line_break(&self) -> Option<(usize, usize)> {
        let bytes = self.buffer.as_bytes();
        for i in 0..bytes.len() {
            if bytes[i] == b'\n' {
                return Some((i, 1));
            }
            if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                return Some((i, 2));
            }
        }
        None
    }

    fn process_line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            return self.flush_event();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.event_name = Some(value.to_owned()),
            "data" => self.data_lines.push(value.to_owned()),
            // Other SSE fields (id, retry) are intentionally ignored.
            _ => {}
        }
        None
    }

    fn flush_event(&mut self) -> Option<SseEvent> {
        let data = std::mem::take(&mut self.data_lines).join("\n");
        let event = self.event_name.take();
        if data.is_empty() && event.is_none() {
            None
        } else {
            Some(SseEvent { event, data })
        }
    }
}

/// Convert a byte stream into decoded SSE events.
pub fn sse_events<S>(stream: S) -> impl Stream<Item = Result<SseEvent>> + Send + 'static
where
    S: Stream<Item = std::result::Result<Bytes, reqwest::Error>> + Send + 'static,
{
    async_stream::try_stream! {
        let mut decoder = SseDecoder::default();
        let mut byte_stream = Box::pin(stream);
        while let Some(chunk) = byte_stream.next().await {
            let chunk = chunk?;
            let text = String::from_utf8_lossy(&chunk);
            for event in decoder.push(&text) {
                yield event;
            }
        }
        if let Some(event) = decoder.finish() {
            yield event;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_handles_chunks_and_multiline_data() {
        let mut decoder = SseDecoder::default();
        assert!(decoder.push("event: message\ndata: {\"a\":").is_empty());
        let events = decoder.push("1}\ndata: \"tail\"\n\n");
        assert_eq!(
            events,
            vec![SseEvent {
                event: Some("message".into()),
                data: "{\"a\":1}\n\"tail\"".into(),
            }]
        );
    }

    #[test]
    fn decoder_handles_crlf_comments_and_flush() {
        let mut decoder = SseDecoder::default();
        let events = decoder.push(": ping\r\ndata: hello\r\n\r\n");
        assert_eq!(
            events,
            vec![SseEvent {
                event: None,
                data: "hello".into(),
            }]
        );
        assert!(decoder.finish().is_none());
    }
}
