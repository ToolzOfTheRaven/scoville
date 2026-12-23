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
/// Handles `\n`, `\r\n`, and lone `\r` line endings, multi-line `data:`
/// fields, comments, and arbitrary chunk boundaries.
#[derive(Debug, Default)]
pub struct SseDecoder {
    /// Raw bytes, not decoded text. See `push_bytes` for why.
    buffer: Vec<u8>,
    event_name: Option<String>,
    data_lines: Vec<String>,
}

impl SseDecoder {
    /// Feed raw bytes and return all completed SSE events.
    ///
    /// Bytes, not `&str`, and that is the whole point. HTTP frame boundaries
    /// fall wherever the TCP stack felt like stopping, so decoding each chunk
    /// on its own turns one multi-byte character split across two chunks into
    /// two U+FFFD — in the visible reply, the transcript and tool arguments.
    /// Newlines are ASCII, so a character can never straddle a *line* boundary:
    /// buffering bytes and decoding only complete lines keeps every character
    /// whole regardless of where the frames were cut.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();

        while let Some((line_end, delimiter_len)) = self.find_line_break() {
            // The bytes before a newline are either valid UTF-8 or genuinely
            // truncated by the server — never a character split in half.
            let line = String::from_utf8_lossy(&self.buffer[..line_end]).into_owned();
            self.buffer.drain(..line_end + delimiter_len);
            if let Some(event) = self.process_line(&line) {
                events.push(event);
            }
        }

        events
    }

    /// Feed a chunk of UTF-8 text and return all completed SSE events.
    ///
    /// Kept for callers that already hold text; [`SseDecoder::push_bytes`] is
    /// the one a byte stream must use.
    pub fn push(&mut self, chunk: &str) -> Vec<SseEvent> {
        self.push_bytes(chunk.as_bytes())
    }

    /// Flush any event left in the buffer when the stream closes.
    pub fn finish(mut self) -> Option<SseEvent> {
        if !self.buffer.is_empty() {
            let line = String::from_utf8_lossy(&self.buffer)
                .trim_end_matches('\r')
                .to_owned();
            if let Some(event) = self.process_line(&line) {
                return Some(event);
            }
        }
        self.flush_event()
    }

    /// Byte offset of the next line break, and how many bytes it occupies.
    ///
    /// A trailing `\r` waits for the next byte: it is either the first half of
    /// `\r\n` or the SSE spec's lone-CR terminator, and we cannot tell which
    /// until that byte arrives.
    fn find_line_break(&self) -> Option<(usize, usize)> {
        for (i, byte) in self.buffer.iter().enumerate() {
            if *byte == b'\n' {
                return Some((i, 1));
            }
            if *byte == b'\r' {
                if i + 1 == self.buffer.len() {
                    return None;
                }
                return Some((i, if self.buffer[i + 1] == b'\n' { 2 } else { 1 }));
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
            for event in decoder.push_bytes(&chunk) {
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
    fn decoder_handles_lone_cr_line_breaks() {
        let mut decoder = SseDecoder::default();
        assert!(
            decoder.push_bytes(b"data: first\r").is_empty(),
            "trailing CR waits"
        );
        let events = decoder.push_bytes(b"\rdata: second\r\n\r\n");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data, "first");
        assert_eq!(events[1].data, "second");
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

    /// A multi-byte character split across two byte chunks must survive whole.
    ///
    /// Decoding each chunk on its own used to replace both halves with U+FFFD.
    /// The corruption reaches the visible reply, the transcript and tool
    /// arguments, and only shows up with non-ASCII output — which is exactly
    /// why it survived so long.
    #[test]
    fn a_multibyte_character_split_across_chunks_survives() {
        // An SSE event only flushes on the terminating blank line.
        let line = "data: {\"delta\":{\"content\":\"\u{2665} \u{4f60}\u{597d}\"}}\n\n";
        let bytes = line.as_bytes();
        // Cut inside the first byte of a multi-byte character, as a real HTTP
        // frame boundary would.
        let cut = bytes.iter().position(|b| *b == 0xe2).expect("multibyte");
        let mut decoder = SseDecoder::default();

        let mut events = decoder.push_bytes(&bytes[..cut + 1]);
        let mut more = decoder.push_bytes(&bytes[cut + 1..cut + 2]);
        events.append(&mut more);
        let mut last = decoder.push_bytes(&bytes[cut + 2..]);
        events.append(&mut last);

        assert_eq!(
            events,
            vec![SseEvent {
                event: None,
                data: "{\"delta\":{\"content\":\"\u{2665} \u{4f60}\u{597d}\"}}".into(),
            }],
            "the split stays whole"
        );
    }

    /// Byte-by-byte delivery: the worst case for chunk-boundary corruption.
    #[test]
    fn a_one_byte_at_a_time_stream_stays_whole() {
        let payload = "data: \u{4e2d}\u{6587} emoji end\n\n";
        let mut decoder = SseDecoder::default();
        let mut events = Vec::new();
        for byte in payload.bytes() {
            let mut got = decoder.push_bytes(&[byte]);
            events.append(&mut got);
        }
        assert_eq!(events.len(), 1, "one event for one line");
        assert_eq!(events[0].data, "\u{4e2d}\u{6587} emoji end");
    }
}
