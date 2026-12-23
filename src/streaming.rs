//! SSE streaming primitives shared by built-in streaming providers.

use crate::{
    Result,
    types::{ChatResponse, FinishReason, Message, StreamEvent, ToolCall, Usage},
};
use bytes::Bytes;
use futures_core::Stream;
use futures_util::StreamExt;
use std::{collections::BTreeMap, pin::Pin};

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

/// Rebuilds one `ChatResponse` from the deltas of a streamed reply.
///
/// Both streaming providers map their wire protocol onto the same unified
/// [`StreamEvent`] vocabulary, so the accumulation tail — text, reasoning,
/// index-keyed tool calls, model, finish reason, last raw payload — is the
/// same on both sides. The per-provider *event mapping* stays in the provider,
/// and so does any assembly that genuinely differs: usage parsing (Anthropic
/// merges `input_tokens`/`output_tokens` across events, OpenAI replaces
/// wholesale), Anthropic's thinking blocks (applied on the finished response),
/// and the warnings channel. That split is why `finish` takes `usage` instead
/// of guessing at it.
#[derive(Debug, Default)]
pub(crate) struct StreamAccumulator {
    text: String,
    reasoning: String,
    tool_calls: BTreeMap<usize, ToolCall>,
    /// Model reported by the stream; [`finish`] falls back to `"unknown"`.
    pub(crate) model: Option<String>,
    pub(crate) finish_reason: Option<FinishReason>,
    /// Last raw payload seen, preserved on the response like a non-stream call.
    pub(crate) raw: Option<serde_json::Value>,
}

impl StreamAccumulator {
    /// Append a visible-text delta.
    pub(crate) fn push_text(&mut self, delta: &str) {
        self.text.push_str(delta);
    }

    /// Append a reasoning/thinking delta.
    pub(crate) fn push_reasoning(&mut self, delta: &str) {
        self.reasoning.push_str(delta);
    }

    /// Record one tool-call delta at `index`.
    ///
    /// `id` and `name` arrive once, on the first chunk for that index; later
    /// chunks carry argument fragments only. Both providers stream in this
    /// shape, so one entry point keeps the map consistent — and index gaps
    /// produce no placeholder calls, unlike a resized `Vec`.
    pub(crate) fn push_tool_call(
        &mut self,
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        arguments_delta: &str,
    ) {
        let entry = self.tool_calls.entry(index).or_insert_with(|| ToolCall {
            id: String::new(),
            name: String::new(),
            arguments: String::new(),
        });
        if let Some(id) = id {
            entry.id = id.to_owned();
        }
        if let Some(name) = name {
            entry.name = name.to_owned();
        }
        entry.arguments.push_str(arguments_delta);
    }

    /// Assemble the final response: assistant message, index-ordered tool
    /// calls, reasoning when any arrived, and the stream's model (or
    /// `"unknown"`). Usage and provider id are the caller's — see the type
    /// docs for why.
    pub(crate) fn finish(self, provider: &str, usage: Usage) -> ChatResponse {
        let mut message = Message::assistant(self.text);
        message.tool_calls = self.tool_calls.into_values().collect();
        if !self.reasoning.is_empty() {
            message.reasoning = Some(self.reasoning);
        }
        ChatResponse {
            provider: provider.to_owned(),
            model: self.model.unwrap_or_else(|| "unknown".to_owned()),
            message,
            finish_reason: self.finish_reason,
            usage,
            raw: self.raw,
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

    /// The accumulation tail both providers used to carry verbatim: deltas in,
    /// one assembled `ChatResponse` out.
    #[test]
    fn accumulator_rebuilds_the_response_from_deltas() {
        let mut acc = StreamAccumulator::default();
        acc.push_text("Hello ");
        acc.push_text("world");
        acc.push_reasoning("think");
        acc.push_reasoning(" harder");
        acc.push_tool_call(0, Some("call_1"), Some("search"), "{\"q\":");
        acc.push_tool_call(0, None, None, "\"rust\"}");
        acc.push_tool_call(2, Some("call_3"), Some("fetch"), "{}");
        acc.finish_reason = Some(FinishReason::ToolCalls);
        acc.raw = Some(serde_json::json!({"id": "resp_1"}));

        let resp = acc.finish("test", Usage::default());
        assert_eq!(resp.text(), "Hello world");
        assert_eq!(resp.message.reasoning.as_deref(), Some("think harder"));
        assert_eq!(resp.finish_reason, Some(FinishReason::ToolCalls));
        assert_eq!(resp.model, "unknown", "no model on the stream");
        assert_eq!(resp.raw, Some(serde_json::json!({"id": "resp_1"})));
        // Index-ordered, and a gap (index 1) yields no placeholder call.
        assert_eq!(
            resp.message.tool_calls,
            vec![
                ToolCall {
                    id: "call_1".to_owned(),
                    name: "search".to_owned(),
                    arguments: "{\"q\":\"rust\"}".to_owned(),
                },
                ToolCall {
                    id: "call_3".to_owned(),
                    name: "fetch".to_owned(),
                    arguments: "{}".to_owned(),
                },
            ]
        );
    }

    /// No reasoning deltas leave `reasoning` as `None` (not an empty string),
    /// and a model reported mid-stream wins over the fallback.
    #[test]
    fn accumulator_keeps_reasoning_none_and_uses_the_stream_model() {
        let mut acc = StreamAccumulator::default();
        acc.push_text("hi");
        acc.model = Some("claude-x".to_owned());

        let resp = acc.finish(
            "test",
            Usage {
                prompt_tokens: Some(2),
                completion_tokens: Some(3),
                total_tokens: Some(5),
                cache_read_tokens: None,
                cache_write_tokens: None,
            },
        );
        assert_eq!(resp.message.reasoning, None);
        assert_eq!(resp.model, "claude-x");
        assert!(resp.message.tool_calls.is_empty());
        assert_eq!(resp.usage.total_tokens, Some(5));
    }
}
