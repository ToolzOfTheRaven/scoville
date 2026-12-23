//! Folding one Anthropic SSE stream into a single [`ChatResponse`].
//!
//! The wire protocol emits several events per logical thing — a tool call
//! arrives as a start plus N argument fragments, a signature arrives in
//! pieces — so the state here accumulates across events instead of mapping
//! each one to an answer on its own.

use super::wire::{block_index, finish_reason_for_stop, string_field, u32_field};
use crate::streaming::StreamAccumulator;
use crate::types::{StreamEvent, ThinkingBlock, Usage, join_thinking_text};

/// State carried across one Anthropic SSE stream.
///
/// Extracted from `stream_response` so every wire event has a small named
/// handler instead of one long `match` sharing a dozen mutable locals.
#[derive(Default)]
pub(super) struct AnthropicStreamState {
    acc: StreamAccumulator,
    thinking_blocks: Vec<ThinkingBlock>,
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
}

impl AnthropicStreamState {
    pub(super) fn new(fallback_model: String) -> Self {
        let mut state = Self::default();
        state.acc.model = Some(fallback_model);
        state
    }

    pub(super) fn record_raw(&mut self, payload: &serde_json::Value) {
        self.acc.raw = Some(payload.clone());
    }

    /// Fold one SSE event in, returning the event to emit (if any).
    pub(super) fn apply(
        &mut self,
        event_type: &str,
        payload: &serde_json::Value,
    ) -> Option<StreamEvent> {
        match event_type {
            "message_start" => self.message_start(payload),
            "content_block_start" => self.content_block_start(payload),
            "content_block_delta" => self.content_block_delta(payload),
            "message_delta" => self.message_delta(payload),
            _ => None,
        }
    }

    fn message_start(&mut self, payload: &serde_json::Value) -> Option<StreamEvent> {
        let message = payload.get("message")?;
        if let Some(model) = message.get("model").and_then(|v| v.as_str()) {
            self.acc.model = Some(model.to_owned());
        }
        let usage = message.get("usage")?;
        self.input_tokens = u32_field(usage, "input_tokens");
        self.output_tokens = u32_field(usage, "output_tokens");
        Some(StreamEvent::Metadata {
            value: usage.clone(),
        })
    }

    fn content_block_start(&mut self, payload: &serde_json::Value) -> Option<StreamEvent> {
        let block = payload.get("content_block")?;
        match block.get("type").and_then(|v| v.as_str()) {
            Some("tool_use") => {
                let index = block_index(payload);
                let id = string_field(block, "id");
                let name = string_field(block, "name");
                self.acc.push_tool_call(index, Some(&id), Some(&name), "");
                Some(StreamEvent::ToolCallDelta {
                    index,
                    id: Some(id),
                    name: Some(name),
                    arguments_delta: String::new(),
                })
            }
            Some("thinking") => {
                let thinking = string_field(block, "thinking");
                if !thinking.is_empty() {
                    self.acc.push_reasoning(&thinking);
                }
                self.thinking_blocks.push(ThinkingBlock {
                    text: thinking,
                    signature: block
                        .get("signature")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned),
                });
                None
            }
            _ => None,
        }
    }

    fn content_block_delta(&mut self, payload: &serde_json::Value) -> Option<StreamEvent> {
        let delta = payload.get("delta")?;
        match delta.get("type").and_then(|v| v.as_str()) {
            Some("text_delta") => {
                let text = string_field(delta, "text");
                if text.is_empty() {
                    return None;
                }
                self.acc.push_text(&text);
                Some(StreamEvent::TextDelta { delta: text })
            }
            Some("thinking_delta") => {
                let text = string_field(delta, "thinking");
                if text.is_empty() {
                    return None;
                }
                self.acc.push_reasoning(&text);
                if let Some(block) = self.thinking_blocks.last_mut() {
                    block.text.push_str(&text);
                }
                Some(StreamEvent::ReasoningDelta { delta: text })
            }
            Some("signature_delta") => {
                self.append_signature(delta);
                None
            }
            Some("input_json_delta") => {
                let partial = string_field(delta, "partial_json");
                if partial.is_empty() {
                    return None;
                }
                let index = block_index(payload);
                self.acc.push_tool_call(index, None, None, &partial);
                Some(StreamEvent::ToolCallDelta {
                    index,
                    id: None,
                    name: None,
                    arguments_delta: partial,
                })
            }
            _ => None,
        }
    }

    /// A signature arrives in pieces and belongs to the block just opened.
    fn append_signature(&mut self, delta: &serde_json::Value) {
        let signature = string_field(delta, "signature");
        if signature.is_empty() {
            return;
        }
        if let Some(block) = self.thinking_blocks.last_mut() {
            match &mut block.signature {
                Some(existing) => existing.push_str(&signature),
                None => block.signature = Some(signature),
            }
        }
    }

    fn message_delta(&mut self, payload: &serde_json::Value) -> Option<StreamEvent> {
        if let Some(delta) = payload.get("delta")
            && let Some(reason) = delta.get("stop_reason").and_then(|v| v.as_str())
        {
            self.acc.finish_reason = Some(finish_reason_for_stop(reason));
        }
        let usage = payload.get("usage")?;
        if let Some(tokens) = u32_field(usage, "output_tokens") {
            self.output_tokens = Some(tokens);
        }
        Some(StreamEvent::Metadata {
            value: usage.clone(),
        })
    }

    /// Close the stream into the response the caller receives.
    pub(super) fn into_response(self, warnings: Vec<String>) -> crate::types::ChatResponse {
        let usage = Usage {
            prompt_tokens: self.input_tokens,
            completion_tokens: self.output_tokens,
            total_tokens: match (self.input_tokens, self.output_tokens) {
                (Some(input), Some(output)) => Some(input + output),
                _ => None,
            },
            cache_read_tokens: None,
            cache_write_tokens: None,
        };
        let mut response = self.acc.finish("anthropic", usage);
        if !self.thinking_blocks.is_empty() {
            response.message.reasoning = join_thinking_text(&self.thinking_blocks);
            response.message.thinking_blocks = self.thinking_blocks;
        }
        response.with_warnings(warnings)
    }
}

#[cfg(test)]
mod tests {
    use super::AnthropicStreamState;
    use crate::types::FinishReason;
    use serde_json::json;

    fn stream_state() -> AnthropicStreamState {
        AnthropicStreamState::new("claude-sonnet-4-5".to_owned())
    }

    #[test]
    fn text_deltas_accumulate_into_one_answer() {
        let mut state = stream_state();
        let first = state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "text_delta", "text": "hel"}}),
        );
        assert!(
            matches!(first, Some(crate::types::StreamEvent::TextDelta { delta }) if delta == "hel")
        );
        state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "text_delta", "text": "lo"}}),
        );
        assert_eq!(state.into_response(vec![]).message.content.text(), "hello");
    }

    #[test]
    fn an_empty_text_delta_emits_nothing() {
        let mut state = stream_state();
        let event = state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "text_delta", "text": ""}}),
        );
        assert!(event.is_none());
    }

    #[test]
    fn thinking_text_and_signature_land_on_the_same_block() {
        let mut state = stream_state();
        let opened = state.apply(
            "content_block_start",
            &json!({"index": 0, "content_block": {"type": "thinking", "thinking": "u"}}),
        );
        assert!(opened.is_none(), "opening a block emits no event");
        state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "thinking_delta", "thinking": "mbrella"}}),
        );
        state.apply(
            "content_block_delta",
            &json!({"delta": {"type": "signature_delta", "signature": "sig"}}),
        );
        let response = state.into_response(vec![]);
        assert_eq!(response.message.reasoning.as_deref(), Some("umbrella"));
        let blocks = &response.message.thinking_blocks;
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].text, "umbrella");
        assert_eq!(blocks[0].signature.as_deref(), Some("sig"));
    }

    #[test]
    fn tool_arguments_arrive_in_fragments_under_one_index() {
        let mut state = stream_state();
        state.apply(
            "content_block_start",
            &json!({
                "index": 1,
                "content_block": {"type": "tool_use", "id": "tu_1", "name": "get_weather"}
            }),
        );
        state.apply(
            "content_block_delta",
            &json!({"index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"city\":"}}),
        );
        state.apply(
            "content_block_delta",
            &json!({"index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"Rome\"}"}}),
        );
        let response = state.into_response(vec![]);
        assert_eq!(response.message.tool_calls.len(), 1);
        let call = &response.message.tool_calls[0];
        assert_eq!(call.id, "tu_1");
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments, "{\"city\":\"Rome\"}");
    }

    #[test]
    fn usage_from_both_events_becomes_one_total() {
        let mut state = stream_state();
        state.apply(
            "message_start",
            &json!({"message": {"model": "claude-sonnet-4-5", "usage": {"input_tokens": 12, "output_tokens": 1}}}),
        );
        state.apply(
            "message_delta",
            &json!({"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 40}}),
        );
        let response = state.into_response(vec![]);
        assert_eq!(response.usage.prompt_tokens, Some(12));
        assert_eq!(response.usage.completion_tokens, Some(40));
        assert_eq!(response.usage.total_tokens, Some(52));
        assert_eq!(response.finish_reason, Some(FinishReason::Stop));
        assert_eq!(response.model, "claude-sonnet-4-5");
    }

    #[test]
    fn an_unseen_model_falls_back_to_the_configured_default() {
        let state = stream_state();
        assert_eq!(state.into_response(vec![]).model, "claude-sonnet-4-5");
    }

    #[test]
    fn an_error_event_reports_its_message_or_a_fallback() {
        let described = json!({"type": "error", "error": {"message": "overloaded"}});
        assert_eq!(
            super::super::wire::stream_error_message("error", &described).as_deref(),
            Some("overloaded")
        );

        // An error object without a message still ends the stream, just
        // without a diagnosis to offer.
        let bare = json!({"type": "error", "error": {"type": "overloaded_error"}});
        assert_eq!(
            super::super::wire::stream_error_message("error", &bare).as_deref(),
            Some("unknown Anthropic stream error")
        );

        // A normal event carrying no `error` is not an error at all.
        assert!(super::super::wire::stream_error_message("message_start", &json!({})).is_none());
    }
}
