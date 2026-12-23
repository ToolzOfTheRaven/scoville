//! Anthropic wire translation: the pure functions that move data between the
//! unified [`crate::types`] model and Anthropic's Messages API JSON.
//!
//! Nothing here touches HTTP, credentials or provider state. That is the
//! point: these are the rules of Anthropic's wire format, and they are
//! testable without a server.

use crate::error::{Error, Result};
use crate::types::{
    ChatResponse, Content, ContentPart, FinishReason, MIN_THINKING_BUDGET, Message, ModelInfo,
    Role, Usage,
};

/// Answer headroom placed above a thinking budget when the caller left
/// `max_tokens` unset.
///
/// Thinking tokens are billed against the same ceiling as the answer, so the
/// ceiling has to sit above the budget or Anthropic rejects the request.
pub(super) const THINKING_MAX_TOKENS_HEADROOM: u32 = 4096;

/// Anthropic's stop vocabulary, shared by the streaming and non-streaming
/// paths so a new reason cannot be taught to one and forgotten in the other.
pub(super) fn finish_reason_for_stop(reason: &str) -> FinishReason {
    match reason {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "max_tokens" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        _ => FinishReason::Unknown,
    }
}

/// Field accessors for the SSE payloads, so a handler reads as the wire
/// concept rather than a chain of `and_then(|v| v.as_*)`.
#[cfg(feature = "streaming")]
pub(super) fn string_field(value: &serde_json::Value, key: &str) -> String {
    value
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_owned()
}

#[cfg(feature = "streaming")]
pub(super) fn u32_field(value: &serde_json::Value, key: &str) -> Option<u32> {
    value.get(key).and_then(|v| v.as_u64()).map(|v| v as u32)
}

#[cfg(feature = "streaming")]
pub(super) fn block_index(payload: &serde_json::Value) -> usize {
    payload.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize
}

/// An `error` event, or any payload carrying an `error` object, ends the stream.
#[cfg(feature = "streaming")]
pub(super) fn stream_error_message(
    event_type: &str,
    payload: &serde_json::Value,
) -> Option<String> {
    if event_type != "error" && payload.get("error").is_none() {
        return None;
    }
    Some(
        crate::error::json_message(payload, &["error"])
            .unwrap_or_else(|| "unknown Anthropic stream error".to_owned()),
    )
}

/// Anthropic error bodies carry the diagnosis under `error` (a message or a
/// bare string); a miss or a blank falls through to the raw-body dump that
/// `error_from_response` and `post_sse` apply when the extractor returns
/// `None`.
pub(super) fn anthropic_error_message(raw: &serde_json::Value) -> Option<String> {
    crate::error::json_message(raw, &["error"])
}

/// Anthropic's tool-choice vocabulary — `auto`/`none`/`any`/`tool` — unlike
/// the OpenAI-compatible wire's `auto`/`none`/`required`/`{"type":"function"}`.
pub(super) fn tool_choice_to_anthropic(tc: &crate::types::ToolChoice) -> serde_json::Value {
    match tc {
        crate::types::ToolChoice::Auto => serde_json::json!({"type":"auto"}),
        crate::types::ToolChoice::None => serde_json::json!({"type":"none"}),
        crate::types::ToolChoice::Required => serde_json::json!({"type":"any"}),
        crate::types::ToolChoice::Named(name) => {
            serde_json::json!({"type":"tool","name":name})
        }
    }
}

/// Single-model fallback with the failure recorded in `raw`, so callers can
/// tell a broken key/endpoint from a working one that exposes one model.
pub(super) fn fallback_models(id: &str, warning: &dyn std::fmt::Display) -> Vec<ModelInfo> {
    let mut info = ModelInfo::fallback(id, Some("anthropic"));
    info.raw = Some(serde_json::json!({"warning": warning.to_string()}));
    vec![info]
}

/// Resolve `(max_tokens, budget)` for a request carrying a thinking budget.
///
/// Anthropic rejects the whole request when `max_tokens` does not exceed
/// `budget_tokens`. When the caller left `max_tokens` unset, we raise the
/// ceiling above the budget. When the caller set `max_tokens`, we clamp the
/// budget down to fit (`max_tokens - headroom`) so we never silently inflate
/// spend. An impossible ceiling is reported as [`Error::InvalidRequest`]
/// rather than sent to the API.
pub(super) fn resolve_thinking_limits(requested: Option<u32>, budget: u32) -> Result<(u32, u32)> {
    match requested {
        None => {
            let floor = budget.saturating_add(THINKING_MAX_TOKENS_HEADROOM);
            Ok((floor, budget))
        }
        Some(max) => {
            if max <= MIN_THINKING_BUDGET {
                return Err(Error::InvalidRequest(format!(
                    "max_tokens ({max}) is too small for extended thinking (budget >= {MIN_THINKING_BUDGET}, and max_tokens must exceed budget)"
                )));
            }
            let headroom = THINKING_MAX_TOKENS_HEADROOM.min(max.saturating_sub(1));
            let clamped = max
                .saturating_sub(headroom)
                .max(MIN_THINKING_BUDGET)
                .min(max.saturating_sub(1))
                .min(budget);
            Ok((max, clamped))
        }
    }
}

/// Convert unified content to the Anthropic wire shape.
///
/// `Content::Text` stays a plain string. `Content::Parts` becomes a block
/// array, so an image survives the round trip instead of being flattened into
/// its URL text — Anthropic would otherwise read a `data:` URL as prose rather
/// than see the picture.
pub(super) fn content_to_anthropic(content: &Content) -> serde_json::Value {
    match content {
        Content::Text(text) => serde_json::json!(text),
        Content::Parts(parts) => {
            let mut blocks: Vec<serde_json::Value> = Vec::new();
            for part in parts {
                match part {
                    ContentPart::Text { text } => {
                        if !text.is_empty() {
                            blocks.push(serde_json::json!({"type": "text", "text": text}));
                        }
                    }
                    ContentPart::ImageUrl { url } => {
                        if let Some(source) = image_source(url) {
                            blocks.push(serde_json::json!({"type": "image", "source": source}));
                        }
                    }
                    ContentPart::Json { value } => blocks.push(serde_json::json!({
                        "type": "text",
                        "text": value.to_string(),
                    })),
                }
            }
            serde_json::Value::Array(blocks)
        }
    }
}

/// Anthropic `image.source` for one URL: a `data:` URL becomes a base64
/// source, anything else a `url` source. Non-base64 data URLs are dropped —
/// Anthropic only accepts raw base64 there.
pub(super) fn image_source(url: &str) -> Option<serde_json::Value> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',')?;
        let mut media_type = "image/png";
        let mut is_base64 = false;
        for param in meta.split(';') {
            if param.is_empty() {
                continue;
            }
            if param == "base64" {
                is_base64 = true;
            } else {
                media_type = param;
            }
        }
        return is_base64.then(
            || serde_json::json!({"type": "base64", "media_type": media_type, "data": data}),
        );
    }
    Some(serde_json::json!({"type": "url", "url": url}))
}

pub(super) fn split_system_messages(
    messages: &[Message],
) -> (Option<String>, Vec<serde_json::Value>) {
    let mut system_parts: Vec<String> = Vec::new();
    let mut out: Vec<serde_json::Value> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let msg = &messages[i];
        match msg.role {
            Role::System => {
                system_parts.push(msg.content.text());
                i += 1;
            }
            Role::User => {
                out.push(serde_json::json!({
                    "role": "user",
                    "content": content_to_anthropic(&msg.content),
                }));
                i += 1;
            }
            Role::Assistant => {
                let has_thinking = !msg.thinking_blocks.is_empty()
                    || msg.reasoning.as_ref().is_some_and(|s| !s.is_empty());
                // Plain-text turns keep the string form every server accepts;
                // Parts, tool calls, or thinking blocks need the block array.
                if !has_thinking
                    && msg.tool_calls.is_empty()
                    && matches!(msg.content, Content::Text(_))
                {
                    out.push(serde_json::json!({"role":"assistant","content": msg.content.text()}));
                } else {
                    let mut blocks: Vec<serde_json::Value> = Vec::new();
                    // Thinking blocks must be replayed with signatures.
                    if !msg.thinking_blocks.is_empty() {
                        for b in &msg.thinking_blocks {
                            let mut block =
                                serde_json::json!({"type":"thinking","thinking": b.text});
                            if let Some(sig) = &b.signature {
                                block["signature"] = serde_json::json!(sig);
                            }
                            blocks.push(block);
                        }
                    } else if let Some(reasoning) = &msg.reasoning
                        && !reasoning.is_empty()
                    {
                        blocks.push(serde_json::json!({"type":"thinking","thinking": reasoning}));
                    }
                    match content_to_anthropic(&msg.content) {
                        serde_json::Value::Array(items) => blocks.extend(items),
                        other => {
                            // preserve non-empty text string as a text block
                            if let Some(s) = other.as_str() {
                                if !s.is_empty() {
                                    blocks.push(serde_json::json!({"type":"text","text":s}));
                                }
                            } else {
                                blocks.push(other);
                            }
                        }
                    }
                    for tc in &msg.tool_calls {
                        let input = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                            .unwrap_or_else(|_| serde_json::json!({"_raw": tc.arguments}));
                        blocks.push(serde_json::json!({"type":"tool_use","id": tc.id, "name": tc.name, "input": input}));
                    }
                    if blocks.is_empty() {
                        blocks.push(serde_json::json!({"type":"text","text":""}));
                    }
                    out.push(serde_json::json!({"role":"assistant","content": blocks}));
                }
                i += 1;
            }
            Role::Tool => {
                // Anthropic expects tool results as a user message with tool_result blocks.
                // Consecutive tool results must be coalesced into one user message; a
                // system message interleaved between them is hoisted rather than
                // allowed to split the run, since tool_result blocks must immediately
                // follow their tool_use.
                let mut tool_results: Vec<serde_json::Value> = Vec::new();
                while i < messages.len() {
                    match messages[i].role {
                        Role::Tool => {
                            let t = &messages[i];
                            tool_results.push(serde_json::json!({
                                "type":"tool_result",
                                "tool_use_id": t.tool_call_id.clone().unwrap_or_default(),
                                "content": t.content.text()
                            }));
                        }
                        Role::System => {
                            system_parts.push(messages[i].content.text());
                        }
                        _ => break,
                    }
                    i += 1;
                }
                out.push(serde_json::json!({"role":"user","content": tool_results}));
            }
        }
    }
    let system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };
    (system, out)
}

pub(super) fn parse_anthropic_response(raw: serde_json::Value) -> Result<ChatResponse> {
    let model = raw
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_owned();
    let mut text = String::new();
    let mut thinking_blocks: Vec<crate::types::ThinkingBlock> = Vec::new();
    let mut tool_calls = Vec::new();
    if let Some(content) = raw.get("content").and_then(|v| v.as_array()) {
        for block in content {
            match block.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                        text.push_str(t);
                    }
                }
                Some("thinking") => {
                    let t = block.get("thinking").and_then(|v| v.as_str()).unwrap_or("");
                    let signature = block
                        .get("signature")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_owned());
                    if !t.is_empty() || signature.is_some() {
                        thinking_blocks.push(crate::types::ThinkingBlock {
                            text: t.to_owned(),
                            signature,
                        });
                    }
                }
                Some("tool_use") => {
                    let id = block
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_owned();
                    let name = block
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_owned();
                    let arguments = block
                        .get("input")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}))
                        .to_string();
                    tool_calls.push(crate::types::ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
                _ => {}
            }
        }
    }
    let mut message = Message::assistant(text);
    message.tool_calls = tool_calls;
    if !thinking_blocks.is_empty() {
        message.reasoning = crate::types::join_thinking_text(&thinking_blocks);
        message.thinking_blocks = thinking_blocks;
    }

    let finish_reason = raw
        .get("stop_reason")
        .and_then(|v| v.as_str())
        .map(finish_reason_for_stop);
    let usage = raw
        .get("usage")
        .map(|u| Usage {
            prompt_tokens: u
                .get("input_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            completion_tokens: u
                .get("output_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            total_tokens: None,
            // Anthropic bills cache reads/writes separately from `input_tokens`,
            // which already excludes them — the buckets map straight through.
            cache_read_tokens: u
                .get("cache_read_input_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            cache_write_tokens: u
                .get("cache_creation_input_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
        })
        .unwrap_or_default();
    let total = match (usage.prompt_tokens, usage.completion_tokens) {
        (Some(a), Some(b)) => Some(a + b),
        _ => None,
    };

    Ok(ChatResponse {
        provider: "anthropic".to_owned(),
        model,
        message,
        finish_reason,
        usage: Usage {
            total_tokens: total,
            ..usage
        },
        raw: Some(raw),
    })
}
