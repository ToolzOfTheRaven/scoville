//! HTTP/transport error mapping into domain errors.

use scoville_domain::error::Error;
use serde_json::Value;

pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

#[allow(dead_code)]
pub(crate) fn truncate_str(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn truncate_at_char_boundary(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{} \u{2026} [truncated]", &text[..end])
}

pub(crate) async fn read_body_capped(mut resp: reqwest::Response) -> Vec<u8> {
    let mut out = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        out.extend_from_slice(&chunk);
        if out.len() >= MAX_ERROR_BODY_BYTES {
            out.truncate(MAX_ERROR_BODY_BYTES);
            break;
        }
    }
    out
}

pub(crate) fn json_message(raw: &Value, keys: &[&str]) -> Option<String> {
    for key in keys {
        let Some(value) = raw.get(*key) else {
            continue;
        };
        let found = value
            .as_str()
            .or_else(|| value.get("message").and_then(|m| m.as_str()));
        if let Some(message) = found {
            let trimmed = message.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

pub(crate) async fn error_from_response(
    provider: &str,
    resp: reqwest::Response,
    json_message_of: impl FnOnce(&Value) -> Option<String>,
) -> Error {
    let status = resp.status();
    let bytes = read_body_capped(resp).await;
    let capped = bytes.len() >= MAX_ERROR_BODY_BYTES;
    let text = String::from_utf8_lossy(&bytes).trim().to_owned();

    if !capped
        && let Ok(value) = serde_json::from_str::<Value>(&text)
        && let Some(message) = json_message_of(&value)
    {
        return Error::provider(provider, status.as_u16(), message);
    }
    let message = if text.is_empty() {
        "empty error body".to_owned()
    } else if capped {
        truncate_at_char_boundary(&text, MAX_ERROR_BODY_BYTES.saturating_sub(16))
    } else {
        text
    };
    Error::provider(provider, status.as_u16(), message)
}
