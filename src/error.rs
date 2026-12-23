//! One error type for every failure the crate can produce.
//!
//! A harness matching on [`enum@Error`] should not need to know which provider
//! failed: the variants describe the *kind* of failure — missing
//! configuration, a rejected request, an auth problem, a transport fault — so
//! handling is the same whether the call went to a built-in provider or a
//! custom one.
//!
//! Provider-specific detail lives in the variant's message and in the raw
//! response, not in a per-provider error hierarchy.

use thiserror::Error;

/// Result type used by the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by providers and the unified client.
#[derive(Debug, Error)]
pub enum Error {
    /// The provider requires configuration that was not supplied.
    #[error("configuration error: {0}")]
    Config(String),

    /// Authentication is missing, invalid, or expired.
    #[error("authentication error: {0}")]
    Auth(String),

    /// The request is invalid for the selected provider/model.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// The provider or model does not support the requested capability.
    #[error("unsupported capability: {0}")]
    Unsupported(String),

    /// The requested provider was not found in the registry/client.
    #[error("provider not found: {0}")]
    ProviderNotFound(String),

    /// The provider returned a non-success response.
    #[error("provider error ({provider}): {status}: {message}")]
    Provider {
        provider: String,
        status: u16,
        message: String,
    },

    /// Network/transport failure.
    ///
    /// Stored as a message so the enum shape is stable across every feature
    /// combination; `From<reqwest::Error>` is provided when `native-providers`
    /// is enabled.
    #[error("http error: {0}")]
    Http(String),

    /// JSON serialization/deserialization failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// URL parsing failure.
    #[error("url error: {0}")]
    Url(#[from] url::ParseError),

    /// Streaming/channel failure.
    #[error("stream error: {0}")]
    Stream(String),

    /// A readiness/wait operation exceeded its deadline.
    #[error("timeout: {0}")]
    Timeout(String),

    /// Catch-all error.
    #[error("{0}")]
    Other(String),
}

#[cfg(feature = "native-providers")]
impl From<reqwest::Error> for Error {
    fn from(err: reqwest::Error) -> Self {
        Self::Http(err.to_string())
    }
}

/// Cap on an error body pulled into memory.
///
/// Some servers answer a 4xx/5xx with a multi-megabyte HTML page or a full
/// stack trace. The message is for a human, so anything past this is truncated
/// rather than pulled into the error.
#[cfg(feature = "native-providers")]
pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Read a response body, stopping at [`MAX_ERROR_BODY_BYTES`].
///
/// Uses `Response::chunk`, which is available with or without reqwest's `stream`
/// feature, so the cap holds in every feature combination rather than only the
/// ones that happen to enable streaming.
#[cfg(feature = "native-providers")]
async fn read_body_capped(mut resp: reqwest::Response) -> Vec<u8> {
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

/// Cut a string on a character boundary so truncation cannot panic.
#[cfg(feature = "native-providers")]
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

/// Extract the first human-readable message from a provider error body.
///
/// `keys` are tried in order; a key wins when its value is a string or an
/// object carrying a non-empty string `message`. Whitespace-only candidates
/// are skipped, so the caller's own fallback sees `None` instead of a blank.
#[cfg(feature = "native-providers")]
pub(crate) fn json_message(raw: &serde_json::Value, keys: &[&str]) -> Option<String> {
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

/// Char-safe prefix of `s`, at most `max_chars` characters long — never
/// panics on multi-byte boundaries the way a byte slice would.
#[cfg(feature = "local")]
pub(crate) fn truncate_str(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Turn a non-success response into an error, reading its body under a cap.
///
/// The status is always carried and the body is always readable: a proxy's HTML
/// page, a plain-text server error and a provider-shaped JSON error all produce
/// a message a human can act on. Checking the status *first* is the point —
/// parsing the body before it turns a 502 into an opaque JSON decode error and
/// throws the status away.
#[cfg(feature = "native-providers")]
pub(crate) async fn error_from_response(
    provider: &str,
    resp: reqwest::Response,
    json_message: impl FnOnce(&serde_json::Value) -> Option<String>,
) -> Error {
    let status = resp.status();
    let bytes = read_body_capped(resp).await;
    let capped = bytes.len() >= MAX_ERROR_BODY_BYTES;
    let text = String::from_utf8_lossy(&bytes).trim().to_owned();

    // A truncated body is no longer valid JSON, so it falls through to the raw
    // text below, which is exactly what we want.
    if !capped
        && let Ok(value) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(message) = json_message(&value)
    {
        return Error::provider(provider, status.as_u16(), message);
    }
    let message = if text.is_empty() {
        "empty error body".to_owned()
    } else if capped {
        // Leave room for the marker: the read stops exactly at the cap, so
        // trimming "to the cap" would cut nothing and silently drop the marker
        // that tells the reader the message is incomplete.
        truncate_at_char_boundary(&text, MAX_ERROR_BODY_BYTES.saturating_sub(16))
    } else {
        text
    };
    Error::provider(provider, status.as_u16(), message)
}

impl Error {
    /// Build an [`Error::Provider`] from the HTTP status a server returned.
    pub fn provider(provider: impl Into<String>, status: u16, message: impl Into<String>) -> Self {
        Self::Provider {
            provider: provider.into(),
            status,
            message: message.into(),
        }
    }
}

#[cfg(all(test, feature = "native-providers"))]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_message_prefers_the_first_usable_key() {
        let nested = json!({"error": {"message": "boom"}});
        assert_eq!(json_message(&nested, &["error"]).as_deref(), Some("boom"));

        let bare = json!({"error": "boom"});
        assert_eq!(json_message(&bare, &["error"]).as_deref(), Some("boom"));

        // First non-empty wins across keys; blanks are skipped, not returned.
        let multi = json!({"message": "", "error_description": "later"});
        assert_eq!(
            json_message(&multi, &["message", "error_description"]).as_deref(),
            Some("later")
        );

        // Nothing usable: the caller's own fallback takes over.
        let blank = json!({"error": {"message": "   "}});
        assert_eq!(json_message(&blank, &["error"]), None);
        assert_eq!(json_message(&json!({}), &["error"]), None);
    }

    #[cfg(feature = "local")]
    #[test]
    fn truncate_str_respects_char_boundaries() {
        // A byte-slice take here would panic mid-`é`; chars never do.
        assert_eq!(truncate_str("héllo", 3), "hél");
        assert_eq!(truncate_str("hi", 5), "hi");
    }
}
