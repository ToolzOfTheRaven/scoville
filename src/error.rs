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
    pub fn provider(provider: impl Into<String>, status: u16, message: impl Into<String>) -> Self {
        Self::Provider {
            provider: provider.into(),
            status,
            message: message.into(),
        }
    }
}
