//! Domain errors. No transport, no HTTP client, no URL parser.
//! Infrastructure maps its failures into these variants at the boundary.

use thiserror::Error;

/// Result type used by the domain and application layers.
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
    #[error("http error: {0}")]
    Http(String),

    /// JSON serialization/deserialization failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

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
