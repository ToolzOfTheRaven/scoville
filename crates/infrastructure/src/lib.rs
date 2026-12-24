//! Infrastructure adapters (HTTP/SSE/local discovery) implementing domain ports.

#[cfg(feature = "native-providers")]
pub(crate) mod error;
#[cfg(feature = "native-providers")]
pub mod providers;
#[cfg(feature = "native-providers")]
mod redact;
#[cfg(feature = "streaming")]
pub mod streaming;
