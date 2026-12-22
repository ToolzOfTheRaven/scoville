//! # Scoville
//!
//! One common Rust API for multiple AI inference providers.
//!
//! The goal is to make it easy to plug AI inference into an existing harness:
//! register providers, list models, check/login auth where supported, and send
//! the same `ChatRequest` regardless of backend.
//!
//! ## Supported providers (built-in)
//!
//! - [`providers::OpenAiCompatibleProvider`] — any OpenAI-compatible `/v1/chat/completions` endpoint
//!   (llama.cpp, Strata, Ollama, LM Studio, vLLM, proxies, etc.)
//! - [`providers::AnthropicProvider`] — Anthropic Messages API
//! - [`providers::OpenRouterProvider`] — OpenRouter (OpenAI-compatible, with attribution headers)
//! - [`providers::CopilotProvider`] — GitHub Copilot (proxy mode, or external SDK adapter hook)
//!
//! ## Quick start
//!
//! ```no_run
//! use scoville::{Client, providers::OpenAiCompatibleProvider, providers::OpenAiCompatibleConfig, types::{ChatRequest, Message}};
//!
//! # async fn demo() -> scoville::Result<()> {
//! let mut client = Client::new();
//! client.register_provider(OpenAiCompatibleProvider::new(
//!     OpenAiCompatibleConfig::llamacpp("http://localhost:8080/v1")
//! )?);
//!
//! let resp = client.chat(Some("llamacpp"), ChatRequest::new(vec![
//!     Message::user("Hello from a harness!")
//! ]).model("local-model")).await?;
//! println!("{}", resp.text());
//! # Ok(()) }
//! ```
//!
//! ## Optional features
//!
//! - `streaming`: SSE streaming via `Client::chat_stream` and the `streaming` module.
//! - `local`: local backend profiles, health checks, readiness waiting, and discovery.
//! - `copilot`: Copilot CLI detection and `providers::CopilotSessionAdapter` wiring
//!   for native `copilot-sdk` integrations.
//! - `full`: enables all available features.
//!
//! ## Design notes
//!
//! - The crate exposes a provider trait ([`provider::InferenceProvider`]) so you can
//!   wrap existing SDKs (copilot-sdk, anthropic SDKs, etc.) without forking this crate.
//! - Built-in providers use `reqwest` + the provider's HTTP API to avoid hard-coupling
//!   to fast-moving third-party SDK APIs.
//! - Copilot native mode is intentionally exposed as an adapter hook because Copilot's
//!   official/runtime protocol is JSON-RPC and best handled by a dedicated SDK.

pub mod cli_auth;
pub mod client;
pub mod error;
pub mod provider;
#[cfg(feature = "native-providers")]
pub mod providers;
#[cfg(feature = "streaming")]
pub mod streaming;
pub mod types;

pub use client::{Client, HarnessSnapshot};
pub use error::{Error, Result};
pub use provider::{
    AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions, ProviderInfo,
};
#[cfg(feature = "streaming")]
pub use streaming::{EventStream, SseDecoder, SseEvent, sse_events};
pub use types::{
    ChatRequest, ChatResponse, Content, ContentPart, FinishReason, Message, ModelCapability,
    ModelInfo, ResponseFormat, Role, StreamEvent, ToolCall, ToolChoice, ToolDefinition, Usage,
};
