//! # Scoville
//!
//! One common Rust API for local AI inference.
//!
//! The goal is to make it easy to plug AI inference into an existing harness:
//! register providers, list models, and send the same `ChatRequest` regardless
//! of backend. The built-in provider speaks the OpenAI-compatible wire format
//! that local servers expose (llama.cpp, Strata, Ollama, LM Studio, vLLM), and
//! the [`InferenceProvider`] trait stays open so a harness can wrap anything
//! else without forking this crate.
//!
//! ## Supported providers (built-in)
//!
//! These live behind the `native-providers` feature, so they are named rather
//! than linked: the links would break in a `--no-default-features` build.
//!
//! - `OpenAiCompatibleProvider` — any OpenAI-compatible `/v1/chat/completions` endpoint
//!   (llama.cpp, Strata, Ollama, LM Studio, vLLM, proxies, etc.)
//!
//! ## Reasoning / chain-of-thought
//!
//! Reasoning-capable models can think before answering. Attach a [`Reasoning`]
//! request to ask for it, and providers that support it stream the thought as
//! [`StreamEvent::ReasoningDelta`] events ahead of the answer, reporting the
//! accumulated text on [`ChatResponse::reasoning()`]. OpenAI-compatible
//! `reasoning_content`/`reasoning_effort` is wired up; providers without a
//! reasoning knob ignore the request.
//!
//! ```no_run
//! # #[cfg(feature = "streaming")]
//! # async fn demo(client: scoville::Client) -> scoville::Result<()> {
//! use futures_util::StreamExt;
//! use scoville::{Reasoning, StreamEvent, types::{ChatRequest, Message}};
//! let mut stream = client
//!     .chat_stream(
//!         None,
//!         ChatRequest::new(vec![Message::user("Think, then answer.")])
//!             .reasoning(Reasoning::high()),
//!     )
//!     .await?;
//! while let Some(event) = stream.next().await {
//!     match event? {
//!         StreamEvent::ReasoningDelta { delta } => print!("[thinking] {delta}"),
//!         StreamEvent::TextDelta { delta } => print!("{delta}"),
//!         _ => {}
//!     }
//! }
//! # Ok(()) }
//! ```
//!
//! ## Cost estimation
//!
//! [`Client::estimate_cost`] prices a response from rates you registered: the
//! response already carries its provider and model, so one
//! [`Client::register_pricing`] call per local model is the whole setup. Local
//! servers have no per-token price to report, so registration is the normal
//! path, not a workaround. Responses carry cache buckets when the provider
//! reports them (OpenAI's `prompt_tokens_details.cached_tokens`), so cached
//! tokens are priced at their real rate, not the full input rate. Unregistered
//! models or tokenless responses honestly yield `None`, and
//! [`Client::cost_gap`] says which of the two happened.
//!
//! Streamed calls carry tokens too: streaming requests opt into the server's
//! final `usage` chunk, so a stream prices like any other response.
//!
//! ```no_run
//! # async fn demo(client: &mut scoville::Client) -> scoville::Result<()> {
//! use scoville::{ModelPricing, types::{ChatRequest, Message}};
//! // Register the rate for your local model.
//! client.register_pricing("llamacpp", "llama3", ModelPricing::new(0.5, 1.5));
//! let resp = client
//!     .chat(
//!         Some("llamacpp"),
//!         ChatRequest::new(vec![Message::user("Hello")]).model("llama3"),
//!     )
//!     .await?;
//! if let Some(cost) = client.estimate_cost(&resp) {
//!     println!("this call cost {cost}");
//! }
//! # Ok(()) }
//! ```
//!
//! A session keeps a running total with [`CostLedger`], which records the calls
//! it could *not* price next to the sum — a total that quietly skips half a
//! session is worse than no total.
//!
//! ```no_run
//! # async fn total(client: &scoville::Client) -> String {
//! use scoville::{CostLedger, types::{ChatRequest, Message}};
//! let mut ledger = CostLedger::default();
//! for model in ["llama3", "mistral-7b"] {
//!     let resp = client
//!         .chat(
//!             Some("llamacpp"),
//!             ChatRequest::new(vec![Message::user("Hello")]).model(model),
//!         )
//!         .await;
//!     ledger.record(resp.ok().and_then(|r| client.estimate_cost(&r)));
//! }
//! format!("{} spent, {} calls unpriced", ledger.total(), ledger.unpriced_calls())
//! # }
//! ```
//!
//! ## Context window
//!
//! Scoville never guesses a context window — but a harness usually knows one
//! already: it configured the local server it is talking to. [`ContextGauge`]
//! takes that window and the response's usage report and answers how full the
//! conversation is, so the number comes from somewhere real instead of a lookup
//! table.
//!
//! ```no_run
//! # fn between_turns(window: u32, resp: &scoville::ChatResponse) -> Option<String> {
//! use scoville::ContextGauge;
//! // `used` counts the whole prompt the provider read, cache hits included:
//! // the buckets are kept separate by convention, so `prompt_tokens` alone
//! // would understate a mostly-cached prompt.
//! let gauge = ContextGauge::new(window, &resp.usage)?;
//! if !gauge.fits(4_000) {
//!     return Some(format!("{} left of {}", gauge.remaining(), gauge.window()));
//! }
//! None
//! # }
//! ```
//!
//! Like the cost side, it degrades instead of inventing: `None` for a zero
//! window, and `None` for a response that reported no input tokens — a gauge
//! reading 0% after a silent report would be a number nobody measured.
//!
//! ## Quick start
//!
//! ```no_run
//! # #[cfg(feature = "native-providers")]
//! # use scoville::{Client, providers::OpenAiCompatibleProvider, providers::OpenAiCompatibleConfig, types::{ChatRequest, Message}};
//!
//! # #[cfg(feature = "native-providers")]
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
//! #
//! # // The quick start needs `native-providers`, a default feature. Under
//! # // `--no-default-features` the example compiles to an empty program instead
//! # // of failing the doctest run.
//! # fn main() {
//! #     #[cfg(feature = "native-providers")]
//! #     let _ = demo;
//! # }
//! ```
//!
//! ## Optional features
//!
//! - `streaming`: SSE streaming via `Client::chat_stream` and the `streaming` module.
//! - `local`: local backend profiles, health checks, readiness waiting, and discovery.
//! - `full`: enables all available features.
//!
//! ## Design notes
//!
//! - The crate exposes a provider trait ([`provider::InferenceProvider`]) so you can
//!   wrap existing SDKs or remote APIs without forking this crate.
//! - The built-in provider uses `reqwest` + the OpenAI-compatible HTTP API to
//!   avoid hard-coupling to fast-moving third-party SDK APIs.

pub mod client;
pub mod cost;
pub mod error;
pub mod provider;
#[cfg(feature = "native-providers")]
pub mod providers;
#[cfg(feature = "native-providers")]
mod redact;
#[cfg(feature = "streaming")]
pub mod streaming;
pub mod types;

pub use client::{Client, HarnessSnapshot};
pub use cost::{CostGap, CostLedger, ModelPricing, PriceTier, UsageCost, calculate_cost};
pub use error::{Error, Result};
pub use provider::{
    AuthProvider, AuthState, AuthStatus, InferenceProvider, LoginAction, LoginOptions, ProviderInfo,
};
#[cfg(feature = "streaming")]
pub use streaming::{EventStream, SseDecoder, SseEvent, sse_events};
pub use types::{
    ChatRequest, ChatResponse, Content, ContentPart, ContextGauge, FinishReason, Message,
    ModelCapability, ModelInfo, ModelLimits, RESPONSE_WARNINGS_KEY, Reasoning, ReasoningEffort,
    ResponseFormat, Role, StreamEvent, ToolCall, ToolChoice, ToolDefinition, Usage,
};

/// The README's examples are compiled as doctests, so the user-facing docs cannot
/// drift from the API they describe.
///
/// This item exists only while rustdoc runs doctests (`cfg(doctest)`), so it never
/// appears in the published docs and costs nothing in a normal build. It is gated
/// on the features the examples reach for — `chat_stream` needs `streaming`, the
/// discovery example needs `local`, and every `providers::` path needs
/// `native-providers` — so `cargo test --all-features` checks the whole README
/// while a narrower build does not fail on examples it cannot compile.
#[cfg(all(
    doctest,
    feature = "native-providers",
    feature = "streaming",
    feature = "local"
))]
#[doc = include_str!("../README.md")]
pub struct ReadmeExamples;
